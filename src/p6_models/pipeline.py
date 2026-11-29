"""Pure-CPU Generate-Verify-Repair pipeline orchestrator and abstract ModelRunner interface (v2.2).

Enforces all v2.2 contract & anti-leakage guarantees independent of GPU backends:
- Abstract `ModelRunner` interface (implemented by MockModelRunner on Mac CPU and
  by HFRunner on WSL2 RTX 4060 Ti / 4090 later).
- Shared Initial-Generation Cache (`InitialGenCache`): every end-to-end branch
  (G, S, E, S+, E+) starts from the exact same initial `raw_text / actions` for a given
  `(model_id, checkpoint_hash, config_hash, sample_id)`, recording `cache_hit=True`
  so `CostLedger` accurately tracks both actual spend and standalone-equivalent spend.
- Strict `forbid_online_executor()` guard wrapped around EVERY S / S+ verification and
  self-feedback extraction step (zero oracle leakage by construction).
- Honest repair semantics: repaired output is ALWAYS re-executed from original start and
  submitted unconditionally even if worse; input route is preserved ONLY on repair call error.
- Unresolved initial generation propagation: if `G` fails (`status='error'`), ALL branches
  mark `status='error'` (unresolved, NEVER fabricating `[]`) while staying in denominator N.
- K=1 -> K=2 iterative repair with early stopping, Round-1 reuse, transition accounting,
  same-checkpoint coordinate-null ablation, `regen_reference` (C2), and `case_traces` (C1).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from p6_core.errors import ContractError, DatasetError
from p6_core.executor import execute, forbid_online_executor
from p6_core.ledger import CostLedger
from p6_core.parser import (
    build_executor_feedback,
    extract_self_feedback,
    parse_cot_verdict,
    parse_plan,
    parse_verdict,
)
from p6_core.scorer import tag_case_trace
from p6_core.types import (
    CostRecord,
    ExecutionResult,
    Feedback,
    ModelCallResult,
    ParsedCotVerdict,
    ParsedVerdict,
    TaskView,
    VALID_FEEDBACK_FORMATS,
    VALID_STCOT_STYLES,
)
from .prompt_builder import PromptBuilder, RenderedPrompt


class ModelRunner(ABC):
    """Abstract model invocation interface decoupled from PyTorch/Transformers."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Exact HuggingFace repo ID or mock identifier."""

    @property
    @abstractmethod
    def checkpoint_hash(self) -> str:
        """Immutable hash/revision of loaded model weights."""

    @property
    @abstractmethod
    def config_hash(self) -> str:
        """Frozen decoding/generation config hash (do_sample=False, beams, max_new_tokens)."""

    @abstractmethod
    def generate_plan(
        self,
        task: TaskView,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        """Invoke the plan generation head/task."""

    @abstractmethod
    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        """Invoke the plan verification head/task (direct or ST-CoT)."""

    @abstractmethod
    def repair_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        """Invoke the plan repair head/task."""


@dataclass(frozen=True)
class PipelineConfig:
    """Frozen configuration for one evaluation condition."""

    condition: str  # e.g. "G", "S", "E", "S+", "E+", "E+_null_ablation", "regen_reference"
    mode: str  # "G" | "S" | "E" | "regen_reference"
    max_repair_rounds: int = 1  # K in {0, 1, 2}
    cot_style: Optional[str] = None  # None (direct) | "indexed" | "compact"
    feedback_format: str = "basic"  # "basic" | "minus" | "state" | "state_null"
    use_state_repair_template: bool = False
    numbered_actions: bool = False
    device_bucket: str = "cpu"
    run_id: str = "run-local"
    split: str = "dev"

    def __post_init__(self) -> None:
        if self.mode not in ("G", "S", "E", "regen_reference"):
            raise ContractError(f"Unsupported pipeline mode: {self.mode!r}")
        if self.mode in ("G", "regen_reference") and self.max_repair_rounds != 0:
            raise ContractError(f"Mode {self.mode!r} requires max_repair_rounds=0.")
        if self.mode in ("S", "E") and self.max_repair_rounds not in (1, 2):
            raise ContractError(
                f"Mode {self.mode!r} requires max_repair_rounds in (1, 2), got {self.max_repair_rounds}"
            )
        if self.cot_style is not None and self.cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Invalid cot_style: {self.cot_style!r}")
        if self.feedback_format not in VALID_FEEDBACK_FORMATS:
            raise ContractError(f"Invalid feedback_format: {self.feedback_format!r}")


@dataclass(frozen=True)
class CachedInitialGen:
    """Cached initial direct generation shared across G/S/E/S+/E+ on the same sample."""

    sample_id: str
    source_condition: str
    call_result: ModelCallResult
    actions: Optional[Tuple[str, ...]]


class InitialGenCache:
    """Per-(model, checkpoint, config, sample_id) cache guaranteeing shared initial routes."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[str, str, str, str], CachedInitialGen] = {}

    @staticmethod
    def _key(runner: ModelRunner, sample_id: str) -> Tuple[str, str, str, str]:
        return (runner.model_id, runner.checkpoint_hash, runner.config_hash, sample_id)

    def get(self, runner: ModelRunner, sample_id: str) -> Optional[CachedInitialGen]:
        return self._store.get(self._key(runner, sample_id))

    def put(self, runner: ModelRunner, entry: CachedInitialGen) -> None:
        key = self._key(runner, entry.sample_id)
        if key in self._store:
            raise ContractError(f"Attempted to overwrite frozen InitialGenCache entry for {key}")
        self._store[key] = entry


def _log_model_call(
    ledger: CostLedger,
    *,
    call_id: str,
    cfg: PipelineConfig,
    sample_id: str,
    call: ModelCallResult,
    cache_hit: bool = False,
    shared_source_condition: Optional[str] = None,
) -> None:
    ledger.add(
        CostRecord(
            call_id=call_id,
            device_bucket=cfg.device_bucket,
            phase="infer",
            condition=cfg.condition,
            sample_id=sample_id,
            shared_source_condition=shared_source_condition,
            cache_hit=cache_hit,
            input_tokens=call.input_tokens or 0,
            output_tokens=call.output_tokens or 0,
            wall_ms=call.latency_ms,
            model_calls=1,
            executor_calls_online=0,
            executor_calls_offline=0,
        )
    )


def _log_executor_call(
    ledger: CostLedger,
    *,
    call_id: str,
    cfg: PipelineConfig,
    sample_id: str,
    online: bool,
) -> None:
    ledger.add(
        CostRecord(
            call_id=call_id,
            device_bucket="cpu",
            phase="infer" if online else "eval_offline",
            condition=cfg.condition,
            sample_id=sample_id,
            cache_hit=False,
            wall_ms=0.0,
            model_calls=0,
            executor_calls_online=1 if online else 0,
            executor_calls_offline=0 if online else 1,
        )
    )


def _parse_verify_output(
    raw_text: str,
    candidate_actions: Sequence[str],
    *,
    cot_style: Optional[str],
    public_start: Sequence[int],
) -> ParsedVerdict | ParsedCotVerdict:
    if cot_style is None:
        return parse_verdict(raw_text, len(candidate_actions))
    return parse_cot_verdict(
        raw_text,
        len(candidate_actions),
        style=cot_style,
        public_start=public_start,
        candidate_actions=candidate_actions,
    )


def run_verify_panel(
    *,
    manifest_records: Sequence[Mapping[str, Any]],
    task_lookup: Mapping[str, TaskView],
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    ledger: CostLedger,
) -> List[Dict[str, Any]]:
    """Run standalone verification panel strictly inside `forbid_online_executor()`."""
    predictions: List[Dict[str, Any]] = []
    with forbid_online_executor("Verification panel must never invoke online executor"):
        for rec in manifest_records:
            sid = rec["sample_id"]
            task = task_lookup[rec["task_hash"]]
            cand = rec["candidate_actions"]
            if cand is None:
                raise DatasetError(f"Verify sample {sid} missing candidate_actions.")
            prompt = prompt_builder.render_verify(
                task,
                cand,
                cot_style=cfg.cot_style,
                numbered_actions=cfg.numbered_actions,
            )
            req_id = f"{cfg.run_id}:{cfg.condition}:{sid}:ver"
            call = runner.verify_plan(task, cand, prompt, sample_id=sid, request_id=req_id)
            _log_model_call(ledger, call_id=req_id, cfg=cfg, sample_id=sid, call=call)

            parsed_dict: Optional[Dict[str, Any]] = None
            if call.status == "ok" and call.raw_text is not None:
                parsed = _parse_verify_output(
                    call.raw_text,
                    cand,
                    cot_style=cfg.cot_style,
                    public_start=task.start,
                )
                if isinstance(parsed, ParsedCotVerdict):
                    parsed_dict = {
                        "parse_ok": parsed.parse_ok,
                        "valid": parsed.valid,
                        "step": parsed.step,
                        "reason": parsed.reason,
                        "parse_error_code": parsed.parse_error_code,
                        "strict_parse_ok": parsed.strict_parse_ok,
                        "trace_parse_ok": parsed.trace.trace_parse_ok,
                        "trace_verdict_consistent": parsed.trace_verdict_consistent,
                        "consistency_error": parsed.consistency_error,
                    }
                else:
                    parsed_dict = parsed.to_dict()

            predictions.append(
                {
                    "run_id": cfg.run_id,
                    "sample_id": sid,
                    "condition": cfg.condition,
                    "status": call.status,
                    "error_code": call.error_code,
                    "finish_reason": call.finish_reason,
                    "request_id": req_id,
                    "raw_text": call.raw_text,
                    "parsed": parsed_dict,
                }
            )
    return predictions


def _run_iterative_repair_chain(
    *,
    sid: str,
    task: TaskView,
    initial_actions: Sequence[str],
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    ledger: CostLedger,
    shuffled_feedback_override: Optional[Feedback] = None,
) -> Dict[str, Any]:
    """Run 1..K rounds of Verify -> Repair for either S/S+ or E/E+.

    Returns round-by-round history, final actions, round-1 actions (for K=1->K=2
    reuse accounting), first-round parsed verdict, feedback, and fallback flags.
    """
    current_actions: List[str] = list(initial_actions)
    round_logs: List[Dict[str, Any]] = []
    round1_actions: Optional[List[str]] = None
    first_verdict_parsed: Optional[ParsedVerdict | ParsedCotVerdict] = None
    first_verdict_raw: Optional[str] = None
    first_feedback: Optional[Feedback] = None
    first_repair_raw: Optional[str] = None
    coords_fallback_any = False

    for r_idx in range(1, cfg.max_repair_rounds + 1):
        round_entry: Dict[str, Any] = {
            "round": r_idx,
            "input_actions": list(current_actions),
            "triggered_repair": False,
            "stop_reason": None,
            "feedback": None,
            "repair_status": None,
            "repair_raw_text": None,
            "output_actions": list(current_actions),
        }

        fb: Optional[Feedback] = None

        if cfg.mode == "S":
            # S / S+ branch: strictly inside forbid_online_executor()!
            with forbid_online_executor("S/S+ branch must never call online executor"):
                v_prompt = prompt_builder.render_verify(
                    task,
                    current_actions,
                    cot_style=cfg.cot_style,
                    numbered_actions=cfg.numbered_actions,
                )
                v_req = f"{cfg.run_id}:{cfg.condition}:{sid}:r{r_idx}:ver"
                v_call = runner.verify_plan(
                    task, current_actions, v_prompt, sample_id=sid, request_id=v_req
                )
                _log_model_call(ledger, call_id=v_req, cfg=cfg, sample_id=sid, call=v_call)
                round_entry["verify_request_id"] = v_req
                round_entry["verify_status"] = v_call.status
                round_entry["verify_raw_text"] = v_call.raw_text
                if r_idx == 1:
                    first_verdict_raw = v_call.raw_text

                if v_call.status != "ok" or v_call.raw_text is None:
                    round_entry["stop_reason"] = "verify_inference_error"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break

                parsed = _parse_verify_output(
                    v_call.raw_text,
                    current_actions,
                    cot_style=cfg.cot_style,
                    public_start=task.start,
                )
                if r_idx == 1:
                    first_verdict_parsed = parsed

                if not parsed.parse_ok:
                    round_entry["stop_reason"] = "verify_parse_error"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break

                if parsed.valid is True:
                    round_entry["stop_reason"] = "predicted_valid_early_stop"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break

                fb = extract_self_feedback(
                    parsed, current_actions, format_name=cfg.feedback_format
                )
                if cfg.feedback_format == "state" and not fb.coords_usable:
                    coords_fallback_any = True
        else:
            # E / E+ branch: online symbolic executor check + early stop on valid!
            exec_req = f"{cfg.run_id}:{cfg.condition}:{sid}:r{r_idx}:exec_online"
            cur_exec = execute(task, current_actions)
            _log_executor_call(ledger, call_id=exec_req, cfg=cfg, sample_id=sid, online=True)
            round_entry["online_exec_valid"] = cur_exec.valid
            if cur_exec.valid:
                round_entry["stop_reason"] = "executor_valid_early_stop"
                round_logs.append(round_entry)
                if r_idx == 1:
                    round1_actions = list(current_actions)
                break
            fb = build_executor_feedback(cur_exec, format_name=cfg.feedback_format)

        if shuffled_feedback_override is not None and r_idx == 1:
            fb = shuffled_feedback_override

        assert fb is not None
        round_entry["triggered_repair"] = True
        round_entry["feedback"] = fb.to_dict()
        if r_idx == 1:
            first_feedback = fb

        # Repair model call (also forbidden from touching online executor in S mode!)
        r_prompt = prompt_builder.render_repair(
            task,
            current_actions,
            fb,
            use_state_template=cfg.use_state_repair_template,
            numbered_actions=cfg.numbered_actions,
        )
        r_req = f"{cfg.run_id}:{cfg.condition}:{sid}:r{r_idx}:rep"
        if cfg.mode == "S":
            with forbid_online_executor("S/S+ repair call must never invoke online executor"):
                r_call = runner.repair_plan(
                    task, current_actions, fb, r_prompt, sample_id=sid, request_id=r_req
                )
        else:
            r_call = runner.repair_plan(
                task, current_actions, fb, r_prompt, sample_id=sid, request_id=r_req
            )

        _log_model_call(ledger, call_id=r_req, cfg=cfg, sample_id=sid, call=r_call)
        round_entry["repair_request_id"] = r_req
        round_entry["repair_status"] = r_call.status
        round_entry["repair_raw_text"] = r_call.raw_text
        if r_idx == 1:
            first_repair_raw = r_call.raw_text

        if r_call.status != "ok" or r_call.raw_text is None:
            # Only preserve previous route when repair model call fails!
            round_entry["stop_reason"] = "repair_inference_error"
            round_entry["output_actions"] = list(current_actions)
            round_logs.append(round_entry)
            if r_idx == 1:
                round1_actions = list(current_actions)
            break

        # Unconditionally submit repaired route even if it gets worse (no oracle cherry-picking!)
        current_actions = parse_plan(r_call.raw_text)
        round_entry["output_actions"] = list(current_actions)
        round_logs.append(round_entry)
        if r_idx == 1:
            round1_actions = list(current_actions)

    if round1_actions is None:
        round1_actions = list(current_actions)

    return {
        "final_actions": current_actions,
        "round1_actions": round1_actions,
        "rounds": round_logs,
        "first_verdict_raw": first_verdict_raw,
        "first_verdict_parsed": first_verdict_parsed,
        "first_feedback": first_feedback,
        "first_repair_raw": first_repair_raw,
        "coords_fallback": coords_fallback_any,
    }


def run_controlled_repair_panel(
    *,
    manifest_records: Sequence[Mapping[str, Any]],
    task_lookup: Mapping[str, TaskView],
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    ledger: CostLedger,
    targets_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    feedback_overrides_by_id: Optional[Mapping[str, Feedback]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run controlled repair panel (S/E/S+/E+, K=1/2, or C2 `regen_reference`).

    Returns `(predictions, case_traces)`.
    Offline scoring executions are logged separately as `executor_calls_offline`.
    """
    predictions: List[Dict[str, Any]] = []
    case_traces: List[Dict[str, Any]] = []

    for rec in manifest_records:
        sid = rec["sample_id"]
        task = task_lookup[rec["task_hash"]]
        cand = rec["candidate_actions"]
        if cand is None:
            raise DatasetError(f"Controlled repair sample {sid} missing candidate_actions.")

        if cfg.mode == "regen_reference":
            # C2: generate directly from TaskView on the 70 repair tasks (ignores candidate & feedback)
            g_prompt = prompt_builder.render_generate(task)
            req_id = f"{cfg.run_id}:{cfg.condition}:{sid}:regen"
            g_call = runner.generate_plan(task, g_prompt, sample_id=sid, request_id=req_id)
            _log_model_call(ledger, call_id=req_id, cfg=cfg, sample_id=sid, call=g_call)
            if g_call.status != "ok" or g_call.raw_text is None:
                predictions.append(
                    {
                        "run_id": cfg.run_id,
                        "sample_id": sid,
                        "condition": cfg.condition,
                        "status": "error",
                        "error_code": g_call.error_code,
                        "final_actions": None,
                        "final_execution": None,
                    }
                )
            else:
                out_actions = parse_plan(g_call.raw_text)
                final_exec = execute(task, out_actions)
                _log_executor_call(
                    ledger, call_id=f"{req_id}:eval", cfg=cfg, sample_id=sid, online=False
                )
                predictions.append(
                    {
                        "run_id": cfg.run_id,
                        "sample_id": sid,
                        "condition": cfg.condition,
                        "status": "ok",
                        "error_code": None,
                        "raw_text": g_call.raw_text,
                        "final_actions": out_actions,
                        "final_execution": final_exec.to_dict(),
                    }
                )
            continue

        override_fb = (
            feedback_overrides_by_id.get(sid) if feedback_overrides_by_id else None
        )
        chain = _run_iterative_repair_chain(
            sid=sid,
            task=task,
            initial_actions=cand,
            runner=runner,
            prompt_builder=prompt_builder,
            cfg=cfg,
            ledger=ledger,
            shuffled_feedback_override=override_fb,
        )

        # Offline evaluation of Round-1 and Final outputs (logged strictly as offline)
        final_exec = execute(task, chain["final_actions"])
        _log_executor_call(
            ledger,
            call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_final",
            cfg=cfg,
            sample_id=sid,
            online=False,
        )
        round1_exec = (
            final_exec
            if chain["round1_actions"] == chain["final_actions"]
            else execute(task, chain["round1_actions"])
        )
        if round1_exec is not final_exec:
            _log_executor_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_r1",
                cfg=cfg,
                sample_id=sid,
                online=False,
            )

        predictions.append(
            {
                "run_id": cfg.run_id,
                "sample_id": sid,
                "condition": cfg.condition,
                "status": "ok",
                "error_code": None,
                "initial_actions": list(cand),
                "round1_actions": chain["round1_actions"],
                "round1_valid": round1_exec.valid,
                "final_actions": chain["final_actions"],
                "final_execution": final_exec.to_dict(),
                "coords_fallback": chain["coords_fallback"],
                "rounds": chain["rounds"],
            }
        )

        if targets_by_id is not None and sid in targets_by_id:
            in_exec = execute(task, cand)
            _log_executor_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_in",
                cfg=cfg,
                sample_id=sid,
                online=False,
            )
            shortest_len = int(targets_by_id[sid]["shortest_length"])
            tags = tag_case_trace(
                input_exec=in_exec,
                final_exec=final_exec,
                shortest_length=shortest_len,
                verdict_parsed=chain["first_verdict_parsed"],
                final_action_count=len(chain["final_actions"]),
            )
            case_traces.append(
                {
                    "run_id": cfg.run_id,
                    "sample_id": sid,
                    "condition": cfg.condition,
                    "split": cfg.split,
                    "tags": tags,
                    "task": task.to_dict(),
                    "input_actions": list(cand),
                    "input_execution": in_exec.to_dict(),
                    "verdict_raw_text": chain["first_verdict_raw"],
                    "feedback": (
                        None if chain["first_feedback"] is None else chain["first_feedback"].to_dict()
                    ),
                    "repair_raw_text": chain["first_repair_raw"],
                    "final_actions": chain["final_actions"],
                    "final_execution": final_exec.to_dict(),
                    "shortest_length": shortest_len,
                }
            )

    return predictions, case_traces


def run_end_to_end_panel(
    *,
    manifest_records: Sequence[Mapping[str, Any]],
    task_lookup: Mapping[str, TaskView],
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    ledger: CostLedger,
    initial_cache: InitialGenCache,
    targets_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run End-to-End panel (G / S / E / S+ / E+, K=1/2) with mandatory shared initial routes.

    - If `initial_cache` misses, invokes `runner.generate_plan` and caches the result.
    - If `initial_cache` hits, reuses the exact cached `raw_text / actions` and logs
      `cache_hit=True` into `CostLedger` (so actual spend excludes reuse while standalone
      equivalent spend honestly includes it).
    - If initial generation failed (`status='error'`), ALL branches emit unresolved
      `status='error'` (`final_actions=None`, NEVER `[]`) staying in denominator N.
    """
    predictions: List[Dict[str, Any]] = []
    case_traces: List[Dict[str, Any]] = []

    for rec in manifest_records:
        sid = rec["sample_id"]
        task = task_lookup[rec["task_hash"]]

        cached = initial_cache.get(runner, sid)
        if cached is None:
            g_prompt = prompt_builder.render_generate(task)
            g_req = f"{cfg.run_id}:{cfg.condition}:{sid}:gen"
            g_call = runner.generate_plan(task, g_prompt, sample_id=sid, request_id=g_req)
            init_actions = (
                tuple(parse_plan(g_call.raw_text))
                if (g_call.status == "ok" and g_call.raw_text is not None)
                else None
            )
            cached = CachedInitialGen(
                sample_id=sid,
                source_condition=cfg.condition,
                call_result=g_call,
                actions=init_actions,
            )
            initial_cache.put(runner, cached)
            _log_model_call(
                ledger,
                call_id=g_req,
                cfg=cfg,
                sample_id=sid,
                call=g_call,
                cache_hit=False,
                shared_source_condition=None,
            )
            cache_hit = False
        else:
            _log_model_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:gen_cached",
                cfg=cfg,
                sample_id=sid,
                call=cached.call_result,
                cache_hit=True,
                shared_source_condition=cached.source_condition,
            )
            cache_hit = True

        # Unresolved initial generation propagates across ALL branches (never fabricate [])
        if cached.call_result.status != "ok" or cached.actions is None:
            predictions.append(
                {
                    "run_id": cfg.run_id,
                    "sample_id": sid,
                    "condition": cfg.condition,
                    "status": "error",
                    "error_code": cached.call_result.error_code or "initial_gen_error",
                    "initial_source_condition": cached.source_condition,
                    "initial_cache_hit": cache_hit,
                    "final_actions": None,
                    "final_execution": None,
                    "round1_valid": False,
                }
            )
            continue

        init_list = list(cached.actions)
        if cfg.mode == "G":
            final_exec = execute(task, init_list)
            _log_executor_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_g",
                cfg=cfg,
                sample_id=sid,
                online=False,
            )
            predictions.append(
                {
                    "run_id": cfg.run_id,
                    "sample_id": sid,
                    "condition": cfg.condition,
                    "status": "ok",
                    "error_code": None,
                    "initial_source_condition": cached.source_condition,
                    "initial_cache_hit": cache_hit,
                    "initial_raw_text": cached.call_result.raw_text,
                    "final_actions": init_list,
                    "final_execution": final_exec.to_dict(),
                    "round1_valid": final_exec.valid,
                }
            )
            continue

        chain = _run_iterative_repair_chain(
            sid=sid,
            task=task,
            initial_actions=init_list,
            runner=runner,
            prompt_builder=prompt_builder,
            cfg=cfg,
            ledger=ledger,
        )

        final_exec = execute(task, chain["final_actions"])
        _log_executor_call(
            ledger,
            call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_final",
            cfg=cfg,
            sample_id=sid,
            online=False,
        )
        round1_exec = (
            final_exec
            if chain["round1_actions"] == chain["final_actions"]
            else execute(task, chain["round1_actions"])
        )
        if round1_exec is not final_exec:
            _log_executor_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_r1",
                cfg=cfg,
                sample_id=sid,
                online=False,
            )

        predictions.append(
            {
                "run_id": cfg.run_id,
                "sample_id": sid,
                "condition": cfg.condition,
                "status": "ok",
                "error_code": None,
                "initial_source_condition": cached.source_condition,
                "initial_cache_hit": cache_hit,
                "initial_raw_text": cached.call_result.raw_text,
                "initial_actions": init_list,
                "round1_actions": chain["round1_actions"],
                "round1_valid": round1_exec.valid,
                "final_actions": chain["final_actions"],
                "final_execution": final_exec.to_dict(),
                "coords_fallback": chain["coords_fallback"],
                "rounds": chain["rounds"],
            }
        )

        if targets_by_id is not None and sid in targets_by_id:
            in_exec = execute(task, init_list)
            _log_executor_call(
                ledger,
                call_id=f"{cfg.run_id}:{cfg.condition}:{sid}:eval_in",
                cfg=cfg,
                sample_id=sid,
                online=False,
            )
            shortest_len = int(targets_by_id[sid]["shortest_length"])
            tags = tag_case_trace(
                input_exec=in_exec,
                final_exec=final_exec,
                shortest_length=shortest_len,
                verdict_parsed=chain["first_verdict_parsed"],
                final_action_count=len(chain["final_actions"]),
            )
            case_traces.append(
                {
                    "run_id": cfg.run_id,
                    "sample_id": sid,
                    "condition": cfg.condition,
                    "split": cfg.split,
                    "tags": tags,
                    "task": task.to_dict(),
                    "input_actions": init_list,
                    "input_execution": in_exec.to_dict(),
                    "verdict_raw_text": chain["first_verdict_raw"],
                    "feedback": (
                        None if chain["first_feedback"] is None else chain["first_feedback"].to_dict()
                    ),
                    "repair_raw_text": chain["first_repair_raw"],
                    "final_actions": chain["final_actions"],
                    "final_execution": final_exec.to_dict(),
                    "shortest_length": shortest_len,
                }
            )

    return predictions, case_traces
