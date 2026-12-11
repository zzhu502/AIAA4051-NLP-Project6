"""Unified HuggingFace Seq2Seq runner, shared InitialGenCache, candidate-pool ranker, and GVR loop.

Key guarantees:
- Explicitly forces `no_repeat_ngram_size=0` (prevents BART default 3-gram blocking valid repeats).
- `S / S+` branches run strictly inside `forbid_online_executor()` with empty hard bans, finite
  soft penalties only on 5-gate-passed self-diagnoses, and `Grammar-only S+` control arm.
- `E / E+` branches share identical `InitialGenCache` (including failed initial G), support fair
  candidate-pool fallback (`none` | `r1_r2` | `g_r1_r2`), log `next_round_input` and
  `final_returned_route` separately, and record every online `execute()` call in `CostLedger`.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from p6_core.data import SplitBundle, write_jsonl
from p6_core.executor import (
    ContractError,
    CostRecord,
    ExecutionResult,
    Feedback,
    ModelCallResult,
    TaskView,
    VALID_TASKS,
    assert_safe_output_path,
    execute,
    file_sha256,
    forbid_online_executor,
    manhattan_distance,
    sha256_canon,
)
from p6_core.ledger import CostLedger
from p6_core.parser import (
    build_executor_feedback,
    extract_self_feedback,
    parse_cot_verdict,
    parse_interleaved_plan,
    parse_plan,
    parse_verdict,
)
from .decoding import (
    TabuEdge,
    build_logits_processors,
    extract_cpat_tabu_edge,
    extract_whole_path_ban_edge,
    invoke_repair_with_cpat,
)
from .prompts import PromptBuilder, RenderedPrompt


# ---------------------------------------------------------------------------
# Decoding Config & Hardware Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodingConfig:
    """Frozen deterministic decoding configuration hashed into `config_hash`."""

    do_sample: bool = False
    num_beams: int = 1
    no_repeat_ngram_size: int = 0
    max_input_tokens: int = 384
    max_new_tokens_generate: int = 32
    max_new_tokens_verify_direct: int = 32
    max_new_tokens_verify_stcot: int = 128
    max_new_tokens_repair: int = 32
    constrained_decoding: bool = False
    interleaved_plan_cot: bool = False
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.do_sample:
            raise ContractError("Deterministic decoding required (do_sample=False).")
        if self.num_beams < 1:
            raise ContractError(f"num_beams must be >= 1, got {self.num_beams}")
        if self.no_repeat_ngram_size != 0:
            raise ContractError(
                f"no_repeat_ngram_size must be 0 (to allow repeated moves like 'down down down down'), "
                f"got {self.no_repeat_ngram_size}"
            )
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ContractError(f"Unsupported dtype {self.dtype!r}")

    def torch_dtype(self) -> torch.dtype:
        """Map string dtype name (`bfloat16` | `float16` | `float32`) to a `torch.dtype`."""
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[self.dtype]

    def config_hash(self) -> str:
        """Return canonical SHA-256 digest of this decoding configuration."""
        return sha256_canon(asdict(self))


def get_cuda_vram_mb(device: torch.device) -> Tuple[Optional[float], Optional[float]]:
    """Return `(peak_allocated_mb, peak_reserved_mb)` on CUDA, or `(None, None)` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    return round(alloc, 2), round(res, 2)


def reset_cuda_vram_peaks(device: torch.device) -> None:
    """Reset PyTorch peak CUDA memory counters before a measured phase."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def compute_checkpoint_hash(source: str | Path, model: Any, *, dtype_str: str) -> str:
    """Compute a deterministic SHA-256 fingerprint for a local or Hub checkpoint directory."""
    p = Path(source)
    if p.is_dir():
        file_hashes: Dict[str, str] = {}
        for fname in (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
        ):
            fpath = p / fname
            if fpath.is_file():
                file_hashes[fname] = file_sha256(fpath)
        if file_hashes:
            return sha256_canon({"local_files": file_hashes, "dtype": dtype_str})
    n_params = sum(param.numel() for param in model.parameters())
    return sha256_canon(
        {
            "source": str(source),
            "model_type": getattr(model.config, "model_type", None),
            "commit_hash": getattr(model.config, "_commit_hash", None),
            "n_params": n_params,
            "dtype": dtype_str,
        }
    )


def _load_seq2seq_model(source: str | Path, *, torch_dtype: torch.dtype, device: torch.device) -> Any:
    """Load Seq2Seq model cleanly under transformers 5.x (`dtype=...` with fallback)."""
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(source), dtype=torch_dtype)
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(source), torch_dtype=torch_dtype)
    # Explicitly disable BART's implicit no_repeat_ngram_size=3 default on generation_config
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "no_repeat_ngram_size", 0):
        gen_cfg.no_repeat_ngram_size = 0
    model.to(device)
    model.eval()
    return model


def _resolve_forced_bos_token_id(model: Any) -> Optional[int]:
    gen_cfg = getattr(model, "generation_config", None)
    fbos = getattr(gen_cfg, "forced_bos_token_id", None) if gen_cfg is not None else None
    if fbos is None:
        fbos = getattr(model.config, "forced_bos_token_id", None)
    return None if fbos is None else int(fbos)


# ---------------------------------------------------------------------------
# Runner Interface & Concrete HuggingFace Seq2Seq Runner
# ---------------------------------------------------------------------------


class ModelRunner(ABC):
    """Abstract inference runner interface decoupling GVR panels from HF model weights (testable with mocks)."""

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @property
    @abstractmethod
    def checkpoint_hash(self) -> str: ...

    @property
    @abstractmethod
    def config_hash(self) -> str: ...

    @abstractmethod
    def generate(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult: ...

    @abstractmethod
    def verify(
        self,
        prompt: RenderedPrompt,
        *,
        request_id: str,
        candidate_length: int,
        cot_style: Optional[str] = None,
    ) -> ModelCallResult: ...

    @abstractmethod
    def repair(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult: ...


class HFModelRunner(ModelRunner):
    """HuggingFace Seq2Seq runner for Flan-T5 and BART (shared multitask or 3 per-task heads)."""

    def __init__(
        self,
        *,
        model_id: str,
        tokenizer: Any,
        models_by_task: Mapping[str, Any],
        checkpoint_hash: str,
        decoding: DecodingConfig,
        device: torch.device,
    ) -> None:
        missing = [t for t in VALID_TASKS if t not in models_by_task]
        if missing:
            raise ContractError(f"HFModelRunner missing task models: {missing}")
        self._model_id = str(model_id)
        self.tokenizer = tokenizer
        self.models_by_task: Dict[str, Any] = dict(models_by_task)
        self._checkpoint_hash = str(checkpoint_hash)
        self.decoding = decoding
        self._config_hash = decoding.config_hash()
        self.device = device
        self._forced_bos_by_task: Dict[str, Optional[int]] = {
            t: _resolve_forced_bos_token_id(m) for t, m in self.models_by_task.items()
        }

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        base_model_id: Optional[str] = None,
        decoding: Optional[DecodingConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> "HFModelRunner":
        """Load one unified multitask checkpoint shared across Generate, Verify, and Repair."""
        dec = decoding or DecodingConfig()
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eff_dtype = torch.float32 if dev.type == "cpu" and dec.dtype != "float32" else dec.torch_dtype()
        tok = AutoTokenizer.from_pretrained(str(source))
        model = _load_seq2seq_model(source, torch_dtype=eff_dtype, device=dev)
        ckpt_hash = compute_checkpoint_hash(source, model, dtype_str=dec.dtype)
        return cls(
            model_id=base_model_id or str(source),
            tokenizer=tok,
            models_by_task={t: model for t in VALID_TASKS},
            checkpoint_hash=ckpt_hash,
            decoding=dec,
            device=dev,
        )

    @classmethod
    def from_task_checkpoints(
        cls,
        checkpoints_by_task: Mapping[str, str | Path],
        *,
        base_model_id: str,
        decoding: Optional[DecodingConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> "HFModelRunner":
        """Load three separate per-task M0 checkpoints (generate, verify, repair) into one runner."""
        missing = [t for t in VALID_TASKS if t not in checkpoints_by_task]
        if missing:
            raise ContractError(f"from_task_checkpoints missing tasks: {missing}")
        dec = decoding or DecodingConfig()
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eff_dtype = torch.float32 if dev.type == "cpu" and dec.dtype != "float32" else dec.torch_dtype()
        tok = AutoTokenizer.from_pretrained(str(checkpoints_by_task["generate"]))
        models: Dict[str, Any] = {}
        per_hashes: Dict[str, str] = {}
        loaded: Dict[str, Tuple[Any, str]] = {}
        for task_name in VALID_TASKS:
            s = str(checkpoints_by_task[task_name])
            if s in loaded:
                m, h = loaded[s]
            else:
                m = _load_seq2seq_model(s, torch_dtype=eff_dtype, device=dev)
                h = compute_checkpoint_hash(s, m, dtype_str=dec.dtype)
                loaded[s] = (m, h)
            models[task_name] = m
            per_hashes[task_name] = h
        return cls(
            model_id=base_model_id,
            tokenizer=tok,
            models_by_task=models,
            checkpoint_hash=sha256_canon({"per_task_checkpoints": per_hashes}),
            decoding=dec,
            device=dev,
        )

    def with_decoding(self, decoding: DecodingConfig) -> "HFModelRunner":
        """Return a shallow-copied runner sharing loaded weights under a new `DecodingConfig`."""
        return HFModelRunner(
            model_id=self._model_id,
            tokenizer=self.tokenizer,
            models_by_task=self.models_by_task,
            checkpoint_hash=self._checkpoint_hash,
            decoding=decoding,
            device=self.device,
        )

    def with_constrained_decoding(self, enabled: bool) -> "HFModelRunner":
        """Return a runner view toggling `constrained_decoding` without reloading model weights."""
        d = asdict(self.decoding)
        d["constrained_decoding"] = bool(enabled)
        return self.with_decoding(DecodingConfig(**d))

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return self._checkpoint_hash

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def _invoke(
        self,
        *,
        task_name: str,
        prompt: RenderedPrompt,
        request_id: str,
        max_new_tokens: int,
        candidate_length: Optional[int] = None,
        cot_style: Optional[str] = None,
        logits_processor_override: Optional[Any] = None,
    ) -> ModelCallResult:
        """Run one deterministic `model.generate()` call with length precheck and CUDA-synced timing."""
        model = self.models_by_task[task_name]
        enc = self.tokenizer(prompt.text, return_tensors="pt", add_special_tokens=True, truncation=False)
        input_tokens = int(enc["input_ids"].shape[1])
        if input_tokens > self.decoding.max_input_tokens:
            raise ContractError(
                f"Silent truncation forbidden: {task_name} prompt for {request_id} has "
                f"{input_tokens} tokens > max_input_tokens={self.decoding.max_input_tokens}."
            )

        gen_kwargs: Dict[str, Any] = {
            "do_sample": False,
            "num_beams": self.decoding.num_beams,
            "max_new_tokens": int(max_new_tokens),
            "max_length": None,
            "min_new_tokens": 0,
            "no_repeat_ngram_size": 0,
            "repetition_penalty": 1.0,
            "length_penalty": 1.0,
            "early_stopping": self.decoding.num_beams > 1,
        }
        if logits_processor_override is not None:
            gen_kwargs["logits_processor"] = logits_processor_override
        elif self.decoding.constrained_decoding:
            gen_kwargs["logits_processor"] = build_logits_processors(
                task=task_name,
                tokenizer=self.tokenizer,
                candidate_length=candidate_length,
                cot_style=cot_style,
                max_new_tokens=max_new_tokens,
                max_actions=max_new_tokens,
                forced_bos_token_id=self._forced_bos_by_task[task_name],
            )

        enc_dev = {k: v.to(self.device) for k, v in enc.items()}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**enc_dev, **gen_kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        seq = out_ids[0].tolist()
        eos_id = self.tokenizer.eos_token_id
        # Seq2Seq models prepend decoder_start_token_id (1 token)
        n_gen = max(0, len(seq) - 1)
        hit_eos = eos_id is not None and len(seq) > 1 and eos_id in seq[1:]
        finish_reason = "eos" if hit_eos else ("length" if n_gen >= max_new_tokens else "eos")
        raw_text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw_text,
            error_code=None,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=n_gen,
            latency_ms=latency_ms,
            model_id=self._model_id,
            checkpoint_hash=self._checkpoint_hash,
            config_hash=self._config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def generate(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult:
        """Run direct plan generation (`[GEN]`) under `max_new_tokens_generate`."""
        return self._invoke(
            task_name="generate",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=self.decoding.max_new_tokens_generate,
        )

    def verify(
        self,
        prompt: RenderedPrompt,
        *,
        request_id: str,
        candidate_length: int,
        cot_style: Optional[str] = None,
    ) -> ModelCallResult:
        """Run direct or ST-CoT verification (`[VER]` / `[VER-COT]`)."""
        m = self.decoding.max_new_tokens_verify_stcot if cot_style else self.decoding.max_new_tokens_verify_direct
        return self._invoke(
            task_name="verify",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=m,
            candidate_length=candidate_length,
            cot_style=cot_style,
        )

    def repair(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult:
        """Run plan repair (`[REP]` / `[REP-STATE]`) under `max_new_tokens_repair`."""
        return self._invoke(
            task_name="repair",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=self.decoding.max_new_tokens_repair,
        )


# ---------------------------------------------------------------------------
# Shared InitialGenCache & Candidate Pool Ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CachedInitialGen:
    """Cached initial `G` output (including failed calls) reused across matched E/S arms."""

    sample_id: str
    call: ModelCallResult
    parsed_actions: Optional[List[str]]
    source_condition: str


class InitialGenCache:
    """Share identical initial G calls (INCLUDING failures) across all E2E arms."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[str, str, str, str, str], CachedInitialGen] = {}

    @staticmethod
    def _key(sample_id: str, runner: ModelRunner, prompt: RenderedPrompt) -> Tuple[str, str, str, str, str]:
        return (sample_id, runner.model_id, runner.checkpoint_hash, runner.config_hash, prompt.prompt_hash)

    def get(self, sample_id: str, runner: ModelRunner, prompt: RenderedPrompt) -> Optional[CachedInitialGen]:
        """Look up a previously cached initial `G` call keyed by `(sample_id, model, ckpt, cfg, prompt)`."""
        return self._store.get(self._key(sample_id, runner, prompt))

    def put(self, entry: CachedInitialGen, runner: ModelRunner, prompt: RenderedPrompt) -> None:
        """Store an initial `G` call (success or error) so matched E/S arms share identical starting plans."""
        self._store[self._key(entry.sample_id, runner, prompt)] = entry


def rank_candidate_pool(
    candidates: Sequence[Tuple[str, List[str], ExecutionResult]],
    task: TaskView,
) -> Tuple[str, List[str], ExecutionResult]:
    """Deterministic E-side ranking: valid > feasible > min_dist_to_goal > fixed_order."""
    if not candidates:
        raise ContractError("rank_candidate_pool requires at least one candidate.")
    best_idx = min(
        range(len(candidates)),
        key=lambda i: (
            0 if candidates[i][2].valid else 1,
            0 if candidates[i][2].feasible else 1,
            manhattan_distance(candidates[i][2].last_safe_position, task.goal),
            i,
        ),
    )
    return candidates[best_idx]


def _parse_plan_for_mode(raw_text: str, interleaved_plan_cot: bool) -> List[str]:
    if interleaved_plan_cot:
        acts, _ = parse_interleaved_plan(raw_text)
        return acts
    return parse_plan(raw_text)


def _device_bucket_for_runner(runner: ModelRunner) -> str:
    dev = getattr(runner, "device", None)
    if dev is not None and getattr(dev, "type", "cpu") == "cuda":
        return "gpu_4060ti"
    return "cpu"


def _log_model_call(
    ledger: Optional[CostLedger],
    *,
    call: ModelCallResult,
    device_bucket: str,
    phase: str,
    condition: str,
    sample_id: str,
    cache_hit: bool = False,
    shared_source_condition: Optional[str] = None,
) -> None:
    if ledger is None:
        return
    ledger.add(
        CostRecord(
            call_id=call.request_id,
            device_bucket=device_bucket,
            phase=phase,
            condition=condition,
            sample_id=sample_id,
            shared_source_condition=shared_source_condition,
            cache_hit=cache_hit,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            wall_ms=call.latency_ms,
            model_calls=1,
            metadata={
                "model_id": call.model_id,
                "checkpoint_hash": call.checkpoint_hash,
                "config_hash": call.config_hash,
                "finish_reason": call.finish_reason,
                "status": call.status,
            },
        )
    )


def _log_exec_call(
    ledger: Optional[CostLedger],
    *,
    call_id: str,
    condition: str,
    sample_id: str,
    online: bool,
    wall_ms: float = 0.0,
) -> None:
    if ledger is None:
        return
    ledger.add(
        CostRecord(
            call_id=call_id,
            device_bucket="cpu",
            phase="eval" if online else "eval_offline",
            condition=condition,
            sample_id=sample_id,
            wall_ms=wall_ms,
            executor_calls_online=1 if online else 0,
            executor_calls_offline=0 if online else 1,
        )
    )


# ---------------------------------------------------------------------------
# Unified Evaluation Panels: Verify, Generate, Controlled Repair, End-to-End
# ---------------------------------------------------------------------------


def run_verify_panel(
    *,
    bundle: SplitBundle,
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    condition: str,
    cot_style: Optional[str] = None,
    numbered_actions: bool = False,
    ledger: Optional[CostLedger] = None,
    output_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Run independent verification strictly inside `forbid_online_executor()`."""
    dev_bucket = _device_bucket_for_runner(runner)
    preds: List[Dict[str, Any]] = []
    with forbid_online_executor("Independent verification must never call online executor"):
        for srow in bundle.samples_by_task["verify"]:
            sid = srow["sample_id"]
            tv = bundle.tasks_by_hash[srow["task_hash"]]
            cand = srow["candidate_actions"]
            prompt = prompt_builder.render_verify(
                tv, cand, cot_style=cot_style, numbered_actions=numbered_actions
            )
            call = runner.verify(
                prompt, request_id=f"{condition}:{sid}:ver", candidate_length=len(cand), cot_style=cot_style
            )
            _log_model_call(ledger, call=call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sid)
            parsed_dict: Dict[str, Any] = {}
            if call.status == "ok" and call.raw_text is not None:
                if cot_style is not None:
                    p = parse_cot_verdict(call.raw_text, len(cand), style=cot_style, public_start=tv.start, candidate_actions=cand)
                    parsed_dict = {
                        "parse_ok": p.parse_ok,
                        "strict_parse_ok": p.strict_parse_ok,
                        "valid": p.valid,
                        "step": p.step,
                        "reason": p.reason,
                        "trace_verdict_consistent": p.trace_verdict_consistent,
                        "consistency_error": p.consistency_error,
                    }
                else:
                    p2 = parse_verdict(call.raw_text, len(cand))
                    parsed_dict = {
                        "parse_ok": p2.parse_ok,
                        "valid": p2.valid,
                        "step": p2.step,
                        "reason": p2.reason,
                        "parse_error_code": p2.parse_error_code,
                    }
            preds.append(
                {
                    "sample_id": sid,
                    "condition": condition,
                    "status": call.status,
                    "error_code": call.error_code,
                    "finish_reason": call.finish_reason,
                    "request_id": call.request_id,
                    "raw_text": call.raw_text,
                    "parsed": parsed_dict,
                }
            )
    if output_path is not None:
        write_jsonl(assert_safe_output_path(output_path), preds)
    return preds


def run_generate_panel(
    *,
    bundle: SplitBundle,
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    condition: str,
    interleaved_plan_cot: bool = False,
    gen_cache: Optional[InitialGenCache] = None,
    ledger: Optional[CostLedger] = None,
    output_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Run direct generation `G`, populate `InitialGenCache` (including failures), and score offline."""
    dev_bucket = _device_bucket_for_runner(runner)
    preds: List[Dict[str, Any]] = []
    for srow in bundle.samples_by_task["generate"]:
        sid = srow["sample_id"]
        tv = bundle.tasks_by_hash[srow["task_hash"]]
        prompt = prompt_builder.render_generate(tv, interleaved_cot=interleaved_plan_cot)

        cached = gen_cache.get(sid, runner, prompt) if gen_cache is not None else None
        if cached is not None:
            call = cached.call
            acts = cached.parsed_actions
            _log_model_call(
                ledger, call=call, device_bucket=dev_bucket, phase="eval", condition=condition,
                sample_id=sid, cache_hit=True, shared_source_condition=cached.source_condition,
            )
        else:
            with forbid_online_executor("Direct generation G must never call online executor"):
                call = runner.generate(prompt, request_id=f"{condition}:{sid}:gen")
            acts = _parse_plan_for_mode(call.raw_text, interleaved_plan_cot) if (call.status == "ok" and call.raw_text is not None) else None
            _log_model_call(ledger, call=call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sid)
            if gen_cache is not None:
                gen_cache.put(CachedInitialGen(sid, call, acts, condition), runner, prompt)

        final_exec: Optional[ExecutionResult] = None
        if acts is not None:
            t0 = time.perf_counter()
            final_exec = execute(tv, acts)
            _log_exec_call(ledger, call_id=f"{condition}:{sid}:eval_g", condition=condition, sample_id=sid, online=False, wall_ms=(time.perf_counter() - t0) * 1000.0)

        preds.append(
            {
                "sample_id": sid,
                "condition": condition,
                "status": call.status,
                "error_code": call.error_code,
                "finish_reason": call.finish_reason,
                "raw_text": call.raw_text,
                "final_actions": acts,
                "final_execution": None if final_exec is None else final_exec.to_dict(),
            }
        )
    if output_path is not None:
        write_jsonl(assert_safe_output_path(output_path), preds)
    return preds


def _invoke_repair_arm(
    *,
    runner: ModelRunner,
    prompt: RenderedPrompt,
    request_id: str,
    arm_mode: str,
    hard_bans: Sequence[TabuEdge],
    soft_penalties: Mapping[TabuEdge, float],
    soft_lambda: float,
) -> Tuple[ModelCallResult, Dict[str, Any]]:
    if arm_mode in ("greedy", "s_greedy"):
        return runner.repair(prompt, request_id=request_id), {"hard_ban_count": 0, "cpat_infeasible": False}
    if not isinstance(runner, HFModelRunner):
        return runner.repair(prompt, request_id=request_id), {"hard_ban_count": len(hard_bans), "cpat_infeasible": False}
    if arm_mode in ("grammar", "s_grammar"):
        return invoke_repair_with_cpat(runner, prompt=prompt, request_id=request_id, hard_bans=(), soft_lambda=0.0)
    if arm_mode in ("wholepath_ban", "cpat"):
        return invoke_repair_with_cpat(runner, prompt=prompt, request_id=request_id, hard_bans=hard_bans, soft_lambda=0.0)
    if arm_mode == "s_soft_tabu":
        # S+ hard bans are ALWAYS strictly empty!
        return invoke_repair_with_cpat(
            runner, prompt=prompt, request_id=request_id, hard_bans=(),
            soft_penalties=soft_penalties, soft_lambda=soft_lambda,
        )
    raise ContractError(f"Unsupported arm_mode: {arm_mode!r}")


def _run_iterative_gvr_one(
    *,
    sample_id: str,
    task: TaskView,
    initial_actions: List[str],
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    condition: str,
    mode: str,  # "E" | "S"
    arm_mode: str,  # E: greedy/grammar/wholepath_ban/cpat ; S: s_greedy/s_grammar/s_soft_tabu
    max_rounds: int,
    cot_style: Optional[str],
    use_state_template: bool,
    feedback_format: str,
    numbered_actions: bool,
    include_delta_to_goal: bool,
    interleaved_plan_cot: bool,
    fallback_pool: str,  # "none" | "r1_r2" | "g_r1_r2"
    soft_lambda: float,
    ledger: Optional[CostLedger],
) -> Dict[str, Any]:
    """Run K<=max_rounds iterative repair for one sample with strict S/E separation."""
    dev_bucket = _device_bucket_for_runner(runner)
    rounds_log: List[Dict[str, Any]] = []
    coords_fallback_any = False

    if mode == "S":
        if fallback_pool != "none":
            raise ContractError("S/S+ branches MUST NOT use real-feasibility fallback_pool.")
        cur_actions = list(initial_actions)
        soft_penalties: Dict[TabuEdge, float] = {}
        stop_reason = "max_rounds_reached"

        with forbid_online_executor("S/S+ iterative loop must never call online executor"):
            for r_idx in range(1, max_rounds + 1):
                vp = prompt_builder.render_verify(
                    task, cur_actions, cot_style=cot_style, numbered_actions=numbered_actions
                )
                v_call = runner.verify(
                    vp, request_id=f"{condition}:{sample_id}:r{r_idx}:ver",
                    candidate_length=len(cur_actions), cot_style=cot_style,
                )
                _log_model_call(ledger, call=v_call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sample_id)
                if v_call.status != "ok" or v_call.raw_text is None:
                    stop_reason = "verify_inference_error"
                    rounds_log.append({"round": r_idx, "input_actions": list(cur_actions), "stop": stop_reason})
                    break

                if cot_style is not None:
                    parsed: Any = parse_cot_verdict(
                        v_call.raw_text, len(cur_actions), style=cot_style, public_start=task.start, candidate_actions=cur_actions
                    )
                    gate_ok = bool(parsed.trace_verdict_consistent)
                else:
                    parsed = parse_verdict(v_call.raw_text, len(cur_actions))
                    gate_ok = False

                if not parsed.parse_ok:
                    stop_reason = "verify_parse_error"
                    rounds_log.append({"round": r_idx, "input_actions": list(cur_actions), "verify_raw": v_call.raw_text, "stop": stop_reason})
                    break
                if parsed.valid is True:
                    stop_reason = "predicted_valid_early_stop"
                    rounds_log.append({"round": r_idx, "input_actions": list(cur_actions), "verify_raw": v_call.raw_text, "stop": stop_reason})
                    break

                fb = extract_self_feedback(
                    parsed, cur_actions, format_name=feedback_format,
                    public_goal=task.goal, include_delta_to_goal=(include_delta_to_goal and use_state_template),
                )
                if feedback_format == "state" and not fb.coords_usable:
                    coords_fallback_any = True

                # Only gate-passed self-diagnoses may add soft penalties (hard_bans always empty!)
                if arm_mode == "s_soft_tabu" and gate_ok:
                    edge = extract_cpat_tabu_edge(cur_actions, fb)
                    if edge is not None:
                        soft_penalties[edge] = soft_penalties.get(edge, 0.0) + 1.0

                rp = prompt_builder.render_repair(
                    task, cur_actions, fb, use_state_template=use_state_template,
                    numbered_actions=numbered_actions, interleaved_cot=interleaved_plan_cot,
                )
                r_call, telem = _invoke_repair_arm(
                    runner=runner, prompt=rp, request_id=f"{condition}:{sample_id}:r{r_idx}:rep",
                    arm_mode=arm_mode, hard_bans=(), soft_penalties=soft_penalties, soft_lambda=soft_lambda,
                )
                _log_model_call(ledger, call=r_call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sample_id)

                prev_actions = list(cur_actions)
                if r_call.status == "ok" and r_call.raw_text is not None:
                    cur_actions = _parse_plan_for_mode(r_call.raw_text, interleaved_plan_cot)
                rounds_log.append(
                    {
                        "round": r_idx,
                        "input_actions": prev_actions,
                        "verify_raw": v_call.raw_text,
                        "feedback": fb.to_dict(),
                        "repair_raw": r_call.raw_text,
                        "output_actions": list(cur_actions),
                        "next_round_input": list(cur_actions),
                        "telemetry": telem,
                    }
                )

        # Offline final evaluation strictly outside forbid_online_executor()
        t0 = time.perf_counter()
        final_exec = execute(task, cur_actions)
        _log_exec_call(ledger, call_id=f"{condition}:{sample_id}:eval_final", condition=condition, sample_id=sample_id, online=False, wall_ms=(time.perf_counter() - t0) * 1000.0)
        return {
            "sample_id": sample_id,
            "condition": condition,
            "status": "ok",
            "error_code": None,
            "initial_actions": list(initial_actions),
            "final_actions": list(cur_actions),
            "final_returned_route": list(cur_actions),
            "final_execution": final_exec.to_dict(),
            "stop_reason": stop_reason,
            "coords_fallback": coords_fallback_any,
            "candidate_pool_mode": "none",
            "rounds": rounds_log,
        }

    # --- Executor-guided E / E+ branch ---
    cur_actions = list(initial_actions)
    t0 = time.perf_counter()
    cur_exec = execute(task, cur_actions)
    _log_exec_call(ledger, call_id=f"{condition}:{sample_id}:r0:exec", condition=condition, sample_id=sample_id, online=True, wall_ms=(time.perf_counter() - t0) * 1000.0)

    pool_entries: List[Tuple[str, List[str], ExecutionResult]] = []
    if fallback_pool == "g_r1_r2":
        pool_entries.append(("G", list(cur_actions), cur_exec))

    hard_bans: List[TabuEdge] = []
    hard_ban_set: Set[TabuEdge] = set()
    stop_reason = "max_rounds_reached"

    for r_idx in range(1, max_rounds + 1):
        if cur_exec.valid:
            stop_reason = "executor_valid_early_stop"
            break

        fb = build_executor_feedback(
            cur_exec, format_name=feedback_format,
            public_goal=task.goal, include_delta_to_goal=(include_delta_to_goal and use_state_template),
        )
        new_edge: Optional[TabuEdge] = None
        if arm_mode == "cpat":
            new_edge = extract_cpat_tabu_edge(cur_actions, fb)
        elif arm_mode == "wholepath_ban":
            new_edge = extract_whole_path_ban_edge(cur_actions)
        if new_edge is not None and new_edge not in hard_ban_set:
            hard_ban_set.add(new_edge)
            hard_bans.append(new_edge)

        rp = prompt_builder.render_repair(
            task, cur_actions, fb, use_state_template=use_state_template,
            numbered_actions=numbered_actions, interleaved_cot=interleaved_plan_cot,
        )
        r_call, telem = _invoke_repair_arm(
            runner=runner, prompt=rp, request_id=f"{condition}:{sample_id}:r{r_idx}:rep",
            arm_mode=arm_mode, hard_bans=hard_bans, soft_penalties={}, soft_lambda=0.0,
        )
        _log_model_call(ledger, call=r_call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sample_id)

        prev_actions = list(cur_actions)
        if r_call.status == "ok" and r_call.raw_text is not None:
            out_actions = _parse_plan_for_mode(r_call.raw_text, interleaved_plan_cot)
            t1 = time.perf_counter()
            out_exec = execute(task, out_actions)
            _log_exec_call(ledger, call_id=f"{condition}:{sample_id}:r{r_idx}:exec", condition=condition, sample_id=sample_id, online=True, wall_ms=(time.perf_counter() - t1) * 1000.0)
        else:
            # Infeasible CPAT or inference error cleanly preserves prior candidate
            out_actions = list(prev_actions)
            out_exec = cur_exec

        if fallback_pool in ("r1_r2", "g_r1_r2"):
            pool_entries.append((f"R{r_idx}", list(out_actions), out_exec))

        cur_actions, cur_exec = out_actions, out_exec
        rounds_log.append(
            {
                "round": r_idx,
                "input_actions": prev_actions,
                "feedback": fb.to_dict(),
                "new_tabu_edge": None if new_edge is None else new_edge.to_dict(),
                "repair_raw": r_call.raw_text,
                "output_actions": list(out_actions),
                "output_execution": out_exec.to_dict(),
                "next_round_input": list(cur_actions),
                "telemetry": telem,
            }
        )
        if cur_exec.valid:
            stop_reason = "executor_valid_early_stop"
            break

    if fallback_pool in ("r1_r2", "g_r1_r2") and pool_entries:
        chosen_tag, chosen_acts, chosen_exec = rank_candidate_pool(pool_entries, task)
    else:
        chosen_tag, chosen_acts, chosen_exec = ("final", list(cur_actions), cur_exec)

    return {
        "sample_id": sample_id,
        "condition": condition,
        "status": "ok",
        "error_code": None,
        "initial_actions": list(initial_actions),
        "final_actions": list(chosen_acts),
        "final_returned_route": list(chosen_acts),
        "selected_pool_tag": chosen_tag,
        "candidate_pool_mode": fallback_pool,
        "final_execution": chosen_exec.to_dict(),
        "stop_reason": stop_reason,
        "coords_fallback": False,
        "rounds": rounds_log,
    }


def run_controlled_repair_panel(
    *,
    bundle: SplitBundle,
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    condition: str,
    mode: str,
    arm_mode: str = "greedy",
    max_rounds: int = 2,
    cot_style: Optional[str] = None,
    use_state_template: bool = False,
    feedback_format: str = "basic",
    numbered_actions: bool = False,
    include_delta_to_goal: bool = False,
    interleaved_plan_cot: bool = False,
    fallback_pool: str = "none",
    soft_lambda: float = 4.0,
    ledger: Optional[CostLedger] = None,
    output_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Run controlled repair on pre-corrupted invalid candidates (`N=70`) for either Arm E or Arm S."""
    preds: List[Dict[str, Any]] = []
    for srow in bundle.samples_by_task["repair"]:
        sid = srow["sample_id"]
        tv = bundle.tasks_by_hash[srow["task_hash"]]
        rec = _run_iterative_gvr_one(
            sample_id=sid, task=tv, initial_actions=list(srow["candidate_actions"]),
            runner=runner, prompt_builder=prompt_builder, condition=condition,
            mode=mode, arm_mode=arm_mode, max_rounds=max_rounds, cot_style=cot_style,
            use_state_template=use_state_template, feedback_format=feedback_format,
            numbered_actions=numbered_actions, include_delta_to_goal=include_delta_to_goal,
            interleaved_plan_cot=interleaved_plan_cot, fallback_pool=fallback_pool,
            soft_lambda=soft_lambda, ledger=ledger,
        )
        preds.append(rec)
    if output_path is not None:
        write_jsonl(assert_safe_output_path(output_path), preds)
    return preds


def run_end_to_end_panel(
    *,
    bundle: SplitBundle,
    runner: ModelRunner,
    prompt_builder: PromptBuilder,
    condition: str,
    mode: str,
    arm_mode: str = "greedy",
    max_rounds: int = 2,
    cot_style: Optional[str] = None,
    use_state_template: bool = False,
    feedback_format: str = "basic",
    numbered_actions: bool = False,
    include_delta_to_goal: bool = False,
    interleaved_plan_cot: bool = False,
    fallback_pool: str = "none",
    soft_lambda: float = 4.0,
    gen_cache: Optional[InitialGenCache] = None,
    ledger: Optional[CostLedger] = None,
    output_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Run E2E Generate -> Verify -> Repair sharing exact initial G via `InitialGenCache`."""
    dev_bucket = _device_bucket_for_runner(runner)
    preds: List[Dict[str, Any]] = []
    for srow in bundle.samples_by_task["generate"]:
        sid = srow["sample_id"]
        tv = bundle.tasks_by_hash[srow["task_hash"]]
        g_prompt = prompt_builder.render_generate(tv, interleaved_cot=interleaved_plan_cot)

        cached = gen_cache.get(sid, runner, g_prompt) if gen_cache is not None else None
        if cached is not None:
            g_call = cached.call
            init_acts = cached.parsed_actions
            _log_model_call(
                ledger, call=g_call, device_bucket=dev_bucket, phase="eval", condition=condition,
                sample_id=sid, cache_hit=True, shared_source_condition=cached.source_condition,
            )
        else:
            with forbid_online_executor("E2E initial G must never call online executor"):
                g_call = runner.generate(g_prompt, request_id=f"{condition}:{sid}:gen")
            init_acts = _parse_plan_for_mode(g_call.raw_text, interleaved_plan_cot) if (g_call.status == "ok" and g_call.raw_text is not None) else None
            _log_model_call(ledger, call=g_call, device_bucket=dev_bucket, phase="eval", condition=condition, sample_id=sid)
            if gen_cache is not None:
                gen_cache.put(CachedInitialGen(sid, g_call, init_acts, condition), runner, g_prompt)

        if init_acts is None:
            preds.append(
                {
                    "sample_id": sid,
                    "condition": condition,
                    "status": "error",
                    "error_code": g_call.error_code or "initial_gen_error",
                    "initial_actions": None,
                    "final_actions": None,
                    "final_returned_route": None,
                    "final_execution": None,
                    "rounds": [],
                }
            )
            continue

        rec = _run_iterative_gvr_one(
            sample_id=sid, task=tv, initial_actions=init_acts,
            runner=runner, prompt_builder=prompt_builder, condition=condition,
            mode=mode, arm_mode=arm_mode, max_rounds=max_rounds, cot_style=cot_style,
            use_state_template=use_state_template, feedback_format=feedback_format,
            numbered_actions=numbered_actions, include_delta_to_goal=include_delta_to_goal,
            interleaved_plan_cot=interleaved_plan_cot, fallback_pool=fallback_pool,
            soft_lambda=soft_lambda, ledger=ledger,
        )
        preds.append(rec)
    if output_path is not None:
        write_jsonl(assert_safe_output_path(output_path), preds)
    return preds
