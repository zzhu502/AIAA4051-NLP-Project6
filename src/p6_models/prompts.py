"""Whitelist-enforced prompt builder and inference-identical training-pair exporter.

Pure Python stdlib (zero third-party imports). Supports numbered actions, Indexed ST-CoT
verification, state-conditioned repair with synced-null `delta_to_goal`, and optional
interleaved state-action targets for Generate/Repair probes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Set

from p6_core.executor import (
    ContractError,
    DatasetError,
    ExecutionResult,
    Feedback,
    TaskView,
    VALID_STCOT_STYLES,
    classify_rf_stratum,
    file_sha256,
    sha256_canon,
    validate_task,
)
from p6_core.parser import (
    assert_feedback_whitelist,
    build_executor_feedback,
    format_candidate_actions,
    format_interleaved_plan_target,
    format_stcot_target,
    format_verdict,
    select_coord_null_sample_ids,
)

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

FORBIDDEN_MODEL_INPUT_KEYS = frozenset(
    {
        "reference_actions",
        "shortest_length",
        "gold_execution",
        "target_text",
        "perturbations",
        "edit_log",
        "candidate_kind",
        "split",
        "env_hash",
        "task_hash",
        "candidate_id",
        "source_refs",
    }
)


@dataclass(frozen=True)
class RenderedPrompt:
    """Immutable rendered prompt bundle carrying cryptographic prompt and template hashes."""

    task: str
    text: str
    prompt_hash: str
    template_bundle_hash: str
    options: Mapping[str, Any]


def assert_public_input_only(payload: Mapping[str, Any]) -> None:
    """Reject any model-input dictionary that contains forbidden gold-label or split-metadata keys."""
    leaked = FORBIDDEN_MODEL_INPUT_KEYS.intersection(payload.keys())
    if leaked:
        raise ContractError(f"Forbidden private/metadata keys passed to model input: {sorted(leaked)}")


def precheck_token_length(
    prompt_text: str,
    *,
    tokenizer_len_fn: Callable[[str], int],
    max_input_tokens: int,
    context_label: str = "input",
) -> int:
    """Assert `prompt_text` fits within `max_input_tokens` so silent truncation never occurs."""
    n_tokens = int(tokenizer_len_fn(prompt_text))
    if n_tokens > max_input_tokens:
        raise ContractError(
            f"Silent truncation forbidden: {context_label} has {n_tokens} tokens > max_input_tokens={max_input_tokens}."
        )
    return n_tokens


class PromptBuilder:
    """Single source of truth for identical train/inference prompt rendering."""

    def __init__(self, prompts_dir: Path | str = DEFAULT_PROMPTS_DIR) -> None:
        """Load `grid.txt` and `tasks.json` templates and compute `template_bundle_hash`."""
        self.prompts_dir = Path(prompts_dir)
        grid_path = self.prompts_dir / "grid.txt"
        tasks_path = self.prompts_dir / "tasks.json"
        for p in (grid_path, tasks_path):
            if not p.is_file():
                raise ContractError(f"Missing required prompt template file: {p}")

        self.grid_template: str = grid_path.read_text(encoding="utf-8")
        self.task_templates: Dict[str, str] = json.loads(tasks_path.read_text(encoding="utf-8"))
        self.template_file_hashes: Dict[str, str] = {
            "grid.txt": file_sha256(grid_path),
            "tasks.json": file_sha256(tasks_path),
        }
        self.template_bundle_hash: str = sha256_canon(self.template_file_hashes)

    def render_grid(self, task: TaskView) -> str:
        """Render the public 0-based `[row,col]` grid description (size, start, goal, obstacles)."""
        validate_task(task)
        obs = task.obstacles()
        obs_str = ", ".join(f"[{r},{c}]" for r, c in obs) if obs else "none"
        return self.grid_template.format(
            height=task.height,
            width=task.width,
            start_row=task.start[0],
            start_col=task.start[1],
            goal_row=task.goal[0],
            goal_col=task.goal[1],
            obstacles=obs_str,
        )

    def _hash(self, task: str, text: str, options: Mapping[str, Any]) -> str:
        """Compute canonical SHA-256 digest binding template bundle, options, and rendered text."""
        return sha256_canon(
            {
                "template_bundle_hash": self.template_bundle_hash,
                "task": task,
                "options": dict(options),
                "text": text,
            }
        )

    def render_generate(self, task: TaskView, *, interleaved_cot: bool = False) -> RenderedPrompt:
        """Render the `[GEN]` prompt for direct plan generation."""
        grid_text = self.render_grid(task)
        key = "generate_interleaved" if interleaved_cot else "generate"
        text = self.task_templates[key].format(grid_text=grid_text)
        opts = {"mode": "generate", "interleaved_cot": bool(interleaved_cot)}
        return RenderedPrompt("generate", text, self._hash("generate", text, opts), self.template_bundle_hash, opts)

    def render_verify(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        *,
        cot_style: Optional[str] = None,
        numbered_actions: bool = False,
    ) -> RenderedPrompt:
        """Render the `[VER]` or Indexed ST-CoT `[VER-COT]` prompt for plan verification."""
        if cot_style is not None and cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Invalid cot_style {cot_style!r}; expected None or {VALID_STCOT_STYLES}")
        grid_text = self.render_grid(task)
        cand_text = format_candidate_actions(candidate_actions, numbered=numbered_actions)
        key = "verify" if cot_style is None else "verify_indexed"
        text = self.task_templates[key].format(grid_text=grid_text, candidate_text=cand_text)
        opts = {"mode": "verify", "cot_style": cot_style, "numbered_actions": bool(numbered_actions)}
        return RenderedPrompt("verify", text, self._hash("verify", text, opts), self.template_bundle_hash, opts)

    def render_repair(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        *,
        use_state_template: bool = False,
        numbered_actions: bool = False,
        interleaved_cot: bool = False,
    ) -> RenderedPrompt:
        """Render the `[REP]` or state-conditioned `[REP-STATE]` prompt after feedback whitelist validation."""
        assert_feedback_whitelist(feedback.to_dict())
        grid_text = self.render_grid(task)
        cand_text = format_candidate_actions(candidate_actions, numbered=numbered_actions)
        if interleaved_cot and use_state_template:
            key = "repair_state_interleaved"
        elif use_state_template:
            key = "repair_state"
        else:
            key = "repair"
        text = self.task_templates[key].format(
            grid_text=grid_text,
            candidate_text=cand_text,
            feedback_text=feedback.text,
        )
        opts = {
            "mode": "repair",
            "use_state_template": bool(use_state_template),
            "feedback_format": feedback.format,
            "numbered_actions": bool(numbered_actions),
            "interleaved_cot": bool(interleaved_cot),
        }
        return RenderedPrompt("repair", text, self._hash("repair", text, opts), self.template_bundle_hash, opts)

    def export_training_example(
        self,
        *,
        sample_record: Mapping[str, Any],
        target_record: Mapping[str, Any],
        task: TaskView,
        verify_cot_style: Optional[str] = None,
        repair_use_state: bool = False,
        numbered_actions: bool = False,
        include_delta_to_goal: bool = False,
        interleaved_plan_cot: bool = False,
        coord_null_ids: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Build one `(input_text, target_text)` supervised training record identical to inference prompts."""
        sid = sample_record["sample_id"]
        task_name = sample_record["task"]

        if task_name == "generate":
            rendered = self.render_generate(task, interleaved_cot=interleaved_plan_cot)
            ref_acts = target_record["reference_actions"]
            target_text = (
                format_interleaved_plan_target(task.start, ref_acts, goal=task.goal)
                if interleaved_plan_cot
                else " ".join(ref_acts)
            )
            rf_stratum = classify_rf_stratum(task, int(target_record["shortest_length"]))
            return {
                "sample_id": sid,
                "task": "generate",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": None,
                "rf_stratum": rf_stratum,
                "gold_reason": None,
            }

        cand_actions = sample_record["candidate_actions"]
        if cand_actions is None:
            raise DatasetError(f"{task_name} sample {sid} missing candidate_actions.")
        gold_exec = ExecutionResult.from_dict(target_record["gold_execution"])

        if task_name == "verify":
            rendered = self.render_verify(
                task, cand_actions, cot_style=verify_cot_style, numbered_actions=numbered_actions
            )
            target_text = (
                format_verdict(gold_exec.valid, gold_exec.step, gold_exec.reason)
                if verify_cot_style is None
                else format_stcot_target(gold_exec, style=verify_cot_style)
            )
            return {
                "sample_id": sid,
                "task": "verify",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": None,
                "rf_stratum": None,
                "gold_reason": gold_exec.reason,
            }

        if task_name == "repair":
            if gold_exec.valid:
                raise DatasetError(f"Repair training sample {sid} must be invalid.")
            if repair_use_state:
                is_masked = coord_null_ids is not None and sid in coord_null_ids
                fb_fmt = "state_null" if is_masked else "state"
            else:
                fb_fmt = "basic"
            fb = build_executor_feedback(
                gold_exec,
                format_name=fb_fmt,
                public_goal=task.goal,
                include_delta_to_goal=(include_delta_to_goal and repair_use_state),
            )
            rendered = self.render_repair(
                task,
                cand_actions,
                fb,
                use_state_template=repair_use_state,
                numbered_actions=numbered_actions,
                interleaved_cot=interleaved_plan_cot,
            )
            ref_acts = target_record["reference_actions"]
            target_text = (
                format_interleaved_plan_target(task.start, ref_acts, goal=task.goal)
                if (interleaved_plan_cot and repair_use_state)
                else " ".join(ref_acts)
            )
            return {
                "sample_id": sid,
                "task": "repair",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": fb_fmt,
                "rf_stratum": None,
                "gold_reason": gold_exec.reason,
            }

        raise DatasetError(f"Unknown task {task_name!r} for sample {sid!r}")

    def build_repair_coord_null_mask(
        self,
        repair_samples: Sequence[Mapping[str, Any]],
        targets_by_id: Mapping[str, Mapping[str, Any]],
        *,
        ratio: float = 0.15,
        base_seed: int = 405106,
    ) -> Set[str]:
        """Select a deterministic reason-stratified subset (default 15%) of Repair IDs for coordinate nulling."""
        reason_by_id = {
            s["sample_id"]: targets_by_id[s["sample_id"]]["gold_execution"]["reason"]
            for s in repair_samples
        }
        return select_coord_null_sample_ids(reason_by_id, ratio=ratio, base_seed=base_seed)
