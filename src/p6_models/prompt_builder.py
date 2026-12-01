"""Versioned whitelist-enforced prompt builder and training-pair exporter (v2.2).

Pure Python stdlib (zero third-party dependencies).
Guarantees:
- Identical prompt rendering between training export and inference.
- Strict input whitelist: raises ContractError if private ground-truth or metadata
  fields are ever passed into model-visible rendering.
- Deterministic `prompt_hash` covering templates, task type, and formatting flags.
- Non-silent length precheck hook (`precheck_token_length`) for GPU tokenizers on WSL2 RTX 4060 Ti.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from p6_core.errors import ContractError, DatasetError
from p6_core.executor import validate_task
from p6_core.hashing import file_sha256, sha256_canon
from p6_core.parser import (
    assert_feedback_whitelist,
    build_executor_feedback,
    format_candidate_actions,
    format_stcot_target,
    format_verdict,
    select_coord_null_sample_ids,
)
from p6_core.types import (
    ExecutionResult,
    Feedback,
    TaskView,
    VALID_STCOT_STYLES,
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
    """Rendered prompt text paired with deterministic content & template hashes."""

    task: str
    text: str
    prompt_hash: str
    template_bundle_hash: str
    options: Mapping[str, Any]


def assert_public_input_only(payload: Mapping[str, Any]) -> None:
    """Reject any model-input dict containing private ground-truth or audit keys."""
    leaked = FORBIDDEN_MODEL_INPUT_KEYS.intersection(payload.keys())
    if leaked:
        raise ContractError(
            f"Forbidden private/metadata keys passed to model input: {sorted(leaked)}"
        )


def precheck_token_length(
    prompt_text: str,
    *,
    tokenizer_len_fn: Callable[[str], int],
    max_input_tokens: int,
    context_label: str = "input",
) -> int:
    """Precheck serialized token length including special tokens; never silently truncate."""
    n_tokens = int(tokenizer_len_fn(prompt_text))
    if n_tokens > max_input_tokens:
        raise ContractError(
            f"Silent truncation forbidden: {context_label} has {n_tokens} tokens "
            f"> max_input_tokens={max_input_tokens}."
        )
    return n_tokens


class PromptBuilder:
    """Single source of truth for v2.2 grid, generate, verify, ST-CoT, and repair prompts."""

    def __init__(self, prompts_dir: Path | str = DEFAULT_PROMPTS_DIR) -> None:
        self.prompts_dir = Path(prompts_dir)
        grid_path = self.prompts_dir / "grid_v2.txt"
        basic_path = self.prompts_dir / "tasks_basic_v2.json"
        stcot_path = self.prompts_dir / "tasks_stcot_v2.json"

        for p in (grid_path, basic_path, stcot_path):
            if not p.is_file():
                raise ContractError(f"Missing required prompt template file: {p}")

        self.grid_template: str = grid_path.read_text(encoding="utf-8")
        self.basic_templates: Dict[str, str] = json.loads(
            basic_path.read_text(encoding="utf-8")
        )
        self.stcot_templates: Dict[str, str] = json.loads(
            stcot_path.read_text(encoding="utf-8")
        )
        self.template_file_hashes: Dict[str, str] = {
            "grid_v2.txt": file_sha256(grid_path),
            "tasks_basic_v2.json": file_sha256(basic_path),
            "tasks_stcot_v2.json": file_sha256(stcot_path),
        }
        self.template_bundle_hash: str = sha256_canon(self.template_file_hashes)

    def render_grid(self, task: TaskView) -> str:
        """Render canonical 0-based grid description strictly from TaskView."""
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

    def _compute_prompt_hash(self, task: str, text: str, options: Mapping[str, Any]) -> str:
        return sha256_canon(
            {
                "template_bundle_hash": self.template_bundle_hash,
                "task": task,
                "options": dict(options),
                "text": text,
            }
        )

    def render_generate(self, task: TaskView) -> RenderedPrompt:
        """Render plan generation prompt from public TaskView only."""
        grid_text = self.render_grid(task)
        text = self.basic_templates["generate"].format(grid_text=grid_text)
        opts: Dict[str, Any] = {"mode": "generate"}
        return RenderedPrompt(
            task="generate",
            text=text,
            prompt_hash=self._compute_prompt_hash("generate", text, opts),
            template_bundle_hash=self.template_bundle_hash,
            options=opts,
        )

    def render_verify(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        *,
        cot_style: Optional[str] = None,
        numbered_actions: bool = False,
    ) -> RenderedPrompt:
        """Render plan verification prompt (direct basic or ST-CoT indexed/compact)."""
        if cot_style is not None and cot_style not in VALID_STCOT_STYLES:
            raise ContractError(
                f"Invalid cot_style {cot_style!r}; expected None or {VALID_STCOT_STYLES}"
            )
        grid_text = self.render_grid(task)
        cand_text = format_candidate_actions(candidate_actions, numbered=numbered_actions)
        if cot_style is None:
            tmpl = self.basic_templates["verify"]
        elif cot_style == "indexed":
            tmpl = self.stcot_templates["verify_indexed"]
        else:
            tmpl = self.stcot_templates["verify_compact"]

        text = tmpl.format(grid_text=grid_text, candidate_text=cand_text)
        opts: Dict[str, Any] = {
            "mode": "verify",
            "cot_style": cot_style,
            "numbered_actions": bool(numbered_actions),
        }
        return RenderedPrompt(
            task="verify",
            text=text,
            prompt_hash=self._compute_prompt_hash("verify", text, opts),
            template_bundle_hash=self.template_bundle_hash,
            options=opts,
        )

    def render_repair(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        *,
        use_state_template: bool = False,
        numbered_actions: bool = False,
    ) -> RenderedPrompt:
        """Render plan repair prompt from public TaskView, candidate actions, and whitelisted Feedback."""
        assert_feedback_whitelist(feedback.to_dict())
        grid_text = self.render_grid(task)
        cand_text = format_candidate_actions(candidate_actions, numbered=numbered_actions)
        tmpl = (
            self.stcot_templates["repair_state"]
            if use_state_template
            else self.basic_templates["repair"]
        )
        text = tmpl.format(
            grid_text=grid_text,
            candidate_text=cand_text,
            feedback_text=feedback.text,
        )
        opts: Dict[str, Any] = {
            "mode": "repair",
            "use_state_template": bool(use_state_template),
            "feedback_format": feedback.format,
            "numbered_actions": bool(numbered_actions),
        }
        return RenderedPrompt(
            task="repair",
            text=text,
            prompt_hash=self._compute_prompt_hash("repair", text, opts),
            template_bundle_hash=self.template_bundle_hash,
            options=opts,
        )

    def export_training_example(
        self,
        *,
        sample_record: Mapping[str, Any],
        target_record: Mapping[str, Any],
        task: TaskView,
        verify_cot_style: Optional[str] = None,
        repair_use_state: bool = False,
        numbered_actions: bool = False,
        coord_null_ids: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Export one `(input_text, target_text)` training record using inference-identical rendering.

        - `generate`: target is space-separated BFS reference_actions.
        - `verify`: target is canonical verdict or ST-CoT target from gold_execution.
        - `repair`: baseline uses 100% `basic` feedback; state mode uses `state` feedback
          with deterministic 15% (210/1,400) `state_null` masking for IDs in `coord_null_ids`.
        """
        sid = sample_record["sample_id"]
        task_name = sample_record["task"]

        if task_name == "generate":
            rendered = self.render_generate(task)
            target_text = " ".join(target_record["reference_actions"])
            return {
                "sample_id": sid,
                "task": "generate",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": None,
            }

        cand_actions = sample_record["candidate_actions"]
        if cand_actions is None:
            raise DatasetError(f"{task_name} sample {sid} missing candidate_actions.")

        gold_raw = target_record["gold_execution"]
        gold_exec = ExecutionResult(
            valid=bool(gold_raw["valid"]),
            feasible=bool(gold_raw["feasible"]),
            step=gold_raw["step"],
            reason=gold_raw["reason"],
            completed_steps=int(gold_raw["completed_steps"]),
            last_safe_position=(
                int(gold_raw["last_safe_position"][0]),
                int(gold_raw["last_safe_position"][1]),
            ),
            failed_action=gold_raw["failed_action"],
            attempted_position=(
                None
                if gold_raw["attempted_position"] is None
                else (
                    int(gold_raw["attempted_position"][0]),
                    int(gold_raw["attempted_position"][1]),
                )
            ),
            trace=tuple((int(p[0]), int(p[1])) for p in gold_raw["trace"]),
        )

        if task_name == "verify":
            rendered = self.render_verify(
                task,
                cand_actions,
                cot_style=verify_cot_style,
                numbered_actions=numbered_actions,
            )
            if verify_cot_style is None:
                target_text = format_verdict(
                    gold_exec.valid, gold_exec.step, gold_exec.reason
                )
            else:
                target_text = format_stcot_target(gold_exec, style=verify_cot_style)
            return {
                "sample_id": sid,
                "task": "verify",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": None,
            }

        if task_name == "repair":
            if gold_exec.valid:
                raise DatasetError(f"Repair training sample {sid} must be invalid.")
            if repair_use_state:
                is_masked = coord_null_ids is not None and sid in coord_null_ids
                fb_fmt = "state_null" if is_masked else "state"
            else:
                fb_fmt = "basic"
            fb = build_executor_feedback(gold_exec, format_name=fb_fmt)
            rendered = self.render_repair(
                task,
                cand_actions,
                fb,
                use_state_template=repair_use_state,
                numbered_actions=numbered_actions,
            )
            target_text = " ".join(target_record["reference_actions"])
            return {
                "sample_id": sid,
                "task": "repair",
                "input_text": rendered.text,
                "target_text": target_text,
                "prompt_hash": rendered.prompt_hash,
                "feedback_format": fb_fmt,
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
        """Convenience wrapper returning the stratified 15% (210/1,400) coord-null sample_ids."""
        reason_by_id = {
            s["sample_id"]: targets_by_id[s["sample_id"]]["gold_execution"]["reason"]
            for s in repair_samples
        }
        return select_coord_null_sample_ids(
            reason_by_id, ratio=ratio, base_seed=base_seed
        )
