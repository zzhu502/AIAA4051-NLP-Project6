"""Immutable core contract data types for AIAA 4051 Project 6 (v2.2).

Pure Python stdlib (3.9+ compatible), zero third-party dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "2.0"
CONTRACT_VERSION = "2.2"

VALID_SPLITS: Tuple[str, ...] = ("train", "dev", "test_id", "test_ood")
VALID_TASKS: Tuple[str, ...] = ("generate", "verify", "repair")
VALID_REASONS: Tuple[str, ...] = (
    "collision",
    "out_of_bounds",
    "illegal_action",
    "goal_not_reached",
)
VALID_EDIT_TYPES: Tuple[str, ...] = ("substitute", "delete", "insert", "truncate")
VALID_CANDIDATE_KINDS: Tuple[str, ...] = (
    "optimal",
    "feasible_nonoptimal",
    "single_error",
    "double_error",
)
VALID_FEEDBACK_FORMATS: Tuple[str, ...] = ("basic", "minus", "state", "state_null")
VALID_STCOT_STYLES: Tuple[str, ...] = ("indexed", "compact")

Coord = Tuple[int, int]


@dataclass(frozen=True)
class TaskView:
    """Public model-visible grid task representation (no private ground truth).

    Attributes:
        height: Number of grid rows (> 0).
        width: Number of grid columns (> 0).
        cells: 2D row-major array of strict 0 (empty) / 1 (obstacle) integers.
        start: 0-based [row, col] start coordinate.
        goal: 0-based [row, col] goal coordinate.
    """

    height: int
    width: int
    cells: Any
    start: Any
    goal: Any

    @classmethod
    def from_raw(
        cls,
        height: int,
        width: int,
        cells: Sequence[Sequence[int]],
        start: Sequence[int],
        goal: Sequence[int],
    ) -> "TaskView":
        """Construct an immutable tuple-backed TaskView from nested sequences."""
        return cls(
            height=height,
            width=width,
            cells=tuple(tuple(row) for row in cells),
            start=(start[0], start[1]),
            goal=(goal[0], goal[1]),
        )

    def obstacles(self) -> Tuple[Coord, ...]:
        """Derive row-major sorted obstacle coordinates directly from cells."""
        obs = []
        for r in range(self.height):
            for c in range(self.width):
                if self.cells[r][c] == 1:
                    obs.append((r, c))
        return tuple(obs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dict."""
        return {
            "height": self.height,
            "width": self.width,
            "cells": [list(row) for row in self.cells],
            "start": [self.start[0], self.start[1]],
            "goal": [self.goal[0], self.goal[1]],
        }


@dataclass(frozen=True)
class ExecutionResult:
    """Sole output contract of the strict 1-based single-goal executor."""

    valid: bool
    feasible: bool
    step: Optional[int]
    reason: Optional[str]
    completed_steps: int
    last_safe_position: Coord
    failed_action: Optional[str]
    attempted_position: Optional[Coord]
    trace: Tuple[Coord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dict matching contract §3.1."""
        return {
            "valid": self.valid,
            "feasible": self.feasible,
            "step": self.step,
            "reason": self.reason,
            "completed_steps": self.completed_steps,
            "last_safe_position": [self.last_safe_position[0], self.last_safe_position[1]],
            "failed_action": self.failed_action,
            "attempted_position": (
                None
                if self.attempted_position is None
                else [self.attempted_position[0], self.attempted_position[1]]
            ),
            "trace": [[r, c] for r, c in self.trace],
        }


@dataclass(frozen=True)
class ParsedVerdict:
    """Strict parse result for standard verification verdicts."""

    parse_ok: bool
    valid: Optional[bool]
    step: Optional[int]
    reason: Optional[str]
    parse_error_code: Optional[str]
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "parse_ok": self.parse_ok,
            "valid": self.valid,
            "step": self.step,
            "reason": self.reason,
            "parse_error_code": self.parse_error_code,
            "raw_text": self.raw_text,
        }


@dataclass(frozen=True)
class CotTraceEntry:
    """Single step token inside a parsed ST-CoT trace."""

    step_index: int
    coord: Optional[Coord]
    marker: Optional[str] = None  # None | "=G" | "!" | "?" | "END!"


@dataclass(frozen=True)
class ParsedCotTrace:
    """Unified trace object shared by both stcot-indexed and stcot-compact formats."""

    style: str
    entries: Tuple[CotTraceEntry, ...]
    terminal_marker: Optional[str]
    trace_parse_ok: bool
    trace_error_code: Optional[str]
    raw_trace: str

    def coords_prefix(self) -> Tuple[Coord, ...]:
        """Return all parsed coordinates in order (stopping before ? or END!)."""
        return tuple(e.coord for e in self.entries if e.coord is not None)


@dataclass(frozen=True)
class ParsedCotVerdict:
    """Dual-mode parse result for `<state_trace> || <standard_verdict>`.

    - Option A (primary): `parse_ok` requires a unique `||` delimiter and strict
      right-hand verdict parsing.
    - Option B (sensitivity): `strict_parse_ok` additionally requires valid trace
      syntax and all 5 online self-consistency checks.
    """

    verdict: ParsedVerdict
    trace: ParsedCotTrace
    has_single_delimiter: bool
    trace_verdict_consistent: bool
    consistency_error: Optional[str]
    strict_parse_ok: bool
    raw_text: str

    @property
    def parse_ok(self) -> bool:
        return self.has_single_delimiter and self.verdict.parse_ok

    @property
    def valid(self) -> Optional[bool]:
        return self.verdict.valid if self.parse_ok else None

    @property
    def step(self) -> Optional[int]:
        return self.verdict.step if self.parse_ok else None

    @property
    def reason(self) -> Optional[str]:
        return self.verdict.reason if self.parse_ok else None

    @property
    def parse_error_code(self) -> Optional[str]:
        if not self.has_single_delimiter:
            return "syntax"
        return self.verdict.parse_error_code


@dataclass(frozen=True)
class Feedback:
    """Whitelisted feedback object passed into repair prompts.

    Never contains reference routes, shortest suffixes, edit logs, or future errors.
    """

    origin: str  # "self" | "executor"
    format: str  # "basic" | "minus" | "state" | "state_null"
    text: str
    verdict: Mapping[str, Any]
    failed_action: Optional[str] = None
    last_safe_position: Optional[Coord] = None
    attempted_position: Optional[Coord] = None
    coords_usable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "format": self.format,
            "text": self.text,
            "verdict": dict(self.verdict),
            "failed_action": self.failed_action,
            "last_safe_position": (
                None
                if self.last_safe_position is None
                else [self.last_safe_position[0], self.last_safe_position[1]]
            ),
            "attempted_position": (
                None
                if self.attempted_position is None
                else [self.attempted_position[0], self.attempted_position[1]]
            ),
            "coords_usable": self.coords_usable,
        }


@dataclass(frozen=True)
class EditOp:
    """One 1-based edit anchored on the original shortest base route."""

    edit_id: str
    edit_type: str
    anchor_original: int
    old_tokens: Tuple[str, ...]
    new_tokens: Tuple[str, ...]
    removed_suffix: Tuple[str, ...] = ()
    proposal_seed: Optional[int] = None
    edit_order: Optional[int] = None
    requested_reason: Optional[str] = None
    solo_execution: Optional[Mapping[str, Any]] = None

    def to_perturbation_record(
        self, candidate_id: str, base_route_id: str
    ) -> dict[str, Any]:
        return {
            "candidate_id": candidate_id,
            "base_route_id": base_route_id,
            "edit_id": self.edit_id,
            "edit_order": self.edit_order,
            "edit_type": self.edit_type,
            "anchor_original": self.anchor_original,
            "old_tokens": list(self.old_tokens),
            "new_tokens": list(self.new_tokens),
            "removed_suffix": list(self.removed_suffix),
            "proposal_seed": self.proposal_seed,
            "solo_execution": (
                None if self.solo_execution is None else dict(self.solo_execution)
            ),
            "requested_reason": self.requested_reason,
        }


@dataclass(frozen=True)
class ModelCallResult:
    """Unified telemetry & output contract for every model invocation."""

    request_id: str
    status: str  # "ok" | "error"
    raw_text: Optional[str]
    error_code: Optional[str]  # None | "timeout" | "oom" | "runtime_error"
    finish_reason: str  # "eos" | "length" | "error"
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    latency_ms: float
    model_id: str
    checkpoint_hash: str
    config_hash: str
    prompt_hash: str

    def __post_init__(self) -> None:
        if self.status == "ok":
            if not isinstance(self.raw_text, str):
                raise ValueError("status='ok' requires string raw_text ('' allowed).")
            if self.error_code is not None:
                raise ValueError("status='ok' requires error_code=None.")
            if self.finish_reason not in ("eos", "length"):
                raise ValueError("status='ok' requires finish_reason in ('eos', 'length').")
        elif self.status == "error":
            if self.raw_text is not None:
                raise ValueError("status='error' requires raw_text=None.")
            if not self.error_code:
                raise ValueError("status='error' requires non-empty error_code.")
            if self.finish_reason != "error":
                raise ValueError("status='error' requires finish_reason='error'.")
        else:
            raise ValueError(f"Invalid ModelCallResult status: {self.status!r}")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be non-negative.")


@dataclass(frozen=True)
class CostRecord:
    """Single-call cost ledger entry separating actual vs standalone-equivalent spend."""

    call_id: str
    device_bucket: str  # "cpu" | "gpu_4060ti_practice" | "gpu_4060ti_formal"
    phase: str  # "data_build" | "train" | "infer" | "eval_offline"
    condition: str
    sample_id: Optional[str] = None
    shared_source_condition: Optional[str] = None
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    wall_ms: float = 0.0
    model_calls: int = 0
    executor_calls_online: int = 0
    executor_calls_offline: int = 0
    peak_vram_allocated_mb: Optional[float] = None
    peak_vram_reserved_mb: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
