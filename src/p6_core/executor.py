"""Pure-stdlib canonical types, hashing, strict 1-based grid executor, BFS/random shortest paths,
anti-leakage guard, and Layer-2 upstream PPNL `executor-point-sg.py` AST parity verifier.

Zero third-party dependencies (never imports torch/transformers).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import random
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class P6Error(Exception):
    """Base error for AIAA 4051 Project 6."""


class ContractError(P6Error):
    """Raised when a protocol, schema, guard, or anti-leakage invariant is violated."""


class DatasetError(P6Error):
    """Raised when grid/task/candidate inputs are structurally invalid or unbuildable."""


class ScoringError(P6Error):
    """Raised when evaluation alignment or scoring inputs violate contract."""


# ---------------------------------------------------------------------------
# Canonical Constants & Core Dataclasses
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0"
OFFICIAL_PPNL_COMMIT = "5fd0376fc50ae9860bc986085165ebac5675fd44"
OFFICIAL_EXECUTOR_SHA256 = (
    "375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4"
)

CANONICAL_ACTIONS: Tuple[str, ...] = ("up", "down", "left", "right")
BFS_ACTION_ORDER: Tuple[str, ...] = CANONICAL_ACTIONS
UNKNOWN_ACTION_TOKEN = "jump"
MAX_CANDIDATE_OVERHEAD = 2

VALID_REASONS: Tuple[str, ...] = (
    "collision",
    "out_of_bounds",
    "illegal_action",
    "goal_not_reached",
)
VALID_EDIT_TYPES: Tuple[str, ...] = ("substitute", "delete", "insert", "truncate")
VALID_TASKS: Tuple[str, ...] = ("generate", "verify", "repair")
VALID_FEEDBACK_FORMATS: Tuple[str, ...] = ("basic", "minus", "state", "state_null")
VALID_STCOT_STYLES: Tuple[str, ...] = ("indexed",)
VALID_DATA_SPLITS: Tuple[str, ...] = (
    "train",
    "train_sub",
    "inner_val",
    "dev",
    "test_id",
    "test_ood",
    "test_dense",
)
STANDARD_SPLITS: Tuple[str, ...] = ("train", "dev", "test_id", "test_ood")

MOVES: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}
INVERSE_MOVE: Dict[str, str] = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}

Coord = Tuple[int, int]

_PROTECTED_LEGACY_DIRS = ("artifacts/formal", "artifacts/practice", "logs")


def assert_safe_output_path(path: Path | str) -> Path:
    """Guard against accidentally overwriting legacy directories on disk."""
    p = Path(path).resolve()
    parts_str = p.as_posix()
    for protected in _PROTECTED_LEGACY_DIRS:
        if f"/{protected}/" in parts_str or parts_str.endswith(f"/{protected}"):
            raise ContractError(
                f"Write to legacy protected path is forbidden: {p} (matches {protected!r}). "
                "Write only under artifacts/data/ or artifacts/runs/."
            )
    return p


@dataclass(frozen=True)
class TaskView:
    """Public grid task representation visible to models and executor (zero private fields)."""

    height: int
    width: int
    cells: Tuple[Tuple[int, ...], ...]  # 0 = walkable, 1 = obstacle
    start: Coord
    goal: Coord

    @classmethod
    def from_raw(
        cls,
        height: int,
        width: int,
        cells: Sequence[Sequence[int]],
        start: Sequence[int],
        goal: Sequence[int],
    ) -> "TaskView":
        return cls(
            height=height,
            width=width,
            cells=tuple(tuple(row) for row in cells),
            start=(start[0], start[1]),
            goal=(goal[0], goal[1]),
        )

    def obstacles(self) -> Tuple[Coord, ...]:
        out: List[Coord] = []
        for r in range(self.height):
            for c in range(self.width):
                if self.cells[r][c] == 1:
                    out.append((r, c))
        return tuple(out)


@dataclass(frozen=True)
class RawTaskRecord:
    """Normalized single-goal grid task record with shortest reference path and provenance."""

    env_id: str
    env_hash: str
    task_id: str
    task_hash: str
    task: TaskView
    reference_actions: Tuple[str, ...]
    shortest_length: int
    obstacle_count: int
    source_refs: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class ExecutionResult:
    """Canonical strict 1-based single-goal executor result."""

    valid: bool
    feasible: bool
    step: Optional[int]
    reason: Optional[str]
    completed_steps: int
    last_safe_position: Coord
    failed_action: Optional[str]
    attempted_position: Optional[Coord]
    trace: Tuple[Coord, ...]

    def to_dict(self) -> Dict[str, Any]:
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

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExecutionResult":
        ap = raw["attempted_position"]
        return cls(
            valid=bool(raw["valid"]),
            feasible=bool(raw["feasible"]),
            step=raw["step"],
            reason=raw["reason"],
            completed_steps=int(raw["completed_steps"]),
            last_safe_position=(int(raw["last_safe_position"][0]), int(raw["last_safe_position"][1])),
            failed_action=raw["failed_action"],
            attempted_position=None if ap is None else (int(ap[0]), int(ap[1])),
            trace=tuple((int(p[0]), int(p[1])) for p in raw["trace"]),
        )


@dataclass(frozen=True)
class EditOp:
    """Canonical 1-based perturbation operation anchored to original base_actions."""

    edit_id: str
    edit_type: str
    anchor_original: int
    old_tokens: Tuple[str, ...]
    new_tokens: Tuple[str, ...]
    removed_suffix: Tuple[str, ...]
    proposal_seed: int
    edit_order: Optional[int] = None
    requested_reason: Optional[str] = None
    solo_execution: Optional[Dict[str, Any]] = None

    def to_perturbation_record(self, candidate_id: str, base_route_id: str) -> Dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "candidate_id": candidate_id,
            "base_route_id": base_route_id,
            "edit_order": self.edit_order,
            "edit_type": self.edit_type,
            "anchor_original": self.anchor_original,
            "old_tokens": list(self.old_tokens),
            "new_tokens": list(self.new_tokens),
            "removed_suffix": list(self.removed_suffix),
            "requested_reason": self.requested_reason,
            "proposal_seed": self.proposal_seed,
            "solo_execution": self.solo_execution,
        }


@dataclass(frozen=True)
class ParsedVerdict:
    """Parsed direct verification verdict (`valid` or `invalid | step=t | reason=r`)."""

    parse_ok: bool
    valid: Optional[bool]
    step: Optional[int]
    reason: Optional[str]
    parse_error_code: Optional[str]
    raw_text: str


@dataclass(frozen=True)
class CotTraceEntry:
    """One 0-based coordinate step inside an Indexed ST-CoT trace (e.g., `2:3,4!`)."""

    step_index: int
    coord: Optional[Coord]
    marker: Optional[str]


@dataclass(frozen=True)
class ParsedCotTrace:
    """Parsed coordinate trajectory preceding `||` in an Indexed ST-CoT verification output."""

    style: str
    entries: Tuple[CotTraceEntry, ...]
    terminal_marker: Optional[str]
    trace_parse_ok: bool
    trace_error_code: Optional[str]
    raw_trace: str

    def coords_prefix(self) -> Tuple[Coord, ...]:
        """Return all non-null `(row, col)` coordinates in step order."""
        return tuple(e.coord for e in self.entries if e.coord is not None)


@dataclass(frozen=True)
class ParsedCotVerdict:
    """Combined ST-CoT trace, verdict, and 5-gate online self-consistency check outcome."""

    verdict: ParsedVerdict
    trace: ParsedCotTrace
    has_single_delimiter: bool
    trace_verdict_consistent: bool
    consistency_error: Optional[str]
    strict_parse_ok: bool
    raw_text: str

    @property
    def parse_ok(self) -> bool:
        return self.verdict.parse_ok

    @property
    def valid(self) -> Optional[bool]:
        return self.verdict.valid

    @property
    def step(self) -> Optional[int]:
        return self.verdict.step

    @property
    def reason(self) -> Optional[str]:
        return self.verdict.reason


@dataclass(frozen=True)
class Feedback:
    """Whitelisted repair feedback (executor or self origin; zero private oracle fields)."""

    origin: str  # "executor" | "self"
    format: str  # "basic" | "minus" | "state" | "state_null"
    text: str
    verdict: Dict[str, Any]
    failed_action: Optional[str] = None
    last_safe_position: Optional[Coord] = None
    attempted_position: Optional[Coord] = None
    delta_to_goal: Optional[Coord] = None
    coords_usable: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin,
            "format": self.format,
            "text": self.text,
            "verdict": dict(self.verdict),
            "failed_action": self.failed_action,
            "last_safe_position": (
                None if self.last_safe_position is None else list(self.last_safe_position)
            ),
            "attempted_position": (
                None if self.attempted_position is None else list(self.attempted_position)
            ),
            "delta_to_goal": (
                None if self.delta_to_goal is None else list(self.delta_to_goal)
            ),
            "coords_usable": self.coords_usable,
        }


@dataclass(frozen=True)
class ModelCallResult:
    """Standardized return record for every model inference call with token, latency, and hash telemetry."""

    request_id: str
    status: str  # "ok" | "error"
    raw_text: Optional[str]
    error_code: Optional[str]
    finish_reason: str  # "eos" | "length" | "error"
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model_id: str
    checkpoint_hash: str
    config_hash: str
    prompt_hash: str


@dataclass(frozen=True)
class CostRecord:
    """One append-only event logged to `cost_ledger.jsonl` (CPU or GPU, actual vs cache-hit)."""

    call_id: str
    device_bucket: str  # "cpu" | "gpu_4060ti"
    phase: str  # "data_build" | "pilot" | "pilot_decode" | "tune" | "train" | "eval" | "eval_offline"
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
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Canonical Hashing & Deterministic Sub-Seeds
# ---------------------------------------------------------------------------


def is_strict_int(value: Any) -> bool:
    """Return True iff `value` is an `int` and NOT a `bool`."""
    return isinstance(value, int) and not isinstance(value, bool)


def _assert_no_floats(obj: Any) -> None:
    if isinstance(obj, float):
        raise ContractError(f"Canonical hash input must not contain float: {obj!r}")
    if isinstance(obj, bool):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ContractError(f"Canonical JSON keys must be str, got {type(k).__name__}")
            _assert_no_floats(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_floats(item)


def canon(obj: Any) -> bytes:
    """Serialize an integer/string-only JSON object into canonical sorted-key UTF-8 bytes (rejects floats)."""
    _assert_no_floats(obj)
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_canon(obj: Any) -> str:
    """Return the 64-char hex SHA-256 digest of `canon(obj)`."""
    return hashlib.sha256(canon(obj)).hexdigest()


def flatten_row_major(cells: Sequence[Sequence[int]]) -> List[int]:
    """Validate a rectangular 0/1 obstacle grid and flatten it in row-major order."""
    if isinstance(cells, (str, bytes)) or not isinstance(cells, Sequence) or len(cells) == 0:
        raise DatasetError("cells must be a non-empty 2D sequence.")
    width = None
    flat: List[int] = []
    for r_idx, row in enumerate(cells):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) == 0:
            raise DatasetError(f"cells row {r_idx} must be a non-empty sequence.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise DatasetError(f"Ragged cells grid at row {r_idx}: {len(row)} != {width}.")
        for c_idx, val in enumerate(row):
            if not is_strict_int(val) or val not in (0, 1):
                raise DatasetError(f"cells[{r_idx}][{c_idx}] must be strict int 0 or 1, got {val!r}.")
            flat.append(val)
    return flat


def compute_env_hash(height: int, width: int, cells: Sequence[Sequence[int]]) -> str:
    """Full 64-char SHA-256 over grid dimensions and row-major obstacle mask."""
    if not is_strict_int(height) or not is_strict_int(width) or height <= 0 or width <= 0:
        raise DatasetError(f"Invalid grid dimensions: {height!r}x{width!r}")
    flat = flatten_row_major(cells)
    if len(cells) != height or len(cells[0]) != width:
        raise DatasetError(f"cells shape ({len(cells)}x{len(cells[0])}) != {height}x{width}.")
    return sha256_canon({"height": height, "width": width, "obstacle_mask": flat})


def compute_task_hash(env_hash: str, start: Sequence[int], goal: Sequence[int]) -> str:
    """Compute canonical 64-hex SHA-256 identifying `(env_hash, start, goal)`."""
    if not isinstance(env_hash, str) or len(env_hash) != 64:
        raise DatasetError(f"env_hash must be a 64-char hex string, got {env_hash!r}")
    for name, coord in (("start", start), ("goal", goal)):
        if (
            isinstance(coord, (str, bytes))
            or not isinstance(coord, Sequence)
            or len(coord) != 2
            or not is_strict_int(coord[0])
            or not is_strict_int(coord[1])
        ):
            raise DatasetError(f"{name} must be a pair of strict ints, got {coord!r}")
    return sha256_canon({"env_hash": env_hash, "start": [start[0], start[1]], "goal": [goal[0], goal[1]]})


def compute_candidate_id(task_hash: str, actions: Sequence[str]) -> str:
    """Compute canonical 64-hex SHA-256 identifying `(task_hash, candidate_actions)` for deduplication."""
    if not isinstance(task_hash, str) or len(task_hash) != 64:
        raise DatasetError(f"task_hash must be a 64-char hex string, got {task_hash!r}")
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise DatasetError(f"actions must be a sequence of strings, got {type(actions).__name__}")
    act_list: List[str] = []
    for idx, tok in enumerate(actions):
        if not isinstance(tok, str):
            raise DatasetError(f"actions[{idx}] must be str, got {type(tok).__name__}")
        act_list.append(tok)
    return sha256_canon({"task_hash": task_hash, "actions": act_list})


def derive_seed(base_seed: int, purpose: str, key: Any) -> int:
    """Derive a deterministic 64-bit sub-seed from `(base_seed, purpose, key)` via SHA-256."""
    if not is_strict_int(base_seed):
        raise ContractError(f"base_seed must be strict int, got {base_seed!r}")
    if not isinstance(purpose, str) or not purpose:
        raise ContractError(f"purpose must be a non-empty str, got {purpose!r}")
    digest = hashlib.sha256(canon({"seed": base_seed, "purpose": purpose, "key": key})).digest()
    return int.from_bytes(digest[:8], "big")


def file_sha256(path: Path | str) -> str:
    """Compute the streaming SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict 1-Based Executor, Anti-Leakage Guard & Shortest-Path Solvers
# ---------------------------------------------------------------------------

_ONLINE_EXECUTOR_FORBIDDEN = False


@contextmanager
def forbid_online_executor(reason: str = "S/S+ branch must not call online executor") -> Iterator[None]:
    """Runtime guard ensuring S/S+ self-verification branches never invoke `execute()`."""
    global _ONLINE_EXECUTOR_FORBIDDEN
    prev = _ONLINE_EXECUTOR_FORBIDDEN
    _ONLINE_EXECUTOR_FORBIDDEN = True
    try:
        yield
    finally:
        _ONLINE_EXECUTOR_FORBIDDEN = prev


def validate_task(task: TaskView) -> None:
    """Assert grid dimensions, 0/1 obstacle mask, and in-bounds obstacle-free start/goal cells."""
    if not isinstance(task, TaskView):
        raise DatasetError(f"Expected TaskView, got {type(task).__name__}")
    if not is_strict_int(task.height) or not is_strict_int(task.width) or task.height <= 0 or task.width <= 0:
        raise DatasetError(f"Invalid grid dimensions: {task.height!r}x{task.width!r}")
    flatten_row_major(task.cells)
    if len(task.cells) != task.height or len(task.cells[0]) != task.width:
        raise DatasetError(f"cells shape ({len(task.cells)}x{len(task.cells[0])}) != ({task.height}x{task.width})")
    for name, pos in (("start", task.start), ("goal", task.goal)):
        if (
            isinstance(pos, (str, bytes))
            or not isinstance(pos, Sequence)
            or len(pos) != 2
            or not is_strict_int(pos[0])
            or not is_strict_int(pos[1])
        ):
            raise DatasetError(f"{name} must be a pair of strict ints, got {pos!r}")
        r, c = pos[0], pos[1]
        if not (0 <= r < task.height and 0 <= c < task.width):
            raise DatasetError(f"{name} {[r, c]} out of bounds {task.height}x{task.width}")
        if task.cells[r][c] != 0:
            raise DatasetError(f"{name} {[r, c]} occupies an obstacle cell.")


def validate_action_sequence(actions: Sequence[str], *, require_lowercase: bool = False) -> List[str]:
    """Validate that `actions` is a sequence of non-empty whitespace-free string tokens."""
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise DatasetError(f"actions must be a sequence of non-empty tokens, got {type(actions).__name__}")
    out: List[str] = []
    for idx, tok in enumerate(actions):
        if not isinstance(tok, str):
            raise DatasetError(f"actions[{idx}] must be str, got {type(tok).__name__}")
        if tok == "" or any(ch.isspace() for ch in tok):
            raise DatasetError(f"actions[{idx}] must be non-empty without whitespace, got {tok!r}")
        if require_lowercase and tok != tok.lower():
            raise DatasetError(f"Stored action actions[{idx}] must be lowercase, got {tok!r}")
        out.append(tok)
    return out


def _in_grid(pos: Coord, height: int, width: int) -> bool:
    return 0 <= pos[0] < height and 0 <= pos[1] < width


def manhattan_distance(a: Coord, b: Coord) -> int:
    """Return the L1 (Manhattan) grid distance `|r1 - r2| + |c1 - c2|` between two cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def execute(task: TaskView, actions: Sequence[str]) -> ExecutionResult:
    """Strict 1-based single-goal grid executor (immediate stop on first failure)."""
    if _ONLINE_EXECUTOR_FORBIDDEN:
        raise ContractError("Online executor called inside forbid_online_executor() guard.")
    validate_task(task)
    tokens = validate_action_sequence(actions, require_lowercase=False)

    pos: Coord = (task.start[0], task.start[1])
    goal: Coord = (task.goal[0], task.goal[1])
    trace: List[Coord] = [pos]

    for step_idx, token in enumerate(tokens, start=1):
        if token not in MOVES:
            return ExecutionResult(
                valid=False,
                feasible=False,
                step=step_idx,
                reason="illegal_action",
                completed_steps=step_idx - 1,
                last_safe_position=pos,
                failed_action=token,
                attempted_position=None,
                trace=tuple(trace),
            )
        dr, dc = MOVES[token]
        nxt: Coord = (pos[0] + dr, pos[1] + dc)
        if not _in_grid(nxt, task.height, task.width):
            return ExecutionResult(
                valid=False,
                feasible=False,
                step=step_idx,
                reason="out_of_bounds",
                completed_steps=step_idx - 1,
                last_safe_position=pos,
                failed_action=token,
                attempted_position=nxt,
                trace=tuple(trace),
            )
        if task.cells[nxt[0]][nxt[1]] == 1:
            return ExecutionResult(
                valid=False,
                feasible=False,
                step=step_idx,
                reason="collision",
                completed_steps=step_idx - 1,
                last_safe_position=pos,
                failed_action=token,
                attempted_position=nxt,
                trace=tuple(trace),
            )
        pos = nxt
        trace.append(pos)

    if pos == goal:
        return ExecutionResult(
            valid=True,
            feasible=True,
            step=None,
            reason=None,
            completed_steps=len(tokens),
            last_safe_position=pos,
            failed_action=None,
            attempted_position=None,
            trace=tuple(trace),
        )

    return ExecutionResult(
        valid=False,
        feasible=True,
        step=len(tokens) + 1,
        reason="goal_not_reached",
        completed_steps=len(tokens),
        last_safe_position=pos,
        failed_action="END",
        attempted_position=None,
        trace=tuple(trace),
    )


def shortest_path(task: TaskView, action_order: Sequence[str] = BFS_ACTION_ORDER) -> Optional[List[str]]:
    """Deterministic BFS shortest path under `action_order`."""
    validate_task(task)
    start: Coord = (task.start[0], task.start[1])
    goal: Coord = (task.goal[0], task.goal[1])
    if start == goal:
        return []

    visited = {start}
    parent: Dict[Coord, Tuple[Coord, str]] = {}
    queue: deque[Coord] = deque([start])

    while queue:
        cur = queue.popleft()
        for action in action_order:
            dr, dc = MOVES[action]
            nxt: Coord = (cur[0] + dr, cur[1] + dc)
            if not _in_grid(nxt, task.height, task.width):
                continue
            if task.cells[nxt[0]][nxt[1]] == 1 or nxt in visited:
                continue
            visited.add(nxt)
            parent[nxt] = (cur, action)
            if nxt == goal:
                path: List[str] = []
                node = goal
                while node != start:
                    prev, act = parent[node]
                    path.append(act)
                    node = prev
                path.reverse()
                return path
            queue.append(nxt)
    return None


def random_shortest_path(task: TaskView, rng: random.Random) -> Optional[List[str]]:
    """Uniformly sample one valid shortest path via BFS distance DAG + random backward walk."""
    validate_task(task)
    start: Coord = (task.start[0], task.start[1])
    goal: Coord = (task.goal[0], task.goal[1])
    if start == goal:
        return []

    dist: Dict[Coord, int] = {start: 0}
    queue: deque[Coord] = deque([start])
    while queue:
        cur = queue.popleft()
        d = dist[cur]
        if goal in dist and d >= dist[goal]:
            continue
        for action in BFS_ACTION_ORDER:
            dr, dc = MOVES[action]
            nxt: Coord = (cur[0] + dr, cur[1] + dc)
            if _in_grid(nxt, task.height, task.width) and task.cells[nxt[0]][nxt[1]] == 0 and nxt not in dist:
                dist[nxt] = d + 1
                queue.append(nxt)
    if goal not in dist:
        return None

    # Count shortest paths from start to each node for exact uniform sampling.
    ways: Dict[Coord, int] = {start: 1}
    for node in sorted(dist, key=lambda p: dist[p]):
        if node == start:
            continue
        d = dist[node]
        total = 0
        for action in BFS_ACTION_ORDER:
            dr, dc = MOVES[action]
            prev = (node[0] - dr, node[1] - dc)
            if dist.get(prev) == d - 1:
                total += ways[prev]
        ways[node] = total

    path_rev: List[str] = []
    cur = goal
    while cur != start:
        d = dist[cur]
        preds: List[Tuple[Coord, str, int]] = []
        for action in BFS_ACTION_ORDER:
            dr, dc = MOVES[action]
            prev = (cur[0] - dr, cur[1] - dc)
            if dist.get(prev) == d - 1:
                preds.append((prev, action, ways[prev]))
        pick = rng.randrange(sum(w for _, _, w in preds))
        acc = 0
        for prev, action, w in preds:
            acc += w
            if pick < acc:
                path_rev.append(action)
                cur = prev
                break
    path_rev.reverse()
    return path_rev


def min_turn_shortest_path(task: TaskView, rng: random.Random) -> Optional[List[str]]:
    """Uniformly sample among shortest paths achieving the global minimum number of turns.

    Uses exact DP over `(coord, last_action)` on the shortest-path DAG (`O(|V| * 16)`),
    eliminating zigzag label entropy while still breaking deterministic Row-First ties
    uniformly via `rng`.
    """
    validate_task(task)
    start: Coord = (task.start[0], task.start[1])
    goal: Coord = (task.goal[0], task.goal[1])
    if start == goal:
        return []

    dist: Dict[Coord, int] = {start: 0}
    queue: deque[Coord] = deque([start])
    while queue:
        cur = queue.popleft()
        d = dist[cur]
        if goal in dist and d >= dist[goal]:
            continue
        for action in BFS_ACTION_ORDER:
            dr, dc = MOVES[action]
            nxt: Coord = (cur[0] + dr, cur[1] + dc)
            if _in_grid(nxt, task.height, task.width) and task.cells[nxt[0]][nxt[1]] == 0 and nxt not in dist:
                dist[nxt] = d + 1
                queue.append(nxt)
    if goal not in dist:
        return None

    goal_d = dist[goal]
    by_dist: Dict[int, List[Coord]] = {}
    for node, d in dist.items():
        if 1 <= d <= goal_d:
            by_dist.setdefault(d, []).append(node)
    for d in by_dist:
        by_dist[d].sort()

    min_turns: Dict[Tuple[Coord, str], int] = {}
    ways: Dict[Tuple[Coord, str], int] = {}

    for action in BFS_ACTION_ORDER:
        dr, dc = MOVES[action]
        nxt = (start[0] + dr, start[1] + dc)
        if dist.get(nxt) == 1:
            min_turns[(nxt, action)] = 0
            ways[(nxt, action)] = 1

    for d in range(2, goal_d + 1):
        for node in by_dist.get(d, ()):
            for action in BFS_ACTION_ORDER:
                dr, dc = MOVES[action]
                prev = (node[0] - dr, node[1] - dc)
                if dist.get(prev) != d - 1:
                    continue
                best_t: Optional[int] = None
                total_w = 0
                for prev_act in BFS_ACTION_ORDER:
                    t_prev = min_turns.get((prev, prev_act))
                    if t_prev is None:
                        continue
                    cand_t = t_prev + (0 if prev_act == action else 1)
                    if best_t is None or cand_t < best_t:
                        best_t = cand_t
                        total_w = ways[(prev, prev_act)]
                    elif cand_t == best_t:
                        total_w += ways[(prev, prev_act)]
                if best_t is not None:
                    min_turns[(node, action)] = best_t
                    ways[(node, action)] = total_w

    end_acts = [a for a in BFS_ACTION_ORDER if (goal, a) in min_turns]
    best_goal_t = min(min_turns[(goal, a)] for a in end_acts)
    end_cands = [(a, ways[(goal, a)]) for a in end_acts if min_turns[(goal, a)] == best_goal_t]
    pick = rng.randrange(sum(w for _, w in end_cands))
    acc = 0
    cur_act = end_cands[0][0]
    for act, w in end_cands:
        acc += w
        if pick < acc:
            cur_act = act
            break

    path_rev: List[str] = [cur_act]
    cur = goal
    cur_t = best_goal_t
    while dist[cur] > 1:
        dr, dc = MOVES[cur_act]
        prev = (cur[0] - dr, cur[1] - dc)
        preds: List[Tuple[str, int]] = []
        for prev_act in BFS_ACTION_ORDER:
            t_prev = min_turns.get((prev, prev_act))
            if t_prev is not None and t_prev + (0 if prev_act == cur_act else 1) == cur_t:
                preds.append((prev_act, ways[(prev, prev_act)]))
        pick = rng.randrange(sum(w for _, w in preds))
        acc = 0
        next_act = preds[0][0]
        for prev_act, w in preds:
            acc += w
            if pick < acc:
                next_act = prev_act
                break
        cur_t -= 0 if next_act == cur_act else 1
        cur = prev
        cur_act = next_act
        path_rev.append(cur_act)

    path_rev.reverse()
    return path_rev


def row_first_manhattan(task: TaskView) -> List[str]:
    """Obstacle-blind Row-First Manhattan baseline route (rows first, then cols)."""
    sr, sc = task.start
    gr, gc = task.goal
    acts: List[str] = []
    if gr > sr:
        acts.extend(["down"] * (gr - sr))
    elif gr < sr:
        acts.extend(["up"] * (sr - gr))
    if gc > sc:
        acts.extend(["right"] * (gc - sc))
    elif gc < sc:
        acts.extend(["left"] * (sc - gc))
    return acts


def classify_rf_stratum(task: TaskView, shortest_length: Optional[int] = None) -> str:
    """Classify task geometry into `rf_valid`, `rf_fail_reorder`, or `rf_fail_detour`."""
    rf_exec = execute(task, row_first_manhattan(task))
    if rf_exec.valid:
        return "rf_valid"
    manh = manhattan_distance(task.start, task.goal)
    l_star = shortest_length
    if l_star is None:
        sp = shortest_path(task)
        if sp is None:
            raise DatasetError("Unreachable task cannot be classified.")
        l_star = len(sp)
    return "rf_fail_reorder" if l_star == manh else "rf_fail_detour"


def is_optimal_route(
    exec_result: ExecutionResult, action_count: int, shortest_length: int
) -> Optional[bool]:
    """Return True if a valid plan matches BFS `shortest_length`, False if suboptimal, or None if invalid."""
    if not exec_result.valid:
        return None
    return action_count == shortest_length


# ---------------------------------------------------------------------------
# Upstream PPNL Layer-1 & Layer-2 AST Parity Verifier
# ---------------------------------------------------------------------------


def task_to_upstream_world(task: TaskView) -> List[List[int]]:
    """Convert a `TaskView` to upstream PPNL matrix encoding (`0=free, 1=obstacle, 2=start, 3=goal`)."""
    validate_task(task)
    world = [list(row) for row in task.cells]
    sr, sc = task.start
    gr, gc = task.goal
    world[sr][sc] = 2
    if (sr, sc) != (gr, gc):
        world[gr][gc] = 3
    return world


def strict_result_to_upstream_code(res: ExecutionResult) -> int:
    """Map our strict `ExecutionResult` to upstream PPNL return codes (`1=goal, 2=collision, 0=other`)."""
    if res.valid:
        return 1
    if res.reason == "collision":
        return 2
    return 0


def reference_upstream_is_goal_spec(world: Sequence[Sequence[int]], actions_text: str) -> int:
    """Layer-1 offline reference matching upstream PPNL `is_goal` semantics."""
    height, width = len(world), len(world[0])
    start = goal = None
    for r in range(height):
        for c in range(width):
            if world[r][c] == 2:
                start = (r, c)
            elif world[r][c] == 3:
                goal = (r, c)
    if start is None:
        raise DatasetError("Upstream world missing start cell (2).")
    if goal is None:
        goal = start

    legacy_moves: List[str] = []
    for tok in actions_text.strip().lower().split():
        if tok in MOVES:
            legacy_moves.append(tok)
        else:
            pos_str = 0
            extracted: List[str] = []
            while pos_str < len(tok):
                matched = False
                for mv in CANONICAL_ACTIONS:
                    if tok.startswith(mv, pos_str):
                        extracted.append(mv)
                        pos_str += len(mv)
                        matched = True
                        break
                if not matched:
                    extracted = []
                    break
            legacy_moves.extend(extracted)

    r, c = start
    for mv in legacy_moves:
        dr, dc = MOVES[mv]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < height and 0 <= nc < width):
            return 0
        if world[nr][nc] == 1:
            return 2
        r, c = nr, nc
    return 1 if (r, c) == goal else 0


def load_upstream_is_goal_from_file(
    executor_path: Path | str,
    *,
    expected_sha256: str = OFFICIAL_EXECUTOR_SHA256,
    verify_sha256: bool = True,
) -> Tuple[Callable[..., Any], str]:
    """Layer-2 loader: verify SHA-256 and AST-extract ONLY `is_goal` (no top-level I/O)."""
    p = Path(executor_path)
    if not p.is_file():
        raise ContractError(f"Upstream executor file not found: {p}")
    actual_sha = file_sha256(p)
    if verify_sha256 and actual_sha != expected_sha256:
        raise ContractError(f"Upstream executor SHA-256 mismatch: {actual_sha} != {expected_sha256}")

    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"),
        None,
    )
    if fn_node is None:
        raise ContractError(f"Function `is_goal` not found in {p}")

    used_names: Set[str] = {n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name)}
    nodes: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound = {a.asname or a.name.split(".")[0] for a in node.names}
            if bound & used_names:
                nodes.append(node)
    nodes.append(fn_node)

    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: Dict[str, Any] = {}
    exec(compile(mod, filename=str(p), mode="exec"), ns)
    return ns["is_goal"], actual_sha


def _invoke_upstream_is_goal(
    is_goal_fn: Callable[..., Any], task: TaskView, actions: Sequence[str]
) -> int:
    world = task_to_upstream_world(task)
    actions_str = " ".join(actions)
    params = list(inspect.signature(is_goal_fn).parameters.values())
    if len(params) == 5:
        return int(is_goal_fn(world, (task.start[0], task.start[1]), actions_str, task.height, task.width))
    try:
        return int(is_goal_fn(world, actions_str))
    except TypeError:
        return int(is_goal_fn(actions_str, world))


def check_parity_batch(
    cases: Sequence[Tuple[TaskView, Sequence[str]]],
    *,
    is_goal_fn: Optional[Callable[..., Any]] = None,
    executor_path: Optional[Path | str] = None,
    require_real_file: bool = False,
) -> Dict[str, Any]:
    """Verify 100% canonical 4-action parity and log non-canonical divergences."""
    layer = "layer1_offline_spec"
    sha_verified: Optional[str] = None
    env_path = os.environ.get("PPNL_EXECUTOR_PATH") if require_real_file else None
    resolved_path = executor_path or env_path

    if is_goal_fn is not None:
        fn = is_goal_fn
        layer = "custom_callable"
    elif resolved_path is not None:
        fn, sha_verified = load_upstream_is_goal_from_file(resolved_path, verify_sha256=True)
        layer = "layer2_real_file_ast"
    elif require_real_file:
        raise ContractError("Layer-2 parity check requires executor_path or PPNL_EXECUTOR_PATH.")
    else:
        fn = reference_upstream_is_goal_spec

    canonical_checked = 0
    canonical_mismatches: List[Dict[str, Any]] = []
    non_canonical_checked = 0
    non_canonical_divergences: List[Dict[str, Any]] = []

    for idx, (task, actions) in enumerate(cases):
        strict_res = execute(task, actions)
        expected_code = strict_result_to_upstream_code(strict_res)
        upstream_code = _invoke_upstream_is_goal(fn, task, actions)
        if all(tok in MOVES for tok in actions):
            canonical_checked += 1
            if upstream_code != expected_code:
                canonical_mismatches.append(
                    {
                        "index": idx,
                        "actions": list(actions),
                        "expected_code": expected_code,
                        "upstream_code": upstream_code,
                        "strict_reason": strict_res.reason,
                    }
                )
        else:
            non_canonical_checked += 1
            if upstream_code != expected_code:
                non_canonical_divergences.append(
                    {
                        "index": idx,
                        "actions": list(actions),
                        "strict_valid": strict_res.valid,
                        "strict_step": strict_res.step,
                        "strict_reason": strict_res.reason,
                        "upstream_code": upstream_code,
                    }
                )

    if canonical_mismatches:
        raise ContractError(
            f"Canonical 4-action upstream parity failed on {len(canonical_mismatches)} cases: "
            f"{canonical_mismatches[:3]}"
        )

    return {
        "layer": layer,
        "executor_sha256": sha_verified,
        "canonical_checked": canonical_checked,
        "canonical_mismatches": 0,
        "non_canonical_checked": non_canonical_checked,
        "non_canonical_divergence_count": len(non_canonical_divergences),
        "non_canonical_divergences_sample": non_canonical_divergences[:20],
    }
