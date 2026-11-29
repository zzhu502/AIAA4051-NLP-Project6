"""Strict 1-based single-goal grid executor and deterministic BFS shortest-path solver.

Implements contract §3.1:
- 4-neighbor moves: up=(-1,0), down=(1,0), left=(0,-1), right=(0,1).
- Immediate stop on first failure (never pre-scans for later illegal tokens).
- Does NOT terminate early on first arrival at goal (evaluates full sequence).
- 1-based step index; END = L + 1 for goal_not_reached.
- General executor allows start == goal with empty route -> valid=True;
  dataset ingestion separately filters start == goal, unreachable, and L* < 3.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import ContractError, DatasetError
from .hashing import flatten_row_major, is_strict_int
from .types import Coord, ExecutionResult, TaskView

MOVES: Dict[str, Coord] = {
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

# Fixed neighbor expansion order for deterministic BFS reference paths.
BFS_ACTION_ORDER: Tuple[str, ...] = ("up", "down", "left", "right")

# Optional runtime anti-leakage guard: when active inside S/S+ self-verification
# branches, any call to execute() immediately raises ContractError.
_ONLINE_EXECUTOR_FORBIDDEN = False


@contextmanager
def forbid_online_executor(reason: str = "S/S+ branch must not call online executor") -> Iterator[None]:
    """Context manager that causes execute() to raise ContractError if invoked.

    Used in unit tests and S/S+ runtime verification to guarantee zero oracle leakage.
    """
    global _ONLINE_EXECUTOR_FORBIDDEN
    prev = _ONLINE_EXECUTOR_FORBIDDEN
    _ONLINE_EXECUTOR_FORBIDDEN = True
    try:
        yield
    finally:
        _ONLINE_EXECUTOR_FORBIDDEN = prev


def validate_task(task: TaskView) -> None:
    """Validate TaskView structure, strict int coordinates, bounds, and walkability.

    Raises DatasetError on any invalid grid or coordinate so callers never forge labels.
    """
    if not isinstance(task, TaskView):
        raise DatasetError(f"Expected TaskView, got {type(task).__name__}")
    if (
        not is_strict_int(task.height)
        or not is_strict_int(task.width)
        or task.height <= 0
        or task.width <= 0
    ):
        raise DatasetError(
            f"height and width must be positive strict ints, got ({task.height!r}, {task.width!r})"
        )
    flatten_row_major(task.cells)
    if len(task.cells) != task.height or len(task.cells[0]) != task.width:
        raise DatasetError(
            f"cells shape ({len(task.cells)}x{len(task.cells[0])}) != ({task.height}x{task.width})"
        )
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
            raise DatasetError(
                f"{name} {[r, c]} out of grid bounds {task.height}x{task.width}"
            )
        if task.cells[r][c] != 0:
            raise DatasetError(f"{name} {[r, c]} occupies an obstacle cell.")


def validate_action_sequence(
    actions: Sequence[str], *, require_lowercase: bool = False
) -> List[str]:
    """Validate structural integrity of an action token array.

    Non-sequence / string carrier / non-string element / empty or whitespace-containing
    element are structural DatasetErrors, NOT illegal_action tokens.
    """
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise DatasetError(
            f"actions must be a sequence of non-empty tokens, got {type(actions).__name__}"
        )
    validated: List[str] = []
    for idx, token in enumerate(actions):
        if not isinstance(token, str):
            raise DatasetError(
                f"actions[{idx}] must be str, got {type(token).__name__}"
            )
        if token == "" or any(ch.isspace() for ch in token):
            raise DatasetError(
                f"actions[{idx}] must be non-empty without whitespace, got {token!r}"
            )
        if require_lowercase and token != token.lower():
            raise DatasetError(
                f"Stored candidate action actions[{idx}] must be lowercase, got {token!r}"
            )
        validated.append(token)
    return validated


def _in_grid(pos: Coord, height: int, width: int) -> bool:
    return 0 <= pos[0] < height and 0 <= pos[1] < width


def execute(task: TaskView, actions: Sequence[str]) -> ExecutionResult:
    """Execute a deterministic action token sequence on a single-goal grid.

    Returns the sole canonical ExecutionResult contract.
    """
    if _ONLINE_EXECUTOR_FORBIDDEN:
        raise ContractError(
            "Online executor called inside a forbidden context (S/S+ anti-leakage guard)."
        )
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


def shortest_path(task: TaskView) -> Optional[List[str]]:
    """Compute a deterministic BFS shortest action sequence from start to goal.

    Neighbor expansion order is strictly fixed: ('up', 'down', 'left', 'right').
    Returns [] if start == goal, and None if goal is unreachable.
    """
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
        for action in BFS_ACTION_ORDER:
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


def is_optimal_route(
    exec_result: ExecutionResult, action_count: int, shortest_length: int
) -> Optional[bool]:
    """Compute length-based optimality; None when the route is invalid.

    Any valid route of length == shortest_length is optimal (not restricted to
    exact string equality with BFS reference_actions).
    """
    if not exec_result.valid:
        return None
    return action_count == shortest_length
