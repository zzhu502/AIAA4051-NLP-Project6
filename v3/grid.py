"""Pure-stdlib grid primitives, D4 canonical hashing, strict 1-based executor,
ContextVar anti-leakage guard, shortest-path geometry, and Layer-2 AST parity.

Zero third-party dependencies (never imports torch or transformers).
"""

from __future__ import annotations

# =============================================================================
# 模块 1（v3/grid.py）：网格底层原语与零泄漏执行器（100% 纯标准库，零 torch 依赖）
# 核心职责：
#   1. 严格 1-based 单目标网格执行器 execute()（遇首错立即中止并记录完整轨迹）
#   2. ContextVar 运行时防泄漏守卫 forbid_online_executor()（硬性禁止 Arm S 调用执行器）
#   3. D4 八对称规范化哈希（4 次旋转 x 2 次镜像）消除几何等价布局泄漏
#   4. 离线最短路 / 最少转弯路 / Layer-2 上游官方执行器 AST 一致性核验
# =============================================================================

import ast
import contextvars
import hashlib
import json
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "3.0"
OFFICIAL_PPNL_COMMIT = "5fd0376fc50ae9860bc986085165ebac5675fd44"
OFFICIAL_EXECUTOR_SHA256 = (
    "375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4"
)

CANONICAL_ACTIONS: Tuple[str, ...] = ("up", "down", "left", "right")
ACTION_INDEX: Dict[str, int] = {a: i for i, a in enumerate(CANONICAL_ACTIONS)}
UNKNOWN_ACTION_TOKEN = "jump"
MAX_CANDIDATE_OVERHEAD = 2

VALID_REASONS: Tuple[str, ...] = (
    "collision",
    "out_of_bounds",
    "illegal_action",
    "goal_not_reached",
)
VALID_EDIT_TYPES: Tuple[str, ...] = ("substitute", "delete", "insert", "truncate")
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
AFFORDANCE_FREE, AFFORDANCE_OBSTACLE, AFFORDANCE_OUT = 0, 1, 2
Coord = Tuple[int, int]

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROTECTED = (
    "artifacts/formal",
    "artifacts/practice",
    "artifacts/data",
    "artifacts/runs",
    "logs",
    "report",
    "poster",
    "src",
    "scripts",
)
# 运行时上下文守卫：在 Arm S（零在线执行器推理）内设为 True，任何调用 execute() 均触发 ContractError
_ONLINE_EXECUTOR_FORBIDDEN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "v3_online_executor_forbidden", default=False
)


class V3Error(Exception):
    """Base exception for V3 contracts, data audits, and scoring."""


class ContractError(V3Error):
    """Raised on any isolation, schema, budget, or guard violation."""


@contextmanager
def forbid_online_executor() -> Iterator[None]:
    """Context-local runtime guard ensuring Arm S never calls execute()."""
    token = _ONLINE_EXECUTOR_FORBIDDEN.set(True)
    try:
        yield
    finally:
        _ONLINE_EXECUTOR_FORBIDDEN.reset(token)


def assert_v3_output_path(
    path: Path | str, *, project_root: Optional[Path] = None
) -> Path:
    """Enforce that writes strictly target <root>/artifacts/v3 and never legacy dirs."""
    p = Path(path).resolve()
    posix = p.as_posix()
    for seg in _PROTECTED:
        if f"/{seg}/" in posix or posix.endswith(f"/{seg}"):
            raise ContractError(f"Write to protected legacy path forbidden: {p} ({seg})")
    root = (DEFAULT_PROJECT_ROOT if project_root is None else Path(project_root)).resolve()
    v3_root = (root / "artifacts" / "v3").resolve()
    try:
        p.relative_to(v3_root)
    except ValueError as exc:
        raise ContractError(f"V3 output must stay under {v3_root}, got {p}") from exc
    return p


def sha256_canon(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class TaskView:
    """Public grid task visible to models and executor."""

    height: int
    width: int
    cells: Tuple[Tuple[int, ...], ...]
    start: Coord
    goal: Coord

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TaskView":
        return cls(
            height=int(d["height"]),
            width=int(d["width"]),
            cells=tuple(tuple(int(v) for v in r) for r in d["cells"]),
            start=(int(d["start"][0]), int(d["start"][1])),
            goal=(int(d["goal"][0]), int(d["goal"][1])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "cells": [list(r) for r in self.cells],
            "start": list(self.start),
            "goal": list(self.goal),
        }

    def obstacles(self) -> Tuple[Coord, ...]:
        return tuple(
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.cells[r][c] == 1
        )


@dataclass(frozen=True)
class ExecutionResult:
    """Strict 1-based execution outcome stopping immediately at first error."""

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
        att = None if self.attempted_position is None else list(self.attempted_position)
        return {
            "valid": self.valid,
            "feasible": self.feasible,
            "step": self.step,
            "reason": self.reason,
            "completed_steps": self.completed_steps,
            "last_safe_position": list(self.last_safe_position),
            "failed_action": self.failed_action,
            "attempted_position": att,
            "trace": [list(p) for p in self.trace],
        }


def compute_raw_env_hash(cells: Sequence[Sequence[int]]) -> str:
    return sha256_canon({"h": len(cells), "w": len(cells[0]), "cells": [list(r) for r in cells]})


# 计算 D4 八对称规范哈希：枚举 4 种旋转及其左右镜像，取字典序最小矩阵，杜绝几何等价环境跨划分泄漏
def compute_d4_canonical_env_hash(cells: Sequence[Sequence[int]]) -> str:
    """Collapse all 8 D4 symmetries (4 rotations x 2 reflections) into one hash."""
    cur = tuple(tuple(int(v) for v in row) for row in cells)
    variants: List[Tuple[Tuple[int, ...], ...]] = []
    for _ in range(4):
        variants.append(cur)
        variants.append(tuple(tuple(reversed(row)) for row in cur))
        nr, nc = len(cur), len(cur[0])
        cur = tuple(tuple(cur[nr - 1 - r][c] for r in range(nr)) for c in range(nc))
    return sha256_canon({"h": len(cells), "w": len(cells[0]), "d4": [list(r) for r in min(variants)]})


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# 严格 1-based 单目标执行器：按步骤依次校验 非法词 -> 越界 -> 撞障 -> 终点到达，遇首个错误立即返回
def execute(task: TaskView, actions: Sequence[str]) -> ExecutionResult:
    """Strict 1-based single-goal grid executor (stops immediately on first error)."""
    if _ONLINE_EXECUTOR_FORBIDDEN.get():
        raise ContractError("Online executor called inside forbid_online_executor() guard.")
    pos: Coord = task.start
    trace: List[Coord] = [pos]
    for step_idx, raw in enumerate(actions, start=1):
        tok = str(raw).strip()
        if tok not in MOVES:
            return ExecutionResult(
                False, False, step_idx, "illegal_action", step_idx - 1, pos, tok, None, tuple(trace)
            )
        nxt = (pos[0] + MOVES[tok][0], pos[1] + MOVES[tok][1])
        if not (0 <= nxt[0] < task.height and 0 <= nxt[1] < task.width):
            return ExecutionResult(
                False, False, step_idx, "out_of_bounds", step_idx - 1, pos, tok, nxt, tuple(trace)
            )
        if task.cells[nxt[0]][nxt[1]] == 1:
            return ExecutionResult(
                False, False, step_idx, "collision", step_idx - 1, pos, tok, nxt, tuple(trace)
            )
        pos = nxt
        trace.append(pos)
    if pos == task.goal:
        return ExecutionResult(True, True, None, None, len(actions), pos, None, None, tuple(trace))
    return ExecutionResult(
        False, True, len(actions) + 1, "goal_not_reached", len(actions), pos, "END", None, tuple(trace)
    )


def bfs_dist_to_goal(task: TaskView) -> Dict[Coord, int]:
    """Shortest distance from every reachable cell to goal (offline labeling only)."""
    dist: Dict[Coord, int] = {task.goal: 0}
    q: deque[Coord] = deque([task.goal])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES.values():
            nr, nc = r + dr, c + dc
            in_b = 0 <= nr < task.height and 0 <= nc < task.width
            if in_b and task.cells[nr][nc] == 0 and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    return dist


def shortest_path(task: TaskView) -> Optional[List[str]]:
    dist_g = bfs_dist_to_goal(task)
    if task.start not in dist_g:
        return None
    cur, path = task.start, []
    while cur != task.goal:
        for act in CANONICAL_ACTIONS:
            nxt = (cur[0] + MOVES[act][0], cur[1] + MOVES[act][1])
            if dist_g.get(nxt) == dist_g[cur] - 1:
                path.append(act)
                cur = nxt
                break
    return path


# 确定性最少转弯最短路（动态规划，平局按 CANONICAL_ACTIONS 固定顺序打破，仅用于离线构造参考标签）
def min_turn_shortest_path(task: TaskView) -> Optional[List[str]]:
    """Deterministic shortest path minimizing turns (tie-broken strictly by CANONICAL_ACTIONS)."""
    dist_g = bfs_dist_to_goal(task)
    if task.start not in dist_g:
        return None
    memo: Dict[Tuple[Coord, Optional[str]], Tuple[int, Tuple[int, ...], Tuple[str, ...]]] = {}

    def _dp(pos: Coord, prev: Optional[str]) -> Tuple[int, Tuple[int, ...], Tuple[str, ...]]:
        if pos == task.goal:
            return (0, (), ())
        key = (pos, prev)
        if key not in memo:
            cands = []
            for act in CANONICAL_ACTIONS:
                nxt = (pos[0] + MOVES[act][0], pos[1] + MOVES[act][1])
                if dist_g.get(nxt) == dist_g[pos] - 1:
                    rt, r_idx, rp = _dp(nxt, act)
                    turns = rt + (0 if prev in (None, act) else 1)
                    cands.append((turns, (ACTION_INDEX[act],) + r_idx, (act,) + rp))
            memo[key] = min(cands)
        return memo[key]

    return list(_dp(task.start, None)[2])


def row_first_manhattan(task: TaskView) -> List[str]:
    dr, dc = task.goal[0] - task.start[0], task.goal[1] - task.start[1]
    vert = ["down"] * dr if dr > 0 else ["up"] * (-dr)
    horz = ["right"] * dc if dc > 0 else ["left"] * (-dc)
    return vert + horz


def classify_rf_stratum(task: TaskView, shortest_len: Optional[int] = None) -> str:
    if execute(task, row_first_manhattan(task)).valid:
        return "rf_valid"
    l_star = shortest_len if shortest_len is not None else len(shortest_path(task) or [])
    return "rf_fail_reorder" if l_star == manhattan(task.start, task.goal) else "rf_fail_detour"


def optimal_action_sets(task: TaskView, actions: Sequence[str]) -> List[List[str]]:
    """Return A*_t (all optimal next actions) at each pre-action state x_t along a valid path."""
    dist_g, res = bfs_dist_to_goal(task), execute(task, actions)
    if not res.valid:
        raise ContractError("optimal_action_sets requires a valid reference path.")
    out: List[List[str]] = []
    for t in range(len(actions)):
        r, c = res.trace[t]
        d = dist_g[(r, c)]
        out.append([a for a in CANONICAL_ACTIONS if dist_g.get((r + MOVES[a][0], c + MOVES[a][1])) == d - 1])
    return out


def four_neighbor_affordance(task: TaskView, actions: Sequence[str]) -> List[Tuple[int, int, int, int]]:
    """At each pre-action state x_t (t=0..L-1), label (up,down,left,right) as FREE/OBSTACLE/OUT."""
    res = execute(task, actions)
    if not res.valid:
        raise ContractError("four_neighbor_affordance requires a valid reference path.")
    out: List[Tuple[int, int, int, int]] = []
    for t in range(len(actions)):
        r, c = res.trace[t]
        lbl: List[int] = []
        for a in CANONICAL_ACTIONS:
            nr, nc = r + MOVES[a][0], c + MOVES[a][1]
            if not (0 <= nr < task.height and 0 <= nc < task.width):
                lbl.append(AFFORDANCE_OUT)
            elif task.cells[nr][nc] == 1:
                lbl.append(AFFORDANCE_OBSTACLE)
            else:
                lbl.append(AFFORDANCE_FREE)
        out.append((lbl[0], lbl[1], lbl[2], lbl[3]))
    return out


# 互反动作变换：将反向规划（Goal -> Start）动作序列逆序并逐项取反方向，用于 Reciprocal Planning
def reverse_invert_actions(actions: Sequence[str]) -> List[str]:
    """Pure action-sequence reversal + direction inversion (no dummy TaskView)."""
    return [INVERSE_MOVE.get(a, a) for a in reversed(actions)]


def invert_task_and_plan(
    task: TaskView, actions: Optional[Sequence[str]] = None
) -> Tuple[TaskView, Optional[List[str]]]:
    """Swap start <-> goal and optionally reverse+invert actions."""
    rev_task = TaskView(task.height, task.width, task.cells, start=task.goal, goal=task.start)
    return rev_task, (None if actions is None else reverse_invert_actions(actions))


# Layer-2 官方执行器一致性核验：先检 SHA-256，再用 AST 仅提取 is_goal 函数，零副作用逐条比对返回码
def load_upstream_is_goal(
    executor_path: Path | str, *, expected_sha256: str = OFFICIAL_EXECUTOR_SHA256
) -> Tuple[Callable[..., int], str]:
    """Layer-2 verifier: SHA-256 check + AST extraction of is_goal only (zero top-level I/O)."""
    p = Path(executor_path)
    if not p.is_file():
        raise ContractError(f"Upstream executor not found: {p}")
    actual_sha = file_sha256(p)
    if actual_sha != expected_sha256:
        raise ContractError(f"Upstream executor SHA-256 mismatch: {actual_sha} != {expected_sha256}")
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"), None)
    if fn is None:
        raise ContractError("Upstream executor missing is_goal.")
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    imps = [
        n
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        and ({a.asname or a.name.split(".")[0] for a in n.names} & used)
    ]
    ns: Dict[str, Any] = {}
    exec(compile(ast.Module(body=imps + [fn], type_ignores=[]), str(p), "exec"), ns)
    return ns["is_goal"], actual_sha


def audit_upstream_parity(
    cases: Sequence[Tuple[TaskView, Sequence[str]]], executor_path: Path | str
) -> Dict[str, Any]:
    """Assert 100% return-code parity on canonical 4-action cases and count illegal extensions."""
    upstream_fn, sha = load_upstream_is_goal(executor_path)
    checked = 0
    non_canonical_skipped = 0
    for task, acts in cases:
        if any(a not in MOVES for a in acts):
            non_canonical_skipped += 1
            continue
        world = [list(r) for r in task.cells]
        world[task.start[0]][task.start[1]] = 2
        if task.start != task.goal:
            world[task.goal[0]][task.goal[1]] = 3
        res = execute(task, acts)
        ours = 1 if res.valid else (2 if res.reason == "collision" else 0)
        theirs = int(upstream_fn(world, (task.start[0], task.start[1]), " ".join(acts), task.height, task.width))
        if ours != theirs:
            raise ContractError(f"Upstream parity mismatch: ours={ours}, theirs={theirs}, acts={acts}")
        checked += 1
    return {
        "checked_canonical": checked,
        "non_canonical_illegal_extensions": non_canonical_skipped,
        "upstream_sha256": sha,
        "parity": "100%",
    }
