# 定义迷宫的走路规则。制作题目时可以用它找最短路，检查答案时可以用它逐步模拟路线，找出第一处错误。

"""Pure-stdlib grid primitives, D4 canonical hashing, strict 1-based executor,
ContextVar anti-leakage guard, shortest-path geometry, and Layer-2 AST parity.

Zero third-party dependencies (never imports torch or transformers).
"""

from __future__ import annotations


import ast
import contextvars
import hashlib
import json
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

# 这里约定地图和动作的写法。数据构造、模型输出解析、最终评分都要用同一套规则。
SCHEMA_VERSION = "3.0"
OFFICIAL_PPNL_COMMIT = "5fd0376fc50ae9860bc986085165ebac5675fd44"
OFFICIAL_EXECUTOR_SHA256 = (
    "375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4"
)

# 动作的顺序还有两个用途：给方向编号，以及在多条最短路并列时决定先试哪一条。
CANONICAL_ACTIONS: Tuple[str, ...] = ("up", "down", "left", "right")
ACTION_INDEX: Dict[str, int] = {a: i for i, a in enumerate(CANONICAL_ACTIONS)}
# 在训练数据里故意塞入 jump，让验证器有机会学到“非法动作”这一类错误。
UNKNOWN_ACTION_TOKEN = "jump"
MAX_CANDIDATE_OVERHEAD = 2

VALID_REASONS: Tuple[str, ...] = (
    "collision",
    "out_of_bounds",
    "illegal_action",
    "goal_not_reached",
)
VALID_EDIT_TYPES: Tuple[str, ...] = ("substitute", "delete", "insert", "truncate")
# 坐标写成 (行, 列)，左上角是 (0, 0)。向下加一行，向右加一列。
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

# 旧实验目录里存着历史结果。下面的输出路径检查会保护这些目录，避免新实验写错地方。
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
# 这个开关只影响当前运行上下文。Arm S 自己判断路线时要关掉规则执行器，交卷后评分时再用它。
_ONLINE_EXECUTOR_FORBIDDEN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "v3_online_executor_forbidden", default=False
)


# 所有 V3 自定义错误都继承这个类，调用方可以统一捕获。
class V3Error(Exception):
    """Base exception for V3 contracts, data audits, and scoring."""


# 输入、文件位置或实验流程违反约定时，抛出这个更具体的错误。
class ContractError(V3Error):
    """Raised on any isolation, schema, budget, or guard violation."""


# 用 with 包住 Arm S 的决策过程。即使它间接调用了 execute，也会在 execute 的入口被拦住。
@contextmanager
def forbid_online_executor() -> Iterator[None]:
    """Context-local runtime guard ensuring Arm S never calls execute()."""
    token = _ONLINE_EXECUTOR_FORBIDDEN.set(True)
    try:
        yield
    finally:
        # 恢复进入前的开关值。即使中途抛出异常或嵌套使用 with，也不会影响后面的评分。
        _ONLINE_EXECUTOR_FORBIDDEN.reset(token)


# 写文件之前先展开相对路径和链接，再检查最终位置，防止通过 .. 绕出指定的输出目录。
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
    # 只有 p 确实位于 artifacts/v3 下面时，才能得到相对于该目录的路径。
    try:
        p.relative_to(v3_root)
    except ValueError as exc:
        raise ContractError(f"V3 output must stay under {v3_root}, got {p}") from exc
    return p


# 给同一份结构化数据生成稳定的指纹。先排好字典键，避免仅仅因为字段顺序不同就算出不同的值。
def sha256_canon(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# 按文件实际字节计算指纹。分块读取，核对大模型权重时也只需一次读入一小段。
def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# 一道题对模型公开的部分：地图大小、每格内容和起终点。参考答案、首错标签留在外层样本记录里。
@dataclass(frozen=True)
class TaskView:
    """Public grid task visible to models and executor."""

    height: int
    width: int
    cells: Tuple[Tuple[int, ...], ...]
    start: Coord
    goal: Coord

    # 从 JSON 读入的是列表，转成元组后，多个候选可以安全共用同一张地图。
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TaskView":
        return cls(
            height=int(d["height"]),
            width=int(d["width"]),
            cells=tuple(tuple(int(v) for v in r) for r in d["cells"]),
            start=(int(d["start"][0]), int(d["start"][1])),
            goal=(int(d["goal"][0]), int(d["goal"][1])),
        )

    # 写回 JSON 时把坐标和每一行格子还原为列表。
    def to_dict(self) -> Dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "cells": [list(r) for r in self.cells],
            "start": list(self.start),
            "goal": list(self.goal),
        }

    # 返回所有障碍物的原图坐标，供提示词模块描述它们相对起点的位置。
    def obstacles(self) -> Tuple[Coord, ...]:
        return tuple(
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.cells[r][c] == 1
        )


# 执行一条路线会得到这份记录。feasible 只要求每步都能走，valid 还要求走完时正好在终点。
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

    # attempted_position 是出错时想去的格子，trace 只记起点和真正走到的格子。非法动作可能没有目标格。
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


# 原图指纹只看地图形状和障碍布局。同一张图换起点或终点，仍属于同一个环境。
def compute_raw_env_hash(cells: Sequence[Sequence[int]]) -> str:
    return sha256_canon({"h": len(cells), "w": len(cells[0]), "cells": [list(r) for r in cells]})


# 划分训练集和测试集前，把旋转或镜像后相同的方形地图归为一组，避免同一布局换个方向又出现。
def compute_d4_canonical_env_hash(cells: Sequence[Sequence[int]]) -> str:
    """Collapse all 8 D4 symmetries (4 rotations x 2 reflections) into one hash."""
    cur = tuple(tuple(int(v) for v in row) for row in cells)
    variants: List[Tuple[Tuple[int, ...], ...]] = []
    # 每轮保存当前图及其左右镜像，再转 90 度。四轮一共得到八种摆法，合称 D4 对称。
    for _ in range(4):
        variants.append(cur)
        variants.append(tuple(tuple(reversed(row)) for row in cur))
        nr, nc = len(cur), len(cur[0])
        cur = tuple(tuple(cur[nr - 1 - r][c] for r in range(nr)) for c in range(nc))
    # 所有等价摆法都挑出同一份字典序最小的矩阵作为代表，再计算组指纹。
    return sha256_canon({"h": len(cells), "w": len(cells[0]), "d4": [list(r) for r in min(variants)]})


# 忽略障碍时至少要走的步数，等于纵向距离加横向距离。后面用它判断是否必须绕远。
def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# 给定一串动作，逐步模拟到第一处错误或路线结束。它只检查给定路线，找最短路由下面的 BFS 负责。
def execute(task: TaskView, actions: Sequence[str]) -> ExecutionResult:
    """Strict 1-based single-goal grid executor (stops immediately on first error)."""
    # Arm S 选路线时只能靠神经验证器。这里一旦触发，就说明有人把规则检查接进了决策过程。
    if _ONLINE_EXECUTOR_FORBIDDEN.get():
        raise ContractError("Online executor called inside forbid_online_executor() guard.")
    pos: Coord = task.start
    trace: List[Coord] = [pos]
    # 坐标从 0 开始，报告“第几步”从 1 开始。例如第一步出错，已完成的步数就是 0。
    for step_idx, raw in enumerate(actions, start=1):
        tok = str(raw).strip()
        # 连方向词都认不出来时，当前位置不变，也没有可以尝试的新格子。
        if tok not in MOVES:
            return ExecutionResult(
                False, False, step_idx, "illegal_action", step_idx - 1, pos, tok, None, tuple(trace)
            )
        # 先算想去的格子，再查边界，最后查障碍。先查边界也避免 Python 把负下标当成从尾部取值。
        nxt = (pos[0] + MOVES[tok][0], pos[1] + MOVES[tok][1])
        if not (0 <= nxt[0] < task.height and 0 <= nxt[1] < task.width):
            return ExecutionResult(
                False, False, step_idx, "out_of_bounds", step_idx - 1, pos, tok, nxt, tuple(trace)
            )
        if task.cells[nxt[0]][nxt[1]] == 1:
            return ExecutionResult(
                False, False, step_idx, "collision", step_idx - 1, pos, tok, nxt, tuple(trace)
            )
        # 两项检查都通过，才真正移动。trace[0] 是起点，trace[t] 是成功走完 t 步后的位置。
        pos = nxt
        trace.append(pos)
    # 路线全部走完才检查终点。中间经过终点又离开，也算最终没有到达。
    if pos == task.goal:
        return ExecutionResult(True, True, None, None, len(actions), pos, None, None, tuple(trace))
    # 每步都合法但停错地方，把“停止”当成第 L+1 步的错误，供修复器继续补路。
    return ExecutionResult(
        False, True, len(actions) + 1, "goal_not_reached", len(actions), pos, "END", None, tuple(trace)
    )


# 离线制作答案时，从终点反向做广度优先搜索（BFS），一次得到各个可达格子到终点的最短距离。
def bfs_dist_to_goal(task: TaskView) -> Dict[Coord, int]:
    """Shortest distance from every reachable cell to goal (offline labeling only)."""
    dist: Dict[Coord, int] = {task.goal: 0}
    q: deque[Coord] = deque([task.goal])
    # 队列先处理近处再处理远处。每步代价都是 1，所以第一次到达某格时就知道了它的最短距离。
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES.values():
            nr, nc = r + dr, c + dc
            in_b = 0 <= nr < task.height and 0 <= nc < task.width
            if in_b and task.cells[nr][nc] == 0 and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    return dist


# 从起点沿距离表往回走。每次选一个离终点近一格的邻居，就能拼出一条最短路线。
def shortest_path(task: TaskView) -> Optional[List[str]]:
    dist_g = bfs_dist_to_goal(task)
    # 起点没有被反向搜索访问到，说明两端不连通。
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


# 有多条一样短的路线时，优先挑转弯少的作为训练答案，让同一张图的标签更稳定。
def min_turn_shortest_path(task: TaskView) -> Optional[List[str]]:
    """Deterministic shortest path minimizing turns (tie-broken strictly by CANONICAL_ACTIONS)."""
    dist_g = bfs_dist_to_goal(task)
    if task.start not in dist_g:
        return None
    memo: Dict[Tuple[Coord, Optional[str]], Tuple[int, Tuple[int, ...], Tuple[str, ...]]] = {}

    # 子问题是“从这个位置、沿上一步的朝向继续走，最少还要拐几次弯”。记下结果可以避免重复搜索。
    def _dp(pos: Coord, prev: Optional[str]) -> Tuple[int, Tuple[int, ...], Tuple[str, ...]]:
        if pos == task.goal:
            return (0, (), ())
        key = (pos, prev)
        if key not in memo:
            cands = []
            for act in CANONICAL_ACTIONS:
                nxt = (pos[0] + MOVES[act][0], pos[1] + MOVES[act][1])
                # 只考虑让剩余距离减一的邻格，确保减少转弯不会增加步数。
                if dist_g.get(nxt) == dist_g[pos] - 1:
                    rt, r_idx, rp = _dp(nxt, act)
                    # 第一步没有原来的朝向。从第二步起，方向变化才算一次转弯。
                    turns = rt + (0 if prev in (None, act) else 1)
                    cands.append((turns, (ACTION_INDEX[act],) + r_idx, (act,) + rp))
            # 元组先比转弯数，再比方向编号序列。最后一项保留真正要交给模型学习的动作。
            memo[key] = min(cands)
        return memo[key]

    return list(_dp(task.start, None)[2])


# 最简单的参照走法是先上下走到目标行，再左右走到目标列。这一步暂时忽略中途有没有墙。
def row_first_manhattan(task: TaskView) -> List[str]:
    dr, dc = task.goal[0] - task.start[0], task.goal[1] - task.start[1]
    vert = ["down"] * dr if dr > 0 else ["up"] * (-dr)
    horz = ["right"] * dc if dc > 0 else ["left"] * (-dc)
    return vert + horz


# 按题目难度分组。先试上面那条固定路线，走通了就记为 rf_valid。
def classify_rf_stratum(task: TaskView, shortest_len: Optional[int] = None) -> str:
    if execute(task, row_first_manhattan(task)).valid:
        return "rf_valid"
    # 失败后看最短路长度。等于直线网格距离时调换动作顺序就够了，超过时必须多走几步绕路。
    l_star = shortest_len if shortest_len is not None else len(shortest_path(task) or [])
    return "rf_fail_reorder" if l_star == manhattan(task.start, task.goal) else "rf_fail_detour"


# 一条参考路线只展示一种走法。这个可选训练标签会列出每一步所有仍能走最短路的方向。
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


# 可选的辅助训练题：在每次出发前，分别标出上、下、左、右四个邻格是空地、障碍还是越界。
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


# 反向规划得到的是终点到起点的路线。倒着读并逐步反向，例如 left、up 变为 down、right。
def reverse_invert_actions(actions: Sequence[str]) -> List[str]:
    """Pure action-sequence reversal + direction inversion (no dummy TaskView)."""
    return [INVERSE_MOVE.get(a, a) for a in reversed(actions)]


# 交换起终点，保留同一张障碍图。若同时给了动作，也把它们转换到新方向。
def invert_task_and_plan(
    task: TaskView, actions: Optional[Sequence[str]] = None
) -> Tuple[TaskView, Optional[List[str]]]:
    """Swap start <-> goal and optionally reverse+invert actions."""
    rev_task = TaskView(task.height, task.width, task.cells, start=task.goal, goal=task.start)
    return rev_task, (None if actions is None else reverse_invert_actions(actions))


# 核对课程执行器版本后，只取出需要的 is_goal 函数及相关导入，避免启动上游脚本的主流程。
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
    # AST 是 Python 解析后的代码结构。这里按函数名定位代码块，减少对源文件排版的依赖。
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


# 让本地执行器和官方实现检查同一批路线。如果两边对同一案例的返回码不同，就停止审计并报错。
def audit_upstream_parity(
    cases: Sequence[Tuple[TaskView, Sequence[str]]], executor_path: Path | str
) -> Dict[str, Any]:
    """Assert 100% return-code parity on canonical 4-action cases and count illegal extensions."""
    upstream_fn, sha = load_upstream_is_goal(executor_path)
    checked = 0
    non_canonical_skipped = 0
    for task, acts in cases:
        # 官方对照只覆盖四种标准方向。人为构造的非法词单独计数，避免把它们算进已核对的样本。
        if any(a not in MOVES for a in acts):
            non_canonical_skipped += 1
            continue
        # 官方地图用 2 和 3 表示起点和终点，在副本上标记以保留原图。
        world = [list(r) for r in task.cells]
        world[task.start[0]][task.start[1]] = 2
        if task.start != task.goal:
            world[task.goal[0]][task.goal[1]] = 3
        res = execute(task, acts)
        # 把本地详细结果压成官方返回码：成功为 1，撞墙为 2，其余失败为 0。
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
