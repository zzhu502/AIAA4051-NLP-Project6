"""Two-layer upstream PPNL `is_goal` parity verifier (v2.2 §6).

- Layer 1 (offline): verifies strict executor mapping (valid->1, collision->2,
  out_of_bounds/goal_not_reached->0) against the documented upstream `is_goal` spec
  (0=empty, 1=obstacle, 2=start, 3=goal; unknown tokens ignored), plus explicit
  divergence checks for illegal tokens (`jump right right`), uppercase, and merged words.
- Layer 2 (formal mandatory gate): verifies real `executor-point-sg.py` file SHA-256
  against the pinned commit hash, extracts ONLY the `is_goal` FunctionDef via `ast`
  (never executing top-level file I/O), and checks parity across all canonical 4-action routes.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from p6_core.errors import ContractError, DatasetError
from p6_core.executor import MOVES, execute, validate_task
from p6_core.hashing import file_sha256
from p6_core.types import ExecutionResult, TaskView

OFFICIAL_PPNL_COMMIT = "5fd0376fc50ae9860bc986085165ebac5675fd44"
OFFICIAL_EXECUTOR_SHA256 = (
    "375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4"
)


def task_to_upstream_world(task: TaskView) -> List[List[int]]:
    """Convert internal TaskView (0/1 cells + separate start/goal) to upstream PPNL world.

    Upstream encoding: 0=empty, 1=obstacle, 2=start, 3=goal.
    """
    validate_task(task)
    world = [list(row) for row in task.cells]
    sr, sc = task.start[0], task.start[1]
    gr, gc = task.goal[0], task.goal[1]
    world[sr][sc] = 2
    if (sr, sc) != (gr, gc):
        world[gr][gc] = 3
    return world


def strict_result_to_upstream_code(res: ExecutionResult) -> int:
    """Expected upstream `is_goal` return code for canonical 4-action routes."""
    if res.valid:
        return 1
    if res.reason == "collision":
        return 2
    return 0


def reference_upstream_is_goal_spec(
    world: Sequence[Sequence[int]],
    actions_text: str,
) -> int:
    """Offline Layer-1 reference implementation of documented upstream `is_goal` semantics.

    Behavior verified against PPNL commit 5fd0376fc50ae9860bc986085165ebac5675fd44:
    - 0=empty, 1=obstacle, 2=start, 3=goal; up=r-1, down=r+1, left=c-1, right=c+1.
    - Returns 1=goal reached at end, 2=obstacle hit, 0=OOB or not at goal at end.
    - Unknown tokens (such as 'jump') are silently ignored rather than flagged.
    - Merged direction substrings (e.g. 'rightright') may be split in legacy parsing.
    """
    height = len(world)
    width = len(world[0])
    start = None
    goal = None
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

    # Legacy tokenizer splits on whitespace and greedily extracts adjacent known moves
    # inside merged lowercase tokens while ignoring unknown tokens.
    raw_tokens = actions_text.strip().lower().split()
    legacy_moves: List[str] = []
    for tok in raw_tokens:
        if tok in MOVES:
            legacy_moves.append(tok)
        else:
            # Split concatenated valid move words if the whole token consists of them
            pos_str = 0
            extracted: List[str] = []
            while pos_str < len(tok):
                matched = False
                for mv in ("up", "down", "left", "right"):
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
    """Layer-2 loader: verify file SHA-256 and AST-extract ONLY `is_goal` (no top-level I/O).

    Raises ContractError if file is missing, SHA-256 mismatches, or `is_goal` is absent.
    """
    p = Path(executor_path)
    if not p.is_file():
        raise ContractError(f"Upstream executor file not found: {p}")

    actual_sha = file_sha256(p)
    if verify_sha256 and actual_sha != expected_sha256:
        raise ContractError(
            f"Upstream executor SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    source = p.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(p))

    fn_node: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "is_goal":
            fn_node = node
            break

    if fn_node is None:
        raise ContractError(f"Function `is_goal` not found in {p}")

    # Only include imports actually referenced inside `is_goal` (avoids unused third-party
    # imports such as `pandas` at top level of upstream executor-point-sg.py).
    used_names: Set[str] = {
        n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name)
    }
    target_nodes: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound_names = {
                alias.asname or alias.name.split(".")[0] for alias in node.names
            }
            if bound_names & used_names:
                target_nodes.append(node)
    target_nodes.append(fn_node)

    isolated_module = ast.Module(body=target_nodes, type_ignores=[])
    ast.fix_missing_locations(isolated_module)
    code_obj = compile(isolated_module, filename=str(p), mode="exec")
    ns: Dict[str, Any] = {}
    exec(code_obj, ns)
    return ns["is_goal"], actual_sha


def _invoke_upstream_is_goal(
    is_goal_fn: Callable[..., Any],
    task: TaskView,
    actions: Sequence[str],
) -> int:
    """Invoke either our 2-arg reference spec or real upstream 5-arg PPNL `is_goal`."""
    world = task_to_upstream_world(task)
    actions_str = " ".join(actions)
    params = list(inspect.signature(is_goal_fn).parameters.values())
    if len(params) == 5:
        # Real upstream PPNL signature: is_goal(grid, pos, actions, nx, ny)
        return int(
            is_goal_fn(
                world,
                (task.start[0], task.start[1]),
                actions_str,
                task.height,
                task.width,
            )
        )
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
    """Compare strict `execute()` against upstream `is_goal` across a batch of routes.

    - Canonical 4-action routes (`all(tok in MOVES for tok in actions)`) MUST match 100%;
      any discrepancy immediately raises ContractError.
    - Non-canonical routes (containing illegal tokens, uppercase, merged tokens) log both
      upstream return code and strict ExecutionResult and summarize discrepancies without
      crashing, preserving `insert('jump')` coverage per v2.2 §6.
    """
    layer = "layer1_offline_spec"
    sha_verified: Optional[str] = None
    fn: Callable[..., Any]

    env_path = os.environ.get("PPNL_EXECUTOR_PATH") if require_real_file else None
    resolved_path = executor_path or env_path

    if is_goal_fn is not None:
        fn = is_goal_fn
        layer = "custom_callable"
    elif resolved_path is not None:
        fn, sha_verified = load_upstream_is_goal_from_file(resolved_path, verify_sha256=True)
        layer = "layer2_real_file_ast"
    elif require_real_file:
        raise ContractError(
            "Formal parity check requires real upstream executor-point-sg.py "
            "(provide executor_path or set PPNL_EXECUTOR_PATH)."
        )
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
        is_canonical = all(tok in MOVES for tok in actions)

        if is_canonical:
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
