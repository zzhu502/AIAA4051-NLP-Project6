"""Geometric-prior synthetic grid pool generator (practice track & optional HxW stress sets).

Key properties (v2.2 §2.1):
- Generates unique HxW environments strictly from geometric prior (default 6x6, 1-5 obstacles,
  reachable tasks with L* >= 3) — NEVER reads official dev/test distributions.
- Supports one-way 64-hex `forbidden_env_hashes` exclusion set to guarantee 0 overlap with
  official PPNL obstacle layouts.
- Supports arbitrary HxW dimensions and obstacle density (e.g. dense 6x6 or 7x7).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .errors import DatasetError
from .executor import BFS_ACTION_ORDER, MOVES, shortest_path
from .hashing import compute_env_hash, compute_task_hash, derive_seed
from .types import Coord, TaskView


@dataclass(frozen=True)
class RawTaskRecord:
    """Environment + start/goal + deterministic BFS shortest path ready for dataset building."""

    env_id: str
    env_hash: str
    task_id: str
    task_hash: str
    task: TaskView
    reference_actions: Tuple[str, ...]
    shortest_length: int
    obstacle_count: int
    source_refs: Tuple[Dict[str, Any], ...]


def length_bin(shortest_length: int) -> str:
    """Contract B3 fixed shortest-length bins: '3-4', '5-6', '7+'."""
    if shortest_length < 3:
        raise DatasetError(f"Task shortest_length {shortest_length} < 3 not eligible.")
    if shortest_length <= 4:
        return "3-4"
    if shortest_length <= 6:
        return "5-6"
    return "7+"


def _all_reachable_from(
    height: int,
    width: int,
    cells: Tuple[Tuple[int, ...], ...],
    start: Coord,
) -> Dict[Coord, int]:
    """Single-source BFS distances on an HxW grid."""
    dist: Dict[Coord, int] = {start: 0}
    queue: deque[Coord] = deque([start])
    while queue:
        r, c = queue.popleft()
        d = dist[(r, c)]
        for action in BFS_ACTION_ORDER:
            dr, dc = MOVES[action]
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and cells[nr][nc] == 0:
                nxt = (nr, nc)
                if nxt not in dist:
                    dist[nxt] = d + 1
                    queue.append(nxt)
    return dist


def generate_synthetic_pool(
    *,
    num_envs: int = 817,
    height: int = 6,
    width: int = 6,
    min_obstacles: int = 1,
    max_obstacles: int = 5,
    min_shortest_len: int = 3,
    tasks_per_env: int = 24,
    base_seed: int = 405199,
    forbidden_env_hashes: AbstractSet[str] = frozenset(),
    source_tag: str = "synthetic_practice_v2.2",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[RawTaskRecord]], Dict[str, Any]]:
    """Generate a deterministic, deduplicated synthetic grid pool.

    Returns:
        envs_by_hash: mapping env_hash -> env metadata dict
        tasks_by_env_hash: mapping env_hash -> list of RawTaskRecord (L* >= min_shortest_len)
        stats: generation audit counters (rejected_forbidden, rejected_duplicate, bin_counts, etc.)
    """
    if num_envs <= 0:
        raise DatasetError(f"num_envs must be positive, got {num_envs}")
    total_cells = height * width
    if not (0 <= min_obstacles <= max_obstacles < total_cells - 1):
        raise DatasetError(
            f"Invalid obstacle range [{min_obstacles}, {max_obstacles}] for {height}x{width} grid."
        )

    env_rng = random.Random(derive_seed(base_seed, "synthetic_env_pool", f"{height}x{width}"))
    all_coords: List[Coord] = [(r, c) for r in range(height) for c in range(width)]

    envs_by_hash: Dict[str, Dict[str, Any]] = {}
    tasks_by_env_hash: Dict[str, List[RawTaskRecord]] = {}

    rejected_forbidden = 0
    rejected_duplicate = 0
    rejected_insufficient_tasks = 0
    bin_counts: Dict[str, int] = {"3-4": 0, "5-6": 0, "7+": 0}
    obstacle_hist: Dict[int, int] = {}

    attempts = 0
    max_attempts = max(num_envs * 50, 5000)

    while len(envs_by_hash) < num_envs:
        attempts += 1
        if attempts > max_attempts:
            raise DatasetError(
                f"Unable to generate {num_envs} unique synthetic environments after {max_attempts} attempts."
            )

        n_obs = env_rng.randint(min_obstacles, max_obstacles)
        obs_coords = set(env_rng.sample(all_coords, n_obs))
        cells = tuple(
            tuple(1 if (r, c) in obs_coords else 0 for c in range(width))
            for r in range(height)
        )
        eh = compute_env_hash(height, width, cells)
        if eh in forbidden_env_hashes:
            rejected_forbidden += 1
            continue
        if eh in envs_by_hash:
            rejected_duplicate += 1
            continue

        free_cells = [coord for coord in all_coords if coord not in obs_coords]
        # Enumerate reachable pairs with distance >= min_shortest_len cleanly.
        eligible_pairs: List[Tuple[Coord, Coord, int]] = []
        for s in free_cells:
            dists = _all_reachable_from(height, width, cells, s)
            for g, d in dists.items():
                if d >= min_shortest_len:
                    eligible_pairs.append((s, g, d))

        if len(eligible_pairs) < min(tasks_per_env, 1):
            rejected_insufficient_tasks += 1
            continue

        env_seq = len(envs_by_hash) + 1
        env_id = f"syn_env_{height}x{width}_{env_seq:05d}"

        task_rng = random.Random(derive_seed(base_seed, "synthetic_env_tasks", eh))
        chosen_pairs = (
            task_rng.sample(eligible_pairs, tasks_per_env)
            if len(eligible_pairs) > tasks_per_env
            else list(eligible_pairs)
        )
        # Sort stably by (start, goal) before assigning task IDs.
        chosen_pairs.sort(key=lambda x: (x[0], x[1]))

        src_ref = {
            "repo": source_tag,
            "commit": "synthetic-local",
            "source_file": f"synthetic_{height}x{width}_obs{min_obstacles}_{max_obstacles}",
            "source_sha256": eh,
            "source_record_index": env_seq - 1,
            "original_split": "synthetic",
            "upstream_seed": base_seed,
        }

        env_tasks: List[RawTaskRecord] = []
        for t_idx, (s, g, expected_d) in enumerate(chosen_pairs, start=1):
            tv = TaskView(height=height, width=width, cells=cells, start=s, goal=g)
            ref = shortest_path(tv)
            if ref is None or len(ref) != expected_d:
                raise DatasetError("BFS length mismatch during synthetic pool generation.")
            th = compute_task_hash(eh, s, g)
            rec = RawTaskRecord(
                env_id=env_id,
                env_hash=eh,
                task_id=f"{env_id}_t{t_idx:03d}",
                task_hash=th,
                task=tv,
                reference_actions=tuple(ref),
                shortest_length=len(ref),
                obstacle_count=n_obs,
                source_refs=(src_ref,),
            )
            env_tasks.append(rec)
            bin_counts[length_bin(len(ref))] += 1

        envs_by_hash[eh] = {
            "env_id": env_id,
            "env_hash": eh,
            "height": height,
            "width": width,
            "cells": [list(row) for row in cells],
            "obstacle_count": n_obs,
            "source_refs": [src_ref],
        }
        tasks_by_env_hash[eh] = env_tasks
        obstacle_hist[n_obs] = obstacle_hist.get(n_obs, 0) + 1

    total_tasks = sum(bin_counts.values())
    bin_ratios = {
        k: (v / total_tasks if total_tasks > 0 else 0.0) for k, v in bin_counts.items()
    }
    stats = {
        "num_envs": len(envs_by_hash),
        "total_tasks": total_tasks,
        "attempts": attempts,
        "rejected_forbidden": rejected_forbidden,
        "rejected_duplicate": rejected_duplicate,
        "rejected_insufficient_tasks": rejected_insufficient_tasks,
        "obstacle_hist": dict(sorted(obstacle_hist.items())),
        "bin_counts": bin_counts,
        "bin_ratios": bin_ratios,
        "forbidden_checked_count": len(forbidden_env_hashes),
        "forbidden_overlap_count": len(set(envs_by_hash.keys()).intersection(forbidden_env_hashes)),
    }
    return envs_by_hash, tasks_by_env_hash, stats
