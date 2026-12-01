"""Official PPNL 6x6 single-goal importer (used on formal RTX 4060 Ti build).

Implements v2.2 §3.1 ingestion & filtering rules:
- Reads the 4 pinned single_goal 6x6 files from commit 5fd0376fc50ae9860bc986085165ebac5675fd44.
- Uses `agent_as_a_point` (never `agent_has_direction`).
- Restores world cells 2 (start) and 3 (goal) to walkable 0; derives unique start/goal.
- Filters malformed encoding, non-6x6, non-single-goal, start/goal OOB or on obstacle,
  start == goal, unreachable goal, and shortest_length < 3, recording exact rejection counts.
- Deduplicates environments by full 64-hex `env_hash` and tasks by `task_hash`, merging `source_refs`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from p6_core.errors import ContractError, DatasetError
from p6_core.executor import shortest_path
from p6_core.hashing import compute_env_hash, compute_task_hash, file_sha256, is_strict_int
from p6_core.synthetic import RawTaskRecord
from p6_core.types import TaskView
from .upstream_parity import OFFICIAL_PPNL_COMMIT

OFFICIAL_6X6_FILES: Tuple[Tuple[str, str], ...] = (
    ("1_train_set_6x6_samples.json", "train"),
    ("1dev_set_6x6_samples.json", "dev"),
    ("1_goals_test_seen_6x6_samples.json", "test_seen"),
    ("1goals_unseen_6x6_samples.json", "test_unseen"),
)


def _extract_world_start_goal(
    world: Sequence[Sequence[int]],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, int], Tuple[int, int], int]:
    """Validate upstream world encoding (0/1/2/3) and convert to 0/1 cells + start/goal."""
    starts: List[Tuple[int, int]] = []
    goals: List[Tuple[int, int]] = []
    obs_count = 0
    cells: List[Tuple[int, ...]] = []

    for r, row in enumerate(world):
        clean_row: List[int] = []
        for c, val in enumerate(row):
            if not is_strict_int(val) or val not in (0, 1, 2, 3):
                raise DatasetError(f"Illegal upstream cell value {val!r} at ({r},{c})")
            if val == 1:
                clean_row.append(1)
                obs_count += 1
            elif val == 2:
                starts.append((r, c))
                clean_row.append(0)
            elif val == 3:
                goals.append((r, c))
                clean_row.append(0)
            else:
                clean_row.append(0)
        cells.append(tuple(clean_row))

    if len(starts) != 1 or len(goals) != 1:
        raise DatasetError(
            f"Non-single-goal world: {len(starts)} starts, {len(goals)} goals."
        )
    return tuple(cells), starts[0], goals[0], obs_count


def import_official_ppnl_6x6(
    single_goal_dir: Path | str,
    *,
    commit: str = OFFICIAL_PPNL_COMMIT,
    min_shortest_len: int = 3,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[RawTaskRecord]], Dict[str, Any]]:
    """Import, validate, filter, and deduplicate the 4 official PPNL 6x6 files."""
    base_dir = Path(single_goal_dir)
    if not base_dir.is_dir():
        raise ContractError(f"Official single_goal directory not found: {base_dir}")

    envs_by_hash: Dict[str, Dict[str, Any]] = {}
    tasks_by_hash: Dict[str, RawTaskRecord] = {}
    source_file_hashes: Dict[str, str] = {}
    filter_counts: Dict[str, int] = {
        "total_raw_records": 0,
        "bad_encoding_or_shape": 0,
        "non_single_goal_or_mismatch": 0,
        "start_equals_goal": 0,
        "unreachable": 0,
        "shortest_len_lt_min": 0,
        "duplicate_task_merged": 0,
        "accepted_unique_tasks": 0,
    }

    for filename, orig_split in OFFICIAL_6X6_FILES:
        fpath = base_dir / filename
        if not fpath.is_file():
            raise ContractError(f"Missing required official PPNL file: {fpath}")
        fsha = file_sha256(fpath)
        source_file_hashes[filename] = fsha
        records = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise DatasetError(f"Expected JSON list in {fpath}")

        for rec_idx, rec in enumerate(records):
            filter_counts["total_raw_records"] += 1
            world = rec.get("world")
            if (
                not isinstance(world, list)
                or len(world) != 6
                or any(not isinstance(row, list) or len(row) != 6 for row in world)
            ):
                filter_counts["bad_encoding_or_shape"] += 1
                continue

            try:
                cells, start, goal, obs_count = _extract_world_start_goal(world)
            except DatasetError:
                filter_counts["non_single_goal_or_mismatch"] += 1
                continue

            # If explicit start/goals metadata exists, verify exact agreement with world.
            if "start" in rec and tuple(rec["start"]) != start:
                filter_counts["non_single_goal_or_mismatch"] += 1
                continue
            if "goals" in rec:
                goals_field = rec["goals"]
                if not isinstance(goals_field, list) or len(goals_field) != 1 or tuple(goals_field[0]) != goal:
                    filter_counts["non_single_goal_or_mismatch"] += 1
                    continue

            if start == goal:
                filter_counts["start_equals_goal"] += 1
                continue

            tv = TaskView(height=6, width=6, cells=cells, start=start, goal=goal)
            bfs_ref = shortest_path(tv)
            if bfs_ref is None:
                filter_counts["unreachable"] += 1
                continue
            if len(bfs_ref) < min_shortest_len:
                filter_counts["shortest_len_lt_min"] += 1
                continue

            eh = compute_env_hash(6, 6, cells)
            th = compute_task_hash(eh, start, goal)
            src_ref = {
                "repo": "MohamedAghzal/llms-as-path-planners",
                "commit": commit,
                "source_file": f"single_goal/{filename}",
                "source_sha256": fsha,
                "source_record_index": rec_idx,
                "original_split": orig_split,
                "upstream_seed": None,
                "upstream_seed_note": "unknown",
            }

            if eh not in envs_by_hash:
                env_id = f"ppnl_6x6_{len(envs_by_hash) + 1:05d}"
                envs_by_hash[eh] = {
                    "env_id": env_id,
                    "env_hash": eh,
                    "height": 6,
                    "width": 6,
                    "cells": [list(row) for row in cells],
                    "obstacle_count": obs_count,
                    "source_refs": [src_ref],
                }
            else:
                envs_by_hash[eh]["source_refs"].append(src_ref)

            if th in tasks_by_hash:
                existing = tasks_by_hash[th]
                tasks_by_hash[th] = RawTaskRecord(
                    env_id=existing.env_id,
                    env_hash=existing.env_hash,
                    task_id=existing.task_id,
                    task_hash=existing.task_hash,
                    task=existing.task,
                    reference_actions=existing.reference_actions,
                    shortest_length=existing.shortest_length,
                    obstacle_count=existing.obstacle_count,
                    source_refs=existing.source_refs + (src_ref,),
                )
                filter_counts["duplicate_task_merged"] += 1
            else:
                env_id = envs_by_hash[eh]["env_id"]
                task_id = f"{env_id}_t{len(tasks_by_hash) + 1:05d}"
                tasks_by_hash[th] = RawTaskRecord(
                    env_id=env_id,
                    env_hash=eh,
                    task_id=task_id,
                    task_hash=th,
                    task=tv,
                    reference_actions=tuple(bfs_ref),
                    shortest_length=len(bfs_ref),
                    obstacle_count=obs_count,
                    source_refs=(src_ref,),
                )
                filter_counts["accepted_unique_tasks"] += 1

    tasks_by_env_hash: Dict[str, List[RawTaskRecord]] = {eh: [] for eh in envs_by_hash}
    for rec in sorted(tasks_by_hash.values(), key=lambda r: (r.env_hash, r.task_hash)):
        tasks_by_env_hash[rec.env_hash].append(rec)

    meta = {
        "repo": "MohamedAghzal/llms-as-path-planners",
        "commit": commit,
        "source_file_sha256": source_file_hashes,
        "n_unique_envs": len(envs_by_hash),
        "filter_counts": filter_counts,
    }
    return envs_by_hash, tasks_by_env_hash, meta
