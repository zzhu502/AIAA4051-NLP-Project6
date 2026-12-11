"""Pure-stdlib PPNL importer, edit engine, mother-pool dataset builder, read-whitelist loader,
training budget manifest auditor, and Step-5 locked dense-test builder.

Zero third-party dependencies.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .executor import (
    BFS_ACTION_ORDER,
    ContractError,
    DatasetError,
    EditOp,
    ExecutionResult,
    INVERSE_MOVE,
    MAX_CANDIDATE_OVERHEAD,
    MOVES,
    OFFICIAL_PPNL_COMMIT,
    RawTaskRecord,
    SCHEMA_VERSION,
    STANDARD_SPLITS,
    TaskView,
    UNKNOWN_ACTION_TOKEN,
    VALID_EDIT_TYPES,
    VALID_REASONS,
    VALID_TASKS,
    assert_safe_output_path,
    compute_candidate_id,
    compute_env_hash,
    compute_task_hash,
    derive_seed,
    execute,
    file_sha256,
    is_strict_int,
    random_shortest_path,
    sha256_canon,
    shortest_path,
)
from .parser import format_verdict

MAX_PROPOSALS_PER_SLOT = 500
BIN_DEVIATION_THRESHOLD = 0.10

OFFICIAL_6X6_FILES: Tuple[Tuple[str, str], ...] = (
    ("1_train_set_6x6_samples.json", "train"),
    ("1dev_set_6x6_samples.json", "dev"),
    ("1_goals_test_seen_6x6_samples.json", "test_seen"),
    ("1goals_unseen_6x6_samples.json", "test_unseen"),
)
SEALED_DENSE_FILENAME = "1_goals_test_unseen_6x6more_obstacles_samples.json"

ALLOWED_SPLITS_BY_MODE: Dict[str, AbstractSet[str]] = {
    "inner_val": frozenset({"train_sub", "inner_val"}),
    "dev": frozenset({"train", "dev"}),
    "test_once": frozenset({"train", "dev", "test_id", "test_ood", "test_dense"}),
}

REASON_EDIT_ROTATION: Dict[str, Tuple[str, ...]] = {
    "collision": ("substitute", "delete", "insert"),
    "out_of_bounds": ("substitute", "insert"),
    "illegal_action": ("substitute", "insert"),
    "goal_not_reached": ("substitute", "delete", "insert", "truncate"),
}


def length_bin(shortest_length: int) -> str:
    """Map BFS `shortest_length` (>= 3) to the B3 stratification bin (`3-4` | `5-6` | `7+`)."""
    if not is_strict_int(shortest_length) or shortest_length < 3:
        raise DatasetError(f"shortest_length must be int >= 3, got {shortest_length!r}")
    if shortest_length <= 4:
        return "3-4"
    if shortest_length <= 6:
        return "5-6"
    return "7+"


# ---------------------------------------------------------------------------
# Controlled Edit Engine (Single, Double, Round-Trip, and Optional Swap)
# ---------------------------------------------------------------------------


def get_single_edit_type(reason: str, slot_index_in_reason: int) -> str:
    """Deterministically rotate single-error edit types for a target failure `reason`."""
    if reason not in REASON_EDIT_ROTATION:
        raise ContractError(f"Unknown reason {reason!r}")
    table = REASON_EDIT_ROTATION[reason]
    return table[slot_index_in_reason % len(table)]


def get_double_edit_types(reason: str, slot_index_in_group: int) -> Tuple[str, str]:
    """Deterministically pair two edit types for OOD double-error slots (forbidding double `truncate`)."""
    if reason not in REASON_EDIT_ROTATION:
        raise ContractError(f"Unknown reason {reason!r}")
    table = REASON_EDIT_ROTATION[reason]
    n = len(table)
    type_a = table[slot_index_in_group % n]
    type_b = VALID_EDIT_TYPES[(slot_index_in_group // n) % 4]
    if type_a == "truncate" and type_b == "truncate":
        type_b = "substitute"
    return type_a, type_b


def build_round_trip(
    task: TaskView, base_actions: Sequence[str], rng: random.Random
) -> Optional[Tuple[List[str], Dict[str, Any]]]:
    """Construct a valid feasible_nonoptimal route of length L* + 2 via walkable round-trip."""
    base_exec = execute(task, base_actions)
    if not base_exec.valid:
        raise DatasetError("build_round_trip requires a valid base route.")
    L = len(base_actions)
    anchors = list(range(1, L + 2))
    rng.shuffle(anchors)
    for anchor in anchors:
        pos = base_exec.trace[anchor - 1]
        moves_shuffled = list(BFS_ACTION_ORDER)
        rng.shuffle(moves_shuffled)
        for mv in moves_shuffled:
            dr, dc = MOVES[mv]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < task.height and 0 <= nc < task.width and task.cells[nr][nc] == 0:
                inv = INVERSE_MOVE[mv]
                cand = list(base_actions[: anchor - 1]) + [mv, inv] + list(base_actions[anchor - 1 :])
                res = execute(task, cand)
                if res.valid and len(cand) == L + 2:
                    return cand, {"method": "round_trip", "anchor": anchor, "tokens": [mv, inv]}
    return None


def validate_edit_against_base(base_actions: Sequence[str], edit: EditOp) -> None:
    """Assert that a 1-based `EditOp` matches the anchor bounds and token expectations of `base_actions`."""
    L = len(base_actions)
    a = edit.anchor_original
    if edit.edit_type not in VALID_EDIT_TYPES:
        raise ContractError(f"Unknown edit_type: {edit.edit_type!r}")
    if edit.edit_type == "substitute":
        if not (1 <= a <= L) or tuple(edit.old_tokens) != (base_actions[a - 1],):
            raise ContractError(f"Invalid substitute anchor/old_tokens: {edit}")
        if len(edit.new_tokens) != 1 or edit.new_tokens[0] == edit.old_tokens[0] or edit.removed_suffix:
            raise ContractError(f"Invalid substitute tokens: {edit}")
    elif edit.edit_type == "delete":
        if not (1 <= a <= L) or tuple(edit.old_tokens) != (base_actions[a - 1],):
            raise ContractError(f"Invalid delete anchor/old_tokens: {edit}")
        if edit.new_tokens or edit.removed_suffix:
            raise ContractError(f"Invalid delete tokens: {edit}")
    elif edit.edit_type == "insert":
        if not (1 <= a <= L + 1) or edit.old_tokens or edit.removed_suffix or len(edit.new_tokens) != 1:
            raise ContractError(f"Invalid insert edit: {edit}")
    elif edit.edit_type == "truncate":
        expected = tuple(base_actions[a - 1 :])
        if not (1 <= a <= L) or tuple(edit.old_tokens) != expected or tuple(edit.removed_suffix) != expected or edit.new_tokens:
            raise ContractError(f"Invalid truncate edit: {edit}")


def apply_at_original_anchor(route: List[str], edit: EditOp) -> List[str]:
    """Apply one `EditOp` at its 1-based `anchor_original` index, returning a new action list."""
    idx = edit.anchor_original - 1
    out = list(route)
    if edit.edit_type == "substitute":
        out[idx] = edit.new_tokens[0]
    elif edit.edit_type == "delete":
        del out[idx]
    elif edit.edit_type == "insert":
        out.insert(idx, edit.new_tokens[0])
    elif edit.edit_type == "truncate":
        out = out[:idx]
    else:
        raise ContractError(f"Unknown edit_type: {edit.edit_type!r}")
    return out


def canonicalize_edit(base_actions: Sequence[str], edit: EditOp) -> EditOp:
    """Normalize equivalent edits (e.g., tail-run deletion -> `truncate`, leftmost identical anchor)."""
    validate_edit_against_base(base_actions, edit)
    base_list = list(base_actions)
    L = len(base_list)
    result = apply_at_original_anchor(base_list, edit)

    if len(result) < L and result == base_list[: len(result)]:
        trunc_anchor = len(result) + 1
        suffix = tuple(base_list[len(result) :])
        return EditOp(
            edit.edit_id, "truncate", trunc_anchor, suffix, (), suffix,
            edit.proposal_seed, edit.edit_order, edit.requested_reason, edit.solo_execution,
        )

    if edit.edit_type == "substitute":
        new_tok = edit.new_tokens[0]
        for cand_a in range(1, L + 1):
            if base_list[cand_a - 1] == new_tok:
                continue
            trial = list(base_list)
            trial[cand_a - 1] = new_tok
            if trial == result:
                return EditOp(
                    edit.edit_id, "substitute", cand_a, (base_list[cand_a - 1],), (new_tok,), (),
                    edit.proposal_seed, edit.edit_order, edit.requested_reason, edit.solo_execution,
                )
    elif edit.edit_type == "delete":
        for cand_a in range(1, L + 1):
            trial = list(base_list)
            del trial[cand_a - 1]
            if trial == result:
                return EditOp(
                    edit.edit_id, "delete", cand_a, (base_list[cand_a - 1],), (), (),
                    edit.proposal_seed, edit.edit_order, edit.requested_reason, edit.solo_execution,
                )
    elif edit.edit_type == "insert":
        new_tok = edit.new_tokens[0]
        for cand_a in range(1, L + 2):
            trial = list(base_list)
            trial.insert(cand_a - 1, new_tok)
            if trial == result:
                return EditOp(
                    edit.edit_id, "insert", cand_a, (), (new_tok,), (),
                    edit.proposal_seed, edit.edit_order, edit.requested_reason, edit.solo_execution,
                )
    return edit


def validate_double_edit_anchors(edits: Sequence[EditOp]) -> None:
    """Enforce OOD double-edit separation (`|a1 - a2| >= 2`, at most one `truncate`, non-truncate strictly earlier)."""
    if len(edits) != 2:
        raise ContractError(f"Expected 2 edits, got {len(edits)}")
    e1, e2 = edits[0], edits[1]
    if abs(e1.anchor_original - e2.anchor_original) < 2:
        raise ContractError(f"|a1 - a2| must be >= 2, got {e1.anchor_original} and {e2.anchor_original}")
    truncs = [e for e in (e1, e2) if e.edit_type == "truncate"]
    if len(truncs) > 1:
        raise ContractError("Double-edit allows at most one truncate.")
    if len(truncs) == 1:
        trunc_edit = truncs[0]
        other = e2 if trunc_edit is e1 else e1
        if other.anchor_original >= trunc_edit.anchor_original:
            raise ContractError("Non-truncate edit anchor must be strictly < truncate anchor.")


def replay_edits(base_actions: Sequence[str], edits: Sequence[EditOp]) -> Tuple[List[str], List[EditOp]]:
    """Deterministically replay 1 or 2 edits in descending `anchor_original` order so earlier indices stay invariant."""
    if len(edits) not in (1, 2):
        raise ContractError(f"replay_edits supports 1 or 2 edits, got {len(edits)}")
    for e in edits:
        validate_edit_against_base(base_actions, e)
    if len(edits) == 2:
        validate_double_edit_anchors(edits)

    ordered = sorted(edits, key=lambda e: e.anchor_original, reverse=True)
    route = list(base_actions)
    replayed_ops: List[EditOp] = []
    for order_idx, op in enumerate(ordered, start=1):
        route = apply_at_original_anchor(route, op)
        replayed_ops.append(
            EditOp(
                op.edit_id, op.edit_type, op.anchor_original, op.old_tokens, op.new_tokens,
                op.removed_suffix, op.proposal_seed, order_idx, op.requested_reason, op.solo_execution,
            )
        )
    return route, replayed_ops


def _sample_single_raw_edit(
    base_actions: Sequence[str],
    edit_type: str,
    *,
    rng: random.Random,
    edit_id: str,
    proposal_seed: int,
    requested_reason: str,
    force_unknown_token: bool = False,
    allow_unknown_token: bool = False,
) -> EditOp:
    L = len(base_actions)
    if edit_type == "substitute":
        anchor = rng.randint(1, L)
        old_tok = base_actions[anchor - 1]
        if force_unknown_token:
            new_tok = UNKNOWN_ACTION_TOKEN
        else:
            pool = [a for a in BFS_ACTION_ORDER if a != old_tok]
            if allow_unknown_token:
                pool.append(UNKNOWN_ACTION_TOKEN)
            new_tok = rng.choice(pool)
        raw = EditOp(edit_id, "substitute", anchor, (old_tok,), (new_tok,), (), proposal_seed, None, requested_reason)
    elif edit_type == "delete":
        anchor = rng.randint(1, L)
        raw = EditOp(edit_id, "delete", anchor, (base_actions[anchor - 1],), (), (), proposal_seed, None, requested_reason)
    elif edit_type == "insert":
        anchor = rng.randint(1, L + 1)
        if force_unknown_token:
            new_tok = UNKNOWN_ACTION_TOKEN
        else:
            pool = list(BFS_ACTION_ORDER)
            if allow_unknown_token:
                pool.append(UNKNOWN_ACTION_TOKEN)
            new_tok = rng.choice(pool)
        raw = EditOp(edit_id, "insert", anchor, (), (new_tok,), (), proposal_seed, None, requested_reason)
    elif edit_type == "truncate":
        anchor = rng.randint(1, L)
        suffix = tuple(base_actions[anchor - 1 :])
        raw = EditOp(edit_id, "truncate", anchor, suffix, (), suffix, proposal_seed, None, requested_reason)
    else:
        raise ContractError(f"Unknown edit_type: {edit_type!r}")
    return canonicalize_edit(base_actions, raw)


def propose_single_error(
    task: TaskView,
    base_actions: Sequence[str],
    *,
    requested_reason: str,
    requested_edit_type: str,
    rng: random.Random,
    proposal_seed: int,
    edit_id: str,
) -> Tuple[Optional[List[str]], Optional[ExecutionResult], Optional[List[EditOp]], Optional[str]]:
    """Sample one controlled edit and accept only if executor-certified reason matches `requested_reason`."""
    L = len(base_actions)
    op = _sample_single_raw_edit(
        base_actions, requested_edit_type, rng=rng, edit_id=edit_id, proposal_seed=proposal_seed,
        requested_reason=requested_reason, force_unknown_token=(requested_reason == "illegal_action"),
    )
    route, replayed = replay_edits(base_actions, [op])
    if route == list(base_actions):
        return None, None, None, "no_op"
    if len(route) > L + MAX_CANDIDATE_OVERHEAD:
        return None, None, None, "length_exceeded"
    res = execute(task, route)
    if res.valid:
        return None, None, None, "still_valid"
    if res.reason != requested_reason:
        return None, None, None, "reason_mismatch"
    final_op = EditOp(
        replayed[0].edit_id, replayed[0].edit_type, replayed[0].anchor_original,
        replayed[0].old_tokens, replayed[0].new_tokens, replayed[0].removed_suffix,
        replayed[0].proposal_seed, 1, requested_reason, res.to_dict(),
    )
    return route, res, [final_op], None


def propose_double_error(
    task: TaskView,
    base_actions: Sequence[str],
    *,
    requested_reason: str,
    edit_type_a: str,
    edit_type_b: str,
    rng: random.Random,
    proposal_seed: int,
    edit_id_a: str,
    edit_id_b: str,
) -> Tuple[Optional[List[str]], Optional[ExecutionResult], Optional[List[EditOp]], Optional[str]]:
    """Sample two anchor-separated edits, verifying each is independently invalid and combined reason matches."""
    L = len(base_actions)
    op_a = _sample_single_raw_edit(
        base_actions, edit_type_a, rng=rng, edit_id=edit_id_a, proposal_seed=proposal_seed,
        requested_reason=requested_reason, force_unknown_token=(requested_reason == "illegal_action"),
    )
    op_b = _sample_single_raw_edit(
        base_actions, edit_type_b, rng=rng, edit_id=edit_id_b, proposal_seed=proposal_seed,
        requested_reason=requested_reason, force_unknown_token=False,
        allow_unknown_token=(edit_type_b in ("substitute", "insert")),
    )
    if abs(op_a.anchor_original - op_b.anchor_original) < 2:
        return None, None, None, "anchor_too_close"
    if op_a.edit_type == "truncate" and op_b.edit_type == "truncate":
        return None, None, None, "double_truncate"
    if op_a.edit_type == "truncate" and op_b.anchor_original >= op_a.anchor_original:
        return None, None, None, "truncate_masks_other"
    if op_b.edit_type == "truncate" and op_a.anchor_original >= op_b.anchor_original:
        return None, None, None, "truncate_masks_other"

    solo_a_route, _ = replay_edits(base_actions, [op_a])
    solo_b_route, _ = replay_edits(base_actions, [op_b])
    solo_a_res = execute(task, solo_a_route)
    solo_b_res = execute(task, solo_b_route)
    if solo_a_res.valid or solo_b_res.valid:
        return None, None, None, "solo_still_valid"

    op_a_s = EditOp(
        op_a.edit_id, op_a.edit_type, op_a.anchor_original, op_a.old_tokens, op_a.new_tokens,
        op_a.removed_suffix, op_a.proposal_seed, None, requested_reason, solo_a_res.to_dict(),
    )
    op_b_s = EditOp(
        op_b.edit_id, op_b.edit_type, op_b.anchor_original, op_b.old_tokens, op_b.new_tokens,
        op_b.removed_suffix, op_b.proposal_seed, None, requested_reason, solo_b_res.to_dict(),
    )
    combined_route, ordered_ops = replay_edits(base_actions, [op_a_s, op_b_s])
    if len(combined_route) > L + MAX_CANDIDATE_OVERHEAD:
        return None, None, None, "length_exceeded"
    if combined_route == list(base_actions) or combined_route == solo_a_route or combined_route == solo_b_route:
        return None, None, None, "edit_cancelled_or_noop"
    combined_res = execute(task, combined_route)
    if combined_res.valid:
        return None, None, None, "still_valid"
    if combined_res.reason != requested_reason:
        return None, None, None, "reason_mismatch"
    return combined_route, combined_res, ordered_ops, None


def propose_adjacent_swap_collision(
    task: TaskView,
    base_actions: Sequence[str],
    *,
    rng: random.Random,
) -> Optional[Tuple[List[str], ExecutionResult, Dict[str, Any]]]:
    """Optional Branch-A Part 2.3 augmentation: single adjacent swap preserving net displacement
    that hits an obstacle (labeled strictly by the official executor)."""
    L = len(base_actions)
    indices = [i for i in range(L - 1) if base_actions[i] != base_actions[i + 1]]
    rng.shuffle(indices)
    for i in indices:
        cand = list(base_actions)
        cand[i], cand[i + 1] = cand[i + 1], cand[i]
        res = execute(task, cand)
        if not res.valid and res.reason == "collision":
            return cand, res, {"method": "adjacent_swap", "anchor_1based": i + 1, "swapped": [base_actions[i], base_actions[i + 1]]}
    return None


def verify_perturbation_replay(
    task: TaskView,
    base_actions: Sequence[str],
    candidate_actions: Sequence[str],
    edits: Sequence[EditOp],
) -> None:
    """Audit that replaying `edits` reproduces `candidate_actions`, each solo edit fails, and length <= L*+2."""
    replayed, _ = replay_edits(base_actions, edits)
    if replayed != list(candidate_actions):
        raise ContractError(f"Replay mismatch: expected {list(candidate_actions)}, got {replayed}")
    for op in edits:
        solo_route, _ = replay_edits(base_actions, [op])
        if execute(task, solo_route).valid:
            raise ContractError(f"Edit {op.edit_id} solo_execution unexpectedly valid.")
    if execute(task, replayed).valid:
        raise ContractError("Combined perturbed route unexpectedly valid.")
    if len(replayed) > len(base_actions) + MAX_CANDIDATE_OVERHEAD:
        raise ContractError("Candidate length exceeds L* + 2 cap.")


# ---------------------------------------------------------------------------
# Official PPNL 6x6 Importer (Standard 4-File & Single-File for Step 5)
# ---------------------------------------------------------------------------


def _extract_world_start_goal(
    world: Sequence[Sequence[int]],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, int], Tuple[int, int], int]:
    starts: List[Tuple[int, int]] = []
    goals: List[Tuple[int, int]] = []
    obs_count = 0
    cells: List[Tuple[int, ...]] = []
    for r, row in enumerate(world):
        clean: List[int] = []
        for c, val in enumerate(row):
            if not is_strict_int(val) or val not in (0, 1, 2, 3):
                raise DatasetError(f"Illegal upstream cell value {val!r} at ({r},{c})")
            if val == 1:
                clean.append(1)
                obs_count += 1
            elif val == 2:
                starts.append((r, c))
                clean.append(0)
            elif val == 3:
                goals.append((r, c))
                clean.append(0)
            else:
                clean.append(0)
        cells.append(tuple(clean))
    if len(starts) != 1 or len(goals) != 1:
        raise DatasetError(f"Non-single-goal world: {len(starts)} starts, {len(goals)} goals.")
    return tuple(cells), starts[0], goals[0], obs_count


def import_ppnl_json_files(
    file_specs: Sequence[Tuple[Path | str, str]],
    *,
    commit: str = OFFICIAL_PPNL_COMMIT,
    min_shortest_len: int = 3,
    env_id_prefix: str = "ppnl_6x6",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[RawTaskRecord]], Dict[str, Any]]:
    """Import, validate, filter, and deduplicate one or more PPNL single-goal 6x6 JSON files."""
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

    for fpath_raw, orig_split in file_specs:
        fpath = Path(fpath_raw)
        if not fpath.is_file():
            raise ContractError(f"Missing PPNL JSON file: {fpath}")
        fsha = file_sha256(fpath)
        source_file_hashes[fpath.name] = fsha
        records = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise DatasetError(f"Expected JSON list in {fpath}")

        for rec_idx, rec in enumerate(records):
            filter_counts["total_raw_records"] += 1
            world = rec.get("world")
            if not isinstance(world, list) or len(world) != 6 or any(not isinstance(r, list) or len(r) != 6 for r in world):
                filter_counts["bad_encoding_or_shape"] += 1
                continue
            try:
                cells, start, goal, obs_count = _extract_world_start_goal(world)
            except DatasetError:
                filter_counts["non_single_goal_or_mismatch"] += 1
                continue
            if "start" in rec and tuple(rec["start"]) != start:
                filter_counts["non_single_goal_or_mismatch"] += 1
                continue
            if "goals" in rec:
                gf = rec["goals"]
                if not isinstance(gf, list) or len(gf) != 1 or tuple(gf[0]) != goal:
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
                "source_file": f"single_goal/{fpath.name}",
                "source_sha256": fsha,
                "source_record_index": rec_idx,
                "original_split": orig_split,
            }
            if eh not in envs_by_hash:
                env_id = f"{env_id_prefix}_{len(envs_by_hash) + 1:05d}"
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
                    existing.env_id, existing.env_hash, existing.task_id, existing.task_hash,
                    existing.task, existing.reference_actions, existing.shortest_length,
                    existing.obstacle_count, existing.source_refs + (src_ref,),
                )
                filter_counts["duplicate_task_merged"] += 1
            else:
                env_id = envs_by_hash[eh]["env_id"]
                task_id = f"{env_id}_t{len(tasks_by_hash) + 1:05d}"
                tasks_by_hash[th] = RawTaskRecord(
                    env_id, eh, task_id, th, tv, tuple(bfs_ref), len(bfs_ref), obs_count, (src_ref,),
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


def import_official_ppnl_6x6(
    single_goal_dir: Path | str,
    *,
    commit: str = OFFICIAL_PPNL_COMMIT,
    min_shortest_len: int = 3,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[RawTaskRecord]], Dict[str, Any]]:
    """Import ONLY the 4 standard official 6x6 files (never touches sealed dense file)."""
    base = Path(single_goal_dir)
    if not base.is_dir():
        raise ContractError(f"Official single_goal directory not found: {base}")
    specs = [(base / fname, orig) for fname, orig in OFFICIAL_6X6_FILES]
    return import_ppnl_json_files(specs, commit=commit, min_shortest_len=min_shortest_len)


# ---------------------------------------------------------------------------
# Dataset Quotas, Mother-Pool Slicing, Builder & Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitQuota:
    """Per-split sample quotas across Generate, Verify (valid + 4 reasons), and Repair (4 reasons)."""

    env_count: Optional[int]
    generate: int
    verify_optimal: int
    verify_nonoptimal: int
    verify_invalid_per_reason: Tuple[int, int, int, int]
    repair_per_reason: Tuple[int, int, int, int]
    is_double_error: bool = False
    control_length_bins: bool = False
    is_train_split: bool = False


DEFAULT_QUOTAS: Dict[str, SplitQuota] = {
    "train": SplitQuota(None, 1200, 350, 350, (175, 175, 175, 175), (350, 350, 350, 350), False, False, True),
    "dev": SplitQuota(60, 60, 18, 17, (9, 9, 9, 8), (18, 18, 17, 17), False, True, False),
    "test_id": SplitQuota(60, 60, 18, 17, (9, 9, 9, 8), (18, 18, 17, 17), False, True, False),
    "test_ood": SplitQuota(60, 60, 18, 17, (9, 9, 9, 8), (18, 18, 17, 17), True, True, False),
}

DEFAULT_INNER_VAL_QUOTA = SplitQuota(80, 60, 18, 17, (9, 9, 9, 8), (18, 18, 17, 17), False, False, False)
DEFAULT_DENSE_QUOTA = SplitQuota(None, 60, 18, 17, (9, 9, 9, 8), (18, 18, 17, 17), False, True, False)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a sequence of JSON objects as newline-delimited UTF-8 JSONL (forbidding NaN/Inf)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read all non-empty lines of a UTF-8 JSONL file into a list of dictionaries."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _allocate_bins(total_slots: int, target_ratios: Mapping[str, float], rng: random.Random) -> List[str]:
    bins = ("3-4", "5-6", "7+")
    exact = [(b, target_ratios[b] * total_slots) for b in bins]
    counts = {b: int(val) for b, val in exact}
    rem = total_slots - sum(counts.values())
    ranked = sorted(exact, key=lambda item: (-(item[1] - int(item[1])), bins.index(item[0])))
    for b, _ in ranked[:rem]:
        counts[b] += 1
    assigned: List[str] = []
    for b in bins:
        assigned.extend([b] * counts[b])
    rng.shuffle(assigned)
    return assigned


def assign_standard_splits(
    env_hashes: Sequence[str], quotas: Mapping[str, SplitQuota], base_seed: int
) -> Dict[str, List[str]]:
    """Partition all unique `env_hashes` into pairwise-disjoint 637 / 60 / 60 / 60 train / dev / test_id / test_ood splits."""
    ordered = sorted(env_hashes)
    rng = random.Random(derive_seed(base_seed, "split_assign", "all_envs"))
    rng.shuffle(ordered)
    fixed = ("dev", "test_id", "test_ood")
    needed = sum(quotas[s].env_count or 0 for s in fixed)
    if len(ordered) <= needed:
        raise DatasetError(f"Not enough envs ({len(ordered)}) for dev/test_id/test_ood ({needed}).")
    split_envs: Dict[str, List[str]] = {}
    cursor = 0
    for s in fixed:
        cnt = quotas[s].env_count
        assert cnt is not None
        split_envs[s] = sorted(ordered[cursor : cursor + cnt])
        cursor += cnt
    split_envs["train"] = sorted(ordered[cursor:])
    return split_envs


def partition_train_sub_and_inner_val(
    train_env_hashes: Sequence[str], *, n_inner_val_envs: int = 80, base_seed: int = 405106
) -> Tuple[List[str], List[str]]:
    """Deterministically isolate `n_inner_val_envs` from the 637 train envs -> (train_sub, inner_val)."""
    ordered = sorted(train_env_hashes)
    if len(ordered) <= n_inner_val_envs:
        raise DatasetError(f"Cannot isolate {n_inner_val_envs} inner_val envs from {len(ordered)} train envs.")
    rng = random.Random(derive_seed(base_seed, "inner_val_split", "train_envs"))
    rng.shuffle(ordered)
    inner_val_envs = sorted(ordered[:n_inner_val_envs])
    train_sub_envs = sorted(ordered[n_inner_val_envs:])
    return train_sub_envs, inner_val_envs


def sample_generate_tasks(
    split: str,
    env_hashes: Sequence[str],
    tasks_by_env: Mapping[str, List[RawTaskRecord]],
    quota_gen: int,
    base_seed: int,
    *,
    is_train_split: bool,
) -> List[RawTaskRecord]:
    """Select generate tasks using explicit `is_train_split` flag (never relies on string name)."""
    rng = random.Random(derive_seed(base_seed, "generate_select", split))
    env_list = list(env_hashes)
    if not is_train_split:
        if len(env_list) < quota_gen:
            raise DatasetError(
                f"Eval split {split!r} has {len(env_list)} envs < required {quota_gen} distinct envs."
            )
        selected: List[RawTaskRecord] = []
        for eh in env_list[:quota_gen]:
            pool = tasks_by_env[eh]
            selected.append(pool[rng.randrange(len(pool))])
        return selected

    per_env_queues: Dict[str, List[RawTaskRecord]] = {}
    for eh in env_list:
        q = list(tasks_by_env[eh])
        env_rng = random.Random(derive_seed(base_seed, "train_gen_env_order", eh))
        env_rng.shuffle(q)
        per_env_queues[eh] = q

    selected = []
    idx_in_env = {eh: 0 for eh in env_list}
    while len(selected) < quota_gen:
        progressed = False
        for eh in env_list:
            if len(selected) >= quota_gen:
                break
            pos = idx_in_env[eh]
            if pos < len(per_env_queues[eh]):
                selected.append(per_env_queues[eh][pos])
                idx_in_env[eh] = pos + 1
                progressed = True
        if not progressed:
            break
    return selected


def _build_one_split(
    *,
    split: str,
    env_hashes_in_split: Sequence[str],
    envs_by_hash: Mapping[str, Mapping[str, Any]],
    tasks_by_env_hash: Mapping[str, List[RawTaskRecord]],
    quota: SplitQuota,
    target_bin_ratios: Mapping[str, float],
    dataset_version: str,
    base_seed: int,
    randomize_shortest_path: bool = False,
) -> Dict[str, Any]:
    """Construct environments, tasks, generate/verify/repair samples, targets, and audit stats for one split."""
    if randomize_shortest_path and not quota.is_train_split:
        raise ContractError(
            f"randomize_shortest_path=True is strictly forbidden on non-training split {split!r}."
        )
    env_rows: List[Dict[str, Any]] = []
    task_rows: List[Dict[str, Any]] = []
    split_tasks: List[RawTaskRecord] = []
    tasks_by_bin: Dict[str, List[RawTaskRecord]] = {"3-4": [], "5-6": [], "7+": []}
    max_target_len = 0

    for eh in env_hashes_in_split:
        e = envs_by_hash[eh]
        env_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_version": dataset_version,
                "env_id": e["env_id"],
                "env_hash": eh,
                "split": split,
                "height": e["height"],
                "width": e["width"],
                "cells": e["cells"],
                "source_refs": e["source_refs"],
            }
        )
        for rec in tasks_by_env_hash[eh]:
            split_tasks.append(rec)
            tasks_by_bin[length_bin(rec.shortest_length)].append(rec)
            max_target_len = max(max_target_len, rec.shortest_length)
            task_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_version": dataset_version,
                    "task_id": rec.task_id,
                    "env_id": rec.env_id,
                    "env_hash": rec.env_hash,
                    "task_hash": rec.task_hash,
                    "split": split,
                    "start": [rec.task.start[0], rec.task.start[1]],
                    "goal": [rec.task.goal[0], rec.task.goal[1]],
                    "source_refs": list(rec.source_refs),
                }
            )

    def _ref_for(rec: RawTaskRecord, rng: random.Random) -> List[str]:
        if not randomize_shortest_path:
            return list(rec.reference_actions)
        rp = random_shortest_path(rec.task, rng)
        assert rp is not None and len(rp) == rec.shortest_length
        return rp

    gen_records = sample_generate_tasks(
        split, env_hashes_in_split, tasks_by_env_hash, quota.generate, base_seed,
        is_train_split=quota.is_train_split,
    )
    gen_samples: List[Dict[str, Any]] = []
    split_targets: List[Dict[str, Any]] = []
    gen_ref_rng = random.Random(derive_seed(base_seed, "gen_ref_path", split))
    for seq, rec in enumerate(gen_records, start=1):
        sid = f"p6_{split}_generate_{seq:05d}"
        ref_acts = _ref_for(rec, gen_ref_rng)
        gen_samples.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_version": dataset_version,
                "sample_id": sid,
                "split": split,
                "task": "generate",
                "env_hash": rec.env_hash,
                "task_hash": rec.task_hash,
                "candidate_id": None,
                "candidate_actions": None,
                "candidate_kind": None,
            }
        )
        split_targets.append(
            {
                "sample_id": sid,
                "reference_actions": ref_acts,
                "shortest_length": rec.shortest_length,
                "gold_execution": None,
                "target_text": " ".join(ref_acts),
            }
        )

    total_inv_slots = sum(quota.verify_invalid_per_reason) + sum(quota.repair_per_reason)
    invalid_bins: Optional[List[str]] = None
    if quota.control_length_bins:
        bin_rng = random.Random(derive_seed(base_seed, "bin_assign", split))
        invalid_bins = _allocate_bins(total_inv_slots, target_bin_ratios, bin_rng)

    ver_samples: List[Dict[str, Any]] = []
    rep_samples: List[Dict[str, Any]] = []
    perturbations: List[Dict[str, Any]] = []
    valid_constructions: List[Dict[str, Any]] = []
    seen_verify_cids: Set[str] = set()
    seen_repair_cids: Set[str] = set()
    reject_counts: Dict[str, int] = {}
    edit_type_counts: Dict[str, int] = {}
    reason_counts_ver: Dict[str, int] = {r: 0 for r in VALID_REASONS}
    reason_counts_rep: Dict[str, int] = {r: 0 for r in VALID_REASONS}
    actual_invalid_bins: Dict[str, int] = {"3-4": 0, "5-6": 0, "7+": 0}
    shortfalls: List[Dict[str, Any]] = []
    proposals_total = 0
    max_cand_len = 0

    valid_slot_defs = [("optimal", i) for i in range(quota.verify_optimal)] + [
        ("feasible_nonoptimal", i) for i in range(quota.verify_nonoptimal)
    ]
    for slot_idx, (kind, local_idx) in enumerate(valid_slot_defs):
        slot_key = f"{split}:verify:{kind}:{local_idx}"
        slot_rng = random.Random(derive_seed(base_seed, "slot_propose", slot_key))
        accepted = False
        for _ in range(MAX_PROPOSALS_PER_SLOT):
            proposals_total += 1
            rec = split_tasks[slot_rng.randrange(len(split_tasks))]
            base_ref = _ref_for(rec, slot_rng)
            if kind == "optimal":
                cand = base_ref
                vmeta = {"method": "optimal_shortest", "anchor": None, "tokens": []}
            else:
                rt = build_round_trip(rec.task, base_ref, slot_rng)
                if rt is None:
                    reject_counts["round_trip_failed"] = reject_counts.get("round_trip_failed", 0) + 1
                    continue
                cand, vmeta = rt
            cid = compute_candidate_id(rec.task_hash, cand)
            if cid in seen_verify_cids:
                reject_counts["duplicate_candidate"] = reject_counts.get("duplicate_candidate", 0) + 1
                continue
            res = execute(rec.task, cand)
            if not res.valid:
                reject_counts["valid_check_failed"] = reject_counts.get("valid_check_failed", 0) + 1
                continue
            seen_verify_cids.add(cid)
            max_cand_len = max(max_cand_len, len(cand))
            sid = f"p6_{split}_verify_{len(ver_samples) + 1:05d}"
            ver_samples.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_version": dataset_version,
                    "sample_id": sid,
                    "split": split,
                    "task": "verify",
                    "env_hash": rec.env_hash,
                    "task_hash": rec.task_hash,
                    "candidate_id": cid,
                    "candidate_actions": cand,
                    "candidate_kind": kind,
                }
            )
            split_targets.append(
                {
                    "sample_id": sid,
                    "reference_actions": base_ref,
                    "shortest_length": rec.shortest_length,
                    "gold_execution": res.to_dict(),
                    "target_text": format_verdict(True),
                }
            )
            valid_constructions.append(
                {"split": split, "sample_id": sid, "candidate_id": cid, **vmeta}
            )
            accepted = True
            break
        if not accepted:
            shortfalls.append({"split": split, "task": "verify", "kind": kind, "slot": slot_idx})

    invalid_slot_defs: List[Tuple[str, str, int]] = []
    for r_idx, reason in enumerate(VALID_REASONS):
        for j in range(quota.verify_invalid_per_reason[r_idx]):
            invalid_slot_defs.append(("verify", reason, j))
    for r_idx, reason in enumerate(VALID_REASONS):
        for j in range(quota.repair_per_reason[r_idx]):
            invalid_slot_defs.append(("repair", reason, j))

    cand_kind = "double_error" if quota.is_double_error else "single_error"
    for inv_idx, (task_name, reason, j_in_group) in enumerate(invalid_slot_defs):
        target_bin = invalid_bins[inv_idx] if invalid_bins is not None else None
        pool = tasks_by_bin[target_bin] if target_bin is not None else split_tasks
        if not pool:
            shortfalls.append({"split": split, "task": task_name, "reason": reason, "bin": target_bin, "cause": "empty_bin_pool"})
            continue
        slot_key = f"{split}:{task_name}:{reason}:{j_in_group}"
        slot_seed = derive_seed(base_seed, "slot_propose", slot_key)
        slot_rng = random.Random(slot_seed)
        seen_set = seen_verify_cids if task_name == "verify" else seen_repair_cids
        accepted = False
        for attempt in range(MAX_PROPOSALS_PER_SLOT):
            proposals_total += 1
            rec = pool[slot_rng.randrange(len(pool))]
            base_ref = _ref_for(rec, slot_rng)
            prop_seed = slot_seed ^ attempt
            if quota.is_double_error:
                ta, tb = get_double_edit_types(reason, j_in_group)
                cand, res, ops, rej = propose_double_error(
                    rec.task, base_ref, requested_reason=reason, edit_type_a=ta, edit_type_b=tb,
                    rng=slot_rng, proposal_seed=prop_seed, edit_id_a=f"{slot_key}:a", edit_id_b=f"{slot_key}:b",
                )
            else:
                et = get_single_edit_type(reason, j_in_group)
                cand, res, ops, rej = propose_single_error(
                    rec.task, base_ref, requested_reason=reason, requested_edit_type=et,
                    rng=slot_rng, proposal_seed=prop_seed, edit_id=f"{slot_key}:1",
                )
            if rej is not None or cand is None or res is None or ops is None:
                reject_counts[rej or "unknown_reject"] = reject_counts.get(rej or "unknown_reject", 0) + 1
                continue
            cid = compute_candidate_id(rec.task_hash, cand)
            if cid in seen_set:
                reject_counts["duplicate_candidate"] = reject_counts.get("duplicate_candidate", 0) + 1
                continue

            seen_set.add(cid)
            max_cand_len = max(max_cand_len, len(cand))
            actual_invalid_bins[length_bin(rec.shortest_length)] += 1
            base_route_id = compute_candidate_id(rec.task_hash, base_ref)
            for op in ops:
                edit_type_counts[op.edit_type] = edit_type_counts.get(op.edit_type, 0) + 1
                perturbations.append(op.to_perturbation_record(cid, base_route_id))

            if task_name == "verify":
                sid = f"p6_{split}_verify_{len(ver_samples) + 1:05d}"
                reason_counts_ver[reason] += 1
                ver_samples.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "dataset_version": dataset_version,
                        "sample_id": sid,
                        "split": split,
                        "task": "verify",
                        "env_hash": rec.env_hash,
                        "task_hash": rec.task_hash,
                        "candidate_id": cid,
                        "candidate_actions": cand,
                        "candidate_kind": cand_kind,
                    }
                )
                split_targets.append(
                    {
                        "sample_id": sid,
                        "reference_actions": base_ref,
                        "shortest_length": rec.shortest_length,
                        "gold_execution": res.to_dict(),
                        "target_text": format_verdict(False, step=res.step, reason=res.reason),
                    }
                )
            else:
                sid = f"p6_{split}_repair_{len(rep_samples) + 1:05d}"
                reason_counts_rep[reason] += 1
                rep_samples.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "dataset_version": dataset_version,
                        "sample_id": sid,
                        "split": split,
                        "task": "repair",
                        "env_hash": rec.env_hash,
                        "task_hash": rec.task_hash,
                        "candidate_id": cid,
                        "candidate_actions": cand,
                        "candidate_kind": cand_kind,
                    }
                )
                split_targets.append(
                    {
                        "sample_id": sid,
                        "reference_actions": base_ref,
                        "shortest_length": rec.shortest_length,
                        "gold_execution": res.to_dict(),
                        "target_text": " ".join(base_ref),
                    }
                )
            accepted = True
            break
        if not accepted:
            shortfalls.append({"split": split, "task": task_name, "reason": reason, "slot": j_in_group, "bin": target_bin})

    inv_total = sum(actual_invalid_bins.values())
    actual_bin_ratios = {
        b: (actual_invalid_bins[b] / inv_total if inv_total > 0 else 0.0) for b in ("3-4", "5-6", "7+")
    }
    bin_dev_flag = any(
        abs(actual_bin_ratios[b] - target_bin_ratios[b]) > BIN_DEVIATION_THRESHOLD
        for b in ("3-4", "5-6", "7+")
    ) if quota.control_length_bins else False

    stats = {
        "n_unique_env": len(env_hashes_in_split),
        "n_available_tasks": len(split_tasks),
        "n_task_records": {
            "generate": len(gen_samples),
            "verify": len(ver_samples),
            "repair": len(rep_samples),
            "total": len(gen_samples) + len(ver_samples) + len(rep_samples),
        },
        "n_unique_tasks_used": len({r["task_hash"] for r in (gen_samples + ver_samples + rep_samples)}),
        "n_unique_candidates": len(seen_verify_cids | seen_repair_cids),
        "verify_repair_candidate_overlap": len(seen_verify_cids & seen_repair_cids),
        "verify_invalid_by_reason": reason_counts_ver,
        "repair_invalid_by_reason": reason_counts_rep,
        "edit_type_counts": edit_type_counts,
        "proposals_total": proposals_total,
        "reject_counts": reject_counts,
        "shortfalls": shortfalls,
        "invalid_length_bins": actual_invalid_bins,
        "invalid_length_bin_ratios": actual_bin_ratios,
        "bin_deviation_exceeds_10pp": bin_dev_flag,
    }
    return {
        "env_rows": env_rows,
        "task_rows": task_rows,
        "gen_samples": gen_samples,
        "ver_samples": ver_samples,
        "rep_samples": rep_samples,
        "targets": split_targets,
        "perturbations": perturbations,
        "valid_constructions": valid_constructions,
        "stats": stats,
        "max_cand_len": max_cand_len,
        "max_target_len": max_target_len,
    }


def _slice_mother_to_train_sub_and_inner_val(
    *,
    train_built: Dict[str, Any],
    train_sub_envs: Sequence[str],
    inner_val_envs: Sequence[str],
    inner_val_quota: SplitQuota,
    base_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Derive `train_sub` (strict subset, NO backfill) and balanced `inner_val` strictly from the
    frozen 4,000-record `train` mother pool (ZERO newly minted records)."""
    sub_set = set(train_sub_envs)
    iv_set = set(inner_val_envs)
    if sub_set & iv_set:
        raise ContractError("train_sub_envs and inner_val_envs must be disjoint.")

    tgt_by_id = {t["sample_id"]: t for t in train_built["targets"]}

    def _clone_for_split(rows: Sequence[Mapping[str, Any]], new_split: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        out_s: List[Dict[str, Any]] = []
        out_t: List[Dict[str, Any]] = []
        for r in rows:
            nr = dict(r)
            nr["mother_sample_id"] = r["sample_id"]
            nr["split"] = new_split
            out_s.append(nr)
            out_t.append(dict(tgt_by_id[r["sample_id"]]))
        return out_s, out_t

    # 1. train_sub: ALL records in train mother whose env_hash is in train_sub_envs (NO backfill!)
    sub_gen, sub_tg_g = _clone_for_split([r for r in train_built["gen_samples"] if r["env_hash"] in sub_set], "train_sub")
    sub_ver, sub_tg_v = _clone_for_split([r for r in train_built["ver_samples"] if r["env_hash"] in sub_set], "train_sub")
    sub_rep, sub_tg_r = _clone_for_split([r for r in train_built["rep_samples"] if r["env_hash"] in sub_set], "train_sub")
    sub_env_rows = [{**e, "split": "train_sub"} for e in train_built["env_rows"] if e["env_hash"] in sub_set]
    sub_task_rows = [{**t, "split": "train_sub"} for t in train_built["task_rows"] if t["env_hash"] in sub_set]
    sub_stats = {
        "n_unique_env": len(sub_set),
        "n_available_tasks": len(sub_task_rows),
        "n_task_records": {
            "generate": len(sub_gen),
            "verify": len(sub_ver),
            "repair": len(sub_rep),
            "total": len(sub_gen) + len(sub_ver) + len(sub_rep),
        },
        "derived_strictly_from_mother": True,
        "backfilled_records": 0,
    }
    sub_cids = {r["candidate_id"] for r in sub_ver + sub_rep if "candidate_id" in r}
    sub_perts = [p for p in train_built.get("perturbations", []) if p["candidate_id"] in sub_cids]
    train_sub_built = {
        "env_rows": sub_env_rows,
        "task_rows": sub_task_rows,
        "gen_samples": sub_gen,
        "ver_samples": sub_ver,
        "rep_samples": sub_rep,
        "targets": sub_tg_g + sub_tg_v + sub_tg_r,
        "perturbations": sub_perts,
        "stats": sub_stats,
    }

    # 2. inner_val: deterministic balanced slice STRICTLY from mother-pool records in inner_val_envs
    rng = random.Random(derive_seed(base_seed, "inner_val_slice", "from_mother"))

    iv_gen_pool = [r for r in train_built["gen_samples"] if r["env_hash"] in iv_set]
    # Prefer one generate sample per distinct inner_val env first
    by_env_gen: Dict[str, List[Dict[str, Any]]] = {}
    for r in iv_gen_pool:
        by_env_gen.setdefault(r["env_hash"], []).append(r)
    env_order = sorted(by_env_gen.keys())
    rng.shuffle(env_order)
    chosen_iv_gen_raw: List[Dict[str, Any]] = []
    for eh in env_order:
        if len(chosen_iv_gen_raw) >= inner_val_quota.generate:
            break
        pool_e = sorted(by_env_gen[eh], key=lambda x: x["sample_id"])
        chosen_iv_gen_raw.append(pool_e[rng.randrange(len(pool_e))])
    if len(chosen_iv_gen_raw) < inner_val_quota.generate:
        raise DatasetError(
            f"inner_val generate pool from mother has only {len(chosen_iv_gen_raw)} distinct-env "
            f"records < quota {inner_val_quota.generate}."
        )

    def _take_exact(pool: List[Dict[str, Any]], k: int, label: str) -> List[Dict[str, Any]]:
        ordered = sorted(pool, key=lambda x: x["sample_id"])
        rng.shuffle(ordered)
        if len(ordered) < k:
            raise DatasetError(f"inner_val mother pool shortfall for {label}: {len(ordered)} < {k}")
        return ordered[:k]

    iv_ver_pool = [r for r in train_built["ver_samples"] if r["env_hash"] in iv_set]
    chosen_iv_ver_raw: List[Dict[str, Any]] = []
    chosen_iv_ver_raw.extend(
        _take_exact([r for r in iv_ver_pool if r["candidate_kind"] == "optimal"], inner_val_quota.verify_optimal, "verify:optimal")
    )
    chosen_iv_ver_raw.extend(
        _take_exact(
            [r for r in iv_ver_pool if r["candidate_kind"] == "feasible_nonoptimal"],
            inner_val_quota.verify_nonoptimal,
            "verify:feasible_nonoptimal",
        )
    )
    for r_idx, reason in enumerate(VALID_REASONS):
        chosen_iv_ver_raw.extend(
            _take_exact(
                [
                    r for r in iv_ver_pool
                    if not tgt_by_id[r["sample_id"]]["gold_execution"]["valid"]
                    and tgt_by_id[r["sample_id"]]["gold_execution"]["reason"] == reason
                ],
                inner_val_quota.verify_invalid_per_reason[r_idx],
                f"verify:{reason}",
            )
        )

    iv_rep_pool = [r for r in train_built["rep_samples"] if r["env_hash"] in iv_set]
    chosen_iv_rep_raw: List[Dict[str, Any]] = []
    for r_idx, reason in enumerate(VALID_REASONS):
        chosen_iv_rep_raw.extend(
            _take_exact(
                [
                    r for r in iv_rep_pool
                    if tgt_by_id[r["sample_id"]]["gold_execution"]["reason"] == reason
                ],
                inner_val_quota.repair_per_reason[r_idx],
                f"repair:{reason}",
            )
        )

    iv_gen, iv_tg_g = _clone_for_split(chosen_iv_gen_raw, "inner_val")
    iv_ver, iv_tg_v = _clone_for_split(chosen_iv_ver_raw, "inner_val")
    iv_rep, iv_tg_r = _clone_for_split(chosen_iv_rep_raw, "inner_val")
    iv_env_rows = [{**e, "split": "inner_val"} for e in train_built["env_rows"] if e["env_hash"] in iv_set]
    iv_task_rows = [{**t, "split": "inner_val"} for t in train_built["task_rows"] if t["env_hash"] in iv_set]
    iv_stats = {
        "n_unique_env": len(iv_set),
        "n_available_tasks": len(iv_task_rows),
        "n_task_records": {
            "generate": len(iv_gen),
            "verify": len(iv_ver),
            "repair": len(iv_rep),
            "total": len(iv_gen) + len(iv_ver) + len(iv_rep),
        },
        "derived_strictly_from_mother": True,
        "newly_minted_records": 0,
    }
    iv_cids = {r["candidate_id"] for r in iv_ver + iv_rep if "candidate_id" in r}
    iv_perts = [p for p in train_built.get("perturbations", []) if p["candidate_id"] in iv_cids]
    inner_val_built = {
        "env_rows": iv_env_rows,
        "task_rows": iv_task_rows,
        "gen_samples": iv_gen,
        "ver_samples": iv_ver,
        "rep_samples": iv_rep,
        "targets": iv_tg_g + iv_tg_v + iv_tg_r,
        "perturbations": iv_perts,
        "stats": iv_stats,
    }
    return train_sub_built, inner_val_built


def build_standard_dataset(
    *,
    envs_by_hash: Mapping[str, Mapping[str, Any]],
    tasks_by_env_hash: Mapping[str, List[RawTaskRecord]],
    output_dir: Path | str,
    dataset_version: str = "standard-6x6-seed405106",
    base_seed: int = 405106,
    quotas: Mapping[str, SplitQuota] = DEFAULT_QUOTAS,
    inner_val_quota: SplitQuota = DEFAULT_INNER_VAL_QUOTA,
    pre_registered_bin_ratios: Optional[Mapping[str, float]] = None,
    randomize_shortest_path: bool = False,
    sealed_dense_path: Optional[Path | str] = None,
    upstream_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build standard single-track dataset (`637/60/60/60` + mother-sliced `557 train_sub / 80 inner_val`).

    - Computes B3 length-bin ratios STRICTLY from `train_sub` unique task pool (or pre_registered_bin_ratios),
      NEVER reading `dev / test_id / test_ood`.
    - Writes `training_budget_manifest.json` for per-record budget & union auditability.
    - NEVER reads or hashes `sealed_dense_path` (only registers path & frozen quota spec).
    """
    out_root = assert_safe_output_path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    split_envs = assign_standard_splits(list(envs_by_hash.keys()), quotas, base_seed)
    n_iv = inner_val_quota.env_count or 80
    train_sub_envs, inner_val_envs = partition_train_sub_and_inner_val(
        split_envs["train"], n_inner_val_envs=n_iv, base_seed=base_seed
    )

    # B3 length-bin target ratios strictly from train_sub unique task pool (ZERO dev/test read!)
    if pre_registered_bin_ratios is not None:
        target_bin_ratios = {b: float(pre_registered_bin_ratios[b]) for b in ("3-4", "5-6", "7+")}
        bin_ratio_source = "pre_registered_constants"
    else:
        sub_bins: Dict[str, int] = {"3-4": 0, "5-6": 0, "7+": 0}
        for eh in train_sub_envs:
            for rec in tasks_by_env_hash[eh]:
                sub_bins[length_bin(rec.shortest_length)] += 1
        tot_sub = sum(sub_bins.values())
        target_bin_ratios = {b: (sub_bins[b] / tot_sub if tot_sub > 0 else 0.0) for b in ("3-4", "5-6", "7+")}
        bin_ratio_source = "train_sub_unique_task_pool"

    written_files: List[Path] = []
    all_perturbations: List[Dict[str, Any]] = []
    valid_constructions: List[Dict[str, Any]] = []
    split_stats: Dict[str, Any] = {}
    max_cand_len = 0
    max_target_len = 0

    built_by_split: Dict[str, Dict[str, Any]] = {}
    for split in STANDARD_SPLITS:
        built = _build_one_split(
            split=split,
            env_hashes_in_split=split_envs[split],
            envs_by_hash=envs_by_hash,
            tasks_by_env_hash=tasks_by_env_hash,
            quota=quotas[split],
            target_bin_ratios=target_bin_ratios,
            dataset_version=dataset_version,
            base_seed=base_seed,
            # P1 invariant: randomize_shortest_path ONLY applies to training splits, NEVER dev/test!
            randomize_shortest_path=bool(randomize_shortest_path and quotas[split].is_train_split),
        )
        built_by_split[split] = built
        all_perturbations.extend(built["perturbations"])
        valid_constructions.extend(built["valid_constructions"])
        split_stats[split] = built["stats"]
        max_cand_len = max(max_cand_len, built["max_cand_len"])
        max_target_len = max(max_target_len, built["max_target_len"])

    # Slice frozen train mother pool -> train_sub (NO backfill) & inner_val (0 newly minted records)
    train_sub_built, inner_val_built = _slice_mother_to_train_sub_and_inner_val(
        train_built=built_by_split["train"],
        train_sub_envs=train_sub_envs,
        inner_val_envs=inner_val_envs,
        inner_val_quota=inner_val_quota,
        base_seed=base_seed,
    )
    built_by_split["train_sub"] = train_sub_built
    built_by_split["inner_val"] = inner_val_built
    split_stats["train_sub"] = train_sub_built["stats"]
    split_stats["inner_val"] = inner_val_built["stats"]

    all_splits_written = ("train", "train_sub", "inner_val", "dev", "test_id", "test_ood")
    for split in all_splits_written:
        b = built_by_split[split]
        paths = [
            (out_root / "environments" / f"{split}.jsonl", b["env_rows"]),
            (out_root / "tasks" / f"{split}.jsonl", b["task_rows"]),
            (out_root / "samples" / f"generate_{split}.jsonl", b["gen_samples"]),
            (out_root / "samples" / f"verify_{split}.jsonl", b["ver_samples"]),
            (out_root / "samples" / f"repair_{split}.jsonl", b["rep_samples"]),
            (out_root / "private" / "targets" / f"{split}.jsonl", b["targets"]),
            (out_root / "perturbations" / f"{split}.jsonl", b.get("perturbations", [])),
        ]
        for p, rows in paths:
            write_jsonl(p, rows)
            written_files.append(p)

    pert_path = out_root / "perturbations.jsonl"
    valid_const_path = out_root / "private" / "valid_construction.jsonl"
    write_jsonl(pert_path, all_perturbations)
    write_jsonl(valid_const_path, valid_constructions)
    written_files.extend([pert_path, valid_const_path])

    # Pairwise env overlap checks
    pairwise_overlap: Dict[str, int] = {}
    for i, s1 in enumerate(STANDARD_SPLITS):
        for s2 in STANDARD_SPLITS[i + 1 :]:
            pairwise_overlap[f"{s1}__{s2}"] = len(set(split_envs[s1]) & set(split_envs[s2]))
    pairwise_overlap["train_sub__inner_val"] = len(set(train_sub_envs) & set(inner_val_envs))
    env_member_digests = {
        s: sha256_canon(sorted(split_envs[s])) for s in STANDARD_SPLITS
    }
    env_member_digests["train_sub"] = sha256_canon(sorted(train_sub_envs))
    env_member_digests["inner_val"] = sha256_canon(sorted(inner_val_envs))

    # Build per-record training_budget_manifest.json
    mother_tgts = {t["sample_id"]: t for t in built_by_split["train"]["targets"]}
    mother_ids: Set[str] = set()
    budget_records: List[Dict[str, Any]] = []
    for split_name, arm_name in (("train", "standard_mother"), ("train_sub", "standard_train_sub"), ("inner_val", "standard_inner_val_fold")):
        b = built_by_split[split_name]
        for srow in b["gen_samples"] + b["ver_samples"] + b["rep_samples"]:
            sid = srow["sample_id"]
            msid = srow.get("mother_sample_id", sid)
            tgt = mother_tgts[msid]
            if split_name == "train":
                mother_ids.add(sid)
            budget_records.append(
                {
                    "arm": arm_name,
                    "split": split_name,
                    "sample_id": sid,
                    "mother_sample_id": msid,
                    "task": srow["task"],
                    "env_hash": srow["env_hash"],
                    "task_hash": srow["task_hash"],
                    "candidate_id": srow["candidate_id"],
                    "target_sha256": sha256_canon(
                        {"target_text": tgt["target_text"], "reference_actions": tgt["reference_actions"]}
                    ),
                    "max_passes": 3,
                }
            )

    train_sub_ids = {r["mother_sample_id"] for r in budget_records if r["split"] == "train_sub"}
    inner_val_ids = {r["mother_sample_id"] for r in budget_records if r["split"] == "inner_val"}
    union_train_ids = mother_ids | train_sub_ids
    budget_manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "max_training_records_cap": 4000,
        "max_passes_cap": 3,
        "arm_counts": {
            "standard_mother": len(mother_ids),
            "standard_train_sub": len(train_sub_ids),
            "standard_inner_val_fold": len(inner_val_ids),
        },
        "unique_training_records_union": len(union_train_ids),
        "within_4000_union_cap": len(union_train_ids) <= 4000,
        "train_sub_is_strict_subset_of_mother": train_sub_ids.issubset(mother_ids),
        "inner_val_is_strict_subset_of_mother": inner_val_ids.issubset(mother_ids),
        "train_sub_inner_val_sample_overlap": len(train_sub_ids & inner_val_ids),
        "train_sub_env_count": len(train_sub_envs),
        "inner_val_env_count": len(inner_val_envs),
        "train_sub_inner_val_env_overlap": len(set(train_sub_envs) & set(inner_val_envs)),
        "train_sub_env_hashes_sha256": env_member_digests["train_sub"],
        "inner_val_env_hashes_sha256": env_member_digests["inner_val"],
        "inner_val_env_hashes": list(inner_val_envs),
        "records": budget_records,
    }
    budget_path = out_root / "training_budget_manifest.json"
    with budget_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(budget_manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    written_files.append(budget_path)

    file_hashes = {str(p.relative_to(out_root)): file_sha256(p) for p in sorted(written_files)}

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "base_seed": base_seed,
        "candidate_max_overhead": MAX_CANDIDATE_OVERHEAD,
        "max_candidate_length": max_cand_len,
        "max_target_length": max_target_len,
        "b3_bin_ratio_source": bin_ratio_source,
        "target_length_bin_ratios": target_bin_ratios,
        "env_member_digests": env_member_digests,
        "pairwise_split_env_overlap": pairwise_overlap,
        "splits": split_stats,
        "sealed_dense_spec": {
            "source_path": str(sealed_dense_path) if sealed_dense_path else None,
            "opened": False,
            "file_sha256": None,
            "quota": {"generate": 60, "verify": 70, "repair": 70, "is_double_error": False},
            "note": "Unopened until Step 5 exclusive lock creation.",
        },
        "upstream_metadata": dict(upstream_metadata) if upstream_metadata else None,
        "file_sha256": file_hashes,
    }
    manifest_path = out_root / "data_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return manifest


def build_sealed_dense_split(
    *,
    dataset_dir: Path | str,
    dense_json_path: Path | str,
    lock_path: Path | str,
    quota: SplitQuota = DEFAULT_DENSE_QUOTA,
    base_seed: int = 405106,
) -> Dict[str, Any]:
    """Step-5 ONLY: build `test_dense` AFTER exclusive lock exists on disk.

    Verifies 0 env_hash overlap with all 817 standard environments and raises immediately
    on overlap or quota shortfall.
    """
    lock_p = Path(lock_path)
    if not lock_p.is_file():
        raise ContractError(
            f"Refusing to read sealed dense test file without active exclusive lock: {lock_p}"
        )
    ds_root = assert_safe_output_path(dataset_dir)
    manifest = json.loads((ds_root / "data_manifest.json").read_text(encoding="utf-8"))

    # Collect all 817 standard env_hashes to enforce strict 0 overlap
    standard_envs: Set[str] = set()
    for s in STANDARD_SPLITS:
        for erow in read_jsonl(ds_root / "environments" / f"{s}.jsonl"):
            standard_envs.add(erow["env_hash"])

    dense_envs, dense_tasks_by_env, dense_meta = import_ppnl_json_files(
        [(dense_json_path, "test_dense")],
        env_id_prefix="ppnl_dense6x6",
    )
    overlap = set(dense_envs.keys()) & standard_envs
    if overlap:
        raise ContractError(
            f"Sealed dense split overlaps {len(overlap)} standard environments!"
        )

    ordered_dense_envs = sorted(dense_envs.keys())
    rng = random.Random(derive_seed(base_seed, "dense_env_order", "test_dense"))
    rng.shuffle(ordered_dense_envs)

    target_bin_ratios = manifest["target_length_bin_ratios"]
    built = _build_one_split(
        split="test_dense",
        env_hashes_in_split=sorted(ordered_dense_envs),
        envs_by_hash=dense_envs,
        tasks_by_env_hash=dense_tasks_by_env,
        quota=quota,
        target_bin_ratios=target_bin_ratios,
        dataset_version=manifest["dataset_version"],
        base_seed=base_seed,
    )
    if built["stats"]["shortfalls"]:
        raise DatasetError(f"test_dense build had shortfalls: {built['stats']['shortfalls'][:5]}")

    written: List[Path] = []
    for p, rows in (
        (ds_root / "environments" / "test_dense.jsonl", built["env_rows"]),
        (ds_root / "tasks" / "test_dense.jsonl", built["task_rows"]),
        (ds_root / "samples" / "generate_test_dense.jsonl", built["gen_samples"]),
        (ds_root / "samples" / "verify_test_dense.jsonl", built["ver_samples"]),
        (ds_root / "samples" / "repair_test_dense.jsonl", built["rep_samples"]),
        (ds_root / "private" / "targets" / "test_dense.jsonl", built["targets"]),
        (ds_root / "perturbations" / "test_dense.jsonl", built["perturbations"]),
    ):
        write_jsonl(p, rows)
        written.append(p)

    dense_manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": manifest["dataset_version"],
        "lock_path": str(lock_p),
        "source_path": str(dense_json_path),
        "source_sha256": dense_meta["source_file_sha256"],
        "n_unique_envs": len(dense_envs),
        "overlap_with_standard_817_envs": 0,
        "filter_counts": dense_meta["filter_counts"],
        "stats": built["stats"],
        "file_sha256": {str(p.relative_to(ds_root)): file_sha256(p) for p in sorted(written)},
    }
    dm_path = ds_root / "test_dense_manifest.json"
    tmp_dm = dm_path.with_suffix(dm_path.suffix + ".tmp")
    with tmp_dm.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(dense_manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
    tmp_dm.replace(dm_path)
    return dense_manifest


def assert_sealed_test_lock_valid(
    lock_path: Path | str,
    *,
    expected_freeze_sha256: Optional[str] = None,
    eval_manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Shared guard enforcing that sealed test splits (`test_id`/`test_ood`/`test_dense`) are never read
    without a valid `sealed_test_opened.lock` bound to the study's freeze & eval manifests."""
    lk_p = Path(lock_path)
    if not lk_p.is_file():
        raise ContractError(
            f"Sealed test access denied: required lock file does not exist at {lk_p}."
        )
    try:
        lock_data = json.loads(lk_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractError(f"Corrupted sealed test lock at {lk_p}: {exc}") from exc
    if not isinstance(lock_data, dict) or not lock_data.get("freeze_manifest_sha256"):
        raise ContractError(f"Invalid sealed test lock payload at {lk_p}: missing freeze_manifest_sha256.")
    if expected_freeze_sha256 is not None and lock_data["freeze_manifest_sha256"] != expected_freeze_sha256:
        raise ContractError(
            f"Sealed test lock freeze_manifest_sha256 mismatch: {lock_data['freeze_manifest_sha256']} != {expected_freeze_sha256}"
        )
    lock_sha = file_sha256(lk_p)
    if eval_manifest_path is not None:
        em_p = Path(eval_manifest_path)
        if not em_p.is_file():
            raise ContractError(f"Missing eval_manifest.json at {em_p} for locked sealed test verification.")
        em_data = json.loads(em_p.read_text(encoding="utf-8"))
        if em_data.get("lock_sha256") != lock_sha:
            raise ContractError(
                f"eval_manifest lock_sha256 mismatch: {em_data.get('lock_sha256')} != {lock_sha}"
            )
        if em_data.get("freeze_manifest_sha256") != lock_data["freeze_manifest_sha256"]:
            raise ContractError(
                "eval_manifest freeze_manifest_sha256 does not match sealed_test_opened.lock."
            )
    return {"lock_path": str(lk_p), "lock_sha256": lock_sha, "lock_data": lock_data}


def verify_split_integrity_and_quotas(
    dataset_dir: Path | str,
    split: str,
    bundle: "SplitBundle",
    *,
    expected_quotas: Optional[Mapping[str, int]] = None,
    expected_file_sha256: Optional[Mapping[str, str]] = None,
) -> Dict[str, int]:
    """Verify split file SHA-256 digests against manifest + independent task denominators & unique IDs."""
    root = Path(dataset_dir)
    manifest_file = root / ("test_dense_manifest.json" if split == "test_dense" else "data_manifest.json")
    if not manifest_file.is_file():
        raise ContractError(f"Missing split manifest {manifest_file} for split={split!r}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_hashes = manifest.get("file_sha256", {})

    rel_files = (
        f"environments/{split}.jsonl",
        f"tasks/{split}.jsonl",
        f"samples/generate_{split}.jsonl",
        f"samples/verify_{split}.jsonl",
        f"samples/repair_{split}.jsonl",
        f"private/targets/{split}.jsonl",
    )
    for rel in rel_files:
        fpath = root / rel
        if not fpath.is_file():
            raise ContractError(f"Missing required split file {fpath}")
        actual = file_sha256(fpath)
        if rel in manifest_hashes and actual != manifest_hashes[rel]:
            raise ContractError(f"Split file SHA-256 mismatch for {rel}: {actual} != {manifest_hashes[rel]}")
        if expected_file_sha256 is not None and rel in expected_file_sha256:
            if actual != expected_file_sha256[rel]:
                raise ContractError(
                    f"Frozen split file SHA-256 mismatch for {rel}: {actual} != {expected_file_sha256[rel]}"
                )

    # Resolve independent expected quotas (explicit frozen quotas take precedence over manifest counts)
    resolved_quotas: Dict[str, int] = {}
    if expected_quotas is not None:
        for t in VALID_TASKS:
            if t not in expected_quotas:
                raise ContractError(f"expected_quotas missing task {t!r}")
            resolved_quotas[t] = int(expected_quotas[t])
    elif split == "test_dense":
        st = manifest.get("stats", {}).get("n_task_records", {})
        for t in VALID_TASKS:
            if t not in st:
                raise ContractError(f"test_dense_manifest.json missing n_task_records[{t!r}]")
            resolved_quotas[t] = int(st[t])
    else:
        st = manifest.get("splits", {}).get(split, {}).get("n_task_records", {})
        for t in VALID_TASKS:
            if t not in st:
                raise ContractError(f"data_manifest.json missing splits[{split!r}].n_task_records[{t!r}]")
            resolved_quotas[t] = int(st[t])

    for t in VALID_TASKS:
        rows = bundle.samples_by_task[t]
        sids = [r["sample_id"] for r in rows]
        if len(sids) != len(set(sids)):
            raise ContractError(f"Duplicate sample_ids detected in {t}_{split}")
        if len(rows) != resolved_quotas[t]:
            raise ContractError(
                f"Independent quota mismatch for {t}_{split}: file has {len(rows)} rows, expected {resolved_quotas[t]}"
            )
    return resolved_quotas


# ---------------------------------------------------------------------------
# SplitBundle Loader (With Hard Read-Whitelist Guard) & Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitBundle:
    """In-memory view of one audited dataset split (environments, tasks, public samples, optional private targets)."""

    dataset_dir: Path
    dataset_version: str
    split: str
    envs_by_hash: Mapping[str, Dict[str, Any]]
    tasks_by_hash: Mapping[str, TaskView]
    samples_by_task: Mapping[str, List[Dict[str, Any]]]
    targets_by_id: Optional[Mapping[str, Dict[str, Any]]]


def load_split_bundle(
    dataset_dir: Path | str,
    split: str,
    *,
    allowed_splits: Optional[AbstractSet[str]] = None,
    include_private_targets: bool = True,
) -> SplitBundle:
    """Load one split strictly under `allowed_splits` whitelist guard (blocks indirect reads)."""
    if allowed_splits is not None and split not in allowed_splits:
        raise ContractError(
            f"Split access denied by read-whitelist guard: attempted to read split={split!r}, "
            f"allowed_splits={sorted(allowed_splits)}."
        )
    root = Path(dataset_dir)
    manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf-8"))

    env_path = root / "environments" / f"{split}.jsonl"
    task_path = root / "tasks" / f"{split}.jsonl"
    if not env_path.is_file() or not task_path.is_file():
        raise ContractError(f"Missing environment or task files for split={split!r} in {root}")

    envs_by_hash: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(env_path):
        envs_by_hash[row["env_hash"]] = row

    tasks_by_hash: Dict[str, TaskView] = {}
    for row in read_jsonl(task_path):
        erow = envs_by_hash[row["env_hash"]]
        tasks_by_hash[row["task_hash"]] = TaskView.from_raw(
            erow["height"], erow["width"], erow["cells"], row["start"], row["goal"]
        )

    samples_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for task_name in VALID_TASKS:
        samples_by_task[task_name] = read_jsonl(root / "samples" / f"{task_name}_{split}.jsonl")

    targets_by_id: Optional[Dict[str, Dict[str, Any]]] = None
    if include_private_targets:
        targets_by_id = {
            row["sample_id"]: row for row in read_jsonl(root / "private" / "targets" / f"{split}.jsonl")
        }

    return SplitBundle(
        dataset_dir=root,
        dataset_version=manifest["dataset_version"],
        split=split,
        envs_by_hash=envs_by_hash,
        tasks_by_hash=tasks_by_hash,
        samples_by_task=samples_by_task,
        targets_by_id=targets_by_id,
    )


def audit_dataset(
    dataset_dir: Path | str,
    *,
    allowed_splits: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Audit disk SHA-256, env isolation, shortest-path optimality, execution match, edit replay,
    and training budget manifest — respecting `allowed_splits` so exploration never touches dev/test."""
    root = Path(dataset_dir)
    manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf-8"))
    splits_to_audit = tuple(allowed_splits) if allowed_splits is not None else STANDARD_SPLITS

    # 1. File SHA-256 verification scoped ONLY to permitted splits + safe manifests
    #    When allowed_splits restricts splits, NEVER open global multi-split files
    #    (perturbations.jsonl / private/valid_construction.jsonl) that contain dev/test_* rows!
    all_standard_present = set(STANDARD_SPLITS).issubset(set(splits_to_audit))
    for rel_path, expected_sha in manifest["file_sha256"].items():
        if allowed_splits is not None:
            if not all_standard_present and rel_path in ("perturbations.jsonl", "private/valid_construction.jsonl"):
                continue
            if any(
                rel_path.endswith(f"/{s}.jsonl") or rel_path.endswith(f"_{s}.jsonl")
                for s in ("train", "train_sub", "inner_val", "dev", "test_id", "test_ood", "test_dense")
                if s not in splits_to_audit
            ):
                continue
        actual = file_sha256(root / rel_path)
        if actual != expected_sha:
            raise ContractError(f"SHA-256 mismatch for {rel_path}: {actual} != {expected_sha}")

    # 2. Audit each permitted split strictly against its own perturbations/{split}.jsonl
    envs_by_split: Dict[str, Set[str]] = {}
    total_checked = 0
    for split in splits_to_audit:
        sp_pert_path = root / "perturbations" / f"{split}.jsonl"
        if not sp_pert_path.is_file():
            raise ContractError(
                f"Missing split-scoped perturbation manifest {sp_pert_path}; "
                "restricted audit refuses to read global multi-split perturbations.jsonl."
            )
        pert_by_cid: Dict[str, List[EditOp]] = {}
        for prow in read_jsonl(sp_pert_path):
            op = EditOp(
                prow["edit_id"], prow["edit_type"], prow["anchor_original"],
                tuple(prow["old_tokens"]), tuple(prow["new_tokens"]), tuple(prow["removed_suffix"]),
                prow["proposal_seed"], prow["edit_order"], prow["requested_reason"], prow["solo_execution"],
            )
            pert_by_cid.setdefault(prow["candidate_id"], []).append(op)

        bundle = load_split_bundle(root, split, allowed_splits=set(splits_to_audit), include_private_targets=True)
        assert bundle.targets_by_id is not None
        envs_by_split[split] = set(bundle.envs_by_hash.keys())
        for eh, erow in bundle.envs_by_hash.items():
            if compute_env_hash(erow["height"], erow["width"], erow["cells"]) != eh:
                raise ContractError(f"Corrupted env_hash {eh} in {split}")

        for task_name in VALID_TASKS:
            seen_cids: Set[str] = set()
            for srow in bundle.samples_by_task[task_name]:
                total_checked += 1
                sid = srow["sample_id"]
                tgt = bundle.targets_by_id[sid]
                tv = bundle.tasks_by_hash[srow["task_hash"]]
                bfs_ref = shortest_path(tv)
                ref_acts = tgt["reference_actions"]
                # Valid shortest-path check (supports BOTH fixed BFS and randomized shortest paths!)
                ref_exec = execute(tv, ref_acts)
                if bfs_ref is None or not ref_exec.valid or len(ref_acts) != len(bfs_ref) or len(bfs_ref) != tgt["shortest_length"]:
                    raise ContractError(f"Reference shortest-path mismatch for {sid}")
                if task_name == "generate":
                    continue
                cid = srow["candidate_id"]
                cand = srow["candidate_actions"]
                if cid in seen_cids:
                    raise ContractError(f"Duplicate candidate_id {cid} in {task_name}_{split}")
                seen_cids.add(cid)
                if compute_candidate_id(srow["task_hash"], cand) != cid:
                    raise ContractError(f"candidate_id mismatch for {sid}")
                res = execute(tv, cand)
                if res.to_dict() != tgt["gold_execution"]:
                    raise ContractError(f"gold_execution mismatch for {sid}")
                if task_name == "repair" and res.valid:
                    raise ContractError(f"Repair sample {sid} must be invalid")
                if srow["candidate_kind"] in ("single_error", "double_error"):
                    ops = pert_by_cid.get(cid, [])
                    expected_n = 1 if srow["candidate_kind"] == "single_error" else 2
                    groups: Dict[str, List[EditOp]] = {}
                    for op in ops:
                        groups.setdefault(op.edit_id.rsplit(":", 1)[0], []).append(op)
                    matched_group = None
                    for grp in groups.values():
                        if len(grp) == expected_n:
                            try:
                                verify_perturbation_replay(tv, ref_acts, cand, grp)
                                matched_group = grp
                                break
                            except ContractError:
                                continue
                    if matched_group is None:
                        raise ContractError(f"Perturbation replay check failed for {sid} ({cid})")

    # 3. Pairwise overlap across audited splits
    for i, s1 in enumerate(splits_to_audit):
        for s2 in splits_to_audit[i + 1 :]:
            if {s1, s2} in ({"train", "train_sub"}, {"train", "inner_val"}):
                continue
            inter = envs_by_split[s1] & envs_by_split[s2]
            if inter:
                raise ContractError(f"Env overlap between {s1} and {s2}: {len(inter)}")

    # 4. Verify training_budget_manifest.json invariants
    budget = json.loads((root / "training_budget_manifest.json").read_text(encoding="utf-8"))
    if not budget["within_4000_union_cap"]:
        raise ContractError("Training budget union exceeds 4,000 cap.")
    if not budget["train_sub_is_strict_subset_of_mother"] or not budget["inner_val_is_strict_subset_of_mother"]:
        raise ContractError("train_sub and inner_val must be strict subsets of mother pool.")
    if budget["train_sub_inner_val_env_overlap"] != 0:
        raise ContractError("train_sub and inner_val environments must not overlap.")

    return {
        "audit_passed": True,
        "splits_audited": list(splits_to_audit),
        "total_samples_audited": total_checked,
        "dataset_version": manifest["dataset_version"],
    }


def compute_record_content_fingerprint(
    *,
    task: str,
    task_view: TaskView,
    candidate_actions: Optional[Sequence[str]],
    target_text: str,
) -> str:
    """Canonical SHA-256 content fingerprint over (task, task_content, candidate, target) for cross-profile dedup."""
    return sha256_canon(
        {
            "task": task,
            "height": task_view.height,
            "width": task_view.width,
            "cells": [list(row) for row in task_view.cells],
            "start": [task_view.start[0], task_view.start[1]],
            "goal": [task_view.goal[0], task_view.goal[1]],
            "candidate_actions": None if candidate_actions is None else list(candidate_actions),
            "target_text": target_text,
        }
    )


def compute_bundle_content_fingerprints(bundle: SplitBundle) -> List[str]:
    """Compute canonical content fingerprints for all G/V/R rows in a loaded SplitBundle."""
    if bundle.targets_by_id is None:
        raise ContractError("compute_bundle_content_fingerprints requires include_private_targets=True.")
    fps: List[str] = []
    for task_name in VALID_TASKS:
        for srow in bundle.samples_by_task[task_name]:
            sid = srow["sample_id"]
            tv = bundle.tasks_by_hash[srow["task_hash"]]
            tgt = bundle.targets_by_id[sid]
            fps.append(
                compute_record_content_fingerprint(
                    task=task_name,
                    task_view=tv,
                    candidate_actions=srow.get("candidate_actions"),
                    target_text=str(tgt["target_text"]),
                )
            )
    return fps


def compute_cross_profile_budget_audit(
    profile_dirs: Mapping[str, Path | str],
    *,
    split: str = "train",
    allowed_splits: Optional[AbstractSet[str]] = None,
) -> Dict[str, Any]:
    """Audit per-arm, pairwise, and project-wide deduplicated training record counts by content fingerprint."""
    per_arm_sets: Dict[str, Set[str]] = {}
    per_arm_raw: Dict[str, int] = {}
    per_arm_by_task: Dict[str, Dict[str, int]] = {}
    for name, dpath in profile_dirs.items():
        b = load_split_bundle(dpath, split, allowed_splits=allowed_splits, include_private_targets=True)
        fps = compute_bundle_content_fingerprints(b)
        per_arm_raw[name] = len(fps)
        per_arm_sets[name] = set(fps)
        per_arm_by_task[name] = {t: len(b.samples_by_task[t]) for t in VALID_TASKS}

    names = sorted(per_arm_sets.keys())
    paired_unions: Dict[str, Dict[str, Any]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            u = per_arm_sets[a] | per_arm_sets[b]
            inter = per_arm_sets[a] & per_arm_sets[b]
            paired_unions[f"{a}__vs__{b}"] = {
                "sum_raw": per_arm_raw[a] + per_arm_raw[b],
                "union_unique_content": len(u),
                "shared_unique_content": len(inter),
                "within_4000_sum_cap": (per_arm_raw[a] + per_arm_raw[b]) <= 4000,
                "within_4000_union_cap": len(u) <= 4000,
            }

    all_union: Set[str] = set().union(*per_arm_sets.values()) if per_arm_sets else set()
    return {
        "split": split,
        "per_arm": {
            name: {
                "raw_records": per_arm_raw[name],
                "unique_content_fingerprints": len(per_arm_sets[name]),
                "by_task": per_arm_by_task[name],
                "within_4000_cap": per_arm_raw[name] <= 4000,
            }
            for name in names
        },
        "paired": paired_unions,
        "project_wide_union_unique_content": len(all_union),
        "project_wide_sum_raw": sum(per_arm_raw.values()),
    }
