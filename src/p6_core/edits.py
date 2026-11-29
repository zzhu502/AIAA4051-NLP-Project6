"""Valid non-optimal route construction and single/double controlled edit engine.

Implements contract §3.1 (v1.3.1 B2, B4, B5 & p.8-9):
- Valid non-optimal default: `round_trip` (insert walkable move + inverse, length L* + 2).
- 4 edit types: substitute, delete, insert, truncate (unknown token fixed to 'jump').
- All anchors are strictly 1-based on original `base_actions`.
- B2 canonicalization: proper prefix -> `truncate` at keep_len + 1; else minimal anchor.
- B5 length cap: len(candidate) <= len(base_actions) + 2.
- OOD double edits: independent proposals from same base, canonical |a1 - a2| >= 2,
  at most one truncate (whose anchor must be > the other edit's anchor), deterministic
  replay largest-anchor-first, both solo_executions invalid, combined invalid and distinct
  from base and both solo routes.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .errors import ContractError, DatasetError
from .executor import BFS_ACTION_ORDER, INVERSE_MOVE, MOVES, execute
from .hashing import compute_candidate_id
from .types import EditOp, ExecutionResult, TaskView, VALID_EDIT_TYPES, VALID_REASONS

UNKNOWN_ACTION_TOKEN = "jump"
MAX_CANDIDATE_OVERHEAD = 2

REASON_EDIT_ROTATION: Dict[str, Tuple[str, ...]] = {
    "collision": ("substitute", "delete", "insert"),
    "out_of_bounds": ("substitute", "insert"),
    "illegal_action": ("substitute", "insert"),
    "goal_not_reached": ("substitute", "delete", "insert", "truncate"),
}


def get_single_edit_type(reason: str, slot_index_in_reason: int) -> str:
    """Return B2 rotated edit_type for a single-error slot."""
    if reason not in REASON_EDIT_ROTATION:
        raise ContractError(f"Unknown reason {reason!r}")
    table = REASON_EDIT_ROTATION[reason]
    return table[slot_index_in_reason % len(table)]


def get_double_edit_types(reason: str, slot_index_in_group: int) -> Tuple[str, str]:
    """Return B2 rotated (edit_A_type, edit_B_type) pair for a double-error slot.

    Rule: edit_A = T[j % n], edit_B = ALL[(j // n) % 4]; if both truncate, edit_B = substitute.
    """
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
    task: TaskView,
    base_actions: Sequence[str],
    rng: random.Random,
) -> Optional[Tuple[List[str], Dict[str, Any]]]:
    """Construct a valid feasible_nonoptimal route via `round_trip` (length L* + 2).

    At a 1-based anchor i in [1, L + 1], insert a walkable move `m` from the position
    reached after base_actions[:i-1] followed immediately by `INVERSE_MOVE[m]`.
    """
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
                candidate = (
                    list(base_actions[: anchor - 1])
                    + [mv, inv]
                    + list(base_actions[anchor - 1 :])
                )
                res = execute(task, candidate)
                if res.valid and len(candidate) == L + 2:
                    meta = {
                        "method": "round_trip",
                        "anchor": anchor,
                        "tokens": [mv, inv],
                    }
                    return candidate, meta
    return None


def validate_edit_against_base(base_actions: Sequence[str], edit: EditOp) -> None:
    """Validate that a 1-based EditOp is structurally legal on `base_actions`."""
    L = len(base_actions)
    a = edit.anchor_original
    if edit.edit_type not in VALID_EDIT_TYPES:
        raise ContractError(f"Unknown edit_type: {edit.edit_type!r}")
    if edit.edit_type == "substitute":
        if not (1 <= a <= L):
            raise ContractError(f"substitute anchor {a} out of [1, {L}]")
        if tuple(edit.old_tokens) != (base_actions[a - 1],):
            raise ContractError(
                f"substitute old_tokens {edit.old_tokens} != {(base_actions[a - 1],)}"
            )
        if len(edit.new_tokens) != 1 or edit.new_tokens[0] == edit.old_tokens[0]:
            raise ContractError("substitute requires exactly one different new token.")
        if len(edit.removed_suffix) != 0:
            raise ContractError("substitute must have empty removed_suffix.")
    elif edit.edit_type == "delete":
        if not (1 <= a <= L):
            raise ContractError(f"delete anchor {a} out of [1, {L}]")
        if tuple(edit.old_tokens) != (base_actions[a - 1],):
            raise ContractError(
                f"delete old_tokens {edit.old_tokens} != {(base_actions[a - 1],)}"
            )
        if len(edit.new_tokens) != 0 or len(edit.removed_suffix) != 0:
            raise ContractError("delete must have empty new_tokens and removed_suffix.")
    elif edit.edit_type == "insert":
        if not (1 <= a <= L + 1):
            raise ContractError(f"insert anchor {a} out of [1, {L + 1}]")
        if len(edit.old_tokens) != 0 or len(edit.removed_suffix) != 0:
            raise ContractError("insert must have empty old_tokens and removed_suffix.")
        if len(edit.new_tokens) != 1:
            raise ContractError("insert requires exactly one new token.")
    elif edit.edit_type == "truncate":
        if not (1 <= a <= L):
            raise ContractError(f"truncate anchor {a} out of [1, {L}]")
        expected_suffix = tuple(base_actions[a - 1 :])
        if tuple(edit.old_tokens) != expected_suffix or tuple(edit.removed_suffix) != expected_suffix:
            raise ContractError("truncate old_tokens and removed_suffix must match base[a-1:].")
        if len(edit.new_tokens) != 0:
            raise ContractError("truncate must have empty new_tokens.")


def apply_at_original_anchor(route: List[str], edit: EditOp) -> List[str]:
    """Apply one 1-based EditOp to `route` (caller ensures descending-anchor order for multi-edit)."""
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
    """Canonicalize an edit on `base_actions` per contract B2.

    1. If resulting route is a proper prefix of `base_actions`, relabel as `truncate`
       with `anchor_original = len(result) + 1` (e.g. delete@L -> truncate@L).
    2. Otherwise choose the smallest 1-based anchor reproducing the exact same array
       under the same edit_type.
    """
    validate_edit_against_base(base_actions, edit)
    base_list = list(base_actions)
    L = len(base_list)
    result = apply_at_original_anchor(base_list, edit)

    if len(result) < L and result == base_list[: len(result)]:
        trunc_anchor = len(result) + 1
        suffix = tuple(base_list[len(result) :])
        return EditOp(
            edit_id=edit.edit_id,
            edit_type="truncate",
            anchor_original=trunc_anchor,
            old_tokens=suffix,
            new_tokens=(),
            removed_suffix=suffix,
            proposal_seed=edit.proposal_seed,
            edit_order=edit.edit_order,
            requested_reason=edit.requested_reason,
            solo_execution=edit.solo_execution,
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
                    edit_id=edit.edit_id,
                    edit_type="substitute",
                    anchor_original=cand_a,
                    old_tokens=(base_list[cand_a - 1],),
                    new_tokens=(new_tok,),
                    removed_suffix=(),
                    proposal_seed=edit.proposal_seed,
                    edit_order=edit.edit_order,
                    requested_reason=edit.requested_reason,
                    solo_execution=edit.solo_execution,
                )
    elif edit.edit_type == "delete":
        for cand_a in range(1, L + 1):
            trial = list(base_list)
            del trial[cand_a - 1]
            if trial == result:
                return EditOp(
                    edit_id=edit.edit_id,
                    edit_type="delete",
                    anchor_original=cand_a,
                    old_tokens=(base_list[cand_a - 1],),
                    new_tokens=(),
                    removed_suffix=(),
                    proposal_seed=edit.proposal_seed,
                    edit_order=edit.edit_order,
                    requested_reason=edit.requested_reason,
                    solo_execution=edit.solo_execution,
                )
    elif edit.edit_type == "insert":
        new_tok = edit.new_tokens[0]
        for cand_a in range(1, L + 2):
            trial = list(base_list)
            trial.insert(cand_a - 1, new_tok)
            if trial == result:
                return EditOp(
                    edit_id=edit.edit_id,
                    edit_type="insert",
                    anchor_original=cand_a,
                    old_tokens=(),
                    new_tokens=(new_tok,),
                    removed_suffix=(),
                    proposal_seed=edit.proposal_seed,
                    edit_order=edit.edit_order,
                    requested_reason=edit.requested_reason,
                    solo_execution=edit.solo_execution,
                )

    return edit


def validate_double_edit_anchors(edits: Sequence[EditOp]) -> None:
    """Enforce contract §3.1 double-edit anchor separation and truncate rules."""
    if len(edits) != 2:
        raise ContractError(f"Expected 2 edits for double-edit check, got {len(edits)}")
    e1, e2 = edits[0], edits[1]
    if abs(e1.anchor_original - e2.anchor_original) < 2:
        raise ContractError(
            f"Double-edit anchors must satisfy |a1 - a2| >= 2, got {e1.anchor_original} and {e2.anchor_original}"
        )
    truncs = [e for e in (e1, e2) if e.edit_type == "truncate"]
    if len(truncs) > 1:
        raise ContractError("Double-edit allows at most one truncate.")
    if len(truncs) == 1:
        trunc_edit = truncs[0]
        other = e2 if trunc_edit is e1 else e1
        if other.anchor_original >= trunc_edit.anchor_original:
            raise ContractError(
                f"When truncate exists (anchor={trunc_edit.anchor_original}), "
                f"other edit anchor ({other.anchor_original}) must be strictly smaller."
            )


def replay_edits(
    base_actions: Sequence[str], edits: Sequence[EditOp]
) -> Tuple[List[str], List[EditOp]]:
    """Deterministically replay 1 or 2 original-anchor edits (larger anchor first).

    Preserves `edit_id` while assigning 1-based `edit_order` for actual replay sequence.
    """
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
                edit_id=op.edit_id,
                edit_type=op.edit_type,
                anchor_original=op.anchor_original,
                old_tokens=op.old_tokens,
                new_tokens=op.new_tokens,
                removed_suffix=op.removed_suffix,
                proposal_seed=op.proposal_seed,
                edit_order=order_idx,
                requested_reason=op.requested_reason,
                solo_execution=op.solo_execution,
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
    """Sample one raw 1-based EditOp independently from `base_actions`."""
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
        raw = EditOp(
            edit_id=edit_id,
            edit_type="substitute",
            anchor_original=anchor,
            old_tokens=(old_tok,),
            new_tokens=(new_tok,),
            removed_suffix=(),
            proposal_seed=proposal_seed,
            requested_reason=requested_reason,
        )
    elif edit_type == "delete":
        anchor = rng.randint(1, L)
        raw = EditOp(
            edit_id=edit_id,
            edit_type="delete",
            anchor_original=anchor,
            old_tokens=(base_actions[anchor - 1],),
            new_tokens=(),
            removed_suffix=(),
            proposal_seed=proposal_seed,
            requested_reason=requested_reason,
        )
    elif edit_type == "insert":
        anchor = rng.randint(1, L + 1)
        if force_unknown_token:
            new_tok = UNKNOWN_ACTION_TOKEN
        else:
            pool = list(BFS_ACTION_ORDER)
            if allow_unknown_token:
                pool.append(UNKNOWN_ACTION_TOKEN)
            new_tok = rng.choice(pool)
        raw = EditOp(
            edit_id=edit_id,
            edit_type="insert",
            anchor_original=anchor,
            old_tokens=(),
            new_tokens=(new_tok,),
            removed_suffix=(),
            proposal_seed=proposal_seed,
            requested_reason=requested_reason,
        )
    elif edit_type == "truncate":
        anchor = rng.randint(1, L)
        suffix = tuple(base_actions[anchor - 1 :])
        raw = EditOp(
            edit_id=edit_id,
            edit_type="truncate",
            anchor_original=anchor,
            old_tokens=suffix,
            new_tokens=(),
            removed_suffix=suffix,
            proposal_seed=proposal_seed,
            requested_reason=requested_reason,
        )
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
    """Propose one single-error candidate and verify against strict executor.

    Returns `(candidate_actions, exec_result, [edit_op], reject_reason)`.
    `reject_reason` is None iff accepted.
    """
    L = len(base_actions)
    op = _sample_single_raw_edit(
        base_actions,
        requested_edit_type,
        rng=rng,
        edit_id=edit_id,
        proposal_seed=proposal_seed,
        requested_reason=requested_reason,
        force_unknown_token=(requested_reason == "illegal_action"),
        allow_unknown_token=False,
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
        edit_id=replayed[0].edit_id,
        edit_type=replayed[0].edit_type,
        anchor_original=replayed[0].anchor_original,
        old_tokens=replayed[0].old_tokens,
        new_tokens=replayed[0].new_tokens,
        removed_suffix=replayed[0].removed_suffix,
        proposal_seed=replayed[0].proposal_seed,
        edit_order=1,
        requested_reason=requested_reason,
        solo_execution=res.to_dict(),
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
    """Propose one double-error candidate with two independent base-anchored edits.

    Enforces all contract §3.1 OOD acceptance checks:
    - Independent proposals from `base_actions`, each individually canonicalized.
    - `|a1 - a2| >= 2`, at most one truncate, other anchor < truncate anchor.
    - Both `solo_execution` invalid.
    - Combined replay invalid, matches `requested_reason`, distinct from base and both solos,
      and length <= L* + 2.
    """
    L = len(base_actions)
    op_a = _sample_single_raw_edit(
        base_actions,
        edit_type_a,
        rng=rng,
        edit_id=edit_id_a,
        proposal_seed=proposal_seed,
        requested_reason=requested_reason,
        force_unknown_token=(requested_reason == "illegal_action"),
        allow_unknown_token=False,
    )
    op_b = _sample_single_raw_edit(
        base_actions,
        edit_type_b,
        rng=rng,
        edit_id=edit_id_b,
        proposal_seed=proposal_seed,
        requested_reason=requested_reason,
        force_unknown_token=False,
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

    op_a_with_solo = EditOp(
        edit_id=op_a.edit_id,
        edit_type=op_a.edit_type,
        anchor_original=op_a.anchor_original,
        old_tokens=op_a.old_tokens,
        new_tokens=op_a.new_tokens,
        removed_suffix=op_a.removed_suffix,
        proposal_seed=op_a.proposal_seed,
        requested_reason=requested_reason,
        solo_execution=solo_a_res.to_dict(),
    )
    op_b_with_solo = EditOp(
        edit_id=op_b.edit_id,
        edit_type=op_b.edit_type,
        anchor_original=op_b.anchor_original,
        old_tokens=op_b.old_tokens,
        new_tokens=op_b.new_tokens,
        removed_suffix=op_b.removed_suffix,
        proposal_seed=op_b.proposal_seed,
        requested_reason=requested_reason,
        solo_execution=solo_b_res.to_dict(),
    )

    combined_route, ordered_ops = replay_edits(base_actions, [op_a_with_solo, op_b_with_solo])
    if len(combined_route) > L + MAX_CANDIDATE_OVERHEAD:
        return None, None, None, "length_exceeded"
    if (
        combined_route == list(base_actions)
        or combined_route == solo_a_route
        or combined_route == solo_b_route
    ):
        return None, None, None, "edit_cancelled_or_noop"

    combined_res = execute(task, combined_route)
    if combined_res.valid:
        return None, None, None, "still_valid"
    if combined_res.reason != requested_reason:
        return None, None, None, "reason_mismatch"

    return combined_route, combined_res, ordered_ops, None


def verify_perturbation_replay(
    task: TaskView,
    base_actions: Sequence[str],
    candidate_actions: Sequence[str],
    edits: Sequence[EditOp],
) -> None:
    """Audit helper: assert deterministic replay, solo invalidations, and combined invalidation."""
    replayed, _ = replay_edits(base_actions, edits)
    if replayed != list(candidate_actions):
        raise ContractError(
            f"Replay mismatch: expected {list(candidate_actions)}, got {replayed}"
        )
    for op in edits:
        solo_route, _ = replay_edits(base_actions, [op])
        solo_res = execute(task, solo_route)
        if solo_res.valid:
            raise ContractError(f"Edit {op.edit_id} solo_execution unexpectedly valid.")
    combined_res = execute(task, replayed)
    if combined_res.valid:
        raise ContractError("Combined perturbed route unexpectedly valid.")
    if len(replayed) > len(base_actions) + MAX_CANDIDATE_OVERHEAD:
        raise ContractError("Candidate length exceeds L* + 2 cap.")
