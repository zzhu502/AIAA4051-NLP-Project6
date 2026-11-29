"""Unified dataset builder and on-disk integrity auditor for Practice & Formal tracks (v2.2).

Implements:
- Environment-level isolation across train / dev / test_id / test_ood (no `diag` split).
- Default v2.2 quotas: train=4,000 (1,200/1,400/1,400), dev/test_id/test_ood=200 (60/70/70).
- B1 deterministic slot scheduling (verify valid -> verify invalid -> repair; max 500 proposals/slot).
- B2 edit type rotation & canonicalization; OOD double edits on test_ood invalid slots.
- B3 shortest-length bin pre-assignment (3-4 / 5-6 / 7+) across dev/test_id/test_ood.
- Full on-disk audit: SHA-256 verification, 0 env_hash overlap across splits & forbidden set,
  BFS optimality check, strict execution match, deterministic edit replay & solo_execution checks.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .edits import (
    MAX_CANDIDATE_OVERHEAD,
    build_round_trip,
    get_double_edit_types,
    get_single_edit_type,
    propose_double_error,
    propose_single_error,
    verify_perturbation_replay,
)
from .errors import ContractError, DatasetError
from .executor import execute, shortest_path
from .hashing import (
    compute_candidate_id,
    compute_env_hash,
    compute_task_hash,
    derive_seed,
    file_sha256,
)
from .parser import format_verdict
from .synthetic import RawTaskRecord, length_bin
from .types import (
    CONTRACT_VERSION,
    EditOp,
    SCHEMA_VERSION,
    TaskView,
    VALID_REASONS,
    VALID_SPLITS,
)

MAX_PROPOSALS_PER_SLOT = 500
BIN_DEVIATION_THRESHOLD = 0.10


@dataclass(frozen=True)
class SplitQuota:
    """Task record quotas for one split."""

    env_count: Optional[int]  # None means "all remaining environments" (train)
    generate: int
    verify_optimal: int
    verify_nonoptimal: int
    verify_invalid_per_reason: Tuple[int, int, int, int]
    repair_per_reason: Tuple[int, int, int, int]
    is_double_error: bool = False
    control_length_bins: bool = False


DEFAULT_V22_QUOTAS: Dict[str, SplitQuota] = {
    "train": SplitQuota(
        env_count=None,
        generate=1200,
        verify_optimal=350,
        verify_nonoptimal=350,
        verify_invalid_per_reason=(175, 175, 175, 175),
        repair_per_reason=(350, 350, 350, 350),
        is_double_error=False,
        control_length_bins=False,
    ),
    "dev": SplitQuota(
        env_count=60,
        generate=60,
        verify_optimal=18,
        verify_nonoptimal=17,
        verify_invalid_per_reason=(9, 9, 9, 8),
        repair_per_reason=(18, 18, 17, 17),
        is_double_error=False,
        control_length_bins=True,
    ),
    "test_id": SplitQuota(
        env_count=60,
        generate=60,
        verify_optimal=18,
        verify_nonoptimal=17,
        verify_invalid_per_reason=(9, 9, 9, 8),
        repair_per_reason=(18, 18, 17, 17),
        is_double_error=False,
        control_length_bins=True,
    ),
    "test_ood": SplitQuota(
        env_count=60,
        generate=60,
        verify_optimal=18,
        verify_nonoptimal=17,
        verify_invalid_per_reason=(9, 9, 9, 8),
        repair_per_reason=(18, 18, 17, 17),
        is_double_error=True,
        control_length_bins=True,
    ),
}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _allocate_bins(
    total_slots: int, target_ratios: Mapping[str, float], rng: random.Random
) -> List[str]:
    """Deterministically assign length bins matching target_ratios and shuffle via B7 seed."""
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


def _assign_splits(
    env_hashes: Sequence[str],
    quotas: Mapping[str, SplitQuota],
    base_seed: int,
) -> Dict[str, List[str]]:
    """Sort env_hashes, shuffle with B7 seed (purpose='split_assign'), and partition cleanly."""
    ordered = sorted(env_hashes)
    rng = random.Random(derive_seed(base_seed, "split_assign", "all_envs"))
    rng.shuffle(ordered)

    fixed_splits = ("dev", "test_id", "test_ood")
    needed = sum(quotas[s].env_count or 0 for s in fixed_splits)
    if len(ordered) <= needed:
        raise DatasetError(
            f"Not enough environments ({len(ordered)}) for dev/test_id/test_ood ({needed})."
        )

    split_envs: Dict[str, List[str]] = {}
    cursor = 0
    for s in fixed_splits:
        cnt = quotas[s].env_count
        assert cnt is not None
        split_envs[s] = sorted(ordered[cursor : cursor + cnt])
        cursor += cnt
    split_envs["train"] = sorted(ordered[cursor:])
    return split_envs


def _sample_generate_tasks(
    split: str,
    env_hashes: Sequence[str],
    tasks_by_env: Mapping[str, List[RawTaskRecord]],
    quota_gen: int,
    base_seed: int,
) -> List[RawTaskRecord]:
    """Select generate records: distinct envs for dev/test_id/test_ood; stable round-robin for train."""
    rng = random.Random(derive_seed(base_seed, "generate_select", split))
    env_list = list(env_hashes)
    if split != "train":
        if len(env_list) < quota_gen:
            raise DatasetError(
                f"Split {split} has only {len(env_list)} envs, cannot sample {quota_gen} distinct-env generate tasks."
            )
        selected: List[RawTaskRecord] = []
        for eh in env_list[:quota_gen]:
            pool = tasks_by_env[eh]
            selected.append(pool[rng.randrange(len(pool))])
        return selected

    # Train: stable round-robin across train environments without reusing the same task.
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


def build_dataset(
    *,
    envs_by_hash: Mapping[str, Mapping[str, Any]],
    tasks_by_env_hash: Mapping[str, List[RawTaskRecord]],
    output_dir: Path | str,
    track: str,
    dataset_version: str,
    base_seed: int = 405106,
    quotas: Mapping[str, SplitQuota] = DEFAULT_V22_QUOTAS,
    forbidden_env_hashes: AbstractSet[str] = frozenset(),
    upstream_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete v2.2 JSONL dataset artifacts and write `data_manifest.json`."""
    if track not in ("practice", "formal"):
        raise ContractError(f"track must be 'practice' or 'formal', got {track!r}")
    if track == "practice" and not dataset_version.startswith("prac-"):
        raise ContractError(f"Practice dataset_version must start with 'prac-', got {dataset_version!r}")
    if track == "formal" and not dataset_version.startswith("formal-"):
        raise ContractError(f"Formal dataset_version must start with 'formal-', got {dataset_version!r}")

    overlap = set(envs_by_hash.keys()).intersection(forbidden_env_hashes)
    if overlap:
        raise ContractError(
            f"Leakage detected: {len(overlap)} environment hashes overlap forbidden_env_hashes!"
        )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    split_envs = _assign_splits(list(envs_by_hash.keys()), quotas, base_seed)

    # Compute pooled length-bin target ratios across dev / test_id / test_ood task pools (B3).
    pooled_bins: Dict[str, int] = {"3-4": 0, "5-6": 0, "7+": 0}
    for s in ("dev", "test_id", "test_ood"):
        for eh in split_envs[s]:
            for rec in tasks_by_env_hash[eh]:
                pooled_bins[length_bin(rec.shortest_length)] += 1
    pooled_total = sum(pooled_bins.values())
    target_bin_ratios = {
        b: (pooled_bins[b] / pooled_total if pooled_total > 0 else 0.0)
        for b in ("3-4", "5-6", "7+")
    }

    all_perturbations: List[Dict[str, Any]] = []
    valid_constructions: List[Dict[str, Any]] = []
    written_files: List[Path] = []

    split_stats: Dict[str, Any] = {}
    global_max_cand_len = 0
    global_max_target_len = 0
    purposes_used = [
        "split_assign",
        "generate_select",
        "train_gen_env_order",
        "bin_assign",
        "slot_propose",
    ]

    for split in VALID_SPLITS:
        q = quotas[split]
        env_hashes_in_split = split_envs[split]

        # 1. Write environments/{split}.jsonl and tasks/{split}.jsonl
        env_rows: List[Dict[str, Any]] = []
        task_rows: List[Dict[str, Any]] = []
        split_tasks: List[RawTaskRecord] = []
        tasks_by_bin: Dict[str, List[RawTaskRecord]] = {"3-4": [], "5-6": [], "7+": []}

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
                global_max_target_len = max(global_max_target_len, rec.shortest_length)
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

        env_path = out_root / "environments" / f"{split}.jsonl"
        task_path = out_root / "tasks" / f"{split}.jsonl"
        _write_jsonl(env_path, env_rows)
        _write_jsonl(task_path, task_rows)
        written_files.extend([env_path, task_path])

        # 2. Generate samples
        gen_records = _sample_generate_tasks(
            split, env_hashes_in_split, tasks_by_env_hash, q.generate, base_seed
        )
        gen_samples: List[Dict[str, Any]] = []
        split_targets: List[Dict[str, Any]] = []

        for seq, rec in enumerate(gen_records, start=1):
            sid = f"p6v22_{split}_generate_{seq:05d}"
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
                    "reference_actions": list(rec.reference_actions),
                    "shortest_length": rec.shortest_length,
                    "gold_execution": None,
                    "target_text": " ".join(rec.reference_actions),
                    "target_builder_version": f"p6-v{CONTRACT_VERSION}",
                }
            )

        # 3. Pre-assign length bins for invalid slots (verify invalid + repair) if controlled (B3)
        total_invalid_slots = sum(q.verify_invalid_per_reason) + sum(q.repair_per_reason)
        invalid_bins: Optional[List[str]] = None
        if q.control_length_bins:
            bin_rng = random.Random(derive_seed(base_seed, "bin_assign", split))
            invalid_bins = _allocate_bins(total_invalid_slots, target_bin_ratios, bin_rng)

        # 4. Build verify & repair candidates via B1 deterministic slot table
        ver_samples: List[Dict[str, Any]] = []
        rep_samples: List[Dict[str, Any]] = []
        seen_verify_cids: Set[str] = set()
        seen_repair_cids: Set[str] = set()

        reject_counts: Dict[str, int] = {}
        edit_type_counts: Dict[str, int] = {}
        reason_counts_ver: Dict[str, int] = {r: 0 for r in VALID_REASONS}
        reason_counts_rep: Dict[str, int] = {r: 0 for r in VALID_REASONS}
        actual_invalid_bins: Dict[str, int] = {"3-4": 0, "5-6": 0, "7+": 0}
        shortfalls: List[Dict[str, Any]] = []
        proposals_total = 0

        # --- 4a. Verify valid (optimal + feasible_nonoptimal) ---
        valid_slot_defs: List[Tuple[str, int]] = [
            ("optimal", i) for i in range(q.verify_optimal)
        ] + [("feasible_nonoptimal", i) for i in range(q.verify_nonoptimal)]

        for slot_idx, (kind, local_idx) in enumerate(valid_slot_defs):
            slot_key = f"{split}:verify:{kind}:{local_idx}"
            slot_seed = derive_seed(base_seed, "slot_propose", slot_key)
            slot_rng = random.Random(slot_seed)
            accepted = False
            for _attempt in range(MAX_PROPOSALS_PER_SLOT):
                proposals_total += 1
                rec = split_tasks[slot_rng.randrange(len(split_tasks))]
                if kind == "optimal":
                    cand = list(rec.reference_actions)
                    valid_meta = {"method": "optimal_bfs", "anchor": None, "tokens": []}
                else:
                    rt = build_round_trip(rec.task, rec.reference_actions, slot_rng)
                    if rt is None:
                        reject_counts["round_trip_failed"] = reject_counts.get("round_trip_failed", 0) + 1
                        continue
                    cand, valid_meta = rt

                cid = compute_candidate_id(rec.task_hash, cand)
                if cid in seen_verify_cids:
                    reject_counts["duplicate_candidate"] = reject_counts.get("duplicate_candidate", 0) + 1
                    continue
                res = execute(rec.task, cand)
                if not res.valid:
                    reject_counts["valid_check_failed"] = reject_counts.get("valid_check_failed", 0) + 1
                    continue

                seen_verify_cids.add(cid)
                global_max_cand_len = max(global_max_cand_len, len(cand))
                sid = f"p6v22_{split}_verify_{len(ver_samples) + 1:05d}"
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
                        "reference_actions": list(rec.reference_actions),
                        "shortest_length": rec.shortest_length,
                        "gold_execution": res.to_dict(),
                        "target_text": format_verdict(True),
                        "target_builder_version": f"p6-v{CONTRACT_VERSION}",
                    }
                )
                valid_constructions.append(
                    {
                        "split": split,
                        "sample_id": sid,
                        "candidate_id": cid,
                        "method": valid_meta["method"],
                        "anchor": valid_meta["anchor"],
                        "tokens": valid_meta["tokens"],
                    }
                )
                accepted = True
                break
            if not accepted:
                shortfalls.append({"split": split, "task": "verify", "kind": kind, "slot": slot_idx})

        # --- 4b. Invalid slots: verify invalid followed by repair (B1 fixed order) ---
        invalid_slot_defs: List[Tuple[str, str, int]] = []
        for r_idx, reason in enumerate(VALID_REASONS):
            for j in range(q.verify_invalid_per_reason[r_idx]):
                invalid_slot_defs.append(("verify", reason, j))
        for r_idx, reason in enumerate(VALID_REASONS):
            for j in range(q.repair_per_reason[r_idx]):
                invalid_slot_defs.append(("repair", reason, j))

        cand_kind = "double_error" if q.is_double_error else "single_error"

        for inv_idx, (task_name, reason, j_in_group) in enumerate(invalid_slot_defs):
            target_bin = invalid_bins[inv_idx] if invalid_bins is not None else None
            pool = tasks_by_bin[target_bin] if target_bin is not None else split_tasks
            if not pool:
                shortfalls.append(
                    {"split": split, "task": task_name, "reason": reason, "bin": target_bin, "cause": "empty_bin_pool"}
                )
                continue

            slot_key = f"{split}:{task_name}:{reason}:{j_in_group}"
            slot_seed = derive_seed(base_seed, "slot_propose", slot_key)
            slot_rng = random.Random(slot_seed)
            seen_set = seen_verify_cids if task_name == "verify" else seen_repair_cids

            accepted = False
            for attempt in range(MAX_PROPOSALS_PER_SLOT):
                proposals_total += 1
                rec = pool[slot_rng.randrange(len(pool))]
                prop_seed = slot_seed ^ attempt
                if q.is_double_error:
                    ta, tb = get_double_edit_types(reason, j_in_group)
                    cand, res, ops, rej = propose_double_error(
                        rec.task,
                        rec.reference_actions,
                        requested_reason=reason,
                        edit_type_a=ta,
                        edit_type_b=tb,
                        rng=slot_rng,
                        proposal_seed=prop_seed,
                        edit_id_a=f"{slot_key}:a",
                        edit_id_b=f"{slot_key}:b",
                    )
                else:
                    et = get_single_edit_type(reason, j_in_group)
                    cand, res, ops, rej = propose_single_error(
                        rec.task,
                        rec.reference_actions,
                        requested_reason=reason,
                        requested_edit_type=et,
                        rng=slot_rng,
                        proposal_seed=prop_seed,
                        edit_id=f"{slot_key}:1",
                    )

                if rej is not None or cand is None or res is None or ops is None:
                    key = rej or "unknown_reject"
                    reject_counts[key] = reject_counts.get(key, 0) + 1
                    continue

                cid = compute_candidate_id(rec.task_hash, cand)
                if cid in seen_set:
                    reject_counts["duplicate_candidate"] = reject_counts.get("duplicate_candidate", 0) + 1
                    continue

                seen_set.add(cid)
                global_max_cand_len = max(global_max_cand_len, len(cand))
                actual_invalid_bins[length_bin(rec.shortest_length)] += 1

                base_route_id = compute_candidate_id(rec.task_hash, rec.reference_actions)
                for op in ops:
                    edit_type_counts[op.edit_type] = edit_type_counts.get(op.edit_type, 0) + 1
                    all_perturbations.append(op.to_perturbation_record(cid, base_route_id))

                if task_name == "verify":
                    sid = f"p6v22_{split}_verify_{len(ver_samples) + 1:05d}"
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
                            "reference_actions": list(rec.reference_actions),
                            "shortest_length": rec.shortest_length,
                            "gold_execution": res.to_dict(),
                            "target_text": format_verdict(False, step=res.step, reason=res.reason),
                            "target_builder_version": f"p6-v{CONTRACT_VERSION}",
                        }
                    )
                else:
                    sid = f"p6v22_{split}_repair_{len(rep_samples) + 1:05d}"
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
                            "reference_actions": list(rec.reference_actions),
                            "shortest_length": rec.shortest_length,
                            "gold_execution": res.to_dict(),
                            "target_text": " ".join(rec.reference_actions),
                            "target_builder_version": f"p6-v{CONTRACT_VERSION}",
                        }
                    )

                accepted = True
                break

            if not accepted:
                shortfalls.append(
                    {"split": split, "task": task_name, "reason": reason, "slot": j_in_group, "bin": target_bin}
                )

        # Write sample & private target JSONLs
        gen_path = out_root / "samples" / f"generate_{split}.jsonl"
        ver_path = out_root / "samples" / f"verify_{split}.jsonl"
        rep_path = out_root / "samples" / f"repair_{split}.jsonl"
        tgt_path = out_root / "private" / "targets" / f"{split}.jsonl"
        _write_jsonl(gen_path, gen_samples)
        _write_jsonl(ver_path, ver_samples)
        _write_jsonl(rep_path, rep_samples)
        _write_jsonl(tgt_path, split_targets)
        written_files.extend([gen_path, ver_path, rep_path, tgt_path])

        inv_total = sum(actual_invalid_bins.values())
        actual_bin_ratios = {
            b: (actual_invalid_bins[b] / inv_total if inv_total > 0 else 0.0)
            for b in ("3-4", "5-6", "7+")
        }
        bin_deviation_flag = False
        if q.control_length_bins:
            for b in ("3-4", "5-6", "7+"):
                if abs(actual_bin_ratios[b] - target_bin_ratios[b]) > BIN_DEVIATION_THRESHOLD:
                    bin_deviation_flag = True

        all_split_cids = seen_verify_cids | seen_repair_cids
        all_split_tasks = {
            r["task_hash"] for r in (gen_samples + ver_samples + rep_samples)
        }
        split_stats[split] = {
            "n_unique_env": len(env_hashes_in_split),
            "n_available_tasks": len(split_tasks),
            "n_task_records": {
                "generate": len(gen_samples),
                "verify": len(ver_samples),
                "repair": len(rep_samples),
                "total": len(gen_samples) + len(ver_samples) + len(rep_samples),
            },
            "n_unique_tasks_used": len(all_split_tasks),
            "n_unique_candidates": len(all_split_cids),
            "verify_repair_candidate_overlap": len(seen_verify_cids & seen_repair_cids),
            "verify_invalid_by_reason": reason_counts_ver,
            "repair_invalid_by_reason": reason_counts_rep,
            "edit_type_counts": edit_type_counts,
            "proposals_total": proposals_total,
            "reject_counts": reject_counts,
            "shortfalls": shortfalls,
            "invalid_length_bins": actual_invalid_bins,
            "invalid_length_bin_ratios": actual_bin_ratios,
            "bin_deviation_exceeds_10pp": bin_deviation_flag,
        }

    # Write perturbations.jsonl & private/valid_construction.jsonl
    pert_path = out_root / "perturbations.jsonl"
    valid_const_path = out_root / "private" / "valid_construction.jsonl"
    _write_jsonl(pert_path, all_perturbations)
    _write_jsonl(valid_const_path, valid_constructions)
    written_files.extend([pert_path, valid_const_path])

    # Pairwise split env_hash overlap audit
    pairwise_overlap: Dict[str, int] = {}
    for i, s1 in enumerate(VALID_SPLITS):
        for s2 in VALID_SPLITS[i + 1 :]:
            pairwise_overlap[f"{s1}__{s2}"] = len(
                set(split_envs[s1]).intersection(split_envs[s2])
            )

    file_hashes = {
        str(p.relative_to(out_root)): file_sha256(p)
        for p in sorted(written_files)
    }

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "track": track,
        "dataset_version": dataset_version,
        "base_seed": base_seed,
        "seed_purposes": purposes_used,
        "candidate_max_overhead": MAX_CANDIDATE_OVERHEAD,
        "max_candidate_length": global_max_cand_len,
        "max_target_length": global_max_target_len,
        "target_length_bin_ratios": target_bin_ratios,
        "forbidden_env_hash_count": len(forbidden_env_hashes),
        "forbidden_env_overlap_count": 0,
        "pairwise_split_env_overlap": pairwise_overlap,
        "splits": split_stats,
        "upstream_metadata": dict(upstream_metadata) if upstream_metadata else None,
        "file_sha256": file_hashes,
    }

    manifest_path = out_root / "data_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return manifest


def audit_dataset(
    output_dir: Path | str,
    *,
    forbidden_env_hashes: AbstractSet[str] = frozenset(),
) -> Dict[str, Any]:
    """Independently re-read and audit every contract invariant of a built dataset."""
    root = Path(output_dir)
    manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf-8"))

    # 1. File SHA-256 verification
    for rel_path, expected_sha in manifest["file_sha256"].items():
        actual = file_sha256(root / rel_path)
        if actual != expected_sha:
            raise ContractError(f"SHA-256 mismatch for {rel_path}: {actual} != {expected_sha}")

    # 2. Environment isolation & hash recomputation
    envs_by_split: Dict[str, Set[str]] = {}
    env_lookup: Dict[str, Dict[str, Any]] = {}
    task_lookup: Dict[str, TaskView] = {}

    for split in VALID_SPLITS:
        envs_by_split[split] = set()
        for erow in _read_jsonl(root / "environments" / f"{split}.jsonl"):
            recomputed = compute_env_hash(erow["height"], erow["width"], erow["cells"])
            if recomputed != erow["env_hash"]:
                raise ContractError(f"Corrupted env_hash in {split}: {erow['env_hash']}")
            if recomputed in forbidden_env_hashes:
                raise ContractError(f"Forbidden env_hash leaked into {split}: {recomputed}")
            envs_by_split[split].add(recomputed)
            env_lookup[recomputed] = erow

        for trow in _read_jsonl(root / "tasks" / f"{split}.jsonl"):
            if trow["env_hash"] not in envs_by_split[split]:
                raise ContractError(f"Task {trow['task_id']} references env outside {split}")
            recomputed_th = compute_task_hash(trow["env_hash"], trow["start"], trow["goal"])
            if recomputed_th != trow["task_hash"]:
                raise ContractError(f"Corrupted task_hash: {trow['task_hash']}")
            erow = env_lookup[trow["env_hash"]]
            task_lookup[trow["task_hash"]] = TaskView.from_raw(
                erow["height"], erow["width"], erow["cells"], trow["start"], trow["goal"]
            )

    for i, s1 in enumerate(VALID_SPLITS):
        for s2 in VALID_SPLITS[i + 1 :]:
            inter = envs_by_split[s1] & envs_by_split[s2]
            if inter:
                raise ContractError(f"Env leakage between {s1} and {s2}: {len(inter)} overlaps")

    # 3. Load perturbations indexed by (candidate_id, base_route_id)
    pert_by_cid: Dict[str, List[EditOp]] = {}
    for prow in _read_jsonl(root / "perturbations.jsonl"):
        op = EditOp(
            edit_id=prow["edit_id"],
            edit_type=prow["edit_type"],
            anchor_original=prow["anchor_original"],
            old_tokens=tuple(prow["old_tokens"]),
            new_tokens=tuple(prow["new_tokens"]),
            removed_suffix=tuple(prow["removed_suffix"]),
            proposal_seed=prow["proposal_seed"],
            edit_order=prow["edit_order"],
            requested_reason=prow["requested_reason"],
            solo_execution=prow["solo_execution"],
        )
        pert_by_cid.setdefault(prow["candidate_id"], []).append(op)

    # 4. Verify samples, BFS optimality, execution truth, and perturbation replay
    total_checked = 0
    for split in VALID_SPLITS:
        targets_by_id = {
            t["sample_id"]: t
            for t in _read_jsonl(root / "private" / "targets" / f"{split}.jsonl")
        }
        for task_name in ("generate", "verify", "repair"):
            seen_cids: Set[str] = set()
            for srow in _read_jsonl(root / "samples" / f"{task_name}_{split}.jsonl"):
                total_checked += 1
                sid = srow["sample_id"]
                if sid not in targets_by_id:
                    raise ContractError(f"Missing target for {sid}")
                tgt = targets_by_id[sid]
                tv = task_lookup[srow["task_hash"]]
                bfs_ref = shortest_path(tv)
                if bfs_ref is None or bfs_ref != tgt["reference_actions"] or len(bfs_ref) != tgt["shortest_length"]:
                    raise ContractError(f"BFS mismatch for {sid}")

                if task_name == "generate":
                    if (
                        srow["candidate_id"] is not None
                        or srow["candidate_actions"] is not None
                        or srow["candidate_kind"] is not None
                        or tgt["gold_execution"] is not None
                    ):
                        raise ContractError(f"Generate sample {sid} must have null candidate/gold_execution")
                    continue

                cid = srow["candidate_id"]
                cand = srow["candidate_actions"]
                if cid in seen_cids:
                    raise ContractError(f"Duplicate candidate_id {cid} in {task_name}_{split}")
                seen_cids.add(cid)
                if compute_candidate_id(srow["task_hash"], cand) != cid:
                    raise ContractError(f"candidate_id hash mismatch for {sid}")

                res = execute(tv, cand)
                if res.to_dict() != tgt["gold_execution"]:
                    raise ContractError(f"gold_execution mismatch for {sid}")
                if task_name == "repair" and res.valid:
                    raise ContractError(f"Repair sample {sid} must be invalid")

                kind = srow["candidate_kind"]
                if kind in ("single_error", "double_error"):
                    ops = pert_by_cid.get(cid, [])
                    expected_n = 1 if kind == "single_error" else 2
                    # Note: if same cid appeared in both verify and repair, pert rows repeat per write;
                    # deduplicate by edit_id to check distinct edits on this candidate.
                    uniq_ops = list({op.edit_id: op for op in ops}.values())
                    # Each occurrence has expected_n edits; verify first group by edit_id prefix
                    if len(uniq_ops) % expected_n != 0 or len(uniq_ops) == 0:
                        raise ContractError(f"Expected {expected_n} edits for {sid}, found {len(uniq_ops)}")
                    # Group by slot prefix (everything before final ':')
                    groups: Dict[str, List[EditOp]] = {}
                    for op in uniq_ops:
                        prefix = op.edit_id.rsplit(":", 1)[0]
                        groups.setdefault(prefix, []).append(op)
                    for g_ops in groups.values():
                        if len(g_ops) != expected_n:
                            raise ContractError(f"Edit group size mismatch for {sid}")
                        verify_perturbation_replay(tv, bfs_ref, cand, g_ops)

    return {
        "audit_passed": True,
        "total_samples_audited": total_checked,
        "splits_audited": list(VALID_SPLITS),
        "dataset_version": manifest["dataset_version"],
    }
