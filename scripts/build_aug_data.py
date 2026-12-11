#!/usr/bin/env python3
"""Build physically isolated Step-3 data profiles (`standard_2k`, `aug_noswap_2k`, `aug_swap_2k`,
`aug_noswap_4k`, `aug_swap_4k`) strictly over the frozen standard 637 train / 557 train_sub envs.

Guarantees:
- NEVER touches `dev`, `test_id`, `test_ood`, or sealed `test_dense` (reads ONLY `train` & `train_sub`
  from `artifacts/data/standard/`).
- Preserves exact standard `env_member_digests` for both `train` (637) and `train_sub` (557).
- `aug_noswap_*` vs `aug_swap_*` share the EXACT same randomized-shortest-path mother pool,
  identical `generate`, identical `repair` (strictly original 4 single-edit types, NEVER swap),
  identical `verify` valid positives (matching standard 618/615 `train_sub` & 700/700 `train` ratio),
  and identical `verify` `out_of_bounds` / `illegal_action` / `goal_not_reached` negatives —
  differing ONLY by equal-count replacement of `verify` collision negatives with length-and-turn-matched
  adjacent-swap collision negatives!
- Verifies EVERY new swap collision negative via Layer-2 real upstream `executor-point-sg.py` SHA-256 + AST parity.
- Writes cross-profile content-fingerprint deduplicated budget audit (`per_arm` / `paired` / `project_wide`).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from p6_core import (
    ContractError,
    CostLedger,
    CostRecord,
    DatasetError,
    MAX_CANDIDATE_OVERHEAD,
    SCHEMA_VERSION,
    TaskView,
    VALID_REASONS,
    VALID_TASKS,
    assert_safe_output_path,
    build_round_trip,
    check_parity_batch,
    classify_rf_stratum,
    compute_candidate_id,
    compute_cross_profile_budget_audit,
    derive_seed,
    execute,
    file_sha256,
    format_verdict,
    get_single_edit_type,
    load_split_bundle,
    min_turn_shortest_path,
    propose_single_error,
    random_shortest_path,
    read_jsonl,
    sha256_canon,
    shortest_path,
    write_jsonl,
)


def _turn_positions(actions: Sequence[str]) -> List[int]:
    """1-based step indices where the route changes direction (`actions[i-1] != actions[i]`)."""
    return [i + 1 for i in range(len(actions) - 1) if actions[i] != actions[i + 1]]


def _length_turn_signature(actions: Sequence[str]) -> Tuple[int, int, int]:
    """Coarse (length, n_turns_capped_4, first_turn_step_capped_4) bucket for matching positives & swap negatives."""
    tps = _turn_positions(actions)
    first_t = min(4, tps[0]) if tps else 0
    return (len(actions), min(4, len(tps)), first_t)


def _all_adjacent_swap_collisions(
    task: TaskView, ref_actions: Sequence[str]
) -> List[Tuple[List[str], Any, Dict[str, Any]]]:
    """Enumerate all displacement-preserving adjacent swaps on `ref_actions` that hit an obstacle."""
    out: List[Tuple[List[str], Any, Dict[str, Any]]] = []
    L = len(ref_actions)
    for i in range(L - 1):
        if ref_actions[i] == ref_actions[i + 1]:
            continue
        cand = list(ref_actions)
        cand[i], cand[i + 1] = cand[i + 1], cand[i]
        res = execute(task, cand)
        if not res.valid and res.reason == "collision":
            meta = {
                "method": "adjacent_swap",
                "anchor_1based": i + 1,
                "swapped": [ref_actions[i], ref_actions[i + 1]],
                "collision_step": res.step,
                "turn_positions": _turn_positions(cand),
            }
            out.append((cand, res, meta))
    return out


def _write_profile_dir(
    *,
    out_dir: Path,
    profile_name: str,
    std_root: Path,
    train_env_rows: Sequence[Mapping[str, Any]],
    train_task_rows: Sequence[Mapping[str, Any]],
    train_sub_env_set: Set[str],
    gen_samples: Sequence[Mapping[str, Any]],
    ver_samples: Sequence[Mapping[str, Any]],
    rep_samples: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    perts_train: Sequence[Mapping[str, Any]],
    swap_meta_records: Sequence[Mapping[str, Any]],
    extra_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    out_root = assert_safe_output_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    def _slice_split(split_name: str, allowed_envs: Set[str]) -> Dict[str, Any]:
        erows = [{**e, "split": split_name} for e in train_env_rows if e["env_hash"] in allowed_envs]
        trows = [{**t, "split": split_name} for t in train_task_rows if t["env_hash"] in allowed_envs]
        g_s = [{**r, "split": split_name} for r in gen_samples if r["env_hash"] in allowed_envs]
        v_s = [{**r, "split": split_name} for r in ver_samples if r["env_hash"] in allowed_envs]
        r_s = [{**r, "split": split_name} for r in rep_samples if r["env_hash"] in allowed_envs]
        sids = [r["sample_id"] for r in g_s + v_s + r_s]
        tgts = [dict(targets_by_id[sid]) for sid in sids]
        cids = {r["candidate_id"] for r in v_s + r_s if "candidate_id" in r}
        perts = [dict(p) for p in perts_train if p["candidate_id"] in cids]

        for p, rows in (
            (out_root / "environments" / f"{split_name}.jsonl", erows),
            (out_root / "tasks" / f"{split_name}.jsonl", trows),
            (out_root / "samples" / f"generate_{split_name}.jsonl", g_s),
            (out_root / "samples" / f"verify_{split_name}.jsonl", v_s),
            (out_root / "samples" / f"repair_{split_name}.jsonl", r_s),
            (out_root / "private" / "targets" / f"{split_name}.jsonl", tgts),
            (out_root / "perturbations" / f"{split_name}.jsonl", perts),
        ):
            write_jsonl(p, rows)
            written.append(p)

        return {
            "n_unique_env": len(allowed_envs),
            "n_available_tasks": len(trows),
            "n_task_records": {
                "generate": len(g_s),
                "verify": len(v_s),
                "repair": len(r_s),
                "total": len(g_s) + len(v_s) + len(r_s),
            },
        }

    all_train_envs = {e["env_hash"] for e in train_env_rows}
    stats_train = _slice_split("train", all_train_envs)
    stats_sub = _slice_split("train_sub", train_sub_env_set)

    if swap_meta_records:
        sp_meta_p = out_root / "swap_collision_audit.jsonl"
        write_jsonl(sp_meta_p, swap_meta_records)
        written.append(sp_meta_p)

    file_hashes = {str(p.relative_to(out_root)): file_sha256(p) for p in sorted(written)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": f"{profile_name}-6x6-seed405106",
        "profile_name": profile_name,
        "source_standard_dir": str(std_root),
        "source_standard_manifest_sha256": file_sha256(std_root / "data_manifest.json"),
        "env_member_digests": {
            "train": sha256_canon(sorted(all_train_envs)),
            "train_sub": sha256_canon(sorted(train_sub_env_set)),
        },
        "splits": {"train": stats_train, "train_sub": stats_sub},
        "extra_meta": dict(extra_meta),
        "file_sha256": file_hashes,
    }
    (out_root / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def _stratified_half_subset(
    *,
    gen_samples: Sequence[Mapping[str, Any]],
    ver_samples: Sequence[Mapping[str, Any]],
    rep_samples: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    train_sub_envs: Set[str],
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically take exact 50% stratified subset (600 G / 700 V / 700 R = 2,000 total)
    preserving both train_sub vs non-train_sub ratio AND per-reason / valid-kind balance."""
    rng = random.Random(seed)

    def _take_half_grouped(
        rows: Sequence[Mapping[str, Any]], key_fn: Any, target_n: int
    ) -> List[Dict[str, Any]]:
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(key_fn(r), []).append(dict(r))
        chosen: List[Dict[str, Any]] = []
        remainders: List[Tuple[float, Any, List[Dict[str, Any]]]] = []
        for k in sorted(groups.keys(), key=str):
            g = sorted(groups[k], key=lambda x: x["sample_id"])
            rng.shuffle(g)
            exact = len(g) * (target_n / max(len(rows), 1))
            take = int(exact)
            chosen.extend(g[:take])
            remainders.append((exact - take, k, g[take:]))
        remainders.sort(key=lambda x: (-x[0], str(x[1])))
        for _, _, rest in remainders:
            if len(chosen) >= target_n:
                break
            if rest:
                chosen.append(rest[0])
        # Fill any final residual deterministically if needed
        if len(chosen) < target_n:
            chosen_ids = {r["sample_id"] for r in chosen}
            leftover = [dict(r) for r in rows if r["sample_id"] not in chosen_ids]
            rng.shuffle(leftover)
            chosen.extend(leftover[: target_n - len(chosen)])
        assert len(chosen) == target_n, f"Expected {target_n}, got {len(chosen)}"
        return sorted(chosen, key=lambda x: x["sample_id"])

    g_2k = _take_half_grouped(gen_samples, lambda r: (r["env_hash"] in train_sub_envs), 600)
    v_2k = _take_half_grouped(
        ver_samples,
        lambda r: (
            r["env_hash"] in train_sub_envs,
            r["candidate_kind"],
            targets_by_id[r["sample_id"]]["gold_execution"].get("reason"),
        ),
        700,
    )
    r_2k = _take_half_grouped(
        rep_samples,
        lambda r: (
            r["env_hash"] in train_sub_envs,
            targets_by_id[r["sample_id"]]["gold_execution"].get("reason"),
        ),
        700,
    )
    return g_2k, v_2k, r_2k


def _build_aug_4k_pair(
    *,
    std_root: Path,
    base_seed: int,
    executor_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Construct `aug_noswap_4k` and `aug_swap_4k` sharing the EXACT same randomized-shortest-path
    mother pool, identical G/R/V-valid/V-other-invalid, differing ONLY on `verify` collision negatives."""
    # Stages: (1) Generate RF 40/40/20 -> (2) Verify valid & non-collision -> (3) Repair -> (4) divergence: swap replaces only Verify collision slots -> (5) log match_tier.
    b_tr = load_split_bundle(std_root, "train", allowed_splits={"train", "train_sub"}, include_private_targets=True)
    b_sub = load_split_bundle(std_root, "train_sub", allowed_splits={"train", "train_sub"}, include_private_targets=True)
    assert b_tr.targets_by_id is not None and b_sub.targets_by_id is not None

    train_sub_envs = set(b_sub.envs_by_hash.keys())
    other_train_envs = set(b_tr.envs_by_hash.keys()) - train_sub_envs
    assert len(train_sub_envs) == 557 and len(other_train_envs) == 80

    # Target exact train_sub vs non-train_sub partition counts matching standard (618/615 in train_sub!)
    std_sub_g = len(b_sub.samples_by_task["generate"])  # 1048
    std_sub_v_opt = sum(1 for r in b_sub.samples_by_task["verify"] if r["candidate_kind"] == "optimal")
    std_sub_v_non = sum(1 for r in b_sub.samples_by_task["verify"] if r["candidate_kind"] == "feasible_nonoptimal")
    std_sub_v_inv = Counter(
        b_sub.targets_by_id[r["sample_id"]]["gold_execution"]["reason"]
        for r in b_sub.samples_by_task["verify"]
        if not b_sub.targets_by_id[r["sample_id"]]["gold_execution"]["valid"]
    )
    std_sub_r_inv = Counter(
        b_sub.targets_by_id[r["sample_id"]]["gold_execution"]["reason"]
        for r in b_sub.samples_by_task["repair"]
    )

    # Index unique tasks by (is_train_sub, rf_stratum)
    tasks_by_zone: Dict[bool, List[Tuple[str, str, TaskView, int, str]]] = {True: [], False: []}
    tasks_by_zone_rf: Dict[Tuple[bool, str], List[Tuple[str, str, TaskView, int, str]]] = {}
    env_by_task_hash: Dict[str, str] = {}
    for row in read_jsonl(std_root / "tasks" / "train.jsonl"):
        env_by_task_hash[row["task_hash"]] = row["env_hash"]

    for th in sorted(b_tr.tasks_by_hash.keys()):
        tv = b_tr.tasks_by_hash[th]
        eh = env_by_task_hash[th]
        sp = shortest_path(tv)
        assert sp is not None
        rf = classify_rf_stratum(tv)
        in_sub = eh in train_sub_envs
        item = (eh, th, tv, len(sp), rf)
        tasks_by_zone[in_sub].append(item)
        tasks_by_zone_rf.setdefault((in_sub, rf), []).append(item)

    # ------------------------------------------------------------------
    # 1. Generate (1,200 total: exact std_sub_g in train_sub + complement in other_train_envs)
    #    RF-fail-enriched (40% rf_valid / 40% rf_fail_reorder / 20% rf_fail_detour) + randomized shortest paths!
    # ------------------------------------------------------------------
    gen_samples: List[Dict[str, Any]] = []
    targets_noswap: Dict[str, Dict[str, Any]] = {}
    rng_g = random.Random(derive_seed(base_seed, "aug4k", "generate"))
    gen_seq = 0

    for in_sub, total_g in ((True, std_sub_g), (False, 1200 - std_sub_g)):
        n_reord = round(total_g * 0.40)
        n_det = round(total_g * 0.20)
        n_rfv = total_g - n_reord - n_det
        chosen_zone: List[Tuple[str, str, TaskView, int, str]] = []
        for rf_key, k in (("rf_valid", n_rfv), ("rf_fail_reorder", n_reord), ("rf_fail_detour", n_det)):
            pool = list(tasks_by_zone_rf[(in_sub, rf_key)])
            rng_g.shuffle(pool)
            # Round-robin across unique envs first for maximum environment diversity
            by_env: Dict[str, List[Tuple[str, str, TaskView, int, str]]] = {}
            for item in pool:
                by_env.setdefault(item[0], []).append(item)
            e_order = sorted(by_env.keys())
            rng_g.shuffle(e_order)
            picked: List[Tuple[str, str, TaskView, int, str]] = []
            idx_e = {eh: 0 for eh in e_order}
            while len(picked) < k:
                progressed = False
                for eh in e_order:
                    if len(picked) >= k:
                        break
                    pos = idx_e[eh]
                    if pos < len(by_env[eh]):
                        picked.append(by_env[eh][pos])
                        idx_e[eh] = pos + 1
                        progressed = True
                if not progressed:
                    break
            assert len(picked) == k, f"Shortfall for G ({in_sub}, {rf_key}): {len(picked)} < {k}"
            chosen_zone.extend(picked)

        rng_g.shuffle(chosen_zone)
        for eh, th, tv, slen, _rf in chosen_zone:
            gen_seq += 1
            sid = f"p6_aug4k_train_generate_{gen_seq:05d}"
            ref = random_shortest_path(tv, rng_g)
            assert ref is not None and len(ref) == slen and execute(tv, ref).valid
            gen_samples.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_version": "aug4k-6x6-seed405106",
                    "sample_id": sid,
                    "split": "train",
                    "task": "generate",
                    "env_hash": eh,
                    "task_hash": th,
                    "candidate_id": None,
                    "candidate_actions": None,
                    "candidate_kind": None,
                }
            )
            targets_noswap[sid] = {
                "sample_id": sid,
                "reference_actions": ref,
                "shortest_length": slen,
                "gold_execution": execute(tv, ref).to_dict(),
                "target_text": " ".join(ref),
            }

    # ------------------------------------------------------------------
    # 2. Verify valid positives (700 total: exact std_sub_v_opt/non in train_sub) using random_shortest_path
    # ------------------------------------------------------------------
    ver_samples_noswap: List[Dict[str, Any]] = []
    seen_ver_cids: Set[str] = set()
    rng_v = random.Random(derive_seed(base_seed, "aug4k", "verify_valid"))
    ver_seq = 0
    pos_opt_signatures: Counter[Tuple[int, int, int]] = Counter()
    pos_opt_lengths: Counter[int] = Counter()
    pos_opt_turn_steps: Counter[int] = Counter()

    for in_sub, n_opt, n_non in (
        (True, std_sub_v_opt, std_sub_v_non),
        (False, 350 - std_sub_v_opt, 350 - std_sub_v_non),
    ):
        pool = tasks_by_zone[in_sub]
        for kind, count in (("optimal", n_opt), ("feasible_nonoptimal", n_non)):
            for slot in range(count):
                accepted = False
                for _ in range(500):
                    eh, th, tv, slen, _rf = pool[rng_v.randrange(len(pool))]
                    base_ref = random_shortest_path(tv, rng_v)
                    assert base_ref is not None
                    if kind == "optimal":
                        cand = base_ref
                    else:
                        rt = build_round_trip(tv, base_ref, rng_v)
                        if rt is None:
                            continue
                        cand, _ = rt
                    cid = compute_candidate_id(th, cand)
                    if cid in seen_ver_cids:
                        continue
                    res = execute(tv, cand)
                    if not res.valid:
                        continue
                    seen_ver_cids.add(cid)
                    ver_seq += 1
                    sid = f"p6_aug4k_train_verify_{ver_seq:05d}"
                    ver_samples_noswap.append(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "dataset_version": "aug4k-6x6-seed405106",
                            "sample_id": sid,
                            "split": "train",
                            "task": "verify",
                            "env_hash": eh,
                            "task_hash": th,
                            "candidate_id": cid,
                            "candidate_actions": cand,
                            "candidate_kind": kind,
                        }
                    )
                    targets_noswap[sid] = {
                        "sample_id": sid,
                        "reference_actions": base_ref,
                        "shortest_length": slen,
                        "gold_execution": res.to_dict(),
                        "target_text": format_verdict(True),
                    }
                    if kind == "optimal" and in_sub:
                        pos_opt_signatures[_length_turn_signature(cand)] += 1
                        pos_opt_lengths[len(cand)] += 1
                        for tp in _turn_positions(cand):
                            pos_opt_turn_steps[tp] += 1
                    accepted = True
                    break
                if not accepted:
                    raise DatasetError(f"Shortfall building aug4k verify valid ({in_sub}, {kind}, slot={slot})")

    # ------------------------------------------------------------------
    # 3. Verify invalid negatives (700 total: 175 per reason) & Repair (1,400 total: 350 per reason)
    #    ALL built with randomized shortest paths + original 4 single-edit types (NEVER swap in repair!)
    # ------------------------------------------------------------------
    rep_samples: List[Dict[str, Any]] = []
    seen_rep_cids: Set[str] = set()
    perts_noswap: List[Dict[str, Any]] = []
    rep_seq = 0
    ver_coll_indices_by_zone: Dict[bool, List[int]] = {True: [], False: []}

    for task_name, quota_by_zone in (
        (
            "verify",
            (
                (True, {r: std_sub_v_inv[r] for r in VALID_REASONS}),
                (False, {r: 175 - std_sub_v_inv[r] for r in VALID_REASONS}),
            ),
        ),
        (
            "repair",
            (
                (True, {r: std_sub_r_inv[r] for r in VALID_REASONS}),
                (False, {r: 350 - std_sub_r_inv[r] for r in VALID_REASONS}),
            ),
        ),
    ):
        for in_sub, reason_counts in quota_by_zone:
            pool = tasks_by_zone[in_sub]
            seen_set = seen_ver_cids if task_name == "verify" else seen_rep_cids
            for reason in VALID_REASONS:
                for j in range(reason_counts[reason]):
                    slot_key = f"aug4k:{task_name}:{in_sub}:{reason}:{j}"
                    slot_seed = derive_seed(base_seed, "aug4k_slot", slot_key)
                    slot_rng = random.Random(slot_seed)
                    et = get_single_edit_type(reason, j)
                    accepted = False
                    for attempt in range(500):
                        eh, th, tv, slen, _rf = pool[slot_rng.randrange(len(pool))]
                        base_ref = random_shortest_path(tv, slot_rng)
                        assert base_ref is not None
                        cand, res, ops, rej = propose_single_error(
                            tv,
                            base_ref,
                            requested_reason=reason,
                            requested_edit_type=et,
                            rng=slot_rng,
                            proposal_seed=slot_seed ^ attempt,
                            edit_id=f"{slot_key}:1",
                        )
                        if rej is not None or cand is None or res is None or ops is None:
                            continue
                        cid = compute_candidate_id(th, cand)
                        if cid in seen_set:
                            continue
                        seen_set.add(cid)
                        for op in ops:
                            perts_noswap.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "dataset_version": "aug4k-6x6-seed405106",
                                    "split": "train",
                                    "candidate_id": cid,
                                    "task_hash": th,
                                    "edit_id": op.edit_id,
                                    "edit_type": op.edit_type,
                                    "anchor_original": op.anchor_original,
                                    "old_tokens": list(op.old_tokens),
                                    "new_tokens": list(op.new_tokens),
                                    "removed_suffix": list(op.removed_suffix),
                                    "proposal_seed": op.proposal_seed,
                                    "edit_order": op.edit_order,
                                    "requested_reason": op.requested_reason,
                                    "solo_execution": op.solo_execution,
                                }
                            )
                        if task_name == "verify":
                            ver_seq += 1
                            sid = f"p6_aug4k_train_verify_{ver_seq:05d}"
                            if reason == "collision":
                                ver_coll_indices_by_zone[in_sub].append(len(ver_samples_noswap))
                            ver_samples_noswap.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "dataset_version": "aug4k-6x6-seed405106",
                                    "sample_id": sid,
                                    "split": "train",
                                    "task": "verify",
                                    "env_hash": eh,
                                    "task_hash": th,
                                    "candidate_id": cid,
                                    "candidate_actions": cand,
                                    "candidate_kind": "single_error",
                                }
                            )
                            targets_noswap[sid] = {
                                "sample_id": sid,
                                "reference_actions": base_ref,
                                "shortest_length": slen,
                                "gold_execution": res.to_dict(),
                                "target_text": format_verdict(False, step=res.step, reason=res.reason),
                            }
                        else:
                            rep_seq += 1
                            sid = f"p6_aug4k_train_repair_{rep_seq:05d}"
                            rep_samples.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "dataset_version": "aug4k-6x6-seed405106",
                                    "sample_id": sid,
                                    "split": "train",
                                    "task": "repair",
                                    "env_hash": eh,
                                    "task_hash": th,
                                    "candidate_id": cid,
                                    "candidate_actions": cand,
                                    "candidate_kind": "single_error",
                                }
                            )
                            targets_noswap[sid] = {
                                "sample_id": sid,
                                "reference_actions": base_ref,
                                "shortest_length": slen,
                                "gold_execution": res.to_dict(),
                                "target_text": " ".join(base_ref),
                            }
                        accepted = True
                        break
                    if not accepted:
                        raise DatasetError(f"Shortfall building aug4k {slot_key}")

    # ------------------------------------------------------------------
    # 4. Build `aug_swap_4k` by cloning `aug_noswap_4k` 100% identically and ONLY
    #    replacing the 175 `verify` collision slots with length-and-turn-matched
    #    adjacent-swap collision negatives!
    # ------------------------------------------------------------------
    ver_samples_swap = [dict(r) for r in ver_samples_noswap]
    targets_swap = {k: dict(v) for k, v in targets_noswap.items()}
    replaced_cids = {
        ver_samples_noswap[idx]["candidate_id"]
        for idxs in ver_coll_indices_by_zone.values()
        for idx in idxs
    }
    # Keep all non-replaced verify perturbations + ALL repair perturbations untouched!
    perts_swap = [dict(p) for p in perts_noswap if p["candidate_id"] not in replaced_cids]
    used_swap_cids: Set[str] = {
        r["candidate_id"]
        for i, r in enumerate(ver_samples_noswap)
        if r["candidate_id"] not in replaced_cids
    }

    # Pre-collect rich candidate pool of adjacent-swap collisions per zone, bucketed by (len, n_turns, first_turn)
    rng_sw = random.Random(derive_seed(base_seed, "aug4k", "swap_collision"))
    swap_pool_by_zone_sig: Dict[Tuple[bool, Tuple[int, int, int]], List[Tuple[str, str, TaskView, int, List[str], List[str], Any, Dict[str, Any]]]] = {}
    swap_pool_by_zone_len: Dict[Tuple[bool, int], List[Tuple[str, str, TaskView, int, List[str], List[str], Any, Dict[str, Any]]]] = {}
    swap_pool_by_zone_all: Dict[bool, List[Tuple[str, str, TaskView, int, List[str], List[str], Any, Dict[str, Any]]]] = {True: [], False: []}

    for in_sub in (True, False):
        pool = list(tasks_by_zone[in_sub])
        rng_sw.shuffle(pool)
        for eh, th, tv, slen, _rf in pool:
            ref = random_shortest_path(tv, rng_sw)
            assert ref is not None
            sws = _all_adjacent_swap_collisions(tv, ref)
            if not sws:
                continue
            rng_sw.shuffle(sws)
            for cand, res, meta in sws[:2]:
                sig = _length_turn_signature(cand)
                rec_sw = (eh, th, tv, slen, ref, cand, res, meta)
                swap_pool_by_zone_sig.setdefault((in_sub, sig), []).append(rec_sw)
                swap_pool_by_zone_len.setdefault((in_sub, len(cand)), []).append(rec_sw)
                swap_pool_by_zone_all[in_sub].append(rec_sw)

    # Target (len, n_turns, first_turn) distribution from valid optimal positives with n_turns >= 1
    non_straight_sigs = {sig: cnt for sig, cnt in pos_opt_signatures.items() if sig[1] >= 1}
    sig_keys = sorted(non_straight_sigs.keys())
    sig_weights = [non_straight_sigs[k] for k in sig_keys]

    swap_audit_records: List[Dict[str, Any]] = []
    swap_parity_cases: List[Tuple[TaskView, List[str]]] = []
    swap_lengths: Counter[int] = Counter()
    swap_turn_steps: Counter[int] = Counter()
    exact_sig_matches = 0
    len_matches = 0

    for in_sub in (True, False):
        slot_indices = ver_coll_indices_by_zone[in_sub]
        for slot_i, ver_idx in enumerate(slot_indices):
            orig_row = ver_samples_noswap[ver_idx]
            sid = orig_row["sample_id"]
            # Sample target (length, n_turns, first_turn) from valid optimal positive distribution
            target_sig = rng_sw.choices(sig_keys, weights=sig_weights, k=1)[0]
            chosen_item = None
            match_tier = "fallback"

            # Tier 1: exact (length, n_turns, first_turn) signature match
            for item in swap_pool_by_zone_sig.get((in_sub, target_sig), ()):
                cid = compute_candidate_id(item[1], item[5])
                if cid not in used_swap_cids:
                    chosen_item = item
                    match_tier = "exact_len_turn_sig"
                    exact_sig_matches += 1
                    break
            # Tier 2: exact length match
            if chosen_item is None:
                for item in swap_pool_by_zone_len.get((in_sub, target_sig[0]), ()):
                    cid = compute_candidate_id(item[1], item[5])
                    if cid not in used_swap_cids:
                        chosen_item = item
                        match_tier = "exact_len"
                        len_matches += 1
                        break
            # Tier 3: any unused swap collision in same zone
            if chosen_item is None:
                for item in swap_pool_by_zone_all[in_sub]:
                    cid = compute_candidate_id(item[1], item[5])
                    if cid not in used_swap_cids:
                        chosen_item = item
                        break
            if chosen_item is None:
                raise DatasetError(f"Could not find unused swap collision for zone={in_sub}, slot={slot_i}")

            eh, th, tv, slen, ref, cand, res, meta = chosen_item
            cid = compute_candidate_id(th, cand)
            used_swap_cids.add(cid)
            assert Counter(cand) == Counter(ref), "Adjacent swap must preserve exact action multiset!"
            assert not res.valid and res.reason == "collision"

            ver_samples_swap[ver_idx] = {
                "schema_version": SCHEMA_VERSION,
                "dataset_version": "aug4k-6x6-seed405106",
                "sample_id": sid,
                "split": "train",
                "task": "verify",
                "env_hash": eh,
                "task_hash": th,
                "candidate_id": cid,
                "candidate_actions": cand,
                "candidate_kind": "swap_collision",
            }
            targets_swap[sid] = {
                "sample_id": sid,
                "reference_actions": ref,
                "shortest_length": slen,
                "gold_execution": res.to_dict(),
                "target_text": format_verdict(False, step=res.step, reason=res.reason),
            }
            swap_audit_records.append(
                {
                    "sample_id": sid,
                    "env_hash": eh,
                    "task_hash": th,
                    "candidate_id": cid,
                    "in_train_sub": in_sub,
                    "match_tier": match_tier,
                    "target_sig": list(target_sig),
                    "actual_sig": list(_length_turn_signature(cand)),
                    "reference_actions": ref,
                    "candidate_actions": cand,
                    **meta,
                }
            )
            swap_parity_cases.append((tv, cand))
            if in_sub:
                swap_lengths[len(cand)] += 1
                for tp in _turn_positions(cand):
                    swap_turn_steps[tp] += 1

    # Layer-2 real upstream executor-point-sg.py SHA-256 + AST parity on ALL 175 new swap collisions!
    swap_parity = check_parity_batch(swap_parity_cases, executor_path=executor_path, require_real_file=True)
    assert swap_parity["canonical_checked"] == len(swap_parity_cases)
    assert swap_parity["canonical_mismatches"] == 0

    meta_common = {
        "rf_g_distribution_train": dict(
            Counter(classify_rf_stratum(b_tr.tasks_by_hash[r["task_hash"]]) for r in gen_samples)
        ),
        "rf_g_distribution_train_sub": dict(
            Counter(
                classify_rf_stratum(b_tr.tasks_by_hash[r["task_hash"]])
                for r in gen_samples
                if r["env_hash"] in train_sub_envs
            )
        ),
        "pos_opt_lengths_train_sub": dict(sorted(pos_opt_lengths.items())),
        "pos_opt_turn_steps_train_sub": dict(sorted(pos_opt_turn_steps.items())),
    }
    swap_meta = {
        **meta_common,
        "swap_collision_count_train": len(swap_audit_records),
        "swap_collision_count_train_sub": sum(1 for x in swap_audit_records if x["in_train_sub"]),
        "swap_exact_len_turn_sig_matches": exact_sig_matches,
        "swap_exact_len_matches": len_matches,
        "swap_lengths_train_sub": dict(sorted(swap_lengths.items())),
        "swap_turn_steps_train_sub": dict(sorted(swap_turn_steps.items())),
        "swap_upstream_executor_parity": swap_parity,
    }

    noswap_pack = {
        "gen": gen_samples,
        "ver": ver_samples_noswap,
        "rep": rep_samples,
        "targets": targets_noswap,
        "perts": perts_noswap,
        "swap_records": [],
        "meta": meta_common,
    }
    swap_pack = {
        "gen": gen_samples,
        "ver": ver_samples_swap,
        "rep": rep_samples,
        "targets": targets_swap,
        "perts": perts_swap,
        "swap_records": swap_audit_records,
        "meta": swap_meta,
    }
    return noswap_pack, swap_pack, {
        "train_env_rows": read_jsonl(std_root / "environments" / "train.jsonl"),
        "train_task_rows": read_jsonl(std_root / "tasks" / "train.jsonl"),
        "train_sub_envs": train_sub_envs,
    }


def _build_aug_minturn_profiles(
    *,
    std_root: Path,
    out_base: Path,
    base_seed: int,
    executor_path: Path,
    with_2k: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Build physically isolated `aug_minturn_4k` (and optional `aug_minturn_2k`) from `aug_noswap_4k`.

    Strictly single-factor relative to `aug_noswap_4k`:
    - Exact same `environments` (637 train / 557 train_sub standard env digests) and `tasks`.
    - Exact same 1,200 `generate` `(env_hash, task_hash)` tasks (40/40/20 RF stratification),
      replacing ONLY `reference_actions` / `gold_execution` / `target_text` with `min_turn_shortest_path`.
    - Exact same 1,400 `verify` (no swap) and 1,400 `repair` (original 4 single-edit types) records.
    - Verifies ALL 1,200 Min-Turn `generate` paths against real upstream `executor-point-sg.py` (Layer-2 parity).
    """
    ns4_root = out_base / "aug_noswap_4k"
    if not (ns4_root / "data_manifest.json").is_file():
        raise DatasetError(f"Missing aug_noswap_4k at {ns4_root}; build aug_noswap_4k first.")

    b_ns4 = load_split_bundle(ns4_root, "train", allowed_splits={"train", "train_sub"}, include_private_targets=True)
    b_std_sub = load_split_bundle(std_root, "train_sub", allowed_splits={"train", "train_sub"}, include_private_targets=False)
    assert b_ns4.targets_by_id is not None

    train_sub_envs = set(b_std_sub.envs_by_hash.keys())
    train_env_rows = read_jsonl(std_root / "environments" / "train.jsonl")
    train_task_rows = read_jsonl(std_root / "tasks" / "train.jsonl")
    ns4_perts = read_jsonl(ns4_root / "perturbations" / "train.jsonl")

    gen_samples = [dict(r) for r in b_ns4.samples_by_task["generate"]]
    ver_samples = [dict(r) for r in b_ns4.samples_by_task["verify"]]
    rep_samples = [dict(r) for r in b_ns4.samples_by_task["repair"]]
    targets_mt: Dict[str, Dict[str, Any]] = {sid: dict(t) for sid, t in b_ns4.targets_by_id.items()}

    rng_mt = random.Random(derive_seed(base_seed, "aug_minturn_4k", "generate"))
    parity_batch: List[Tuple[TaskView, Sequence[str]]] = []
    old_turns: List[int] = []
    new_turns: List[int] = []
    rf_dist_sub: Counter[str] = Counter()

    for r in gen_samples:
        sid = r["sample_id"]
        tv = b_ns4.tasks_by_hash[r["task_hash"]]
        old_ref = b_ns4.targets_by_id[sid]["reference_actions"]
        slen = int(b_ns4.targets_by_id[sid]["shortest_length"])
        mt_ref = min_turn_shortest_path(tv, rng_mt)
        assert mt_ref is not None and len(mt_ref) == slen, f"Min-Turn shortest length mismatch on {sid}"
        mt_exec = execute(tv, mt_ref)
        assert mt_exec.valid, f"Min-Turn path invalid on {sid}"
        old_turns.append(len(_turn_positions(old_ref)))
        new_turns.append(len(_turn_positions(mt_ref)))
        assert new_turns[-1] <= old_turns[-1], f"Min-Turn turns {new_turns[-1]} > old turns {old_turns[-1]} on {sid}"
        if r["env_hash"] in train_sub_envs:
            rf_dist_sub[classify_rf_stratum(tv, slen)] += 1
        targets_mt[sid] = {
            "sample_id": sid,
            "reference_actions": mt_ref,
            "shortest_length": slen,
            "gold_execution": mt_exec.to_dict(),
            "target_text": " ".join(mt_ref),
        }
        parity_batch.append((tv, mt_ref))

    parity = check_parity_batch(parity_batch, executor_path=executor_path, require_real_file=True)
    if parity["canonical_checked"] != len(parity_batch) or parity["canonical_mismatches"] != 0:
        raise DatasetError(f"Min-Turn generate parity failed: {parity}")

    mt4_meta = {
        "derived_from": "aug_noswap_4k_minturn_generate_only",
        "path_policy_generate": "min_turn_shortest_path",
        "path_policy_verify_repair": "identical_to_aug_noswap_4k",
        "swap_collision_count_train": 0,
        "rf_g_distribution_train_sub": dict(rf_dist_sub),
        "mean_turns_before": round(sum(old_turns) / max(len(old_turns), 1), 4),
        "mean_turns_after": round(sum(new_turns) / max(len(new_turns), 1), 4),
        "turn_dist_after": dict(sorted(Counter(new_turns).items())),
        "layer2_parity": parity,
    }
    m_mt4 = _write_profile_dir(
        out_dir=out_base / "aug_minturn_4k",
        profile_name="aug_minturn_4k",
        std_root=std_root,
        train_env_rows=train_env_rows,
        train_task_rows=train_task_rows,
        train_sub_env_set=train_sub_envs,
        gen_samples=gen_samples,
        ver_samples=ver_samples,
        rep_samples=rep_samples,
        targets_by_id=targets_mt,
        perts_train=ns4_perts,
        swap_meta_records=[],
        extra_meta=mt4_meta,
    )

    m_mt2: Optional[Dict[str, Any]] = None
    if with_2k:
        ns2_root = out_base / "aug_noswap_2k"
        if not (ns2_root / "data_manifest.json").is_file():
            raise DatasetError(f"Missing aug_noswap_2k at {ns2_root}; build aug_noswap_2k first.")
        b_ns2 = load_split_bundle(ns2_root, "train", allowed_splits={"train", "train_sub"}, include_private_targets=False)
        g2_ids = {r["sample_id"] for r in b_ns2.samples_by_task["generate"]}
        v2_ids = {r["sample_id"] for r in b_ns2.samples_by_task["verify"]}
        r2_ids = {r["sample_id"] for r in b_ns2.samples_by_task["repair"]}
        g_mt2 = [r for r in gen_samples if r["sample_id"] in g2_ids]
        v_mt2 = [r for r in ver_samples if r["sample_id"] in v2_ids]
        r_mt2 = [r for r in rep_samples if r["sample_id"] in r2_ids]
        assert len(g_mt2) == 600 and len(v_mt2) == 700 and len(r_mt2) == 700
        m_mt2 = _write_profile_dir(
            out_dir=out_base / "aug_minturn_2k",
            profile_name="aug_minturn_2k",
            std_root=std_root,
            train_env_rows=train_env_rows,
            train_task_rows=train_task_rows,
            train_sub_env_set=train_sub_envs,
            gen_samples=g_mt2,
            ver_samples=v_mt2,
            rep_samples=r_mt2,
            targets_by_id=targets_mt,
            perts_train=ns4_perts,
            swap_meta_records=[],
            extra_meta={
                "derived_from": "aug_minturn_4k_matched_ids_to_aug_noswap_2k",
                "path_policy_generate": "min_turn_shortest_path",
                "path_policy_verify_repair": "identical_to_aug_noswap_2k",
            },
        )
    return m_mt4, m_mt2, mt4_meta


def main() -> None:
    """CLI entrypoint: construct isolated 2k/4k shortcut-breaking data profiles and emit cross-profile budget audit."""
    parser = argparse.ArgumentParser(description="Build isolated 2k & 4k Step-3 data profiles.")
    parser.add_argument("--standard-dir", default="artifacts/data/standard")
    parser.add_argument("--out-base", default="artifacts/data")
    parser.add_argument(
        "--executor-path",
        default=".cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py",
    )
    parser.add_argument("--ledger-path", default="artifacts/runs/cost_ledger.jsonl")
    parser.add_argument("--seed", type=int, default=405106)
    parser.add_argument(
        "--only-minturn",
        action="store_true",
        help="Build only `aug_minturn_4k` (and optional `aug_minturn_2k`) without rewriting existing profiles.",
    )
    parser.add_argument(
        "--with-minturn-2k",
        action="store_true",
        help="Also materialize `aug_minturn_2k` aligned by sample_id to `aug_noswap_2k`.",
    )
    parser.add_argument(
        "--audit-noswap-parity",
        action="store_true",
        help="Run Layer-2 real upstream executor-point-sg.py parity across ALL records in aug_noswap_4k & aug_noswap_2k.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    std_root = Path(args.standard_dir)
    out_base = Path(args.out_base)
    exec_path = Path(args.executor_path)

    if args.audit_noswap_parity:
        report: Dict[str, Any] = {
            "executor_path": str(exec_path),
            "profiles": {},
        }
        total_canonical = 0
        total_non_canonical = 0
        for pname in ("aug_noswap_4k", "aug_noswap_2k"):
            pdir = out_base / pname
            if not (pdir / "data_manifest.json").is_file():
                continue
            b = load_split_bundle(pdir, "train", allowed_splits={"train", "train_sub"}, include_private_targets=True)
            assert b.targets_by_id is not None
            cases: List[Tuple[TaskView, Sequence[str]]] = []
            for srow in b.samples_by_task["generate"]:
                tv = b.tasks_by_hash[srow["task_hash"]]
                cases.append((tv, b.targets_by_id[srow["sample_id"]]["reference_actions"]))
            for task_n in ("verify", "repair"):
                for srow in b.samples_by_task[task_n]:
                    tv = b.tasks_by_hash[srow["task_hash"]]
                    cases.append((tv, srow["candidate_actions"]))
                    cases.append((tv, b.targets_by_id[srow["sample_id"]]["reference_actions"]))
            par = check_parity_batch(cases, executor_path=exec_path, require_real_file=True)
            if par["canonical_mismatches"] != 0:
                raise DatasetError(f"Layer-2 upstream parity failed for {pname}: {par}")
            report["profiles"][pname] = par
            total_canonical += int(par["canonical_checked"])
            total_non_canonical += int(par["non_canonical_checked"])
        total_executed = total_canonical + total_non_canonical
        out_p = out_base / "aug_noswap_layer2_parity_audit.json"
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ledger = CostLedger(args.ledger_path)
        ledger.add(
            CostRecord(
                call_id=f"data_build:aug_noswap_layer2_parity:seed{args.seed}",
                device_bucket="cpu",
                phase="data_build",
                condition="data_build_aug_noswap_layer2_parity",
                wall_ms=wall_ms,
                executor_calls_offline=total_executed,
                metadata={
                    "profiles": list(report["profiles"].keys()),
                    "canonical_checked": total_canonical,
                    "non_canonical_checked": total_non_canonical,
                    "total_checked": total_executed,
                    "canonical_mismatches": 0,
                },
            )
        )
        print(f"Audited aug_noswap Layer-2 upstream parity in {wall_ms/1000.0:.2f}s (0 dev/test reads):")
        for pname, par in report["profiles"].items():
            print(f"  {pname:15s}: canonical_checked={par['canonical_checked']}, canonical_mismatches={par['canonical_mismatches']}, non_canonical_checked={par['non_canonical_checked']}")
        print(f"  Written to: {out_p}")
        return

    if args.only_minturn:
        m_mt4, m_mt2, mt_meta = _build_aug_minturn_profiles(
            std_root=std_root,
            out_base=out_base,
            base_seed=args.seed,
            executor_path=exec_path,
            with_2k=args.with_minturn_2k,
        )
        candidate_profiles = [
            "standard",
            "standard_2k",
            "aug_noswap_2k",
            "aug_swap_2k",
            "aug_noswap_4k",
            "aug_swap_4k",
            "aug_minturn_4k",
            "aug_minturn_2k",
        ]
        all_profiles = {
            name: (std_root if name == "standard" else out_base / name)
            for name in candidate_profiles
            if ((std_root if name == "standard" else out_base / name) / "data_manifest.json").is_file()
        }
        audit_train = compute_cross_profile_budget_audit(all_profiles, split="train", allowed_splits={"train", "train_sub"})
        audit_sub = compute_cross_profile_budget_audit(all_profiles, split="train_sub", allowed_splits={"train", "train_sub"})
        budget_out = out_base / "cross_profile_budget_audit.json"
        budget_out.write_text(
            json.dumps({"train": audit_train, "train_sub": audit_sub}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ledger = CostLedger(args.ledger_path)
        ledger.add(
            CostRecord(
                call_id=f"data_build:aug_minturn:2k={int(args.with_minturn_2k)}:seed{args.seed}",
                device_bucket="cpu",
                phase="data_build",
                condition="data_build_aug_minturn",
                wall_ms=wall_ms,
                executor_calls_offline=1200,
                metadata={
                    "profiles_built": ["aug_minturn_4k"] + (["aug_minturn_2k"] if args.with_minturn_2k else []),
                    "all_audited_profiles": list(all_profiles.keys()),
                    "mean_turns_before": mt_meta["mean_turns_before"],
                    "mean_turns_after": mt_meta["mean_turns_after"],
                    "layer2_parity_mismatches": 0,
                },
            )
        )
        print(f"Built Min-Turn profile(s) in {wall_ms/1000.0:.2f}s (0 dev/test reads):")
        print(f"  aug_minturn_4k : train={m_mt4['splits']['train']['n_task_records']}, train_sub={m_mt4['splits']['train_sub']['n_task_records']}")
        if m_mt2 is not None:
            print(f"  aug_minturn_2k : train={m_mt2['splits']['train']['n_task_records']}, train_sub={m_mt2['splits']['train_sub']['n_task_records']}")
        print(f"  Generate mean turns: {mt_meta['mean_turns_before']} -> {mt_meta['mean_turns_after']} | dist={mt_meta['turn_dist_after']}")
        print(f"  Layer-2 upstream parity: {mt_meta['layer2_parity']['canonical_checked']} checked, {mt_meta['layer2_parity']['canonical_mismatches']} mismatches")
        print(f"  Cross-profile budget audit updated: {budget_out}")
        return

    # 1. Build `aug_noswap_4k` and `aug_swap_4k`
    noswap_4k, swap_4k, shared = _build_aug_4k_pair(
        std_root=std_root, base_seed=args.seed, executor_path=exec_path
    )
    m_ns4 = _write_profile_dir(
        out_dir=out_base / "aug_noswap_4k",
        profile_name="aug_noswap_4k",
        std_root=std_root,
        train_env_rows=shared["train_env_rows"],
        train_task_rows=shared["train_task_rows"],
        train_sub_env_set=shared["train_sub_envs"],
        gen_samples=noswap_4k["gen"],
        ver_samples=noswap_4k["ver"],
        rep_samples=noswap_4k["rep"],
        targets_by_id=noswap_4k["targets"],
        perts_train=noswap_4k["perts"],
        swap_meta_records=[],
        extra_meta=noswap_4k["meta"],
    )
    m_sw4 = _write_profile_dir(
        out_dir=out_base / "aug_swap_4k",
        profile_name="aug_swap_4k",
        std_root=std_root,
        train_env_rows=shared["train_env_rows"],
        train_task_rows=shared["train_task_rows"],
        train_sub_env_set=shared["train_sub_envs"],
        gen_samples=swap_4k["gen"],
        ver_samples=swap_4k["ver"],
        rep_samples=swap_4k["rep"],
        targets_by_id=swap_4k["targets"],
        perts_train=swap_4k["perts"],
        swap_meta_records=swap_4k["swap_records"],
        extra_meta=swap_4k["meta"],
    )

    # 2. Build strict-budget 2k triplet (`standard_2k`, `aug_noswap_2k`, `aug_swap_2k`)
    #    - `standard_2k` is 50% stratified slice of `standard`
    #    - `aug_noswap_2k` is 50% stratified slice of `aug_noswap_4k`
    #    - `aug_swap_2k` takes the EXACT SAME sample_ids as `aug_noswap_2k` from `aug_swap_4k`
    #      so `aug_noswap_2k` vs `aug_swap_2k` differs ONLY on the verify collision slots!
    b_std_tr = load_split_bundle(std_root, "train", allowed_splits={"train", "train_sub"}, include_private_targets=True)
    assert b_std_tr.targets_by_id is not None
    std_perts_tr = read_jsonl(std_root / "perturbations" / "train.jsonl")
    g_s2, v_s2, r_s2 = _stratified_half_subset(
        gen_samples=b_std_tr.samples_by_task["generate"],
        ver_samples=b_std_tr.samples_by_task["verify"],
        rep_samples=b_std_tr.samples_by_task["repair"],
        targets_by_id=b_std_tr.targets_by_id,
        train_sub_envs=shared["train_sub_envs"],
        seed=derive_seed(args.seed, "subset_2k", "standard"),
    )
    m_st2 = _write_profile_dir(
        out_dir=out_base / "standard_2k",
        profile_name="standard_2k",
        std_root=std_root,
        train_env_rows=shared["train_env_rows"],
        train_task_rows=shared["train_task_rows"],
        train_sub_env_set=shared["train_sub_envs"],
        gen_samples=g_s2,
        ver_samples=v_s2,
        rep_samples=r_s2,
        targets_by_id=b_std_tr.targets_by_id,
        perts_train=std_perts_tr,
        swap_meta_records=[],
        extra_meta={"derived_from": "standard_50pct_stratified"},
    )

    g_n2, v_n2, r_n2 = _stratified_half_subset(
        gen_samples=noswap_4k["gen"],
        ver_samples=noswap_4k["ver"],
        rep_samples=noswap_4k["rep"],
        targets_by_id=noswap_4k["targets"],
        train_sub_envs=shared["train_sub_envs"],
        seed=derive_seed(args.seed, "subset_2k", "aug"),
    )
    m_ns2 = _write_profile_dir(
        out_dir=out_base / "aug_noswap_2k",
        profile_name="aug_noswap_2k",
        std_root=std_root,
        train_env_rows=shared["train_env_rows"],
        train_task_rows=shared["train_task_rows"],
        train_sub_env_set=shared["train_sub_envs"],
        gen_samples=g_n2,
        ver_samples=v_n2,
        rep_samples=r_n2,
        targets_by_id=noswap_4k["targets"],
        perts_train=noswap_4k["perts"],
        swap_meta_records=[],
        extra_meta={"derived_from": "aug_noswap_4k_50pct_stratified"},
    )

    # Exact sample_id alignment for aug_swap_2k!
    v_n2_ids = {r["sample_id"] for r in v_n2}
    v_sw2 = [r for r in swap_4k["ver"] if r["sample_id"] in v_n2_ids]
    sw_rec_2k = [x for x in swap_4k["swap_records"] if x["sample_id"] in v_n2_ids]
    assert len(v_sw2) == len(v_n2) == 700
    m_sw2 = _write_profile_dir(
        out_dir=out_base / "aug_swap_2k",
        profile_name="aug_swap_2k",
        std_root=std_root,
        train_env_rows=shared["train_env_rows"],
        train_task_rows=shared["train_task_rows"],
        train_sub_env_set=shared["train_sub_envs"],
        gen_samples=g_n2,
        ver_samples=v_sw2,
        rep_samples=r_n2,
        targets_by_id=swap_4k["targets"],
        perts_train=swap_4k["perts"],
        swap_meta_records=sw_rec_2k,
        extra_meta={
            "derived_from": "aug_swap_4k_matched_ids_to_aug_noswap_2k",
            "swap_collision_count_train": len(sw_rec_2k),
            "swap_collision_count_train_sub": sum(1 for x in sw_rec_2k if x["in_train_sub"]),
        },
    )

    # 3. Cross-profile content-fingerprint budget audit (per_arm / paired / project_wide)
    all_profiles = {
        "standard": std_root,
        "standard_2k": out_base / "standard_2k",
        "aug_noswap_2k": out_base / "aug_noswap_2k",
        "aug_swap_2k": out_base / "aug_swap_2k",
        "aug_noswap_4k": out_base / "aug_noswap_4k",
        "aug_swap_4k": out_base / "aug_swap_4k",
    }
    for opt_name in ("aug_minturn_4k", "aug_minturn_2k"):
        if (out_base / opt_name / "data_manifest.json").is_file():
            all_profiles[opt_name] = out_base / opt_name
    audit_train = compute_cross_profile_budget_audit(all_profiles, split="train", allowed_splits={"train", "train_sub"})
    audit_sub = compute_cross_profile_budget_audit(all_profiles, split="train_sub", allowed_splits={"train", "train_sub"})
    budget_out = out_base / "cross_profile_budget_audit.json"
    budget_out.write_text(
        json.dumps({"train": audit_train, "train_sub": audit_sub}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ledger = CostLedger(args.ledger_path)
    ledger.add(
        CostRecord(
            call_id=f"data_build:aug_profiles:seed{args.seed}",
            device_bucket="cpu",
            phase="data_build",
            condition="data_build_aug_profiles",
            wall_ms=wall_ms,
            executor_calls_offline=len(swap_4k["swap_records"]),
            metadata={
                "profiles": list(all_profiles.keys()),
                "swap_parity_checked": len(swap_4k["swap_records"]),
                "swap_parity_mismatches": 0,
            },
        )
    )

    print(f"Built 5 isolated data profiles in {wall_ms/1000.0:.2f}s (0 dev/test reads):")
    for pname, m in (
        ("standard_2k", m_st2),
        ("aug_noswap_2k", m_ns2),
        ("aug_swap_2k", m_sw2),
        ("aug_noswap_4k", m_ns4),
        ("aug_swap_4k", m_sw4),
    ):
        print(f"  {pname:15s}: train={m['splits']['train']['n_task_records']}, train_sub={m['splits']['train_sub']['n_task_records']}")
    print("  4k RF G distribution (train_sub):", swap_4k["meta"]["rf_g_distribution_train_sub"])
    print(f"  4k Swap collisions: train={swap_4k['meta']['swap_collision_count_train']}, "
          f"train_sub={swap_4k['meta']['swap_collision_count_train_sub']}, "
          f"exact_len_turn_matches={swap_4k['meta']['swap_exact_len_turn_sig_matches']}, "
          f"exact_len_matches={swap_4k['meta']['swap_exact_len_matches']}, "
          f"Layer2_parity=0_mismatches")
    print("  2k paired raw sums <= 4000:", {k: v["within_4000_sum_cap"] for k, v in audit_train["paired"].items() if "2k" in k and "4k" not in k and "standard__" not in k})
    print(f"  Cross-profile budget audit written to: {budget_out}")


if __name__ == "__main__":
    main()
