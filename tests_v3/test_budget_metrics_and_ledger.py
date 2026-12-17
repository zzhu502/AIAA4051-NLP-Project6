"""Offline unit tests for training-union budget guards, metrics, bootstrap, and compute ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests_v3.conftest import sample_task6
from v3.data import (
    audit_and_register_training_run,
    compute_record_fingerprint,
    compute_record_integrity_digest,
)
from v3.eval import (
    ComputeLedger,
    classify_gnr_failure,
    cluster_paired_bootstrap,
    score_plan_predictions,
    score_verification,
    select_primary_model,
)
from v3.grid import (
    ContractError,
    TaskView,
    compute_d4_canonical_env_hash,
    compute_raw_env_hash,
    execute,
    sha256_canon,
    shortest_path,
)


def test_training_union_registry_tracks_union_and_rejects_tampering(tmp_path: Path) -> None:
    """Cross-run registry tracks cumulative unique union and rejects duplicates, out-of-pool, or mutations (P0-03)."""
    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    rows = []
    for i in range(4):
        cells = [list(r) for r in t.cells]
        cells[5][i] = 1
        tv = TaskView(6, 6, tuple(tuple(r) for r in cells), start=t.start, goal=t.goal)
        rec = {
            "sample_id": f"s_{i}",
            "task_type": "generate",
            "raw_env_hash": compute_raw_env_hash(tv.cells),
            "canonical_env_hash": compute_d4_canonical_env_hash(tv.cells),
            "task": tv.to_dict(),
            "reference_actions": list(sp),
            "candidate_actions": None,
            "exec_result": None,
            "edits": [],
            "valid_kind": None,
            "is_swap_aug": False,
            "twin_pair_id": None,
            "twin_kind": None,
            "oof_fold": i % 2,
        }
        rec["record_fingerprint"] = compute_record_fingerprint(rec)
        rows.append(rec)

    bm_path = tmp_path / "artifacts/v3/data/train_budget_manifest.json"
    bm_path.parent.mkdir(parents=True, exist_ok=True)
    fps = sorted(r["record_fingerprint"] for r in rows[:3])
    imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in rows[:3]}
    bm_path.write_text(
        json.dumps(
            {
                "fingerprints": fps,
                "train_fingerprints_sha256": sha256_canon(fps),
                "integrity_map": imap,
                "integrity_map_sha256": sha256_canon(imap),
            }
        ),
        encoding="utf-8",
    )
    reg_path = tmp_path / "artifacts/v3/runs/training_union_registry.jsonl"

    r1 = audit_and_register_training_run(
        "r1", rows[:2], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path
    )
    r2 = audit_and_register_training_run(
        "r2", rows[1:3], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path
    )
    assert r1["cumulative_union_count"] == 2 and r2["cumulative_union_count"] == 3

    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_dup",
            [rows[0], rows[0]],
            budget_manifest_path=bm_path,
            registry_path=reg_path,
            max_total=3,
            project_root=tmp_path,
        )
    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_out", [rows[3]], budget_manifest_path=bm_path, registry_path=reg_path, max_total=4, project_root=tmp_path
        )

    swapped_grid = dict(rows[0])
    swapped_grid["task"] = rows[3]["task"]
    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_grid",
            [swapped_grid],
            budget_manifest_path=bm_path,
            registry_path=reg_path,
            max_total=3,
            project_root=tmp_path,
        )

    for field, val in (("reference_actions", ["up"]), ("oof_fold", 1), ("is_swap_aug", True)):
        mut = dict(rows[0])
        mut[field] = val
        with pytest.raises(ContractError):
            audit_and_register_training_run(
                "r_mut", [mut], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path
            )

    empty_reg = tmp_path / "artifacts/v3/runs/empty_reg.jsonl"
    empty_reg.write_text("", encoding="utf-8")
    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_empty",
            rows[:1],
            budget_manifest_path=bm_path,
            registry_path=empty_reg,
            max_total=3,
            project_root=tmp_path,
        )
    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_noparity",
            rows[:1],
            budget_manifest_path=bm_path,
            registry_path=reg_path,
            max_total=3,
            require_parity=True,
            project_root=tmp_path,
        )

    big_bm = tmp_path / "artifacts/v3/data/big_budget_manifest.json"
    big_fps = sorted(r["record_fingerprint"] for r in rows)
    big_imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in rows}
    big_bm.write_text(
        json.dumps(
            {
                "fingerprints": big_fps,
                "train_fingerprints_sha256": sha256_canon(big_fps),
                "integrity_map": big_imap,
                "integrity_map_sha256": sha256_canon(big_imap),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        audit_and_register_training_run(
            "r_big", rows[:1], budget_manifest_path=big_bm, registry_path=reg_path, max_total=3, project_root=tmp_path
        )


def test_gnr_classification_and_verification_same_disp_ece_metrics() -> None:
    """Verify GNR sub-typing, same-displacement collision recall/joint metrics, and length-binned ECE (P1-09)."""
    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    assert classify_gnr_failure(t, sp[:-1]) == "never_reached_dist1"
    assert classify_gnr_failure(t, sp + ["down"]) == "passed_goal_dist1"
    assert classify_gnr_failure(t, sp + ["down", "down"]) == "passed_goal_dist2"

    cand_swap = ["right", "down", "down", "down", "right", "right"]
    v_gold = [
        {
            "sample_id": "v1",
            "task": t.to_dict(),
            "candidate_actions": cand_swap,
            "exec_result": execute(t, cand_swap).to_dict(),
        }
    ]
    v_pred = [
        {"sample_id": "v1", "valid": False, "step": 1, "reason": "out_of_bounds", "p_valid": 0.9, "latency_ms": 4.2}
    ]
    vs = score_verification(v_gold, v_pred)
    assert vs["same_disp_coll_invalid_det_rate"] == 1.0
    assert vs["same_disp_coll_reason_recall"] == 0.0
    assert vs["same_disp_coll_joint_acc"] == 0.0
    assert vs["ece_l_6"] is not None and abs(vs["ece_l_6"] - 0.9) < 1e-6
    assert vs["ece_l_ge_7"] is None and abs(vs["mean_latency_ms"] - 4.2) < 1e-6


def test_metrics_reject_orphan_twins_and_mismatched_sample_ids() -> None:
    """Orphan twin pairs, mismatched bootstrap clusters, and extra prediction IDs must raise ContractError (P1-10)."""
    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    cand_swap = ["right", "down", "down", "down", "right", "right"]
    v_gold = [
        {
            "sample_id": "v1",
            "task": t.to_dict(),
            "candidate_actions": cand_swap,
            "exec_result": execute(t, cand_swap).to_dict(),
            "twin_pair_id": "orphan",
        }
    ]
    v_pred = [{"sample_id": "v1", "valid": False, "step": 1, "reason": "collision", "p_valid": 0.1}]
    with pytest.raises(ContractError):
        score_verification(v_gold, v_pred)

    with pytest.raises(ContractError):
        cluster_paired_bootstrap(
            [{"sample_id": "a", "canonical_env_hash": "A", "v": 1.0}],
            [
                {"sample_id": "a", "canonical_env_hash": "B", "v": 1.0},
                {"sample_id": "x", "canonical_env_hash": "X", "v": 0.0},
            ],
            lambda xs: sum(x["v"] for x in xs) / len(xs),
        )
    with pytest.raises(ContractError):
        score_plan_predictions(
            [{"sample_id": "g1", "task": t.to_dict(), "shortest_length": len(sp)}],
            [{"sample_id": "g1", "final_actions": sp}, {"sample_id": "extra", "final_actions": sp}],
        )


def test_compute_ledger_opening_balance_and_strict_cap_enforcement(tmp_path: Path) -> None:
    """ComputeLedger requires immutable Stage-1 opening balance and enforces exact unrounded 20h cap (P1-11)."""
    empty_l = tmp_path / "artifacts/v3/empty_ledger.jsonl"
    empty_l.parent.mkdir(parents=True, exist_ok=True)
    empty_l.write_text("", encoding="utf-8")
    with pytest.raises(ContractError):
        ComputeLedger(empty_l, project_root=tmp_path)

    good_l = ComputeLedger(tmp_path / "artifacts/v3/cost_ledger.jsonl", project_root=tmp_path)
    good_l.log(run_id="r1", phase="phase1", stage="e1", device_type="gpu_4060ti", wall_sec=360.0, gpu_hours=0.1)
    assert abs(good_l.summarize()["cumulative_project_gpu_hours"] - 7.25) < 1e-6

    edge_l = ComputeLedger(tmp_path / "artifacts/v3/edge_ledger.jsonl", project_root=tmp_path)
    edge_l.log(run_id="e1", phase="phase1", stage="x", device_type="gpu_4060ti", wall_sec=10.0, gpu_hours=12.85)
    edge_l.assert_within_cap(require_headroom=False)
    with pytest.raises(ContractError):
        edge_l.assert_within_cap(require_headroom=True)
    edge_l.log(run_id="e2", phase="phase1", stage="eps", device_type="gpu_4060ti", wall_sec=1.0, gpu_hours=0.000001)
    with pytest.raises(ContractError):
        edge_l.assert_within_cap(require_headroom=False)

    good_l.log(run_id="r2", phase="phase2", stage="big", device_type="gpu_4060ti", wall_sec=10.0, gpu_hours=13.0)
    with pytest.raises(ContractError):
        good_l.assert_within_cap()


def test_select_primary_model_and_arm_specific_rescoring() -> None:
    """Primary selection ranks by unrounded 3-metric composite; arm predictions rescore independently (P1-12)."""
    res = select_primary_model(
        {
            "m1": {"sr_g": 0.7, "f1_v": 0.8, "sr_ctrl_e": 0.75},
            "m2": {"sr_g": 0.8, "f1_v": 0.9, "sr_ctrl_e": 0.85},
        }
    )
    assert res["primary_run_id"] == "m2"

    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    gold = [{"sample_id": "g1", "task": t.to_dict(), "shortest_length": len(sp), "rf_stratum": "rf_valid"}]
    all_preds = [
        {"sample_id": "g1", "arm": "direct_g", "final_actions": sp[:-1]},
        {"sample_id": "g1", "arm": "arm_e", "final_actions": sp},
        {"sample_id": "g1", "arm": "arm_s", "final_actions": sp},
    ]
    assert score_plan_predictions(gold, [p for p in all_preds if p["arm"] == "direct_g"])["success_rate"] == 0.0
    assert score_plan_predictions(gold, [p for p in all_preds if p["arm"] == "arm_s"])["success_rate"] == 1.0
