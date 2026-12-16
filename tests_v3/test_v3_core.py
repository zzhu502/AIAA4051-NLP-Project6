"""Cat 1 Offline Core Tests + Explicit Regression Tests for Gate 2 P0-01..04, P1-01/09/10/11/13, P2-02/03."""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from unittest import mock

import pytest

from v3.data import (
    EXPLORE_SOURCE_FILE,
    RawTask,
    SealedTestAuthorization,
    _split_explore_d4_groups,
    acquire_sealed_test_lock,
    audit_and_register_training_run,
    build_eval_split,
    build_explore_v3_dataset,
    build_round_trip,
    build_sealed_v3_test_splits,
    build_train_mother_pool,
    canonical_lock_path,
    collect_canonical_audit_cases,
    compute_record_fingerprint,
    compute_record_integrity_digest,
    load_split,
    propose_double_error,
    propose_single_error,
    replay_edits,
    verify_perturbation_replay,
    write_jsonl,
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
    AFFORDANCE_FREE,
    AFFORDANCE_OUT,
    ContractError,
    TaskView,
    assert_v3_output_path,
    audit_upstream_parity,
    classify_rf_stratum,
    compute_d4_canonical_env_hash,
    compute_raw_env_hash,
    execute,
    forbid_online_executor,
    four_neighbor_affordance,
    invert_task_and_plan,
    min_turn_shortest_path,
    optimal_action_sets,
    reverse_invert_actions,
    row_first_manhattan,
    sha256_canon,
    shortest_path,
)

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_EXEC = ROOT / ".cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py"


def _sample_task() -> TaskView:
    cells = (
        (0, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 0, 0, 0),
    )
    return TaskView(6, 6, cells, start=(0, 0), goal=(3, 3))


def test_zero_v2_imports_stdlib_isolation_and_max_120_line_length() -> None:
    prod_files = sorted((ROOT / "v3").glob("*.py")) + [ROOT / "run_v3.py"]
    for fp in prod_files:
        text = fp.read_text(encoding="utf-8")
        long_lines = [(i + 1, len(ln)) for i, ln in enumerate(text.splitlines()) if len(ln) > 120]
        assert not long_lines, f"P2-01 line >120 chars in {fp}: {long_lines[:5]}"
        tree = ast.parse(text, filename=str(fp))
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            )
            for m in mods:
                top = m.split(".")[0]
                assert top not in ("src", "p6_core", "p6_models"), f"V2 import {m} in {fp}"
                if fp.name in ("grid.py", "data.py"):
                    assert top not in ("torch", "transformers", "numpy", "datasets", "accelerate"), f"3rd-party {m} in {fp}"


def test_p0_01_and_p0_02_prelock_zero_sealed_contact_and_real_lock_auth(tmp_path: Path) -> None:
    # P0-01: intercept import_ppnl_files and verify build_explore_v3_dataset touches ONLY 1_train_set_6x6_samples.json.
    captured_sources = []
    def _fake_import(file_specs, **kwargs):
        captured_sources.extend(Path(p).name for p, _ in file_specs)
        raise RuntimeError("intercepted")
    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_import):
        with pytest.raises(RuntimeError, match="intercepted"):
            build_explore_v3_dataset(tmp_path, tmp_path / "artifacts/v3/data", project_root=tmp_path)
    assert captured_sources == [EXPLORE_SOURCE_FILE]

    # P0-02: forged lock file (configs/v3.json) or None auth MUST be rejected by load_split & build_sealed.
    data_dir = tmp_path / "artifacts/v3/data"
    write_jsonl(data_dir / "test_id.jsonl", [{"sample_id": "x"}], project_root=tmp_path)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="explore", project_root=tmp_path)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=None, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=None, project_root=tmp_path)  # type: ignore[arg-type]

    # P0-R01: forged matching lock + manually constructed SealedTestAuthorization MUST be rejected!
    lock_p = canonical_lock_path(tmp_path)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    forged_tok = "a" * 32
    forged_fm = "b" * 64
    lock_p.write_text(json.dumps({
        "schema_version": "3.0",
        "session_token_sha256": sha256_canon(forged_tok),
        "freeze_manifest_sha256": forged_fm,
    }), encoding="utf-8")
    forged_auth = SealedTestAuthorization(lock_p, forged_tok, forged_fm)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=forged_auth, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=forged_auth, project_root=tmp_path)
    lock_p.unlink()

    # P0-R01: underlying acquire_sealed_test_lock rejects empty {} payload before creating lock!
    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", {}, project_root=tmp_path)
    assert not lock_p.exists()

    # Real atomic acquisition succeeds once, rejects second acquisition, and authorizes load_split.
    valid_fm = {"primary_selection_sha256": "abc", "systems": [{"a": 1}, {"b": 2}, {"c": 3}]}
    auth = acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    assert len(load_split(data_dir, "test_id", mode="test_once", auth=auth, project_root=tmp_path)) == 1

    # P0-R02: write_jsonl refuses to overwrite protected V3 registry/ledger/lock files!
    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/runs/training_union_registry.jsonl", [], project_root=tmp_path)
    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/cost_ledger.jsonl", [], project_root=tmp_path)

    # P1-13: default assert_v3_output_path rejects configs/placeholder.json even without explicit project_root.
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "configs/placeholder.json")
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "artifacts/runs/illegal.json")


def test_p0_03_cross_run_training_union_registry_and_duplicate_guard(tmp_path: Path) -> None:
    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None
    rows = []
    for i in range(4):
        cells = [list(r) for r in t.cells]
        cells[5][i] = 1
        tv = TaskView(6, 6, tuple(tuple(r) for r in cells), start=t.start, goal=t.goal)
        rec = {
            "sample_id": f"s_{i}", "task_type": "generate",
            "raw_env_hash": compute_raw_env_hash(tv.cells),
            "canonical_env_hash": compute_d4_canonical_env_hash(tv.cells),
            "task": tv.to_dict(), "reference_actions": list(sp),
            "candidate_actions": None, "exec_result": None, "edits": [],
            "valid_kind": None, "is_swap_aug": False,
            "twin_pair_id": None, "twin_kind": None, "oof_fold": i % 2,
        }
        rec["record_fingerprint"] = compute_record_fingerprint(rec)
        rows.append(rec)
    bm_path = tmp_path / "artifacts/v3/data/train_budget_manifest.json"
    bm_path.parent.mkdir(parents=True, exist_ok=True)
    fps = sorted(r["record_fingerprint"] for r in rows[:3])
    imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in rows[:3]}
    bm_path.write_text(json.dumps({
        "fingerprints": fps, "train_fingerprints_sha256": sha256_canon(fps),
        "integrity_map": imap, "integrity_map_sha256": sha256_canon(imap),
    }), encoding="utf-8")
    reg_path = tmp_path / "artifacts/v3/runs/training_union_registry.jsonl"

    # Run 1 (rows 0, 1) + Run 2 (rows 1, 2) -> cumulative union = 3 <= 3 PASS
    r1 = audit_and_register_training_run("r1", rows[:2], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    r2 = audit_and_register_training_run("r2", rows[1:3], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    assert r1["cumulative_union_count"] == 2 and r2["cumulative_union_count"] == 3
    # Duplicate inside single run -> REJECT
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_dup", [rows[0], rows[0]], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    # Record outside frozen manifest -> REJECT
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_out", [rows[3]], budget_manifest_path=bm_path, registry_path=reg_path, max_total=4, project_root=tmp_path)
    # P0-R03: Swapping grid cells while preserving old raw_env_hash & fingerprint -> REJECT!
    swapped_grid = dict(rows[0])
    swapped_grid["task"] = rows[3]["task"]
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_grid", [swapped_grid], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    # P0-R03: Mutating reference_actions, oof_fold, or is_swap_aug while preserving fingerprint -> REJECT!
    for field, val in (("reference_actions", ["up"]), ("oof_fold", 1), ("is_swap_aug", True)):
        mut = dict(rows[0])
        mut[field] = val
        with pytest.raises(ContractError):
            audit_and_register_training_run("r_mut", [mut], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    # P0-R02: Empty registry or missing registry alongside saved checkpoints -> REJECT!
    empty_reg = tmp_path / "artifacts/v3/runs/empty_reg.jsonl"
    empty_reg.write_text("", encoding="utf-8")
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_empty", rows[:1], budget_manifest_path=bm_path, registry_path=empty_reg, max_total=3, project_root=tmp_path)
    # P1-R02: require_parity=True rejects missing/unverified dataset_manifest.json!
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_noparity", rows[:1], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, require_parity=True, project_root=tmp_path)
    # Forged budget manifest exceeding max_total (even with valid SHA) -> REJECT
    big_bm = tmp_path / "artifacts/v3/data/big_budget_manifest.json"
    big_fps = sorted(r["record_fingerprint"] for r in rows)
    big_imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in rows}
    big_bm.write_text(json.dumps({
        "fingerprints": big_fps, "train_fingerprints_sha256": sha256_canon(big_fps),
        "integrity_map": big_imap, "integrity_map_sha256": sha256_canon(big_imap),
    }), encoding="utf-8")
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_big", rows[:1], budget_manifest_path=big_bm, registry_path=reg_path, max_total=3, project_root=tmp_path)


def test_p0_04_and_p1_01_and_p2_02_replay_anchors_strict_quotas_and_minturn_tiebreak() -> None:
    # P0-04: invalid anchors 0 and 99 must raise; adjacent_swap must replay cleanly.
    base = ["down", "down", "right", "right"]
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "delete", "anchor": 0}])
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "insert", "anchor": 99, "new_token": "right"}])
    assert replay_edits(base, [{"edit_type": "adjacent_swap", "anchor": 2}]) == ["down", "right", "down", "right"]

    # P1-01 & P1-R01: empty pool or RF-stratum shortfall (0 detour) raises ContractError (no silent backfill)!
    with pytest.raises(ContractError):
        build_train_mother_pool([])
    t0 = _sample_task()
    sp0 = shortest_path(t0)
    assert sp0 is not None
    no_detour = [
        RawTask(f"t_{i}", f"r_{i}", f"d_{i}", t0, tuple(sp0), len(sp0), 3, "rf_valid")
        for i in range(40)
    ]
    with pytest.raises(ContractError, match="RF stratum"):
        build_train_mother_pool(no_detour, n_g=10, n_r=4, n_v_opt=2, n_v_nonopt=2, n_swap_twins=0, n_sub_twins=0,
                                v_inv_quotas={"collision": 1, "goal_not_reached": 1, "out_of_bounds": 1, "illegal_action": 1},
                                r_quotas={"collision": 1, "goal_not_reached": 1, "out_of_bounds": 1, "illegal_action": 1})

    # P2-R02: asymmetric dev_groups=8, sealed_reserve_groups=2 splits accurately to 8 and 2!
    by_d4_fake = {f"h_{i:02d}": [RawTask(f"t{i}", f"r{i}", f"h_{i:02d}", t0, tuple(sp0), len(sp0), 3, "rf_valid")] for i in range(30)}
    sp_d4 = _split_explore_d4_groups(by_d4_fake, dev_groups=8, sealed_reserve_groups=2, seed=42)
    assert len(sp_d4["dev"]) == 8 and len(sp_d4["sealed_reserve"]) == 2 and len(sp_d4["train"]) == 20

    # P2-02: min_turn_shortest_path tie-break strictly follows CANONICAL_ACTIONS=("up","down","left","right").
    empty6 = TaskView(6, 6, tuple((0,) * 6 for _ in range(6)), start=(2, 0), goal=(0, 1))
    assert min_turn_shortest_path(empty6) == ["up", "up", "right"]

    # Layer-2 AST parity covers BOTH reference & candidate actions and counts illegal extensions.
    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None
    if UPSTREAM_EXEC.is_file():
        cases = collect_canonical_audit_cases([
            {"task": t.to_dict(), "reference_actions": sp, "candidate_actions": ["right", "down"]},
            {"task": t.to_dict(), "reference_actions": sp, "candidate_actions": ["jump"]},
        ])
        rep = audit_upstream_parity(cases, UPSTREAM_EXEC)
        assert rep["checked_canonical"] == 3 and rep["non_canonical_illegal_extensions"] == 1


def test_p1_09_p1_10_p1_11_metrics_bootstrap_and_ledger(tmp_path: Path) -> None:
    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None
    # P1-09: gnr decomposition distinguishes passed_goal_dist1 vs passed_goal_dist2.
    assert classify_gnr_failure(t, sp[:-1]) == "never_reached_dist1"
    assert classify_gnr_failure(t, sp + ["down"]) == "passed_goal_dist1"
    assert classify_gnr_failure(t, sp + ["down", "down"]) == "passed_goal_dist2"

    # P1-09: same_disp_coll_reason_recall does NOT credit wrong OOB reason as collision recall!
    cand_swap = ["right", "down", "down", "down", "right", "right"]  # L=6!
    v_gold = [{"sample_id": "v1", "task": t.to_dict(), "candidate_actions": cand_swap, "exec_result": execute(t, cand_swap).to_dict()}]
    v_pred = [{"sample_id": "v1", "valid": False, "step": 1, "reason": "out_of_bounds", "p_valid": 0.9, "latency_ms": 4.2}]
    vs = score_verification(v_gold, v_pred)
    assert vs["same_disp_coll_invalid_det_rate"] == 1.0
    assert vs["same_disp_coll_reason_recall"] == 0.0
    assert vs["same_disp_coll_joint_acc"] == 0.0
    assert vs["ece_l_6"] is not None and abs(vs["ece_l_6"] - 0.9) < 1e-6
    assert vs["ece_l_ge_7"] is None and abs(vs["mean_latency_ms"] - 4.2) < 1e-6

    # P1-09: incomplete gold twin pair raises ContractError.
    with pytest.raises(ContractError):
        score_verification([{**v_gold[0], "twin_pair_id": "orphan"}], v_pred)

    # P1-10: mismatched Bootstrap IDs or clusters raise ContractError.
    with pytest.raises(ContractError):
        cluster_paired_bootstrap(
            [{"sample_id": "a", "canonical_env_hash": "A", "v": 1.0}],
            [{"sample_id": "a", "canonical_env_hash": "B", "v": 1.0}, {"sample_id": "x", "canonical_env_hash": "X", "v": 0.0}],
            lambda xs: sum(x["v"] for x in xs) / len(xs),
        )
    with pytest.raises(ContractError):
        score_plan_predictions(
            [{"sample_id": "g1", "task": t.to_dict(), "shortest_length": len(sp)}],
            [{"sample_id": "g1", "final_actions": sp}, {"sample_id": "extra", "final_actions": sp}],
        )

    # P1-11: empty/corrupted ledger missing V2 7.15h opening balance MUST raise ContractError!
    empty_l = tmp_path / "artifacts/v3/empty_ledger.jsonl"
    empty_l.parent.mkdir(parents=True, exist_ok=True)
    empty_l.write_text("", encoding="utf-8")
    with pytest.raises(ContractError):
        ComputeLedger(empty_l, project_root=tmp_path)

    good_l = ComputeLedger(tmp_path / "artifacts/v3/cost_ledger.jsonl", project_root=tmp_path)
    good_l.log(run_id="r1", phase="phase1", stage="e1", device_type="gpu_4060ti", wall_sec=360.0, gpu_hours=0.1)
    assert abs(good_l.summarize()["cumulative_project_gpu_hours"] - 7.25) < 1e-6
    # P1-R06: exact unrounded cap boundary (20.000001 rejected; 20.000000 rejected when require_headroom=True)!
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


def test_d4_invariance_affordance_and_pure_reverse_invert() -> None:
    base = (
        (0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0),
    )
    def rot90(g):
        return tuple(tuple(g[5 - r][c] for r in range(6)) for c in range(6))
    d4s, raws, cur = set(), set(), base
    for _ in range(4):
        for v in (cur, tuple(tuple(reversed(r)) for r in cur)):
            d4s.add(compute_d4_canonical_env_hash(v))
            raws.add(compute_raw_env_hash(v))
        cur = rot90(cur)
    assert len(d4s) == 1 and len(raws) == 8

    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None and execute(t, sp).valid
    with forbid_online_executor():
        with pytest.raises(ContractError):
            execute(t, sp)
    assert four_neighbor_affordance(t, sp)[0] == (AFFORDANCE_OUT, AFFORDANCE_FREE, AFFORDANCE_OUT, AFFORDANCE_FREE)
    assert all(sp[i] in optimal_action_sets(t, sp)[i] for i in range(len(sp)))
    rev_t, rev_p = invert_task_and_plan(t, sp)
    assert rev_p == reverse_invert_actions(sp) and execute(rev_t, rev_p).valid
    assert select_primary_model({"m1": {"sr_g": 0.7, "f1_v": 0.8, "sr_ctrl_e": 0.75}, "m2": {"sr_g": 0.8, "f1_v": 0.9, "sr_ctrl_e": 0.85}})["primary_run_id"] == "m2"
