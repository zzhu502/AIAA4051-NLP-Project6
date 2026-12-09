"""Offline contract & boundary tests for `p6_core` (executor, data, parser, scorer, ledger)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from p6_core import (
    ALLOWED_SPLITS_BY_MODE,
    ContractError,
    CostLedger,
    CostRecord,
    ScoringError,
    SplitQuota,
    assert_safe_output_path,
    audit_dataset,
    build_executor_feedback,
    build_standard_dataset,
    check_parity_batch,
    classify_rf_stratum,
    compute_env_hash,
    compute_k1_to_k2_transitions,
    compute_task_hash,
    execute,
    extract_self_feedback,
    forbid_online_executor,
    format_interleaved_plan_target,
    format_stcot_target,
    load_split_bundle,
    paired_cluster_bootstrap_ci,
    paired_cluster_bootstrap_macro_f1_ci,
    parse_cot_verdict,
    parse_interleaved_plan,
    propose_adjacent_swap_collision,
    propose_double_error,
    propose_single_error,
    random_shortest_path,
    replay_edits,
    row_first_manhattan,
    score_routes,
    select_coord_null_sample_ids,
    select_primary_model,
    shortest_path,
    validate_double_edit_anchors,
)

from conftest import make_synthetic_pool, make_task_view


def test_core_zero_third_party_imports() -> None:
    """`p6_core` must remain 100% pure Python stdlib with zero torch/transformers/numpy imports."""
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    code = (
        "import sys, p6_core; "
        "bad = [m for m in ('torch','transformers','datasets','accelerate','numpy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports in p6_core: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_executor_1based_reasons_and_guard() -> None:
    # 0-based grid coords (0..5), 1-based action step indexing (1..L)
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(1, 1))
    # Collision at step 1
    r_col = execute(tv, ["right", "down"])
    assert not r_col.valid and not r_col.feasible
    assert r_col.reason == "collision" and r_col.step == 1
    assert r_col.last_safe_position == (0, 0) and r_col.attempted_position == (0, 1)

    # Out of bounds at step 1
    r_oob = execute(tv, ["up"])
    assert r_oob.reason == "out_of_bounds" and r_oob.step == 1
    assert r_oob.attempted_position == (-1, 0)

    # Illegal action & empty action sequence
    r_ill = execute(tv, ["down", "jump"])
    assert r_ill.reason == "illegal_action" and r_ill.step == 2
    r_empty = execute(tv, [])
    assert r_empty.reason == "goal_not_reached" and r_empty.step == 1 and r_empty.completed_steps == 0 and r_empty.feasible

    # Goal not reached (feasible but invalid; END step is len(actions)+1 = 2)
    r_gnr = execute(tv, ["down"])
    assert not r_gnr.valid and r_gnr.feasible
    assert r_gnr.reason == "goal_not_reached" and r_gnr.step == 2 and r_gnr.completed_steps == 1

    # Valid optimal route
    r_ok = execute(tv, ["down", "right"])
    assert r_ok.valid and r_ok.feasible and r_ok.reason is None

    # Anti-leakage guard blocks execute() inside block and cleanly restores afterwards
    with pytest.raises(ContractError):
        with forbid_online_executor("test guard"):
            execute(tv, ["down", "right"])
    assert execute(tv, ["down", "right"]).valid


def test_random_shortest_path_and_rf_strata() -> None:
    # 1) RF valid: open grid (0,0) -> (2,2)
    tv_open = make_task_view(obstacles=((5, 5),), start=(0, 0), goal=(2, 2))
    assert classify_rf_stratum(tv_open) == "rf_valid"
    sp_bfs = shortest_path(tv_open)
    assert sp_bfs is not None
    # Random shortest paths must be valid, exact shortest length, deterministic, and varied across seeds
    seen = set()
    for sd in range(1, 20):
        rp1 = random_shortest_path(tv_open, rng=random.Random(sd))
        rp2 = random_shortest_path(tv_open, rng=random.Random(sd))
        assert rp1 == rp2
        assert rp1 is not None and len(rp1) == len(sp_bfs)
        assert execute(tv_open, rp1).valid
        seen.add(tuple(rp1))
    assert len(seen) >= 2

    # 2) RF fail reorder: obstacle at (1,0) blocks row-first down-down-right-right,
    #    but col-first right-right-down-down has exact Manhattan length!
    tv_reord = make_task_view(obstacles=((1, 0),), start=(0, 0), goal=(2, 2))
    assert not execute(tv_reord, row_first_manhattan(tv_reord)).valid
    assert classify_rf_stratum(tv_reord) == "rf_fail_reorder"

    # 3) RF fail detour: wall blocking row 1 cols 0..2 forces going around via col 3 (len > Manhattan)
    tv_detour = make_task_view(obstacles=((1, 0), (1, 1), (1, 2)), start=(0, 0), goal=(2, 1))
    assert classify_rf_stratum(tv_detour) == "rf_fail_detour"


def test_layer1_and_layer2_upstream_executor_parity() -> None:
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(1, 1))
    cases = [
        (tv, ["down", "right"]),       # valid
        (tv, ["right", "down"]),       # collision
        (tv, ["up"]),                  # out_of_bounds
        (tv, ["down"]),                # goal_not_reached
        (tv, ["down", "jump", "right"]),  # non-canonical: upstream skips 'jump' & reaches goal (1), strict fails (0)
    ]
    res1 = check_parity_batch(cases, executor_path=None, require_real_file=False)
    assert res1["canonical_checked"] == 4
    assert res1["non_canonical_checked"] == 1
    assert res1["non_canonical_divergence_count"] == 1

    exec_path = Path(
        os.environ.get(
            "PPNL_EXECUTOR_PATH",
            ".cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py",
        )
    )
    assert exec_path.is_file(), f"Missing pinned official PPNL executor at {exec_path}"
    res2 = check_parity_batch(cases, executor_path=exec_path, require_real_file=True)
    assert res2["canonical_checked"] == 4
    assert res2["non_canonical_divergence_count"] == 1
    assert res2["layer"] == "layer2_real_file_ast" and isinstance(res2["executor_sha256"], str)


def test_single_double_edits_and_adjacent_swap() -> None:
    tv = make_task_view(obstacles=((1, 1), (1, 2), (3, 3)), start=(0, 0), goal=(4, 4))
    ref = shortest_path(tv)
    assert ref is not None and len(ref) >= 6

    # Single edits across edit types (try multiple seeds to find matching reason)
    for et, reason in (("substitute", "illegal_action"), ("delete", "goal_not_reached"), ("insert", "illegal_action"), ("truncate", "goal_not_reached")):
        found = False
        for sd in range(1, 50):
            cand, ex, edits, _rej = propose_single_error(
                tv, ref, requested_reason=reason, requested_edit_type=et,
                rng=random.Random(sd), proposal_seed=sd, edit_id=f"e_{et}",
            )
            if cand is not None:
                assert ex is not None and not ex.valid and ex.reason == reason
                assert edits is not None and replay_edits(ref, edits)[0] == cand
                found = True
                break
        assert found, f"Could not generate single edit ({et}, {reason})"

    # Double edits: enforce |a1 - a2| >= 2, at most one truncate, solo_execution checks
    pair_found = False
    for sd in range(1, 100):
        cand, ex, edits, _rej = propose_double_error(
            tv, ref, requested_reason="goal_not_reached",
            edit_type_a="delete", edit_type_b="truncate",
            rng=random.Random(sd), proposal_seed=sd, edit_id_a="ea", edit_id_b="eb",
        )
        if cand is not None:
            assert ex is not None and not ex.valid and edits is not None and len(edits) == 2
            validate_double_edit_anchors(edits)
            assert replay_edits(ref, edits)[0] == cand
            assert all(op.solo_execution is not None and not op.solo_execution["valid"] for op in edits)
            pair_found = True
            break
    assert pair_found

    # Adjacent-swap collision negative: obstacle at (0, 1), route starts down -> right
    tv_sw = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(2, 2))
    ref_sw = ["down", "right", "down", "right"]
    assert execute(tv_sw, ref_sw).valid
    sw = propose_adjacent_swap_collision(tv_sw, ref_sw, rng=random.Random(1))
    assert sw is not None
    sw_cand, sw_exec, sw_meta = sw
    assert sw_cand == ["right", "down", "down", "right"]
    assert not sw_exec.valid and sw_exec.reason == "collision" and sw_exec.step == 1
    assert sorted(sw_cand) == sorted(ref_sw) and sw_meta["method"] == "adjacent_swap"


def test_dataset_mother_pool_b3_isolation_whitelist_and_audit(tmp_path: Path) -> None:
    envs, tasks = make_synthetic_pool(48, seed=2026, tasks_per_env=10)
    quotas = {
        "train": SplitQuota(None, 60, 40, 40, (20, 20, 20, 20), (32, 32, 32, 32), False, False, True),
        "dev": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_id": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_ood": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), True, True, False),
    }
    inner_quota = SplitQuota(6, 6, 2, 2, (1, 1, 1, 1), (2, 2, 2, 2), False, False, False)

    out1 = tmp_path / "ds1"
    m1 = build_standard_dataset(
        envs_by_hash=envs,
        tasks_by_env_hash=tasks,
        output_dir=out1,
        dataset_version="test-v1",
        base_seed=405106,
        quotas=quotas,
        inner_val_quota=inner_quota,
        randomize_shortest_path=True,
    )
    assert m1["b3_bin_ratio_source"] == "train_sub_unique_task_pool"
    assert m1["sealed_dense_spec"]["opened"] is False

    audit = audit_dataset(out1, allowed_splits=("train", "train_sub", "inner_val", "dev", "test_id", "test_ood"))
    assert audit["audit_passed"] is True

    # P1 #4: randomize_shortest_path=True MUST ONLY affect train splits, NEVER dev/test_id/test_ood!
    for ev_sp in ("dev", "test_id", "test_ood"):
        eb = load_split_bundle(out1, ev_sp, include_private_targets=True)
        assert eb.targets_by_id is not None
        for srow in eb.samples_by_task["generate"]:
            tv = eb.tasks_by_hash[srow["task_hash"]]
            assert eb.targets_by_id[srow["sample_id"]]["reference_actions"] == shortest_path(tv)

    # Direct call to _build_one_split with randomize_shortest_path=True on eval quota MUST raise ContractError
    from p6_core.data import _build_one_split
    with pytest.raises(ContractError):
        _build_one_split(
            split="dev", env_hashes_in_split=list(envs.keys())[:6], envs_by_hash=envs,
            tasks_by_env_hash=tasks, quota=quotas["dev"], target_bin_ratios={"3-4": 0.4, "5-6": 0.4, "7+": 0.2},
            dataset_version="t", base_seed=1, randomize_shortest_path=True,
        )

    # P1 #5: restricted-split audit MUST work strictly from perturbations/{split}.jsonl without global file!
    (out1 / "perturbations.jsonl").unlink()
    audit_restricted = audit_dataset(out1, allowed_splits=("train_sub", "inner_val"))
    assert audit_restricted["audit_passed"] is True

    budget = json.loads((out1 / "training_budget_manifest.json").read_text(encoding="utf-8"))
    assert budget["train_sub_inner_val_env_overlap"] == 0
    assert budget["inner_val_is_strict_subset_of_mother"] is True
    assert budget["train_sub_is_strict_subset_of_mother"] is True
    assert budget["unique_training_records_union"] == budget["arm_counts"]["standard_mother"]
    assert budget["train_sub_env_count"] == 24
    assert budget["inner_val_env_count"] == 6

    with pytest.raises(ContractError):
        load_split_bundle(out1, "dev", allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"])
    with pytest.raises(ContractError):
        load_split_bundle(out1, "test_id", allowed_splits=ALLOWED_SPLITS_BY_MODE["dev"])
    b_sub = load_split_bundle(out1, "train_sub", allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"])
    assert len(b_sub.envs_by_hash) == 24

    # B3 invariance proof: perturbing dev/test tasks MUST leave target_length_bin_ratios identical!
    train_env_hashes = set(load_split_bundle(out1, "train").envs_by_hash.keys())
    tasks_perturbed = dict(tasks)
    for eh, recs in tasks.items():
        if eh not in train_env_hashes:
            tasks_perturbed[eh] = list(reversed(recs))
    out2 = tmp_path / "ds2"
    m2 = build_standard_dataset(
        envs_by_hash=envs,
        tasks_by_env_hash=tasks_perturbed,
        output_dir=out2,
        dataset_version="test-v1",
        base_seed=405106,
        quotas=quotas,
        inner_val_quota=inner_quota,
        randomize_shortest_path=True,
    )
    assert m2["target_length_bin_ratios"] == m1["target_length_bin_ratios"]

    # Cross-profile content-fingerprint budget audit
    from p6_core import compute_cross_profile_budget_audit
    cp = compute_cross_profile_budget_audit({"ds1": out1, "ds2": out2}, split="train_sub")
    assert cp["per_arm"]["ds1"]["within_4000_cap"] is True
    assert cp["project_wide_union_unique_content"] >= cp["per_arm"]["ds1"]["unique_content_fingerprints"]

    for bad_dir in ("artifacts/formal/foo", "artifacts/practice/bar", "logs/baz"):
        with pytest.raises(ContractError):
            assert_safe_output_path(bad_dir)


def test_stcot_gates_coord_null_and_3field_sync() -> None:
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(1, 1))
    cand = ["right", "down"]
    ex = execute(tv, cand)

    gold_cot = format_stcot_target(ex, style="indexed")
    with forbid_online_executor("ST-CoT parsing & feedback must never call executor"):
        parsed = parse_cot_verdict(gold_cot, len(cand), style="indexed", public_start=tv.start, candidate_actions=cand)
        assert parsed.parse_ok and parsed.strict_parse_ok and parsed.trace_verdict_consistent
        fb_state = extract_self_feedback(parsed, cand, format_name="state", public_goal=tv.goal, include_delta_to_goal=True)
        assert fb_state.coords_usable is True
        assert fb_state.last_safe_position == (0, 0)
        assert fb_state.attempted_position == (0, 1)
        assert fb_state.delta_to_goal == (1, 1)

        # Gate 2 failure (tampered coordinate transition) -> synced 3-field null!
        bad_cot = gold_cot.replace("1:0,1!", "1:4,4!")
        parsed_bad = parse_cot_verdict(bad_cot, len(cand), style="indexed", public_start=tv.start, candidate_actions=cand)
        assert not parsed_bad.trace_verdict_consistent
        fb_fallback = extract_self_feedback(
            parsed_bad, cand, format_name="state", public_goal=tv.goal, include_delta_to_goal=True
        )
        assert fb_fallback.coords_usable is False
        assert fb_fallback.last_safe_position is None
        assert fb_fallback.attempted_position is None
        assert fb_fallback.delta_to_goal is None

    # Executor state_null MUST also sync-null all 3 fields
    fb_null = build_executor_feedback(ex, format_name="state_null", public_goal=tv.goal, include_delta_to_goal=True)
    assert fb_null.last_safe_position is None
    assert fb_null.attempted_position is None
    assert fb_null.delta_to_goal is None

    ip_txt = format_interleaved_plan_target(tv.start, ["down", "right"], goal=tv.goal)
    acts, trace_ok = parse_interleaved_plan(ip_txt)
    assert acts == ["down", "right"] and trace_ok is True

    reason_by_id = {
        f"rep_{i:03d}": ("collision", "out_of_bounds", "illegal_action", "goal_not_reached")[i % 4]
        for i in range(100)
    }
    s1 = select_coord_null_sample_ids(reason_by_id, ratio=0.15, base_seed=405106)
    s2 = select_coord_null_sample_ids(reason_by_id, ratio=0.15, base_seed=405106)
    assert s1 == s2 and len(s1) == 15


def test_scorer_alignment_bootstrap_and_unrounded_primary_selection() -> None:
    tv1 = make_task_view(obstacles=((1, 0),), start=(0, 0), goal=(2, 2))  # rf_fail_reorder
    tv2 = make_task_view(obstacles=((5, 5),), start=(0, 0), goal=(1, 1))  # rf_valid
    eh1 = compute_env_hash(6, 6, tv1.cells)
    th1 = compute_task_hash(eh1, tv1.start, tv1.goal)
    eh2 = compute_env_hash(6, 6, tv2.cells)
    th2 = compute_task_hash(eh2, tv2.start, tv2.goal)
    t_lookup = {th1: tv1, th2: tv2}
    manifest = [
        {"sample_id": "g_001", "env_hash": eh1, "task_hash": th1},
        {"sample_id": "g_002", "env_hash": eh2, "task_hash": th2},
    ]
    targets = {
        "g_001": {"shortest_length": 4, "reference_actions": ["right", "right", "down", "down"]},
        "g_002": {"shortest_length": 2, "reference_actions": ["down", "right"]},
    }

    preds_missing = [
        {"sample_id": "g_002", "status": "ok", "final_actions": ["down", "right"], "final_execution": execute(tv2, ["down", "right"]).to_dict()}
    ]
    sc = score_routes(manifest, preds_missing, targets, task_lookup=t_lookup, expected_denominator=2)
    assert sc["n_total"] == 2 and sc["n_success"] == 1 and sc["n_inference_error"] == 1
    assert "rf_fail_reorder" in sc["by_rf_stratum"] and "rf_valid" in sc["by_rf_stratum"]

    with pytest.raises(ScoringError):
        score_routes(manifest, preds_missing + preds_missing, targets)
    with pytest.raises(ScoringError):
        score_routes(manifest, preds_missing + [{"sample_id": "extra_999", "status": "ok"}], targets)

    tr_ok = compute_k1_to_k2_transitions({"a": True, "b": False}, {"a": True, "b": True}, condition="E_cpat")
    assert tr_ok["n_rescued"] == 1 and tr_ok["n_regressed"] == 0
    with pytest.raises(ContractError):
        compute_k1_to_k2_transitions({"a": True, "b": False}, {"a": False, "b": True}, condition="E_cpat")

    env_map = {"s1": "e1", "s2": "e1", "s3": "e2", "s4": "e2"}
    ci = paired_cluster_bootstrap_ci(
        {"s1": 1.0, "s2": 1.0, "s3": 1.0, "s4": 0.0},
        {"s1": 0.0, "s2": 1.0, "s3": 0.0, "s4": 0.0},
        env_map,
        n_resamples=200,
    )
    assert ci["point_diff"] == pytest.approx(0.5)
    ci_f1 = paired_cluster_bootstrap_macro_f1_ci(
        {"s1": ("valid", "valid"), "s2": ("invalid", "invalid"), "s3": ("valid", "valid"), "s4": ("invalid", "invalid")},
        {"s1": ("valid", "valid"), "s2": ("invalid", "valid"), "s3": ("valid", "valid"), "s4": ("invalid", "invalid")},
        env_map,
        n_resamples=200,
    )
    assert ci_f1["point_diff"] > 0.0

    # CRITICAL REGRESSION: unrounded primary selection must pick genuinely higher float even if 6-decimal displays match!
    cands = [
        {"model_key": "small_m", "model_id": "m/s", "n_params": 77_000_000, "gen_sr": 0.7000001, "verify_macro_f1": 0.7000001, "ctrl_repair_e_sr": 0.7000001},
        {"model_key": "large_m", "model_id": "m/l", "n_params": 248_000_000, "gen_sr": 0.7000004, "verify_macro_f1": 0.7000004, "ctrl_repair_e_sr": 0.7000004},
    ]
    sel = select_primary_model(cands, dataset_version="t", data_manifest_sha256="abc")
    assert sel["primary_model_key"] == "large_m"
    assert sel["ranked_candidates"][0]["score_dev_display"] == sel["ranked_candidates"][1]["score_dev_display"]

    # Exact unrounded tie breaks by smallest n_params, then lexicographic model_key
    cands_tie = [
        {"model_key": "b_model", "model_id": "m/b", "n_params": 100, "gen_sr": 0.75, "verify_macro_f1": 0.75, "ctrl_repair_e_sr": 0.75},
        {"model_key": "a_model", "model_id": "m/a", "n_params": 100, "gen_sr": 0.75, "verify_macro_f1": 0.75, "ctrl_repair_e_sr": 0.75},
        {"model_key": "c_big", "model_id": "m/c", "n_params": 200, "gen_sr": 0.75, "verify_macro_f1": 0.75, "ctrl_repair_e_sr": 0.75},
    ]
    sel_tie = select_primary_model(cands_tie, dataset_version="t", data_manifest_sha256="abc")
    assert sel_tie["primary_model_key"] == "a_model"


def test_cost_ledger_dual_accounting(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "cost_ledger.jsonl")
    ledger.add(
        CostRecord(
            call_id="c1", device_bucket="gpu_4060ti", phase="eval", condition="G",
            sample_id="g_1", input_tokens=100, output_tokens=10, wall_ms=50.0, model_calls=1,
            peak_vram_allocated_mb=512.0, peak_vram_reserved_mb=768.0,
        )
    )
    ledger.add(
        CostRecord(
            call_id="c2", device_bucket="gpu_4060ti", phase="eval", condition="E_cpat",
            sample_id="g_1", cache_hit=True, shared_source_condition="G",
            input_tokens=100, output_tokens=10, wall_ms=50.0, model_calls=1,
        )
    )
    ledger.add(
        CostRecord(
            call_id="c3", device_bucket="gpu_4060ti", phase="pilot_decode", condition="m0",
            input_tokens=200, output_tokens=20, wall_ms=100.0, model_calls=4,
            peak_vram_allocated_mb=600.0, peak_vram_reserved_mb=900.0,
        )
    )
    s = ledger.summarize()
    gpu = s["by_device_bucket"]["gpu_4060ti"]
    assert gpu["actual_spend"]["model_calls"] == 5
    assert gpu["standalone_equivalent_spend"]["model_calls"] == 6
    assert gpu["actual_spend"]["wall_seconds"] == pytest.approx(0.15)
    assert gpu["standalone_equivalent_spend"]["wall_seconds"] == pytest.approx(0.20)
    assert gpu["actual_spend"]["peak_vram_allocated_mb"] == 600.0
    assert gpu["actual_spend"]["peak_vram_reserved_mb"] == 900.0
    assert "pilot_decode" in s["by_phase"]


def test_min_turn_shortest_path_contracts() -> None:
    """Min-Turn BFS must return exact shortest paths with strictly minimal turns and reproducible tie-breaking."""
    import random
    from p6_core import min_turn_shortest_path, random_shortest_path, shortest_path

    def n_turns(acts: list[str]) -> int:
        return sum(1 for i in range(len(acts) - 1) if acts[i] != acts[i + 1])

    # 1) Open 4x4 diagonal: only the two 1-turn L-shapes are optimal; both appear across seeds, never zigzags
    tv_open = make_task_view(obstacles=(), start=(0, 0), goal=(3, 3))
    seen = set()
    for sd in range(40):
        p = min_turn_shortest_path(tv_open, random.Random(sd))
        assert p is not None and len(p) == 6 and execute(tv_open, p).valid
        assert n_turns(p) == 1
        seen.add(tuple(p))
    assert seen == {
        ("down", "down", "down", "right", "right", "right"),
        ("right", "right", "right", "down", "down", "down"),
    }

    # 2) RF-fail reorder grid where Row-First is blocked at (1,0), Col-First is 1-turn obstacle-free
    tv_reord = make_task_view(obstacles=((1, 0),), start=(0, 0), goal=(2, 2))
    for sd in range(20):
        p = min_turn_shortest_path(tv_reord, random.Random(sd))
        assert p == ["right", "right", "down", "down"]

    # 3) Detour grid: exact shortest length, valid, and turns <= every random_shortest_path sample
    tv_det = make_task_view(obstacles=((0, 1), (1, 1), (2, 1)), start=(0, 0), goal=(0, 2))
    sp = shortest_path(tv_det)
    assert sp is not None
    mt = min_turn_shortest_path(tv_det, random.Random(7))
    assert mt is not None and len(mt) == len(sp) and execute(tv_det, mt).valid
    assert mt == min_turn_shortest_path(tv_det, random.Random(7))  # deterministic
    for sd in range(30):
        rp = random_shortest_path(tv_det, random.Random(sd))
        assert rp is not None and n_turns(mt) <= n_turns(rp)

    # 4) Trivial start==goal and unreachable cases
    assert min_turn_shortest_path(make_task_view(obstacles=(), start=(2, 2), goal=(2, 2)), random.Random(0)) == []
    assert min_turn_shortest_path(make_task_view(obstacles=((0, 1), (1, 0)), start=(0, 0), goal=(2, 2)), random.Random(0)) is None

