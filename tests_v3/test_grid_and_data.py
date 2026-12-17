"""Offline unit tests for grid execution, D4 isolation, locks, and corruptions."""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from unittest import mock

import pytest

from tests_v3.conftest import ROOT, UPSTREAM_EXEC, make_d4_pool, sample_task6
from v3.data import (
    EXPLORE_SOURCE_FILE,
    RawTask,
    SealedTestAuthorization,
    _is_single_edit_reachable,
    _split_explore_d4_groups,
    acquire_sealed_test_lock,
    build_explore_v3_dataset,
    build_sealed_v3_test_splits,
    build_train_mother_pool,
    canonical_lock_path,
    collect_canonical_audit_cases,
    load_split,
    propose_double_error,
    read_jsonl,
    replay_edits,
    write_jsonl,
)
from v3.grid import (
    AFFORDANCE_FREE,
    AFFORDANCE_OUT,
    ContractError,
    TaskView,
    assert_v3_output_path,
    audit_upstream_parity,
    compute_d4_canonical_env_hash,
    compute_raw_env_hash,
    execute,
    forbid_online_executor,
    four_neighbor_affordance,
    invert_task_and_plan,
    min_turn_shortest_path,
    optimal_action_sets,
    reverse_invert_actions,
    sha256_canon,
    shortest_path,
)


def test_module_boundaries_stdlib_isolation_and_line_length() -> None:
    """Verify <=120 char line limit repo-wide, zero legacy imports, and pure-stdlib core (P2-01)."""
    prod_files = sorted((ROOT / "v3").glob("*.py")) + [ROOT / "run_v3.py"]
    all_py = prod_files + [ROOT / "reproduce.py"] + sorted((ROOT / "tests_v3").glob("*.py"))
    for fp in all_py:
        text = fp.read_text(encoding="utf-8")
        long_lines = [(i + 1, len(ln)) for i, ln in enumerate(text.splitlines()) if len(ln) > 120]
        assert not long_lines, f"Line >120 chars in {fp.name}: {long_lines[:5]}"
    for fp in prod_files:
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            else:
                mods = []
            for mod in mods:
                top = mod.split(".")[0]
                assert top not in ("src", "p6_core", "p6_models"), f"Legacy import {mod} in {fp}"
                if fp.name in ("grid.py", "data.py"):
                    assert top not in ("torch", "transformers", "numpy", "datasets", "accelerate"), (
                        f"3rd-party import {mod} in {fp}"
                    )


def test_d4_symmetry_invariance_executor_guard_and_path_inversion() -> None:
    """Verify 8-way D4 invariance, forbid_online_executor(), affordance labels, and path inversion."""
    base = (
        (0, 1, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0),
    )

    def _rot90(g: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(g[5 - r][c] for r in range(6)) for c in range(6))

    d4s, raws, cur = set(), set(), base
    for _ in range(4):
        for variant in (cur, tuple(tuple(reversed(r)) for r in cur)):
            d4s.add(compute_d4_canonical_env_hash(variant))
            raws.add(compute_raw_env_hash(variant))
        cur = _rot90(cur)
    assert len(d4s) == 1 and len(raws) == 8

    task = sample_task6()
    sp = shortest_path(task)
    assert sp is not None and execute(task, sp).valid
    with forbid_online_executor():
        with pytest.raises(ContractError):
            execute(task, sp)
    assert four_neighbor_affordance(task, sp)[0] == (
        AFFORDANCE_OUT,
        AFFORDANCE_FREE,
        AFFORDANCE_OUT,
        AFFORDANCE_FREE,
    )
    assert all(sp[i] in optimal_action_sets(task, sp)[i] for i in range(len(sp)))
    rev_t, rev_p = invert_task_and_plan(task, sp)
    assert rev_p == reverse_invert_actions(sp) and execute(rev_t, rev_p).valid


def test_prelock_zero_sealed_contact_and_output_path_guards(tmp_path: Path) -> None:
    """Explore build must only read training source; protected ledger/registry/paths reject writes (P0-01)."""
    captured_sources: list[str] = []

    def _fake_import(file_specs, **kwargs):
        captured_sources.extend(Path(p).name for p, _ in file_specs)
        raise RuntimeError("intercepted")

    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_import):
        with pytest.raises(RuntimeError, match="intercepted"):
            build_explore_v3_dataset(tmp_path, tmp_path / "artifacts/v3/data", project_root=tmp_path)
    assert captured_sources == [EXPLORE_SOURCE_FILE]

    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/runs/training_union_registry.jsonl", [], project_root=tmp_path)
    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/cost_ledger.jsonl", [], project_root=tmp_path)
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "configs/placeholder.json")
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "artifacts/runs/illegal.json")


def test_sealed_lock_forged_token_rejection_and_single_acquisition(tmp_path: Path) -> None:
    """Sealed splits require an authentic in-process O_CREAT|O_EXCL session token (P0-02)."""
    data_dir = tmp_path / "artifacts/v3/data"
    write_jsonl(data_dir / "test_id.jsonl", [{"sample_id": "x"}], project_root=tmp_path)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="explore", project_root=tmp_path)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=None, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=None, project_root=tmp_path)  # type: ignore[arg-type]

    lock_p = canonical_lock_path(tmp_path)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    forged_tok, forged_fm = "a" * 32, "b" * 64
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "session_token_sha256": sha256_canon(forged_tok),
                "freeze_manifest_sha256": forged_fm,
            }
        ),
        encoding="utf-8",
    )
    forged_auth = SealedTestAuthorization(lock_p, forged_tok, forged_fm)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=forged_auth, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=forged_auth, project_root=tmp_path)
    lock_p.unlink()

    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", {}, project_root=tmp_path)
    assert not lock_p.exists()

    valid_fm = {"primary_selection_sha256": "abc", "systems": [{"a": 1}, {"b": 2}, {"c": 3}]}
    auth = acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    assert len(load_split(data_dir, "test_id", mode="test_once", auth=auth, project_root=tmp_path)) == 1


def test_edit_replay_anchor_validation_and_minturn_tiebreak() -> None:
    """Verify 1-based edit anchor bounds, adjacent_swap replay, and deterministic min-turn tiebreak (P0-04/P2-02)."""
    base = ["down", "down", "right", "right"]
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "delete", "anchor": 0}])
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "insert", "anchor": 99, "new_token": "right"}])
    assert replay_edits(base, [{"edit_type": "adjacent_swap", "anchor": 2}]) == ["down", "right", "down", "right"]

    empty6 = TaskView(6, 6, tuple((0,) * 6 for _ in range(6)), start=(2, 0), goal=(0, 1))
    assert min_turn_shortest_path(empty6) == ["up", "up", "right"]


def test_mother_pool_strict_rf_quotas_and_d4_explore_split() -> None:
    """Mother pool enforces strict RF stratum quotas; D4 splitter matches requested group counts (P1-01)."""
    with pytest.raises(ContractError):
        build_train_mother_pool([])
    t0 = sample_task6()
    sp0 = shortest_path(t0)
    assert sp0 is not None
    no_detour = [RawTask(f"t_{i}", f"r_{i}", f"d_{i}", t0, tuple(sp0), len(sp0), 3, "rf_valid") for i in range(40)]
    q1 = {"collision": 1, "goal_not_reached": 1, "out_of_bounds": 1, "illegal_action": 1}
    with pytest.raises(ContractError, match="RF stratum"):
        build_train_mother_pool(
            no_detour,
            n_g=10,
            n_r=4,
            n_v_opt=2,
            n_v_nonopt=2,
            n_swap_twins=0,
            n_sub_twins=0,
            v_inv_quotas=q1,
            r_quotas=q1,
        )

    by_d4_fake = {
        f"h_{i:02d}": [RawTask(f"t{i}", f"r{i}", f"h_{i:02d}", t0, tuple(sp0), len(sp0), 3, "rf_valid")]
        for i in range(30)
    }
    sp_d4 = _split_explore_d4_groups(by_d4_fake, dev_groups=8, sealed_reserve_groups=2, seed=42)
    assert len(sp_d4["dev"]) == 8 and len(sp_d4["sealed_reserve"]) == 2 and len(sp_d4["train"]) == 20


def test_double_error_non_degeneracy_against_designated_reference() -> None:
    """Double-error proposals must never collapse to a single edit from the designated reference (Gate 3 P1-01)."""
    base8 = ["down", "down", "down", "down", "left", "left", "left", "left"]
    assert _is_single_edit_reachable(base8, ["down", "down"]) is True
    assert _is_single_edit_reachable(base8, ["down", "up", "down", "left", "left", "left"]) is False

    t6 = sample_task6()
    sp6 = shortest_path(t6)
    assert sp6 is not None
    rng = random.Random(123)
    checked = 0
    for i in range(60):
        for rsn in ("collision", "goal_not_reached", "out_of_bounds", "illegal_action"):
            prop = propose_double_error(t6, sp6, rsn, rng, i)
            if prop is not None:
                assert not _is_single_edit_reachable(sp6, prop[0])
                checked += 1
    assert checked >= 20


def test_explore_build_aborts_cleanly_on_upstream_parity_failure(tmp_path: Path) -> None:
    """Upstream parity failure must abort before writing train.jsonl or train_budget_manifest.json (Reaudit)."""
    out_d = tmp_path / "artifacts/v3/data_fail"
    with (
        mock.patch("v3.data.import_ppnl_files", return_value=({"h": []}, {})),
        mock.patch("v3.data._split_explore_d4_groups", return_value={"train": ["h"], "dev": [], "sealed_reserve": []}),
        mock.patch("v3.data.build_train_mother_pool", return_value=[]),
        mock.patch("v3.data.build_eval_split", return_value=[]),
        mock.patch("v3.data.audit_upstream_parity", side_effect=ContractError("parity fail")),
    ):
        with pytest.raises(ContractError, match="parity fail"):
            build_explore_v3_dataset(tmp_path, out_d, upstream_executor_path="fake.py", project_root=tmp_path)
    assert not (out_d / "train.jsonl").exists() and not (out_d / "train_budget_manifest.json").exists()


def test_sealed_split_builder_fault_isolation_and_greedy_capacity_balance(tmp_path: Path) -> None:
    """Verify odd D4 split balance, dense overlap exclusion, optional 7x7 isolation, and skewed greedy split."""
    data_dir = tmp_path / "artifacts/v3/data"
    data_dir.mkdir(parents=True)
    obs_19 = {
        (2, 6), (3, 4), (3, 5), (3, 6), (4, 3), (4, 4), (4, 5), (4, 6),
        (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6),
    }
    cells_19 = tuple(tuple(1 if (r, c) in obs_19 else 0 for c in range(7)) for r in range(7))
    t7_19 = TaskView(7, 7, cells_19, (0, 0), (0, 6))
    tiny_7x7 = {"only_one": [RawTask("t7_0", "r7", "only_one", t7_19, ("right",) * 6, 6, 19, "rf_valid")]}

    pool_all = make_d4_pool(115, 777)
    all_keys = list(pool_all.keys())
    tr_keys, dv_keys = all_keys[:10], all_keys[10:16]
    unseen_99 = {k: pool_all[k] for k in all_keys[16:115]}
    assert len(unseen_99) == 99
    dense_pool = make_d4_pool(30, 888, obs_lo=6, obs_hi=8)
    dense_pool[all_keys[16]] = pool_all[all_keys[16]]

    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"d4_splits": {"train": tr_keys, "dev": dv_keys, "sealed_reserve": all_keys[16:26]}}),
        encoding="utf-8",
    )
    fm_dummy = tmp_path / "artifacts/v3/fm.json"
    fm_pay = {"primary_selection_sha256": "x", "systems": [1, 2, 3]}
    fm_dummy.write_text(json.dumps(fm_pay), encoding="utf-8")
    auth = acquire_sealed_test_lock(fm_dummy, fm_pay, project_root=tmp_path)

    def _fake_import(specs, *, grid_size, min_len=3):
        if grid_size == 7:
            return tiny_7x7, {"n": 1}
        if any(sn == "dense" for _, sn in specs):
            return dense_pool, {"n": len(dense_pool)}
        return unseen_99, {"n": len(unseen_99)}

    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_import):
        meta = build_sealed_v3_test_splits(tmp_path, data_dir, auth, seed=42, project_root=tmp_path)
    assert meta["split_status"]["test_id"]["status"] == "ok"
    assert meta["split_status"]["test_ood"]["status"] == "ok"
    assert meta["split_status"]["test_dense"]["status"] == "ok"
    assert meta["split_status"]["test_dense"]["excluded_overlap_d4_count"] == 1
    assert meta["split_status"]["test_7x7"]["status"] == "unavailable"
    ood_rows = read_jsonl(data_dir / "test_ood.jsonl")
    assert len(ood_rows) == 200
    for r in ood_rows:
        if r["task_type"] in ("verify", "repair") and r.get("exec_result", {}).get("valid") is False:
            assert not _is_single_edit_reachable(r["reference_actions"], r["candidate_actions"])

    g3 = make_d4_pool(3, 999, tasks_per_g=60, obs_lo=3, obs_hi=5)
    k3 = list(g3.keys())
    skewed_3 = {k3[0]: g3[k3[0]][:60], k3[1]: g3[k3[1]][:59], k3[2]: g3[k3[2]][:1]}

    def _fake_imp_skew(specs, *, grid_size, min_len=3):
        if grid_size == 7:
            return tiny_7x7, {"n": 1}
        if any(sn == "dense" for _, sn in specs):
            return dense_pool, {"n": len(dense_pool)}
        return skewed_3, {"n": 3}

    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_imp_skew):
        meta_sk = build_sealed_v3_test_splits(tmp_path, data_dir, auth, seed=42, project_root=tmp_path)
    assert meta_sk["split_status"]["test_id"]["rows"] == 200
    assert meta_sk["split_status"]["test_ood"]["rows"] == 200


def test_upstream_executor_canonical_parity_if_present() -> None:
    """When pinned upstream executor exists, verify canonical return-code parity and illegal extension count."""
    if not UPSTREAM_EXEC.is_file():
        pytest.skip("Upstream PPNL executor cache not present")
    task = sample_task6()
    sp = shortest_path(task)
    assert sp is not None
    cases = collect_canonical_audit_cases(
        [
            {"task": task.to_dict(), "reference_actions": sp, "candidate_actions": ["right", "down"]},
            {"task": task.to_dict(), "reference_actions": sp, "candidate_actions": ["jump"]},
        ]
    )
    rep = audit_upstream_parity(cases, UPSTREAM_EXEC)
    assert rep["checked_canonical"] == 3 and rep["non_canonical_illegal_extensions"] == 1
