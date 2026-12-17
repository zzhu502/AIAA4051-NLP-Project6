# 用小地图和模拟数据检查基础规则，包括路线怎么判错、数据集怎么隔离、成绩和算力怎么算。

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


# 构造一张固定的小地图。下面的测试可以手工推断路线结果，不依赖正式测试数据。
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


# 读源码检查模块边界。网格、数据和评分模块应当可以在没有深度学习库时独立工作。
def test_zero_v2_imports_stdlib_isolation_and_max_120_line_length() -> None:
    prod_files = sorted((ROOT / "v3").glob("*.py")) + [ROOT / "run_v3.py"]
    for fp in prod_files:
        text = fp.read_text(encoding="utf-8")
        long_lines = [(i + 1, len(ln)) for i, ln in enumerate(text.splitlines()) if len(ln) > 120]
        assert not long_lines, f"P2-01 line >120 chars in {fp}: {long_lines[:5]}"
        # 从语法树提取真正的 import 语句，避免把注释或普通字符串里出现的库名误当成依赖。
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


# 测试集访问检查全部在临时项目里进行。下面的 pytest.raises 表示只有按预期拒绝操作才算测试通过。
def test_p0_01_and_p0_02_prelock_zero_sealed_contact_and_real_lock_auth(tmp_path: Path) -> None:
    captured_sources = []
    # 用一个替身拦下原始数据导入，记录准备读哪些文件。检查开发阶段只会请求训练来源。
    def _fake_import(file_specs, **kwargs):
        captured_sources.extend(Path(p).name for p, _ in file_specs)
        raise RuntimeError("intercepted")
    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_import):
        with pytest.raises(RuntimeError, match="intercepted"):
            build_explore_v3_dataset(tmp_path, tmp_path / "artifacts/v3/data", project_root=tmp_path)
    assert captured_sources == [EXPLORE_SOURCE_FILE]

    data_dir = tmp_path / "artifacts/v3/data"
    write_jsonl(data_dir / "test_id.jsonl", [{"sample_id": "x"}], project_root=tmp_path)
    # 尝试用缺失或错误的凭据访问测试集，确认知道路径也不能直接通过加载入口。
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="explore", project_root=tmp_path)
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=None, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=None, project_root=tmp_path)  # type: ignore[arg-type]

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
    # 即便磁盘内容与手工构造的凭据一致，当前会话没有正式签发记录也必须拒绝。
    with pytest.raises(ContractError):
        load_split(data_dir, "test_id", mode="test_once", auth=forged_auth, project_root=tmp_path)
    with pytest.raises(ContractError):
        build_sealed_v3_test_splits(tmp_path, data_dir, auth=forged_auth, project_root=tmp_path)
    lock_p.unlink()

    # 空的冻结清单应在创建锁之前就被拒绝，避免白白用掉一次开箱机会。
    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", {}, project_root=tmp_path)
    assert not lock_p.exists()

    valid_fm = {"primary_selection_sha256": "abc", "systems": [{"a": 1}, {"b": 2}, {"c": 3}]}
    auth = acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    # 再次申请同一把锁应失败。第一次申请得到的凭据仍可用于读取测试用的模拟样本。
    with pytest.raises(ContractError):
        acquire_sealed_test_lock("fm.json", valid_fm, project_root=tmp_path)
    assert len(load_split(data_dir, "test_id", mode="test_once", auth=auth, project_root=tmp_path)) == 1

    # 通用 JSONL 写入函数不能覆盖专门维护的训练登记和算力账本。
    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/runs/training_union_registry.jsonl", [], project_root=tmp_path)
    with pytest.raises(ContractError):
        write_jsonl(tmp_path / "artifacts/v3/cost_ledger.jsonl", [], project_root=tmp_path)

    # 写文件必须留在允许的产物目录内，配置文件等其他位置受到保护。
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "configs/placeholder.json")
    with pytest.raises(ContractError):
        assert_v3_output_path(ROOT / "artifacts/runs/illegal.json")


# 用一个很小的训练母池，检查重复用题、修改题目和超预算时登记程序会怎么处理。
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

    r1 = audit_and_register_training_run("r1", rows[:2], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    r2 = audit_and_register_training_run("r2", rows[1:3], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    # 两次运行各用两题，其中一题重叠，所以总共只使用了三道不同的题。
    assert r1["cumulative_union_count"] == 2 and r2["cumulative_union_count"] == 3
    # 同一轮训练在子集里重复登记同一道题要被拦下。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_dup", [rows[0], rows[0]], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    # 冻结母池以外的题目不能混进当前训练子集。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_out", [rows[3]], budget_manifest_path=bm_path, registry_path=reg_path, max_total=4, project_root=tmp_path)
    swapped_grid = dict(rows[0])
    swapped_grid["task"] = rows[3]["task"]
    # 即便保留旧的地图指纹，改动真实格子也会被重新计算的指纹识别。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_grid", [swapped_grid], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    for field, val in (("reference_actions", ["up"]), ("oof_fold", 1), ("is_swap_aug", True)):
        mut = dict(rows[0])
        mut[field] = val
        # 题面一样时，完整性摘要还应能发现参考路线、折号或增强标志被改动。
        with pytest.raises(ContractError):
            audit_and_register_training_run("r_mut", [mut], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, project_root=tmp_path)
    empty_reg = tmp_path / "artifacts/v3/runs/empty_reg.jsonl"
    empty_reg.write_text("", encoding="utf-8")
    # 已有历史训练却缺少有效登记时，无法证明跨实验用题总数，程序应停止。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_empty", rows[:1], budget_manifest_path=bm_path, registry_path=empty_reg, max_total=3, project_root=tmp_path)
    # 启用官方执行器一致性要求时，缺少相应的数据清单就不能继续。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_noparity", rows[:1], budget_manifest_path=bm_path, registry_path=reg_path, max_total=3, require_parity=True, project_root=tmp_path)
    big_bm = tmp_path / "artifacts/v3/data/big_budget_manifest.json"
    big_fps = sorted(r["record_fingerprint"] for r in rows)
    big_imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in rows}
    big_bm.write_text(json.dumps({
        "fingerprints": big_fps, "train_fingerprints_sha256": sha256_canon(big_fps),
        "integrity_map": big_imap, "integrity_map_sha256": sha256_canon(big_imap),
    }), encoding="utf-8")
    # 即便重新算过一份看起来一致的指纹，母池里的实际题数仍必须符合上限。
    with pytest.raises(ContractError):
        audit_and_register_training_run("r_big", rows[:1], budget_manifest_path=big_bm, registry_path=reg_path, max_total=3, project_root=tmp_path)


# 从修改一个动作开始，依次检查错误路线能否重建、训练配额能否满足、并列最短路如何取舍。
def test_p0_04_and_p1_01_and_p2_02_replay_anchors_strict_quotas_and_minturn_tiebreak() -> None:
    base = ["down", "down", "right", "right"]
    # 编辑位置从 1 开始，0 和超过路线范围的数都应报错。随后检查相邻交换能否重现。
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "delete", "anchor": 0}])
    with pytest.raises(ContractError):
        replay_edits(base, [{"edit_type": "insert", "anchor": 99, "new_token": "right"}])
    assert replay_edits(base, [{"edit_type": "adjacent_swap", "anchor": 2}]) == ["down", "right", "down", "right"]

    # 空池和缺少绕远题的池都应报告配额不足，不能拿简单题补足困难题的数量。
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

    # 30 个组里指定 8 个给开发、2 个留作预备，其余 20 个才能用于训练。
    by_d4_fake = {f"h_{i:02d}": [RawTask(f"t{i}", f"r{i}", f"h_{i:02d}", t0, tuple(sp0), len(sp0), 3, "rf_valid")] for i in range(30)}
    sp_d4 = _split_explore_d4_groups(by_d4_fake, dev_groups=8, sealed_reserve_groups=2, seed=42)
    assert len(sp_d4["dev"]) == 8 and len(sp_d4["sealed_reserve"]) == 2 and len(sp_d4["train"]) == 20

    # 在空图上有同样短、转弯同样少的走法。固定方向顺序后，应该稳定选出先向上的那条。
    empty6 = TaskView(6, 6, tuple((0,) * 6 for _ in range(6)), start=(2, 0), goal=(0, 1))
    assert min_turn_shortest_path(empty6) == ["up", "up", "right"]

    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None
    # 只在本地有官方执行器时做交叉检查。参考路线、候选路线都要计入，非法动作 jump 单独统计。
    if UPSTREAM_EXEC.is_file():
        cases = collect_canonical_audit_cases([
            {"task": t.to_dict(), "reference_actions": sp, "candidate_actions": ["right", "down"]},
            {"task": t.to_dict(), "reference_actions": sp, "candidate_actions": ["jump"]},
        ])
        rep = audit_upstream_parity(cases, UPSTREAM_EXEC)
        assert rep["checked_canonical"] == 3 and rep["non_canonical_illegal_extensions"] == 1


# 下面用能手算的小例子检验统计口径，再测试配对比较和算力预算的边界。
def test_p1_09_p1_10_p1_11_metrics_bootstrap_and_ledger(tmp_path: Path) -> None:
    t = _sample_task()
    sp = shortest_path(t)
    assert sp is not None
    # 提前一格停下和经过终点后又走了一格，离目标同样远，失败原因应分开统计。
    assert classify_gnr_failure(t, sp[:-1]) == "never_reached_dist1"
    assert classify_gnr_failure(t, sp + ["down"]) == "passed_goal_dist1"
    assert classify_gnr_failure(t, sp + ["down", "down"]) == "passed_goal_dist2"

    cand_swap = ["right", "down", "down", "down", "right", "right"]  # 这条路线长度为 6。
    v_gold = [{"sample_id": "v1", "task": t.to_dict(), "candidate_actions": cand_swap, "exec_result": execute(t, cand_swap).to_dict()}]
    v_pred = [{"sample_id": "v1", "valid": False, "step": 1, "reason": "out_of_bounds", "p_valid": 0.9, "latency_ms": 4.2}]
    vs = score_verification(v_gold, v_pred)
    # 知道路线无效只算检出错误。把真实碰撞说成越界时，原因和联合定位都不得分。
    assert vs["same_disp_coll_invalid_det_rate"] == 1.0
    assert vs["same_disp_coll_reason_recall"] == 0.0
    assert vs["same_disp_coll_joint_acc"] == 0.0
    assert vs["ece_l_6"] is not None and abs(vs["ece_l_6"] - 0.9) < 1e-6
    assert vs["ece_l_ge_7"] is None and abs(vs["mean_latency_ms"] - 4.2) < 1e-6

    # 一对题只剩一条时，不能据此统计两条都判断正确的比例。
    with pytest.raises(ContractError):
        score_verification([{**v_gold[0], "twin_pair_id": "orphan"}], v_pred)

    # 比较两个系统要保证题号相同、地图分组也一致。下面分别制造两种不匹配。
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

    empty_l = tmp_path / "artifacts/v3/empty_ledger.jsonl"
    empty_l.parent.mkdir(parents=True, exist_ok=True)
    empty_l.write_text("", encoding="utf-8")
    # 账本需要以历史用量开头。损坏或空白的账本不能被当作用量为零。
    with pytest.raises(ContractError):
        ComputeLedger(empty_l, project_root=tmp_path)

    good_l = ComputeLedger(tmp_path / "artifacts/v3/cost_ledger.jsonl", project_root=tmp_path)
    good_l.log(run_id="r1", phase="phase1", stage="e1", device_type="gpu_4060ti", wall_sec=360.0, gpu_hours=0.1)
    # 先前用掉 7.15 小时，再花 0.1 小时，账本应累计为 7.25 小时。
    assert abs(good_l.summarize()["cumulative_project_gpu_hours"] - 7.25) < 1e-6
    edge_l = ComputeLedger(tmp_path / "artifacts/v3/edge_ledger.jsonl", project_root=tmp_path)
    edge_l.log(run_id="e1", phase="phase1", stage="x", device_type="gpu_4060ti", wall_sec=10.0, gpu_hours=12.85)
    edge_l.assert_within_cap(require_headroom=False)
    # 预算检查要用实际数值。只超出百万分之一小时，也不能因显示时的舍入而漏掉。
    with pytest.raises(ContractError):
        edge_l.assert_within_cap(require_headroom=True)
    edge_l.log(run_id="e2", phase="phase1", stage="eps", device_type="gpu_4060ti", wall_sec=1.0, gpu_hours=0.000001)
    with pytest.raises(ContractError):
        edge_l.assert_within_cap(require_headroom=False)
    good_l.log(run_id="r2", phase="phase2", stage="big", device_type="gpu_4060ti", wall_sec=10.0, gpu_hours=13.0)
    with pytest.raises(ContractError):
        good_l.assert_within_cap()


# 同一张非对称图有八种摆法。检查布局去重后，再验证逐格标签和正反路线是否一致。
def test_d4_invariance_affordance_and_pure_reverse_invert() -> None:
    base = (
        (0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0),
    )
    # 这个辅助函数每次旋转 90 度，配合左右镜像构造所有等价布局。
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
    # 在禁止在线调用的上下文中，规则检查应被阻止。退出后正常检查仍然可用。
    with forbid_online_executor():
        with pytest.raises(ContractError):
            execute(t, sp)
    # 检查起点四邻格标签、最优动作集合，以及起终点交换后的反向路线。
    assert four_neighbor_affordance(t, sp)[0] == (AFFORDANCE_OUT, AFFORDANCE_FREE, AFFORDANCE_OUT, AFFORDANCE_FREE)
    assert all(sp[i] in optimal_action_sets(t, sp)[i] for i in range(len(sp)))
    rev_t, rev_p = invert_task_and_plan(t, sp)
    assert rev_p == reverse_invert_actions(sp) and execute(rev_t, rev_p).valid
    assert select_primary_model({"m1": {"sr_g": 0.7, "f1_v": 0.8, "sr_ctrl_e": 0.75}, "m2": {"sr_g": 0.8, "f1_v": 0.9, "sr_ctrl_e": 0.85}})["primary_run_id"] == "m2"
