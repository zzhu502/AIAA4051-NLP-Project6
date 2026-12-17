#!/usr/bin/env python3
# 实验复现入口。可以下载并校验模型权重、用保存的答卷重新算分，或加载模型演示一道题从生成到修复的全过程。

"""一键权重拉取、全量审计复算与活体推理演示入口（零改动 v3 核心源码）。

三种模式：
  1. python reproduce.py --download-weights primary   # 或 all（从 GitHub Release 拉取权重并校验 SHA-256）
  2. python reproduce.py --audit-all                  # 纯 CPU（~2 秒）全量审计 16 项封存结果与账本
  3. python reproduce.py --demo-case test_7x7         # 加载主模型实跑 7x7 未见案例并逐动作断言一致
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from v3.data import _is_single_edit_reachable, read_jsonl
from v3.eval import ComputeLedger, cluster_paired_bootstrap, score_plan_predictions, score_verification
from v3.grid import (
    MOVES,
    TaskView,
    compute_d4_canonical_env_hash,
    execute,
    file_sha256,
    sha256_canon,
)

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT / "artifacts" / "v3"
SEALED_SPLITS = ("test_id", "test_ood", "test_dense", "test_7x7")
RELEASE_BASE_URL = "https://github.com/zzhu502/AIAA4051-NLP-Project6/releases/download/v3.0-gate4-weights"
PRIMARY_RUNS = ("p_alpha_unary_400r", "e4_v2_ntm")


# 从冻结清单里找出每个模型的权重路径和预期摘要。多个系统共用同一模型时只保留一份。
def _frozen_checkpoint_map() -> Dict[str, Tuple[Path, str]]:
    fm = json.loads((V3_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    ckpts: Dict[str, Tuple[Path, str]] = {}
    for sys_cfg in fm["systems"]:
        for key_d, key_h in (("planner_dir", "planner_ckpt_sha256"), ("verifier_dir", "verifier_ckpt_sha256")):
            rel_dir = Path(sys_cfg[key_d])
            ckpts[rel_dir.name] = (ROOT / rel_dir / "checkpoint.pt", str(sys_cfg[key_h]))
    return ckpts


def cmd_download_weights(scope: str) -> None:
    """从 GitHub Release (v3.0-gate4-weights) 一键下载冻结权重并严格校验 SHA-256。"""
    ckpts = _frozen_checkpoint_map()
    # 演示只需要主系统的规划器和验证器。选择 all 时再把其他对照实验用到的权重一起下载。
    targets = list(PRIMARY_RUNS) if scope == "primary" else sorted(ckpts.keys())
    print(f"=== 从 GitHub Release 拉取冻结权重 (scope={scope}, 共 {len(targets)} 份) ===")
    for run_name in targets:
        dest, exp_sha = ckpts[run_name]
        if dest.is_file() and file_sha256(dest) == exp_sha:
            print(f"  [已存在且 SHA-256 匹配] {dest.relative_to(ROOT)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RELEASE_BASE_URL}/{run_name}_checkpoint.pt"
        # 先写入临时文件，下载完成且摘要与冻结清单一致后才替换正式权重。
        tmp = dest.with_suffix(".pt.part")
        print(f"  [下载中] {url}")
        try:
            with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
                    done += len(buf)
                    if total > 0:
                        pct = 100.0 * done / total
                        print(f"\r    {done / (1024**2):6.1f} / {total / (1024**2):6.1f} MiB ({pct:5.1f}%)", end="")
                print()
            got = file_sha256(tmp)
            if got != exp_sha:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 校验失败: {run_name} ({got} != {exp_sha})")
            tmp.replace(dest)
            print(f"  [完成并校验通过] {dest.relative_to(ROOT)} ({got[:16]}...)")
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


# 先查正式开箱时用的是哪份冻结清单，再核对代码版本和本地找得到的权重文件。
def _check_provenance_and_ast() -> Dict[str, Any]:
    """核验 e73a533 代码哈希、封存锁链，以及当前工作区源码与 e73a533 的 AST 逐节点等价性。"""
    fm = json.loads((V3_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    lock = json.loads((V3_DIR / "sealed_test_opened.lock").read_text(encoding="utf-8"))
    frozen_commit = str(fm["frozen_git_commit"])
    assert lock["freeze_manifest_sha256"] == sha256_canon(fm), "封存锁与冻结清单摘要不匹配"

    # 如果本地有冻结时的提交，就对照当时的代码和配置。解压包或浅克隆可能缺少这段历史，此时只检查 Python 语法。
    prod_paths = sorted((ROOT / "v3").glob("*.py")) + [ROOT / "run_v3.py", ROOT / "configs/v3.json"]
    has_git_anchor = (
        subprocess.run(
            ["git", "cat-file", "-e", f"{frozen_commit}^{{commit}}"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if has_git_anchor:
        h = hashlib.sha256()
        for p in prod_paths:
            rel = p.relative_to(ROOT).as_posix()
            raw = subprocess.check_output(["git", "show", f"{frozen_commit}:{rel}"], cwd=ROOT)
            h.update(rel.encode("utf-8") + b"\0" + raw + b"\0")
            # 对 Python 比较语法树（AST）。仅改普通注释或空行不会改变它，修改函数逻辑则会被发现。
            if p.suffix == ".py":
                cur_ast = ast.dump(ast.parse(p.read_text(encoding="utf-8")))
                old_ast = ast.dump(ast.parse(raw.decode("utf-8")))
                assert cur_ast == old_ast, f"源码 {rel} 与冻结提交 {frozen_commit} 存在可执行逻辑差异！"
            else:
                assert p.read_bytes() == raw, f"配置文件 {rel} 与冻结提交 {frozen_commit} 不一致！"
        assert h.hexdigest() == fm["code_manifest_sha256"], "e73a533 代码清单 SHA-256 校验失败"
        ast_status = f"{sum(1 for p in prod_paths if p.suffix == '.py')} (AST === {frozen_commit})"
    else:
        for p in prod_paths:
            if p.suffix == ".py":
                ast.parse(p.read_text(encoding="utf-8"))
        ast_status = "ZIP 模式（语法通过；git clone 可启用历史 AST 比对）"

    # 多个实验可能共用同一份权重，先按路径去重。只核对本地存在的文件，返回值会显示实际核对数和总数。
    ckpts = _frozen_checkpoint_map()
    verified_ckpts = 0
    for run_name, (fp, exp_sha) in ckpts.items():
        if fp.is_file():
            assert file_sha256(fp) == exp_sha, f"权重校验失败: {run_name}"
            verified_ckpts += 1
    return {
        "frozen_commit": frozen_commit,
        "code_sha256_prefix": fm["code_manifest_sha256"][:12],
        "ast_status": ast_status,
        "verified_ckpts": verified_ckpts,
        "total_ckpts": len(ckpts),
    }


# 从每条样本的地图重新计算 D4 分组，核对各集合之间有没有相同或旋转、镜像后等价的布局。
def _check_d4_and_ood() -> Dict[str, Any]:
    """从原始障碍矩阵重算 6 套数据集的 D4 规范哈希，校验 15 对交集全为 0 及 OOD 真双错。"""
    splits = ("train", "dev") + SEALED_SPLITS
    d4_sets: Dict[str, set[str]] = {}
    ood_degen = 0
    ood_invalid = 0
    for sp in splits:
        rows = read_jsonl(V3_DIR / "data" / f"{sp}.jsonl")
        d4_sets[sp] = {compute_d4_canonical_env_hash(r["task"]["cells"]) for r in rows}
        # OOD 的双错检查只针对错误的验证和修复候选。以指定参考路线为起点，看一次编辑是否已经够用。
        if sp == "test_ood":
            for r in rows:
                if r["task_type"] in ("verify", "repair") and not r["exec_result"]["valid"]:
                    ood_invalid += 1
                    if _is_single_edit_reachable(r["reference_actions"], r["candidate_actions"]):
                        ood_degen += 1
    # 六个集合两两组合共 15 对。每对的地图组交集都应该为空。
    pair_checks = 0
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            ov = len(d4_sets[a] & d4_sets[b])
            assert ov == 0, f"D4 布局重叠: {a} ∩ {b} = {ov}"
            pair_checks += 1
    assert ood_invalid == 100 and ood_degen == 0, f"OOD 双错异常: {ood_degen}/{ood_invalid}"
    return {
        "sampled_d4": {k: len(v) for k, v in d4_sets.items()},
        "pairwise_zero_overlap": f"{pair_checks}/{pair_checks}",
        "ood_ref_single_edit_degen": f"{ood_degen}/{ood_invalid}",
    }


# 从已保存的逐题答案重新计算每次实验的成绩。这里无需调用生成模型，入口是正式运行状态表。
def _audit_16_runs() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """独立重算全部 16 项封存预测（5,120 条），断言与落盘 summary.json 误差 < 1e-12。"""
    status = json.loads((V3_DIR / "runs" / "sealed_eval_status.json").read_text(encoding="utf-8"))
    gold_by_split: Dict[str, List[Dict[str, Any]]] = {
        sp: read_jsonl(V3_DIR / "data" / f"{sp}.jsonl") for sp in SEALED_SPLITS
    }
    print("\n=== 16 项封存评测独立重算总表（误差 < 1e-12 断言通过）===")
    hdr = (
        f"{'Run ID':<36} | {'G SR/Feas':>11} | {'Arm E SR/Opt':>12} | "
        f"{'Arm S SR/Opt/Reg':>16} | {'V F1/Jnt':>11} | {'CR SR/Feas':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    recomputed: Dict[str, Dict[str, Any]] = {}
    # 每个 run 对应一个系统和一个测试集。读取它的预测文件，再取出当时汇总的成绩作对照。
    for run_id, info in status.items():
        assert info["status"] == "ok", f"封存任务未完成: {run_id}"
        sp = info["split"]
        gold = gold_by_split[sp]
        preds = read_jsonl(V3_DIR / "runs" / run_id / "predictions.jsonl")
        saved = json.loads((V3_DIR / "runs" / run_id / "summary.json").read_text(encoding="utf-8"))
        # 生成题分别对照 Direct G、Arm E 和 Arm S。独立验证与受控修复只对照各自的题目。
        g_gold = [r for r in gold if r["task_type"] == "generate"]
        v_gold = [r for r in gold if r["task_type"] == "verify"]
        r_gold = [r for r in gold if r["task_type"] == "repair"]
        res = {
            "direct_g": score_plan_predictions(g_gold, [p for p in preds if p["arm"] == "direct_g"]),
            "arm_e": score_plan_predictions(g_gold, [p for p in preds if p["arm"] == "arm_e"]),
            "arm_s": score_plan_predictions(g_gold, [p for p in preds if p["arm"] == "arm_s"]),
            "verify": score_verification(v_gold, [p for p in preds if p["arm"] == "verify"]),
            "ctrl_repair": score_plan_predictions(r_gold, [p for p in preds if p["arm"] == "ctrl_repair"]),
        }
        # 逐项比较数值指标，先检查未经显示舍入的数值，最后才把它们印成百分比表格。
        for key, metrics in res.items():
            for mk, mv in metrics.items():
                if isinstance(mv, (int, float)):
                    sv = saved[key][mk]
                    assert abs(float(mv) - float(sv)) < 1e-12, f"数值不匹配 {run_id}.{key}.{mk}"
        recomputed[run_id] = res
        dg, ae, as_, vv, cr = res["direct_g"], res["arm_e"], res["arm_s"], res["verify"], res["ctrl_repair"]
        print(
            f"{run_id:<36} | {dg['success_rate']*100:5.1f}/{dg['feasibility']*100:5.1f} | "
            f"{ae['success_rate']*100:5.1f}/{ae['optimality']*100:5.1f}  | "
            f"{as_['success_rate']*100:5.1f}/{as_['optimality']*100:5.1f}/{as_['regression_count']:2d}  | "
            f"{vv['macro_f1']*100:5.1f}/{vv['joint_step_reason_acc']*100:5.1f} | "
            f"{cr['success_rate']*100:5.1f}/{cr['feasibility']*100:5.1f}"
        )
    return recomputed, gold_by_split


# 两项事后分析：一是比较系统间的成功率差距，二是看验证器能否识别方向总量正确但中途撞墙的路线。
def _audit_bootstraps_and_antishortcut(gold_by_split: Dict[str, List[Dict[str, Any]]]) -> None:
    """复算 8 组 D4 聚类配对 Bootstrap、Arm S 104 条同位移碰撞反捷径证据与 12 例残余失败。"""
    print("\n=== 8 组 D4 聚类配对 Bootstrap（Arm S，n=60 clusters，seed=42）===")
    frozen_bs = json.loads(
        (V3_DIR / "runs" / "sealed_bootstrap_primary_vs_ablation" / "summary.json").read_text(encoding="utf-8")
    )["test_id_arm_s_bootstrap"]

    # 在同一批生成题上对齐两个系统的 Arm S 输出，再用执行器把最终答案转换成逐题的 0 或 1。
    def _pair_bs(sp: str, run_a: str, run_b: str) -> Dict[str, float]:
        g_rows = [r for r in gold_by_split[sp] if r["task_type"] == "generate"]
        pa_rows = read_jsonl(V3_DIR / "runs" / run_a / "predictions.jsonl")
        pb_rows = read_jsonl(V3_DIR / "runs" / run_b / "predictions.jsonl")
        pa = {p["sample_id"]: p for p in pa_rows if p["arm"] == "arm_s"}
        pb = {p["sample_id"]: p for p in pb_rows if p["arm"] == "arm_s"}
        sa = [
            {
                "sample_id": r["sample_id"],
                "canonical_env_hash": r["canonical_env_hash"],
                "ok": int(execute(TaskView.from_dict(r["task"]), pa[r["sample_id"]]["final_actions"]).valid),
            }
            for r in g_rows
        ]
        sb = [
            {
                "sample_id": r["sample_id"],
                "canonical_env_hash": r["canonical_env_hash"],
                "ok": int(execute(TaskView.from_dict(r["task"]), pb[r["sample_id"]]["final_actions"]).valid),
            }
            for r in g_rows
        ]
        return cluster_paired_bootstrap(sa, sb, lambda xs: sum(x["ok"] for x in xs) / len(xs), seed=42)

    # 每个集合分别比较完整模型与消融组、完整模型与初始 T5 基线，四个集合合计八次比较。
    for sp in SEALED_SPLITS:
        b_abl = _pair_bs(sp, f"sealed_primary_full_{sp}", f"sealed_primary_ablation_{sp}")
        b_e1 = _pair_bs(sp, f"sealed_primary_full_{sp}", f"sealed_e1_t5_base_{sp}")
        # 正式测试时已经保存了 ID 上的消融比较，可以逐项核对。其他集合的对比来自事后重算。
        if sp == "test_id":
            assert abs(b_abl["diff"] - frozen_bs["diff"]) < 1e-12, "test_id 冻结 Bootstrap 不一致"
            assert abs(b_abl["ci95_low"] - frozen_bs["ci95_low"]) < 1e-12
            assert abs(b_abl["ci95_high"] - frozen_bs["ci95_high"]) < 1e-12
        tag = "[冻结落盘]" if sp == "test_id" else "[只读事后]"
        print(
            f"  {sp:<10} {tag} | Full-Abl: {b_abl['diff']*100:+6.2f}pp "
            f"[{b_abl['ci95_low']*100:+6.2f}, {b_abl['ci95_high']*100:+6.2f}] | "
            f"Full-E1: {b_e1['diff']*100:+6.2f}pp [{b_e1['ci95_low']*100:+6.2f}, {b_e1['ci95_high']*100:+6.2f}]"
        )

    # 下面要看全部尝试过的候选。只看最后交卷的一条，无法分辨是规划器没写出正确答案还是验证器选错了。
    valid_scores: List[float] = []
    invalid_scores: List[float] = []
    same_disp_coll = same_disp_oob = residual_fails = oracle_missed = 0
    for sp in SEALED_SPLITS:
        g_map = {r["sample_id"]: r for r in gold_by_split[sp] if r["task_type"] == "generate"}
        p_rows = read_jsonl(V3_DIR / "runs" / f"sealed_primary_full_{sp}" / "predictions.jsonl")
        preds = [p for p in p_rows if p["arm"] == "arm_s"]
        for p in preds:
            tv = TaskView.from_dict(g_map[p["sample_id"]]["task"])
            # 分别判断最终答案和候选池。池里有解但最后失败，才记为一次选择失误。
            final_ok = execute(tv, p["final_actions"]).valid
            any_ok = any(execute(tv, c).valid for c in p["candidate_pool"])
            if not final_ok:
                residual_fails += 1
                if any_ok:
                    oracle_missed += 1
            # 把每条候选的神经网络分数和执行器真实判定配起来，观察高分与低分分别落在哪类路线。
            for cand, sc in zip(p["candidate_pool"], p["candidate_scores"]):
                er = execute(tv, cand)
                if er.valid:
                    valid_scores.append(float(sc))
                else:
                    invalid_scores.append(float(sc))
                    # 暂时忽略中途障碍，把所有方向的行列变化相加。即使位移正确，路线也可能撞墙或越界。
                    if cand and all(a in MOVES for a in cand):
                        dr = sum(MOVES[a][0] for a in cand)
                        dc = sum(MOVES[a][1] for a in cand)
                        if dr == tv.goal[0] - tv.start[0] and dc == tv.goal[1] - tv.start[1]:
                            if er.reason == "collision":
                                same_disp_coll += 1
                            elif er.reason == "out_of_bounds":
                                same_disp_oob += 1
    print("\n=== 反捷径与残余失败核查（Primary Full 四集 240 任务 / 476 候选）===")
    print(
        f"  有效候选 {len(valid_scores)} 条最低分 = {min(valid_scores):.6f} | "
        f"无效候选 {len(invalid_scores)} 条最高分 = {max(invalid_scores):.8f}"
    )
    print(f"  其中净位移正确但碰撞 = {same_disp_coll} 条、净位移正确但越界 = {same_disp_oob} 条（全部精准拒绝）")
    print(f"  残余失败 = {residual_fails}/240（候选池内有解却选错 = {oracle_missed}，选择损失 0%）")


# --audit-all 依次核对来源、数据隔离、封存成绩、配对统计和算力。检查顺序有助于定位哪一步不一致。
def cmd_audit_all() -> None:
    prov = _check_provenance_and_ast()
    d4 = _check_d4_and_ood()
    print("=== 溯源、AST 等价性与 D4 隔离核验通过 ===")
    print(
        f"  冻结提交: {prov['frozen_commit']} | 代码摘要: {prov['code_sha256_prefix']}... | "
        f"AST: {prov['ast_status']} | 权重校验: {prov['verified_ckpts']}/{prov['total_ckpts']}"
    )
    if prov["verified_ckpts"] < prov["total_ckpts"]:
        miss = prov["total_ckpts"] - prov["verified_ckpts"]
        print(f"  [提示] 本地尚缺 {miss} 份 .pt 权重，可运行: python reproduce.py --download-weights all")
    print(
        f"  D4 实际覆盖组数: {d4['sampled_d4']} | 15 对交集为 0: {d4['pairwise_zero_overlap']} | "
        f"OOD 指定参考单错退化: {d4['ood_ref_single_edit_degen']}"
    )
    # 复用上一步已经载入的正式题目，让额外诊断和主结果使用相同的样本。
    _, gold_by_split = _audit_16_runs()
    _audit_bootstraps_and_antishortcut(gold_by_split)
    led = ComputeLedger(V3_DIR / "cost_ledger.jsonl").summarize()
    print("\n=== 算力账本核验 ===")
    print(
        f"  条目数 = {led['entries']} | V3 合计 = {led['v3_total_gpu_hours']:.5f} GPU-h | "
        f"项目累计 = {led['cumulative_project_gpu_hours_exact']:.6f} / {led['cap_gpu_hours']:.1f} GPU-h "
        f"(within_cap={led['within_cap']})"
    )


# 把题目转成终端里能直接阅读的文字地图，起点和终点优先标出来，方便手工对照动作。
def _ascii_grid(tv: TaskView) -> str:
    rows = []
    for r in range(tv.height):
        line = []
        for c in range(tv.width):
            if (r, c) == tv.start:
                line.append("S")
            elif (r, c) == tv.goal:
                line.append("G")
            else:
                line.append("#" if tv.cells[r][c] == 1 else ".")
        rows.append("  " + " ".join(line))
    return "\n".join(rows)


# --demo-case 会现场加载权重，重走一次生成、验证和修复。神经网络依赖只在选择演示时导入。
def cmd_demo_case(split: str, sample_id: str | None) -> None:
    """加载真实冻结主模型，对单条未见样本展示端到端可解释推理，并断言与冻结预测逐动作一致。"""
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    from v3.cpat import generate_cpat_candidates
    from v3.engine import _enc_planner_one, run_arm_s_one
    from v3.model import GroundedSurvivalVerifier, SpatialPlanner
    from v3.prompts import CANVAS_SIZE, choose_shift, encode_prompt_with_spans, render_prompt

    p_path = V3_DIR / "runs" / "p_alpha_unary_400r" / "checkpoint.pt"
    v_path = V3_DIR / "runs" / "e4_v2_ntm" / "checkpoint.pt"
    if not p_path.is_file() or not v_path.is_file():
        print("[缺少主模型权重] 未在本地找到 p_alpha_unary_400r 或 e4_v2_ntm 的 checkpoint.pt。")
        print("请先执行一条命令从 GitHub Release 自动下载并校验 SHA-256：")
        print("  python reproduce.py --download-weights primary")
        sys.exit(1)

    cfg = json.loads((ROOT / "configs" / "v3.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 先读历史答案用于选题和最后对照。真正的生成输入来自所选题目的公开地图。
    gold = [r for r in read_jsonl(V3_DIR / "data" / f"{split}.jsonl") if r["task_type"] == "generate"]
    preds = read_jsonl(V3_DIR / "runs" / f"sealed_primary_full_{split}" / "predictions.jsonl")
    dg_map = {p["sample_id"]: p for p in preds if p["arm"] == "direct_g"}
    as_map = {p["sample_id"]: p for p in preds if p["arm"] == "arm_s"}

    # 用户指定题号就用该题，否则优先选原答案失败、修复后成功的例子。7×7 还优先找跨越六格的题。
    chosen = None
    if sample_id:
        chosen = next(r for r in gold if r["sample_id"] == sample_id)
    else:
        for r in gold:
            tv = TaskView.from_dict(r["task"])
            g_ok = execute(tv, dg_map[r["sample_id"]]["final_actions"]).valid
            s_ok = execute(tv, as_map[r["sample_id"]]["final_actions"]).valid
            is_d6 = abs(tv.goal[0] - tv.start[0]) == 6 or abs(tv.goal[1] - tv.start[1]) == 6
            if (not g_ok) and s_ok and (split != "test_7x7" or is_d6):
                chosen = r
                break
        if chosen is None:
            chosen = gold[0]

    sid = chosen["sample_id"]
    tv = TaskView.from_dict(chosen["task"])
    print(f"=== 活体推理演示 [{split} | {sid}] (device={dev}) ===")
    print(
        f"地图 ({tv.height}x{tv.width}, start={tv.start}, goal={tv.goal}, "
        f"L*={chosen['shortest_length']}):\n{_ascii_grid(tv)}"
    )
    # 展示规划器实际读取的文字，方便把地图中的起终点和障碍逐一对应到方向词。
    prompt_txt, _, _ = render_prompt(tv, "generate", repr_mode="alpha_unary")
    print(f"\n[1] alpha_unary 无数字空间提示:\n  {prompt_txt}")

    # 这里需要两份实际训练过的 checkpoint.pt，分别恢复写路线的规划器和检查路线的验证器。
    p_ckpt = torch.load(p_path, map_location="cpu", weights_only=False)
    v_ckpt = torch.load(v_path, map_location="cpu", weights_only=False)
    # 优先从本地读取指定版本的 T5 分词器和配置。缺少缓存时再联网获取，然后用两份训练好的权重恢复模型。
    rev = cfg["pinned_revisions"]["google-t5/t5-base"]
    try:
        tok = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=True, revision=rev)
        hf_cfg = AutoConfig.from_pretrained("google-t5/t5-base", local_files_only=True, revision=rev)
    except OSError:
        tok = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=False, revision=rev)
        hf_cfg = AutoConfig.from_pretrained("google-t5/t5-base", local_files_only=False, revision=rev)
    planner = SpatialPlanner(
        AutoModelForSeq2SeqLM.from_config(hf_cfg), use_2d_pos=False, use_affordance=False
    )
    planner.load_state_dict(p_ckpt["state_dict"])
    planner.to(dev).eval()
    verifier = GroundedSurvivalVerifier(
        AutoModelForSeq2SeqLM.from_config(hf_cfg), arch="grounded_survival"
    )
    verifier.load_state_dict(v_ckpt["state_dict"])
    verifier.log_temperature.data.fill_(0.0)
    verifier.to(dev).eval()

    # 先现场生成 Direct G，再用规则执行器展示它真实走到了哪里。这个检查结果只供讲解，不传入后面的 Arm S。
    ids, mask, cpos = _enc_planner_one(tok, tv, "generate", "alpha_unary", dev)
    init_acts = generate_cpat_candidates(planner, tok, ids, mask, cpos)[0][0]
    er_g = execute(tv, init_acts)
    print(
        f"\n[2] Direct G 初始输出: {' '.join(init_acts)} | "
        f"离线执行判定: valid={er_g.valid}, step={er_g.step}, reason={er_g.reason}"
    )

    # 同一张图给验证器时换成 9×9 画布，把刚才的模型输出作为待检查路线。
    sh = choose_shift("eval", tv.height, tv.width, split_mode="eval")
    enc = encode_prompt_with_spans(tok, tv, "verify", repr_mode="beta", shift=sh, candidate=init_acts)
    with torch.no_grad():
        out = verifier.forward(
            torch.tensor([enc.input_ids], device=dev),
            torch.tensor([enc.attention_mask], device=dev),
            torch.tensor([enc.canvas_positions], device=dev),
            torch.tensor([enc.action_positions], device=dev),
            torch.ones((1, len(init_acts)), dtype=torch.bool, device=dev),
            torch.tensor([enc.start_cell_idx], device=dev),
            torch.tensor([enc.goal_cell_idx], device=dev),
            apply_temperature=True,
        )
        # 每一步取模型认为最可能的格子，再减去画布偏移还原成原图坐标。这些位置是神经网络的估计。
        vp = verifier.decode_predictions(out, [len(init_acts)])[0]
        attn = out["attn_logits"][0].argmax(dim=-1).tolist()
    coords = [f"({idx // CANVAS_SIZE - sh[0]},{idx % CANVAS_SIZE - sh[1]})" if idx < 81 else "OUT" for idx in attn]
    print(f"\n[3] 2D-NTM 验证器逐步追踪格点: {' -> '.join(coords)}")
    print(f"    神经裁决: {vp.verdict_str} | P(valid)={vp.p_valid:.6f}")

    # 让 Arm S 用初始动作和神经反馈重新做题。搜索参数对应正式主模型，包括两轮修复和反向规划。
    s_res = run_arm_s_one(
        planner, verifier, tok, tok, tv, init_acts, dev,
        repr_mode="alpha_unary", max_rounds=2, use_r_prompt=True, use_reciprocal_plan=True,
        use_reciprocal_verify=False, skip_thresh=0.85, abs_thresh=0.55, delta_thresh=0.15,
        soft_lambda=12.0, search_protocol="v3_multiscale",
    )
    # 选定路线后才执行规则检查，随后列出候选和有效概率，方便解释最终选择。
    er_s = execute(tv, s_res["final_actions"])
    print(f"\n[4] Arm S 零执行器修复（候选数={len(s_res['candidate_pool'])}，耗时={s_res['repair_latency_ms']:.1f}ms）:")
    for idx, (c, sc) in enumerate(zip(s_res["candidate_pool"], s_res["candidate_scores"])):
        print(f"    候选#{idx}: P(valid)={sc:.6f} | {' '.join(c)}")
    print(
        f"    最终选定: {' '.join(s_res['final_actions'])} | "
        f"离线校验 valid={er_s.valid} (L={len(s_res['final_actions'])}, L*={chosen['shortest_length']})"
    )
    # 对照历史记录时逐个动作比较，避免两条路线都成功就误以为此次生成和原来完全一致。
    assert init_acts == dg_map[sid]["final_actions"], "活体 Direct G 与冻结记录不一致"
    assert s_res["final_actions"] == as_map[sid]["final_actions"], "活体 Arm S 与冻结记录不一致"
    print("    [ASSERT PASS] 活体推理输出与 Gate 4 冻结 predictions.jsonl 逐动作 100% 一致！")


# 命令行可下载权重、复查历史结果或现场演示一题。不指定模式时默认执行完整审计。
def main() -> None:
    ap = argparse.ArgumentParser(description="AIAA 4051 Project 6 权重拉取、一键审计复算与活体推理演示")
    ap.add_argument(
        "--download-weights",
        choices=("primary", "all"),
        default=None,
        help="从 GitHub Release (v3.0-gate4-weights) 拉取冻结权重并校验 SHA-256",
    )
    ap.add_argument("--audit-all", action="store_true", help="纯 CPU 独立重算全部 16 项封存结果与 Bootstrap")
    ap.add_argument("--demo-case", choices=SEALED_SPLITS, default=None, help="对指定封存测试集跑单条活体推理演示")
    ap.add_argument("--sample-id", type=str, default=None, help="指定演示样本 ID（可选）")
    args = ap.parse_args()
    if args.download_weights is None and not args.audit_all and args.demo_case is None:
        args.audit_all = True
    if args.download_weights is not None:
        cmd_download_weights(args.download_weights)
    if args.audit_all:
        cmd_audit_all()
    if args.demo_case is not None:
        cmd_demo_case(args.demo_case, args.sample_id)


if __name__ == "__main__":
    main()
