# 给模型的答案打分，统计路线是否走通、是否最短、错误定位是否准确。这里还负责比较实验成绩和记录算力用量。

"""sample_id-aligned evaluation, 4-metric anti-shortcut collision scoring, 3-bin length ECE,
cross-tabulated dist=1 decomposition, strict D4-clustered paired Bootstrap, and
atomic append-only ComputeLedger with immutable V2 7.15h opening balance.
"""

from __future__ import annotations


import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .grid import (
    ContractError,
    MOVES,
    TaskView,
    VALID_REASONS,
    assert_v3_output_path,
    execute,
    manhattan,
)

# 项目按 GPU 使用小时数计预算。V3 开始前已有历史用量，统计总数时需要一起计入。
V2_FROZEN_HISTORICAL_GPU_HOURS = 7.15
PROJECT_GPU_CAP_HOURS = 20.0


# 每次训练、推理或审计结束都往同一份 JSONL 追加一条记录。文件中每一行都是一次独立的记账。
class ComputeLedger:
    """Single append-only V3 ledger with verified immutable V2 7.15h opening balance."""

    # 初始化时先检查输出位置，再准备历史用量作为账本的第一条记录。
    def __init__(self, path: Path | str, *, project_root: Optional[Path] = None) -> None:
        self.path = assert_v3_output_path(path, project_root=project_root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        opening = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "entry_type": "historical_opening_balance",
            "phase": "v2_historical",
            "stage": "v2_frozen",
            "run_id": "v2_historical_total",
            "device_type": "gpu_4060ti",
            "wall_sec": round(V2_FROZEN_HISTORICAL_GPU_HOURS * 3600.0, 2),
            "gpu_hours": V2_FROZEN_HISTORICAL_GPU_HOURS,
            "vram_alloc_gb": 0.0,
            "vram_res_gb": 0.0,
            "meta": {"source": "artifacts/runs/cost_ledger.jsonl (read-only historical ref)"},
        }
        # 排他创建保证已有账本不会被覆盖。文件已存在时就核对第一条，避免重复加上旧用量。
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(opening, ensure_ascii=False) + "\n")
        except FileExistsError:
            self._verify_opening_balance()

    # 跳过空行，逐行还原记录。空文件连历史用量都没有，需要先查明原因。
    def _read_rows(self) -> List[Dict[str, Any]]:
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ContractError(f"Corrupted/empty compute ledger missing V2 opening balance: {self.path}")
        return [json.loads(ln) for ln in lines]

    # 核对历史记录的身份和金额，防止重新启动一次实验就把已用的 GPU 时间清零。
    def _verify_opening_balance(self) -> None:
        rows = self._read_rows()
        first = rows[0]
        if (
            first.get("entry_type") != "historical_opening_balance"
            or first.get("phase") != "v2_historical"
            or abs(float(first.get("gpu_hours", -1.0)) - V2_FROZEN_HISTORICAL_GPU_HOURS) > 1e-6
        ):
            raise ContractError(f"Compute ledger missing valid V2 7.15h opening entry: {first}")

    # 开始新任务前按未四舍五入的总数检查预算。如果还要使用 GPU，正好用完预算也不能继续。
    def assert_within_cap(
        self, max_cap: float = PROJECT_GPU_CAP_HOURS, *, require_headroom: bool = False
    ) -> Dict[str, Any]:
        summ = self.summarize()
        exact = float(summ["cumulative_project_gpu_hours_exact"])
        if exact > max_cap or (require_headroom and exact >= max_cap):
            raise ContractError(
                f"Compute cap exceeded: {exact:.6f} / {max_cap} GPU-h (require_headroom={require_headroom})"
            )
        return summ

    # 将运行编号、阶段、时间、设备、显存和状态放进同一条记录，后面能按运行编号追溯费用。
    def log(
        self,
        *,
        run_id: str,
        phase: str,
        stage: str,
        device_type: str,
        wall_sec: float,
        gpu_hours: float = 0.0,
        vram_alloc_gb: float = 0.0,
        vram_res_gb: float = 0.0,
        status: str = "ok",
        meta: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._verify_opening_balance()
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "entry_type": "run",
            "status": status,
            "phase": phase,
            "stage": stage,
            "run_id": run_id,
            "device_type": device_type,
            "wall_sec": round(float(wall_sec), 3),
            "gpu_hours": round(float(gpu_hours), 6),
            "vram_alloc_gb": round(float(vram_alloc_gb), 4),
            "vram_res_gb": round(float(vram_res_gb), 4),
            "meta": dict(meta or {}),
        }
        # 用追加模式保留先前的记录，每条记录只占一行。
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    # 按实验阶段汇总。CPU 用时单独计，GPU 同时给出 V3 新增量和含历史余额的项目总量。
    def summarize(self) -> Dict[str, Any]:
        self._verify_opening_balance()
        by_phase_gpu: Dict[str, float] = defaultdict(float)
        by_phase_cpu: Dict[str, float] = defaultdict(float)
        rows = self._read_rows()
        for r in rows:
            by_phase_gpu[r["phase"]] += float(r.get("gpu_hours", 0.0))
            if r.get("device_type") == "cpu":
                by_phase_cpu[r["phase"]] += float(r.get("wall_sec", 0.0)) / 3600.0
        total_gpu = sum(by_phase_gpu.values())
        v3_gpu = sum(v for k, v in by_phase_gpu.items() if k != "v2_historical")
        return {
            "entries": len(rows),
            "gpu_hours_by_phase": {k: round(v, 5) for k, v in sorted(by_phase_gpu.items())},
            "cpu_hours_by_phase": {k: round(v, 5) for k, v in sorted(by_phase_cpu.items())},
            "v3_total_gpu_hours": round(v3_gpu, 5),
            "cumulative_project_gpu_hours": round(total_gpu, 5),
            "cumulative_project_gpu_hours_exact": total_gpu,
            "cap_gpu_hours": PROJECT_GPU_CAP_HOURS,
            "within_cap": total_gpu <= PROJECT_GPU_CAP_HOURS,
        }


# 按题号查找答案，允许预测文件和题目顺序不同。遇到重复题号就报错，避免后一条覆盖前一条。
def _index_unique(rows: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Mapping[str, Any]]:
    idx: Dict[str, Mapping[str, Any]] = {}
    for r in rows:
        sid = str(r["sample_id"])
        if sid in idx:
            raise ContractError(f"Duplicate sample_id {sid!r} in {label}.")
        idx[sid] = r
    return idx


# 专门分析“每步都安全但最后没到”的情况。区分经过终点又走远和从没到过，并记录最后还差多远。
def classify_gnr_failure(task: TaskView, actions: Sequence[str]) -> str:
    """Cross-tabulated decomposition of safe goal_not_reached failures (visited_goal x final_dist)."""
    res = execute(task, actions)
    if res.valid or not res.feasible:
        return "not_safe_gnr"
    visited = task.goal in res.trace[:-1]
    dist = manhattan(res.last_safe_position, task.goal)
    d_tag = f"dist{dist}" if dist <= 2 else "dist3plus"
    return f"{'passed_goal' if visited else 'never_reached'}_{d_tag}"


# 在模型选完答案后统一评分。生成、两种修复流程和给定错误路线的修复题都可以用同一套规则。
def score_plan_predictions(
    gold_rows: Sequence[Mapping[str, Any]], pred_rows: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Strict sample_id-aligned scorer (rejects duplicate gold/pred IDs & unknown pred IDs)."""
    # 先按 sample_id 对齐标准题目和预测。多出来的陌生题号报错，少交的答案仍留在总题数里。
    gold_idx = _index_unique(gold_rows, "gold_rows")
    preds = _index_unique(pred_rows, "pred_rows")
    extra = set(preds.keys()) - set(gold_idx.keys())
    if extra:
        raise ContractError(f"Unexpected pred sample_ids not in gold: {sorted(extra)[:5]}")
    n = len(gold_rows)
    if n == 0:
        raise ContractError("Empty gold_rows in score_plan_predictions.")

    # succ 统计到达终点，feas 统计全程可走，opt 统计既到达又走了最短路线。三者使用相同的题数作分母。
    succ = feas = opt = missing = reg = oracle_hits = 0
    rf_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    reason_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    obs5_stats, new_rc6_stats, long_early_eos = [0, 0], [0, 0], [0, 0]
    gnr_decomp: Dict[str, int] = defaultdict(int)
    latencies: List[float] = []

    # 以标准题目为准逐题遍历，顺便按障碍数量、路径难度和是否涉及新坐标等条件统计各组的总题数。
    for g in gold_rows:
        sid = str(g["sample_id"])
        task = TaskView.from_dict(g["task"])
        l_star = int(g["shortest_length"])
        rf = str(g.get("rf_stratum", "unknown"))
        is_obs5 = int(g.get("obstacle_count", 0)) >= 5
        is_rc6 = task.height == 7 and (
            task.start[0] == 6 or task.start[1] == 6 or task.goal[0] == 6 or task.goal[1] == 6
        )
        rf_stats[rf][1] += 1
        if is_obs5:
            obs5_stats[1] += 1
        if is_rc6:
            new_rc6_stats[1] += 1
        if l_star >= 8:
            long_early_eos[1] += 1
        if g.get("exec_result") and g["exec_result"].get("reason"):
            reason_stats[g["exec_result"]["reason"]][1] += 1

        # 找不到对应预测就记为缺失，这道题无法贡献成功次数。
        p = preds.get(sid)
        if p is None:
            missing += 1
            continue
        if p.get("latency_ms") is not None:
            latencies.append(float(p["latency_ms"]))
        # 直接在地图上执行最终动作。只要能到达就算成功，允许走出与参考答案不同的路线。
        final_acts = p.get("final_actions", p.get("predicted_actions", []))
        res = execute(task, final_acts)
        if res.valid:
            succ += 1
            rf_stats[rf][0] += 1
            if is_obs5:
                obs5_stats[0] += 1
            if is_rc6:
                new_rc6_stats[0] += 1
            if g.get("exec_result") and g["exec_result"].get("reason"):
                reason_stats[g["exec_result"]["reason"]][0] += 1
            # 成功后再比较长度。例如最短路要 5 步，走 7 步到达会增加成功数，但不会增加最优数。
            if len(final_acts) == l_star:
                opt += 1
        # 路线安全却没到终点时，额外检查是否可能在长路线中过早输出了停止符。
        elif res.feasible:
            gnr_decomp[classify_gnr_failure(task, final_acts)] += 1
            if l_star >= 8 and len(final_acts) < l_star:
                long_early_eos[0] += 1
        if res.feasible:
            feas += 1
        # 原来的路线已经正确，修复后却失败，记为一次退化（regression）。
        if "initial_actions" in p and execute(task, p["initial_actions"]).valid and not res.valid:
            reg += 1
        # 事后查看候选池中有没有成功路线。模型挑错和所有候选都走不通，是两种不同的失败原因。
        pool = p.get("candidate_pool", [final_acts])
        if any(execute(task, c).valid for c in pool):
            oracle_hits += 1

    # 假如每次都能选中池里的正确路线，就能达到 oracle_sr。它与实际成功率的差就是选择损失。
    sr, oracle_sr = succ / n, oracle_hits / n
    return {
        "n": n,
        "missing": missing,
        "success_rate": sr,
        "feasibility": feas / n,
        "optimality": opt / n,
        "oracle_sr": oracle_sr,
        "selection_loss": oracle_sr - sr,
        "regression_count": reg,
        "regression_rate": reg / n,
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "by_rf_stratum": {k: {"succ": v[0], "n": v[1], "sr": v[0] / v[1]} for k, v in sorted(rf_stats.items())},
        "by_failure_reason": {k: {"succ": v[0], "n": v[1], "sr": v[0] / v[1]} for k, v in sorted(reason_stats.items())},
        "obs5_sr": (obs5_stats[0] / obs5_stats[1]) if obs5_stats[1] else None,
        "new_row_col_6_sr": (new_rc6_stats[0] / new_rc6_stats[1]) if new_rc6_stats[1] else None,
        "long_l8_early_eos_rate": (long_early_eos[0] / long_early_eos[1]) if long_early_eos[1] else None,
        "gnr_failure_decomp": dict(sorted(gnr_decomp.items())),
    }


# ECE 衡量模型说的把握有多准。例如预测约八成可信的路线中，如果真有八成成功，这组的误差就很小。
def _compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Optional[float]:
    if not probs:
        return None
    total = len(probs)
    ece = 0.0
    # 按预测概率分组，再按每组占总样本的比例，加权平均“平均概率”和“实际有效比例”的差距。
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / total) * abs(acc - conf)
    return ece


# 验证题已经给了候选路线，这里评价模型能否正确判断有效性，并在错误题中定位第一处错误。
def score_verification(
    gold_rows: Sequence[Mapping[str, Any]], pred_rows: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Strict sample_id Verifier scorer: Macro-F1, 4 anti-shortcut metrics, 3-bin ECE, latency."""
    gold_idx = _index_unique(gold_rows, "gold_rows")
    preds = _index_unique(pred_rows, "pred_rows")
    extra = set(preds.keys()) - set(gold_idx.keys())
    if extra:
        raise ContractError(f"Unexpected pred sample_ids not in gold: {sorted(extra)[:5]}")
    n = len(gold_rows)
    if n == 0:
        raise ContractError("Empty gold_rows in score_verification.")

    # 以“有效”为正类。例如实际错误却被接受计入 fp_v，实际正确却被拒绝计入 fn_v。
    tp_v = fp_v = fn_v = tn_v = 0
    inv_n = step_ok = joint_ok = 0
    sd_n = sd_det = sd_reason = sd_step = sd_joint = 0
    by_reason: Dict[str, Dict[str, int]] = {
        r: {"n": 0, "det": 0, "reason": 0, "step": 0, "joint": 0} for r in VALID_REASONS
    }
    ece_bins: Dict[str, Tuple[List[float], List[int]]] = {"le5": ([], []), "eq6": ([], []), "ge7": ([], [])}
    twin_groups: Dict[str, List[bool]] = defaultdict(list)
    latencies: List[float] = []

    # exec_result 是离线标好的答案，p 是验证器交出的判定。两边通过题号关联。
    for g in gold_rows:
        er = g["exec_result"]
        gv = bool(er["valid"])
        p = preds.get(str(g["sample_id"]))
        if p is not None and p.get("latency_ms") is not None:
            latencies.append(float(p["latency_ms"]))
        pv = None if p is None else p.get("valid")
        pstep = None if p is None else p.get("step")
        preason = None if p is None else p.get("reason")
        # 缺少置信度时用 0.5 参与校准统计，再按候选长度分组检查长路线的把握是否可靠。
        p_prob = 0.5 if (p is None or p.get("p_valid") is None) else float(p["p_valid"])
        L = len(g["candidate_actions"])
        bkey = "le5" if L <= 5 else ("eq6" if L == 6 else "ge7")
        ece_bins[bkey][0].append(p_prob)
        ece_bins[bkey][1].append(1 if gv else 0)

        # 有效题只需判断对错。错误题还要进一步比较报错步骤和原因。
        if gv:
            if pv is True:
                tp_v += 1
            else:
                fn_v += 1
        else:
            inv_n += 1
            r_true = str(er["reason"])
            by_reason[r_true]["n"] += 1
            # 单独找出“把所有动作相加刚好能到终点，中途却撞墙”的路线。这类题只算总位移就会误判。
            is_sd_coll = False
            if r_true == "collision" and g.get("task") and all(a in MOVES for a in g["candidate_actions"]):
                s_pos, g_pos = g["task"]["start"], g["task"]["goal"]
                dr = sum(MOVES[a][0] for a in g["candidate_actions"])
                dc = sum(MOVES[a][1] for a in g["candidate_actions"])
                is_sd_coll = dr == g_pos[0] - s_pos[0] and dc == g_pos[1] - s_pos[1]
                if is_sd_coll:
                    sd_n += 1
            # 先看能否识别路线无效，再分别统计错误原因和错误步号是否正确。
            if pv is False:
                tn_v += 1
                by_reason[r_true]["det"] += 1
                if is_sd_coll:
                    sd_det += 1
                if preason == r_true:
                    by_reason[r_true]["reason"] += 1
                    if is_sd_coll:
                        sd_reason += 1
                if pstep == er["step"]:
                    step_ok += 1
                    by_reason[r_true]["step"] += 1
                    if is_sd_coll:
                        sd_step += 1
                    # 只有步号和原因同时正确，才计入联合命中。例如看出第 3 步有错却把碰撞说成越界，就不能得这一分。
                    if preason == r_true:
                        joint_ok += 1
                        by_reason[r_true]["joint"] += 1
                        if is_sd_coll:
                            sd_joint += 1
            else:
                fp_v += 1

        # 把同一对相似题放到一起，稍后检查是否两条都判断正确，避免只靠猜一个类别得分。
        tid = g.get("twin_pair_id")
        if tid:
            exact_ok = (pv is True) if gv else (pv is False and pstep == er["step"] and preason == er["reason"])
            twin_groups[tid].append(exact_ok)

    for tid, members in twin_groups.items():
        if len(members) != 2:
            raise ContractError(f"Incomplete gold twin pair {tid!r}: expected 2 members, got {len(members)}")

    # F1 同时考虑漏掉多少正确答案和误收多少错误答案。没有可计算的正例时这里返回 0。
    def _f1(tp: int, fp: int, fn: int) -> float:
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    # 对有效和无效分别算一次 F1，再等权平均，避免样本多的那类主导总分。
    macro_f1 = 0.5 * (_f1(tp_v, fp_v, fn_v) + _f1(tn_v, fn_v, fp_v))
    valid_total = tp_v + fn_v
    valid_false_reject = (fn_v / valid_total) if valid_total else 0.0
    twins_both_ok = sum(1 for v in twin_groups.values() if all(v))
    return {
        "n": n,
        "macro_f1": macro_f1,
        "valid_false_reject_rate": valid_false_reject,
        "valid_fp_rate": valid_false_reject,  # 有效路线被误拒的比例
        "invalid_false_accept_rate": (fp_v / inv_n) if inv_n else 0.0,
        "invalid_recall": (tn_v / inv_n) if inv_n else 0.0,
        "first_error_step_acc": (step_ok / inv_n) if inv_n else 0.0,
        "joint_step_reason_acc": (joint_ok / inv_n) if inv_n else 0.0,
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "by_reason": {
            r: {
                "n": d["n"],
                "invalid_det": d["det"] / d["n"] if d["n"] else 0.0,
                "reason_recall": d["reason"] / d["n"] if d["n"] else 0.0,
                "step_acc": d["step"] / d["n"] if d["n"] else 0.0,
                "joint_acc": d["joint"] / d["n"] if d["n"] else 0.0,
            }
            for r, d in by_reason.items()
        },
        "twins_pair_n": len(twin_groups),
        "twins_joint_pair_acc": (twins_both_ok / len(twin_groups)) if twin_groups else None,
        "same_disp_collision_n": sd_n,
        "same_disp_coll_invalid_det_rate": (sd_det / sd_n) if sd_n else None,
        "same_disp_coll_reason_recall": (sd_reason / sd_n) if sd_n else None,
        "same_disp_coll_step_acc": (sd_step / sd_n) if sd_n else None,
        "same_disp_coll_joint_acc": (sd_joint / sd_n) if sd_n else None,
        "ece_l_le_5": _compute_ece(*ece_bins["le5"]),
        "ece_l_6": _compute_ece(*ece_bins["eq6"]),
        "ece_l_ge_7": _compute_ece(*ece_bins["ge7"]),
    }


# 只使用开发集比较候选基础模型，正式测试在主模型确定之后进行。
def select_primary_model(dev_candidates: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Select primary backbone strictly on >=2 unrounded dev baseline composites."""
    if len(dev_candidates) < 2:
        raise ContractError(f"Official rule requires >=2 baseline models, got {len(dev_candidates)}.")
    ranked = []
    for name, m in dev_candidates.items():
        # 对直接生成成功率、验证 Macro-F1、受控修复成功率取等权平均。先用完整精度排名，再为报告显示做舍入。
        score = (float(m["sr_g"]) + float(m["f1_v"]) + float(m["sr_ctrl_e"])) / 3.0
        ranked.append(
            {
                "run_id": name,
                "model_id": m.get("model_id", name),
                "composite": score,
                "sr_g": float(m["sr_g"]),
                "f1_v": float(m["f1_v"]),
                "sr_ctrl_e": float(m["sr_ctrl_e"]),
            }
        )
    ranked.sort(key=lambda x: (-x["composite"], x["run_id"]))
    return {"primary_run_id": ranked[0]["run_id"], "primary_model_id": ranked[0]["model_id"], "ranking": ranked}


# 配对 Bootstrap 用来估计两个系统的成绩差有多稳定。重复抽取环境组，观察换一批题时差值怎样变化。
def cluster_paired_bootstrap(
    items_a: Sequence[Mapping[str, Any]],
    items_b: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Strict D4 canonical_env_hash clustered paired bootstrap (exact ID & cluster equality)."""
    # 先确认两套系统做了同一批题，否则比较中会混入题目难度的差别。
    map_a = _index_unique(items_a, "items_a")
    map_b = _index_unique(items_b, "items_b")
    if set(map_a.keys()) != set(map_b.keys()):
        raise ContractError("Bootstrap requires exact identical sample_id sets in items_a and items_b.")
    by_cluster: Dict[str, List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    paired_a: List[Mapping[str, Any]] = []
    paired_b: List[Mapping[str, Any]] = []
    # 同题还必须属于同一地图组。旋转或翻转后等价的布局放在一起，后面作为整体抽取。
    for sid in sorted(map_a.keys()):
        a, b = map_a[sid], map_b[sid]
        ca, cb = str(a["canonical_env_hash"]), str(b["canonical_env_hash"])
        if ca != cb:
            raise ContractError(f"Bootstrap canonical_env_hash mismatch on {sid}: {ca} != {cb}")
        by_cluster[ca].append((a, b))
        paired_a.append(a)
        paired_b.append(b)
    clusters = sorted(by_cluster.keys())
    rng = random.Random(seed)
    diffs: List[float] = []
    # 每轮有放回地抽取若干组。同一组可被抽到多次，两个系统总是同步取出相同的题。
    for _ in range(n_resamples):
        sa, sb = [], []
        for _ in range(len(clusters)):
            c = clusters[rng.randrange(len(clusters))]
            for pa, pb in by_cluster[c]:
                sa.append(pa)
                sb.append(pb)
        diffs.append(metric_fn(sa) - metric_fn(sb))
    diffs.sort()
    # 正式差值用原始完整样本计算。重采样差值排序后取两端的 2.5% 和 97.5% 位置，作为约 95% 的区间。
    obs = metric_fn(paired_a) - metric_fn(paired_b)
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return {"diff": obs, "ci95_low": lo, "ci95_high": hi, "n_clusters": len(clusters)}
