"""sample_id-aligned evaluation, 4-metric anti-shortcut collision scoring, 3-bin length ECE,
cross-tabulated dist=1 decomposition, strict D4-clustered paired Bootstrap, and
atomic append-only ComputeLedger with immutable V2 7.15h opening balance.
"""

from __future__ import annotations

# =============================================================================
# 模块 5（v3/eval.py）：全项目算力账本、sample_id 严格对齐评分与 D4 聚类 Bootstrap
# 核心职责：
#   1. ComputeLedger：单一追加式算力账本（含不可变 7.15h 历史期初余额与 20 GPU-h 硬上限守卫）
#   2. score_plan_predictions()：严禁 zip()，缺失留分母，统计 SR / 可行率 / 最优率 / 退化数 / 延迟
#   3. score_verification()：统计 Macro-F1、四类错误联合定位、同位移碰撞、3 分箱长度 ECE
#   4. cluster_paired_bootstrap()：按 D4 canonical_env_hash 聚类配对重采样，输出 95% 置信区间
# =============================================================================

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

V2_FROZEN_HISTORICAL_GPU_HOURS = 7.15
PROJECT_GPU_CAP_HOURS = 20.0


# 单一追加式项目算力账本：强制校验第一行历史期初余额（7.15 GPU-h），防止累计超 20 GPU-h 红线
class ComputeLedger:
    """Single append-only V3 ledger with verified immutable V2 7.15h opening balance."""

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
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(opening, ensure_ascii=False) + "\n")
        except FileExistsError:
            self._verify_opening_balance()

    def _read_rows(self) -> List[Dict[str, Any]]:
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ContractError(f"Corrupted/empty compute ledger missing V2 opening balance: {self.path}")
        return [json.loads(ln) for ln in lines]

    def _verify_opening_balance(self) -> None:
        rows = self._read_rows()
        first = rows[0]
        if (
            first.get("entry_type") != "historical_opening_balance"
            or first.get("phase") != "v2_historical"
            or abs(float(first.get("gpu_hours", -1.0)) - V2_FROZEN_HISTORICAL_GPU_HOURS) > 1e-6
        ):
            raise ContractError(f"Compute ledger missing valid V2 7.15h opening entry: {first}")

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
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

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


def _index_unique(rows: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Mapping[str, Any]]:
    idx: Dict[str, Mapping[str, Any]] = {}
    for r in rows:
        sid = str(r["sample_id"])
        if sid in idx:
            raise ContractError(f"Duplicate sample_id {sid!r} in {label}.")
        idx[sid] = r
    return idx


def classify_gnr_failure(task: TaskView, actions: Sequence[str]) -> str:
    """Cross-tabulated decomposition of safe goal_not_reached failures (visited_goal x final_dist)."""
    res = execute(task, actions)
    if res.valid or not res.feasible:
        return "not_safe_gnr"
    visited = task.goal in res.trace[:-1]
    dist = manhattan(res.last_safe_position, task.goal)
    d_tag = f"dist{dist}" if dist <= 2 else "dist3plus"
    return f"{'passed_goal' if visited else 'never_reached'}_{d_tag}"


# 规划与修复评分器：严格按 sample_id 精确对齐，拒绝重复/多余 ID，同时统计 Oracle 覆盖率与选择损失
def score_plan_predictions(
    gold_rows: Sequence[Mapping[str, Any]], pred_rows: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Strict sample_id-aligned scorer (rejects duplicate gold/pred IDs & unknown pred IDs)."""
    gold_idx = _index_unique(gold_rows, "gold_rows")
    preds = _index_unique(pred_rows, "pred_rows")
    extra = set(preds.keys()) - set(gold_idx.keys())
    if extra:
        raise ContractError(f"Unexpected pred sample_ids not in gold: {sorted(extra)[:5]}")
    n = len(gold_rows)
    if n == 0:
        raise ContractError("Empty gold_rows in score_plan_predictions.")

    succ = feas = opt = missing = reg = oracle_hits = 0
    rf_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    reason_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    obs5_stats, new_rc6_stats, long_early_eos = [0, 0], [0, 0], [0, 0]
    gnr_decomp: Dict[str, int] = defaultdict(int)
    latencies: List[float] = []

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

        p = preds.get(sid)
        if p is None:
            missing += 1
            continue
        if p.get("latency_ms") is not None:
            latencies.append(float(p["latency_ms"]))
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
            if len(final_acts) == l_star:
                opt += 1
        elif res.feasible:
            gnr_decomp[classify_gnr_failure(task, final_acts)] += 1
            if l_star >= 8 and len(final_acts) < l_star:
                long_early_eos[0] += 1
        if res.feasible:
            feas += 1
        if "initial_actions" in p and execute(task, p["initial_actions"]).valid and not res.valid:
            reg += 1
        pool = p.get("candidate_pool", [final_acts])
        if any(execute(task, c).valid for c in pool):
            oracle_hits += 1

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


def _compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Optional[float]:
    if not probs:
        return None
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / total) * abs(acc - conf)
    return ece


# 验证器评分器：计算 Macro-F1、误拒/漏检、首错步+原因联合准确率、同位移碰撞反捷径指标与分长度 ECE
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

    tp_v = fp_v = fn_v = tn_v = 0
    inv_n = step_ok = joint_ok = 0
    sd_n = sd_det = sd_reason = sd_step = sd_joint = 0
    by_reason: Dict[str, Dict[str, int]] = {
        r: {"n": 0, "det": 0, "reason": 0, "step": 0, "joint": 0} for r in VALID_REASONS
    }
    ece_bins: Dict[str, Tuple[List[float], List[int]]] = {"le5": ([], []), "eq6": ([], []), "ge7": ([], [])}
    twin_groups: Dict[str, List[bool]] = defaultdict(list)
    latencies: List[float] = []

    for g in gold_rows:
        er = g["exec_result"]
        gv = bool(er["valid"])
        p = preds.get(str(g["sample_id"]))
        if p is not None and p.get("latency_ms") is not None:
            latencies.append(float(p["latency_ms"]))
        pv = None if p is None else p.get("valid")
        pstep = None if p is None else p.get("step")
        preason = None if p is None else p.get("reason")
        p_prob = 0.5 if (p is None or p.get("p_valid") is None) else float(p["p_valid"])
        L = len(g["candidate_actions"])
        bkey = "le5" if L <= 5 else ("eq6" if L == 6 else "ge7")
        ece_bins[bkey][0].append(p_prob)
        ece_bins[bkey][1].append(1 if gv else 0)

        if gv:
            if pv is True:
                tp_v += 1
            else:
                fn_v += 1
        else:
            inv_n += 1
            r_true = str(er["reason"])
            by_reason[r_true]["n"] += 1
            is_sd_coll = False
            if r_true == "collision" and g.get("task") and all(a in MOVES for a in g["candidate_actions"]):
                s_pos, g_pos = g["task"]["start"], g["task"]["goal"]
                dr = sum(MOVES[a][0] for a in g["candidate_actions"])
                dc = sum(MOVES[a][1] for a in g["candidate_actions"])
                is_sd_coll = dr == g_pos[0] - s_pos[0] and dc == g_pos[1] - s_pos[1]
                if is_sd_coll:
                    sd_n += 1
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
                    if preason == r_true:
                        joint_ok += 1
                        by_reason[r_true]["joint"] += 1
                        if is_sd_coll:
                            sd_joint += 1
            else:
                fp_v += 1

        tid = g.get("twin_pair_id")
        if tid:
            exact_ok = (pv is True) if gv else (pv is False and pstep == er["step"] and preason == er["reason"])
            twin_groups[tid].append(exact_ok)

    for tid, members in twin_groups.items():
        if len(members) != 2:
            raise ContractError(f"Incomplete gold twin pair {tid!r}: expected 2 members, got {len(members)}")

    def _f1(tp: int, fp: int, fn: int) -> float:
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    macro_f1 = 0.5 * (_f1(tp_v, fp_v, fn_v) + _f1(tn_v, fn_v, fp_v))
    valid_total = tp_v + fn_v
    valid_false_reject = (fn_v / valid_total) if valid_total else 0.0
    twins_both_ok = sum(1 for v in twin_groups.values() if all(v))
    return {
        "n": n,
        "macro_f1": macro_f1,
        "valid_false_reject_rate": valid_false_reject,
        "valid_fp_rate": valid_false_reject,  # alias: valid examples falsely flagged invalid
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


# 官方 dev 选型规则：至少比较 2 个匹配基线，严格使用未舍入三分量均值 (G + V + Ctrl_E) / 3 排序
def select_primary_model(dev_candidates: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Select primary backbone strictly on >=2 unrounded dev baseline composites."""
    if len(dev_candidates) < 2:
        raise ContractError(f"Official rule requires >=2 baseline models, got {len(dev_candidates)}.")
    ranked = []
    for name, m in dev_candidates.items():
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


# 按 D4 规范布局哈希分簇的配对 Bootstrap：评估环境抽样不确定性（默认 2,000 次重采样，seed=42）
def cluster_paired_bootstrap(
    items_a: Sequence[Mapping[str, Any]],
    items_b: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Strict D4 canonical_env_hash clustered paired bootstrap (exact ID & cluster equality)."""
    map_a = _index_unique(items_a, "items_a")
    map_b = _index_unique(items_b, "items_b")
    if set(map_a.keys()) != set(map_b.keys()):
        raise ContractError("Bootstrap requires exact identical sample_id sets in items_a and items_b.")
    by_cluster: Dict[str, List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    paired_a: List[Mapping[str, Any]] = []
    paired_b: List[Mapping[str, Any]] = []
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
    for _ in range(n_resamples):
        sa, sb = [], []
        for _ in range(len(clusters)):
            c = clusters[rng.randrange(len(clusters))]
            for pa, pb in by_cluster[c]:
                sa.append(pa)
                sb.append(pb)
        diffs.append(metric_fn(sa) - metric_fn(sb))
    diffs.sort()
    obs = metric_fn(paired_a) - metric_fn(paired_b)
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return {"diff": obs, "ci95_low": lo, "ci95_high": hi, "n_clusters": len(clusters)}
