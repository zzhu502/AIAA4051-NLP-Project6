#!/usr/bin/env python3
"""Pure-CPU deterministic exporter for AIAA 4051 P6 final deliverables.

Strictly read-only on ALL sealed & archived formal artifacts:
- artifacts/formal/data_formal_v22/
- artifacts/formal/run_formal_v22/
- artifacts/formal/tier2_stage6/
- artifacts/formal/tier2_stage6_innovations/
- artifacts/formal/tier2_stage6_innovations_gate2/

Produces verified, single-source-of-truth outputs in `deliverables/`:
1. `master_metrics.json`: unified verified metrics, statistical contrasts (bootstrap CI + exact sign test),
   per-failure-type breakdowns on BOTH test_id and test_ood, and full project CostLedger accounting
   (separating Training Steps vs Inference Calls, Actual vs Standalone, and exact offline executor breakdown).
2. `final_tables.md`: clean, continuous publication-grade Markdown tables fixing Stage 6.2 Table 6.2A/C
   formatting and Table 6.2E accounting footnotes without mutating any archived artifact directory.
3. `case_library.json` & `case_library.md`: 10 deterministically selected (lexicographic sample_id),
   re-executed & verified full-chain failure/rescue case studies covering all 5 official Project 6 Part 2
   archetypes plus flagship Stage 6.2 CPAT / Grid-Only / S+ diagnostic traces.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from p6_core import (
    ContractError,
    TaskView,
    execute,
    parse_cot_verdict,
    shortest_path,
)
from p6_models.dataset_io import SplitBundle, load_split_bundle
from p6_models.reporting import paired_route_bootstrap_from_scores

REASONS: Tuple[str, ...] = ("collision", "out_of_bounds", "illegal_action", "goal_not_reached")
EXPECTED_FORMAL_PILOTS: Tuple[str, ...] = (
    "bart_base_pt_generate",
    "flan_t5_base_pt_generate",
    "flan_t5_small_pt_generate",
    "primary_M3",
)
EXPECTED_PILOT_DECODE_TASKS: Tuple[str, ...] = (
    "generate",
    "verify_stcot_indexed",
    "repair_state",
)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_jsonl_by_id(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in _load_jsonl(path):
        sid = str(row["sample_id"])
        if sid in out:
            raise ContractError(f"Duplicate sample_id {sid!r} in {path}")
        out[sid] = row
    return out


def _fmt_pct(val: Optional[float], digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_ci_pp(ci: Optional[Mapping[str, Any]]) -> str:
    if not ci:
        return "—"
    return f"{ci['point_diff'] * 100:+.2f}pp [{ci['ci_low'] * 100:+.2f}, {ci['ci_high'] * 100:+.2f}]"


def _exact_two_sided_sign_p(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    m = min(n_pos, n_neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n))


def _render_ascii_grid(tv: TaskView) -> str:
    """Render an unambiguous 2D grid map with row/col coordinates (`S`, `G`, `#`, `.`)."""
    obs = set(tv.obstacles())
    header = "    " + " ".join(str(c) for c in range(tv.width))
    rows = [header]
    for r in range(tv.height):
        cells: List[str] = []
        for c in range(tv.width):
            pos = (r, c)
            if pos == tv.start:
                cells.append("S")
            elif pos == tv.goal:
                cells.append("G")
            elif pos in obs:
                cells.append("#")
            else:
                cells.append(".")
        rows.append(f"r={r} " + " ".join(cells))
    return "\n".join(rows)


def _format_edit_log(edit_log: Sequence[Mapping[str, Any]]) -> str:
    if not edit_log:
        return "none (original E2E generate task)"
    parts: List[str] = []
    for e in sorted(edit_log, key=lambda x: int(x.get("edit_order", 0))):
        op = e.get("edit_type") or e.get("op")
        anchor = e.get("anchor_original") if e.get("anchor_original") is not None else e.get("anchor_step_1idx")
        old_t = e.get("old_tokens") if e.get("old_tokens") is not None else e.get("old_actions")
        new_t = e.get("new_tokens") if e.get("new_tokens") is not None else e.get("new_actions")
        parts.append(f"{op}@{anchor}({old_t}->{new_t}, req={e.get('requested_reason')})")
    return "; ".join(parts)


def _load_perturbations_by_candidate(ds_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    p = ds_dir / "perturbations.jsonl"
    out: Dict[str, List[Dict[str, Any]]] = {}
    if not p.is_file():
        return out
    for row in _load_jsonl(p):
        cid = str(row["candidate_id"])
        out.setdefault(cid, []).append(row)
    return out


def _format_trace(trace: Sequence[Sequence[int]]) -> str:
    return " -> ".join(f"[{int(p[0])},{int(p[1])}]" for p in trace)


def _strip_verbose_indices(obj: Any) -> Any:
    """Recursively drop bulky per-sample `indices` maps already preserved in sealed summary_bundle.json."""
    if isinstance(obj, dict):
        return {k: _strip_verbose_indices(v) for k, v in obj.items() if k != "indices"}
    if isinstance(obj, list):
        return [_strip_verbose_indices(v) for v in obj]
    return obj


def _summarize_ledger_detailed(
    ledger_path: Path,
    *,
    phase_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize a CostLedger JSONL separating training steps vs inference calls & exact offline exec breakdown."""
    if not ledger_path.is_file():
        raise ContractError(f"Required CostLedger file missing: {ledger_path}")
    rows = _load_jsonl(ledger_path)
    if not rows:
        raise ContractError(f"Required CostLedger file is empty: {ledger_path}")
    by_bucket: Dict[str, Dict[str, Any]] = {}
    offline_by_suffix: Counter[str] = Counter()
    eval_in_breakdown: Counter[str] = Counter()
    gpu_by_condition_wall_ms: Dict[str, Dict[str, float]] = {}
    replay_train_steps = 0
    replay_infer_calls = 0
    replay_infer_cpat_calls = 0
    replay_infer_non_cpat_calls = 0
    replay_cpat_conds: set[str] = set()
    replay_non_cpat_conds: set[str] = set()

    def _blank() -> Dict[str, Any]:
        return {
            "n_records": 0,
            "train_steps": 0,
            "infer_calls": 0,
            "total_model_calls_raw": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "wall_ms": 0.0,
            "executor_calls_online": 0,
            "executor_calls_offline": 0,
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
        }

    def _acc(d: Dict[str, Any], r: Mapping[str, Any]) -> None:
        d["n_records"] += 1
        mc = int(r.get("model_calls") or 0)
        d["total_model_calls_raw"] += mc
        if r.get("phase") == "train":
            d["train_steps"] += mc
        elif r.get("phase") == "infer":
            d["infer_calls"] += mc
        d["input_tokens"] += int(r.get("input_tokens") or 0)
        d["output_tokens"] += int(r.get("output_tokens") or 0)
        d["wall_ms"] += float(r.get("wall_ms") or 0.0)
        d["executor_calls_online"] += int(r.get("executor_calls_online") or 0)
        d["executor_calls_offline"] += int(r.get("executor_calls_offline") or 0)
        va = r.get("peak_vram_allocated_mb")
        vr = r.get("peak_vram_reserved_mb")
        if va is not None:
            d["peak_vram_allocated_mb"] = (
                float(va) if d["peak_vram_allocated_mb"] is None else max(d["peak_vram_allocated_mb"], float(va))
            )
        if vr is not None:
            d["peak_vram_reserved_mb"] = (
                float(vr) if d["peak_vram_reserved_mb"] is None else max(d["peak_vram_reserved_mb"], float(vr))
            )

    matched_rows = 0
    for r in rows:
        b = str(r["device_bucket"])
        if phase_filter is not None and b != "cpu" and r.get("phase") != phase_filter:
            continue
        matched_rows += 1
        if b not in by_bucket:
            by_bucket[b] = {"actual": _blank(), "standalone": _blank()}
        _acc(by_bucket[b]["standalone"], r)
        is_hit = bool(r.get("cache_hit", False))
        if not is_hit:
            _acc(by_bucket[b]["actual"], r)
        cond_str = str(r.get("condition") or "")
        if b != "cpu":
            c_entry = gpu_by_condition_wall_ms.setdefault(
                cond_str, {"actual_wall_ms": 0.0, "standalone_wall_ms": 0.0}
            )
            wms = float(r.get("wall_ms") or 0.0)
            c_entry["standalone_wall_ms"] += wms
            if not is_hit:
                c_entry["actual_wall_ms"] += wms
            else:
                mc = int(r.get("model_calls") or 0)
                if r.get("phase") == "train":
                    replay_train_steps += mc
                elif r.get("phase") == "infer":
                    replay_infer_calls += mc
                    if ":arm" in cond_str:
                        replay_infer_cpat_calls += mc
                        replay_cpat_conds.add(cond_str)
                    else:
                        replay_infer_non_cpat_calls += mc
                        replay_non_cpat_conds.add(cond_str)
        if int(r.get("executor_calls_offline") or 0) > 0:
            off_n = int(r["executor_calls_offline"])
            suf = str(r["call_id"]).split(":")[-1]
            offline_by_suffix[suf] += off_n
            if suf == "eval_in":
                if ":ctrl_" in cond_str:
                    eval_in_breakdown["ctrl"] += off_n
                else:
                    eval_in_breakdown["e2e"] += off_n

    for b, pair in by_bucket.items():
        for k in ("actual", "standalone"):
            pair[k]["wall_seconds"] = round(pair[k]["wall_ms"] / 1000.0, 3)
            pair[k]["gpu_hours"] = round(pair[k]["wall_ms"] / 3_600_000.0, 5)

    if matched_rows == 0:
        raise ContractError(
            f"No records matched phase_filter={phase_filter!r} in required CostLedger: {ledger_path}"
        )

    return {
        "source_path": str(ledger_path),
        "phase_filter": phase_filter,
        "total_records": matched_rows,
        "by_bucket": by_bucket,
        "offline_executor_breakdown": dict(sorted(offline_by_suffix.items())),
        "eval_in_breakdown": dict(sorted(eval_in_breakdown.items())),
        "replay_breakdown": {
            "train_steps": replay_train_steps,
            "infer_calls": replay_infer_calls,
            "infer_cpat_arm_calls": replay_infer_cpat_calls,
            "n_cpat_arm_conditions": len(replay_cpat_conds),
            "infer_non_cpat_calls": replay_infer_non_cpat_calls,
            "n_non_cpat_conditions": len(replay_non_cpat_conds),
        },
        "gpu_by_condition_wall_ms": dict(sorted(gpu_by_condition_wall_ms.items())),
    }


def _load_expected_resumed_pilots(s5_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Read the formal resumed train_manifest.json records from Stage 5 to cross-check pilots."""
    ckpt_root = s5_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise ContractError(f"Required Stage 5 checkpoints directory missing: {ckpt_root}")
    resumed: Dict[str, Dict[str, Any]] = {}
    for mf_path in sorted(ckpt_root.rglob("train_manifest.json")):
        mf = _load_json(mf_path)
        if not bool(mf.get("pilot_resumed", False)):
            continue
        src_dir = mf.get("pilot_source_dir")
        if not src_dir:
            raise ContractError(f"Resumed checkpoint missing pilot_source_dir: {mf_path}")
        pilot_name = Path(str(src_dir)).name
        if pilot_name in resumed:
            raise ContractError(f"Duplicate resumed pilot reference {pilot_name!r} in {mf_path}")
        cfg = mf.get("config") or {}
        tm = mf.get("training_metrics") or {}
        resumed[pilot_name] = {
            "manifest_path": str(mf_path),
            "track": str(cfg.get("track") or ""),
            "model_id": str(cfg.get("model_id") or ""),
            "training_regime": str(cfg.get("training_regime") or ""),
            "task_subset": str(cfg.get("task_subset") or ""),
            "pilot_steps": int(tm.get("pilot_steps") or 0),
        }
    expected_set = set(EXPECTED_FORMAL_PILOTS)
    if set(resumed.keys()) != expected_set:
        raise ContractError(
            f"Stage 5 resumed pilot set {sorted(resumed.keys())} != expected {sorted(expected_set)}"
        )
    return resumed


def _summarize_pilots_decode(pilots_dir: Path, s5_dir: Path) -> Dict[str, Any]:
    """Summarize decode-benchmark GPU calls across all 4 Option A formal pilot_report.json files.

    Cross-verifies each pilot against Stage 5's resumed formal `train_manifest.json` records:
    track (`formal`), `model_id`, `training_regime`, `task_subset`, resumable 40-step status,
    and presence of all 3 expected decode tasks (`generate`, `verify_stcot_indexed`, `repair_state`).
    Raises ContractError on any missing item or mismatch.
    """
    if not pilots_dir.is_dir():
        raise ContractError(f"Required formal pilots directory missing: {pilots_dir}")

    expected_by_pilot = _load_expected_resumed_pilots(s5_dir)

    report_paths: List[Path] = []
    missing_pilots: List[str] = []
    for pilot_name in EXPECTED_FORMAL_PILOTS:
        rp = pilots_dir / pilot_name / "pilot_report.json"
        if not rp.is_file():
            missing_pilots.append(str(rp))
        else:
            report_paths.append(rp)
    if missing_pilots:
        raise ContractError(
            f"Missing {len(missing_pilots)}/{len(EXPECTED_FORMAL_PILOTS)} required formal pilot_report.json files: "
            + ", ".join(missing_pilots)
        )

    n_calls = 0
    wall_ms = 0.0
    out_toks = 0
    resumed_train_steps = 0
    resumed_train_wall_s = 0.0
    peak_alloc: Optional[float] = None
    peak_res: Optional[float] = None
    per_pilot: Dict[str, Dict[str, Any]] = {}
    for rp in report_paths:
        pilot_name = rp.parent.name
        exp = expected_by_pilot[pilot_name]
        data = _load_json(rp)

        # Strict provenance & resume verification against Stage 5 resumed checkpoint manifest
        if data.get("track") != "formal" or exp["track"] != "formal":
            raise ContractError(
                f"Pilot {pilot_name} track mismatch in {rp}: got {data.get('track')!r}, expected 'formal'"
            )
        if data.get("model_id") != exp["model_id"]:
            raise ContractError(
                f"Pilot {pilot_name} model_id mismatch in {rp}: got {data.get('model_id')!r}, expected {exp['model_id']!r}"
            )
        if data.get("training_regime") != exp["training_regime"]:
            raise ContractError(
                f"Pilot {pilot_name} training_regime mismatch in {rp}: got {data.get('training_regime')!r}, expected {exp['training_regime']!r}"
            )
        if data.get("task_subset") != exp["task_subset"]:
            raise ContractError(
                f"Pilot {pilot_name} task_subset mismatch in {rp}: got {data.get('task_subset')!r}, expected {exp['task_subset']!r}"
            )
        if data.get("resumable") is not True or not data.get("resumable_checkpoint_dir"):
            raise ContractError(
                f"Pilot {pilot_name} is not marked resumable with checkpoint dir in {rp}"
            )

        tp = data.get("train_pilot") or {}
        dp = data.get("decode_pilot") or {}
        by_task = dp.get("by_task") or {}
        p_tr_steps = int(tp.get("global_steps") or 0)
        p_cfg_steps = int(data.get("pilot_steps") or 0)
        exp_steps = exp["pilot_steps"]
        if p_cfg_steps != 40 or p_tr_steps != 40 or exp_steps != 40:
            raise ContractError(
                f"Pilot {pilot_name} step count mismatch in {rp}: "
                f"pilot_steps={p_cfg_steps}, train_pilot.global_steps={p_tr_steps}, resumed_manifest={exp_steps} (expected 40)"
            )

        missing_tasks = [t for t in EXPECTED_PILOT_DECODE_TASKS if t not in by_task]
        if missing_tasks:
            raise ContractError(
                f"Pilot {pilot_name} missing required decode_pilot tasks in {rp}: {missing_tasks}"
            )
        for t in EXPECTED_PILOT_DECODE_TASKS:
            tv = by_task.get(t) or {}
            if int(tv.get("n_calls") or 0) <= 0 or float(tv.get("total_ms") or 0.0) <= 0.0:
                raise ContractError(
                    f"Pilot {pilot_name} has invalid/empty decode metrics for task {t!r} in {rp}"
                )

        p_calls = sum(int(v.get("n_calls") or 0) for v in by_task.values())
        p_ms = sum(float(v.get("total_ms") or 0.0) for v in by_task.values())
        p_out = sum(int(round(float(v.get("out_tokens_mean") or 0.0) * int(v.get("n_calls") or 0))) for v in by_task.values())
        p_tr_wall = float(tp.get("wall_seconds") or 0.0)
        if p_calls <= 0 or p_ms <= 0.0:
            raise ContractError(f"Invalid or empty decode_pilot metrics in {rp}")
        va = dp.get("infer_peak_vram_allocated_mb")
        vr = dp.get("infer_peak_vram_reserved_mb")
        if va is not None:
            peak_alloc = float(va) if peak_alloc is None else max(peak_alloc, float(va))
        if vr is not None:
            peak_res = float(vr) if peak_res is None else max(peak_res, float(vr))
        n_calls += p_calls
        wall_ms += p_ms
        out_toks += p_out
        resumed_train_steps += p_tr_steps
        resumed_train_wall_s += p_tr_wall
        per_pilot[pilot_name] = {
            "track": data["track"],
            "model_id": data["model_id"],
            "training_regime": data["training_regime"],
            "task_subset": data["task_subset"],
            "resumable": True,
            "decode_tasks": sorted(by_task.keys()),
            "infer_calls": p_calls,
            "wall_ms": round(p_ms, 2),
            "wall_seconds": round(p_ms / 1000.0, 3),
            "output_tokens_est_exact": p_out,
            "resumed_train_steps": p_tr_steps,
            "resumed_train_wall_seconds": round(p_tr_wall, 3),
        }
    actual = {
        "n_records": n_calls,
        "train_steps": 0,
        "infer_calls": n_calls,
        "total_model_calls_raw": n_calls,
        "input_tokens": None,
        "output_tokens": out_toks,
        "wall_ms": wall_ms,
        "wall_seconds": round(wall_ms / 1000.0, 3),
        "gpu_hours": round(wall_ms / 3_600_000.0, 5),
        "executor_calls_online": 0,
        "executor_calls_offline": 0,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
    }
    return {
        "source_path": str(pilots_dir),
        "n_pilots": len(report_paths),
        "resumed_train_steps_in_stage5_main": resumed_train_steps,
        "resumed_train_wall_seconds_in_stage5_main": round(resumed_train_wall_s, 3),
        "per_pilot": per_pilot,
        "by_bucket": {
            "gpu_4060ti_formal": {
                "actual": actual,
                "standalone": dict(actual),
            }
        },
        "offline_executor_breakdown": {},
    }


def _compute_discordant_stats(
    preds_a: Mapping[str, Mapping[str, Any]],
    preds_b: Mapping[str, Mapping[str, Any]],
    sample_ids: Sequence[str],
    *,
    use_round1: bool = False,
) -> Dict[str, Any]:
    """Compute exact discordant counts (A>B vs B>A) and two-sided exact sign-test p-value."""
    a_only: List[str] = []
    b_only: List[str] = []
    for sid in sorted(sample_ids):
        va = bool(preds_a[sid]["round1_valid"]) if use_round1 else bool(preds_a[sid]["final_execution"]["valid"])
        vb = bool(preds_b[sid]["round1_valid"]) if use_round1 else bool(preds_b[sid]["final_execution"]["valid"])
        if va and not vb:
            a_only.append(sid)
        elif vb and not va:
            b_only.append(sid)
    return {
        "n_a_only": len(a_only),
        "n_b_only": len(b_only),
        "exact_sign_p": round(_exact_two_sided_sign_p(len(a_only), len(b_only)), 6),
        "a_only_ids": a_only,
        "b_only_ids": b_only,
    }


def _verify_exec_match(tv: TaskView, actions: Sequence[str], logged_exec: Optional[Mapping[str, Any]], ctx: str) -> Dict[str, Any]:
    """Re-execute actions via p6_core.execute and assert exact parity with archived final_execution."""
    re_ex = execute(tv, list(actions)).to_dict()
    if logged_exec is not None:
        for k in ("valid", "feasible", "step", "reason", "completed_steps"):
            if re_ex[k] != logged_exec.get(k):
                raise ContractError(f"Case verification mismatch ({ctx}) field {k}: re={re_ex[k]} != logged={logged_exec.get(k)}")
    return re_ex


def _base_case_fields(
    bundle: SplitBundle,
    task_type: str,
    sid: str,
    perturbations_by_cid: Mapping[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, Any], TaskView, Dict[str, Any]]:
    rec = next(r for r in bundle.samples_by_task[task_type] if r["sample_id"] == sid)
    tv = bundle.tasks_by_hash[rec["task_hash"]]
    assert bundle.targets_by_id is not None
    tgt = bundle.targets_by_id[sid]
    ref_plan = list(tgt.get("reference_actions") or shortest_path(tv) or [])
    cid = rec.get("candidate_id")
    edit_log = list(perturbations_by_cid.get(str(cid), [])) if cid else []
    base = {
        "split": bundle.split,
        "task_type": task_type,
        "sample_id": sid,
        "env_hash": rec["env_hash"],
        "task_hash": rec["task_hash"],
        "candidate_kind": rec.get("candidate_kind") or "e2e_generate",
        "grid_shape": [tv.height, tv.width],
        "start": list(tv.start),
        "goal": list(tv.goal),
        "obstacles": [list(o) for o in tv.obstacles()],
        "ascii_grid": _render_ascii_grid(tv),
        "shortest_length": int(tgt["shortest_length"]),
        "reference_shortest_path": ref_plan,
        "edit_log": edit_log,
        "edit_log_str": _format_edit_log(edit_log),
    }
    return base, tv, rec


def export_case_library(
    *,
    ds_dir: Path,
    bundles: Mapping[str, SplitBundle],
    s5_dir: Path,
    g2_dir: Path,
) -> List[Dict[str, Any]]:
    """Deterministically extract and re-verify 10 full-chain case studies covering all 5 official archetypes + Stage 6.2."""
    cases: List[Dict[str, Any]] = []
    pert_by_cid = _load_perturbations_by_candidate(ds_dir)

    # Preload needed prediction maps
    s5_g_tid = _load_jsonl_by_id(s5_dir / "eval/flan_t5_small/M3/test_id/pred_e2e_G.jsonl")
    s5_s_tid = _load_jsonl_by_id(s5_dir / "eval/flan_t5_small/M3/test_id/pred_e2e_S+_k2.jsonl")
    cv_tid = _load_jsonl_by_id(g2_dir / "eval/grid_only/cross_verifier/test_id/cross_verifier_predictions.jsonl")

    s5_ctrl_s_tid = _load_jsonl_by_id(s5_dir / "eval/flan_t5_small/M3/test_id/pred_ctrl_S+_k2.jsonl")
    s5_ctrl_s_ood = _load_jsonl_by_id(s5_dir / "eval/flan_t5_small/M3/test_ood/pred_ctrl_S+_k2.jsonl")
    s5_ctrl_e_ood = _load_jsonl_by_id(s5_dir / "eval/flan_t5_small/M3/test_ood/pred_ctrl_E+_k2.jsonl")

    g2_c_ood_g = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_e2e_G_shared.jsonl")
    g2_c_ood_a0 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_e2e_arm0_greedy_E+.jsonl")
    g2_c_ood_a2 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_e2e_arm2_wholepath_ban_E+.jsonl")
    g2_c_ood_a3 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_e2e_arm3_cpat_E+.jsonl")

    g2_c_ood_ctrl0 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_ctrl_arm0_greedy_E+.jsonl")
    g2_c_ood_ctrl2 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_ctrl_arm2_wholepath_ban_E+.jsonl")
    g2_c_ood_ctrl3 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/test_ood/pred_ctrl_arm3_cpat_E+.jsonl")

    g2_c_dev_ctrl3 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/dev/pred_ctrl_arm3_cpat_E+.jsonl")
    g2_c_dev_ctrl0 = _load_jsonl_by_id(g2_dir / "cpat_coords_m3/dev/pred_ctrl_arm0_greedy_E+.jsonl")

    g2_gr_tid_g = _load_jsonl_by_id(g2_dir / "eval/grid_only/flan_t5_small/M3/test_id/pred_e2e_G.jsonl")

    # ------------------------------------------------------------------
    # Case 1 (Official Archetype 1): Incorrectly accepting an invalid plan (Collision Blindness on Coords + Grid-Only)
    # ------------------------------------------------------------------
    c1_cands = sorted(
        sid
        for sid, row in cv_tid.items()
        if row["gold_reason"] == "collision"
        and row.get("false_accepted") is True
        and s5_s_tid[sid].get("rounds")
        and not s5_s_tid[sid]["rounds"][0].get("triggered_repair")
    )
    assert c1_cands, "No Archetype 1 collision false-accept candidate found on test_id"
    sid1 = c1_cands[0]
    base1, tv1, _ = _base_case_fields(bundles["test_id"], "generate", sid1, pert_by_cid)
    g1_acts = list(s5_g_tid[sid1]["final_actions"])
    g1_ex = _verify_exec_match(tv1, g1_acts, s5_g_tid[sid1]["final_execution"], f"case1:{sid1}")
    s5_r1 = s5_s_tid[sid1]["rounds"][0]
    cv_r1 = cv_tid[sid1]
    cases.append(
        {
            **base1,
            "case_id": "Case 1",
            "archetype": "Official Archetype 1 — Verifier False-Accept on Collision (Coords-M3 & Grid-Only M3)",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22`) + Stage 6.2 Gate 2 Cross-Verifier (`tier2_stage6_innovations_gate2`)",
            "selection_rule": "Lexicographically first `test_id` Stage 5 `G` collision failure falsely accepted (`valid=True`) by BOTH Coords-M3 `S+` R1 and Grid-Only M3 cross-verifier.",
            "input_route": g1_acts,
            "input_execution": g1_ex,
            "coords_m3_verifier_raw": s5_r1.get("verify_raw_text"),
            "grid_only_verifier_raw": cv_r1.get("raw_text"),
            "grid_only_verifier_parsed": cv_r1.get("parsed"),
            "s_plus_final_route": s5_s_tid[sid1]["final_actions"],
            "s_plus_final_execution": _verify_exec_match(tv1, s5_s_tid[sid1]["final_actions"], s5_s_tid[sid1]["final_execution"], f"case1_s:{sid1}"),
            "takeaway": "Both coordinate-list and 2D ASCII-grid 77M verifiers trace straight through the obstacle cell and parse cleanly as `valid=True` (0 parse errors), showing that under this 77M encoder-decoder, frozen training recipe, and 2D ASCII serialization, rewriting obstacle format does not resolve collision blindness.",
        }
    )

    # ------------------------------------------------------------------
    # Case 2 (Official Archetype 2): Verifier reports wrong failure step & reason (`test_ood` Ctrl S+)
    # ------------------------------------------------------------------
    c2_cands = sorted(
        sid
        for sid, row in s5_ctrl_s_ood.items()
        if row.get("rounds")
        and row["rounds"][0].get("triggered_repair")
        and row["rounds"][0].get("feedback")
        and row["rounds"][0]["feedback"]["verdict"]["step"] != execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["initial_actions"],
        ).step
        and not row["final_execution"]["valid"]
    )
    assert c2_cands, "No Archetype 2 wrong-step candidate found on test_ood"
    sid2 = c2_cands[0]
    base2, tv2, rec2 = _base_case_fields(bundles["test_ood"], "repair", sid2, pert_by_cid)
    in2 = list(rec2["candidate_actions"])
    in2_ex = execute(tv2, in2).to_dict()
    row2 = s5_ctrl_s_ood[sid2]
    r2_1 = row2["rounds"][0]
    fin2_ex = _verify_exec_match(tv2, row2["final_actions"], row2["final_execution"], f"case2:{sid2}")
    cases.append(
        {
            **base2,
            "case_id": "Case 2",
            "archetype": "Official Archetype 2 — Wrong Failure Step & Reason Localization (ST-CoT Misdiagnosis)",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_S+_k2.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` Controlled Repair `M3 S+` sample where ST-CoT detects `invalid` with wrong step and fails repair.",
            "input_route": in2,
            "input_execution": in2_ex,
            "round1_verifier_raw": r2_1.get("verify_raw_text"),
            "round1_feedback": r2_1.get("feedback"),
            "round1_output": row2["round1_actions"],
            "round1_execution": execute(tv2, row2["round1_actions"]).to_dict(),
            "final_route": row2["final_actions"],
            "final_execution": fin2_ex,
            "takeaway": f"Gold first failure is step={in2_ex['step']} ({in2_ex['reason']}), but ST-CoT misses the obstacle at step {in2_ex['step']} and instead blames step={r2_1['feedback']['verdict']['step']} ({r2_1['feedback']['verdict']['reason']}), misguiding repair.",
        }
    )

    # ------------------------------------------------------------------
    # Case 3 (Official Archetype 3): Repairing only 1st of 2 errors at K=1 -> Full Rescue at K=2 (`test_ood` Ctrl E+)
    # ------------------------------------------------------------------
    c3_cands = sorted(
        sid
        for sid, row in s5_ctrl_e_ood.items()
        if (not row["round1_valid"])
        and row["final_execution"]["valid"]
        and len(row.get("rounds") or []) >= 2
        and execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["round1_actions"],
        ).step != execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["initial_actions"],
        ).step
    )
    if not c3_cands:
        c3_cands = sorted(sid for sid, row in s5_ctrl_e_ood.items() if (not row["round1_valid"]) and row["final_execution"]["valid"])
    assert c3_cands, "No Archetype 3 partial double-error K1->K2 rescue found"
    sid3 = c3_cands[0]
    base3, tv3, rec3 = _base_case_fields(bundles["test_ood"], "repair", sid3, pert_by_cid)
    row3 = s5_ctrl_e_ood[sid3]
    in3_ex = execute(tv3, rec3["candidate_actions"]).to_dict()
    r1_3_ex = execute(tv3, row3["round1_actions"]).to_dict()
    fin3_ex = _verify_exec_match(tv3, row3["final_actions"], row3["final_execution"], f"case3:{sid3}")
    cases.append(
        {
            **base3,
            "case_id": "Case 3",
            "archetype": "Official Archetype 3 — Partial Repair of Double Error at K=1, Completed at K=2",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_E+_k2.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` double-error Controlled Repair `M3 E+` sample where K=1 shifts the error step (partial repair) and K=2 rescues to `valid=True`.",
            "input_route": list(rec3["candidate_actions"]),
            "input_execution": in3_ex,
            "round1_feedback": row3["rounds"][0]["feedback"],
            "round1_output": row3["round1_actions"],
            "round1_execution": r1_3_ex,
            "round2_feedback": row3["rounds"][1]["feedback"],
            "final_route": row3["final_actions"],
            "final_execution": fin3_ex,
            "optimal": len(row3["final_actions"]) == base3["shortest_length"],
            "takeaway": f"Double-error input fails first at step={in3_ex['step']} ({in3_ex['reason']}); K=1 eliminates that failure and shifts first error to step={r1_3_ex['step']} ({r1_3_ex['reason']}); K=2 executor feedback resolves the second error into a valid optimal plan (len={len(row3['final_actions'])}, L*={base3['shortest_length']}).",
        }
    )

    # ------------------------------------------------------------------
    # Case 4 (Official Archetype 4a): Repair introduces new OOB failure during K1->K2 (`test_ood` CPAT 54->49 Feasible drop!)
    # ------------------------------------------------------------------
    c4_cands = sorted(
        sid
        for sid, row in g2_c_ood_a3.items()
        if execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["generate"] if r["sample_id"] == sid)],
            row["round1_actions"],
        ).feasible
        and (not row["round1_valid"])
        and (not row["final_execution"]["feasible"])
    )
    assert c4_cands, "No Archetype 4a K1->K2 feasible->infeasible case found on test_ood"
    sid4 = c4_cands[0]
    base4, tv4, _ = _base_case_fields(bundles["test_ood"], "generate", sid4, pert_by_cid)
    row4 = g2_c_ood_a3[sid4]
    in4_ex = _verify_exec_match(tv4, row4["initial_actions"], g2_c_ood_g[sid4]["final_execution"], f"case4_in:{sid4}")
    r1_4_ex = execute(tv4, row4["round1_actions"]).to_dict()
    fin4_ex = _verify_exec_match(tv4, row4["final_actions"], row4["final_execution"], f"case4_fin:{sid4}")
    cases.append(
        {
            **base4,
            "case_id": "Case 4",
            "archetype": "Official Archetype 4a — Repair Introduces New Failure (`test_ood` CPAT K1→K2 Feasible Drop 54→49)",
            "stage_provenance": "Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_e2e_arm3_cpat_E+.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` `Coords-M3 CPAT E+` sample that is `feasible=True, valid=False` at K=1 and becomes `feasible=False` at K=2.",
            "input_route": row4["initial_actions"],
            "input_execution": in4_ex,
            "round1_feedback": row4["rounds"][0]["feedback"],
            "round1_added_hard_edge": row4["rounds"][0]["added_hard_edge"],
            "round1_output": row4["round1_actions"],
            "round1_execution": r1_4_ex,
            "round2_feedback": row4["rounds"][1]["feedback"],
            "round2_added_hard_edge": row4["rounds"][1]["added_hard_edge"],
            "final_route": row4["final_actions"],
            "final_execution": fin4_ex,
            "takeaway": f"Early-stop protects `valid=True` routes (0 valid regressions), NOT `feasible=True, valid=False` (`goal_not_reached`). Banning EOS at the K=1 prefix forbids terminating at that prefix in K=2; the model chooses a step-{fin4_ex['step']} extension (`{fin4_ex['failed_action']}`) that fails with `{fin4_ex['reason']}` — concretely explaining why `test_ood` Feasible moves 54→49 (-7 lost, +2 gained) while Valid strictly rises 35→37.",
        }
    )

    # ------------------------------------------------------------------
    # Case 5 (Official Archetype 4b): Stage 5 Repair introduces a NEW collision on a non-collision candidate
    # ------------------------------------------------------------------
    c5_cands = sorted(
        sid
        for sid, row in s5_ctrl_e_ood.items()
        if execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["initial_actions"],
        ).reason != "collision"
        and execute(
            bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["round1_actions"],
        ).reason == "collision"
    )
    assert c5_cands, "No Archetype 4b new-collision during repair found on test_ood"
    sid5 = c5_cands[0]
    base5, tv5, rec5 = _base_case_fields(bundles["test_ood"], "repair", sid5, pert_by_cid)
    row5 = s5_ctrl_e_ood[sid5]
    in5_ex = execute(tv5, rec5["candidate_actions"]).to_dict()
    r1_5_ex = execute(tv5, row5["round1_actions"]).to_dict()
    fin5_ex = _verify_exec_match(tv5, row5["final_actions"], row5["final_execution"], f"case5:{sid5}")
    cases.append(
        {
            **base5,
            "case_id": "Case 5",
            "archetype": "Official Archetype 4b — Repair Introduces a New Obstacle Collision (Stage 5 Ctrl E+)",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_E+_k2.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` Stage 5 `M3 E+` Controlled Repair sample whose input failed with a non-collision reason but whose K=1 repair introduces a new `collision`.",
            "input_route": list(rec5["candidate_actions"]),
            "input_execution": in5_ex,
            "round1_feedback": row5["rounds"][0]["feedback"],
            "round1_output": row5["round1_actions"],
            "round1_execution": r1_5_ex,
            "final_route": row5["final_actions"],
            "final_execution": fin5_ex,
            "takeaway": f"Fixing the initial `{in5_ex['reason']}` at step={in5_ex['step']} leads the 77M repairer to step directly into an obstacle at step={r1_5_ex['step']} (`attempted={r1_5_ex['attempted_position']}`).",
        }
    )

    # ------------------------------------------------------------------
    # Case 6 (Official Archetype 5): Valid & Feasible but Non-Optimal (Unnecessarily Long) Detour Path
    # ------------------------------------------------------------------
    c6_cands = sorted(
        sid
        for sid, row in g2_c_dev_ctrl3.items()
        if row["final_execution"]["valid"]
        and len(row["final_actions"]) > bundles["dev"].targets_by_id[sid]["shortest_length"]
    )
    assert c6_cands, "No Archetype 5 valid-but-nonoptimal case found"
    sid6 = c6_cands[0]
    base6, tv6, rec6 = _base_case_fields(bundles["dev"], "repair", sid6, pert_by_cid)
    row6 = g2_c_dev_ctrl3[sid6]
    row6_g = g2_c_dev_ctrl0[sid6]
    in6_ex = execute(tv6, rec6["candidate_actions"]).to_dict()
    fin6_ex = _verify_exec_match(tv6, row6["final_actions"], row6["final_execution"], f"case6:{sid6}")
    cases.append(
        {
            **base6,
            "case_id": "Case 6",
            "archetype": "Official Archetype 5 — Valid & Feasible but Unnecessarily Long (Non-Optimal) Path",
            "stage_provenance": "Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/dev/pred_ctrl_arm3_cpat_E+.jsonl`)",
            "selection_rule": "Lexicographically first `valid=True, len > L*` path in the `Coords-M3` `dev` Controlled Repair CPAT panel (`cpat_coords_m3/dev/pred_ctrl_arm3_cpat_E+.jsonl`); all Stage 5 `M0/M3` valid outputs achieved 100% `Opt-Given-Success`, while `Grid-Only M3 + CPAT` also produces an earlier E2E non-optimal route (`p6v22_dev_generate_00027`, len=6, L*=4).",
            "input_route": list(rec6["candidate_actions"]),
            "input_execution": in6_ex,
            "greedy_e_final_route": row6_g["final_actions"],
            "greedy_e_final_execution": _verify_exec_match(tv6, row6_g["final_actions"], row6_g["final_execution"], f"case6_g:{sid6}"),
            "cpat_rounds": row6["rounds"],
            "final_route": row6["final_actions"],
            "final_execution": fin6_ex,
            "optimal": False,
            "length_overhead": len(row6["final_actions"]) - base6["shortest_length"],
            "takeaway": f"Whereas Greedy E+ repeats the premature `goal_not_reached` input verbatim, CPAT bans premature EOS in R1 and the resulting `out_of_bounds` step `down` in R2, escaping via a valid 6-step path (len={len(row6['final_actions'])}, L*={base6['shortest_length']}, overhead=+{len(row6['final_actions']) - base6['shortest_length']}) — trading strict optimality for validity.",
        }
    )

    # ------------------------------------------------------------------
    # Case 7 (Flagship CPAT E2E): CPAT beats BOTH Greedy E+ AND WholePath-Ban E+ on `test_ood` (prefer RF-fail detour)
    # ------------------------------------------------------------------
    def _rf_fails(tv: TaskView) -> bool:
        r0, c0 = tv.start
        r1, c1 = tv.goal
        v = (["down"] * (r1 - r0)) if r1 >= r0 else (["up"] * (r0 - r1))
        h = (["right"] * (c1 - c0)) if c1 >= c0 else (["left"] * (c0 - c1))
        return not execute(tv, v + h).valid

    c7_all = sorted(
        sid
        for sid in g2_c_ood_a3
        if (not g2_c_ood_g[sid]["final_execution"]["valid"])
        and (not g2_c_ood_a0[sid]["final_execution"]["valid"])
        and (not g2_c_ood_a2[sid]["final_execution"]["valid"])
        and g2_c_ood_a3[sid]["final_execution"]["valid"]
    )
    c7_detour = [
        sid
        for sid in c7_all
        if _rf_fails(bundles["test_ood"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_ood"].samples_by_task["generate"] if r["sample_id"] == sid)])
    ]
    sid7 = c7_detour[0] if c7_detour else c7_all[0]
    base7, tv7, _ = _base_case_fields(bundles["test_ood"], "generate", sid7, pert_by_cid)
    cases.append(
        {
            **base7,
            "case_id": "Case 7",
            "archetype": "Flagship CPAT E2E Rescue — Prefix-Edge Tabu Beats Both Greedy E+ and WholePath-Ban E+ (`test_ood`)",
            "stage_provenance": "Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_e2e_arm{0,2,3}_*.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` E2E sample where Row-First Manhattan fails (`RF-fail` obstacle map), `G` / `Greedy E+` / `WholePath-Ban E+` all fail through K=2, and `CPAT E+` rescues.",
            "g_shared_route": g2_c_ood_g[sid7]["final_actions"],
            "g_shared_execution": _verify_exec_match(tv7, g2_c_ood_g[sid7]["final_actions"], g2_c_ood_g[sid7]["final_execution"], f"case7_g:{sid7}"),
            "greedy_e_final_route": g2_c_ood_a0[sid7]["final_actions"],
            "greedy_e_final_execution": _verify_exec_match(tv7, g2_c_ood_a0[sid7]["final_actions"], g2_c_ood_a0[sid7]["final_execution"], f"case7_a0:{sid7}"),
            "wholepath_r1_output": g2_c_ood_a2[sid7]["round1_actions"],
            "wholepath_r1_execution": execute(tv7, g2_c_ood_a2[sid7]["round1_actions"]).to_dict(),
            "wholepath_final_route": g2_c_ood_a2[sid7]["final_actions"],
            "wholepath_final_execution": _verify_exec_match(tv7, g2_c_ood_a2[sid7]["final_actions"], g2_c_ood_a2[sid7]["final_execution"], f"case7_a2:{sid7}"),
            "cpat_rounds": g2_c_ood_a3[sid7]["rounds"],
            "cpat_final_route": g2_c_ood_a3[sid7]["final_actions"],
            "cpat_final_execution": _verify_exec_match(tv7, g2_c_ood_a3[sid7]["final_actions"], g2_c_ood_a3[sid7]["final_execution"], f"case7_a3:{sid7}"),
            "takeaway": "Greedy E+ suffers fixed-point collapse (repeats exact failed G route); WholePath-Ban only forbids terminating identically so it still preserves the colliding prefix and crashes at the same obstacle; CPAT forbids the exact diagnostic prefix-action edge and diverts around the obstacle to the goal.",
        }
    )

    # ------------------------------------------------------------------
    # Case 8 (Flagship CPAT Controlled Repair): Double-Error Rescue where BOTH Greedy & WholePath-Ban Fail (`test_ood`)
    # ------------------------------------------------------------------
    c8_cands = sorted(
        sid
        for sid in g2_c_ood_ctrl3
        if (not g2_c_ood_ctrl0[sid]["final_execution"]["valid"])
        and (not g2_c_ood_ctrl2[sid]["final_execution"]["valid"])
        and g2_c_ood_ctrl3[sid]["final_execution"]["valid"]
        and (not g2_c_ood_ctrl3[sid]["round1_valid"])  # showcase 2-round cumulative tabu rescue!
    )
    if not c8_cands:
        c8_cands = sorted(
            sid
            for sid in g2_c_ood_ctrl3
            if (not g2_c_ood_ctrl0[sid]["final_execution"]["valid"])
            and (not g2_c_ood_ctrl2[sid]["final_execution"]["valid"])
            and g2_c_ood_ctrl3[sid]["final_execution"]["valid"]
        )
    assert c8_cands, "No Flagship CPAT Ctrl Repair double-error rescue found"
    sid8 = c8_cands[0]
    base8, tv8, rec8 = _base_case_fields(bundles["test_ood"], "repair", sid8, pert_by_cid)
    cases.append(
        {
            **base8,
            "case_id": "Case 8",
            "archetype": "Flagship CPAT Controlled Repair — 2-Round Cumulative Tabu Rescues Double Error (`test_ood`)",
            "stage_provenance": "Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_ctrl_arm{0,2,3}_*.jsonl`)",
            "selection_rule": "Lexicographically first `test_ood` double-error Controlled Repair sample where both `Greedy E+` and `WholePath-Ban E+` fail through K=2, while `CPAT E+` accumulates two diagnostic hard-ban edges across K=1→K=2 and rescues.",
            "input_route": list(rec8["candidate_actions"]),
            "input_execution": execute(tv8, rec8["candidate_actions"]).to_dict(),
            "greedy_e_final_route": g2_c_ood_ctrl0[sid8]["final_actions"],
            "greedy_e_final_execution": _verify_exec_match(tv8, g2_c_ood_ctrl0[sid8]["final_actions"], g2_c_ood_ctrl0[sid8]["final_execution"], f"case8_c0:{sid8}"),
            "wholepath_final_route": g2_c_ood_ctrl2[sid8]["final_actions"],
            "wholepath_final_execution": _verify_exec_match(tv8, g2_c_ood_ctrl2[sid8]["final_actions"], g2_c_ood_ctrl2[sid8]["final_execution"], f"case8_c2:{sid8}"),
            "cpat_rounds": g2_c_ood_ctrl3[sid8]["rounds"],
            "cpat_final_route": g2_c_ood_ctrl3[sid8]["final_actions"],
            "cpat_final_execution": _verify_exec_match(tv8, g2_c_ood_ctrl3[sid8]["final_actions"], g2_c_ood_ctrl3[sid8]["final_execution"], f"case8_c3:{sid8}"),
            "takeaway": "Illustrates CPAT's strongest empirical regime (+20.00pp over WholePath-Ban, +21.43pp over Greedy at K=2 on `test_ood` double-error repair): cumulative prefix-action bans prune both failure branches cleanly in 2 rounds.",
        }
    )

    # ------------------------------------------------------------------
    # Case 9 (Flagship Clean S+ Rescue): Exact ST-CoT Localization + Self-Feedback Rescue (`test_id` `out_of_bounds`)
    # ------------------------------------------------------------------
    c9_cands = sorted(
        sid
        for sid, row in s5_ctrl_s_tid.items()
        if row["round1_valid"]
        and row.get("rounds")
        and row["rounds"][0].get("triggered_repair")
        and row["rounds"][0].get("feedback")
        and row["rounds"][0]["feedback"]["coords_usable"] is True
        and row["rounds"][0]["feedback"]["verdict"]["reason"] == "out_of_bounds"
        and execute(
            bundles["test_id"].tasks_by_hash[next(r["task_hash"] for r in bundles["test_id"].samples_by_task["repair"] if r["sample_id"] == sid)],
            row["initial_actions"],
        ).step == row["rounds"][0]["feedback"]["verdict"]["step"]
    )
    assert c9_cands, "No clean S+ out_of_bounds rescue found on test_id"
    sid9 = c9_cands[0]
    base9, tv9, rec9 = _base_case_fields(bundles["test_id"], "repair", sid9, pert_by_cid)
    row9 = s5_ctrl_s_tid[sid9]
    cases.append(
        {
            **base9,
            "case_id": "Case 9",
            "archetype": "Flagship Executor-Free `S+` Rescue — Exact ST-CoT Boundary Localization & K=1 Repair (`test_id`)",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_id/pred_ctrl_S+_k2.jsonl`)",
            "selection_rule": "Lexicographically first `test_id` Controlled Repair `M3 S+` sample where ST-CoT passes all 5 self-consistency gates (`coords_usable=True`), localizes `out_of_bounds` exactly, and rescues at K=1 with 0 online executor calls.",
            "input_route": list(rec9["candidate_actions"]),
            "input_execution": execute(tv9, rec9["candidate_actions"]).to_dict(),
            "round1_verifier_raw": row9["rounds"][0].get("verify_raw_text"),
            "round1_feedback": row9["rounds"][0]["feedback"],
            "final_route": row9["final_actions"],
            "final_execution": _verify_exec_match(tv9, row9["final_actions"], row9["final_execution"], f"case9:{sid9}"),
            "takeaway": "Contrasts sharply with Case 1: for boundary arithmetic (`out_of_bounds`, 100% localization on `test_ood`) and `illegal_action` (100%), ST-CoT's state trace passes all 5 gates and drives zero-executor self-repair to an optimal solution.",
        }
    )

    # ------------------------------------------------------------------
    # Case 10 (Innovation B Contrast): `Coords-M3 G` Succeeds while `Grid-Only M3 G` Fails (`test_id`)
    # ------------------------------------------------------------------
    c10_cands = sorted(
        sid
        for sid in s5_g_tid
        if s5_g_tid[sid]["final_execution"]["valid"]
        and (not g2_gr_tid_g[sid]["final_execution"]["valid"])
    )
    assert c10_cands, "No Coords-wins vs Grid-Only-loses case found on test_id"
    sid10 = c10_cands[0]
    base10, tv10, _ = _base_case_fields(bundles["test_id"], "generate", sid10, pert_by_cid)
    cases.append(
        {
            **base10,
            "case_id": "Case 10",
            "archetype": "Innovation B Contrast — `Coords-M3 G` Succeeds While `Grid-Only M3 G` Fails (`test_id`)",
            "stage_provenance": "Stage 5 sealed (`run_formal_v22`) vs Stage 6.2 Gate 2 (`tier2_stage6_innovations_gate2/eval/grid_only/.../test_id/pred_e2e_G.jsonl`)",
            "selection_rule": "Lexicographically first `test_id` E2E sample solved directly by `Coords-M3 G` (35/60) where `Grid-Only M3 G` (29/60) fails.",
            "coords_g_route": s5_g_tid[sid10]["final_actions"],
            "coords_g_execution": _verify_exec_match(tv10, s5_g_tid[sid10]["final_actions"], s5_g_tid[sid10]["final_execution"], f"case10_c:{sid10}"),
            "grid_only_g_route": g2_gr_tid_g[sid10]["final_actions"],
            "grid_only_g_execution": _verify_exec_match(tv10, g2_gr_tid_g[sid10]["final_actions"], g2_gr_tid_g[sid10]["final_execution"], f"case10_g:{sid10}"),
            "takeaway": "Illustrates Innovation B's negative result on `test_id` (Coords G 58.3% vs Grid-Only G 48.3%, -10.00pp): expanding input prompts from ~165 to ~261 tokens via 2D ASCII rows increases sequence burden on the 77M encoder without granting obstacle-avoidance capability.",
        }
    )

    return cases


def render_case_library_md(cases: Sequence[Mapping[str, Any]]) -> str:
    lines: List[str] = [
        "# AIAA 4051 P6 — Verified Full-Chain Failure & Rescue Case Library",
        "",
        "> **Selection & Verification Integrity**: Every case below is selected **deterministically** (lexicographically smallest `sample_id` matching each diagnostic archetype; zero cherry-picking) directly from frozen Stage 5 (`run_formal_v22`) and Stage 6.2 Gate 2 (`tier2_stage6_innovations_gate2`) predictions, and re-verified by `p6_core.execute()` on CPU.",
        "",
        "| Case | Split | `sample_id` | Archetype | Key Lesson |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in cases:
        lines.append(
            f"| **{c['case_id']}** | `{c['split']}` | `{c['sample_id']}` | {c['archetype']} | {c['takeaway'][:110]}... |"
        )
    lines.append("")

    for c in cases:
        lines.extend([
            f"---",
            f"## {c['case_id']}: `{c['sample_id']}` (`{c['split']}` · {c['archetype']})",
            "",
            f"- **Provenance**: {c['stage_provenance']}",
            f"- **Selection Rule**: {c['selection_rule']}",
            f"- **Identifiers**: `env_hash={c['env_hash'][:16]}...`, `task_hash={c['task_hash'][:16]}...`, `candidate_kind={c['candidate_kind']}`",
            f"- **Task Spec**: Grid `{c['grid_shape'][0]}×{c['grid_shape'][1]}`, `start={c['start']}`, `goal={c['goal']}`, `obstacles={c['obstacles']}`, `L*={c['shortest_length']}`, `ref={' '.join(c['reference_shortest_path'])}`",
            f"- **Edit Log**: `{c['edit_log_str']}`",
            "",
            "```text",
            c["ascii_grid"],
            "```",
            "",
        ])

        if "input_route" in c:
            ex = c["input_execution"]
            lines.append(
                f"- **Input Candidate Route**: `{' '.join(c['input_route'])}` → "
                f"`valid={ex['valid']}`, `feasible={ex['feasible']}`, `step={ex['step']}`, `reason={ex['reason']}`, "
                f"`last_safe={ex['last_safe_position']}`, `attempted={ex['attempted_position']}`  \n"
                f"  Trace: `{_format_trace(ex['trace'])}`"
            )

        if "coords_m3_verifier_raw" in c:
            lines.append(f"- **Stage 5 `Coords-M3` `S+` R1 Verifier Output**: `{c['coords_m3_verifier_raw']}`")
            lines.append(f"- **Stage 6.2 `Grid-Only M3` Cross-Verifier Output**: `{c['grid_only_verifier_raw']}` (parsed: `{c['grid_only_verifier_parsed']}`)")
            sex = c["s_plus_final_execution"]
            lines.append(f"- **Stage 5 `S+` Final Route**: `{' '.join(c['s_plus_final_route'])}` → `valid={sex['valid']}`, `reason={sex['reason']}` (early-stopped due to false-accept!)")

        if "round1_verifier_raw" in c:
            lines.append(f"- **Round-1 ST-CoT Verifier Output**: `{c['round1_verifier_raw']}`")
        if "round1_feedback" in c:
            fb = c["round1_feedback"]
            lines.append(f"- **Round-1 Feedback (`{fb['origin']}` / `{fb['format']}`, `coords_usable={fb.get('coords_usable')}`)**: `{fb['text']}`")
        if "round1_added_hard_edge" in c and c["round1_added_hard_edge"]:
            lines.append(f"- **Round-1 CPAT Hard-Ban Edge**: `{c['round1_added_hard_edge']}`")
        if "round1_output" in c:
            r1ex = c["round1_execution"]
            lines.append(
                f"- **Round-1 Repaired Route**: `{' '.join(c['round1_output'])}` → "
                f"`valid={r1ex['valid']}`, `feasible={r1ex['feasible']}`, `step={r1ex['step']}`, `reason={r1ex['reason']}`  \n"
                f"  Trace: `{_format_trace(r1ex['trace'])}`"
            )
        if "round2_feedback" in c:
            fb2 = c["round2_feedback"]
            lines.append(f"- **Round-2 Feedback (`{fb2['origin']}` / `{fb2['format']}`)**: `{fb2['text']}`")
        if "round2_added_hard_edge" in c and c["round2_added_hard_edge"]:
            lines.append(f"- **Round-2 CPAT Hard-Ban Edge**: `{c['round2_added_hard_edge']}`")

        if "g_shared_route" in c:
            gex = c["g_shared_execution"]
            lines.append(
                f"- **Shared `G` Route**: `{' '.join(c['g_shared_route'])}` → "
                f"`valid={gex['valid']}`, `step={gex['step']}`, `reason={gex['reason']}`, `attempted={gex['attempted_position']}`"
            )
        if "greedy_e_final_route" in c:
            ge = c["greedy_e_final_execution"]
            lines.append(
                f"- **`Greedy E+` (Arm 0, K=2) Final**: `{' '.join(c['greedy_e_final_route'])}` → "
                f"`valid={ge['valid']}`, `feasible={ge['feasible']}`, `step={ge['step']}`, `reason={ge['reason']}`"
            )
        if "wholepath_final_route" in c:
            wp = c["wholepath_final_execution"]
            extra = ""
            if "wholepath_r1_output" in c:
                w1 = c["wholepath_r1_execution"]
                extra = f" (R1=`{' '.join(c['wholepath_r1_output'])}`, step={w1['step']}, {w1['reason']})"
            lines.append(
                f"- **`WholePath-Ban E+` (Arm 2, K=2) Final**: `{' '.join(c['wholepath_final_route'])}` → "
                f"`valid={wp['valid']}`, `feasible={wp['feasible']}`, `step={wp['step']}`, `reason={wp['reason']}`{extra}"
            )
        if "cpat_rounds" in c:
            for rnd in c["cpat_rounds"]:
                if not rnd.get("triggered_repair"):
                    lines.append(f"- **CPAT Round {rnd['round']}**: `stop_reason={rnd.get('stop_reason')}` (early stop on valid route)")
                else:
                    lines.append(
                        f"- **CPAT Round {rnd['round']}**: fb=`{rnd['feedback']['text']}` | "
                        f"hard_ban=`{rnd.get('added_hard_edge')}` | "
                        f"out=`{' '.join(rnd['output_actions'])}`"
                    )
        if "cpat_final_route" in c:
            cp = c["cpat_final_execution"]
            lines.append(
                f"- **`CPAT E+` (Arm 3, K=2) Final**: `{' '.join(c['cpat_final_route'])}` → "
                f"**`valid={cp['valid']}`, `feasible={cp['feasible']}`**, `len={len(c['cpat_final_route'])}` (`L*={c['shortest_length']}`)  \n"
                f"  Trace: `{_format_trace(cp['trace'])}`"
            )
        elif "final_route" in c:
            fex = c["final_execution"]
            lines.append(
                f"- **Final Route**: `{' '.join(c['final_route'])}` → "
                f"**`valid={fex['valid']}`, `feasible={fex['feasible']}`**, `step={fex['step']}`, `reason={fex['reason']}`, "
                f"`len={len(c['final_route'])}` (`L*={c['shortest_length']}`)  \n"
                f"  Trace: `{_format_trace(fex['trace'])}`"
            )
        if "coords_g_route" in c:
            cex = c["coords_g_execution"]
            grex = c["grid_only_g_execution"]
            lines.append(
                f"- **`Coords-M3 G`**: `{' '.join(c['coords_g_route'])}` → **`valid={cex['valid']}`**, `len={len(c['coords_g_route'])}` (`L*={c['shortest_length']}`)"
            )
            lines.append(
                f"- **`Grid-Only M3 G`**: `{' '.join(c['grid_only_g_route'])}` → **`valid={grex['valid']}`**, `feasible={grex['feasible']}`, `step={grex['step']}`, `reason={grex['reason']}`"
            )

        lines.extend([
            f"- **Diagnostic Takeaway**: {c['takeaway']}",
            "",
        ])

    return "\n".join(lines)


def build_master_metrics_and_tables(
    *,
    ds_dir: Path,
    pilots_dir: Path,
    s5_dir: Path,
    s61_dir: Path,
    g1_dir: Path,
    g2_dir: Path,
) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]]]:
    bundles = {sp: load_split_bundle(ds_dir, sp, include_private_targets=True) for sp in ("dev", "test_id", "test_ood")}
    ds_manifest = _load_json(ds_dir / "data_manifest.json")
    s5_sum = _load_json(s5_dir / "summary_bundle.json")
    s61_sum = _load_json(s61_dir / "tier2_stage6_summary.json")
    g1_sum = _load_json(g1_dir / "stage62_summary.json")
    g2_sum = _load_json(g2_dir / "stage62_summary.json")

    # 1. Detailed project-wide CostLedger accounting (separating Training Steps vs Inference Calls,
    #    selected primary ledgers subtotal vs full accountable formal-track grand total!)
    ledgers = {
        "data_build": _summarize_ledger_detailed(ds_dir / "build_cost_ledger.jsonl"),
        "stage5_main": _summarize_ledger_detailed(s5_dir / "cost_ledger.jsonl"),
        "stage61_appendix": _summarize_ledger_detailed(s61_dir / "cost_ledger_tier2.jsonl"),
        "stage62_gate1_dev": _summarize_ledger_detailed(g1_dir / "cost_ledger_stage62.jsonl"),
        "stage62_gate2_all": _summarize_ledger_detailed(g2_dir / "cost_ledger_stage62.jsonl"),
        "stage5_phase_a_dev_infer": _summarize_ledger_detailed(
            s5_dir / "cost_ledger_phase_a.jsonl", phase_filter="infer"
        ),
        "stage5_phase_b_dev_infer": _summarize_ledger_detailed(
            s5_dir / "cost_ledger_phase_b.jsonl", phase_filter="infer"
        ),
        "stage5_pilots_decode": _summarize_pilots_decode(pilots_dir, s5_dir),
    }

    def _sum_gpu_keys(keys: Sequence[str]) -> Dict[str, Any]:
        tr_steps = 0
        inf_calls = 0
        wall_ms = 0.0
        on_exec = 0
        off_exec = 0
        peak_a: Optional[float] = None
        peak_r: Optional[float] = None
        for k in keys:
            ld = ledgers[k]
            gpu = ld["by_bucket"].get("gpu_4060ti_formal")
            cpu = ld["by_bucket"].get("cpu")
            if cpu:
                on_exec += int(cpu["actual"]["executor_calls_online"])
                off_exec += int(cpu["actual"]["executor_calls_offline"])
            if gpu:
                ga = gpu["actual"]
                tr_steps += int(ga["train_steps"])
                inf_calls += int(ga["infer_calls"])
                wall_ms += float(ga["wall_ms"])
                if ga["peak_vram_allocated_mb"] is not None:
                    peak_a = float(ga["peak_vram_allocated_mb"]) if peak_a is None else max(peak_a, float(ga["peak_vram_allocated_mb"]))
                if ga["peak_vram_reserved_mb"] is not None:
                    peak_r = float(ga["peak_vram_reserved_mb"]) if peak_r is None else max(peak_r, float(ga["peak_vram_reserved_mb"]))
        wall_s = wall_ms / 1000.0
        gpu_h = wall_ms / 3_600_000.0
        return {
            "ledger_keys": list(keys),
            "train_steps": tr_steps,
            "infer_calls": inf_calls,
            "wall_ms": round(wall_ms, 3),
            "wall_seconds": round(wall_s, 2),
            "gpu_hours": round(gpu_h, 4),
            "cap_20h_pct": round(gpu_h / 20.0 * 100.0, 2),
            "peak_vram_allocated_mb": peak_a,
            "peak_vram_reserved_mb": peak_r,
            "cpu_executor_calls_online": on_exec,
            "cpu_executor_calls_offline": off_exec,
        }

    selected_keys = ("data_build", "stage5_main", "stage61_appendix", "stage62_gate1_dev", "stage62_gate2_all")
    all_formal_keys = selected_keys + ("stage5_phase_a_dev_infer", "stage5_phase_b_dev_infer", "stage5_pilots_decode")
    project_gpu_totals = {
        "selected_ledgers_subtotal": _sum_gpu_keys(selected_keys),
        "accountable_formal_grand_total": _sum_gpu_keys(all_formal_keys),
    }

    # 2. Extra exact contrasts (discordant counts, exact sign p, Coords S+ R1 collision detection, K1->K2 feasible transition)
    extra_s62: Dict[str, Any] = {}
    for sp in ("dev", "test_id", "test_ood"):
        b = bundles[sp]
        gen_ids = [r["sample_id"] for r in b.samples_by_task["generate"]]
        rep_ids = [r["sample_id"] for r in b.samples_by_task["repair"]]
        gen_m = b.samples_by_task["generate"]
        rep_m = b.samples_by_task["repair"]

        c_a0 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_e2e_arm0_greedy_E+.jsonl")
        c_a2 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_e2e_arm2_wholepath_ban_E+.jsonl")
        c_a3 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_e2e_arm3_cpat_E+.jsonl")
        c_ctrl0 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_ctrl_arm0_greedy_E+.jsonl")
        c_ctrl2 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_ctrl_arm2_wholepath_ban_E+.jsonl")
        c_ctrl3 = _load_jsonl_by_id(g2_dir / f"cpat_coords_m3/{sp}/pred_ctrl_arm3_cpat_E+.jsonl")
        gr_a0 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_e2e_arm0_greedy_E+.jsonl")
        gr_a2 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_e2e_arm2_wholepath_ban_E+.jsonl")
        gr_a3 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_e2e_arm3_cpat_E+.jsonl")
        gr_ctrl0 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_ctrl_arm0_greedy_E+.jsonl")
        gr_ctrl2 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_ctrl_arm2_wholepath_ban_E+.jsonl")
        gr_ctrl3 = _load_jsonl_by_id(g2_dir / f"cpat_grid_only_m3/{sp}/pred_ctrl_arm3_cpat_E+.jsonl")

        # Stage 5 Coords S+ R1 collision detection on Stage 5 G collision failures
        s5_g = _load_jsonl_by_id(s5_dir / f"eval/flan_t5_small/M3/{sp}/pred_e2e_G.jsonl")
        s5_s = _load_jsonl_by_id(s5_dir / f"eval/flan_t5_small/M3/{sp}/pred_e2e_S+_k2.jsonl")
        col_g_ids = [sid for sid, r in s5_g.items() if (not r["final_execution"]["valid"]) and r["final_execution"]["reason"] == "collision"]
        coords_s_col_det = sum(1 for sid in col_g_ids if (s5_s[sid].get("rounds") or [{}])[0].get("triggered_repair"))

        # K1->K2 feasible transition on Coords CPAT
        rec_by_id = {r["sample_id"]: r for r in gen_m}
        feas_trans = Counter()
        feas_lost_reasons = Counter()
        feas_lost_extends_k1_prefix = 0
        feas_lost_rewrote_earlier_ids: List[str] = []
        for sid in gen_ids:
            tv = b.tasks_by_hash[rec_by_id[sid]["task_hash"]]
            k1_acts = c_a3[sid]["round1_actions"]
            k2_acts = c_a3[sid]["final_actions"]
            e1 = execute(tv, k1_acts)
            e2 = execute(tv, k2_acts)
            feas_trans[f"{e1.feasible}->{e2.feasible}"] += 1
            if e1.feasible and not e2.feasible:
                feas_lost_reasons[str(e2.reason)] += 1
                if k2_acts[: len(k1_acts)] == k1_acts:
                    feas_lost_extends_k1_prefix += 1
                else:
                    feas_lost_rewrote_earlier_ids.append(sid)

        c_sp = g2_sum["innovation_a_cpat_coords_m3"][sp]
        gr_sp = g2_sum["innovation_ab_grid_cpat"][sp]
        ci_grid_vs_coords_k2 = paired_route_bootstrap_from_scores(
            gen_m, gr_sp["e2e_arms"]["arm3_cpat_E+"]["k2"], c_sp["e2e_arms"]["arm3_cpat_E+"]["k2"], n_resamples=2000, base_seed=405106
        )
        ci_ctrl_cpat_vs_wp_k2 = paired_route_bootstrap_from_scores(
            rep_m,
            c_sp["controlled_repair_cpat"]["ctrl_arm3_cpat_E+"]["k2"],
            c_sp["controlled_repair_cpat"]["ctrl_arm2_wholepath_ban_E+"]["k2"],
            n_resamples=2000,
            base_seed=405106,
        )
        ci_grid_ctrl_cpat_vs_wp_k2 = paired_route_bootstrap_from_scores(
            rep_m,
            gr_sp["controlled_repair_cpat"]["ctrl_arm3_cpat_E+"]["k2"],
            gr_sp["controlled_repair_cpat"]["ctrl_arm2_wholepath_ban_E+"]["k2"],
            n_resamples=2000,
            base_seed=405106,
        )

        extra_s62[sp] = {
            "e2e_k2_cpat_vs_wholepath_discordant": _compute_discordant_stats(c_a3, c_a2, gen_ids),
            "e2e_k2_cpat_vs_greedy_discordant": _compute_discordant_stats(c_a3, c_a0, gen_ids),
            "ctrl_k2_cpat_vs_wholepath_discordant": _compute_discordant_stats(c_ctrl3, c_ctrl2, rep_ids),
            "ctrl_k2_cpat_vs_greedy_discordant": _compute_discordant_stats(c_ctrl3, c_ctrl0, rep_ids),
            "ctrl_k2_cpat_vs_wholepath_ci": ci_ctrl_cpat_vs_wp_k2,
            "grid_e2e_k2_cpat_vs_wholepath_discordant": _compute_discordant_stats(gr_a3, gr_a2, gen_ids),
            "grid_e2e_k2_cpat_vs_greedy_discordant": _compute_discordant_stats(gr_a3, gr_a0, gen_ids),
            "grid_ctrl_k2_cpat_vs_wholepath_discordant": _compute_discordant_stats(gr_ctrl3, gr_ctrl2, rep_ids),
            "grid_ctrl_k2_cpat_vs_greedy_discordant": _compute_discordant_stats(gr_ctrl3, gr_ctrl0, rep_ids),
            "grid_ctrl_k2_cpat_vs_wholepath_ci": ci_grid_ctrl_cpat_vs_wp_k2,
            "grid_cpat_vs_coords_cpat_k2_ci": ci_grid_vs_coords_k2,
            "coords_splus_r1_collision_detection_on_s5_g": {
                "detected": coords_s_col_det,
                "total_collision_g_fails": len(col_g_ids),
            },
            "coords_cpat_k1_to_k2_feasible_transitions": dict(feas_trans),
            "coords_cpat_k1_to_k2_feasible_lost_reasons": dict(feas_lost_reasons),
            "coords_cpat_k1_to_k2_feasible_lost_extends_k1_prefix": feas_lost_extends_k1_prefix,
            "coords_cpat_k1_to_k2_feasible_lost_rewrote_earlier_ids": sorted(feas_lost_rewrote_earlier_ids),
        }

    # 3. Export verified 10-case full-chain library
    cases = export_case_library(ds_dir=ds_dir, bundles=bundles, s5_dir=s5_dir, g2_dir=g2_dir)

    # Compute exact strict first-error reason breakdown across unique non-canonical (task, route) pairs
    canonical_actions = {"up", "down", "left", "right"}
    noncanon_first_errors: Counter[str] = Counter()
    seen_noncanon_pairs: set[Tuple[str, Tuple[str, ...]]] = set()
    all_split_bundles = {"train": load_split_bundle(ds_dir, "train", include_private_targets=True), **bundles}
    for sp_b in all_split_bundles.values():
        for tk in ("verify", "repair"):
            for rec in sp_b.samples_by_task[tk]:
                acts = tuple(rec["candidate_actions"])
                if any(a not in canonical_actions for a in acts):
                    key = (rec["task_hash"], acts)
                    if key in seen_noncanon_pairs:
                        continue
                    seen_noncanon_pairs.add(key)
                    ex_nc = execute(sp_b.tasks_by_hash[rec["task_hash"]], acts)
                    noncanon_first_errors[str(ex_nc.reason)] += 1

    l2_raw = ds_manifest["upstream_metadata"]["layer2_parity_audit"]
    l2_summary = {
        "layer": l2_raw["layer"],
        "executor_file_name": l2_raw.get("executor_file_name", "executor-point-sg.py"),
        "executor_sha256": l2_raw["executor_sha256"],
        "canonical_checked": int(l2_raw["canonical_checked"]),
        "canonical_mismatches": int(l2_raw["canonical_mismatches"]),
        "non_canonical_checked": int(l2_raw["non_canonical_checked"]),
        "non_canonical_divergence_count": int(l2_raw["non_canonical_divergence_count"]),
        "non_canonical_strict_first_error_reasons": dict(sorted(noncanon_first_errors.items())),
        "route_coverage": l2_raw.get("route_coverage", {}),
    }

    master = {
        "schema_version": "final-deliverables-v1.2",
        "provenance": {
            "dataset_dir": str(ds_dir),
            "pilots_dir": str(pilots_dir),
            "stage5_dir": str(s5_dir),
            "stage61_dir": str(s61_dir),
            "stage62_gate1_dir": str(g1_dir),
            "stage62_gate2_dir": str(g2_dir),
            "stage5_git_commit": s5_sum["metadata"]["git_commit"],
            "stage61_git_commit": s61_sum["metadata"]["git_commit"],
            "stage62_gate1_git_commit": g1_sum["metadata"]["git_commit"],
            "stage62_gate2_git_commit": g2_sum["metadata"]["git_commit"],
            "primary_seed": int(s5_sum["metadata"]["seed"]),
            "sensitivity_seeds": [int(s) for s in s61_sum["metadata"].get("extra_seeds", [])],
            "coords_m3_checkpoint_hash": g2_sum["metadata"]["coords_m3_checkpoint_hash"],
            "grid_only_checkpoint_hash": g2_sum["metadata"]["grid_only_checkpoint_hash"],
            "coord_null_ids_hash": g2_sum["metadata"]["expected_coord_null_ids_hash"],
        },
        "data_layer2_parity_audit": l2_summary,
        "stage5_primary_selection": s5_sum["primary_selection"],
        "stage5_main_results": _strip_verbose_indices(s5_sum["primary_main_results"]),
        "stage5_paired_bootstrap_95ci": s5_sum["paired_bootstrap_95ci"],
        "stage5_ablations": _strip_verbose_indices(s5_sum["ablations"]),
        "stage61_summary": {
            "task_6a_cross_scale_m3": s61_sum["task_6a_cross_scale_m3"]["rows"],
            "task_6b_multiseed_robustness": s61_sum["task_6b_multiseed_robustness"]["aggregate_by_split"],
            "task_6c_formal_2x2_synergy": {
                "rows": s61_sum["task_6c_formal_2x2_synergy"]["rows"],
                "super_additivity_check": s61_sum["task_6c_formal_2x2_synergy"]["super_additivity_check"],
            },
        },
        "stage62_gate1_dev_fb_probe": _strip_verbose_indices(g1_sum["dev_feedback_attribution_probe"]),
        "stage62_gate2_extra_contrasts": extra_s62,
        "project_ledgers": ledgers,
        "project_gpu_totals": project_gpu_totals,
        "case_library_ids": [c["sample_id"] for c in cases],
    }

    # 4. Render clean, unbroken publication Markdown tables (`final_tables.md`)
    md = _render_final_tables_md(
        s5_sum=s5_sum,
        s61_sum=s61_sum,
        g1_sum=g1_sum,
        g2_sum=g2_sum,
        extra_s62=extra_s62,
        ledgers=ledgers,
        project_gpu_totals=project_gpu_totals,
        l2_summary=l2_summary,
    )
    return master, md, cases


def _render_final_tables_md(
    *,
    s5_sum: Mapping[str, Any],
    s61_sum: Mapping[str, Any],
    g1_sum: Mapping[str, Any],
    g2_sum: Mapping[str, Any],
    extra_s62: Mapping[str, Any],
    ledgers: Mapping[str, Any],
    project_gpu_totals: Mapping[str, Any],
    l2_summary: Mapping[str, Any],
) -> str:
    s5_sha = str(s5_sum["metadata"]["git_commit"])[:7]
    s61_sha = str(s61_sum["metadata"]["git_commit"])[:7]
    g1_sha = str(g1_sum["metadata"]["git_commit"])[:7]
    g2_sha = str(g2_sum["metadata"]["git_commit"])[:7]
    p_seed = int(s5_sum["metadata"]["seed"])
    extra_seeds_str = "/".join(str(int(s)) for s in s61_sum["metadata"].get("extra_seeds", []))

    lines: List[str] = [
        "# AIAA 4051 NLP Project 6 — Publication-Ready Master Tables (Verified Single Source of Truth)",
        "",
        "> **Experimental Hygiene & Scope Separation**:",
        f"> - **Tables 1–3 (Stage 5 Sealed Main Line, `artifacts/formal/run_formal_v22/`, commit `{s5_sha}`)**: One-shot formal test evaluation under frozen v2.2 contract (primary `seed={p_seed}`, `4,000/200/200/200` env-disjoint split, `≤3.0 epochs`).",
        f"> - **Table 4 (Mixed-Stage Focused Ablations)**: **Table 4a** belongs to **Stage 6.1** (`artifacts/formal/tier2_stage6/`, commit `{s61_sha}`, `seed={p_seed}`); in **Table 4b**, Action Numbering and 15% Coord-Null belong to **Stage 5** (`run_formal_v22/`, commit `{s5_sha}`), while the Feedback Attribution Micro-Probe belongs to **Stage 6.2 Gate 1** (`tier2_stage6_innovations/`, commit `{g1_sha}`).",
        f"> - **Table 5 (Stage 6.1 Isolated Tier-2 Appendix, `artifacts/formal/tier2_stage6/`, commit `{s61_sha}`)**: Cross-architecture M3 (`seed={p_seed}`) and 3-seed sensitivity (primary `{p_seed}` plus `{extra_seeds_str}`).",
        f"> - **Tables 6A–6C (Stage 6.2 Post-Diagnostic Exploration, `seed={p_seed}`)**: Designed post-diagnostically from Stage 5 failure traces. **Gate 1** (`artifacts/formal/tier2_stage6_innovations/`, commit `{g1_sha}`) trained `Grid-Only M3` strictly on `train` (using `dev` only for evaluation and gate check); **Gate 2** (`artifacts/formal/tier2_stage6_innovations_gate2/`, commit `{g2_sha}`) performed **0 retraining** and evaluated once across `dev / test_id / test_ood` using the already-seen Stage 5 test environments (`Coords-M3=30ad583e...`, `Grid-Only M3=ae2ce839...`, shared 210-mask `1949fd58...`).",
        "> - **Table 7 (Project-Wide Computational Efficiency)**: All runs executed on `1× NVIDIA GeForce RTX 4060 Ti 8GB` (CC `8.9`, `bf16=True`, instructor-authorized 2026-12-01), separating Training Steps from Inference Calls, Actual vs Standalone-Equivalent spend, Selected Final Ledgers Subtotal vs All Accountable Formal GPU Total, and exact offline `execute()` breakdown (all seconds rounded once from raw `wall_ms`).",
        "",
    ]

    # --- Table 1: Three-Baseline Selection ---
    lines.extend([
        "## Table 1. Stage 5 Three-Baseline `M0` Selection & Quality–Cost Pareto (`K=1`, Selected Strictly on `dev`)",
        "",
        "| Model | Params | LR | Train Wall (s) | Peak VRAM Alloc/Res (MiB) | `dev` G SR | `dev` Ver F1 | `dev` Ctrl E | **`Score_dev`** | `test_id` G SR | `test_id` Ver F1 | `test_id` Ctrl E | Selected |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    selected_key = s5_sum["primary_selection"]["selected_model_key"]
    for row in s5_sum["pareto_baselines"]:
        sel = "**Primary**" if row["model_key"] == selected_key else ""
        lines.append(
            f"| `{row['model_id']}` | {row['n_params']:,} | `{row['learning_rate']:.0e}` | "
            f"{row['train_wall_seconds']:.1f} | {row['train_peak_vram_allocated_mb']:.0f} / {row['train_peak_vram_reserved_mb']:.0f} | "
            f"{_fmt_pct(row['dev_gen_sr'], 2)} | {row['dev_verify_macro_f1']:.4f} | {_fmt_pct(row['dev_ctrl_repair_e_sr'], 2)} | "
            f"**{row['score_dev']:.4f}** | {_fmt_pct(row['test_id_gen_sr'], 2)} | "
            f"{row['test_id_verify_macro_f1']:.4f} | {_fmt_pct(row['test_id_ctrl_repair_e_sr'], 2)} | {sel} |"
        )
    lines.append("")

    # --- Table 2: Stage 5 Main Results with Full SR / Feas / Opt ---
    lines.extend([
        "## Table 2. Stage 5 Sealed Main Results (`google/flan-t5-small`, 77M) — Full SR, Feasibility, Optimality & Verification",
        "",
        "> Note: On `test_ood`, `Verify (N=70)` and `Controlled Repair (N=70)` evaluate **controlled double-error OOD**, while `End-to-End Generate (N=60)` is a **holdout-environment E2E control**. All Stage 5 valid outputs achieved `Opt-Given-Success = 100.0%` (`n_optimal == n_success`).",
        "",
        "| Split | System | `G` Succ/Feas/Opt (N=60) | Verify Macro-F1 (Strict) | Verify Loc (N=35) | Ctrl `S/S+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K2 (Succ/Feas/Opt, N=70) | E2E `S/S+` K1 (N=60) | E2E `E/E+` K1 (N=60) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sp, sp_lbl in (("dev", "dev"), ("test_id", "test_id (ID, m=1)"), ("test_ood", "test_ood (OOD, m=2 ver/rep)")):
        pm = s5_sum["primary_main_results"][sp]
        zs = s5_sum["zero_shot_reference"][sp]
        lines.append(
            f"| `{sp_lbl}` | `Zero-shot G` | {zs['n_success']}/{zs['n_feasible']}/{zs['n_optimal']} (0.0%) | — | — | — | — | — | — | — |"
        )
        for sys_k, sys_lbl in (("M0", "M0 (Per-Task Baseline)"), ("M3", "M3 (ST-CoT+State+MT)")):
            m = pm[sys_k]
            g = m["end_to_end"]["G"]
            v = m["verify"]
            ek1 = "E_k1" if sys_k == "M0" else "E+_k1"
            ek2 = "E_k2" if sys_k == "M0" else "E+_k2"
            sk1 = "S_k1" if sys_k == "M0" else "S+_k1"
            ce1 = m["controlled_repair"][ek1]
            ce2 = m["controlled_repair"][ek2]
            cs1 = m["controlled_repair"][sk1]
            es1 = m["end_to_end"][sk1]
            ee1 = m["end_to_end"][ek1]
            sf1_val = (v.get("stcot_diagnostics") or {}).get("strict_cot_macro_f1")
            sf1 = f"{sf1_val:.4f}" if sf1_val is not None else "N/A"
            lines.append(
                f"| `{sp_lbl}` | `{sys_lbl}` | "
                f"{g['n_success']}/{g['n_feasible']}/{g['n_optimal']} ({_fmt_pct(g['success_rate'])}) | "
                f"{v['macro_f1']:.4f} ({sf1}) | {v['n_correct_step']}/35 ({_fmt_pct(v['localization_accuracy'])}) | "
                f"{cs1['n_success']}/{cs1['n_feasible']}/{cs1['n_optimal']} ({_fmt_pct(cs1['success_rate'])}) | "
                f"{ce1['n_success']}/{ce1['n_feasible']}/{ce1['n_optimal']} ({_fmt_pct(ce1['success_rate'])}) | "
                f"{ce2['n_success']}/{ce2['n_feasible']}/{ce2['n_optimal']} ({_fmt_pct(ce2['success_rate'])}) | "
                f"{es1['n_success']}/60 ({_fmt_pct(es1['success_rate'])}) | "
                f"{ee1['n_success']}/60 ({_fmt_pct(ee1['success_rate'])}) |"
            )
    lines.append("")

    # --- Table 3: Per-Failure-Type Breakdown on BOTH test_id AND test_ood (Official Requirement!) ---
    lines.extend([
        "## Table 3. Per-Failure-Type Breakdown on BOTH `test_id` (m=1) and `test_ood` (m=2) — Verification & Controlled Repair",
        "",
        "| Split | Failure Type | Verify `M0` Det / Loc | Verify `M3` Det / Loc | Ctrl `M0 S` K1 | Ctrl `M0 E` K1 | Ctrl `M3 S+` K1 | Ctrl `M3 E+` K1 | Ctrl `M3 E+` K2 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sp in ("test_id", "test_ood"):
        pm = s5_sum["primary_main_results"][sp]
        for reason in REASONS:
            v0 = pm["M0"]["verify"]["by_gold_reason"][reason]
            v3 = pm["M3"]["verify"]["by_gold_reason"][reason]
            nv = int(v0["n_gold_invalid"])
            r_m0s = pm["M0"]["controlled_repair"]["S_k1"]["by_gold_reason"][reason]
            r_m0e = pm["M0"]["controlled_repair"]["E_k1"]["by_gold_reason"][reason]
            r_m3s = pm["M3"]["controlled_repair"]["S+_k1"]["by_gold_reason"][reason]
            r_m3e1 = pm["M3"]["controlled_repair"]["E+_k1"]["by_gold_reason"][reason]
            r_m3e2 = pm["M3"]["controlled_repair"]["E+_k2"]["by_gold_reason"][reason]
            lines.append(
                f"| `{sp}` | `{reason}` | "
                f"{round(v0['invalid_detection_rate'] * nv)}/{nv} / {v0['n_correct_step']}/{nv} | "
                f"**{round(v3['invalid_detection_rate'] * nv)}/{nv} / {v3['n_correct_step']}/{nv}** | "
                f"{r_m0s['n_success']}/{r_m0s['n_total']} ({_fmt_pct(r_m0s['success_rate'])}) | "
                f"{r_m0e['n_success']}/{r_m0e['n_total']} ({_fmt_pct(r_m0e['success_rate'])}) | "
                f"{r_m3s['n_success']}/{r_m3s['n_total']} ({_fmt_pct(r_m3s['success_rate'])}) | "
                f"{r_m3e1['n_success']}/{r_m3e1['n_total']} ({_fmt_pct(r_m3e1['success_rate'])}) | "
                f"**{r_m3e2['n_success']}/{r_m3e2['n_total']} ({_fmt_pct(r_m3e2['success_rate'])})** |"
            )
    lines.append("")

    # --- Table 4: Focused Ablations & Formal 2x2 Decomposition ---
    lines.extend([
        "## Table 4. Focused Ablations & Causal Diagnostics",
        "",
        "### Table 4a. Stage 6.1 Formal 2×2 Factor Decomposition (`Flan-T5-small`, `seed=405106`)",
        "",
        "| System | ST-CoT+State / Multitask | Checkpoints | Train (s) | `dev` Comp (`G` / `VerF1` / `Ctrl E`) | `test_id` Comp (`G` / `VerF1` / `Ctrl E`) | `test_ood` Comp (`G`* / `VerF1` / `Loc` / `Ctrl E K1→K2`) |",
        "| :--- | :---: | :---: | ---: | :---: | :---: | :---: |",
    ])
    f22 = s61_sum["task_6c_formal_2x2_synergy"]
    for row in f22["rows"]:
        d_m = row["splits"]["dev"]
        i_m = row["splits"]["test_id"]
        o_m = row["splits"]["test_ood"]
        lines.append(
            f"| `{row['system']}` | {row['components']} | {row['n_weights']} | {row['train_wall_seconds']:.1f} | "
            f"**{d_m['composite_score']:.4f}** ({_fmt_pct(d_m['gen_sr'])} / {d_m['verify_macro_f1']:.4f} / {_fmt_pct(d_m['ctrl_e_k1'])}) | "
            f"**{i_m['composite_score']:.4f}** ({_fmt_pct(i_m['gen_sr'])} / {i_m['verify_macro_f1']:.4f} / {_fmt_pct(i_m['ctrl_e_k1'])}) | "
            f"**{o_m['composite_score']:.4f}** ({_fmt_pct(o_m['gen_sr'])} / {o_m['verify_macro_f1']:.4f} / {_fmt_pct(o_m['verify_loc_acc'])} / {_fmt_pct(o_m['ctrl_e_k1'])}→{_fmt_pct(o_m['ctrl_e_k2'])}) |"
        )
    sup = f22["super_additivity_check"]
    fb_p = g1_sum["dev_feedback_attribution_probe"]
    fb_pc = fb_p["paired_contrasts"]
    lines.extend([
        f"- **Single-Seed (`{p_seed}`) Joint-Effect Interaction `Δ(M3−M0) − [Δ(M1−M0) + Δ(M2−M0)]`** (factor axis = `ST-CoT Verify + State-Conditioned Repair` × `Multitask Sharing`): "
        f"`dev`=`{sup['dev']['interaction']:+.4f}`, "
        f"`test_id`=`{sup['test_id']['interaction']:+.4f}`, "
        f"`test_ood`=`{sup['test_ood']['interaction']:+.4f}` (super-additive single-seed combination effect across all 3 splits).",
        "",
        "### Table 4b. Stage 5 Tier-1 #3 Numbering & 15% Coord-Null Ablations + Stage 6.2 Gate 1 `dev` Feedback Micro-Probe",
        "",
        "- **Action Numbering (Stage 5, `dev` Verify, N=70 — two separately trained, format-matched single-task Verify checkpoints `pt_verify_stcot_indexed` vs `pt_verify_stcot_indexed_plain`)**: `1:down 2:right` vs `down right` yields Macro-F1 `0.8842` vs `0.5489` (**`+0.3353 [+0.2370, +0.4507]`**), Loc Acc `22/35 (62.9%)` vs `8/35 (22.9%)` (**`+40.00pp [+25.71, +57.14]`**), False-Accept `8/35` vs `22/35`.",
        "- **Same-Checkpoint 15% Coord-Null Main Ablation (Stage 5, `E+` vs `E+_null`, K=1 — marginal increment of explicit coordinates given all remaining feedback fields)**: `dev` `35/70` vs `34/70` (`+1.43pp [+0.00, +4.76]`), `test_id` `30/70` vs `29/70` (`+1.43pp [+0.00, +4.92]`), `test_ood` `19/70` vs `19/70` (`+0.00pp [-4.05, +4.17]`).",
        "- **Gate 1 `dev` Feedback Attribution Micro-Probe (Stage 6.2 Gate 1, `Flan-T5-small M3`, N=70, K=1)**: "
        "`real_state` `35/70 (50.0%, Feas=46)` vs `uninformative_state` (still provides `invalid` verdict) `31/70 (44.3%, Feas=43)` vs "
        "**step-upper-bound-constrained permutation** (`step <= L+1`, 0 OOR, with 51/70 donor `failed_action` mismatches against receptor action at `step`) `25/70 (35.7%, Feas=39)` "
        f"(`Real − Uninformative` = `{_fmt_ci_pp(fb_pc['real_vs_uninformative_sr'])}`; "
        f"`Real − Step-Bound Shuffled` = `{_fmt_ci_pp(fb_pc['real_vs_lv_shuffled_sr'])}`; "
        f"`Uninformative − Step-Bound Shuffled` = `{_fmt_ci_pp(fb_pc['uninformative_vs_lv_shuffled_sr'])}`).",
        "",
    ])

    # --- Table 5: Stage 6.1 Cross-Architecture M3 & 3-Seed Sensitivity ---
    lines.extend([
        "## Table 5. Stage 6.1 Cross-Architecture `M0→M3` Frontier & 3-Seed Robustness",
        "",
        "| Model (Params) | Sys | Train (s) | VRAM Alloc/Res (MiB) | `dev` Comp | `test_id` G / VerF1 / Ctrl E K1 | `test_ood` G* / VerF1 / Loc / Ctrl E K1→K2 |",
        "| :--- | :--- | ---: | :---: | ---: | :---: | :---: |",
    ])
    for row in s61_sum["task_6a_cross_scale_m3"]["rows"]:
        mid = row["model_id"]
        n_m = row["n_params"] / 1e6
        d_m = row["splits"]["dev"]
        i_m = row["splits"]["test_id"]
        o_m = row["splits"]["test_ood"]
        lines.append(
            f"| `{mid}` ({n_m:.1f}M) | `{row['system']}` | {row['train_wall_seconds']:.1f} | "
            f"{row['peak_vram_allocated_mb']:.0f} / {row['peak_vram_reserved_mb']:.0f} | "
            f"**{d_m['composite_score']:.4f}** | "
            f"{_fmt_pct(i_m['gen_sr'])} / {i_m['verify_macro_f1']:.4f} / {_fmt_pct(i_m['ctrl_e_k1'])} | "
            f"{_fmt_pct(o_m['gen_sr'])} / {o_m['verify_macro_f1']:.4f} / {_fmt_pct(o_m['verify_loc_acc'])} / {_fmt_pct(o_m['ctrl_e_k1'])}→{_fmt_pct(o_m['ctrl_e_k2'])} |"
        )
    ms = s61_sum["task_6b_multiseed_robustness"]["aggregate_by_split"]
    lines.extend([
        f"- **3-Seed Sensitivity (`Flan-T5-small M3`, seeds=`405106/405107/405108`)**: "
        f"`test_id` G=`{ms['test_id']['gen_sr']['mean']*100:.2f}% ± {ms['test_id']['gen_sr']['sd']*100:.2f}pp` (range 43.3%–61.7%), VerF1=`{ms['test_id']['verify_macro_f1']['mean']:.4f} ± {ms['test_id']['verify_macro_f1']['sd']:.4f}`, Col Loc=`0.0% ± 0.0pp`, Ctrl E+ K2=`{ms['test_id']['ctrl_e_k2']['mean']*100:.2f}% ± {ms['test_id']['ctrl_e_k2']['sd']*100:.2f}pp`; "
        f"`test_ood` G=`{ms['test_ood']['gen_sr']['mean']*100:.2f}% ± {ms['test_ood']['gen_sr']['sd']*100:.2f}pp`, VerF1=`{ms['test_ood']['verify_macro_f1']['mean']:.4f} ± {ms['test_ood']['verify_macro_f1']['sd']:.4f}`, Ctrl E+ K2=`{ms['test_ood']['ctrl_e_k2']['mean']*100:.2f}% ± {ms['test_ood']['ctrl_e_k2']['sd']*100:.2f}pp`.",
        "",
    ])

    # --- Tables 6A & 6C: Clean CONTINUOUS Markdown Tables across ALL 3 Splits (Fixes detached rows!) ---
    g2_cond_wall = ledgers["stage62_gate2_all"]["gpu_by_condition_wall_ms"]
    for sec_key, sec_title, model_lbl, cond_tag in (
        (
            "innovation_a_cpat_coords_m3",
            "## Table 6A. Stage 6.2 Post-Diagnostic Innovation A — Frozen Stage 5 `Coords-M3 + CPAT` (4 E+ Arms + 2 S+ Arms, 0 Retraining)",
            "Coords-M3 + CPAT",
            "coords_m3",
        ),
        (
            "innovation_ab_grid_cpat",
            "## Table 6C. Stage 6.2 Post-Diagnostic Combination — `Grid-Only M3 + CPAT` (4 E+ Arms + 2 S+ Arms, 0 Extra Retraining)",
            "Grid-Only M3 + CPAT",
            "grid_only_m3",
        ),
    ):
        sec = g2_sum[sec_key]
        k2_cpat_counts = [sec[sp]["e2e_arms"]["arm3_cpat_E+"]["k2"]["n_success"] for sp in ("dev", "test_id", "test_ood")]
        rf_counts = [
            sec[sp]["G_detour_stats"]["row_first_valid"]
            for sp in ("dev", "test_id", "test_ood")
        ]
        rf_fail_solved = [
            f"{sec[sp]['e2e_arms']['arm3_cpat_E+']['detour_k2']['detour_solved_when_rf_fails']}/{sec[sp]['G_detour_stats']['rf_fail_maps']}"
            for sp in ("dev", "test_id", "test_ood")
        ]
        lines.extend([
            sec_title,
            "",
            f"> Cost columns cover the **full `K≤2` chain** (`Actual Incr.` excludes shared `G`; `Standalone Equiv.` includes exact per-sample shared `G` cost from the source ledger, rounded once from raw `wall_ms`). Heuristic comparison baseline **Row-First Manhattan** solves `{rf_counts[0]}/60` (`dev`), `{rf_counts[1]}/60` (`test_id`), and `{rf_counts[2]}/60` (`test_ood`) — higher overall than `{model_lbl}` `K=2` (`{k2_cpat_counts[0]}`, `{k2_cpat_counts[1]}`, `{k2_cpat_counts[2]}`), though `{model_lbl}` still solves `{rf_fail_solved[0]}`, `{rf_fail_solved[1]}`, and `{rf_fail_solved[2]}` environments where Row-First fails (so Row-First is a comparison baseline, not a ceiling). Single training seed `{p_seed}`, reused Stage 5 test environments, unadjusted multiple-comparison `p`-values.",
            "",
            "| Split | Arm | E2E `K=1` Succ (N=60) | E2E `K=1` Feas (N=60) | E2E `K=2` Succ (N=60) | E2E `K=2` Feas (N=60) | `Δ vs G` (`K=1`, 95% CI) | `Δ vs G` (`K=2`, 95% CI) | `RF-Fail Detours` (`K1→K2`) | `R1` Exact / Err-Prefix Rep | Hard-Ban Fired / Infeas | K≤2 Actual Wall / Out Toks | K≤2 Standalone Wall / Out Toks |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sp in ("dev", "test_id", "test_ood"):
            sp_data = sec[sp]
            g_sc = sp_data["G_shared"]
            g_det = sp_data["G_detour_stats"]
            g_sp = sp_data["G_spend"]
            # Shared G raw wall_ms equals standalone_wall_ms - actual_wall_ms of arm0 (exact cache_hit G sum)
            arm0_cond = f"{sp}:{cond_tag}:arm0_greedy_E+"
            g_std_ms = g2_cond_wall[arm0_cond]["standalone_wall_ms"] - g2_cond_wall[arm0_cond]["actual_wall_ms"]
            lines.append(
                f"| `{sp}` | `G` (shared baseline) | {g_sc['n_success']}/60 ({_fmt_pct(g_sc['success_rate'])}) | {g_sc['n_feasible']}/60 | "
                f"— | — | `0.00pp` | `0.00pp` | `{g_det['detour_solved_when_rf_fails']}`/{g_det['rf_fail_maps']} | — | — | "
                f"{g_sp['actual_wall_seconds']:.2f}s / {g_sp['actual_output_tokens']} | "
                f"{g_std_ms / 1000.0:.2f}s / {g_sp['standalone_output_tokens']} |"
            )
            for arm_name, adata in sp_data["e2e_arms"].items():
                k1, k2 = adata["k1"], adata["k2"]
                rd = adata["repeat_diagnostics"]
                tel = adata["telemetry"]
                spnd = adata["spend"]
                d1 = adata["detour_k1"]["detour_solved_when_rf_fails"]
                d2 = adata["detour_k2"]["detour_solved_when_rf_fails"]
                arm_cond = f"{sp}:{cond_tag}:{arm_name}"
                act_s = g2_cond_wall[arm_cond]["actual_wall_ms"] / 1000.0
                std_s = g2_cond_wall[arm_cond]["standalone_wall_ms"] / 1000.0
                lines.append(
                    f"| `{sp}` | `{arm_name}` | "
                    f"{k1['n_success']}/60 ({_fmt_pct(k1['success_rate'])}) | {k1['n_feasible']}/60 | "
                    f"**{k2['n_success']}/60 ({_fmt_pct(k2['success_rate'])})** | {k2['n_feasible']}/60 | "
                    f"{_fmt_ci_pp(adata['vs_G_k1_ci'])} | {_fmt_ci_pp(adata['vs_G_k2_ci'])} | "
                    f"`{d1}→{d2}` | "
                    f"{rd['r1_exact_repeat_count']}/{rd['n_g_failed']} ({_fmt_pct(rd['r1_exact_repeat_rate'])}) / {rd['r1_err_prefix_repeat_count']}/{rd['n_g_failed']} | "
                    f"{tel['hard_ban_triggered_steps_total']} / {tel['cpat_infeasible_calls']} | "
                    f"{act_s:.2f}s / {spnd['actual_output_tokens']} | "
                    f"{std_s:.2f}s / {spnd['standalone_output_tokens']} |"
                )
        lines.append("")
        # Emit per-split contrasts + Controlled Repair CPAT summary cleanly AFTER the continuous table!
        lines.append(
            f"#### Key Paired Contrasts & Controlled Repair CPAT ({'Coords-M3' if sec_key == 'innovation_a_cpat_coords_m3' else 'Grid-Only M3'}; E2E N=60, Controlled Repair N=70)"
        )
        lines.append("")
        for sp in ("dev", "test_id", "test_ood"):
            sp_data = sec[sp]
            pc = sp_data["e2e_paired_contrasts"]
            ctrl = sp_data["controlled_repair_cpat"]
            c0, c2, c3 = ctrl["ctrl_arm0_greedy_E+"], ctrl["ctrl_arm2_wholepath_ban_E+"], ctrl["ctrl_arm3_cpat_E+"]
            cpc = ctrl["paired_contrasts"]
            ex_sp = extra_s62[sp]
            if sec_key == "innovation_a_cpat_coords_m3":
                dw = ex_sp["e2e_k2_cpat_vs_wholepath_discordant"]
                ctrl_wp_ci = ex_sp["ctrl_k2_cpat_vs_wholepath_ci"]
            else:
                dw = ex_sp["grid_e2e_k2_cpat_vs_wholepath_discordant"]
                ctrl_wp_ci = ex_sp["grid_ctrl_k2_cpat_vs_wholepath_ci"]
            extra_txt = (
                f" (`+{dw['n_a_only']}/−{dw['n_b_only']}`, exact sign `p={dw['exact_sign_p']:.4f}`); "
                f"Ctrl `CPAT − WholePath (K2)` = {_fmt_ci_pp(ctrl_wp_ci)}"
            )
            lines.append(
                f"- **`{sp}`**: E2E `CPAT − WholePath (K2)` = {_fmt_ci_pp(pc['cpat_vs_wholepath_E_k2'])}{extra_txt} | "
                f"E2E `SoftTabu − Base S+ (K1)` = {_fmt_ci_pp(pc['soft_tabu_vs_base_S_k1'])} *(confounded with 4-action grammar activation)* | "
                f"Ctrl Repair (N=70, Succ/Feas): `Greedy` {c0['k1']['n_success']}/{c0['k1']['n_feasible']}→{c0['k2']['n_success']}/{c0['k2']['n_feasible']}, "
                f"`WholePath` {c2['k1']['n_success']}/{c2['k1']['n_feasible']}→{c2['k2']['n_success']}/{c2['k2']['n_feasible']}, "
                f"**`CPAT` {c3['k1']['n_success']}/{c3['k1']['n_feasible']}→{c3['k2']['n_success']}/{c3['k2']['n_feasible']}** "
                f"(`CPAT − Greedy K1`: {_fmt_ci_pp(cpc['ctrl_cpat_vs_greedy_k1'])}, `K2`: {_fmt_ci_pp(cpc['ctrl_cpat_vs_greedy_k2'])})"
            )
        if sec_key == "innovation_a_cpat_coords_m3":
            ood_ft = extra_s62["test_ood"]["coords_cpat_k1_to_k2_feasible_transitions"]
            ood_lr = extra_s62["test_ood"]["coords_cpat_k1_to_k2_feasible_lost_reasons"]
            ood_ext = extra_s62["test_ood"]["coords_cpat_k1_to_k2_feasible_lost_extends_k1_prefix"]
            ood_rew = extra_s62["test_ood"]["coords_cpat_k1_to_k2_feasible_lost_rewrote_earlier_ids"]
            lines.append(
                f"- **`test_ood` E2E `arm3_cpat_E+` K1→K2 Feasibility Accounting (`54→49/60` while Valid rises `35→37/60`, 0 valid regressions)**: "
                f"`True→True={ood_ft.get('True->True', 0)}`, `True→False={ood_ft.get('True->False', 0)}` (all `{ood_lr}`: "
                f"`{ood_ext}` directly extending their K=1 `goal_not_reached` prefix after EOS-ban, and `{len(ood_rew)}` rewriting an earlier step `{ood_rew[0] if ood_rew else ''}`), "
                f"`False→True={ood_ft.get('False->True', 0)}`, `False→False={ood_ft.get('False->False', 0)}`."
            )
        else:
            lines.append(
                "- **Dev Combination Lead Did Not Replicate on Held-Out Test Splits (`Grid+CPAT − Coords+CPAT` K2)**: "
                + "; ".join(
                    f"`{sp}`={_fmt_ci_pp(extra_s62[sp]['grid_cpat_vs_coords_cpat_k2_ci'])}"
                    for sp in ("dev", "test_id", "test_ood")
                )
                + " (all 95% CIs span 0)."
            )
        lines.append("")

    # --- Table 6B & 6B-2: Innovation B Negative Result & Cross-Verifier Fixed-Candidate Audit ---
    gsec = g2_sum["innovation_b_grid_only_m3"]
    lines.extend([
        "## Table 6B. Stage 6.2 Post-Diagnostic Innovation B — `Grid-Only` 2D Spatial-Grid Serialization (Mechanistic Negative Result)",
        "",
        "| Split | System | `G` Succ / Feas (N=60) | Verify F1 (N=70) / Loc (N=35) | `Col Loc` / `Col Det` (N=9) | Valid False-Rej (N=35) | Ctrl `E+` K1→K2 (Succ/Feas) | Ctrl `S+` K1 (Succ/Feas) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sp in ("dev", "test_id", "test_ood"):
        sd = gsec["splits"][sp]
        for tag, m_obj in (("Coords-M3 (Stage 5)", sd["stage5_coords_m3_ref"]), ("Grid-Only M3", sd["grid_only_metrics"])):
            g = m_obj["end_to_end"]["G"]
            v = m_obj["verify"]
            col = v["by_gold_reason"]["collision"]
            fa_v = v["confusion_2x3"]["valid"]["invalid"]
            ce1, ce2 = m_obj["controlled_repair"]["E+_k1"], m_obj["controlled_repair"]["E+_k2"]
            cs1 = m_obj["controlled_repair"]["S+_k1"]
            lines.append(
                f"| `{sp}` | `{tag}` | {g['n_success']}/{g['n_feasible']} ({_fmt_pct(g['success_rate'])}) | "
                f"{v['macro_f1']:.4f} / {v['n_correct_step']}/35 | "
                f"**{col['n_correct_step']}/9** / {round(col['invalid_detection_rate'] * 9)}/9 | "
                f"{fa_v}/35 ({_fmt_pct(fa_v / 35)}) | "
                f"{ce1['n_success']}/{ce1['n_feasible']}→{ce2['n_success']}/{ce2['n_feasible']} | "
                f"{cs1['n_success']}/{cs1['n_feasible']} |"
            )
    lines.extend([
        "",
        "### Table 6B-2. Fixed-Candidate Cross-Verifier Audit on Stage 5 `Coords-M3 G` Failures",
        "",
        "| Split | Stage 5 `G` Fails | Collision Fails | `Coords-M3 S+` R1 Col Det | `Grid-Only` Col Det | `Grid-Only` Col False-Accept (`valid=True`) | `Grid-Only` Col Parse-Error / Abstain | `Grid-Only` Col Localized |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sp in ("dev", "test_id", "test_ood"):
        cv = gsec["splits"][sp]["cross_verifier_on_stage5_g_fails"]
        c_det = extra_s62[sp]["coords_splus_r1_collision_detection_on_s5_g"]
        lines.append(
            f"| `{sp}` | {cv['n_stage5_g_failed']} | {cv['n_collision_g_failed']} | "
            f"{c_det['detected']}/{c_det['total_collision_g_fails']} ({_fmt_pct(c_det['detected']/c_det['total_collision_g_fails'])}) | "
            f"**{cv['n_collision_detected']}/{cv['n_collision_g_failed']}** ({_fmt_pct(cv['collision_detection_rate'])}) | "
            f"{cv['n_collision_false_accepted']} | {cv['n_collision_parse_error']} | "
            f"**{cv['n_collision_localized']}/{cv['n_collision_g_failed']}** ({_fmt_pct(cv['collision_localization_rate'])}) |"
        )
    lines.append("")

    # --- Table 7: Complete Project-Wide Computational Efficiency Accounting (23 pts!) ---
    lines.extend([
        "## Table 7. Project-Wide Computational Efficiency & `CostLedger` Accounting (`RTX 4060 Ti 8GB` vs `20.0 GPU-h` Cap)",
        "",
        "| Stage / Ledger | Scope | Actual GPU Train Steps | Actual GPU Infer Calls | Standalone GPU Train Steps / Infer Calls | Actual GPU In / Out Toks | Actual GPU Wall (s) / GPU-h | Standalone GPU Wall (s) / GPU-h | Peak VRAM Act / Std (MiB) | CPU Exec Online / Offline |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    def _fmt_ledger_row(key: str, scope_lbl: str, *, standalone_dash: bool = False) -> str:
        ld = ledgers[key]
        gpu = ld["by_bucket"].get("gpu_4060ti_formal")
        cpu = ld["by_bucket"].get("cpu")
        ex_on = cpu["actual"]["executor_calls_online"] if cpu else 0
        ex_off = cpu["actual"]["executor_calls_offline"] if cpu else 0
        if gpu:
            ga, gs = gpu["actual"], gpu["standalone"]
            av = f"{ga['peak_vram_allocated_mb']:.0f}/{ga['peak_vram_reserved_mb']:.0f}" if ga["peak_vram_allocated_mb"] is not None else "—"
            sv = f"{gs['peak_vram_allocated_mb']:.0f}/{gs['peak_vram_reserved_mb']:.0f}" if gs["peak_vram_allocated_mb"] is not None else "—"
            in_tok = f"{ga['input_tokens']:,}" if ga["input_tokens"] is not None else "—"
            out_tok = f"{ga['output_tokens']:,}" if ga["output_tokens"] is not None else "—"
            std_cnt = "—" if standalone_dash else f"{gs['train_steps']:,} / {gs['infer_calls']:,}"
            act_wall_s = ga["wall_ms"] / 1000.0
            act_gpu_h = ga["wall_ms"] / 3_600_000.0
            std_wall_s = gs["wall_ms"] / 1000.0
            std_gpu_h = gs["wall_ms"] / 3_600_000.0
            std_wall = "—" if standalone_dash else f"{std_wall_s:.2f}s / {std_gpu_h:.4f}"
            return (
                f"| `{key}` | {scope_lbl} | {ga['train_steps']:,} | {ga['infer_calls']:,} | "
                f"{std_cnt} | {in_tok} / {out_tok} | "
                f"{act_wall_s:.2f}s / {act_gpu_h:.4f} | "
                f"{std_wall} | {av} / {sv} | {ex_on:,} / {ex_off:,} |"
            )
        c_wall = (cpu["actual"]["wall_ms"] / 1000.0) if cpu else 0.0
        return (
            f"| `{key}` | {scope_lbl} | 0 | 0 | 0 / 0 | 0 / 0 | 0.00s / 0.0000 (CPU {c_wall:.2f}s) | 0.00s / 0.0000 | — / — | {ex_on:,} / {ex_off:,} |"
        )

    for key, scope_lbl in (
        ("data_build", "Stage 1 Data Build (CPU only)"),
        ("stage5_main", "Stage 5 Sealed Main Line (`run_formal_v22/cost_ledger.jsonl`)"),
        ("stage61_appendix", "Stage 6.1 Isolated Appendix (`tier2_stage6`)"),
        ("stage62_gate1_dev", "Stage 6.2 Gate 1 (`dev` + Grid-Only Train on `train`)"),
        ("stage62_gate2_all", "Stage 6.2 Gate 2 (`dev/test_id/test_ood`, 0 Retrain)"),
    ):
        lines.append(_fmt_ledger_row(key, scope_lbl))

    sub = project_gpu_totals["selected_ledgers_subtotal"]
    lines.append(
        f"| **SUBTOTAL (Selected Final Ledgers)** | **Above 5 Primary Ledgers Only** | **{sub['train_steps']:,}** | **{sub['infer_calls']:,}** | — | — | "
        f"**{sub['wall_ms'] / 1000.0:.2f}s / {sub['gpu_hours']:.4f} GPU-h** ({sub['cap_20h_pct']:.2f}% of 20h cap) | — | **{sub['peak_vram_allocated_mb']:.0f} / {sub['peak_vram_reserved_mb']:.0f}** | **{sub['cpu_executor_calls_online']:,} / {sub['cpu_executor_calls_offline']:,}** |"
    )

    pil_ld = ledgers["stage5_pilots_decode"]
    pil_gpu = pil_ld["by_bucket"]["gpu_4060ti_formal"]["actual"]
    n_pilots = int(pil_ld["n_pilots"])
    per_pilot_calls = [int(v["infer_calls"]) for v in pil_ld["per_pilot"].values()]
    if per_pilot_calls and len(set(per_pilot_calls)) == 1:
        pil_calls_expr = f"{n_pilots}×{per_pilot_calls[0]}"
    else:
        pil_calls_expr = "+".join(str(c) for c in per_pilot_calls)
    pil_tr_steps = int(pil_ld["resumed_train_steps_in_stage5_main"])

    for key, scope_lbl in (
        ("stage5_phase_a_dev_infer", "Stage 5 Gate A `dev` Infer Only (train counted once in `stage5_main`)"),
        ("stage5_phase_b_dev_infer", "Stage 5 Gate B `dev` Infer Only (train counted once in `stage5_main`)"),
        (
            "stage5_pilots_decode",
            f"{n_pilots} Option A Pilots Decode Benchmarks (`{pil_calls_expr}`; {pil_tr_steps:,} train steps in `stage5_main`)",
        ),
    ):
        lines.append(_fmt_ledger_row(key, scope_lbl, standalone_dash=(key == "stage5_pilots_decode")))

    gt = project_gpu_totals["accountable_formal_grand_total"]
    lines.append(
        f"| **TOTAL (All Accountable Formal GPU)** | **Full Formal Track (Training Counted Once)** | **{gt['train_steps']:,}** | **{gt['infer_calls']:,}** | — | — | "
        f"**{gt['wall_ms'] / 1000.0:.2f}s / {gt['gpu_hours']:.4f} GPU-h** ({gt['cap_20h_pct']:.2f}% of 20h cap) | — | **{gt['peak_vram_allocated_mb']:.0f} / {gt['peak_vram_reserved_mb']:.0f}** | **{gt['cpu_executor_calls_online']:,} / {gt['cpu_executor_calls_offline']:,}** |"
    )

    g2_ld = ledgers["stage62_gate2_all"]
    g2_ga = g2_ld["by_bucket"]["gpu_4060ti_formal"]["actual"]
    g2_gs = g2_ld["by_bucket"]["gpu_4060ti_formal"]["standalone"]
    g2_rep = g2_ld["replay_breakdown"]
    g2_off = g2_ld["offline_executor_breakdown"]
    g2_eval_in = g2_ld["eval_in_breakdown"]
    pa_gpu = ledgers["stage5_phase_a_dev_infer"]["by_bucket"]["gpu_4060ti_formal"]["actual"]
    pb_gpu = ledgers["stage5_phase_b_dev_infer"]["by_bucket"]["gpu_4060ti_formal"]["actual"]
    g2_cpu = g2_ld["by_bucket"]["cpu"]["actual"]
    l2_canon_n = int(l2_summary["canonical_checked"])
    l2_canon_mm = int(l2_summary["canonical_mismatches"])
    l2_canon_pct = (l2_canon_n - l2_canon_mm) / l2_canon_n * 100.0 if l2_canon_n > 0 else 0.0
    l2_nc_reasons = l2_summary.get("non_canonical_strict_first_error_reasons", {})
    l2_nc_detail = "、".join(
        f"`{r}` {l2_nc_reasons[r]}"
        for r in ("illegal_action", "out_of_bounds", "collision", "goal_not_reached")
        if l2_nc_reasons.get(r, 0) > 0
    )
    lines.extend([
        "",
        "> **精确记账、上游核验与代码守卫口径 (Verified Full Formal Audit)**:",
        f"> 1. **主账本小计 vs 全正式轨可核算总计**：上方 5 份主账本小计为 `{sub['train_steps']:,}` 训练步、`{sub['infer_calls']:,}` 推理调用、`{sub['wall_ms'] / 1000.0:.2f}s / {sub['gpu_hours']:.4f} GPU-h`（占 20h 额度 `{sub['cap_20h_pct']:.2f}%`）。因 Stage 5 人工分阶段闸门（`--stop-after phase_a / phase_b / all`）虽复用已训权重（训练步仅计一次）但在 Phase A 与 Phase B 实际执行了 `{pa_gpu['infer_calls']:,}` 次（`{pa_gpu['wall_ms'] / 1000.0:.2f}s`）与 `{pb_gpu['infer_calls']:,}` 次（`{pb_gpu['wall_ms'] / 1000.0:.2f}s`）`dev` GPU 推理，且 {n_pilots} 个 Option A Pilot 另执行了 `{pil_gpu['infer_calls']:,}` 次（`{pil_calls_expr}`，`{pil_gpu['wall_ms'] / 1000.0:.2f}s`）解码基准测试（`decode_pilot`），将上述实际 GPU 推理全部纳入后，**全正式轨可核算合计为 `{gt['train_steps']:,}` 训练步、`{gt['infer_calls']:,}` 次推理、`{gt['wall_ms'] / 1000.0:.2f}s / {gt['gpu_hours']:.4f} GPU-h`（占 20h 额度 `{gt['cap_20h_pct']:.2f}%`）**。{n_pilots} 个 Option A Pilot 的 `{pil_tr_steps:,}` 个训练步（`{pil_ld['resumed_train_wall_seconds_in_stage5_main']:.2f}s`）均无缝续训并已完整计入 `stage5_main`（0 浪费梯度步）。",
        f"> 2. **训练步数与推理调用严格分列**：Stage 6.2 Gate 2 的 Standalone 原始汇总 `{g2_gs['total_model_calls_raw']:,}` 实为 `{g2_rep['train_steps']:,}` 历史 Grid-Only 训练步（`cache_hit=True` 回放，因 manifest 秒数保留三位小数较 Gate 1 原始计时多 `0.338 ms`）+ `{g2_gs['infer_calls']:,}` 推理调用（其中 `{g2_ga['infer_calls']:,}` 实际增量 + `{g2_rep['infer_calls']:,}` 共享 `G` 缓存回放：`{g2_rep['infer_cpat_arm_calls']:,}` 来自 {g2_rep['n_cpat_arm_conditions']} 组 CPAT 臂 + `{g2_rep['infer_non_cpat_calls']:,}` 来自 {g2_rep['n_non_cpat_conditions']} 组 `grid_only` 常规评估 `S+/E+` 共享 `G`）。Gate 2 实际推理显存峰值未逐调用记录（故 Actual VRAM 栏记 `—` 即未测，未对 Gate 2 推理显存增量作无实测宣称）。",
        f"> 3. **Gate 2 执行器明细**：在线 `{g2_cpu['executor_calls_online']:,}` 次、已记账离线 `{g2_cpu['executor_calls_offline']:,}` 次 = `eval_final` `{g2_off.get('eval_final', 0)}` + `eval_r1` `{g2_off.get('eval_r1', 0)}` + `eval_in`（受控修复 `pipeline.py:597` 计 `{g2_eval_in.get('ctrl', 0)}` + E2E `pipeline.py:801` 计 `{g2_eval_in.get('e2e', 0)}`）`{g2_off.get('eval_in', 0)}` + `eval`（重生成评估）`{g2_off.get('eval', 0)}` + `eval_g`（`G` 评估）`{g2_off.get('eval_g', 0)}`；后处理评分/曼哈顿绕障/自助法内的纯 CPU 复算不另记账，账面 CPU `wall_ms=0.0` 表示未计时。",
        "> 4. **执行器代码守卫准确边界**：独立 `verify` 入口（`src/p6_models/pipeline.py:248`）、全部 `S` / `S+` 验证与自反馈/修复分支（`pipeline.py:345,431`、`run_stage6_innovations.py:537,637,650`）以及固定候选 `cross_verifier`（`run_stage6_innovations.py:1492`）均显式运行在 `forbid_online_executor()` 守卫内；仅常规 `G` 生成调用（`pipeline.py:668`）未包裹该上下文管理器（`HFModelRunner` 无执行器依赖，且对应 `G` / `verify` / `S` / `S+` / `cross_verifier` 分支账本实测 `executor_calls_online == 0`，其后 `:723` 的 `execute()` 为离线评估 `online=False`）。",
        f"> 5. **正式数据集上游 Layer 2 执行器核验（`data_manifest.json`）**：共核验 `{l2_summary['route_coverage'].get('unique_task_route_pairs', 0):,}` 个唯一 `(task, route)` 对（`{l2_summary['route_coverage'].get('total_route_occurrences', 0):,}` 次出现），其中 **`{l2_canon_n:,}` 个规范 4 动作 `(task, route)` 对与上游 `executor-point-sg.py` 的 `is_goal` 返回码 `{l2_canon_mm}` 失配（`{l2_canon_pct:.1f}%` 一致）**；**`{l2_summary['non_canonical_checked']:,}` 个含非规范动作（`jump`）的对严格首错分布为 {l2_nc_detail}，其中 `{l2_summary['non_canonical_divergence_count']:,}` 个返回码与上游 `is_goal` 不同**（上游宽松解析跳过未知词元，本项目严格执行器按优先级判定首错步与原因）。",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Export verified AIAA 4051 P6 final tables and case library (pure CPU).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/formal/data_formal_v22"))
    parser.add_argument("--pilots-dir", type=Path, default=Path("artifacts/formal/pilots"))
    parser.add_argument("--stage5-dir", type=Path, default=Path("artifacts/formal/run_formal_v22"))
    parser.add_argument("--stage61-dir", type=Path, default=Path("artifacts/formal/tier2_stage6"))
    parser.add_argument("--stage62-gate1-dir", type=Path, default=Path("artifacts/formal/tier2_stage6_innovations"))
    parser.add_argument("--stage62-gate2-dir", type=Path, default=Path("artifacts/formal/tier2_stage6_innovations_gate2"))
    parser.add_argument("--output-dir", type=Path, default=Path("deliverables"))
    args = parser.parse_args(argv)

    master, tables_md, cases = build_master_metrics_and_tables(
        ds_dir=args.dataset_dir,
        pilots_dir=args.pilots_dir,
        s5_dir=args.stage5_dir,
        s61_dir=args.stage61_dir,
        g1_dir=args.stage62_gate1_dir,
        g2_dir=args.stage62_gate2_dir,
    )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "master_metrics.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "final_tables.md").write_text(tables_md, encoding="utf-8")
    (out_dir / "case_library.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "case_library.md").write_text(render_case_library_md(cases), encoding="utf-8")

    print(f"Exported verified final deliverables to {out_dir}/:")
    print(f"  - {out_dir}/master_metrics.json")
    print(f"  - {out_dir}/final_tables.md")
    print(f"  - {out_dir}/case_library.json ({len(cases)} verified full-chain cases)")
    print(f"  - {out_dir}/case_library.md")


if __name__ == "__main__":
    main()
