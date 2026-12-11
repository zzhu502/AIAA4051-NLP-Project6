#!/usr/bin/env python3
"""5-dimension pure-CPU mechanistic diagnostic tool for any evaluation run directory.

Outputs:
1. Direct G & E2E stratification: RF_valid / RF_fail_reorder / RF_fail_detour (exact n/N).
2. Verify breakdown across all 4 failure reasons (det / loc / reason / joint) + valid FP / abstain.
3. Feasibility vs Success gap & goal_not_reached distance-to-goal distribution (with pool & denominator).
4. Failed-G repair diagnostics: trigger rate, R1 exact/prefix repeat rate, rescued & regressed counts.
5. Paired Row-First Manhattan heuristic comparison baseline (including RF-fail detours solved).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from p6_core import (
    ALLOWED_SPLITS_BY_MODE,
    SplitBundle,
    VALID_REASONS,
    assert_sealed_test_lock_valid,
    classify_rf_stratum,
    execute,
    load_split_bundle,
    manhattan_distance,
    read_jsonl,
    row_first_manhattan,
    score_controlled_repair,
    score_end_to_end,
    score_routes,
    score_verification,
)

SEALED_TEST_SPLITS = frozenset({"test_id", "test_ood", "test_dense"})


def diagnose_run_dir(
    *,
    dataset_dir: Path | str,
    run_dir: Path | str,
    split: str,
    mode: str = "inner_val",
    cot_style: Optional[str] = None,
    lock_path: Path | str = "artifacts/runs/sealed_test_opened.lock",
    eval_manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run pure-CPU 5-dimension mechanistic diagnostics (Row-First, RF_fail strata, collision loc, G repeats, gnr dist)."""
    if mode == "test_once" or split in SEALED_TEST_SPLITS:
        assert_sealed_test_lock_valid(lock_path, eval_manifest_path=eval_manifest_path)
    allowed = ALLOWED_SPLITS_BY_MODE[mode]
    bundle: SplitBundle = load_split_bundle(
        dataset_dir, split, allowed_splits=allowed, include_private_targets=True
    )
    assert bundle.targets_by_id is not None
    rdir = Path(run_dir)
    report: Dict[str, Any] = {"split": split, "run_dir": str(rdir)}

    # 5. Row-First Manhattan baseline on generate panel (explicitly split reorder vs true detour!)
    gen_samples = bundle.samples_by_task["generate"]
    rf_valid_ids = set()
    rf_fail_ids = set()
    rf_fail_reorder_ids = set()
    rf_fail_detour_ids = set()
    for s in gen_samples:
        tv = bundle.tasks_by_hash[s["task_hash"]]
        stratum = classify_rf_stratum(tv)
        if stratum == "rf_valid":
            rf_valid_ids.add(s["sample_id"])
        else:
            rf_fail_ids.add(s["sample_id"])
            if stratum == "rf_fail_reorder":
                rf_fail_reorder_ids.add(s["sample_id"])
            elif stratum == "rf_fail_detour":
                rf_fail_detour_ids.add(s["sample_id"])
    report["row_first_baseline"] = {
        "n_total": len(gen_samples),
        "n_rf_valid": len(rf_valid_ids),
        "rf_success_rate": len(rf_valid_ids) / max(len(gen_samples), 1),
        "n_rf_fail": len(rf_fail_ids),
        "n_rf_fail_reorder": len(rf_fail_reorder_ids),
        "n_rf_fail_detour": len(rf_fail_detour_ids),
    }

    # 1. Direct G
    g_path = rdir / "pred_G.jsonl"
    g_preds_by_id: Dict[str, Dict[str, Any]] = {}
    if g_path.is_file():
        g_preds = read_jsonl(g_path)
        g_preds_by_id = {p["sample_id"]: p for p in g_preds}
        g_score = score_routes(
            gen_samples, g_preds, bundle.targets_by_id,
            task_lookup=bundle.tasks_by_hash, panel_name="G", expected_denominator=len(gen_samples),
        )
        exact_rf = sum(
            1 for s in gen_samples
            if g_preds_by_id.get(s["sample_id"], {}).get("final_actions")
            == row_first_manhattan(bundle.tasks_by_hash[s["task_hash"]])
        )
        succ_g_ids = set(g_score["indices"]["success_ids"])
        report["direct_G"] = {
            "n_total": g_score["n_total"],
            "n_success": g_score["n_success"],
            "n_feasible": g_score["n_feasible"],
            "n_optimal": g_score["n_optimal"],
            "success_rate": g_score["success_rate"],
            "feasibility": g_score["feasibility"],
            "exact_matches_row_first": exact_rf,
            "rf_fail_all_solved": len(succ_g_ids & rf_fail_ids),
            "rf_fail_reorder_solved": len(succ_g_ids & rf_fail_reorder_ids),
            "rf_fail_detour_solved": len(succ_g_ids & rf_fail_detour_ids),
            "by_rf_stratum": g_score.get("by_rf_stratum"),
            "failure_reasons": g_score["failure_reason_distribution"],
            "gnr_dist_to_goal": g_score["goal_not_reached_dist_to_goal"],
        }

    # 2. Independent Verify
    v_path = rdir / "pred_verify.jsonl"
    if v_path.is_file():
        v_preds = read_jsonl(v_path)
        v_score = score_verification(
            bundle.samples_by_task["verify"], v_preds, bundle.targets_by_id,
            cot_style=cot_style, task_lookup=bundle.tasks_by_hash,
            expected_denominator=len(bundle.samples_by_task["verify"]),
        )
        per_reason = {}
        for r in VALID_REASONS:
            sub = v_score["by_gold_reason"].get(r)
            if sub:
                per_reason[r] = {
                    "n": sub["n_gold_invalid"],
                    "det": sub["confusion_2x3"]["invalid"]["invalid"],
                    "loc": sub["n_correct_step"],
                    "reason_ok": sub["n_correct_reason"],
                    "joint": sub["n_correct_joint"],
                    "false_accept": sub["confusion_2x3"]["invalid"]["valid"],
                }
        report["verify"] = {
            "n_total": v_score["n_total"],
            "macro_f1": v_score["macro_f1"],
            "loc_acc": v_score["localization_accuracy"],
            "n_correct_step": v_score["n_correct_step"],
            "n_gold_invalid": v_score["n_gold_invalid"],
            "valid_false_reject": v_score["confusion_2x3"]["valid"]["invalid"],
            "n_parse_error": v_score["n_parse_error"],
            "by_reason": per_reason,
            "stcot_diagnostics": v_score.get("stcot_diagnostics"),
        }

    # 3 & 4. All E2E and Controlled Repair prediction files
    e2e_reports: Dict[str, Any] = {}
    ctrl_reports: Dict[str, Any] = {}
    for pfile in sorted(rdir.glob("pred_*.jsonl")):
        name = pfile.stem
        if name in ("pred_G", "pred_verify"):
            continue
        preds = read_jsonl(pfile)
        if name.startswith("pred_e2e_"):
            init_execs = {sid: p.get("final_execution") for sid, p in g_preds_by_id.items()} if g_preds_by_id else None
            sc = score_end_to_end(
                gen_samples, preds, bundle.targets_by_id,
                initial_executions_by_id=init_execs, task_lookup=bundle.tasks_by_hash,
                expected_denominator=len(gen_samples),
            )
            # Failed-G repetition & rescue telemetry
            n_g_fail = n_r1_exact_rep = n_r1_triggered = n_rescued = n_regressed = 0
            for rec in preds:
                sid = rec["sample_id"]
                init_a = rec.get("initial_actions")
                if init_a is None:
                    continue
                tv = bundle.tasks_by_hash[next(s["task_hash"] for s in gen_samples if s["sample_id"] == sid)]
                g_ok = execute(tv, init_a).valid
                f_ok = bool((rec.get("final_execution") or {}).get("valid", False))
                if g_ok and not f_ok:
                    n_regressed += 1
                if not g_ok:
                    n_g_fail += 1
                    if f_ok:
                        n_rescued += 1
                    rds = rec.get("rounds", [])
                    if rds and rds[0].get("output_actions") is not None:
                        n_r1_triggered += 1
                        if rds[0]["output_actions"] == init_a:
                            n_r1_exact_rep += 1
            pool_mode = preds[0].get("candidate_pool_mode", "none") if preds else "none"
            succ_e_ids = set(sc["indices"]["success_ids"])
            e2e_reports[name] = {
                "n_total": sc["n_total"],
                "candidate_pool_mode": pool_mode,
                "n_success": sc["n_success"],
                "n_feasible": sc["n_feasible"],
                "n_optimal": sc["n_optimal"],
                "success_rate": sc["success_rate"],
                "feasibility": sc["feasibility"],
                "rf_fail_all_solved": len(succ_e_ids & rf_fail_ids),
                "rf_fail_reorder_solved": len(succ_e_ids & rf_fail_reorder_ids),
                "rf_fail_detour_solved": len(succ_e_ids & rf_fail_detour_ids),
                "by_rf_stratum": sc.get("by_rf_stratum"),
                "gnr_dist_to_goal": sc["goal_not_reached_dist_to_goal"],
                "failed_g_count": n_g_fail,
                "failed_g_r1_triggered": n_r1_triggered,
                "failed_g_r1_exact_repeat": n_r1_exact_rep,
                "rescued_from_g": n_rescued,
                "regressed_from_g": n_regressed,
            }
        elif name.startswith("pred_ctrl_"):
            rep_samples = bundle.samples_by_task["repair"]
            sc = score_controlled_repair(
                rep_samples, preds, bundle.targets_by_id,
                task_lookup=bundle.tasks_by_hash, expected_denominator=len(rep_samples),
            )
            pool_mode = preds[0].get("candidate_pool_mode", "none") if preds else "none"
            ctrl_reports[name] = {
                "n_total": sc["n_total"],
                "candidate_pool_mode": pool_mode,
                "n_success": sc["n_success"],
                "n_feasible": sc["n_feasible"],
                "n_optimal": sc["n_optimal"],
                "repair_success_rate": sc["repair_success_rate"],
                "feasibility": sc["feasibility"],
                "gnr_dist_to_goal": sc["goal_not_reached_dist_to_goal"],
                "by_reason_succ": {
                    r: f"{sc['by_gold_reason'][r]['n_success']}/{sc['by_gold_reason'][r]['n_total']}"
                    for r in VALID_REASONS
                    if r in sc["by_gold_reason"]
                },
            }

    report["e2e_arms"] = e2e_reports
    report["ctrl_arms"] = ctrl_reports
    return report


def main() -> None:
    """CLI entrypoint for running 5-dimension pure-CPU diagnostics on a frozen evaluation directory."""
    parser = argparse.ArgumentParser(description="Run 5-dimension mechanistic diagnostics.")
    parser.add_argument("--dataset-dir", default="artifacts/data/standard")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--mode", choices=("inner_val", "dev", "test_once"), default="inner_val")
    parser.add_argument("--cot-style", default=None)
    parser.add_argument("--lock-path", default="artifacts/runs/sealed_test_opened.lock")
    parser.add_argument("--eval-manifest", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    rep = diagnose_run_dir(
        dataset_dir=args.dataset_dir,
        run_dir=args.run_dir,
        split=args.split,
        mode=args.mode,
        cot_style=args.cot_style,
        lock_path=args.lock_path,
        eval_manifest_path=args.eval_manifest,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
