#!/usr/bin/env python3
"""Pure-CPU offline table & case-library exporter from frozen prediction and ledger artifacts.

Zero GPU calls, zero online test touches. Reads only frozen `eval_summary.json`,
`diagnostics.json`, `pred_*.jsonl`, optional `primary_selection.json`, and
`artifacts/runs/cost_ledger.jsonl` to emit:
- `summary_tables.md`  (Master Results, Failure Breakdown, Quality-Cost & Dual Ledger, Case Traces)
- `summary_bundle.json` (Machine-readable structured companion for Report / Poster / Interview)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from p6_core import (
    ContractError,
    CostLedger,
    VALID_REASONS,
    assert_safe_output_path,
    file_sha256,
    read_jsonl,
)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.2f}%"


def _fmt_frac(n: Optional[int], d: Optional[int]) -> str:
    if n is None or d is None:
        return "-"
    return f"{n}/{d}"


def _extract_case_traces(run_dir: Path, max_cases: int = 4) -> List[Dict[str, Any]]:
    """Deterministically pick rescued & failure repair traces for end-to-end interpretability."""
    cases: List[Dict[str, Any]] = []
    # Prefer E_cpat, then E_greedy
    candidates = [
        run_dir / "pred_e2e_E_cpat.jsonl",
        run_dir / "pred_e2e_E_greedy.jsonl",
        run_dir / "pred_ctrl_E_cpat.jsonl",
        run_dir / "pred_ctrl_E_greedy.jsonl",
    ]
    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        return cases

    preds = read_jsonl(chosen)
    rescued: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    for rec in sorted(preds, key=lambda r: r["sample_id"]):
        rds = rec.get("rounds", [])
        if not rds:
            continue
        f_ok = bool((rec.get("final_execution") or {}).get("valid", False))
        entry = {
            "source_file": str(chosen),
            "sample_id": rec["sample_id"],
            "condition": rec.get("condition"),
            "candidate_pool_mode": rec.get("candidate_pool_mode", "none"),
            "selected_pool_tag": rec.get("selected_pool_tag"),
            "initial_actions": rec.get("initial_actions"),
            "final_returned_route": rec.get("final_returned_route", rec.get("final_actions")),
            "final_execution": rec.get("final_execution"),
            "stop_reason": rec.get("stop_reason"),
            "rounds": [
                {
                    "round": rd.get("round"),
                    "input_actions": rd.get("input_actions"),
                    "feedback": rd.get("feedback"),
                    "new_tabu_edge": rd.get("new_tabu_edge"),
                    "output_actions": rd.get("output_actions"),
                    "next_round_input": rd.get("next_round_input"),
                }
                for rd in rds
            ],
        }
        if f_ok:
            rescued.append({**entry, "case_type": "rescued_success"})
        else:
            failed.append({**entry, "case_type": "unrecovered_failure"})

    half = max(1, max_cases // 2)
    cases.extend(rescued[:half])
    cases.extend(failed[: max_cases - len(cases)])
    return cases


def build_summary_bundle(
    *,
    run_dirs: Sequence[Path | str] = (),
    ledger_path: Path | str,
    primary_selection_path: Optional[Path | str] = None,
    exclude_exp_prefixes: Sequence[str] = (),
    eval_manifest_path: Optional[Path | str] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    cases_by_run: Dict[str, List[Dict[str, Any]]] = {}
    eval_manifest_audit: Optional[Dict[str, Any]] = None

    effective_run_dirs: List[Path] = [Path(p) for p in run_dirs]
    strict_mode = bool(strict or eval_manifest_path is not None)

    if eval_manifest_path is not None:
        em_p = Path(eval_manifest_path)
        if not em_p.is_file():
            raise ContractError(f"Missing eval_manifest.json at {em_p}")
        em = json.loads(em_p.read_text(encoding="utf-8"))
        skipped = dict(em.get("skipped_splits") or {})
        completed = dict(em.get("completed") or {})
        expected_cells: List[str] = []
        verified_cells: List[str] = []
        missing_cells: List[str] = []
        manifest_dirs: List[Path] = []
        for arm in em.get("arms", []):
            aid = str(arm["arm_id"])
            if exclude_exp_prefixes and any(aid.startswith(pfx) for pfx in exclude_exp_prefixes):
                continue
            for sp in em.get("splits", []):
                if sp in skipped:
                    continue
                cell = f"{aid}:{sp}"
                expected_cells.append(cell)
                cinfo = completed.get(cell)
                if not cinfo:
                    missing_cells.append(cell)
                    continue
                sp_file = Path(cinfo["summary_path"])
                if not sp_file.is_file() or file_sha256(sp_file) != cinfo["summary_sha256"]:
                    raise ContractError(f"eval_manifest integrity failure on {cell}: summary_sha256 mismatch.")
                dp_file = Path(cinfo.get("diagnostics_path") or (sp_file.parent / "diagnostics.json"))
                if not dp_file.is_file():
                    raise ContractError(f"eval_manifest integrity failure on {cell}: missing {dp_file}")
                if cinfo.get("diagnostics_sha256") and file_sha256(dp_file) != cinfo["diagnostics_sha256"]:
                    raise ContractError(f"eval_manifest integrity failure on {cell}: diagnostics_sha256 mismatch.")
                verified_cells.append(cell)
                manifest_dirs.append(sp_file.parent)
        if missing_cells:
            raise ContractError(f"eval_manifest missing expected completed cells: {missing_cells}")
        eval_manifest_audit = {
            "eval_manifest_path": str(em_p),
            "status": em.get("status"),
            "freeze_manifest_sha256": em.get("freeze_manifest_sha256"),
            "lock_sha256": em.get("lock_sha256"),
            "dense_unseal_status": em.get("dense_unseal_status"),
            "skipped_splits": skipped,
            "n_expected_cells": len(expected_cells),
            "n_verified_cells": len(verified_cells),
        }
        if not effective_run_dirs:
            effective_run_dirs = manifest_dirs

    for rdir in effective_run_dirs:
        s_path = rdir / "eval_summary.json"
        if not s_path.is_file():
            if strict_mode:
                raise ContractError(f"Missing required eval_summary.json in {rdir}")
            continue
        summary = json.loads(s_path.read_text(encoding="utf-8"))
        exp_id = str(summary.get("exp_id", summary["exp_name"]))
        if exclude_exp_prefixes and any(exp_id.startswith(pfx) for pfx in exclude_exp_prefixes):
            continue
        d_path = rdir / "diagnostics.json"
        if strict_mode and not d_path.is_file():
            raise ContractError(f"Missing required diagnostics.json in {rdir}")
        diag = json.loads(d_path.read_text(encoding="utf-8")) if d_path.is_file() else {}

        g = summary["scores"]["generate"]
        v = summary["scores"]["verify"]
        ctrl = summary["scores"]["controlled_repair"]
        ctrl_k1 = summary["scores"].get("controlled_repair_k1", {})
        ctrl_tr = summary["scores"].get("controlled_repair_k1_to_k2", {})
        e2e = summary["scores"]["end_to_end"]

        rf_strata = g.get("by_rf_stratum") or {}
        v_by_reason = diag.get("verify", {}).get("by_reason", {})
        coll_v = v_by_reason.get("collision") or {}

        # [P1 #8] Pre-registered primary display arms (NEVER max() across test splits!)
        primary_e_arm = "E_cpat" if "E_cpat" in ctrl else ("E_greedy" if "E_greedy" in ctrl else None)
        primary_s_arm = "S_s_soft_tabu" if "S_s_soft_tabu" in e2e else ("S_s_greedy" if "S_s_greedy" in e2e else None)

        rows.append(
            {
                "run_dir": str(rdir),
                "exp_id": exp_id,
                "exp_name": summary["exp_name"],
                "git_commit": summary.get("git_commit"),
                "model_key": summary["model_key"],
                "model_id": summary["model_id"],
                "split": summary["split"],
                "n_params": summary.get("n_params"),
                "checkpoint_hash": summary.get("checkpoint_hash"),
                "config_hash": summary.get("config_hash"),
                "primary_e_arm": primary_e_arm,
                "primary_s_arm": primary_s_arm,
                "g_n_total": g["n_total"],
                "g_n_success": g["n_success"],
                "g_sr": g["success_rate"],
                "g_feas": g["feasibility"],
                "g_opt": g["optimality_all"],
                "g_gnr_dist": g.get("goal_not_reached_dist_to_goal") or {},
                "g_rf_fail_reorder": _fmt_frac(
                    (rf_strata.get("rf_fail_reorder") or {}).get("n_success"),
                    (rf_strata.get("rf_fail_reorder") or {}).get("n_total"),
                ),
                "g_rf_fail_detour": _fmt_frac(
                    (rf_strata.get("rf_fail_detour") or {}).get("n_success"),
                    (rf_strata.get("rf_fail_detour") or {}).get("n_total"),
                ),
                "v_n_total": v["n_total"],
                "v_macro_f1": v["macro_f1"],
                "v_loc_acc": v["localization_accuracy"],
                "v_coll_loc": _fmt_frac(coll_v.get("loc"), coll_v.get("n")),
                "ctrl_arms": {
                    arm: {
                        "n_total": sc["n_total"],
                        "n_success": sc["n_success"],
                        "sr_k1": (ctrl_k1.get(arm) or {}).get("repair_success_rate"),
                        "sr_k2": sc["repair_success_rate"],
                        "feas": sc["feasibility"],
                        "opt": sc["optimality_all"],
                        "k1_to_k2_rescued": (ctrl_tr.get(arm) or {}).get("n_rescued"),
                        "k1_to_k2_regressed": (ctrl_tr.get(arm) or {}).get("n_regressed"),
                        "pool_mode": (diag.get("ctrl_arms", {}).get(f"pred_ctrl_{arm}") or {}).get("candidate_pool_mode", "none"),
                        "gnr_dist": sc.get("goal_not_reached_dist_to_goal") or {},
                    }
                    for arm, sc in ctrl.items()
                },
                "e2e_arms": {
                    arm: {
                        "n_total": sc["n_total"],
                        "n_success": sc["n_success"],
                        "sr": sc["end_to_end_success"],
                        "feas": sc["feasibility"],
                        "opt": sc["optimality_all"],
                        "pool_mode": (diag.get("e2e_arms", {}).get(f"pred_e2e_{arm}") or {}).get("candidate_pool_mode", "none"),
                        "gnr_dist": sc.get("goal_not_reached_dist_to_goal") or {},
                    }
                    for arm, sc in e2e.items()
                },
                "verify_by_reason": v_by_reason,
            }
        )
        traces = _extract_case_traces(rdir)
        if traces:
            cases_by_run[f"{exp_id}@{summary['split']}"] = traces

    ledger = CostLedger.load_jsonl(ledger_path)
    cost_summary = ledger.summarize()
    primary_sel = None
    if primary_selection_path and Path(primary_selection_path).is_file():
        primary_sel = json.loads(Path(primary_selection_path).read_text(encoding="utf-8"))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_manifest_audit": eval_manifest_audit,
        "primary_selection": primary_sel,
        "runs": rows,
        "cost_summary": cost_summary,
        "case_library": cases_by_run,
    }


def render_markdown_tables(bundle: Mapping[str, Any]) -> str:
    lines: List[str] = ["# Project 6 — Evaluation & Compute Summary", ""]

    # 1. Cost & Hardware Accounting Summary
    cs = bundle["cost_summary"]
    lines.append("## 1. Standalone Compute Ledger (Actual vs Standalone-Equivalent)")
    lines.append("")
    lines.append("| Device Bucket | Actual Wall (s) | Actual GPU-h | Standalone Wall (s) | Standalone GPU-h | Model Calls (Act / Equiv) | Online Exec Calls | Peak VRAM Alloc / Res (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for bucket, vals in sorted(cs.get("by_device_bucket", {}).items()):
        act = vals["actual_spend"]
        eq = vals["standalone_equivalent_spend"]
        alloc = "-" if act["peak_vram_allocated_mb"] is None else f"{act['peak_vram_allocated_mb']:.1f}"
        res = "-" if act["peak_vram_reserved_mb"] is None else f"{act['peak_vram_reserved_mb']:.1f}"
        act_gh = f"{act['gpu_hours_if_gpu']:.4f}" if bucket != "cpu" else "-"
        eq_gh = f"{eq['gpu_hours_if_gpu']:.4f}" if bucket != "cpu" else "-"
        lines.append(
            f"| `{bucket}` | {act['wall_seconds']:.2f} | {act_gh} | "
            f"{eq['wall_seconds']:.2f} | {eq_gh} | "
            f"{act['model_calls']} / {eq['model_calls']} | {act['executor_calls_online']} | {alloc} / {res} |"
        )
    lines.append("")

    # By phase breakdown
    lines.append("### Phase Breakdown (Actual Spend)")
    lines.append("")
    lines.append("| Phase | Wall (s) | Wall (h) | Model Calls | Input Tokens | Output Tokens |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for ph, vals in sorted(cs.get("by_phase", {}).items()):
        act = vals["actual_spend"]
        lines.append(
            f"| `{ph}` | {act['wall_seconds']:.2f} | {act['gpu_hours_if_gpu']:.4f} | "
            f"{act['model_calls']} | {act['input_tokens']} | {act['output_tokens']} |"
        )
    lines.append("")

    # 2. Primary Model Selection
    ps = bundle.get("primary_selection")
    if ps:
        lines.append("## 2. Formal `dev` Primary Model Selection (Unrounded)")
        lines.append("")
        lines.append(f"- Winner: **`{ps['primary_model_key']}`** (`{ps['primary_model_id']}`), `Score_dev = {ps['primary_score_dev_raw']:.8f}` (display `{ps['primary_score_dev_display']:.6f}`)")
        lines.append("")
        lines.append("| Model | Params | G SR | Verify Macro-F1 | Ctrl E K=1 SR | Score_dev (Raw) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for c in ps.get("ranked_candidates", []):
            lines.append(
                f"| `{c['model_key']}` | {c['n_params']:,} | {_fmt_pct(c['gen_sr'])} | "
                f"{_fmt_pct(c['verify_macro_f1'])} | {_fmt_pct(c['ctrl_repair_e_sr'])} | {c['score_dev_raw']:.8f} |"
            )
        lines.append("")

    # 3. Master Results Table (STRICTLY pre-registered primary arms; NO post-hoc max() selection!)
    ema = bundle.get("eval_manifest_audit")
    if ema:
        lines.append("## 2b. Sealed Manifest Completeness Audit")
        lines.append("")
        lines.append(
            f"- Status: `{ema['status']}` | Verified cells: `{ema['n_verified_cells']}/{ema['n_expected_cells']}` | "
            f"Dense unseal: `{ema['dense_unseal_status']}` | Skipped splits: `{ema['skipped_splits'] or 'none'}`"
        )
        lines.append("")

    lines.append("## 3. Master Results (Pre-Registered Primary Arms Only, with `RF_fail` & Collision Localization)")
    lines.append("")
    lines.append("| Run (`exp_id`) | Split | Commit | G SR (N) | G Feas | G Opt | RF_reorder | RF_detour | Ver F1 (N) | Ver Loc | Coll Loc | Primary E Ctrl K2 (arm/pool) | Primary E E2E SR / Feas / Opt (arm/pool) | Primary S E2E SR (arm) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for r in bundle.get("runs", []):
        pe = r.get("primary_e_arm")
        ps_arm = r.get("primary_s_arm")
        ec_v = r["ctrl_arms"].get(pe) if pe else None
        ee_v = r["e2e_arms"].get(pe) if pe else None
        se_v = r["e2e_arms"].get(ps_arm) if ps_arm else None

        ec_str = f"{_fmt_pct(ec_v['sr_k2'])} `{pe}/{ec_v['pool_mode']}`" if ec_v else "-"
        ee_str = (
            f"{_fmt_pct(ee_v['sr'])} / {_fmt_pct(ee_v['feas'])} / {_fmt_pct(ee_v['opt'])} `{pe}/{ee_v['pool_mode']}`"
            if ee_v
            else "-"
        )
        se_str = f"{_fmt_pct(se_v['sr'])} `{ps_arm}`" if se_v else "-"
        commit_short = str(r.get("git_commit") or "-")[:7]

        lines.append(
            f"| `{r.get('exp_id', r['exp_name'])}` | `{r['split']}` | `{commit_short}` | {_fmt_pct(r['g_sr'])} ({r['g_n_total']}) | "
            f"{_fmt_pct(r['g_feas'])} | {_fmt_pct(r['g_opt'])} | {r['g_rf_fail_reorder']} | {r['g_rf_fail_detour']} | "
            f"{_fmt_pct(r['v_macro_f1'])} ({r['v_n_total']}) | {_fmt_pct(r['v_loc_acc'])} | {r['v_coll_loc']} | "
            f"{ec_str} | {ee_str} | {se_str} |"
        )
    lines.append("")

    # 3b. Full Decoding-Arm Ablation Table (every E & S arm side-by-side, zero post-hoc cherry-picking)
    lines.append("## 3b. Full Decoding-Arm Ablation (All E and S Arms)")
    lines.append("")
    lines.append("| Run (`exp_id`) | Split | Arm | Ctrl Pool | Ctrl K1 | Ctrl K2 | Ctrl Feas | E2E Pool | E2E SR | E2E Feas | E2E Opt |")
    lines.append("|---|---|---|---|---:|---:|---:|---|---:|---:|---:|")
    for r in bundle.get("runs", []):
        all_arms = sorted(set(r["ctrl_arms"].keys()) | set(r["e2e_arms"].keys()))
        for arm in all_arms:
            cv = r["ctrl_arms"].get(arm)
            ev = r["e2e_arms"].get(arm)
            lines.append(
                f"| `{r.get('exp_id', r['exp_name'])}` | `{r['split']}` | `{arm}` | "
                f"`{cv['pool_mode'] if cv else '-'}` | {_fmt_pct(cv['sr_k1']) if cv else '-'} | "
                f"{_fmt_pct(cv['sr_k2']) if cv else '-'} | {_fmt_pct(cv['feas']) if cv else '-'} | "
                f"`{ev['pool_mode'] if ev else '-'}` | {_fmt_pct(ev['sr']) if ev else '-'} | "
                f"{_fmt_pct(ev['feas']) if ev else '-'} | {_fmt_pct(ev['opt']) if ev else '-'} |"
            )
    lines.append("")

    # 3c. Zero-Training Offline 1-Step Goal-Completion Symbolic Counterfactual Diagnostic (NOT primary score, NOT S panel)
    lines.append("## 3c. Offline 1-Step Goal-Completion Counterfactual Bound (Symbolic Post-Processing Diagnostic Only)")
    lines.append("")
    lines.append("> Note: Deterministic offline upper bound adding 1 symbolic step ONLY when a returned feasible route ends at Manhattan distance 1 from the goal. Excluded from primary metrics and NEVER applied to the zero-executor S panel; optimality is not inferred.")
    lines.append("")
    lines.append("| Run (`exp_id`) | Split | Direct G Raw | Direct G +1-Step Bound (`dist=1`) | Primary E E2E Arm | E2E Raw | E2E +1-Step Bound (`dist=1`) |")
    lines.append("|---|---|---:|---:|---|---:|---:|")
    for r in bundle.get("runs", []):
        g_d1 = int((r.get("g_gnr_dist") or {}).get("1", 0))
        g_raw = int(r.get("g_n_success", 0))
        g_tot = int(r["g_n_total"])
        pe = r.get("primary_e_arm")
        ev = r["e2e_arms"].get(pe) if pe else None
        if ev:
            e_d1 = int((ev.get("gnr_dist") or {}).get("1", 0))
            e_raw = int(ev.get("n_success", 0))
            e_tot = int(ev["n_total"])
            e_raw_s = f"{e_raw}/{e_tot}"
            e_bnd_s = f"{e_raw + e_d1}/{e_tot} (+{e_d1})"
        else:
            e_raw_s = e_bnd_s = "-"
        lines.append(
            f"| `{r.get('exp_id', r['exp_name'])}` | `{r['split']}` | {g_raw}/{g_tot} | {g_raw + g_d1}/{g_tot} (+{g_d1}) | "
            f"`{pe or '-'}` | {e_raw_s} | {e_bnd_s} |"
        )
    lines.append("")

    # 4. Quality-Cost K=1 -> K=2 Round Transitions
    lines.append("## 4. Controlled Repair Round-1 → Round-2 Marginal Gains")
    lines.append("")
    lines.append("| Run | Split | Arm | Pool | N | K=1 SR | K=2 SR | Rescued | Regressed | Feasible |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in bundle.get("runs", []):
        for arm, vals in sorted(r["ctrl_arms"].items()):
            lines.append(
                f"| `{r['exp_name']}` | `{r['split']}` | `{arm}` | `{vals['pool_mode']}` | {vals['n_total']} | "
                f"{_fmt_pct(vals['sr_k1'])} | {_fmt_pct(vals['sr_k2'])} | "
                f"{vals['k1_to_k2_rescued']} | {vals['k1_to_k2_regressed']} | {_fmt_pct(vals['feas'])} |"
            )
    lines.append("")

    # 5. Per-Failure-Type Verification Breakdown
    lines.append("## 5. Verification Breakdown by Failure Type")
    lines.append("")
    lines.append("| Run | Split | Reason | N | Detected | Step Loc | Reason OK | Joint OK | False Accept |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in bundle.get("runs", []):
        vbr = r.get("verify_by_reason") or {}
        for reason in VALID_REASONS:
            if reason in vbr:
                m = vbr[reason]
                lines.append(
                    f"| `{r['exp_name']}` | `{r['split']}` | `{reason}` | {m['n']} | "
                    f"{m['det']} | {m['loc']} | {m['reason_ok']} | {m['joint']} | {m['false_accept']} |"
                )
    lines.append("")

    # 6. Case Library (at least 2 detailed repair traces)
    if bundle.get("case_library"):
        lines.append("## 6. Deterministic Repair Case Traces")
        lines.append("")
        for run_key, cases in sorted(bundle["case_library"].items()):
            lines.append(f"### `{run_key}`")
            for c in cases:
                fe = c.get("final_execution") or {}
                lines.append(
                    f"- **`{c['sample_id']}`** (`{c['case_type']}`, pool=`{c['candidate_pool_mode']}`, "
                    f"selected=`{c['selected_pool_tag']}`, stop=`{c['stop_reason']}`): "
                    f"init=`{' '.join(c['initial_actions'] or [])}` → final=`{' '.join(c['final_returned_route'] or [])}` "
                    f"(valid=`{fe.get('valid')}`, reason=`{fe.get('reason')}`, step=`{fe.get('step')}`)"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pure-CPU Markdown & JSON summary tables.")
    parser.add_argument("--run-dirs", nargs="*", default=[], help="Directories containing eval_summary.json.")
    parser.add_argument("--eval-manifest", default=None, help="Sealed eval_manifest.json for strict cell & SHA-256 verification.")
    parser.add_argument("--strict", action="store_true", help="Fail if any eval_summary.json or diagnostics.json is missing.")
    parser.add_argument("--ledger-path", default="artifacts/runs/cost_ledger.jsonl")
    parser.add_argument("--primary-selection", default="artifacts/runs/primary_selection.json")
    parser.add_argument("--out-dir", default="artifacts/runs/reports")
    parser.add_argument(
        "--exclude-exp-prefix",
        action="append",
        default=[],
        help="Exclude matching exp_id prefixes from result tables while preserving full cost ledger totals.",
    )
    args = parser.parse_args()
    if not args.run_dirs and not args.eval_manifest:
        raise ContractError("export_tables.py requires --run-dirs and/or --eval-manifest.")

    out_dir = assert_safe_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_summary_bundle(
        run_dirs=args.run_dirs,
        ledger_path=args.ledger_path,
        primary_selection_path=args.primary_selection,
        exclude_exp_prefixes=args.exclude_exp_prefix,
        eval_manifest_path=args.eval_manifest,
        strict=args.strict,
    )
    md = render_markdown_tables(bundle)
    (out_dir / "summary_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "summary_tables.md").write_text(md, encoding="utf-8")
    print(f"Exported tables to {out_dir / 'summary_tables.md'} and {out_dir / 'summary_bundle.json'}")


if __name__ == "__main__":
    main()
