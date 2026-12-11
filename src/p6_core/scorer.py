"""Contract-enforced scorer, RF-stratum breakdown, K1->K2 transition identity,
env_hash-clustered bootstrap (including Macro-F1), unrounded primary selection, and case tagger.

Zero third-party dependencies.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .data import length_bin
from .executor import (
    ContractError,
    ExecutionResult,
    ParsedCotVerdict,
    ParsedVerdict,
    SCHEMA_VERSION,
    ScoringError,
    TaskView,
    UNKNOWN_ACTION_TOKEN,
    VALID_REASONS,
    classify_rf_stratum,
    derive_seed,
    execute,
    manhattan_distance,
)
from .parser import check_trace_exact_match, parse_cot_verdict, parse_verdict


def _safe_ratio(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def _align_predictions(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> Tuple[List[Tuple[Mapping[str, Any], Dict[str, Any]]], int]:
    """Align predictions strictly by `sample_id` (NEVER zip). Missing stays in denominator N."""
    expected_ids = [rec["sample_id"] for rec in manifest_records]
    expected_set = set(expected_ids)
    if len(expected_set) != len(expected_ids):
        raise ScoringError("Manifest contains duplicate sample_id entries.")

    pred_by_id: Dict[str, Dict[str, Any]] = {}
    for pred in predictions:
        sid = pred.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ScoringError(f"Prediction missing valid string sample_id: {pred!r}")
        if sid in pred_by_id:
            raise ScoringError(f"Duplicate sample_id in predictions: {sid!r}")
        if sid not in expected_set:
            raise ScoringError(f"Unexpected extra sample_id not in manifest: {sid!r}")
        pred_by_id[sid] = dict(pred)

    aligned: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = []
    n_missing = 0
    for rec in manifest_records:
        sid = rec["sample_id"]
        if sid not in pred_by_id:
            n_missing += 1
            aligned.append(
                (
                    rec,
                    {
                        "sample_id": sid,
                        "status": "error",
                        "error_code": "missing_prediction",
                        "raw_text": None,
                        "final_actions": None,
                        "final_execution": None,
                    },
                )
            )
        else:
            aligned.append((rec, pred_by_id[sid]))
    return aligned, n_missing


def _resolve_exec_from_pred(
    pred: Mapping[str, Any],
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    task_hash: Optional[str] = None,
) -> Tuple[Optional[ExecutionResult], Optional[int], bool]:
    if pred.get("status", "ok") != "ok":
        return None, None, True
    final_exec_raw = pred.get("final_execution")
    final_actions = pred.get("final_actions")
    if final_actions is None and final_exec_raw is None:
        return None, None, True
    if isinstance(final_exec_raw, ExecutionResult):
        act_len = len(final_actions) if final_actions is not None else final_exec_raw.completed_steps
        return final_exec_raw, act_len, False
    if isinstance(final_exec_raw, Mapping):
        exec_obj = ExecutionResult.from_dict(final_exec_raw)
        act_len = len(final_actions) if final_actions is not None else exec_obj.completed_steps
        return exec_obj, act_len, False
    if final_actions is not None and task_lookup is not None and task_hash is not None:
        exec_obj = execute(task_lookup[task_hash], final_actions)
        return exec_obj, len(final_actions), False
    return None, None, True


def score_routes(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    panel_name: str = "generate",
    expected_denominator: Optional[int] = None,
) -> Dict[str, Any]:
    """Score route outputs with RF geometry stratification and `goal_not_reached` distance stats."""
    if expected_denominator is not None and len(manifest_records) != expected_denominator:
        raise ScoringError(f"Panel {panel_name!r} expected N={expected_denominator}, got {len(manifest_records)}")

    aligned, n_missing = _align_predictions(manifest_records, predictions)
    n_total = len(aligned)
    success_ids: List[str] = []
    feasible_ids: List[str] = []
    optimal_ids: List[str] = []
    inference_error_ids: List[str] = []
    all_ids: List[str] = []
    failure_reasons: Dict[str, int] = {r: 0 for r in VALID_REASONS}
    failure_reasons["inference_error"] = 0
    gnr_dist_hist: Dict[str, int] = {}
    rf_strata: Dict[str, Dict[str, int]] = {
        "rf_valid": {"n_total": 0, "n_success": 0, "n_feasible": 0},
        "rf_fail_reorder": {"n_total": 0, "n_success": 0, "n_feasible": 0},
        "rf_fail_detour": {"n_total": 0, "n_success": 0, "n_feasible": 0},
    }

    for rec, pred in aligned:
        sid = rec["sample_id"]
        all_ids.append(sid)
        tgt = targets_by_id[sid]
        shortest_len = int(tgt["shortest_length"])

        stratum: Optional[str] = None
        tv: Optional[TaskView] = None
        if task_lookup is not None and rec.get("task_hash") in task_lookup:
            tv = task_lookup[rec["task_hash"]]
            stratum = classify_rf_stratum(tv, shortest_len)
            rf_strata[stratum]["n_total"] += 1

        exec_obj, act_len, is_inf_err = _resolve_exec_from_pred(
            pred, task_lookup=task_lookup, task_hash=rec.get("task_hash")
        )
        if is_inf_err or exec_obj is None or act_len is None:
            inference_error_ids.append(sid)
            failure_reasons["inference_error"] += 1
            continue

        if exec_obj.feasible:
            feasible_ids.append(sid)
            if stratum is not None:
                rf_strata[stratum]["n_feasible"] += 1
        if exec_obj.valid:
            success_ids.append(sid)
            if stratum is not None:
                rf_strata[stratum]["n_success"] += 1
            if act_len == shortest_len:
                optimal_ids.append(sid)
        else:
            r = exec_obj.reason or "unknown"
            failure_reasons[r] = failure_reasons.get(r, 0) + 1
            if r == "goal_not_reached" and tv is not None:
                d = str(manhattan_distance(exec_obj.last_safe_position, tv.goal))
                gnr_dist_hist[d] = gnr_dist_hist.get(d, 0) + 1

    n_success, n_feasible, n_optimal = len(success_ids), len(feasible_ids), len(optimal_ids)
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "panel": panel_name,
        "n_total": n_total,
        "n_missing": n_missing,
        "n_inference_error": len(inference_error_ids),
        "n_success": n_success,
        "n_feasible": n_feasible,
        "n_optimal": n_optimal,
        "success_rate": _safe_ratio(n_success, n_total),
        "feasibility": _safe_ratio(n_feasible, n_total),
        "optimality_all": _safe_ratio(n_optimal, n_total),
        "optimality_success": _safe_ratio(n_optimal, n_success),
        "failure_reason_distribution": failure_reasons,
        "goal_not_reached_dist_to_goal": dict(sorted(gnr_dist_hist.items(), key=lambda kv: int(kv[0]))),
        "indices": {
            "denominator_ids": all_ids,
            "success_ids": success_ids,
            "feasible_ids": feasible_ids,
            "optimal_ids": optimal_ids,
            "inference_error_ids": inference_error_ids,
        },
    }
    if task_lookup is not None:
        by_rf: Dict[str, Any] = {}
        for k, v in rf_strata.items():
            by_rf[k] = {
                **v,
                "success_rate": _safe_ratio(v["n_success"], v["n_total"]),
                "feasibility": _safe_ratio(v["n_feasible"], v["n_total"]),
            }
        rf_fail_tot = rf_strata["rf_fail_reorder"]["n_total"] + rf_strata["rf_fail_detour"]["n_total"]
        rf_fail_succ = rf_strata["rf_fail_reorder"]["n_success"] + rf_strata["rf_fail_detour"]["n_success"]
        rf_fail_feas = rf_strata["rf_fail_reorder"]["n_feasible"] + rf_strata["rf_fail_detour"]["n_feasible"]
        by_rf["rf_fail_all"] = {
            "n_total": rf_fail_tot,
            "n_success": rf_fail_succ,
            "n_feasible": rf_fail_feas,
            "success_rate": _safe_ratio(rf_fail_succ, rf_fail_tot),
            "feasibility": _safe_ratio(rf_fail_feas, rf_fail_tot),
        }
        out["by_rf_stratum"] = by_rf
    return out


def compute_binary_macro_f1(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
    *,
    allow_single_class: bool = False,
) -> Dict[str, Any]:
    """Binary Macro-F1 where `abstain` adds FN only to its true class (never dropped)."""
    if len(gold_labels) != len(pred_labels):
        raise ScoringError("gold_labels and pred_labels length mismatch.")
    confusion: Dict[str, Dict[str, int]] = {
        "valid": {"valid": 0, "invalid": 0, "abstain": 0},
        "invalid": {"valid": 0, "invalid": 0, "abstain": 0},
    }
    for g, p in zip(gold_labels, pred_labels):
        if g not in ("valid", "invalid") or p not in ("valid", "invalid", "abstain"):
            raise ScoringError(f"Invalid label pair ({g!r}, {p!r})")
        confusion[g][p] += 1

    n_v = sum(confusion["valid"].values())
    n_inv = sum(confusion["invalid"].values())
    if not allow_single_class and (n_v == 0 or n_inv == 0):
        raise ScoringError(f"Main verification requires both classes (valid={n_v}, invalid={n_inv}).")

    per_class: Dict[str, Dict[str, Any]] = {}
    for cls in ("valid", "invalid"):
        other = "invalid" if cls == "valid" else "valid"
        tp = confusion[cls][cls]
        fp = confusion[other][cls]
        fn = confusion[cls][other] + confusion[cls]["abstain"]
        denom = 2 * tp + fp + fn
        per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "f1": (2 * tp / denom) if denom > 0 else 0.0}

    macro_f1 = None if (allow_single_class and (n_v == 0 or n_inv == 0)) else (per_class["valid"]["f1"] + per_class["invalid"]["f1"]) / 2.0
    return {
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_2x3": confusion,
        "n_gold_valid": n_v,
        "n_gold_invalid": n_inv,
    }


def _score_verification_core(
    aligned: Sequence[Tuple[Mapping[str, Any], Dict[str, Any]]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    allow_single_class: bool = False,
    cot_style: Optional[str] = None,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
) -> Dict[str, Any]:
    gold_labels: List[str] = []
    pred_a: List[str] = []  # Primary binary verdict Macro-F1 labels (uses parsed verdict directly)
    pred_b: List[str] = []  # Strict ST-CoT diagnostic labels (non-strict traces recorded as abstain)
    labels_by_id: Dict[str, Tuple[str, str]] = {}

    n_parse_error = n_inf_error = n_gold_inv = 0
    correct_step = correct_reason = correct_joint = 0
    n_cot_total = n_trace_ok = n_trace_exact = n_trace_cons = n_sp_inv = n_sp_usable = 0

    for rec, pred in aligned:
        sid = rec["sample_id"]
        gdict = targets_by_id[sid]["gold_execution"]
        g_valid = bool(gdict["valid"])
        g_step, g_reason = gdict["step"], gdict["reason"]
        g_cls = "valid" if g_valid else "invalid"
        gold_labels.append(g_cls)
        if not g_valid:
            n_gold_inv += 1

        raw_text = pred.get("raw_text")
        if pred.get("status", "ok") != "ok" or raw_text is None:
            n_inf_error += 1
            pred_a.append("abstain")
            pred_b.append("abstain")
            labels_by_id[sid] = (g_cls, "abstain")
            if cot_style is not None:
                n_cot_total += 1
            continue

        cand_actions = rec.get("candidate_actions")
        cand_len = len(cand_actions) if cand_actions is not None else int(pred.get("candidate_length", 0))

        if cot_style is not None:
            n_cot_total += 1
            p_start = task_lookup[rec["task_hash"]].start if (task_lookup and rec.get("task_hash") in task_lookup) else None
            parsed_cot = parse_cot_verdict(
                raw_text, cand_len, style=cot_style, public_start=p_start, candidate_actions=cand_actions
            )
            if parsed_cot.trace.trace_parse_ok:
                n_trace_ok += 1
            if parsed_cot.trace_verdict_consistent:
                n_trace_cons += 1
            if check_trace_exact_match(parsed_cot, ExecutionResult.from_dict(gdict)):
                n_trace_exact += 1
            if not parsed_cot.parse_ok:
                n_parse_error += 1
                pred_a.append("abstain")
                pred_b.append("abstain")
                labels_by_id[sid] = (g_cls, "abstain")
                continue
            p_cls = "valid" if parsed_cot.valid else "invalid"
            pred_a.append(p_cls)
            pred_b.append(p_cls if parsed_cot.strict_parse_ok else "abstain")
            labels_by_id[sid] = (g_cls, p_cls)
            if parsed_cot.valid is False:
                n_sp_inv += 1
                if parsed_cot.trace_verdict_consistent:
                    n_sp_usable += 1
            if not g_valid and parsed_cot.valid is False:
                step_ok = parsed_cot.step == g_step
                reas_ok = parsed_cot.reason == g_reason
                correct_step += int(step_ok)
                correct_reason += int(reas_ok)
                correct_joint += int(step_ok and reas_ok)
        else:
            parsed = parse_verdict(raw_text, cand_len)
            if not parsed.parse_ok:
                n_parse_error += 1
                pred_a.append("abstain")
                pred_b.append("abstain")
                labels_by_id[sid] = (g_cls, "abstain")
                continue
            p_cls = "valid" if parsed.valid else "invalid"
            pred_a.append(p_cls)
            pred_b.append(p_cls)
            labels_by_id[sid] = (g_cls, p_cls)
            if not g_valid and parsed.valid is False:
                step_ok = parsed.step == g_step
                reas_ok = parsed.reason == g_reason
                correct_step += int(step_ok)
                correct_reason += int(reas_ok)
                correct_joint += int(step_ok and reas_ok)

    n_total = len(aligned)
    f1_a = compute_binary_macro_f1(gold_labels, pred_a, allow_single_class=allow_single_class)
    out: Dict[str, Any] = {
        "n_total": n_total,
        "n_gold_valid": f1_a["n_gold_valid"],
        "n_gold_invalid": n_gold_inv,
        "macro_f1": f1_a["macro_f1"],
        "per_class": f1_a["per_class"],
        "confusion_2x3": f1_a["confusion_2x3"],
        "localization_accuracy": _safe_ratio(correct_step, n_gold_inv),
        "reason_accuracy": _safe_ratio(correct_reason, n_gold_inv),
        "joint_accuracy": _safe_ratio(correct_joint, n_gold_inv),
        "n_correct_step": correct_step,
        "n_correct_reason": correct_reason,
        "n_correct_joint": correct_joint,
        "n_parse_error": n_parse_error,
        "n_inference_error": n_inf_error,
        "parse_error_rate": _safe_ratio(n_parse_error, n_total),
        "inference_error_rate": _safe_ratio(n_inf_error, n_total),
        "labels_by_id": labels_by_id,
    }
    if allow_single_class and f1_a["n_gold_valid"] == 0 and n_gold_inv > 0:
        out["invalid_detection_rate"] = _safe_ratio(f1_a["confusion_2x3"]["invalid"]["invalid"], n_gold_inv)
        out["false_accept_rate"] = _safe_ratio(f1_a["confusion_2x3"]["invalid"]["valid"], n_gold_inv)
    if cot_style is not None:
        f1_b = compute_binary_macro_f1(gold_labels, pred_b, allow_single_class=allow_single_class)
        out["stcot_diagnostics"] = {
            "style": cot_style,
            "strict_cot_macro_f1": f1_b["macro_f1"],
            "strict_cot_confusion_2x3": f1_b["confusion_2x3"],
            "trace_parse_ok_rate": _safe_ratio(n_trace_ok, n_cot_total),
            "trace_exact_match_rate": _safe_ratio(n_trace_exact, n_cot_total),
            "trace_verdict_consistent_rate": _safe_ratio(n_trace_cons, n_cot_total),
            "s_plus_usable_coord_rate": _safe_ratio(n_sp_usable, n_sp_inv),
            "n_s_plus_invalid_pred": n_sp_inv,
            "n_s_plus_usable_coord": n_sp_usable,
        }
    return out


def score_verification(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    allow_single_class: bool = False,
    cot_style: Optional[str] = None,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    expected_denominator: Optional[int] = None,
) -> Dict[str, Any]:
    """Score verification outputs (Macro-F1, step/reason/joint localization, ST-CoT gates) and stratify by reason/length/jump."""
    if expected_denominator is not None and len(manifest_records) != expected_denominator:
        raise ScoringError(f"Verify expected N={expected_denominator}, got {len(manifest_records)}")
    aligned, n_missing = _align_predictions(manifest_records, predictions)
    overall = _score_verification_core(
        aligned, targets_by_id, allow_single_class=allow_single_class, cot_style=cot_style, task_lookup=task_lookup
    )
    by_reason: Dict[str, Any] = {}
    for reason in VALID_REASONS:
        sub = [p for p in aligned if targets_by_id[p[0]["sample_id"]]["gold_execution"]["reason"] == reason]
        if sub:
            res_sub = _score_verification_core(sub, targets_by_id, allow_single_class=True, cot_style=cot_style, task_lookup=task_lookup)
            res_sub.pop("labels_by_id", None)
            by_reason[reason] = res_sub
    by_bin: Dict[str, Any] = {}
    for b in ("3-4", "5-6", "7+"):
        sub = [p for p in aligned if length_bin(int(targets_by_id[p[0]["sample_id"]]["shortest_length"])) == b]
        if sub:
            res_sub = _score_verification_core(sub, targets_by_id, allow_single_class=True, cot_style=cot_style, task_lookup=task_lookup)
            res_sub.pop("labels_by_id", None)
            by_bin[b] = res_sub
    by_jump: Dict[str, Any] = {}
    for flag, key in ((True, "has_jump"), (False, "no_jump")):
        sub = [p for p in aligned if (UNKNOWN_ACTION_TOKEN in (p[0].get("candidate_actions") or ())) is flag]
        if sub:
            res_sub = _score_verification_core(sub, targets_by_id, allow_single_class=True, cot_style=cot_style, task_lookup=task_lookup)
            res_sub.pop("labels_by_id", None)
            by_jump[key] = res_sub

    overall["schema_version"] = SCHEMA_VERSION
    overall["n_missing"] = n_missing
    overall["by_gold_reason"] = by_reason
    overall["by_length_bin"] = by_bin
    overall["by_has_jump"] = by_jump
    return overall


def score_controlled_repair(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    expected_denominator: Optional[int] = 70,
) -> Dict[str, Any]:
    """Score controlled repair (`N=70` invalid candidates), disaggregating by gold failure reason, length bin, and S+ fallback."""
    for rec in manifest_records:
        sid = rec["sample_id"]
        if targets_by_id[sid]["gold_execution"]["valid"]:
            raise ScoringError(f"Controlled repair manifest must contain only invalid candidates; {sid} is valid.")

    overall = score_routes(
        manifest_records, predictions, targets_by_id,
        task_lookup=task_lookup, panel_name="controlled_repair", expected_denominator=expected_denominator,
    )
    overall["repair_success_rate"] = overall["success_rate"]
    aligned, _ = _align_predictions(manifest_records, predictions)

    by_reason: Dict[str, Any] = {}
    for reason in VALID_REASONS:
        sub_m = [r for r, _ in aligned if targets_by_id[r["sample_id"]]["gold_execution"]["reason"] == reason]
        sub_p = [
            p for r, p in aligned
            if targets_by_id[r["sample_id"]]["gold_execution"]["reason"] == reason
            and p.get("error_code") != "missing_prediction"
        ]
        if sub_m:
            by_reason[reason] = score_routes(sub_m, sub_p, targets_by_id, task_lookup=task_lookup, panel_name=f"ctrl:{reason}")

    by_bin: Dict[str, Any] = {}
    for b in ("3-4", "5-6", "7+"):
        sub_m = [r for r, _ in aligned if length_bin(int(targets_by_id[r["sample_id"]]["shortest_length"])) == b]
        sub_p = [
            p for r, p in aligned
            if length_bin(int(targets_by_id[r["sample_id"]]["shortest_length"])) == b
            and p.get("error_code") != "missing_prediction"
        ]
        if sub_m:
            by_bin[b] = score_routes(sub_m, sub_p, targets_by_id, task_lookup=task_lookup, panel_name=f"ctrl:bin_{b}")

    fb_m = [r for r, p in aligned if p.get("coords_fallback") is True]
    fb_p = [p for _, p in aligned if p.get("coords_fallback") is True and p.get("error_code") != "missing_prediction"]
    overall["s_plus_fallback_count"] = len(fb_m)
    overall["s_plus_fallback_rate"] = _safe_ratio(len(fb_m), overall["n_total"])
    overall["s_plus_fallback_repair_sr"] = (
        score_routes(fb_m, fb_p, targets_by_id, task_lookup=task_lookup)["success_rate"] if fb_m else None
    )
    overall["by_gold_reason"] = by_reason
    overall["by_length_bin"] = by_bin
    return overall


def score_end_to_end(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    initial_executions_by_id: Optional[Mapping[str, Optional[Mapping[str, Any]]]] = None,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    expected_denominator: Optional[int] = 60,
) -> Dict[str, Any]:
    """Score end-to-end GVR routes (`N=60`), plus auxiliary init-invalid recovery and init-valid regression rates."""
    overall = score_routes(
        manifest_records, predictions, targets_by_id,
        task_lookup=task_lookup, panel_name="end_to_end", expected_denominator=expected_denominator,
    )
    overall["end_to_end_success"] = overall["success_rate"]
    if initial_executions_by_id is not None:
        aligned, _ = _align_predictions(manifest_records, predictions)
        init_inv = init_inv_rec = init_val = init_val_reg = 0
        succ_set = set(overall["indices"]["success_ids"])
        for rec, _ in aligned:
            sid = rec["sample_id"]
            ie = initial_executions_by_id.get(sid)
            if ie is None:
                continue
            if ie.get("valid"):
                init_val += 1
                if sid not in succ_set:
                    init_val_reg += 1
            else:
                init_inv += 1
                if sid in succ_set:
                    init_inv_rec += 1
        overall["auxiliary"] = {
            "n_init_invalid": init_inv,
            "n_init_invalid_recovered": init_inv_rec,
            "recovery_rate_given_init_invalid": _safe_ratio(init_inv_rec, init_inv),
            "n_init_valid": init_val,
            "n_init_valid_regressed": init_val_reg,
            "regression_rate_given_init_valid": _safe_ratio(init_val_reg, init_val),
        }
    return overall


def compute_k1_to_k2_transitions(
    round1_valid_by_id: Mapping[str, bool],
    round2_valid_by_id: Mapping[str, bool],
    *,
    condition: str,
    enforce_e_zero_regression: bool = True,
) -> Dict[str, Any]:
    """Verify the `K=1 -> K=2` accounting identity (`delta_sr == (rescued - regressed) / N`) and enforce E-side zero regression."""
    keys1, keys2 = set(round1_valid_by_id.keys()), set(round2_valid_by_id.keys())
    if keys1 != keys2 or not keys1:
        raise ScoringError("Round-1 and Round-2 sample_id sets must be non-empty and identical.")
    n = len(keys1)
    rescued: List[str] = []
    regressed: List[str] = []
    stayed_valid: List[str] = []
    stayed_invalid: List[str] = []
    for sid in sorted(keys1):
        v1, v2 = bool(round1_valid_by_id[sid]), bool(round2_valid_by_id[sid])
        if not v1 and v2:
            rescued.append(sid)
        elif v1 and not v2:
            regressed.append(sid)
        elif v1 and v2:
            stayed_valid.append(sid)
        else:
            stayed_invalid.append(sid)

    sr1 = (len(stayed_valid) + len(regressed)) / n
    sr2 = (len(stayed_valid) + len(rescued)) / n
    delta_sr = sr2 - sr1
    if not math.isclose(delta_sr, (len(rescued) - len(regressed)) / n, abs_tol=1e-12):
        raise ContractError("Transition accounting identity broken.")
    is_e = condition.upper() == "E" or condition.upper().startswith(("E+", "E_"))
    if enforce_e_zero_regression and is_e and regressed:
        raise ContractError(f"Early-stopping {condition!r} regressed {len(regressed)} valid routes: {regressed[:5]}")

    return {
        "condition": condition,
        "n_total": n,
        "sr_k1": sr1,
        "sr_k2": sr2,
        "delta_sr": delta_sr,
        "n_rescued": len(rescued),
        "n_regressed": len(regressed),
        "n_stayed_valid": len(stayed_valid),
        "n_stayed_invalid": len(stayed_invalid),
        "rescued_ids": rescued,
        "regressed_ids": regressed,
    }


def paired_cluster_bootstrap_ci(
    scores_a_by_id: Mapping[str, float],
    scores_b_by_id: Mapping[str, float],
    env_hash_by_id: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    base_seed: int = 405106,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired cluster bootstrap CI for `mean(A) - mean(B)` grouped by 64-hex `env_hash`."""
    ids = sorted(scores_a_by_id.keys())
    if not ids or set(ids) != set(scores_b_by_id.keys()):
        raise ScoringError("Paired bootstrap requires non-empty identical sample_id sets.")
    clusters: Dict[str, List[Tuple[float, float]]] = {}
    for sid in ids:
        clusters.setdefault(env_hash_by_id[sid], []).append((float(scores_a_by_id[sid]), float(scores_b_by_id[sid])))
    ckeys = sorted(clusters.keys())
    n_c = len(ckeys)
    csums = [(sum(a for a, _ in clusters[eh]), sum(b for _, b in clusters[eh]), len(clusters[eh])) for eh in ckeys]
    total_n = len(ids)
    point_diff = (sum(scores_a_by_id[s] for s in ids) - sum(scores_b_by_id[s] for s in ids)) / total_n

    rng = random.Random(derive_seed(base_seed, "paired_cluster_bootstrap", f"{n_c}:{total_n}"))
    diffs: List[float] = []
    for _ in range(n_resamples):
        sa = sb = 0.0
        cnt = 0
        for _c in range(n_c):
            a_i, b_i, k = csums[rng.randrange(n_c)]
            sa += a_i
            sb += b_i
            cnt += k
        diffs.append((sa - sb) / cnt)
    diffs.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return {
        "point_diff": point_diff,
        "ci_low": diffs[lo_idx],
        "ci_high": diffs[hi_idx],
        "alpha": alpha,
        "n_resamples": n_resamples,
        "n_clusters": n_c,
        "n_samples": total_n,
    }


def paired_cluster_bootstrap_macro_f1_ci(
    labels_a_by_id: Mapping[str, Tuple[str, str]],
    labels_b_by_id: Mapping[str, Tuple[str, str]],
    env_hash_by_id: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    base_seed: int = 405106,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired cluster bootstrap CI recomputing binary Macro-F1 inside each `env_hash` resample."""
    ids = sorted(labels_a_by_id.keys())
    if not ids or set(ids) != set(labels_b_by_id.keys()):
        raise ScoringError("Paired Macro-F1 bootstrap requires identical non-empty sample_id sets.")
    gold_all = [labels_a_by_id[s][0] for s in ids]
    f1_a = compute_binary_macro_f1(gold_all, [labels_a_by_id[s][1] for s in ids], allow_single_class=True)["macro_f1"]
    f1_b = compute_binary_macro_f1(gold_all, [labels_b_by_id[s][1] for s in ids], allow_single_class=True)["macro_f1"]
    if f1_a is None or f1_b is None:
        raise ScoringError("Cannot compute paired Macro-F1 CI on single-class dataset.")
    point_diff = f1_a - f1_b

    clusters: Dict[str, List[Tuple[str, str, str]]] = {}
    for sid in ids:
        g, pa = labels_a_by_id[sid]
        g2, pb = labels_b_by_id[sid]
        if g != g2:
            raise ScoringError(f"Gold label mismatch for {sid}")
        clusters.setdefault(env_hash_by_id[sid], []).append((g, pa, pb))
    ckeys = sorted(clusters.keys())
    n_c = len(ckeys)
    c_items = [clusters[eh] for eh in ckeys]

    rng = random.Random(derive_seed(base_seed, "paired_cluster_bootstrap_f1", f"{n_c}:{len(ids)}"))
    diffs: List[float] = []
    for _ in range(n_resamples):
        g_r: List[str] = []
        pa_r: List[str] = []
        pb_r: List[str] = []
        for _c in range(n_c):
            for g, pa, pb in c_items[rng.randrange(n_c)]:
                g_r.append(g)
                pa_r.append(pa)
                pb_r.append(pb)
        fa = compute_binary_macro_f1(g_r, pa_r, allow_single_class=True)["macro_f1"]
        fb = compute_binary_macro_f1(g_r, pb_r, allow_single_class=True)["macro_f1"]
        if fa is not None and fb is not None:
            diffs.append(fa - fb)
    diffs.sort()
    m = len(diffs)
    lo_idx = max(0, min(m - 1, int(math.floor((alpha / 2.0) * m))))
    hi_idx = max(0, min(m - 1, int(math.ceil((1.0 - alpha / 2.0) * m)) - 1))
    return {
        "point_diff": point_diff,
        "ci_low": diffs[lo_idx],
        "ci_high": diffs[hi_idx],
        "alpha": alpha,
        "n_resamples": m,
        "n_clusters": n_c,
        "n_samples": len(ids),
    }


def select_primary_model(
    candidates: Sequence[Mapping[str, Any]],
    *,
    dataset_version: str,
    data_manifest_sha256: str,
    sealed_test_not_yet_loaded: bool = True,
) -> Dict[str, Any]:
    """Select exactly one primary model strictly on formal `dev` using UNROUNDED Score_dev.

    Formula: Score_dev = (Gen_SR + Verify_Macro_F1 + Ctrl_Repair_E_K1_SR) / 3.0.
    Tie-breaker (ONLY on exact unrounded ties): smallest n_params, then lexicographic model_key.
    """
    if not candidates:
        raise ContractError("select_primary_model requires at least one candidate.")
    scored: List[Dict[str, Any]] = []
    for c in candidates:
        gen_sr = float(c["gen_sr"])
        ver_f1 = float(c["verify_macro_f1"])
        rep_e = float(c["ctrl_repair_e_sr"])
        n_params = int(c["n_params"])
        raw_score = (gen_sr + ver_f1 + rep_e) / 3.0
        entry = dict(c)
        entry["gen_sr"] = gen_sr
        entry["verify_macro_f1"] = ver_f1
        entry["ctrl_repair_e_sr"] = rep_e
        entry["n_params"] = n_params
        entry["score_dev_raw"] = raw_score
        entry["score_dev_display"] = round(raw_score, 6)
        scored.append(entry)

    # Sort strictly on FULL precision unrounded float (never pre-round to 6 decimals!)
    ranked = sorted(
        scored,
        key=lambda x: (-x["score_dev_raw"], x["n_params"], str(x["model_key"])),
    )
    winner = ranked[0]
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "data_manifest_sha256": data_manifest_sha256,
        "selection_formula": "(Gen_SR + Verify_Macro_F1 + Ctrl_Repair_E_K1_SR) / 3.0 (unrounded)",
        "tie_breaker": "exact_unrounded_tie -> smallest_n_params -> lexicographic_model_key",
        "sealed_test_not_yet_loaded": bool(sealed_test_not_yet_loaded),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "primary_model_key": winner["model_key"],
        "primary_model_id": winner["model_id"],
        "primary_score_dev_raw": winner["score_dev_raw"],
        "primary_score_dev_display": winner["score_dev_display"],
        "ranked_candidates": ranked,
    }


def tag_case_trace(
    *,
    input_exec: ExecutionResult,
    final_exec: Optional[ExecutionResult],
    shortest_length: int,
    verdict_parsed: Optional[ParsedVerdict | ParsedCotVerdict] = None,
    final_action_count: Optional[int] = None,
) -> List[str]:
    """Attach canonical diagnostic tags (e.g., `false_accept`, `wrong_step`, `repair_regressed`) to one trace."""
    tags: List[str] = []
    if verdict_parsed is not None:
        if not verdict_parsed.parse_ok:
            tags.append("verdict_parse_error")
        elif not input_exec.valid and verdict_parsed.valid is True:
            tags.append("false_accept")
        elif input_exec.valid and verdict_parsed.valid is False:
            tags.append("false_reject")
        elif not input_exec.valid and verdict_parsed.valid is False:
            if verdict_parsed.step != input_exec.step:
                tags.append("wrong_step")
            if verdict_parsed.reason != input_exec.reason:
                tags.append("wrong_reason")
    if final_exec is not None:
        if input_exec.valid and not final_exec.valid:
            tags.append("repair_regressed")
        elif not input_exec.valid:
            if final_exec.valid:
                act_len = final_action_count if final_action_count is not None else final_exec.completed_steps
                if act_len > shortest_length:
                    tags.append("repair_nonoptimal")
            else:
                if final_exec.reason != input_exec.reason or final_exec.failed_action != input_exec.failed_action:
                    tags.append("repair_new_error")
                if input_exec.step is not None and final_exec.step is not None and final_exec.step > input_exec.step:
                    tags.append("repair_partial")
    return tags


def select_deterministic_case_examples(
    case_traces: Sequence[Mapping[str, Any]], *, k: int = 3
) -> Dict[str, List[str]]:
    """Deterministically select up to `k` lexicographically first `sample_id`s per diagnostic tag."""
    by_tag: Dict[str, List[str]] = {}
    for row in case_traces:
        sid = row["sample_id"]
        for tag in row.get("tags", ()):
            by_tag.setdefault(tag, []).append(sid)
    return {tag: sorted(set(ids))[:k] for tag, ids in sorted(by_tag.items())}
