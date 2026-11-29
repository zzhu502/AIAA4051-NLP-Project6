"""Unified contract-enforced scorer, transition accounting, cluster bootstrap, and trace tagger.

Implements v2.2 §3.1, §5.3, §5.4, and §7:
- Explicit `sample_id` alignment against frozen manifest (NEVER uses `zip()`).
  Missing IDs synthesize explicit `inference_error` rows (stay in denominator N, numerator 0).
  Duplicate or extra IDs immediately raise `ScoringError`.
- Route metrics: `success_rate`, `feasibility`, `optimality_all`, `optimality_success` (None on 0/0).
  Normal empty route on `start != goal` yields `feasible=True, success=False`; missing/error
  output yields `feasible=False, success=False` while remaining in denominator N.
- Verification metrics: exact p.14 binary Macro-F1 with `abstain` (parse_error & inference_error
  only add FN to their true class, never dropped), full 2x3 confusion matrix, Option B strict
  ST-CoT sensitivity Macro-F1, trace faithfulness, and subgroup breakdowns (no binary Macro-F1
  on single-class subsets).
- Controlled Repair (default N=70) & End-to-End (default N=60) scoring with reason, length-bin,
  `has_jump`, and S+ fallback subgroup reporting.
- K=1 -> K=2 transition accounting identity `delta_sr == (rescued - regressed) / N` with
  falsifiable zero-regression invariant for early-stopping `E`.
- Paired cluster bootstrap 95% CI grouped by full 64-hex `env_hash`.
- Deterministic 9-tag `case_traces` classifier and lexicographic top-k selector.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .edits import UNKNOWN_ACTION_TOKEN
from .errors import ContractError, ScoringError
from .executor import execute
from .hashing import derive_seed
from .parser import check_trace_exact_match, parse_cot_verdict, parse_verdict
from .synthetic import length_bin
from .types import (
    CONTRACT_VERSION,
    ExecutionResult,
    ParsedCotVerdict,
    ParsedVerdict,
    TaskView,
    VALID_REASONS,
)


def _safe_ratio(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def _align_predictions(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> Tuple[List[Tuple[Mapping[str, Any], Dict[str, Any]]], int]:
    """Align predictions strictly by `sample_id` against frozen manifest.

    Raises ScoringError on duplicate or unexpected `sample_id`.
    Synthesizes explicit `inference_error` rows for missing IDs so denominator stays N.
    """
    expected_ids = [rec["sample_id"] for rec in manifest_records]
    expected_set = set(expected_ids)
    if len(expected_set) != len(expected_ids):
        raise ScoringError("Manifest itself contains duplicate sample_id entries.")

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
    """Extract `(exec_result, action_len, is_inference_error)` from one route prediction.

    Distinguishes normal empty route (`final_actions=[]`, `status='ok'`) from missing/error
    output (`status='error'` or `final_actions is None`).
    """
    status = pred.get("status", "ok")
    if status != "ok":
        return None, None, True

    final_exec_raw = pred.get("final_execution")
    final_actions = pred.get("final_actions")

    if final_actions is None and final_exec_raw is None:
        return None, None, True

    if isinstance(final_exec_raw, ExecutionResult):
        act_len = (
            len(final_actions)
            if final_actions is not None
            else final_exec_raw.completed_steps
        )
        return final_exec_raw, act_len, False

    if isinstance(final_exec_raw, Mapping):
        exec_obj = ExecutionResult(
            valid=bool(final_exec_raw["valid"]),
            feasible=bool(final_exec_raw["feasible"]),
            step=final_exec_raw["step"],
            reason=final_exec_raw["reason"],
            completed_steps=int(final_exec_raw["completed_steps"]),
            last_safe_position=(
                int(final_exec_raw["last_safe_position"][0]),
                int(final_exec_raw["last_safe_position"][1]),
            ),
            failed_action=final_exec_raw["failed_action"],
            attempted_position=(
                None
                if final_exec_raw["attempted_position"] is None
                else (
                    int(final_exec_raw["attempted_position"][0]),
                    int(final_exec_raw["attempted_position"][1]),
                )
            ),
            trace=tuple((int(p[0]), int(p[1])) for p in final_exec_raw["trace"]),
        )
        act_len = (
            len(final_actions) if final_actions is not None else exec_obj.completed_steps
        )
        return exec_obj, act_len, False

    if final_actions is not None and task_lookup is not None and task_hash is not None:
        tv = task_lookup[task_hash]
        exec_obj = execute(tv, final_actions)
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
    """Score route outputs (generate, repair, or end-to-end) against frozen manifest."""
    if expected_denominator is not None and len(manifest_records) != expected_denominator:
        raise ScoringError(
            f"Panel {panel_name!r} expected denominator N={expected_denominator}, "
            f"got {len(manifest_records)}"
        )

    aligned, n_missing = _align_predictions(manifest_records, predictions)
    n_total = len(aligned)

    success_ids: List[str] = []
    feasible_ids: List[str] = []
    optimal_ids: List[str] = []
    inference_error_ids: List[str] = []
    all_ids: List[str] = []
    failure_reason_counts: Dict[str, int] = {r: 0 for r in VALID_REASONS}
    failure_reason_counts["inference_error"] = 0

    for rec, pred in aligned:
        sid = rec["sample_id"]
        all_ids.append(sid)
        tgt = targets_by_id[sid]
        shortest_len = int(tgt["shortest_length"])

        exec_obj, act_len, is_inf_err = _resolve_exec_from_pred(
            pred, task_lookup=task_lookup, task_hash=rec.get("task_hash")
        )
        if is_inf_err or exec_obj is None or act_len is None:
            inference_error_ids.append(sid)
            failure_reason_counts["inference_error"] += 1
            continue

        if exec_obj.feasible:
            feasible_ids.append(sid)
        if exec_obj.valid:
            success_ids.append(sid)
            if act_len == shortest_len:
                optimal_ids.append(sid)
        else:
            r = exec_obj.reason or "unknown"
            failure_reason_counts[r] = failure_reason_counts.get(r, 0) + 1

    n_success = len(success_ids)
    n_feasible = len(feasible_ids)
    n_optimal = len(optimal_ids)

    return {
        "scorer_version": f"p6-v{CONTRACT_VERSION}",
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
        "failure_reason_distribution": failure_reason_counts,
        "indices": {
            "denominator_ids": all_ids,
            "success_ids": success_ids,
            "feasible_ids": feasible_ids,
            "optimal_ids": optimal_ids,
            "inference_error_ids": inference_error_ids,
        },
    }


def _compute_binary_macro_f1(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
    *,
    allow_single_class: bool = False,
) -> Dict[str, Any]:
    """Exact p.14 binary Macro-F1 where `abstain` contributes ONLY FN to its true class."""
    if len(gold_labels) != len(pred_labels):
        raise ScoringError("gold_labels and pred_labels length mismatch.")

    confusion: Dict[str, Dict[str, int]] = {
        "valid": {"valid": 0, "invalid": 0, "abstain": 0},
        "invalid": {"valid": 0, "invalid": 0, "abstain": 0},
    }
    for g, p in zip(gold_labels, pred_labels):
        if g not in ("valid", "invalid"):
            raise ScoringError(f"Invalid gold class: {g!r}")
        if p not in ("valid", "invalid", "abstain"):
            raise ScoringError(f"Invalid pred class: {p!r}")
        confusion[g][p] += 1

    n_gold_valid = sum(confusion["valid"].values())
    n_gold_invalid = sum(confusion["invalid"].values())

    if not allow_single_class and (n_gold_valid == 0 or n_gold_invalid == 0):
        raise ScoringError(
            f"Main verification set must contain both valid and invalid labels "
            f"(got valid={n_gold_valid}, invalid={n_gold_invalid})."
        )

    per_class: Dict[str, Dict[str, Any]] = {}
    for cls in ("valid", "invalid"):
        other = "invalid" if cls == "valid" else "valid"
        tp = confusion[cls][cls]
        fp = confusion[other][cls]
        fn = confusion[cls][other] + confusion[cls]["abstain"]
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "f1": f1}

    macro_f1: Optional[float]
    if allow_single_class and (n_gold_valid == 0 or n_gold_invalid == 0):
        macro_f1 = None
    else:
        macro_f1 = (per_class["valid"]["f1"] + per_class["invalid"]["f1"]) / 2.0

    return {
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_2x3": confusion,
        "n_gold_valid": n_gold_valid,
        "n_gold_invalid": n_gold_invalid,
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
    pred_labels_opt_a: List[str] = []
    pred_labels_opt_b: List[str] = []

    n_parse_error = 0
    n_inference_error = 0
    n_gold_invalid = 0
    correct_step = 0
    correct_reason = 0
    correct_joint = 0

    # ST-CoT diagnostics
    n_cot_total = 0
    n_trace_parse_ok = 0
    n_trace_exact_match = 0
    n_trace_consistent = 0
    n_s_plus_invalid_pred = 0
    n_s_plus_usable_coord = 0

    for rec, pred in aligned:
        sid = rec["sample_id"]
        tgt = targets_by_id[sid]
        gold_exec_dict = tgt["gold_execution"]
        gold_valid = bool(gold_exec_dict["valid"])
        gold_step = gold_exec_dict["step"]
        gold_reason = gold_exec_dict["reason"]
        gold_cls = "valid" if gold_valid else "invalid"
        gold_labels.append(gold_cls)
        if not gold_valid:
            n_gold_invalid += 1

        status = pred.get("status", "ok")
        raw_text = pred.get("raw_text")
        if status != "ok" or raw_text is None:
            n_inference_error += 1
            pred_labels_opt_a.append("abstain")
            pred_labels_opt_b.append("abstain")
            if cot_style is not None:
                n_cot_total += 1
            continue

        cand_actions = rec.get("candidate_actions")
        cand_len = len(cand_actions) if cand_actions is not None else int(pred.get("candidate_length", 0))

        if cot_style is not None:
            n_cot_total += 1
            public_start = None
            if task_lookup is not None and rec.get("task_hash") in task_lookup:
                public_start = task_lookup[rec["task_hash"]].start
            parsed_cot = parse_cot_verdict(
                raw_text,
                cand_len,
                style=cot_style,
                public_start=public_start,
                candidate_actions=cand_actions,
            )
            if parsed_cot.trace.trace_parse_ok:
                n_trace_parse_ok += 1
            if parsed_cot.trace_verdict_consistent:
                n_trace_consistent += 1

            gold_exec_obj = ExecutionResult(
                valid=gold_valid,
                feasible=bool(gold_exec_dict["feasible"]),
                step=gold_step,
                reason=gold_reason,
                completed_steps=int(gold_exec_dict["completed_steps"]),
                last_safe_position=(
                    int(gold_exec_dict["last_safe_position"][0]),
                    int(gold_exec_dict["last_safe_position"][1]),
                ),
                failed_action=gold_exec_dict["failed_action"],
                attempted_position=(
                    None
                    if gold_exec_dict["attempted_position"] is None
                    else (
                        int(gold_exec_dict["attempted_position"][0]),
                        int(gold_exec_dict["attempted_position"][1]),
                    )
                ),
                trace=tuple((int(p[0]), int(p[1])) for p in gold_exec_dict["trace"]),
            )
            if check_trace_exact_match(parsed_cot, gold_exec_obj):
                n_trace_exact_match += 1

            if not parsed_cot.parse_ok:
                n_parse_error += 1
                pred_labels_opt_a.append("abstain")
                pred_labels_opt_b.append("abstain")
                continue

            pred_cls = "valid" if parsed_cot.valid else "invalid"
            pred_labels_opt_a.append(pred_cls)
            pred_labels_opt_b.append(pred_cls if parsed_cot.strict_parse_ok else "abstain")

            if parsed_cot.valid is False:
                n_s_plus_invalid_pred += 1
                if parsed_cot.trace_verdict_consistent:
                    n_s_plus_usable_coord += 1

            if not gold_valid and parsed_cot.valid is False:
                step_ok = parsed_cot.step == gold_step
                reason_ok = parsed_cot.reason == gold_reason
                if step_ok:
                    correct_step += 1
                if reason_ok:
                    correct_reason += 1
                if step_ok and reason_ok:
                    correct_joint += 1
        else:
            parsed = parse_verdict(raw_text, cand_len)
            if not parsed.parse_ok:
                n_parse_error += 1
                pred_labels_opt_a.append("abstain")
                pred_labels_opt_b.append("abstain")
                continue

            pred_cls = "valid" if parsed.valid else "invalid"
            pred_labels_opt_a.append(pred_cls)
            pred_labels_opt_b.append(pred_cls)

            if not gold_valid and parsed.valid is False:
                step_ok = parsed.step == gold_step
                reason_ok = parsed.reason == gold_reason
                if step_ok:
                    correct_step += 1
                if reason_ok:
                    correct_reason += 1
                if step_ok and reason_ok:
                    correct_joint += 1

    n_total = len(aligned)
    f1_a = _compute_binary_macro_f1(
        gold_labels, pred_labels_opt_a, allow_single_class=allow_single_class
    )

    out: Dict[str, Any] = {
        "n_total": n_total,
        "n_gold_valid": f1_a["n_gold_valid"],
        "n_gold_invalid": n_gold_invalid,
        "macro_f1": f1_a["macro_f1"],
        "per_class": f1_a["per_class"],
        "confusion_2x3": f1_a["confusion_2x3"],
        "localization_accuracy": _safe_ratio(correct_step, n_gold_invalid),
        "reason_accuracy": _safe_ratio(correct_reason, n_gold_invalid),
        "joint_accuracy": _safe_ratio(correct_joint, n_gold_invalid),
        "n_correct_step": correct_step,
        "n_correct_reason": correct_reason,
        "n_correct_joint": correct_joint,
        "n_parse_error": n_parse_error,
        "n_inference_error": n_inference_error,
        "parse_error_rate": _safe_ratio(n_parse_error, n_total),
        "inference_error_rate": _safe_ratio(n_inference_error, n_total),
    }

    if allow_single_class and f1_a["n_gold_valid"] == 0 and n_gold_invalid > 0:
        out["invalid_detection_rate"] = _safe_ratio(
            f1_a["confusion_2x3"]["invalid"]["invalid"], n_gold_invalid
        )
        out["false_accept_rate"] = _safe_ratio(
            f1_a["confusion_2x3"]["invalid"]["valid"], n_gold_invalid
        )

    if cot_style is not None:
        f1_b = _compute_binary_macro_f1(
            gold_labels, pred_labels_opt_b, allow_single_class=allow_single_class
        )
        out["stcot_diagnostics"] = {
            "style": cot_style,
            "strict_cot_macro_f1": f1_b["macro_f1"],
            "strict_cot_confusion_2x3": f1_b["confusion_2x3"],
            "trace_parse_ok_rate": _safe_ratio(n_trace_parse_ok, n_cot_total),
            "trace_exact_match_rate": _safe_ratio(n_trace_exact_match, n_cot_total),
            "trace_verdict_consistent_rate": _safe_ratio(n_trace_consistent, n_cot_total),
            "s_plus_usable_coord_rate": _safe_ratio(
                n_s_plus_usable_coord, n_s_plus_invalid_pred
            ),
            "n_s_plus_invalid_pred": n_s_plus_invalid_pred,
            "n_s_plus_usable_coord": n_s_plus_usable_coord,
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
    """Score verification predictions with exact p.14 abstain Macro-F1 and stratified breakdowns."""
    if expected_denominator is not None and len(manifest_records) != expected_denominator:
        raise ScoringError(
            f"Verify panel expected N={expected_denominator}, got {len(manifest_records)}"
        )

    aligned, n_missing = _align_predictions(manifest_records, predictions)
    overall = _score_verification_core(
        aligned,
        targets_by_id,
        allow_single_class=allow_single_class,
        cot_style=cot_style,
        task_lookup=task_lookup,
    )

    # Group by gold reason (4 invalid groups; never report binary Macro-F1 on single-class subsets)
    by_reason: Dict[str, Any] = {}
    for reason in VALID_REASONS:
        sub = [
            pair
            for pair in aligned
            if targets_by_id[pair[0]["sample_id"]]["gold_execution"]["reason"] == reason
        ]
        if sub:
            by_reason[reason] = _score_verification_core(
                sub,
                targets_by_id,
                allow_single_class=True,
                cot_style=cot_style,
                task_lookup=task_lookup,
            )

    # Group by length bin and contains-jump (v2.2 §5.4 OOD disclosure)
    by_bin: Dict[str, Any] = {}
    for b in ("3-4", "5-6", "7+"):
        sub = [
            pair
            for pair in aligned
            if targets_by_id[pair[0]["sample_id"]]["shortest_length"] >= 3
            and length_bin(int(targets_by_id[pair[0]["sample_id"]]["shortest_length"])) == b
        ]
        if sub:
            by_bin[b] = _score_verification_core(
                sub,
                targets_by_id,
                allow_single_class=True,
                cot_style=cot_style,
                task_lookup=task_lookup,
            )

    by_has_jump: Dict[str, Any] = {}
    for flag, key in ((True, "has_jump"), (False, "no_jump")):
        sub = [
            pair
            for pair in aligned
            if (UNKNOWN_ACTION_TOKEN in (pair[0].get("candidate_actions") or ())) is flag
        ]
        if sub:
            by_has_jump[key] = _score_verification_core(
                sub,
                targets_by_id,
                allow_single_class=True,
                cot_style=cot_style,
                task_lookup=task_lookup,
            )

    overall["scorer_version"] = f"p6-v{CONTRACT_VERSION}"
    overall["n_missing"] = n_missing
    overall["by_gold_reason"] = by_reason
    overall["by_length_bin"] = by_bin
    overall["by_has_jump"] = by_has_jump
    return overall


def score_controlled_repair(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    task_lookup: Optional[Mapping[str, TaskView]] = None,
    expected_denominator: Optional[int] = 70,
) -> Dict[str, Any]:
    """Score controlled repair panel (all manifest candidates must be originally invalid)."""
    for rec in manifest_records:
        sid = rec["sample_id"]
        if targets_by_id[sid]["gold_execution"]["valid"]:
            raise ScoringError(
                f"Controlled repair manifest must contain only invalid candidates; {sid} is valid."
            )

    overall = score_routes(
        manifest_records,
        predictions,
        targets_by_id,
        task_lookup=task_lookup,
        panel_name="controlled_repair",
        expected_denominator=expected_denominator,
    )
    overall["repair_success_rate"] = overall["success_rate"]

    aligned, _ = _align_predictions(manifest_records, predictions)

    # Subgroup by original candidate first-error reason
    by_reason: Dict[str, Any] = {}
    for reason in VALID_REASONS:
        sub_m = [
            rec
            for rec, _ in aligned
            if targets_by_id[rec["sample_id"]]["gold_execution"]["reason"] == reason
        ]
        sub_p = [
            pred
            for rec, pred in aligned
            if targets_by_id[rec["sample_id"]]["gold_execution"]["reason"] == reason
            and pred.get("error_code") != "missing_prediction"
        ]
        if sub_m:
            by_reason[reason] = score_routes(
                sub_m,
                sub_p,
                targets_by_id,
                task_lookup=task_lookup,
                panel_name=f"controlled_repair:{reason}",
                expected_denominator=None,
            )

    # Subgroup by base length bin and has_jump
    by_bin: Dict[str, Any] = {}
    for b in ("3-4", "5-6", "7+"):
        sub_m = [
            rec
            for rec, _ in aligned
            if targets_by_id[rec["sample_id"]]["shortest_length"] >= 3
            and length_bin(int(targets_by_id[rec["sample_id"]]["shortest_length"])) == b
        ]
        sub_p = [
            pred
            for rec, pred in aligned
            if targets_by_id[rec["sample_id"]]["shortest_length"] >= 3
            and length_bin(int(targets_by_id[rec["sample_id"]]["shortest_length"])) == b
            and pred.get("error_code") != "missing_prediction"
        ]
        if sub_m:
            by_bin[b] = score_routes(
                sub_m, sub_p, targets_by_id, task_lookup=task_lookup, panel_name=f"controlled_repair:bin_{b}"
            )

    by_has_jump: Dict[str, Any] = {}
    for flag, key in ((True, "has_jump"), (False, "no_jump")):
        sub_m = [
            rec
            for rec, _ in aligned
            if (UNKNOWN_ACTION_TOKEN in (rec.get("candidate_actions") or ())) is flag
        ]
        sub_p = [
            pred
            for rec, pred in aligned
            if (UNKNOWN_ACTION_TOKEN in (rec.get("candidate_actions") or ())) is flag
            and pred.get("error_code") != "missing_prediction"
        ]
        if sub_m:
            by_has_jump[key] = score_routes(
                sub_m, sub_p, targets_by_id, task_lookup=task_lookup, panel_name=f"controlled_repair:{key}"
            )

    # S+ coordinate fallback subgroup diagnostics (advisor ruling §5.2)
    fallback_m = [rec for rec, pred in aligned if pred.get("coords_fallback") is True]
    fallback_p = [
        pred
        for _, pred in aligned
        if pred.get("coords_fallback") is True and pred.get("error_code") != "missing_prediction"
    ]
    overall["s_plus_fallback_count"] = len(fallback_m)
    overall["s_plus_fallback_rate"] = _safe_ratio(len(fallback_m), overall["n_total"])
    overall["s_plus_fallback_repair_sr"] = (
        score_routes(fallback_m, fallback_p, targets_by_id, task_lookup=task_lookup)["success_rate"]
        if fallback_m
        else None
    )

    overall["by_gold_reason"] = by_reason
    overall["by_length_bin"] = by_bin
    overall["by_has_jump"] = by_has_jump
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
    """Score End-to-End Generate-Verify-Repair pipeline on frozen generate manifest (default N=60)."""
    overall = score_routes(
        manifest_records,
        predictions,
        targets_by_id,
        task_lookup=task_lookup,
        panel_name="end_to_end",
        expected_denominator=expected_denominator,
    )
    overall["end_to_end_success"] = overall["success_rate"]

    if initial_executions_by_id is not None:
        aligned, _ = _align_predictions(manifest_records, predictions)
        groups: Dict[str, List[Tuple[Mapping[str, Any], Dict[str, Any]]]] = {
            "initial_valid": [],
            "initial_unresolved": [],
            **{r: [] for r in VALID_REASONS},
        }
        init_invalid_total = 0
        init_invalid_recovered = 0
        init_valid_total = 0
        init_valid_regressed = 0

        success_set = set(overall["indices"]["success_ids"])
        for rec, pred in aligned:
            sid = rec["sample_id"]
            init_exec = initial_executions_by_id.get(sid)
            if init_exec is None:
                groups["initial_unresolved"].append((rec, pred))
            elif init_exec.get("valid"):
                groups["initial_valid"].append((rec, pred))
                init_valid_total += 1
                if sid not in success_set:
                    init_valid_regressed += 1
            else:
                r = str(init_exec.get("reason", "unknown"))
                groups.setdefault(r, []).append((rec, pred))
                init_invalid_total += 1
                if sid in success_set:
                    init_invalid_recovered += 1

        by_initial_group: Dict[str, Any] = {}
        for gname, pairs in groups.items():
            if not pairs:
                continue
            sub_m = [r for r, _ in pairs]
            sub_p = [p for _, p in pairs if p.get("error_code") != "missing_prediction"]
            by_initial_group[gname] = score_routes(
                sub_m, sub_p, targets_by_id, task_lookup=task_lookup, panel_name=f"e2e:{gname}"
            )

        overall["by_initial_outcome"] = by_initial_group
        overall["auxiliary"] = {
            "n_init_invalid": init_invalid_total,
            "n_init_invalid_recovered": init_invalid_recovered,
            "recovery_rate_given_init_invalid": _safe_ratio(
                init_invalid_recovered, init_invalid_total
            ),
            "n_init_valid": init_valid_total,
            "n_init_valid_regressed": init_valid_regressed,
            "regression_rate_given_init_valid": _safe_ratio(
                init_valid_regressed, init_valid_total
            ),
        }

    return overall


def compute_k1_to_k2_transitions(
    round1_valid_by_id: Mapping[str, bool],
    round2_valid_by_id: Mapping[str, bool],
    *,
    condition: str,
    enforce_e_zero_regression: bool = True,
) -> Dict[str, Any]:
    """Verify exact K=1 -> K=2 transition accounting identity and E zero-regression invariant.

    Accounting identity:
        SR(K=2) - SR(K=1) == (N_rescued - N_regressed) / N

    Falsifiable Poster Theory invariant:
        For executor-guided repair (`E` / `E+`) with early stop on valid Round-1 outputs,
        `N_regressed` MUST be identically 0. Any non-zero regression triggers ContractError.
    """
    keys1 = set(round1_valid_by_id.keys())
    keys2 = set(round2_valid_by_id.keys())
    if keys1 != keys2:
        raise ScoringError("Round-1 and Round-2 sample_id sets must be identical.")
    n = len(keys1)
    if n == 0:
        raise ScoringError("Empty sample set for K=1 -> K=2 transition accounting.")

    rescued_ids: List[str] = []
    regressed_ids: List[str] = []
    stayed_valid_ids: List[str] = []
    stayed_invalid_ids: List[str] = []

    for sid in sorted(keys1):
        v1 = bool(round1_valid_by_id[sid])
        v2 = bool(round2_valid_by_id[sid])
        if not v1 and v2:
            rescued_ids.append(sid)
        elif v1 and not v2:
            regressed_ids.append(sid)
        elif v1 and v2:
            stayed_valid_ids.append(sid)
        else:
            stayed_invalid_ids.append(sid)

    sr1 = (len(stayed_valid_ids) + len(regressed_ids)) / n
    sr2 = (len(stayed_valid_ids) + len(rescued_ids)) / n
    delta_sr = sr2 - sr1
    identity_rhs = (len(rescued_ids) - len(regressed_ids)) / n
    if not math.isclose(delta_sr, identity_rhs, abs_tol=1e-12):
        raise ContractError(
            f"Transition accounting identity broken: {delta_sr} != {identity_rhs}"
        )

    is_executor_cond = condition.upper() == "E" or condition.upper().startswith("E+") or condition.upper().startswith("E_")
    if enforce_e_zero_regression and is_executor_cond and len(regressed_ids) > 0:
        raise ContractError(
            f"Falsifiable invariant violated: early-stopping condition {condition!r} "
            f"regressed {len(regressed_ids)} valid Round-1 routes ({regressed_ids[:5]})."
        )

    return {
        "condition": condition,
        "n_total": n,
        "sr_k1": sr1,
        "sr_k2": sr2,
        "delta_sr": delta_sr,
        "n_rescued": len(rescued_ids),
        "n_regressed": len(regressed_ids),
        "n_stayed_valid": len(stayed_valid_ids),
        "n_stayed_invalid": len(stayed_invalid_ids),
        "rescued_ids": rescued_ids,
        "regressed_ids": regressed_ids,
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
    """Compute deterministic paired cluster bootstrap CI for `mean(A) - mean(B)` grouped by `env_hash`."""
    ids = sorted(scores_a_by_id.keys())
    if set(ids) != set(scores_b_by_id.keys()):
        raise ScoringError("Paired bootstrap requires identical sample_id sets for A and B.")
    if not ids:
        raise ScoringError("Cannot bootstrap empty sample set.")

    clusters: Dict[str, List[Tuple[float, float]]] = {}
    for sid in ids:
        if sid not in env_hash_by_id:
            raise ScoringError(f"Missing env_hash for sample_id {sid!r}")
        eh = env_hash_by_id[sid]
        clusters.setdefault(eh, []).append((float(scores_a_by_id[sid]), float(scores_b_by_id[sid])))

    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)
    cluster_sums = [
        (sum(a for a, _ in clusters[eh]), sum(b for _, b in clusters[eh]), len(clusters[eh]))
        for eh in cluster_keys
    ]

    total_n = len(ids)
    point_diff = (
        sum(scores_a_by_id[sid] for sid in ids) - sum(scores_b_by_id[sid] for sid in ids)
    ) / total_n

    rng = random.Random(derive_seed(base_seed, "paired_cluster_bootstrap", f"{n_clusters}:{total_n}"))
    diffs: List[float] = []
    for _ in range(n_resamples):
        sum_a = 0.0
        sum_b = 0.0
        cnt = 0
        for _c in range(n_clusters):
            sa, sb, k = cluster_sums[rng.randrange(n_clusters)]
            sum_a += sa
            sum_b += sb
            cnt += k
        diffs.append((sum_a - sum_b) / cnt)

    diffs.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))

    return {
        "point_diff": point_diff,
        "ci_low": diffs[lo_idx],
        "ci_high": diffs[hi_idx],
        "alpha": alpha,
        "n_resamples": n_resamples,
        "n_clusters": n_clusters,
        "n_samples": total_n,
    }


def tag_case_trace(
    *,
    input_exec: ExecutionResult,
    final_exec: Optional[ExecutionResult],
    shortest_length: int,
    verdict_parsed: Optional[ParsedVerdict | ParsedCotVerdict] = None,
    final_action_count: Optional[int] = None,
) -> List[str]:
    """Assign deterministic C1 diagnostic tags for `case_traces.jsonl` (multi-label)."""
    tags: List[str] = []

    if verdict_parsed is not None:
        if not verdict_parsed.parse_ok:
            tags.append("verdict_parse_error")
        else:
            if not input_exec.valid and verdict_parsed.valid is True:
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
                act_len = (
                    final_action_count
                    if final_action_count is not None
                    else final_exec.completed_steps
                )
                if act_len > shortest_length:
                    tags.append("repair_nonoptimal")
            else:
                if (
                    final_exec.reason != input_exec.reason
                    or final_exec.failed_action != input_exec.failed_action
                ):
                    tags.append("repair_new_error")
                if (
                    input_exec.step is not None
                    and final_exec.step is not None
                    and final_exec.step > input_exec.step
                ):
                    tags.append("repair_partial")

    return tags


def select_deterministic_case_examples(
    case_traces: Sequence[Mapping[str, Any]],
    *,
    k: int = 3,
) -> Dict[str, List[str]]:
    """Select first `k` sample_ids lexicographically per tag (C1 anti-cherry-picking rule)."""
    by_tag: Dict[str, List[str]] = {}
    for row in case_traces:
        sid = row["sample_id"]
        for tag in row.get("tags", ()):
            by_tag.setdefault(tag, []).append(sid)
    return {
        tag: sorted(set(ids))[:k] for tag, ids in sorted(by_tag.items())
    }
