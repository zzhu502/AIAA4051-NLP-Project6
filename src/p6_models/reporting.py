"""Pure-Python formal selection, statistical bootstrap, stratification, and report exporter (v2.2).

Zero third-party dependencies (stdlib + `p6_core` only).
Provides:
- `select_primary_baseline`: v2.2 §5.1 frozen dev selection (`Score_dev` + smallest-param tie-break).
- `compute_pareto_frontier`: identifies non-dominated models on `(quality, cost)` frontiers.
- `paired_cluster_bootstrap_macro_f1_ci`: env_hash-clustered paired bootstrap 95% CI for binary
  Macro-F1 with `abstain` (exact p.14 definition).
- `compute_verify_timing_breakdown`: Tier-1 #3 early/exact/late/false_accept/abstain stats on
  gold-invalid verification samples.
- `compute_s_plus_fallback_diagnostics`: standalone S+ online consistency fallback rate and
  subgroup repair SR (usable-coord vs fallback).
- `extract_round2_marginal_cost`: exact Round-2 (`:r2:`) marginal calls, tokens, and GPU seconds
  from a `CostLedger`.
- `extract_full_chain_case_studies`: deterministic lexicographic selection of >=2 sample_id-level
  end-to-end / controlled-repair traces joined with `perturbations.jsonl` edit logs.
- `render_summary_tables_md`: renders complete report/Poster-ready Markdown tables from a
  `summary_bundle.json` dictionary.
"""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from p6_core.errors import ContractError, ScoringError
from p6_core.hashing import derive_seed
from p6_core.ledger import CostLedger
from p6_core.parser import parse_cot_verdict, parse_verdict
from p6_core.scorer import _compute_binary_macro_f1, paired_cluster_bootstrap_ci
from p6_core.types import CONTRACT_VERSION, SCHEMA_VERSION, TaskView, VALID_REASONS


def _fmt_pct(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_f(val: Optional[float], decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_ci(ci: Optional[Mapping[str, Any]], as_pct: bool = True) -> str:
    if not ci:
        return "N/A"
    if as_pct:
        d = ci["point_diff"] * 100.0
        lo = ci["ci_low"] * 100.0
        hi = ci["ci_high"] * 100.0
        return f"{d:+.2f}pp [{lo:+.2f}, {hi:+.2f}]"
    return f"{ci['point_diff']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]"


def _fmt_ratio(num: int, den: int) -> str:
    if den == 0:
        return "0/0 (N/A)"
    return f"{num}/{den} ({100.0 * num / den:.1f}%)"


def select_primary_baseline(
    candidates: Sequence[Mapping[str, Any]],
    *,
    track: str,
    dataset_version: str,
    data_manifest_sha256: str,
    sealed_test_not_yet_loaded: bool = True,
) -> Dict[str, Any]:
    """Select exactly one primary model on `dev` per v2.2 §5.1.

    Score_dev = (Gen SR + Verify Macro-F1 + Controlled Repair(E, K=1) SR) / 3.
    Tie-breaker: smallest `n_params` (then lexicographic `model_key`).
    """
    if not candidates:
        raise ContractError("select_primary_baseline requires at least one candidate.")

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        gen_sr = float(c["gen_sr"])
        ver_f1 = float(c["verify_macro_f1"])
        rep_e = float(c["ctrl_repair_e_sr"])
        n_params = int(c["n_params"])
        score_dev = (gen_sr + ver_f1 + rep_e) / 3.0
        entry = dict(c)
        entry["gen_sr"] = gen_sr
        entry["verify_macro_f1"] = ver_f1
        entry["ctrl_repair_e_sr"] = rep_e
        entry["n_params"] = n_params
        entry["score_dev"] = round(score_dev, 6)
        scored.append(entry)

    # Sort descending by Score_dev (rounded to 1e-12 to respect exact floating ties),
    # ascending by n_params on ties, then model_key for complete determinism.
    ranked = sorted(
        scored,
        key=lambda x: (-round(x["score_dev"], 12), x["n_params"], str(x["model_key"])),
    )
    winner = ranked[0]

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "track": track,
        "dataset_version": dataset_version,
        "data_manifest_sha256": data_manifest_sha256,
        "selection_formula": "(Gen_SR + Verify_Macro_F1 + Ctrl_Repair_E_K1_SR) / 3",
        "tie_breaker": "smallest_n_params",
        "sealed_test_not_yet_loaded": bool(sealed_test_not_yet_loaded),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_key": winner["model_key"],
        "selected_model_id": winner["model_id"],
        "selected_n_params": winner["n_params"],
        "selected_score_dev": winner["score_dev"],
        "selected_dev_run_id": winner["dev_run_id"],
        "selected_checkpoint_hash": winner["checkpoint_hash"],
        "selected_config_hash": winner["config_hash"],
        "candidates": ranked,
    }


def compute_pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    quality_key: str,
    cost_key: str,
    id_key: str = "model_key",
) -> Dict[str, bool]:
    """Return `{id: is_pareto_non_dominated}` maximizing `quality_key` and minimizing `cost_key`."""
    flags: Dict[str, bool] = {}
    for i, r in enumerate(rows):
        q_i = float(r[quality_key])
        c_i = float(r[cost_key])
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            q_j = float(other[quality_key])
            c_j = float(other[cost_key])
            if q_j >= q_i - 1e-12 and c_j <= c_i + 1e-12 and (q_j > q_i + 1e-12 or c_j < c_i - 1e-12):
                dominated = True
                break
        flags[str(r[id_key])] = not dominated
    return flags


def _extract_verify_classes_by_id(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    cot_style: Optional[str],
    task_lookup: Optional[Mapping[str, TaskView]] = None,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, float]]:
    """Extract per-sample `(gold_cls, pred_cls, loc_correct_float)` aligned strictly by `sample_id`."""
    pred_by_id = {p["sample_id"]: p for p in predictions}
    gold_by_id: Dict[str, str] = {}
    pred_cls_by_id: Dict[str, str] = {}
    loc_ok_by_id: Dict[str, float] = {}

    for rec in manifest_records:
        sid = rec["sample_id"]
        gold_exec = targets_by_id[sid]["gold_execution"]
        gold_valid = bool(gold_exec["valid"])
        gold_by_id[sid] = "valid" if gold_valid else "invalid"

        pred = pred_by_id.get(sid)
        if pred is None or pred.get("status", "ok") != "ok" or pred.get("raw_text") is None:
            pred_cls_by_id[sid] = "abstain"
            if not gold_valid:
                loc_ok_by_id[sid] = 0.0
            continue

        cand = rec.get("candidate_actions") or []
        raw_text = pred["raw_text"]
        if cot_style is None:
            pv = parse_verdict(raw_text, len(cand))
        else:
            pub_start = (
                task_lookup[rec["task_hash"]].start
                if (task_lookup is not None and rec["task_hash"] in task_lookup)
                else None
            )
            pv = parse_cot_verdict(
                raw_text,
                len(cand),
                style=cot_style,
                public_start=pub_start,
                candidate_actions=cand,
            )
        if not pv.parse_ok:
            pred_cls_by_id[sid] = "abstain"
            if not gold_valid:
                loc_ok_by_id[sid] = 0.0
        else:
            pred_cls_by_id[sid] = "valid" if pv.valid else "invalid"
            if not gold_valid:
                loc_ok_by_id[sid] = 1.0 if (pv.valid is False and pv.step == gold_exec["step"]) else 0.0

    return gold_by_id, pred_cls_by_id, loc_ok_by_id


def paired_cluster_bootstrap_macro_f1_ci(
    gold_by_id: Mapping[str, str],
    pred_a_by_id: Mapping[str, str],
    pred_b_by_id: Mapping[str, str],
    env_hash_by_id: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    base_seed: int = 405106,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired `env_hash`-clustered bootstrap 95% CI for `Macro-F1(A) - Macro-F1(B)`."""
    ids = sorted(gold_by_id.keys())
    if set(ids) != set(pred_a_by_id.keys()) or set(ids) != set(pred_b_by_id.keys()):
        raise ScoringError("Macro-F1 paired bootstrap requires identical sample_id sets.")
    if not ids:
        raise ScoringError("Cannot bootstrap empty verification set.")

    f1_a_pt = _compute_binary_macro_f1(
        [gold_by_id[s] for s in ids], [pred_a_by_id[s] for s in ids]
    )["macro_f1"]
    f1_b_pt = _compute_binary_macro_f1(
        [gold_by_id[s] for s in ids], [pred_b_by_id[s] for s in ids]
    )["macro_f1"]
    assert f1_a_pt is not None and f1_b_pt is not None
    point_diff = f1_a_pt - f1_b_pt

    clusters: Dict[str, List[Tuple[str, str, str]]] = {}
    for sid in ids:
        eh = env_hash_by_id[sid]
        clusters.setdefault(eh, []).append(
            (gold_by_id[sid], pred_a_by_id[sid], pred_b_by_id[sid])
        )
    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)
    cluster_lists = [clusters[eh] for eh in cluster_keys]

    rng = random.Random(
        derive_seed(base_seed, "paired_cluster_bootstrap_macro_f1", f"{n_clusters}:{len(ids)}")
    )
    diffs: List[float] = []
    for _ in range(n_resamples):
        g_rep: List[str] = []
        a_rep: List[str] = []
        b_rep: List[str] = []
        for _c in range(n_clusters):
            for g, pa, pb in cluster_lists[rng.randrange(n_clusters)]:
                g_rep.append(g)
                a_rep.append(pa)
                b_rep.append(pb)
        res_a = _compute_binary_macro_f1(g_rep, a_rep, allow_single_class=True)["macro_f1"]
        res_b = _compute_binary_macro_f1(g_rep, b_rep, allow_single_class=True)["macro_f1"]
        if res_a is not None and res_b is not None:
            diffs.append(res_a - res_b)

    if not diffs:
        raise ScoringError("All bootstrap resamples collapsed to a single class.")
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
        "n_clusters": n_clusters,
        "n_samples": len(ids),
    }


def paired_route_bootstrap_from_scores(
    manifest_records: Sequence[Mapping[str, Any]],
    score_a: Mapping[str, Any],
    score_b: Mapping[str, Any],
    *,
    n_resamples: int = 2000,
    base_seed: int = 405106,
) -> Dict[str, Any]:
    """Compute paired `env_hash`-clustered bootstrap CI for `SR(A) - SR(B)` from scored dicts."""
    ok_a = set(score_a["indices"]["success_ids"])
    ok_b = set(score_b["indices"]["success_ids"])
    s_a = {r["sample_id"]: (1.0 if r["sample_id"] in ok_a else 0.0) for r in manifest_records}
    s_b = {r["sample_id"]: (1.0 if r["sample_id"] in ok_b else 0.0) for r in manifest_records}
    env_map = {r["sample_id"]: r["env_hash"] for r in manifest_records}
    return paired_cluster_bootstrap_ci(
        s_a, s_b, env_map, n_resamples=n_resamples, base_seed=base_seed
    )


def compute_verify_timing_breakdown(
    manifest_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    cot_style: Optional[str],
    task_lookup: Optional[Mapping[str, TaskView]] = None,
) -> Dict[str, Any]:
    """Compute Tier-1 #3 early/exact/late/false_accept/abstain breakdown on gold-invalid items."""
    pred_by_id = {p["sample_id"]: p for p in predictions}
    n_inv = 0
    n_early = 0
    n_exact = 0
    n_late = 0
    n_false_accept = 0
    n_abstain = 0

    for rec in manifest_records:
        sid = rec["sample_id"]
        g = targets_by_id[sid]["gold_execution"]
        if g["valid"]:
            continue
        n_inv += 1
        pred = pred_by_id.get(sid)
        if pred is None or pred.get("status", "ok") != "ok" or pred.get("raw_text") is None:
            n_abstain += 1
            continue

        cand = rec.get("candidate_actions") or []
        raw = pred["raw_text"]
        if cot_style is None:
            pv = parse_verdict(raw, len(cand))
        else:
            pub_start = (
                task_lookup[rec["task_hash"]].start
                if (task_lookup is not None and rec["task_hash"] in task_lookup)
                else None
            )
            pv = parse_cot_verdict(
                raw,
                len(cand),
                style=cot_style,
                public_start=pub_start,
                candidate_actions=cand,
            )

        if not pv.parse_ok:
            n_abstain += 1
        elif pv.valid is True:
            n_false_accept += 1
        else:
            if pv.step < g["step"]:
                n_early += 1
            elif pv.step == g["step"]:
                n_exact += 1
            else:
                n_late += 1

    def _r(num: int) -> Optional[float]:
        return None if n_inv == 0 else num / n_inv

    return {
        "n_gold_invalid": n_inv,
        "n_early": n_early,
        "n_exact": n_exact,
        "n_late": n_late,
        "n_false_accept": n_false_accept,
        "n_abstain": n_abstain,
        "early_rate": _r(n_early),
        "exact_rate": _r(n_exact),
        "late_rate": _r(n_late),
        "false_accept_rate": _r(n_false_accept),
        "abstain_rate": _r(n_abstain),
    }


def compute_s_plus_fallback_diagnostics(
    predictions_k1: Sequence[Mapping[str, Any]],
    score_k1: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute standalone S+ real online-consistency fallback statistics and subgroup SRs."""
    success_set = set(score_k1["indices"]["success_ids"])
    n_total = len(predictions_k1)
    triggered_ids: List[str] = []
    usable_ids: List[str] = []
    fallback_ids: List[str] = []

    for pred in predictions_k1:
        sid = pred["sample_id"]
        rounds = pred.get("rounds") or []
        if not rounds:
            continue
        r1 = rounds[0]
        if not r1.get("triggered_repair"):
            continue
        triggered_ids.append(sid)
        fb = r1.get("feedback")
        if isinstance(fb, Mapping) and fb.get("format") == "state_null":
            fallback_ids.append(sid)
        else:
            usable_ids.append(sid)

    n_trig = len(triggered_ids)
    n_usable = len(usable_ids)
    n_fb = len(fallback_ids)
    n_usable_ok = sum(1 for sid in usable_ids if sid in success_set)
    n_fb_ok = sum(1 for sid in fallback_ids if sid in success_set)

    return {
        "n_total": n_total,
        "n_triggered_repair": n_trig,
        "n_usable_coords": n_usable,
        "n_fallback_null": n_fb,
        "fallback_rate_of_total": (n_fb / n_total) if n_total else None,
        "fallback_rate_of_triggered": (n_fb / n_trig) if n_trig else None,
        "usable_coords_success_count": n_usable_ok,
        "usable_coords_repair_sr": (n_usable_ok / n_usable) if n_usable else None,
        "fallback_success_count": n_fb_ok,
        "fallback_repair_sr": (n_fb_ok / n_fb) if n_fb else None,
    }


def extract_round2_marginal_cost(
    ledger: CostLedger,
    *,
    condition: str,
) -> Dict[str, Any]:
    """Compute exact Round-2 (`:r2:`) marginal calls, tokens, and GPU/wall seconds."""
    r2_recs = [
        r
        for r in ledger.records
        if r.condition == condition and ":r2:" in r.call_id and not r.cache_hit
    ]
    wall_ms = sum(r.wall_ms for r in r2_recs)
    return {
        "r2_model_calls": sum(r.model_calls for r in r2_recs),
        "r2_executor_calls_online": sum(r.executor_calls_online for r in r2_recs),
        "r2_input_tokens": sum(r.input_tokens for r in r2_recs),
        "r2_output_tokens": sum(r.output_tokens for r in r2_recs),
        "r2_wall_ms": round(wall_ms, 2),
        "r2_wall_seconds": round(wall_ms / 1000.0, 3),
    }


def extract_full_chain_case_studies(
    *,
    case_traces_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    dataset_dir: Path | str,
    max_cases: int = 4,
) -> List[Dict[str, Any]]:
    """Deterministically select >=2 sample_id-level full-chain repair cases in lexicographic order.

    Enforces anti-cherry-picking (C1): within each diagnostic bucket, ALWAYS takes the
    lexicographically first `sample_id` (no manual cherry-picking). Joins exact edit logs
    from `perturbations.jsonl` and `samples/` so every case is 100% traceable end-to-end.
    """
    root = Path(dataset_dir)
    pert_by_cid: Dict[str, List[Dict[str, Any]]] = {}
    pert_path = root / "perturbations.jsonl"
    if pert_path.is_file():
        with pert_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    pert_by_cid.setdefault(row["candidate_id"], []).append(row)

    sample_meta_by_id: Dict[str, Dict[str, Any]] = {}
    target_by_id: Dict[str, Dict[str, Any]] = {}
    for split in case_traces_by_split:
        for tname in ("generate", "verify", "repair"):
            sp = root / "samples" / f"{tname}_{split}.jsonl"
            if sp.is_file():
                with sp.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            r = json.loads(line)
                            sample_meta_by_id[r["sample_id"]] = r
        tp = root / "private" / "targets" / f"{split}.jsonl"
        if tp.is_file():
            with tp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        target_by_id[r["sample_id"]] = r

    all_traces: List[Dict[str, Any]] = []
    for sp, rows in sorted(case_traces_by_split.items()):
        for r in rows:
            all_traces.append(dict(r))

    ood_s_plus_rescued = [
        r
        for r in all_traces
        if r.get("split") == "test_ood"
        and str(r.get("condition", "")).startswith("ctrl_S+")
        and not r["input_execution"]["valid"]
        and r["final_execution"]["valid"]
    ]
    ood_e_plus_rescued = [
        r
        for r in all_traces
        if r.get("split") == "test_ood"
        and str(r.get("condition", "")).startswith("ctrl_E+")
        and not r["input_execution"]["valid"]
        and r["final_execution"]["valid"]
    ]

    # Bucket definitions (strictly lexicographic first within each bucket!)
    buckets: List[Tuple[str, List[Dict[str, Any]]]] = [
        (
            "id_s_plus_rescued",
            [
                r
                for r in all_traces
                if r.get("split") == "test_id"
                and str(r.get("condition", "")).startswith("ctrl_S+")
                and not r["input_execution"]["valid"]
                and r["final_execution"]["valid"]
            ],
        ),
        (
            "ood_double_error_rescued",
            ood_s_plus_rescued if ood_s_plus_rescued else ood_e_plus_rescued,
        ),
        (
            "e2e_s_plus_rescued",
            [
                r
                for r in all_traces
                if r.get("split") in ("test_id", "test_ood")
                and str(r.get("condition", "")).startswith("S+")
                and not r["input_execution"]["valid"]
                and r["final_execution"]["valid"]
            ],
        ),
        (
            "ood_failure_diagnostic",
            [
                r
                for r in all_traces
                if r.get("split") == "test_ood"
                and str(r.get("condition", "")).startswith("ctrl_S+")
                and not r["final_execution"]["valid"]
                and bool(r.get("tags"))
            ],
        ),
    ]

    selected: List[Dict[str, Any]] = []
    used_keys: set[Tuple[str, str]] = set()

    def _enrich(bucket_label: str, row: Mapping[str, Any]) -> Dict[str, Any]:
        sid = row["sample_id"]
        smeta = sample_meta_by_id.get(sid, {})
        tmeta = target_by_id.get(sid, {})
        cid = smeta.get("candidate_id")
        edits = pert_by_cid.get(cid, []) if cid else []
        return {
            "selection_bucket": bucket_label,
            "selection_rule": "lexicographically_first_sample_id_in_bucket",
            "sample_id": sid,
            "split": row.get("split"),
            "condition": row.get("condition"),
            "run_id": row.get("run_id"),
            "env_hash": smeta.get("env_hash"),
            "task_hash": smeta.get("task_hash"),
            "candidate_id": cid,
            "candidate_kind": smeta.get("candidate_kind"),
            "tags": list(row.get("tags") or []),
            "task": row.get("task"),
            "shortest_length": row.get("shortest_length"),
            "reference_actions": tmeta.get("reference_actions"),
            "edit_log": edits,
            "input_actions": row.get("input_actions"),
            "input_execution": row.get("input_execution"),
            "verdict_raw_text": row.get("verdict_raw_text"),
            "feedback": row.get("feedback"),
            "repair_raw_text": row.get("repair_raw_text"),
            "final_actions": row.get("final_actions"),
            "final_execution": row.get("final_execution"),
        }

    for label, pool in buckets:
        if len(selected) >= max_cases:
            break
        pool_sorted = sorted(pool, key=lambda r: (str(r["sample_id"]), str(r.get("condition", ""))))
        for cand in pool_sorted:
            key = (str(cand["sample_id"]), str(cand.get("condition", "")))
            if key not in used_keys:
                used_keys.add(key)
                selected.append(_enrich(label, cand))
                break

    # Fallback: guarantee >=2 cases if dataset is tiny (e.g., synthetic unit test)
    if len(selected) < min(2, len(all_traces)):
        for cand in sorted(all_traces, key=lambda r: (str(r["sample_id"]), str(r.get("condition", "")))):
            key = (str(cand["sample_id"]), str(cand.get("condition", "")))
            if key not in used_keys:
                used_keys.add(key)
                selected.append(_enrich("lexicographic_fallback", cand))
            if len(selected) >= min(2, len(all_traces)):
                break

    return selected


def render_summary_tables_md(bundle: Mapping[str, Any]) -> str:
    """Render report- & Poster-ready Markdown tables from a complete `summary_bundle.json`."""
    lines: List[str] = []
    meta = bundle["metadata"]
    sel = bundle["primary_selection"]
    primary_key = sel["selected_model_key"]

    lines.append(f"# AIAA 4051 P6 — Experiment Summary Tables (`{meta['track']}` track)")
    lines.append("")
    lines.append(f"- **Track**: `{meta['track']}` | **Dataset**: `{meta['dataset_version']}` (`data_manifest_sha256={meta['data_manifest_sha256'][:16]}...`)")
    lines.append(f"- **Seed**: `{meta['seed']}` | **ST-CoT Style**: `{meta['cot_style']}` | **Numbered Actions**: `{meta['numbered_actions']}` | **Device Bucket**: `{meta.get('device_bucket')}`")
    lines.append(
        f"- **Frozen Primary Model**: `{sel['selected_model_id']}` (`{primary_key}`, "
        f"`{sel['selected_n_params']:,}` params, `Score_dev={sel['selected_score_dev']:.4f}`, "
        f"`dev_run_id={sel['selected_dev_run_id']}`, `ckpt_hash={sel['selected_checkpoint_hash'][:16]}...`)"
    )
    hw = meta.get("hardware_profile")
    if isinstance(hw, Mapping):
        gpu_desc = (
            f"`{hw.get('gpu_name')}` ({hw.get('gpu_total_vram_mb')} MB VRAM, CC `{hw.get('gpu_compute_capability')}`, `bf16={hw.get('bf16_supported')}`)"
            if hw.get("cuda_available")
            else "`CPU-only`"
        )
        lines.append(
            f"- **Hardware & Device Disclosure**: GPU={gpu_desc} | "
            f"CPU=`{hw.get('cpu_model')}` ({hw.get('cpu_count')} threads) | "
            f"OS=`{hw.get('os_platform')}` | "
            f"Python `{hw.get('python_version')}`, PyTorch `{hw.get('torch_version')}` (CUDA `{hw.get('cuda_version')}`), "
            f"Transformers `{hw.get('transformers_version')}`"
        )
        if hw.get("hardware_policy_note"):
            lines.append(f"- **Hardware Policy Note**: {hw['hardware_policy_note']}")
    lines.append("")

    # Table 1: Three-baseline Quality-Cost Pareto Table
    lines.append("## 1. Three-Baseline Quality–Cost Pareto Table (`M0`, `K=1`)")
    lines.append("")
    lines.append(
        "| Model | Params | LR | Train Wall (s) | Peak VRAM Alloc/Res (MB) | "
        "dev Gen SR | dev Verify F1 | dev Ctrl E SR | **Score_dev** | "
        "test_id Gen SR | test_id Verify F1 | test_id Ctrl E SR | Pareto (Time) | Selected |"
    )
    lines.append("| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for row in bundle["pareto_baselines"]:
        vram = (
            f"{row['train_peak_vram_allocated_mb']:.0f} / {row['train_peak_vram_reserved_mb']:.0f}"
            if row.get("train_peak_vram_allocated_mb") is not None
            else "CPU"
        )
        p_flag = "Yes" if row.get("pareto_non_dominated_time") else "No"
        s_flag = "**Primary**" if row["model_key"] == primary_key else ""
        lines.append(
            f"| `{row['model_id']}` | {row['n_params']:,} | {row['learning_rate']:.0e} | "
            f"{row['train_wall_seconds']:.1f} | {vram} | "
            f"{_fmt_pct(row['dev_gen_sr'])} | {_fmt_f(row['dev_verify_macro_f1'])} | "
            f"{_fmt_pct(row['dev_ctrl_repair_e_sr'])} | **{row['score_dev']:.4f}** | "
            f"{_fmt_pct(row.get('test_id_gen_sr'))} | {_fmt_f(row.get('test_id_verify_macro_f1'))} | "
            f"{_fmt_pct(row.get('test_id_ctrl_repair_e_sr'))} | {p_flag} | {s_flag} |"
        )
    lines.append("")

    # Table 2: Primary Model Main Results Table (K=1 locked)
    lines.append(f"## 2. Frozen Primary Model Main Results (`{sel['selected_model_id']}`, `K=1` Locked)")
    lines.append("")
    lines.append(
        "> Note: On `test_ood`, `Verify (35 invalid)` and `Controlled Repair (70)` evaluate **controlled double-error OOD**, "
        "while `End-to-End Generate (60)` is a **holdout-environment E2E control** (v2.2 §5.4)."
    )
    lines.append("")
    lines.append(
        "| Split | System | Gen SR (`G`, N=60) | Verify Macro-F1 (N=70) | Verify Strict F1 | Verify Loc Acc (N=35) | "
        "Ctrl Repair `S/S+` (N=70) | Ctrl Repair `E/E+` (N=70) | Ctrl Opt-All (`E/E+`) | Ctrl Opt-Succ (`E/E+`) | "
        "E2E `S/S+` (N=60) | E2E `E/E+` (N=60) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    pm = bundle["primary_main_results"]
    for sp in ("dev", "test_id", "test_ood"):
        if sp not in pm:
            continue
        sp_label = f"{sp} (double-err ver/rep)" if sp == "test_ood" else sp
        zs = bundle.get("zero_shot_reference", {}).get(sp)
        if zs is not None:
            lines.append(
                f"| `{sp_label}` | `Zero-shot G` | {_fmt_ratio(zs['n_success'], zs['n_total'])} | "
                f"— | — | — | — | — | — | — | — | — |"
            )
        for sys_key, sys_label, s_k, e_k in (
            ("M0", "M0 (Baseline)", "S_k1", "E_k1"),
            ("M3", "M3 (ST-CoT + State + MT)", "S+_k1", "E+_k1"),
        ):
            ev = pm[sp][sys_key]
            v = ev["verify"]
            st = v.get("stcot_diagnostics") or {}
            cr_s = ev["controlled_repair"][s_k]
            cr_e = ev["controlled_repair"][e_k]
            e2e_g = ev["end_to_end"]["G"]
            e2e_s = ev["end_to_end"][s_k]
            e2e_e = ev["end_to_end"][e_k]
            lines.append(
                f"| `{sp_label}` | `{sys_label}` | "
                f"{_fmt_ratio(e2e_g['n_success'], e2e_g['n_total'])} | "
                f"{_fmt_f(v['macro_f1'])} | {_fmt_f(st.get('strict_cot_macro_f1'))} | "
                f"{_fmt_ratio(v['n_correct_step'], v['n_gold_invalid'])} | "
                f"{_fmt_ratio(cr_s['n_success'], cr_s['n_total'])} | "
                f"{_fmt_ratio(cr_e['n_success'], cr_e['n_total'])} | "
                f"{_fmt_pct(cr_e['optimality_all'])} | {_fmt_pct(cr_e['optimality_success'])} | "
                f"{_fmt_ratio(e2e_s['n_success'], e2e_s['n_total'])} | "
                f"{_fmt_ratio(e2e_e['n_success'], e2e_e['n_total'])} |"
            )
    lines.append("")

    # Table 3: Paired env_hash-Clustered Bootstrap 95% CIs (Tier-1 #2)
    lines.append("## 3. Paired `env_hash`-Clustered Bootstrap 95% CIs (Tier-1 #2)")
    lines.append("")
    lines.append("| Split | Comparison | Metric | Point Diff [95% CI] | Clusters | Samples |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    for sp in ("dev", "test_id", "test_ood"):
        cis = bundle.get("paired_bootstrap_95ci", {}).get(sp, {})
        for comp_key, ci in cis.items():
            is_f1 = "macro_f1" in comp_key
            lines.append(
                f"| `{sp}` | `{comp_key}` | {'Macro-F1' if is_f1 else 'Rate'} | "
                f"{_fmt_ci(ci, as_pct=not is_f1)} | {ci['n_clusters']} | {ci['n_samples']} |"
            )
    lines.append("")

    # Table 4: Focused Ablations & Diagnostics
    lines.append("## 4. Focused Ablations & Causal Diagnostics")
    lines.append("")
    lines.append("### 4a. Same-Checkpoint 15% Coord-Null Main Ablation (`E+` vs `E+_null`, `K=1`) & `S+` Real Fallback")
    lines.append("")
    lines.append(
        "| Split | `E+` SR | `E+_null` SR | Coord Rescued / Regressed | Paired Diff [95% CI] | "
        "`S+` Triggered | `S+` Fallback Count (of N / of Trig) | `S+` Usable-Coord SR | `S+` Fallback SR |"
    )
    lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for sp in ("dev", "test_id", "test_ood"):
        ab = bundle.get("ablations", {}).get("coord_null_and_s_plus_fallback", {}).get(sp)
        if not ab:
            continue
        fb = ab["s_plus_fallback"]
        fb_str = (
            f"{fb['n_fallback_null']} ({_fmt_pct(fb['fallback_rate_of_total'])} / "
            f"{_fmt_pct(fb['fallback_rate_of_triggered'])})"
        )
        lines.append(
            f"| `{sp}` | {_fmt_ratio(ab['e_plus_n_success'], ab['n_total'])} | "
            f"{_fmt_ratio(ab['e_plus_null_n_success'], ab['n_total'])} | "
            f"+{ab['coord_rescued_count']} / -{ab['coord_regressed_count']} | "
            f"{_fmt_ci(ab['bootstrap_95ci'])} | {fb['n_triggered_repair']} | {fb_str} | "
            f"{_fmt_pct(fb['usable_coords_repair_sr'])} | {_fmt_pct(fb['fallback_repair_sr'])} |"
        )
    lines.append("")

    lines.append("### 4b. `dev` Shuffled-Feedback Causal Diagnostic & `regen_reference` (C2)")
    lines.append("")
    lines.append("| System | Real Feedback (`E/E+`, K=1) | Shuffled Feedback (`K=1`) | `regen_reference` (C2) | Real - Shuffled [95% CI] |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    shuf = bundle.get("ablations", {}).get("dev_shuffled_and_regen", {})
    for sys_key in ("M0", "M3"):
        if sys_key not in shuf:
            continue
        row = shuf[sys_key]
        lines.append(
            f"| `{sys_key}` | {_fmt_ratio(row['real_n_success'], row['n_total'])} | "
            f"{_fmt_ratio(row['shuffled_n_success'], row['n_total'])} | "
            f"{_fmt_ratio(row['regen_n_success'], row['n_total'])} | "
            f"{_fmt_ci(row.get('real_vs_shuffled_bootstrap_95ci'))} |"
        )
    lines.append("")

    lines.append("### 4c. Tier-1 #3: `dev` Candidate Action Numbering Ablation (`1:down 2:right` vs `down right`)")
    lines.append("")
    num_ab = bundle.get("ablations", {}).get("tier1_3_dev_numbering_ablation")
    if num_ab:
        lines.append(
            "| Variant | Macro-F1 | Strict CoT F1 | Loc Acc (n/35) | Joint Acc (n/35) | "
            "Early | Exact | Late | False-Acc | Abstain | Mean In Toks | Mean Out Toks |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key, label in (("numbered", "Numbered (`1:act`)"), ("plain", "Plain (`act`)")):
            v = num_ab[key]
            sc = v["score"]
            tm = v["invalid_timing"]
            st = sc.get("stcot_diagnostics") or {}
            lines.append(
                f"| {label} | {_fmt_f(sc['macro_f1'])} | {_fmt_f(st.get('strict_cot_macro_f1'))} | "
                f"{_fmt_ratio(sc['n_correct_step'], sc['n_gold_invalid'])} | "
                f"{_fmt_ratio(sc['n_correct_joint'], sc['n_gold_invalid'])} | "
                f"{_fmt_ratio(tm['n_early'], tm['n_gold_invalid'])} | "
                f"{_fmt_ratio(tm['n_exact'], tm['n_gold_invalid'])} | "
                f"{_fmt_ratio(tm['n_late'], tm['n_gold_invalid'])} | "
                f"{_fmt_ratio(tm['n_false_accept'], tm['n_gold_invalid'])} | "
                f"{_fmt_ratio(tm['n_abstain'], tm['n_gold_invalid'])} | "
                f"{v['mean_input_tokens']:.1f} | {v['mean_output_tokens']:.1f} |"
            )
        lines.append("")
        lines.append(
            f"- Paired `env_hash`-clustered Bootstrap 95% CI (Numbered − Plain): "
            f"Macro-F1 = `{_fmt_ci(num_ab.get('bootstrap_macro_f1_95ci'), as_pct=False)}`, "
            f"Loc Acc = `{_fmt_ci(num_ab.get('bootstrap_loc_acc_95ci'), as_pct=True)}`"
        )
        lines.append("")

    # Table 5: m in {1,2} x K in {1,2} Iterative Transition Identity Table (Tier-1 #1)
    lines.append("## 5. Error Order × Repair Rounds (`m ∈ {1, 2} × K ∈ {1, 2}`) Transition Identity (Tier-1 #1)")
    lines.append("")
    lines.append(
        "| Error Order / Panel | System | Cond | SR(K=1) | SR(K=2) | ΔSR | Rescued (`inv→val`) | "
        "Regressed (`val→inv`) | Identity OK | E Zero-Regr | R2 Calls | R2 Out Toks | R2 Wall (s) |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |")
    for row in bundle.get("iterative_transitions_m_k", []):
        lines.append(
            f"| `{row['panel_label']}` | `{row['system']}` | `{row['condition']}` | "
            f"{_fmt_pct(row['sr_k1'])} | {_fmt_pct(row['sr_k2'])} | {row['delta_sr']*100:+.2f}pp | "
            f"{row['n_rescued']} | {row['n_regressed']} | "
            f"{'PASS' if row['identity_verified'] else 'FAIL'} | "
            f"{row['e_zero_regression_status']} | "
            f"{row['r2_model_calls']} | {row['r2_output_tokens']} | {row['r2_wall_seconds']:.2f} |"
        )
    lines.append("")

    # Table 6: test_ood Stratified Breakdown (exact n/N)
    lines.append("## 6. `test_ood` Stratified Breakdown (Exact `n/N`, v2.2 §5.4)")
    lines.append("")
    ood_st = bundle.get("test_ood_stratified", {})
    if ood_st:
        lines.append("### 6a. `test_ood` Controlled Repair (`N=70`, `K=1`)")
        lines.append("")
        lines.append("| Stratum Axis | Group | M0 `S_base` (`n/N`) | M0 `E_base` (`n/N`) | M3 `S+` (`n/N`) | M3 `E+` (`n/N`) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        for axis_key, axis_label, ordered_groups in (
            ("by_length_bin", "Length Bin", ("3-4", "5-6", "7+")),
            ("by_gold_reason", "First-Error Reason", VALID_REASONS),
            ("by_has_jump", "Has `jump`", ("has_jump", "no_jump")),
        ):
            for grp in ordered_groups:
                cells = []
                for sk in ("M0_S", "M0_E", "M3_S+", "M3_E+"):
                    d = ood_st.get("controlled_repair", {}).get(sk, {}).get(axis_key, {}).get(grp)
                    cells.append(_fmt_ratio(d["n_success"], d["n_total"]) if d else "0/0 (N/A)")
                lines.append(f"| {axis_label} | `{grp}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        lines.append("")

        lines.append("### 6b. `test_ood` Verification (`N=70`, Single-Class Safe: Detection / Loc / Joint)")
        lines.append("")
        lines.append(
            "| Stratum Axis | Group | M0 Det (`n/N_inv`) | M3 Det (`n/N_inv`) | "
            "M0 Direct Loc (`n/N_inv`) | M3 ST-CoT Loc (`n/N_inv`) | M0 Joint (`n/N_inv`) | M3 Joint (`n/N_inv`) |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for axis_key, axis_label, ordered_groups in (
            ("by_length_bin", "Length Bin", ("3-4", "5-6", "7+")),
            ("by_gold_reason", "First-Error Reason", VALID_REASONS),
            ("by_has_jump", "Has `jump`", ("has_jump", "no_jump")),
        ):
            for grp in ordered_groups:
                m0d = ood_st.get("verify", {}).get("M0", {}).get(axis_key, {}).get(grp)
                m3d = ood_st.get("verify", {}).get("M3", {}).get(axis_key, {}).get(grp)
                if not m0d and not m3d:
                    continue
                d0 = (
                    _fmt_ratio(m0d["confusion_2x3"]["invalid"]["invalid"], m0d["n_gold_invalid"])
                    if m0d
                    else "0/0 (N/A)"
                )
                d3 = (
                    _fmt_ratio(m3d["confusion_2x3"]["invalid"]["invalid"], m3d["n_gold_invalid"])
                    if m3d
                    else "0/0 (N/A)"
                )
                l0 = _fmt_ratio(m0d["n_correct_step"], m0d["n_gold_invalid"]) if m0d else "0/0 (N/A)"
                l3 = _fmt_ratio(m3d["n_correct_step"], m3d["n_gold_invalid"]) if m3d else "0/0 (N/A)"
                j0 = _fmt_ratio(m0d["n_correct_joint"], m0d["n_gold_invalid"]) if m0d else "0/0 (N/A)"
                j3 = _fmt_ratio(m3d["n_correct_joint"], m3d["n_gold_invalid"]) if m3d else "0/0 (N/A)"
                lines.append(f"| {axis_label} | `{grp}` | {d0} | {d3} | {l0} | {l3} | {j0} | {j3} |")
        lines.append("")

    # Table 7: CostLedger Dual-Accounting Table
    lines.append("## 7. `CostLedger` Dual-Accounting Table (Actual vs Standalone-Equivalent Spend)")
    lines.append("")
    cost = bundle.get("cost_ledger_summary", {})
    lines.append("### 7a. By Device Bucket")
    lines.append("")
    lines.append(
        "| Device Bucket | Actual Calls | Standalone Calls | Actual In/Out Toks | Standalone In/Out Toks | "
        "Exec Online / Offline | Actual Wall (s) | Standalone Wall (s) | Peak VRAM Alloc/Res (MB) |"
    )
    lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | :---: |")
    for bucket, vals in cost.get("by_device_bucket", {}).items():
        act = vals["actual_spend"]
        std = vals["standalone_equivalent_spend"]
        if act["n_records"] == 0 and std["n_records"] == 0:
            continue
        vram = (
            f"{act['peak_vram_allocated_mb']:.0f} / {act['peak_vram_reserved_mb']:.0f}"
            if act.get("peak_vram_allocated_mb") is not None
            else "—"
        )
        lines.append(
            f"| `{bucket}` | {act['model_calls']} | {std['model_calls']} | "
            f"{act['input_tokens']:,} / {act['output_tokens']:,} | "
            f"{std['input_tokens']:,} / {std['output_tokens']:,} | "
            f"{act['executor_calls_online']} / {act['executor_calls_offline']} | "
            f"{act['wall_seconds']:.2f} | {std['wall_seconds']:.2f} | {vram} |"
        )
    lines.append("")

    lines.append("### 7b. By Evaluation Condition (Shared `InitialGenCache` Accounting)")
    lines.append("")
    lines.append(
        "| Condition | Cache Hits | Actual Calls | Standalone Calls | Actual Out Toks | "
        "Standalone Out Toks | Actual Wall (s) | Standalone Wall (s) | Exec Online |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cond, vals in cost.get("by_condition", {}).items():
        act = vals["actual_spend"]
        std = vals["standalone_equivalent_spend"]
        lines.append(
            f"| `{cond}` | {vals['cache_hits']} | {act['model_calls']} | {std['model_calls']} | "
            f"{act['output_tokens']:,} | {std['output_tokens']:,} | "
            f"{act['wall_seconds']:.2f} | {std['wall_seconds']:.2f} | {act['executor_calls_online']} |"
        )
    lines.append("")

    # Section 8: Deterministic Full-Chain Case Studies
    lines.append("## 8. Deterministic Full-Chain Repair Case Studies (Lexicographic C1 Selection)")
    lines.append("")
    for idx, cs in enumerate(bundle.get("case_studies", []), start=1):
        lines.append(
            f"### Case {idx}: `{cs['sample_id']}` (`{cs['split']}` · `{cs['condition']}` · bucket=`{cs['selection_bucket']}`)"
        )
        lines.append(
            f"- **Provenance**: `env_hash={str(cs.get('env_hash'))[:16]}...`, `task_hash={str(cs.get('task_hash'))[:16]}...`, "
            f"`candidate_kind={cs.get('candidate_kind')}`, `tags={cs.get('tags')}`"
        )
        t = cs["task"]
        obs = [
            [r, c]
            for r, row in enumerate(t["cells"])
            for c, val in enumerate(row)
            if val == 1
        ]
        lines.append(
            f"- **Grid ({t['height']}×{t['width']})**: `start={t['start']}`, `goal={t['goal']}`, "
            f"`obstacles={obs}`, `L*={cs['shortest_length']}`, `ref={' '.join(cs.get('reference_actions') or [])}`"
        )
        if cs.get("edit_log"):
            ed_desc = "; ".join(
                f"{e['edit_type']}@{e['anchor_original']}({e['old_tokens']}->{e['new_tokens']}, req={e['requested_reason']})"
                for e in cs["edit_log"]
            )
            lines.append(f"- **Edit Log**: `{ed_desc}`")
        ie = cs["input_execution"]
        lines.append(
            f"- **Input Route**: `{' '.join(cs['input_actions'] or [])}` → "
            f"`valid={ie['valid']}, step={ie['step']}, reason={ie['reason']}, "
            f"last_safe={ie['last_safe_position']}, attempted={ie['attempted_position']}`"
        )
        if cs.get("verdict_raw_text") is not None:
            lines.append(f"- **ST-CoT Verifier Output**: `{cs['verdict_raw_text']}`")
        if cs.get("feedback") is not None:
            fb_origin = cs["feedback"].get("origin", cs["feedback"].get("source"))
            lines.append(
                f"- **Feedback (`{fb_origin}` / `{cs['feedback'].get('format')}`)**: "
                f"`{cs['feedback'].get('text')}`"
            )
        fe = cs["final_execution"]
        lines.append(
            f"- **Repair Output**: `{cs.get('repair_raw_text')}` → "
            f"`final_actions={' '.join(cs['final_actions'] or [])}`, "
            f"`valid={fe['valid']}, feasible={fe['feasible']}, len={len(cs['final_actions'] or [])}, "
            f"optimal={fe['valid'] and len(cs['final_actions'] or []) == cs['shortest_length']}`"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
