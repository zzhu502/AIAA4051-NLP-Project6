#!/usr/bin/env python3
"""Infrastructure-agnostic unified formal/practice experiment orchestrator & report exporter (v2.2).

Strict v2.2 & anti-leakage guarantees:
- Zero hardcoded machine paths or fixed internet assumptions: configured entirely via CLI
  arguments and standard environment variables (`HF_HOME`, `HF_HUB_OFFLINE`, etc.).
- Strict track isolation (`--track practice|formal`): validates `data_manifest.json["track"]`
  AND validates every reused checkpoint's `train_manifest.json` (`track`, `data_manifest_sha256`,
  training config, epochs <= 3.0) so cross-track or mismatched-dataset leakage raises `ContractError`.
- Sealed test splits: `test_id` and `test_ood` are NOT loaded until AFTER Phase A selects
  the single primary model on `dev` and writes `primary_selection.json` to disk.

Closed-loop execution stages:
  (a) Three baselines (`flan_t5_small`, `flan_t5_base`, `bart_base`) under `M0` (`per_task`,
      `K=1`) on `dev` -> automatic freeze via `Score_dev = (Gen SR + Verify F1 + Ctrl E SR)/3`
      (smallest `n_params` tie-break) -> `primary_selection.json`.
  (b) Frozen primary model `M3` (`multitask + ST-CoT-indexed + numbered_actions=True` +
      full-path state repair with 15% stratified coord-null mask), same-checkpoint 15%
      coord-null main ablation (`E+` vs `E+_null`), standalone `S+` real fallback stats,
      `dev` shuffled-feedback causal diagnostic + `regen_reference` (C2), Tier-1 #3 `dev`
      action-numbering ablation (`numbered` vs `plain`), and Tier-1 #4 Zero-shot reference.
  (c) One-shot unsealing of `test_id` and `test_ood` (plus non-primary baselines on `test_id`
      for the complete 3-baseline Pareto table): `K=1` locked main table (`G / S_base / E_base /
      S+ / E+`) and separate `K=1 -> K=2` transition accounting with `E` zero-regression guard.
  (d) Tier-1 #1 (`m in {1,2} x K in {1,2}` + marginal Round-2 cost), Tier-1 #2 (paired
      `env_hash`-clustered Bootstrap 95% CIs for all core diffs), Tier-1 #3, and Tier-1 #4.
  (e) Automatic report/Poster export: `summary_bundle.json`, `summary_tables.md`,
      `cost_ledger.jsonl`, `run_manifest.json`, and deterministic lexicographic full-chain
      `sample_id` case studies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    CONTRACT_VERSION,
    ContractError,
    CostLedger,
    CostRecord,
    Feedback,
    SCHEMA_VERSION,
    build_executor_feedback,
    compute_k1_to_k2_transitions,
    derive_seed,
    execute,
    file_sha256,
    paired_cluster_bootstrap_ci,
    score_controlled_repair,
    score_end_to_end,
    score_routes,
    score_verification,
)
from p6_models import (
    InitialGenCache,
    ModelRunner,
    PipelineConfig,
    PromptBuilder,
    run_controlled_repair_panel,
    run_end_to_end_panel,
    run_verify_panel,
)
from p6_models.dataset_io import SplitBundle, load_split_bundle
from p6_models.reporting import (
    _extract_verify_classes_by_id,
    compute_pareto_frontier,
    compute_s_plus_fallback_diagnostics,
    compute_verify_timing_breakdown,
    extract_full_chain_case_studies,
    extract_round2_marginal_cost,
    paired_cluster_bootstrap_macro_f1_ci,
    paired_route_bootstrap_from_scores,
    render_summary_tables_md,
    select_primary_baseline,
)


@dataclass(frozen=True)
class BaselineModelSpec:
    """Configuration for one of the three v2.2 baseline model architectures."""

    model_key: str  # "flan_t5_small" | "flan_t5_base" | "bart_base"
    model_id: str  # HF repo ID or local offline model directory path
    learning_rate: float


def _git_commit_or_none() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def _model_id_matches(manifest_model_id: str, requested_model_id: str) -> bool:
    """Match either exact model ID or directory basename (supports local offline mirrors)."""
    if manifest_model_id == requested_model_id:
        return True
    m_base = Path(manifest_model_id).name
    r_base = Path(requested_model_id).name
    return bool(m_base and m_base == r_base)


def parse_reuse_dirs(raw_entries: Sequence[str]) -> Tuple[List[Path], Dict[str, List[Path]]]:
    """Parse repeatable `--reuse-checkpoints-dir` flags (`PATH` or `model_key=PATH`)."""
    global_dirs: List[Path] = []
    keyed_dirs: Dict[str, List[Path]] = {}
    for item in raw_entries:
        if "=" in item:
            k, p = item.split("=", 1)
            k = k.strip()
            if not k or not p.strip():
                raise ContractError(f"Malformed --reuse-checkpoints-dir entry: {item!r}")
            keyed_dirs.setdefault(k, []).append(Path(p.strip()))
        else:
            global_dirs.append(Path(item.strip()))
    return global_dirs, keyed_dirs


def validate_reused_checkpoint(
    *,
    ckpt_root: Path,
    expected_track: str,
    expected_data_manifest_sha256: str,
    expected_model_id: str,
    expected_training_regime: str,
    expected_task_subset: str,
    expected_verify_cot_style: Optional[str],
    expected_repair_use_state: bool,
    expected_numbered_actions: bool,
    expected_seed: int,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Validate an existing checkpoint directory strictly against track, dataset, and config.

    - Cross-track or mismatched-dataset reuse ALWAYS raises `ContractError` immediately.
    - Non-matching hyperparameter/task directories simply return `None` (not reused).
    """
    final_dir = ckpt_root / "final_model"
    manifest_file = ckpt_root / "train_manifest.json"
    if not (final_dir.is_dir() and manifest_file.is_file()):
        return None

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    # Never mistake an incomplete Option A resumable pilot dir for a completed 3-epoch checkpoint
    if manifest.get("is_resumable_pilot"):
        return None
    cfg = manifest.get("config", {})

    found_track = cfg.get("track")
    if found_track != expected_track:
        raise ContractError(
            f"Track isolation violation while checking reusable checkpoint {ckpt_root}: "
            f"checkpoint track={found_track!r} != run track={expected_track!r}"
        )

    found_ds_sha = manifest.get("data_manifest_sha256")
    if found_ds_sha != expected_data_manifest_sha256:
        raise ContractError(
            f"Dataset SHA-256 mismatch for reusable checkpoint {ckpt_root}: "
            f"{found_ds_sha} != {expected_data_manifest_sha256}"
        )

    if float(cfg.get("num_train_epochs", 99.0)) > 3.0:
        raise ContractError(
            f"Reusable checkpoint {ckpt_root} violates <=3.0 epoch limit: {cfg.get('num_train_epochs')}"
        )

    matches = (
        _model_id_matches(str(cfg.get("model_id", "")), expected_model_id)
        and cfg.get("training_regime") == expected_training_regime
        and cfg.get("task_subset") == expected_task_subset
        and cfg.get("verify_cot_style") == expected_verify_cot_style
        and bool(cfg.get("repair_use_state")) == bool(expected_repair_use_state)
        and bool(cfg.get("numbered_actions")) == bool(expected_numbered_actions)
        and int(cfg.get("seed", -1)) == int(expected_seed)
    )
    if not matches:
        return None
    return final_dir, manifest


def find_reusable_checkpoint(
    *,
    output_root: Path,
    reuse_global_dirs: Sequence[Path],
    reuse_keyed_dirs: Mapping[str, Sequence[Path]],
    model_key: str,
    ckpt_name: str,
    expected_track: str,
    expected_data_manifest_sha256: str,
    expected_model_id: str,
    expected_training_regime: str,
    expected_task_subset: str,
    expected_verify_cot_style: Optional[str],
    expected_repair_use_state: bool,
    expected_numbered_actions: bool,
    expected_seed: int,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Search output resume dir and same-track `--reuse-checkpoints-dir` locations."""
    search_roots: List[Path] = [output_root / "checkpoints" / model_key / ckpt_name]

    for kd in reuse_keyed_dirs.get(model_key, ()):
        search_roots.extend(
            [
                kd / ckpt_name,
                kd / "checkpoints" / ckpt_name,
                kd / model_key / ckpt_name,
            ]
        )

    for gd in reuse_global_dirs:
        search_roots.extend(
            [
                gd / model_key / ckpt_name,
                gd / "checkpoints" / model_key / ckpt_name,
                gd / f"matrix_v22_{model_key}_num" / "checkpoints" / ckpt_name,
                gd / f"matrix_v22_{model_key}" / "checkpoints" / ckpt_name,
            ]
        )

    seen_paths: set[Path] = set()
    for cand in search_roots:
        resolved = cand.resolve() if cand.exists() else cand
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        found = validate_reused_checkpoint(
            ckpt_root=cand,
            expected_track=expected_track,
            expected_data_manifest_sha256=expected_data_manifest_sha256,
            expected_model_id=expected_model_id,
            expected_training_regime=expected_training_regime,
            expected_task_subset=expected_task_subset,
            expected_verify_cot_style=expected_verify_cot_style,
            expected_repair_use_state=expected_repair_use_state,
            expected_numbered_actions=expected_numbered_actions,
            expected_seed=expected_seed,
        )
        if found is not None:
            return found
    return None


def find_resumable_pilot(
    *,
    pilot_global_dirs: Sequence[Path],
    pilot_keyed_dirs: Mapping[str, Sequence[Path]],
    model_key: str,
    ckpt_name: str,
    expected_cfg: Any,
    expected_data_manifest_sha256: str,
) -> Optional[Path]:
    """Discover a matching Option A resumable pilot directory under `--pilot-resume-dir`.

    Cross-track or mismatched-dataset pilot directories raise `ContractError` immediately.
    """
    from p6_models.trainer import validate_pilot_for_resume

    candidate_dirs: List[Path] = []
    for base in list(pilot_keyed_dirs.get(model_key, ())) + list(pilot_global_dirs):
        if not base.exists():
            continue
        candidate_dirs.append(base)
        for sub_name in (ckpt_name, model_key, f"{model_key}_{ckpt_name}"):
            sub = base / sub_name
            if sub.is_dir():
                candidate_dirs.append(sub)
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "train_manifest.json").is_file():
                    candidate_dirs.append(child)

    seen: set[Path] = set()
    for cand in candidate_dirs:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not (resolved / "train_manifest.json").is_file():
            continue
        res = validate_pilot_for_resume(
            resolved,
            expected_cfg=expected_cfg,
            expected_data_manifest_sha256=expected_data_manifest_sha256,
            strict_config_match=False,
        )
        if res is not None:
            return resolved
    return None


def _collect_hardware_profile_safe() -> Dict[str, Any]:
    try:
        from p6_models.trainer import collect_hardware_profile

        return collect_hardware_profile()
    except Exception:
        import platform

        return {
            "os_platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_model": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "cuda_available": False,
            "gpu_name": None,
        }


def _replay_reused_train_cost(
    ledger: CostLedger,
    *,
    manifest: Mapping[str, Any],
    device_bucket: str,
    condition_label: str,
) -> None:
    """Record training spend from a reused same-track checkpoint so staged runs keep a complete ledger."""
    tm = manifest.get("training_metrics") or {}
    cfg = manifest.get("config") or {}
    wall_s = float(tm.get("wall_seconds") or 0.0)
    g_steps = int(tm.get("global_steps") or 0)
    if wall_s <= 0.0 or g_steps <= 0:
        return
    est_in = int(tm.get("est_input_tokens") or 0)
    est_tgt = int(tm.get("est_target_tokens") or 0)
    task_subset = str(cfg.get("task_subset") or "unknown")
    model_id = str(cfg.get("model_id") or "")
    regime = str(cfg.get("training_regime") or "")

    if manifest.get("pilot_resumed") and int(tm.get("pilot_steps") or 0) > 0:
        p_steps = int(tm["pilot_steps"])
        r_steps = int(tm.get("resumed_steps") or max(0, g_steps - p_steps))
        p_wall = float(tm.get("pilot_wall_seconds") or 0.0)
        r_wall = float(tm.get("resumed_wall_seconds") or max(0.0, wall_s - p_wall))
        p_frac = p_steps / max(g_steps, 1)
        p_in, p_tgt = int(round(est_in * p_frac)), int(round(est_tgt * p_frac))
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}:pilot",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                input_tokens=p_in,
                output_tokens=p_tgt,
                wall_ms=p_wall * 1000.0,
                model_calls=p_steps,
                peak_vram_allocated_mb=tm.get("peak_vram_allocated_mb"),
                peak_vram_reserved_mb=tm.get("peak_vram_reserved_mb"),
                metadata={
                    "model_id": model_id,
                    "training_regime": regime,
                    "task_subset": task_subset,
                    "pilot_segment": True,
                    "reused_checkpoint": True,
                },
            )
        )
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}:resume",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                input_tokens=max(0, est_in - p_in),
                output_tokens=max(0, est_tgt - p_tgt),
                wall_ms=r_wall * 1000.0,
                model_calls=r_steps,
                peak_vram_allocated_mb=tm.get("peak_vram_allocated_mb"),
                peak_vram_reserved_mb=tm.get("peak_vram_reserved_mb"),
                metadata={
                    "model_id": model_id,
                    "training_regime": regime,
                    "task_subset": task_subset,
                    "resumed_from_pilot": True,
                    "reused_checkpoint": True,
                },
            )
        )
    else:
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                input_tokens=est_in,
                output_tokens=est_tgt,
                wall_ms=wall_s * 1000.0,
                model_calls=g_steps,
                peak_vram_allocated_mb=tm.get("peak_vram_allocated_mb"),
                peak_vram_reserved_mb=tm.get("peak_vram_reserved_mb"),
                metadata={
                    "model_id": model_id,
                    "training_regime": regime,
                    "task_subset": task_subset,
                    "global_steps": g_steps,
                    "reused_checkpoint": True,
                },
            )
        )


def _build_shuffled_feedback_map(
    bundle: SplitBundle,
    *,
    format_name: str,
    seed: int = 405106,
) -> Dict[str, Feedback]:
    """Derangement-shuffle true executor feedback across the 70 repair samples (causal probe)."""
    samples = bundle.samples_by_task["repair"]
    fbs: List[Feedback] = []
    sids: List[str] = []
    for s in samples:
        tv = bundle.tasks_by_hash[s["task_hash"]]
        res = execute(tv, s["candidate_actions"])
        fbs.append(build_executor_feedback(res, format_name=format_name))
        sids.append(s["sample_id"])
    n = len(sids)
    perm = list(range(n))
    rng = random.Random(derive_seed(seed, "shuffled_feedback_probe", format_name))
    rng.shuffle(perm)
    for i in range(n):
        if perm[i] == i and n > 1:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return {sids[i]: fbs[perm[i]] for i in range(n)}


def evaluate_system_on_split(
    *,
    track: str,
    model_key: str,
    system_tag: str,  # "M0" | "M3"
    runner: ModelRunner,
    bundle: SplitBundle,
    pb: PromptBuilder,
    out_dir: Path,
    master_ledger: CostLedger,
    cot_style: Optional[str],
    repair_use_state: bool,
    numbered_actions: bool,
    run_k2: bool,
    run_null_ablation: bool,
    run_shuffled_fb: bool,
    run_regen: bool,
    device_bucket: str,
    seed: int = 405106,
    bootstrap_resamples: int = 2000,
) -> Dict[str, Any]:
    """Run Verify, Controlled Repair, and End-to-End panels for one system on one split."""
    assert bundle.targets_by_id is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = InitialGenCache()

    ver_manifest = bundle.samples_by_task["verify"]
    rep_manifest = bundle.samples_by_task["repair"]
    gen_manifest = bundle.samples_by_task["generate"]
    task_lookup = bundle.tasks_by_hash
    targets_by_id = bundle.targets_by_id

    fb_fmt = "state" if repair_use_state else "basic"
    s_name = "S+" if repair_use_state else "S"
    e_name = "E+" if repair_use_state else "E"
    prefix = "prac" if track == "practice" else "formal"
    run_id = f"{prefix}-{model_key}-{system_tag}-{bundle.split}"
    cond_prefix = f"{bundle.split}:{model_key}:{system_tag}"

    results: Dict[str, Any] = {
        "run_id": run_id,
        "model_key": model_key,
        "system": system_tag,
        "split": bundle.split,
        "model_id": runner.model_id,
        "checkpoint_hash": runner.checkpoint_hash,
        "config_hash": runner.config_hash,
        "cot_style": cot_style,
        "repair_use_state": repair_use_state,
        "numbered_actions": numbered_actions,
    }

    # 1. Standalone Verification panel (strictly inside forbid_online_executor)
    cfg_ver = PipelineConfig(
        condition=f"{cond_prefix}:verify",
        mode="S",
        max_repair_rounds=1,
        cot_style=cot_style,
        feedback_format=fb_fmt,
        use_state_repair_template=repair_use_state,
        numbered_actions=numbered_actions,
        device_bucket=device_bucket,
        run_id=run_id,
        split=bundle.split,
    )
    ver_preds = run_verify_panel(
        manifest_records=ver_manifest,
        task_lookup=task_lookup,
        runner=runner,
        prompt_builder=pb,
        cfg=cfg_ver,
        ledger=master_ledger,
    )
    ver_score = score_verification(
        ver_manifest,
        ver_preds,
        targets_by_id,
        cot_style=cot_style,
        task_lookup=task_lookup,
        expected_denominator=len(ver_manifest),
    )
    _write_jsonl(out_dir / "pred_verify.jsonl", ver_preds)
    results["verify"] = ver_score

    # 2. Controlled Repair panel (N=70)
    ctrl_results: Dict[str, Any] = {}
    all_case_traces: List[Dict[str, Any]] = []
    k_rounds = 2 if run_k2 else 1

    # 2a. E / E+
    cond_ctrl_e = f"{cond_prefix}:ctrl_{e_name}_k{k_rounds}"
    cfg_ctrl_e = PipelineConfig(
        condition=cond_ctrl_e,
        mode="E",
        max_repair_rounds=k_rounds,
        cot_style=cot_style,
        feedback_format=fb_fmt,
        use_state_repair_template=repair_use_state,
        numbered_actions=numbered_actions,
        device_bucket=device_bucket,
        run_id=run_id,
        split=bundle.split,
    )
    ctrl_e_preds, ctrl_e_traces = run_controlled_repair_panel(
        manifest_records=rep_manifest,
        task_lookup=task_lookup,
        runner=runner,
        prompt_builder=pb,
        cfg=cfg_ctrl_e,
        ledger=master_ledger,
        targets_by_id=targets_by_id,
    )
    for t in ctrl_e_traces:
        t["condition"] = f"ctrl_{e_name}_k{k_rounds}"
    _write_jsonl(out_dir / f"pred_ctrl_{e_name}_k{k_rounds}.jsonl", ctrl_e_preds)
    all_case_traces.extend(ctrl_e_traces)

    ctrl_e_k1_preds = [
        {**p, "final_actions": p["round1_actions"], "final_execution": None}
        for p in ctrl_e_preds
    ]
    ctrl_results[f"{e_name}_k1"] = score_controlled_repair(
        rep_manifest, ctrl_e_k1_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
    )
    if run_k2:
        ctrl_results[f"{e_name}_k2"] = score_controlled_repair(
            rep_manifest, ctrl_e_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        ctrl_results[f"{e_name}_k1_to_k2"] = compute_k1_to_k2_transitions(
            {p["sample_id"]: bool(p["round1_valid"]) for p in ctrl_e_preds},
            {p["sample_id"]: bool(p["final_execution"]["valid"]) for p in ctrl_e_preds},
            condition=e_name,
            enforce_e_zero_regression=True,
        )
        ctrl_results[f"{e_name}_r2_marginal_cost"] = extract_round2_marginal_cost(
            master_ledger, condition=cond_ctrl_e
        )

    # 2b. S / S+ (strictly inside forbid_online_executor)
    cond_ctrl_s = f"{cond_prefix}:ctrl_{s_name}_k{k_rounds}"
    cfg_ctrl_s = PipelineConfig(
        condition=cond_ctrl_s,
        mode="S",
        max_repair_rounds=k_rounds,
        cot_style=cot_style,
        feedback_format=fb_fmt,
        use_state_repair_template=repair_use_state,
        numbered_actions=numbered_actions,
        device_bucket=device_bucket,
        run_id=run_id,
        split=bundle.split,
    )
    ctrl_s_preds, ctrl_s_traces = run_controlled_repair_panel(
        manifest_records=rep_manifest,
        task_lookup=task_lookup,
        runner=runner,
        prompt_builder=pb,
        cfg=cfg_ctrl_s,
        ledger=master_ledger,
        targets_by_id=targets_by_id,
    )
    for t in ctrl_s_traces:
        t["condition"] = f"ctrl_{s_name}_k{k_rounds}"
    _write_jsonl(out_dir / f"pred_ctrl_{s_name}_k{k_rounds}.jsonl", ctrl_s_preds)
    all_case_traces.extend(ctrl_s_traces)

    def _r1_coords_fallback(pred: Mapping[str, Any]) -> bool:
        rounds = pred.get("rounds") or []
        if not rounds:
            return False
        fb = rounds[0].get("feedback")
        return bool(isinstance(fb, Mapping) and fb.get("format") == "state_null" and repair_use_state)

    ctrl_s_k1_preds = [
        {
            **p,
            "final_actions": p["round1_actions"],
            "final_execution": None,
            "coords_fallback": _r1_coords_fallback(p),
        }
        for p in ctrl_s_preds
    ]
    ctrl_results[f"{s_name}_k1"] = score_controlled_repair(
        rep_manifest, ctrl_s_k1_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
    )
    if repair_use_state:
        ctrl_results["S+_k1_fallback_diagnostics"] = compute_s_plus_fallback_diagnostics(
            ctrl_s_k1_preds, ctrl_results["S+_k1"]
        )
    if run_k2:
        ctrl_results[f"{s_name}_k2"] = score_controlled_repair(
            rep_manifest, ctrl_s_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        ctrl_results[f"{s_name}_k1_to_k2"] = compute_k1_to_k2_transitions(
            {p["sample_id"]: bool(p["round1_valid"]) for p in ctrl_s_preds},
            {p["sample_id"]: bool(p["final_execution"]["valid"]) for p in ctrl_s_preds},
            condition=s_name,
            enforce_e_zero_regression=False,
        )
        ctrl_results[f"{s_name}_r2_marginal_cost"] = extract_round2_marginal_cost(
            master_ledger, condition=cond_ctrl_s
        )

    # 2c. Same-checkpoint 15% coord-null main ablation (E+_null, K=1)
    if repair_use_state and run_null_ablation:
        cfg_null = PipelineConfig(
            condition=f"{cond_prefix}:ctrl_E+_null_k1",
            mode="E",
            max_repair_rounds=1,
            cot_style=cot_style,
            feedback_format="state_null",
            use_state_repair_template=True,
            numbered_actions=numbered_actions,
            device_bucket=device_bucket,
            run_id=run_id,
            split=bundle.split,
        )
        null_preds, _ = run_controlled_repair_panel(
            manifest_records=rep_manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_null,
            ledger=master_ledger,
            targets_by_id=targets_by_id,
        )
        _write_jsonl(out_dir / "pred_ctrl_E+_null_k1.jsonl", null_preds)
        ctrl_results["E+_null_k1"] = score_controlled_repair(
            rep_manifest, null_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        e_ok = set(ctrl_results["E+_k1"]["indices"]["success_ids"])
        n_ok = set(ctrl_results["E+_null_k1"]["indices"]["success_ids"])
        ctrl_results["E+_vs_null_paired"] = {
            "coord_rescued_count": len(e_ok - n_ok),
            "coord_regressed_count": len(n_ok - e_ok),
            "bootstrap_95ci": paired_route_bootstrap_from_scores(
                rep_manifest,
                ctrl_results["E+_k1"],
                ctrl_results["E+_null_k1"],
                n_resamples=bootstrap_resamples,
                base_seed=seed,
            ),
        }

    # 2d. Shuffled-feedback causal diagnostic (dev)
    if run_shuffled_fb:
        shuf_map = _build_shuffled_feedback_map(bundle, format_name=fb_fmt, seed=seed)
        cfg_shuf = PipelineConfig(
            condition=f"{cond_prefix}:ctrl_{e_name}_shuffled_k1",
            mode="E",
            max_repair_rounds=1,
            cot_style=cot_style,
            feedback_format=fb_fmt,
            use_state_repair_template=repair_use_state,
            numbered_actions=numbered_actions,
            device_bucket=device_bucket,
            run_id=run_id,
            split=bundle.split,
        )
        shuf_preds, _ = run_controlled_repair_panel(
            manifest_records=rep_manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_shuf,
            ledger=master_ledger,
            feedback_overrides_by_id=shuf_map,
        )
        _write_jsonl(out_dir / f"pred_ctrl_{e_name}_shuffled_k1.jsonl", shuf_preds)
        ctrl_results[f"{e_name}_shuffled_k1"] = score_controlled_repair(
            rep_manifest, shuf_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        ctrl_results[f"{e_name}_vs_shuffled_bootstrap_95ci"] = paired_route_bootstrap_from_scores(
            rep_manifest,
            ctrl_results[f"{e_name}_k1"],
            ctrl_results[f"{e_name}_shuffled_k1"],
            n_resamples=bootstrap_resamples,
            base_seed=seed,
        )

    # 2e. regen_reference (C2)
    if run_regen:
        cfg_regen = PipelineConfig(
            condition=f"{cond_prefix}:regen_reference",
            mode="regen_reference",
            max_repair_rounds=0,
            device_bucket=device_bucket,
            run_id=run_id,
            split=bundle.split,
        )
        regen_preds, _ = run_controlled_repair_panel(
            manifest_records=rep_manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_regen,
            ledger=master_ledger,
        )
        _write_jsonl(out_dir / "pred_ctrl_regen_reference.jsonl", regen_preds)
        ctrl_results["regen_reference"] = score_controlled_repair(
            rep_manifest, regen_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )

    results["controlled_repair"] = ctrl_results

    # 3. End-to-End panel (N=60, strictly shared InitialGenCache!)
    e2e_results: Dict[str, Any] = {}
    cfg_g = PipelineConfig(
        condition=f"{cond_prefix}:G",
        mode="G",
        max_repair_rounds=0,
        device_bucket=device_bucket,
        run_id=run_id,
        split=bundle.split,
    )
    g_preds, _ = run_end_to_end_panel(
        manifest_records=gen_manifest,
        task_lookup=task_lookup,
        runner=runner,
        prompt_builder=pb,
        cfg=cfg_g,
        ledger=master_ledger,
        initial_cache=cache,
        targets_by_id=targets_by_id,
    )
    _write_jsonl(out_dir / "pred_e2e_G.jsonl", g_preds)
    init_execs = {p["sample_id"]: p["final_execution"] for p in g_preds}
    e2e_results["G"] = score_end_to_end(
        gen_manifest,
        g_preds,
        targets_by_id,
        initial_executions_by_id=init_execs,
        task_lookup=task_lookup,
        expected_denominator=len(gen_manifest),
    )

    for branch_mode, branch_name in (("S", s_name), ("E", e_name)):
        cond_e2e_br = f"{cond_prefix}:{branch_name}_k{k_rounds}"
        cfg_br = PipelineConfig(
            condition=cond_e2e_br,
            mode=branch_mode,
            max_repair_rounds=k_rounds,
            cot_style=cot_style,
            feedback_format=fb_fmt,
            use_state_repair_template=repair_use_state,
            numbered_actions=numbered_actions,
            device_bucket=device_bucket,
            run_id=run_id,
            split=bundle.split,
        )
        br_preds, br_traces = run_end_to_end_panel(
            manifest_records=gen_manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_br,
            ledger=master_ledger,
            initial_cache=cache,
            targets_by_id=targets_by_id,
        )
        for t in br_traces:
            t["condition"] = f"{branch_name}_k{k_rounds}"
        _write_jsonl(out_dir / f"pred_e2e_{branch_name}_k{k_rounds}.jsonl", br_preds)
        all_case_traces.extend(br_traces)

        br_k1_preds = [
            {
                **p,
                "final_actions": p.get("round1_actions", p.get("final_actions")),
                "final_execution": None,
            }
            for p in br_preds
        ]
        e2e_results[f"{branch_name}_k1"] = score_end_to_end(
            gen_manifest,
            br_k1_preds,
            targets_by_id,
            initial_executions_by_id=init_execs,
            task_lookup=task_lookup,
            expected_denominator=len(gen_manifest),
        )
        if branch_mode == "S" and repair_use_state:
            e2e_results["S+_k1_fallback_diagnostics"] = compute_s_plus_fallback_diagnostics(
                br_k1_preds, e2e_results["S+_k1"]
            )
        if run_k2:
            e2e_results[f"{branch_name}_k2"] = score_end_to_end(
                gen_manifest,
                br_preds,
                targets_by_id,
                initial_executions_by_id=init_execs,
                task_lookup=task_lookup,
                expected_denominator=len(gen_manifest),
            )
            e2e_results[f"{branch_name}_k1_to_k2"] = compute_k1_to_k2_transitions(
                {p["sample_id"]: bool(p["round1_valid"]) for p in br_preds},
                {
                    p["sample_id"]: bool(
                        p["final_execution"] is not None and p["final_execution"]["valid"]
                    )
                    for p in br_preds
                },
                condition=branch_name,
                enforce_e_zero_regression=(branch_mode == "E"),
            )
            e2e_results[f"{branch_name}_r2_marginal_cost"] = extract_round2_marginal_cost(
                master_ledger, condition=cond_e2e_br
            )

    results["end_to_end"] = e2e_results

    gen_sr = float(e2e_results["G"]["success_rate"] or 0.0)
    ver_f1 = float(ver_score["macro_f1"] or 0.0)
    rep_e_sr = float(ctrl_results[f"{e_name}_k1"]["success_rate"] or 0.0)
    results["composite_dev_score"] = round((gen_sr + ver_f1 + rep_e_sr) / 3.0, 6)

    _write_jsonl(out_dir / "case_traces.jsonl", all_case_traces)
    _write_json(out_dir / "metrics.json", results)
    return {
        "metrics": results,
        "ver_preds": ver_preds,
        "case_traces": all_case_traces,
    }


def _default_hf_trainer(
    cfg: Any,
    dataset_dir: Path,
    output_dir: Path,
    prompt_builder: PromptBuilder,
    ledger: CostLedger,
    *,
    resume_from_pilot_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    from p6_models.trainer import train_seq2seq_model

    return train_seq2seq_model(
        cfg,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        prompt_builder=prompt_builder,
        ledger=ledger,
        resume_from_pilot_dir=resume_from_pilot_dir,
    )


def _default_hf_runner_factory(
    ckpt_spec: str | Mapping[str, str],
    base_model_id: str,
    max_input_tokens: int,
) -> ModelRunner:
    import torch
    from p6_models.hf_runner import DecodingConfig, HFModelRunner

    use_cuda = torch.cuda.is_available()
    dtype_str = "bfloat16" if (use_cuda and torch.cuda.is_bf16_supported()) else "float32"
    dec = DecodingConfig(
        do_sample=False,
        num_beams=1,
        max_input_tokens=max_input_tokens,
        constrained_decoding=False,
        dtype=dtype_str,
    )
    if isinstance(ckpt_spec, Mapping):
        return HFModelRunner.from_task_checkpoints(
            ckpt_spec, base_model_id=base_model_id, decoding=dec
        )
    return HFModelRunner.from_pretrained(ckpt_spec, base_model_id=base_model_id, decoding=dec)


def _release_runner(runner: Any) -> None:
    rel = getattr(runner, "release_cuda_memory", None)
    if callable(rel):
        rel()


def run_formal_experiment(
    *,
    track: str,
    dataset_dir: Path | str,
    output_dir: Path | str,
    baseline_specs: Sequence[BaselineModelSpec],
    epochs: float = 3.0,
    batch_size: int = 4,
    grad_accum: int = 1,
    grad_checkpointing: bool = False,
    cot_style: str = "indexed",
    numbered_actions: bool = True,
    seed: int = 405106,
    bootstrap_resamples: int = 2000,
    max_input_tokens: int = 384,
    reuse_checkpoints_dirs: Sequence[str] = (),
    pilot_resume_dirs: Sequence[str] = (),
    stop_after: str = "all",
    device_bucket: Optional[str] = None,
    trainer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    runner_factory: Optional[Callable[[str | Mapping[str, str], str, int], ModelRunner]] = None,
) -> Dict[str, Any]:
    """Execute the closed-loop v2.2 experiment pipeline (a)–(e) with optional stage gates."""
    if track not in ("practice", "formal"):
        raise ContractError(f"Invalid --track {track!r}; expected 'practice' or 'formal'.")
    if epochs <= 0 or epochs > 3.0:
        raise ContractError(f"v2.2 hard epoch cap violated: epochs={epochs} > 3.0")
    if stop_after not in ("phase_a", "phase_b", "all"):
        raise ContractError(f"Invalid --stop-after {stop_after!r}; expected 'phase_a', 'phase_b', or 'all'.")

    ds_root = Path(dataset_dir)
    manifest_path = ds_root / "data_manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"Missing data_manifest.json in {ds_root}")
    data_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data_manifest.get("track") != track:
        raise ContractError(
            f"Track isolation violation: --track={track!r} != dataset track={data_manifest.get('track')!r}"
        )
    data_manifest_sha = file_sha256(manifest_path)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pb = PromptBuilder()
    master_ledger = CostLedger()
    hardware_profile = _collect_hardware_profile_safe()

    if device_bucket is None:
        use_cuda = bool(hardware_profile.get("cuda_available"))
        if not use_cuda:
            device_bucket = "cpu"
        else:
            device_bucket = "gpu_4060ti_practice" if track == "practice" else "gpu_4060ti_formal"

    do_train = trainer_fn or _default_hf_trainer
    make_runner = runner_factory or _default_hf_runner_factory
    reuse_global, reuse_keyed = parse_reuse_dirs(reuse_checkpoints_dirs)
    pilot_global, pilot_keyed = parse_reuse_dirs(pilot_resume_dirs)

    # IMPORTANT: Load ONLY dev during Phase A & B (test splits remain strictly sealed!)
    dev_bundle = load_split_bundle(ds_root, "dev", include_private_targets=True)
    assert dev_bundle.targets_by_id is not None

    train_records: Dict[str, Dict[str, Any]] = {}

    def _train_or_reuse(
        spec: BaselineModelSpec,
        ckpt_name: str,
        *,
        training_regime: str,
        task_subset: str,
        verify_cot_style: Optional[str],
        repair_use_state: bool,
        num_actions: bool,
        condition_label: str,
    ) -> Tuple[str, Dict[str, Any], bool]:
        found = find_reusable_checkpoint(
            output_root=out_root,
            reuse_global_dirs=reuse_global,
            reuse_keyed_dirs=reuse_keyed,
            model_key=spec.model_key,
            ckpt_name=ckpt_name,
            expected_track=track,
            expected_data_manifest_sha256=data_manifest_sha,
            expected_model_id=spec.model_id,
            expected_training_regime=training_regime,
            expected_task_subset=task_subset,
            expected_verify_cot_style=verify_cot_style,
            expected_repair_use_state=repair_use_state,
            expected_numbered_actions=num_actions,
            expected_seed=seed,
        )
        key = f"{spec.model_key}/{ckpt_name}"
        if found is not None:
            ckpt_dir, m = found
            _replay_reused_train_cost(
                master_ledger,
                manifest=m,
                device_bucket=device_bucket,
                condition_label=f"{spec.model_key}:{condition_label}",
            )
            train_records[key] = {
                "reused": True,
                "pilot_resumed": bool(m.get("pilot_resumed", False)),
                "pilot_source_dir": m.get("pilot_source_dir"),
                "checkpoint_dir": str(ckpt_dir),
                "checkpoint_hash": m.get("checkpoint_hash"),
                "model_info": m.get("model_info", {}),
                "training_metrics": m.get("training_metrics", {}),
            }
            return str(ckpt_dir), m, True

        from p6_models.trainer import TrainConfig

        cfg = TrainConfig(
            model_id=spec.model_id,
            training_regime=training_regime,
            task_subset=task_subset,
            verify_cot_style=verify_cot_style,
            repair_use_state=repair_use_state,
            numbered_actions=num_actions,
            coord_null_ratio=0.15,
            coord_null_seed=seed,
            num_train_epochs=epochs,
            learning_rate=spec.learning_rate,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            max_input_tokens=max_input_tokens,
            gradient_checkpointing=grad_checkpointing,
            seed=seed,
            track=track,
            condition_label=f"{spec.model_key}:{condition_label}",
        )
        pilot_dir: Optional[Path] = None
        if pilot_global or pilot_keyed:
            pilot_dir = find_resumable_pilot(
                pilot_global_dirs=pilot_global,
                pilot_keyed_dirs=pilot_keyed,
                model_key=spec.model_key,
                ckpt_name=ckpt_name,
                expected_cfg=cfg,
                expected_data_manifest_sha256=data_manifest_sha,
            )

        cdir = out_root / "checkpoints" / spec.model_key / ckpt_name
        if pilot_dir is not None:
            print(
                f"  -> [Option A Pilot Resume] Continuing {key} from resumable pilot: {pilot_dir}",
                flush=True,
            )
            m = do_train(cfg, ds_root, cdir, pb, master_ledger, resume_from_pilot_dir=pilot_dir)
        else:
            m = do_train(cfg, ds_root, cdir, pb, master_ledger)
        train_records[key] = {
            "reused": False,
            "pilot_resumed": bool(m.get("pilot_resumed", False)),
            "pilot_source_dir": m.get("pilot_source_dir"),
            "checkpoint_dir": str(m["checkpoint_dir"]),
            "checkpoint_hash": m.get("checkpoint_hash"),
            "model_info": m.get("model_info", {}),
            "training_metrics": m.get("training_metrics", {}),
        }
        return str(m["checkpoint_dir"]), m, False

    # =========================================================================
    # PHASE A: Three Baselines (M0) on dev -> Automatic Primary Selection
    # =========================================================================
    spec_by_key = {s.model_key: s for s in baseline_specs}
    m0_ckpts_by_key: Dict[str, Dict[str, str]] = {}
    m0_train_stats_by_key: Dict[str, Dict[str, Any]] = {}
    m0_dev_eval_by_key: Dict[str, Dict[str, Any]] = {}
    selection_candidates: List[Dict[str, Any]] = []

    for spec in baseline_specs:
        print(f"=== [Phase A] Baseline M0 ({spec.model_key}: {spec.model_id}) ===", flush=True)
        cg, mg, _ = _train_or_reuse(
            spec,
            "pt_generate",
            training_regime="per_task",
            task_subset="generate",
            verify_cot_style=None,
            repair_use_state=False,
            num_actions=numbered_actions,
            condition_label="pt_generate",
        )
        cv, mv, _ = _train_or_reuse(
            spec,
            "pt_verify_direct",
            training_regime="per_task",
            task_subset="verify",
            verify_cot_style=None,
            repair_use_state=False,
            num_actions=numbered_actions,
            condition_label="pt_verify_direct",
        )
        cr, mr, _ = _train_or_reuse(
            spec,
            "pt_repair_basic",
            training_regime="per_task",
            task_subset="repair",
            verify_cot_style=None,
            repair_use_state=False,
            num_actions=numbered_actions,
            condition_label="pt_repair_basic",
        )
        m0_ckpts_by_key[spec.model_key] = {"generate": cg, "verify": cv, "repair": cr}

        n_params = int(mg.get("model_info", {}).get("n_params", 0))
        tot_wall = sum(float(m.get("training_metrics", {}).get("wall_seconds", 0.0)) for m in (mg, mv, mr))
        allocs = [
            m.get("training_metrics", {}).get("peak_vram_allocated_mb")
            for m in (mg, mv, mr)
            if m.get("training_metrics", {}).get("peak_vram_allocated_mb") is not None
        ]
        resvs = [
            m.get("training_metrics", {}).get("peak_vram_reserved_mb")
            for m in (mg, mv, mr)
            if m.get("training_metrics", {}).get("peak_vram_reserved_mb") is not None
        ]
        m0_train_stats_by_key[spec.model_key] = {
            "n_params": n_params,
            "train_wall_seconds": round(tot_wall, 3),
            "train_peak_vram_allocated_mb": max(allocs) if allocs else None,
            "train_peak_vram_reserved_mb": max(resvs) if resvs else None,
        }

        runner_m0 = make_runner(m0_ckpts_by_key[spec.model_key], spec.model_id, max_input_tokens)
        try:
            dev_res = evaluate_system_on_split(
                track=track,
                model_key=spec.model_key,
                system_tag="M0",
                runner=runner_m0,
                bundle=dev_bundle,
                pb=pb,
                out_dir=out_root / "eval" / spec.model_key / "M0" / "dev",
                master_ledger=master_ledger,
                cot_style=None,
                repair_use_state=False,
                numbered_actions=numbered_actions,
                run_k2=True,
                run_null_ablation=False,
                run_shuffled_fb=True,
                run_regen=True,
                device_bucket=device_bucket,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
        finally:
            _release_runner(runner_m0)

        m0_dev_eval_by_key[spec.model_key] = dev_res
        dm = dev_res["metrics"]
        selection_candidates.append(
            {
                "model_key": spec.model_key,
                "model_id": spec.model_id,
                "learning_rate": spec.learning_rate,
                "n_params": n_params,
                "dev_run_id": dm["run_id"],
                "checkpoint_hash": dm["checkpoint_hash"],
                "config_hash": dm["config_hash"],
                "gen_sr": float(dm["end_to_end"]["G"]["success_rate"] or 0.0),
                "verify_macro_f1": float(dm["verify"]["macro_f1"] or 0.0),
                "ctrl_repair_e_sr": float(dm["controlled_repair"]["E_k1"]["success_rate"] or 0.0),
                **m0_train_stats_by_key[spec.model_key],
            }
        )

    # Freeze Primary Selection BEFORE touching test_id / test_ood!
    primary_selection = select_primary_baseline(
        selection_candidates,
        track=track,
        dataset_version=dev_bundle.dataset_version,
        data_manifest_sha256=data_manifest_sha,
        sealed_test_not_yet_loaded=True,
    )
    _write_json(out_root / "primary_selection.json", primary_selection)
    primary_key = primary_selection["selected_model_key"]
    primary_spec = spec_by_key[primary_key]
    print(
        f"=== [Phase A LOCKED] Primary Model: {primary_key} ({primary_spec.model_id}) "
        f"Score_dev={primary_selection['selected_score_dev']:.4f} ===",
        flush=True,
    )

    if stop_after == "phase_a":
        master_ledger.write_jsonl(out_root / "cost_ledger_phase_a.jsonl")
        phase_a_summary: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "stage_gate": "phase_a",
            "sealed_test_not_yet_loaded": True,
            "next_stage": "phase_b",
            "metadata": {
                "track": track,
                "dataset_version": dev_bundle.dataset_version,
                "data_manifest_sha256": data_manifest_sha,
                "prompt_template_bundle_hash": pb.template_bundle_hash,
                "git_commit": _git_commit_or_none(),
                "seed": seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "cot_style": cot_style,
                "numbered_actions": numbered_actions,
                "device_bucket": device_bucket,
                "hardware_profile": hardware_profile,
            },
            "primary_selection": primary_selection,
            "baselines_dev": {k: v["metrics"] for k, v in m0_dev_eval_by_key.items()},
            "checkpoints": train_records,
            "cost_ledger_summary": master_ledger.summarize(),
        }
        _write_json(out_root / "phase_a_summary.json", phase_a_summary)
        print(
            f"=== [STAGE GATE: phase_a PAUSED] Review {out_root}/phase_a_summary.json & "
            f"{out_root}/primary_selection.json before proceeding to --stop-after phase_b ===",
            flush=True,
        )
        return phase_a_summary

    # =========================================================================
    # PHASE B: Primary Model M3 + Dev Ablations (Tier-1 #3, Zero-shot dev)
    # =========================================================================
    print(f"=== [Phase B] Primary Model M3 & Dev Diagnostics ({primary_key}) ===", flush=True)
    ckpt_m3, _, _ = _train_or_reuse(
        primary_spec,
        f"M3_multitask_stcot_{cot_style}",
        training_regime="multitask",
        task_subset="all",
        verify_cot_style=cot_style,
        repair_use_state=True,
        num_actions=numbered_actions,
        condition_label="M3",
    )

    runner_m3 = make_runner(ckpt_m3, primary_spec.model_id, max_input_tokens)
    try:
        m3_dev_res = evaluate_system_on_split(
            track=track,
            model_key=primary_key,
            system_tag="M3",
            runner=runner_m3,
            bundle=dev_bundle,
            pb=pb,
            out_dir=out_root / "eval" / primary_key / "M3" / "dev",
            master_ledger=master_ledger,
            cot_style=cot_style,
            repair_use_state=True,
            numbered_actions=numbered_actions,
            run_k2=True,
            run_null_ablation=True,
            run_shuffled_fb=True,
            run_regen=True,
            device_bucket=device_bucket,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
        )
    finally:
        _release_runner(runner_m3)

    # Tier-1 #3: Controlled dev candidate-action numbering ablation (numbered vs plain)
    print(f"=== [Phase B] Tier-1 #3 Dev Numbering Ablation ({primary_key}) ===", flush=True)
    ckpt_v_num, _, _ = _train_or_reuse(
        primary_spec,
        f"pt_verify_stcot_{cot_style}",
        training_regime="per_task",
        task_subset="verify",
        verify_cot_style=cot_style,
        repair_use_state=False,
        num_actions=True,
        condition_label=f"pt_verify_stcot_{cot_style}",
    )
    ckpt_v_plain, _, _ = _train_or_reuse(
        primary_spec,
        f"pt_verify_stcot_{cot_style}_plain",
        training_regime="per_task",
        task_subset="verify",
        verify_cot_style=cot_style,
        repair_use_state=False,
        num_actions=False,
        condition_label=f"pt_verify_stcot_{cot_style}_plain",
    )
    tier1_3_results: Dict[str, Any] = {}
    ver_preds_num_plain: Dict[str, List[Dict[str, Any]]] = {}
    for variant, vckpt, vnum in (
        ("numbered", ckpt_v_num, True),
        ("plain", ckpt_v_plain, False),
    ):
        r_v = make_runner(vckpt, primary_spec.model_id, max_input_tokens)
        try:
            cond_name = f"dev:{primary_key}:tier1_3_verify_{variant}"
            cfg_v = PipelineConfig(
                condition=cond_name,
                mode="S",
                max_repair_rounds=1,
                cot_style=cot_style,
                feedback_format="state",
                use_state_repair_template=True,
                numbered_actions=vnum,
                device_bucket=device_bucket,
                run_id=f"{track}-{primary_key}-tier1_3-{variant}-dev",
                split="dev",
            )
            preds_v = run_verify_panel(
                manifest_records=dev_bundle.samples_by_task["verify"],
                task_lookup=dev_bundle.tasks_by_hash,
                runner=r_v,
                prompt_builder=pb,
                cfg=cfg_v,
                ledger=master_ledger,
            )
            ver_preds_num_plain[variant] = preds_v
            _write_jsonl(
                out_root / "eval" / primary_key / "tier1_3_numbering" / f"pred_verify_{variant}.jsonl",
                preds_v,
            )
            sc_v = score_verification(
                dev_bundle.samples_by_task["verify"],
                preds_v,
                dev_bundle.targets_by_id,
                cot_style=cot_style,
                task_lookup=dev_bundle.tasks_by_hash,
                expected_denominator=len(dev_bundle.samples_by_task["verify"]),
            )
            timing_v = compute_verify_timing_breakdown(
                dev_bundle.samples_by_task["verify"],
                preds_v,
                dev_bundle.targets_by_id,
                cot_style=cot_style,
                task_lookup=dev_bundle.tasks_by_hash,
            )
            c_spend = master_ledger.summarize()["by_condition"][cond_name]["actual_spend"]
            n_calls = max(c_spend["model_calls"], 1)
            tier1_3_results[variant] = {
                "numbered_actions": vnum,
                "score": sc_v,
                "invalid_timing": timing_v,
                "mean_input_tokens": round(c_spend["input_tokens"] / n_calls, 2),
                "mean_output_tokens": round(c_spend["output_tokens"] / n_calls, 2),
                "total_input_tokens": c_spend["input_tokens"],
                "total_output_tokens": c_spend["output_tokens"],
                "wall_seconds": round(c_spend["wall_seconds"], 3),
            }
        finally:
            _release_runner(r_v)

    # Paired bootstrap for Tier-1 #3 (numbered vs plain)
    g_n, p_n, loc_n = _extract_verify_classes_by_id(
        dev_bundle.samples_by_task["verify"],
        ver_preds_num_plain["numbered"],
        dev_bundle.targets_by_id,
        cot_style=cot_style,
        task_lookup=dev_bundle.tasks_by_hash,
    )
    _, p_p, loc_p = _extract_verify_classes_by_id(
        dev_bundle.samples_by_task["verify"],
        ver_preds_num_plain["plain"],
        dev_bundle.targets_by_id,
        cot_style=cot_style,
        task_lookup=dev_bundle.tasks_by_hash,
    )
    ver_env_dev = {r["sample_id"]: r["env_hash"] for r in dev_bundle.samples_by_task["verify"]}
    tier1_3_results["bootstrap_macro_f1_95ci"] = paired_cluster_bootstrap_macro_f1_ci(
        g_n, p_n, p_p, ver_env_dev, n_resamples=bootstrap_resamples, base_seed=seed
    )
    tier1_3_results["bootstrap_loc_acc_95ci"] = paired_cluster_bootstrap_ci(
        loc_n, loc_p, ver_env_dev, n_resamples=bootstrap_resamples, base_seed=seed
    )

    # Tier-1 #4 (dev portion): Zero-shot Prompting reference on dev before unsealing test splits
    print(f"=== [Phase B] Tier-1 #4 Zero-Shot Reference on dev ({primary_spec.model_id}) ===", flush=True)
    zero_shot_reference: Dict[str, Any] = {}
    zs_dev_runner = make_runner(primary_spec.model_id, primary_spec.model_id, max_input_tokens)
    try:
        zs_cache_dev = InitialGenCache()
        zs_cfg_dev = PipelineConfig(
            condition=f"dev:{primary_key}:zero_shot_G",
            mode="G",
            max_repair_rounds=0,
            device_bucket=device_bucket,
            run_id=f"{track}-{primary_key}-zeroshot-dev",
            split="dev",
        )
        zs_preds_dev, _ = run_end_to_end_panel(
            manifest_records=dev_bundle.samples_by_task["generate"],
            task_lookup=dev_bundle.tasks_by_hash,
            runner=zs_dev_runner,
            prompt_builder=pb,
            cfg=zs_cfg_dev,
            ledger=master_ledger,
            initial_cache=zs_cache_dev,
            targets_by_id=dev_bundle.targets_by_id,
        )
        _write_jsonl(out_root / "eval" / primary_key / "zero_shot" / "pred_G_dev.jsonl", zs_preds_dev)
        zero_shot_reference["dev"] = score_routes(
            dev_bundle.samples_by_task["generate"],
            zs_preds_dev,
            dev_bundle.targets_by_id,
            task_lookup=dev_bundle.tasks_by_hash,
            panel_name="zero_shot_generate_dev",
            expected_denominator=len(dev_bundle.samples_by_task["generate"]),
        )
    finally:
        _release_runner(zs_dev_runner)

    if stop_after == "phase_b":
        master_ledger.write_jsonl(out_root / "cost_ledger_phase_b.jsonl")
        m0_dev_m = m0_dev_eval_by_key[primary_key]["metrics"]
        m3_dev_m = m3_dev_res["metrics"]
        s_plus_fb_dev = m3_dev_m["controlled_repair"].get("S+_k1_fallback_diagnostics")
        phase_b_summary: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "stage_gate": "phase_b",
            "sealed_test_not_yet_loaded": True,
            "next_stage": "all (one-shot unseal test_id & test_ood)",
            "metadata": {
                "track": track,
                "dataset_version": dev_bundle.dataset_version,
                "data_manifest_sha256": data_manifest_sha,
                "prompt_template_bundle_hash": pb.template_bundle_hash,
                "git_commit": _git_commit_or_none(),
                "seed": seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "cot_style": cot_style,
                "numbered_actions": numbered_actions,
                "device_bucket": device_bucket,
                "hardware_profile": hardware_profile,
            },
            "primary_selection": primary_selection,
            "primary_dev_comparison": {"M0": m0_dev_m, "M3": m3_dev_m},
            "s_plus_fallback_dev": s_plus_fb_dev,
            "tier1_3_dev_numbering_ablation": tier1_3_results,
            "zero_shot_dev": zero_shot_reference["dev"],
            "checkpoints": train_records,
            "cost_ledger_summary": master_ledger.summarize(),
        }
        _write_json(out_root / "phase_b_summary.json", phase_b_summary)
        print(
            f"=== [STAGE GATE: phase_b PAUSED] Review {out_root}/phase_b_summary.json before "
            f"unsealing test_id & test_ood with --stop-after all ===",
            flush=True,
        )
        return phase_b_summary

    # =========================================================================
    # PHASE C: One-Shot Test Unsealing (`test_id` and `test_ood`)
    # =========================================================================
    print("=== [Phase C] Unsealing test_id and test_ood (one-shot evaluation) ===", flush=True)
    test_id_bundle = load_split_bundle(ds_root, "test_id", include_private_targets=True)
    test_ood_bundle = load_split_bundle(ds_root, "test_ood", include_private_targets=True)
    assert test_id_bundle.targets_by_id is not None and test_ood_bundle.targets_by_id is not None

    bundles_by_split: Dict[str, SplitBundle] = {
        "dev": dev_bundle,
        "test_id": test_id_bundle,
        "test_ood": test_ood_bundle,
    }

    # Tier-1 #4 (test_id & test_ood): Zero-shot Prompting reference on frozen primary model
    print(f"=== [Phase C] Tier-1 #4 Zero-Shot Reference on test splits ({primary_spec.model_id}) ===", flush=True)
    zs_runner = make_runner(primary_spec.model_id, primary_spec.model_id, max_input_tokens)
    try:
        for sp in ("test_id", "test_ood"):
            b = bundles_by_split[sp]
            assert b.targets_by_id is not None
            zs_cache = InitialGenCache()
            zs_cfg = PipelineConfig(
                condition=f"{sp}:{primary_key}:zero_shot_G",
                mode="G",
                max_repair_rounds=0,
                device_bucket=device_bucket,
                run_id=f"{track}-{primary_key}-zeroshot-{sp}",
                split=sp,
            )
            zs_preds, _ = run_end_to_end_panel(
                manifest_records=b.samples_by_task["generate"],
                task_lookup=b.tasks_by_hash,
                runner=zs_runner,
                prompt_builder=pb,
                cfg=zs_cfg,
                ledger=master_ledger,
                initial_cache=zs_cache,
                targets_by_id=b.targets_by_id,
            )
            _write_jsonl(out_root / "eval" / primary_key / "zero_shot" / f"pred_G_{sp}.jsonl", zs_preds)
            zero_shot_reference[sp] = score_routes(
                b.samples_by_task["generate"],
                zs_preds,
                b.targets_by_id,
                task_lookup=b.tasks_by_hash,
                panel_name=f"zero_shot_generate_{sp}",
                expected_denominator=len(b.samples_by_task["generate"]),
            )
    finally:
        _release_runner(zs_runner)

    # Evaluate all 3 baselines (M0) on test_id (for 3-baseline Pareto table),
    # and evaluate frozen primary model's M0 & M3 on BOTH test_id and test_ood!
    m0_test_id_eval_by_key: Dict[str, Dict[str, Any]] = {}
    primary_eval: Dict[str, Dict[str, Dict[str, Any]]] = {
        "dev": {"M0": m0_dev_eval_by_key[primary_key], "M3": m3_dev_res},
        "test_id": {},
        "test_ood": {},
    }

    for spec in baseline_specs:
        is_primary = spec.model_key == primary_key
        runner_m0 = make_runner(m0_ckpts_by_key[spec.model_key], spec.model_id, max_input_tokens)
        try:
            tid_res = evaluate_system_on_split(
                track=track,
                model_key=spec.model_key,
                system_tag="M0",
                runner=runner_m0,
                bundle=test_id_bundle,
                pb=pb,
                out_dir=out_root / "eval" / spec.model_key / "M0" / "test_id",
                master_ledger=master_ledger,
                cot_style=None,
                repair_use_state=False,
                numbered_actions=numbered_actions,
                run_k2=is_primary,
                run_null_ablation=False,
                run_shuffled_fb=False,
                run_regen=is_primary,
                device_bucket=device_bucket,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
            m0_test_id_eval_by_key[spec.model_key] = tid_res
            if is_primary:
                primary_eval["test_id"]["M0"] = tid_res
                tood_res = evaluate_system_on_split(
                    track=track,
                    model_key=spec.model_key,
                    system_tag="M0",
                    runner=runner_m0,
                    bundle=test_ood_bundle,
                    pb=pb,
                    out_dir=out_root / "eval" / spec.model_key / "M0" / "test_ood",
                    master_ledger=master_ledger,
                    cot_style=None,
                    repair_use_state=False,
                    numbered_actions=numbered_actions,
                    run_k2=True,
                    run_null_ablation=False,
                    run_shuffled_fb=False,
                    run_regen=True,
                    device_bucket=device_bucket,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                )
                primary_eval["test_ood"]["M0"] = tood_res
        finally:
            _release_runner(runner_m0)

    # Primary M3 on test_id and test_ood
    runner_m3_test = make_runner(ckpt_m3, primary_spec.model_id, max_input_tokens)
    try:
        for sp in ("test_id", "test_ood"):
            primary_eval[sp]["M3"] = evaluate_system_on_split(
                track=track,
                model_key=primary_key,
                system_tag="M3",
                runner=runner_m3_test,
                bundle=bundles_by_split[sp],
                pb=pb,
                out_dir=out_root / "eval" / primary_key / "M3" / sp,
                master_ledger=master_ledger,
                cot_style=cot_style,
                repair_use_state=True,
                numbered_actions=numbered_actions,
                run_k2=True,
                run_null_ablation=True,
                run_shuffled_fb=False,
                run_regen=True,
                device_bucket=device_bucket,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
    finally:
        _release_runner(runner_m3_test)

    # =========================================================================
    # PHASE D: Tier-1 #1/#2 Aggregations, OOD Stratification & Report Exports
    # =========================================================================
    print("=== [Phase D] Computing Paired CIs, Pareto Frontier, Case Studies & Exporting Reports ===", flush=True)

    # 1. Three-baseline Pareto table
    pareto_rows: List[Dict[str, Any]] = []
    for cand in primary_selection["candidates"]:
        mk = cand["model_key"]
        tid_m = m0_test_id_eval_by_key[mk]["metrics"]
        pareto_rows.append(
            {
                "model_key": mk,
                "model_id": cand["model_id"],
                "n_params": cand["n_params"],
                "learning_rate": cand["learning_rate"],
                "train_wall_seconds": cand["train_wall_seconds"],
                "train_peak_vram_allocated_mb": cand["train_peak_vram_allocated_mb"],
                "train_peak_vram_reserved_mb": cand["train_peak_vram_reserved_mb"],
                "dev_gen_sr": cand["gen_sr"],
                "dev_verify_macro_f1": cand["verify_macro_f1"],
                "dev_ctrl_repair_e_sr": cand["ctrl_repair_e_sr"],
                "score_dev": cand["score_dev"],
                "test_id_gen_sr": float(tid_m["end_to_end"]["G"]["success_rate"] or 0.0),
                "test_id_verify_macro_f1": float(tid_m["verify"]["macro_f1"] or 0.0),
                "test_id_ctrl_repair_e_sr": float(tid_m["controlled_repair"]["E_k1"]["success_rate"] or 0.0),
                "test_id_e2e_e_sr": float(tid_m["end_to_end"]["E_k1"]["success_rate"] or 0.0),
            }
        )
    pareto_time_flags = compute_pareto_frontier(
        pareto_rows, quality_key="score_dev", cost_key="train_wall_seconds"
    )
    pareto_param_flags = compute_pareto_frontier(
        pareto_rows, quality_key="score_dev", cost_key="n_params"
    )
    for row in pareto_rows:
        row["pareto_non_dominated_time"] = pareto_time_flags[row["model_key"]]
        row["pareto_non_dominated_params"] = pareto_param_flags[row["model_key"]]

    # 2. Paired env_hash-clustered Bootstrap 95% CIs across all core diffs
    paired_bootstrap_95ci: Dict[str, Dict[str, Any]] = {}
    for sp in ("dev", "test_id", "test_ood"):
        b = bundles_by_split[sp]
        assert b.targets_by_id is not None
        m0 = primary_eval[sp]["M0"]["metrics"]
        m3 = primary_eval[sp]["M3"]["metrics"]
        gen_m = b.samples_by_task["generate"]
        ver_m = b.samples_by_task["verify"]
        rep_m = b.samples_by_task["repair"]

        g_ver, p_m3_ver, loc_m3 = _extract_verify_classes_by_id(
            ver_m,
            primary_eval[sp]["M3"]["ver_preds"],
            b.targets_by_id,
            cot_style=cot_style,
            task_lookup=b.tasks_by_hash,
        )
        _, p_m0_ver, loc_m0 = _extract_verify_classes_by_id(
            ver_m,
            primary_eval[sp]["M0"]["ver_preds"],
            b.targets_by_id,
            cot_style=None,
            task_lookup=b.tasks_by_hash,
        )
        ver_env_map = {r["sample_id"]: r["env_hash"] for r in ver_m}

        paired_bootstrap_95ci[sp] = {
            "M3_vs_M0__e2e_G": paired_route_bootstrap_from_scores(
                gen_m, m3["end_to_end"]["G"], m0["end_to_end"]["G"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__verify_macro_f1": paired_cluster_bootstrap_macro_f1_ci(
                g_ver, p_m3_ver, p_m0_ver, ver_env_map,
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__verify_loc_acc": paired_cluster_bootstrap_ci(
                loc_m3, loc_m0, ver_env_map,
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__ctrl_E": paired_route_bootstrap_from_scores(
                rep_m, m3["controlled_repair"]["E+_k1"], m0["controlled_repair"]["E_k1"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__ctrl_S": paired_route_bootstrap_from_scores(
                rep_m, m3["controlled_repair"]["S+_k1"], m0["controlled_repair"]["S_k1"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__e2e_S": paired_route_bootstrap_from_scores(
                gen_m, m3["end_to_end"]["S+_k1"], m0["end_to_end"]["S_k1"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "M3_vs_M0__e2e_E": paired_route_bootstrap_from_scores(
                gen_m, m3["end_to_end"]["E+_k1"], m0["end_to_end"]["E_k1"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "S+_vs_G__e2e": paired_route_bootstrap_from_scores(
                gen_m, m3["end_to_end"]["S+_k1"], m3["end_to_end"]["G"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "E+_vs_G__e2e": paired_route_bootstrap_from_scores(
                gen_m, m3["end_to_end"]["E+_k1"], m3["end_to_end"]["G"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "S_base_vs_G__e2e": paired_route_bootstrap_from_scores(
                gen_m, m0["end_to_end"]["S_k1"], m0["end_to_end"]["G"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "E_base_vs_G__e2e": paired_route_bootstrap_from_scores(
                gen_m, m0["end_to_end"]["E_k1"], m0["end_to_end"]["G"],
                n_resamples=bootstrap_resamples, base_seed=seed,
            ),
            "E+_vs_E+_null__ctrl": m3["controlled_repair"]["E+_vs_null_paired"]["bootstrap_95ci"],
        }

    # 3. Ablations summary (15% coord-null + S+ fallback + dev shuffled/regen + Tier-1 #3)
    coord_null_and_fb: Dict[str, Any] = {}
    for sp in ("dev", "test_id", "test_ood"):
        cr = primary_eval[sp]["M3"]["metrics"]["controlled_repair"]
        pr = cr["E+_vs_null_paired"]
        coord_null_and_fb[sp] = {
            "n_total": cr["E+_k1"]["n_total"],
            "e_plus_n_success": cr["E+_k1"]["n_success"],
            "e_plus_sr": cr["E+_k1"]["success_rate"],
            "e_plus_null_n_success": cr["E+_null_k1"]["n_success"],
            "e_plus_null_sr": cr["E+_null_k1"]["success_rate"],
            "coord_rescued_count": pr["coord_rescued_count"],
            "coord_regressed_count": pr["coord_regressed_count"],
            "bootstrap_95ci": pr["bootstrap_95ci"],
            "s_plus_fallback": cr["S+_k1_fallback_diagnostics"],
            "e2e_s_plus_fallback": primary_eval[sp]["M3"]["metrics"]["end_to_end"]["S+_k1_fallback_diagnostics"],
        }

    dev_shuf_regen: Dict[str, Any] = {}
    for sys_k, e_pfx in (("M0", "E"), ("M3", "E+")):
        cr = primary_eval["dev"][sys_k]["metrics"]["controlled_repair"]
        dev_shuf_regen[sys_k] = {
            "n_total": cr[f"{e_pfx}_k1"]["n_total"],
            "real_n_success": cr[f"{e_pfx}_k1"]["n_success"],
            "real_sr": cr[f"{e_pfx}_k1"]["success_rate"],
            "shuffled_n_success": cr[f"{e_pfx}_shuffled_k1"]["n_success"],
            "shuffled_sr": cr[f"{e_pfx}_shuffled_k1"]["success_rate"],
            "regen_n_success": cr["regen_reference"]["n_success"],
            "regen_sr": cr["regen_reference"]["success_rate"],
            "real_vs_shuffled_bootstrap_95ci": cr[f"{e_pfx}_vs_shuffled_bootstrap_95ci"],
        }

    # 4. Tier-1 #1: m in {1,2} x K in {1,2} transition table with marginal Round-2 costs
    iterative_rows: List[Dict[str, Any]] = []
    for sp, panel_key, panel_label in (
        ("test_id", "controlled_repair", "m=1 (test_id Ctrl Repair, N=70)"),
        ("test_ood", "controlled_repair", "m=2 (test_ood Ctrl Repair, N=70)"),
        ("test_id", "end_to_end", "E2E test_id (N=60)"),
        ("test_ood", "end_to_end", "E2E test_ood Holdout (N=60)"),
    ):
        for sys_k, cond_pairs in (
            ("M0", (("E", "E_base", True), ("S", "S_base", False))),
            ("M3", (("E+", "E+", True), ("S+", "S+", False))),
        ):
            pdict = primary_eval[sp][sys_k]["metrics"][panel_key]
            for raw_c, disp_c, is_e in cond_pairs:
                tr = pdict[f"{raw_c}_k1_to_k2"]
                mc = pdict[f"{raw_c}_r2_marginal_cost"]
                id_ok = math.isclose(
                    tr["delta_sr"],
                    (tr["n_rescued"] - tr["n_regressed"]) / tr["n_total"],
                    abs_tol=1e-12,
                )
                if is_e and tr["n_regressed"] != 0:
                    raise ContractError(f"Zero-regression violated on {panel_label} {sys_k} {disp_c}")
                iterative_rows.append(
                    {
                        "split": sp,
                        "panel_key": panel_key,
                        "panel_label": panel_label,
                        "system": sys_k,
                        "condition": disp_c,
                        "n_total": tr["n_total"],
                        "sr_k1": tr["sr_k1"],
                        "sr_k2": tr["sr_k2"],
                        "delta_sr": tr["delta_sr"],
                        "n_rescued": tr["n_rescued"],
                        "n_regressed": tr["n_regressed"],
                        "identity_verified": id_ok,
                        "e_zero_regression_status": "PASS (0)" if is_e else f"N/A ({tr['n_regressed']})",
                        **mc,
                    }
                )

    # 5. test_ood stratified breakdown (exact n/N)
    m0_ood = primary_eval["test_ood"]["M0"]["metrics"]
    m3_ood = primary_eval["test_ood"]["M3"]["metrics"]
    test_ood_stratified = {
        "controlled_repair": {
            "M0_S": {
                "by_length_bin": m0_ood["controlled_repair"]["S_k1"]["by_length_bin"],
                "by_gold_reason": m0_ood["controlled_repair"]["S_k1"]["by_gold_reason"],
                "by_has_jump": m0_ood["controlled_repair"]["S_k1"]["by_has_jump"],
            },
            "M0_E": {
                "by_length_bin": m0_ood["controlled_repair"]["E_k1"]["by_length_bin"],
                "by_gold_reason": m0_ood["controlled_repair"]["E_k1"]["by_gold_reason"],
                "by_has_jump": m0_ood["controlled_repair"]["E_k1"]["by_has_jump"],
            },
            "M3_S+": {
                "by_length_bin": m3_ood["controlled_repair"]["S+_k1"]["by_length_bin"],
                "by_gold_reason": m3_ood["controlled_repair"]["S+_k1"]["by_gold_reason"],
                "by_has_jump": m3_ood["controlled_repair"]["S+_k1"]["by_has_jump"],
            },
            "M3_E+": {
                "by_length_bin": m3_ood["controlled_repair"]["E+_k1"]["by_length_bin"],
                "by_gold_reason": m3_ood["controlled_repair"]["E+_k1"]["by_gold_reason"],
                "by_has_jump": m3_ood["controlled_repair"]["E+_k1"]["by_has_jump"],
            },
        },
        "verify": {
            "M0": {
                "by_length_bin": m0_ood["verify"]["by_length_bin"],
                "by_gold_reason": m0_ood["verify"]["by_gold_reason"],
                "by_has_jump": m0_ood["verify"]["by_has_jump"],
            },
            "M3": {
                "by_length_bin": m3_ood["verify"]["by_length_bin"],
                "by_gold_reason": m3_ood["verify"]["by_gold_reason"],
                "by_has_jump": m3_ood["verify"]["by_has_jump"],
            },
        },
    }

    # 6. Deterministic lexicographic full-chain case studies (>=2 sample_id traces)
    case_traces_by_split = {
        sp: primary_eval[sp]["M3"]["case_traces"] for sp in ("test_id", "test_ood")
    }
    case_studies = extract_full_chain_case_studies(
        case_traces_by_split=case_traces_by_split,
        dataset_dir=ds_root,
        max_cases=4,
    )

    # 7. Write cost_ledger.jsonl, run_manifest.json, summary_bundle.json, summary_tables.md
    master_ledger.write_jsonl(out_root / "cost_ledger.jsonl")
    cost_summary = master_ledger.summarize()

    summary_bundle: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "metadata": {
            "track": track,
            "dataset_version": dev_bundle.dataset_version,
            "data_manifest_sha256": data_manifest_sha,
            "prompt_template_bundle_hash": pb.template_bundle_hash,
            "git_commit": _git_commit_or_none(),
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "cot_style": cot_style,
            "numbered_actions": numbered_actions,
            "device_bucket": device_bucket,
            "hardware_profile": hardware_profile,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        },
        "primary_selection": primary_selection,
        "pareto_baselines": pareto_rows,
        "zero_shot_reference": zero_shot_reference,
        "primary_main_results": {
            sp: {
                "M0": primary_eval[sp]["M0"]["metrics"],
                "M3": primary_eval[sp]["M3"]["metrics"],
            }
            for sp in ("dev", "test_id", "test_ood")
        },
        "paired_bootstrap_95ci": paired_bootstrap_95ci,
        "ablations": {
            "coord_null_and_s_plus_fallback": coord_null_and_fb,
            "dev_shuffled_and_regen": dev_shuf_regen,
            "tier1_3_dev_numbering_ablation": tier1_3_results,
        },
        "iterative_transitions_m_k": iterative_rows,
        "test_ood_stratified": test_ood_stratified,
        "cost_ledger_summary": cost_summary,
        "case_studies": case_studies,
    }

    run_manifest = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "metadata": summary_bundle["metadata"],
        "baseline_specs": [asdict(s) for s in baseline_specs],
        "primary_selection_path": "primary_selection.json",
        "checkpoints": train_records,
        "artifacts": {
            "primary_selection": "primary_selection.json",
            "cost_ledger": "cost_ledger.jsonl",
            "summary_bundle": "summary_bundle.json",
            "summary_tables": "summary_tables.md",
        },
    }

    _write_json(out_root / "run_manifest.json", run_manifest)
    _write_json(out_root / "summary_bundle.json", summary_bundle)
    tables_md = render_summary_tables_md(summary_bundle)
    (out_root / "summary_tables.md").write_text(tables_md, encoding="utf-8")

    print(
        f"=== [COMPLETE] Track={track} | Primary={primary_key} | "
        f"Exports written to {out_root}/summary_tables.md & summary_bundle.json ===",
        flush=True,
    )
    return summary_bundle


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run closed-loop v2.2 formal/practice experiment pipeline & report exporter."
    )
    parser.add_argument(
        "--track",
        required=True,
        choices=("practice", "formal"),
        help="Strict track mode ('practice' or 'formal'); validated against data_manifest.json.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Dataset directory (defaults to artifacts/<track>/data_<prac|formal>_v22).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target output directory for checkpoints, predictions, ledgers, and exported tables.",
    )
    parser.add_argument(
        "--reuse-checkpoints-dir",
        action="append",
        default=[],
        help=(
            "Optional same-track checkpoint root to reuse (`PATH` or `model_key=PATH`). "
            "Repeatable. Cross-track or mismatched-dataset checkpoints raise ContractError."
        ),
    )
    parser.add_argument(
        "--pilot-resume-dir",
        action="append",
        default=[],
        help=(
            "Optional Option A resumable pilot root (`PATH` or `model_key=PATH`). Repeatable. "
            "Matching 30-50 step pilots resume cleanly to exact <=3.0 epochs."
        ),
    )
    parser.add_argument(
        "--stop-after",
        default="all",
        choices=("phase_a", "phase_b", "all"),
        help=(
            "Stage gate: 'phase_a' stops after 3-baseline M0 dev selection; 'phase_b' stops "
            "after primary M3 & dev ablations (test splits stay sealed); 'all' unseals test splits."
        ),
    )
    parser.add_argument("--flan-t5-small-model", default="google/flan-t5-small")
    parser.add_argument("--flan-t5-base-model", default="google/flan-t5-base")
    parser.add_argument("--bart-base-model", default="facebook/bart-base")
    parser.add_argument("--lr-flan-t5-small", type=float, default=1e-3)
    parser.add_argument("--lr-flan-t5-base", type=float, default=5e-4)
    parser.add_argument("--lr-bart-base", type=float, default=8e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cot-style", default="indexed", choices=("indexed", "compact"))
    parser.add_argument(
        "--numbered-actions",
        dest="numbered_actions",
        action="store_true",
        default=True,
        help="Use 1-based numbered candidate actions (default: True).",
    )
    parser.add_argument(
        "--no-numbered-actions",
        dest="numbered_actions",
        action="store_false",
        help="Disable 1-based numbered candidate actions.",
    )
    parser.add_argument("--seed", type=int, default=405106)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--max-input-tokens", type=int, default=384)
    parser.add_argument(
        "--device-bucket",
        default=None,
        choices=("cpu", "gpu_4060ti_practice", "gpu_4060ti_formal"),
        help="Optional explicit CostLedger device bucket (auto-inferred from --track & CUDA).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        dataset_dir = (
            Path("artifacts/practice/data_prac_v22")
            if args.track == "practice"
            else Path("artifacts/formal/data_formal_v22")
        )

    specs = (
        BaselineModelSpec("flan_t5_small", args.flan_t5_small_model, args.lr_flan_t5_small),
        BaselineModelSpec("flan_t5_base", args.flan_t5_base_model, args.lr_flan_t5_base),
        BaselineModelSpec("bart_base", args.bart_base_model, args.lr_bart_base),
    )

    run_formal_experiment(
        track=args.track,
        dataset_dir=dataset_dir,
        output_dir=args.output_dir,
        baseline_specs=specs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        grad_checkpointing=args.grad_checkpointing,
        cot_style=args.cot_style,
        numbered_actions=args.numbered_actions,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
        max_input_tokens=args.max_input_tokens,
        reuse_checkpoints_dirs=args.reuse_checkpoints_dir,
        pilot_resume_dirs=args.pilot_resume_dir,
        stop_after=args.stop_after,
        device_bucket=args.device_bucket,
    )


if __name__ == "__main__":
    main()
