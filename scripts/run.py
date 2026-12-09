#!/usr/bin/env python3
"""Config-driven training, evaluation, primary selection, and sealed one-shot test runner.

Modes:
- `inner_val` : Exploration & hyperparameter sweep strictly within `{train_sub, inner_val}`.
                Supports Step-40 continuous callback Pilot (`--pilot-at-update 40`).
- `dev`       : Full `train` (4,000 records) fitting with `eval_split=None` by default, followed
                by one-shot evaluation on formal `dev` and unrounded `--select-primary`.
- `test_once` : Sealed one-shot confirmation over `test_id`, `test_ood`, and `test_dense`.
                Requires BOTH `--unlock-sealed-test` and `--confirm-once`, binds an atomic
                `O_CREAT|O_EXCL` lock to `freeze_manifest.json`, and constructs `test_dense`
                strictly after lock creation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from p6_core import (
    ALLOWED_SPLITS_BY_MODE,
    ContractError,
    CostLedger,
    SEALED_DENSE_FILENAME,
    VALID_TASKS,
    assert_safe_output_path,
    build_sealed_dense_split,
    compute_k1_to_k2_transitions,
    execute,
    file_sha256,
    load_split_bundle,
    read_jsonl,
    score_controlled_repair,
    score_end_to_end,
    score_routes,
    score_verification,
    select_primary_model,
)
from p6_models import (
    DecodingConfig,
    HFModelRunner,
    InitialGenCache,
    ModelRunner,
    PromptBuilder,
    TrainConfig,
    collect_hardware_profile,
    run_controlled_repair_panel,
    run_end_to_end_panel,
    run_generate_panel,
    run_verify_panel,
    train_one,
)

# Import sibling pure-CPU diagnostic module cleanly whether invoked as script or module.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from diagnose import diagnose_run_dir  # noqa: E402


def _git_head() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip() or None
    except Exception:
        return None


def _load_json(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    p = assert_safe_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def resolve_experiment_spec(
    cfg_data: Mapping[str, Any],
    exp_name: str,
    *,
    primary_selection_path: Path | str = "artifacts/runs/primary_selection.json",
    overrides: Optional[Mapping[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    exps = cfg_data.get("experiments", {})
    if exp_name not in exps:
        raise ContractError(f"Unknown experiment {exp_name!r}. Available: {sorted(exps.keys())}")
    spec = dict(exps[exp_name])
    spec["exp_name"] = exp_name
    spec["exp_id"] = run_name or exp_name
    data_profile = str(spec.get("data_profile", "standard"))
    profiles = cfg_data.get("data_profiles") or {"standard": cfg_data.get("dataset_dir", "artifacts/data/standard")}
    if data_profile not in profiles:
        raise ContractError(f"Unknown data_profile {data_profile!r}; available: {sorted(profiles.keys())}")
    spec["data_profile"] = data_profile
    spec["train_dataset_dir"] = str(profiles[data_profile])
    spec["eval_dataset_dir"] = str(profiles.get("standard", cfg_data.get("dataset_dir", "artifacts/data/standard")))

    model_key = spec["model_key"]
    if model_key == "PRIMARY":
        ps_path = Path(primary_selection_path)
        if not ps_path.is_file():
            raise ContractError(
                f"Experiment {exp_name!r} uses model_key='PRIMARY', but {ps_path} does not exist yet."
            )
        ps = _load_json(ps_path)
        model_key = ps["primary_model_key"]
        spec["resolved_from_primary_selection"] = str(ps_path)

    models = cfg_data.get("models", {})
    if model_key not in models:
        raise ContractError(f"Unknown model_key {model_key!r}. Available: {sorted(models.keys())}")
    m_cfg = models[model_key]
    spec["model_key"] = model_key
    spec["model_id"] = m_cfg["model_id"]
    spec.setdefault("learning_rate", float(m_cfg["default_lr"]))
    spec.setdefault("seed", int(cfg_data.get("seed", 405106)))

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                spec[k] = v
    return spec


def _extract_ctrl_k1_sr(
    rep_samples: Sequence[Mapping[str, Any]],
    preds: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
    task_lookup: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, bool], Dict[str, bool]]:
    """Derive exact K=1 controlled repair score from Round 1 of a K<=2 prediction log (0 extra model calls).

    - E-panel rounds record `output_execution` directly.
    - S-panel rounds NEVER call `execute()` online, so `output_execution` is absent:
      we evaluate Round 1 offline using `rounds[0]['output_actions']` (when R1 ran repair)
      or `rounds[0]['input_actions']` (when R1 early-stopped before repairing).
    """
    task_by_sid = {s["sample_id"]: task_lookup[s["task_hash"]] for s in rep_samples}
    k1_preds: List[Dict[str, Any]] = []
    r1_valid: Dict[str, bool] = {}
    r2_valid: Dict[str, bool] = {}
    for rec in preds:
        sid = rec["sample_id"]
        rounds = rec.get("rounds", [])
        if rounds:
            r0 = rounds[0]
            if r0.get("output_execution") is not None:
                r1_acts = r0.get("output_actions")
                r1_exec = r0.get("output_execution")
            else:
                # S-panel offline Round-1 evaluation (strictly outside forbid_online_executor)
                if r0.get("output_actions") is not None:
                    r1_acts = r0["output_actions"]
                else:
                    r1_acts = r0.get("input_actions", rec.get("initial_actions"))
                r1_exec = (
                    execute(task_by_sid[sid], r1_acts).to_dict()
                    if (r1_acts is not None and sid in task_by_sid)
                    else None
                )
        else:
            r1_acts = rec.get("final_actions")
            r1_exec = rec.get("final_execution")
        r1_ok = bool((r1_exec or {}).get("valid", False))
        r2_ok = bool((rec.get("final_execution") or {}).get("valid", False))
        r1_valid[sid] = r1_ok
        r2_valid[sid] = r2_ok
        k1_preds.append(
            {
                "sample_id": sid,
                "status": rec.get("status", "ok"),
                "error_code": rec.get("error_code"),
                "final_actions": r1_acts,
                "final_execution": r1_exec,
            }
        )
    k1_score = score_controlled_repair(
        rep_samples,
        k1_preds,
        targets_by_id,
        task_lookup=task_lookup,
        expected_denominator=len(rep_samples),
    )
    return k1_score, r1_valid, r2_valid


def recompute_run_dir_ctrl_k1(
    *,
    dataset_dir: Path | str,
    run_dir: Path | str,
) -> Dict[str, Any]:
    """Offline repair helper: recompute exact K=1 and K=1->K=2 transitions from frozen pred_ctrl_*.jsonl."""
    rdir = Path(run_dir)
    s_path = rdir / "eval_summary.json"
    summary = _load_json(s_path)
    split = summary["split"]
    mode = summary["mode"]
    allowed = ALLOWED_SPLITS_BY_MODE[mode]
    bundle = load_split_bundle(dataset_dir, split, allowed_splits=allowed, include_private_targets=True)
    assert bundle.targets_by_id is not None

    ctrl_k1_scores: Dict[str, Any] = {}
    ctrl_transitions: Dict[str, Any] = {}
    for pfile in sorted(rdir.glob("pred_ctrl_*.jsonl")):
        c_name = pfile.stem[len("pred_ctrl_") :]
        c_preds = read_jsonl(pfile)
        k1_sc, r1_map, r2_map = _extract_ctrl_k1_sr(
            bundle.samples_by_task["repair"], c_preds, bundle.targets_by_id, bundle.tasks_by_hash
        )
        ctrl_k1_scores[c_name] = {
            "n_total": k1_sc["n_total"],
            "n_success": k1_sc["n_success"],
            "repair_success_rate": k1_sc["repair_success_rate"],
            "feasibility": k1_sc["feasibility"],
        }
        ctrl_transitions[c_name] = compute_k1_to_k2_transitions(
            r1_map, r2_map, condition=c_name, enforce_e_zero_regression=c_name.startswith("E_")
        )
    summary["scores"]["controlled_repair_k1"] = ctrl_k1_scores
    summary["scores"]["controlled_repair_k1_to_k2"] = ctrl_transitions
    summary["eval_dataset_dir"] = str(dataset_dir)
    summary["eval_data_manifest_sha256"] = file_sha256(Path(dataset_dir) / "data_manifest.json")
    _write_json(s_path, summary)
    return summary


def evaluate_runner_on_split(
    *,
    dataset_dir: Path | str,
    split: str,
    mode: str,
    runner: ModelRunner,
    spec: Mapping[str, Any],
    output_dir: Path | str,
    prompt_builder: Optional[PromptBuilder] = None,
    ledger: Optional[CostLedger] = None,
    n_params: Optional[int] = None,
    train_manifests: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all configured G, Verify, Controlled Repair (E/S), and E2E (E/S) panels on one split."""
    allowed = ALLOWED_SPLITS_BY_MODE[mode]
    bundle = load_split_bundle(dataset_dir, split, allowed_splits=allowed, include_private_targets=True)
    assert bundle.targets_by_id is not None

    out_dir = assert_safe_output_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pb = prompt_builder or PromptBuilder()

    exp_name = str(spec["exp_name"])
    exp_id = str(spec.get("exp_id", exp_name))
    cot_style = spec.get("verify_cot_style")
    use_state = bool(spec.get("repair_use_state", False))
    feedback_fmt = "state" if use_state else "basic"
    numbered = bool(spec.get("numbered_actions", False))
    inc_delta = bool(spec.get("include_delta_to_goal", False))
    interleaved = bool(spec.get("interleaved_plan_cot", False))
    max_rounds = int(spec.get("max_rounds", 2))
    soft_lambda = float(spec.get("soft_lambda", 4.0))
    fb_pool_e2e = str(spec.get("fallback_pool_e2e", "none"))
    fb_pool_ctrl = str(spec.get("fallback_pool_ctrl", "none"))
    arms_e = list(spec.get("eval_arms_e", ["greedy"]))
    arms_s = list(spec.get("eval_arms_s", ["s_greedy"]))

    gen_cache = InitialGenCache()
    cond_prefix = f"{exp_id}:{split}"

    # 1. Direct Generate G (populates shared InitialGenCache)
    g_preds = run_generate_panel(
        bundle=bundle,
        runner=runner,
        prompt_builder=pb,
        condition=f"{cond_prefix}:G",
        interleaved_plan_cot=interleaved,
        gen_cache=gen_cache,
        ledger=ledger,
        output_path=out_dir / "pred_G.jsonl",
    )
    g_score = score_routes(
        bundle.samples_by_task["generate"],
        g_preds,
        bundle.targets_by_id,
        task_lookup=bundle.tasks_by_hash,
        panel_name="G",
        expected_denominator=len(bundle.samples_by_task["generate"]),
    )
    g_init_execs = {p["sample_id"]: p.get("final_execution") for p in g_preds}

    # 2. Independent Verify
    v_preds = run_verify_panel(
        bundle=bundle,
        runner=runner,
        prompt_builder=pb,
        condition=f"{cond_prefix}:verify",
        cot_style=cot_style,
        numbered_actions=numbered,
        ledger=ledger,
        output_path=out_dir / "pred_verify.jsonl",
    )
    v_score = score_verification(
        bundle.samples_by_task["verify"],
        v_preds,
        bundle.targets_by_id,
        cot_style=cot_style,
        task_lookup=bundle.tasks_by_hash,
        expected_denominator=len(bundle.samples_by_task["verify"]),
    )

    # 3. Controlled Repair & E2E across E arms and S arms
    ctrl_scores: Dict[str, Any] = {}
    ctrl_k1_scores: Dict[str, Any] = {}
    ctrl_transitions: Dict[str, Any] = {}
    e2e_scores: Dict[str, Any] = {}

    for arm in arms_e:
        c_name = f"E_{arm}"
        c_preds = run_controlled_repair_panel(
            bundle=bundle,
            runner=runner,
            prompt_builder=pb,
            condition=f"{cond_prefix}:ctrl_{c_name}",
            mode="E",
            arm_mode=arm,
            max_rounds=max_rounds,
            cot_style=cot_style,
            use_state_template=use_state,
            feedback_format=feedback_fmt,
            numbered_actions=numbered,
            include_delta_to_goal=inc_delta,
            interleaved_plan_cot=interleaved,
            fallback_pool=fb_pool_ctrl,
            ledger=ledger,
            output_path=out_dir / f"pred_ctrl_{c_name}.jsonl",
        )
        ctrl_scores[c_name] = score_controlled_repair(
            bundle.samples_by_task["repair"],
            c_preds,
            bundle.targets_by_id,
            task_lookup=bundle.tasks_by_hash,
            expected_denominator=len(bundle.samples_by_task["repair"]),
        )
        k1_sc, r1_map, r2_map = _extract_ctrl_k1_sr(
            bundle.samples_by_task["repair"], c_preds, bundle.targets_by_id, bundle.tasks_by_hash
        )
        ctrl_k1_scores[c_name] = {
            "n_total": k1_sc["n_total"],
            "n_success": k1_sc["n_success"],
            "repair_success_rate": k1_sc["repair_success_rate"],
            "feasibility": k1_sc["feasibility"],
        }
        ctrl_transitions[c_name] = compute_k1_to_k2_transitions(
            r1_map, r2_map, condition=c_name, enforce_e_zero_regression=True
        )

        e_preds = run_end_to_end_panel(
            bundle=bundle,
            runner=runner,
            prompt_builder=pb,
            condition=f"{cond_prefix}:e2e_{c_name}",
            mode="E",
            arm_mode=arm,
            max_rounds=max_rounds,
            cot_style=cot_style,
            use_state_template=use_state,
            feedback_format=feedback_fmt,
            numbered_actions=numbered,
            include_delta_to_goal=inc_delta,
            interleaved_plan_cot=interleaved,
            fallback_pool=fb_pool_e2e,
            gen_cache=gen_cache,
            ledger=ledger,
            output_path=out_dir / f"pred_e2e_{c_name}.jsonl",
        )
        e2e_scores[c_name] = score_end_to_end(
            bundle.samples_by_task["generate"],
            e_preds,
            bundle.targets_by_id,
            initial_executions_by_id=g_init_execs,
            task_lookup=bundle.tasks_by_hash,
            expected_denominator=len(bundle.samples_by_task["generate"]),
        )

    for arm in arms_s:
        c_name = f"S_{arm}"
        c_preds = run_controlled_repair_panel(
            bundle=bundle,
            runner=runner,
            prompt_builder=pb,
            condition=f"{cond_prefix}:ctrl_{c_name}",
            mode="S",
            arm_mode=arm,
            max_rounds=max_rounds,
            cot_style=cot_style,
            use_state_template=use_state,
            feedback_format=feedback_fmt,
            numbered_actions=numbered,
            include_delta_to_goal=inc_delta,
            interleaved_plan_cot=interleaved,
            fallback_pool="none",
            soft_lambda=soft_lambda,
            ledger=ledger,
            output_path=out_dir / f"pred_ctrl_{c_name}.jsonl",
        )
        ctrl_scores[c_name] = score_controlled_repair(
            bundle.samples_by_task["repair"],
            c_preds,
            bundle.targets_by_id,
            task_lookup=bundle.tasks_by_hash,
            expected_denominator=len(bundle.samples_by_task["repair"]),
        )
        k1_sc, r1_map, r2_map = _extract_ctrl_k1_sr(
            bundle.samples_by_task["repair"], c_preds, bundle.targets_by_id, bundle.tasks_by_hash
        )
        ctrl_k1_scores[c_name] = {
            "n_total": k1_sc["n_total"],
            "n_success": k1_sc["n_success"],
            "repair_success_rate": k1_sc["repair_success_rate"],
            "feasibility": k1_sc["feasibility"],
        }
        ctrl_transitions[c_name] = compute_k1_to_k2_transitions(
            r1_map, r2_map, condition=c_name, enforce_e_zero_regression=False
        )

        e_preds = run_end_to_end_panel(
            bundle=bundle,
            runner=runner,
            prompt_builder=pb,
            condition=f"{cond_prefix}:e2e_{c_name}",
            mode="S",
            arm_mode=arm,
            max_rounds=max_rounds,
            cot_style=cot_style,
            use_state_template=use_state,
            feedback_format=feedback_fmt,
            numbered_actions=numbered,
            include_delta_to_goal=inc_delta,
            interleaved_plan_cot=interleaved,
            fallback_pool="none",
            soft_lambda=soft_lambda,
            gen_cache=gen_cache,
            ledger=ledger,
            output_path=out_dir / f"pred_e2e_{c_name}.jsonl",
        )
        e2e_scores[c_name] = score_end_to_end(
            bundle.samples_by_task["generate"],
            e_preds,
            bundle.targets_by_id,
            initial_executions_by_id=g_init_execs,
            task_lookup=bundle.tasks_by_hash,
            expected_denominator=len(bundle.samples_by_task["generate"]),
        )

    # Compute primary-selection summary scalar (unrounded)
    ctrl_e_k1_sr = ctrl_k1_scores.get("E_greedy", {}).get("repair_success_rate")
    if ctrl_e_k1_sr is None and ctrl_k1_scores:
        first_e = next((k for k in ctrl_k1_scores if k.startswith("E_")), None)
        ctrl_e_k1_sr = ctrl_k1_scores[first_e]["repair_success_rate"] if first_e else 0.0
    score_dev_raw = (
        float(g_score["success_rate"]) + float(v_score["macro_f1"] or 0.0) + float(ctrl_e_k1_sr or 0.0)
    ) / 3.0

    # Derive n_params cleanly if not explicitly provided
    resolved_n_params = n_params
    if resolved_n_params is None and isinstance(runner, HFModelRunner):
        unique_models = {id(m): m for m in runner.models_by_task.values()}.values()
        resolved_n_params = sum(sum(p.numel() for p in m.parameters()) for m in unique_models)
        # Note: for per-task 3 heads, tie-breaker uses single backbone n_params (or sum? Use single backbone for fairness!)
        first_m = next(iter(runner.models_by_task.values()))
        resolved_n_params = sum(p.numel() for p in first_m.parameters())

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "mode": mode,
        "split": split,
        "exp_id": exp_id,
        "exp_name": exp_name,
        "data_profile": spec.get("data_profile", "standard"),
        "train_dataset_dir": spec.get("train_dataset_dir"),
        "eval_dataset_dir": str(dataset_dir),
        "eval_data_manifest_sha256": file_sha256(Path(dataset_dir) / "data_manifest.json"),
        "model_key": spec["model_key"],
        "model_id": spec["model_id"],
        "n_params": resolved_n_params,
        "checkpoint_hash": runner.checkpoint_hash,
        "config_hash": runner.config_hash,
        "template_bundle_hash": pb.template_bundle_hash,
        "spec": dict(spec),
        "primary_metrics": {
            "gen_sr": g_score["success_rate"],
            "verify_macro_f1": v_score["macro_f1"],
            "ctrl_repair_e_k1_sr": ctrl_e_k1_sr,
            "score_composite_raw": score_dev_raw,
        },
        "scores": {
            "generate": g_score,
            "verify": v_score,
            "controlled_repair": ctrl_scores,
            "controlled_repair_k1": ctrl_k1_scores,
            "controlled_repair_k1_to_k2": ctrl_transitions,
            "end_to_end": e2e_scores,
        },
        "train_manifests": train_manifests,
    }
    _write_json(out_dir / "eval_summary.json", summary)

    diag = diagnose_run_dir(
        dataset_dir=dataset_dir,
        run_dir=out_dir,
        split=split,
        mode=mode,
        cot_style=cot_style,
    )
    _write_json(out_dir / "diagnostics.json", diag)
    return summary


def train_and_build_runner(
    *,
    spec: Mapping[str, Any],
    dataset_dir: Path | str,
    eval_dataset_dir: Optional[Path | str] = None,
    run_dir: Path | str,
    mode: str,
    ledger: CostLedger,
    prompt_builder: PromptBuilder,
    eval_split_override: Optional[str],
    eval_split_none: bool,
    pilot_at_update: Optional[int],
    max_steps: int,
    phase_label: str,
    bf16: bool,
    gradient_checkpointing: bool,
    decoding: DecodingConfig,
    skip_train: bool,
    ckpt_dir: Optional[str],
    ckpt_by_task: Optional[Mapping[str, str]],
) -> Tuple[HFModelRunner, Optional[int], Dict[str, Any]]:
    allowed = ALLOWED_SPLITS_BY_MODE[mode]
    train_split = "train_sub" if mode == "inner_val" else "train"
    if eval_split_none:
        eval_split = None
    elif eval_split_override is not None:
        eval_split = eval_split_override
    else:
        eval_split = "inner_val" if mode == "inner_val" else None

    out_dir = assert_safe_output_path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    regime = str(spec["training_regime"])
    train_manifests: Dict[str, Any] = {}
    n_params: Optional[int] = None

    if skip_train:
        if regime == "per_task":
            if ckpt_by_task and all(t in ckpt_by_task for t in VALID_TASKS):
                ckpts = {t: str(ckpt_by_task[t]) for t in VALID_TASKS}
            elif ckpt_dir is not None:
                base = Path(ckpt_dir)
                ckpts = {t: str(base / f"train_{t}" / "final_model") for t in VALID_TASKS}
            else:
                raise ContractError("--skip-train for per_task requires --ckpt-dir or --ckpt-{generate,verify,repair}.")
            runner = HFModelRunner.from_task_checkpoints(
                ckpts, base_model_id=spec["model_id"], decoding=decoding
            )
        else:
            src = ckpt_dir or str(out_dir / "train_all" / "final_model")
            runner = HFModelRunner.from_pretrained(src, base_model_id=spec["model_id"], decoding=decoding)
        return runner, n_params, train_manifests

    tasks_to_train = list(VALID_TASKS) if regime == "per_task" else ["all"]
    trained_ckpts: Dict[str, str] = {}
    for idx, task_sub in enumerate(tasks_to_train):
        # Attach continuous Pilot callback to the first training job (or multitask job) when requested
        attach_pilot = pilot_at_update if (pilot_at_update is not None and idx == 0) else None
        probe_split = "inner_val" if (attach_pilot is not None and mode == "inner_val") else eval_split
        t_cfg = TrainConfig(
            model_id=spec["model_id"],
            training_regime=regime,
            task_subset=task_sub,
            train_split=train_split,
            eval_split=eval_split,
            verify_cot_style=spec.get("verify_cot_style"),
            repair_use_state=bool(spec.get("repair_use_state", False)),
            numbered_actions=bool(spec.get("numbered_actions", False)),
            include_delta_to_goal=bool(spec.get("include_delta_to_goal", False)),
            interleaved_plan_cot=bool(spec.get("interleaved_plan_cot", False)),
            num_train_epochs=float(spec.get("num_train_epochs", 3.0)),
            max_steps=int(max_steps),
            learning_rate=float(spec["learning_rate"]),
            per_device_train_batch_size=int(spec.get("per_device_train_batch_size", 4)),
            gradient_accumulation_steps=int(spec.get("gradient_accumulation_steps", 1)),
            lr_scheduler_type=str(spec.get("lr_scheduler_type", "linear")),
            loss_mode=str(spec.get("loss_mode", "token_mean")),
            rf_fail_weight=float(spec.get("rf_fail_weight", 1.0)),
            verdict_token_weight=float(spec.get("verdict_token_weight", 1.0)),
            verify_task_weight=float(spec.get("verify_task_weight", 1.0)),
            bf16=bf16,
            gradient_checkpointing=gradient_checkpointing,
            seed=int(spec.get("seed", 405106)),
            pilot_at_update=attach_pilot,
            pilot_probe_split=probe_split,
            condition_label=f"{spec.get('exp_id', spec['exp_name'])}:{mode}:{task_sub}",
            phase_label=phase_label,
            save_checkpoint=True,
        )
        m = train_one(
            t_cfg,
            dataset_dir=dataset_dir,
            eval_dataset_dir=eval_dataset_dir,
            output_dir=out_dir / f"train_{task_sub}",
            allowed_splits=allowed,
            prompt_builder=prompt_builder,
            ledger=ledger,
        )
        train_manifests[task_sub] = m
        n_params = int(m["n_params"])
        trained_ckpts[task_sub] = str(m["checkpoint_dir"])

    if regime == "per_task":
        runner = HFModelRunner.from_task_checkpoints(
            trained_ckpts, base_model_id=spec["model_id"], decoding=decoding
        )
    else:
        runner = HFModelRunner.from_pretrained(
            trained_ckpts["all"], base_model_id=spec["model_id"], decoding=decoding
        )
    return runner, n_params, train_manifests


def run_primary_selection_from_dirs(
    *,
    dataset_dir: Path | str,
    dev_run_dirs: Sequence[Path | str],
    output_path: Path | str,
    lock_path: Path | str = "artifacts/runs/sealed_test_opened.lock",
) -> Dict[str, Any]:
    """Select exactly one primary model from frozen formal `dev` evaluation summaries (unrounded)."""
    ds_manifest_path = Path(dataset_dir) / "data_manifest.json"
    ds_manifest = _load_json(ds_manifest_path)
    ds_sha = file_sha256(ds_manifest_path)

    candidates: List[Dict[str, Any]] = []
    for rdir in dev_run_dirs:
        s_path = Path(rdir) / "eval_summary.json"
        if not s_path.is_file():
            raise ContractError(f"Missing formal dev eval_summary.json at {s_path}")
        s = _load_json(s_path)
        if s.get("split") != "dev":
            raise ContractError(f"Primary selection requires split='dev', got {s.get('split')!r} at {s_path}")
        pm = s["primary_metrics"]
        candidates.append(
            {
                "model_key": s["model_key"],
                "model_id": s["model_id"],
                "exp_name": s["exp_name"],
                "run_dir": str(rdir),
                "n_params": int(s["n_params"]),
                "gen_sr": float(pm["gen_sr"]),
                "verify_macro_f1": float(pm["verify_macro_f1"]),
                "ctrl_repair_e_sr": float(pm["ctrl_repair_e_k1_sr"]),
                "checkpoint_hash": s.get("checkpoint_hash"),
                "config_hash": s.get("config_hash"),
            }
        )

    result = select_primary_model(
        candidates,
        dataset_version=ds_manifest["dataset_version"],
        data_manifest_sha256=ds_sha,
        sealed_test_not_yet_loaded=not Path(lock_path).exists(),
    )
    _write_json(output_path, result)
    return result


def run_sealed_test_once(
    *,
    cfg_data: Mapping[str, Any],
    dataset_dir: Path | str,
    freeze_manifest_path: Path | str,
    lock_path: Path | str,
    output_dir: Path | str,
    ledger: CostLedger,
    unlock_sealed_test: bool,
    confirm_once: bool,
    resume_interrupted: bool = False,
    sealed_dense_file_override: Optional[Path | str] = None,
    runner_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Atomic O_CREAT|O_EXCL locked one-shot evaluation over test_id, test_ood, and test_dense."""
    if not (unlock_sealed_test and confirm_once):
        raise ContractError(
            "Sealed test evaluation requires BOTH --unlock-sealed-test AND --confirm-once."
        )
    f_path = Path(freeze_manifest_path)
    if not f_path.is_file():
        raise ContractError(f"Missing freeze_manifest.json at {f_path}")
    freeze = _load_json(f_path)
    freeze_sha = file_sha256(f_path)

    out_dir = assert_safe_output_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lk_path = assert_safe_output_path(lock_path)
    lk_path.parent.mkdir(parents=True, exist_ok=True)
    eval_manifest_path = out_dir / "eval_manifest.json"

    dense_file = (
        Path(sealed_dense_file_override)
        if sealed_dense_file_override is not None
        else Path(cfg_data["ppnl_single_goal_dir"]) / SEALED_DENSE_FILENAME
    )

    # Atomic exclusive lock creation (or verified interrupted resume ONLY)
    lock_payload = {
        "freeze_manifest_path": str(f_path),
        "freeze_manifest_sha256": freeze_sha,
        "sealed_dense_file": str(dense_file),
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "pid": os.getpid(),
    }
    try:
        with open(lk_path, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n")
        lock_sha = file_sha256(lk_path)
        resumed = False
    except FileExistsError:
        if not resume_interrupted:
            raise ContractError(
                f"Sealed test lock already exists at {lk_path}! Double-open is strictly forbidden."
            )
        if not eval_manifest_path.is_file():
            raise ContractError(
                f"Cannot resume sealed test: lock exists at {lk_path}, but no immutable eval_manifest.json at {eval_manifest_path}."
            )
        existing_lock = _load_json(lk_path)
        existing_em = _load_json(eval_manifest_path)
        lock_sha = file_sha256(lk_path)
        if (
            existing_lock.get("freeze_manifest_sha256") != freeze_sha
            or existing_em.get("freeze_manifest_sha256") != freeze_sha
            or existing_em.get("lock_sha256") != lock_sha
        ):
            raise ContractError(
                "Resume rejected: freeze_manifest_sha256 or lock_sha256 does not match the locked run."
            )
        resumed = True

    # Construct test_dense STRICTLY AFTER lock exists (once)
    ds_root = Path(dataset_dir)
    dense_env_file = ds_root / "environments" / "test_dense.jsonl"
    dense_meta: Optional[Dict[str, Any]] = None
    if not dense_env_file.is_file():
        try:
            dense_meta = build_sealed_dense_split(
                dataset_dir=ds_root,
                dense_json_path=dense_file,
                lock_path=lk_path,
                base_seed=int(freeze.get("seed", cfg_data.get("seed", 405106))),
            )
        except Exception as exc:
            _write_json(
                out_dir / "sealed_test_failure.json",
                {
                    "status": "failed_dense_unseal",
                    "error": f"{type(exc).__name__}: {exc}",
                    "freeze_manifest_sha256": freeze_sha,
                    "lock_sha256": lock_sha,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise

    splits = list(freeze.get("splits", ["test_id", "test_ood", "test_dense"]))
    arms = list(freeze.get("arms", []))
    if not arms:
        raise ContractError("freeze_manifest.json must specify a non-empty 'arms' list.")

    if resumed:
        eval_manifest = _load_json(eval_manifest_path)
    else:
        eval_manifest = {
            "status": "in_progress",
            "freeze_manifest_path": str(f_path),
            "freeze_manifest_sha256": freeze_sha,
            "lock_path": str(lk_path),
            "lock_sha256": lock_sha,
            "dense_unseal_meta": dense_meta,
            "splits": splits,
            "arms": arms,
            "completed": {},
            "hardware": collect_hardware_profile(),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(eval_manifest_path, eval_manifest)

    pb = PromptBuilder()
    for arm in arms:
        arm_id = str(arm["arm_id"])
        spec = resolve_experiment_spec(
            cfg_data,
            arm["exp_name"],
            primary_selection_path=freeze.get("primary_selection_path", "artifacts/runs/primary_selection.json"),
            overrides=arm.get("overrides"),
        )
        # Skip loading model if every split for this arm is already completed on resume
        pending_splits = [sp for sp in splits if f"{arm_id}:{sp}" not in eval_manifest["completed"]]
        if not pending_splits:
            continue

        decoding = DecodingConfig(**arm.get("decoding", {}))
        if runner_factory is not None:
            runner = runner_factory(arm, spec, decoding)
        elif spec["training_regime"] == "per_task":
            runner = HFModelRunner.from_task_checkpoints(
                arm["checkpoints_by_task"], base_model_id=spec["model_id"], decoding=decoding
            )
        else:
            runner = HFModelRunner.from_pretrained(
                arm["checkpoint_dir"], base_model_id=spec["model_id"], decoding=decoding
            )

        try:
            for sp in pending_splits:
                arm_out = out_dir / arm_id / sp
                summary = evaluate_runner_on_split(
                    dataset_dir=ds_root,
                    split=sp,
                    mode="test_once",
                    runner=runner,
                    spec=spec,
                    output_dir=arm_out,
                    prompt_builder=pb,
                    ledger=ledger,
                )
                eval_manifest["completed"][f"{arm_id}:{sp}"] = {
                    "summary_path": str(arm_out / "eval_summary.json"),
                    "summary_sha256": file_sha256(arm_out / "eval_summary.json"),
                    "checkpoint_hash": summary["checkpoint_hash"],
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                _write_json(eval_manifest_path, eval_manifest)
        finally:
            del runner
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

    eval_manifest["status"] = "completed"
    eval_manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(eval_manifest_path, eval_manifest)
    return eval_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone single-track training & evaluation runner.")
    parser.add_argument("--config", default="configs/experiments.json")
    parser.add_argument("--exp", default=None, help="Experiment key from configs/experiments.json.")
    parser.add_argument("--mode", choices=("inner_val", "dev", "test_once"), default="inner_val")
    parser.add_argument("--dataset-dir", default=None, help="Training dataset root override (NEVER overrides standard eval root).")
    parser.add_argument("--eval-dataset-dir", default=None, help="Explicit standard evaluation dataset root override.")
    parser.add_argument("--ledger-path", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--primary-selection", default="artifacts/runs/primary_selection.json")

    # Training overrides
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--bs", type=int, default=None)
    parser.add_argument("--ga", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--scheduler", default=None)
    parser.add_argument("--loss-mode", default=None)
    parser.add_argument("--rf-fail-weight", type=float, default=None)
    parser.add_argument("--verdict-token-weight", type=float, default=None)
    parser.add_argument("--verify-task-weight", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pilot-at-update", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--phase-label", default=None, help="Ledger phase label (default: tune for inner_val, train for dev).")
    parser.add_argument("--eval-split", default=None)
    parser.add_argument("--eval-split-none", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")

    # Evaluation overrides
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--ckpt-generate", default=None)
    parser.add_argument("--ckpt-verify", default=None)
    parser.add_argument("--ckpt-repair", default=None)
    parser.add_argument("--constrained-decoding", action="store_true")
    parser.add_argument("--soft-lambda", type=float, default=None)
    parser.add_argument("--fallback-pool-e2e", default=None)
    parser.add_argument("--fallback-pool-ctrl", default=None)
    parser.add_argument("--max-rounds", type=int, default=None)

    # Primary selection action
    parser.add_argument("--select-primary", action="store_true")
    parser.add_argument("--dev-run-dirs", nargs="+", default=None)

    # Sealed one-shot test action
    parser.add_argument("--freeze-manifest", default="artifacts/runs/freeze_manifest.json")
    parser.add_argument("--lock-path", default="artifacts/runs/sealed_test_opened.lock")
    parser.add_argument("--unlock-sealed-test", action="store_true")
    parser.add_argument("--confirm-once", action="store_true")
    parser.add_argument("--resume-interrupted", action="store_true")
    parser.add_argument("--sealed-dense-file", default=None)

    args = parser.parse_args()
    cfg_data = _load_json(args.config)
    dataset_dir = args.dataset_dir or cfg_data["dataset_dir"]
    ledger_path = args.ledger_path or cfg_data["ledger_path"]
    ledger = CostLedger(ledger_path)

    if args.select_primary:
        if not args.dev_run_dirs:
            raise ContractError("--select-primary requires --dev-run-dirs <dir1> <dir2> ...")
        res = run_primary_selection_from_dirs(
            dataset_dir=dataset_dir,
            dev_run_dirs=args.dev_run_dirs,
            output_path=args.primary_selection,
            lock_path=args.lock_path,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.mode == "test_once":
        out_dir = args.output_dir or str(Path(cfg_data["runs_dir"]) / "test_once")
        res = run_sealed_test_once(
            cfg_data=cfg_data,
            dataset_dir=dataset_dir,
            freeze_manifest_path=args.freeze_manifest,
            lock_path=args.lock_path,
            output_dir=out_dir,
            ledger=ledger,
            unlock_sealed_test=args.unlock_sealed_test,
            confirm_once=args.confirm_once,
            resume_interrupted=args.resume_interrupted,
            sealed_dense_file_override=args.sealed_dense_file,
        )
        print(json.dumps({"status": res["status"], "completed": list(res["completed"].keys())}, indent=2))
        return

    if not args.exp:
        raise ContractError("--exp is required for modes 'inner_val' and 'dev'.")

    overrides = {
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.bs,
        "gradient_accumulation_steps": args.ga,
        "num_train_epochs": args.epochs,
        "lr_scheduler_type": args.scheduler,
        "loss_mode": args.loss_mode,
        "rf_fail_weight": args.rf_fail_weight,
        "verdict_token_weight": args.verdict_token_weight,
        "verify_task_weight": args.verify_task_weight,
        "seed": args.seed,
        "soft_lambda": args.soft_lambda,
        "fallback_pool_e2e": args.fallback_pool_e2e,
        "fallback_pool_ctrl": args.fallback_pool_ctrl,
        "max_rounds": args.max_rounds,
    }
    run_name = args.run_name or args.exp
    spec = resolve_experiment_spec(
        cfg_data,
        args.exp,
        primary_selection_path=args.primary_selection,
        overrides=overrides,
        run_name=run_name,
    )
    train_dataset_dir = args.dataset_dir or spec["train_dataset_dir"]
    eval_dataset_dir = args.eval_dataset_dir or spec["eval_dataset_dir"]
    spec["train_dataset_dir"] = str(train_dataset_dir)
    spec["eval_dataset_dir"] = str(eval_dataset_dir)
    run_dir = Path(args.output_dir) if args.output_dir else Path(cfg_data["runs_dir"]) / args.mode / run_name
    eval_split = "inner_val" if args.mode == "inner_val" else "dev"
    phase_label = args.phase_label or ("tune" if args.mode == "inner_val" else "train")

    ckpt_by_task = None
    if args.ckpt_generate or args.ckpt_verify or args.ckpt_repair:
        ckpt_by_task = {
            "generate": args.ckpt_generate,
            "verify": args.ckpt_verify,
            "repair": args.ckpt_repair,
        }

    pb = PromptBuilder()
    decoding = DecodingConfig(constrained_decoding=args.constrained_decoding)
    runner, n_params, train_manifests = train_and_build_runner(
        spec=spec,
        dataset_dir=train_dataset_dir,
        eval_dataset_dir=eval_dataset_dir,
        run_dir=run_dir,
        mode=args.mode,
        ledger=ledger,
        prompt_builder=pb,
        eval_split_override=args.eval_split,
        eval_split_none=args.eval_split_none or (args.mode == "dev" and args.eval_split is None),
        pilot_at_update=args.pilot_at_update,
        max_steps=args.max_steps,
        phase_label=phase_label,
        bf16=not args.no_bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        decoding=decoding,
        skip_train=args.skip_train,
        ckpt_dir=args.ckpt_dir,
        ckpt_by_task=ckpt_by_task,
    )

    try:
        summary = evaluate_runner_on_split(
            dataset_dir=eval_dataset_dir,
            split=eval_split,
            mode=args.mode,
            runner=runner,
            spec=spec,
            output_dir=run_dir,
            prompt_builder=pb,
            ledger=ledger,
            n_params=n_params,
            train_manifests=train_manifests,
        )
    finally:
        del runner
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    pm = summary["primary_metrics"]
    print(
        f"[{args.mode}] {run_name} ({spec['model_id']}) on {eval_split}: "
        f"G_SR={pm['gen_sr']:.4f}, Verify_F1={pm['verify_macro_f1']:.4f}, "
        f"Ctrl_E_K1_SR={pm['ctrl_repair_e_k1_sr']:.4f}, Composite={pm['score_composite_raw']:.6f}"
    )


if __name__ == "__main__":
    main()
