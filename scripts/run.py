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
import fcntl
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
    assert_sealed_test_lock_valid,
    build_sealed_dense_split,
    check_parity_batch,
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
    sha256_canon,
    verify_split_integrity_and_quotas,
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
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


_CKPT_HASH_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "tokenizer_config.json",
    "tokenizer.json",
    "spiece.model",
    "vocab.json",
    "merges.txt",
)


def _compute_dir_file_hashes(ckpt_dir: Path | str) -> Dict[str, str]:
    p = Path(ckpt_dir)
    if not p.is_dir():
        raise ContractError(f"Checkpoint directory does not exist: {p}")
    hashes: Dict[str, str] = {}
    for fname in _CKPT_HASH_FILES:
        fp = p / fname
        if fp.is_file():
            hashes[fname] = file_sha256(fp)
    if not hashes:
        raise ContractError(f"Checkpoint directory {p} contains no recognized model/tokenizer files.")
    return hashes


def _expected_pred_filenames(spec: Mapping[str, Any]) -> List[str]:
    names = ["pred_G.jsonl", "pred_verify.jsonl"]
    for arm in spec.get("eval_arms_e", ["greedy"]):
        names.append(f"pred_ctrl_E_{arm}.jsonl")
        names.append(f"pred_e2e_E_{arm}.jsonl")
    for arm in spec.get("eval_arms_s", ["s_greedy"]):
        names.append(f"pred_ctrl_S_{arm}.jsonl")
        names.append(f"pred_e2e_S_{arm}.jsonl")
    return sorted(names)


def _run_dense_layer2_parity(
    ds_root: Path, exec_cfg_path: Optional[str], *, require_parity: bool = False
) -> Optional[Dict[str, Any]]:
    if not exec_cfg_path or not Path(exec_cfg_path).is_file():
        if require_parity:
            raise ContractError(
                f"test_dense requires Layer-2 upstream executor parity, but ppnl_executor_path is missing: {exec_cfg_path!r}"
            )
        return None
    b_d = load_split_bundle(
        ds_root, "test_dense", allowed_splits={"test_dense"}, include_private_targets=True
    )
    assert b_d.targets_by_id is not None
    cases = []
    for srow in b_d.samples_by_task["generate"]:
        tv = b_d.tasks_by_hash[srow["task_hash"]]
        cases.append((tv, b_d.targets_by_id[srow["sample_id"]]["reference_actions"]))
    for task_n in ("verify", "repair"):
        for srow in b_d.samples_by_task[task_n]:
            tv = b_d.tasks_by_hash[srow["task_hash"]]
            cases.append((tv, srow["candidate_actions"]))
    dense_parity = check_parity_batch(
        cases, executor_path=Path(exec_cfg_path), require_real_file=True
    )
    if dense_parity["canonical_mismatches"] != 0:
        raise ContractError(f"test_dense Layer-2 upstream parity failed: {dense_parity}")
    return dense_parity


def _is_dense_build_complete(ds_root: Path) -> Tuple[bool, Optional[Dict[str, Any]]]:
    dm_path = ds_root / "test_dense_manifest.json"
    if not dm_path.is_file():
        return False, None
    try:
        dm = _load_json(dm_path)
    except Exception:
        return False, None
    fhashes = dm.get("file_sha256")
    if not isinstance(fhashes, dict) or not fhashes:
        return False, None
    required = (
        "environments/test_dense.jsonl",
        "tasks/test_dense.jsonl",
        "samples/generate_test_dense.jsonl",
        "samples/verify_test_dense.jsonl",
        "samples/repair_test_dense.jsonl",
        "private/targets/test_dense.jsonl",
        "perturbations/test_dense.jsonl",
    )
    for rel in required:
        if rel not in fhashes:
            return False, None
        fp = ds_root / rel
        if not fp.is_file() or file_sha256(fp) != fhashes[rel]:
            return False, None
    return True, dm


def resolve_experiment_spec(
    cfg_data: Mapping[str, Any],
    exp_name: str,
    *,
    primary_selection_path: Path | str = "artifacts/runs/primary_selection.json",
    overrides: Optional[Mapping[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve one experiment entry from `configs/experiments.json`, binding `primary` backbone and data profile."""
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
    *,
    expected_denominator: Optional[int] = None,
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
        expected_denominator=len(rep_samples) if expected_denominator is None else int(expected_denominator),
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
    expected_quotas: Optional[Mapping[str, int]] = None,
    expected_file_sha256: Optional[Mapping[str, str]] = None,
    lock_path: Path | str = "artifacts/runs/sealed_test_opened.lock",
    eval_manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run all configured G, Verify, Controlled Repair (E/S), and E2E (E/S) panels on one split."""
    if mode == "test_once" or split in ("test_id", "test_ood", "test_dense"):
        assert_sealed_test_lock_valid(lock_path, eval_manifest_path=eval_manifest_path)
    allowed = ALLOWED_SPLITS_BY_MODE[mode]
    bundle = load_split_bundle(dataset_dir, split, allowed_splits=allowed, include_private_targets=True)
    assert bundle.targets_by_id is not None
    quotas = verify_split_integrity_and_quotas(
        dataset_dir,
        split,
        bundle,
        expected_quotas=expected_quotas,
        expected_file_sha256=expected_file_sha256,
    )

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
        expected_denominator=quotas["generate"],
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
        expected_denominator=quotas["verify"],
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
            expected_denominator=quotas["repair"],
        )
        k1_sc, r1_map, r2_map = _extract_ctrl_k1_sr(
            bundle.samples_by_task["repair"],
            c_preds,
            bundle.targets_by_id,
            bundle.tasks_by_hash,
            expected_denominator=quotas["repair"],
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
            expected_denominator=quotas["generate"],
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
            expected_denominator=quotas["repair"],
        )
        k1_sc, r1_map, r2_map = _extract_ctrl_k1_sr(
            bundle.samples_by_task["repair"],
            c_preds,
            bundle.targets_by_id,
            bundle.tasks_by_hash,
            expected_denominator=quotas["repair"],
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
            expected_denominator=quotas["generate"],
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
        lock_path=lock_path,
        eval_manifest_path=eval_manifest_path,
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
    """Train (or reload when `skip_train=True`) per-task M0 or unified M3 checkpoints and return an `HFModelRunner`."""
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
    if Path(lock_path).exists():
        raise ContractError(
            f"Primary selection is immutable after sealed test lock exists at {lock_path}."
        )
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


def _validate_freeze_manifest_pre_lock(
    *,
    freeze: Mapping[str, Any],
    cfg_data: Mapping[str, Any],
    ds_root: Path,
    pb: PromptBuilder,
    runner_factory: Optional[Any] = None,
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Validate EVERY non-sealed artifact in `freeze_manifest.json` STRICTLY BEFORE creating the lock."""
    valid_test_splits = ("test_id", "test_ood", "test_dense")
    splits = list(freeze.get("splits", ["test_id", "test_ood", "test_dense"]))
    if not splits:
        raise ContractError("freeze_manifest.json must specify a non-empty 'splits' list.")
    if len(splits) != len(set(splits)):
        raise ContractError(f"Duplicate splits in freeze_manifest.json: {splits}")
    bad_splits = [sp for sp in splits if sp not in valid_test_splits]
    if bad_splits:
        raise ContractError(f"Invalid splits in freeze_manifest.json: {bad_splits}")

    arms = list(freeze.get("arms", []))
    if not arms:
        raise ContractError("freeze_manifest.json must specify a non-empty 'arms' list.")
    seen_ids: set[str] = set()
    for arm in arms:
        aid = str(arm.get("arm_id") or "").strip()
        if not aid:
            raise ContractError("Every arm in freeze_manifest.json must define a non-empty 'arm_id'.")
        if aid in seen_ids:
            raise ContractError(f"Duplicate arm_id in freeze_manifest.json: {aid!r}")
        seen_ids.add(aid)

    # Global hash & git commit bindings (when pinned)
    if freeze.get("git_commit"):
        actual_head = _git_head()
        if actual_head != freeze["git_commit"]:
            raise ContractError(
                f"Git HEAD mismatch against freeze_manifest.json: current HEAD={actual_head!r} != frozen {freeze['git_commit']!r}"
            )
    if freeze.get("primary_selection_sha256"):
        ps_path = Path(freeze.get("primary_selection_path", "artifacts/runs/primary_selection.json"))
        if not ps_path.is_file():
            raise ContractError(f"Missing primary_selection.json at {ps_path}")
        actual_ps = file_sha256(ps_path)
        if actual_ps != freeze["primary_selection_sha256"]:
            raise ContractError(
                f"primary_selection_sha256 mismatch: {actual_ps} != {freeze['primary_selection_sha256']}"
            )
    if freeze.get("standard_data_manifest_sha256"):
        dm_path = ds_root / "data_manifest.json"
        if not dm_path.is_file():
            raise ContractError(f"Missing standard data_manifest.json at {dm_path}")
        actual_dm = file_sha256(dm_path)
        if actual_dm != freeze["standard_data_manifest_sha256"]:
            raise ContractError(
                f"standard_data_manifest_sha256 mismatch: {actual_dm} != {freeze['standard_data_manifest_sha256']}"
            )
    if freeze.get("template_bundle_hash"):
        if pb.template_bundle_hash != freeze["template_bundle_hash"]:
            raise ContractError(
                f"template_bundle_hash mismatch: {pb.template_bundle_hash} != {freeze['template_bundle_hash']}"
            )

    # Pre-lock hash check for non-dense test split files (hashes only; ZERO sample parsing!)
    non_dense_hashes = freeze.get("non_dense_split_file_sha256") or {}
    for sp, fmap in non_dense_hashes.items():
        if sp == "test_dense":
            raise ContractError("freeze_manifest.json must NEVER pre-hash sealed test_dense before lock.")
        for rel, expected_sha in fmap.items():
            fp = ds_root / rel
            if not fp.is_file():
                raise ContractError(f"Missing non-dense split file {fp}")
            actual = file_sha256(fp)
            if actual != expected_sha:
                raise ContractError(f"Non-dense split file SHA-256 mismatch for {rel}: {actual} != {expected_sha}")

    # Validate & expand every arm
    resolved_specs: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        aid = str(arm["arm_id"])
        if arm.get("frozen_spec"):
            spec = dict(arm["frozen_spec"])
        else:
            spec = resolve_experiment_spec(
                cfg_data,
                arm["exp_name"],
                primary_selection_path=freeze.get("primary_selection_path", "artifacts/runs/primary_selection.json"),
                overrides=arm.get("overrides"),
                run_name=aid,
            )
        resolved_specs[aid] = spec

        dec = DecodingConfig(**arm.get("decoding", {}))
        if arm.get("config_hash") and dec.config_hash() != arm["config_hash"]:
            raise ContractError(
                f"Arm {aid!r} decoding config_hash mismatch: {dec.config_hash()} != {arm['config_hash']}"
            )

        if runner_factory is None:
            regime = str(spec["training_regime"])
            if regime == "per_task":
                ckpts = arm.get("checkpoints_by_task") or {}
                for t in VALID_TASKS:
                    if t not in ckpts or not Path(ckpts[t]).is_dir():
                        raise ContractError(f"Arm {aid!r} missing per_task checkpoint dir for {t!r}: {ckpts.get(t)}")
                    pinned_files = (arm.get("checkpoint_file_sha256") or {}).get(t)
                    if pinned_files:
                        actual_files = _compute_dir_file_hashes(ckpts[t])
                        if actual_files != pinned_files:
                            raise ContractError(f"Arm {aid!r} checkpoint file hash mismatch on task {t!r}.")
            else:
                cdir = arm.get("checkpoint_dir")
                if not cdir or not Path(cdir).is_dir():
                    raise ContractError(f"Arm {aid!r} missing checkpoint_dir: {cdir!r}")
                pinned_files = arm.get("checkpoint_file_sha256")
                if pinned_files:
                    actual_files = _compute_dir_file_hashes(cdir)
                    if actual_files != pinned_files:
                        raise ContractError(f"Arm {aid!r} checkpoint file hash mismatch on {cdir!r}.")

            # Verify training manifest provenance (full `train`, `eval_split is None`, exact SHA-256)
            tm_paths = arm.get("train_manifest_paths") or {}
            tm_shas = arm.get("train_manifest_sha256") or {}
            for k, p_str in tm_paths.items():
                tp = Path(p_str)
                if not tp.is_file():
                    raise ContractError(f"Arm {aid!r} missing train_manifest ({k}) at {tp}")
                if k in tm_shas:
                    actual_sha = file_sha256(tp)
                    if actual_sha != tm_shas[k]:
                        raise ContractError(f"Arm {aid!r} train_manifest_sha256 mismatch ({k}): {actual_sha} != {tm_shas[k]}")
                tm_obj = _load_json(tp)
                tcfg = tm_obj.get("config") or {}
                if tcfg.get("train_split") != "train":
                    raise ContractError(
                        f"Arm {aid!r} ({k}) was NOT trained on full 'train' split: got {tcfg.get('train_split')!r}"
                    )
                if tcfg.get("eval_split") is not None:
                    raise ContractError(
                        f"Arm {aid!r} ({k}) has non-None eval_split={tcfg.get('eval_split')!r}; full-train models must use eval_split=None."
                    )
                if arm.get("expected_train_data_manifest_sha256"):
                    if tm_obj.get("data_manifest_sha256") != arm["expected_train_data_manifest_sha256"]:
                        raise ContractError(
                            f"Arm {aid!r} ({k}) train data_manifest_sha256 mismatch: "
                            f"{tm_obj.get('data_manifest_sha256')} != {arm['expected_train_data_manifest_sha256']}"
                        )

    return splits, arms, resolved_specs


def build_freeze_manifest(
    *,
    cfg_data: Mapping[str, Any],
    dataset_dir: Path | str,
    arm_run_dirs: Sequence[Tuple[str, Path | str]],
    output_path: Path | str = "artifacts/runs/freeze_manifest.json",
    primary_selection_path: Path | str = "artifacts/runs/primary_selection.json",
    lock_path: Path | str = "artifacts/runs/sealed_test_opened.lock",
    splits: Sequence[str] = ("test_id", "test_ood", "test_dense"),
    expected_split_quotas: Optional[Mapping[str, int]] = None,
    continue_mandatory_on_dense_failure: bool = True,
) -> Dict[str, Any]:
    """Construct an immutable, cryptographically-bound `freeze_manifest.json` from completed full-train runs."""
    if Path(lock_path).exists():
        raise ContractError(f"Refusing to overwrite freeze_manifest after lock exists at {lock_path}.")
    ds_root = Path(dataset_dir)
    dm_path = ds_root / "data_manifest.json"
    dm = _load_json(dm_path)
    ps_path = Path(primary_selection_path)
    if not ps_path.is_file():
        raise ContractError(f"Missing primary_selection.json at {ps_path}")
    pb = PromptBuilder()

    # Bind non-dense test split file hashes from data_manifest.json WITHOUT reading sample contents
    non_dense_hashes: Dict[str, Dict[str, str]] = {}
    for sp in splits:
        if sp == "test_dense":
            continue
        fmap: Dict[str, str] = {}
        for rel in (
            f"environments/{sp}.jsonl",
            f"tasks/{sp}.jsonl",
            f"samples/generate_{sp}.jsonl",
            f"samples/verify_{sp}.jsonl",
            f"samples/repair_{sp}.jsonl",
            f"private/targets/{sp}.jsonl",
        ):
            if rel not in dm.get("file_sha256", {}):
                raise ContractError(f"data_manifest.json missing file_sha256 for {rel}")
            fmap[rel] = dm["file_sha256"][rel]
        non_dense_hashes[sp] = fmap

    decoding = DecodingConfig()
    frozen_arms: List[Dict[str, Any]] = []
    for arm_id, run_dir_raw in arm_run_dirs:
        rdir = Path(run_dir_raw)
        tos_path = rdir / "train_only_summary.json"
        es_path = rdir / "eval_summary.json"
        if tos_path.is_file():
            meta = _load_json(tos_path)
            provenance_file = str(tos_path)
        elif es_path.is_file():
            meta = _load_json(es_path)
            provenance_file = str(es_path)
        else:
            raise ContractError(f"Run dir {rdir} missing both train_only_summary.json and eval_summary.json.")

        spec = dict(meta["spec"])
        spec["exp_id"] = arm_id
        regime = str(spec["training_regime"])
        train_manifests = meta.get("train_manifests") or {}
        if not train_manifests:
            raise ContractError(f"Run dir {rdir} missing train_manifests in {provenance_file}")

        tm_paths: Dict[str, str] = {}
        tm_shas: Dict[str, str] = {}
        train_data_sha: Optional[str] = None
        tokenizer_class: Optional[str] = None

        if regime == "per_task":
            ckpts_by_task: Dict[str, str] = {}
            ckpt_files_by_task: Dict[str, Dict[str, str]] = {}
            for t in VALID_TASKS:
                tm_entry = train_manifests[t]
                cdir = str(tm_entry["checkpoint_dir"])
                ckpts_by_task[t] = cdir
                ckpt_files_by_task[t] = _compute_dir_file_hashes(cdir)
                tm_p = Path(cdir).parent / "train_manifest.json"
                tm_paths[t] = str(tm_p)
                tm_shas[t] = file_sha256(tm_p)
                train_data_sha = tm_entry.get("data_manifest_sha256")
                tokenizer_class = tokenizer_class or tm_entry.get("tokenizer_class")
            arm_rec: Dict[str, Any] = {
                "arm_id": arm_id,
                "exp_name": spec["exp_name"],
                "provenance_summary": provenance_file,
                "provenance_summary_sha256": file_sha256(provenance_file),
                "frozen_spec": spec,
                "decoding": {
                    "do_sample": decoding.do_sample,
                    "num_beams": decoding.num_beams,
                    "no_repeat_ngram_size": decoding.no_repeat_ngram_size,
                    "max_input_tokens": decoding.max_input_tokens,
                    "max_new_tokens_generate": decoding.max_new_tokens_generate,
                    "max_new_tokens_verify_direct": decoding.max_new_tokens_verify_direct,
                    "max_new_tokens_verify_stcot": decoding.max_new_tokens_verify_stcot,
                    "max_new_tokens_repair": decoding.max_new_tokens_repair,
                    "constrained_decoding": decoding.constrained_decoding,
                    "interleaved_plan_cot": decoding.interleaved_plan_cot,
                    "dtype": decoding.dtype,
                },
                "config_hash": decoding.config_hash(),
                "n_params": meta.get("n_params"),
                "tokenizer_class": tokenizer_class,
                "checkpoints_by_task": ckpts_by_task,
                "checkpoint_hash": meta["checkpoint_hash"],
                "checkpoint_file_sha256": ckpt_files_by_task,
                "train_manifest_paths": tm_paths,
                "train_manifest_sha256": tm_shas,
                "expected_train_data_manifest_sha256": train_data_sha,
            }
        else:
            tm_entry = train_manifests["all"]
            cdir = str(tm_entry["checkpoint_dir"])
            tm_p = Path(cdir).parent / "train_manifest.json"
            tm_paths["all"] = str(tm_p)
            tm_shas["all"] = file_sha256(tm_p)
            arm_rec = {
                "arm_id": arm_id,
                "exp_name": spec["exp_name"],
                "provenance_summary": provenance_file,
                "provenance_summary_sha256": file_sha256(provenance_file),
                "frozen_spec": spec,
                "decoding": {
                    "do_sample": decoding.do_sample,
                    "num_beams": decoding.num_beams,
                    "no_repeat_ngram_size": decoding.no_repeat_ngram_size,
                    "max_input_tokens": decoding.max_input_tokens,
                    "max_new_tokens_generate": decoding.max_new_tokens_generate,
                    "max_new_tokens_verify_direct": decoding.max_new_tokens_verify_direct,
                    "max_new_tokens_verify_stcot": decoding.max_new_tokens_verify_stcot,
                    "max_new_tokens_repair": decoding.max_new_tokens_repair,
                    "constrained_decoding": decoding.constrained_decoding,
                    "interleaved_plan_cot": decoding.interleaved_plan_cot,
                    "dtype": decoding.dtype,
                },
                "config_hash": decoding.config_hash(),
                "n_params": meta.get("n_params"),
                "tokenizer_class": tm_entry.get("tokenizer_class"),
                "checkpoint_dir": cdir,
                "checkpoint_hash": meta["checkpoint_hash"],
                "checkpoint_file_sha256": _compute_dir_file_hashes(cdir),
                "train_manifest_paths": tm_paths,
                "train_manifest_sha256": tm_shas,
                "expected_train_data_manifest_sha256": tm_entry.get("data_manifest_sha256"),
            }
        frozen_arms.append(arm_rec)

    freeze = {
        "schema_version": "2.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "seed": int(cfg_data.get("seed", 405106)),
        "dataset_dir": str(ds_root),
        "standard_data_manifest_sha256": file_sha256(dm_path),
        "primary_selection_path": str(ps_path),
        "primary_selection_sha256": file_sha256(ps_path),
        "template_bundle_hash": pb.template_bundle_hash,
        "splits": list(splits),
        "expected_split_quotas": dict(expected_split_quotas or {"generate": 60, "verify": 70, "repair": 70}),
        "non_dense_split_file_sha256": non_dense_hashes,
        "continue_mandatory_on_dense_failure": bool(continue_mandatory_on_dense_failure),
        "require_dense_layer2_parity": True,
        "arms": frozen_arms,
    }
    # Self-verify with the exact same pre-lock validator!
    _validate_freeze_manifest_pre_lock(freeze=freeze, cfg_data=cfg_data, ds_root=ds_root, pb=pb)
    _write_json(output_path, freeze)
    return freeze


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
    # Stages: (1) pre-lock freeze audit -> (2) permanent+mutex locks & resume check -> (3) unseal test_dense -> (4) per-cell eval & SHA-256 -> (5) mark completed.
    if not (unlock_sealed_test and confirm_once):
        raise ContractError(
            "Sealed test evaluation requires BOTH --unlock-sealed-test AND --confirm-once."
        )
    f_path = Path(freeze_manifest_path)
    if not f_path.is_file():
        raise ContractError(f"Missing freeze_manifest.json at {f_path}")
    freeze = _load_json(f_path)
    freeze_sha = file_sha256(f_path)

    ds_root = Path(dataset_dir)
    pb = PromptBuilder()
    # [P1 #2 & #3] Validate ALL non-sealed artifacts, unique arm_ids, checkpoints, and hashes BEFORE locking!
    splits, arms, resolved_specs = _validate_freeze_manifest_pre_lock(
        freeze=freeze, cfg_data=cfg_data, ds_root=ds_root, pb=pb, runner_factory=runner_factory
    )

    out_dir = assert_safe_output_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lk_path = assert_safe_output_path(lock_path)
    lk_path.parent.mkdir(parents=True, exist_ok=True)
    eval_manifest_path = out_dir / "eval_manifest.json"
    eval_manifest_resolved = str(eval_manifest_path.resolve())
    # [P1] Anchor runtime mutex directly beside the permanent lock so even different --output-dir args serialize!
    run_lock_path = lk_path.with_name(lk_path.name + ".run.lock")

    dense_file = (
        Path(sealed_dense_file_override)
        if sealed_dense_file_override is not None
        else Path(cfg_data["ppnl_single_goal_dir"]) / SEALED_DENSE_FILENAME
    )

    # [P1 #4] Exclusive OS process lock preventing concurrent test_once/resume writers!
    run_lock_fh = run_lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(run_lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError(
                f"Another sealed test process currently holds runtime lock {run_lock_path}; concurrent execution forbidden."
            ) from exc

        # Atomic exclusive permanent unseal lock creation (or verified interrupted resume ONLY)
        lock_payload = {
            "freeze_manifest_path": str(f_path),
            "freeze_manifest_sha256": freeze_sha,
            "eval_manifest_path": eval_manifest_resolved,
            "sealed_dense_file": str(dense_file),
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_head(),
            "pid": os.getpid(),
        }
        try:
            with open(lk_path, "x", encoding="utf-8") as fh:
                fh.write(json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            lock_sha = file_sha256(lk_path)
            resumed = False
        except FileExistsError:
            if not resume_interrupted:
                raise ContractError(
                    f"Sealed test lock already exists at {lk_path}! Double-open is strictly forbidden."
                )
            lk_check = assert_sealed_test_lock_valid(lk_path, expected_freeze_sha256=freeze_sha)
            bound_em = lk_check["lock_data"].get("eval_manifest_path")
            if bound_em is not None and str(Path(bound_em).resolve()) != eval_manifest_resolved:
                raise ContractError(
                    f"Resume output_dir mismatch: lock {lk_path} is permanently bound to {bound_em}, "
                    f"not {eval_manifest_resolved}."
                )
            if eval_manifest_path.is_file():
                assert_sealed_test_lock_valid(
                    lk_path, expected_freeze_sha256=freeze_sha, eval_manifest_path=eval_manifest_path
                )
                lock_sha = lk_check["lock_sha256"]
                resumed = True
            else:
                if bound_em is None:
                    raise ContractError(
                        f"Cannot initialize missing eval_manifest at {eval_manifest_path}: lock {lk_path} has no bound eval_manifest_path."
                    )
                # Crash window recovery: permanent lock was written and bound to THIS exact freeze_sha & eval_manifest_path
                # before the initial eval_manifest.json could be persisted -> safely initialize manifest!
                lock_sha = lk_check["lock_sha256"]
                resumed = False

        if resumed:
            eval_manifest = _load_json(eval_manifest_path)
            # [P1 #4 & P2] Verify EVERY completed summary, diagnostics, AND exact full pred_files_sha256 set!
            for cell_key, cinfo in list((eval_manifest.get("completed") or {}).items()):
                sp_file = Path(cinfo["summary_path"])
                if not sp_file.is_file() or file_sha256(sp_file) != cinfo["summary_sha256"]:
                    raise ContractError(
                        f"Resume integrity failure for {cell_key}: {sp_file} missing or summary_sha256 mismatch."
                    )
                if cinfo.get("diagnostics_path") and cinfo.get("diagnostics_sha256"):
                    dp_file = Path(cinfo["diagnostics_path"])
                    if not dp_file.is_file() or file_sha256(dp_file) != cinfo["diagnostics_sha256"]:
                        raise ContractError(
                            f"Resume integrity failure for {cell_key}: {dp_file} missing or diagnostics_sha256 mismatch."
                        )
                arm_id_k = cell_key.split(":", 1)[0]
                if arm_id_k not in resolved_specs:
                    raise ContractError(f"Resume integrity failure: unknown arm_id {arm_id_k!r} in completed.")
                expected_preds = set(_expected_pred_filenames(resolved_specs[arm_id_k]))
                recorded_preds = cinfo.get("pred_files_sha256")
                if not isinstance(recorded_preds, dict) or set(recorded_preds.keys()) != expected_preds:
                    raise ContractError(
                        f"Resume integrity failure for {cell_key}: pred_files_sha256 keys "
                        f"{sorted(recorded_preds.keys()) if isinstance(recorded_preds, dict) else None} != expected {sorted(expected_preds)}."
                    )
                for fname, exp_sha in recorded_preds.items():
                    pf = sp_file.parent / fname
                    if not pf.is_file() or file_sha256(pf) != exp_sha:
                        raise ContractError(
                            f"Resume integrity failure for {cell_key}: {pf} missing or pred_files_sha256 mismatch."
                        )
        else:
            # [P1 #2] Atomically persist initial immutable eval_manifest IMMEDIATELY after lock creation (BEFORE dense build)!
            eval_manifest = {
                "status": "unsealing_dense" if "test_dense" in splits else "in_progress",
                "freeze_manifest_path": str(f_path),
                "freeze_manifest_sha256": freeze_sha,
                "lock_path": str(lk_path),
                "lock_sha256": lock_sha,
                "dense_unseal_status": "pending" if "test_dense" in splits else "not_requested",
                "dense_unseal_meta": None,
                "dense_layer2_parity": None,
                "skipped_splits": {},
                "splits": splits,
                "arms": arms,
                "completed": {},
                "hardware": collect_hardware_profile(),
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _write_json(eval_manifest_path, eval_manifest)

        # Construct & verify test_dense STRICTLY AFTER lock & eval_manifest exist
        active_splits = list(splits)
        require_dense_parity = bool(freeze.get("require_dense_layer2_parity", False))
        if "test_dense" in splits:
            if "test_dense" in (eval_manifest.get("skipped_splits") or {}):
                active_splits = [sp for sp in active_splits if sp != "test_dense"]
            else:
                dense_ok, existing_dm = _is_dense_build_complete(ds_root)
                try:
                    if not dense_ok:
                        dense_meta = build_sealed_dense_split(
                            dataset_dir=ds_root,
                            dense_json_path=dense_file,
                            lock_path=lk_path,
                            base_seed=int(freeze.get("seed", cfg_data.get("seed", 405106))),
                        )
                    else:
                        dense_meta = eval_manifest.get("dense_unseal_meta") or existing_dm
                    dense_parity = eval_manifest.get("dense_layer2_parity")
                    if dense_parity is None:
                        dense_parity = _run_dense_layer2_parity(
                            ds_root, cfg_data.get("ppnl_executor_path"), require_parity=require_dense_parity
                        )
                    eval_manifest["dense_unseal_status"] = "completed"
                    eval_manifest["dense_unseal_meta"] = dense_meta
                    eval_manifest["dense_layer2_parity"] = dense_parity
                    eval_manifest["status"] = "in_progress"
                    _write_json(eval_manifest_path, eval_manifest)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    _write_json(
                        out_dir / "sealed_test_failure.json",
                        {
                            "status": "failed_dense_unseal",
                            "error": err_msg,
                            "freeze_manifest_sha256": freeze_sha,
                            "lock_sha256": lock_sha,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    eval_manifest["dense_unseal_status"] = "failed"
                    eval_manifest["dense_unseal_error"] = err_msg
                    if freeze.get("continue_mandatory_on_dense_failure", False):
                        eval_manifest.setdefault("skipped_splits", {})["test_dense"] = err_msg
                        eval_manifest["status"] = "in_progress"
                        _write_json(eval_manifest_path, eval_manifest)
                        active_splits = [sp for sp in active_splits if sp != "test_dense"]
                    else:
                        eval_manifest["status"] = "failed_dense_unseal"
                        _write_json(eval_manifest_path, eval_manifest)
                        raise

        expected_quotas = freeze.get("expected_split_quotas")
        non_dense_hashes = freeze.get("non_dense_split_file_sha256") or {}

        for arm in arms:
            arm_id = str(arm["arm_id"])
            spec = resolved_specs[arm_id]
            pending_splits = [sp for sp in active_splits if f"{arm_id}:{sp}" not in eval_manifest["completed"]]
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
                # [P1 #3] Runtime cryptographic binding verification on the actually loaded runner!
                if runner_factory is None:
                    if arm.get("checkpoint_hash") and runner.checkpoint_hash != arm["checkpoint_hash"]:
                        raise ContractError(
                            f"Arm {arm_id!r} loaded checkpoint_hash mismatch: "
                            f"{runner.checkpoint_hash} != {arm['checkpoint_hash']}"
                        )
                    if arm.get("tokenizer_class") and hasattr(runner, "tokenizer"):
                        actual_tok_cls = type(runner.tokenizer).__name__
                        if actual_tok_cls != arm["tokenizer_class"]:
                            raise ContractError(
                                f"Arm {arm_id!r} tokenizer_class mismatch: {actual_tok_cls} != {arm['tokenizer_class']}"
                            )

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
                        n_params=arm.get("n_params"),
                        expected_quotas=expected_quotas,
                        expected_file_sha256=non_dense_hashes.get(sp),
                        lock_path=lk_path,
                        eval_manifest_path=eval_manifest_path,
                    )
                    pred_hashes: Dict[str, str] = {}
                    for fname in _expected_pred_filenames(spec):
                        pf = arm_out / fname
                        if not pf.is_file():
                            raise ContractError(f"Missing expected prediction file {pf} after evaluating {arm_id}:{sp}")
                        pred_hashes[fname] = file_sha256(pf)
                    eval_manifest["completed"][f"{arm_id}:{sp}"] = {
                        "summary_path": str(arm_out / "eval_summary.json"),
                        "summary_sha256": file_sha256(arm_out / "eval_summary.json"),
                        "diagnostics_path": str(arm_out / "diagnostics.json"),
                        "diagnostics_sha256": file_sha256(arm_out / "diagnostics.json"),
                        "pred_files_sha256": pred_hashes,
                        "checkpoint_hash": summary["checkpoint_hash"],
                        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    _write_json(eval_manifest_path, eval_manifest)
            finally:
                del runner
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()

        eval_manifest["status"] = (
            "completed_without_dense" if eval_manifest.get("skipped_splits") else "completed"
        )
        eval_manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(eval_manifest_path, eval_manifest)
        return eval_manifest
    finally:
        try:
            fcntl.flock(run_lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            run_lock_fh.close()


def main() -> None:
    """Unified CLI driver for `inner_val` tuning, formal `dev` selection, `train-only`, and Step 5 `test_once`."""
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
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Fit on full train with eval_split=None, save checkpoints & train_only_summary.json, and exit WITHOUT reading dev.",
    )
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

    # Sealed one-shot test & freeze builder action
    parser.add_argument("--build-freeze-manifest", action="store_true")
    parser.add_argument(
        "--arm-spec",
        action="append",
        default=[],
        help="Repeatable `arm_id=run_dir` entry for --build-freeze-manifest.",
    )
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

    if args.build_freeze_manifest:
        if not args.arm_spec:
            raise ContractError("--build-freeze-manifest requires at least one --arm-spec arm_id=run_dir.")
        pairs: List[Tuple[str, str]] = []
        for item in args.arm_spec:
            if "=" not in item:
                raise ContractError(f"Invalid --arm-spec {item!r}; expected arm_id=run_dir.")
            aid, rdir = item.split("=", 1)
            pairs.append((aid.strip(), rdir.strip()))
        fm = build_freeze_manifest(
            cfg_data=cfg_data,
            dataset_dir=dataset_dir,
            arm_run_dirs=pairs,
            output_path=args.freeze_manifest,
            primary_selection_path=args.primary_selection,
            lock_path=args.lock_path,
        )
        print(
            json.dumps(
                {
                    "freeze_manifest_path": args.freeze_manifest,
                    "freeze_manifest_sha256": file_sha256(args.freeze_manifest),
                    "n_arms": len(fm["arms"]),
                    "arm_ids": [a["arm_id"] for a in fm["arms"]],
                    "splits": fm["splits"],
                },
                indent=2,
            )
        )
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
        eval_split_override=None if args.train_only else args.eval_split,
        eval_split_none=args.train_only or args.eval_split_none or (args.mode == "dev" and args.eval_split is None),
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

    if args.train_only:
        try:
            train_only_summary = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "mode": args.mode,
                "train_only": True,
                "exp_id": spec.get("exp_id", spec["exp_name"]),
                "exp_name": spec["exp_name"],
                "data_profile": spec.get("data_profile", "standard"),
                "train_dataset_dir": str(train_dataset_dir),
                "train_data_manifest_sha256": file_sha256(Path(train_dataset_dir) / "data_manifest.json"),
                "eval_dataset_dir": str(eval_dataset_dir),
                "model_key": spec["model_key"],
                "model_id": spec["model_id"],
                "n_params": n_params,
                "checkpoint_hash": runner.checkpoint_hash,
                "config_hash": runner.config_hash,
                "template_bundle_hash": pb.template_bundle_hash,
                "spec": dict(spec),
                "train_manifests": train_manifests,
            }
            _write_json(run_dir / "train_only_summary.json", train_only_summary)
        finally:
            del runner
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
        print(
            f"[train_only] {run_name} ({spec['model_id']}) trained on {train_dataset_dir} (eval_split=None, 0 dev reads): "
            f"checkpoint_hash={train_only_summary['checkpoint_hash'][:12]}..."
        )
        return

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
            lock_path=args.lock_path,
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
