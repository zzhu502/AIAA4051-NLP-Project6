#!/usr/bin/env python3
"""Stage 6.2 Post-Diagnostic Innovation Runner (CPAT + Grid-Only + Grid+CPAT + dev Feedback Probe).

Strict experimental hygiene & isolation guarantees:
- NEVER modifies sealed `artifacts/formal/run_formal_v22/` or `artifacts/formal/tier2_stage6/`.
- Hard `--splits` gate (default: `["dev"]`): `test_id` / `test_ood` files are NEVER opened or
  loaded when `--splits dev` is used.
- Strict checkpoint reuse validation covering track, dataset SHA-256, `prompt_template_bundle_hash`,
  `grid_representation`, `coord_null_seed`, `coord_null_ids_hash`, LR, BS/GA, epochs <= 3.0, and seed.
- All `S+` branches (including `arm5_splus_soft_tabu` and cross-verifier fixed-candidate audit)
  execute strictly inside `forbid_online_executor()` with hard-ban set `H = empty`.
- All `E+` branches enforce `K=1 -> K=2` zero-regression invariants and formal post-decoding
  certification against hard-ban violations.
- Separate cost accounting in `output_dir/cost_ledger_stage62.jsonl` with VRAM reported in MiB.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from p6_core import (
    ContractError,
    CostLedger,
    CostRecord,
    Feedback,
    ModelCallResult,
    TaskView,
    build_executor_feedback,
    compute_k1_to_k2_transitions,
    derive_seed,
    execute,
    extract_self_feedback,
    file_sha256,
    forbid_online_executor,
    paired_cluster_bootstrap_ci,
    parse_cot_verdict,
    parse_plan,
    score_controlled_repair,
    score_end_to_end,
    score_verification,
)
from p6_models import ModelRunner, PipelineConfig, PromptBuilder, run_controlled_repair_panel
from p6_models.cpat import (
    TabuEdge,
    extract_cpat_tabu_edge,
    extract_whole_path_ban_edge,
    invoke_repair_with_cpat,
    route_violates_hard_bans,
)
from p6_models.dataset_io import SplitBundle, load_split_bundle
from p6_models.hf_runner import compute_checkpoint_hash
from p6_models.reporting import paired_route_bootstrap_from_scores
from run_formal_track import (
    _collect_hardware_profile_safe,
    _default_hf_runner_factory,
    _default_hf_trainer,
    _git_commit_or_none,
    _release_runner,
    _write_json,
    _write_jsonl,
    evaluate_system_on_split,
)

ALL_COMPONENTS: Tuple[str, ...] = ("cpat", "grid_only", "grid_cpat", "dev_fb_probe")
_HF_CKPT_FILES: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
)


def _fmt_pct(val: Optional[float], digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_ci_pp(ci: Optional[Mapping[str, Any]]) -> str:
    if not ci:
        return "—"
    return f"{ci['point_diff']*100:+.2f}pp [{ci['ci_low']*100:+.2f}, {ci['ci_high']*100:+.2f}]"


def _manhattan_path(start: Sequence[int], goal: Sequence[int], *, row_first: bool = True) -> List[str]:
    r0, c0 = int(start[0]), int(start[1])
    r1, c1 = int(goal[0]), int(goal[1])
    v = (["down"] * (r1 - r0)) if r1 >= r0 else (["up"] * (r0 - r1))
    h = (["right"] * (c1 - c0)) if c1 >= c0 else (["left"] * (c0 - c1))
    return (v + h) if row_first else (h + v)


def compute_manhattan_detour_stats(
    bundle: SplitBundle,
    gen_predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Measure Row-First / Col-First obstacle-blind baselines and true obstacle-detour solves."""
    preds_by_id = {p["sample_id"]: p for p in gen_predictions}
    n_total = len(bundle.samples_by_task["generate"])
    rf_ok = cf_ok = model_ok = model_feas = eq_rf = eq_cf = 0
    detour_rf_fails = detour_both_fail = rf_fail_total = both_fail_total = collision_fails = 0

    for rec in bundle.samples_by_task["generate"]:
        sid = rec["sample_id"]
        tv = bundle.tasks_by_hash[rec["task_hash"]]
        rf = _manhattan_path(tv.start, tv.goal, row_first=True)
        cf = _manhattan_path(tv.start, tv.goal, row_first=False)
        rf_v = execute(tv, rf).valid
        cf_v = execute(tv, cf).valid
        rf_ok += int(rf_v)
        cf_ok += int(cf_v)
        if not rf_v:
            rf_fail_total += 1
        if (not rf_v) and (not cf_v):
            both_fail_total += 1

        pred = preds_by_id.get(sid)
        if not pred or pred.get("status") != "ok" or pred.get("final_actions") is None:
            continue
        acts = list(pred["final_actions"])
        fexec = pred.get("final_execution") or execute(tv, acts).to_dict()
        ok = bool(fexec["valid"])
        feas = bool(fexec["feasible"])
        model_ok += int(ok)
        model_feas += int(feas)
        eq_rf += int(acts == rf)
        eq_cf += int(acts == cf)
        if ok and (not rf_v):
            detour_rf_fails += 1
        if ok and (not rf_v) and (not cf_v):
            detour_both_fail += 1
        if (not ok) and fexec.get("reason") == "collision":
            collision_fails += 1

    return {
        "n_total": n_total,
        "row_first_valid": rf_ok,
        "col_first_valid": cf_ok,
        "model_valid": model_ok,
        "model_feasible": model_feas,
        "exact_match_row_first": eq_rf,
        "exact_match_col_first": eq_cf,
        "rf_fail_maps": rf_fail_total,
        "detour_solved_when_rf_fails": detour_rf_fails,
        "both_l_fail_maps": both_fail_total,
        "detour_solved_when_both_l_fail": detour_both_fail,
        "collision_fails": collision_fails,
    }


def _extract_manifest_mask_hash(manifest: Mapping[str, Any]) -> Optional[str]:
    de = manifest.get("data_export") or {}
    if isinstance(de.get("train"), Mapping) and de["train"].get("coord_null_ids_hash"):
        return str(de["train"]["coord_null_ids_hash"])
    te = manifest.get("train_export") or {}
    if te.get("coord_null_ids_hash"):
        return str(te["coord_null_ids_hash"])
    return None


def _extract_manifest_train_token_stats(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    de = manifest.get("data_export") or {}
    if isinstance(de.get("train_token_stats"), Mapping):
        return dict(de["train_token_stats"])
    if isinstance(manifest.get("train_token_stats"), Mapping):
        return dict(manifest["train_token_stats"])
    return {}


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _resolve_manifest_dtype_str(manifest: Mapping[str, Any]) -> str:
    mi = manifest.get("model_info") or {}
    cfg = manifest.get("config") or {}
    if "bf16_active" in mi:
        use_bf16 = bool(mi["bf16_active"])
    else:
        use_bf16 = bool(cfg.get("bf16", False))
    return "bfloat16" if use_bf16 else "float32"


def _verify_checkpoint_disk_hash(final_dir: Path, manifest: Mapping[str, Any]) -> str:
    """Recompute local HF checkpoint SHA-256 on disk and verify against train_manifest.json."""
    expected_hash = manifest.get("checkpoint_hash")
    if not isinstance(expected_hash, str) or not expected_hash.strip():
        raise ContractError(f"Missing or empty checkpoint_hash in train_manifest for {final_dir}")
    if not any((final_dir / fname).is_file() for fname in _HF_CKPT_FILES):
        raise ContractError(
            f"Checkpoint directory {final_dir} contains none of the verifiable HF checkpoint files {_HF_CKPT_FILES}."
        )
    dtype_str = _resolve_manifest_dtype_str(manifest)
    actual_hash = compute_checkpoint_hash(final_dir, None, dtype_str=dtype_str)
    if actual_hash != expected_hash:
        raise ContractError(
            f"Checkpoint weight hash mismatch for {final_dir}: "
            f"computed={actual_hash} != manifest={expected_hash} (dtype={dtype_str})"
        )
    return actual_hash


def _replay_reused_grid_train_cost(
    ledger: CostLedger,
    *,
    manifest: Mapping[str, Any],
    device_bucket: str,
    condition_label: str,
    source_ckpt_dir: Path,
) -> None:
    """Replay historical Grid-Only training spend as cache_hit=True (standalone-equivalent only)."""
    tm = manifest.get("training_metrics") or {}
    cfg = manifest.get("config") or {}
    wall_s = float(tm.get("wall_seconds") or 0.0)
    g_steps = int(tm.get("global_steps") or 0)
    if wall_s <= 0.0 or g_steps <= 0:
        return
    est_in = int(tm.get("est_input_tokens") or 0)
    est_tgt = int(tm.get("est_target_tokens") or 0)
    task_subset = str(cfg.get("task_subset") or "all")
    model_id = str(cfg.get("model_id") or "")
    regime = str(cfg.get("training_regime") or "")
    src_cond = str(cfg.get("condition_label") or condition_label)

    if manifest.get("pilot_resumed") and int(tm.get("pilot_steps") or 0) > 0:
        p_steps = int(tm["pilot_steps"])
        r_steps = int(tm.get("resumed_steps") or max(0, g_steps - p_steps))
        p_wall = float(tm.get("pilot_wall_seconds") or 0.0)
        r_wall = float(tm.get("resumed_wall_seconds") or max(0.0, wall_s - p_wall))
        p_frac = p_steps / max(g_steps, 1)
        p_in, p_tgt = int(round(est_in * p_frac)), int(round(est_tgt * p_frac))
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}:pilot:reused",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                shared_source_condition=src_cond,
                cache_hit=True,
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
                    "reused_from_dir": str(source_ckpt_dir),
                },
            )
        )
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}:resume:reused",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                shared_source_condition=src_cond,
                cache_hit=True,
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
                    "reused_from_dir": str(source_ckpt_dir),
                },
            )
        )
    else:
        ledger.add(
            CostRecord(
                call_id=f"train:{condition_label}:{task_subset}:reused",
                device_bucket=device_bucket,
                phase="train",
                condition=condition_label,
                shared_source_condition=src_cond,
                cache_hit=True,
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
                    "reused_from_dir": str(source_ckpt_dir),
                },
            )
        )


def validate_stage62_checkpoint(
    *,
    ckpt_root: Path,
    expected_track: str,
    expected_data_manifest_sha256: str,
    expected_template_bundle_hash: str,
    expected_model_id: str,
    expected_training_regime: str,
    expected_task_subset: str,
    expected_verify_cot_style: Optional[str],
    expected_repair_use_state: bool,
    expected_numbered_actions: bool,
    expected_grid_representation: str,
    expected_coord_null_ratio: float,
    expected_coord_null_seed: int,
    expected_coord_null_ids_hash: Optional[str],
    expected_learning_rate: float,
    expected_batch_size: int,
    expected_grad_accum: int,
    expected_epochs: float,
    expected_seed: int,
    strict: bool = False,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Strict checkpoint reuse guard verifying config, template, 210-sample mask, and disk weight SHA-256."""
    final_dir = ckpt_root / "final_model"
    manifest_file = ckpt_root / "train_manifest.json"
    if not (final_dir.is_dir() and manifest_file.is_file()):
        if strict:
            raise ContractError(
                f"Required checkpoint missing at {ckpt_root} "
                f"(final_model exists={final_dir.is_dir()}, train_manifest.json exists={manifest_file.is_file()})."
            )
        return None

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("is_resumable_pilot"):
        if strict:
            raise ContractError(f"Required checkpoint {ckpt_root} is an unfinished resumable pilot.")
        return None

    cfg = manifest.get("config", {})
    if cfg.get("track") != expected_track:
        raise ContractError(
            f"Track isolation violation for checkpoint {ckpt_root}: "
            f"track={cfg.get('track')!r} != {expected_track!r}"
        )
    if manifest.get("data_manifest_sha256") != expected_data_manifest_sha256:
        raise ContractError(
            f"Dataset SHA-256 mismatch for checkpoint {ckpt_root}: "
            f"{manifest.get('data_manifest_sha256')} != {expected_data_manifest_sha256}"
        )

    ep_cfg = float(cfg.get("num_train_epochs", 99.0))
    ep_done = float(manifest.get("training_metrics", {}).get("epochs_completed", ep_cfg))
    if ep_cfg > 3.0 or ep_done > 3.0 + 1e-3:
        raise ContractError(f"Checkpoint {ckpt_root} violates <=3.0 epoch limit: cfg={ep_cfg}, done={ep_done}")

    # Always recompute disk weight fingerprint via compute_checkpoint_hash (tamper/corruption is fatal)
    _verify_checkpoint_disk_hash(final_dir, manifest)

    def _same_model(a: str, b: str) -> bool:
        return a == b or (bool(Path(a).name) and Path(a).name == Path(b).name)

    found_grid_rep = cfg.get("grid_representation") or "coords"
    found_mask_hash = _extract_manifest_mask_hash(manifest)

    mismatches: List[str] = []
    if not _same_model(str(cfg.get("model_id", "")), expected_model_id):
        mismatches.append(f"model_id={cfg.get('model_id')!r}!={expected_model_id!r}")
    if manifest.get("prompt_template_bundle_hash") != expected_template_bundle_hash:
        mismatches.append(
            f"template_hash={manifest.get('prompt_template_bundle_hash')!r}!={expected_template_bundle_hash!r}"
        )
    if cfg.get("training_regime") != expected_training_regime:
        mismatches.append(f"training_regime={cfg.get('training_regime')!r}!={expected_training_regime!r}")
    if cfg.get("task_subset") != expected_task_subset:
        mismatches.append(f"task_subset={cfg.get('task_subset')!r}!={expected_task_subset!r}")
    if cfg.get("verify_cot_style") != expected_verify_cot_style:
        mismatches.append(f"verify_cot_style={cfg.get('verify_cot_style')!r}!={expected_verify_cot_style!r}")
    if bool(cfg.get("repair_use_state")) != bool(expected_repair_use_state):
        mismatches.append(f"repair_use_state={cfg.get('repair_use_state')!r}!={expected_repair_use_state!r}")
    if bool(cfg.get("numbered_actions")) != bool(expected_numbered_actions):
        mismatches.append(f"numbered_actions={cfg.get('numbered_actions')!r}!={expected_numbered_actions!r}")
    if found_grid_rep != expected_grid_representation:
        mismatches.append(f"grid_representation={found_grid_rep!r}!={expected_grid_representation!r}")
    if abs(float(cfg.get("coord_null_ratio", -1.0)) - expected_coord_null_ratio) >= 1e-9:
        mismatches.append(f"coord_null_ratio={cfg.get('coord_null_ratio')!r}!={expected_coord_null_ratio!r}")
    if int(cfg.get("coord_null_seed", -1)) != int(expected_coord_null_seed):
        mismatches.append(f"coord_null_seed={cfg.get('coord_null_seed')!r}!={expected_coord_null_seed!r}")
    if expected_coord_null_ids_hash is not None:
        if found_mask_hash != expected_coord_null_ids_hash:
            mismatches.append(f"coord_null_ids_hash={found_mask_hash!r}!={expected_coord_null_ids_hash!r}")
    elif expected_coord_null_ratio > 0.0 and not found_mask_hash:
        mismatches.append("coord_null_ids_hash missing in train_manifest")
    if abs(float(cfg.get("learning_rate", -1.0)) - expected_learning_rate) >= 1e-12:
        mismatches.append(f"learning_rate={cfg.get('learning_rate')!r}!={expected_learning_rate!r}")
    if int(cfg.get("per_device_train_batch_size", -1)) != int(expected_batch_size):
        mismatches.append(f"batch_size={cfg.get('per_device_train_batch_size')!r}!={expected_batch_size!r}")
    if int(cfg.get("gradient_accumulation_steps", -1)) != int(expected_grad_accum):
        mismatches.append(f"grad_accum={cfg.get('gradient_accumulation_steps')!r}!={expected_grad_accum!r}")
    if abs(ep_cfg - expected_epochs) >= 1e-9:
        mismatches.append(f"epochs={ep_cfg!r}!={expected_epochs!r}")
    if int(cfg.get("seed", -1)) != int(expected_seed):
        mismatches.append(f"seed={cfg.get('seed')!r}!={expected_seed!r}")

    if mismatches:
        if strict:
            raise ContractError(
                f"Strict checkpoint validation failed for {ckpt_root}: {'; '.join(mismatches)}"
            )
        return None
    return final_dir, manifest


def _log_model_call(
    ledger: CostLedger,
    *,
    call_id: str,
    device_bucket: str,
    condition: str,
    sample_id: str,
    call: ModelCallResult,
    cache_hit: bool = False,
    shared_source_condition: Optional[str] = None,
) -> None:
    ledger.add(
        CostRecord(
            call_id=call_id,
            device_bucket=device_bucket,
            phase="infer",
            condition=condition,
            sample_id=sample_id,
            shared_source_condition=shared_source_condition,
            cache_hit=cache_hit,
            input_tokens=call.input_tokens or 0,
            output_tokens=call.output_tokens or 0,
            wall_ms=call.latency_ms,
            model_calls=1,
            executor_calls_online=0,
            executor_calls_offline=0,
        )
    )


def _log_executor_call(
    ledger: CostLedger,
    *,
    call_id: str,
    condition: str,
    sample_id: str,
    online: bool,
) -> None:
    ledger.add(
        CostRecord(
            call_id=call_id,
            device_bucket="cpu",
            phase="infer" if online else "eval_offline",
            condition=condition,
            sample_id=sample_id,
            cache_hit=False,
            wall_ms=0.0,
            model_calls=0,
            executor_calls_online=1 if online else 0,
            executor_calls_offline=0 if online else 1,
        )
    )


def _run_cpat_repair_chain_for_sample(
    *,
    sid: str,
    task: TaskView,
    initial_actions: Sequence[str],
    arm_kind: str,  # "greedy_E" | "grammar_E" | "wholepath_E" | "cpat_E" | "splus_base" | "splus_soft"
    runner: ModelRunner,
    pb: PromptBuilder,
    ledger: CostLedger,
    condition: str,
    run_id: str,
    device_bucket: str,
    cot_style: str,
    numbered_actions: bool,
    k_rounds: int,
    soft_lambda: float,
    cpat_repair_fn: Callable[..., Tuple[ModelCallResult, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Execute 1..K rounds of repair under one CPAT experimental arm for a single sample."""
    is_s_branch = arm_kind in ("splus_base", "splus_soft")
    current_actions: List[str] = list(initial_actions)
    hard_bans: Set[TabuEdge] = set()
    soft_penalties: Dict[TabuEdge, float] = {}
    round_logs: List[Dict[str, Any]] = []
    round1_actions: Optional[List[str]] = None

    total_hard_triggered = 0
    total_soft_changed = 0
    total_infeasible = 0

    for r_idx in range(1, k_rounds + 1):
        round_entry: Dict[str, Any] = {
            "round": r_idx,
            "input_actions": list(current_actions),
            "triggered_repair": False,
            "stop_reason": None,
            "feedback": None,
            "added_hard_edge": None,
            "added_soft_edge": None,
            "repair_status": None,
            "repair_raw_text": None,
            "telemetry": None,
            "output_actions": list(current_actions),
        }

        fb: Optional[Feedback] = None
        if is_s_branch:
            with forbid_online_executor("S+ CPAT branch must never invoke online executor"):
                v_prompt = pb.render_verify(
                    task, current_actions, cot_style=cot_style, numbered_actions=numbered_actions
                )
                v_req = f"{run_id}:{condition}:{sid}:r{r_idx}:ver"
                v_call = runner.verify_plan(
                    task, current_actions, v_prompt, sample_id=sid, request_id=v_req
                )
                _log_model_call(
                    ledger,
                    call_id=v_req,
                    device_bucket=device_bucket,
                    condition=condition,
                    sample_id=sid,
                    call=v_call,
                )
                round_entry["verify_raw_text"] = v_call.raw_text
                if v_call.status != "ok" or v_call.raw_text is None:
                    round_entry["stop_reason"] = "verify_inference_error"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break

                parsed = parse_cot_verdict(
                    v_call.raw_text,
                    len(current_actions),
                    style=cot_style,
                    public_start=task.start,
                    candidate_actions=current_actions,
                )
                if not parsed.parse_ok:
                    round_entry["stop_reason"] = "verify_parse_error"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break
                if parsed.valid is True:
                    round_entry["stop_reason"] = "predicted_valid_early_stop"
                    round_logs.append(round_entry)
                    if r_idx == 1:
                        round1_actions = list(current_actions)
                    break
                fb = extract_self_feedback(parsed, current_actions, format_name="state")
        else:
            exec_req = f"{run_id}:{condition}:{sid}:r{r_idx}:exec_online"
            cur_exec = execute(task, current_actions)
            _log_executor_call(ledger, call_id=exec_req, condition=condition, sample_id=sid, online=True)
            round_entry["online_exec_valid"] = cur_exec.valid
            if cur_exec.valid:
                round_entry["stop_reason"] = "executor_valid_early_stop"
                round_logs.append(round_entry)
                if r_idx == 1:
                    round1_actions = list(current_actions)
                break
            fb = build_executor_feedback(cur_exec, format_name="state")

        assert fb is not None
        round_entry["triggered_repair"] = True
        round_entry["feedback"] = fb.to_dict()

        # Accumulate per-sample tabu edges strictly according to arm definition
        if arm_kind == "wholepath_E":
            edge = extract_whole_path_ban_edge(current_actions)
            if edge is not None:
                hard_bans.add(edge)
                round_entry["added_hard_edge"] = edge.to_dict()
        elif arm_kind == "cpat_E":
            edge = extract_cpat_tabu_edge(current_actions, fb)
            if edge is not None:
                hard_bans.add(edge)
                round_entry["added_hard_edge"] = edge.to_dict()
        elif arm_kind == "splus_soft":
            # S+ ALWAYS keeps hard_bans EMPTY! Soft penalty ONLY on gate-passed self-diagnosis.
            if fb.coords_usable:
                edge = extract_cpat_tabu_edge(current_actions, fb)
                if edge is not None:
                    soft_penalties[edge] = soft_penalties.get(edge, 0.0) + 1.0
                    round_entry["added_soft_edge"] = edge.to_dict()

        r_prompt = pb.render_repair(
            task,
            current_actions,
            fb,
            use_state_template=True,
            numbered_actions=numbered_actions,
        )
        r_req = f"{run_id}:{condition}:{sid}:r{r_idx}:rep"

        telemetry: Dict[str, Any] = {
            "hard_ban_count": len(hard_bans),
            "soft_penalty_count": len(soft_penalties),
            "hard_ban_triggered_steps": 0,
            "soft_penalty_changed_steps": 0,
            "cpat_infeasible": False,
            "infeasible_reason": None,
        }

        if arm_kind in ("greedy_E", "splus_base"):
            if is_s_branch:
                with forbid_online_executor("S+ baseline repair must never invoke online executor"):
                    r_call = runner.repair_plan(
                        task, current_actions, fb, r_prompt, sample_id=sid, request_id=r_req
                    )
            else:
                r_call = runner.repair_plan(
                    task, current_actions, fb, r_prompt, sample_id=sid, request_id=r_req
                )
        else:
            eff_hard = set() if is_s_branch else set(hard_bans)
            eff_soft = dict(soft_penalties) if is_s_branch else {}
            eff_lam = soft_lambda if is_s_branch else 0.0
            if is_s_branch:
                with forbid_online_executor("S+ soft-CPAT repair must never invoke online executor"):
                    r_call, telemetry = cpat_repair_fn(
                        runner,
                        prompt=r_prompt,
                        request_id=r_req,
                        hard_bans=eff_hard,
                        soft_penalties=eff_soft,
                        soft_lambda=eff_lam,
                    )
            else:
                r_call, telemetry = cpat_repair_fn(
                    runner,
                    prompt=r_prompt,
                    request_id=r_req,
                    hard_bans=eff_hard,
                    soft_penalties=eff_soft,
                    soft_lambda=eff_lam,
                )

        _log_model_call(
            ledger,
            call_id=r_req,
            device_bucket=device_bucket,
            condition=condition,
            sample_id=sid,
            call=r_call,
        )
        round_entry["repair_status"] = r_call.status
        round_entry["repair_error_code"] = r_call.error_code
        round_entry["repair_raw_text"] = r_call.raw_text
        round_entry["telemetry"] = telemetry

        total_hard_triggered += int(telemetry.get("hard_ban_triggered_steps", 0))
        total_soft_changed += int(telemetry.get("soft_penalty_changed_steps", 0))
        if telemetry.get("cpat_infeasible"):
            total_infeasible += 1

        if r_call.status != "ok" or r_call.raw_text is None:
            round_entry["stop_reason"] = (
                "cpat_infeasible" if telemetry.get("cpat_infeasible") else "repair_inference_error"
            )
            round_entry["output_actions"] = list(current_actions)
            round_logs.append(round_entry)
            if r_idx == 1:
                round1_actions = list(current_actions)
            break

        new_actions = parse_plan(r_call.raw_text)
        # Formal post-decoding guarantee check for E+ hard-ban arms
        if (not is_s_branch) and hard_bans and route_violates_hard_bans(new_actions, hard_bans):
            raise ContractError(
                f"CPAT formal guarantee violated for {sid} round {r_idx}: "
                f"output {new_actions} violates hard_bans={hard_bans}"
            )

        current_actions = new_actions
        round_entry["output_actions"] = list(current_actions)
        round_logs.append(round_entry)
        if r_idx == 1:
            round1_actions = list(current_actions)

    if round1_actions is None:
        round1_actions = list(current_actions)

    return {
        "final_actions": current_actions,
        "round1_actions": round1_actions,
        "rounds": round_logs,
        "hard_ban_triggered_steps": total_hard_triggered,
        "soft_penalty_changed_steps": total_soft_changed,
        "cpat_infeasible_calls": total_infeasible,
    }


def _compute_repeat_diagnostics(
    g_preds: Sequence[Mapping[str, Any]],
    arm_preds: Sequence[Mapping[str, Any]],
    task_lookup: Mapping[str, TaskView],
    manifest_records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute exact-route repeat & error-prefix repeat statistics on G-failed samples."""
    g_by_id = {p["sample_id"]: p for p in g_preds}
    a_by_id = {p["sample_id"]: p for p in arm_preds}
    rec_by_id = {r["sample_id"]: r for r in manifest_records}

    n_fail = 0
    r1_exact_rep = 0
    r1_err_prefix_rep = 0
    r1_triggered = 0
    r1_rescued = 0
    k2_rescued = 0

    for sid, gp in g_by_id.items():
        if gp.get("status") != "ok" or gp.get("final_execution") is None:
            continue
        if gp["final_execution"]["valid"]:
            continue
        n_fail += 1
        g_acts = list(gp["final_actions"])
        g_step = gp["final_execution"]["step"]
        g_reason = gp["final_execution"]["reason"]

        ap = a_by_id[sid]
        r1_acts = list(ap["round1_actions"])
        rounds = ap.get("rounds") or []
        if rounds and rounds[0].get("triggered_repair"):
            r1_triggered += 1
        if r1_acts == g_acts:
            r1_exact_rep += 1
        if g_reason == "goal_not_reached":
            if r1_acts == g_acts:
                r1_err_prefix_rep += 1
        elif isinstance(g_step, int) and g_step >= 1:
            if len(r1_acts) >= g_step and r1_acts[:g_step] == g_acts[:g_step]:
                r1_err_prefix_rep += 1

        if ap.get("round1_valid"):
            r1_rescued += 1
        if ap.get("final_execution") and ap["final_execution"]["valid"]:
            k2_rescued += 1

    return {
        "n_g_failed": n_fail,
        "r1_triggered_on_g_fail": r1_triggered,
        "r1_exact_repeat_count": r1_exact_rep,
        "r1_exact_repeat_rate": round(r1_exact_rep / n_fail, 6) if n_fail else 0.0,
        "r1_err_prefix_repeat_count": r1_err_prefix_rep,
        "r1_err_prefix_repeat_rate": round(r1_err_prefix_rep / n_fail, 6) if n_fail else 0.0,
        "r1_rescued_from_g_fail": r1_rescued,
        "k2_rescued_from_g_fail": k2_rescued,
    }


def _paired_feasibility_bootstrap(
    manifest_records: Sequence[Mapping[str, Any]],
    preds_a: Sequence[Mapping[str, Any]],
    preds_b: Sequence[Mapping[str, Any]],
    *,
    task_lookup: Mapping[str, TaskView],
    n_resamples: int = 2000,
    base_seed: int = 405106,
) -> Dict[str, Any]:
    """Compute paired `env_hash`-clustered bootstrap 95% CI for Feasibility(A) - Feasibility(B)."""
    a_by_id = {p["sample_id"]: p for p in preds_a}
    b_by_id = {p["sample_id"]: p for p in preds_b}
    val_a: Dict[str, float] = {}
    val_b: Dict[str, float] = {}
    env_by_id: Dict[str, str] = {}

    def _is_feas(pred: Optional[Mapping[str, Any]], tv: TaskView) -> float:
        if not pred or pred.get("status") != "ok":
            return 0.0
        fexec = pred.get("final_execution")
        if fexec is not None:
            return 1.0 if bool(fexec.get("feasible")) else 0.0
        acts = pred.get("final_actions")
        if acts is None:
            return 0.0
        return 1.0 if execute(tv, acts).feasible else 0.0

    for rec in manifest_records:
        sid = rec["sample_id"]
        tv = task_lookup[rec["task_hash"]]
        env_by_id[sid] = rec["env_hash"]
        val_a[sid] = _is_feas(a_by_id.get(sid), tv)
        val_b[sid] = _is_feas(b_by_id.get(sid), tv)

    return paired_cluster_bootstrap_ci(
        val_a, val_b, env_by_id, n_resamples=n_resamples, base_seed=base_seed
    )


def _condition_ledger_spend(ledger: CostLedger, condition: str, device_bucket: str) -> Dict[str, Any]:
    act_wall_ms = 0.0
    act_in_toks = 0
    act_out_toks = 0
    act_calls = 0
    std_wall_ms = 0.0
    std_in_toks = 0
    std_out_toks = 0
    std_calls = 0
    cache_hits = 0
    exec_online = 0
    exec_offline = 0
    for rec in ledger.records:
        if rec.condition != condition:
            continue
        if rec.device_bucket == device_bucket:
            std_wall_ms += rec.wall_ms
            std_in_toks += rec.input_tokens
            std_out_toks += rec.output_tokens
            std_calls += rec.model_calls
            if rec.cache_hit:
                cache_hits += 1
            else:
                act_wall_ms += rec.wall_ms
                act_in_toks += rec.input_tokens
                act_out_toks += rec.output_tokens
                act_calls += rec.model_calls
        exec_online += rec.executor_calls_online
        exec_offline += rec.executor_calls_offline
    return {
        "actual_model_calls": act_calls,
        "actual_input_tokens": act_in_toks,
        "actual_output_tokens": act_out_toks,
        "actual_wall_seconds": round(act_wall_ms / 1000.0, 3),
        "standalone_model_calls": std_calls,
        "standalone_input_tokens": std_in_toks,
        "standalone_output_tokens": std_out_toks,
        "standalone_wall_seconds": round(std_wall_ms / 1000.0, 3),
        "cache_hits": cache_hits,
        "executor_calls_online": exec_online,
        "executor_calls_offline": exec_offline,
    }


def _load_validated_g_predictions(
    g_path: Path,
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    split: str,
) -> Dict[str, Dict[str, Any]]:
    """Load precomputed G predictions strictly rejecting duplicate or extra sample_ids."""
    manifest_id_set = {str(rec["sample_id"]) for rec in manifest_records}
    by_id: Dict[str, Dict[str, Any]] = {}
    for line_no, raw_line in enumerate(g_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise ContractError(f"Preloaded G file {g_path} line {line_no} missing valid sample_id.")
        if sid in by_id:
            raise ContractError(f"Duplicate sample_id {sid!r} in preloaded G file {g_path} (line {line_no}).")
        if sid not in manifest_id_set:
            raise ContractError(
                f"Unexpected extra sample_id {sid!r} in preloaded G file {g_path} not in {split!r} generate manifest."
            )
        by_id[sid] = row
    return by_id


def _load_source_g_costs_by_id(
    live_ledger: CostLedger,
    *,
    source_ledger_path: Optional[Path],
    expected_condition: Optional[str],
    valid_sample_ids: Set[str],
) -> Dict[str, CostRecord]:
    """Resolve per-sample_id non-cached initial G CostRecords from live ledger or source JSONL ledger."""
    if not expected_condition:
        return {}

    def _collect(records: Iterable[CostRecord], src_desc: str) -> Dict[str, CostRecord]:
        out: Dict[str, CostRecord] = {}
        for rec in records:
            if (
                rec.condition != expected_condition
                or rec.phase != "infer"
                or rec.model_calls <= 0
                or rec.cache_hit
                or rec.sample_id is None
                or rec.sample_id not in valid_sample_ids
            ):
                continue
            if rec.sample_id in out:
                raise ContractError(
                    f"Duplicate source G CostRecord for sample_id={rec.sample_id!r} "
                    f"condition={expected_condition!r} in {src_desc}."
                )
            out[rec.sample_id] = rec
        return out

    found = _collect(live_ledger.records, "live CostLedger")
    if found or source_ledger_path is None or not source_ledger_path.is_file():
        return found

    parsed_records: List[CostRecord] = []
    for raw_line in source_ledger_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if row.get("condition") != expected_condition:
            continue
        parsed_records.append(
            CostRecord(
                call_id=str(row["call_id"]),
                device_bucket=str(row["device_bucket"]),
                phase=str(row["phase"]),
                condition=str(row["condition"]),
                sample_id=row.get("sample_id"),
                shared_source_condition=row.get("shared_source_condition"),
                cache_hit=bool(row.get("cache_hit", False)),
                input_tokens=int(row.get("input_tokens") or 0),
                output_tokens=int(row.get("output_tokens") or 0),
                wall_ms=float(row.get("wall_ms") or 0.0),
                model_calls=int(row.get("model_calls") or 0),
                executor_calls_online=int(row.get("executor_calls_online") or 0),
                executor_calls_offline=int(row.get("executor_calls_offline") or 0),
                peak_vram_allocated_mb=row.get("peak_vram_allocated_mb"),
                peak_vram_reserved_mb=row.get("peak_vram_reserved_mb"),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return _collect(parsed_records, str(source_ledger_path))


def _compute_arm_k1_to_k2_transitions(
    preds: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    is_s_branch: bool,
) -> Dict[str, Any]:
    """Compute K=1->K=2 transitions with canonical E+ condition naming and hard zero-regression guard."""
    canonical_cond = arm_name if is_s_branch else f"E+__{arm_name}"
    trans = compute_k1_to_k2_transitions(
        {p["sample_id"]: bool(p["round1_valid"]) for p in preds},
        {
            p["sample_id"]: bool(p["final_execution"]["valid"])
            if p.get("final_execution")
            else False
            for p in preds
        },
        condition=canonical_cond,
        enforce_e_zero_regression=(not is_s_branch),
    )
    if (not is_s_branch) and trans["n_regressed"] != 0:
        raise ContractError(
            f"Hard E+ zero-regression guard violated for {arm_name!r} ({canonical_cond!r}): "
            f"n_regressed={trans['n_regressed']} ({trans.get('regressed_ids', [])[:5]})"
        )
    return trans


def run_cpat_study_on_split(
    *,
    label: str,
    bundle: SplitBundle,
    runner: ModelRunner,
    pb: PromptBuilder,
    out_dir: Path,
    ledger: CostLedger,
    device_bucket: str,
    cot_style: str,
    numbered_actions: bool,
    k_rounds: int,
    soft_lambda: float,
    seed: int,
    bootstrap_resamples: int,
    cpat_repair_fn: Callable[..., Tuple[ModelCallResult, Dict[str, Any]]],
    preloaded_g_path: Optional[Path] = None,
    preloaded_g_ledger_path: Optional[Path] = None,
    preloaded_g_condition: Optional[str] = None,
    run_ctrl_cpat: bool = True,
) -> Dict[str, Any]:
    """Run matched 4-arm E+ CPAT + S+ soft-CPAT panel sharing identical initial G routes."""
    assert bundle.targets_by_id is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_manifest = bundle.samples_by_task["generate"]
    rep_manifest = bundle.samples_by_task["repair"]
    task_lookup = bundle.tasks_by_hash
    targets_by_id = bundle.targets_by_id
    run_id = f"stage62-{label}-{bundle.split}"
    manifest_id_set = {str(rec["sample_id"]) for rec in gen_manifest}

    # 1. Obtain shared initial G predictions (read-only from sealed Stage 5 / grid_only if available, else generate once)
    g_preds: List[Dict[str, Any]] = []
    g_cond = f"{bundle.split}:{label}:G"
    source_g_costs: Dict[str, CostRecord] = {}
    g_source_condition: Optional[str] = None
    g_missing_count = 0

    if preloaded_g_path is not None and preloaded_g_path.is_file():
        by_id = _load_validated_g_predictions(preloaded_g_path, gen_manifest, split=bundle.split)
        inferred_cond = preloaded_g_condition
        if not inferred_cond:
            for row in by_id.values():
                cand_c = row.get("initial_source_condition") or row.get("condition")
                if isinstance(cand_c, str) and cand_c.strip():
                    inferred_cond = cand_c.strip()
                    break
        g_source_condition = inferred_cond
        source_g_costs = _load_source_g_costs_by_id(
            ledger,
            source_ledger_path=preloaded_g_ledger_path,
            expected_condition=g_source_condition,
            valid_sample_ids=set(by_id.keys()),
        )
        for rec in gen_manifest:
            sid = rec["sample_id"]
            if sid not in by_id:
                g_missing_count += 1
                g_preds.append(
                    {
                        "run_id": run_id,
                        "sample_id": sid,
                        "condition": g_cond,
                        "status": "error",
                        "error_code": "missing_initial_gen",
                        "final_actions": None,
                        "final_execution": None,
                        "round1_valid": False,
                    }
                )
            else:
                if sid not in source_g_costs:
                    raise ContractError(
                        f"Missing source G CostRecord for imported sample_id={sid!r} "
                        f"(expected condition={g_source_condition!r}, source_ledger={preloaded_g_ledger_path})."
                    )
                g_preds.append(by_id[sid])
        g_source = str(preloaded_g_path)
        g_spend = {
            "actual_model_calls": 0,
            "actual_input_tokens": 0,
            "actual_output_tokens": 0,
            "actual_wall_seconds": 0.0,
            "standalone_model_calls": sum(r.model_calls for r in source_g_costs.values()),
            "standalone_input_tokens": sum(r.input_tokens for r in source_g_costs.values()),
            "standalone_output_tokens": sum(r.output_tokens for r in source_g_costs.values()),
            "standalone_wall_seconds": round(sum(r.wall_ms for r in source_g_costs.values()) / 1000.0, 3),
            "cache_hits": len(source_g_costs),
            "executor_calls_online": 0,
            "executor_calls_offline": 0,
        }
    else:
        g_source_condition = g_cond
        for rec in gen_manifest:
            sid = rec["sample_id"]
            tv = task_lookup[rec["task_hash"]]
            g_prompt = pb.render_generate(tv)
            g_req = f"{run_id}:{g_cond}:{sid}:gen"
            g_call = runner.generate_plan(tv, g_prompt, sample_id=sid, request_id=g_req)
            g_cost_rec = CostRecord(
                call_id=g_req,
                device_bucket=device_bucket,
                phase="infer",
                condition=g_cond,
                sample_id=sid,
                shared_source_condition=None,
                cache_hit=False,
                input_tokens=g_call.input_tokens or 0,
                output_tokens=g_call.output_tokens or 0,
                wall_ms=g_call.latency_ms,
                model_calls=1,
                executor_calls_online=0,
                executor_calls_offline=0,
            )
            ledger.add(g_cost_rec)
            source_g_costs[sid] = g_cost_rec
            if g_call.status != "ok" or g_call.raw_text is None:
                g_preds.append(
                    {
                        "run_id": run_id,
                        "sample_id": sid,
                        "condition": g_cond,
                        "status": "error",
                        "error_code": g_call.error_code or "initial_gen_error",
                        "final_actions": None,
                        "final_execution": None,
                        "round1_valid": False,
                    }
                )
            else:
                acts = parse_plan(g_call.raw_text)
                fexec = execute(tv, acts)
                _log_executor_call(ledger, call_id=f"{g_req}:eval", condition=g_cond, sample_id=sid, online=False)
                g_preds.append(
                    {
                        "run_id": run_id,
                        "sample_id": sid,
                        "condition": g_cond,
                        "status": "ok",
                        "error_code": None,
                        "initial_raw_text": g_call.raw_text,
                        "final_actions": acts,
                        "final_execution": fexec.to_dict(),
                        "round1_valid": fexec.valid,
                    }
                )
        g_source = "generated_fresh_shared"
        g_spend = _condition_ledger_spend(ledger, g_cond, device_bucket)

    _write_jsonl(out_dir / "pred_e2e_G_shared.jsonl", g_preds)
    g_score = score_end_to_end(
        gen_manifest, g_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(gen_manifest)
    )
    g_detour = compute_manhattan_detour_stats(bundle, g_preds)
    g_by_id = {p["sample_id"]: p for p in g_preds}

    # 2. Run all 6 matched E2E arms from the exact same G initial actions
    arm_specs = [
        ("arm0_greedy_E+", "greedy_E"),
        ("arm1_grammar_E+", "grammar_E"),
        ("arm2_wholepath_ban_E+", "wholepath_E"),
        ("arm3_cpat_E+", "cpat_E"),
        ("arm4_splus_baseline", "splus_base"),
        ("arm5_splus_soft_tabu", "splus_soft"),
    ]
    arm_results: Dict[str, Any] = {}
    arm_scores_k1: Dict[str, Dict[str, Any]] = {}
    arm_scores_k2: Dict[str, Dict[str, Any]] = {}

    for arm_name, arm_kind in arm_specs:
        cond = f"{bundle.split}:{label}:{arm_name}"
        is_s = arm_kind in ("splus_base", "splus_soft")
        preds: List[Dict[str, Any]] = []
        tot_hard_trig = 0
        tot_soft_chg = 0
        tot_infeas = 0

        for rec in gen_manifest:
            sid = rec["sample_id"]
            tv = task_lookup[rec["task_hash"]]
            gp = g_by_id[sid]
            src_cost = source_g_costs.get(sid)
            if src_cost is not None:
                ledger.add(
                    CostRecord(
                        call_id=f"{run_id}:{cond}:{sid}:gen_shared",
                        device_bucket=src_cost.device_bucket,
                        phase="infer",
                        condition=cond,
                        sample_id=sid,
                        shared_source_condition=src_cost.condition,
                        cache_hit=True,
                        input_tokens=src_cost.input_tokens,
                        output_tokens=src_cost.output_tokens,
                        wall_ms=src_cost.wall_ms,
                        model_calls=src_cost.model_calls,
                        executor_calls_online=0,
                        executor_calls_offline=0,
                        metadata={"shared_g_source": g_source},
                    )
                )
            if gp.get("status") != "ok" or gp.get("final_actions") is None:
                preds.append(
                    {
                        "run_id": run_id,
                        "sample_id": sid,
                        "condition": cond,
                        "status": "error",
                        "error_code": gp.get("error_code") or "initial_gen_error",
                        "final_actions": None,
                        "final_execution": None,
                        "round1_actions": None,
                        "round1_valid": False,
                    }
                )
                continue

            init_acts = list(gp["final_actions"])
            chain = _run_cpat_repair_chain_for_sample(
                sid=sid,
                task=tv,
                initial_actions=init_acts,
                arm_kind=arm_kind,
                runner=runner,
                pb=pb,
                ledger=ledger,
                condition=cond,
                run_id=run_id,
                device_bucket=device_bucket,
                cot_style=cot_style,
                numbered_actions=numbered_actions,
                k_rounds=k_rounds,
                soft_lambda=soft_lambda,
                cpat_repair_fn=cpat_repair_fn,
            )
            tot_hard_trig += chain["hard_ban_triggered_steps"]
            tot_soft_chg += chain["soft_penalty_changed_steps"]
            tot_infeas += chain["cpat_infeasible_calls"]

            fexec = execute(tv, chain["final_actions"])
            _log_executor_call(ledger, call_id=f"{run_id}:{cond}:{sid}:eval_final", condition=cond, sample_id=sid, online=False)
            r1_exec = (
                fexec
                if chain["round1_actions"] == chain["final_actions"]
                else execute(tv, chain["round1_actions"])
            )
            if r1_exec is not fexec:
                _log_executor_call(ledger, call_id=f"{run_id}:{cond}:{sid}:eval_r1", condition=cond, sample_id=sid, online=False)

            preds.append(
                {
                    "run_id": run_id,
                    "sample_id": sid,
                    "condition": cond,
                    "status": "ok",
                    "error_code": None,
                    "initial_actions": init_acts,
                    "round1_actions": chain["round1_actions"],
                    "round1_valid": r1_exec.valid,
                    "final_actions": chain["final_actions"],
                    "final_execution": fexec.to_dict(),
                    "rounds": chain["rounds"],
                }
            )

        _write_jsonl(out_dir / f"pred_e2e_{arm_name}.jsonl", preds)

        k1_preds = [
            {**p, "final_actions": p["round1_actions"], "final_execution": None}
            if p.get("status") == "ok"
            else p
            for p in preds
        ]
        sc_k1 = score_end_to_end(
            gen_manifest, k1_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(gen_manifest)
        )
        sc_k2 = score_end_to_end(
            gen_manifest, preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(gen_manifest)
        )
        arm_scores_k1[arm_name] = sc_k1
        arm_scores_k2[arm_name] = sc_k2

        trans = _compute_arm_k1_to_k2_transitions(
            preds,
            arm_name=arm_name,
            is_s_branch=is_s,
        )
        rec_by_id = {r["sample_id"]: r for r in gen_manifest}
        k1_exec_preds = [
            {
                **p,
                "final_actions": p["round1_actions"],
                "final_execution": execute(
                    task_lookup[rec_by_id[p["sample_id"]]["task_hash"]], p["round1_actions"]
                ).to_dict()
                if (p.get("status") == "ok" and p.get("round1_actions") is not None)
                else None,
            }
            for p in preds
        ]
        detour_k1 = compute_manhattan_detour_stats(bundle, k1_exec_preds)
        detour_k2 = compute_manhattan_detour_stats(bundle, preds)
        rep_diag = _compute_repeat_diagnostics(g_preds, preds, task_lookup, gen_manifest)
        spend = _condition_ledger_spend(ledger, cond, device_bucket)

        if is_s and spend["executor_calls_online"] != 0:
            raise ContractError(f"Online executor leakage detected in {cond}: {spend['executor_calls_online']}")

        arm_results[arm_name] = {
            "arm_kind": arm_kind,
            "k1": sc_k1,
            "k2": sc_k2,
            "k1_to_k2": trans,
            "detour_k1": detour_k1,
            "detour_k2": detour_k2,
            "repeat_diagnostics": rep_diag,
            "telemetry": {
                "hard_ban_triggered_steps_total": tot_hard_trig,
                "soft_penalty_changed_steps_total": tot_soft_chg,
                "cpat_infeasible_calls": tot_infeas,
            },
            "spend": spend,
            "vs_G_k1_ci": paired_route_bootstrap_from_scores(
                gen_manifest, sc_k1, g_score, n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "vs_G_k2_ci": paired_route_bootstrap_from_scores(
                gen_manifest, sc_k2, g_score, n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "vs_G_k1_feas_ci": _paired_feasibility_bootstrap(
                gen_manifest,
                k1_exec_preds,
                g_preds,
                task_lookup=task_lookup,
                n_resamples=bootstrap_resamples,
                base_seed=seed,
            ),
        }

    # Key paired contrasts isolating diagnostic value beyond whole-path dedup
    paired_contrasts = {
        "cpat_vs_greedy_E_k1": paired_route_bootstrap_from_scores(
            gen_manifest, arm_scores_k1["arm3_cpat_E+"], arm_scores_k1["arm0_greedy_E+"], n_resamples=bootstrap_resamples, base_seed=seed
        ),
        "cpat_vs_greedy_E_k2": paired_route_bootstrap_from_scores(
            gen_manifest, arm_scores_k2["arm3_cpat_E+"], arm_scores_k2["arm0_greedy_E+"], n_resamples=bootstrap_resamples, base_seed=seed
        ),
        "cpat_vs_wholepath_E_k1": paired_route_bootstrap_from_scores(
            gen_manifest, arm_scores_k1["arm3_cpat_E+"], arm_scores_k1["arm2_wholepath_ban_E+"], n_resamples=bootstrap_resamples, base_seed=seed
        ),
        "cpat_vs_wholepath_E_k2": paired_route_bootstrap_from_scores(
            gen_manifest, arm_scores_k2["arm3_cpat_E+"], arm_scores_k2["arm2_wholepath_ban_E+"], n_resamples=bootstrap_resamples, base_seed=seed
        ),
        "soft_tabu_vs_base_S_k1": paired_route_bootstrap_from_scores(
            gen_manifest, arm_scores_k1["arm5_splus_soft_tabu"], arm_scores_k1["arm4_splus_baseline"], n_resamples=bootstrap_resamples, base_seed=seed
        ),
    }

    # 3. Controlled Repair CPAT check (N=70, K=1 & K=2): greedy vs wholepath vs CPAT on E+
    ctrl_results: Dict[str, Any] = {}
    if run_ctrl_cpat:
        ctrl_scores_k1: Dict[str, Dict[str, Any]] = {}
        ctrl_scores_k2: Dict[str, Dict[str, Any]] = {}
        for cname, ckind in (
            ("ctrl_arm0_greedy_E+", "greedy_E"),
            ("ctrl_arm2_wholepath_ban_E+", "wholepath_E"),
            ("ctrl_arm3_cpat_E+", "cpat_E"),
        ):
            cond = f"{bundle.split}:{label}:{cname}"
            cpreds: List[Dict[str, Any]] = []
            tot_h = tot_inf = 0
            for rec in rep_manifest:
                sid = rec["sample_id"]
                tv = task_lookup[rec["task_hash"]]
                cand = list(rec["candidate_actions"])
                chain = _run_cpat_repair_chain_for_sample(
                    sid=sid,
                    task=tv,
                    initial_actions=cand,
                    arm_kind=ckind,
                    runner=runner,
                    pb=pb,
                    ledger=ledger,
                    condition=cond,
                    run_id=run_id,
                    device_bucket=device_bucket,
                    cot_style=cot_style,
                    numbered_actions=numbered_actions,
                    k_rounds=k_rounds,
                    soft_lambda=0.0,
                    cpat_repair_fn=cpat_repair_fn,
                )
                tot_h += chain["hard_ban_triggered_steps"]
                tot_inf += chain["cpat_infeasible_calls"]
                fexec = execute(tv, chain["final_actions"])
                _log_executor_call(ledger, call_id=f"{run_id}:{cond}:{sid}:eval_final", condition=cond, sample_id=sid, online=False)
                r1_exec = (
                    fexec
                    if chain["round1_actions"] == chain["final_actions"]
                    else execute(tv, chain["round1_actions"])
                )
                if r1_exec is not fexec:
                    _log_executor_call(ledger, call_id=f"{run_id}:{cond}:{sid}:eval_r1", condition=cond, sample_id=sid, online=False)
                cpreds.append(
                    {
                        "run_id": run_id,
                        "sample_id": sid,
                        "condition": cond,
                        "status": "ok",
                        "error_code": None,
                        "initial_actions": cand,
                        "round1_actions": chain["round1_actions"],
                        "round1_valid": r1_exec.valid,
                        "final_actions": chain["final_actions"],
                        "final_execution": fexec.to_dict(),
                        "rounds": chain["rounds"],
                    }
                )
            _write_jsonl(out_dir / f"pred_{cname}.jsonl", cpreds)
            ck1 = score_controlled_repair(
                rep_manifest,
                [{**p, "final_actions": p["round1_actions"], "final_execution": None} for p in cpreds],
                targets_by_id,
                task_lookup=task_lookup,
                expected_denominator=len(rep_manifest),
            )
            ck2 = score_controlled_repair(
                rep_manifest, cpreds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
            )
            ctrl_scores_k1[cname] = ck1
            ctrl_scores_k2[cname] = ck2
            ctrans = _compute_arm_k1_to_k2_transitions(
                cpreds,
                arm_name=cname,
                is_s_branch=False,
            )
            ctrl_results[cname] = {
                "k1": ck1,
                "k2": ck2,
                "k1_to_k2": ctrans,
                "hard_ban_triggered_steps_total": tot_h,
                "cpat_infeasible_calls": tot_inf,
                "spend": _condition_ledger_spend(ledger, cond, device_bucket),
            }

        ctrl_results["paired_contrasts"] = {
            "ctrl_cpat_vs_greedy_k1": paired_route_bootstrap_from_scores(
                rep_manifest, ctrl_scores_k1["ctrl_arm3_cpat_E+"], ctrl_scores_k1["ctrl_arm0_greedy_E+"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "ctrl_cpat_vs_greedy_k2": paired_route_bootstrap_from_scores(
                rep_manifest, ctrl_scores_k2["ctrl_arm3_cpat_E+"], ctrl_scores_k2["ctrl_arm0_greedy_E+"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "ctrl_cpat_vs_wholepath_k1": paired_route_bootstrap_from_scores(
                rep_manifest, ctrl_scores_k1["ctrl_arm3_cpat_E+"], ctrl_scores_k1["ctrl_arm2_wholepath_ban_E+"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
        }

    result = {
        "split": bundle.split,
        "label": label,
        "g_source": g_source,
        "g_source_condition": g_source_condition,
        "g_missing_initial_gen_count": g_missing_count,
        "soft_lambda": soft_lambda,
        "G_shared": g_score,
        "G_spend": g_spend,
        "G_detour_stats": g_detour,
        "e2e_arms": arm_results,
        "e2e_paired_contrasts": paired_contrasts,
        "controlled_repair_cpat": ctrl_results,
    }
    _write_json(out_dir / "cpat_split_summary.json", result)
    return result


def run_cross_verifier_fixed_candidate_audit(
    *,
    bundle: SplitBundle,
    sealed_g_path: Path,
    grid_runner: ModelRunner,
    pb_grid: PromptBuilder,
    out_dir: Path,
    ledger: CostLedger,
    device_bucket: str,
    cot_style: str,
    numbered_actions: bool,
) -> Dict[str, Any]:
    """Run Grid-Only verifier on the EXACT Stage 5 Coords-M3 G failed routes (controls candidate difficulty)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g_by_id = _load_validated_g_predictions(
        sealed_g_path, bundle.samples_by_task["generate"], split=bundle.split
    )
    cond = f"{bundle.split}:grid_only:cross_verifier_on_stage5_G_fails"
    run_id = f"stage62-crossver-{bundle.split}"

    n_failed = 0
    n_col_failed = 0
    n_detected = 0
    n_false_accepted = 0
    n_parse_err = 0
    n_infer_err = 0
    n_col_detected = 0
    n_col_false_accepted = 0
    n_col_parse_err = 0
    n_col_infer_err = 0
    n_col_localized = 0
    n_col_joint = 0
    rows_out: List[Dict[str, Any]] = []

    with forbid_online_executor("Cross-verifier fixed-candidate audit must never call online executor"):
        for rec in bundle.samples_by_task["generate"]:
            sid = rec["sample_id"]
            gp = g_by_id.get(sid)
            if not gp or gp.get("status") != "ok" or gp.get("final_execution") is None:
                continue
            if gp["final_execution"]["valid"]:
                continue
            n_failed += 1
            cand = list(gp["final_actions"])
            gold_step = gp["final_execution"]["step"]
            gold_reason = gp["final_execution"]["reason"]
            is_col = gold_reason == "collision"
            if is_col:
                n_col_failed += 1

            tv = bundle.tasks_by_hash[rec["task_hash"]]
            vp = pb_grid.render_verify(tv, cand, cot_style=cot_style, numbered_actions=numbered_actions)
            req_id = f"{run_id}:{cond}:{sid}:ver"
            v_call = grid_runner.verify_plan(tv, cand, vp, sample_id=sid, request_id=req_id)
            _log_model_call(
                ledger,
                call_id=req_id,
                device_bucket=device_bucket,
                condition=cond,
                sample_id=sid,
                call=v_call,
            )

            parsed_dict = None
            detected = False
            false_accepted = False
            parse_error = False
            step_hit = False
            joint_hit = False
            if v_call.status == "ok" and v_call.raw_text is not None:
                parsed = parse_cot_verdict(
                    v_call.raw_text,
                    len(cand),
                    style=cot_style,
                    public_start=tv.start,
                    candidate_actions=cand,
                )
                parsed_dict = {
                    "parse_ok": parsed.parse_ok,
                    "valid": parsed.valid,
                    "step": parsed.step,
                    "reason": parsed.reason,
                    "strict_parse_ok": parsed.strict_parse_ok,
                }
                if (not parsed.parse_ok) or (parsed.valid is None):
                    parse_error = True
                    n_parse_err += 1
                    if is_col:
                        n_col_parse_err += 1
                elif parsed.valid is True:
                    false_accepted = True
                    n_false_accepted += 1
                    if is_col:
                        n_col_false_accepted += 1
                elif parsed.valid is False:
                    detected = True
                    n_detected += 1
                    step_hit = parsed.step == gold_step
                    joint_hit = step_hit and parsed.reason == gold_reason
                    if is_col:
                        n_col_detected += 1
                        if step_hit:
                            n_col_localized += 1
                        if joint_hit:
                            n_col_joint += 1
            else:
                parse_error = True
                n_parse_err += 1
                n_infer_err += 1
                if is_col:
                    n_col_parse_err += 1
                    n_col_infer_err += 1

            rows_out.append(
                {
                    "sample_id": sid,
                    "candidate_actions": cand,
                    "gold_step": gold_step,
                    "gold_reason": gold_reason,
                    "raw_text": v_call.raw_text,
                    "parsed": parsed_dict,
                    "detected_invalid": detected,
                    "false_accepted": false_accepted,
                    "parse_error": parse_error,
                    "step_hit": step_hit,
                    "joint_hit": joint_hit,
                }
            )

    if n_detected + n_false_accepted + n_parse_err != n_failed:
        raise ContractError(
            f"Cross-verifier overall outcome partition broken: "
            f"{n_detected}+{n_false_accepted}+{n_parse_err} != {n_failed}"
        )
    if n_col_detected + n_col_false_accepted + n_col_parse_err != n_col_failed:
        raise ContractError(
            f"Cross-verifier collision outcome partition broken: "
            f"{n_col_detected}+{n_col_false_accepted}+{n_col_parse_err} != {n_col_failed}"
        )

    _write_jsonl(out_dir / "cross_verifier_predictions.jsonl", rows_out)
    summary = {
        "split": bundle.split,
        "sealed_g_source": str(sealed_g_path),
        "n_stage5_g_failed": n_failed,
        "n_detected_invalid": n_detected,
        "n_false_accepted": n_false_accepted,
        "n_parse_error": n_parse_err,
        "n_inference_error": n_infer_err,
        "detection_rate_all_g_fails": round(n_detected / n_failed, 6) if n_failed else 0.0,
        "n_collision_g_failed": n_col_failed,
        "n_collision_detected": n_col_detected,
        "collision_detection_rate": round(n_col_detected / n_col_failed, 6) if n_col_failed else 0.0,
        "n_collision_false_accepted": n_col_false_accepted,
        "n_collision_parse_error": n_col_parse_err,
        "n_collision_inference_error": n_col_infer_err,
        "n_collision_localized": n_col_localized,
        "collision_localization_rate": round(n_col_localized / n_col_failed, 6) if n_col_failed else 0.0,
        "n_collision_joint_hit": n_col_joint,
    }
    _write_json(out_dir / "cross_verifier_summary.json", summary)
    return summary


def build_length_valid_shuffled_feedback_map(
    bundle: SplitBundle,
    *,
    format_name: str = "state",
    seed: int = 405106,
) -> Tuple[Dict[str, Feedback], Dict[str, Any]]:
    """Build a step-upper-bound-constrained derangement (step <= L+1; reason/action compatibility NOT guaranteed)."""
    samples = bundle.samples_by_task["repair"]
    sids: List[str] = []
    lens: List[int] = []
    fbs: List[Feedback] = []
    steps: List[int] = []
    for s in samples:
        tv = bundle.tasks_by_hash[s["task_hash"]]
        res = execute(tv, s["candidate_actions"])
        fb = build_executor_feedback(res, format_name=format_name)
        sids.append(s["sample_id"])
        lens.append(len(s["candidate_actions"]))
        fbs.append(fb)
        steps.append(int(res.step or 1))

    n = len(sids)
    # Sort indices by candidate length ascending (longest steps get matched to long receptors);
    # construct a step-upper-bound-constrained derangement via randomized feasible matching.
    rng = random.Random(derive_seed(seed, "length_valid_shuffled_probe", format_name))
    order = sorted(range(n), key=lambda i: (-steps[i], rng.random()))
    used: Set[int] = set()
    assign: Dict[int, int] = {}  # receptor_idx -> donor_idx

    # Backtracking-free greedy with retries guarantees a strict derangement with steps[donor] <= lens[receptor]+1
    for attempt in range(200):
        rng_a = random.Random(derive_seed(seed, "lv_match", attempt))
        used.clear()
        assign.clear()
        # Assign most constrained receptors first (smallest L+1) or largest donor steps first
        donors_sorted = sorted(range(n), key=lambda d: (-steps[d], rng_a.random()))
        ok = True
        for d in donors_sorted:
            cands = [
                r
                for r in range(n)
                if r not in assign and r != d and steps[d] <= lens[r] + 1
            ]
            if not cands:
                ok = False
                break
            # Prefer receptors with tighter capacity (MRV heuristic) to keep matching feasible
            min_cap = min(lens[r] for r in cands)
            tight = [r for r in cands if lens[r] == min_cap]
            chosen_r = tight[rng_a.randrange(len(tight))]
            assign[chosen_r] = d
            used.add(d)
        if ok and len(assign) == n:
            break
    else:
        raise ContractError("Failed to construct a step-upper-bound-constrained derangement for feedback attribution probe.")

    oor_count = sum(1 for r, d in assign.items() if steps[d] > lens[r] + 1)
    fixed_points = sum(1 for r, d in assign.items() if r == d)
    if oor_count != 0 or fixed_points != 0:
        raise ContractError(f"Invalid step-bound derangement: oor={oor_count}, fixed={fixed_points}")

    fb_map = {sids[r]: fbs[d] for r, d in assign.items()}
    meta = {
        "n_samples": n,
        "out_of_range_steps": oor_count,
        "fixed_points": fixed_points,
        "constraint_scope": "step_upper_bound_only (step <= L+1; does not guarantee reason/action compatibility)",
        "display_label": "步号上界受限置换（step <= L+1，不保证原因/动作相容）",
    }
    return fb_map, meta


def run_dev_feedback_attribution_probe(
    *,
    bundle: SplitBundle,
    runner: ModelRunner,
    pb: PromptBuilder,
    out_dir: Path,
    ledger: CostLedger,
    device_bucket: str,
    cot_style: str,
    numbered_actions: bool,
    seed: int,
    bootstrap_resamples: int,
) -> Dict[str, Any]:
    """10-second dev causal probe: Real vs Uninformative (equal-format null) vs Step-Upper-Bound-Constrained Shuffled."""
    assert bundle.targets_by_id is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_manifest = bundle.samples_by_task["repair"]
    task_lookup = bundle.tasks_by_hash
    targets_by_id = bundle.targets_by_id
    run_id = "stage62-dev-fb-probe"

    uninformative_fb = Feedback(
        origin="executor",
        format="state_null",
        text="invalid | step=null | reason=unknown | failed_action=null | last_safe_position=null | attempted_position=null",
        verdict={"valid": False, "step": None, "reason": None},
        failed_action=None,
        last_safe_position=None,
        attempted_position=None,
        coords_usable=False,
    )
    uninf_map = {s["sample_id"]: uninformative_fb for s in rep_manifest}
    lv_shuf_map, lv_meta = build_length_valid_shuffled_feedback_map(bundle, format_name="state", seed=seed)

    def _behavior_stats(preds: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        p_by_id = {p["sample_id"]: p for p in preds}
        n_total = len(rep_manifest)
        n_still_invalid = 0
        n_first_err_shifted_later = 0
        n_orig_err_prefix_kept = 0
        n_exact_input_repeat = 0
        for rec in rep_manifest:
            sid = rec["sample_id"]
            tv = task_lookup[rec["task_hash"]]
            in_acts = list(rec["candidate_actions"])
            in_exec = execute(tv, in_acts)
            out_acts = list(p_by_id[sid]["final_actions"])
            out_exec = p_by_id[sid]["final_execution"]
            if out_acts == in_acts:
                n_exact_input_repeat += 1
            if not out_exec["valid"]:
                n_still_invalid += 1
                if (
                    in_exec.step is not None
                    and out_exec.get("step") is not None
                    and int(out_exec["step"]) > int(in_exec.step)
                ):
                    n_first_err_shifted_later += 1
            if in_exec.reason == "goal_not_reached":
                if out_acts == in_acts:
                    n_orig_err_prefix_kept += 1
            elif in_exec.step is not None and len(out_acts) >= in_exec.step:
                if out_acts[: in_exec.step] == in_acts[: in_exec.step]:
                    n_orig_err_prefix_kept += 1
        return {
            "n_total": n_total,
            "exact_input_repeat_count": n_exact_input_repeat,
            "orig_err_prefix_preserved_count": n_orig_err_prefix_kept,
            "still_invalid_count": n_still_invalid,
            "first_err_shifted_later_count": n_first_err_shifted_later,
        }

    arms_cfg = [
        ("real_state", None, "真实执行器状态反馈（real_state）"),
        ("uninformative_state", uninf_map, "等格式空信息反馈（uninformative_state）"),
        (
            "length_valid_shuffled_state",
            lv_shuf_map,
            "步号上界受限置换（step <= L+1，不保证原因/动作相容）",
        ),
    ]
    scores: Dict[str, Dict[str, Any]] = {}
    details: Dict[str, Any] = {}

    for arm_name, override_map, arm_desc in arms_cfg:
        cond = f"dev:fb_probe:{arm_name}"
        cfg = PipelineConfig(
            condition=cond,
            mode="E",
            max_repair_rounds=1,
            cot_style=cot_style,
            feedback_format="state",
            use_state_repair_template=True,
            numbered_actions=numbered_actions,
            device_bucket=device_bucket,
            run_id=run_id,
            split="dev",
        )
        preds, _ = run_controlled_repair_panel(
            manifest_records=rep_manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg,
            ledger=ledger,
            feedback_overrides_by_id=override_map,
        )
        _write_jsonl(out_dir / f"pred_{arm_name}.jsonl", preds)
        sc = score_controlled_repair(
            rep_manifest, preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        scores[arm_name] = sc
        details[arm_name] = {
            "description": arm_desc,
            "score": sc,
            "behavior": _behavior_stats(preds),
            "spend": _condition_ledger_spend(ledger, cond, device_bucket),
        }

    result = {
        "split": "dev",
        "arm_naming_note": (
            "`length_valid_shuffled_state` is strictly a step-upper-bound-constrained permutation "
            "(步号上界受限置换: step <= L+1，不保证原因/动作相容); it does NOT enforce reason or action compatibility."
        ),
        "length_valid_shuffle_meta": lv_meta,
        "arms": details,
        "paired_contrasts": {
            "real_vs_uninformative_sr": paired_route_bootstrap_from_scores(
                rep_manifest, scores["real_state"], scores["uninformative_state"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "real_vs_lv_shuffled_sr": paired_route_bootstrap_from_scores(
                rep_manifest, scores["real_state"], scores["length_valid_shuffled_state"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
            "uninformative_vs_lv_shuffled_sr": paired_route_bootstrap_from_scores(
                rep_manifest, scores["uninformative_state"], scores["length_valid_shuffled_state"], n_resamples=bootstrap_resamples, base_seed=seed
            ),
        },
    }
    _write_json(out_dir / "dev_fb_probe_summary.json", result)
    return result


def render_stage62_tables_md(summary: Mapping[str, Any]) -> str:
    """Render publication-ready Post-Diagnostic Exploration Markdown tables (with MiB, Feasibility & Dual Cost)."""
    meta = summary["metadata"]
    hw = meta.get("hardware_profile") or {}
    lines: List[str] = [
        f"# AIAA 4051 P6 — Stage 6.2 Post-Diagnostic Innovation Tables (`{meta['track']}` track)",
        "",
        "> **Experimental Hygiene Disclosure**: Stage 5 main results (`artifacts/formal/run_formal_v22/`) were sealed after one-shot test evaluation. The extensions below were designed post-diagnostically from failure traces, developed/gated on `train`/`dev`, and any evaluation reusing existing test splits is explicitly labeled **Post-Diagnostic Exploration**.",
        "",
        f"- **Track**: `{meta['track']}` | **Git Commit**: `{meta.get('git_commit')}` | **Splits Evaluated**: `{meta['splits_evaluated']}` | **Components**: `{meta['components_requested']}` | **Zero-Retrain Gate**: `{meta.get('require_existing_grid_ckpt', False)}`",
        f"- **Primary Model**: `{meta['primary_model_id']}` | **Uniform Budget**: `epochs={meta['epochs']}`, `BS={meta['batch_size']}`, `GA={meta['grad_accum']}`, `seed={meta['seed']}`, `coord_null_seed={meta['coord_null_seed']}`, `soft_lambda={meta['soft_lambda']}`",
        f"- **Verified Checkpoints**: `Coords-M3={meta.get('coords_m3_checkpoint_hash')}` | `Grid-Only M3={meta.get('grid_only_checkpoint_hash')}` | `210-Mask={meta.get('expected_coord_null_ids_hash')}`",
        f"- **Hardware**: GPU=`{hw.get('gpu_name')}` ({hw.get('gpu_total_vram_mb')} MiB VRAM, CC `{hw.get('gpu_compute_capability')}`, `bf16={hw.get('bf16_supported')}`) | PyTorch `{hw.get('torch_version')}` / Transformers `{hw.get('transformers_version')}`",
        "",
    ]

    # ---- Table A & C: CPAT 4-Arm Matched Control on Frozen Coords M3 / Grid-Only M3 ----
    for section_key, title in (
        ("innovation_a_cpat_coords_m3", "## Table 6.2A. Innovation A — Matched 4-Arm CPAT on Frozen Stage 5 `Coords-M3` (0 Retraining)"),
        ("innovation_ab_grid_cpat", "## Table 6.2C. Synergy — `Grid-Only M3 + CPAT` (0 Extra Retraining)"),
    ):
        sec = summary.get(section_key)
        if not sec:
            continue
        lines.extend([
            title,
            "",
            "| Split | Arm | E2E `K=1` (`Succ / Feas`) | E2E `K=2` (`Succ / Feas`) | `Δ vs G` (`K=1`, 95% CI) | `RF-Fail Detours` (`K1→K2`) | `R1` Exact / Err-Prefix Repeat | Hard-Ban Fired / Infeas | Actual Incr. Wall / Out Toks | Standalone Equiv. Wall / Out Toks |",
            "| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sp, sp_data in sec.items():
            g_sc = sp_data["G_shared"]
            g_det = sp_data["G_detour_stats"]
            g_sp = sp_data.get("G_spend") or {}
            g_act_s = (
                f"{g_sp['actual_wall_seconds']:.2f}s / {g_sp['actual_output_tokens']}"
                if "actual_wall_seconds" in g_sp
                else "—"
            )
            g_std_s = (
                f"{g_sp['standalone_wall_seconds']:.2f}s / {g_sp['standalone_output_tokens']}"
                if "standalone_wall_seconds" in g_sp
                else "—"
            )
            lines.append(
                f"| `{sp}` | `G` (shared baseline, N={g_sc['n_total']}) | {g_sc['n_success']}/{g_sc['n_feasible']} ({_fmt_pct(g_sc['success_rate'])}) | — | `0.00pp` | `{g_det['detour_solved_when_rf_fails']}` / {g_det['rf_fail_maps']} | — | — | {g_act_s} | {g_std_s} |"
            )
            for arm_name, adata in sp_data["e2e_arms"].items():
                k1, k2 = adata["k1"], adata["k2"]
                rd = adata["repeat_diagnostics"]
                tel = adata["telemetry"]
                spnd = adata["spend"]
                d1 = adata["detour_k1"]["detour_solved_when_rf_fails"]
                d2 = adata["detour_k2"]["detour_solved_when_rf_fails"]
                lines.append(
                    f"| `{sp}` | `{arm_name}` | {k1['n_success']}/{k1['n_feasible']} ({_fmt_pct(k1['success_rate'])}) | "
                    f"{k2['n_success']}/{k2['n_feasible']} ({_fmt_pct(k2['success_rate'])}) | "
                    f"{_fmt_ci_pp(adata['vs_G_k1_ci'])} | `{d1}→{d2}` | "
                    f"{rd['r1_exact_repeat_count']}/{rd['n_g_failed']} ({_fmt_pct(rd['r1_exact_repeat_rate'])}) / {rd['r1_err_prefix_repeat_count']}/{rd['n_g_failed']} | "
                    f"{tel['hard_ban_triggered_steps_total']} / {tel['cpat_infeasible_calls']} | "
                    f"{spnd['actual_wall_seconds']:.2f}s / {spnd['actual_output_tokens']} | "
                    f"{spnd['standalone_wall_seconds']:.2f}s / {spnd['standalone_output_tokens']} |"
                )
            pc = sp_data["e2e_paired_contrasts"]
            lines.append(
                f"- **`{sp}` Key Contrasts**: `CPAT vs Greedy E+ (K1)` = {_fmt_ci_pp(pc['cpat_vs_greedy_E_k1'])}; "
                f"`CPAT vs WholePath-Ban E+ (K1)` = {_fmt_ci_pp(pc['cpat_vs_wholepath_E_k1'])}; "
                f"`CPAT vs WholePath-Ban E+ (K2)` = {_fmt_ci_pp(pc['cpat_vs_wholepath_E_k2'])}; "
                f"`SoftTabu vs Base S+ (K1)` = {_fmt_ci_pp(pc['soft_tabu_vs_base_S_k1'])}"
            )
            ctrl = sp_data.get("controlled_repair_cpat") or {}
            if ctrl:
                c0 = ctrl["ctrl_arm0_greedy_E+"]
                c2 = ctrl["ctrl_arm2_wholepath_ban_E+"]
                c3 = ctrl["ctrl_arm3_cpat_E+"]
                cpc = ctrl["paired_contrasts"]
                lines.append(
                    f"- **`{sp}` Controlled Repair CPAT (N={c0['k1']['n_total']}, Succ/Feas)**: "
                    f"`Greedy` K1={c0['k1']['n_success']}/{c0['k1']['n_feasible']}→K2={c0['k2']['n_success']}/{c0['k2']['n_feasible']}; "
                    f"`WholePath` K1={c2['k1']['n_success']}/{c2['k1']['n_feasible']}→K2={c2['k2']['n_success']}/{c2['k2']['n_feasible']}; "
                    f"`CPAT` K1={c3['k1']['n_success']}/{c3['k1']['n_feasible']}→K2={c3['k2']['n_success']}/{c3['k2']['n_feasible']} "
                    f"(`CPAT-Greedy K1`: {_fmt_ci_pp(cpc['ctrl_cpat_vs_greedy_k1'])}, `K2`: {_fmt_ci_pp(cpc['ctrl_cpat_vs_greedy_k2'])})"
                )
            lines.append("")

    # ---- Table B: Innovation B — Grid-Only 2D Spatial-Grid M3 ----
    gsec = summary.get("innovation_b_grid_only_m3")
    if gsec:
        tm = gsec["train_manifest"]["training_metrics"]
        tok_tr = _extract_manifest_train_token_stats(gsec["train_manifest"])
        reuse_tag = (
            "Reused read-only from Gate 1 (`cache_hit=True`; standalone-equivalent only, excluded from actual spend)"
            if gsec.get("reused")
            else "Trained in this run (`cache_hit=False`)"
        )
        lines.extend([
            "## Table 6.2B. Innovation B — `Grid-Only` 2D Spatial-Grid Serialization (`Flan-T5-small`, 77M, Same 4k/3ep/210-Mask)",
            "",
            f"- **Training Cost** ({reuse_tag}): Wall=`{tm['wall_seconds']:.1f}s` | Peak VRAM=`{tm.get('peak_vram_allocated_mb')} / {tm.get('peak_vram_reserved_mb')} MiB` | Non-Pad Train In Toks: mean=`{tok_tr.get('mean_input_tokens')}`, P95=`{tok_tr.get('p95_input_tokens')}`, max=`{tok_tr.get('max_input_tokens_seen')}` (`0 <unk>`)",
            "",
            "| Split | System | `G` (`Succ / Feas`) | `RF-Fail Detours` | `Verify F1` / `Loc` | `Col Loc` / `Col Det` | `Valid False-Rej` | `Ctrl E+` (`K1→K2`, Succ/Feas) | `Ctrl S+` (`K1`, Succ/Feas) | `E2E S+ / E+` (`K1`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        cross_ver_rows: List[Tuple[str, Mapping[str, Any]]] = []
        for sp, sp_data in gsec["splits"].items():
            for tag, m_obj, det_obj in (
                ("Coords-M3 (Stage 5)", sp_data.get("stage5_coords_m3_ref"), sp_data.get("stage5_coords_detour")),
                ("Grid-Only M3", sp_data["grid_only_metrics"], sp_data["grid_only_detour"]),
            ):
                if not m_obj:
                    continue
                g = m_obj["end_to_end"]["G"]
                v = m_obj["verify"]
                col = v["by_gold_reason"]["collision"]
                n_inv = int(v.get("n_gold_invalid", 35))
                n_col = int(col.get("n_gold_invalid", col.get("n_total", 9)))
                fa_valid = v["confusion_2x3"]["valid"]["invalid"]
                n_gv = v["n_gold_valid"]
                ce1 = m_obj["controlled_repair"]["E+_k1"]
                ce2 = m_obj["controlled_repair"]["E+_k2"]
                cs1 = m_obj["controlled_repair"]["S+_k1"]
                es1 = m_obj["end_to_end"]["S+_k1"]
                ee1 = m_obj["end_to_end"]["E+_k1"]
                det_s = f"`{det_obj['detour_solved_when_rf_fails']}`/{det_obj['rf_fail_maps']}" if det_obj else "—"
                lines.append(
                    f"| `{sp}` | `{tag}` | {g['n_success']}/{g['n_feasible']} ({_fmt_pct(g['success_rate'])}) | {det_s} | "
                    f"{v['macro_f1']:.4f} / {v['n_correct_step']}/{n_inv} | "
                    f"**{col['n_correct_step']}/{n_col}** / {round(col['invalid_detection_rate'] * n_col)}/{n_col} | "
                    f"{fa_valid}/{n_gv} ({_fmt_pct(fa_valid / n_gv if n_gv else 0.0)}) | "
                    f"{ce1['n_success']}/{ce1['n_feasible']}→{ce2['n_success']}/{ce2['n_feasible']} | "
                    f"{cs1['n_success']}/{cs1['n_feasible']} | "
                    f"{es1['n_success']}/{es1['n_total']} / {ee1['n_success']}/{ee1['n_total']} |"
                )
            cv = sp_data.get("cross_verifier_on_stage5_g_fails")
            if cv:
                cross_ver_rows.append((sp, cv))
        lines.append("")

        if cross_ver_rows:
            lines.extend([
                "### Table 6.2B-2. Cross-Verifier Fixed-Candidate Audit (`Grid-Only` Verifier on Stage 5 `Coords-M3 G` Failures)",
                "",
                "| Split | Stage 5 `G` Fails | Detected Invalid | Collision Fails | Col Detected | Col False-Accept (`valid=True`) | Col Parse-Error / Abstain | Col Localized | All Parse-Error / Abstain |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for sp, cv in cross_ver_rows:
                lines.append(
                    f"| `{sp}` | {cv['n_stage5_g_failed']} | "
                    f"{cv['n_detected_invalid']}/{cv['n_stage5_g_failed']} ({_fmt_pct(cv['detection_rate_all_g_fails'])}) | "
                    f"{cv['n_collision_g_failed']} | "
                    f"**{cv['n_collision_detected']}/{cv['n_collision_g_failed']}** ({_fmt_pct(cv['collision_detection_rate'])}) | "
                    f"{cv['n_collision_false_accepted']} | "
                    f"{cv['n_collision_parse_error']} | "
                    f"**{cv['n_collision_localized']}/{cv['n_collision_g_failed']}** ({_fmt_pct(cv['collision_localization_rate'])}) | "
                    f"{cv['n_parse_error']} |"
                )
            lines.append("")

    # ---- Table D: dev Feedback Attribution Micro-Probe ----
    fbp = summary.get("dev_feedback_attribution_probe")
    if fbp:
        arm_md_labels = {
            "real_state": "`real_state` (真实执行器反馈)",
            "uninformative_state": "`uninformative_state` (等格式空反馈)",
            "length_valid_shuffled_state": "`length_valid_shuffled_state` (步号上界受限置换：`step <= L+1`，不保证原因/动作相容)",
        }
        lines.extend([
            "## Table 6.2D. `dev` Controlled Repair Feedback Attribution Micro-Probe (`Flan-T5-small M3`, K=1)",
            "",
            f"- **步号上界受限置换（`step <= L+1`，不保证原因/动作相容）核查**: `out_of_range_steps={fbp['length_valid_shuffle_meta']['out_of_range_steps']}`, `fixed_points={fbp['length_valid_shuffle_meta']['fixed_points']}`",
            "",
            "| Feedback Condition | `Succ / Feas` | Exact Input Repeat | Orig Err-Prefix Preserved | Still Invalid / Shifted Later | Wall (s) |",
            "| :--- | :---: | ---: | ---: | :---: | ---: |",
        ])
        for aname, adata in fbp["arms"].items():
            sc = adata["score"]
            bh = adata["behavior"]
            spnd = adata["spend"]
            lbl = arm_md_labels.get(aname, f"`{aname}`")
            lines.append(
                f"| {lbl} | {sc['n_success']}/{sc['n_feasible']} ({_fmt_pct(sc['success_rate'])}) | "
                f"{bh['exact_input_repeat_count']}/{bh['n_total']} | {bh['orig_err_prefix_preserved_count']}/{bh['n_total']} | "
                f"{bh['still_invalid_count']} / {bh['first_err_shifted_later_count']} | {spnd['actual_wall_seconds']:.2f} |"
            )
        pc = fbp["paired_contrasts"]
        lines.append(
            f"- **Paired Contrasts**: `Real − Uninformative` = {_fmt_ci_pp(pc['real_vs_uninformative_sr'])}; "
            f"`Real − 步号上界受限置换 (step <= L+1)` = {_fmt_ci_pp(pc['real_vs_lv_shuffled_sr'])}; "
            f"`Uninformative − 步号上界受限置换 (step <= L+1)` = {_fmt_ci_pp(pc['uninformative_vs_lv_shuffled_sr'])}"
        )
        lines.append("")

    # ---- Table E: CostLedger Summary (Dual Actual vs Standalone-Equivalent) ----
    csum = summary.get("cost_ledger_summary", {})
    by_b = csum.get("by_device_bucket", {})
    lines.extend([
        "## Table 6.2E. Stage 6.2 `CostLedger` Dual Accounting (Isolated from Stage 5 & Stage 6.1)",
        "",
        "| Device Bucket | Actual / Standalone Calls | Actual In / Out Toks | Standalone In / Out Toks | Exec Online / Offline | Actual Wall (s) / GPU-h | Standalone Wall (s) / GPU-h | Peak VRAM Act / Std (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for bname, binfo in sorted(by_b.items()):
        act = binfo["actual_spend"]
        std = binfo["standalone_equivalent_spend"]
        if act["n_records"] == 0 and std["n_records"] == 0:
            continue
        act_vram = (
            f"{act['peak_vram_allocated_mb']:.0f}/{act['peak_vram_reserved_mb']:.0f}"
            if act.get("peak_vram_allocated_mb") is not None
            else "—"
        )
        std_vram = (
            f"{std['peak_vram_allocated_mb']:.0f}/{std['peak_vram_reserved_mb']:.0f}"
            if std.get("peak_vram_allocated_mb") is not None
            else "—"
        )
        lines.append(
            f"| `{bname}` | {act['model_calls']} / {std['model_calls']} | "
            f"{act['input_tokens']:,} / {act['output_tokens']:,} | "
            f"{std['input_tokens']:,} / {std['output_tokens']:,} | "
            f"{act['executor_calls_online']} / {act['executor_calls_offline']} | "
            f"{act['wall_seconds']:.2f}s / {act['gpu_hours_if_gpu']:.4f} | "
            f"{std['wall_seconds']:.2f}s / {std['gpu_hours_if_gpu']:.4f} | "
            f"{act_vram} / {std_vram} |"
        )
    lines.extend([
        "",
        "> **记账口径说明 (Dual-Cost & Offline `execute()` Accounting Notes)**:",
        "> 1. **Actual Spend (`cache_hit=False`)**: 仅统计本次运行实际执行的 GPU 推理/训练支出；复用的历史 `Grid-Only` 训练权重与各 CPAT 臂共享的初始 `G` 调用均以 `cache_hit=True` 入账，不重复计入本次实际支出。",
        "> 2. **Standalone-Equivalent Spend (`cache_hit=False + True`)**: 完整包含历史 `Grid-Only` 训练回放与每个评估臂按 `sample_id` 从源账本导入的共享 `G` 调用成本，用于各臂独立运行的公平横向对比。",
        "> 3. **离线 `execute()` 复算口径**: `Exec Online` 严格统计在线 `E`/`E+` 修复环路内执行器调用（`G`/`verify`/`S+`/跨验证器均在 `forbid_online_executor()` 守卫下恒为 `0`）；`Exec Offline` 统计显式写入 `CostLedger`（`phase=\"eval_offline\"`）的终局/Round-1 评估调用；评分函数（`score_end_to_end`/`score_controlled_repair`）、曼哈顿绕障分析（`compute_manhattan_detour_stats`）与自助法区间内的纯 CPU 确定性 `execute()` 复算属于离线后处理，不单独计入 `CostLedger`（CPU `execute()` 耗时记 `wall_ms=0.0`）。",
        "",
    ])
    return "\n".join(lines)


def run_stage6_innovations(
    *,
    track: str,
    dataset_dir: Path | str,
    primary_run_dir: Path | str,
    output_dir: Path | str,
    grid_ckpt_dir: Optional[Path | str] = None,
    require_existing_grid_ckpt: bool = False,
    splits: Sequence[str] = ("dev",),
    components: Sequence[str] = ALL_COMPONENTS,
    epochs: float = 3.0,
    batch_size: int = 4,
    grad_accum: int = 1,
    grad_checkpointing: bool = False,
    learning_rate: Optional[float] = None,
    cot_style: str = "indexed",
    numbered_actions: bool = True,
    seed: int = 405106,
    coord_null_seed: int = 405106,
    soft_lambda: float = 4.0,
    k_rounds: int = 2,
    bootstrap_resamples: int = 2000,
    max_input_tokens: int = 384,
    device_bucket: Optional[str] = None,
    trainer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    runner_factory: Optional[Callable[[str | Mapping[str, str], str, int], ModelRunner]] = None,
    cpat_repair_fn: Optional[Callable[..., Tuple[ModelCallResult, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Orchestrate Stage 6.2 post-diagnostic innovations with strict split, zero-retrain & hash guards."""
    if track not in ("practice", "formal"):
        raise ContractError(f"Invalid --track {track!r}; expected 'practice' or 'formal'.")
    if epochs <= 0 or epochs > 3.0:
        raise ContractError(f"v2.2 hard epoch cap violated: epochs={epochs} > 3.0")

    splits_norm = tuple(dict.fromkeys(splits))
    for sp in splits_norm:
        if sp not in ("dev", "test_id", "test_ood"):
            raise ContractError(f"Unsupported split {sp!r}; expected dev, test_id, or test_ood.")

    comps_norm = tuple(dict.fromkeys(c.lower() for c in components))
    for c in comps_norm:
        if c not in ALL_COMPONENTS:
            raise ContractError(f"Unsupported component {c!r}; expected one of {ALL_COMPONENTS}")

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

    prim_root = Path(primary_run_dir)
    prim_bundle_path = prim_root / "summary_bundle.json"
    prim_manifest_path = prim_root / "run_manifest.json"
    if not prim_bundle_path.is_file() or not prim_manifest_path.is_file():
        raise ContractError(f"Missing sealed Stage 5 artifacts in {prim_root}.")
    prim_bundle = json.loads(prim_bundle_path.read_text(encoding="utf-8"))
    prim_manifest = json.loads(prim_manifest_path.read_text(encoding="utf-8"))
    if prim_bundle.get("metadata", {}).get("track") != track:
        raise ContractError("Track isolation violation between --track and --primary-run-dir.")
    if prim_bundle.get("metadata", {}).get("data_manifest_sha256") != data_manifest_sha:
        raise ContractError("Dataset SHA-256 mismatch between --dataset-dir and --primary-run-dir.")

    out_root = Path(output_dir)
    if out_root.resolve() == prim_root.resolve():
        raise ContractError("--output-dir must be strictly isolated from --primary-run-dir.")

    primary_key = str(prim_bundle["primary_selection"]["selected_model_key"])
    primary_model_id = str(prim_bundle["primary_selection"]["selected_model_id"])
    # Resolve LR from Stage 5 baseline_specs unless explicitly overridden
    if learning_rate is None:
        lr_match = [
            float(b["learning_rate"])
            for b in prim_manifest.get("baseline_specs", [])
            if b.get("model_key") == primary_key
        ]
        eff_lr = lr_match[0] if lr_match else 1e-3
    else:
        eff_lr = float(learning_rate)

    pb_coords = PromptBuilder(grid_representation="coords")
    pb_grid = PromptBuilder(grid_representation="grid_only")

    # =========================================================================
    # PRE-LOAD DUAL CHECKPOINT FINGERPRINT GATE (strictly BEFORE opening test splits!)
    # =========================================================================
    sealed_m3_rel = f"{primary_key}/M3_multitask_stcot_{cot_style}"
    sealed_m3_root = prim_root / "checkpoints" / sealed_m3_rel
    validated_coords = validate_stage62_checkpoint(
        ckpt_root=sealed_m3_root,
        expected_track=track,
        expected_data_manifest_sha256=data_manifest_sha,
        expected_template_bundle_hash=pb_coords.template_bundle_hash,
        expected_model_id=primary_model_id,
        expected_training_regime="multitask",
        expected_task_subset="all",
        expected_verify_cot_style=cot_style,
        expected_repair_use_state=True,
        expected_numbered_actions=numbered_actions,
        expected_grid_representation="coords",
        expected_coord_null_ratio=0.15,
        expected_coord_null_seed=coord_null_seed,
        expected_coord_null_ids_hash=None,
        expected_learning_rate=eff_lr,
        expected_batch_size=batch_size,
        expected_grad_accum=grad_accum,
        expected_epochs=epochs,
        expected_seed=seed,
        strict=True,
    )
    assert validated_coords is not None
    sealed_m3_final, sealed_m3_manifest = validated_coords
    coords_ckpt_hash = str(sealed_m3_manifest["checkpoint_hash"])
    expected_mask_hash = _extract_manifest_mask_hash(sealed_m3_manifest)
    if not expected_mask_hash:
        raise ContractError(f"Sealed Stage 5 Coords-M3 manifest missing coord_null_ids_hash: {sealed_m3_root}")

    need_grid_ckpt = ("grid_only" in comps_norm) or ("grid_cpat" in comps_norm) or require_existing_grid_ckpt
    grid_ckpt_root: Optional[Path] = None
    is_external_grid_ckpt = False
    prevalidated_grid: Optional[Tuple[Path, Dict[str, Any]]] = None
    if need_grid_ckpt:
        if grid_ckpt_dir is not None:
            cand = Path(grid_ckpt_dir)
            if (
                cand.name == "final_model"
                and not (cand / "train_manifest.json").is_file()
                and (cand.parent / "train_manifest.json").is_file()
            ):
                cand = cand.parent
            grid_ckpt_root = cand
        else:
            grid_ckpt_root = out_root / "checkpoints" / "grid_only" / primary_key / f"M3_grid_only_stcot_{cot_style}"

        if _is_subpath(out_root, grid_ckpt_root):
            raise ContractError(
                f"--output-dir ({out_root}) must not overlap or reside inside --grid-ckpt-dir ({grid_ckpt_root})."
            )
        is_external_grid_ckpt = (grid_ckpt_dir is not None) and (not _is_subpath(grid_ckpt_root, out_root))
        strict_grid_check = bool(require_existing_grid_ckpt or is_external_grid_ckpt)

        prevalidated_grid = validate_stage62_checkpoint(
            ckpt_root=grid_ckpt_root,
            expected_track=track,
            expected_data_manifest_sha256=data_manifest_sha,
            expected_template_bundle_hash=pb_grid.template_bundle_hash,
            expected_model_id=primary_model_id,
            expected_training_regime="multitask",
            expected_task_subset="all",
            expected_verify_cot_style=cot_style,
            expected_repair_use_state=True,
            expected_numbered_actions=numbered_actions,
            expected_grid_representation="grid_only",
            expected_coord_null_ratio=0.15,
            expected_coord_null_seed=coord_null_seed,
            expected_coord_null_ids_hash=expected_mask_hash,
            expected_learning_rate=eff_lr,
            expected_batch_size=batch_size,
            expected_grad_accum=grad_accum,
            expected_epochs=epochs,
            expected_seed=seed,
            strict=strict_grid_check,
        )

    out_root.mkdir(parents=True, exist_ok=True)

    # HARD SPLIT GATE: Load ONLY requested splits (never open test_id/test_ood under --splits dev!)
    bundles: Dict[str, SplitBundle] = {
        sp: load_split_bundle(ds_root, sp, include_private_targets=True)
        for sp in splits_norm
    }

    ledger = CostLedger()
    hw_profile = _collect_hardware_profile_safe()
    if device_bucket is None:
        use_cuda = bool(hw_profile.get("cuda_available"))
        if not use_cuda:
            device_bucket = "cpu"
        elif track == "formal":
            device_bucket = "gpu_4060ti_formal"
        else:
            device_bucket = "gpu_4060ti_practice"

    do_train = trainer_fn or _default_hf_trainer
    make_runner = runner_factory or _default_hf_runner_factory
    do_cpat_repair = cpat_repair_fn or invoke_repair_with_cpat

    summary: Dict[str, Any] = {
        "schema_version": "2.0",
        "contract_version": "2.2",
        "stage": "stage6_2_post_diagnostic_innovations",
        "metadata": {
            "track": track,
            "dataset_version": bundles[splits_norm[0]].dataset_version,
            "data_manifest_sha256": data_manifest_sha,
            "git_commit": _git_commit_or_none(),
            "primary_run_dir": str(prim_root),
            "output_dir": str(out_root),
            "primary_model_key": primary_key,
            "primary_model_id": primary_model_id,
            "learning_rate": eff_lr,
            "splits_evaluated": list(splits_norm),
            "components_requested": list(comps_norm),
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "cot_style": cot_style,
            "numbered_actions": numbered_actions,
            "seed": seed,
            "coord_null_seed": coord_null_seed,
            "expected_coord_null_ids_hash": expected_mask_hash,
            "coords_m3_checkpoint_dir": str(sealed_m3_final),
            "coords_m3_checkpoint_hash": coords_ckpt_hash,
            "grid_ckpt_dir": str(grid_ckpt_root) if grid_ckpt_root is not None else None,
            "grid_only_checkpoint_hash": (
                str(prevalidated_grid[1]["checkpoint_hash"]) if prevalidated_grid is not None else None
            ),
            "require_existing_grid_ckpt": bool(require_existing_grid_ckpt),
            "soft_lambda": soft_lambda,
            "k_rounds": k_rounds,
            "device_bucket": device_bucket,
            "coords_template_bundle_hash": pb_coords.template_bundle_hash,
            "grid_only_template_bundle_hash": pb_grid.template_bundle_hash,
            "cost_accounting_notes": {
                "shared_g_accounting": "Per-sample_id initial G tokens/latency imported from source ledger and logged with cache_hit=True for all 6 CPAT arms.",
                "reused_grid_train_accounting": "Historical Grid-Only training replay logged with cache_hit=True (included in standalone_equivalent_spend only, excluded from Gate 2 actual_spend).",
                "offline_execute_accounting": "executor_calls_online counts E/E+ loop calls (0 for S+/G/verify/cross-verifier); executor_calls_offline counts logged eval_offline calls; post-hoc CPU scoring/detour/bootstrap execute() recomputations are unbilled offline post-processing.",
            },
            "hardware_profile": hw_profile,
        },
    }

    # =========================================================================
    # COMPONENT 1 & 4: Frozen Stage 5 Coords-M3 (CPAT 4-Arm + dev Feedback Probe)
    # =========================================================================
    if "cpat" in comps_norm or ("dev_fb_probe" in comps_norm and "dev" in bundles):
        r_coords = make_runner(str(sealed_m3_final), primary_model_id, max_input_tokens)
        try:
            if "cpat" in comps_norm:
                print(f"=== [Stage 6.2A] Matched 4-Arm CPAT on Frozen Coords-M3 ({list(splits_norm)}) ===", flush=True)
                cpat_by_split: Dict[str, Any] = {}
                stage5_ledger_path = prim_root / "cost_ledger.jsonl"
                for sp in splits_norm:
                    sealed_g = prim_root / "eval" / primary_key / "M3" / sp / "pred_e2e_G.jsonl"
                    cpat_by_split[sp] = run_cpat_study_on_split(
                        label="coords_m3",
                        bundle=bundles[sp],
                        runner=r_coords,
                        pb=pb_coords,
                        out_dir=out_root / "cpat_coords_m3" / sp,
                        ledger=ledger,
                        device_bucket=device_bucket,
                        cot_style=cot_style,
                        numbered_actions=numbered_actions,
                        k_rounds=k_rounds,
                        soft_lambda=soft_lambda,
                        seed=seed,
                        bootstrap_resamples=bootstrap_resamples,
                        cpat_repair_fn=do_cpat_repair,
                        preloaded_g_path=sealed_g if sealed_g.is_file() else None,
                        preloaded_g_ledger_path=stage5_ledger_path if stage5_ledger_path.is_file() else None,
                        preloaded_g_condition=f"{sp}:{primary_key}:M3:G",
                        run_ctrl_cpat=True,
                    )
                summary["innovation_a_cpat_coords_m3"] = cpat_by_split

            if "dev_fb_probe" in comps_norm and "dev" in bundles:
                print("=== [Stage 6.2D] dev Controlled Repair Feedback Attribution Micro-Probe ===", flush=True)
                summary["dev_feedback_attribution_probe"] = run_dev_feedback_attribution_probe(
                    bundle=bundles["dev"],
                    runner=r_coords,
                    pb=pb_coords,
                    out_dir=out_root / "dev_fb_probe",
                    ledger=ledger,
                    device_bucket=device_bucket,
                    cot_style=cot_style,
                    numbered_actions=numbered_actions,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                )
        finally:
            _release_runner(r_coords)

    # =========================================================================
    # COMPONENT 2 & 3: Innovation B (Grid-Only 77M M3) + Grid-Only + CPAT Synergy
    # =========================================================================
    if "grid_only" in comps_norm or "grid_cpat" in comps_norm:
        from p6_models.trainer import TrainConfig

        assert grid_ckpt_root is not None
        print("=== [Stage 6.2B] Grid-Only 2D Spatial-Grid Serialization (77M M3) ===", flush=True)
        if prevalidated_grid is not None:
            grid_final_dir, grid_manifest = prevalidated_grid
            _replay_reused_grid_train_cost(
                ledger,
                manifest=grid_manifest,
                device_bucket=device_bucket,
                condition_label=f"stage62_grid_only:{primary_key}:M3",
                source_ckpt_dir=grid_ckpt_root,
            )
            grid_reused = True
            print(f"  [Stage 6.2B Reuse] {grid_final_dir} (hash={grid_manifest['checkpoint_hash'][:12]}...)", flush=True)
        else:
            if require_existing_grid_ckpt or is_external_grid_ckpt:
                raise ContractError(
                    f"Zero-retrain gate active: refusing to train Grid-Only checkpoint at {grid_ckpt_root}."
                )
            cfg_grid = TrainConfig(
                model_id=primary_model_id,
                training_regime="multitask",
                task_subset="all",
                verify_cot_style=cot_style,
                repair_use_state=True,
                numbered_actions=numbered_actions,
                grid_representation="grid_only",
                coord_null_ratio=0.15,
                coord_null_seed=coord_null_seed,
                num_train_epochs=epochs,
                learning_rate=eff_lr,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                max_input_tokens=max_input_tokens,
                gradient_checkpointing=grad_checkpointing,
                seed=seed,
                track=track,
                condition_label=f"stage62_grid_only:{primary_key}:M3",
            )
            print(f"  [Stage 6.2B Train] {primary_model_id} grid_only M3 (seed={seed}, lr={eff_lr})", flush=True)
            grid_manifest = do_train(cfg_grid, ds_root, grid_ckpt_root, pb_grid, ledger)
            grid_final_dir = Path(grid_manifest["checkpoint_dir"])
            grid_reused = False
            # Verify newly trained checkpoint disk hash & exact same 210 coord_null IDs as Stage 5 M3
            _verify_checkpoint_disk_hash(grid_final_dir, grid_manifest)
            got_mask_hash = _extract_manifest_mask_hash(grid_manifest)
            if got_mask_hash is not None and got_mask_hash != expected_mask_hash:
                raise ContractError(
                    f"Grid-Only coord_null_ids_hash mismatch vs Stage 5 M3: {got_mask_hash} != {expected_mask_hash}"
                )
            summary["metadata"]["grid_only_checkpoint_hash"] = str(grid_manifest["checkpoint_hash"])

        r_grid = make_runner(str(grid_final_dir), primary_model_id, max_input_tokens)
        try:
            if "grid_only" in comps_norm:
                grid_splits_out: Dict[str, Any] = {}
                sealed_pm = prim_bundle.get("primary_main_results") or {}
                for sp in splits_norm:
                    eval_dir = out_root / "eval" / "grid_only" / primary_key / "M3" / sp
                    res = evaluate_system_on_split(
                        track=track,
                        model_key=primary_key,
                        system_tag="M3_grid_only",
                        runner=r_grid,
                        bundle=bundles[sp],
                        pb=pb_grid,
                        out_dir=eval_dir,
                        master_ledger=ledger,
                        cot_style=cot_style,
                        repair_use_state=True,
                        numbered_actions=numbered_actions,
                        run_k2=True,
                        run_null_ablation=True,
                        run_shuffled_fb=(sp == "dev"),
                        run_regen=True,
                        device_bucket=device_bucket,
                        seed=seed,
                        bootstrap_resamples=bootstrap_resamples,
                    )
                    grid_g_preds = [
                        json.loads(line)
                        for line in (eval_dir / "pred_e2e_G.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    grid_detour = compute_manhattan_detour_stats(bundles[sp], grid_g_preds)

                    # Read-only reference metrics & detour stats from sealed Stage 5 Coords-M3
                    stage5_m3_ref = (sealed_pm.get(sp) or {}).get("M3")
                    sealed_g_path = prim_root / "eval" / primary_key / "M3" / sp / "pred_e2e_G.jsonl"
                    stage5_detour = None
                    cross_ver = None
                    if sealed_g_path.is_file():
                        s5_g_preds = [
                            json.loads(line)
                            for line in sealed_g_path.read_text(encoding="utf-8").splitlines()
                            if line.strip()
                        ]
                        stage5_detour = compute_manhattan_detour_stats(bundles[sp], s5_g_preds)
                        cross_ver = run_cross_verifier_fixed_candidate_audit(
                            bundle=bundles[sp],
                            sealed_g_path=sealed_g_path,
                            grid_runner=r_grid,
                            pb_grid=pb_grid,
                            out_dir=out_root / "eval" / "grid_only" / "cross_verifier" / sp,
                            ledger=ledger,
                            device_bucket=device_bucket,
                            cot_style=cot_style,
                            numbered_actions=numbered_actions,
                        )

                    grid_splits_out[sp] = {
                        "grid_only_metrics": res["metrics"],
                        "grid_only_detour": grid_detour,
                        "stage5_coords_m3_ref": stage5_m3_ref,
                        "stage5_coords_detour": stage5_detour,
                        "cross_verifier_on_stage5_g_fails": cross_ver,
                    }

                summary["innovation_b_grid_only_m3"] = {
                    "reused": grid_reused,
                    "checkpoint_dir": str(grid_final_dir),
                    "train_manifest": grid_manifest,
                    "splits": grid_splits_out,
                }

            if "grid_cpat" in comps_norm:
                print(f"=== [Stage 6.2C] Synergy: Grid-Only M3 + CPAT ({list(splits_norm)}) ===", flush=True)
                grid_cpat_by_split: Dict[str, Any] = {}
                existing_s62_ledger = out_root / "cost_ledger_stage62.jsonl"
                for sp in splits_norm:
                    grid_g_path = out_root / "eval" / "grid_only" / primary_key / "M3" / sp / "pred_e2e_G.jsonl"
                    grid_cpat_by_split[sp] = run_cpat_study_on_split(
                        label="grid_only_m3",
                        bundle=bundles[sp],
                        runner=r_grid,
                        pb=pb_grid,
                        out_dir=out_root / "cpat_grid_only_m3" / sp,
                        ledger=ledger,
                        device_bucket=device_bucket,
                        cot_style=cot_style,
                        numbered_actions=numbered_actions,
                        k_rounds=k_rounds,
                        soft_lambda=soft_lambda,
                        seed=seed,
                        bootstrap_resamples=bootstrap_resamples,
                        cpat_repair_fn=do_cpat_repair,
                        preloaded_g_path=grid_g_path if grid_g_path.is_file() else None,
                        preloaded_g_ledger_path=existing_s62_ledger if existing_s62_ledger.is_file() else None,
                        preloaded_g_condition=f"{sp}:{primary_key}:M3_grid_only:G",
                        run_ctrl_cpat=True,
                    )
                summary["innovation_ab_grid_cpat"] = grid_cpat_by_split
        finally:
            _release_runner(r_grid)

    # Persist isolated CostLedger, JSON summary, and Markdown tables
    ledger.write_jsonl(out_root / "cost_ledger_stage62.jsonl")
    summary["cost_ledger_summary"] = ledger.summarize()
    _write_json(out_root / "stage62_summary.json", summary)
    tables_md = render_stage62_tables_md(summary)
    (out_root / "stage62_tables.md").write_text(tables_md, encoding="utf-8")
    print(f"=== [Stage 6.2 Complete] Summary: {out_root}/stage62_tables.md ===", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 6.2 post-diagnostic innovations (CPAT + Grid-Only + Grid+CPAT + dev fb probe)."
    )
    parser.add_argument("--track", required=True, choices=("practice", "formal"))
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--primary-run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--grid-ckpt-dir",
        type=Path,
        default=None,
        help="Read-only path to an existing Grid-Only M3 checkpoint directory (e.g. Gate 1 checkpoint).",
    )
    parser.add_argument(
        "--require-existing-grid-ckpt",
        action="store_true",
        default=False,
        help="Hard zero-retrain gate: abort with ContractError before loading test splits if Grid-Only checkpoint is missing or fails hash/config checks.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev"],
        choices=("dev", "test_id", "test_ood"),
        help="Strict split gate (default: ['dev']; test splits are never opened unless explicitly passed).",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        default=list(ALL_COMPONENTS),
        choices=ALL_COMPONENTS,
        help="Subset of Stage 6.2 components to run.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--cot-style", default="indexed", choices=("indexed", "compact"))
    parser.add_argument("--numbered-actions", dest="numbered_actions", action="store_true", default=True)
    parser.add_argument("--no-numbered-actions", dest="numbered_actions", action="store_false")
    parser.add_argument("--seed", type=int, default=405106)
    parser.add_argument("--coord-null-seed", type=int, default=405106)
    parser.add_argument("--soft-lambda", type=float, default=4.0)
    parser.add_argument("--k-rounds", type=int, default=2, choices=(1, 2))
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--max-input-tokens", type=int, default=384)
    parser.add_argument(
        "--device-bucket",
        default=None,
        choices=("cpu", "gpu_4060ti_practice", "gpu_4060ti_formal"),
    )
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir or (
        Path("artifacts/formal/data_formal_v22")
        if args.track == "formal"
        else Path("artifacts/practice/data_prac_v22")
    )
    primary_run_dir = args.primary_run_dir or (
        Path("artifacts/formal/run_formal_v22")
        if args.track == "formal"
        else Path("artifacts/practice/formal_rehearsal_v22")
    )
    output_dir = args.output_dir or (
        Path("artifacts/formal/tier2_stage6_innovations")
        if args.track == "formal"
        else Path("artifacts/practice/tier2_stage6_innovations")
    )

    run_stage6_innovations(
        track=args.track,
        dataset_dir=dataset_dir,
        primary_run_dir=primary_run_dir,
        output_dir=output_dir,
        grid_ckpt_dir=args.grid_ckpt_dir,
        require_existing_grid_ckpt=args.require_existing_grid_ckpt,
        splits=args.splits,
        components=args.components,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        grad_checkpointing=args.grad_checkpointing,
        learning_rate=args.learning_rate,
        cot_style=args.cot_style,
        numbered_actions=args.numbered_actions,
        seed=args.seed,
        coord_null_seed=args.coord_null_seed,
        soft_lambda=args.soft_lambda,
        k_rounds=args.k_rounds,
        bootstrap_resamples=args.bootstrap_resamples,
        max_input_tokens=args.max_input_tokens,
        device_bucket=args.device_bucket,
    )


if __name__ == "__main__":
    main()
