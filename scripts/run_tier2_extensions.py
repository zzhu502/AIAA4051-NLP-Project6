#!/usr/bin/env python3
"""Stage 6 Tier-2 isolated appendix runner (6A cross-scale M3, 6B 3-seed robustness, 6C formal 2x2).

Strict v2.2 & Stage 5 isolation guarantees:
- NEVER modifies any file inside `--primary-run-dir` (e.g. sealed `artifacts/formal/run_formal_v22/`).
- Enforces strict `--track` and `data_manifest_sha256` validation on dataset and all reused checkpoints.
- Enforces `<= 3.0 epochs` hard cap, `forbid_online_executor()` on all `S/S+` branches, and
  `E/E+` `K=1 -> K=2` zero-regression invariants via `run_formal_track.evaluate_system_on_split`.
- Logs all Tier-2 GPU & CPU spend separately under `output_dir/cost_ledger_tier2.jsonl` and
  exports publication-ready `tier2_stage6_summary.json` + `tier2_stage6_tables.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from p6_core import ContractError, CostLedger, file_sha256
from p6_models import ModelRunner, PromptBuilder
from p6_models.dataset_io import SplitBundle, load_split_bundle
from run_formal_track import (
    BaselineModelSpec,
    _collect_hardware_profile_safe,
    _default_hf_runner_factory,
    _default_hf_trainer,
    _git_commit_or_none,
    _release_runner,
    _replay_reused_train_cost,
    _write_json,
    evaluate_system_on_split,
    validate_reused_checkpoint,
)


def _fmt_pct(val: Optional[float], digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_f1(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val:.4f}"


def _mean_sd(values: Sequence[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "values": []}
    mean_v = statistics.mean(vals)
    sd_v = statistics.stdev(vals) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "values": [round(v, 6) for v in vals],
    }


def _extract_compact_split_metrics(m: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Extract comparable headline metrics from an `evaluate_system_on_split` metrics dict."""
    ver = m.get("verify", {})
    ctrl = m.get("controlled_repair", {})
    e2e = m.get("end_to_end", {})
    s_key = "S+" if "S+_k1" in ctrl else "S"
    e_key = "E+" if "E+_k1" in ctrl else "E"
    e_trans = ctrl.get(f"{e_key}_k1_to_k2") or {}
    s_trans = ctrl.get(f"{s_key}_k1_to_k2") or {}
    return {
        "composite_score": m.get("composite_dev_score"),
        "gen_sr": (e2e.get("G") or {}).get("success_rate"),
        "verify_macro_f1": ver.get("macro_f1"),
        "verify_strict_f1": (ver.get("stcot_diagnostics") or {}).get("strict_cot_macro_f1"),
        "verify_loc_acc": ver.get("localization_accuracy"),
        "verify_collision_loc": ((ver.get("by_gold_reason") or {}).get("collision") or {}).get("localization_accuracy"),
        "ctrl_s_k1": (ctrl.get(f"{s_key}_k1") or {}).get("success_rate"),
        "ctrl_s_k2": (ctrl.get(f"{s_key}_k2") or {}).get("success_rate"),
        "ctrl_e_k1": (ctrl.get(f"{e_key}_k1") or {}).get("success_rate"),
        "ctrl_e_k2": (ctrl.get(f"{e_key}_k2") or {}).get("success_rate"),
        "ctrl_e_opt_succ": (ctrl.get(f"{e_key}_k1") or {}).get("optimality_success"),
        "ctrl_e_k1_to_k2_rescued": e_trans.get("rescued"),
        "ctrl_e_k1_to_k2_broken": e_trans.get("broken"),
        "ctrl_s_k1_to_k2_rescued": s_trans.get("rescued"),
        "ctrl_s_k1_to_k2_broken": s_trans.get("broken"),
        "ctrl_regen": (ctrl.get("regen_reference") or {}).get("success_rate"),
        "e2e_s_k1": (e2e.get(f"{s_key}_k1") or {}).get("success_rate"),
        "e2e_e_k1": (e2e.get(f"{e_key}_k1") or {}).get("success_rate"),
        "e2e_e_k2": (e2e.get(f"{e_key}_k2") or {}).get("success_rate"),
    }


def _train_or_reuse_tier2(
    *,
    spec: BaselineModelSpec,
    ckpt_subdir: str,
    training_regime: str,
    task_subset: str,
    verify_cot_style: Optional[str],
    repair_use_state: bool,
    numbered_actions: bool,
    seed: int,
    epochs: float,
    batch_size: int,
    grad_accum: int,
    grad_checkpointing: bool,
    max_input_tokens: int,
    track: str,
    condition_label: str,
    ds_root: Path,
    out_root: Path,
    primary_run_dir: Optional[Path],
    primary_ckpt_rel: Optional[str],
    data_manifest_sha: str,
    pb: PromptBuilder,
    ledger: CostLedger,
    device_bucket: str,
    do_train: Callable[..., Dict[str, Any]],
) -> Tuple[str, Dict[str, Any], bool]:
    """Train into `out_root/checkpoints/...` or strictly reuse a verified same-track checkpoint."""
    from p6_models.trainer import TrainConfig

    search_roots: List[Path] = [out_root / "checkpoints" / ckpt_subdir]
    if primary_run_dir is not None and primary_ckpt_rel is not None:
        search_roots.append(primary_run_dir / "checkpoints" / primary_ckpt_rel)

    for cand in search_roots:
        found = validate_reused_checkpoint(
            ckpt_root=cand,
            expected_track=track,
            expected_data_manifest_sha256=data_manifest_sha,
            expected_model_id=spec.model_id,
            expected_training_regime=training_regime,
            expected_task_subset=task_subset,
            expected_verify_cot_style=verify_cot_style,
            expected_repair_use_state=repair_use_state,
            expected_numbered_actions=numbered_actions,
            expected_seed=seed,
        )
        if found is not None:
            final_dir, manifest = found
            _replay_reused_train_cost(
                ledger,
                manifest=manifest,
                device_bucket=device_bucket,
                condition_label=condition_label,
            )
            print(f"  [Tier-2 Reuse] {ckpt_subdir} <- {final_dir}", flush=True)
            return str(final_dir), manifest, True

    cfg = TrainConfig(
        model_id=spec.model_id,
        training_regime=training_regime,
        task_subset=task_subset,
        verify_cot_style=verify_cot_style,
        repair_use_state=repair_use_state,
        numbered_actions=numbered_actions,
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
        condition_label=condition_label,
    )
    target_dir = out_root / "checkpoints" / ckpt_subdir
    print(f"  [Tier-2 Train] {ckpt_subdir} ({spec.model_id}, seed={seed}, lr={spec.learning_rate})", flush=True)
    manifest = do_train(cfg, ds_root, target_dir, pb, ledger)
    return str(manifest["checkpoint_dir"]), manifest, False


def render_tier2_tables_md(summary: Mapping[str, Any]) -> str:
    """Render publication-ready Markdown appendix tables for Stage 6.1 (6A / 6B / 6C)."""
    meta = summary["metadata"]
    hw = meta.get("hardware_profile") or {}
    lines: List[str] = [
        f"# AIAA 4051 P6 — Stage 6 Tier-2 Isolated Appendix Tables (`{meta['track']}` track)",
        "",
        f"- **Track**: `{meta['track']}` | **Dataset**: `{meta['dataset_version']}` (`data_manifest_sha256={meta['data_manifest_sha256'][:16]}...`)",
        f"- **Isolation**: Strictly isolated appendix directory (`{meta['output_dir']}`); sealed main run (`{meta['primary_run_dir']}`) untouched (read-only).",
        f"- **Uniform Budget**: `epochs={meta['epochs']}`, `BS={meta['batch_size']}`, `GA={meta['grad_accum']}`, `cot_style={meta['cot_style']}`, `numbered_actions={meta['numbered_actions']}`, `device_bucket={meta['device_bucket']}`",
        f"- **Hardware & Device Disclosure**: GPU=`{hw.get('gpu_name')}` ({hw.get('gpu_total_vram_mb')} MB VRAM, CC `{hw.get('gpu_compute_capability')}`, `bf16={hw.get('bf16_supported')}`) | CPU=`{hw.get('cpu_model')}` | PyTorch `{hw.get('torch_version')}` (CUDA `{hw.get('cuda_version')}`), Transformers `{hw.get('transformers_version')}`",
        "",
    ]

    # ---- Table 6A: Cross-Scale & Cross-Architecture M0 -> M3 Efficiency Frontier ----
    t6a = summary.get("task_6a_cross_scale_m3")
    if t6a:
        lines.extend([
            "## Table 6A. Cross-Scale & Cross-Architecture `M0 → M3` Efficiency Frontier (`seed=405106`)",
            "",
            "> `Flan-T5-small` (77M) `M0`/`M3` and `BART-base`/`Flan-T5-base` `M0` (`dev`/`test_id`) are referenced read-only from the sealed Stage 5 run; `BART-base M3`, `Flan-T5-base M3`, and `M0 test_ood` rows are evaluated here under identical v2.2 contracts.",
            "",
            "| Model (Params / LR) | Sys | Train (s) | VRAM Alloc/Res (MB) | `dev` Comp (`G` / `VerF1` / `Ctrl E`) | `test_id` (`G` / `VerF1` / `Ctrl E` / `Ctrl S`) | `test_ood` (`G`* / `VerF1` / `Loc` / `Ctrl E K1→K2` / `Ctrl S K1→K2`) |",
            "| :--- | :--- | ---: | :---: | :---: | :---: | :---: |",
        ])
        for row in t6a.get("rows", []):
            d = row["splits"].get("dev") or {}
            tid = row["splits"].get("test_id") or {}
            tood = row["splits"].get("test_ood") or {}
            vram_s = (
                f"{row['peak_vram_allocated_mb']:.0f} / {row['peak_vram_reserved_mb']:.0f}"
                if row.get("peak_vram_allocated_mb") is not None
                else "—"
            )
            train_s = f"{row['train_wall_seconds']:.1f}" if row.get("train_wall_seconds") is not None else "—"
            dev_cell = (
                f"**{d['composite_score']:.4f}** ({_fmt_pct(d.get('gen_sr'))} / {_fmt_f1(d.get('verify_macro_f1'))} / {_fmt_pct(d.get('ctrl_e_k1'))})"
                if d.get("composite_score") is not None
                else "—"
            )
            tid_cell = (
                f"{_fmt_pct(tid.get('gen_sr'))} / {_fmt_f1(tid.get('verify_macro_f1'))} / {_fmt_pct(tid.get('ctrl_e_k1'))} / {_fmt_pct(tid.get('ctrl_s_k1'))}"
                if tid
                else "—"
            )
            tood_cell = (
                f"{_fmt_pct(tood.get('gen_sr'))} / {_fmt_f1(tood.get('verify_macro_f1'))} / {_fmt_pct(tood.get('verify_loc_acc'))} / {_fmt_pct(tood.get('ctrl_e_k1'))}→{_fmt_pct(tood.get('ctrl_e_k2'))} / {_fmt_pct(tood.get('ctrl_s_k1'))}→{_fmt_pct(tood.get('ctrl_s_k2'))}"
                if tood
                else "—"
            )
            lines.append(
                f"| `{row['model_id']}` ({row['n_params']/1e6:.1f}M / `{row['learning_rate']:.0e}`) | `{row['system']}` | {train_s} | {vram_s} | {dev_cell} | {tid_cell} | {tood_cell} |"
            )
        lines.append("")
        lines.append("*`test_ood` `G` (N=60) is the held-out environment E2E control; `Verify` (35 invalid) and `Ctrl Repair` (70) are controlled double-error OOD.*")
        lines.append("")

    # ---- Table 6B: 3-Seed Robustness ----
    t6b = summary.get("task_6b_multiseed_robustness")
    if t6b:
        lines.extend([
            f"## Table 6B. Primary Model Multi-Seed Robustness (`{t6b['model_id']}` `M3`, seeds={t6b['seeds']})",
            "",
            "| Split | Metric | Per-Seed Values | **Mean ± SD** | Min / Max |",
            "| :--- | :--- | :--- | ---: | :---: |",
        ])
        metric_labels = [
            ("gen_sr", "Gen SR (`G`)", True),
            ("verify_macro_f1", "Verify Macro-F1", False),
            ("verify_loc_acc", "Verify Loc Acc", True),
            ("ctrl_s_k1", "Ctrl Repair `S+` (K=1)", True),
            ("ctrl_e_k1", "Ctrl Repair `E+` (K=1)", True),
            ("ctrl_e_k2", "Ctrl Repair `E+` (K=2)", True),
            ("e2e_e_k1", "E2E `E+` (K=1)", True),
        ]
        for sp in ("dev", "test_id", "test_ood"):
            agg_sp = t6b.get("aggregate_by_split", {}).get(sp, {})
            for mkey, mlabel, is_pct in metric_labels:
                st = agg_sp.get(mkey)
                if not st or st["mean"] is None:
                    continue
                if is_pct:
                    vals_s = ", ".join(f"{v*100:.1f}%" for v in st["values"])
                    msd = f"**{st['mean']*100:.2f}% ± {st['sd']*100:.2f}pp**"
                    mm = f"{st['min']*100:.1f}% / {st['max']*100:.1f}%"
                else:
                    vals_s = ", ".join(f"{v:.4f}" for v in st["values"])
                    msd = f"**{st['mean']:.4f} ± {st['sd']:.4f}**"
                    mm = f"{st['min']:.4f} / {st['max']:.4f}"
                lines.append(f"| `{sp}` | {mlabel} | {vals_s} | {msd} | {mm} |")
        lines.append("")

    # ---- Table 6C: Formal 2x2 Factor Decomposition ----
    t6c = summary.get("task_6c_formal_2x2_synergy")
    if t6c:
        lines.extend([
            f"## Table 6C. Formal 2×2 Factor Decomposition (`{t6c['model_id']}`, `seed=405106`)",
            "",
            "| System | Components (ST-CoT+State / Multitask) | Weights | Train (s) | `dev` Comp (`G` / `VerF1` / `Ctrl E` / `Ctrl S`) | `test_id` Comp (`G` / `VerF1` / `Ctrl E` / `Ctrl S`) | `test_ood` Comp (`G`* / `VerF1` / `Loc` / `Ctrl E K1→K2`) |",
            "| :--- | :---: | :---: | ---: | :---: | :---: | :---: |",
        ])
        for row in t6c.get("rows", []):
            d = row["splits"].get("dev") or {}
            tid = row["splits"].get("test_id") or {}
            tood = row["splits"].get("test_ood") or {}
            dev_s = f"**{d['composite_score']:.4f}** ({_fmt_pct(d.get('gen_sr'))} / {_fmt_f1(d.get('verify_macro_f1'))} / {_fmt_pct(d.get('ctrl_e_k1'))} / {_fmt_pct(d.get('ctrl_s_k1'))})"
            tid_s = f"**{tid['composite_score']:.4f}** ({_fmt_pct(tid.get('gen_sr'))} / {_fmt_f1(tid.get('verify_macro_f1'))} / {_fmt_pct(tid.get('ctrl_e_k1'))} / {_fmt_pct(tid.get('ctrl_s_k1'))})"
            tood_s = f"**{tood['composite_score']:.4f}** ({_fmt_pct(tood.get('gen_sr'))} / {_fmt_f1(tood.get('verify_macro_f1'))} / {_fmt_pct(tood.get('verify_loc_acc'))} / {_fmt_pct(tood.get('ctrl_e_k1'))}→{_fmt_pct(tood.get('ctrl_e_k2'))})"
            lines.append(
                f"| `{row['system']}` | {row['components']} | {row['n_weights']} | {row['train_wall_seconds']:.1f} | {dev_s} | {tid_s} | {tood_s} |"
            )
        syn = t6c.get("super_additivity_check") or {}
        if syn:
            lines.append("")
            lines.append("**Super-Additivity Check (`Δ(M3-M0) - [Δ(M1-M0) + Δ(M2-M0)]` on Composite Score)**: " + "; ".join(
                f"`{sp}`: `{v['interaction']:+.4f}` (`M0={v['M0']:.4f}, M1={v['M1']:.4f}, M2={v['M2']:.4f}, M3={v['M3']:.4f}`, super_additive=`{v['is_super_additive']}`)"
                for sp, v in syn.items()
            ))
        lines.append("")

    # ---- Table 6D: Tier-2 CostLedger Summary ----
    csum = summary.get("cost_ledger_summary", {})
    by_b = csum.get("by_device_bucket", {})
    lines.extend([
        "## Table 6D. Tier-2 Appendix `CostLedger` Accounting (Separate from Sealed Main Run)",
        "",
        "| Device Bucket | Actual Calls | Standalone Calls | Actual In/Out Toks | Exec Online / Offline | Actual Wall (s) | GPU-Hours | Peak VRAM Alloc/Res (MB) |",
        "| :--- | ---: | ---: | :---: | :---: | ---: | ---: | :---: |",
    ])
    for bname, binfo in sorted(by_b.items()):
        act = binfo["actual_spend"]
        std = binfo["standalone_equivalent_spend"]
        if act["n_records"] == 0 and std["n_records"] == 0:
            continue
        vram_s = (
            f"{act['peak_vram_allocated_mb']:.0f} / {act['peak_vram_reserved_mb']:.0f}"
            if act.get("peak_vram_allocated_mb") is not None
            else "—"
        )
        lines.append(
            f"| `{bname}` | {act['model_calls']} | {std['model_calls']} | {act['input_tokens']:,} / {act['output_tokens']:,} | {act['executor_calls_online']} / {act['executor_calls_offline']} | {act['wall_seconds']:.2f} | {act['gpu_hours_if_gpu']:.4f} | {vram_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_tier2_extensions(
    *,
    track: str,
    dataset_dir: Path | str,
    primary_run_dir: Path | str,
    output_dir: Path | str,
    tasks: Sequence[str] = ("6a", "6b", "6c"),
    baseline_specs: Optional[Sequence[BaselineModelSpec]] = None,
    extra_seeds: Sequence[int] = (405107, 405108),
    epochs: float = 3.0,
    batch_size: int = 4,
    grad_accum: int = 1,
    grad_checkpointing: bool = False,
    cot_style: str = "indexed",
    numbered_actions: bool = True,
    seed: int = 405106,
    bootstrap_resamples: int = 2000,
    max_input_tokens: int = 384,
    device_bucket: Optional[str] = None,
    trainer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    runner_factory: Optional[Callable[[str | Mapping[str, str], str, int], ModelRunner]] = None,
) -> Dict[str, Any]:
    """Execute Stage 6 Tier-2 isolated appendix studies (6A, 6B, 6C)."""
    if track not in ("practice", "formal"):
        raise ContractError(f"Invalid --track {track!r}; expected 'practice' or 'formal'.")
    if epochs <= 0 or epochs > 3.0:
        raise ContractError(f"v2.2 hard epoch cap violated: epochs={epochs} > 3.0")
    tasks_norm = tuple(dict.fromkeys(t.lower() for t in tasks))
    for t in tasks_norm:
        if t not in ("6a", "6b", "6c"):
            raise ContractError(f"Unsupported Tier-2 task {t!r}; expected '6a', '6b', or '6c'.")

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
        raise ContractError(
            f"Missing sealed Stage 5 artifacts in {prim_root} (expected summary_bundle.json & run_manifest.json)."
        )
    prim_bundle = json.loads(prim_bundle_path.read_text(encoding="utf-8"))
    prim_manifest = json.loads(prim_manifest_path.read_text(encoding="utf-8"))
    if prim_bundle.get("metadata", {}).get("track") != track:
        raise ContractError(
            f"Track isolation violation: primary_run_dir track={prim_bundle.get('metadata', {}).get('track')!r} != {track!r}"
        )
    if prim_bundle.get("metadata", {}).get("data_manifest_sha256") != data_manifest_sha:
        raise ContractError("Dataset SHA-256 mismatch between --dataset-dir and --primary-run-dir.")

    out_root = Path(output_dir)
    if out_root.resolve() == prim_root.resolve():
        raise ContractError(
            f"--output-dir ({out_root}) must be isolated from sealed --primary-run-dir ({prim_root})."
        )
    out_root.mkdir(parents=True, exist_ok=True)

    specs = list(
        baseline_specs
        if baseline_specs is not None
        else [
            BaselineModelSpec("flan_t5_small", "google/flan-t5-small", 1e-3),
            BaselineModelSpec("bart_base", "facebook/bart-base", 8e-5),
            BaselineModelSpec("flan_t5_base", "google/flan-t5-base", 5e-4),
        ]
    )
    spec_by_key = {s.model_key: s for s in specs}

    primary_key = str(prim_bundle["primary_selection"]["selected_model_key"])
    primary_spec = spec_by_key[primary_key]

    pb = PromptBuilder()
    tier2_ledger = CostLedger()
    hardware_profile = _collect_hardware_profile_safe()
    if device_bucket is None:
        use_cuda = bool(hardware_profile.get("cuda_available"))
        if not use_cuda:
            device_bucket = "cpu"
        elif track == "formal":
            device_bucket = "gpu_4060ti_formal"
        else:
            device_bucket = "gpu_4060ti_practice"

    do_train = trainer_fn or _default_hf_trainer
    make_runner = runner_factory or _default_hf_runner_factory

    bundles: Dict[str, SplitBundle] = {
        sp: load_split_bundle(ds_root, sp, include_private_targets=True)
        for sp in ("dev", "test_id", "test_ood")
    }

    ckpt_records: Dict[str, Any] = {}
    summary: Dict[str, Any] = {
        "schema_version": "2.0",
        "contract_version": "2.2",
        "stage": "stage6_tier2_appendix",
        "metadata": {
            "track": track,
            "dataset_version": bundles["dev"].dataset_version,
            "data_manifest_sha256": data_manifest_sha,
            "prompt_template_bundle_hash": pb.template_bundle_hash,
            "git_commit": _git_commit_or_none(),
            "primary_run_dir": str(prim_root),
            "output_dir": str(out_root),
            "primary_model_key": primary_key,
            "primary_model_id": primary_spec.model_id,
            "tasks_requested": list(tasks_norm),
            "seed": seed,
            "extra_seeds": list(extra_seeds),
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "cot_style": cot_style,
            "numbered_actions": numbered_actions,
            "device_bucket": device_bucket,
            "hardware_profile": hardware_profile,
        },
        "checkpoints": ckpt_records,
    }

    def _record_ckpt(key: str, manifest: Mapping[str, Any], reused: bool) -> None:
        ckpt_records[key] = {
            "reused": reused,
            "checkpoint_dir": str(manifest.get("checkpoint_dir")),
            "checkpoint_hash": manifest.get("checkpoint_hash"),
            "model_info": manifest.get("model_info", {}),
            "training_metrics": manifest.get("training_metrics", {}),
        }

    # Helper: read sealed primary M0 & M3 metrics from primary_run_dir/summary_bundle.json
    sealed_pm = prim_bundle["primary_main_results"]
    sealed_pareto_by_key = {r["model_key"]: r for r in prim_bundle.get("pareto_baselines", [])}

    # =========================================================================
    # TASK 6A: Cross-Scale & Cross-Architecture M3 Efficiency Frontier
    # =========================================================================
    if "6a" in tasks_norm:
        print("=== [Stage 6A] Cross-Scale & Cross-Architecture M3 Efficiency Frontier ===", flush=True)
        rows_6a: List[Dict[str, Any]] = []
        raw_6a_eval: Dict[str, Any] = {}

        # 1. Include sealed primary model (M0 & M3) read-only from Stage 5
        prim_m0_ckpts = [
            prim_manifest["checkpoints"][f"{primary_key}/{sub}"]
            for sub in ("pt_generate", "pt_verify_direct", "pt_repair_basic")
        ]
        prim_m0_wall = sum(float(c["training_metrics"]["wall_seconds"]) for c in prim_m0_ckpts)
        prim_m0_alloc = max(float(c["training_metrics"].get("peak_vram_allocated_mb") or 0.0) for c in prim_m0_ckpts)
        prim_m0_res = max(float(c["training_metrics"].get("peak_vram_reserved_mb") or 0.0) for c in prim_m0_ckpts)
        prim_m0_params = int(prim_m0_ckpts[0]["model_info"]["n_params"])

        rows_6a.append({
            "model_key": primary_key,
            "model_id": primary_spec.model_id,
            "learning_rate": primary_spec.learning_rate,
            "n_params": prim_m0_params,
            "system": "M0",
            "source": "sealed_stage5_readonly",
            "train_wall_seconds": round(prim_m0_wall, 3),
            "peak_vram_allocated_mb": round(prim_m0_alloc, 2),
            "peak_vram_reserved_mb": round(prim_m0_res, 2),
            "splits": {
                sp: _extract_compact_split_metrics(sealed_pm[sp]["M0"])
                for sp in ("dev", "test_id", "test_ood")
            },
        })

        prim_m3_ckpt = prim_manifest["checkpoints"][f"{primary_key}/M3_multitask_stcot_{cot_style}"]
        rows_6a.append({
            "model_key": primary_key,
            "model_id": primary_spec.model_id,
            "learning_rate": primary_spec.learning_rate,
            "n_params": int(prim_m3_ckpt["model_info"]["n_params"]),
            "system": "M3",
            "source": "sealed_stage5_readonly",
            "train_wall_seconds": round(float(prim_m3_ckpt["training_metrics"]["wall_seconds"]), 3),
            "peak_vram_allocated_mb": prim_m3_ckpt["training_metrics"].get("peak_vram_allocated_mb"),
            "peak_vram_reserved_mb": prim_m3_ckpt["training_metrics"].get("peak_vram_reserved_mb"),
            "splits": {
                sp: _extract_compact_split_metrics(sealed_pm[sp]["M3"])
                for sp in ("dev", "test_id", "test_ood")
            },
        })

        # 2. For each non-primary baseline (bart_base, flan_t5_base):
        #    (a) Evaluate sealed M0 on test_ood (plus reuse dev/test_id from Stage 5 eval json!)
        #    (b) Train M3 in tier2_stage6/checkpoints/<model_key>/M3_... and eval dev/test_id/test_ood
        for spec in specs:
            if spec.model_key == primary_key:
                continue
            mk = spec.model_key
            # (a) Reuse M0 checkpoints strictly read-only
            m0_ckpt_map: Dict[str, str] = {}
            m0_manifests: List[Dict[str, Any]] = []
            for task_k, sub_name in (
                ("generate", "pt_generate"),
                ("verify", "pt_verify_direct"),
                ("repair", "pt_repair_basic"),
            ):
                found = validate_reused_checkpoint(
                    ckpt_root=prim_root / "checkpoints" / mk / sub_name,
                    expected_track=track,
                    expected_data_manifest_sha256=data_manifest_sha,
                    expected_model_id=spec.model_id,
                    expected_training_regime="per_task",
                    expected_task_subset=task_k,
                    expected_verify_cot_style=None,
                    expected_repair_use_state=False,
                    expected_numbered_actions=numbered_actions,
                    expected_seed=seed,
                )
                if found is None:
                    raise ContractError(f"Expected sealed M0 checkpoint {prim_root}/checkpoints/{mk}/{sub_name} not found.")
                m0_ckpt_map[task_k] = str(found[0])
                m0_manifests.append(found[1])

            m0_splits_compact: Dict[str, Any] = {}
            for sp in ("dev", "test_id"):
                sealed_m_path = prim_root / "eval" / mk / "M0" / sp / "metrics.json"
                if sealed_m_path.is_file():
                    m0_splits_compact[sp] = _extract_compact_split_metrics(
                        json.loads(sealed_m_path.read_text(encoding="utf-8"))
                    )
            # Evaluate M0 on test_ood (and any missing split) into out_root/eval/6a/<mk>/M0/
            missing_m0_splits = [sp for sp in ("dev", "test_id", "test_ood") if sp not in m0_splits_compact]
            if missing_m0_splits:
                r_m0 = make_runner(m0_ckpt_map, spec.model_id, max_input_tokens)
                try:
                    for sp in missing_m0_splits:
                        res = evaluate_system_on_split(
                            track=track,
                            model_key=mk,
                            system_tag="M0",
                            runner=r_m0,
                            bundle=bundles[sp],
                            pb=pb,
                            out_dir=out_root / "eval" / "6a" / mk / "M0" / sp,
                            master_ledger=tier2_ledger,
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
                        m0_splits_compact[sp] = _extract_compact_split_metrics(res["metrics"])
                        raw_6a_eval.setdefault(mk, {}).setdefault("M0", {})[sp] = res["metrics"]
                finally:
                    _release_runner(r_m0)

            m0_wall = sum(float(m["training_metrics"]["wall_seconds"]) for m in m0_manifests)
            m0_alloc = max(float(m["training_metrics"].get("peak_vram_allocated_mb") or 0.0) for m in m0_manifests)
            m0_res = max(float(m["training_metrics"].get("peak_vram_reserved_mb") or 0.0) for m in m0_manifests)
            rows_6a.append({
                "model_key": mk,
                "model_id": spec.model_id,
                "learning_rate": spec.learning_rate,
                "n_params": int(m0_manifests[0]["model_info"]["n_params"]),
                "system": "M0",
                "source": "sealed_stage5_m0_plus_tier2_ood",
                "train_wall_seconds": round(m0_wall, 3),
                "peak_vram_allocated_mb": round(m0_alloc, 2),
                "peak_vram_reserved_mb": round(m0_res, 2),
                "splits": m0_splits_compact,
            })

            # (b) Train & evaluate M3 for this secondary architecture
            ckpt_name = f"6a/{mk}/M3_multitask_stcot_{cot_style}"
            ckpt_m3_dir, m3_manifest, m3_reused = _train_or_reuse_tier2(
                spec=spec,
                ckpt_subdir=ckpt_name,
                training_regime="multitask",
                task_subset="all",
                verify_cot_style=cot_style,
                repair_use_state=True,
                numbered_actions=numbered_actions,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                grad_checkpointing=grad_checkpointing,
                max_input_tokens=max_input_tokens,
                track=track,
                condition_label=f"tier2_6a:{mk}:M3",
                ds_root=ds_root,
                out_root=out_root,
                primary_run_dir=None,
                primary_ckpt_rel=None,
                data_manifest_sha=data_manifest_sha,
                pb=pb,
                ledger=tier2_ledger,
                device_bucket=device_bucket,
                do_train=do_train,
            )
            _record_ckpt(ckpt_name, m3_manifest, m3_reused)

            r_m3 = make_runner(ckpt_m3_dir, spec.model_id, max_input_tokens)
            m3_splits_compact: Dict[str, Any] = {}
            try:
                for sp in ("dev", "test_id", "test_ood"):
                    res = evaluate_system_on_split(
                        track=track,
                        model_key=mk,
                        system_tag="M3",
                        runner=r_m3,
                        bundle=bundles[sp],
                        pb=pb,
                        out_dir=out_root / "eval" / "6a" / mk / "M3" / sp,
                        master_ledger=tier2_ledger,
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
                    m3_splits_compact[sp] = _extract_compact_split_metrics(res["metrics"])
                    raw_6a_eval.setdefault(mk, {}).setdefault("M3", {})[sp] = res["metrics"]
            finally:
                _release_runner(r_m3)

            m3_tm = m3_manifest["training_metrics"]
            rows_6a.append({
                "model_key": mk,
                "model_id": spec.model_id,
                "learning_rate": spec.learning_rate,
                "n_params": int(m3_manifest["model_info"]["n_params"]),
                "system": "M3",
                "source": "tier2_6a_trained",
                "train_wall_seconds": round(float(m3_tm["wall_seconds"]), 3),
                "peak_vram_allocated_mb": m3_tm.get("peak_vram_allocated_mb"),
                "peak_vram_reserved_mb": m3_tm.get("peak_vram_reserved_mb"),
                "splits": m3_splits_compact,
            })

        summary["task_6a_cross_scale_m3"] = {
            "rows": rows_6a,
            "detailed_evals": raw_6a_eval,
        }

    # =========================================================================
    # TASK 6B: Primary Model Multi-Seed Robustness (seed 405106 + extra seeds)
    # =========================================================================
    if "6b" in tasks_norm:
        print(f"=== [Stage 6B] Primary Model Multi-Seed Robustness ({primary_key}: seeds {[seed] + list(extra_seeds)}) ===", flush=True)
        per_seed: Dict[str, Any] = {
            str(seed): {
                "source": "sealed_stage5_readonly",
                "splits": {
                    sp: _extract_compact_split_metrics(sealed_pm[sp]["M3"])
                    for sp in ("dev", "test_id", "test_ood")
                },
            }
        }
        detailed_6b: Dict[str, Any] = {}

        for s_extra in extra_seeds:
            if int(s_extra) == int(seed):
                continue
            ckpt_name = f"6b/{primary_key}/M3_seed{s_extra}"
            ckpt_dir, s_manifest, s_reused = _train_or_reuse_tier2(
                spec=primary_spec,
                ckpt_subdir=ckpt_name,
                training_regime="multitask",
                task_subset="all",
                verify_cot_style=cot_style,
                repair_use_state=True,
                numbered_actions=numbered_actions,
                seed=int(s_extra),
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                grad_checkpointing=grad_checkpointing,
                max_input_tokens=max_input_tokens,
                track=track,
                condition_label=f"tier2_6b:{primary_key}:M3_seed{s_extra}",
                ds_root=ds_root,
                out_root=out_root,
                primary_run_dir=None,
                primary_ckpt_rel=None,
                data_manifest_sha=data_manifest_sha,
                pb=pb,
                ledger=tier2_ledger,
                device_bucket=device_bucket,
                do_train=do_train,
            )
            _record_ckpt(ckpt_name, s_manifest, s_reused)

            r_seed = make_runner(ckpt_dir, primary_spec.model_id, max_input_tokens)
            sp_compact: Dict[str, Any] = {}
            try:
                for sp in ("dev", "test_id", "test_ood"):
                    res = evaluate_system_on_split(
                        track=track,
                        model_key=primary_key,
                        system_tag=f"M3_seed{s_extra}",
                        runner=r_seed,
                        bundle=bundles[sp],
                        pb=pb,
                        out_dir=out_root / "eval" / "6b" / f"seed{s_extra}" / sp,
                        master_ledger=tier2_ledger,
                        cot_style=cot_style,
                        repair_use_state=True,
                        numbered_actions=numbered_actions,
                        run_k2=True,
                        run_null_ablation=True,
                        run_shuffled_fb=False,
                        run_regen=True,
                        device_bucket=device_bucket,
                        seed=int(s_extra),
                        bootstrap_resamples=bootstrap_resamples,
                    )
                    sp_compact[sp] = _extract_compact_split_metrics(res["metrics"])
                    detailed_6b.setdefault(str(s_extra), {})[sp] = res["metrics"]
            finally:
                _release_runner(r_seed)

            per_seed[str(s_extra)] = {
                "source": "tier2_6b_trained",
                "train_wall_seconds": round(float(s_manifest["training_metrics"]["wall_seconds"]), 3),
                "peak_vram_allocated_mb": s_manifest["training_metrics"].get("peak_vram_allocated_mb"),
                "peak_vram_reserved_mb": s_manifest["training_metrics"].get("peak_vram_reserved_mb"),
                "splits": sp_compact,
            }

        all_seeds_sorted = sorted(int(k) for k in per_seed.keys())
        agg_by_split: Dict[str, Dict[str, Any]] = {}
        tracked_metrics = (
            "composite_score",
            "gen_sr",
            "verify_macro_f1",
            "verify_strict_f1",
            "verify_loc_acc",
            "verify_collision_loc",
            "ctrl_s_k1",
            "ctrl_s_k2",
            "ctrl_e_k1",
            "ctrl_e_k2",
            "e2e_s_k1",
            "e2e_e_k1",
            "e2e_e_k2",
        )
        for sp in ("dev", "test_id", "test_ood"):
            agg_by_split[sp] = {}
            for mkey in tracked_metrics:
                vals = [
                    per_seed[str(s)]["splits"][sp][mkey]
                    for s in all_seeds_sorted
                    if per_seed[str(s)]["splits"][sp].get(mkey) is not None
                ]
                if vals:
                    agg_by_split[sp][mkey] = _mean_sd(vals)

        summary["task_6b_multiseed_robustness"] = {
            "model_key": primary_key,
            "model_id": primary_spec.model_id,
            "seeds": all_seeds_sorted,
            "per_seed": per_seed,
            "aggregate_by_split": agg_by_split,
            "detailed_evals": detailed_6b,
        }

    # =========================================================================
    # TASK 6C: Formal 2x2 Factor Decomposition (M0 / M1 / M2 / M3) on Primary
    # =========================================================================
    if "6c" in tasks_norm:
        print(f"=== [Stage 6C] Formal 2x2 Factor Decomposition ({primary_key}: M0 / M1 / M2 / M3) ===", flush=True)
        # M1 reuses sealed `pt_generate` + `pt_verify_stcot_<cot_style>` read-only, trains ONLY `pt_repair_state`
        f_gen = validate_reused_checkpoint(
            ckpt_root=prim_root / "checkpoints" / primary_key / "pt_generate",
            expected_track=track,
            expected_data_manifest_sha256=data_manifest_sha,
            expected_model_id=primary_spec.model_id,
            expected_training_regime="per_task",
            expected_task_subset="generate",
            expected_verify_cot_style=None,
            expected_repair_use_state=False,
            expected_numbered_actions=numbered_actions,
            expected_seed=seed,
        )
        f_ver_cot = validate_reused_checkpoint(
            ckpt_root=prim_root / "checkpoints" / primary_key / f"pt_verify_stcot_{cot_style}",
            expected_track=track,
            expected_data_manifest_sha256=data_manifest_sha,
            expected_model_id=primary_spec.model_id,
            expected_training_regime="per_task",
            expected_task_subset="verify",
            expected_verify_cot_style=cot_style,
            expected_repair_use_state=False,
            expected_numbered_actions=True,
            expected_seed=seed,
        )
        if f_gen is None or f_ver_cot is None:
            raise ContractError(
                f"Expected sealed checkpoints pt_generate and pt_verify_stcot_{cot_style} under {prim_root}/checkpoints/{primary_key}/"
            )

        ckpt_rep_state_dir, rep_state_manifest, rep_state_reused = _train_or_reuse_tier2(
            spec=primary_spec,
            ckpt_subdir=f"6c/{primary_key}/pt_repair_state",
            training_regime="per_task",
            task_subset="repair",
            verify_cot_style=None,
            repair_use_state=True,
            numbered_actions=numbered_actions,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            grad_checkpointing=grad_checkpointing,
            max_input_tokens=max_input_tokens,
            track=track,
            condition_label=f"tier2_6c:{primary_key}:pt_repair_state",
            ds_root=ds_root,
            out_root=out_root,
            primary_run_dir=None,
            primary_ckpt_rel=None,
            data_manifest_sha=data_manifest_sha,
            pb=pb,
            ledger=tier2_ledger,
            device_bucket=device_bucket,
            do_train=do_train,
        )
        _record_ckpt(f"6c/{primary_key}/pt_repair_state", rep_state_manifest, rep_state_reused)

        m1_ckpt_map = {
            "generate": str(f_gen[0]),
            "verify": str(f_ver_cot[0]),
            "repair": ckpt_rep_state_dir,
        }
        r_m1 = make_runner(m1_ckpt_map, primary_spec.model_id, max_input_tokens)
        m1_splits: Dict[str, Any] = {}
        m1_detailed: Dict[str, Any] = {}
        try:
            for sp in ("dev", "test_id", "test_ood"):
                res = evaluate_system_on_split(
                    track=track,
                    model_key=primary_key,
                    system_tag="M1",
                    runner=r_m1,
                    bundle=bundles[sp],
                    pb=pb,
                    out_dir=out_root / "eval" / "6c" / primary_key / "M1" / sp,
                    master_ledger=tier2_ledger,
                    cot_style=cot_style,
                    repair_use_state=True,
                    numbered_actions=numbered_actions,
                    run_k2=True,
                    run_null_ablation=True,
                    run_shuffled_fb=(sp == "dev"),
                    run_regen=False,
                    device_bucket=device_bucket,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                )
                m1_splits[sp] = _extract_compact_split_metrics(res["metrics"])
                m1_detailed[sp] = res["metrics"]
        finally:
            _release_runner(r_m1)

        # M2: Multitask-Only (direct verify + basic repair, NO ST-CoT, NO State-Repair)
        ckpt_m2_dir, m2_manifest, m2_reused = _train_or_reuse_tier2(
            spec=primary_spec,
            ckpt_subdir=f"6c/{primary_key}/M2_multitask_basic",
            training_regime="multitask",
            task_subset="all",
            verify_cot_style=None,
            repair_use_state=False,
            numbered_actions=numbered_actions,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            grad_checkpointing=grad_checkpointing,
            max_input_tokens=max_input_tokens,
            track=track,
            condition_label=f"tier2_6c:{primary_key}:M2",
            ds_root=ds_root,
            out_root=out_root,
            primary_run_dir=None,
            primary_ckpt_rel=None,
            data_manifest_sha=data_manifest_sha,
            pb=pb,
            ledger=tier2_ledger,
            device_bucket=device_bucket,
            do_train=do_train,
        )
        _record_ckpt(f"6c/{primary_key}/M2_multitask_basic", m2_manifest, m2_reused)

        r_m2 = make_runner(ckpt_m2_dir, primary_spec.model_id, max_input_tokens)
        m2_splits: Dict[str, Any] = {}
        m2_detailed: Dict[str, Any] = {}
        try:
            for sp in ("dev", "test_id", "test_ood"):
                res = evaluate_system_on_split(
                    track=track,
                    model_key=primary_key,
                    system_tag="M2",
                    runner=r_m2,
                    bundle=bundles[sp],
                    pb=pb,
                    out_dir=out_root / "eval" / "6c" / primary_key / "M2" / sp,
                    master_ledger=tier2_ledger,
                    cot_style=None,
                    repair_use_state=False,
                    numbered_actions=numbered_actions,
                    run_k2=True,
                    run_null_ablation=False,
                    run_shuffled_fb=(sp == "dev"),
                    run_regen=True,
                    device_bucket=device_bucket,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                )
                m2_splits[sp] = _extract_compact_split_metrics(res["metrics"])
                m2_detailed[sp] = res["metrics"]
        finally:
            _release_runner(r_m2)

        # Assemble complete 2x2 table (M0 & M3 read-only from Stage 5 + M1 & M2 from 6C)
        m0_splits = {sp: _extract_compact_split_metrics(sealed_pm[sp]["M0"]) for sp in ("dev", "test_id", "test_ood")}
        m3_splits = {sp: _extract_compact_split_metrics(sealed_pm[sp]["M3"]) for sp in ("dev", "test_id", "test_ood")}

        m0_wall = sum(
            float(prim_manifest["checkpoints"][f"{primary_key}/{sub}"]["training_metrics"]["wall_seconds"])
            for sub in ("pt_generate", "pt_verify_direct", "pt_repair_basic")
        )
        m1_wall = (
            float(f_gen[1]["training_metrics"]["wall_seconds"])
            + float(f_ver_cot[1]["training_metrics"]["wall_seconds"])
            + float(rep_state_manifest["training_metrics"]["wall_seconds"])
        )
        m2_wall = float(m2_manifest["training_metrics"]["wall_seconds"])
        m3_wall = float(
            prim_manifest["checkpoints"][f"{primary_key}/M3_multitask_stcot_{cot_style}"]["training_metrics"]["wall_seconds"]
        )

        rows_6c = [
            {"system": "M0", "components": "No / No", "n_weights": "3 (Per-Task)", "train_wall_seconds": round(m0_wall, 3), "splits": m0_splits},
            {"system": "M1", "components": "Yes / No", "n_weights": "3 (Per-Task)", "train_wall_seconds": round(m1_wall, 3), "splits": m1_splits},
            {"system": "M2", "components": "No / Yes", "n_weights": "1 (Shared)", "train_wall_seconds": round(m2_wall, 3), "splits": m2_splits},
            {"system": "M3", "components": "Yes / Yes", "n_weights": "1 (Shared)", "train_wall_seconds": round(m3_wall, 3), "splits": m3_splits},
        ]

        super_add: Dict[str, Any] = {}
        for sp in ("dev", "test_id", "test_ood"):
            c0 = float(m0_splits[sp]["composite_score"])
            c1 = float(m1_splits[sp]["composite_score"])
            c2 = float(m2_splits[sp]["composite_score"])
            c3 = float(m3_splits[sp]["composite_score"])
            interaction = (c3 - c0) - ((c1 - c0) + (c2 - c0))
            super_add[sp] = {
                "M0": round(c0, 6),
                "M1": round(c1, 6),
                "M2": round(c2, 6),
                "M3": round(c3, 6),
                "delta_M1": round(c1 - c0, 6),
                "delta_M2": round(c2 - c0, 6),
                "delta_M3": round(c3 - c0, 6),
                "interaction": round(interaction, 6),
                "is_super_additive": interaction > 0.0,
            }

        summary["task_6c_formal_2x2_synergy"] = {
            "model_key": primary_key,
            "model_id": primary_spec.model_id,
            "rows": rows_6c,
            "super_additivity_check": super_add,
            "detailed_evals": {"M1": m1_detailed, "M2": m2_detailed},
        }

    # Persist isolated CostLedger, JSON summary, and Markdown appendix tables
    tier2_ledger.write_jsonl(out_root / "cost_ledger_tier2.jsonl")
    summary["cost_ledger_summary"] = tier2_ledger.summarize()
    _write_json(out_root / "tier2_stage6_summary.json", summary)
    tables_md = render_tier2_tables_md(summary)
    (out_root / "tier2_stage6_tables.md").write_text(tables_md, encoding="utf-8")
    print(f"=== [Stage 6 Tier-2 Complete] Summary: {out_root}/tier2_stage6_tables.md ===", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 6 Tier-2 isolated appendix studies (6A cross-scale M3, 6B 3-seed, 6C formal 2x2)."
    )
    parser.add_argument("--track", required=True, choices=("practice", "formal"))
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--primary-run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["6a", "6b", "6c"],
        choices=("6a", "6b", "6c"),
        help="Subset of Tier-2 appendix studies to execute.",
    )
    parser.add_argument(
        "--extra-seeds",
        nargs="+",
        type=int,
        default=[405107, 405108],
        help="Additional seeds for 6B multi-seed robustness.",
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
    parser.add_argument("--numbered-actions", dest="numbered_actions", action="store_true", default=True)
    parser.add_argument("--no-numbered-actions", dest="numbered_actions", action="store_false")
    parser.add_argument("--seed", type=int, default=405106)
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
        Path("artifacts/formal/tier2_stage6")
        if args.track == "formal"
        else Path("artifacts/practice/tier2_stage6")
    )

    specs = [
        BaselineModelSpec("flan_t5_small", args.flan_t5_small_model, args.lr_flan_t5_small),
        BaselineModelSpec("bart_base", args.bart_base_model, args.lr_bart_base),
        BaselineModelSpec("flan_t5_base", args.flan_t5_base_model, args.lr_flan_t5_base),
    ]

    run_tier2_extensions(
        track=args.track,
        dataset_dir=dataset_dir,
        primary_run_dir=primary_run_dir,
        output_dir=output_dir,
        tasks=args.tasks,
        baseline_specs=specs,
        extra_seeds=args.extra_seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        grad_checkpointing=args.grad_checkpointing,
        cot_style=args.cot_style,
        numbered_actions=args.numbered_actions,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
        max_input_tokens=args.max_input_tokens,
        device_bucket=args.device_bucket,
    )


if __name__ == "__main__":
    main()
