#!/usr/bin/env python3
"""Practice-track 2x2 probe matrix (M0-M3) + P-B (K=1->2) + P-C (constrained) + ablations (v2.2).

Strict v2.2 compliance:
- Track isolation: reads/writes ONLY under `artifacts/practice/`.
- All `M0-M3` use <= 3.0 epochs, identical frozen dataset, identical `seed=405106`.
- `M0`/`M1` (`per_task`) share the exact same `generate` checkpoint (same task, same data,
  same seed) so `G` initial routes are bit-for-bit identical between `M0` and `M1`.
- Every E2E condition shares `InitialGenCache`; every `S`/`S+` runs inside `forbid_online_executor()`.
- Evaluates:
  * Zero-shot prompting reference on `generate` (Tier-1 #4)
  * `M0` (per_task + Direct Verify + Basic Repair)
  * `M1` (per_task + ST-CoT Verify + State Repair w/ 15% stratified coord-null mask)
  * `M2` (multitask + Direct Verify + Basic Repair)
  * `M3` (multitask + ST-CoT Verify + State Repair w/ 15% stratified coord-null mask)
  * Same-checkpoint 15% coord-null ablation (`E+` vs `E+_null`) on `M1` and `M3`
  * Shuffled-feedback causal diagnostic on `dev` (`E`/`E+` real vs shuffled feedback)
  * `regen_reference` (C2) on the 70 controlled repair tasks
  * `P-B`: `K=1` vs `K=2` transition accounting + E zero-regression invariant verification
  * `P-C`: zero-retrain unconstrained vs constrained decoding comparison on `M1` and `M3`
  * Optional `stcot-indexed` vs `stcot-compact` & `numbered_actions` verify head probes
  * Paired env_hash-clustered bootstrap 95% CIs + full `CostLedger` + `case_traces.jsonl`
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from p6_core import (
    CostLedger,
    Feedback,
    build_executor_feedback,
    compute_k1_to_k2_transitions,
    derive_seed,
    execute,
    paired_cluster_bootstrap_ci,
    score_controlled_repair,
    score_end_to_end,
    score_routes,
    score_verification,
    select_deterministic_case_examples,
)
from p6_models import (
    InitialGenCache,
    PipelineConfig,
    PromptBuilder,
    run_controlled_repair_panel,
    run_end_to_end_panel,
    run_verify_panel,
)
from p6_models.dataset_io import SplitBundle, load_split_bundle
from p6_models.hf_runner import DecodingConfig, HFModelRunner
from p6_models.trainer import TrainConfig, train_seq2seq_model


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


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
    # Guarantee no fixed point so every sample gets a mismatched diagnosis
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return {sids[i]: fbs[perm[i]] for i in range(n)}


def evaluate_model_suite(
    *,
    tag: str,
    runner: HFModelRunner,
    bundle: SplitBundle,
    pb: PromptBuilder,
    out_dir: Path,
    cot_style: Optional[str],
    repair_use_state: bool,
    numbered_actions: bool = False,
    run_k2: bool = True,
    run_null_ablation: bool = True,
    run_shuffled_fb: bool = True,
    run_regen: bool = True,
    device_bucket: str = "gpu_4060ti_practice",
) -> Dict[str, Any]:
    """Run all v2.2 evaluation panels on one model (Verify, Controlled Repair, E2E)."""
    assert bundle.targets_by_id is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = CostLedger()
    cache = InitialGenCache()

    ver_manifest = bundle.samples_by_task["verify"]
    rep_manifest = bundle.samples_by_task["repair"]
    gen_manifest = bundle.samples_by_task["generate"]
    task_lookup = bundle.tasks_by_hash
    targets_by_id = bundle.targets_by_id

    fb_fmt = "state" if repair_use_state else "basic"
    s_name = "S+" if repair_use_state else "S"
    e_name = "E+" if repair_use_state else "E"
    run_id = f"prac-{tag}-{bundle.split}"

    results: Dict[str, Any] = {
        "tag": tag,
        "split": bundle.split,
        "model_id": runner.model_id,
        "checkpoint_hash": runner.checkpoint_hash,
        "config_hash": runner.config_hash,
        "constrained_decoding": runner.decoding.constrained_decoding,
        "cot_style": cot_style,
        "repair_use_state": repair_use_state,
        "numbered_actions": numbered_actions,
    }

    # 1. Standalone Verify panel (N=70, inside forbid_online_executor)
    cfg_ver = PipelineConfig(
        condition="verify",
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
        ledger=ledger,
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

    # 2a. E / E+ (K=1, and optionally K=2 reusing Round 1!)
    k_rounds = 2 if run_k2 else 1
    cfg_ctrl_e = PipelineConfig(
        condition=f"ctrl_{e_name}_k{k_rounds}",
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
        ledger=ledger,
        targets_by_id=targets_by_id,
    )
    _write_jsonl(out_dir / f"pred_ctrl_{e_name}_k{k_rounds}.jsonl", ctrl_e_preds)
    all_case_traces.extend(ctrl_e_traces)

    # Extract exact K=1 predictions from Round 1 (reused cleanly!)
    ctrl_e_k1_preds = [
        {
            **p,
            "final_actions": p["round1_actions"],
            "final_execution": None,
        }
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

    # 2b. S / S+ (K=1, and optionally K=2)
    cfg_ctrl_s = PipelineConfig(
        condition=f"ctrl_{s_name}_k{k_rounds}",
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
        ledger=ledger,
        targets_by_id=targets_by_id,
    )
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

    # 2c. Same-checkpoint 15% coord-null main ablation (E+_null, K=1)
    if repair_use_state and run_null_ablation:
        cfg_null = PipelineConfig(
            condition="ctrl_E+_null_k1",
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
            ledger=ledger,
            targets_by_id=targets_by_id,
        )
        _write_jsonl(out_dir / "pred_ctrl_E+_null_k1.jsonl", null_preds)
        ctrl_results["E+_null_k1"] = score_controlled_repair(
            rep_manifest, null_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )
        # Paired transition & env-clustered bootstrap: state vs state_null
        e_ok = set(ctrl_results[f"{e_name}_k1"]["indices"]["success_ids"])
        n_ok = set(ctrl_results["E+_null_k1"]["indices"]["success_ids"])
        ctrl_results["E+_vs_null_paired"] = {
            "coord_rescued_count": len(e_ok - n_ok),
            "coord_regressed_count": len(n_ok - e_ok),
            "bootstrap_95ci": paired_cluster_bootstrap_ci(
                {s["sample_id"]: (1.0 if s["sample_id"] in e_ok else 0.0) for s in rep_manifest},
                {s["sample_id"]: (1.0 if s["sample_id"] in n_ok else 0.0) for s in rep_manifest},
                {s["sample_id"]: s["env_hash"] for s in rep_manifest},
                n_resamples=2000,
                base_seed=405106,
            ),
        }

    # 2d. Shuffled-feedback causal diagnostic (K=1)
    if run_shuffled_fb:
        shuf_map = _build_shuffled_feedback_map(bundle, format_name=fb_fmt, seed=405106)
        cfg_shuf = PipelineConfig(
            condition=f"ctrl_{e_name}_shuffled_k1",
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
            ledger=ledger,
            feedback_overrides_by_id=shuf_map,
        )
        ctrl_results[f"{e_name}_shuffled_k1"] = score_controlled_repair(
            rep_manifest, shuf_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )

    # 2e. regen_reference (C2)
    if run_regen:
        cfg_regen = PipelineConfig(
            condition="regen_reference",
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
            ledger=ledger,
        )
        ctrl_results["regen_reference"] = score_controlled_repair(
            rep_manifest, regen_preds, targets_by_id, task_lookup=task_lookup, expected_denominator=len(rep_manifest)
        )

    results["controlled_repair"] = ctrl_results

    # 3. End-to-End panel (N=60, shared InitialGenCache across G / S / E!)
    e2e_results: Dict[str, Any] = {}
    cfg_g = PipelineConfig(
        condition="G",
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
        ledger=ledger,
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
        cfg_br = PipelineConfig(
            condition=f"{branch_name}_k{k_rounds}",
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
            ledger=ledger,
            initial_cache=cache,
            targets_by_id=targets_by_id,
        )
        _write_jsonl(out_dir / f"pred_e2e_{branch_name}_k{k_rounds}.jsonl", br_preds)
        all_case_traces.extend(br_traces)

        br_k1_preds = [
            {
                **p,
                "final_actions": p.get("round1_actions", p.get("final_actions")),
                "final_execution": None if p["status"] == "ok" else None,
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

    results["end_to_end"] = e2e_results

    # Composite dev selection score (v2.2 §5.1): mean of (Gen SR, Verify Macro-F1, Ctrl Repair(E) K=1 SR)
    gen_sr = float(e2e_results["G"]["success_rate"] or 0.0)
    ver_f1 = float(ver_score["macro_f1"] or 0.0)
    rep_e_sr = float(ctrl_results[f"{e_name}_k1"]["success_rate"] or 0.0)
    results["composite_dev_score"] = round((gen_sr + ver_f1 + rep_e_sr) / 3.0, 4)

    _write_jsonl(out_dir / "case_traces.jsonl", all_case_traces)
    results["case_trace_examples_summary"] = select_deterministic_case_examples(
        all_case_traces, k=3
    )
    ledger.write_jsonl(out_dir / "cost_ledger.jsonl")
    results["cost_summary"] = ledger.summarize()

    (out_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run practice-track 2x2 probe matrix (M0-M3).")
    parser.add_argument("--model-id", default="google/flan-t5-small")
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/practice/data_prac_v22"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/practice/matrix_v22_flan_t5_small"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cot-style", default="indexed", choices=("indexed", "compact"))
    parser.add_argument("--numbered-actions", action="store_true")
    parser.add_argument("--eval-splits", nargs="+", default=["dev", "test_id", "test_ood"])
    parser.add_argument("--seed", type=int, default=405106)
    parser.add_argument("--skip-zero-shot", action="store_true")
    parser.add_argument("--skip-format-probes", action="store_true")
    args = parser.parse_args()

    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    pb = PromptBuilder()
    use_cuda = torch.cuda.is_available()
    dev_bucket = "gpu_4060ti_practice" if use_cuda else "cpu"
    dtype_str = "bfloat16" if (use_cuda and torch.cuda.is_bf16_supported()) else "float32"
    base_decoding = DecodingConfig(do_sample=False, num_beams=1, constrained_decoding=False, dtype=dtype_str)

    bundles = {
        sp: load_split_bundle(args.dataset_dir, sp, include_private_targets=True)
        for sp in args.eval_splits
    }
    train_ledger = CostLedger()
    summary: Dict[str, Any] = {
        "model_id": args.model_id,
        "dataset_dir": str(args.dataset_dir),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "cot_style": args.cot_style,
        "seed": args.seed,
        "training_manifests": {},
        "evaluations": {},
    }

    # 0. Zero-shot reference on dev generate (Tier-1 #4)
    if not args.skip_zero_shot and "dev" in bundles:
        print("=== [0] Zero-shot Prompting Reference (dev generate) ===", flush=True)
        zs_runner = HFModelRunner.from_pretrained(args.model_id, decoding=base_decoding)
        zs_ledger = CostLedger()
        zs_cache = InitialGenCache()
        zs_cfg = PipelineConfig(
            condition="zero_shot_G", mode="G", max_repair_rounds=0,
            device_bucket=dev_bucket, run_id="prac-zeroshot-dev", split="dev",
        )
        zs_preds, _ = run_end_to_end_panel(
            manifest_records=bundles["dev"].samples_by_task["generate"],
            task_lookup=bundles["dev"].tasks_by_hash,
            runner=zs_runner,
            prompt_builder=pb,
            cfg=zs_cfg,
            ledger=zs_ledger,
            initial_cache=zs_cache,
            targets_by_id=bundles["dev"].targets_by_id,
        )
        summary["zero_shot_dev_generate"] = score_routes(
            bundles["dev"].samples_by_task["generate"],
            zs_preds,
            bundles["dev"].targets_by_id,
            task_lookup=bundles["dev"].tasks_by_hash,
            panel_name="zero_shot_generate",
            expected_denominator=len(bundles["dev"].samples_by_task["generate"]),
        )
        zs_runner.release_cuda_memory()

    # Helper to train one checkpoint (reuses existing final_model if already trained in this dir)
    def _train_or_reuse(name: str, cfg: TrainConfig) -> str:
        cdir = out_root / "checkpoints" / name
        final_dir = cdir / "final_model"
        manifest_file = cdir / "train_manifest.json"
        if final_dir.is_dir() and manifest_file.is_file():
            print(f"Reusing existing checkpoint: {final_dir}", flush=True)
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            summary["training_manifests"][name] = m["training_metrics"]
            return str(final_dir)
        print(f"=== Training {name} ({cfg.training_regime}/{cfg.task_subset}, cot={cfg.verify_cot_style}, state={cfg.repair_use_state}) ===", flush=True)
        m = train_seq2seq_model(
            cfg,
            dataset_dir=args.dataset_dir,
            output_dir=cdir,
            prompt_builder=pb,
            ledger=train_ledger,
        )
        summary["training_manifests"][name] = m["training_metrics"]
        return str(m["checkpoint_dir"])

    common_kw = dict(
        model_id=args.model_id,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.grad_checkpointing,
        numbered_actions=args.numbered_actions,
        seed=args.seed,
        track="practice",
    )

    # 1. Train per_task heads for M0 & M1 (shared identical `generate` head!)
    ckpt_gen = _train_or_reuse(
        "pt_generate",
        TrainConfig(
            training_regime="per_task", task_subset="generate",
            verify_cot_style=None, repair_use_state=False,
            condition_label="pt_generate", **common_kw,
        ),
    )
    ckpt_ver_direct = _train_or_reuse(
        "pt_verify_direct",
        TrainConfig(
            training_regime="per_task", task_subset="verify",
            verify_cot_style=None, repair_use_state=False,
            condition_label="pt_verify_direct", **common_kw,
        ),
    )
    ckpt_rep_basic = _train_or_reuse(
        "pt_repair_basic",
        TrainConfig(
            training_regime="per_task", task_subset="repair",
            verify_cot_style=None, repair_use_state=False,
            condition_label="pt_repair_basic", **common_kw,
        ),
    )
    ckpt_ver_stcot = _train_or_reuse(
        f"pt_verify_stcot_{args.cot_style}",
        TrainConfig(
            training_regime="per_task", task_subset="verify",
            verify_cot_style=args.cot_style, repair_use_state=False,
            condition_label=f"pt_verify_stcot_{args.cot_style}", **common_kw,
        ),
    )
    ckpt_rep_state = _train_or_reuse(
        "pt_repair_state",
        TrainConfig(
            training_regime="per_task", task_subset="repair",
            verify_cot_style=None, repair_use_state=True,
            coord_null_ratio=0.15, coord_null_seed=args.seed,
            condition_label="pt_repair_state", **common_kw,
        ),
    )

    # 2. Train multitask models M2 & M3
    ckpt_m2 = _train_or_reuse(
        "M2_multitask_basic",
        TrainConfig(
            training_regime="multitask", task_subset="all",
            verify_cot_style=None, repair_use_state=False,
            condition_label="M2", **common_kw,
        ),
    )
    ckpt_m3 = _train_or_reuse(
        f"M3_multitask_stcot_{args.cot_style}",
        TrainConfig(
            training_regime="multitask", task_subset="all",
            verify_cot_style=args.cot_style, repair_use_state=True,
            coord_null_ratio=0.15, coord_null_seed=args.seed,
            condition_label="M3", **common_kw,
        ),
    )

    # 3. Evaluate M0, M1, M2, M3 across requested splits + zero-retrain P-C on dev!
    matrix_specs = [
        (
            "M0",
            {"generate": ckpt_gen, "verify": ckpt_ver_direct, "repair": ckpt_rep_basic},
            None,
            False,
        ),
        (
            "M1",
            {"generate": ckpt_gen, "verify": ckpt_ver_stcot, "repair": ckpt_rep_state},
            args.cot_style,
            True,
        ),
        ("M2", ckpt_m2, None, False),
        ("M3", ckpt_m3, args.cot_style, True),
    ]

    for mname, ckpt_spec, cot_st, use_st in matrix_specs:
        print(f"=== Evaluating {mname} ===", flush=True)
        if isinstance(ckpt_spec, dict):
            runner = HFModelRunner.from_task_checkpoints(
                ckpt_spec, base_model_id=args.model_id, decoding=base_decoding
            )
        else:
            runner = HFModelRunner.from_pretrained(
                ckpt_spec, base_model_id=args.model_id, decoding=base_decoding
            )
        summary["evaluations"][mname] = {}
        try:
            for sp in args.eval_splits:
                summary["evaluations"][mname][sp] = evaluate_model_suite(
                    tag=mname,
                    runner=runner,
                    bundle=bundles[sp],
                    pb=pb,
                    out_dir=out_root / "eval" / mname / sp,
                    cot_style=cot_st,
                    repair_use_state=use_st,
                    numbered_actions=args.numbered_actions,
                    run_k2=True,
                    run_null_ablation=use_st,
                    run_shuffled_fb=(sp == "dev"),
                    run_regen=True,
                    device_bucket=dev_bucket,
                )
            # Zero-retrain P-C (constrained decoding) on dev for every cell
            if "dev" in bundles:
                runner_c = runner.with_constrained_decoding(True)
                summary["evaluations"][mname]["dev_constrained_PC"] = evaluate_model_suite(
                    tag=f"{mname}_PC",
                    runner=runner_c,
                    bundle=bundles["dev"],
                    pb=pb,
                    out_dir=out_root / "eval" / f"{mname}_PC" / "dev",
                    cot_style=cot_st,
                    repair_use_state=use_st,
                    numbered_actions=args.numbered_actions,
                    run_k2=False,
                    run_null_ablation=False,
                    run_shuffled_fb=False,
                    run_regen=False,
                    device_bucket=dev_bucket,
                )
        finally:
            runner.release_cuda_memory()

    # 4. Controlled Verify Sub-Probes on dev:
    #    (a) stcot-indexed vs stcot-compact (v2.2 §3.3(1))
    #    (b) plain vs numbered candidate actions (Tier-1 #3)
    if not args.skip_format_probes and "dev" in bundles:
        print("=== Running Verify Format Probes (stcot style & numbered_actions) ===", flush=True)
        alt_style = "compact" if args.cot_style == "indexed" else "indexed"
        alt_num = not args.numbered_actions
        cur_ntag = "numbered" if args.numbered_actions else "plain"
        alt_ntag = "numbered" if alt_num else "plain"
        ckpt_ver_alt = _train_or_reuse(
            f"pt_verify_stcot_{alt_style}_{cur_ntag}",
            TrainConfig(
                training_regime="per_task", task_subset="verify",
                verify_cot_style=alt_style, repair_use_state=False,
                condition_label=f"pt_verify_stcot_{alt_style}_{cur_ntag}", **common_kw,
            ),
        )
        alt_num_kw = dict(common_kw)
        alt_num_kw["numbered_actions"] = alt_num
        ckpt_ver_num = _train_or_reuse(
            f"pt_verify_stcot_{args.cot_style}_{alt_ntag}",
            TrainConfig(
                training_regime="per_task", task_subset="verify",
                verify_cot_style=args.cot_style, repair_use_state=False,
                condition_label=f"pt_verify_stcot_{args.cot_style}_{alt_ntag}", **alt_num_kw,
            ),
        )
        probes: Dict[str, Any] = {}
        for pname, pckpt, pstyle, pnum in (
            (f"stcot_{alt_style}_{cur_ntag}", ckpt_ver_alt, alt_style, args.numbered_actions),
            (f"stcot_{args.cot_style}_{alt_ntag}", ckpt_ver_num, args.cot_style, alt_num),
        ):
            r_p = HFModelRunner.from_pretrained(pckpt, base_model_id=args.model_id, decoding=base_decoding)
            try:
                p_ledger = CostLedger()
                p_cfg = PipelineConfig(
                    condition=pname, mode="S", max_repair_rounds=1,
                    cot_style=pstyle, feedback_format="state",
                    use_state_repair_template=True, numbered_actions=pnum,
                    device_bucket=dev_bucket, run_id=f"prac-probe-{pname}", split="dev",
                )
                preds = run_verify_panel(
                    manifest_records=bundles["dev"].samples_by_task["verify"],
                    task_lookup=bundles["dev"].tasks_by_hash,
                    runner=r_p, prompt_builder=pb, cfg=p_cfg, ledger=p_ledger,
                )
                sc = score_verification(
                    bundles["dev"].samples_by_task["verify"],
                    preds,
                    bundles["dev"].targets_by_id,
                    cot_style=pstyle,
                    task_lookup=bundles["dev"].tasks_by_hash,
                    expected_denominator=len(bundles["dev"].samples_by_task["verify"]),
                )
                probes[pname] = {
                    "score": sc,
                    "cost": p_ledger.summarize()["by_condition"][pname]["actual_spend"],
                }
            finally:
                r_p.release_cuda_memory()
        summary["verify_format_probes_dev"] = probes

    train_ledger.write_jsonl(out_root / "train_cost_ledger.jsonl")
    summary["train_cost_summary"] = train_ledger.summarize()

    (out_root / "matrix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Compact console summary table
    print("\n=== 2x2 Matrix Summary (dev) ===", flush=True)
    for mname in ("M0", "M1", "M2", "M3"):
        if "dev" not in summary["evaluations"][mname]:
            continue
        ev = summary["evaluations"][mname]["dev"]
        e_key = "E+_k1" if mname in ("M1", "M3") else "E_k1"
        s_key = "S+_k1" if mname in ("M1", "M3") else "S_k1"
        e_k2_key = "E+_k2" if mname in ("M1", "M3") else "E_k2"
        s_k2_key = "S+_k2" if mname in ("M1", "M3") else "S_k2"
        print(
            f"{mname} | Comp={ev['composite_dev_score']:.4f} "
            f"| VerF1={ev['verify']['macro_f1']:.4f} (Loc={ev['verify']['localization_accuracy']:.4f}, Joint={ev['verify']['joint_accuracy']:.4f}) "
            f"| Ctrl {e_key}={ev['controlled_repair'][e_key]['success_rate']:.4f} {s_key}={ev['controlled_repair'][s_key]['success_rate']:.4f} "
            f"| E2E G={ev['end_to_end']['G']['success_rate']:.4f} {s_key}={ev['end_to_end'][s_key]['success_rate']:.4f} {e_key}={ev['end_to_end'][e_key]['success_rate']:.4f} "
            f"| K2 {s_k2_key}={ev['end_to_end'][s_k2_key]['success_rate']:.4f} {e_k2_key}={ev['end_to_end'][e_k2_key]['success_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
