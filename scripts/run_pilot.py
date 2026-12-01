#!/usr/bin/env python3
"""Thin CLI for v2.2 §5.1 Option A Resumable 30–50 step Pilot VRAM/throughput benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_models.trainer import run_pilot_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Option A resumable 30-50 step Pilot benchmark (v2.2)."
    )
    parser.add_argument(
        "--track",
        default="practice",
        choices=("practice", "formal"),
        help="Strict track mode ('practice' or 'formal'); validated against data_manifest.json.",
    )
    parser.add_argument("--model-id", default="google/flan-t5-small")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Dataset directory (defaults to artifacts/<track>/data_<prac|formal>_v22).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-steps", type=int, default=40)
    parser.add_argument(
        "--training-regime",
        default="multitask",
        choices=("per_task", "multitask"),
        help="Training regime to pilot (use 'per_task' + 'generate' for Phase A M0 resume, 'multitask' + 'all' for Phase B M3 resume).",
    )
    parser.add_argument(
        "--task-subset",
        default="all",
        choices=("generate", "verify", "repair", "all"),
        help="Task subset to pilot ('all' for multitask; 'generate'/'verify'/'repair' for per_task).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cot-style", default="indexed", choices=("indexed", "compact"))
    parser.add_argument(
        "--no-state-repair",
        dest="repair_use_state",
        action="store_false",
        default=True,
        help="Disable state repair template (automatically disabled for per_task generate).",
    )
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
    parser.add_argument(
        "--non-resumable",
        dest="resumable",
        action="store_false",
        default=True,
        help="Disable Option A resumable checkpointing (not recommended for formal track).",
    )
    parser.add_argument("--dev-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=405106)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        dataset_dir = (
            Path("artifacts/practice/data_prac_v22")
            if args.track == "practice"
            else Path("artifacts/formal/data_formal_v22")
        )

    report = run_pilot_benchmark(
        model_id=args.model_id,
        dataset_dir=dataset_dir,
        output_dir=args.output_dir,
        track=args.track,
        pilot_steps=args.pilot_steps,
        training_regime=args.training_regime,
        task_subset=args.task_subset,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        gradient_checkpointing=args.grad_checkpointing,
        verify_cot_style=args.cot_style,
        repair_use_state=args.repair_use_state,
        numbered_actions=args.numbered_actions,
        dev_decode_sample_count=args.dev_samples,
        resumable=args.resumable,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
