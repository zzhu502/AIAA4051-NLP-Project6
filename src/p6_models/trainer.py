"""Reproducible Seq2Seq trainer & 30–50 step Pilot benchmarker for transformers 5.x (v2.2).

Supports both `per_task` (`M0`/`M1`) and `multitask` (`M2`/`M3`) fine-tuning on
RTX 4060 Ti 8GB (`bf16` AMP with `fp32` master weights) and future 4090 formal runs.

Hard v2.2 contract guards enforced before any gradient step:
- `num_train_epochs <= 3.0` (raises ContractError otherwise).
- Training prompts rendered through the exact same `PromptBuilder.export_training_example`
  used at inference time (bit-for-bit train/infer identity).
- Non-silent length precheck and zero-`<unk>` check across 100% of inputs and targets.
- Pure `basic` feedback for baseline repair (`repair_use_state=False`) and deterministic
  stratified 15% (210/1,400) `state_null` masking for state repair (`repair_use_state=True`).
"""

from __future__ import annotations

import gc
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from p6_core.errors import ContractError
from p6_core.hashing import file_sha256, sha256_canon
from p6_core.ledger import CostLedger
from p6_core.types import CostRecord, VALID_STCOT_STYLES, VALID_TASKS
from .dataset_io import SplitBundle, load_split_bundle
from .hf_runner import (
    DecodingConfig,
    HFModelRunner,
    compute_checkpoint_hash,
    get_cuda_vram_mb,
    reset_cuda_vram_peaks,
)
from .prompt_builder import PromptBuilder


@dataclass(frozen=True)
class TrainConfig:
    """Frozen training hyperparameters and v2.2 task formatting options."""

    model_id: str
    training_regime: str  # "per_task" | "multitask"
    task_subset: str  # "generate" | "verify" | "repair" | "all"
    verify_cot_style: Optional[str] = None  # None | "indexed" | "compact"
    repair_use_state: bool = False
    numbered_actions: bool = False
    coord_null_ratio: float = 0.15
    coord_null_seed: int = 405106
    num_train_epochs: float = 3.0
    max_steps: int = -1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_fraction: float = 0.06
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    max_input_tokens: int = 384
    max_target_tokens: int = 128
    bf16: bool = True
    gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0
    seed: int = 405106
    track: str = "practice"
    condition_label: str = "train"
    eval_each_epoch: bool = True
    save_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.training_regime not in ("per_task", "multitask"):
            raise ContractError(f"Invalid training_regime: {self.training_regime!r}")
        if self.training_regime == "multitask" and self.task_subset != "all":
            raise ContractError("multitask regime requires task_subset='all'.")
        if self.training_regime == "per_task" and self.task_subset not in VALID_TASKS:
            raise ContractError(
                f"per_task regime requires task_subset in {VALID_TASKS}, got {self.task_subset!r}"
            )
        if self.verify_cot_style is not None and self.verify_cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Invalid verify_cot_style: {self.verify_cot_style!r}")
        if self.num_train_epochs <= 0 or self.num_train_epochs > 3.0:
            raise ContractError(
                f"v2.2 hard limit violated: num_train_epochs must be in (0, 3.0], got {self.num_train_epochs}"
            )
        if self.track not in ("practice", "formal"):
            raise ContractError(f"Invalid track: {self.track!r}")


class _TokenizedSeq2SeqDataset(Dataset):
    """Lightweight in-memory tokenized Seq2Seq dataset with prechecked lengths and 0 <unk>."""

    def __init__(self, records: Sequence[Mapping[str, List[int]]]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        rec = self._records[idx]
        return {
            "input_ids": list(rec["input_ids"]),
            "attention_mask": list(rec["attention_mask"]),
            "labels": list(rec["labels"]),
        }


def _git_commit_or_none() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def export_split_examples(
    bundle: SplitBundle,
    prompt_builder: PromptBuilder,
    cfg: TrainConfig,
    *,
    apply_coord_null_mask: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Export inference-identical `(input_text, target_text)` training/eval pairs."""
    if bundle.targets_by_id is None:
        raise ContractError("export_split_examples requires private targets to be loaded.")

    tasks_to_include = VALID_TASKS if cfg.task_subset == "all" else (cfg.task_subset,)
    coord_null_ids = set()
    if (
        apply_coord_null_mask
        and cfg.repair_use_state
        and "repair" in tasks_to_include
        and cfg.coord_null_ratio > 0.0
    ):
        coord_null_ids = prompt_builder.build_repair_coord_null_mask(
            bundle.samples_by_task["repair"],
            bundle.targets_by_id,
            ratio=cfg.coord_null_ratio,
            base_seed=cfg.coord_null_seed,
        )

    examples: List[Dict[str, Any]] = []
    counts_by_task: Dict[str, int] = {}
    for task_name in tasks_to_include:
        samples = bundle.samples_by_task[task_name]
        counts_by_task[task_name] = len(samples)
        for s in samples:
            ex = prompt_builder.export_training_example(
                sample_record=s,
                target_record=bundle.targets_by_id[s["sample_id"]],
                task=bundle.tasks_by_hash[s["task_hash"]],
                verify_cot_style=cfg.verify_cot_style,
                repair_use_state=cfg.repair_use_state,
                numbered_actions=cfg.numbered_actions,
                coord_null_ids=coord_null_ids,
            )
            examples.append(ex)

    meta = {
        "counts_by_task": counts_by_task,
        "total_examples": len(examples),
        "coord_null_count": len(coord_null_ids),
        "coord_null_ids_hash": sha256_canon(sorted(coord_null_ids)),
    }
    return examples, meta


def _tokenize_and_precheck(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_input_tokens: int,
    max_target_tokens: int,
    split_label: str,
) -> Tuple[_TokenizedSeq2SeqDataset, Dict[str, Any]]:
    """Tokenize all examples strictly without truncation and verify zero `<unk>` tokens."""
    unk_id = tokenizer.unk_token_id
    tokenized_rows: List[Dict[str, List[int]]] = []
    in_lens: List[int] = []
    tgt_lens: List[int] = []

    for ex in examples:
        sid = ex["sample_id"]
        in_enc = tokenizer(
            ex["input_text"],
            add_special_tokens=True,
            truncation=False,
        )
        tgt_enc = tokenizer(
            text_target=ex["target_text"],
            add_special_tokens=True,
            truncation=False,
        )
        in_ids: List[int] = list(in_enc["input_ids"])
        in_mask: List[int] = list(in_enc["attention_mask"])
        tgt_ids: List[int] = list(tgt_enc["input_ids"])

        if len(in_ids) > max_input_tokens:
            raise ContractError(
                f"Silent truncation forbidden ({split_label} {sid}): "
                f"input len {len(in_ids)} > max_input_tokens={max_input_tokens}"
            )
        if len(tgt_ids) > max_target_tokens:
            raise ContractError(
                f"Silent truncation forbidden ({split_label} {sid}): "
                f"target len {len(tgt_ids)} > max_target_tokens={max_target_tokens}"
            )
        if unk_id is not None and unk_id in in_ids:
            raise ContractError(
                f"<unk> token detected in {split_label} input for {sid}: {ex['input_text']!r}"
            )
        if unk_id is not None and unk_id in tgt_ids:
            raise ContractError(
                f"<unk> token detected in {split_label} target for {sid}: {ex['target_text']!r}"
            )

        in_lens.append(len(in_ids))
        tgt_lens.append(len(tgt_ids))
        tokenized_rows.append(
            {
                "input_ids": in_ids,
                "attention_mask": in_mask,
                "labels": tgt_ids,
            }
        )

    stats = {
        "n_examples": len(tokenized_rows),
        "total_input_tokens": sum(in_lens),
        "total_target_tokens": sum(tgt_lens),
        "max_input_tokens_seen": max(in_lens) if in_lens else 0,
        "max_target_tokens_seen": max(tgt_lens) if tgt_lens else 0,
        "unk_count": 0,
    }
    return _TokenizedSeq2SeqDataset(tokenized_rows), stats


def _device_bucket_for_track(track: str, use_cuda: bool) -> str:
    if not use_cuda:
        return "cpu"
    return "gpu_4060ti_practice" if track == "practice" else "gpu_4090_formal"


def train_seq2seq_model(
    cfg: TrainConfig,
    *,
    dataset_dir: Path | str,
    output_dir: Path | str,
    prompt_builder: Optional[PromptBuilder] = None,
    ledger: Optional[CostLedger] = None,
) -> Dict[str, Any]:
    """Fine-tune one HuggingFace Seq2Seq model under strict v2.2 contract enforcement."""
    pb = prompt_builder or PromptBuilder()
    ds_root = Path(dataset_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    train_bundle = load_split_bundle(ds_root, "train", include_private_targets=True)
    dev_bundle = load_split_bundle(ds_root, "dev", include_private_targets=True)
    if train_bundle.track != cfg.track:
        raise ContractError(
            f"Track isolation violation: TrainConfig.track={cfg.track!r} "
            f"!= dataset track={train_bundle.track!r}"
        )

    train_examples, train_export_meta = export_split_examples(
        train_bundle, pb, cfg, apply_coord_null_mask=True
    )
    dev_examples, dev_export_meta = export_split_examples(
        dev_bundle, pb, cfg, apply_coord_null_mask=False
    )

    # Deterministic shuffling for multitask/per_task training
    rng = random.Random(cfg.seed)
    rng.shuffle(train_examples)

    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    train_ds, train_tok_stats = _tokenize_and_precheck(
        train_examples,
        tokenizer,
        max_input_tokens=cfg.max_input_tokens,
        max_target_tokens=cfg.max_target_tokens,
        split_label="train",
    )
    dev_ds, dev_tok_stats = _tokenize_and_precheck(
        dev_examples,
        tokenizer,
        max_input_tokens=cfg.max_input_tokens,
        max_target_tokens=cfg.max_target_tokens,
        split_label="dev",
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = bool(cfg.bf16 and use_cuda and torch.cuda.is_bf16_supported())

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        reset_cuda_vram_peaks(device)

    # Load fp32 master weights for clean AMP bf16 optimization stability
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_id)
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    eff_bs = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_bs))
    planned_total_steps = (
        cfg.max_steps
        if cfg.max_steps > 0
        else int(math.ceil(steps_per_epoch * cfg.num_train_epochs))
    )
    warmup_steps = int(round(planned_total_steps * cfg.warmup_fraction))

    is_pilot = cfg.max_steps > 0
    eval_strat = "no" if (is_pilot or not cfg.eval_each_epoch) else "epoch"
    save_strat = "epoch" if (cfg.save_checkpoint and not is_pilot and cfg.eval_each_epoch) else "no"
    load_best = save_strat == "epoch" and eval_strat == "epoch"

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(out_root / "trainer_work"),
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        max_grad_norm=cfg.max_grad_norm,
        bf16=use_bf16,
        fp16=False,
        gradient_checkpointing=cfg.gradient_checkpointing,
        eval_strategy=eval_strat,
        save_strategy=save_strat,
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_loss" if load_best else None,
        greater_is_better=False if load_best else None,
        logging_strategy="steps",
        logging_steps=max(1, min(25, planned_total_steps // 4 or 1)),
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_pin_memory=use_cuda,
        predict_with_generate=False,
        remove_unused_columns=True,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if use_cuda else None,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds if eval_strat != "no" else None,
        processing_class=tokenizer,
        data_collator=collator,
    )

    if use_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    train_output = trainer.train()
    if use_cuda:
        torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t0

    eval_metrics: Dict[str, Any] = {}
    if eval_strat != "no":
        eval_metrics = dict(trainer.evaluate())

    peak_alloc_mb, peak_res_mb = get_cuda_vram_mb(device)
    global_steps = int(train_output.global_step)

    final_ckpt_dir: Optional[Path] = None
    ckpt_hash: Optional[str] = None
    if cfg.save_checkpoint:
        final_ckpt_dir = out_root / "final_model"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Save in bf16 on disk if trained with bf16? Wait: keep fp32 or bf16?
        # Saving standard model weights preserves full precision; inference loads in bf16.
        trainer.save_model(str(final_ckpt_dir))
        tokenizer.save_pretrained(str(final_ckpt_dir))
        ckpt_hash = compute_checkpoint_hash(
            final_ckpt_dir, model, dtype_str="bfloat16" if use_bf16 else "float32"
        )
        # Remove intermediate trainer_work checkpoints to save disk space
        work_dir = out_root / "trainer_work"
        if work_dir.exists():
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)

    # Approximate total tokens processed during training
    epochs_done = (
        float(train_output.metrics.get("epoch", 0.0))
        if isinstance(train_output.metrics, Mapping)
        else (global_steps / steps_per_epoch)
    )
    est_in_tokens = int(round(train_tok_stats["total_input_tokens"] * epochs_done))
    est_tgt_tokens = int(round(train_tok_stats["total_target_tokens"] * epochs_done))

    device_bucket = _device_bucket_for_track(cfg.track, use_cuda)
    if ledger is not None:
        ledger.add(
            CostRecord(
                call_id=f"train:{cfg.condition_label}:{cfg.task_subset}",
                device_bucket=device_bucket,
                phase="train",
                condition=cfg.condition_label,
                input_tokens=est_in_tokens,
                output_tokens=est_tgt_tokens,
                wall_ms=train_wall_s * 1000.0,
                model_calls=global_steps,
                peak_vram_allocated_mb=peak_alloc_mb,
                peak_vram_reserved_mb=peak_res_mb,
                metadata={
                    "model_id": cfg.model_id,
                    "training_regime": cfg.training_regime,
                    "task_subset": cfg.task_subset,
                    "global_steps": global_steps,
                    "epochs_done": round(epochs_done, 4),
                },
            )
        )

    manifest: Dict[str, Any] = {
        "schema_version": "2.0",
        "contract_version": "2.2",
        "git_commit": _git_commit_or_none(),
        "dataset_version": train_bundle.dataset_version,
        "data_manifest_sha256": file_sha256(ds_root / "data_manifest.json"),
        "prompt_template_bundle_hash": pb.template_bundle_hash,
        "config": asdict(cfg),
        "model_info": {
            "model_id": cfg.model_id,
            "model_type": getattr(model.config, "model_type", None),
            "commit_hash": getattr(model.config, "_commit_hash", None),
            "n_params": n_params,
            "n_trainable_params": n_trainable_params,
            "bf16_active": use_bf16,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if use_cuda else None,
        },
        "data_export": {
            "train": train_export_meta,
            "dev": dev_export_meta,
            "train_token_stats": train_tok_stats,
            "dev_token_stats": dev_tok_stats,
        },
        "training_metrics": {
            "global_steps": global_steps,
            "planned_total_steps": planned_total_steps,
            "steps_per_epoch": steps_per_epoch,
            "warmup_steps": warmup_steps,
            "epochs_completed": round(epochs_done, 4),
            "train_loss": float(train_output.training_loss),
            "eval_metrics": eval_metrics,
            "wall_seconds": round(train_wall_s, 3),
            "steps_per_second": round(global_steps / max(train_wall_s, 1e-6), 3),
            "samples_per_second": round(
                (len(train_ds) * epochs_done) / max(train_wall_s, 1e-6), 3
            ),
            "tokens_per_second": round(
                (est_in_tokens + est_tgt_tokens) / max(train_wall_s, 1e-6), 1
            ),
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
        },
        "checkpoint_dir": str(final_ckpt_dir) if final_ckpt_dir is not None else None,
        "checkpoint_hash": ckpt_hash,
    }
    (out_root / "train_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Free GPU memory cleanly before returning
    del trainer, model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return manifest


def run_pilot_benchmark(
    *,
    model_id: str,
    dataset_dir: Path | str,
    output_dir: Path | str,
    track: str = "practice",
    pilot_steps: int = 40,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 3e-4,
    gradient_checkpointing: bool = False,
    verify_cot_style: str = "indexed",
    numbered_actions: bool = True,
    dev_decode_sample_count: int = 30,
    seed: int = 405106,
) -> Dict[str, Any]:
    """Run v2.2 §5.1 Pilot: 30–50 update steps + full autoregressive dev decode probe.

    Measures real GPU throughput, peak allocated/reserved VRAM, output length P95,
    truncation rate, and extrapolated full 3-epoch training & dev inference wall times.
    Enforces strict `track` isolation against `data_manifest.json` (`practice` | `formal`).
    """
    if not (10 <= pilot_steps <= 100):
        raise ContractError(f"pilot_steps should be in [10, 100] (30-50 standard), got {pilot_steps}")
    if track not in ("practice", "formal"):
        raise ContractError(f"Invalid track {track!r}; expected 'practice' or 'formal'.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pb = PromptBuilder()

    cfg = TrainConfig(
        model_id=model_id,
        training_regime="multitask",
        task_subset="all",
        verify_cot_style=verify_cot_style,
        repair_use_state=True,
        numbered_actions=numbered_actions,
        num_train_epochs=3.0,
        max_steps=pilot_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        seed=seed,
        track=track,
        condition_label=f"pilot_{track}_{Path(model_id).name}",
        eval_each_epoch=False,
        save_checkpoint=True,
    )

    train_manifest = train_seq2seq_model(
        cfg, dataset_dir=dataset_dir, output_dir=out_root, prompt_builder=pb
    )
    ckpt_dir = train_manifest["checkpoint_dir"]
    assert ckpt_dir is not None

    # Measure full autoregressive dev decoding latency, lengths, truncation, and VRAM
    dev_bundle = load_split_bundle(dataset_dir, "dev", include_private_targets=True)
    assert dev_bundle.targets_by_id is not None

    use_cuda = torch.cuda.is_available()
    dev_obj = torch.device("cuda" if use_cuda else "cpu")
    reset_cuda_vram_peaks(dev_obj)
    dec_cfg = DecodingConfig(
        do_sample=False,
        num_beams=1,
        constrained_decoding=False,
        dtype="bfloat16" if (use_cuda and torch.cuda.is_bf16_supported()) else "float32",
    )
    runner = HFModelRunner.from_pretrained(
        ckpt_dir, base_model_id=model_id, decoding=dec_cfg, device=dev_obj
    )

    n_each = max(1, dev_decode_sample_count // 3)
    decode_stats: Dict[str, Any] = {}

    def _summarize_calls(lat_ms: List[float], out_toks: List[int], truncs: int) -> Dict[str, Any]:
        s_tok = sorted(out_toks)
        p95 = s_tok[min(len(s_tok) - 1, int(math.ceil(0.95 * len(s_tok))) - 1)] if s_tok else 0
        return {
            "n_calls": len(lat_ms),
            "total_ms": round(sum(lat_ms), 2),
            "mean_ms": round(sum(lat_ms) / max(len(lat_ms), 1), 2),
            "out_tokens_mean": round(sum(out_toks) / max(len(out_toks), 1), 2),
            "out_tokens_p95": p95,
            "out_tokens_max": max(out_toks) if out_toks else 0,
            "truncation_count": truncs,
            "truncation_rate": round(truncs / max(len(lat_ms), 1), 4),
        }

    # 1. Generate decode probe
    g_lat, g_tok, g_trunc = [], [], 0
    for s in dev_bundle.samples_by_task["generate"][:n_each]:
        tv = dev_bundle.tasks_by_hash[s["task_hash"]]
        p = pb.render_generate(tv)
        res = runner.generate_plan(tv, p, sample_id=s["sample_id"], request_id=f"pilot:{s['sample_id']}")
        g_lat.append(res.latency_ms)
        g_tok.append(res.output_tokens or 0)
        if res.finish_reason == "length":
            g_trunc += 1
    decode_stats["generate"] = _summarize_calls(g_lat, g_tok, g_trunc)

    # 2. Verify ST-CoT decode probe
    v_lat, v_tok, v_trunc = [], [], 0
    for s in dev_bundle.samples_by_task["verify"][:n_each]:
        tv = dev_bundle.tasks_by_hash[s["task_hash"]]
        cand = s["candidate_actions"]
        p = pb.render_verify(
            tv, cand, cot_style=verify_cot_style, numbered_actions=numbered_actions
        )
        res = runner.verify_plan(tv, cand, p, sample_id=s["sample_id"], request_id=f"pilot:{s['sample_id']}")
        v_lat.append(res.latency_ms)
        v_tok.append(res.output_tokens or 0)
        if res.finish_reason == "length":
            v_trunc += 1
    decode_stats[f"verify_stcot_{verify_cot_style}"] = _summarize_calls(v_lat, v_tok, v_trunc)

    # 3. Repair state decode probe
    r_lat, r_tok, r_trunc = [], [], 0
    from p6_core import build_executor_feedback, execute

    for s in dev_bundle.samples_by_task["repair"][:n_each]:
        tv = dev_bundle.tasks_by_hash[s["task_hash"]]
        cand = s["candidate_actions"]
        fb = build_executor_feedback(execute(tv, cand), format_name="state")
        p = pb.render_repair(
            tv, cand, fb, use_state_template=True, numbered_actions=numbered_actions
        )
        res = runner.repair_plan(tv, cand, fb, p, sample_id=s["sample_id"], request_id=f"pilot:{s['sample_id']}")
        r_lat.append(res.latency_ms)
        r_tok.append(res.output_tokens or 0)
        if res.finish_reason == "length":
            r_trunc += 1
    decode_stats["repair_state"] = _summarize_calls(r_lat, r_tok, r_trunc)

    infer_alloc_mb, infer_res_mb = get_cuda_vram_mb(dev_obj)
    runner.release_cuda_memory()

    # Extrapolate full 3-epoch training time (4,000 samples)
    tm = train_manifest["training_metrics"]
    steps_per_sec = max(tm["steps_per_second"], 1e-6)
    full_3ep_steps = tm["steps_per_epoch"] * 3
    extrap_3ep_train_s = full_3ep_steps / steps_per_sec
    extrap_dev_200_s = (
        60 * decode_stats["generate"]["mean_ms"]
        + 70 * decode_stats[f"verify_stcot_{verify_cot_style}"]["mean_ms"]
        + 70 * decode_stats["repair_state"]["mean_ms"]
    ) / 1000.0

    report = {
        "track": track,
        "model_id": model_id,
        "pilot_steps": pilot_steps,
        "numbered_actions": numbered_actions,
        "model_info": train_manifest["model_info"],
        "train_pilot": tm,
        "decode_pilot": {
            "by_task": decode_stats,
            "infer_peak_vram_allocated_mb": infer_alloc_mb,
            "infer_peak_vram_reserved_mb": infer_res_mb,
        },
        "extrapolations": {
            "full_3ep_multitask_steps": full_3ep_steps,
            "extrapolated_3ep_train_seconds": round(extrap_3ep_train_s, 1),
            "extrapolated_3ep_train_minutes": round(extrap_3ep_train_s / 60.0, 2),
            "extrapolated_dev_200_decode_seconds": round(extrap_dev_200_s, 1),
        },
    }
    (out_root / "pilot_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
