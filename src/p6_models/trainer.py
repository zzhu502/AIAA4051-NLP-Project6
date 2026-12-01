"""Reproducible Seq2Seq trainer & 30–50 step resumable Pilot benchmarker for transformers 5.x (v2.2).

Supports both `per_task` (`M0`/`M1`) and `multitask` (`M2`/`M3`) fine-tuning on
RTX 4060 Ti 8GB (`bf16` AMP with `fp32` master weights) for both practice and formal tracks.

Hard v2.2 contract guards enforced before any gradient step:
- `num_train_epochs <= 3.0` (raises ContractError otherwise).
- Option A Resumable Pilot (`pilot_stop_at_step` -> `resume_from_pilot_dir`): keeps the full
  3.0-epoch LR schedule, pauses & saves full optimizer/scheduler/RNG state at step `pilot_steps`,
  and resumes steps `pilot_steps+1 .. planned_total_steps` so Pilot updates count directly
  toward the `<= 3.0 epochs` budget with zero wasted gradient steps.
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
import os
import platform
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import transformers
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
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
from .prompt_builder import PromptBuilder, VALID_GRID_REPRESENTATIONS

INSTRUCTOR_HARDWARE_POLICY_NOTE = (
    "Instructor authorized own GPU resources (2026-12-01): "
    "'You can use your own GPU resources. Just report your device information "
    "and there is no need for a strict hardware normalization.'"
)


def _read_cpu_model_name() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def collect_hardware_profile() -> Dict[str, Any]:
    """Collect real runtime device & software metadata for transparent reporting."""
    use_cuda = torch.cuda.is_available()
    gpu_name: Optional[str] = None
    gpu_total_vram_mb: Optional[float] = None
    gpu_compute_cap: Optional[str] = None
    bf16_supported = False
    if use_cuda:
        dev_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev_idx)
        gpu_name = props.name
        gpu_total_vram_mb = round(props.total_memory / (1024.0 * 1024.0), 1)
        gpu_compute_cap = f"{props.major}.{props.minor}"
        bf16_supported = bool(torch.cuda.is_bf16_supported())
    return {
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": _read_cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "cuda_available": use_cuda,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_total_vram_mb,
        "gpu_compute_capability": gpu_compute_cap,
        "bf16_supported": bf16_supported,
        "hardware_policy_note": INSTRUCTOR_HARDWARE_POLICY_NOTE,
    }


class _PilotStopAndSaveCallback(TrainerCallback):
    """Pause training at exact `stop_step` and save full resumable trainer state."""

    def __init__(self, stop_step: int) -> None:
        self.stop_step = int(stop_step)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.global_step >= self.stop_step:
            control.should_save = True
            control.should_training_stop = True
        return control


@dataclass(frozen=True)
class TrainConfig:
    """Frozen training hyperparameters and v2.2 task formatting options."""

    model_id: str
    training_regime: str  # "per_task" | "multitask"
    task_subset: str  # "generate" | "verify" | "repair" | "all"
    verify_cot_style: Optional[str] = None  # None | "indexed" | "compact"
    repair_use_state: bool = False
    numbered_actions: bool = False
    grid_representation: str = "coords"  # "coords" | "grid_only"
    coord_null_ratio: float = 0.15
    coord_null_seed: int = 405106
    num_train_epochs: float = 3.0
    max_steps: int = -1
    pilot_stop_at_step: Optional[int] = None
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
        if self.grid_representation not in VALID_GRID_REPRESENTATIONS:
            raise ContractError(
                f"Invalid grid_representation: {self.grid_representation!r}; "
                f"expected one of {VALID_GRID_REPRESENTATIONS}"
            )
        if self.num_train_epochs <= 0 or self.num_train_epochs > 3.0:
            raise ContractError(
                f"v2.2 hard limit violated: num_train_epochs must be in (0, 3.0], got {self.num_train_epochs}"
            )
        if self.track not in ("practice", "formal"):
            raise ContractError(f"Invalid track: {self.track!r}")
        if self.pilot_stop_at_step is not None:
            if self.pilot_stop_at_step < 1:
                raise ContractError(
                    f"pilot_stop_at_step must be >= 1, got {self.pilot_stop_at_step}"
                )
            if self.max_steps > 0:
                raise ContractError(
                    "Cannot combine pilot_stop_at_step with max_steps > 0 "
                    "(resumable pilot requires full-epoch LR schedule with max_steps=-1)."
                )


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

    def _p95(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        s = sorted(vals)
        idx = max(0, min(len(s) - 1, math.ceil(0.95 * len(s)) - 1))
        return int(s[idx])

    stats = {
        "n_examples": len(tokenized_rows),
        "total_input_tokens": sum(in_lens),
        "total_target_tokens": sum(tgt_lens),
        "mean_input_tokens": round(sum(in_lens) / len(in_lens), 2) if in_lens else 0.0,
        "p95_input_tokens": _p95(in_lens),
        "max_input_tokens_seen": max(in_lens) if in_lens else 0,
        "mean_target_tokens": round(sum(tgt_lens) / len(tgt_lens), 2) if tgt_lens else 0.0,
        "p95_target_tokens": _p95(tgt_lens),
        "max_target_tokens_seen": max(tgt_lens) if tgt_lens else 0,
        "unk_count": 0,
    }
    return _TokenizedSeq2SeqDataset(tokenized_rows), stats


def _device_bucket_for_track(track: str, use_cuda: bool) -> str:
    if not use_cuda:
        return "cpu"
    return "gpu_4060ti_practice" if track == "practice" else "gpu_4060ti_formal"


def _model_id_same(a: str, b: str) -> bool:
    if a == b:
        return True
    na, nb = Path(a).name, Path(b).name
    return bool(na and na == nb)


def validate_pilot_for_resume(
    pilot_dir: Path | str,
    *,
    expected_cfg: TrainConfig,
    expected_data_manifest_sha256: str,
    strict_config_match: bool = True,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Validate a resumable Option A Pilot directory before continuing to full <=3 epochs.

    - Cross-track or mismatched-dataset pilots ALWAYS raise `ContractError`.
    - When `strict_config_match=True`, non-matching training configs raise `ContractError`;
      when `False` (used during directory discovery), non-matching configs return `None`.
    """
    root = Path(pilot_dir)
    manifest_file = root / "train_manifest.json"
    if not manifest_file.is_file():
        if strict_config_match:
            raise ContractError(f"Pilot directory missing train_manifest.json: {root}")
        return None

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not manifest.get("is_resumable_pilot"):
        if strict_config_match:
            raise ContractError(
                f"Directory {root} is not a resumable Option A pilot (is_resumable_pilot != True)."
            )
        return None

    cfg = manifest.get("config", {})
    found_track = cfg.get("track")
    if found_track != expected_cfg.track:
        raise ContractError(
            f"Track isolation violation while checking resumable pilot {root}: "
            f"pilot track={found_track!r} != run track={expected_cfg.track!r}"
        )

    found_ds_sha = manifest.get("data_manifest_sha256")
    if found_ds_sha != expected_data_manifest_sha256:
        raise ContractError(
            f"Dataset SHA-256 mismatch for resumable pilot {root}: "
            f"{found_ds_sha} != {expected_data_manifest_sha256}"
        )

    mismatches: List[str] = []
    if not _model_id_same(str(cfg.get("model_id", "")), expected_cfg.model_id):
        mismatches.append(f"model_id({cfg.get('model_id')} != {expected_cfg.model_id})")
    for field_name in (
        "training_regime",
        "task_subset",
        "verify_cot_style",
        "repair_use_state",
        "numbered_actions",
        "grid_representation",
        "coord_null_ratio",
        "coord_null_seed",
        "num_train_epochs",
        "learning_rate",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "seed",
    ):
        found_v = cfg.get(field_name)
        if field_name == "grid_representation" and found_v is None:
            found_v = "coords"
        exp_v = getattr(expected_cfg, field_name)
        if isinstance(exp_v, float):
            if found_v is None or abs(float(found_v) - exp_v) > 1e-12:
                mismatches.append(f"{field_name}({found_v} != {exp_v})")
        elif found_v != exp_v:
            mismatches.append(f"{field_name}({found_v} != {exp_v})")

    if mismatches:
        if strict_config_match:
            raise ContractError(
                f"Resumable pilot {root} config mismatch: {', '.join(mismatches)}"
            )
        return None

    resumable_raw = manifest.get("resumable_checkpoint_dir")
    if not resumable_raw:
        raise ContractError(f"Resumable pilot {root} is missing resumable_checkpoint_dir.")
    resumable_ckpt = Path(resumable_raw)
    if not resumable_ckpt.is_dir():
        # Allow relative fallback under pilot_dir/resumable_checkpoint/
        cand_local = root / "resumable_checkpoint" / resumable_ckpt.name
        if cand_local.is_dir():
            resumable_ckpt = cand_local
        else:
            raise ContractError(f"Resumable pilot checkpoint directory not found: {resumable_ckpt}")

    for req_file in ("optimizer.pt", "scheduler.pt", "trainer_state.json"):
        if not (resumable_ckpt / req_file).is_file():
            raise ContractError(
                f"Resumable pilot checkpoint {resumable_ckpt} missing required state file {req_file}."
            )

    pilot_steps = int(manifest.get("training_metrics", {}).get("global_steps", 0))
    planned_steps = int(manifest.get("training_metrics", {}).get("planned_total_steps", 0))
    if pilot_steps <= 0 or pilot_steps >= planned_steps:
        raise ContractError(
            f"Invalid pilot step range in {root}: global_steps={pilot_steps}, planned={planned_steps}"
        )

    return resumable_ckpt, manifest


def train_seq2seq_model(
    cfg: TrainConfig,
    *,
    dataset_dir: Path | str,
    output_dir: Path | str,
    prompt_builder: Optional[PromptBuilder] = None,
    ledger: Optional[CostLedger] = None,
    resume_from_pilot_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fine-tune one HuggingFace Seq2Seq model under strict v2.2 contract enforcement.

    Supports Option A Resumable Pilot:
    - Set `cfg.pilot_stop_at_step` to pause & save full trainer state (`optimizer.pt`,
      `scheduler.pt`, `rng_state.pth`) at step K while keeping the full <=3.0-epoch schedule.
    - Pass `resume_from_pilot_dir` in the formal run to continue steps K+1 .. planned_total_steps
      so total gradient updates equal exact <=3.0 epochs with zero wasted steps.
    """
    if cfg.pilot_stop_at_step is not None and resume_from_pilot_dir is not None:
        raise ContractError("Cannot specify both cfg.pilot_stop_at_step and resume_from_pilot_dir.")

    pb = prompt_builder or PromptBuilder(grid_representation=cfg.grid_representation)
    if pb.grid_representation != cfg.grid_representation:
        raise ContractError(
            f"PromptBuilder grid_representation={pb.grid_representation!r} "
            f"!= TrainConfig.grid_representation={cfg.grid_representation!r}"
        )
    ds_root = Path(dataset_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    data_manifest_sha = file_sha256(ds_root / "data_manifest.json")

    train_bundle = load_split_bundle(ds_root, "train", include_private_targets=True)
    dev_bundle = load_split_bundle(ds_root, "dev", include_private_targets=True)
    if train_bundle.track != cfg.track:
        raise ContractError(
            f"Track isolation violation: TrainConfig.track={cfg.track!r} "
            f"!= dataset track={train_bundle.track!r}"
        )

    pilot_resume_ckpt: Optional[Path] = None
    pilot_manifest: Optional[Dict[str, Any]] = None
    if resume_from_pilot_dir is not None:
        validated = validate_pilot_for_resume(
            resume_from_pilot_dir,
            expected_cfg=cfg,
            expected_data_manifest_sha256=data_manifest_sha,
            strict_config_match=True,
        )
        assert validated is not None
        pilot_resume_ckpt, pilot_manifest = validated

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
    hw_profile = collect_hardware_profile()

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

    is_resumable_pilot = cfg.pilot_stop_at_step is not None
    if is_resumable_pilot and cfg.pilot_stop_at_step is not None:
        if cfg.pilot_stop_at_step >= planned_total_steps:
            raise ContractError(
                f"pilot_stop_at_step ({cfg.pilot_stop_at_step}) must be < planned_total_steps ({planned_total_steps})."
            )

    is_pilot = (cfg.max_steps > 0) or is_resumable_pilot
    eval_strat = "no" if (is_pilot or not cfg.eval_each_epoch) else "epoch"
    save_strat = "epoch" if (cfg.save_checkpoint and not is_pilot and cfg.eval_each_epoch) else "no"
    load_best = save_strat == "epoch" and eval_strat == "epoch"
    save_only_model = not is_resumable_pilot

    callbacks: List[TrainerCallback] = []
    if is_resumable_pilot and cfg.pilot_stop_at_step is not None:
        callbacks.append(_PilotStopAndSaveCallback(cfg.pilot_stop_at_step))

    work_dir = out_root / "trainer_work"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(work_dir),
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
        save_only_model=save_only_model,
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
        callbacks=callbacks if callbacks else None,
    )

    if use_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    if pilot_resume_ckpt is not None:
        train_output = trainer.train(resume_from_checkpoint=str(pilot_resume_ckpt))
    else:
        train_output = trainer.train()
    if use_cuda:
        torch.cuda.synchronize(device)
    run_wall_s = time.perf_counter() - t0

    eval_metrics: Dict[str, Any] = {}
    if eval_strat != "no":
        eval_metrics = dict(trainer.evaluate())

    run_alloc_mb, run_res_mb = get_cuda_vram_mb(device)
    global_steps = int(train_output.global_step)

    resumable_ckpt_saved: Optional[Path] = None
    if is_resumable_pilot:
        src_ckpt = work_dir / f"checkpoint-{global_steps}"
        if not src_ckpt.is_dir():
            raise ContractError(
                f"Expected resumable pilot checkpoint at {src_ckpt}, but directory was not created."
            )
        dst_parent = out_root / "resumable_checkpoint"
        if dst_parent.exists():
            shutil.rmtree(dst_parent, ignore_errors=True)
        dst_parent.mkdir(parents=True, exist_ok=True)
        resumable_ckpt_saved = dst_parent / src_ckpt.name
        shutil.move(str(src_ckpt), str(resumable_ckpt_saved))

    final_ckpt_dir: Optional[Path] = None
    ckpt_hash: Optional[str] = None
    if cfg.save_checkpoint:
        final_ckpt_dir = out_root / "final_model"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_ckpt_dir))
        tokenizer.save_pretrained(str(final_ckpt_dir))
        ckpt_hash = compute_checkpoint_hash(
            final_ckpt_dir, model, dtype_str="bfloat16" if use_bf16 else "float32"
        )
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    # Exact step, epoch, wall-time, and VRAM accounting (combining pilot + resume cleanly)
    epochs_done = (
        float(train_output.metrics.get("epoch", 0.0))
        if isinstance(train_output.metrics, Mapping)
        else (global_steps / steps_per_epoch)
    )
    if epochs_done > 3.0 + 1e-3:
        raise ContractError(
            f"v2.2 hard epoch cap exceeded after training: epochs_done={epochs_done:.4f} > 3.0"
        )

    pilot_steps_done = 0
    pilot_wall_s = 0.0
    resumed_steps_done = global_steps
    resumed_wall_s = run_wall_s
    peak_alloc_mb = run_alloc_mb
    peak_res_mb = run_res_mb

    if pilot_manifest is not None:
        ptm = pilot_manifest["training_metrics"]
        pilot_steps_done = int(ptm["global_steps"])
        pilot_wall_s = float(ptm["wall_seconds"])
        resumed_steps_done = max(0, global_steps - pilot_steps_done)
        total_wall_s = pilot_wall_s + resumed_wall_s
        p_alloc = ptm.get("peak_vram_allocated_mb")
        p_res = ptm.get("peak_vram_reserved_mb")
        if p_alloc is not None:
            peak_alloc_mb = p_alloc if peak_alloc_mb is None else max(peak_alloc_mb, float(p_alloc))
        if p_res is not None:
            peak_res_mb = p_res if peak_res_mb is None else max(peak_res_mb, float(p_res))
    else:
        total_wall_s = run_wall_s

    est_in_tokens = int(round(train_tok_stats["total_input_tokens"] * epochs_done))
    est_tgt_tokens = int(round(train_tok_stats["total_target_tokens"] * epochs_done))

    device_bucket = _device_bucket_for_track(cfg.track, use_cuda)
    if ledger is not None:
        if pilot_manifest is not None and pilot_steps_done > 0:
            pilot_frac = pilot_steps_done / max(global_steps, 1)
            p_in = int(round(est_in_tokens * pilot_frac))
            p_tgt = int(round(est_tgt_tokens * pilot_frac))
            r_in = max(0, est_in_tokens - p_in)
            r_tgt = max(0, est_tgt_tokens - p_tgt)
            ptm = pilot_manifest["training_metrics"]
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}:pilot",
                    device_bucket=device_bucket,
                    phase="train",
                    condition=cfg.condition_label,
                    input_tokens=p_in,
                    output_tokens=p_tgt,
                    wall_ms=pilot_wall_s * 1000.0,
                    model_calls=pilot_steps_done,
                    peak_vram_allocated_mb=ptm.get("peak_vram_allocated_mb"),
                    peak_vram_reserved_mb=ptm.get("peak_vram_reserved_mb"),
                    metadata={
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "pilot_segment": True,
                        "pilot_steps": pilot_steps_done,
                        "pilot_source_dir": str(resume_from_pilot_dir),
                    },
                )
            )
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}:resume",
                    device_bucket=device_bucket,
                    phase="train",
                    condition=cfg.condition_label,
                    input_tokens=r_in,
                    output_tokens=r_tgt,
                    wall_ms=resumed_wall_s * 1000.0,
                    model_calls=resumed_steps_done,
                    peak_vram_allocated_mb=run_alloc_mb,
                    peak_vram_reserved_mb=run_res_mb,
                    metadata={
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "resumed_from_pilot": True,
                        "resumed_steps": resumed_steps_done,
                        "total_global_steps": global_steps,
                        "epochs_done": round(epochs_done, 4),
                    },
                )
            )
        else:
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}",
                    device_bucket=device_bucket,
                    phase="train",
                    condition=cfg.condition_label,
                    input_tokens=est_in_tokens,
                    output_tokens=est_tgt_tokens,
                    wall_ms=total_wall_s * 1000.0,
                    model_calls=global_steps,
                    peak_vram_allocated_mb=peak_alloc_mb,
                    peak_vram_reserved_mb=peak_res_mb,
                    metadata={
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "global_steps": global_steps,
                        "epochs_done": round(epochs_done, 4),
                        "is_resumable_pilot": is_resumable_pilot,
                    },
                )
            )

    manifest: Dict[str, Any] = {
        "schema_version": "2.0",
        "contract_version": "2.2",
        "git_commit": _git_commit_or_none(),
        "dataset_version": train_bundle.dataset_version,
        "data_manifest_sha256": data_manifest_sha,
        "prompt_template_bundle_hash": pb.template_bundle_hash,
        "is_resumable_pilot": is_resumable_pilot,
        "resumable_checkpoint_dir": str(resumable_ckpt_saved) if resumable_ckpt_saved is not None else None,
        "pilot_resumed": pilot_manifest is not None,
        "pilot_source_dir": str(resume_from_pilot_dir) if pilot_manifest is not None else None,
        "hardware_profile": hw_profile,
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
            "wall_seconds": round(total_wall_s, 3),
            "pilot_steps": pilot_steps_done,
            "resumed_steps": resumed_steps_done if pilot_manifest is not None else 0,
            "pilot_wall_seconds": round(pilot_wall_s, 3),
            "resumed_wall_seconds": round(resumed_wall_s, 3) if pilot_manifest is not None else 0.0,
            "est_input_tokens": est_in_tokens,
            "est_target_tokens": est_tgt_tokens,
            "steps_per_second": round(global_steps / max(total_wall_s, 1e-6), 3),
            "samples_per_second": round(
                (len(train_ds) * epochs_done) / max(total_wall_s, 1e-6), 3
            ),
            "tokens_per_second": round(
                (est_in_tokens + est_tgt_tokens) / max(total_wall_s, 1e-6), 1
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
    training_regime: str = "multitask",
    task_subset: str = "all",
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 3e-4,
    gradient_checkpointing: bool = False,
    verify_cot_style: Optional[str] = "indexed",
    repair_use_state: bool = True,
    numbered_actions: bool = True,
    dev_decode_sample_count: int = 30,
    resumable: bool = True,
    seed: int = 405106,
) -> Dict[str, Any]:
    """Run v2.2 §5.1 Pilot: 30–50 update steps + full autoregressive dev decode probe.

    Option A (default `resumable=True`): uses the full 3.0-epoch LR schedule and pauses
    after `pilot_steps` with full optimizer/scheduler/RNG state saved under
    `resumable_checkpoint/checkpoint-<pilot_steps>/`, so formal training can resume
    directly from step `pilot_steps + 1` to exact `3.0 epochs` with zero wasted steps.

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

    # For per-task generate/verify_direct/repair_basic pilots, normalize config fields
    # so they match Phase A M0 checkpoints bit-for-bit when resumed.
    cfg_cot_style = verify_cot_style
    cfg_repair_state = repair_use_state
    if training_regime == "per_task":
        if task_subset == "generate":
            cfg_cot_style = None
            cfg_repair_state = False
        elif task_subset == "verify" and verify_cot_style is None:
            cfg_repair_state = False
        elif task_subset == "repair":
            cfg_cot_style = None

    decode_cot_style = verify_cot_style or "indexed"

    cfg = TrainConfig(
        model_id=model_id,
        training_regime=training_regime,
        task_subset=task_subset,
        verify_cot_style=cfg_cot_style,
        repair_use_state=cfg_repair_state,
        numbered_actions=numbered_actions,
        num_train_epochs=3.0,
        max_steps=-1 if resumable else pilot_steps,
        pilot_stop_at_step=pilot_steps if resumable else None,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        seed=seed,
        track=track,
        condition_label=f"pilot_{track}_{Path(model_id).name}_{task_subset}",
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

    # 2. Verify ST-CoT decode probe (pure inference, 0 gradient steps)
    v_lat, v_tok, v_trunc = [], [], 0
    for s in dev_bundle.samples_by_task["verify"][:n_each]:
        tv = dev_bundle.tasks_by_hash[s["task_hash"]]
        cand = s["candidate_actions"]
        p = pb.render_verify(
            tv, cand, cot_style=decode_cot_style, numbered_actions=numbered_actions
        )
        res = runner.verify_plan(tv, cand, p, sample_id=s["sample_id"], request_id=f"pilot:{s['sample_id']}")
        v_lat.append(res.latency_ms)
        v_tok.append(res.output_tokens or 0)
        if res.finish_reason == "length":
            v_trunc += 1
    decode_stats[f"verify_stcot_{decode_cot_style}"] = _summarize_calls(v_lat, v_tok, v_trunc)

    # 3. Repair state decode probe (pure inference, 0 gradient steps)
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

    # Extrapolate full 3-epoch training time (for this task AND full 4,000-sample multitask)
    tm = train_manifest["training_metrics"]
    steps_per_sec = max(tm["steps_per_second"], 1e-6)
    eff_bs = per_device_train_batch_size * gradient_accumulation_steps
    full_3ep_this_task_steps = tm["planned_total_steps"] if resumable else (tm["steps_per_epoch"] * 3)
    full_3ep_multitask_steps = int(math.ceil(4000 / eff_bs)) * 3
    extrap_this_task_s = full_3ep_this_task_steps / steps_per_sec
    extrap_3ep_multitask_s = full_3ep_multitask_steps / steps_per_sec
    extrap_dev_200_s = (
        60 * decode_stats["generate"]["mean_ms"]
        + 70 * decode_stats[f"verify_stcot_{decode_cot_style}"]["mean_ms"]
        + 70 * decode_stats["repair_state"]["mean_ms"]
    ) / 1000.0

    report = {
        "track": track,
        "model_id": model_id,
        "training_regime": training_regime,
        "task_subset": task_subset,
        "pilot_steps": pilot_steps,
        "resumable": resumable,
        "resumable_checkpoint_dir": train_manifest.get("resumable_checkpoint_dir"),
        "numbered_actions": numbered_actions,
        "hardware_profile": train_manifest.get("hardware_profile"),
        "model_info": train_manifest["model_info"],
        "train_pilot": tm,
        "decode_pilot": {
            "by_task": decode_stats,
            "infer_peak_vram_allocated_mb": infer_alloc_mb,
            "infer_peak_vram_reserved_mb": infer_res_mb,
        },
        "extrapolations": {
            "full_3ep_this_task_steps": full_3ep_this_task_steps,
            "extrapolated_3ep_this_task_seconds": round(extrap_this_task_s, 1),
            "extrapolated_3ep_this_task_minutes": round(extrap_this_task_s / 60.0, 2),
            "full_3ep_multitask_steps": full_3ep_multitask_steps,
            "extrapolated_3ep_train_seconds": round(extrap_3ep_multitask_s, 1),
            "extrapolated_3ep_train_minutes": round(extrap_3ep_multitask_s / 60.0, 2),
            "extrapolated_dev_200_decode_seconds": round(extrap_dev_200_s, 1),
        },
    }
    (out_root / "pilot_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
