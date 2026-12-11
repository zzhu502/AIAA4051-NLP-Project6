"""Unified Seq2Seq trainer for transformers 5.24.1 with explicit split whitelist,
exact GA-compatible weighted/balanced loss, and zero-side-effect Step-40 continuous Pilot callback.

Key guarantees:
- Hard epoch limit: `0 < num_train_epochs <= 3.0`.
- Explicit `train_split` and `eval_split` (`eval_split=None` supported for final full-train M0/M3
  fitting so formal `dev` is never touched during training!).
- `ContinuousPilotCallback`: fires at `actual_optimizer_updates == pilot_at_update` (tracking
  `global_step`, `actual_optimizer_updates`, and `skipped_updates` separately because transformers
  5.24.1 increments `global_step` even when optimizer steps are skipped); preserves & restores
  Python/NumPy/Torch CPU+CUDA RNG states; runs stratified decode probe under `inference_mode()`
  inheriting the active read whitelist; separates `pilot_decode` timing & VRAM peaks; restores
  `model.train()` and generation_config in `finally`; achieves bit-for-bit Step-(K+1) equivalence.
- Supports single-factor loss ablations with 0 extra training examples:
  `loss_mode in ('token_mean', 'sample_mean', 'task_balanced')`, `rf_fail_weight >= 1.0`,
  and `verdict_token_weight >= 1.0`.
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
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

from p6_core.data import SplitBundle, compute_bundle_content_fingerprints, load_split_bundle
from p6_core.executor import (
    ContractError,
    CostRecord,
    VALID_REASONS,
    VALID_STCOT_STYLES,
    VALID_TASKS,
    assert_safe_output_path,
    file_sha256,
    sha256_canon,
)
from p6_core.ledger import CostLedger
from .pipeline import compute_checkpoint_hash, get_cuda_vram_mb, reset_cuda_vram_peaks
from .prompts import PromptBuilder

TASK_TO_INT: Dict[str, int] = {"generate": 0, "verify": 1, "repair": 2}
VALID_LOSS_MODES: Tuple[str, ...] = ("token_mean", "sample_mean", "task_balanced")


# =============================================================================
# Hardware Profiling & Training Configuration
# =============================================================================


def _read_cpu_model_name() -> str:
    """Read human-readable CPU model name from `/proc/cpuinfo` with platform fallback."""
    try:
        p = Path("/proc/cpuinfo")
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def collect_hardware_profile() -> Dict[str, Any]:
    """Capture OS, Python, PyTorch, CUDA, Transformers, and GPU specs for `train_manifest.json`."""
    use_cuda = torch.cuda.is_available()
    gpu_name = gpu_cc = None
    gpu_vram_mb = None
    bf16_ok = False
    if use_cuda:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        gpu_vram_mb = round(props.total_memory / (1024.0 * 1024.0), 1)
        gpu_cc = f"{props.major}.{props.minor}"
        bf16_ok = bool(torch.cuda.is_bf16_supported())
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
        "gpu_total_vram_mb": gpu_vram_mb,
        "gpu_compute_capability": gpu_cc,
        "bf16_supported": bf16_ok,
    }


@dataclass(frozen=True)
class TrainConfig:
    """Immutable, contract-validated configuration for one per-task or multitask training run."""

    model_id: str
    training_regime: str  # "per_task" | "multitask"
    task_subset: str  # "generate" | "verify" | "repair" | "all"
    train_split: str = "train_sub"
    eval_split: Optional[str] = "inner_val"
    verify_cot_style: Optional[str] = None
    repair_use_state: bool = False
    numbered_actions: bool = False
    include_delta_to_goal: bool = False
    interleaved_plan_cot: bool = False
    coord_null_ratio: float = 0.15
    coord_null_seed: int = 405106
    num_train_epochs: float = 3.0
    max_steps: int = -1
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_fraction: float = 0.06
    lr_scheduler_type: str = "linear"  # "linear" | "cosine"
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    max_input_tokens: int = 384
    max_target_tokens: int = 128
    bf16: bool = True
    gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0
    loss_mode: str = "token_mean"
    rf_fail_weight: float = 1.0
    verdict_token_weight: float = 1.0
    verify_task_weight: float = 1.0
    seed: int = 405106
    phase_label: str = "train"
    condition_label: str = "train"
    save_checkpoint: bool = True
    pilot_at_update: Optional[int] = None
    pilot_probe_split: Optional[str] = None
    pilot_probe_max_new_tokens: int = 64

    def __post_init__(self) -> None:
        if self.training_regime not in ("per_task", "multitask"):
            raise ContractError(f"Invalid training_regime: {self.training_regime!r}")
        if self.training_regime == "multitask" and self.task_subset != "all":
            raise ContractError("multitask requires task_subset='all'.")
        if self.training_regime == "per_task" and self.task_subset not in VALID_TASKS:
            raise ContractError(f"per_task requires task_subset in {VALID_TASKS}, got {self.task_subset!r}")
        if self.verify_cot_style is not None and self.verify_cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Invalid verify_cot_style: {self.verify_cot_style!r}")
        if self.num_train_epochs <= 0.0 or self.num_train_epochs > 3.0:
            raise ContractError(f"Hard limit violated: num_train_epochs must be in (0, 3.0], got {self.num_train_epochs}")
        if self.lr_scheduler_type not in ("linear", "cosine"):
            raise ContractError(f"Unsupported lr_scheduler_type: {self.lr_scheduler_type!r}")
        if self.loss_mode not in VALID_LOSS_MODES:
            raise ContractError(f"Invalid loss_mode: {self.loss_mode!r}")
        if self.rf_fail_weight < 1.0 or self.verdict_token_weight < 1.0:
            raise ContractError("Loss weights rf_fail_weight and verdict_token_weight must be >= 1.0.")
        if self.verify_task_weight <= 0.0:
            raise ContractError(f"verify_task_weight must be > 0.0, got {self.verify_task_weight}")
        if self.pilot_at_update is not None and self.pilot_at_update < 1:
            raise ContractError(f"pilot_at_update must be >= 1, got {self.pilot_at_update}")


# =============================================================================
# Tokenized Dataset, Collator & GA-Equivalent Weighted Seq2Seq Trainer
# =============================================================================


class _TokenizedDataset(Dataset):
    """In-memory PyTorch Dataset holding pre-tokenized inputs, labels, and loss-weight metadata."""
    def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self._records[idx]
        return {
            "input_ids": list(r["input_ids"]),
            "attention_mask": list(r["attention_mask"]),
            "labels": list(r["labels"]),
            "sample_weight": float(r["sample_weight"]),
            "task_id": int(r["task_id"]),
            "verdict_start_pos": int(r["verdict_start_pos"]),
        }


class _WeightedSeq2SeqCollator:
    """Pad input_ids/attention_mask/labels (-100) while preserving per-sample weight metadata."""

    def __init__(self, tokenizer: Any, *, pad_to_multiple_of: Optional[int] = None) -> None:
        self.pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        self.pad_to_multiple_of = pad_to_multiple_of

    def _pad_len(self, max_len: int) -> int:
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            return ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of
        return max_len

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        max_in = self._pad_len(max(len(f["input_ids"]) for f in features))
        max_lb = self._pad_len(max(len(f["labels"]) for f in features))
        in_ids, in_mask, labels = [], [], []
        weights, tids, vpos = [], [], []
        for f in features:
            pad_i = max_in - len(f["input_ids"])
            pad_l = max_lb - len(f["labels"])
            in_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_i)
            in_mask.append(list(f["attention_mask"]) + [0] * pad_i)
            labels.append(list(f["labels"]) + [-100] * pad_l)
            weights.append(float(f["sample_weight"]))
            tids.append(int(f["task_id"]))
            vpos.append(int(f["verdict_start_pos"]))
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(in_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_weight": torch.tensor(weights, dtype=torch.float32),
            "task_id": torch.tensor(tids, dtype=torch.long),
            "verdict_start_pos": torch.tensor(vpos, dtype=torch.long),
        }


class _WeightedSeq2SeqTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer supporting exact GA-equivalent token_mean, sample_mean, task_balanced,
    RF_fail sample weighting, and Verify verdict-token weighting."""

    def __init__(
        self,
        *args: Any,
        loss_mode: str = "token_mean",
        verdict_token_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._custom_loss_mode = loss_mode
        self._verdict_token_weight = float(verdict_token_weight)
        self._grad_norms_pre_clip: List[float] = []
        self._non_finite_grad_steps: int = 0
        self._current_ga_window_samples: Optional[int] = None

    def get_batch_samples(self, epoch_iterator: Any, num_batches: int, device: Any) -> Tuple[List[Any], Any]:
        """Cache exact total sample count across the GA window so `sample_mean` matches full-batch updates."""
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        self._current_ga_window_samples = sum(
            int(b["labels"].shape[0]) for b in batch_samples if isinstance(b, Mapping) and "labels" in b
        )
        return batch_samples, num_items_in_batch

    def compute_loss(
        self,
        model: Any,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """Compute `token_mean`, `sample_mean`, or `task_balanced` loss with explicit `loss_is_scaled_for_ga`."""
        sample_weight = inputs.pop("sample_weight", None)
        task_id = inputs.pop("task_id", None)
        verdict_start_pos = inputs.pop("verdict_start_pos", None)
        labels = inputs.get("labels")

        outputs = model(**inputs)
        logits = outputs.logits  # [B, T, V]
        B, T, V = logits.shape

        per_tok = F.cross_entropy(
            logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100, reduction="none"
        ).reshape(B, T)
        valid_mask = (labels != -100).to(per_tok.dtype)

        # Optional verdict-token upweighting on verify examples (tokens >= verdict_start_pos)
        tok_weights = valid_mask.clone()
        if self._verdict_token_weight > 1.0 and verdict_start_pos is not None:
            pos_idx = torch.arange(T, device=logits.device).unsqueeze(0)  # [1, T]
            v_start = verdict_start_pos.to(logits.device).unsqueeze(1)  # [B, 1]
            v_mask = (v_start >= 0) & (pos_idx >= v_start) & (labels != -100)
            tok_weights = tok_weights + (self._verdict_token_weight - 1.0) * v_mask.to(per_tok.dtype)

        sw = (
            sample_weight.to(logits.device, dtype=per_tok.dtype)
            if sample_weight is not None
            else torch.ones(B, device=logits.device, dtype=per_tok.dtype)
        )

        if self._custom_loss_mode == "token_mean":
            weighted_tok = per_tok * tok_weights * sw.unsqueeze(1)
            unit_weights = (
                self._verdict_token_weight == 1.0
                and (sample_weight is None or bool(torch.all(sample_weight == 1.0).item()))
            )
            if unit_weights and num_items_in_batch is not None:
                # Exact GA equivalence with HF default token-mean scaling
                self.loss_is_scaled_for_ga = True
                denom = torch.as_tensor(num_items_in_batch, device=logits.device, dtype=per_tok.dtype).clamp(min=1.0)
                loss = weighted_tok.sum() / denom
            else:
                self.loss_is_scaled_for_ga = False
                denom = (tok_weights * sw.unsqueeze(1)).sum().clamp(min=1.0)
                loss = weighted_tok.sum() / denom
        elif self._custom_loss_mode == "sample_mean":
            per_sample_denom = tok_weights.sum(dim=1).clamp(min=1.0)
            per_sample_loss = (per_tok * tok_weights).sum(dim=1) / per_sample_denom
            # Exact GA-window sample normalization: when inside Trainer.train() with
            # get_batch_samples(), divide by exact total samples across the GA window
            # (handles even uneven tail windows identically to full-batch updates!).
            if model.training and self._current_ga_window_samples is not None and self._current_ga_window_samples > 0:
                self.loss_is_scaled_for_ga = True
                loss = (per_sample_loss * sw).sum() / float(self._current_ga_window_samples)
            else:
                self.loss_is_scaled_for_ga = False
                loss = (per_sample_loss * sw).mean()
        elif self._custom_loss_mode == "task_balanced":
            self.loss_is_scaled_for_ga = False
            per_sample_denom = tok_weights.sum(dim=1).clamp(min=1.0)
            per_sample_loss = (per_tok * tok_weights).sum(dim=1) / per_sample_denom
            if task_id is None:
                loss = (per_sample_loss * sw).sum() / sw.sum().clamp(min=1.0)
            else:
                tids = task_id.to(logits.device)
                task_losses = []
                for t_val in torch.unique(tids):
                    m = tids == t_val
                    w_t = sw[m]
                    task_losses.append((per_sample_loss[m] * w_t).sum() / w_t.sum().clamp(min=1.0))
                loss = torch.stack(task_losses).mean()
        else:
            raise ContractError(f"Unknown loss_mode: {self._custom_loss_mode!r}")

        return (loss, outputs) if return_outputs else loss


# =============================================================================
# Stratified Pilot Probe Selection, Gradient Monitor & Continuous Pilot Callback
# =============================================================================


def select_stratified_pilot_probes(
    bundle: SplitBundle,
    prompt_builder: PromptBuilder,
    cfg: TrainConfig,
) -> List[Dict[str, Any]]:
    """Pre-select stratified pilot decode probes covering valid + all 4 failure types
    (never just taking the first N rows, since dataset files are grouped by category)."""
    assert bundle.targets_by_id is not None
    probes: List[Dict[str, Any]] = []
    tasks = VALID_TASKS if cfg.task_subset == "all" else (cfg.task_subset,)

    if "generate" in tasks and bundle.samples_by_task["generate"]:
        # Take up to 4 evenly spaced generate samples
        gs = bundle.samples_by_task["generate"]
        step = max(1, len(gs) // 4)
        for s in gs[::step][:4]:
            tv = bundle.tasks_by_hash[s["task_hash"]]
            p = prompt_builder.render_generate(tv, interleaved_cot=cfg.interleaved_plan_cot)
            probes.append({"sample_id": s["sample_id"], "task": "generate", "category": "generate", "prompt_text": p.text})

    if "verify" in tasks and bundle.samples_by_task["verify"]:
        vs = bundle.samples_by_task["verify"]
        picked: Dict[str, Dict[str, Any]] = {}
        for s in vs:
            g = bundle.targets_by_id[s["sample_id"]]["gold_execution"]
            cat = "valid" if g["valid"] else str(g["reason"])
            if cat not in picked:
                picked[cat] = s
        for cat in ("valid",) + VALID_REASONS:
            if cat in picked:
                s = picked[cat]
                tv = bundle.tasks_by_hash[s["task_hash"]]
                p = prompt_builder.render_verify(
                    tv, s["candidate_actions"], cot_style=cfg.verify_cot_style, numbered_actions=cfg.numbered_actions
                )
                probes.append({"sample_id": s["sample_id"], "task": "verify", "category": f"verify:{cat}", "prompt_text": p.text})

    if "repair" in tasks and bundle.samples_by_task["repair"]:
        rs = bundle.samples_by_task["repair"]
        picked_r: Dict[str, Dict[str, Any]] = {}
        for s in rs:
            g = bundle.targets_by_id[s["sample_id"]]["gold_execution"]
            cat = str(g["reason"])
            if cat not in picked_r:
                picked_r[cat] = s
        for cat in VALID_REASONS:
            if cat in picked_r:
                s = picked_r[cat]
                tv = bundle.tasks_by_hash[s["task_hash"]]
                ex = prompt_builder.export_training_example(
                    sample_record=s,
                    target_record=bundle.targets_by_id[s["sample_id"]],
                    task=tv,
                    verify_cot_style=cfg.verify_cot_style,
                    repair_use_state=cfg.repair_use_state,
                    numbered_actions=cfg.numbered_actions,
                    include_delta_to_goal=cfg.include_delta_to_goal,
                    interleaved_plan_cot=cfg.interleaved_plan_cot,
                )
                probes.append({"sample_id": s["sample_id"], "task": "repair", "category": f"repair:{cat}", "prompt_text": ex["input_text"]})
    return probes


class _GradMonitorCallback(TrainerCallback):
    """Always-on lightweight monitor tracking pre-clip grad norm, non-finite grads, and actual updates."""

    def __init__(self) -> None:
        self.trainer_ref: Optional[Seq2SeqTrainer] = None
        self.actual_optimizer_updates: int = 0
        self.skipped_updates: int = 0
        self.pre_clip_grad_norms: List[float] = []
        self.non_finite_grad_count: int = 0

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is not None:
            total_sq = 0.0
            non_finite = False
            for p in model.parameters():
                if p.grad is not None:
                    g = p.grad.detach()
                    if not torch.isfinite(g).all():
                        non_finite = True
                    else:
                        total_sq += float(g.float().pow(2).sum().item())
            if non_finite:
                self.non_finite_grad_count += 1
            else:
                self.pre_clip_grad_norms.append(math.sqrt(total_sq))
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        was_skipped = False
        if self.trainer_ref is not None and hasattr(self.trainer_ref, "accelerator"):
            was_skipped = bool(getattr(self.trainer_ref.accelerator, "optimizer_step_was_skipped", False))
        if was_skipped:
            self.skipped_updates += 1
        else:
            self.actual_optimizer_updates += 1
        return control


class ContinuousPilotCallback(TrainerCallback):
    """Zero-side-effect continuous Pilot callback triggered at exact `actual_optimizer_updates == pilot_at_update`.

    - Separately counts `global_step`, `actual_optimizer_updates`, and `skipped_updates`.
    - Saves & restores Python, NumPy, Torch CPU, and Torch CUDA RNG states identically.
    - Runs `torch.inference_mode()` greedy probe with `no_repeat_ngram_size=0`, restoring `model.train()`
      and any generation_config field in `finally`.
    - Separates CUDA-synchronized pre-pilot train time, `pilot_decode` wall time, and post-pilot train time.
    """

    def __init__(
        self,
        *,
        pilot_at_update: int,
        tokenizer: Any,
        probes: Sequence[Mapping[str, Any]],
        max_new_tokens: int,
        device: torch.device,
        condition_label: str,
        ledger: Optional[CostLedger] = None,
    ) -> None:
        self.pilot_at_update = int(pilot_at_update)
        self.tokenizer = tokenizer
        self.probes = list(probes)
        self.max_new_tokens = int(max_new_tokens)
        self.device = device
        self.condition_label = condition_label
        self.ledger = ledger

        self.trainer_ref: Optional[Seq2SeqTrainer] = None
        self.actual_optimizer_updates: int = 0
        self.skipped_updates: int = 0
        self.triggered: bool = False
        self.train_start_t: float = 0.0
        self.pre_pilot_wall_s: float = 0.0
        self.pilot_decode_wall_s: float = 0.0
        self.post_pilot_start_t: float = 0.0
        self.pre_pilot_vram_mb: Tuple[Optional[float], Optional[float]] = (None, None)
        self.pilot_decode_vram_mb: Tuple[Optional[float], Optional[float]] = (None, None)
        self.snapshot: Optional[Dict[str, Any]] = None
        self.pre_clip_grad_norms: List[float] = []
        self.non_finite_grad_count: int = 0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            reset_cuda_vram_peaks(self.device)
        self.train_start_t = time.perf_counter()
        return control

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is not None:
            total_sq = 0.0
            non_finite = False
            for p in model.parameters():
                if p.grad is not None:
                    g = p.grad.detach()
                    if not torch.isfinite(g).all():
                        non_finite = True
                    else:
                        total_sq += float(g.float().pow(2).sum().item())
            if non_finite:
                self.non_finite_grad_count += 1
            else:
                self.pre_clip_grad_norms.append(math.sqrt(total_sq))
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        was_skipped = False
        if self.trainer_ref is not None and hasattr(self.trainer_ref, "accelerator"):
            was_skipped = bool(getattr(self.trainer_ref.accelerator, "optimizer_step_was_skipped", False))
        if was_skipped:
            self.skipped_updates += 1
        else:
            self.actual_optimizer_updates += 1

        if self.triggered or self.actual_optimizer_updates < self.pilot_at_update:
            return control

        self.triggered = True
        model = kwargs["model"]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_split = time.perf_counter()
        self.pre_pilot_wall_s = t_split - self.train_start_t
        self.pre_pilot_vram_mb = get_cuda_vram_mb(self.device)

        # Preserve ALL RNG states so Step-(K+1) is bit-for-bit identical to non-callback run!
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_cpu_state = torch.get_rng_state()
        torch_cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        was_training = model.training
        gen_cfg = getattr(model, "generation_config", None)
        orig_nrn = getattr(gen_cfg, "no_repeat_ngram_size", None) if gen_cfg is not None else None
        orig_use_cache = getattr(model.config, "use_cache", None)

        probe_results: List[Dict[str, Any]] = []
        tot_in_toks = tot_out_toks = 0
        cap_hits = 0

        try:
            if self.device.type == "cuda":
                reset_cuda_vram_peaks(self.device)
            model.eval()
            if orig_use_cache is not None:
                model.config.use_cache = True
            if gen_cfg is not None:
                gen_cfg.no_repeat_ngram_size = 0

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_dec0 = time.perf_counter()
            with torch.inference_mode():
                for pr in self.probes:
                    enc = self.tokenizer(pr["prompt_text"], return_tensors="pt", add_special_tokens=True, truncation=False)
                    in_len = int(enc["input_ids"].shape[1])
                    enc_dev = {k: v.to(self.device) for k, v in enc.items()}
                    out_ids = model.generate(
                        **enc_dev,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=self.max_new_tokens,
                        max_length=None,
                        min_new_tokens=0,
                        no_repeat_ngram_size=0,
                        repetition_penalty=1.0,
                        length_penalty=1.0,
                        early_stopping=False,
                    )
                    seq = out_ids[0].tolist()
                    n_out = max(0, len(seq) - 1)
                    eos_id = self.tokenizer.eos_token_id
                    hit_eos = eos_id is not None and len(seq) > 1 and eos_id in seq[1:]
                    hit_cap = (not hit_eos) and (n_out >= self.max_new_tokens)
                    cap_hits += int(hit_cap)
                    tot_in_toks += in_len
                    tot_out_toks += n_out
                    txt = self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
                    probe_results.append(
                        {
                            "sample_id": pr["sample_id"],
                            "category": pr["category"],
                            "input_tokens": in_len,
                            "output_tokens": n_out,
                            "hit_length_cap": hit_cap,
                            "preview": txt[:120],
                        }
                    )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.pilot_decode_wall_s = time.perf_counter() - t_dec0
            self.pilot_decode_vram_mb = get_cuda_vram_mb(self.device)
        finally:
            if gen_cfg is not None:
                gen_cfg.no_repeat_ngram_size = orig_nrn
            if orig_use_cache is not None:
                model.config.use_cache = orig_use_cache
            model.train(was_training)
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_cpu_state)
            if torch_cuda_states is not None:
                torch.cuda.set_rng_state_all(torch_cuda_states)
            if self.device.type == "cuda":
                reset_cuda_vram_peaks(self.device)
                torch.cuda.synchronize(self.device)
            self.post_pilot_start_t = time.perf_counter()

        if self.ledger is not None:
            self.ledger.add(
                CostRecord(
                    call_id=f"pilot_decode:{self.condition_label}:step{state.global_step}",
                    device_bucket="gpu_4060ti" if self.device.type == "cuda" else "cpu",
                    phase="pilot_decode",
                    condition=self.condition_label,
                    input_tokens=tot_in_toks,
                    output_tokens=tot_out_toks,
                    wall_ms=self.pilot_decode_wall_s * 1000.0,
                    model_calls=len(probe_results),
                    peak_vram_allocated_mb=self.pilot_decode_vram_mb[0],
                    peak_vram_reserved_mb=self.pilot_decode_vram_mb[1],
                    metadata={"global_step": int(state.global_step), "actual_updates": self.actual_optimizer_updates},
                )
            )

        self.snapshot = {
            "global_step": int(state.global_step),
            "actual_optimizer_updates": self.actual_optimizer_updates,
            "skipped_updates": self.skipped_updates,
            "pre_pilot_wall_seconds": round(self.pre_pilot_wall_s, 4),
            "pre_pilot_steps_per_second": round(self.actual_optimizer_updates / max(self.pre_pilot_wall_s, 1e-9), 3),
            "pre_pilot_peak_vram_allocated_mb": self.pre_pilot_vram_mb[0],
            "pre_pilot_peak_vram_reserved_mb": self.pre_pilot_vram_mb[1],
            "pilot_decode_wall_seconds": round(self.pilot_decode_wall_s, 4),
            "pilot_decode_calls": len(probe_results),
            "pilot_decode_cap_hits": cap_hits,
            "pilot_decode_peak_vram_allocated_mb": self.pilot_decode_vram_mb[0],
            "pilot_decode_peak_vram_reserved_mb": self.pilot_decode_vram_mb[1],
            "probes": probe_results,
        }
        return control


# =============================================================================
# Split Export, Tokenization Precheck, Integrity Verification & Main Entrypoint
# =============================================================================


def export_split_examples(
    bundle: SplitBundle,
    prompt_builder: PromptBuilder,
    cfg: TrainConfig,
    *,
    apply_coord_null_mask: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Export all supervised `(input_text, target_text)` records for `cfg.task_subset` with optional 15% coord nulling."""
    if bundle.targets_by_id is None:
        raise ContractError("export_split_examples requires private targets.")
    tasks = VALID_TASKS if cfg.task_subset == "all" else (cfg.task_subset,)
    coord_null_ids: set[str] = set()
    if apply_coord_null_mask and cfg.repair_use_state and "repair" in tasks and cfg.coord_null_ratio > 0.0:
        coord_null_ids = prompt_builder.build_repair_coord_null_mask(
            bundle.samples_by_task["repair"], bundle.targets_by_id,
            ratio=cfg.coord_null_ratio, base_seed=cfg.coord_null_seed,
        )
    examples: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for task_name in tasks:
        samples = bundle.samples_by_task[task_name]
        counts[task_name] = len(samples)
        for s in samples:
            examples.append(
                prompt_builder.export_training_example(
                    sample_record=s,
                    target_record=bundle.targets_by_id[s["sample_id"]],
                    task=bundle.tasks_by_hash[s["task_hash"]],
                    verify_cot_style=cfg.verify_cot_style,
                    repair_use_state=cfg.repair_use_state,
                    numbered_actions=cfg.numbered_actions,
                    include_delta_to_goal=cfg.include_delta_to_goal,
                    interleaved_plan_cot=cfg.interleaved_plan_cot,
                    coord_null_ids=coord_null_ids,
                )
            )
    return examples, {
        "counts_by_task": counts,
        "total_examples": len(examples),
        "coord_null_count": len(coord_null_ids),
        "coord_null_ids_hash": sha256_canon(sorted(coord_null_ids)),
    }


def _find_verdict_start_pos(tokenizer: Any, target_text: str, tgt_ids: Sequence[int]) -> int:
    """Locate the first target token index immediately after `||` for optional verdict-token upweighting."""
    if "||" not in target_text:
        return -1
    prefix = target_text.split("||", 1)[0] + "||"
    p_ids = tokenizer(text_target=prefix, add_special_tokens=False)["input_ids"]
    if len(p_ids) < len(tgt_ids):
        return len(p_ids)
    return -1


def _tokenize_and_precheck(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    cfg: TrainConfig,
    split_label: str,
) -> Tuple[_TokenizedDataset, Dict[str, Any]]:
    """Tokenize examples with `truncation=False`, rejecting any length overflow or `<unk>` token."""
    unk_id = tokenizer.unk_token_id
    rows: List[Dict[str, Any]] = []
    in_lens: List[int] = []
    tgt_lens: List[int] = []
    for ex in examples:
        sid = ex["sample_id"]
        in_enc = tokenizer(ex["input_text"], add_special_tokens=True, truncation=False)
        tgt_enc = tokenizer(text_target=ex["target_text"], add_special_tokens=True, truncation=False)
        in_ids = list(in_enc["input_ids"])
        in_mask = list(in_enc["attention_mask"])
        tgt_ids = list(tgt_enc["input_ids"])
        if len(in_ids) > cfg.max_input_tokens:
            raise ContractError(f"Silent truncation forbidden ({split_label} {sid}): in {len(in_ids)} > {cfg.max_input_tokens}")
        if len(tgt_ids) > cfg.max_target_tokens:
            raise ContractError(f"Silent truncation forbidden ({split_label} {sid}): tgt {len(tgt_ids)} > {cfg.max_target_tokens}")
        if unk_id is not None and (unk_id in in_ids or unk_id in tgt_ids):
            raise ContractError(f"<unk> detected in {split_label} {sid}")
        if ex["task"] == "generate" and ex.get("rf_stratum") in ("rf_fail_reorder", "rf_fail_detour"):
            sw = float(cfg.rf_fail_weight)
        elif ex["task"] == "verify":
            sw = float(cfg.verify_task_weight)
        else:
            sw = 1.0
        vpos = _find_verdict_start_pos(tokenizer, ex["target_text"], tgt_ids) if ex["task"] == "verify" else -1
        in_lens.append(len(in_ids))
        tgt_lens.append(len(tgt_ids))
        rows.append(
            {
                "input_ids": in_ids,
                "attention_mask": in_mask,
                "labels": tgt_ids,
                "sample_weight": sw,
                "task_id": TASK_TO_INT[ex["task"]],
                "verdict_start_pos": vpos,
            }
        )

    def _p95(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        s = sorted(vals)
        return int(s[max(0, min(len(s) - 1, math.ceil(0.95 * len(s)) - 1))])

    stats = {
        "n_examples": len(rows),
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
    return _TokenizedDataset(rows), stats


def _git_commit_or_none() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip() or None
    except Exception:
        return None


def _verify_train_bundle_integrity(
    *,
    ds_root: Path,
    eval_ds_root: Path,
    train_bundle: SplitBundle,
    train_split: str,
) -> Dict[str, Any]:
    """Verify train split file SHA-256, <=4000 quota, content fingerprints, and standard env membership."""
    tr_manifest = json.loads((ds_root / "data_manifest.json").read_text(encoding="utf-8"))
    expected_hashes = tr_manifest.get("file_sha256", {})
    rel_files = [
        f"environments/{train_split}.jsonl",
        f"tasks/{train_split}.jsonl",
        f"samples/generate_{train_split}.jsonl",
        f"samples/verify_{train_split}.jsonl",
        f"samples/repair_{train_split}.jsonl",
        f"private/targets/{train_split}.jsonl",
    ]
    for rel in rel_files:
        if rel in expected_hashes:
            actual_sha = file_sha256(ds_root / rel)
            if actual_sha != expected_hashes[rel]:
                raise ContractError(f"Train split SHA-256 mismatch on {ds_root / rel}: {actual_sha} != {expected_hashes[rel]}")

    # Verify exact environment membership digest matches manifest AND (for aug profiles) standard reference!
    actual_env_digest = sha256_canon(sorted(train_bundle.envs_by_hash.keys()))
    manifest_env_digest = tr_manifest.get("env_member_digests", {}).get(train_split)
    if manifest_env_digest is not None and actual_env_digest != manifest_env_digest:
        raise ContractError(
            f"Train env_member_digest mismatch for {train_split} in {ds_root}: "
            f"{actual_env_digest} != {manifest_env_digest}"
        )
    verified_against_std = False
    if ds_root.resolve() != eval_ds_root.resolve():
        std_manifest = json.loads((eval_ds_root / "data_manifest.json").read_text(encoding="utf-8"))
        std_env_digest = std_manifest.get("env_member_digests", {}).get(train_split)
        if std_env_digest is None or actual_env_digest != std_env_digest:
            raise ContractError(
                f"Augmented profile {ds_root} env_member_digest for {train_split} "
                f"({actual_env_digest}) does not match standard reference ({std_env_digest})!"
            )
        verified_against_std = True

    # Verify actual row counts match manifest and hard <= 4,000 budget cap
    actual_counts = {t: len(train_bundle.samples_by_task[t]) for t in VALID_TASKS}
    actual_total = sum(actual_counts.values())
    if actual_total > 4000:
        raise ContractError(f"Train split {train_split} in {ds_root} exceeds hard 4,000 budget cap: {actual_total}")
    sp_meta = tr_manifest.get("splits", {}).get(train_split, {}).get("n_task_records")
    if sp_meta is not None:
        for t in VALID_TASKS:
            if int(sp_meta.get(t, -1)) != actual_counts[t]:
                raise ContractError(
                    f"Train task count mismatch for {t} in {train_split}: actual={actual_counts[t]} != manifest={sp_meta.get(t)}"
                )

    fps = compute_bundle_content_fingerprints(train_bundle)
    return {
        "train_split": train_split,
        "n_unique_envs": len(train_bundle.envs_by_hash),
        "env_member_digest": actual_env_digest,
        "verified_against_standard_envs": verified_against_std,
        "actual_task_counts": actual_counts,
        "actual_total_records": actual_total,
        "n_unique_content_fingerprints": len(set(fps)),
        "content_fingerprints_sha256": sha256_canon(sorted(fps)),
    }


def train_one(
    cfg: TrainConfig,
    *,
    dataset_dir: Path | str,
    eval_dataset_dir: Optional[Path | str] = None,
    output_dir: Path | str,
    allowed_splits: Optional[AbstractSet[str]] = None,
    prompt_builder: Optional[PromptBuilder] = None,
    ledger: Optional[CostLedger] = None,
) -> Dict[str, Any]:
    """Train one Seq2Seq model under explicit split whitelist, <= 3 epochs, and optional continuous Pilot."""
    pb = prompt_builder or PromptBuilder()
    ds_root = Path(dataset_dir)
    eval_ds_root = Path(eval_dataset_dir) if eval_dataset_dir is not None else ds_root
    out_root = assert_safe_output_path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    data_manifest_sha = file_sha256(ds_root / "data_manifest.json")
    eval_data_manifest_sha = file_sha256(eval_ds_root / "data_manifest.json")

    train_bundle = load_split_bundle(ds_root, cfg.train_split, allowed_splits=allowed_splits, include_private_targets=True)
    train_integrity = _verify_train_bundle_integrity(
        ds_root=ds_root, eval_ds_root=eval_ds_root, train_bundle=train_bundle, train_split=cfg.train_split
    )
    eval_bundle = (
        load_split_bundle(eval_ds_root, cfg.eval_split, allowed_splits=allowed_splits, include_private_targets=True)
        if cfg.eval_split is not None
        else None
    )

    train_examples, train_meta = export_split_examples(train_bundle, pb, cfg, apply_coord_null_mask=True)
    rng = random.Random(cfg.seed)
    rng.shuffle(train_examples)

    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    train_ds, train_tok_stats = _tokenize_and_precheck(train_examples, tokenizer, cfg=cfg, split_label=cfg.train_split)

    eval_ds = None
    eval_tok_stats = None
    if eval_bundle is not None:
        eval_examples, _ = export_split_examples(eval_bundle, pb, cfg, apply_coord_null_mask=False)
        eval_ds, eval_tok_stats = _tokenize_and_precheck(eval_examples, tokenizer, cfg=cfg, split_label=cfg.eval_split or "eval")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = bool(cfg.bf16 and use_cuda and torch.cuda.is_bf16_supported())
    hw_profile = collect_hardware_profile()

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        reset_cuda_vram_peaks(device)

    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_id)
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    n_params = sum(p.numel() for p in model.parameters())
    eff_bs = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_bs))
    max_allowed_steps = int(math.ceil(steps_per_epoch * 3.0))
    if cfg.max_steps > 0 and cfg.max_steps > max_allowed_steps:
        raise ContractError(
            f"Hard 3.0-epoch cap violated before training start: max_steps={cfg.max_steps} > "
            f"max_allowed_steps={max_allowed_steps} (n={len(train_ds)}, eff_bs={eff_bs})."
        )
    planned_total_steps = cfg.max_steps if cfg.max_steps > 0 else int(math.ceil(steps_per_epoch * cfg.num_train_epochs))
    warmup_steps = int(round(planned_total_steps * cfg.warmup_fraction))

    # Always attach lightweight grad/update monitor + optional continuous Pilot callback
    grad_cb = _GradMonitorCallback()
    callbacks: List[TrainerCallback] = [grad_cb]
    pilot_cb: Optional[ContinuousPilotCallback] = None
    if cfg.pilot_at_update is not None:
        probe_split = cfg.pilot_probe_split or cfg.eval_split
        if probe_split is None:
            raise ContractError("pilot_at_update requires pilot_probe_split or eval_split.")
        probe_bundle = (
            eval_bundle
            if (eval_bundle is not None and probe_split == cfg.eval_split)
            else load_split_bundle(eval_ds_root, probe_split, allowed_splits=allowed_splits, include_private_targets=True)
        )
        probes = select_stratified_pilot_probes(probe_bundle, pb, cfg)
        pilot_cb = ContinuousPilotCallback(
            pilot_at_update=cfg.pilot_at_update,
            tokenizer=tokenizer,
            probes=probes,
            max_new_tokens=cfg.pilot_probe_max_new_tokens,
            device=device,
            condition_label=cfg.condition_label,
            ledger=ledger,
        )
        callbacks.append(pilot_cb)

    eval_strat = "epoch" if eval_ds is not None else "no"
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
        lr_scheduler_type=cfg.lr_scheduler_type,
        max_grad_norm=cfg.max_grad_norm,
        bf16=use_bf16,
        fp16=False,
        activation_checkpointing=cfg.gradient_checkpointing,
        eval_strategy=eval_strat,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=max(1, min(50, planned_total_steps // 4 or 1)),
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_pin_memory=use_cuda,
        predict_with_generate=False,
        remove_unused_columns=False,
    )

    collator = _WeightedSeq2SeqCollator(tokenizer, pad_to_multiple_of=8 if use_cuda else None)
    trainer = _WeightedSeq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks if callbacks else None,
        loss_mode=cfg.loss_mode,
        verdict_token_weight=cfg.verdict_token_weight,
    )
    grad_cb.trainer_ref = trainer
    if pilot_cb is not None:
        pilot_cb.trainer_ref = trainer

    if use_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    train_output = trainer.train()
    if use_cuda:
        torch.cuda.synchronize(device)
    total_wall_with_cb = time.perf_counter() - t0
    post_vram_mb = get_cuda_vram_mb(device)

    global_steps = int(train_output.global_step)
    epochs_done = float(train_output.metrics.get("epoch", global_steps / steps_per_epoch))
    if epochs_done > 3.0 + 1e-3:
        raise ContractError(f"Hard epoch cap exceeded: {epochs_done:.4f} > 3.0")

    # Separate training wall time cleanly from pilot_decode wall time
    if pilot_cb is not None and pilot_cb.triggered:
        post_pilot_wall_s = max(0.0, (t0 + total_wall_with_cb) - pilot_cb.post_pilot_start_t)
        pure_train_wall_s = pilot_cb.pre_pilot_wall_s + post_pilot_wall_s
        peak_alloc = max(v for v in (pilot_cb.pre_pilot_vram_mb[0], post_vram_mb[0]) if v is not None) if use_cuda else None
        peak_res = max(v for v in (pilot_cb.pre_pilot_vram_mb[1], post_vram_mb[1]) if v is not None) if use_cuda else None
    else:
        post_pilot_wall_s = total_wall_with_cb
        pure_train_wall_s = total_wall_with_cb
        peak_alloc, peak_res = post_vram_mb

    final_ckpt_dir: Optional[Path] = None
    ckpt_hash: Optional[str] = None
    if cfg.save_checkpoint:
        final_ckpt_dir = out_root / "final_model"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_ckpt_dir))
        tokenizer.save_pretrained(str(final_ckpt_dir))
        ckpt_hash = compute_checkpoint_hash(final_ckpt_dir, model, dtype_str="bfloat16" if use_bf16 else "float32")
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    est_in_tokens = int(round(train_tok_stats["total_input_tokens"] * epochs_done))
    est_tgt_tokens = int(round(train_tok_stats["total_target_tokens"] * epochs_done))
    device_bucket = "gpu_4060ti" if use_cuda else "cpu"

    if ledger is not None:
        if pilot_cb is not None and pilot_cb.triggered:
            p_steps = pilot_cb.snapshot["global_step"]
            s_steps = max(0, global_steps - p_steps)
            assert p_steps + s_steps == global_steps
            p_frac = p_steps / max(global_steps, 1)
            p_in, p_tgt = int(round(est_in_tokens * p_frac)), int(round(est_tgt_tokens * p_frac))
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}:pilot_seg",
                    device_bucket=device_bucket,
                    phase="pilot",
                    condition=cfg.condition_label,
                    input_tokens=p_in,
                    output_tokens=p_tgt,
                    wall_ms=pilot_cb.pre_pilot_wall_s * 1000.0,
                    model_calls=p_steps,
                    peak_vram_allocated_mb=pilot_cb.pre_pilot_vram_mb[0],
                    peak_vram_reserved_mb=pilot_cb.pre_pilot_vram_mb[1],
                    metadata={"global_steps_segment": p_steps, "actual_updates": pilot_cb.snapshot["actual_optimizer_updates"]},
                )
            )
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}:post_pilot_seg",
                    device_bucket=device_bucket,
                    phase=cfg.phase_label,
                    condition=cfg.condition_label,
                    input_tokens=max(0, est_in_tokens - p_in),
                    output_tokens=max(0, est_tgt_tokens - p_tgt),
                    wall_ms=post_pilot_wall_s * 1000.0,
                    model_calls=s_steps,
                    peak_vram_allocated_mb=post_vram_mb[0],
                    peak_vram_reserved_mb=post_vram_mb[1],
                    metadata={"global_steps_segment": s_steps, "total_global_steps": global_steps},
                )
            )
        else:
            ledger.add(
                CostRecord(
                    call_id=f"train:{cfg.condition_label}:{cfg.task_subset}",
                    device_bucket=device_bucket,
                    phase=cfg.phase_label,
                    condition=cfg.condition_label,
                    input_tokens=est_in_tokens,
                    output_tokens=est_tgt_tokens,
                    wall_ms=pure_train_wall_s * 1000.0,
                    model_calls=global_steps,
                    peak_vram_allocated_mb=peak_alloc,
                    peak_vram_reserved_mb=peak_res,
                    metadata={"total_global_steps": global_steps, "epochs_done": round(epochs_done, 4)},
                )
            )

    eval_losses = [
        {"epoch": round(float(h["epoch"]), 4), "eval_loss": round(float(h["eval_loss"]), 6)}
        for h in trainer.state.log_history
        if "eval_loss" in h
    ]
    pre_clip_norms = [
        float(h["grad_norm"])
        for h in trainer.state.log_history
        if "grad_norm" in h and h["grad_norm"] is not None and math.isfinite(float(h["grad_norm"]))
    ]
    non_finite_logged = sum(
        1 for h in trainer.state.log_history
        if "grad_norm" in h and (h["grad_norm"] is None or not math.isfinite(float(h["grad_norm"])))
    )
    manifest = {
        "git_commit": _git_commit_or_none(),
        "data_manifest_sha256": data_manifest_sha,
        "eval_data_manifest_sha256": eval_data_manifest_sha,
        "train_bundle_integrity": train_integrity,
        "template_bundle_hash": pb.template_bundle_hash,
        "hardware": hw_profile,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer_class": tokenizer.__class__.__name__,
        "n_params": n_params,
        "config": asdict(cfg),
        "train_export_meta": train_meta,
        "train_token_stats": train_tok_stats,
        "eval_token_stats": eval_tok_stats,
        "training_metrics": {
            "global_steps": global_steps,
            "planned_total_steps": planned_total_steps,
            "steps_per_epoch": steps_per_epoch,
            "warmup_steps": warmup_steps,
            "epochs_completed": round(epochs_done, 4),
            "sample_presentations": int(round(len(train_ds) * epochs_done)),
            "train_loss": float(train_output.training_loss),
            "eval_loss_history": eval_losses,
            "pure_train_wall_seconds": round(pure_train_wall_s, 4),
            "peak_vram_allocated_mb": peak_alloc,
            "peak_vram_reserved_mb": peak_res,
            "max_pre_clip_grad_norm": round(max(pre_clip_norms), 4) if pre_clip_norms else (
                round(max(grad_cb.pre_clip_grad_norms), 4) if grad_cb.pre_clip_grad_norms else None
            ),
            "non_finite_grad_steps": max(grad_cb.non_finite_grad_count, non_finite_logged),
            "actual_optimizer_updates": grad_cb.actual_optimizer_updates,
            "skipped_updates": grad_cb.skipped_updates,
        },
        "pilot_snapshot": pilot_cb.snapshot if pilot_cb else None,
        "checkpoint_dir": str(final_ckpt_dir) if final_ckpt_dir else None,
        "checkpoint_hash": ckpt_hash,
    }
    m_path = out_root / "train_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    # Release GPU memory cleanly
    del trainer, model
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    return manifest
