"""HuggingFace Seq2Seq implementation of `ModelRunner` for Flan-T5 and BART (v2.2).

Supports:
- Both shared `multitask` checkpoints and 3-head `per_task` checkpoints (`M0`/`M1`).
- Native `bf16` inference on RTX 4060 Ti 8GB (practice & formal tracks) with exact CUDA-synchronized
  latency, `input_tokens`, `output_tokens`, `finish_reason` ('eos' vs 'length'), and
  separate peak allocated/reserved VRAM tracking.
- Non-silent input length precheck (never truncates silently).
- Zero-retrain constrained decoding toggling (`with_constrained_decoding(...)`) sharing
  loaded GPU weights while updating `config_hash` to protect `InitialGenCache`.
- Zero access to `p6_core.executor.execute` (100% safe inside `forbid_online_executor()`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from p6_core.errors import ContractError
from p6_core.hashing import file_sha256, sha256_canon
from p6_core.types import Feedback, ModelCallResult, TaskView, VALID_TASKS
from .constrained import build_logits_processors
from .pipeline import ModelRunner
from .prompt_builder import RenderedPrompt


@dataclass(frozen=True)
class DecodingConfig:
    """Frozen deterministic generation configuration hashed into `config_hash`."""

    do_sample: bool = False
    num_beams: int = 1
    max_input_tokens: int = 384
    max_new_tokens_generate: int = 32
    max_new_tokens_verify_direct: int = 32
    max_new_tokens_verify_stcot: int = 128
    max_new_tokens_repair: int = 32
    constrained_decoding: bool = False
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.do_sample:
            raise ContractError("v2.2 protocol requires deterministic decoding (do_sample=False).")
        if self.num_beams < 1:
            raise ContractError(f"num_beams must be >= 1, got {self.num_beams}")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ContractError(f"Unsupported dtype {self.dtype!r}")

    def torch_dtype(self) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.dtype]

    def config_hash(self) -> str:
        return sha256_canon(asdict(self))


def get_cuda_vram_mb(device: torch.device) -> Tuple[Optional[float], Optional[float]]:
    """Return `(peak_allocated_mb, peak_reserved_mb)` on CUDA, or `(None, None)` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    return round(alloc, 2), round(res, 2)


def reset_cuda_vram_peaks(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def compute_checkpoint_hash(
    source: str | Path,
    model: Any,
    *,
    dtype_str: str,
) -> str:
    """Compute a deterministic 64-hex SHA-256 fingerprint for a local or Hub checkpoint."""
    p = Path(source)
    if p.is_dir():
        file_hashes: Dict[str, str] = {}
        for fname in (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
        ):
            fpath = p / fname
            if fpath.is_file():
                file_hashes[fname] = file_sha256(fpath)
        if file_hashes:
            return sha256_canon({"local_files": file_hashes, "dtype": dtype_str})

    n_params = sum(param.numel() for param in model.parameters())
    return sha256_canon(
        {
            "source": str(source),
            "model_type": getattr(model.config, "model_type", None),
            "commit_hash": getattr(model.config, "_commit_hash", None),
            "n_params": n_params,
            "dtype": dtype_str,
        }
    )


def _load_seq2seq_model(
    source: str | Path,
    *,
    torch_dtype: torch.dtype,
    device: torch.device,
) -> Any:
    """Load Seq2Seq model cleanly under transformers 5.x (`dtype=...` with fallback)."""
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(source), dtype=torch_dtype)
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(source), torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    return model


def _resolve_forced_bos_token_id(model: Any) -> Optional[int]:
    gen_cfg = getattr(model, "generation_config", None)
    fbos = getattr(gen_cfg, "forced_bos_token_id", None) if gen_cfg is not None else None
    if fbos is None:
        fbos = getattr(model.config, "forced_bos_token_id", None)
    return None if fbos is None else int(fbos)


class HFModelRunner(ModelRunner):
    """Concrete `ModelRunner` wrapping one shared or three per-task HuggingFace Seq2Seq models."""

    def __init__(
        self,
        *,
        model_id: str,
        tokenizer: Any,
        models_by_task: Mapping[str, Any],
        checkpoint_hash: str,
        decoding: DecodingConfig,
        device: torch.device,
    ) -> None:
        missing = [t for t in VALID_TASKS if t not in models_by_task]
        if missing:
            raise ContractError(f"HFModelRunner missing task models for: {missing}")
        self._model_id = str(model_id)
        self.tokenizer = tokenizer
        self.models_by_task: Dict[str, Any] = dict(models_by_task)
        self._checkpoint_hash = str(checkpoint_hash)
        self.decoding = decoding
        self._config_hash = decoding.config_hash()
        self.device = device
        self._forced_bos_by_task: Dict[str, Optional[int]] = {
            t: _resolve_forced_bos_token_id(m) for t, m in self.models_by_task.items()
        }

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        base_model_id: Optional[str] = None,
        decoding: Optional[DecodingConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> "HFModelRunner":
        """Load one shared checkpoint (multitask or zero-shot) for all three tasks."""
        dec = decoding or DecodingConfig()
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        eff_dtype = torch.float32 if dev.type == "cpu" and dec.dtype != "float32" else dec.torch_dtype()
        tok = AutoTokenizer.from_pretrained(str(source))
        model = _load_seq2seq_model(source, torch_dtype=eff_dtype, device=dev)
        ckpt_hash = compute_checkpoint_hash(source, model, dtype_str=dec.dtype)
        return cls(
            model_id=base_model_id or str(source),
            tokenizer=tok,
            models_by_task={t: model for t in VALID_TASKS},
            checkpoint_hash=ckpt_hash,
            decoding=dec,
            device=dev,
        )

    @classmethod
    def from_task_checkpoints(
        cls,
        checkpoints_by_task: Mapping[str, str | Path],
        *,
        base_model_id: str,
        decoding: Optional[DecodingConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> "HFModelRunner":
        """Load three separate task-specific checkpoints (`per_task` regime: M0 / M1)."""
        missing = [t for t in VALID_TASKS if t not in checkpoints_by_task]
        if missing:
            raise ContractError(f"from_task_checkpoints missing tasks: {missing}")
        dec = decoding or DecodingConfig()
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        eff_dtype = torch.float32 if dev.type == "cpu" and dec.dtype != "float32" else dec.torch_dtype()

        tok = AutoTokenizer.from_pretrained(str(checkpoints_by_task["generate"]))
        models: Dict[str, Any] = {}
        per_hashes: Dict[str, str] = {}
        loaded_cache: Dict[str, Tuple[Any, str]] = {}
        for task_name in VALID_TASKS:
            src_str = str(checkpoints_by_task[task_name])
            if src_str in loaded_cache:
                m, h = loaded_cache[src_str]
            else:
                m = _load_seq2seq_model(src_str, torch_dtype=eff_dtype, device=dev)
                h = compute_checkpoint_hash(src_str, m, dtype_str=dec.dtype)
                loaded_cache[src_str] = (m, h)
            models[task_name] = m
            per_hashes[task_name] = h

        combined_hash = sha256_canon({"per_task_checkpoints": per_hashes})
        return cls(
            model_id=base_model_id,
            tokenizer=tok,
            models_by_task=models,
            checkpoint_hash=combined_hash,
            decoding=dec,
            device=dev,
        )

    def with_decoding(self, decoding: DecodingConfig) -> "HFModelRunner":
        """Return a zero-reload view sharing loaded GPU models under a new DecodingConfig."""
        return HFModelRunner(
            model_id=self._model_id,
            tokenizer=self.tokenizer,
            models_by_task=self.models_by_task,
            checkpoint_hash=self._checkpoint_hash,
            decoding=decoding,
            device=self.device,
        )

    def with_constrained_decoding(self, enabled: bool) -> "HFModelRunner":
        """Toggle constrained decoding zero-retrain while updating `config_hash`."""
        d = asdict(self.decoding)
        d["constrained_decoding"] = bool(enabled)
        return self.with_decoding(DecodingConfig(**d))

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return self._checkpoint_hash

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def _invoke(
        self,
        *,
        task_name: str,
        prompt: RenderedPrompt,
        request_id: str,
        max_new_tokens: int,
        candidate_length: Optional[int] = None,
        cot_style: Optional[str] = None,
        logits_processor_override: Optional[Any] = None,
    ) -> ModelCallResult:
        model = self.models_by_task[task_name]
        enc = self.tokenizer(
            prompt.text,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=False,
        )
        input_tokens = int(enc["input_ids"].shape[1])
        if input_tokens > self.decoding.max_input_tokens:
            raise ContractError(
                f"Silent truncation forbidden: {task_name} prompt for {request_id} has "
                f"{input_tokens} tokens > max_input_tokens={self.decoding.max_input_tokens}."
            )

        gen_kwargs: Dict[str, Any] = {
            "do_sample": False,
            "num_beams": self.decoding.num_beams,
            "max_new_tokens": int(max_new_tokens),
            "max_length": None,
            "min_new_tokens": 0,
            "no_repeat_ngram_size": 0,
            "repetition_penalty": 1.0,
            "length_penalty": 1.0,
            "early_stopping": self.decoding.num_beams > 1,
        }
        if logits_processor_override is not None:
            gen_kwargs["logits_processor"] = logits_processor_override
        elif self.decoding.constrained_decoding:
            gen_kwargs["logits_processor"] = build_logits_processors(
                task=task_name,
                tokenizer=self.tokenizer,
                candidate_length=candidate_length,
                cot_style=cot_style,
                max_new_tokens=int(max_new_tokens),
                max_actions=int(max_new_tokens),
                forced_bos_token_id=self._forced_bos_by_task[task_name],
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        try:
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                out_ids = model.generate(**enc, **gen_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except torch.cuda.OutOfMemoryError:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ModelCallResult(
                request_id=request_id,
                status="error",
                raw_text=None,
                error_code="oom",
                finish_reason="error",
                input_tokens=input_tokens,
                output_tokens=None,
                latency_ms=latency_ms,
                model_id=self._model_id,
                checkpoint_hash=self._checkpoint_hash,
                config_hash=self._config_hash,
                prompt_hash=prompt.prompt_hash,
            )
        except Exception as exc:  # pragma: no cover - defensive runtime isolation
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ModelCallResult(
                request_id=request_id,
                status="error",
                raw_text=None,
                error_code=f"runtime_error:{type(exc).__name__}",
                finish_reason="error",
                input_tokens=input_tokens,
                output_tokens=None,
                latency_ms=latency_ms,
                model_id=self._model_id,
                checkpoint_hash=self._checkpoint_hash,
                config_hash=self._config_hash,
                prompt_hash=prompt.prompt_hash,
            )

        seq = out_ids[0].tolist()
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        fbos_id = self._forced_bos_by_task[task_name]

        # Strip initial decoder_start_token_id (index 0) and optional forced BOS (index 1)
        start_idx = 1
        if fbos_id is not None and len(seq) > 1 and seq[1] == fbos_id:
            start_idx = 2
        gen_tail = [t for t in seq[start_idx:] if pad_id is None or t != pad_id]
        hit_eos = eos_id is not None and eos_id in gen_tail
        finish_reason = "eos" if hit_eos else "length"
        output_tokens = len(gen_tail)
        raw_text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)

        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw_text,
            error_code=None,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model_id=self._model_id,
            checkpoint_hash=self._checkpoint_hash,
            config_hash=self._config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def generate_plan(
        self,
        task: TaskView,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        del task, sample_id
        return self._invoke(
            task_name="generate",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=self.decoding.max_new_tokens_generate,
        )

    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        del task, sample_id
        cot_style = prompt.options.get("cot_style")
        max_new = (
            self.decoding.max_new_tokens_verify_direct
            if cot_style is None
            else self.decoding.max_new_tokens_verify_stcot
        )
        return self._invoke(
            task_name="verify",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=max_new,
            candidate_length=len(candidate_actions),
            cot_style=cot_style,
        )

    def repair_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        del task, candidate_actions, feedback, sample_id
        return self._invoke(
            task_name="repair",
            prompt=prompt,
            request_id=request_id,
            max_new_tokens=self.decoding.max_new_tokens_repair,
        )

    def release_cuda_memory(self) -> None:
        """Move loaded models off GPU and clear CUDA cache between runs."""
        seen = set()
        for m in self.models_by_task.values():
            if id(m) not in seen:
                seen.add(id(m))
                m.to("cpu")
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
