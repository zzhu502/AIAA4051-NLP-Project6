"""Shared offline fixtures and builders for the V3 regression test suite."""

from __future__ import annotations

import functools
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import torch
from transformers import (
    AutoTokenizer,
    BartConfig,
    BartForConditionalGeneration,
    T5Config,
    T5ForConditionalGeneration,
)

from v3.data import RawTask
from v3.grid import (
    TaskView,
    classify_rf_stratum,
    compute_d4_canonical_env_hash,
    compute_raw_env_hash,
    file_sha256,
    shortest_path,
)

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_EXEC = ROOT / ".cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py"
BACKBONES = ("google-t5/t5-base", "google/flan-t5-base", "facebook/bart-base")


@functools.lru_cache(maxsize=1)
def load_v3_cfg() -> Dict[str, Any]:
    return json.loads((ROOT / "configs/v3.json").read_text(encoding="utf-8"))


_TOK_CACHE: Dict[str, Any] = {}
_TOK_SKIP_REASON: Dict[str, str] = {}


def cached_tokenizer(model_id: str) -> Any:
    if model_id in _TOK_CACHE:
        return _TOK_CACHE[model_id]
    if model_id in _TOK_SKIP_REASON:
        pytest.skip(_TOK_SKIP_REASON[model_id])
    rev = load_v3_cfg()["pinned_revisions"].get(model_id)
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, revision=rev)
    except OSError:
        try:
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=False, revision=rev)
        except Exception as exc:
            reason = f"Tokenizer {model_id}@{rev} unavailable without local HF cache or network ({type(exc).__name__})"
            _TOK_SKIP_REASON[model_id] = reason
            pytest.skip(reason)
    _TOK_CACHE[model_id] = tok
    return tok


def sample_task6() -> TaskView:
    cells = (
        (0, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 0, 0, 0),
    )
    return TaskView(6, 6, cells, start=(0, 0), goal=(3, 3))


def sample_task7() -> TaskView:
    obs = {(1, 1), (3, 4), (5, 2)}
    cells = tuple(tuple(1 if (r, c) in obs else 0 for c in range(7)) for r in range(7))
    return TaskView(7, 7, cells, start=(0, 0), goal=(6, 6))


def tiny_t5(tok: Any) -> T5ForConditionalGeneration:
    cfg = T5Config(
        vocab_size=max(len(tok), 32128),
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        decoder_start_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    return T5ForConditionalGeneration(cfg)


def tiny_bart(tok: Any) -> BartForConditionalGeneration:
    cfg = BartConfig(
        vocab_size=len(tok),
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        decoder_start_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        forced_bos_token_id=tok.bos_token_id,
        no_repeat_ngram_size=3,
    )
    return BartForConditionalGeneration(cfg)


def make_fake_ckpt(
    runs_dir: Path,
    name: str,
    model_id: str,
    stage: str,
    temp: float = 1.1,
    *,
    kind: str = "verifier",
    cell_lambda: float = 1.0,
    arch: str = "grounded_survival",
) -> Tuple[str, str, str]:
    """Create a tiny valid checkpoint + calibration file for freeze-manifest tests."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_p = run_dir / "checkpoint.pt"
    if kind == "planner":
        exp_d: Dict[str, Any] = {"resolved_model_id": model_id, "stage": stage, "repr_mode": "alpha_unary"}
        sd_d = {"base.shared.weight": torch.zeros(1)}
    else:
        exp_d = {
            "resolved_model_id": model_id,
            "stage": stage,
            "arch": arch,
            "gru_dim": 192,
            "use_2d_pos": True,
            "allow_swap_aug": False,
            "end_lambda": 0.5,
            "twin_lambda": 0.0,
            "cell_lambda": cell_lambda,
        }
        sd_d = {"log_temperature": torch.zeros(1), "step_head.weight": torch.zeros(1)}
    torch.save(
        {
            "exp": exp_d,
            "state_dict": sd_d,
            "provenance": {"dataset_manifest_sha256": "ds1", "n_train": 920, "train_d4_hashes": ["h0", "h1"]},
        },
        ck_p,
    )
    cal_p = run_dir / "calibrated_verifier.json"
    cal_p.write_text(
        json.dumps({"verifier_dir": str(run_dir.resolve()), "temperature": temp, "calibrated": True}),
        encoding="utf-8",
    )
    return str(run_dir), str(cal_p), file_sha256(ck_p)


def make_d4_pool(
    n_groups: int,
    seed_base: int,
    tasks_per_g: int = 8,
    obs_lo: int = 1,
    obs_hi: int = 5,
) -> Dict[str, List[RawTask]]:
    """Build synthetic D4-distinct 6x6 task pools for offline split-builder tests."""
    out: Dict[str, List[RawTask]] = {}
    rng = random.Random(seed_base)
    tries = 0
    while len(out) < n_groups and tries < n_groups * 100:
        tries += 1
        n_obs = rng.randint(obs_lo, obs_hi)
        pts = rng.sample([(r, c) for r in range(6) for c in range(6)], n_obs)
        cells = tuple(tuple(1 if (r, c) in pts else 0 for c in range(6)) for r in range(6))
        d4 = compute_d4_canonical_env_hash(cells)
        if d4 in out:
            continue
        free = [(r, c) for r in range(6) for c in range(6) if cells[r][c] == 0]
        ts: List[RawTask] = []
        for s in free:
            for g in free:
                if s == g:
                    continue
                tv = TaskView(6, 6, cells, s, g)
                sp = shortest_path(tv)
                if sp is not None and len(sp) >= 3:
                    ts.append(
                        RawTask(
                            task_id=f"{d4[:8]}_{len(ts)}",
                            raw_env_hash=compute_raw_env_hash(cells),
                            canonical_env_hash=d4,
                            task=tv,
                            anchor_actions=tuple(sp),
                            shortest_length=len(sp),
                            obstacle_count=n_obs,
                            rf_stratum=classify_rf_stratum(tv),
                        )
                    )
                    if len(ts) >= tasks_per_g:
                        break
            if len(ts) >= tasks_per_g:
                break
        if len(ts) >= tasks_per_g:
            out[d4] = ts
    return out
