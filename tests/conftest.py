"""Shared offline fixtures for unit & integration tests (zero contact with real dev/test/test_dense)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import WordPiece as WordPieceDecoder
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from p6_core import (
    Coord,
    ModelCallResult,
    RawTaskRecord,
    SplitQuota,
    TaskView,
    compute_env_hash,
    compute_task_hash,
    shortest_path,
)
from p6_models import ModelRunner, RenderedPrompt


def cells_from_obstacles(
    obstacles: Sequence[Coord], height: int = 6, width: int = 6
) -> Tuple[Tuple[int, ...], ...]:
    obs_set = set(obstacles)
    return tuple(
        tuple(1 if (r, c) in obs_set else 0 for c in range(width))
        for r in range(height)
    )


def make_task_view(
    obstacles: Sequence[Coord] = (),
    start: Coord = (0, 0),
    goal: Coord = (2, 2),
    height: int = 6,
    width: int = 6,
) -> TaskView:
    return TaskView(
        height=height,
        width=width,
        cells=cells_from_obstacles(obstacles, height, width),
        start=start,
        goal=goal,
    )


def make_synthetic_pool(
    n_envs: int,
    *,
    seed: int = 12345,
    tasks_per_env: int = 12,
    n_obstacles_range: Tuple[int, int] = (4, 10),
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[RawTaskRecord]]]:
    """Generate deterministic 6x6 environments & RawTaskRecords purely in memory for tests."""
    rng = random.Random(seed)
    envs_by_hash: Dict[str, Dict[str, Any]] = {}
    tasks_by_env: Dict[str, List[RawTaskRecord]] = {}

    attempts = 0
    while len(envs_by_hash) < n_envs and attempts < n_envs * 60:
        attempts += 1
        all_cells = [(r, c) for r in range(6) for c in range(6)]
        k_obs = rng.randint(n_obstacles_range[0], n_obstacles_range[1])
        obs = tuple(sorted(rng.sample(all_cells, k_obs)))
        cells = cells_from_obstacles(obs, 6, 6)
        eh = compute_env_hash(6, 6, cells)
        if eh in envs_by_hash:
            continue

        free = [c for c in all_cells if c not in set(obs)]
        pairs: List[Tuple[Coord, Coord, List[str]]] = []
        rng.shuffle(free)
        for s in free:
            for g in free:
                if s == g:
                    continue
                tv = TaskView(6, 6, cells, s, g)
                sp = shortest_path(tv)
                if sp is not None and 3 <= len(sp) <= 10:
                    pairs.append((s, g, sp))
                if len(pairs) >= tasks_per_env * 3:
                    break
            if len(pairs) >= tasks_per_env * 3:
                break
        if len(pairs) < tasks_per_env:
            continue

        rng.shuffle(pairs)
        selected = pairs[:tasks_per_env]
        env_id = f"syn_env_{len(envs_by_hash) + 1:05d}"
        src_ref = {
            "repo": "unit-test",
            "commit": "0" * 40,
            "source_file": "synthetic_unit_test.json",
            "source_sha256": "0" * 64,
            "source_record_index": len(envs_by_hash),
            "original_split": "synthetic",
        }
        recs: List[RawTaskRecord] = []
        for idx, (s, g, sp) in enumerate(selected):
            th = compute_task_hash(eh, s, g)
            tv = TaskView(6, 6, cells, s, g)
            recs.append(
                RawTaskRecord(
                    env_id=env_id,
                    env_hash=eh,
                    task_id=f"{env_id}_t{idx + 1:04d}",
                    task_hash=th,
                    task=tv,
                    reference_actions=tuple(sp),
                    shortest_length=len(sp),
                    obstacle_count=len(obs),
                    source_refs=(src_ref,),
                )
            )
        envs_by_hash[eh] = {
            "env_id": env_id,
            "env_hash": eh,
            "height": 6,
            "width": 6,
            "cells": [list(row) for row in cells],
            "obstacle_count": len(obs),
            "source_refs": [src_ref],
        }
        tasks_by_env[eh] = recs

    assert len(envs_by_hash) == n_envs, f"Could only generate {len(envs_by_hash)}/{n_envs} synthetic envs"
    return envs_by_hash, tasks_by_env


def write_fake_ppnl_json(
    path: Path,
    envs_by_hash: Mapping[str, Mapping[str, Any]],
    tasks_by_env: Mapping[str, Sequence[RawTaskRecord]],
) -> Path:
    """Serialize synthetic tasks into exact upstream PPNL JSON format (`world` 0/1/2/3, `start`, `goals`)."""
    payload: List[Dict[str, Any]] = []
    for eh, recs in tasks_by_env.items():
        base_cells = envs_by_hash[eh]["cells"]
        for rec in recs:
            world = [list(row) for row in base_cells]
            sr, sc = rec.task.start
            gr, gc = rec.task.goal
            world[sr][sc] = 2
            world[gr][gc] = 3
            payload.append({"world": world, "start": [sr, sc], "goals": [[gr, gc]]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_tiny_wordlevel_tokenizer(
    save_dir: Path,
    *,
    style: str = "t5",
) -> PreTrainedTokenizerFast:
    """Build a tiny deterministic local WordPiece tokenizer with 0 <unk> on any ASCII text."""
    base_words = [
        "<pad>", "</s>", "<unk>", "<s>",
        "up", "down", "left", "right", "jump",
        "valid", "invalid", "step", "reason", "collision", "out_of_bounds",
        "illegal_action", "goal_not_reached", "null", "none",
    ]
    # Add all printable ASCII chars + ## continuations so ANY ASCII prompt/target has 0 <unk>!
    ascii_chars = [chr(c) for c in range(33, 127)]
    for ch in ascii_chars:
        base_words.append(ch)
        base_words.append(f"##{ch}")

    vocab_list: List[str] = []
    seen = set()
    for w in base_words:
        if w not in seen:
            seen.add(w)
            vocab_list.append(w)

    vocab = {w: i for i, w in enumerate(vocab_list)}
    tok = Tokenizer(WordPiece(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.decoder = WordPieceDecoder(prefix="##")

    if style == "bart":
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
        )
    else:
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
        )
    save_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(str(save_dir))
    return fast_tok


def build_tiny_seq2seq_model_dir(
    save_dir: Path,
    *,
    arch: str = "t5",
    seed: int = 42,
) -> Path:
    """Create a tiny random-init T5 or BART checkpoint on disk for fast offline trainer/runner tests."""
    torch.manual_seed(seed)
    tok = build_tiny_wordlevel_tokenizer(save_dir, style=arch)
    vocab_size = len(tok)

    if arch == "bart":
        cfg = BartConfig(
            vocab_size=vocab_size,
            d_model=32,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            max_position_embeddings=512,
            pad_token_id=tok.pad_token_id,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            decoder_start_token_id=tok.eos_token_id,
            forced_bos_token_id=tok.bos_token_id,
            forced_eos_token_id=tok.eos_token_id,
            no_repeat_ngram_size=3,
        )
        model = BartForConditionalGeneration(cfg)
        model.generation_config.no_repeat_ngram_size = 3
        model.generation_config.forced_bos_token_id = tok.bos_token_id
        model.generation_config.forced_eos_token_id = tok.eos_token_id
        model.generation_config.decoder_start_token_id = tok.eos_token_id
    else:
        cfg = T5Config(
            vocab_size=vocab_size,
            d_model=32,
            d_kv=16,
            d_ff=64,
            num_layers=1,
            num_heads=2,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            decoder_start_token_id=tok.pad_token_id,
        )
        model = T5ForConditionalGeneration(cfg)

    model.save_pretrained(str(save_dir))
    return save_dir


class ScriptedMockRunner(ModelRunner):
    """Deterministic in-memory ModelRunner for unit-testing panels, caching, and S/E boundaries."""

    def __init__(
        self,
        *,
        generate_fn: Any = None,
        verify_fn: Any = None,
        repair_fn: Any = None,
        model_id: str = "mock/seq2seq",
        checkpoint_hash: str = "ckpt_mock_0001",
        config_hash: str = "cfg_mock_0001",
    ) -> None:
        self._generate_fn = generate_fn or (lambda prompt, req_id: ("ok", "right down", None))
        self._verify_fn = verify_fn or (lambda prompt, req_id, cand_len, cot_style: ("ok", "valid", None))
        self._repair_fn = repair_fn or (lambda prompt, req_id: ("ok", "down right", None))
        self._model_id = model_id
        self._checkpoint_hash = checkpoint_hash
        self._config_hash = config_hash
        self.call_counts: Dict[str, int] = {"generate": 0, "verify": 0, "repair": 0}
        self.call_history: List[Tuple[str, str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return self._checkpoint_hash

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def _wrap(self, task: str, req_id: str, prompt: RenderedPrompt, out: Tuple[str, Optional[str], Optional[str]]) -> ModelCallResult:
        status, text, err = out
        self.call_counts[task] += 1
        self.call_history.append((task, req_id))
        return ModelCallResult(
            request_id=req_id,
            status=status,
            raw_text=text,
            error_code=err,
            finish_reason="eos" if status == "ok" else "error",
            input_tokens=20,
            output_tokens=5 if text else 0,
            latency_ms=1.5,
            model_id=self._model_id,
            checkpoint_hash=self._checkpoint_hash,
            config_hash=self._config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def generate(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult:
        return self._wrap("generate", request_id, prompt, self._generate_fn(prompt, request_id))

    def verify(
        self,
        prompt: RenderedPrompt,
        *,
        request_id: str,
        candidate_length: int,
        cot_style: Optional[str] = None,
    ) -> ModelCallResult:
        return self._wrap(
            "verify", request_id, prompt, self._verify_fn(prompt, request_id, candidate_length, cot_style)
        )

    def repair(self, prompt: RenderedPrompt, *, request_id: str) -> ModelCallResult:
        return self._wrap("repair", request_id, prompt, self._repair_fn(prompt, request_id))


@pytest.fixture()
def small_dataset_dir(tmp_path: Path) -> Path:
    """Build a tiny, fully valid standard dataset in tmp_path (zero contact with real data)."""
    from p6_core import build_standard_dataset

    envs, tasks = make_synthetic_pool(48, seed=999, tasks_per_env=10)
    quotas = {
        "train": SplitQuota(None, 60, 40, 40, (20, 20, 20, 20), (32, 32, 32, 32), False, False, True),
        "dev": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_id": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_ood": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), True, True, False),
    }
    inner_quota = SplitQuota(6, 6, 2, 2, (1, 1, 1, 1), (2, 2, 2, 2), False, False, False)
    out = tmp_path / "std_data"
    build_standard_dataset(
        envs_by_hash=envs,
        tasks_by_env_hash=tasks,
        output_dir=out,
        dataset_version="unit-test-std",
        base_seed=405106,
        quotas=quotas,
        inner_val_quota=inner_quota,
    )
    return out
