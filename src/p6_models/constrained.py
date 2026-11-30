"""Public-input-only constrained decoding LogitsProcessors for Flan-T5 and BART (v2.2).

Designed for `transformers 5.x` and compatible with both SentencePiece (Flan-T5) and
byte-level BPE (BART) tokenizers without hardcoding token IDs.

Zero-leakage guarantee:
- `ActionSequenceLogitsProcessor`: constrains `generate` / `repair` outputs strictly to
  space-separated canonical actions from `{up, down, left, right}` (handles BART's
  distinct first-word vs space-prefixed continuation tokens automatically).
- `DirectVerdictLogitsProcessor`: constrains direct `verify` outputs via an exact token-ID
  prefix trie over the `3L + 2` legal verdict strings for public `candidate_length = L`.
- `StCotVerdictLogitsProcessor`: leaves the left-hand spatial trace unconstrained so the
  model performs coordinate simulation honestly, then enforces the exact `3L + 2` verdict
  prefix trie once `||` is emitted (with an end-of-budget delimiter guard preventing
  right-hand verdict truncation). Never accesses grid obstacles, goal, or executor.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from p6_core.errors import ContractError
from p6_core.parser import format_verdict
from p6_core.types import VALID_REASONS, VALID_STCOT_STYLES

CANONICAL_ACTIONS: Tuple[str, ...] = ("up", "down", "left", "right")


class _TokenTrie:
    """Compact token-ID prefix trie supporting exact O(|prefix|) next-token lookup."""

    def __init__(self, sequences: Iterable[Sequence[int]]) -> None:
        self._root: Dict[int, Dict[int, Any]] = {}
        self.max_len: int = 0
        for seq in sequences:
            seq_list = list(seq)
            if len(seq_list) > self.max_len:
                self.max_len = len(seq_list)
            node = self._root
            for tid in seq_list:
                node = node.setdefault(int(tid), {})

    def allowed_next(self, prefix: Sequence[int]) -> Set[int]:
        node = self._root
        for tid in prefix:
            nxt = node.get(int(tid))
            if nxt is None:
                return set()
            node = nxt
        return set(node.keys())


def enumerate_legal_verdicts(candidate_length: int) -> List[str]:
    """Enumerate all `3L + 2` syntactically and range-legal verdicts for public length L."""
    if candidate_length < 0:
        raise ContractError(f"candidate_length must be >= 0, got {candidate_length}")
    verdicts: List[str] = [format_verdict(True)]
    action_reasons = tuple(r for r in VALID_REASONS if r != "goal_not_reached")
    for step in range(1, candidate_length + 1):
        for reason in action_reasons:
            verdicts.append(format_verdict(False, step=step, reason=reason))
    verdicts.append(
        format_verdict(False, step=candidate_length + 1, reason="goal_not_reached")
    )
    return verdicts


def _mask_row_inplace(
    scores_row: torch.Tensor,
    allowed_ids: Set[int],
    fallback_eos_id: int,
) -> None:
    """Mask every logit outside `allowed_ids` to -inf (in-place on a 1D vocab tensor)."""
    vocab_size = scores_row.shape[-1]
    valid_ids = [tid for tid in allowed_ids if 0 <= tid < vocab_size]
    if not valid_ids:
        valid_ids = [fallback_eos_id]
    keep = scores_row[valid_ids].clone()
    scores_row.fill_(float("-inf"))
    scores_row[valid_ids] = keep


class _BaseConstrainedProcessor(LogitsProcessor):
    """Shared decoder-prefix & optional forced-BOS handling for Seq2Seq models."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        if tokenizer.eos_token_id is None:
            raise ContractError("Tokenizer must define eos_token_id for constrained decoding.")
        self.eos_token_id: int = int(tokenizer.eos_token_id)
        self.forced_bos_token_id: Optional[int] = (
            None if forced_bos_token_id is None else int(forced_bos_token_id)
        )
        self._initial_prefix_len: Optional[int] = None

    def _extract_content_ids(self, row_ids: Sequence[int]) -> Tuple[List[int], bool]:
        """Return `(content_ids, needs_forced_bos_now)` for one batch row."""
        assert self._initial_prefix_len is not None
        gen_ids = [int(t) for t in row_ids[self._initial_prefix_len :]]
        if self.forced_bos_token_id is not None:
            if not gen_ids:
                return [], True
            if gen_ids[0] == self.forced_bos_token_id:
                return gen_ids[1:], False
        return gen_ids, False


class ActionSequenceLogitsProcessor(_BaseConstrainedProcessor):
    """Constrain generation strictly to space-separated canonical 4-action sequences."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_actions: int = 32,
        allow_empty: bool = False,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        if max_actions < 1:
            raise ContractError(f"max_actions must be >= 1, got {max_actions}")
        self.max_actions = int(max_actions)
        self.allow_empty = bool(allow_empty)

        # Compute exact first-word and space-separated continuation token sequences.
        anchor_ids = tokenizer.encode("up", add_special_tokens=False)
        self.first_seqs: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(tokenizer.encode(act, add_special_tokens=False))
            for act in CANONICAL_ACTIONS
        )
        cont_list: List[Tuple[int, ...]] = []
        for act in CANONICAL_ACTIONS:
            pair_ids = tokenizer.encode(f"up {act}", add_special_tokens=False)
            if len(pair_ids) <= len(anchor_ids) or pair_ids[: len(anchor_ids)] != anchor_ids:
                raise ContractError(
                    f"Tokenizer failed prefix-invariant action split for 'up {act}': {pair_ids}"
                )
            cont_list.append(tuple(pair_ids[len(anchor_ids) :]))
        self.cont_seqs: Tuple[Tuple[int, ...], ...] = tuple(cont_list)

    def _allowed_for_content(self, content_ids: Sequence[int]) -> Set[int]:
        pos = 0
        n_words = 0
        n_toks = len(content_ids)

        while pos < n_toks:
            seqs = self.first_seqs if n_words == 0 else self.cont_seqs
            matched_full = False
            for seq in seqs:
                slen = len(seq)
                if pos + slen <= n_toks and tuple(content_ids[pos : pos + slen]) == seq:
                    pos += slen
                    n_words += 1
                    matched_full = True
                    break
            if matched_full:
                continue

            # Partial prefix of the current action word
            rem = tuple(content_ids[pos:])
            allowed_partial: Set[int] = set()
            for seq in seqs:
                if len(seq) > len(rem) and seq[: len(rem)] == rem:
                    allowed_partial.add(seq[len(rem)])
            return allowed_partial if allowed_partial else {self.eos_token_id}

        # Clean word boundary
        allowed: Set[int] = set()
        if n_words < self.max_actions:
            seqs = self.first_seqs if n_words == 0 else self.cont_seqs
            for seq in seqs:
                allowed.add(seq[0])
        if n_words >= 1 or self.allow_empty:
            allowed.add(self.eos_token_id)
        return allowed

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])

        for row_idx in range(input_ids.shape[0]):
            content_ids, need_bos = self._extract_content_ids(input_ids[row_idx].tolist())
            if need_bos:
                assert self.forced_bos_token_id is not None
                allowed = {self.forced_bos_token_id}
            elif content_ids and content_ids[-1] == self.eos_token_id:
                allowed = {self.eos_token_id}
            else:
                allowed = self._allowed_for_content(content_ids)
            _mask_row_inplace(scores[row_idx], allowed, self.eos_token_id)
        return scores


class DirectVerdictLogitsProcessor(_BaseConstrainedProcessor):
    """Constrain direct verification strictly to the `3L + 2` legal verdict strings."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        candidate_length: int,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        self.candidate_length = int(candidate_length)
        legal_strs = enumerate_legal_verdicts(self.candidate_length)
        seqs = [
            tokenizer.encode(s, add_special_tokens=False) + [self.eos_token_id]
            for s in legal_strs
        ]
        self._trie = _TokenTrie(seqs)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])

        for row_idx in range(input_ids.shape[0]):
            content_ids, need_bos = self._extract_content_ids(input_ids[row_idx].tolist())
            if need_bos:
                assert self.forced_bos_token_id is not None
                allowed = {self.forced_bos_token_id}
            elif content_ids and content_ids[-1] == self.eos_token_id:
                allowed = {self.eos_token_id}
            else:
                allowed = self._trie.allowed_next(content_ids)
            _mask_row_inplace(scores[row_idx], allowed, self.eos_token_id)
        return scores


class StCotVerdictLogitsProcessor(_BaseConstrainedProcessor):
    """Constrain ONLY the post-`||` verdict of ST-CoT without assisting spatial simulation.

    - Left of `||`: model generates coordinates freely (disallowing premature EOS; if the
      remaining decoding budget reaches the verdict safety margin without emitting `||`,
      forces the canonical delimiter so the verdict still parses cleanly).
    - Right of `||`: strictly follows the exact `3L + 2` post-delimiter verdict trie,
      preventing duplicate `||`, syntax errors, unknown reasons, and out-of-range steps.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        candidate_length: int,
        max_new_tokens: int = 128,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        self.candidate_length = int(candidate_length)
        self.max_new_tokens = int(max_new_tokens)

        # Extract exact delimiter & post-delimiter verdict token sequences for this tokenizer.
        probe_prefix = "0,0!"
        probe_with_delim = "0,0! ||"
        p0 = tokenizer.encode(probe_prefix, add_special_tokens=False)
        p1 = tokenizer.encode(probe_with_delim, add_special_tokens=False)
        if len(p1) <= len(p0) or p1[: len(p0)] != p0:
            raise ContractError(
                f"Tokenizer failed prefix-invariant ST-CoT delimiter extraction: {p0} vs {p1}"
            )
        self.delim_ids: Tuple[int, ...] = tuple(p1[len(p0) :])

        legal_strs = enumerate_legal_verdicts(self.candidate_length)
        post_seqs: List[List[int]] = []
        for s in legal_strs:
            full_ids = tokenizer.encode(f"{probe_with_delim} {s}", add_special_tokens=False)
            if len(full_ids) <= len(p1) or full_ids[: len(p1)] != p1:
                raise ContractError(
                    f"Tokenizer failed post-delimiter verdict extraction for {s!r}: {full_ids}"
                )
            post_seqs.append(full_ids[len(p1) :] + [self.eos_token_id])

        self._verdict_trie = _TokenTrie(post_seqs)
        self._delim_end_idx: Dict[int, int] = {}
        self._forced_delim_progress: Dict[int, int] = {}

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])

        for row_idx in range(input_ids.shape[0]):
            row_list = input_ids[row_idx].tolist()
            content_ids, need_bos = self._extract_content_ids(row_list)
            if need_bos:
                assert self.forced_bos_token_id is not None
                _mask_row_inplace(scores[row_idx], {self.forced_bos_token_id}, self.eos_token_id)
                continue

            if content_ids and content_ids[-1] == self.eos_token_id:
                _mask_row_inplace(scores[row_idx], {self.eos_token_id}, self.eos_token_id)
                continue

            # Detect first appearance of `||` in generated content tokens.
            if row_idx not in self._delim_end_idx:
                decoded = self.tokenizer.decode(content_ids, skip_special_tokens=True)
                if "||" in decoded:
                    self._delim_end_idx[row_idx] = len(content_ids)

            if row_idx in self._delim_end_idx:
                verdict_prefix = content_ids[self._delim_end_idx[row_idx] :]
                allowed = self._verdict_trie.allowed_next(verdict_prefix)
                _mask_row_inplace(scores[row_idx], allowed, self.eos_token_id)
                continue

            # Still in left-hand trace phase:
            # 1. If already inside forced delimiter emission, finish emitting delim_ids.
            if row_idx in self._forced_delim_progress:
                step_d = self._forced_delim_progress[row_idx]
                next_tid = self.delim_ids[step_d]
                self._forced_delim_progress[row_idx] = step_d + 1
                if step_d + 1 >= len(self.delim_ids):
                    self._forced_delim_progress.pop(row_idx, None)
                _mask_row_inplace(scores[row_idx], {next_tid}, self.eos_token_id)
                continue

            # 2. Check safety margin so the right-hand verdict is never truncated.
            gen_steps_so_far = len(row_list) - self._initial_prefix_len
            remaining_steps = self.max_new_tokens - gen_steps_so_far
            reserve_needed = self._verdict_trie.max_len + len(self.delim_ids)
            if remaining_steps <= reserve_needed:
                next_tid = self.delim_ids[0]
                if len(self.delim_ids) > 1:
                    self._forced_delim_progress[row_idx] = 1
                _mask_row_inplace(scores[row_idx], {next_tid}, self.eos_token_id)
                continue

            # 3. Free coordinate simulation; only block premature EOS before `||`.
            scores[row_idx, self.eos_token_id] = float("-inf")
        return scores


def build_logits_processors(
    *,
    task: str,
    tokenizer: Any,
    candidate_length: Optional[int] = None,
    cot_style: Optional[str] = None,
    max_new_tokens: int = 128,
    max_actions: int = 32,
    forced_bos_token_id: Optional[int] = None,
) -> LogitsProcessorList:
    """Build a fresh per-call `LogitsProcessorList` for a generate/verify/repair invocation."""
    if task in ("generate", "repair"):
        return LogitsProcessorList(
            [
                ActionSequenceLogitsProcessor(
                    tokenizer,
                    max_actions=max_actions,
                    allow_empty=False,
                    forced_bos_token_id=forced_bos_token_id,
                )
            ]
        )
    if task == "verify":
        if candidate_length is None:
            raise ContractError("verify constrained decoding requires candidate_length.")
        if cot_style is None:
            return LogitsProcessorList(
                [
                    DirectVerdictLogitsProcessor(
                        tokenizer,
                        candidate_length=candidate_length,
                        forced_bos_token_id=forced_bos_token_id,
                    )
                ]
            )
        if cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Unsupported cot_style: {cot_style!r}")
        return LogitsProcessorList(
            [
                StCotVerdictLogitsProcessor(
                    tokenizer,
                    candidate_length=candidate_length,
                    max_new_tokens=max_new_tokens,
                    forced_bos_token_id=forced_bos_token_id,
                )
            ]
        )
    raise ContractError(f"Unsupported task for constrained decoding: {task!r}")
