"""Unified constrained decoding & Counterfactual Prefix-Action Tabu (CPAT) LogitsProcessors.

Compatible with SentencePiece (Flan-T5) and byte-level BPE (BART) under transformers 5.x,
including multi-token actions with shared subword prefixes and forced BOS handling.

Two strictly distinct action-decoding semantics are preserved and separately tested:
1. `ActionSequenceLogitsProcessor`: standard 4-action grammar constraint (falls back to EOS
   if a prefix ever leaves the legal grammar set).
2. `CounterfactualTabuLogitsProcessor` (CPAT): NEVER silently emits a hard-banned `EOS`.
   Empty allowed sets or `max_actions` conflicts with hard-banned `EOS` explicitly record
   `infeasible_rows`, causing `invoke_repair_with_cpat` to return `status='error'`
   (`cpat_infeasible:*`) so the caller cleanly preserves the prior candidate in denominator N.

Hard-ban boundary (strictly enforced):
- E-side hard bans ONLY cover: (a) executor-certified action-step errors `(a_{1..t-1}, a_t)`
  for `collision` / `out_of_bounds` / `illegal_action`, and (b) executor-certified
  `goal_not_reached` terminal edge `(a_{1..L}, EOS)`. Never hard-bans earlier steps on
  overshoot or Manhattan distance increase.
- S/S+ branches ALWAYS keep `hard_bans = ()` and apply finite soft penalties strictly to
  5-gate-passed self-diagnoses inside `forbid_online_executor()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from p6_core.executor import (
    CANONICAL_ACTIONS,
    ContractError,
    Feedback,
    ModelCallResult,
    VALID_REASONS,
    VALID_STCOT_STYLES,
)
from p6_core.parser import format_verdict, parse_plan

EOS_ACTION = "EOS"
VALID_TABU_ACTIONS: Tuple[str, ...] = CANONICAL_ACTIONS + (EOS_ACTION,)
_ACTION_STEP_REASONS = frozenset({"collision", "out_of_bounds", "illegal_action"})


@dataclass(frozen=True)
class TabuEdge:
    """One prefix-action tabu edge `(prefix, banned_action)`."""

    prefix: Tuple[str, ...]
    banned_action: str  # "up" | "down" | "left" | "right" | "EOS"

    def __post_init__(self) -> None:
        if self.banned_action not in VALID_TABU_ACTIONS:
            raise ContractError(f"Invalid banned_action {self.banned_action!r}")
        for tok in self.prefix:
            if tok not in CANONICAL_ACTIONS:
                raise ContractError(f"TabuEdge prefix must contain only canonical actions, got {self.prefix!r}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this tabu edge to a JSON-compatible dictionary."""
        return {"prefix": list(self.prefix), "banned_action": self.banned_action}


def extract_cpat_tabu_edge(
    candidate_actions: Sequence[str], feedback: Optional[Feedback]
) -> Optional[TabuEdge]:
    """Compile one legal diagnosis `(step, reason)` into exact tabu edge `b(z, d)`."""
    if feedback is None:
        return None
    verdict = feedback.verdict
    if verdict.get("valid") is not False:
        return None
    step = verdict.get("step")
    reason = verdict.get("reason")
    if not isinstance(step, int) or isinstance(step, bool) or reason not in VALID_REASONS:
        return None

    cand = tuple(candidate_actions)
    length = len(cand)
    if reason in _ACTION_STEP_REASONS:
        if step < 1 or step > length:
            return None
        prefix = cand[: step - 1]
        failed_act = cand[step - 1]
        if failed_act not in CANONICAL_ACTIONS or any(a not in CANONICAL_ACTIONS for a in prefix):
            return None
        return TabuEdge(prefix=prefix, banned_action=failed_act)

    if reason == "goal_not_reached":
        if step != length + 1 or any(a not in CANONICAL_ACTIONS for a in cand):
            return None
        return TabuEdge(prefix=cand, banned_action=EOS_ACTION)
    return None


def extract_whole_path_ban_edge(candidate_actions: Sequence[str]) -> Optional[TabuEdge]:
    """Matched deduplication control: forbid re-emitting exact complete route."""
    cand = tuple(candidate_actions)
    if not cand or any(a not in CANONICAL_ACTIONS for a in cand):
        return None
    return TabuEdge(prefix=cand, banned_action=EOS_ACTION)


def route_violates_hard_bans(
    actions: Sequence[str], hard_bans: Iterable[TabuEdge], *, allow_empty: bool = False
) -> bool:
    """Return True if a decoded action sequence violates any CPAT hard-ban edge.

    Used as a post-decode safety invariant check inside `invoke_repair_with_cpat`
    to guarantee that length truncation or tokenizer edge cases never bypass a ban.
    """
    act_tuple = tuple(actions)
    if not act_tuple and not allow_empty:
        return True
    if any(a not in CANONICAL_ACTIONS for a in act_tuple):
        return True
    for edge in hard_bans:
        plen = len(edge.prefix)
        if edge.banned_action == EOS_ACTION:
            # Terminal ban forbids terminating at the exact complete sequence.
            if act_tuple == edge.prefix:
                return True
        else:
            # Step-level ban forbids emitting `banned_action` immediately after `prefix`.
            if len(act_tuple) > plen and act_tuple[:plen] == edge.prefix and act_tuple[plen] == edge.banned_action:
                return True
    return False


class _TokenTrie:
    """Compact token-ID prefix trie with O(|prefix|) allowed-next lookup."""

    def __init__(self, sequences: Iterable[Sequence[int]]) -> None:
        """Build the prefix trie from an iterable of token-ID sequences."""
        self._root: Dict[int, Dict[int, Any]] = {}
        self.max_len: int = 0
        for seq in sequences:
            seq_list = list(seq)
            self.max_len = max(self.max_len, len(seq_list))
            node = self._root
            for tid in seq_list:
                node = node.setdefault(int(tid), {})

    def allowed_next(self, prefix: Sequence[int]) -> Set[int]:
        """Return the set of legal next token IDs continuing `prefix` (empty if off-trie)."""
        node = self._root
        for tid in prefix:
            nxt = node.get(int(tid))
            if nxt is None:
                return set()
            node = nxt
        return set(node.keys())


def enumerate_legal_verdicts(candidate_length: int) -> List[str]:
    """Enumerate all syntactically legal 1-based verdict strings for a plan of length `candidate_length`."""
    if candidate_length < 0:
        raise ContractError(f"candidate_length must be >= 0, got {candidate_length}")
    verdicts: List[str] = [format_verdict(True)]
    act_reasons = tuple(r for r in VALID_REASONS if r != "goal_not_reached")
    for step in range(1, candidate_length + 1):
        for reason in act_reasons:
            verdicts.append(format_verdict(False, step=step, reason=reason))
    verdicts.append(format_verdict(False, step=candidate_length + 1, reason="goal_not_reached"))
    return verdicts


def _mask_exact_inplace(scores_row: torch.Tensor, allowed_ids: Sequence[int]) -> None:
    """Set every logit outside `allowed_ids` to -inf in place, preserving allowed logits verbatim."""
    keep = scores_row[list(allowed_ids)].clone()
    scores_row.fill_(float("-inf"))
    scores_row[list(allowed_ids)] = keep


def _mask_with_eos_fallback(scores_row: torch.Tensor, allowed_ids: Set[int], eos_id: int) -> None:
    """Mask logits to `allowed_ids`, falling back to `eos_id` only for non-CPAT grammar processors."""
    vocab_size = int(scores_row.shape[-1])
    valid_ids = [tid for tid in allowed_ids if 0 <= tid < vocab_size]
    if not valid_ids:
        valid_ids = [eos_id]
    _mask_exact_inplace(scores_row, valid_ids)


# =============================================================================
# Subword Action Table Construction & Prefix Parsing (SentencePiece + BPE)
# =============================================================================


def _build_action_subword_tables(
    tokenizer: Any,
) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
    """Extract prefix-invariant first-word and space-prefixed continuation subword tuples.

    SentencePiece (Flan-T5) and byte-level BPE (BART) tokenize bare first words ("up")
    differently from space-preceded continuations (" up"). Encoding `"up {act}"` and
    stripping the `"up"` anchor recovers the exact continuation subword IDs for every
    canonical action, then verifies no action's token tuple is a prefix of another.
    """
    anchor_ids = [int(t) for t in tokenizer.encode("up", add_special_tokens=False)]
    first_seqs: Dict[str, Tuple[int, ...]] = {
        act: tuple(int(t) for t in tokenizer.encode(act, add_special_tokens=False))
        for act in CANONICAL_ACTIONS
    }
    cont_seqs: Dict[str, Tuple[int, ...]] = {}
    for act in CANONICAL_ACTIONS:
        pair_ids = [int(t) for t in tokenizer.encode(f"up {act}", add_special_tokens=False)]
        if len(pair_ids) <= len(anchor_ids) or pair_ids[: len(anchor_ids)] != anchor_ids:
            raise ContractError(f"Tokenizer failed prefix-invariant split for 'up {act}': {pair_ids}")
        cont_seqs[act] = tuple(pair_ids[len(anchor_ids) :])

    # Enforce prefix-free property within both tables so greedy tokenization is unambiguous.
    for table_name, seq_map in (("first_seqs", first_seqs), ("cont_seqs", cont_seqs)):
        items = list(seq_map.items())
        for i, (a1, s1) in enumerate(items):
            if not s1:
                raise ContractError(f"Empty tokenization for action {a1!r} in {table_name}")
            for j, (a2, s2) in enumerate(items):
                if i != j and len(s1) <= len(s2) and s2[: len(s1)] == s1:
                    raise ContractError(f"Ambiguous action prefix in {table_name}: {a1}={s1} vs {a2}={s2}")
    return first_seqs, cont_seqs


def _parse_action_prefix(
    content_ids: Sequence[int],
    first_seqs: Mapping[str, Tuple[int, ...]],
    cont_seqs: Mapping[str, Tuple[int, ...]],
) -> Optional[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    """Parse generated token IDs into `(completed_actions, partial_subword_remainder)`.

    Returns None if `content_ids` has diverged outside the 4-action subword grammar.
    """
    pos = 0
    n_toks = len(content_ids)
    completed: List[str] = []
    while pos < n_toks:
        seq_map = first_seqs if not completed else cont_seqs
        matched_act: Optional[str] = None
        matched_len = 0
        for act, seq in seq_map.items():
            slen = len(seq)
            if pos + slen <= n_toks and tuple(content_ids[pos : pos + slen]) == seq:
                matched_act = act
                matched_len = slen
                break
        if matched_act is not None:
            completed.append(matched_act)
            pos += matched_len
            continue
        # No complete action matched; verify remaining tokens form a strict prefix of >=1 action.
        rem = tuple(content_ids[pos:])
        if not any(len(seq) > len(rem) and seq[: len(rem)] == rem for seq in seq_map.values()):
            return None
        return tuple(completed), rem
    return tuple(completed), ()


# =============================================================================
# LogitsProcessors: Grammar, CPAT Prefix-Action Tabu, and Verdict Tries
# =============================================================================


class _BaseConstrainedProcessor(LogitsProcessor):
    """Shared base processor tracking decoder start length and optional forced BOS token."""

    def __init__(self, tokenizer: Any, *, forced_bos_token_id: Optional[int] = None) -> None:
        """Initialize tokenizer EOS ID and optional forced BOS handling (e.g., BART)."""
        self.tokenizer = tokenizer
        if tokenizer.eos_token_id is None:
            raise ContractError("Tokenizer must define eos_token_id.")
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.forced_bos_token_id = None if forced_bos_token_id is None else int(forced_bos_token_id)
        self._initial_prefix_len: Optional[int] = None

    def _extract_content_ids(self, row_ids: Sequence[int]) -> Tuple[List[int], bool]:
        """Strip decoder prompt prefix (and forced BOS if emitted), returning `(content_ids, need_bos)`."""
        assert self._initial_prefix_len is not None
        gen_ids = [int(t) for t in row_ids[self._initial_prefix_len :]]
        if self.forced_bos_token_id is not None:
            if not gen_ids:
                return [], True
            if gen_ids[0] == self.forced_bos_token_id:
                return gen_ids[1:], False
        return gen_ids, False


class ActionSequenceLogitsProcessor(_BaseConstrainedProcessor):
    """Standard 4-action grammar constraint with EOS fallback on out-of-grammar prefix."""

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
        self.first_seqs, self.cont_seqs = _build_action_subword_tables(tokenizer)

    def _allowed_for_content(self, content_ids: Sequence[int]) -> Set[int]:
        parsed = _parse_action_prefix(content_ids, self.first_seqs, self.cont_seqs)
        if parsed is None:
            return {self.eos_token_id}
        completed, rem = parsed
        seq_map = self.first_seqs if not completed else self.cont_seqs
        if rem:
            nxt = {seq[len(rem)] for seq in seq_map.values() if len(seq) > len(rem) and seq[: len(rem)] == rem}
            return nxt if nxt else {self.eos_token_id}
        allowed: Set[int] = set()
        if len(completed) < self.max_actions:
            for seq in seq_map.values():
                allowed.add(seq[0])
        if len(completed) >= 1 or self.allow_empty:
            allowed.add(self.eos_token_id)
        return allowed

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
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
            _mask_with_eos_fallback(scores[row_idx], allowed, self.eos_token_id)
        return scores


class CounterfactualTabuLogitsProcessor(_BaseConstrainedProcessor):
    """Exact token-level 4-action grammar + CPAT hard-ban / soft-penalty processor.

    NEVER silently emits a hard-banned EOS: flags `infeasible_rows` on any empty allowed set.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        hard_bans: Iterable[TabuEdge] = (),
        soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
        soft_lambda: float = 0.0,
        max_actions: int = 32,
        allow_empty: bool = False,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        if max_actions < 1:
            raise ContractError(f"max_actions must be >= 1, got {max_actions}")
        if soft_lambda < 0.0:
            raise ContractError(f"soft_lambda must be >= 0.0, got {soft_lambda}")
        self.max_actions = int(max_actions)
        self.allow_empty = bool(allow_empty)
        self.hard_bans: Set[TabuEdge] = set(hard_bans)
        self.soft_penalties: Dict[TabuEdge, float] = {
            k: float(v) for k, v in (soft_penalties or {}).items() if float(v) > 0.0
        }
        self.soft_lambda = float(soft_lambda)
        self.first_seqs, self.cont_seqs = _build_action_subword_tables(tokenizer)

        self.infeasible_rows: Set[int] = set()
        self.infeasible_reasons: Dict[int, str] = {}
        self.hard_ban_triggered_steps: int = 0
        self.soft_penalty_changed_steps: int = 0

    def _continuations(
        self, completed: Tuple[str, ...], rem: Tuple[int, ...]
    ) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        """Compute `(grammar_legal, hard_ban_legal)` `(action_label, next_token_id)` continuations."""
        grammar: List[Tuple[str, int]] = []
        hard_ok: List[Tuple[str, int]] = []
        if len(completed) < self.max_actions:
            seq_map = self.first_seqs if not completed else self.cont_seqs
            for act, seq in seq_map.items():
                if len(seq) > len(rem) and seq[: len(rem)] == rem:
                    tid = seq[len(rem)]
                    grammar.append((act, tid))
                    if TabuEdge(completed, act) not in self.hard_bans:
                        hard_ok.append((act, tid))
        # EOS is legal only at action boundaries (no partial subword `rem`) and respecting `allow_empty`.
        if not rem and (len(completed) >= 1 or self.allow_empty):
            grammar.append((EOS_ACTION, self.eos_token_id))
            if TabuEdge(completed, EOS_ACTION) not in self.hard_bans:
                hard_ok.append((EOS_ACTION, self.eos_token_id))
        return grammar, hard_ok

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Mask out-of-grammar and hard-banned tokens to -inf, then apply finite soft penalties (Arm S+)."""
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])
        vocab_size = int(scores.shape[-1])
        for row_idx in range(input_ids.shape[0]):
            content_ids, need_bos = self._extract_content_ids(input_ids[row_idx].tolist())
            if need_bos:
                assert self.forced_bos_token_id is not None
                _mask_exact_inplace(scores[row_idx], [self.forced_bos_token_id])
                continue
            if content_ids and content_ids[-1] == self.eos_token_id:
                _mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue
            if row_idx in self.infeasible_rows:
                _mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            parsed = _parse_action_prefix(content_ids, self.first_seqs, self.cont_seqs)
            if parsed is None:
                self.infeasible_rows.add(row_idx)
                self.infeasible_reasons[row_idx] = "prefix_outside_grammar"
                _mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            completed, rem = parsed
            grammar_conts, hard_ok_conts = self._continuations(completed, rem)
            grammar_tids = sorted({tid for _, tid in grammar_conts if 0 <= tid < vocab_size})
            hard_ok_tids = sorted({tid for _, tid in hard_ok_conts if 0 <= tid < vocab_size})

            # Strict CPAT infeasibility boundary: never silently accept a hard-banned EOS.
            if not hard_ok_tids:
                self.infeasible_rows.add(row_idx)
                self.infeasible_reasons[row_idx] = (
                    "max_actions_eos_hard_banned"
                    if len(completed) >= self.max_actions
                    else "empty_allowed_set"
                )
                # Terminate HF generate cleanly; caller rejects via infeasible_rows.
                _mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            # Telemetry: record whether the unconstrained grammar argmax was blocked by a hard ban.
            if self.hard_bans and grammar_tids:
                best_gram = grammar_tids[int(torch.argmax(scores[row_idx, grammar_tids]).item())]
                if best_gram not in hard_ok_tids:
                    self.hard_ban_triggered_steps += 1

            _mask_exact_inplace(scores[row_idx], hard_ok_tids)

            # Soft-tabu penalty (used exclusively in Control Arm S+): if multiple actions share
            # a first subword token ID, apply `min` penalty so unpenalized siblings stay unharmed.
            if self.soft_lambda > 0.0 and self.soft_penalties:
                acts_by_tid: Dict[int, List[str]] = {}
                for act_label, tid in hard_ok_conts:
                    if 0 <= tid < vocab_size:
                        acts_by_tid.setdefault(tid, []).append(act_label)
                pre_best = hard_ok_tids[int(torch.argmax(scores[row_idx, hard_ok_tids]).item())]
                applied = False
                for tid, labels in acts_by_tid.items():
                    min_w = min(self.soft_penalties.get(TabuEdge(completed, a), 0.0) for a in labels)
                    if min_w > 0.0:
                        scores[row_idx, tid] = scores[row_idx, tid] - (self.soft_lambda * min_w)
                        applied = True
                if applied:
                    post_best = hard_ok_tids[int(torch.argmax(scores[row_idx, hard_ok_tids]).item())]
                    if post_best != pre_best:
                        self.soft_penalty_changed_steps += 1
        return scores


class DirectVerdictLogitsProcessor(_BaseConstrainedProcessor):
    """Trie-constrained logits processor restricting direct Verify output to legal verdict strings."""

    def __init__(self, tokenizer: Any, *, candidate_length: int, forced_bos_token_id: Optional[int] = None) -> None:
        """Pre-build the token trie over all legal verdicts for `candidate_length`."""
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        seqs = [
            tokenizer.encode(s, add_special_tokens=False) + [self.eos_token_id]
            for s in enumerate_legal_verdicts(int(candidate_length))
        ]
        self._trie = _TokenTrie(seqs)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Mask next-token logits to valid continuations in the verdict trie."""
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
            _mask_with_eos_fallback(scores[row_idx], allowed, self.eos_token_id)
        return scores


class StCotVerdictLogitsProcessor(_BaseConstrainedProcessor):
    """Constrain ONLY the post-`||` verdict of ST-CoT without assisting spatial simulation."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        candidate_length: int,
        max_new_tokens: int = 128,
        forced_bos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__(tokenizer, forced_bos_token_id=forced_bos_token_id)
        self.max_new_tokens = int(max_new_tokens)
        p0 = tokenizer.encode("0,0!", add_special_tokens=False)
        p1 = tokenizer.encode("0,0! ||", add_special_tokens=False)
        if len(p1) <= len(p0) or p1[: len(p0)] != p0:
            raise ContractError(f"Tokenizer failed ST-CoT delimiter extraction: {p0} vs {p1}")
        self.delim_ids: Tuple[int, ...] = tuple(p1[len(p0) :])
        post_seqs: List[List[int]] = []
        for s in enumerate_legal_verdicts(int(candidate_length)):
            full = tokenizer.encode(f"0,0! || {s}", add_special_tokens=False)
            if len(full) <= len(p1) or full[: len(p1)] != p1:
                raise ContractError(f"Tokenizer failed post-delimiter verdict split for {s!r}")
            post_seqs.append(full[len(p1) :] + [self.eos_token_id])
        self._verdict_trie = _TokenTrie(post_seqs)
        self._delim_end_idx: Dict[int, int] = {}
        self._forced_delim_progress: Dict[int, int] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])
        for row_idx in range(input_ids.shape[0]):
            row_list = input_ids[row_idx].tolist()
            content_ids, need_bos = self._extract_content_ids(row_list)
            if need_bos:
                assert self.forced_bos_token_id is not None
                _mask_with_eos_fallback(scores[row_idx], {self.forced_bos_token_id}, self.eos_token_id)
                continue
            if content_ids and content_ids[-1] == self.eos_token_id:
                _mask_with_eos_fallback(scores[row_idx], {self.eos_token_id}, self.eos_token_id)
                continue
            if row_idx not in self._delim_end_idx:
                if "||" in self.tokenizer.decode(content_ids, skip_special_tokens=True):
                    self._delim_end_idx[row_idx] = len(content_ids)
            if row_idx in self._delim_end_idx:
                allowed = self._verdict_trie.allowed_next(content_ids[self._delim_end_idx[row_idx] :])
                _mask_with_eos_fallback(scores[row_idx], allowed, self.eos_token_id)
                continue
            if row_idx in self._forced_delim_progress:
                sd = self._forced_delim_progress[row_idx]
                nxt_tid = self.delim_ids[sd]
                if sd + 1 >= len(self.delim_ids):
                    self._forced_delim_progress.pop(row_idx, None)
                else:
                    self._forced_delim_progress[row_idx] = sd + 1
                _mask_with_eos_fallback(scores[row_idx], {nxt_tid}, self.eos_token_id)
                continue
            remaining = self.max_new_tokens - (len(row_list) - self._initial_prefix_len)
            if remaining <= self._verdict_trie.max_len + len(self.delim_ids):
                nxt_tid = self.delim_ids[0]
                if len(self.delim_ids) > 1:
                    self._forced_delim_progress[row_idx] = 1
                _mask_with_eos_fallback(scores[row_idx], {nxt_tid}, self.eos_token_id)
                continue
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
    """Factory returning the task-appropriate grammar/verdict `LogitsProcessorList`."""
    if task in ("generate", "repair"):
        return LogitsProcessorList(
            [ActionSequenceLogitsProcessor(tokenizer, max_actions=max_actions, allow_empty=False, forced_bos_token_id=forced_bos_token_id)]
        )
    if task == "verify":
        if candidate_length is None:
            raise ContractError("verify constrained decoding requires candidate_length.")
        if cot_style is None:
            return LogitsProcessorList(
                [DirectVerdictLogitsProcessor(tokenizer, candidate_length=candidate_length, forced_bos_token_id=forced_bos_token_id)]
            )
        if cot_style not in VALID_STCOT_STYLES:
            raise ContractError(f"Unsupported cot_style: {cot_style!r}")
        return LogitsProcessorList(
            [
                StCotVerdictLogitsProcessor(
                    tokenizer, candidate_length=candidate_length, max_new_tokens=max_new_tokens, forced_bos_token_id=forced_bos_token_id
                )
            ]
        )
    raise ContractError(f"Unsupported task: {task!r}")


def invoke_repair_with_cpat(
    runner: Any,
    *,
    prompt: Any,
    request_id: str,
    hard_bans: Iterable[TabuEdge] = (),
    soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
    soft_lambda: float = 0.0,
    max_new_tokens: Optional[int] = None,
) -> Tuple[ModelCallResult, Dict[str, Any]]:
    """Invoke repair under strict CPAT masking with post-decode hard-ban verification."""
    hard_set = set(hard_bans)
    eff_max_new = int(max_new_tokens if max_new_tokens is not None else runner.decoding.max_new_tokens_repair)
    proc = CounterfactualTabuLogitsProcessor(
        runner.tokenizer,
        hard_bans=hard_set,
        soft_penalties=soft_penalties,
        soft_lambda=soft_lambda,
        max_actions=eff_max_new,
        allow_empty=False,
        forced_bos_token_id=runner._forced_bos_by_task["repair"],
    )
    call = runner._invoke(
        task_name="repair",
        prompt=prompt,
        request_id=request_id,
        max_new_tokens=eff_max_new,
        logits_processor_override=LogitsProcessorList([proc]),
    )
    infeasible = bool(proc.infeasible_rows)
    infeasible_reason = proc.infeasible_reasons.get(0) if infeasible else None

    if call.status == "ok" and call.raw_text is not None and not infeasible:
        decoded_actions = parse_plan(call.raw_text)
        if route_violates_hard_bans(decoded_actions, hard_set, allow_empty=False):
            infeasible = True
            infeasible_reason = (
                "length_truncation_violated_hard_ban"
                if call.finish_reason == "length"
                else "postcheck_violated_hard_ban"
            )

    telemetry = {
        "hard_ban_count": len(hard_set),
        "soft_penalty_count": len(proc.soft_penalties),
        "hard_ban_triggered_steps": proc.hard_ban_triggered_steps,
        "soft_penalty_changed_steps": proc.soft_penalty_changed_steps,
        "cpat_infeasible": infeasible,
        "infeasible_reason": infeasible_reason,
    }
    if infeasible and call.status == "ok":
        call = ModelCallResult(
            call.request_id, "error", None, f"cpat_infeasible:{infeasible_reason}", "error",
            call.input_tokens, call.output_tokens, call.latency_ms,
            call.model_id, call.checkpoint_hash, call.config_hash, call.prompt_hash,
        )
    return call, telemetry
