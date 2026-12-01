"""Counterfactual Prefix-Action Tabu Decoding (CPAT) for Stage 6.2 Innovation A.

Zero-retraining, zero-oracle-leakage decoding intervention designed to break the
deterministic E2E repair fixed-point collapse observed in Stage 5 and Stage 6.1.

Mathematical formulation (per sample, cleared across samples):
- Let candidate action sequence be `z = (a_1, ..., a_L)` with terminal `a_{L+1} = EOS`.
- For a valid diagnosis `d = (t, r)`:
  - If `1 <= t <= L` and `r in {collision, out_of_bounds, illegal_action}` and `a_t` is canonical:
    `b(z, d) = (a_{1:t-1}, a_t)`.
  - If `t == L + 1` and `r == goal_not_reached`:
    `b(z, d) = (a_{1:L}, EOS)`.
  - Otherwise: empty (no additional tabu edge beyond 4-action grammar).
- Hard bans `H` (used ONLY in `E+` executor-certified branches or matched whole-path
  dedup control): accumulated as a union across repair rounds `1..K` for one sample.
- Soft penalties `W` (used ONLY in `S+` self-verified branches inside `forbid_online_executor()`
  with empty `H`): finite non-negative penalty `-lambda * w(p, a)` applied strictly to
  gate-passed self-diagnoses so false-positive self-verification never hard-bans valid moves.
- Strict infeasibility handling: unlike `ActionSequenceLogitsProcessor` (which falls back to
  `EOS` on empty sets), CPAT NEVER silently emits a hard-banned `EOS`. Empty allowed sets
  or length/postcheck conflicts explicitly flag `cpat_infeasible`, causing the caller to return
  `status='error'` so the pipeline preserves the previous candidate cleanly in denominator N.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessorList

from p6_core.errors import ContractError
from p6_core.parser import parse_plan
from p6_core.types import Feedback, ModelCallResult, VALID_REASONS
from .constrained import CANONICAL_ACTIONS, _BaseConstrainedProcessor

EOS_ACTION = "EOS"
VALID_TABU_ACTIONS: Tuple[str, ...] = CANONICAL_ACTIONS + (EOS_ACTION,)
_ACTION_STEP_REASONS = frozenset({"collision", "out_of_bounds", "illegal_action"})


@dataclass(frozen=True)
class TabuEdge:
    """One prefix-action tabu edge `(prefix, banned_action)`."""

    prefix: Tuple[str, ...]
    banned_action: str  # one of ("up", "down", "left", "right", "EOS")

    def __post_init__(self) -> None:
        if self.banned_action not in VALID_TABU_ACTIONS:
            raise ContractError(
                f"Invalid banned_action {self.banned_action!r}; expected one of {VALID_TABU_ACTIONS}"
            )
        for tok in self.prefix:
            if tok not in CANONICAL_ACTIONS:
                raise ContractError(
                    f"TabuEdge prefix must contain only canonical actions, got {self.prefix!r}"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {"prefix": list(self.prefix), "banned_action": self.banned_action}


def extract_cpat_tabu_edge(
    candidate_actions: Sequence[str],
    feedback: Optional[Feedback],
) -> Optional[TabuEdge]:
    """Compile one legal diagnosis `(step, reason)` on candidate `z` into `b(z, d)`."""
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
        # Non-canonical actions (e.g. 'jump') are already excluded by the 4-action grammar.
        if failed_act not in CANONICAL_ACTIONS:
            return None
        if any(a not in CANONICAL_ACTIONS for a in prefix):
            return None
        return TabuEdge(prefix=prefix, banned_action=failed_act)

    if reason == "goal_not_reached":
        if step != length + 1:
            return None
        if any(a not in CANONICAL_ACTIONS for a in cand):
            return None
        return TabuEdge(prefix=cand, banned_action=EOS_ACTION)

    return None


def extract_whole_path_ban_edge(candidate_actions: Sequence[str]) -> Optional[TabuEdge]:
    """Matched control (Arm 2): ban re-emitting the exact same complete candidate route."""
    cand = tuple(candidate_actions)
    if not cand or any(a not in CANONICAL_ACTIONS for a in cand):
        return None
    return TabuEdge(prefix=cand, banned_action=EOS_ACTION)


def route_violates_hard_bans(
    actions: Sequence[str],
    hard_bans: Iterable[TabuEdge],
    *,
    allow_empty: bool = False,
) -> bool:
    """Formally verify whether decoded `actions` violate 4-action grammar or any edge in `H`."""
    act_tuple = tuple(actions)
    if not act_tuple and not allow_empty:
        return True
    if any(a not in CANONICAL_ACTIONS for a in act_tuple):
        return True
    for edge in hard_bans:
        plen = len(edge.prefix)
        if edge.banned_action == EOS_ACTION:
            if act_tuple == edge.prefix:
                return True
        else:
            if (
                len(act_tuple) > plen
                and act_tuple[:plen] == edge.prefix
                and act_tuple[plen] == edge.banned_action
            ):
                return True
    return False


class CounterfactualTabuLogitsProcessor(_BaseConstrainedProcessor):
    """Exact token-level 4-action grammar + CPAT hard-ban / soft-penalty LogitsProcessor.

    Handles SentencePiece (Flan-T5), byte-level BPE (BART), and arbitrary multi-token
    actions with shared subword prefixes safely:
    - A shared subword token is masked ONLY when ALL legal continuations passing through
      it are hard-banned.
    - Soft penalty on a token `tid` equals `soft_lambda * min(w(p, a) for a continuing via tid)`
      so unpenalized actions sharing a subword prefix are never accidentally penalized.
    - When `hard_allowed_tids` is empty (e.g. all continuations + EOS are hard-banned or
      `max_actions` is reached with EOS hard-banned), marks `row_idx` in `infeasible_rows`
      instead of silently returning a banned route.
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
        self.soft_lambda: float = float(soft_lambda)

        # Build exact first-word and space-prefixed continuation token tuples.
        anchor_ids = tokenizer.encode("up", add_special_tokens=False)
        self.first_seqs: Dict[str, Tuple[int, ...]] = {
            act: tuple(int(t) for t in tokenizer.encode(act, add_special_tokens=False))
            for act in CANONICAL_ACTIONS
        }
        cont_seqs: Dict[str, Tuple[int, ...]] = {}
        for act in CANONICAL_ACTIONS:
            pair_ids = [int(t) for t in tokenizer.encode(f"up {act}", add_special_tokens=False)]
            if len(pair_ids) <= len(anchor_ids) or pair_ids[: len(anchor_ids)] != anchor_ids:
                raise ContractError(
                    f"Tokenizer failed prefix-invariant action split for 'up {act}': {pair_ids}"
                )
            cont_seqs[act] = tuple(pair_ids[len(anchor_ids) :])
        self.cont_seqs: Dict[str, Tuple[int, ...]] = cont_seqs

        # Guard against prefix-ambiguous action tokenizations (a seq being a proper prefix of another).
        for table_name, seq_map in (("first_seqs", self.first_seqs), ("cont_seqs", self.cont_seqs)):
            items = list(seq_map.items())
            for i, (a1, s1) in enumerate(items):
                if not s1:
                    raise ContractError(f"Empty tokenization for action {a1!r} in {table_name}")
                for j, (a2, s2) in enumerate(items):
                    if i != j and len(s1) <= len(s2) and s2[: len(s1)] == s1:
                        raise ContractError(
                            f"Ambiguous action prefix in {table_name}: {a1}={s1} vs {a2}={s2}"
                        )

        # Per-call telemetry (reset fresh per processor instance / per sample call)
        self.infeasible_rows: Set[int] = set()
        self.infeasible_reasons: Dict[int, str] = {}
        self.hard_ban_triggered_steps: int = 0
        self.soft_penalty_changed_steps: int = 0

    def _parse_action_prefix(
        self, content_ids: Sequence[int]
    ) -> Optional[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Parse `content_ids` into `(completed_actions, partial_token_rem)` or None if invalid."""
        pos = 0
        n_toks = len(content_ids)
        completed: List[str] = []

        while pos < n_toks:
            seq_map = self.first_seqs if not completed else self.cont_seqs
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

            # Must be a strict prefix of at least one legal action token sequence.
            rem = tuple(content_ids[pos:])
            is_partial = any(
                len(seq) > len(rem) and seq[: len(rem)] == rem for seq in seq_map.values()
            )
            if not is_partial:
                return None
            return tuple(completed), rem

        return tuple(completed), ()

    def _continuations(
        self,
        completed: Tuple[str, ...],
        rem: Tuple[int, ...],
    ) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        """Return `(grammar_continuations, hard_allowed_continuations)` as `(action_label, next_tid)`."""
        grammar: List[Tuple[str, int]] = []
        hard_ok: List[Tuple[str, int]] = []

        if len(completed) < self.max_actions:
            seq_map = self.first_seqs if not completed else self.cont_seqs
            for act, seq in seq_map.items():
                if len(seq) > len(rem) and seq[: len(rem)] == rem:
                    nxt_tid = seq[len(rem)]
                    grammar.append((act, nxt_tid))
                    if TabuEdge(completed, act) not in self.hard_bans:
                        hard_ok.append((act, nxt_tid))

        if not rem and (len(completed) >= 1 or self.allow_empty):
            grammar.append((EOS_ACTION, self.eos_token_id))
            if TabuEdge(completed, EOS_ACTION) not in self.hard_bans:
                hard_ok.append((EOS_ACTION, self.eos_token_id))

        return grammar, hard_ok

    @staticmethod
    def _mask_exact_inplace(scores_row: torch.Tensor, allowed_ids: Sequence[int]) -> None:
        keep = scores_row[list(allowed_ids)].clone()
        scores_row.fill_(float("-inf"))
        scores_row[list(allowed_ids)] = keep

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self._initial_prefix_len is None:
            self._initial_prefix_len = int(input_ids.shape[1])

        vocab_size = int(scores.shape[-1])
        for row_idx in range(input_ids.shape[0]):
            content_ids, need_bos = self._extract_content_ids(input_ids[row_idx].tolist())
            if need_bos:
                assert self.forced_bos_token_id is not None
                self._mask_exact_inplace(scores[row_idx], [self.forced_bos_token_id])
                continue
            if content_ids and content_ids[-1] == self.eos_token_id:
                self._mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue
            if row_idx in self.infeasible_rows:
                self._mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            parsed = self._parse_action_prefix(content_ids)
            if parsed is None:
                self.infeasible_rows.add(row_idx)
                self.infeasible_reasons[row_idx] = "prefix_outside_grammar"
                self._mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            completed, rem = parsed
            grammar_conts, hard_ok_conts = self._continuations(completed, rem)

            grammar_tids = sorted({tid for _, tid in grammar_conts if 0 <= tid < vocab_size})
            hard_ok_tids = sorted({tid for _, tid in hard_ok_conts if 0 <= tid < vocab_size})

            if not hard_ok_tids:
                self.infeasible_rows.add(row_idx)
                self.infeasible_reasons[row_idx] = (
                    "max_actions_eos_hard_banned"
                    if len(completed) >= self.max_actions
                    else "empty_allowed_set"
                )
                # Emit EOS strictly to terminate HF generate cleanly; caller rejects via infeasible_rows.
                self._mask_exact_inplace(scores[row_idx], [self.eos_token_id])
                continue

            # Measure whether hard ban actually displaced the grammar-legal greedy argmax.
            if self.hard_bans and grammar_tids:
                gram_scores = scores[row_idx, grammar_tids]
                best_gram_tid = grammar_tids[int(torch.argmax(gram_scores).item())]
                if best_gram_tid not in hard_ok_tids:
                    self.hard_ban_triggered_steps += 1

            self._mask_exact_inplace(scores[row_idx], hard_ok_tids)

            # Optional finite soft penalty (strictly for S+ when hard_bans is empty).
            if self.soft_lambda > 0.0 and self.soft_penalties:
                acts_by_tid: Dict[int, List[str]] = {}
                for act_label, tid in hard_ok_conts:
                    if 0 <= tid < vocab_size:
                        acts_by_tid.setdefault(tid, []).append(act_label)

                pre_scores = scores[row_idx, hard_ok_tids]
                pre_best_tid = hard_ok_tids[int(torch.argmax(pre_scores).item())]

                applied_any = False
                for tid, act_labels in acts_by_tid.items():
                    min_w = min(
                        self.soft_penalties.get(TabuEdge(completed, a), 0.0)
                        for a in act_labels
                    )
                    if min_w > 0.0:
                        scores[row_idx, tid] = scores[row_idx, tid] - (self.soft_lambda * min_w)
                        applied_any = True

                if applied_any:
                    post_scores = scores[row_idx, hard_ok_tids]
                    post_best_tid = hard_ok_tids[int(torch.argmax(post_scores).item())]
                    if post_best_tid != pre_best_tid:
                        self.soft_penalty_changed_steps += 1

        return scores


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
    """Run one repair call on an `HFModelRunner` under CPAT grammar + tabu constraints.

    Enforces strict infeasibility reporting: if the processor encounters an empty allowed set
    or post-decoding verification detects any violation of `hard_bans`, returns
    `status='error'` with `error_code='cpat_infeasible*'` so the caller preserves the prior
    candidate route cleanly without breaking the denominator or formal guarantees.
    """
    hard_set = set(hard_bans)
    eff_max_new = int(
        max_new_tokens if max_new_tokens is not None else runner.decoding.max_new_tokens_repair
    )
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
            request_id=call.request_id,
            status="error",
            raw_text=None,
            error_code=f"cpat_infeasible:{infeasible_reason}",
            finish_reason="error",
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            latency_ms=call.latency_ms,
            model_id=call.model_id,
            checkpoint_hash=call.checkpoint_hash,
            config_hash=call.config_hash,
            prompt_hash=call.prompt_hash,
        )

    return call, telemetry
