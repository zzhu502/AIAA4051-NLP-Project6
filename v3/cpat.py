"""Stateless-per-sequence CPAT prefix-action tabu LogitsProcessor, validated prefilled
prefix branching, PAD-safe multi-beam infeasibility verification, and Multi-Scale
Adaptive CPAT (Global + Step-k + Early Rewind k-2).
"""

from __future__ import annotations

# =============================================================================
# 模块 3（v3/cpat.py）：无状态前缀树 CPAT 约束解码与多尺度自适应分支调度
# 核心职责：
#   1. StatelessCPATLogitsProcessor：仅支持 4 个合法动作词 + EOS，支持 Arm E 硬禁忌与 Arm S 软惩罚
#   2. 彻底修复多束重排状态污染（按序列内容而非行号判死）与 BART 尾部 PAD 切片漏洞
#   3. plan_branch_prefixes()：多尺度自适应分支（全局重规划 j=0 + 局部首错步 k + 第 2 轮早回退 k-1/k-2）
# =============================================================================

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .grid import CANONICAL_ACTIONS, ContractError, INVERSE_MOVE, reverse_invert_actions
from .prompts import get_action_token_tables, parse_actions

EOS_ACTION = "<EOS>"


@dataclass(frozen=True)
class TabuEdge:
    prefix: Tuple[str, ...]
    action: str  # one of CANONICAL_ACTIONS or EOS_ACTION


def _parse_token_prefix(
    content_ids: Sequence[int],
    first_seqs: Mapping[str, Tuple[int, ...]],
    cont_seqs: Mapping[str, Tuple[int, ...]],
) -> Optional[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    completed: List[str] = []
    pos, n = 0, len(content_ids)
    while pos < n:
        seq_map = first_seqs if not completed else cont_seqs
        matched = False
        for act, seq in seq_map.items():
            k = len(seq)
            if pos + k <= n and tuple(content_ids[pos : pos + k]) == seq:
                completed.append(act)
                pos += k
                matched = True
                break
        if matched:
            continue
        rem = tuple(content_ids[pos:])
        if any(len(seq) > len(rem) and seq[: len(rem)] == rem for seq in seq_map.values()):
            return tuple(completed), rem
        return None
    return tuple(completed), ()


def _mask_exact_inplace(row_scores: torch.Tensor, allowed_ids: Sequence[int]) -> None:
    keep = row_scores[allowed_ids].clone()
    row_scores.fill_(float("-inf"))
    row_scores[allowed_ids] = keep


# 预填前缀预检：拦截超长、违背历史硬禁边或触发立即折返（no_backtrack）的非法前缀
def validate_prefill_against_cpat(
    prefix_actions: Sequence[str],
    hard_bans: Set[TabuEdge],
    max_actions: int,
    *,
    no_backtrack: bool = False,
) -> bool:
    """Reject prefilled prefixes exceeding max_actions, violating bans, or backtracking."""
    if len(prefix_actions) > max_actions:
        return False
    for i, act in enumerate(prefix_actions):
        if act not in CANONICAL_ACTIONS:
            return False
        if no_backtrack and i > 0 and act == INVERSE_MOVE[prefix_actions[i - 1]]:
            return False
        if TabuEdge(tuple(prefix_actions[:i]), act) in hard_bans:
            return False
    return True


def validate_actions_against_cpat(
    actions: Sequence[str],
    hard_bans: Set[TabuEdge],
    max_actions: int,
    *,
    no_backtrack: bool = False,
) -> bool:
    """Independent post-decode verifier of grammar, length, no_backtrack, & every hard ban + EOS."""
    if not (1 <= len(actions) <= max_actions):
        return False
    for i, act in enumerate(actions):
        if act not in CANONICAL_ACTIONS:
            return False
        if no_backtrack and i > 0 and act == INVERSE_MOVE[actions[i - 1]]:
            return False
        if TabuEdge(tuple(actions[:i]), act) in hard_bans:
            return False
    return TabuEdge(tuple(actions), EOS_ACTION) not in hard_bans


# 核心 LogitsProcessor：逐步解析当前已生成动作，动态屏蔽非法/硬禁 token，对软禁忌边施加 soft_lambda 扣分
class StatelessCPATLogitsProcessor(LogitsProcessor):
    """Exact token-level 4-action grammar + CPAT hard-ban / soft-penalty processor.

    Stateless w.r.t. row_idx (beam-reorder safe), explicit decoder_prompt_len (prefill safe),
    and PAD-aware EOS slicing (BART multi-beam safe).
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        decoder_prompt_len: int,
        hard_bans: Iterable[TabuEdge] = (),
        soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
        soft_lambda: float = 0.0,
        max_actions: int = 24,
        allow_empty: bool = False,
        no_backtrack: bool = False,
    ) -> None:
        if decoder_prompt_len < 1 or max_actions < 1 or soft_lambda < 0.0:
            raise ContractError("Invalid CPAT processor parameters.")
        self.tokenizer = tokenizer
        self.eos_id = int(tokenizer.eos_token_id)
        self.pad_id = None if tokenizer.pad_token_id is None else int(tokenizer.pad_token_id)
        self.decoder_prompt_len = int(decoder_prompt_len)
        self.max_actions = int(max_actions)
        self.allow_empty = bool(allow_empty)
        self.no_backtrack = bool(no_backtrack)
        self.hard_bans: Set[TabuEdge] = set(hard_bans)
        self.soft_penalties: Dict[TabuEdge, float] = {
            k: float(v) for k, v in (soft_penalties or {}).items() if v > 0.0
        }
        self.soft_lambda = float(soft_lambda)
        self.first_seqs, self.cont_seqs = get_action_token_tables(tokenizer)
        self.infeasible_prefixes: Set[Tuple[int, ...]] = set()
        self.hard_ban_hits: int = 0

    def _continuations(
        self, completed: Tuple[str, ...], rem: Tuple[int, ...]
    ) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        grammar: List[Tuple[str, int]] = []
        hard_ok: List[Tuple[str, int]] = []
        if len(completed) < self.max_actions:
            seq_map = self.first_seqs if not completed else self.cont_seqs
            inv_prev = INVERSE_MOVE[completed[-1]] if (self.no_backtrack and completed) else None
            for act, seq in seq_map.items():
                if act == inv_prev:
                    continue
                if len(seq) > len(rem) and seq[: len(rem)] == rem:
                    tid = seq[len(rem)]
                    grammar.append((act, tid))
                    if TabuEdge(completed, act) not in self.hard_bans:
                        hard_ok.append((act, tid))
        if not rem and (len(completed) >= 1 or self.allow_empty):
            grammar.append((EOS_ACTION, self.eos_id))
            if TabuEdge(completed, EOS_ACTION) not in self.hard_bans:
                hard_ok.append((EOS_ACTION, self.eos_id))
        return grammar, hard_ok

    def _extract_body_before_eos(self, seq_ids: Sequence[int]) -> Tuple[int, ...]:
        """Slice generated tokens strictly before the first EOS and drop trailing PAD tokens."""
        raw = [int(t) for t in seq_ids[self.decoder_prompt_len :]]
        if self.eos_id in raw:
            raw = raw[: raw.index(self.eos_id)]
        if self.pad_id is not None:
            while raw and raw[-1] == self.pad_id:
                raw.pop()
        return tuple(raw)

    def is_sequence_infeasible(self, seq_ids: Sequence[int]) -> bool:
        """PAD-safe check whether a finished beam hit an empty CPAT allowed set or bad prefix."""
        body = self._extract_body_before_eos(seq_ids)
        if body in self.infeasible_prefixes:
            return True
        parsed = _parse_token_prefix(body, self.first_seqs, self.cont_seqs)
        if parsed is None or parsed[1]:
            return True
        completed = parsed[0]
        return not validate_actions_against_cpat(
            completed, self.hard_bans, self.max_actions, no_backtrack=self.no_backtrack
        )

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        vocab = int(scores.shape[-1])
        for row_idx in range(input_ids.shape[0]):
            raw = [int(t) for t in input_ids[row_idx, self.decoder_prompt_len :].tolist()]
            if self.eos_id in raw or (raw and self.pad_id is not None and raw[-1] == self.pad_id):
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            content = tuple(raw)
            if content in self.infeasible_prefixes:
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            parsed = _parse_token_prefix(content, self.first_seqs, self.cont_seqs)
            if parsed is None:
                self.infeasible_prefixes.add(content)
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            completed, rem = parsed
            gram, hard_ok = self._continuations(completed, rem)
            gram_tids = sorted({tid for _, tid in gram if 0 <= tid < vocab})
            ok_tids = sorted({tid for _, tid in hard_ok if 0 <= tid < vocab})
            if not ok_tids:
                self.infeasible_prefixes.add(content)
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            if self.hard_bans and gram_tids:
                best_g = gram_tids[int(torch.argmax(scores[row_idx, gram_tids]).item())]
                if best_g not in ok_tids:
                    self.hard_ban_hits += 1
            _mask_exact_inplace(scores[row_idx], ok_tids)
            if self.soft_lambda > 0.0 and self.soft_penalties:
                acts_by_tid: Dict[int, List[str]] = {}
                for act, tid in hard_ok:
                    if 0 <= tid < vocab:
                        acts_by_tid.setdefault(tid, []).append(act)
                for tid, acts in acts_by_tid.items():
                    pen = min(self.soft_penalties.get(TabuEdge(completed, a), 0.0) for a in acts)
                    if pen > 0.0:
                        scores[row_idx, tid] = scores[row_idx, tid] - (self.soft_lambda * pen)
        return scores


def get_base_decoder_prefix(base_model: Any) -> List[int]:
    """Return fixed initial decoder prompt tokens ([decoder_start] + optional forced_bos)."""
    cfg = base_model.config
    gcfg = getattr(base_model, "generation_config", None)
    start_id = cfg.decoder_start_token_id
    if start_id is None:
        start_id = cfg.bos_token_id if cfg.bos_token_id is not None else cfg.pad_token_id
    prefix = [int(start_id)]
    forced_bos = getattr(gcfg, "forced_bos_token_id", None)
    if forced_bos is None:
        forced_bos = getattr(cfg, "forced_bos_token_id", None)
    if forced_bos is not None and int(forced_bos) != prefix[-1]:
        prefix.append(int(forced_bos))
    return prefix


def build_prefill_decoder_ids(
    tokenizer: Any, base_model: Any, prefix_actions: Sequence[str] = ()
) -> Tuple[List[int], int]:
    """Build decoder_input_ids prefilled with prefix_actions + exact base decoder_prompt_len."""
    base_prefix = get_base_decoder_prefix(base_model)
    prompt_len = len(base_prefix)
    ids = list(base_prefix)
    if prefix_actions:
        first_seqs, cont_seqs = get_action_token_tables(tokenizer)
        for i, act in enumerate(prefix_actions):
            if act not in CANONICAL_ACTIONS:
                raise ContractError(f"Cannot prefill non-canonical action {act!r}")
            ids.extend(first_seqs[act] if i == 0 else cont_seqs[act])
    return ids, prompt_len


def tabu_edge_from_failure(
    candidate: Sequence[str], step: Optional[int], reason: Optional[str]
) -> Optional[TabuEdge]:
    if step is None or reason is None:
        return None
    if reason == "goal_not_reached":
        return TabuEdge(tuple(candidate), EOS_ACTION)
    if reason in ("collision", "out_of_bounds") and 1 <= step <= len(candidate):
        act = candidate[step - 1]
        if act in CANONICAL_ACTIONS:
            return TabuEdge(tuple(candidate[: step - 1]), act)
    return None


# 统一 CPAT 解码入口：预填校验 -> 强制 no_repeat_ngram_size=0（避免 BART 截断合法重复动作）-> 解码后独立复核
@torch.no_grad()
def generate_cpat_candidates(
    planner: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    canvas_pos: Optional[torch.Tensor],
    *,
    prefix_actions: Sequence[str] = (),
    hard_bans: Iterable[TabuEdge] = (),
    soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
    soft_lambda: float = 0.0,
    num_beams: int = 1,
    num_return: int = 1,
    max_actions: int = 24,
    no_backtrack: bool = False,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Tuple[List[str], bool]]:
    """Run CPAT-constrained decoding with prefill validation & post-decode hard-ban audit."""
    ban_set = set(hard_bans)
    if not validate_prefill_against_cpat(prefix_actions, ban_set, max_actions, no_backtrack=no_backtrack):
        return []
    dec_ids_list, prompt_len = build_prefill_decoder_ids(tokenizer, planner.base, prefix_actions)
    dec_input = torch.tensor([dec_ids_list], dtype=torch.long, device=input_ids.device)
    proc = StatelessCPATLogitsProcessor(
        tokenizer,
        decoder_prompt_len=prompt_len,
        hard_bans=ban_set,
        soft_penalties=soft_penalties,
        soft_lambda=soft_lambda,
        max_actions=max_actions,
        no_backtrack=no_backtrack,
    )
    enc_out = planner.encode_inputs(input_ids, attention_mask, canvas_pos)
    rem_tokens = max(1, max_actions - len(prefix_actions) + 2)
    out = planner.base.generate(
        encoder_outputs=enc_out,
        attention_mask=attention_mask,
        decoder_input_ids=dec_input,
        logits_processor=LogitsProcessorList([proc]),
        max_new_tokens=rem_tokens,
        num_beams=max(num_beams, num_return),
        num_return_sequences=num_return,
        do_sample=False,
        no_repeat_ngram_size=0,
        early_stopping=(num_beams > 1),
    )
    if stats_out is not None:
        stats_out["hard_ban_hits"] = stats_out.get("hard_ban_hits", 0) + proc.hard_ban_hits
    results: List[Tuple[List[str], bool]] = []
    seen: Set[Tuple[str, ...]] = set()
    for row in out:
        seq = row.tolist()
        body = proc._extract_body_before_eos(seq)
        acts = parse_actions(tokenizer.decode(list(body), skip_special_tokens=True))
        ok = (not proc.is_sequence_infeasible(seq)) and validate_actions_against_cpat(
            acts, ban_set, max_actions, no_backtrack=no_backtrack
        )
        key = tuple(acts)
        if key not in seen:
            seen.add(key)
            results.append((acts, ok))
    return results


# 多尺度自适应分支表：破解 49.9% 延迟碰撞前缀锁死（Round 1 全局+局部首错；Round 2 全局+早回退）
def plan_branch_prefixes(
    candidate: Sequence[str],
    fail_step: Optional[int],
    fail_reason: Optional[str],
    round_idx: int,
    *,
    include_rewind_1: bool = True,
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Adaptive Multi-Scale CPAT branch schedule (Global + Step-k + Round-2 Rewind)."""
    branches: List[Tuple[str, Tuple[str, ...]]] = [("global_j0", ())]
    if fail_step is None or fail_reason is None:
        return branches
    if fail_reason == "goal_not_reached":
        safe = tuple(a for a in candidate if a in CANONICAL_ACTIONS)
        if round_idx == 1 and safe:
            branches.append(("gnr_continue", safe))
        elif round_idx >= 2 and len(safe) >= 2:
            branches.append(("gnr_rewind_2", safe[:-2]))
        return branches
    k = max(0, min(len(candidate), fail_step - 1))
    safe_pref = tuple(a for a in candidate[:k] if a in CANONICAL_ACTIONS)
    if round_idx == 1 and len(safe_pref) == k and k > 0:
        branches.append((f"local_j{k}", safe_pref))
    elif round_idx >= 2 and k >= 1:
        steps_back = (1, 2) if include_rewind_1 else (2,)
        for step_back in steps_back:
            j_rew = k - step_back
            if j_rew > 0 and len(safe_pref) >= j_rew:
                branches.append((f"rewind_j{j_rew}", safe_pref[:j_rew]))
    return branches


def reciprocal_candidate_from_reverse(rev_actions: Sequence[str]) -> List[str]:
    """Invert a reverse-planned (Goal -> Start) sequence back to forward (Start -> Goal)."""
    return reverse_invert_actions(rev_actions)
