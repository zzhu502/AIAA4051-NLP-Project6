# 控制规划器怎样改写路线。根据出错的位置决定从哪一步重写，并让模型尽量避开已经试过的错误走法。

"""Stateless-per-sequence CPAT prefix-action tabu LogitsProcessor, validated prefilled
prefix branching, PAD-safe multi-beam infeasibility verification, and Multi-Scale
Adaptive CPAT (Global + Step-k + Early Rewind k-2).
"""

from __future__ import annotations


from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .grid import CANONICAL_ACTIONS, ContractError, INVERSE_MOVE, reverse_invert_actions
from .prompts import get_action_token_tables, parse_actions

# CPAT 负责在规划器生成动作时调整选项。停止也算一种选择，过早停止时可以单独限制它。
EOS_ACTION = "<EOS>"


# 一条限制由“此前完整动作序列”和“下一步选择”组成。例如只限制走过 up 后的 right，其他地方仍能向右。
@dataclass(frozen=True)
class TabuEdge:
    prefix: Tuple[str, ...]
    action: str  # 四个标准方向之一，或停止符


# 分词器可能把一个动作切成多个 token。把已有输出拆成完整动作和末尾还没拼完的部分。
def _parse_token_prefix(
    content_ids: Sequence[int],
    first_seqs: Mapping[str, Tuple[int, ...]],
    cont_seqs: Mapping[str, Tuple[int, ...]],
) -> Optional[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    completed: List[str] = []
    pos, n = 0, len(content_ids)
    while pos < n:
        # 句首的词和带空格的后续词编码可能不同，按当前是否已有动作选择对应词表。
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
        # 如果这几个 token 能拼成某个方向词的开头，就留给下一轮继续写。完全匹配不上时返回 None。
        rem = tuple(content_ids[pos:])
        if any(len(seq) > len(rem) and seq[: len(rem)] == rem for seq in seq_map.values()):
            return tuple(completed), rem
        return None
    return tuple(completed), ()


# 保留允许的词的原始分数，其余都设为负无穷。这样模型下一步只能在允许范围内选词。
def _mask_exact_inplace(row_scores: torch.Tensor, allowed_ids: Sequence[int]) -> None:
    keep = row_scores[allowed_ids].clone()
    row_scores.fill_(float("-inf"))
    row_scores[allowed_ids] = keep


# 局部修复会先填入想保留的动作。若这段前缀本身已经违反限制，就放弃这一分支。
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
        # 开启 no_backtrack 时排除刚向左就立刻向右这类原地折返。
        if no_backtrack and i > 0 and act == INVERSE_MOVE[prefix_actions[i - 1]]:
            return False
        if TabuEdge(tuple(prefix_actions[:i]), act) in hard_bans:
            return False
    return True


# 完整候选比预填前缀多两项要求：至少要走一步，而且允许在这里停止。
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


# 模型每生成一个 token 就调用一次这个处理器。它调整下一个词的分数，实际是否到达终点仍需另外检查。
class StatelessCPATLogitsProcessor(LogitsProcessor):
    """Exact token-level 4-action grammar + CPAT hard-ban / soft-penalty processor.

    Stateless w.r.t. row_idx (beam-reorder safe), explicit decoder_prompt_len (prefill safe),
    and PAD-aware EOS slicing (BART multi-beam safe).
    """

    # 硬限制会直接剔除选择，软限制只扣分。两者都按“已走动作 + 下一动作”匹配。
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
        # 多条候选在搜索时会重新排序。按内容记住无法继续的前缀，换行之后仍能找到原来的那条路线。
        self.first_seqs, self.cont_seqs = get_action_token_tables(tokenizer)
        self.infeasible_prefixes: Set[Tuple[int, ...]] = set()
        self.hard_ban_hits: int = 0

    # 分别列出按动作语法能写的词，以及应用硬限制后还能写的词。稍后可以比较限制改变了几次选择。
    def _continuations(
        self, completed: Tuple[str, ...], rem: Tuple[int, ...]
    ) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        grammar: List[Tuple[str, int]] = []
        hard_ok: List[Tuple[str, int]] = []
        if len(completed) < self.max_actions:
            seq_map = self.first_seqs if not completed else self.cont_seqs
            # 如果启用了防折返，先去掉上一步的反方向，再看哪些词能接上当前残缺的 token。
            inv_prev = INVERSE_MOVE[completed[-1]] if (self.no_backtrack and completed) else None
            for act, seq in seq_map.items():
                if act == inv_prev:
                    continue
                if len(seq) > len(rem) and seq[: len(rem)] == rem:
                    tid = seq[len(rem)]
                    grammar.append((act, tid))
                    if TabuEdge(completed, act) not in self.hard_bans:
                        hard_ok.append((act, tid))
        # 只有在一个完整动作之后才能停止。尚未拼完一个词时不允许插入 EOS。
        if not rem and (len(completed) >= 1 or self.allow_empty):
            grammar.append((EOS_ACTION, self.eos_id))
            if TabuEdge(completed, EOS_ACTION) not in self.hard_bans:
                hard_ok.append((EOS_ACTION, self.eos_id))
        return grammar, hard_ok

    # 去掉解码器起始标记，在首个结束符处截断，再清掉末尾补齐长度的 PAD。
    def _extract_body_before_eos(self, seq_ids: Sequence[int]) -> Tuple[int, ...]:
        """Slice generated tokens strictly before the first EOS and drop trailing PAD tokens."""
        raw = [int(t) for t in seq_ids[self.decoder_prompt_len :]]
        if self.eos_id in raw:
            raw = raw[: raw.index(self.eos_id)]
        if self.pad_id is not None:
            while raw and raw[-1] == self.pad_id:
                raw.pop()
        return tuple(raw)

    # 生成结束后复查路线。被迫停止的死路、残缺的方向词以及违反约束的序列都不能当作正常候选。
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

    # scores 每行是一个候选对整个词表的打分。每次从当前行的实际内容恢复动作，避免依赖搜索时的行号。
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        vocab = int(scores.shape[-1])
        for row_idx in range(input_ids.shape[0]):
            raw = [int(t) for t in input_ids[row_idx, self.decoder_prompt_len :].tolist()]
            # 已结束的候选只保留结束符，让同批还没完成的候选继续生成。
            if self.eos_id in raw or (raw and self.pad_id is not None and raw[-1] == self.pad_id):
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            content = tuple(raw)
            if content in self.infeasible_prefixes:
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            # 遇到无法解析的内容就记下这个前缀并强制结束，后面复查时会把它识别出来。
            parsed = _parse_token_prefix(content, self.first_seqs, self.cont_seqs)
            if parsed is None:
                self.infeasible_prefixes.add(content)
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            completed, rem = parsed
            gram, hard_ok = self._continuations(completed, rem)
            gram_tids = sorted({tid for _, tid in gram if 0 <= tid < vocab})
            ok_tids = sorted({tid for _, tid in hard_ok if 0 <= tid < vocab})
            # 所有选择都被禁止时也要结束生成。记录原因可以区分被迫停止和主动结束。
            if not ok_tids:
                self.infeasible_prefixes.add(content)
                _mask_exact_inplace(scores[row_idx], [self.eos_id])
                continue
            # 统计原本得分最高的合法词被硬限制排除了多少次，帮助查看约束是否真正改变模型输出。
            if self.hard_bans and gram_tids:
                best_g = gram_tids[int(torch.argmax(scores[row_idx, gram_tids]).item())]
                if best_g not in ok_tids:
                    self.hard_ban_hits += 1
            _mask_exact_inplace(scores[row_idx], ok_tids)
            # 多个动作可能共享下一个 token。取最小惩罚，给仍能接出正常动作的分支保留机会。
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


# T5 和 BART 启动解码时需要的特殊标记可能不同，按模型配置构造开头。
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


# 局部修复先把保留的动作喂给解码器。prompt_len 只数模型的起始标记，让 CPAT 仍能检查保留的动作。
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


# 把“哪里错了”转为“下次在哪个前缀下调整哪一步”。没有可定位的反馈就不加限制。
def tabu_edge_from_failure(
    candidate: Sequence[str], step: Optional[int], reason: Optional[str]
) -> Optional[TabuEdge]:
    if step is None or reason is None:
        return None
    # 全程安全却没到终点，问题在于这时就停了。记录整条路线后的 EOS，让模型有机会继续走。
    if reason == "goal_not_reached":
        return TabuEdge(tuple(candidate), EOS_ACTION)
    # 例如第 3 步撞墙，保留前两步作前缀，记录下标为 2 的那个动作。
    if reason in ("collision", "out_of_bounds") and 1 <= step <= len(candidate):
        act = candidate[step - 1]
        if act in CANONICAL_ACTIONS:
            return TabuEdge(tuple(candidate[: step - 1]), act)
    return None


# 规划器生成候选的统一入口。每条结果是动作列表和约束检查标记，标记通过仍可能在实际地图上撞墙。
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
    # 先查预填动作，避免在已经违反硬限制的分支上浪费一次模型推理。
    ban_set = set(hard_bans)
    if not validate_prefill_against_cpat(prefix_actions, ban_set, max_actions, no_backtrack=no_backtrack):
        return []
    dec_ids_list, prompt_len = build_prefill_decoder_ids(tokenizer, planner.base, prefix_actions)
    dec_input = torch.tensor([dec_ids_list], dtype=torch.long, device=input_ids.device)
    # 将本次的硬限制、软惩罚和长度要求装进处理器，生成过程中每一步都会用到。
    proc = StatelessCPATLogitsProcessor(
        tokenizer,
        decoder_prompt_len=prompt_len,
        hard_bans=ban_set,
        soft_penalties=soft_penalties,
        soft_lambda=soft_lambda,
        max_actions=max_actions,
        no_backtrack=no_backtrack,
    )
    # 编码器先读题，解码器再接着已有前缀写剩余动作，并给结束符留位置。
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
    # 需要统计时，把这次生成改变首选动作的次数累加到当前任务记录中。
    if stats_out is not None:
        stats_out["hard_ban_hits"] = stats_out.get("hard_ban_hits", 0) + proc.hard_ban_hits
    results: List[Tuple[List[str], bool]] = []
    seen: Set[Tuple[str, ...]] = set()
    # 把模型输出还原成动作，再独立复查并去重。多条搜索分支有可能生成同一条路线。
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


# 每个分支都说明要保留多少步。保留得越少，规划器就越有机会从更早的地方改道。
def plan_branch_prefixes(
    candidate: Sequence[str],
    fail_step: Optional[int],
    fail_reason: Optional[str],
    round_idx: int,
    *,
    include_rewind_1: bool = True,
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Adaptive Multi-Scale CPAT branch schedule (Global + Step-k + Round-2 Rewind)."""
    # 始终允许从头重写。即使首错定位不准，也还有机会找到完全不同的走法。
    branches: List[Tuple[str, Tuple[str, ...]]] = [("global_j0", ())]
    if fail_step is None or fail_reason is None:
        return branches
    # 如果只是没走到终点，第一轮尝试接着走，下一轮可以删掉末尾两步再改写。
    if fail_reason == "goal_not_reached":
        safe = tuple(a for a in candidate if a in CANONICAL_ACTIONS)
        if round_idx == 1 and safe:
            branches.append(("gnr_continue", safe))
        elif round_idx >= 2 and len(safe) >= 2:
            branches.append(("gnr_rewind_2", safe[:-2]))
        return branches
    # 首错步号从 1 开始。第 4 步报错时，最多先保留前 3 个标准动作。
    k = max(0, min(len(candidate), fail_step - 1))
    safe_pref = tuple(a for a in candidate[:k] if a in CANONICAL_ACTIONS)
    if round_idx == 1 and len(safe_pref) == k and k > 0:
        branches.append((f"local_j{k}", safe_pref))
    elif round_idx >= 2 and k >= 1:
        # 撞墙可能是更早选错岔路造成的。再往前退一两步，空前缀已由全局分支覆盖。
        steps_back = (1, 2) if include_rewind_1 else (2,)
        for step_back in steps_back:
            j_rew = k - step_back
            if j_rew > 0 and len(safe_pref) >= j_rew:
                branches.append((f"rewind_j{j_rew}", safe_pref[:j_rew]))
    return branches


# 如果规划器交换起终点生成了路线，把动作逆序并逐个取反，才能拿回原地图检查。
def reciprocal_candidate_from_reverse(rev_actions: Sequence[str]) -> List[str]:
    """Invert a reverse-planned (Goal -> Start) sequence back to forward (Start -> Goal)."""
    return reverse_invert_actions(rev_actions)
