"""Decoupled V3 neural modules:
  1. SpatialPlanner: Seq2Seq + zero-init 2D canvas embeddings + local optimal-action
     set loss + training-only 4-neighbor Directional Affordance head.
  2. GroundedSurvivalVerifier: Encoder-Only (~110M) + zero-init 2D canvas embeddings +
     closed-loop Grid-Feedback GRU-192 + 1-Head Cross-Attention Grid Read +
     FP32-locked Factorized Survival-Hazard (3L+2) & 6-Class Endpoint Residual head +
     Step-to-Cell + suffix-isolated Map-Contrastive Twins pair-margin loss.

Supports exact chunk-wide denominator Gradient Accumulation across all loss terms.
"""

from __future__ import annotations

# =============================================================================
# 模块 4（v3/model.py）：解耦双模块神经架构（~333M 参数，零硬编码地图物理规则）
# 核心职责：
#   1. SpatialPlanner（~223M Seq2Seq）：专责规划（G）与修复（R），消除共享编码器梯度冲突
#   2. GroundedSurvivalVerifier（~110M Encoder-Only）：去除 12 层解码器，推理提速至 ~10.4ms
#      - 2D-NTM 3x3 Shift-Attention：由网络学习 3x3 局部移位核（F.unfold + bmm），零硬编码 MOVES
#      - Factorized Survival-Hazard（3L+2）：FP32 锁定精确生存-风险分解，全局概率和恒等于 1.0
#      - Step-to-Cell 空间接地监督（cell_lambda=1.0）：单因素消融验证的因果核心
# =============================================================================

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM

from .grid import ContractError, Coord, sha256_canon
from .prompts import CANVAS_CELLS, CANVAS_SIZE, format_official_verdict

END_AT_GOAL, END_ONE_UP, END_ONE_DOWN, END_ONE_LEFT, END_ONE_RIGHT, END_OTHER = 0, 1, 2, 3, 4, 5
ENDPOINT_TO_REM: Dict[int, Optional[str]] = {
    END_AT_GOAL: None,
    END_ONE_UP: "up 1",
    END_ONE_DOWN: "down 1",
    END_ONE_LEFT: "left 1",
    END_ONE_RIGHT: "right 1",
    END_OTHER: None,
}
STEP_SAFE, STEP_COLL, STEP_OOB, STEP_ILLEGAL = 0, 1, 2, 3
STEP_IDX_TO_REASON: Dict[int, str] = {1: "collision", 2: "out_of_bounds", 3: "illegal_action"}
REASON_TO_STEP_IDX: Dict[str, int] = {"collision": 1, "out_of_bounds": 2, "illegal_action": 3}


def compute_endpoint_class(last_pos: Coord, goal: Coord) -> int:
    delta = (goal[0] - last_pos[0], goal[1] - last_pos[1])
    table = {
        (0, 0): END_AT_GOAL,
        (-1, 0): END_ONE_UP,
        (1, 0): END_ONE_DOWN,
        (0, -1): END_ONE_LEFT,
        (0, 1): END_ONE_RIGHT,
    }
    return table.get(delta, END_OTHER)


def compute_head_init_sha256(model: nn.Module) -> str:
    """Digest exact bytes, shapes, & dtypes of newly initialized head parameters."""
    h = hashlib.sha256()
    head_ids = {id(p) for p in getattr(model, "new_head_parameters", lambda: [])()}
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if id(p) not in head_ids:
            continue
        t = p.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _build_sinusoidal_2d_coords(dim_per_axis: int = 16) -> torch.Tensor:
    """Fixed 2D sinusoidal positional encoding [81, 2*dim_per_axis] for 9x9 canvas cells."""
    half = dim_per_axis // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(100.0) / max(1, half)))
    rows = torch.arange(CANVAS_SIZE, dtype=torch.float32).repeat_interleave(CANVAS_SIZE)
    cols = torch.arange(CANVAS_SIZE, dtype=torch.float32).repeat(CANVAS_SIZE)
    r_ang = rows.unsqueeze(1) * freqs.unsqueeze(0)
    c_ang = cols.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(r_ang), torch.cos(r_ang), torch.sin(c_ang), torch.cos(c_ang)], dim=-1)


# 零初始化 2D (行, 列) 画布位置嵌入：仅注入 81 个画布 token，消除 T5 相对位置桶 24 的列对齐歧义
class Canvas2DPosEmbed(nn.Module):
    """Zero-initialized 2D (row, col) embedding added strictly to the 81 canvas tokens."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.row_emb = nn.Embedding(CANVAS_SIZE, d_model)
        self.col_emb = nn.Embedding(CANVAS_SIZE, d_model)
        nn.init.zeros_(self.row_emb.weight)
        nn.init.zeros_(self.col_emb.weight)
        self.register_buffer("cell_rows", torch.arange(CANVAS_SIZE).repeat_interleave(CANVAS_SIZE), persistent=False)
        self.register_buffer("cell_cols", torch.arange(CANVAS_SIZE).repeat(CANVAS_SIZE), persistent=False)

    def grid_bias(self) -> torch.Tensor:
        return self.row_emb(self.cell_rows) + self.col_emb(self.cell_cols)

    def apply_to_embeds(self, embeds: torch.Tensor, canvas_pos: Optional[torch.Tensor]) -> torch.Tensor:
        if canvas_pos is None:
            return embeds
        out = embeds.clone()
        bias = self.grid_bias().to(dtype=out.dtype, device=out.device)
        b_idx = torch.arange(out.shape[0], device=out.device).unsqueeze(1).expand(out.shape[0], CANVAS_CELLS)
        out[b_idx, canvas_pos] = out[b_idx, canvas_pos] + bias.unsqueeze(0)
        return out


def compute_planner_chunk_denominators(chunk: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Exact chunk-wide denominators for bit-exact Planner GA across variable micro-batches."""
    n_seq = sum(int(b["input_ids"].shape[0]) for b in chunk)
    n_aff = sum(
        int(((b["affordance_labels"].view(b["input_ids"].shape[0], -1) != -100).sum(dim=1) > 0).sum().item())
        for b in chunk
        if b.get("affordance_labels") is not None
    )
    return {"seq": max(1, n_seq), "aff": n_aff}


# 模块 A：独立 Seq2Seq 空间规划器（支持 alpha_unary 无数字空间提示，强制关闭 no_repeat_ngram_size）
class SpatialPlanner(nn.Module):
    """Dedicated Seq2Seq Planner (G + optional R) with set-loss & 4-neighbor affordance."""

    def __init__(
        self,
        model_name_or_model: Any,
        *,
        use_2d_pos: bool = True,
        use_affordance: bool = False,
        local_files_only: bool = True,
        revision: Optional[str] = None,
    ) -> None:
        super().__init__()
        if isinstance(model_name_or_model, str):
            self.base = AutoModelForSeq2SeqLM.from_pretrained(
                model_name_or_model, local_files_only=local_files_only, revision=revision
            )
        else:
            self.base = model_name_or_model
        for cfg_obj in (getattr(self.base, "generation_config", None), self.base.config):
            if cfg_obj is not None:
                if getattr(cfg_obj, "no_repeat_ngram_size", 0):
                    cfg_obj.no_repeat_ngram_size = 0
                if getattr(cfg_obj, "forced_bos_token_id", None) is not None:
                    cfg_obj.forced_bos_token_id = None
        self.d_model = int(self.base.config.d_model)
        self.use_2d_pos = bool(use_2d_pos)
        self.use_affordance = bool(use_affordance)
        self.pos_2d = Canvas2DPosEmbed(self.d_model) if self.use_2d_pos else None
        self.affordance_head = nn.Linear(self.d_model, 12) if self.use_affordance else None

    def backbone_parameters(self) -> List[nn.Parameter]:
        return list(self.base.parameters())

    def new_head_parameters(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        if self.pos_2d is not None:
            out.extend(self.pos_2d.parameters())
        if self.affordance_head is not None:
            out.extend(self.affordance_head.parameters())
        return out

    def encode_inputs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, canvas_pos: Optional[torch.Tensor]
    ) -> Any:
        embeds = self.base.get_input_embeddings()(input_ids)
        if self.pos_2d is not None and canvas_pos is not None:
            embeds = self.pos_2d.apply_to_embeds(embeds, canvas_pos)
        return self.base.get_encoder()(inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        *,
        canvas_pos: Optional[torch.Tensor] = None,
        opt_action_mask: Optional[torch.Tensor] = None,
        first_action_tids: Optional[Sequence[int]] = None,
        cont_action_tids: Optional[Sequence[int]] = None,
        set_loss_lambda: float = 0.0,
        affordance_labels: Optional[torch.Tensor] = None,
        affordance_lambda: float = 0.0,
        chunk_denoms: Optional[Mapping[str, int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        enc_out = self.encode_inputs(input_ids, attention_mask, canvas_pos)
        need_h = self.use_affordance and affordance_labels is not None and affordance_lambda > 0.0
        out = self.base(
            encoder_outputs=enc_out,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=need_h,
            return_dict=True,
        )
        logits = out.logits.float()
        bsz, seq_len, vocab = logits.shape
        per_tok = F.cross_entropy(
            logits.view(-1, vocab), labels.view(-1), ignore_index=-100, reduction="none"
        ).view(bsz, seq_len)
        valid_tok = (labels != -100).float()

        if set_loss_lambda > 0.0 and opt_action_mask is not None and first_action_tids and cont_action_tids:
            log_p = F.log_softmax(logits, dim=-1)
            f_t = torch.tensor(list(first_action_tids), dtype=torch.long, device=logits.device)
            c_t = torch.tensor(list(cont_action_tids), dtype=torch.long, device=logits.device)
            act_lp = torch.empty((bsz, seq_len, 4), dtype=logits.dtype, device=logits.device)
            act_lp[:, 0, :] = log_p[:, 0, f_t]
            if seq_len > 1:
                act_lp[:, 1:, :] = log_p[:, 1:, c_t]
            has_set = opt_action_mask.any(dim=-1) & (labels != -100)
            set_nll = -torch.logsumexp(act_lp.masked_fill(~opt_action_mask, -1e9), dim=-1)
            eff_ce = torch.where(has_set, (1.0 - set_loss_lambda) * per_tok + set_loss_lambda * set_nll, per_tok)
        else:
            eff_ce = per_tok

        seq_per_ex = (eff_ce * valid_tok).sum(dim=1) / valid_tok.sum(dim=1).clamp(min=1.0)
        d_seq = float(chunk_denoms["seq"]) if chunk_denoms is not None else float(bsz)
        main_loss = seq_per_ex.sum() / d_seq
        metrics: Dict[str, float] = {"ce_loss": float(main_loss.detach().item())}
        total = main_loss

        if need_h and self.affordance_head is not None and affordance_labels is not None:
            aff_m = (affordance_labels.view(bsz, -1) != -100).float()
            has_a = aff_m.sum(dim=1) > 0
            if has_a.any():
                aff_logits = self.affordance_head(out.decoder_hidden_states[-1].float()).view(bsz, seq_len, 4, 3)
                aff_per = F.cross_entropy(
                    aff_logits.view(-1, 3), affordance_labels.view(-1), ignore_index=-100, reduction="none"
                ).view(bsz, seq_len * 4)
                aff_ex = (aff_per * aff_m).sum(dim=1)[has_a] / aff_m.sum(dim=1)[has_a]
                d_aff = float(chunk_denoms["aff"]) if chunk_denoms is not None else float(has_a.sum().item())
                aff_loss = aff_ex.sum() / max(1.0, d_aff)
                total = total + affordance_lambda * aff_loss
                metrics["aff_loss"] = float(aff_loss.detach().item())
        return total, metrics


@dataclass(frozen=True)
class VerifierPrediction:
    valid: bool
    step: Optional[int]
    reason: Optional[str]
    p_valid: float
    verdict_str: str
    endpoint_class: int
    endpoint_conf: float
    outcome_probs: Tuple[float, ...]


def _extract_encoder_only(base_model: Any) -> Tuple[nn.Module, nn.Module, int]:
    if hasattr(base_model, "encoder") and hasattr(base_model, "shared"):
        return base_model.encoder, base_model.shared, int(base_model.config.d_model)
    if hasattr(base_model, "model") and hasattr(base_model.model, "encoder"):
        return base_model.model.encoder, base_model.model.shared, int(base_model.config.d_model)
    raise ContractError(f"Unsupported model for Encoder-Only extraction: {type(base_model)}")


# FP32 锁定的生存-风险（3L+2）联合对数概率分解：
#   P(valid) = (∏_{k=1}^L p_k(safe)) * p_end(AT_GOAL)
#   P(t, r)  = (∏_{k=1}^{t-1} p_k(safe)) * p_t(r)，全部 3L+2 个互斥结果严格归一和为 1.0
def factorized_survival_log_probs(
    step_logits: torch.Tensor,
    end_logits: torch.Tensor,
    step_mask: torch.Tensor,
    temperature: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32-locked exact Factorized Survival-Hazard (3L+2) log-probabilities (sum === 1.0)."""
    dev_type = step_logits.device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        s_log = step_logits.float()
        e_log = end_logits.float()
        temp = temperature.float().clamp(min=0.05, max=20.0)
        log_p_step = F.log_softmax(s_log / temp, dim=-1)
        log_p_end = F.log_softmax(e_log / temp, dim=-1)
        safe_lp = torch.where(step_mask, log_p_step[..., STEP_SAFE], torch.zeros_like(log_p_step[..., STEP_SAFE]))
        cum_incl = torch.cumsum(safe_lp, dim=1)
        zeros = torch.zeros((s_log.shape[0], 1), dtype=torch.float32, device=s_log.device)
        cum_before = torch.cat([zeros, cum_incl[:, :-1]], dim=1)
        total_safe = cum_incl[:, -1]
        lp_valid = total_safe + log_p_end[:, END_AT_GOAL]
        lp_gnr = total_safe + torch.logsumexp(log_p_end[:, 1:], dim=-1)
        lp_fail = cum_before.unsqueeze(-1) + log_p_step[..., 1:4]
    return lp_valid, lp_gnr, lp_fail, log_p_end


def outcome_to_flat_index(valid: bool, step: Optional[int], reason: Optional[str]) -> int:
    if valid:
        return 0
    if reason == "goal_not_reached":
        return 1
    assert step is not None and reason in REASON_TO_STEP_IDX
    return 2 + 3 * (step - 1) + (REASON_TO_STEP_IDX[reason] - 1)


def pack_flat_outcome_log_probs(
    lp_v: torch.Tensor, lp_g: torch.Tensor, lp_f: torch.Tensor, step_mask: torch.Tensor
) -> torch.Tensor:
    bsz, max_l, _ = lp_f.shape
    masked = lp_f.masked_fill(~step_mask.unsqueeze(-1), -1e9).reshape(bsz, 3 * max_l)
    return torch.cat([lp_v.unsqueeze(1), lp_g.unsqueeze(1), masked], dim=1)


# 梯度累积全块分母预统计：确保 NLL / Endpoint / Cell / Twins 四个子损失在微批次 GA 下与整批严格等价
def compute_verifier_chunk_denominators(chunk: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Exact chunk-wide denominators guaranteeing <1e-6 GA parity on NLL+End+Cell+Twins."""
    d_nll = sum(int(b["outcome_idx"].shape[0]) for b in chunk)
    d_end = sum(int((b["endpoint_cls"] != -100).sum().item()) for b in chunk if b.get("endpoint_cls") is not None)
    d_cell = sum(
        int(((b["cell_targets"] != -100).sum(dim=1) > 0).sum().item())
        for b in chunk
        if b.get("cell_targets") is not None
    )
    d_twin = sum(
        sum(
            1
            for ia, ib in b.get("twin_pairs", ())
            if int(b["outcome_idx"][ia].item()) != int(b["outcome_idx"][ib].item())
        )
        for b in chunk
    )
    return {"nll": max(1, d_nll), "end": d_end, "cell": d_cell, "twin": d_twin}


# 模块 B：独立 Encoder-Only 空间接地验证器（~110M，仅提取编码器 + 词嵌入，大幅降低显存与延迟）
class GroundedSurvivalVerifier(nn.Module):
    """Dedicated Encoder-Only (~110M) Spatial Verifier with closed-loop GRU & Survival-Hazard."""

    def __init__(
        self,
        model_name_or_base: Any,
        *,
        arch: str = "grounded_survival",
        gru_dim: int = 192,
        use_2d_pos: bool = True,
        local_files_only: bool = True,
        revision: Optional[str] = None,
    ) -> None:
        super().__init__()
        if arch not in ("linear", "grounded_survival"):
            raise ContractError(f"Unknown verifier arch {arch!r}")
        if isinstance(model_name_or_base, str):
            base = AutoModelForSeq2SeqLM.from_pretrained(
                model_name_or_base, local_files_only=local_files_only, revision=revision
            )
        else:
            base = model_name_or_base
        self.encoder, self.embed_tokens, self.d_model = _extract_encoder_only(base)
        self.arch, self.gru_dim = arch, int(gru_dim)
        self.pos_2d = Canvas2DPosEmbed(self.d_model) if use_2d_pos else None
        self.log_temperature = nn.Parameter(torch.zeros(()))
        if arch == "linear":
            self.step_head = nn.Linear(self.d_model, 4)
            self.end_head = nn.Linear(self.d_model, 6)
        else:
            g = self.gru_dim
            self.register_buffer("sin_2d", _build_sinusoidal_2d_coords(16), persistent=False)
            self.grid_proj = nn.Linear(self.d_model + 32, g)
            self.step_proj = nn.Linear(self.d_model, g)
            self.init_z = nn.Linear(2 * g, g)
            self.gru_cell = nn.GRUCell(2 * g, g)
            self.q_proj = nn.Linear(g, g)
            self.k_proj = nn.Linear(self.d_model, g)
            self.v_proj = nn.Linear(self.d_model + 32, g)
            self.k_2d = Canvas2DPosEmbed(g)
            self.shift_head = nn.Linear(g, 9)
            self.k_out = nn.Parameter(torch.randn(1, 1, g) * 0.02)
            self.v_out = nn.Parameter(torch.randn(1, 1, g) * 0.02)
            self.step_head = nn.Linear(2 * g, 4)
            self.end_head = nn.Linear(4 * g + 9, 6)
            self.register_buffer("_patch_dr", torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1]), persistent=False)
            self.register_buffer("_patch_dc", torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1]), persistent=False)

    def backbone_parameters(self) -> List[nn.Parameter]:
        seen, out = set(), []
        for p in list(self.encoder.parameters()) + list(self.embed_tokens.parameters()):
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    def new_head_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids and p is not self.log_temperature]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        canvas_pos: torch.Tensor,
        action_pos: torch.Tensor,
        step_mask: torch.Tensor,
        start_cell_idx: torch.Tensor,
        goal_cell_idx: torch.Tensor,
        *,
        apply_temperature: bool = False,
    ) -> Dict[str, torch.Tensor]:
        embeds = self.embed_tokens(input_ids)
        if self.pos_2d is not None:
            embeds = self.pos_2d.apply_to_embeds(embeds, canvas_pos)
        enc_h = self.encoder(
            inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state.float()
        bsz, max_l = action_pos.shape
        b_idx = torch.arange(bsz, device=enc_h.device)
        e_grid = enc_h[b_idx.unsqueeze(1), canvas_pos]
        h_steps = enc_h[b_idx.unsqueeze(1), action_pos]
        last_idx = step_mask.long().sum(dim=1).clamp(min=1) - 1
        attn_logits: Optional[torch.Tensor] = None

        with torch.autocast(device_type=enc_h.device.type, enabled=False):
            if self.arch == "linear":
                step_logits = self.step_head(h_steps)
                end_logits = self.end_head(h_steps[b_idx, last_idx])
            else:
                sin_b = self.sin_2d.unsqueeze(0).expand(bsz, -1, -1).to(dtype=e_grid.dtype, device=e_grid.device)
                e_grid_pos = torch.cat([e_grid, sin_b], dim=-1)
                g_mem, s_in = self.grid_proj(e_grid_pos), self.step_proj(h_steps)
                c_prev = g_mem[b_idx, start_cell_idx]
                c_goal = g_mem[b_idx, goal_cell_idx]
                z_prev = torch.tanh(self.init_z(torch.cat([c_prev, c_goal], dim=-1)))
                k_grid = self.k_proj(e_grid) + self.k_2d.grid_bias().unsqueeze(0)
                k_all = torch.cat([k_grid, self.k_out.expand(bsz, 1, -1)], dim=1)
                v_all = torch.cat([self.v_proj(e_grid_pos), self.v_out.expand(bsz, 1, -1)], dim=1)
                # --- 2D-NTM 3x3 局部移位注意力闭环追踪（零硬编码动作映射与碰撞物理）---
                p_grid = F.one_hot(start_cell_idx, CANVAS_CELLS).float().view(bsz, CANVAS_SIZE, CANVAS_SIZE)
                scale = float(self.gru_dim) ** -0.5
                zs, cs, attns = [], [], []
                for t in range(max_l):
                    # 1) 结合当前动作表征 s_in 与上一格点读出 c_prev 更新隐状态 z_new
                    z_new = self.gru_cell(torch.cat([s_in[:, t], c_prev], dim=-1), z_prev)
                    # 2) 纯神经网络预测 3x3 移位分布 k_3x3，经 unfold+bmm 平移空间概率图 p_grid
                    k_3x3 = F.softmax(self.shift_head(z_new), dim=-1)
                    patches = F.unfold(p_grid.unsqueeze(1), kernel_size=3, padding=1)
                    p_sh = torch.bmm(k_3x3.unsqueeze(1), patches).squeeze(1)
                    p_out = (1.0 - p_sh.sum(dim=-1, keepdim=True)).clamp(min=0.0)
                    p_ntm = torch.cat([p_sh, p_out], dim=-1)
                    # 3) 融合微量内容注意力修正，读出当前格点状态 c_new 并更新追踪分布
                    q_t = self.q_proj(z_new).unsqueeze(1)
                    content_log = torch.bmm(q_t, k_all.transpose(1, 2)).squeeze(1) * scale
                    a_log = torch.log(p_ntm.clamp(min=1e-7)) + 0.1 * content_log
                    p_all = F.softmax(a_log, dim=-1)
                    c_new = torch.bmm(p_all.unsqueeze(1), v_all).squeeze(1)
                    p_next = p_all[:, :CANVAS_CELLS].view(bsz, CANVAS_SIZE, CANVAS_SIZE)
                    m = step_mask[:, t]
                    z_prev = torch.where(m.unsqueeze(-1), z_new, z_prev)
                    c_prev = torch.where(m.unsqueeze(-1), c_new, c_prev)
                    p_grid = torch.where(m.view(bsz, 1, 1), p_next, p_grid)
                    zs.append(z_prev)
                    cs.append(c_prev)
                    attns.append(a_log)
                attn_logits = torch.stack(attns, dim=1)
                step_logits = self.step_head(torch.cat([torch.stack(zs, dim=1), torch.stack(cs, dim=1)], dim=-1))
                # 提取目标点周围 3x3 概率邻域 patch，辅助 6 类终点残差分类头判断是否到达或差一步
                p_pad = F.pad(p_grid, (1, 1, 1, 1))
                gr, gc = goal_cell_idx // CANVAS_SIZE, goal_cell_idx % CANVAS_SIZE
                g_patch = p_pad[
                    b_idx.unsqueeze(1),
                    gr.unsqueeze(1) + 1 + self._patch_dr,
                    gc.unsqueeze(1) + 1 + self._patch_dc,
                ]
                end_in = torch.cat([z_prev, c_prev, c_goal, c_prev - c_goal, g_patch], dim=-1)
                end_logits = self.end_head(end_in)

            temp = torch.exp(self.log_temperature) if apply_temperature else torch.ones((), device=enc_h.device)
            lp_v, lp_g, lp_f, lp_e = factorized_survival_log_probs(step_logits, end_logits, step_mask, temp)
            flat_lp = pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, step_mask)

        return {
            "flat_log_probs": flat_lp,
            "step_logits": step_logits,
            "end_logits": end_logits,
            "log_p_valid": lp_v,
            "log_p_gnr": lp_g,
            "log_p_fail": lp_f,
            "log_p_end": lp_e,
            "attn_logits": attn_logits,
        }

    def compute_loss(
        self,
        batch: Dict[str, Any],
        *,
        cell_lambda: float = 0.5,
        end_lambda: float = 0.2,
        twin_lambda: float = 0.5,
        twin_margin: float = 1.0,
        chunk_denoms: Optional[Mapping[str, int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(
            batch["input_ids"],
            batch["attention_mask"],
            batch["canvas_pos"],
            batch["action_pos"],
            batch["step_mask"],
            batch["start_cell_idx"],
            batch["goal_cell_idx"],
        )
        flat_lp, targets = out["flat_log_probs"], batch["outcome_idx"]
        bsz, max_l = batch["step_mask"].shape
        denoms = chunk_denoms if chunk_denoms is not None else compute_verifier_chunk_denominators([batch])

        nll = F.nll_loss(flat_lp, targets, reduction="sum") / float(denoms["nll"])
        total, metrics = nll, {"nll": float(nll.detach().item())}

        end_t = batch.get("endpoint_cls")
        if end_t is not None and end_lambda > 0.0 and denoms["end"] > 0 and (end_t != -100).any():
            el = F.nll_loss(out["log_p_end"], end_t, ignore_index=-100, reduction="sum") / float(denoms["end"])
            total = total + end_lambda * el
            metrics["end_loss"] = float(el.detach().item())

        # Step-to-Cell 逐步空间定位监督（仅训练期启用，推理 0 开销；消融实验将其由 1.0 置为 0.0）
        ct = batch.get("cell_targets")
        if out["attn_logits"] is not None and ct is not None and cell_lambda > 0.0 and denoms["cell"] > 0:
            cm = (ct != -100).float()
            has_c = cm.sum(dim=1) > 0
            if has_c.any():
                cl_per = F.cross_entropy(
                    out["attn_logits"].reshape(-1, CANVAS_CELLS + 1),
                    ct.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(ct)
                cl = ((cl_per * cm).sum(dim=1)[has_c] / cm.sum(dim=1)[has_c]).sum() / float(denoms["cell"])
                total = total + cell_lambda * cl
                metrics["cell_loss"] = float(cl.detach().item())

        # Suffix-isolated Twins loss: detach post-first-error steps & end_logits on early-error rows (P1-07).
        pairs = batch.get("twin_pairs")
        if pairs and twin_lambda > 0.0 and denoms["twin"] > 0:
            early_err = targets >= 2
            fail_idx = torch.where(early_err, (targets - 2) // 3, torch.full_like(targets, max_l))
            t_grid = torch.arange(max_l, device=targets.device).unsqueeze(0).expand(bsz, max_l)
            is_suffix = t_grid > fail_idx.unsqueeze(1)
            s_tw = torch.where(is_suffix.unsqueeze(-1), out["step_logits"].detach(), out["step_logits"])
            e_tw = torch.where(early_err.unsqueeze(-1), out["end_logits"].detach(), out["end_logits"])
            ones = torch.ones((), device=targets.device)
            lp_v, lp_g, lp_f, _ = factorized_survival_log_probs(s_tw, e_tw, batch["step_mask"], ones)
            flat_tw = pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, batch["step_mask"])
            pair_losses = []
            for ia, ib in pairs:
                ya, yb = int(targets[ia].item()), int(targets[ib].item())
                if ya != yb and max(ya, yb) < flat_tw.shape[1]:
                    la = F.relu(twin_margin - (flat_tw[ia, ya] - flat_tw[ia, yb]))
                    lb = F.relu(twin_margin - (flat_tw[ib, yb] - flat_tw[ib, ya]))
                    pair_losses.append(la + lb)
            if pair_losses:
                tl = torch.stack(pair_losses).sum() / float(denoms["twin"])
                total = total + twin_lambda * tl
                metrics["twin_loss"] = float(tl.detach().item())
        return total, metrics

    @torch.no_grad()
    def decode_predictions(self, out: Dict[str, torch.Tensor], lengths: Sequence[int]) -> List[VerifierPrediction]:
        flat_p = torch.exp(out["flat_log_probs"]).cpu()
        end_p = torch.exp(out["log_p_end"]).cpu()
        preds: List[VerifierPrediction] = []
        for i, L in enumerate(lengths):
            probs = flat_p[i, : 3 * L + 2]
            best = int(torch.argmax(probs).item())
            if best == 0:
                valid, step, reason = True, None, None
            elif best == 1:
                valid, step, reason = False, L + 1, "goal_not_reached"
            else:
                valid = False
                step = (best - 2) // 3 + 1
                reason = STEP_IDX_TO_REASON[((best - 2) % 3) + 1]
            ep = int(torch.argmax(end_p[i]).item())
            preds.append(
                VerifierPrediction(
                    valid=valid,
                    step=step,
                    reason=reason,
                    p_valid=float(probs[0].item()),
                    verdict_str=format_official_verdict(valid, step, reason),
                    endpoint_class=ep,
                    endpoint_conf=float(end_p[i, ep].item()),
                    outcome_probs=tuple(float(x) for x in probs.tolist()),
                )
            )
        return preds
