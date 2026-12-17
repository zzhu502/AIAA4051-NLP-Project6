# 定义两个模型和它们的学习目标。规划器负责写路线和改路线，验证器负责跟踪每一步的位置，判断哪里走错了。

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

# 规划器写路线，验证器检查路线。验证器把“所有动作都能走”之后的落点细分，便于给规划器修复提示。
END_AT_GOAL, END_ONE_UP, END_ONE_DOWN, END_ONE_LEFT, END_ONE_RIGHT, END_OTHER = 0, 1, 2, 3, 4, 5
# 如果只差一步，把对应的类别翻译成动作。例如离终点还差向上一步，就能在修复提示里给出 up。
ENDPOINT_TO_REM: Dict[int, Optional[str]] = {
    END_AT_GOAL: None,
    END_ONE_UP: "up 1",
    END_ONE_DOWN: "down 1",
    END_ONE_LEFT: "left 1",
    END_ONE_RIGHT: "right 1",
    END_OTHER: None,
}
# 每一步有四种判断：安全、碰撞、越界、非法动作。安全意味着要继续看后面的动作。
STEP_SAFE, STEP_COLL, STEP_OOB, STEP_ILLEGAL = 0, 1, 2, 3
STEP_IDX_TO_REASON: Dict[int, str] = {1: "collision", 2: "out_of_bounds", 3: "illegal_action"}
REASON_TO_STEP_IDX: Dict[str, int] = {"collision": 1, "out_of_bounds": 2, "illegal_action": 3}


# 从最后安全位置看终点，分成已到达、还差上下左右一步、其他情况，共六类。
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


# 只给新加的网络层计算初始参数指纹。比较两次实验时，可以检查它们是否从同样的随机初值开始。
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


# 给每个格子做一份固定的行列编码。即使一大片空格都写作 O，也能用坐标区分它们。
def _build_sinusoidal_2d_coords(dim_per_axis: int = 16) -> torch.Tensor:
    """Fixed 2D sinusoidal positional encoding [81, 2*dim_per_axis] for 9x9 canvas cells."""
    half = dim_per_axis // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(100.0) / max(1, half)))
    rows = torch.arange(CANVAS_SIZE, dtype=torch.float32).repeat_interleave(CANVAS_SIZE)
    cols = torch.arange(CANVAS_SIZE, dtype=torch.float32).repeat(CANVAS_SIZE)
    r_ang = rows.unsqueeze(1) * freqs.unsqueeze(0)
    c_ang = cols.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(r_ang), torch.cos(r_ang), torch.sin(c_ang), torch.cos(c_ang)], dim=-1)


# 另一种可学习的位置信息。每格的向量由一份行向量和一份列向量相加得到。
class Canvas2DPosEmbed(nn.Module):
    """Zero-initialized 2D (row, col) embedding added strictly to the 81 canvas tokens."""

    # 从零开始，这样训练刚开始时不会改变预训练模型原有的词向量。
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.row_emb = nn.Embedding(CANVAS_SIZE, d_model)
        self.col_emb = nn.Embedding(CANVAS_SIZE, d_model)
        nn.init.zeros_(self.row_emb.weight)
        nn.init.zeros_(self.col_emb.weight)
        self.register_buffer("cell_rows", torch.arange(CANVAS_SIZE).repeat_interleave(CANVAS_SIZE), persistent=False)
        self.register_buffer("cell_cols", torch.arange(CANVAS_SIZE).repeat(CANVAS_SIZE), persistent=False)

    # 按画布从左到右、从上到下的顺序，生成所有格子的行列向量。
    def grid_bias(self) -> torch.Tensor:
        return self.row_emb(self.cell_rows) + self.col_emb(self.cell_cols)

    # canvas_pos 指向输入文本里的格子。只修改这些位置，任务说明、行分隔符和动作词都保持原来的向量。
    def apply_to_embeds(self, embeds: torch.Tensor, canvas_pos: Optional[torch.Tensor]) -> torch.Tensor:
        if canvas_pos is None:
            return embeds
        out = embeds.clone()
        bias = self.grid_bias().to(dtype=out.dtype, device=out.device)
        b_idx = torch.arange(out.shape[0], device=out.device).unsqueeze(1).expand(out.shape[0], CANVAS_CELLS)
        out[b_idx, canvas_pos] = out[b_idx, canvas_pos] + bias.unsqueeze(0)
        return out


# 几个小批次合起来更新一次参数。预先算好整组有多少样本，防止最后一个较小的批次被赋予过高权重。
def compute_planner_chunk_denominators(chunk: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Exact chunk-wide denominators for bit-exact Planner GA across variable micro-batches."""
    n_seq = sum(int(b["input_ids"].shape[0]) for b in chunk)
    n_aff = sum(
        int(((b["affordance_labels"].view(b["input_ids"].shape[0], -1) != -100).sum(dim=1) > 0).sum().item())
        for b in chunk
        if b.get("affordance_labels") is not None
    )
    return {"seq": max(1, n_seq), "aff": n_aff}


# 规划器既做生成题也做修复题。两种输入的提示不同，训练目标都是从原起点走到终点的完整动作序列。
class SpatialPlanner(nn.Module):
    """Dedicated Seq2Seq Planner (G + optional R) with set-loss & 4-neighbor affordance."""

    # 传模型名时加载预训练参数，测试时也可以直接传入一个小模型对象。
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
        # 一条直路可能需要连续四次 right。取消通用文本生成的防重复设置，让动作约束由 cpat.py 控制。
        for cfg_obj in (getattr(self.base, "generation_config", None), self.base.config):
            if cfg_obj is not None:
                if getattr(cfg_obj, "no_repeat_ngram_size", 0):
                    cfg_obj.no_repeat_ngram_size = 0
                if getattr(cfg_obj, "forced_bos_token_id", None) is not None:
                    cfg_obj.forced_bos_token_id = None
        self.d_model = int(self.base.config.d_model)
        self.use_2d_pos = bool(use_2d_pos)
        self.use_affordance = bool(use_affordance)
        # 不同实验可以额外学习画布位置或四邻格状态。最终 alpha_unary 规划器没有启用这两个分支。
        self.pos_2d = Canvas2DPosEmbed(self.d_model) if self.use_2d_pos else None
        self.affordance_head = nn.Linear(self.d_model, 12) if self.use_affordance else None

    # 这些预训练参数也会被优化器更新，这就是对基础模型做微调。
    def backbone_parameters(self) -> List[nn.Parameter]:
        return list(self.base.parameters())

    # 新加的网络层单独收集，训练器可以给它们设置与预训练部分不同的学习率。
    def new_head_parameters(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        if self.pos_2d is not None:
            out.extend(self.pos_2d.parameters())
        if self.affordance_head is not None:
            out.extend(self.affordance_head.parameters())
        return out

    # 把题目里的 token 编号变成向量，再交给编码器理解整道题。生成新路线和计算训练损失共用这一步。
    def encode_inputs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, canvas_pos: Optional[torch.Tensor]
    ) -> Any:
        embeds = self.base.get_input_embeddings()(input_ids)
        if self.pos_2d is not None and canvas_pos is not None:
            embeds = self.pos_2d.apply_to_embeds(embeds, canvas_pos)
        return self.base.get_encoder()(inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True)

    # 计算规划器这批答案偏离参考路线的程度。labels 给出每一步应当预测的动作以及最后的停止符。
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
        # 编码器读题，解码器在训练时利用参考答案的前文预测下一个词。辅助任务才需要保留解码器中间输出。
        enc_out = self.encode_inputs(input_ids, attention_mask, canvas_pos)
        need_h = self.use_affordance and affordance_labels is not None and affordance_lambda > 0.0
        out = self.base(
            encoder_outputs=enc_out,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=need_h,
            return_dict=True,
        )
        # logits 的三个维度分别是样本、输出位置、词表。正确动作分到的概率越低，交叉熵惩罚越大。
        logits = out.logits.float()
        bsz, seq_len, vocab = logits.shape
        per_tok = F.cross_entropy(
            logits.view(-1, vocab), labels.view(-1), ignore_index=-100, reduction="none"
        ).view(bsz, seq_len)
        # 不同路线补齐到相同长度后，用 -100 标记的空位不参与计算。
        valid_tok = (labels != -100).float()

        # 可选实验：某一步有多种同样短的走法时，把这些方向的概率加起来，允许模型选另一条最短路。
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

        # 先在每条路线内部平均，再按样本数平均。这样长路线不会仅仅因为动作多就在训练中占更大的比重。
        seq_per_ex = (eff_ce * valid_tok).sum(dim=1) / valid_tok.sum(dim=1).clamp(min=1.0)
        d_seq = float(chunk_denoms["seq"]) if chunk_denoms is not None else float(bsz)
        main_loss = seq_per_ex.sum() / d_seq
        metrics: Dict[str, float] = {"ce_loss": float(main_loss.detach().item())}
        total = main_loss

        # 可选辅助题：每一步都判断四个邻格是空地、障碍还是越界，所以输出有 4×3 个分数。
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
        # total 用来反向传播，metrics 给训练日志记录各项损失。
        return total, metrics


# 交给修复流程的判断结果。verdict_str 可直接写进提示词，p_valid 可用来比较候选路线。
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


# 验证器只需要理解已有的地图和路线。按 T5 或 BART 的内部结构取出编码器和词向量层。
def _extract_encoder_only(base_model: Any) -> Tuple[nn.Module, nn.Module, int]:
    if hasattr(base_model, "encoder") and hasattr(base_model, "shared"):
        return base_model.encoder, base_model.shared, int(base_model.config.d_model)
    if hasattr(base_model, "model") and hasattr(base_model.model, "encoder"):
        return base_model.model.encoder, base_model.model.shared, int(base_model.config.d_model)
    raise ContractError(f"Unsupported model for Encoder-Only extraction: {type(base_model)}")


# 把每一步的判断合成一条路线的结果。长度 L 对应 3L 种“首次出错”以及走完后的成功、未到达两种结果。
def factorized_survival_log_probs(
    step_logits: torch.Tensor,
    end_logits: torch.Tensor,
    step_mask: torch.Tensor,
    temperature: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32-locked exact Factorized Survival-Hazard (3L+2) log-probabilities (sum === 1.0)."""
    # 很多小概率连乘容易损失精度。这里用 32 位浮点数，在对数空间里用加法代替连乘。
    dev_type = step_logits.device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        s_log = step_logits.float()
        e_log = end_logits.float()
        # 温度用来调整预测的把握程度。同样一组分数，温度越高，分给各类的概率越接近。
        temp = temperature.float().clamp(min=0.05, max=20.0)
        log_p_step = F.log_softmax(s_log / temp, dim=-1)
        log_p_end = F.log_softmax(e_log / temp, dim=-1)
        # 把补齐位置的对数概率设为 0，相当于乘以 1。它们不会改变路线的有效概率。
        safe_lp = torch.where(step_mask, log_p_step[..., STEP_SAFE], torch.zeros_like(log_p_step[..., STEP_SAFE]))
        cum_incl = torch.cumsum(safe_lp, dim=1)
        zeros = torch.zeros((s_log.shape[0], 1), dtype=torch.float32, device=s_log.device)
        # 例如要算“第 3 步首次撞墙”，先取前两步都安全的概率，再乘第 3 步撞墙的概率。
        cum_before = torch.cat([zeros, cum_incl[:, :-1]], dim=1)
        total_safe = cum_incl[:, -1]
        # 所有动作都安全时，再看落点。把四个相差一步的方向和其他未到达情况合并成 goal_not_reached。
        lp_valid = total_safe + log_p_end[:, END_AT_GOAL]
        lp_gnr = total_safe + torch.logsumexp(log_p_end[:, 1:], dim=-1)
        lp_fail = cum_before.unsqueeze(-1) + log_p_step[..., 1:4]
    return lp_valid, lp_gnr, lp_fail, log_p_end


# 给训练真值编号。0 表示成功，1 表示停错位置，从 2 开始每三个编号对应同一步的三种错误。
def outcome_to_flat_index(valid: bool, step: Optional[int], reason: Optional[str]) -> int:
    if valid:
        return 0
    if reason == "goal_not_reached":
        return 1
    assert step is not None and reason in REASON_TO_STEP_IDX
    return 2 + 3 * (step - 1) + (REASON_TO_STEP_IDX[reason] - 1)


# 把结果按上面的编号排成一行。填充出来的动作没有真实含义，用极小分数排除它们。
def pack_flat_outcome_log_probs(
    lp_v: torch.Tensor, lp_g: torch.Tensor, lp_f: torch.Tensor, step_mask: torch.Tensor
) -> torch.Tensor:
    bsz, max_l, _ = lp_f.shape
    masked = lp_f.masked_fill(~step_mask.unsqueeze(-1), -1e9).reshape(bsz, 3 * max_l)
    return torch.cat([lp_v.unsqueeze(1), lp_g.unsqueeze(1), masked], dim=1)


# 四项训练目标的有效样本数不同。例如撞墙后没有真实终点标签，因此需要分别计算平均值的分母。
def compute_verifier_chunk_denominators(chunk: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Exact chunk-wide denominators guaranteeing <1e-6 GA parity on NLL+End+Cell+Twins."""
    d_nll = sum(int(b["outcome_idx"].shape[0]) for b in chunk)
    d_end = sum(int((b["endpoint_cls"] != -100).sum().item()) for b in chunk if b.get("endpoint_cls") is not None)
    d_cell = sum(
        int(((b["cell_targets"] != -100).sum(dim=1) > 0).sum().item())
        for b in chunk
        if b.get("cell_targets") is not None
    )
    # 成对比较只使用两条标签不同的样本。标签一样时没有可以学习的差异。
    d_twin = sum(
        sum(
            1
            for ia, ib in b.get("twin_pairs", ())
            if int(b["outcome_idx"][ia].item()) != int(b["outcome_idx"][ib].item())
        )
        for b in chunk
    )
    return {"nll": max(1, d_nll), "end": d_end, "cell": d_cell, "twin": d_twin}


# 验证器读入地图和已有路线，输出首错位置、错误原因、到达终点的概率。这里定义网络，逐步检查在 forward。
class GroundedSurvivalVerifier(nn.Module):
    """Dedicated Encoder-Only (~110M) Spatial Verifier with closed-loop GRU & Survival-Hazard."""

    # linear 是简单对照模型。grounded_survival 会在读每个动作时更新对当前位置的估计。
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
        # 复用预训练模型理解文本的能力，额外建立下面的位置跟踪层和分类层。
        self.encoder, self.embed_tokens, self.d_model = _extract_encoder_only(base)
        self.arch, self.gru_dim = arch, int(gru_dim)
        self.pos_2d = Canvas2DPosEmbed(self.d_model) if use_2d_pos else None
        self.log_temperature = nn.Parameter(torch.zeros(()))
        # 简单基线直接从编码后的动作向量判断每一步，再用最后一步判断终点。
        if arch == "linear":
            self.step_head = nn.Linear(self.d_model, 4)
            self.end_head = nn.Linear(self.d_model, 6)
        else:
            # 将格子特征和动作特征转换到相同维数。GRU 像一份逐步更新的记忆，保留前面走过的路线信息。
            g = self.gru_dim
            self.register_buffer("sin_2d", _build_sinusoidal_2d_coords(16), persistent=False)
            self.grid_proj = nn.Linear(self.d_model + 32, g)
            self.step_proj = nn.Linear(self.d_model, g)
            self.init_z = nn.Linear(2 * g, g)
            self.gru_cell = nn.GRUCell(2 * g, g)
            # 查询向量 q 用来给各格子的键 k 打分，值 v 保存这一格能读出的内容。
            self.q_proj = nn.Linear(g, g)
            self.k_proj = nn.Linear(self.d_model, g)
            self.v_proj = nn.Linear(self.d_model + 32, g)
            self.k_2d = Canvas2DPosEmbed(g)
            # 周围 3×3 一共九个位置。网络学习怎样把上一步的位置概率分配过去，另留一个位置表示画布外。
            self.shift_head = nn.Linear(g, 9)
            self.k_out = nn.Parameter(torch.randn(1, 1, g) * 0.02)
            self.v_out = nn.Parameter(torch.randn(1, 1, g) * 0.02)
            # 一个分类层逐步判安全或错误，另一个结合终点附近九格的信息预测最后停在哪一类位置。
            self.step_head = nn.Linear(2 * g, 4)
            self.end_head = nn.Linear(4 * g + 9, 6)
            self.register_buffer("_patch_dr", torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1]), persistent=False)
            self.register_buffer("_patch_dc", torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1]), persistent=False)

    # 编码器可能共用词向量层。按参数对象去重，避免优化器重复更新同一份参数。
    def backbone_parameters(self) -> List[nn.Parameter]:
        seen, out = set(), []
        for p in list(self.encoder.parameters()) + list(self.embed_tokens.parameters()):
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    # 剩下的新增层独立设置学习率。温度参数留给开发集校准阶段单独调整。
    def new_head_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids and p is not self.log_temperature]

    # 沿一条候选路线做一次前向计算。模型能看到题目和动作，真实轨迹只在后面的 compute_loss 里用来打分。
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
        # 先给整段输入编码。地图和候选动作在同一段文字中，编码器可以同时读取两边的信息。
        embeds = self.embed_tokens(input_ids)
        if self.pos_2d is not None:
            embeds = self.pos_2d.apply_to_embeds(embeds, canvas_pos)
        enc_h = self.encoder(
            inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state.float()
        # 用 prompts.py 记录的下标分离两组向量。e_grid 每题有 81 个格子，h_steps 每题有最多 max_l 步。
        bsz, max_l = action_pos.shape
        b_idx = torch.arange(bsz, device=enc_h.device)
        e_grid = enc_h[b_idx.unsqueeze(1), canvas_pos]
        h_steps = enc_h[b_idx.unsqueeze(1), action_pos]
        # 一批路线的长度可能不同。按真实步数找最后一步，避免把填充当成终点。
        last_idx = step_mask.long().sum(dim=1).clamp(min=1) - 1
        attn_logits: Optional[torch.Tensor] = None

        with torch.autocast(device_type=enc_h.device.type, enabled=False):
            if self.arch == "linear":
                step_logits = self.step_head(h_steps)
                end_logits = self.end_head(h_steps[b_idx, last_idx])
            else:
                # 给格子补上二维坐标，再从起点和终点取出特征，初始化第一步之前的记忆。
                sin_b = self.sin_2d.unsqueeze(0).expand(bsz, -1, -1).to(dtype=e_grid.dtype, device=e_grid.device)
                e_grid_pos = torch.cat([e_grid, sin_b], dim=-1)
                g_mem, s_in = self.grid_proj(e_grid_pos), self.step_proj(h_steps)
                c_prev = g_mem[b_idx, start_cell_idx]
                c_goal = g_mem[b_idx, goal_cell_idx]
                z_prev = torch.tanh(self.init_z(torch.cat([c_prev, c_goal], dim=-1)))
                # 为每格准备可匹配的键和可读取的值，最后加上代表画布外的第 82 个位置。
                k_grid = self.k_proj(e_grid) + self.k_2d.grid_bias().unsqueeze(0)
                k_all = torch.cat([k_grid, self.k_out.expand(bsz, 1, -1)], dim=1)
                v_all = torch.cat([self.v_proj(e_grid_pos), self.v_out.expand(bsz, 1, -1)], dim=1)
                # 一开始确定在起点，所以起点格子的概率为 1，其余为 0。后续每步都从上一张概率图更新。
                p_grid = F.one_hot(start_cell_idx, CANVAS_CELLS).float().view(bsz, CANVAS_SIZE, CANVAS_SIZE)
                scale = float(self.gru_dim) ** -0.5
                zs, cs, attns = [], [], []
                # 逐个读取候选动作。下面的循环在同一时间处理这一批路线的第 t 个动作。
                for t in range(max_l):
                    # 根据当前动作、上次读到的格子和之前的记忆，更新 GRU 隐状态。
                    z_new = self.gru_cell(torch.cat([s_in[:, t], c_prev], dim=-1), z_prev)
                    # 第一步，预测九个平移权重。unfold 取出每格周围的 3×3 区域，bmm 用权重把它们加起来。
                    k_3x3 = F.softmax(self.shift_head(z_new), dim=-1)
                    patches = F.unfold(p_grid.unsqueeze(1), kernel_size=3, padding=1)
                    p_sh = torch.bmm(k_3x3.unsqueeze(1), patches).squeeze(1)
                    # 平移后落在 9×9 范围外的概率单独保存。原地图外但还在画布上的位置是 W 墙格。
                    p_out = (1.0 - p_sh.sum(dim=-1, keepdim=True)).clamp(min=0.0)
                    p_ntm = torch.cat([p_sh, p_out], dim=-1)
                    # 第二步，用当前记忆和格子内容的匹配程度小幅修正位置估计，再归一化为概率。
                    q_t = self.q_proj(z_new).unsqueeze(1)
                    content_log = torch.bmm(q_t, k_all.transpose(1, 2)).squeeze(1) * scale
                    a_log = torch.log(p_ntm.clamp(min=1e-7)) + 0.1 * content_log
                    p_all = F.softmax(a_log, dim=-1)
                    # 第三步，用这些概率加权读取格子内容。把结果和新的位置分布交给下一步。
                    c_new = torch.bmm(p_all.unsqueeze(1), v_all).squeeze(1)
                    p_next = p_all[:, :CANVAS_CELLS].view(bsz, CANVAS_SIZE, CANVAS_SIZE)
                    # 短路线已经走完时保留它的最后状态，让同批其他更长的路线继续更新。
                    m = step_mask[:, t]
                    z_prev = torch.where(m.unsqueeze(-1), z_new, z_prev)
                    c_prev = torch.where(m.unsqueeze(-1), c_new, c_prev)
                    p_grid = torch.where(m.view(bsz, 1, 1), p_next, p_grid)
                    zs.append(z_prev)
                    cs.append(c_prev)
                    attns.append(a_log)
                # 把每步的定位分数保存下来供训练监督，再用记忆和格子内容判断每一步是否安全。
                attn_logits = torch.stack(attns, dim=1)
                step_logits = self.step_head(torch.cat([torch.stack(zs, dim=1), torch.stack(cs, dim=1)], dim=-1))
                # 以终点为中心取九格概率。例如概率集中在终点左边一格时，模型可以学习还差一个 right。
                p_pad = F.pad(p_grid, (1, 1, 1, 1))
                gr, gc = goal_cell_idx // CANVAS_SIZE, goal_cell_idx % CANVAS_SIZE
                g_patch = p_pad[
                    b_idx.unsqueeze(1),
                    gr.unsqueeze(1) + 1 + self._patch_dr,
                    gc.unsqueeze(1) + 1 + self._patch_dc,
                ]
                end_in = torch.cat([z_prev, c_prev, c_goal, c_prev - c_goal, g_patch], dim=-1)
                end_logits = self.end_head(end_in)

            # 将逐步判断和终点判断合并。启用校准时才使用在开发集拟合的温度。
            temp = torch.exp(self.log_temperature) if apply_temperature else torch.ones((), device=enc_h.device)
            lp_v, lp_g, lp_f, lp_e = factorized_survival_log_probs(step_logits, end_logits, step_mask, temp)
            flat_lp = pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, step_mask)

        # 同时保留总体结果和中间分数，供训练计算各项损失、推理选路线和演示格点轨迹。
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

    # 训练验证器时，把网络预测与离线准备的标签比较。各项权重由调用方按实验配置传入。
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
        # 每道题的正确结果被编码为一个整数。主损失 NLL 惩罚模型给正确结果分配的概率过低。
        flat_lp, targets = out["flat_log_probs"], batch["outcome_idx"]
        bsz, max_l = batch["step_mask"].shape
        denoms = chunk_denoms if chunk_denoms is not None else compute_verifier_chunk_denominators([batch])

        nll = F.nll_loss(flat_lp, targets, reduction="sum") / float(denoms["nll"])
        total, metrics = nll, {"nll": float(nll.detach().item())}

        # 只有可靠的终点标签才参与辅助训练。比如全程安全却提前停下时，可以教模型还差哪个方向。
        end_t = batch.get("endpoint_cls")
        if end_t is not None and end_lambda > 0.0 and denoms["end"] > 0 and (end_t != -100).any():
            el = F.nll_loss(out["log_p_end"], end_t, ignore_index=-100, reduction="sum") / float(denoms["end"])
            total = total + end_lambda * el
            metrics["end_loss"] = float(el.detach().item())

        # Step-to-Cell 监督：除了问路线对不对，还要问每一步到了哪一格。正式模型权重为 1，消融实验设为 0。
        ct = batch.get("cell_targets")
        if out["attn_logits"] is not None and ct is not None and cell_lambda > 0.0 and denoms["cell"] > 0:
            cm = (ct != -100).float()
            has_c = cm.sum(dim=1) > 0
            if has_c.any():
                # 每步对照真实格子算交叉熵，跳过 -100 标出的无标签位置，再让每条有标签的路线占相同权重。
                cl_per = F.cross_entropy(
                    out["attn_logits"].reshape(-1, CANVAS_CELLS + 1),
                    ct.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(ct)
                cl = ((cl_per * cm).sum(dim=1)[has_c] / cm.sum(dim=1)[has_c]).sum() / float(denoms["cell"])
                total = total + cell_lambda * cl
                metrics["cell_loss"] = float(cl.detach().item())

        # 可选的配对实验：两条相似路线得到不同判定时，希望模型把各自的正确结果排在另一条的结果前面。
        pairs = batch.get("twin_pairs")
        if pairs and twin_lambda > 0.0 and denoms["twin"] > 0:
            early_err = targets >= 2
            fail_idx = torch.where(early_err, (targets - 2) // 3, torch.full_like(targets, max_l))
            t_grid = torch.arange(max_l, device=targets.device).unsqueeze(0).expand(bsz, max_l)
            # 首错之后的动作没有真正走过。detach 保留这些分数的数值，同时阻断这项损失对相应输出的梯度。
            is_suffix = t_grid > fail_idx.unsqueeze(1)
            s_tw = torch.where(is_suffix.unsqueeze(-1), out["step_logits"].detach(), out["step_logits"])
            e_tw = torch.where(early_err.unsqueeze(-1), out["end_logits"].detach(), out["end_logits"])
            ones = torch.ones((), device=targets.device)
            lp_v, lp_g, lp_f, _ = factorized_survival_log_probs(s_tw, e_tw, batch["step_mask"], ones)
            flat_tw = pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, batch["step_mask"])
            pair_losses = []
            for ia, ib in pairs:
                ya, yb = int(targets[ia].item()), int(targets[ib].item())
                # 比较正确和错误标签的分数差，只有差距不足 twin_margin 时才增加惩罚。
                if ya != yb and max(ya, yb) < flat_tw.shape[1]:
                    la = F.relu(twin_margin - (flat_tw[ia, ya] - flat_tw[ia, yb]))
                    lb = F.relu(twin_margin - (flat_tw[ib, yb] - flat_tw[ib, ya]))
                    pair_losses.append(la + lb)
            if pair_losses:
                tl = torch.stack(pair_losses).sum() / float(denoms["twin"])
                total = total + twin_lambda * tl
                metrics["twin_loss"] = float(tl.detach().item())
        return total, metrics

    # 把一行概率翻译成可读判定。这里用于推理，无需为训练保存梯度。
    @torch.no_grad()
    def decode_predictions(self, out: Dict[str, torch.Tensor], lengths: Sequence[int]) -> List[VerifierPrediction]:
        flat_p = torch.exp(out["flat_log_probs"]).cpu()
        end_p = torch.exp(out["log_p_end"]).cpu()
        preds: List[VerifierPrediction] = []
        for i, L in enumerate(lengths):
            # 每条路线只看自己真实长度对应的 3L+2 个结果，取概率最大的一项。
            probs = flat_p[i, : 3 * L + 2]
            best = int(torch.argmax(probs).item())
            if best == 0:
                valid, step, reason = True, None, None
            elif best == 1:
                valid, step, reason = False, L + 1, "goal_not_reached"
            else:
                valid = False
                # 扣掉前两个整条路线的类别后，每三项对应一步。商给出步号，余数给出这一种错误的类型。
                step = (best - 2) // 3 + 1
                reason = STEP_IDX_TO_REASON[((best - 2) % 3) + 1]
            # 另外保留终点类别和置信度，供 engine 判断是否给出“还差一步”的提示。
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
