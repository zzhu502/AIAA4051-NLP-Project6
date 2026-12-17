# 负责训练两个模型，并在做题时串起生成、检查和修复。Arm E 用规则执行器检查，Arm S 用神经验证器检查。

"""Decoupled bf16 training engine (exact chunk-denominator GA, non-finite grad guard,
exact LR step accounting, zero-side-effect Pilot), safe temperature calibration, and
strictly isolated Arm E / Arm S (forbid_online_executor) pipelines.
"""

from __future__ import annotations


import math
import random
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from .cpat import (
    TabuEdge, generate_cpat_candidates, plan_branch_prefixes,
    reciprocal_candidate_from_reverse, tabu_edge_from_failure, validate_actions_against_cpat,
)
from .grid import (
    CANONICAL_ACTIONS, ContractError, Coord, TaskView, execute, forbid_online_executor,
    four_neighbor_affordance, invert_task_and_plan, optimal_action_sets,
)
from .model import (
    END_AT_GOAL, ENDPOINT_TO_REM, GroundedSurvivalVerifier, SpatialPlanner,
    VerifierPrediction, compute_endpoint_class, outcome_to_flat_index,
)
from .prompts import (
    OUT_CELL_IDX, cell_to_canvas_idx, choose_shift, encode_action_target_ids,
    encode_prompt_with_spans, format_action_delta, format_official_verdict, format_unary_delta,
)


# 训练开始前统一设置随机种子，方便对照不同实验时复现抽样和模型初始化。
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 中途做一次试跑也可能消耗随机数。先把各个库的状态记下来，试跑后接着原来的训练顺序走。
def save_rng_state() -> Dict[str, Any]:
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


# 恢复之前记录的随机状态，GPU 的状态只在当前环境可用时恢复。
def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# 一批句子长短不一，先按最长的那条建表，再从左边填入每条序列，右边保留补齐值。
def _pad_2d(seqs: Sequence[Sequence[int]], pad_val: int) -> torch.Tensor:
    out = torch.full((len(seqs), max(len(s) for s in seqs)), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(list(s), dtype=torch.long)
    return out


# 规划器把生成和修复都当成“读一道题，写出完整路线”。这里把数据文件里的两类题转成训练样本。
def prepare_planner_examples(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    repr_mode: str = "beta",
    split_mode: str = "train",
    use_set_loss: bool = False,
    use_affordance: bool = False,
    use_rem: bool = True,
    fixed_shift: Optional[Coord] = None,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    act_idx = {a: i for i, a in enumerate(CANONICAL_ACTIONS)}
    for r in rows:
        ttype = r["task_type"]
        if ttype not in ("generate", "repair"):
            continue
        task = TaskView.from_dict(r["task"])
        sh = choose_shift(r["sample_id"], task.height, task.width, split_mode=split_mode, fixed_shift=fixed_shift)
        fb = rem = None
        # 修复训练题自带一条错误路线。把离线执行结果写成反馈，若只是停早了，还可以告诉模型剩余位移。
        if ttype == "repair":
            er = r["exec_result"]
            fb = format_official_verdict(er["valid"], er["step"], er["reason"])
            if use_rem and er["reason"] == "goal_not_reached":
                rem_fn = format_unary_delta if repr_mode == "alpha_unary" else format_action_delta
                rem = rem_fn(tuple(er["last_safe_position"]), task.goal)
        # 编码输入时只传题面、候选和反馈。下一段才会取出标准答案，用作训练目标。
        enc = encode_prompt_with_spans(
            tokenizer, task, ttype, repr_mode=repr_mode, shift=sh,
            candidate=r.get("candidate_actions"), feedback=fb, rem_text=rem,
        )
        # labels 是希望模型按顺序输出的方向词和结束符。修复题同样从原始起点开始写。
        ref = r["reference_actions"]
        labels = encode_action_target_ids(tokenizer, ref)
        # 部分对照实验允许一步有多个最优方向，或额外学习四邻格情况。未启用时不填这些辅助标签。
        opt_mask = [[False] * 4 for _ in range(len(labels))]
        if use_set_loss and ttype == "generate" and r.get("rf_stratum") != "rf_valid":
            for t, opts in enumerate(optimal_action_sets(task, ref)):
                for a in opts:
                    opt_mask[t][act_idx[a]] = True
        aff = [[-100] * 4 for _ in range(len(labels))]
        if use_affordance:
            for t, lbl4 in enumerate(four_neighbor_affordance(task, ref)):
                aff[t] = list(lbl4)
        items.append({
            "sample_id": r["sample_id"], "input_ids": enc.input_ids, "attention_mask": enc.attention_mask,
            "canvas_pos": enc.canvas_positions, "labels": labels, "opt_mask": opt_mask, "aff_labels": aff,
        })
    return items


# 把多道规划题合成一次前向计算。输入用词表里的补齐符，输出用 -100 告诉损失函数忽略空位。
def collate_planner_batch(batch: Sequence[Mapping[str, Any]], pad_id: int, device: torch.device) -> Dict[str, Any]:
    labels = _pad_2d([x["labels"] for x in batch], -100).to(device)
    max_t = labels.shape[1]
    opt_m = torch.zeros((len(batch), max_t, 4), dtype=torch.bool, device=device)
    aff_l = torch.full((len(batch), max_t, 4), -100, dtype=torch.long, device=device)
    for i, x in enumerate(batch):
        t = len(x["labels"])
        opt_m[i, :t] = torch.tensor(x["opt_mask"], dtype=torch.bool, device=device)
        aff_l[i, :t] = torch.tensor(x["aff_labels"], dtype=torch.long, device=device)
    # 仅画布格式需要传入每个格子在输入中的位置。相对方向格式没有这张索引表。
    cpos = None
    if batch[0]["canvas_pos"] is not None:
        cpos = torch.tensor([x["canvas_pos"] for x in batch], dtype=torch.long, device=device)
    return {
        "input_ids": _pad_2d([x["input_ids"] for x in batch], pad_id).to(device),
        "attention_mask": _pad_2d([x["attention_mask"] for x in batch], 0).to(device),
        "labels": labels, "canvas_pos": cpos, "opt_action_mask": opt_m, "affordance_labels": aff_l,
    }


# 验证器训练题由地图、候选路线和检查结果组成。前两项给网络看，最后一项用来制作训练标签。
def prepare_verifier_examples(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    split_mode: str = "train",
    fixed_shift: Optional[Coord] = None,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for r in rows:
        if r["task_type"] != "verify":
            continue
        task, cand, er = TaskView.from_dict(r["task"]), r["candidate_actions"], r["exec_result"]
        sh = choose_shift(r["sample_id"], task.height, task.width, split_mode=split_mode, fixed_shift=fixed_shift)
        # 验证器统一读 beta 画布，这样所有题的地图都有 81 个可定位的格子。
        enc = encode_prompt_with_spans(tokenizer, task, "verify", repr_mode="beta", shift=sh, candidate=cand)
        L = len(cand)
        # trace[0] 是起点，所以第一个动作的目标是 trace[1]。首错之后没有可靠轨迹，保留 -100 忽略这些位置。
        cell_t, trace = [-100] * L, [tuple(p) for p in er["trace"]]
        for t in range(min(L, len(trace) - 1)):
            cell_t[t] = cell_to_canvas_idx(trace[t + 1], sh)
        # 撞墙那一步没有真正走到目标格。用 attempted_position 教模型识别它正试图走进哪一格。
        if not er["valid"] and er["step"] is not None and 1 <= er["step"] <= L:
            f_i = er["step"] - 1
            if er["reason"] in ("collision", "out_of_bounds") and er["attempted_position"] is not None:
                cell_t[f_i] = cell_to_canvas_idx(tuple(er["attempted_position"]), sh)
            elif er["reason"] == "out_of_bounds":
                cell_t[f_i] = OUT_CELL_IDX
        # 能安全走到路线末尾时才学习终点类别。撞墙、越界等中途失败的路线没有完整落点。
        if er["valid"]:
            end_cls = END_AT_GOAL
        elif er["reason"] == "goal_not_reached":
            end_cls = compute_endpoint_class(tuple(er["last_safe_position"]), task.goal)
        else:
            end_cls = -100
        items.append({
            "sample_id": r["sample_id"], "input_ids": enc.input_ids, "attention_mask": enc.attention_mask,
            "canvas_pos": enc.canvas_positions, "action_pos": enc.action_positions,
            "start_cell_idx": enc.start_cell_idx, "goal_cell_idx": enc.goal_cell_idx,
            "outcome_idx": outcome_to_flat_index(er["valid"], er["step"], er["reason"]),
            "endpoint_cls": end_cls, "cell_targets": cell_t, "twin_pair_id": r.get("twin_pair_id"), "length": L,
        })
    return items


# 有些训练题两两配对，用来对比看起来相似却结论不同的路线。打乱和分批时要把一对当作一个单位。
def build_twin_aware_batches(
    items: Sequence[Mapping[str, Any]], batch_size: int, rng: random.Random
) -> List[List[Mapping[str, Any]]]:
    by_twin: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    singles: List[Mapping[str, Any]] = []
    for it in items:
        (by_twin[it["twin_pair_id"]] if it.get("twin_pair_id") else singles).append(it)
    units = list(by_twin.values()) + [[s] for s in singles]
    rng.shuffle(units)
    batches: List[List[Mapping[str, Any]]] = []
    cur: List[Mapping[str, Any]] = []
    # 当前批次放不下整对时，先结束这一批，下一批再放整对。这样批次大小有时会比上限小。
    for u in units:
        if cur and len(cur) + len(u) > batch_size:
            batches.append(cur)
            cur = []
        cur.extend(u)
    if cur:
        batches.append(cur)
    return batches


# 把验证题合成一批。act_p 指向输入中的动作，s_mask 标明哪些步真实存在，c_t 存每步的格子答案。
def collate_verifier_batch(batch: Sequence[Mapping[str, Any]], pad_id: int, device: torch.device) -> Dict[str, Any]:
    max_l = max(len(x["action_pos"]) for x in batch)
    act_p = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
    s_mask = torch.zeros((len(batch), max_l), dtype=torch.bool, device=device)
    c_t = torch.full((len(batch), max_l), -100, dtype=torch.long, device=device)
    tmap: Dict[str, List[int]] = defaultdict(list)
    for i, x in enumerate(batch):
        L = len(x["action_pos"])
        act_p[i, :L] = torch.tensor(x["action_pos"], dtype=torch.long, device=device)
        s_mask[i, :L] = True
        c_t[i, :L] = torch.tensor(x["cell_targets"], dtype=torch.long, device=device)
        # 把文件中的配对编号换成这批里的两行下标，方便损失函数直接对比两行的预测。
        if x.get("twin_pair_id"):
            tmap[x["twin_pair_id"]].append(i)
    return {
        "input_ids": _pad_2d([x["input_ids"] for x in batch], pad_id).to(device),
        "attention_mask": _pad_2d([x["attention_mask"] for x in batch], 0).to(device),
        "canvas_pos": torch.tensor([x["canvas_pos"] for x in batch], dtype=torch.long, device=device),
        "action_pos": act_p, "step_mask": s_mask, "cell_targets": c_t,
        "start_cell_idx": torch.tensor([x["start_cell_idx"] for x in batch], dtype=torch.long, device=device),
        "goal_cell_idx": torch.tensor([x["goal_cell_idx"] for x in batch], dtype=torch.long, device=device),
        "outcome_idx": torch.tensor([x["outcome_idx"] for x in batch], dtype=torch.long, device=device),
        "endpoint_cls": torch.tensor([x["endpoint_cls"] for x in batch], dtype=torch.long, device=device),
        "twin_pairs": [(v[0], v[1]) for v in tmap.values() if len(v) == 2],
        "lengths": [x["length"] for x in batch],
    }


# 更新参数前检查梯度。出现无穷大或 NaN 时跳过这次更新，避免把异常数写入模型。
def _has_non_finite_grad(model: torch.nn.Module, grad_norm: torch.Tensor) -> bool:
    if not torch.isfinite(grad_norm):
        return True
    return any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())


# 分别记录 GPU 真正分配给张量的显存和框架预留的显存。CPU 运行时两项都记为 0。
def _vram_gb(device: torch.device) -> Tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    return (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 4),
        round(torch.cuda.max_memory_reserved(device) / (1024**3), 4),
    )


# 两个模型共用的训练循环。调用方提供如何组批、如何计分，这里负责反向传播和实际更新参数。
def run_training_loop(
    model: torch.nn.Module,
    batches_fn: Callable[[int], List[Dict[str, Any]]],
    loss_fn: Callable[[Dict[str, Any], Optional[Dict[str, int]]], Tuple[torch.Tensor, Dict[str, float]]],
    *,
    chunk_denoms_fn: Optional[Callable[[Sequence[Mapping[str, Any]]], Dict[str, int]]] = None,
    epochs: float = 3.0,
    grad_accum: int = 4,
    backbone_lr: float = 3e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.06,
    use_bf16: bool = True,
    seed: int = 42,
    pilot_at_update: Optional[int] = None,
    pilot_hook: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Exact-GA bf16 trainer with non-finite grad skip, exact scheduler steps, & Pilot."""
    # 先核对训练轮数和中途试跑设置。要求做试跑时，调用方还需要提供实际执行的函数。
    if epochs <= 0.0 or epochs > 3.0:
        raise ContractError(f"Official red line: 0 < epochs <= 3.0, got {epochs}")
    if pilot_at_update is not None and pilot_hook is None:
        raise ContractError("pilot_at_update specified without a wired pilot_hook.")
    seed_everything(seed)
    model.to(device).train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 将预训练参数和新增网络层分组交给 AdamW，各组可用不同学习率。两组都会参与训练。
    groups = [{"params": model.backbone_parameters(), "lr": backbone_lr, "weight_decay": weight_decay}]
    if model.new_head_parameters():
        groups.append({"params": model.new_head_parameters(), "lr": head_lr, "weight_decay": weight_decay})
    opt = torch.optim.AdamW(groups)

    # 先准备每一轮的批次。若只训练最后一轮的一部分，就按比例保留对应的批次。
    full_ep = int(math.ceil(epochs))
    epoch_batches: List[List[Dict[str, Any]]] = []
    for ep in range(full_ep):
        eb = batches_fn(ep)
        if ep == full_ep - 1:
            eb = eb[: max(1, int(round(len(eb) * (epochs - ep))))]
        epoch_batches.append(eb)
    # 几个小批次才更新一次参数。按真正计划更新的次数安排学习率，先逐渐升高再按余弦曲线下降。
    total_updates = max(1, sum(math.ceil(len(eb) / grad_accum) for eb in epoch_batches))
    sched = get_cosine_schedule_with_warmup(opt, int(total_updates * warmup_ratio), total_updates)

    t0 = time.perf_counter()
    actual_upd = skipped_upd = consec_skips = seen_ex = 0
    hist: List[float] = []
    pilot_rep: Optional[Dict[str, Any]] = None
    amp = use_bf16 and device.type == "cuda"

    # 外层按轮遍历，内层每次取一组小批次。显存放不下整组时，依次计算并累积它们的梯度。
    for eb in epoch_batches:
        for st in range(0, len(eb), grad_accum):
            chunk = eb[st : st + grad_accum]
            opt.zero_grad(set_to_none=True)
            # 先数完整组的样本和有效标签。最后一个小批次可能更小，所有批次共用分母才不会把它放大。
            cn = sum(int(b["input_ids"].shape[0]) for b in chunk)
            denoms = chunk_denoms_fn(chunk) if chunk_denoms_fn is not None else None
            closs, bad = 0.0, False
            for b in chunk:
                # 在可用的 GPU 上按设置启用混合精度，减少显存占用。验证器的概率计算会单独切回 32 位。
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss, _ = loss_fn(b, denoms)
                if not torch.isfinite(loss):
                    bad = True
                    break
                # 若损失函数已经用了整组分母，就直接累加。否则按每个小批次在组里占的样本比例加权。
                if denoms is None:
                    w = float(b["input_ids"].shape[0]) / float(cn)
                    (loss * w).backward()
                    closs += float(loss.detach().item()) * w
                else:
                    loss.backward()
                    closs += float(loss.detach().item())
            # 任何一个小批次异常就放弃整组梯度。连续失败十次会中止，以免训练空跑。
            if bad or _has_non_finite_grad(model, torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                opt.zero_grad(set_to_none=True)
                skipped_upd += 1
                consec_skips += 1
                if consec_skips >= 10:
                    raise ContractError("Aborting training after 10 consecutive non-finite chunks.")
                continue
            # 梯度正常才让优化器和学习率计划共同前进一步，actual_upd 因此表示真正更新过多少次。
            consec_skips = 0
            opt.step()
            sched.step()
            actual_upd += 1
            seen_ex += cn
            hist.append(closs)

            # 到达指定更新次数时临时执行试跑，记录当时的显存和训练情况，之后恢复随机状态和训练模式。
            if pilot_at_update is not None and actual_upd == pilot_at_update and pilot_hook is not None:
                snap = save_rng_state()
                model.eval()
                try:
                    va, vr = _vram_gb(device)
                    ctx = {
                        "actual_updates": actual_upd, "seen_examples": seen_ex,
                        "train_ex_per_sec": round(seen_ex / max(1e-6, time.perf_counter() - t0), 3),
                        "vram_alloc_gb": va, "vram_res_gb": vr,
                    }
                    pilot_rep = pilot_hook(ctx)
                finally:
                    model.train()
                    restore_rng_state(snap)

    # 约定了试跑却没走到指定步数时明确报错，避免把缺少试跑报告的结果当成完整训练。
    if pilot_at_update is not None and pilot_rep is None:
        raise ContractError(f"Requested pilot_at_update={pilot_at_update} never executed (updates={actual_upd}).")
    wall = time.perf_counter() - t0
    va, vr = _vram_gb(device)
    return {
        "wall_sec": wall, "gpu_hours": wall / 3600.0 if device.type == "cuda" else 0.0,
        "planned_updates": total_updates, "actual_optimizer_updates": actual_upd,
        "skipped_updates": skipped_upd, "seen_examples": seen_ex,
        "final_loss": hist[-1] if hist else float("nan"),
        "mean_last20_loss": float(np.mean(hist[-20:])) if hist else float("nan"),
        "vram_alloc_gb": va, "vram_res_gb": vr, "pilot_report": pilot_rep,
    }


# 在开发集校准验证器的置信度。这里暂时固定网络其余参数，单独学习温度，结束后恢复原来的设置。
def calibrate_verifier_temperature(
    verifier: GroundedSurvivalVerifier, batches: Sequence[Dict[str, Any]], *, steps: int = 40
) -> float:
    """Calibrate single scalar log_temperature and restore exact requires_grad & mode."""
    was_train = verifier.training
    orig_grad = {id(p): p.requires_grad for p in verifier.parameters()}
    verifier.eval()
    try:
        for p in verifier.parameters():
            p.requires_grad_(False)
        verifier.log_temperature.requires_grad_(True)
        opt = torch.optim.Adam([verifier.log_temperature], lr=0.05)
        # 每次遍历开发批次，用真实判定衡量预测概率的好坏，调整这个温度值。
        for _ in range(steps):
            opt.zero_grad()
            tot, n = torch.zeros((), device=verifier.log_temperature.device), 0
            for b in batches:
                out = verifier.forward(
                    b["input_ids"], b["attention_mask"], b["canvas_pos"], b["action_pos"],
                    b["step_mask"], b["start_cell_idx"], b["goal_cell_idx"], apply_temperature=True,
                )
                tot = tot + torch.nn.functional.nll_loss(out["flat_log_probs"], b["outcome_idx"], reduction="sum")
                n += int(b["outcome_idx"].shape[0])
            (tot / max(1, n)).backward()
            opt.step()
            verifier.log_temperature.data.clamp_(min=0.0)
        return float(torch.exp(verifier.log_temperature).detach().item())
    finally:
        for p in verifier.parameters():
            p.requires_grad_(orig_grad[id(p)])
        verifier.train(was_train)


# 给一条候选路线打分。返回结构化的判定和一个可比较的分数，Arm S 靠它决定是否继续修复。
@torch.no_grad()
def score_plan_with_verifier(
    verifier: GroundedSurvivalVerifier,
    tokenizer: Any,
    task: TaskView,
    actions: Sequence[str],
    device: torch.device,
    *,
    reciprocal: bool = False,
    fixed_shift: Optional[Coord] = None,
) -> Tuple[VerifierPrediction, float]:
    """Full-path forward verification (optionally combined with backward min(P_fwd, P_bwd))."""
    verifier.eval()
    # 空路线没有可读的动作，直接给出失败判定和零分。
    if not actions:
        vp = VerifierPrediction(
            False, 1, "goal_not_reached", 0.0, "invalid | step=1 | reason=goal_not_reached", 5, 1.0, (0.0, 1.0)
        )
        return vp, 0.0
    sh = choose_shift("eval", task.height, task.width, split_mode="eval", fixed_shift=fixed_shift)

    # 把地图和动作放进同一个提示词，验证器读完以后，按真实路线长度把输出还原成错误步数和原因。
    def _one(tv: TaskView, acts: Sequence[str]) -> VerifierPrediction:
        enc = encode_prompt_with_spans(tokenizer, tv, "verify", repr_mode="beta", shift=sh, candidate=acts)
        out = verifier.forward(
            torch.tensor([enc.input_ids], dtype=torch.long, device=device),
            torch.tensor([enc.attention_mask], dtype=torch.long, device=device),
            torch.tensor([enc.canvas_positions], dtype=torch.long, device=device),
            torch.tensor([enc.action_positions], dtype=torch.long, device=device),
            torch.ones((1, len(acts)), dtype=torch.bool, device=device),
            torch.tensor([enc.start_cell_idx], dtype=torch.long, device=device),
            torch.tensor([enc.goal_cell_idx], dtype=torch.long, device=device),
            apply_temperature=True,
        )
        return verifier.decode_predictions(out, [len(acts)])[0]

    # 默认使用正向有效概率。若额外打开双向验证，正反都检查，取较低分，错误说明仍用正向结果。
    fwd = _one(task, actions)
    if not reciprocal:
        return fwd, fwd.p_valid
    rev_t, rev_a = invert_task_and_plan(task, actions)
    assert rev_a is not None
    return fwd, min(fwd.p_valid, _one(rev_t, rev_a).p_valid)


# 为一条生成题或修复题构造模型输入。最外面保留一维批次大小 1，便于复用批量编码接口。
def _enc_planner_one(
    tok: Any, task: TaskView, ttype: str, repr_mode: str, device: torch.device, *,
    cand: Optional[Sequence[str]] = None, fb: Optional[str] = None, rem: Optional[str] = None,
    fixed_shift: Optional[Coord] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    sh = choose_shift("eval", task.height, task.width, split_mode="eval", fixed_shift=fixed_shift)
    enc = encode_prompt_with_spans(
        tok, task, ttype, repr_mode=repr_mode, shift=sh, candidate=cand, feedback=fb, rem_text=rem
    )
    cpos = (
        None
        if enc.canvas_positions is None
        else torch.tensor([enc.canvas_positions], dtype=torch.long, device=device)
    )
    return (
        torch.tensor([enc.input_ids], dtype=torch.long, device=device),
        torch.tensor([enc.attention_mask], dtype=torch.long, device=device),
        cpos,
    )


# 额外尝试从终点出发生成一条回到起点的路，再逆序并翻转方向，得到原题的一条候选路线。
def _reciprocal_candidates(
    planner: SpatialPlanner,
    tok: Any,
    task: TaskView,
    repr_mode: str,
    device: torch.device,
    fixed_shift: Optional[Coord],
    *,
    no_backtrack: bool = True,
) -> List[List[str]]:
    rev_t, _ = invert_task_and_plan(task)
    ids, mask, cpos = _enc_planner_one(tok, rev_t, "generate", repr_mode, device, fixed_shift=fixed_shift)
    cands = generate_cpat_candidates(planner, tok, ids, mask, cpos, no_backtrack=no_backtrack)
    return [reciprocal_candidate_from_reverse(a) for a, ok in cands if ok]


# 早期基线和最终模型使用不同的候选搜索方案。开关来自运行配置，复算时应查看对应的实验记录。
VALID_SEARCH_PROTOCOLS = frozenset({"legacy_e1", "v3_multiscale"})


# 先排除拼错的方案名，再返回是否使用旧版逻辑，避免静默切换到另一套搜索设置。
def _validate_search_protocol(protocol: str) -> bool:
    """Validate search_protocol and return True iff legacy 06debde E1 protocol."""
    if protocol not in VALID_SEARCH_PROTOCOLS:
        raise ContractError(f"Invalid search_protocol {protocol!r}; expected one of {sorted(VALID_SEARCH_PROTOCOLS)}")
    return protocol == "legacy_e1"


# Arm E 依靠规则执行器给出确定的错误反馈。它和 Arm S 从同一条初始路线出发，各自独立选择答案。
def run_arm_e_one(
    planner: SpatialPlanner, tokenizer: Any, task: TaskView, initial_actions: Sequence[str], device: torch.device, *,
    repr_mode: str = "beta", max_rounds: int = 2, use_r_prompt: bool = True, use_rem: bool = True,
    use_reciprocal: bool = False, search_protocol: str = "v3_multiscale",
    direct_g_latency_ms: float = 0.0, fixed_shift: Optional[Coord] = None,
) -> Dict[str, Any]:
    """Executor-guided Multi-Scale CPAT (strict 0 regressions & 0 duplicate executions)."""
    is_legacy = _validate_search_protocol(search_protocol)
    no_bt = not is_legacy
    use_of = not is_legacy
    t0 = time.perf_counter()
    # pool 保存尝试过的路线供事后分析，seen 用于去重，stats 统计硬限制改变首选动作的次数。
    pool, seen, stats = [list(initial_actions)], {tuple(initial_actions)}, {"hard_ban_hits": 0}

    # 每种退出方式都保留初始答案、最终答案和完整候选池。总延迟还要计入第一次生成的时间。
    def _ret(final_acts: List[str], rnds: int) -> Dict[str, Any]:
        rep_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "final_actions": final_acts, "initial_actions": list(initial_actions), "candidate_pool": pool,
            "rounds_used": rnds, "hard_ban_hits": stats["hard_ban_hits"],
            "repair_latency_ms": rep_ms, "latency_ms": direct_g_latency_ms + rep_ms,
        }

    # 先检查原答案。已经到达终点就直接交卷，避免把正确路线改坏。
    init_res = execute(task, initial_actions)
    if init_res.valid:
        return _ret(list(initial_actions), 0)
    # 根据执行器确认的首错建立硬限制。例如第 3 步撞墙，就禁掉相同前两步之后的这个动作。
    bans: Set[TabuEdge] = set()
    cur_c, cur_r = list(initial_actions), init_res
    if (e0 := tabu_edge_from_failure(cur_c, cur_r.step, cur_r.reason)):
        bans.add(e0)

    # 只执行满足解码限制且尚未检查过的候选。找到成功路线就返回，否则带回最后一条失败路线的反馈。
    def _try_cands(cands: Sequence[Tuple[List[str], bool]], rnd: int) -> Optional[Tuple[List[str], Any]]:
        last_fail: Optional[Tuple[List[str], Any]] = None
        for acts, ok in cands:
            if not ok or tuple(acts) in seen:
                continue
            seen.add(tuple(acts))
            pool.append(acts)
            res = execute(task, acts)
            if res.valid:
                return acts, res
            # 失败也提供了新信息。把这次发现的错误加入下一次解码要避开的选择。
            if (e := tabu_edge_from_failure(acts, res.step, res.reason)):
                bans.add(e)
            last_fail = (acts, res)
        return last_fail

    # 每轮先把执行器的结果转成修复提示。若走完仍未到达，按配置补充从实际落点到终点的位移。
    for rnd in range(1, max_rounds + 1):
        fb = format_official_verdict(cur_r.valid, cur_r.step, cur_r.reason)
        rem_fn = format_unary_delta if repr_mode == "alpha_unary" else format_action_delta
        rem = (
            rem_fn(cur_r.last_safe_position, task.goal)
            if (use_rem and cur_r.reason == "goal_not_reached")
            else None
        )
        ids, mask, cpos = _enc_planner_one(
            tokenizer, task, "repair" if use_r_prompt else "generate", repr_mode, device,
            cand=cur_c if use_r_prompt else None, fb=fb if use_r_prompt else None,
            rem=rem if use_r_prompt else None, fixed_shift=fixed_shift,
        )
        # 同一轮从多个位置重新写路线。先从头试，还可按首错位置保留一部分动作或提前几步改道。
        next_c, next_r = cur_c, cur_r
        for _, pref in plan_branch_prefixes(
            cur_c, cur_r.step, cur_r.reason, rnd, include_rewind_1=use_of
        ):
            cands = generate_cpat_candidates(
                planner, tokenizer, ids, mask, cpos,
                prefix_actions=pref, hard_bans=bans, no_backtrack=no_bt, stats_out=stats,
            )
            # 执行成功立即采用。否则决定下一轮继续修哪条，尽量保留碰撞或越界这类能定位到动作的反馈。
            hit = _try_cands(cands, rnd)
            if hit is not None:
                if hit[1].valid:
                    return _ret(hit[0], rnd)
                if is_legacy or cur_r.reason not in ("collision", "out_of_bounds") or hit[1].reason in (
                    "collision", "out_of_bounds"
                ):
                    next_c, next_r = hit
        cur_c, cur_r = next_c, next_r

        # 常规修复轮次用完后，再尝试交换起终点生成路线，并在原方向检查它是否满足限制。
        if rnd == max_rounds:
            if use_reciprocal:
                for fwd in _reciprocal_candidates(
                    planner, tokenizer, task, repr_mode, device, fixed_shift, no_backtrack=no_bt
                ):
                    if tuple(fwd) in seen or not validate_actions_against_cpat(
                        fwd, bans, max_actions=24, no_backtrack=no_bt
                    ):
                        continue
                    seen.add(tuple(fwd))
                    pool.append(fwd)
                    res = execute(task, fwd)
                    if res.valid:
                        return _ret(fwd, rnd)
                    if (e := tabu_edge_from_failure(fwd, res.step, res.reason)):
                        bans.add(e)
            # 如果之前的候选都从相似的方向出发，就分别固定还没试过的第一步，探索其他走法。
            if use_of:
                tried_a0 = {a[0] for a in pool if a}
                g_ids, g_mask, g_cpos = _enc_planner_one(
                    tokenizer, task, "generate", repr_mode, device, fixed_shift=fixed_shift
                )
                for alt_a0 in CANONICAL_ACTIONS:
                    if alt_a0 in tried_a0:
                        continue
                    cands = generate_cpat_candidates(
                        planner, tokenizer, g_ids, g_mask, g_cpos,
                        prefix_actions=(alt_a0,), hard_bans=bans, no_backtrack=no_bt, stats_out=stats,
                    )
                    hit = _try_cands(cands, rnd)
                    if hit is not None and hit[1].valid:
                        return _ret(hit[0], rnd)
    # 搜索用尽仍未成功时返回当前候选。最终成绩由 eval.py 在外面统一判定。
    return _ret(cur_c, max_rounds)


# Arm S 只使用学习出来的验证器来选答案。它通过预测首错引导规划器修复，真实成败留到评分时再检查。
def run_arm_s_one(
    planner: SpatialPlanner, verifier: GroundedSurvivalVerifier, planner_tokenizer: Any, verifier_tokenizer: Any,
    task: TaskView, initial_actions: Sequence[str], device: torch.device, *, repr_mode: str = "beta",
    max_rounds: int = 2, use_r_prompt: bool = True, use_reciprocal_plan: bool = True,
    use_reciprocal_verify: bool = True, skip_thresh: float = 0.85, abs_thresh: float = 0.55,
    delta_thresh: float = 0.15, soft_lambda: float = 2.0, rem_conf_thresh: float = 0.80,
    search_protocol: str = "v3_multiscale",
    direct_g_latency_ms: float = 0.0, fixed_shift: Optional[Coord] = None,
) -> Dict[str, Any]:
    """Zero-Online-Executor Self-Verify E2E executed strictly inside forbid_online_executor()."""
    # 旧版基线与多尺度搜索的差别包括是否阻止立即折返、尝试其他第一步，以及新候选能否提前结束搜索。
    is_legacy = _validate_search_protocol(search_protocol)
    no_bt = not is_legacy
    use_of = not is_legacy
    early_stop = not is_legacy
    t0 = time.perf_counter()
    # 从给原路线打分到最终选定答案，任何代码若调用规则执行器都会触发异常。
    with forbid_online_executor():
        p0, s0 = score_plan_with_verifier(
            verifier, verifier_tokenizer, task, initial_actions, device,
            reciprocal=use_reciprocal_verify, fixed_shift=fixed_shift,
        )
        # 把初始路线也放入候选池，后面始终可以退回它。s0 是所有新候选比较时的基准。
        scored: List[Tuple[List[str], float]] = [(list(initial_actions), s0)]

        # 保存每条候选及对应分数。事后可据此区分“没有生成正确路线”和“生成了却选错”。
        def _ret(best_a: List[str], best_s: float, rnds: int) -> Dict[str, Any]:
            rep_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "final_actions": best_a, "initial_actions": list(initial_actions),
                "initial_score": s0, "final_score": best_s,
                "candidate_pool": [x[0] for x in scored], "candidate_scores": [x[1] for x in scored],
                "rounds_used": rnds, "repair_latency_ms": rep_ms, "latency_ms": direct_g_latency_ms + rep_ms,
            }

        # 新候选要足够可信，还要比原答案明显更好，才允许立即结束修复。
        def _is_accept(sc: float) -> bool:
            return early_stop and sc >= skip_thresh and sc >= abs_thresh and (sc - s0) >= delta_thresh

        # 原路线本来就有足够高的有效概率时，不启动修复。正式主模型的跳过门槛为 0.85。
        if s0 >= skip_thresh:
            return _ret(list(initial_actions), s0, 0)
        # 模型预测的错误也可能有误，所以对可疑动作只降分。路线有效概率越低，初始惩罚越强。
        soft: Dict[TabuEdge, float] = {}
        cur_c, cur_p, seen = list(initial_actions), p0, {tuple(initial_actions)}
        if (e0 := tabu_edge_from_failure(cur_c, cur_p.step, cur_p.reason)):
            soft[e0] = max(0.0, 1.0 - cur_p.p_valid)

        # 过滤不合约束或重复的候选，再逐条用神经验证器打分。找到可接受答案时提前返回。
        def _score_cands(cands: Sequence[Tuple[List[str], bool]]) -> Tuple[Optional[Tuple[List[str], float]], Any]:
            last_upd: Optional[Tuple[List[str], VerifierPrediction]] = None
            for acts, ok in cands:
                if not ok or tuple(acts) in seen:
                    continue
                seen.add(tuple(acts))
                vp, sc = score_plan_with_verifier(
                    verifier, verifier_tokenizer, task, acts, device,
                    reciprocal=use_reciprocal_verify, fixed_shift=fixed_shift,
                )
                scored.append((acts, sc))
                # 多次怀疑同一个动作时保留最大的惩罚，避免重复累加让一次误判永久排除这个动作。
                if (e := tabu_edge_from_failure(acts, vp.step, vp.reason)):
                    soft[e] = max(soft.get(e, 0.0), 1.0 - vp.p_valid)
                if _is_accept(sc):
                    return (acts, sc), last_upd
                last_upd = (acts, vp)
            return None, last_upd

        # 若预测为提前停止，只有对落点方向也足够有把握时，才在提示里附上还差的一步。
        for rnd in range(1, max_rounds + 1):
            rem = (
                ENDPOINT_TO_REM.get(cur_p.endpoint_class)
                if (cur_p.reason == "goal_not_reached" and cur_p.endpoint_conf >= rem_conf_thresh)
                else None
            )
            if rem is not None and repr_mode == "alpha_unary":
                rem = rem.split()[0]
            # 规划器看到的是当前候选和验证器预测的反馈。这里用规划器自己的分词器重新编码。
            ids, mask, cpos = _enc_planner_one(
                planner_tokenizer, task, "repair" if use_r_prompt else "generate", repr_mode, device,
                cand=cur_c if use_r_prompt else None, fb=cur_p.verdict_str if use_r_prompt else None,
                rem=rem if use_r_prompt else None, fixed_shift=fixed_shift,
            )
            next_c, next_p = cur_c, cur_p
            # 根据预测首错安排改写起点。每次生成都带上累计的软惩罚，鼓励尝试不同的动作。
            for _, pref in plan_branch_prefixes(
                cur_c, cur_p.step, cur_p.reason, rnd, include_rewind_1=use_of
            ):
                cands = generate_cpat_candidates(
                    planner, planner_tokenizer, ids, mask, cpos,
                    prefix_actions=pref, soft_penalties=soft, soft_lambda=soft_lambda,
                    no_backtrack=no_bt,
                )
                win, upd = _score_cands(cands)
                if win is not None:
                    return _ret(win[0], win[1], rnd)
                # 能定位到具体碰撞或越界时，优先保留这类可用于下一轮改道的信息。
                if upd is not None and (
                    is_legacy
                    or cur_p.reason not in ("collision", "out_of_bounds")
                    or upd[1].reason in ("collision", "out_of_bounds")
                ):
                    next_c, next_p = upd
            cur_c, cur_p = next_c, next_p

        # 反向规划是额外的路线来源。翻转回原方向后也要通过同一个神经验证器评分。
        if use_reciprocal_plan:
            for fwd in _reciprocal_candidates(
                planner, planner_tokenizer, task, repr_mode, device, fixed_shift, no_backtrack=no_bt
            ):
                if tuple(fwd) not in seen:
                    seen.add(tuple(fwd))
                    vp, sc = score_plan_with_verifier(
                        verifier, verifier_tokenizer, task, fwd, device,
                        reciprocal=use_reciprocal_verify, fixed_shift=fixed_shift,
                    )
                    scored.append((fwd, sc))
                    if _is_accept(sc):
                        return _ret(fwd, sc, max_rounds)

        # 查看候选池里已经尝试过哪些开头，再从其他第一步出发，避免只在同一条岔路上打转。
        if use_of:
            tried_a0 = {x[0][0] for x in scored if x[0]}
            g_ids, g_mask, g_cpos = _enc_planner_one(
                planner_tokenizer, task, "generate", repr_mode, device, fixed_shift=fixed_shift
            )
            for alt_a0 in CANONICAL_ACTIONS:
                if alt_a0 in tried_a0:
                    continue
                cands = generate_cpat_candidates(
                    planner, planner_tokenizer, g_ids, g_mask, g_cpos,
                    prefix_actions=(alt_a0,), soft_penalties=soft, soft_lambda=soft_lambda,
                    no_backtrack=no_bt,
                )
                win, _ = _score_cands(cands)
                if win is not None:
                    return _ret(win[0], win[1], max_rounds)

        # 没有提前返回时选全池最高分。若分数过低或相对原答案的提升太小，就保留原路线。
        best_a, best_s = max(scored, key=lambda x: x[1])
        if best_a != list(initial_actions) and not (best_s >= abs_thresh and (best_s - s0) >= delta_thresh):
            best_a, best_s = list(initial_actions), s0
        return _ret(best_a, best_s, max_rounds)
