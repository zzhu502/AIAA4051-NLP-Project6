"""Decoupled bf16 training engine (exact chunk-denominator GA, non-finite grad guard,
exact LR step accounting, zero-side-effect Pilot), safe temperature calibration, and
strictly isolated Arm E / Arm S (forbid_online_executor) pipelines.
"""

from __future__ import annotations

# =============================================================================
# 模块 6（v3/engine.py）：解耦 bf16 训练引擎、温度校准与严格隔离的 Arm E / Arm S 推理流水线
# 核心职责：
#   1. run_training_loop()：统一 <= 3.0 epochs，精确分母 GA、非有限梯度跳步、零副作用 Step-40 Pilot
#   2. calibrate_verifier_temperature()：单参数 dev 温度校准（强制下界 T >= 1.0 防止过度锐化）
#   3. run_arm_e_one()：执行器指导修复（多尺度 CPAT 硬禁忌 + Reciprocal + 正交首步，零退化零重复）
#   4. run_arm_s_one()：全程运行在 forbid_online_executor() 内，纯神经 2D-NTM 自验证与软禁忌修复
# =============================================================================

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_rng_state() -> Dict[str, Any]:
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _pad_2d(seqs: Sequence[Sequence[int]], pad_val: int) -> torch.Tensor:
    out = torch.full((len(seqs), max(len(s) for s in seqs)), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(list(s), dtype=torch.long)
    return out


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
        if ttype == "repair":
            er = r["exec_result"]
            fb = format_official_verdict(er["valid"], er["step"], er["reason"])
            if use_rem and er["reason"] == "goal_not_reached":
                rem_fn = format_unary_delta if repr_mode == "alpha_unary" else format_action_delta
                rem = rem_fn(tuple(er["last_safe_position"]), task.goal)
        enc = encode_prompt_with_spans(
            tokenizer, task, ttype, repr_mode=repr_mode, shift=sh,
            candidate=r.get("candidate_actions"), feedback=fb, rem_text=rem,
        )
        ref = r["reference_actions"]
        labels = encode_action_target_ids(tokenizer, ref)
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


def collate_planner_batch(batch: Sequence[Mapping[str, Any]], pad_id: int, device: torch.device) -> Dict[str, Any]:
    labels = _pad_2d([x["labels"] for x in batch], -100).to(device)
    max_t = labels.shape[1]
    opt_m = torch.zeros((len(batch), max_t, 4), dtype=torch.bool, device=device)
    aff_l = torch.full((len(batch), max_t, 4), -100, dtype=torch.long, device=device)
    for i, x in enumerate(batch):
        t = len(x["labels"])
        opt_m[i, :t] = torch.tensor(x["opt_mask"], dtype=torch.bool, device=device)
        aff_l[i, :t] = torch.tensor(x["aff_labels"], dtype=torch.long, device=device)
    cpos = None
    if batch[0]["canvas_pos"] is not None:
        cpos = torch.tensor([x["canvas_pos"] for x in batch], dtype=torch.long, device=device)
    return {
        "input_ids": _pad_2d([x["input_ids"] for x in batch], pad_id).to(device),
        "attention_mask": _pad_2d([x["attention_mask"] for x in batch], 0).to(device),
        "labels": labels, "canvas_pos": cpos, "opt_action_mask": opt_m, "affordance_labels": aff_l,
    }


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
        enc = encode_prompt_with_spans(tokenizer, task, "verify", repr_mode="beta", shift=sh, candidate=cand)
        L = len(cand)
        cell_t, trace = [-100] * L, [tuple(p) for p in er["trace"]]
        for t in range(min(L, len(trace) - 1)):
            cell_t[t] = cell_to_canvas_idx(trace[t + 1], sh)
        if not er["valid"] and er["step"] is not None and 1 <= er["step"] <= L:
            f_i = er["step"] - 1
            if er["reason"] in ("collision", "out_of_bounds") and er["attempted_position"] is not None:
                cell_t[f_i] = cell_to_canvas_idx(tuple(er["attempted_position"]), sh)
            elif er["reason"] == "out_of_bounds":
                cell_t[f_i] = OUT_CELL_IDX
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
    for u in units:
        if cur and len(cur) + len(u) > batch_size:
            batches.append(cur)
            cur = []
        cur.extend(u)
    if cur:
        batches.append(cur)
    return batches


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


def _has_non_finite_grad(model: torch.nn.Module, grad_norm: torch.Tensor) -> bool:
    if not torch.isfinite(grad_norm):
        return True
    return any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())


def _vram_gb(device: torch.device) -> Tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    return (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 4),
        round(torch.cuda.max_memory_reserved(device) / (1024**3), 4),
    )


# 统一 bf16 训练循环：强制 epochs <= 3.0，检查 loss 与梯度范数有限性，支持无副作用第 40 步 Pilot 回调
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
    if epochs <= 0.0 or epochs > 3.0:
        raise ContractError(f"Official red line: 0 < epochs <= 3.0, got {epochs}")
    if pilot_at_update is not None and pilot_hook is None:
        raise ContractError("pilot_at_update specified without a wired pilot_hook.")
    seed_everything(seed)
    model.to(device).train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    groups = [{"params": model.backbone_parameters(), "lr": backbone_lr, "weight_decay": weight_decay}]
    if model.new_head_parameters():
        groups.append({"params": model.new_head_parameters(), "lr": head_lr, "weight_decay": weight_decay})
    opt = torch.optim.AdamW(groups)

    full_ep = int(math.ceil(epochs))
    epoch_batches: List[List[Dict[str, Any]]] = []
    for ep in range(full_ep):
        eb = batches_fn(ep)
        if ep == full_ep - 1:
            eb = eb[: max(1, int(round(len(eb) * (epochs - ep))))]
        epoch_batches.append(eb)
    total_updates = max(1, sum(math.ceil(len(eb) / grad_accum) for eb in epoch_batches))
    sched = get_cosine_schedule_with_warmup(opt, int(total_updates * warmup_ratio), total_updates)

    t0 = time.perf_counter()
    actual_upd = skipped_upd = consec_skips = seen_ex = 0
    hist: List[float] = []
    pilot_rep: Optional[Dict[str, Any]] = None
    amp = use_bf16 and device.type == "cuda"

    for eb in epoch_batches:
        for st in range(0, len(eb), grad_accum):
            chunk = eb[st : st + grad_accum]
            opt.zero_grad(set_to_none=True)
            cn = sum(int(b["input_ids"].shape[0]) for b in chunk)
            denoms = chunk_denoms_fn(chunk) if chunk_denoms_fn is not None else None
            closs, bad = 0.0, False
            for b in chunk:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss, _ = loss_fn(b, denoms)
                if not torch.isfinite(loss):
                    bad = True
                    break
                if denoms is None:
                    w = float(b["input_ids"].shape[0]) / float(cn)
                    (loss * w).backward()
                    closs += float(loss.detach().item()) * w
                else:
                    loss.backward()
                    closs += float(loss.detach().item())
            if bad or _has_non_finite_grad(model, torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                opt.zero_grad(set_to_none=True)
                skipped_upd += 1
                consec_skips += 1
                if consec_skips >= 10:
                    raise ContractError("Aborting training after 10 consecutive non-finite chunks.")
                continue
            consec_skips = 0
            opt.step()
            sched.step()
            actual_upd += 1
            seen_ex += cn
            hist.append(closs)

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


# 验证器单标量温度校准：冻结其余权重仅优化 log_temperature，下界截断 min=0.0 保证 T >= 1.0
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
    if not actions:
        vp = VerifierPrediction(
            False, 1, "goal_not_reached", 0.0, "invalid | step=1 | reason=goal_not_reached", 5, 1.0, (0.0, 1.0)
        )
        return vp, 0.0
    sh = choose_shift("eval", task.height, task.width, split_mode="eval", fixed_shift=fixed_shift)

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

    fwd = _one(task, actions)
    if not reciprocal:
        return fwd, fwd.p_valid
    rev_t, rev_a = invert_task_and_plan(task, actions)
    assert rev_a is not None
    return fwd, min(fwd.p_valid, _one(rev_t, rev_a).p_valid)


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


VALID_SEARCH_PROTOCOLS = frozenset({"legacy_e1", "v3_multiscale"})


def _validate_search_protocol(protocol: str) -> bool:
    """Validate search_protocol and return True iff legacy 06debde E1 protocol."""
    if protocol not in VALID_SEARCH_PROTOCOLS:
        raise ContractError(f"Invalid search_protocol {protocol!r}; expected one of {sorted(VALID_SEARCH_PROTOCOLS)}")
    return protocol == "legacy_e1"


# Arm E（带执行器指导）：严格 0 退化、0 重复执行；通过 search_protocol 显式区分 legacy_e1 与 v3_multiscale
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
    pool, seen, stats = [list(initial_actions)], {tuple(initial_actions)}, {"hard_ban_hits": 0}

    def _ret(final_acts: List[str], rnds: int) -> Dict[str, Any]:
        rep_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "final_actions": final_acts, "initial_actions": list(initial_actions), "candidate_pool": pool,
            "rounds_used": rnds, "hard_ban_hits": stats["hard_ban_hits"],
            "repair_latency_ms": rep_ms, "latency_ms": direct_g_latency_ms + rep_ms,
        }

    init_res = execute(task, initial_actions)
    if init_res.valid:
        return _ret(list(initial_actions), 0)
    bans: Set[TabuEdge] = set()
    cur_c, cur_r = list(initial_actions), init_res
    if (e0 := tabu_edge_from_failure(cur_c, cur_r.step, cur_r.reason)):
        bans.add(e0)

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
            if (e := tabu_edge_from_failure(acts, res.step, res.reason)):
                bans.add(e)
            last_fail = (acts, res)
        return last_fail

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
        next_c, next_r = cur_c, cur_r
        for _, pref in plan_branch_prefixes(
            cur_c, cur_r.step, cur_r.reason, rnd, include_rewind_1=use_of
        ):
            cands = generate_cpat_candidates(
                planner, tokenizer, ids, mask, cpos,
                prefix_actions=pref, hard_bans=bans, no_backtrack=no_bt, stats_out=stats,
            )
            hit = _try_cands(cands, rnd)
            if hit is not None:
                if hit[1].valid:
                    return _ret(hit[0], rnd)
                if is_legacy or cur_r.reason not in ("collision", "out_of_bounds") or hit[1].reason in (
                    "collision", "out_of_bounds"
                ):
                    next_c, next_r = hit
        cur_c, cur_r = next_c, next_r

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
    return _ret(cur_c, max_rounds)


# Arm S（零在线执行器）：整段逻辑包裹在 forbid_online_executor() 上下文内，任何执行器调用直接报错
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
    is_legacy = _validate_search_protocol(search_protocol)
    no_bt = not is_legacy
    use_of = not is_legacy
    early_stop = not is_legacy
    t0 = time.perf_counter()
    # 关键隔离边界：进入零在线执行器守卫，禁止一切 execute() 调用
    with forbid_online_executor():
        p0, s0 = score_plan_with_verifier(
            verifier, verifier_tokenizer, task, initial_actions, device,
            reciprocal=use_reciprocal_verify, fixed_shift=fixed_shift,
        )
        scored: List[Tuple[List[str], float]] = [(list(initial_actions), s0)]

        def _ret(best_a: List[str], best_s: float, rnds: int) -> Dict[str, Any]:
            rep_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "final_actions": best_a, "initial_actions": list(initial_actions),
                "initial_score": s0, "final_score": best_s,
                "candidate_pool": [x[0] for x in scored], "candidate_scores": [x[1] for x in scored],
                "rounds_used": rnds, "repair_latency_ms": rep_ms, "latency_ms": direct_g_latency_ms + rep_ms,
            }

        def _is_accept(sc: float) -> bool:
            return early_stop and sc >= skip_thresh and sc >= abs_thresh and (sc - s0) >= delta_thresh

        if s0 >= skip_thresh:
            return _ret(list(initial_actions), s0, 0)
        soft: Dict[TabuEdge, float] = {}
        cur_c, cur_p, seen = list(initial_actions), p0, {tuple(initial_actions)}
        if (e0 := tabu_edge_from_failure(cur_c, cur_p.step, cur_p.reason)):
            soft[e0] = max(0.0, 1.0 - cur_p.p_valid)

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
                if (e := tabu_edge_from_failure(acts, vp.step, vp.reason)):
                    soft[e] = max(soft.get(e, 0.0), 1.0 - vp.p_valid)
                if _is_accept(sc):
                    return (acts, sc), last_upd
                last_upd = (acts, vp)
            return None, last_upd

        for rnd in range(1, max_rounds + 1):
            rem = (
                ENDPOINT_TO_REM.get(cur_p.endpoint_class)
                if (cur_p.reason == "goal_not_reached" and cur_p.endpoint_conf >= rem_conf_thresh)
                else None
            )
            if rem is not None and repr_mode == "alpha_unary":
                rem = rem.split()[0]
            ids, mask, cpos = _enc_planner_one(
                planner_tokenizer, task, "repair" if use_r_prompt else "generate", repr_mode, device,
                cand=cur_c if use_r_prompt else None, fb=cur_p.verdict_str if use_r_prompt else None,
                rem=rem if use_r_prompt else None, fixed_shift=fixed_shift,
            )
            next_c, next_p = cur_c, cur_p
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
                if upd is not None and (
                    is_legacy
                    or cur_p.reason not in ("collision", "out_of_bounds")
                    or upd[1].reason in ("collision", "out_of_bounds")
                ):
                    next_c, next_p = upd
            cur_c, cur_p = next_c, next_p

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

        best_a, best_s = max(scored, key=lambda x: x[1])
        if best_a != list(initial_actions) and not (best_s >= abs_thresh and (best_s - s0) >= delta_thresh):
            best_a, best_s = list(initial_actions), s0
        return _ret(best_a, best_s, max_rounds)
