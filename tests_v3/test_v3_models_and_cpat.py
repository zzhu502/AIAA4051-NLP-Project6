# 用小型模型和模拟实验检查训练与修复流程，重点验证模型怎样读题、更新参数，以及两种修复方式怎样选择路线。

"""Cat 1 Offline Model & CPAT Tests + Explicit Gate 2 Regressions:
  P0-05 (seed before init), P0-06 (Verifier exact GA <1e-4 on 8+7 & 2+3 w/ Twins),
  P0-07 (non-finite gradient skip), P0-08 (wired Pilot hook), P0-09/10 (OOF fold & primary/freeze guards),
  P1-02 (BART multi-beam PAD dead branch), P1-03 (prefill ban/length guard),
  P1-04 (Arm E reciprocal dedup), P1-05 (Arm S dual tokenizers), P1-06 (temp grad restore),
  P1-07 (Twins zero post-first-error suffix gradient), P1-14 (exact LR scheduler steps),
  plus FP32-locked Survival-Hazard under CPU bf16 autocast.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, BartConfig, BartForConditionalGeneration, T5Config, T5ForConditionalGeneration

import run_v3
from v3.cpat import (
    EOS_ACTION,
    StatelessCPATLogitsProcessor,
    TabuEdge,
    build_prefill_decoder_ids,
    generate_cpat_candidates,
)
from v3.engine import (
    build_twin_aware_batches,
    calibrate_verifier_temperature,
    collate_planner_batch,
    collate_verifier_batch,
    prepare_planner_examples,
    prepare_verifier_examples,
    run_arm_e_one,
    run_arm_s_one,
    run_training_loop,
    score_plan_with_verifier,
    seed_everything,
)
from v3.grid import ContractError, TaskView, execute, shortest_path
from v3.model import (
    GroundedSurvivalVerifier,
    SpatialPlanner,
    compute_head_init_sha256,
    compute_planner_chunk_denominators,
    compute_verifier_chunk_denominators,
    factorized_survival_log_probs,
    pack_flat_outcome_log_probs,
)
from v3.prompts import SHIFTS_6X6, encode_action_target_ids, encode_prompt_with_spans, get_action_token_tables

BACKBONES = ("google-t5/t5-base", "google/flan-t5-base", "facebook/bart-base")


# 准备固定的 6×6 小题，用于构造碰撞、越界、非法动作和提前停止这几类案例。
def _task6() -> TaskView:
    cells = (
        (0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 0),
    )
    return TaskView(6, 6, cells, start=(0, 0), goal=(3, 3))


# 换一张 7×7 的图，检查跨尺寸输入和训练时没见过的六格位移。
def _task7() -> TaskView:
    cells = tuple(tuple(1 if (r, c) in {(1, 1), (3, 4), (5, 2)} else 0 for c in range(7)) for r in range(7))
    return TaskView(7, 7, cells, start=(0, 0), goal=(6, 6))


# 用很小的随机 T5 网络测试接口和梯度。这里关心计算方式，模型本身无需学会走迷宫。
def _tiny_t5(tok) -> T5ForConditionalGeneration:
    cfg = T5Config(
        vocab_size=max(len(tok), 32128), d_model=32, d_kv=16, d_ff=64, num_layers=1, num_heads=2,
        decoder_start_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
    return T5ForConditionalGeneration(cfg)


# 换用小型 BART，专门覆盖另一种解码起始符和分词方式。
def _tiny_bart(tok) -> BartForConditionalGeneration:
    cfg = BartConfig(
        vocab_size=len(tok), d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
        decoder_start_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        forced_bos_token_id=tok.bos_token_id, no_repeat_ngram_size=3,
    )
    return BartForConditionalGeneration(cfg)


# 同一组检查对三种分词器各跑一遍。地图大小改变后仍应能找到 81 个画布位置和各个动作的位置。
@pytest.mark.parametrize("model_id", BACKBONES)
def test_all_three_tokenizers_9x9_and_alpha_spans(model_id: str) -> None:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    t6, t7 = _task6(), _task7()
    cand = ["down", "down", "right", "jump", "left"]
    for sh in SHIFTS_6X6:
        enc = encode_prompt_with_spans(tok, t6, "verify", repr_mode="beta", shift=sh, candidate=cand)
        # 画布表示有格子索引，alpha 表示只用相对位置。输出动作最后要有结束符。
        assert enc.canvas_positions is not None and len(enc.canvas_positions) == 81 and len(enc.action_positions) == len(cand)
    assert len(encode_prompt_with_spans(tok, t7, "verify", repr_mode="beta", shift=(1, 1), candidate=cand).canvas_positions or []) == 81
    assert encode_prompt_with_spans(tok, t6, "repair", repr_mode="alpha", candidate=cand, feedback="invalid | step=4 | reason=illegal_action", rem_text="down 1").canvas_positions is None
    assert encode_action_target_ids(tok, ["down", "down", "right"])[-1] == tok.eos_token_id


# 即使外层开启低精度计算，首错概率仍应保持足够精确。检查每条路线的所有互斥结果加起来等于 1。
def test_fp32_locked_survival_hazard_under_bf16_autocast() -> None:
    torch.manual_seed(0)
    bsz, max_l = 4, 14
    step_l, end_l = torch.randn(bsz, max_l, 4), torch.randn(bsz, 6)
    mask = torch.zeros((bsz, max_l), dtype=torch.bool)
    for i, L in enumerate((1, 5, 10, 14)):
        mask[i, :L] = True
    # 在混合精度环境下调用概率函数，模拟训练器从外面打开自动精度切换的情况。
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        lp_v, lp_g, lp_f, _ = factorized_survival_log_probs(step_l, end_l, mask, torch.tensor(1.3))
        probs = torch.exp(pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, mask))
    for i, L in enumerate((1, 5, 10, 14)):
        assert abs(probs[i, : 3 * L + 2].sum().item() - 1.0) < 1e-6


# 分别用 T5 和 BART 检查初始化、梯度累积和校准，确保结果不依赖某一个模型家族。
@pytest.mark.parametrize("family", ("t5", "bart"))
def test_p0_05_p0_06_p1_06_p1_07_seed_verifier_exact_ga_and_twins_zero_suffix_grad(family: str) -> None:
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dev = torch.device("cpu")
    base = _tiny_t5(tok) if family == "t5" else _tiny_bart(tok)

    seed_everything(42)
    v_a = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    _ = torch.randn(99)  # 故意消耗随机数，再重设种子。
    seed_everything(42)
    v_b = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    # 同一个种子初始化两次，先比新增层的指纹，再直接比较每一个参数。
    assert compute_head_init_sha256(v_a) == compute_head_init_sha256(v_b)
    assert max((a - b).abs().max().item() for a, b in zip(v_a.new_head_parameters(), v_b.new_head_parameters())) == 0.0

    # 构造五道验证题，拆成大小为 2 和 3 的两批。只有第二批有配对题，能暴露错误的平均方式。
    t = _task6()
    sp = shortest_path(t)
    assert sp is not None
    c_val = sp
    c_coll = ["right", "down", "down", "down", "right", "right"]  # 第 2 步撞墙。
    c_oob = ["up", "right", "down"]
    c_ill = ["jump", "down", "right"]
    c_gnr = sp[:-1]
    v_rows = [
        {"sample_id": "v0", "task_type": "verify", "task": t.to_dict(), "candidate_actions": c_oob, "exec_result": execute(t, c_oob).to_dict()},
        {"sample_id": "v1", "task_type": "verify", "task": t.to_dict(), "candidate_actions": c_ill, "exec_result": execute(t, c_ill).to_dict()},
        {"sample_id": "v2", "task_type": "verify", "task": t.to_dict(), "candidate_actions": c_gnr, "exec_result": execute(t, c_gnr).to_dict()},
        {"sample_id": "v3", "task_type": "verify", "task": t.to_dict(), "candidate_actions": c_val, "exec_result": execute(t, c_val).to_dict(), "twin_pair_id": "tw_1"},
        {"sample_id": "v4", "task_type": "verify", "task": t.to_dict(), "candidate_actions": c_coll, "exec_result": execute(t, c_coll).to_dict(), "twin_pair_id": "tw_1"},
    ]
    # 从完全相同的参数出发。一份模型一次算完整批，另一份分两次累加，最后比较梯度。
    items = prepare_verifier_examples(v_rows, tok, split_mode="train")
    v1 = copy.deepcopy(v_a).eval()
    v2 = copy.deepcopy(v_a).eval()
    bf = collate_verifier_batch(items, int(tok.pad_token_id), dev)
    v1.zero_grad()
    lf, _ = v1.compute_loss(bf, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5)
    lf.backward()

    v2.zero_grad()
    chunks = [collate_verifier_batch(items[:2], int(tok.pad_token_id), dev), collate_verifier_batch(items[2:], int(tok.pad_token_id), dev)]
    den = compute_verifier_chunk_denominators(chunks)
    for bm in chunks:
        lm, _ = v2.compute_loss(bm, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5, chunk_denoms=den)
        lm.backward()
    g1 = torch.cat([p.grad.reshape(-1) for p in v1.parameters() if p.grad is not None])
    g2 = torch.cat([p.grad.reshape(-1) for p in v2.parameters() if p.grad is not None])
    rel_l2 = float(torch.linalg.norm(g1 - g2) / (torch.linalg.norm(g1) + 1e-12))
    # 相对误差小于万分之一，说明两种分批方式得到的梯度足够接近。
    assert rel_l2 < 1e-4, f"Verifier GA failed ({family}): rel_l2={rel_l2}"

    t_a = TaskView(4, 4, ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), start=(0, 0), goal=(2, 1))
    t_b = TaskView(4, 4, ((0, 1, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0)), start=(0, 0), goal=(2, 1))
    cand3 = ["down", "down", "right"]  # 同一路线在图 A 成功，在图 B 第 2 步撞墙。
    tw_items = prepare_verifier_examples([
        {"sample_id": "ta", "task_type": "verify", "task": t_a.to_dict(), "candidate_actions": cand3, "exec_result": execute(t_a, cand3).to_dict(), "twin_pair_id": "p"},
        {"sample_id": "tb", "task_type": "verify", "task": t_b.to_dict(), "candidate_actions": cand3, "exec_result": execute(t_b, cand3).to_dict(), "twin_pair_id": "p"},
    ], tok, split_mode="train")
    tw_b = collate_verifier_batch(tw_items, int(tok.pad_token_id), dev)
    v_tw = copy.deepcopy(v_a).eval()
    captured = {}
    orig_fwd = v_tw.forward
    # 暂时拦截前向计算，保留中间输出的梯度，才能检查首错以后的动作是否还影响配对损失。
    def _hooked(*a, **kw):
        o = orig_fwd(*a, **kw)
        o["step_logits"].retain_grad()
        o["end_logits"].retain_grad()
        captured["out"] = o
        return o
    v_tw.forward = _hooked  # type: ignore[method-assign]
    v_tw.zero_grad()
    ltw, _ = v_tw.compute_loss(tw_b, cell_lambda=0.0, end_lambda=0.0, twin_lambda=0.5)
    ltw.backward()
    # 该样本第 2 步已经失败，所以第 3 步和终点分数在这项损失下的梯度应当为零。
    assert float(captured["out"]["step_logits"].grad[1, 2].abs().max().item()) == 0.0
    assert float(captured["out"]["end_logits"].grad[1].abs().max().item()) == 0.0

    v_cal = copy.deepcopy(v_a).train()
    orig_req = [p.requires_grad for p in v_cal.parameters()]
    temp_val = calibrate_verifier_temperature(v_cal, [bf], steps=3)
    # 校准完成要恢复模型原有的训练状态和各参数的梯度开关，不能把临时冻结带回训练。
    assert temp_val >= 1.0 and v_cal.training is True
    assert [p.requires_grad for p in v_cal.parameters()] == orig_req

    from v3.prompts import render_prompt
    t7_far = TaskView(7, 7, tuple(tuple(1 if (r, c) in {(1, 1), (3, 3)} else 0 for c in range(7)) for r in range(7)), (0, 0), (6, 6))
    txt_u, _, _ = render_prompt(t7_far, "generate", repr_mode="alpha_unary")
    # 用 7×7 的长距离题检查重复方向词表示，提示里不应再出现距离数字。
    assert not any(ch.isdigit() for ch in txt_u), f"alpha_unary emitted OOD digits: {txt_u}"
    enc_u = encode_prompt_with_spans(tok, t7_far, "generate", repr_mode="alpha_unary")
    assert 10 < len(enc_u.input_ids) <= 256


# 这里专门检查损失值正常但梯度异常，以及约定的试跑没有执行等训练边界情况。
def test_p0_07_non_finite_grad_skip_and_p0_08_pilot_mandatory_and_p1_14_exact_steps() -> None:
    # 这个小模型故意让平方根在零点产生无穷梯度，用它检查优化器会不会误更新。
    class _Toy(torch.nn.Module):
        # 给参数设零初值，构造损失值为零但导数异常的边界情况。
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.0))
        # 用和真实模型一样的接口，把唯一参数交给训练循环。
        def backbone_parameters(self):
            return [self.p]
        # 这个模型没有额外的分类层，返回空列表即可。
        def new_head_parameters(self):
            return []
    toy = _Toy()
    dummy_b = [{"input_ids": torch.zeros((2, 2), dtype=torch.long)}]
    res = run_training_loop(
        toy, lambda ep: dummy_b, lambda b, den: (toy.p.sqrt(), {}),
        epochs=1.0, grad_accum=1, use_bf16=False,
    )
    # 损失有限也不能放过异常梯度。该次更新应被跳过，真正的更新次数仍是零。
    assert res["actual_optimizer_updates"] == 0 and res["skipped_updates"] == 1 and torch.isfinite(toy.p)

    # 换成可正常训练的小模型，排除梯度干扰，单独检查试跑回调能否按约定触发。
    class _Good(torch.nn.Module):
        # 用非零参数的平方作为正常损失，便于检查回调触发条件。
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(1.0))
        # 将标量当作基础模型参数交给优化器。
        def backbone_parameters(self):
            return [self.p]
        # 这里只测试更新次数，无需添加分类层。
        def new_head_parameters(self):
            return []
    # 开启试跑却没有提供回调，或训练结束时还没到触发步数，都应报错。
    with pytest.raises(ContractError):
        run_training_loop(_Good(), lambda ep: dummy_b, lambda b, d: ((b["input_ids"].float().sum() + _Good().p) ** 2, {}), epochs=1.0, grad_accum=1, use_bf16=False, pilot_at_update=1, pilot_hook=None)
    g = _Good()
    with pytest.raises(ContractError):
        run_training_loop(g, lambda ep: dummy_b, lambda b, d: (g.p ** 2, {}), epochs=1.0, grad_accum=1, use_bf16=False, pilot_at_update=5, pilot_hook=lambda ctx: ctx)

    g2 = _Good()
    ep_lens = [5, 5, 4]  # 每两批更新一次，三轮合计 3 + 3 + 2 = 8 次。
    s2 = run_training_loop(
        g2, lambda ep: dummy_b * ep_lens[ep], lambda b, d: (g2.p ** 2, {}),
        epochs=3.0, grad_accum=2, use_bf16=False,
    )
    # 各轮批次数不同，先分别计算每轮的更新次数再相加，和实际更新计数对照。
    assert s2["planned_updates"] == 8 and s2["actual_optimizer_updates"] == 8


# 在两种模型上检查 CPAT 的生成限制和两条修复流程，包含多候选排序、补齐符和分词器差异。
@pytest.mark.parametrize("family", ("t5", "bart"))
def test_p1_02_p1_03_p1_04_p1_05_cpat_pad_prefill_arm_e_dedup_and_arm_s_dual_tok(family: str) -> None:
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    other_id = "facebook/bart-base" if family == "t5" else "google-t5/t5-base"
    other_tok = AutoTokenizer.from_pretrained(other_id, local_files_only=True)
    planner = SpatialPlanner(_tiny_t5(tok) if family == "t5" else _tiny_bart(tok), use_2d_pos=True)
    ver_other = GroundedSurvivalVerifier(_tiny_t5(other_tok) if family == "bart" else _tiny_bart(other_tok), arch="grounded_survival", gru_dim=32)
    t = _task6()
    enc = encode_prompt_with_spans(tok, t, "generate", repr_mode="beta", shift=(1, 1))
    ids, mask, cpos = torch.tensor([enc.input_ids]), torch.tensor([enc.attention_mask]), torch.tensor([enc.canvas_positions])

    fs, _ = get_action_token_tables(tok)
    up_tid = fs["up"][0]
    dead_bans = [TabuEdge(("up",), a) for a in ("up", "down", "left", "right", EOS_ACTION)]
    h_hook = planner.base.lm_head.register_forward_hook(
        lambda _m, _inp, out: out + torch.nn.functional.one_hot(
            torch.tensor(up_tid, device=out.device), num_classes=out.shape[-1]
        ).to(out.dtype) * 20.0
    )
    # 让模型真的尝试一条后续动作全被禁止的分支，检查补齐符会不会让这条死路被误判为正常路线。
    try:
        cands = generate_cpat_candidates(
            planner, tok, ids, mask, cpos, hard_bans=dead_bans, num_beams=3, num_return=3, max_actions=2,
        )
    finally:
        h_hook.remove()
    saw_up = False
    for acts, ok in cands:
        if acts == ["up"]:
            saw_up = True
            assert ok is False, f"Dead branch ['up'] wrongly marked feasible on {family}!"
    # 如果模型根本没走过 up 分支，前面的断言就没有覆盖要测的情况，所以还要确认分支确实出现过。
    assert saw_up, f"Test was vacuous: ['up'] never appeared in {family} 3-beam candidates: {cands}"

    # 预先填入的动作已经违反硬限制或超过长度上限时，应直接放弃这个分支。
    assert generate_cpat_candidates(planner, tok, ids, mask, cpos, prefix_actions=["up"], hard_bans=[TabuEdge((), "up")]) == []
    assert generate_cpat_candidates(planner, tok, ids, mask, cpos, prefix_actions=["up", "down"], max_actions=1) == []

    _, cs = get_action_token_tables(tok)
    down_tid = cs["down"][0]
    h_nb = planner.base.lm_head.register_forward_hook(
        lambda _m, _inp, out: out + torch.nn.functional.one_hot(
            torch.tensor(down_tid, device=out.device), num_classes=out.shape[-1]
        ).to(out.dtype) * 20.0
    )
    try:
        nb_cands = generate_cpat_candidates(
            planner, tok, ids, mask, cpos, prefix_actions=["up"], max_actions=3, no_backtrack=True,
        )
    finally:
        h_nb.remove()
    # 开启防折返后，以 up 开头的路线下一步不能马上 down，即使模型给它很高分。
    assert nb_cands and all(len(a) < 2 or a[1] != "down" for a, ok in nb_cands if ok)

    e_out = run_arm_e_one(planner, tok, t, ["up"], torch.device("cpu"), max_rounds=1, use_reciprocal=True)
    pool_tuples = [tuple(x) for x in e_out["candidate_pool"]]
    # Arm E 尝试反向规划后也应去重，同一条路线只在候选池里出现一次。
    assert len(pool_tuples) == len(set(pool_tuples)), f"Duplicate candidates in Arm E pool: {pool_tuples}"

    s_out = run_arm_s_one(
        planner, ver_other, tok, other_tok, t, ["right", "down"], torch.device("cpu"),
        max_rounds=1, skip_thresh=0.99, use_reciprocal_plan=True, use_reciprocal_verify=True,
    )
    # 规划器和验证器使用不同分词器时，Arm S 仍应能完成一次检查并返回候选和耗时。
    assert s_out["candidate_pool"] and s_out["latency_ms"] >= 0.0


# 用临时文件检查命令行边界，覆盖折号、冻结清单和只读的历史记录查询。
def test_p0_09_p0_10_p1_11_p1_12_cli_oof_select_freeze_and_readonly_trace(tmp_path: Path) -> None:
    # 两折诊断的折号只有 0 和 1，传 2 应被拒绝。
    with pytest.raises(ContractError):
        run_v3._validate_oof_fold(2)
    cfg = json.loads((Path(__file__).resolve().parent.parent / "configs/v3.json").read_text(encoding="utf-8"))
    # 空清单不能作为一次正式开箱的依据。
    with pytest.raises(ContractError):
        run_v3._validate_freeze_manifest(cfg, {})
    runs_d = tmp_path / "artifacts/v3/runs/demo"
    runs_d.mkdir(parents=True)
    (runs_d / "summary.json").write_text(json.dumps({"arm_s": {"success_rate": 0.93}}), encoding="utf-8")
    ledger_p = tmp_path / "artifacts/v3/cost_ledger.jsonl"
    fake_cfg = {"paths": {"runs_dir": str(runs_d.parent), "ledger": str(ledger_p)}}
    run_v3.cmd_trace(fake_cfg, type("A", (), {"run": "demo", "metric": None, "sample": None, "arm": None})())
    # 查询历史记录不会产生新的推理费用，因此也不应新建账本。
    assert not ledger_p.exists()


# 用两种不等长的分批方式再次检验梯度累积，分别覆盖配对样本和规划器辅助任务。
@pytest.mark.parametrize("family", ("t5", "bart"))
def test_p0_06_8_plus_7_twin_aware_ga_and_planner_2_plus_3_ga(family: str) -> None:
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dev = torch.device("cpu")
    base = _tiny_t5(tok) if family == "t5" else _tiny_bart(tok)
    t = _task6()
    sp = shortest_path(t)
    assert sp is not None

    cands = [
        sp, ["right", "down", "down", "down", "right", "right"], ["up", "right", "down"],
        ["jump", "down", "right"], sp[:-1],
    ]
    v_rows = []
    for i in range(15):
        c = cands[i % len(cands)]
        r = {
            "sample_id": f"v_{i}", "task_type": "verify", "task": t.to_dict(),
            "candidate_actions": c, "exec_result": execute(t, c).to_dict(),
        }
        if i in (13, 14):
            r["twin_pair_id"] = "tw_last"
        v_rows.append(r)
    v_items = prepare_verifier_examples(v_rows, tok, split_mode="train")
    raw_b = build_twin_aware_batches(v_items, 8, random.Random(7))
    # 先确认 15 条样本真被分成 8 和 7，避免无意中只测试了整批输入。
    assert len(raw_b) == 2 and sorted(len(x) for x in raw_b) == [7, 8]
    ver = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    pad_id = int(tok.pad_token_id)
    v_chunks = [collate_verifier_batch(b, pad_id, dev) for b in raw_b]
    v_full = collate_verifier_batch([x for b in raw_b for x in b], pad_id, dev)
    v_err = run_v3._check_ga_parity(
        ver, v_full, v_chunks,
        lambda m, b, d: m.compute_loss(b, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5, chunk_denoms=d)[0],
        compute_verifier_chunk_denominators(v_chunks),
    )
    # 用完整一批算出的梯度作为基准，检验按对组批的验证器结果。
    assert v_err < 1e-4, f"8+7 Verifier GA failed ({family}): {v_err}"

    t7 = _task7()
    sp7 = shortest_path(t7)
    # 再构造长短不同的规划题，检查多个最优动作和四邻格辅助损失一起启用时的分母。
    assert sp7 is not None
    p_rows = [
        {"sample_id": f"g_{i}", "task_type": "generate", "rf_stratum": "rf_fail_reorder",
         "task": (t if i % 2 == 0 else t7).to_dict(), "reference_actions": sp if i % 2 == 0 else sp7}
        for i in range(5)
    ]
    p_items = prepare_planner_examples(p_rows, tok, use_set_loss=True, use_affordance=True)
    fs, cs = get_action_token_tables(tok)
    ft = [fs[a][0] for a in ("up", "down", "left", "right")]
    ct = [cs[a][0] for a in ("up", "down", "left", "right")]
    pl = SpatialPlanner(copy.deepcopy(base), use_2d_pos=True, use_affordance=True)
    p_chunks = [collate_planner_batch(p_items[:2], pad_id, dev), collate_planner_batch(p_items[2:], pad_id, dev)]
    p_err = run_v3._check_ga_parity(
        pl, collate_planner_batch(p_items, pad_id, dev), p_chunks,
        lambda m, b, d: m.compute_loss(
            b["input_ids"], b["attention_mask"], b["labels"], canvas_pos=b["canvas_pos"],
            opt_action_mask=b["opt_action_mask"], first_action_tids=ft, cont_action_tids=ct,
            set_loss_lambda=0.25, affordance_labels=b["affordance_labels"], affordance_lambda=0.1, chunk_denoms=d,
        )[0],
        compute_planner_chunk_denominators(p_chunks),
    )
    assert p_err < 1e-4, f"2+3 Planner GA failed ({family}): {p_err}"


# 两次训练只有一个差别：第二次在第 40 次更新时插入会消耗随机数的试跑。最终模型应该完全相同。
def test_p0_08_step40_pilot_rng_restoration_bit_exact() -> None:
    import numpy as np

    # 单参数模型方便逐值对照，减少复杂网络自身随机性对测试的干扰。
    class _Lin(torch.nn.Module):
        # 两次试验都从同一个数值出发，才能检查中途试跑是否影响结果。
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.5))
        # 训练器通过这个接口获取可更新的权重。
        def backbone_parameters(self):
            return [self.w]
        # 模型只有一个基础权重，没有另一组待训练参数。
        def new_head_parameters(self):
            return []

    batches = [{"input_ids": torch.tensor([[float(i)]])} for i in range(14)]
    m_a, m_b = _Lin(), _Lin()
    s_a = run_training_loop(
        m_a, lambda ep: batches, lambda b, d: ((m_a.w - 0.5) ** 2 + 0.01 * torch.rand(()), {}),
        epochs=3.0, grad_accum=1, use_bf16=False, seed=42,
    )
    post_a = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))

    # 故意消耗三个库的随机数。试跑结束后，训练器应该把三份随机状态都恢复。
    def _noisy_pilot(ctx):
        _ = [random.random(), np.random.rand(10), torch.randn(10)]
        ctx["ran"] = True
        return ctx

    s_b = run_training_loop(
        m_b, lambda ep: batches, lambda b, d: ((m_b.w - 0.5) ** 2 + 0.01 * torch.rand(()), {}),
        epochs=3.0, grad_accum=1, use_bf16=False, seed=42, pilot_at_update=40, pilot_hook=_noisy_pilot,
    )
    post_b = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))
    # 除了比较训练次数和最终权重，还检查下一次抽到的随机数，排除隐藏的随机状态变化。
    assert s_a["actual_optimizer_updates"] == 42 and s_b["pilot_report"]["ran"] is True
    assert float(m_a.w.item()) == float(m_b.w.item())
    assert s_a["final_loss"] == s_b["final_loss"] and post_a == post_b


# 输入题目按难度连续排列，仍应从三档都抽到题。随后检查折外诊断能否拒绝见过全部训练题的模型。
def test_p0_09_oof_stratification_and_full_train_ckpt_rejection(tmp_path: Path, monkeypatch) -> None:
    rows = (
        [{"sample_id": f"d{i}", "rf_stratum": "rf_fail_detour", "shortest_length": 7, "canonical_env_hash": f"hd{i}"} for i in range(100)]
        + [{"sample_id": f"r{i}", "rf_stratum": "rf_fail_reorder", "shortest_length": 6, "canonical_env_hash": f"hr{i}"} for i in range(100)]
        + [{"sample_id": f"v{i}", "rf_stratum": "rf_valid", "shortest_length": 4, "canonical_env_hash": f"hv{i}"} for i in range(100)]
    )
    picked = run_v3._stratified_sample_rows(rows, max_n=60, seed=42)
    strata = {r["rf_stratum"] for r in picked}
    assert strata == {"rf_fail_detour", "rf_fail_reorder", "rf_valid"}

    # 构造一个没有留出折的模型记录，检查来源校验能否在实际推理前拦下它。
    def _fake_load(kind, ck_dir, dev, **kw):
        prov = json.loads((ck_dir / "prov.json").read_text(encoding="utf-8"))
        return None, None, {"exp": {}, "provenance": prov}
    monkeypatch.setattr(run_v3, "_load_ckpt_model", _fake_load)

    for tag, prov in (
        ("full", {"oof_exclude_fold": None, "train_d4_hashes": ["other"]}),
        ("wrong_fold", {"oof_exclude_fold": 1, "train_d4_hashes": ["other"]}),
        ("d4_leak", {"oof_exclude_fold": 0, "train_d4_hashes": ["h_eval"]}),
    ):
        d = tmp_path / tag
        d.mkdir()
        (d / "prov.json").write_text(json.dumps(prov), encoding="utf-8")
        with pytest.raises(ContractError):
            run_v3._load_oof_verified("planner", d, 0, [{"canonical_env_hash": "h_eval"}], torch.device("cpu"))


# 模拟开发集选型和按分支复算。所有结果写在 pytest 分配的临时项目目录里。
def test_p0_10_p1_12_select_primary_dynamic_bart_binding_and_arm_recompute(tmp_path: Path, monkeypatch) -> None:
    from v3.eval import ComputeLedger, score_plan_predictions

    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    cfg = json.loads((Path(__file__).resolve().parent.parent / "configs/v3.json").read_text(encoding="utf-8"))
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]
    d_t5 = runs_dir / "e1_t5_dev"
    d_bart = runs_dir / "e1_bart_dev"
    d_bad = runs_dir / "e1_test_split"
    for d in (d_t5, d_bart, d_bad):
        d.mkdir(parents=True)
    (d_t5 / "summary.json").write_text(json.dumps({
        "split": "dev", "mode": "explore", "planner_model_id": "google-t5/t5-base",
        "effective_config": {"stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.70}, "verify": {"macro_f1": 0.85}, "ctrl_repair": {"success_rate": 0.80},
    }), encoding="utf-8")
    (d_bart / "summary.json").write_text(json.dumps({
        "split": "dev", "mode": "explore", "planner_model_id": "facebook/bart-base",
        "effective_config": {"stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.82}, "verify": {"macro_f1": 0.90}, "ctrl_repair": {"success_rate": 0.88},
    }), encoding="utf-8")
    (d_bad / "summary.json").write_text(json.dumps({
        "split": "test_id", "mode": "test_once", "planner_model_id": "google/flan-t5-base",
        "effective_config": {"stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.99}, "verify": {"macro_f1": 0.99}, "ctrl_repair": {"success_rate": 0.99},
    }), encoding="utf-8")

    # 只提供一种模型，或者把测试集成绩混进开发集，都会破坏选型条件。
    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5)]})())
    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bad)]})())

    run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bart)]})())
    mid, rev, b_lr, h_lr = run_v3._resolve_model_and_lrs(cfg, cfg["planner_exps"]["e3_primary_full"])
    # 这里特意让 BART 在模拟数据中获胜，确认 PRIMARY 跟着选型结果切换模型版本和学习率。
    assert mid == "facebook/bart-base" and rev == cfg["pinned_revisions"]["facebook/bart-base"]
    assert b_lr == 5e-5 and h_lr == 5e-4

    bad_fm = tmp_path / "artifacts/v3/bad_fm.json"
    bad_fm.write_text("{}", encoding="utf-8")
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)
    # 触发一次无效的正式评测请求，检查预检失败后临时目录里仍然没有锁文件。
    with pytest.raises(ContractError):
        run_v3.cmd_test_once(
            cfg,
            type("A", (), {"freeze_manifest": str(bad_fm), "unlock_sealed_test": True, "confirm_once": True})(),
            ledger,
        )
    assert not (tmp_path / cfg["paths"]["sealed_lock"]).exists()

    t = _task6()
    sp = shortest_path(t)
    assert sp is not None
    gold = [{"sample_id": "g1", "task": t.to_dict(), "shortest_length": len(sp), "rf_stratum": "rf_valid"}]
    all_preds = [
        {"sample_id": "g1", "arm": "direct_g", "final_actions": sp[:-1]},
        {"sample_id": "g1", "arm": "arm_e", "final_actions": sp},
        {"sample_id": "g1", "arm": "arm_s", "final_actions": sp},
    ]
    # 同一题在多个分支中都有答案。先按 arm 过滤再复算，验证各分支成绩互相独立。
    assert score_plan_predictions(gold, [p for p in all_preds if p["arm"] == "direct_g"])["success_rate"] == 0.0
    assert score_plan_predictions(gold, [p for p in all_preds if p["arm"] == "arm_s"])["success_rate"] == 1.0


# 串起多项入口检查：从初始化和路径保护，到模型选型、模拟冻结评测及最终统计。
def test_reaudit_p0_r02_r04_r05_p1_r02_r03_r04_r05_and_p2_r01(tmp_path: Path, monkeypatch) -> None:
    from unittest import mock
    from v3.data import build_explore_v3_dataset
    from v3.eval import ComputeLedger

    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    cfg = json.loads((Path(__file__).resolve().parent.parent / "configs/v3.json").read_text(encoding="utf-8"))
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]

    # 故意使用总和相同但排列不同的参数，检查参数指纹是否能识别内部数值顺序。
    class _H(torch.nn.Module):
        # 把给定序列变成一组参数，供两次指纹计算分别使用。
        def __init__(self, vals):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(vals, dtype=torch.float32))
        # 这里只让指纹函数读取刚才构造的这组参数。
        def new_head_parameters(self):
            return [self.w]
    assert compute_head_init_sha256(_H([1.0, 2.0, 3.0])) != compute_head_init_sha256(_H([3.0, 2.0, 1.0]))

    # 尝试越出 OOF 输出目录、覆盖受保护文件或请求零条采样，都应在真正读取数据前被拒绝。
    with pytest.raises(ContractError):
        run_v3._safe_oof_path(runs_dir, "../data/test_id.jsonl")
    with pytest.raises(ContractError):
        run_v3._safe_oof_path(runs_dir, "training_union_registry.jsonl")
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)
    with pytest.raises(ContractError):
        run_v3.cmd_oof_collect(
            cfg,
            type("A", (), {"fold0_planner_dir": "a", "fold1_planner_dir": "b", "out_name": "ok.jsonl", "max_per_fold": 0})(),
            ledger,
        )

    d_t5, d_mix = runs_dir / "b_t5", runs_dir / "b_mix"
    for d in (d_t5, d_mix):
        d.mkdir(parents=True)
    (d_t5 / "summary.json").write_text(json.dumps({
        "split": "dev", "mode": "explore", "planner_model_id": "google-t5/t5-base",
        "verifier_model_id": "google-t5/t5-base",
        "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.75}, "verify": {"macro_f1": 0.85}, "ctrl_repair": {"success_rate": 0.8},
    }), encoding="utf-8")
    (d_mix / "summary.json").write_text(json.dumps({
        "split": "dev", "mode": "explore", "planner_model_id": "facebook/bart-base",
        "verifier_model_id": "google-t5/t5-base",
        "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.90}, "verify": {"macro_f1": 0.90}, "ctrl_repair": {"success_rate": 0.9},
    }), encoding="utf-8")
    # 把 BART 规划器和 T5 验证器拼成一个基线，确认选型程序能发现基础模型不匹配。
    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_mix)]})())

    d_bart = runs_dir / "b_bart"
    d_bart.mkdir(parents=True)
    (d_bart / "summary.json").write_text(json.dumps({
        "split": "dev", "mode": "explore", "planner_model_id": "facebook/bart-base",
        "verifier_model_id": "facebook/bart-base",
        "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
        "direct_g": {"success_rate": 0.65}, "verify": {"macro_f1": 0.80}, "ctrl_repair": {"success_rate": 0.75},
    }), encoding="utf-8")
    run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bart)]})())
    sel = json.loads((tmp_path / cfg["paths"]["primary_selection"]).read_text(encoding="utf-8"))

    # 在临时目录构造只有少量参数的测试权重，模拟真实文件的角色、来源、校准温度和摘要。
    def _mk_ckpt(
        name: str, mid: str, stage: str, temp: float = 1.1,
        *, kind: str = "verifier", cell_lambda: float = 1.0, arch: str = "grounded_survival",
    ):
        from v3.grid import file_sha256
        d = runs_dir / name
        d.mkdir(parents=True, exist_ok=True)
        ck_p = d / "checkpoint.pt"
        if kind == "planner":
            exp_d = {"resolved_model_id": mid, "stage": stage, "repr_mode": "alpha_unary"}
            sd_d = {"base.shared.weight": torch.zeros(1)}
        else:
            exp_d = {
                "resolved_model_id": mid, "stage": stage, "arch": arch, "gru_dim": 192,
                "use_2d_pos": True, "allow_swap_aug": False, "end_lambda": 0.5,
                "twin_lambda": 0.0, "cell_lambda": cell_lambda,
            }
            sd_d = {"log_temperature": torch.zeros(1), "step_head.weight": torch.zeros(1)}
        torch.save(
            {
                "exp": exp_d,
                "state_dict": sd_d,
                "provenance": {
                    "dataset_manifest_sha256": "ds1", "n_train": 920, "train_d4_hashes": ["h0", "h1"],
                },
            },
            ck_p,
        )
        cal_p = d / "calibrated_verifier.json"
        cal_p.write_text(
            json.dumps({"verifier_dir": str(d.resolve()), "temperature": temp, "calibrated": True}),
            encoding="utf-8",
        )
        return str(d), str(cal_p), file_sha256(ck_p)

    # 为两个基线、主模型与消融组分别准备文件。主模型和消融组共用规划器，区别在验证器的格点监督。
    p_t5_pl, _, s_t5_pl = _mk_ckpt("ck_t5_pl", "google-t5/t5-base", "e1_baselines", kind="planner")
    p_t5, c_t5, s_t5 = _mk_ckpt("ck_t5_ver", "google-t5/t5-base", "e1_baselines", kind="verifier")
    p_ba_pl, _, s_ba_pl = _mk_ckpt("ck_bart_pl", "facebook/bart-base", "e1_baselines", kind="planner")
    p_bart, c_bart, s_bart = _mk_ckpt("ck_bart_ver", "facebook/bart-base", "e1_baselines", kind="verifier")
    p_pl, _, s_pl = _mk_ckpt("ck_pl", "google-t5/t5-base", "e3_planner", kind="planner")
    p_full, c_full, s_full = _mk_ckpt("ck_pf", "google-t5/t5-base", "e4_verifier", kind="verifier", cell_lambda=1.0)
    p_abl, c_abl, s_abl = _mk_ckpt("ck_pa", "google-t5/t5-base", "phase2_ablation", kind="verifier", cell_lambda=0.0)
    cur_code_sha = run_v3._code_manifest_sha256()

    same4_fm = {
        "primary_selection_sha256": sel["selection_sha256"],
        "code_manifest_sha256": cur_code_sha,
        "systems": [
            {"tag": t, "role": r, "planner_dir": p_t5_pl, "verifier_dir": p_t5,
             "planner_ckpt_sha256": s_t5_pl, "verifier_ckpt_sha256": s_t5,
             "splits": ["test_id", "test_ood"], "temperature": 1.1, "calibration_file": c_t5}
            for t, r in (("A", "baseline"), ("B", "baseline"), ("C", "primary_full"), ("D", "primary_ablation"))
        ],
    }
    # 把重复的基线或同一份验证器冒充不同对照时，冻结清单检查应拒绝这组比较。
    with pytest.raises(ContractError):
        run_v3._validate_freeze_manifest(cfg, same4_fm)

    bad_param_fm = {
        "primary_selection_sha256": sel["selection_sha256"],
        "code_manifest_sha256": cur_code_sha,
        "systems": [
            {"tag": "b1", "role": "baseline", "planner_dir": p_t5_pl, "verifier_dir": p_t5,
             "planner_ckpt_sha256": s_t5_pl, "verifier_ckpt_sha256": s_t5,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_t5, "k_rounds": "bad"},
            {"tag": "b2", "role": "baseline", "planner_dir": p_ba_pl, "verifier_dir": p_bart,
             "planner_ckpt_sha256": s_ba_pl, "verifier_ckpt_sha256": s_bart,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_bart},
            {"tag": "pf", "role": "primary_full", "planner_dir": p_pl, "verifier_dir": p_full,
             "planner_ckpt_sha256": s_pl, "verifier_ckpt_sha256": s_full,
             "splits": ["test_id", "test_ood"], "temperature": 1.1, "calibration_file": c_full},
            {"tag": "pa", "role": "primary_ablation", "planner_dir": p_pl, "verifier_dir": p_abl,
             "planner_ckpt_sha256": s_pl, "verifier_ckpt_sha256": s_abl,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_abl},
        ],
    }
    fm_p = tmp_path / "artifacts/v3/bad_k.json"
    fm_p.write_text(json.dumps(bad_param_fm), encoding="utf-8")
    # 让修复轮数故意填错，同时监控建锁、构造数据和读数据三个入口，预检失败时这些函数都不应运行。
    with (
        mock.patch("run_v3.acquire_sealed_test_lock") as m_acq,
        mock.patch("run_v3.build_sealed_v3_test_splits") as m_bld,
        mock.patch("run_v3.load_split") as m_ld,
    ):
        with pytest.raises(ContractError):
            run_v3.cmd_test_once(
                cfg,
                type("A", (), {"freeze_manifest": str(fm_p), "unlock_sealed_test": True, "confirm_once": True})(),
                ledger,
            )
        assert m_acq.call_count == 0 and m_bld.call_count == 0 and m_ld.call_count == 0

    out_d = tmp_path / "artifacts/v3/data_fail"
    # 模拟官方执行器一致性检查失败，确认尚未把有问题的 train 或 dev 文件写出去。
    with (
        mock.patch("v3.data.import_ppnl_files", return_value=({"h": []}, {})),
        mock.patch("v3.data._split_explore_d4_groups", return_value={"train": ["h"], "dev": [], "sealed_reserve": []}),
        mock.patch("v3.data.build_train_mother_pool", return_value=[]),
        mock.patch("v3.data.build_eval_split", return_value=[]),
        mock.patch("v3.data.audit_upstream_parity", side_effect=ContractError("parity fail")),
    ):
        with pytest.raises(ContractError, match="parity fail"):
            build_explore_v3_dataset(tmp_path, out_d, upstream_executor_path="fake.py", project_root=tmp_path)
    assert not (out_d / "train.jsonl").exists() and not (out_d / "train_budget_manifest.json").exists()

    t6 = _task6()
    sp6 = shortest_path(t6)
    assert sp6 is not None
    tok_t5 = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=True)
    fake_tr = [
        {"sample_id": f"g{i}", "task_type": "generate", "rf_stratum": "rf_valid", "task": t6.to_dict(), "reference_actions": sp6}
        for i in range(6)
    ] + [
        {"sample_id": f"v{i}", "task_type": "verify", "task": t6.to_dict(), "candidate_actions": sp6, "exec_result": execute(t6, sp6).to_dict()}
        for i in range(15)
    ]
    seen_init = {}
    # 用小模型替代真实规划器，并记下调用方传入的位置编码和辅助任务开关。
    def _mk_pl(mid, **kw):
        seen_init["pl"] = kw
        return SpatialPlanner(_tiny_t5(tok_t5), use_2d_pos=kw["use_2d_pos"], use_affordance=kw["use_affordance"])
    # 同样记录验证器的结构选择，随后确认试跑使用的是请求的配置。
    def _mk_ver(mid, **kw):
        seen_init["ver"] = kw
        return GroundedSurvivalVerifier(_tiny_t5(tok_t5), arch=kw["arch"], gru_dim=kw["gru_dim"], use_2d_pos=kw["use_2d_pos"])
    with (
        mock.patch("run_v3.load_split", return_value=fake_tr),
        mock.patch("run_v3.SpatialPlanner", side_effect=_mk_pl),
        mock.patch("run_v3.GroundedSurvivalVerifier", side_effect=_mk_ver),
    ):
        run_v3.cmd_pilot(cfg, type("A", (), {"planner_exp": "e2_primary_alpha", "verifier_exp": "e1_t5_linear"})(), ledger)
    assert seen_init["pl"]["use_2d_pos"] is False and seen_init["pl"]["use_affordance"] is False
    assert seen_init["ver"]["arch"] == "linear"

    oof_dir = runs_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_row = {
        "sample_id": "oof_1", "task_type": "verify", "oof_fold": 0, "canonical_env_hash": "ho0",
        "task": t6.to_dict(), "candidate_actions": sp6, "exec_result": execute(t6, sp6).to_dict(),
        "source": "oof_real_rollout",
    }
    (oof_dir / "roll.jsonl").write_text(json.dumps(oof_row) + "\n", encoding="utf-8")
    tw_rows = [
        {"sample_id": "tw_a", "task_type": "verify", "oof_fold": 0, "canonical_env_hash": "ht0",
         "task": t6.to_dict(), "candidate_actions": sp6, "exec_result": execute(t6, sp6).to_dict(), "twin_pair_id": "p1"},
        {"sample_id": "tw_b", "task_type": "verify", "oof_fold": 0, "canonical_env_hash": "ht1",
         "task": t6.to_dict(), "candidate_actions": sp6, "exec_result": execute(t6, sp6).to_dict(), "twin_pair_id": "p1"},
    ]
    ver_tiny = GroundedSurvivalVerifier(_tiny_t5(tok_t5), arch="linear", gru_dim=32)
    # 两折验证要同时保存真实生成路线和配对题的结果，后面检查分支和样本编号是否齐全。
    with (
        mock.patch("run_v3._device", return_value=torch.device("cpu")),
        mock.patch("run_v3.load_split", return_value=tw_rows),
        mock.patch("run_v3._load_oof_verified", return_value=(ver_tiny, tok_t5, {})),
    ):
        run_v3.cmd_oof_eval_verifier(
            cfg,
            type("A", (), {"fold0_verifier_dir": "a", "fold1_verifier_dir": "b", "oof_file": "roll.jsonl",
                           "run_id": "oof_v_check", "reciprocal_verify": 0})(),
            ledger,
        )
    saved_v_preds = [
        json.loads(ln) for ln in (runs_dir / "oof_v_check/predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["arm"] for r in saved_v_preds} == {"verify_oof", "verify_twins"}
    assert {r["sample_id"] for r in saved_v_preds} == {"oof_1", "tw_a", "tw_b"}

    empty_t = TaskView(6, 6, tuple((0,) * 6 for _ in range(6)), start=(0, 0), goal=(2, 2))
    sp_e = shortest_path(empty_t)
    assert sp_e is not None
    tr_no_coll = [
        {"sample_id": f"ge{f}", "task_type": "generate", "rf_stratum": "rf_valid", "shortest_length": 4,
         "oof_fold": f, "canonical_env_hash": f"h{f}", "task": empty_t.to_dict(), "reference_actions": sp_e}
        for f in (0, 1)
    ]
    with (
        mock.patch("run_v3.load_split", return_value=tr_no_coll),
        mock.patch("run_v3._load_oof_verified", return_value=(None, None, {"repr_mode": "beta", "use_r": True})),
    ):
        # 如果留出折里找不到足够多的双错样本，应该报告缺额，避免用偏少的题数统计成绩。
        with pytest.raises(ContractError, match="quota shortfall"):
            run_v3.cmd_oof_eval_2err(
                cfg,
                type("A", (), {"fold0_planner_dir": "a", "fold1_planner_dir": "b", "run_id": "oof2", "k_rounds": 1, "use_rem": 1, "per_reason": 2})(),
                ledger,
            )

    # 构造完整的模拟冻结清单，用来检查遗漏答案、可选集故障以及 CPU 时间记录。
    valid_fm_full = {
        "primary_selection_sha256": sel["selection_sha256"],
        "code_manifest_sha256": cur_code_sha,
        "systems": [
            {"tag": "b1", "role": "baseline", "planner_dir": p_t5_pl, "verifier_dir": p_t5,
             "planner_ckpt_sha256": s_t5_pl, "verifier_ckpt_sha256": s_t5,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_t5, "search_protocol": "legacy_e1"},
            {"tag": "b2", "role": "baseline", "planner_dir": p_ba_pl, "verifier_dir": p_bart,
             "planner_ckpt_sha256": s_ba_pl, "verifier_ckpt_sha256": s_bart,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_bart, "search_protocol": "legacy_e1"},
            {"tag": "pf", "role": "primary_full", "planner_dir": p_pl, "verifier_dir": p_full,
             "planner_ckpt_sha256": s_pl, "verifier_ckpt_sha256": s_full,
             "splits": ["test_id", "test_ood", "test_7x7"], "temperature": 1.1, "calibration_file": c_full,
             "search_protocol": "v3_multiscale"},
            {"tag": "pa", "role": "primary_ablation", "planner_dir": p_pl, "verifier_dir": p_abl,
             "planner_ckpt_sha256": s_pl, "verifier_ckpt_sha256": s_abl,
             "splits": ["test_id"], "temperature": 1.1, "calibration_file": c_abl,
             "search_protocol": "v3_multiscale"},
        ],
    }
    fm_ok_p = tmp_path / "artifacts/v3/ok_fm.json"
    fm_ok_p.write_text(json.dumps(valid_fm_full), encoding="utf-8")
    g4 = [
        {"sample_id": f"id_g_{i}", "task_type": "generate", "canonical_env_hash": f"d4_{i}",
         "task": t6.to_dict(), "reference_actions": sp6}
        for i in range(4)
    ]
    # 故意让两个系统都漏答第 4 道题。后续配对统计仍应保留这道题所在的地图组。
    def _fake_eval_split(c, ns, led, *, mode, split, auth=None):
        rd = runs_dir / ns.run_id
        rd.mkdir(parents=True, exist_ok=True)
        preds = [{"sample_id": f"id_g_{i}", "arm": "arm_s", "final_actions": sp6} for i in range(3)]
        (rd / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")
        return {}
    # 只让 7×7 文件读取失败，观察必测集的评分和统计是否还能完成。
    def _fake_load_opt_fail(d_dir, sp, *, mode, auth=None, project_root=None):
        if sp == "test_7x7":
            raise OSError("Simulated corrupt optional test_7x7 file")
        return g4
    with (
        mock.patch("run_v3._git_dirty", return_value=False),
        mock.patch("run_v3.build_sealed_v3_test_splits", return_value={"ok": True}),
        mock.patch("run_v3.load_split", side_effect=_fake_load_opt_fail),
        mock.patch("run_v3.audit_upstream_parity", return_value={"parity": "100%"}),
        mock.patch("run_v3.cmd_eval_split", side_effect=_fake_eval_split),
    ):
        run_v3.cmd_test_once(
            cfg,
            type("A", (), {"freeze_manifest": str(fm_ok_p), "unlock_sealed_test": True, "confirm_once": True})(),
            ledger,
        )
    boot_s = json.loads((runs_dir / "sealed_bootstrap_primary_vs_ablation/summary.json").read_text(encoding="utf-8"))
    # 检查四组题全进了统计，可选集单独记为跳过，建数据和重采样的 CPU 时间也都写进账本。
    assert boot_s["test_id_arm_s_bootstrap"]["n_clusters"] == 4
    assert boot_s["eval_status"]["sealed_pf_test_7x7"]["status"] == "skipped_unavailable"
    led_rows = [json.loads(ln) for ln in (tmp_path / cfg["paths"]["ledger"]).read_text(encoding="utf-8").splitlines()]
    stages = {r["stage"] for r in led_rows}
    assert "sealed_data_build" in stages and "sealed_bootstrap" in stages

    m1 = copy.deepcopy(valid_fm_full)
    m1["code_manifest_sha256"] = "0" * 64
    # 下面每次只破坏一项设置，包括代码指纹、对照关系、温度、权重角色或搜索方案，定位各自的拦截点。
    with pytest.raises(ContractError, match="code_manifest_sha256"):
        run_v3._validate_freeze_manifest(cfg, m1)
    m2 = copy.deepcopy(valid_fm_full)
    m2["systems"][3]["verifier_dir"] = p_full
    m2["systems"][3]["verifier_ckpt_sha256"] = s_full
    m2["systems"][3]["calibration_file"] = c_full
    m2["systems"][3]["soft_lambda"] = 9.0
    with pytest.raises(ContractError, match="Single-factor ablation"):
        run_v3._validate_freeze_manifest(cfg, m2)
    m3 = copy.deepcopy(valid_fm_full)
    m3["systems"][2]["temperature"] = 0.9999995
    with pytest.raises(ContractError, match="temperature"):
        run_v3._validate_freeze_manifest(cfg, m3)
    m4 = copy.deepcopy(valid_fm_full)
    m4["systems"][0]["planner_dir"] = m4["systems"][0]["verifier_dir"]
    m4["systems"][0]["planner_ckpt_sha256"] = m4["systems"][0]["verifier_ckpt_sha256"]
    with pytest.raises(ContractError, match="Planner checkpoint"):
        run_v3._validate_freeze_manifest(cfg, m4)
    m5 = copy.deepcopy(valid_fm_full)
    m5["systems"][0]["search_protocol"] = "bogus_proto"
    with pytest.raises(ContractError, match="search_protocol"):
        run_v3._validate_freeze_manifest(cfg, m5)


# 覆盖较长的修复提示、错误路线构造和地图数量不均匀时的划分。这些例子全部用本地构造的数据。
def test_gate3_p0_01_p0_02_p1_01_p1_04_and_p2_hardening(tmp_path: Path, monkeypatch) -> None:
    """Adversarial regression covering every Gate 3 Audit P0/P1/P2 counterexample."""
    from unittest import mock
    from v3.data import (
        RawTask, _is_single_edit_reachable, acquire_sealed_test_lock,
        build_sealed_v3_test_splits, propose_double_error,
    )
    from v3.eval import ComputeLedger
    from v3.grid import classify_rf_stratum, compute_d4_canonical_env_hash, compute_raw_env_hash

    tok_t5 = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=True)
    tok_bart = AutoTokenizer.from_pretrained("facebook/bart-base", local_files_only=True)

    obs_19 = {
        (2, 6), (3, 4), (3, 5), (3, 6), (4, 3), (4, 4), (4, 5), (4, 6),
        (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6),
    }
    t7_19 = TaskView(7, 7, tuple(tuple(1 if (r, c) in obs_19 else 0 for c in range(7)) for r in range(7)), (0, 0), (0, 6))
    enc_rep = encode_prompt_with_spans(
        tok_t5, t7_19, "repair", repr_mode="alpha_unary", candidate=["right"] * 5,
        feedback="invalid | step=6 | reason=goal_not_reached", rem_text="right",
    )
    # 输入超过通常的 256 个 token 时，alpha_unary 的 512 上限应该允许保留完整题目。
    assert 256 < len(enc_rep.input_ids) <= 512

    t6 = _task6()
    for fam, tk in (("t5", tok_t5), ("bart", tok_bart)):
        pl = SpatialPlanner(_tiny_t5(tk) if fam == "t5" else _tiny_bart(tk), use_2d_pos=True)
        enc = encode_prompt_with_spans(tk, t6, "generate", repr_mode="beta", shift=(1, 1))
        ids, mask, cpos = torch.tensor([enc.input_ids]), torch.tensor([enc.attention_mask]), torch.tensor([enc.canvas_positions])
        # 防折返还要检查提前填入的动作。例如已给出的 up、down 本身就违反规则。
        assert generate_cpat_candidates(pl, tk, ids, mask, cpos, prefix_actions=["up", "down"], no_backtrack=True) == []

    base8 = ["down", "down", "down", "down", "left", "left", "left", "left"]
    # 两次修改有可能等价于一次截断。用能手算的正反例核对单次编辑检测器。
    assert _is_single_edit_reachable(base8, ["down", "down"]) is True
    assert _is_single_edit_reachable(base8, ["down", "up", "down", "left", "left", "left"]) is False
    sp6 = shortest_path(t6)
    assert sp6 is not None
    rng = random.Random(123)
    checked = 0
    for i in range(60):
        for rsn in ("collision", "goal_not_reached", "out_of_bounds", "illegal_action"):
            prop = propose_double_error(t6, sp6, rsn, rng, i)
            if prop is not None:
                # 凡是生成器返回的双错候选，都要确认无法从指定参考路线只改一次得到。
                assert not _is_single_edit_reachable(sp6, prop[0])
                checked += 1
    assert checked >= 20

    # 在临时目录模拟地图组数量为奇数、高密度地图有重叠、跨尺寸题不足的情况。
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    data_dir = tmp_path / "artifacts/v3/data"
    data_dir.mkdir(parents=True)

    # 随机布置障碍，再枚举可达的起终点。每组凑齐足够多的合格题以后才加入模拟来源。
    def _mk_d4_pool(
        n_groups: int, seed_base: int, tasks_per_g: int = 8, obs_lo: int = 1, obs_hi: int = 5
    ) -> dict[str, list[RawTask]]:
        out: dict[str, list[RawTask]] = {}
        r_gen = random.Random(seed_base)
        tries = 0
        while len(out) < n_groups and tries < n_groups * 100:
            tries += 1
            n_obs = r_gen.randint(obs_lo, obs_hi)
            pts = r_gen.sample([(r, c) for r in range(6) for c in range(6)], n_obs)
            cells = tuple(tuple(1 if (r, c) in pts else 0 for c in range(6)) for r in range(6))
            d4 = compute_d4_canonical_env_hash(cells)
            if d4 in out:
                continue
            free = [(r, c) for r in range(6) for c in range(6) if cells[r][c] == 0]
            ts: list[RawTask] = []
            for s in free:
                for g in free:
                    if s == g:
                        continue
                    tv = TaskView(6, 6, cells, s, g)
                    sp = shortest_path(tv)
                    if sp is not None and len(sp) >= 3:
                        ts.append(RawTask(
                            task_id=f"{d4[:8]}_{len(ts)}", raw_env_hash=compute_raw_env_hash(cells),
                            canonical_env_hash=d4, task=tv, anchor_actions=tuple(sp),
                            shortest_length=len(sp), obstacle_count=n_obs, rf_stratum=classify_rf_stratum(tv),
                        ))
                        if len(ts) >= tasks_per_g:
                            break
                if len(ts) >= tasks_per_g:
                    break
            if len(ts) >= tasks_per_g:
                out[d4] = ts
        return out

    pool_all = _mk_d4_pool(115, 777)
    all_keys = list(pool_all.keys())
    tr_keys, dv_keys = all_keys[:10], all_keys[10:16]
    unseen_99 = {k: pool_all[k] for k in all_keys[16:115]}  # 留出 99 个未见布局组。
    # 去掉训练和开发集占用的地图后，刻意剩下 99 个组，检验无法平均分组时的处理方式。
    assert len(unseen_99) == 99
    dense_pool = _mk_d4_pool(30, 888, obs_lo=6, obs_hi=8)
    # 故意把一张已分配的图放进高密度来源，后面应该恰好报告排除一个重叠组。
    overlap_k = all_keys[16]
    dense_pool[overlap_k] = pool_all[overlap_k]
    tiny_7x7 = {
        "only_one": [RawTask("t7_0", "r7", "only_one", t7_19, ("right",) * 6, 6, 19, "rf_valid")]
    }

    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"d4_splits": {"train": tr_keys, "dev": dv_keys, "sealed_reserve": all_keys[16:26]}}),
        encoding="utf-8",
    )
    fm_dummy = tmp_path / "artifacts/v3/fm.json"
    fm_pay = {"primary_selection_sha256": "x", "systems": [1, 2, 3]}
    fm_dummy.write_text(json.dumps(fm_pay), encoding="utf-8")
    auth = acquire_sealed_test_lock(fm_dummy, fm_pay, project_root=tmp_path)

    # 根据文件名返回模拟地图池，避免测试接触真实封存数据。
    def _fake_import(specs, *, grid_size, min_len=3):
        if grid_size == 7:
            return tiny_7x7, {"n": 1}
        if any(sn == "dense" for _, sn in specs):
            return dense_pool, {"n": len(dense_pool)}
        return unseen_99, {"n": len(unseen_99)}

    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_import):
        meta = build_sealed_v3_test_splits(tmp_path, data_dir, auth, seed=42, project_root=tmp_path)
    # 检查必测集和清理后的高密度集可用，题量不足的 7×7 单独标记为不可用。
    assert meta["split_status"]["test_id"]["status"] == "ok"
    assert meta["split_status"]["test_ood"]["status"] == "ok"
    assert meta["split_status"]["test_dense"]["status"] == "ok"
    assert meta["split_status"]["test_dense"]["excluded_overlap_d4_count"] == 1
    assert meta["split_status"]["test_7x7"]["status"] == "unavailable"
    ood_rows = run_v3.read_jsonl(data_dir / "test_ood.jsonl")
    # 逐条复查模拟 OOD 文件，确保其中的错误候选没有退化成单次编辑。
    assert len(ood_rows) == 200
    for r in ood_rows:
        if r["task_type"] in ("verify", "repair") and r.get("exec_result", {}).get("valid") is False:
            assert not _is_single_edit_reachable(r["reference_actions"], r["candidate_actions"])

    g3 = _mk_d4_pool(3, 999, tasks_per_g=60, obs_lo=3, obs_hi=5)
    k3 = list(g3.keys())
    skewed_3 = {k3[0]: g3[k3[0]][:60], k3[1]: g3[k3[1]][:59], k3[2]: g3[k3[2]][:1]}
    # 三组分别能提供 60、59 和 1 道题。按容量分配才能把后两组合起来，让两边各有 60 道生成题。
    def _fake_imp_skew(specs, *, grid_size, min_len=3):
        if grid_size == 7:
            return tiny_7x7, {"n": 1}
        if any(sn == "dense" for _, sn in specs):
            return dense_pool, {"n": len(dense_pool)}
        return skewed_3, {"n": 3}
    with mock.patch("v3.data.import_ppnl_files", side_effect=_fake_imp_skew):
        meta_sk = build_sealed_v3_test_splits(tmp_path, data_dir, auth, seed=42, project_root=tmp_path)
    assert meta_sk["split_status"]["test_id"]["rows"] == 200
    assert meta_sk["split_status"]["test_ood"]["rows"] == 200
