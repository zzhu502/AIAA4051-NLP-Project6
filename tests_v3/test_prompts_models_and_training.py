"""Offline unit tests for prompts, 2D-NTM survival verifier, exact GA, and training loop."""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest
import torch

import run_v3
from tests_v3.conftest import BACKBONES, cached_tokenizer, sample_task6, sample_task7, tiny_bart, tiny_t5
from v3.engine import (
    build_twin_aware_batches,
    calibrate_verifier_temperature,
    collate_planner_batch,
    collate_verifier_batch,
    prepare_planner_examples,
    prepare_verifier_examples,
    run_training_loop,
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
from v3.prompts import (
    SHIFTS_6X6,
    encode_action_target_ids,
    encode_prompt_with_spans,
    get_action_token_tables,
    render_prompt,
)


@pytest.mark.parametrize("model_id", BACKBONES)
def test_all_three_tokenizers_canvas_and_alpha_spans(model_id: str) -> None:
    """All three pinned tokenizers must yield exact 81-cell canvas spans and EOS-terminated action targets."""
    tok = cached_tokenizer(model_id)
    t6, t7 = sample_task6(), sample_task7()
    cand = ["down", "down", "right", "jump", "left"]
    for sh in SHIFTS_6X6:
        enc = encode_prompt_with_spans(tok, t6, "verify", repr_mode="beta", shift=sh, candidate=cand)
        assert enc.canvas_positions is not None and len(enc.canvas_positions) == 81
        assert len(enc.action_positions) == len(cand)
    enc7 = encode_prompt_with_spans(tok, t7, "verify", repr_mode="beta", shift=(1, 1), candidate=cand)
    assert len(enc7.canvas_positions or []) == 81
    enc_alpha = encode_prompt_with_spans(
        tok,
        t6,
        "repair",
        repr_mode="alpha",
        candidate=cand,
        feedback="invalid | step=4 | reason=illegal_action",
        rem_text="down 1",
    )
    assert enc_alpha.canvas_positions is None
    assert encode_action_target_ids(tok, ["down", "down", "right"])[-1] == tok.eos_token_id


def test_alpha_unary_eliminates_digits_and_handles_512_token_repairs() -> None:
    """alpha_unary emits zero digits on 7x7 |d|=6 tasks and accommodates dense 19-obstacle repairs <=512 tokens."""
    tok_t5 = cached_tokenizer("google-t5/t5-base")
    t7_far = TaskView(
        7,
        7,
        tuple(tuple(1 if (r, c) in {(1, 1), (3, 3)} else 0 for c in range(7)) for r in range(7)),
        (0, 0),
        (6, 6),
    )
    txt_u, _, _ = render_prompt(t7_far, "generate", repr_mode="alpha_unary")
    assert not any(ch.isdigit() for ch in txt_u), f"alpha_unary emitted OOD digits: {txt_u}"
    enc_u = encode_prompt_with_spans(tok_t5, t7_far, "generate", repr_mode="alpha_unary")
    assert 10 < len(enc_u.input_ids) <= 256

    obs_19 = {
        (2, 6), (3, 4), (3, 5), (3, 6), (4, 3), (4, 4), (4, 5), (4, 6),
        (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6),
    }
    cells_19 = tuple(tuple(1 if (r, c) in obs_19 else 0 for c in range(7)) for r in range(7))
    t7_19 = TaskView(7, 7, cells_19, (0, 0), (0, 6))
    enc_rep = encode_prompt_with_spans(
        tok_t5,
        t7_19,
        "repair",
        repr_mode="alpha_unary",
        candidate=["right"] * 5,
        feedback="invalid | step=6 | reason=goal_not_reached",
        rem_text="right",
    )
    assert 256 < len(enc_rep.input_ids) <= 512


def test_fp32_locked_survival_hazard_probability_conservation() -> None:
    """Under CPU bf16 autocast, factorized 3L+2 survival probabilities must sum to 1.0 within 1e-6."""
    torch.manual_seed(0)
    bsz, max_l = 4, 14
    step_l, end_l = torch.randn(bsz, max_l, 4), torch.randn(bsz, 6)
    mask = torch.zeros((bsz, max_l), dtype=torch.bool)
    for i, length in enumerate((1, 5, 10, 14)):
        mask[i, :length] = True
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        lp_v, lp_g, lp_f, _ = factorized_survival_log_probs(step_l, end_l, mask, torch.tensor(1.3))
        probs = torch.exp(pack_flat_outcome_log_probs(lp_v, lp_g, lp_f, mask))
    for i, length in enumerate((1, 5, 10, 14)):
        assert abs(probs[i, : 3 * length + 2].sum().item() - 1.0) < 1e-6


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_seeded_head_init_determinism_and_order_sensitive_digest(family: str) -> None:
    """Seeding before verifier head init is bit-identical; head digest detects permutations (P0-05)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    base = tiny_t5(tok) if family == "t5" else tiny_bart(tok)

    seed_everything(42)
    v_a = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    _ = torch.randn(99)
    seed_everything(42)
    v_b = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    assert compute_head_init_sha256(v_a) == compute_head_init_sha256(v_b)
    max_diff = max((a - b).abs().max().item() for a, b in zip(v_a.new_head_parameters(), v_b.new_head_parameters()))
    assert max_diff == 0.0

    class _PermHead(torch.nn.Module):
        def __init__(self, vals):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(vals, dtype=torch.float32))

        def new_head_parameters(self):
            return [self.w]

    assert compute_head_init_sha256(_PermHead([1.0, 2.0, 3.0])) != compute_head_init_sha256(_PermHead([3.0, 2.0, 1.0]))


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_verifier_exact_chunk_ga_and_twins_zero_suffix_gradient(family: str) -> None:
    """Chunk-denominator GA matches full-batch grads (<1e-4) and masks post-error suffix grads (P0-06/P1-07)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    dev = torch.device("cpu")
    base = tiny_t5(tok) if family == "t5" else tiny_bart(tok)
    seed_everything(42)
    v_a = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)

    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    c_coll = ["right", "down", "down", "down", "right", "right"]
    c_oob, c_ill, c_gnr = ["up", "right", "down"], ["jump", "down", "right"], sp[:-1]
    def _vrow(sid: str, acts: list[str], twin: str | None = None) -> dict:
        row = {
            "sample_id": sid,
            "task_type": "verify",
            "task": t.to_dict(),
            "candidate_actions": acts,
            "exec_result": execute(t, acts).to_dict(),
        }
        if twin is not None:
            row["twin_pair_id"] = twin
        return row

    v_rows = [
        _vrow("v0", c_oob),
        _vrow("v1", c_ill),
        _vrow("v2", c_gnr),
        _vrow("v3", sp, "tw_1"),
        _vrow("v4", c_coll, "tw_1"),
    ]
    items = prepare_verifier_examples(v_rows, tok, split_mode="train")
    v1, v2 = copy.deepcopy(v_a).eval(), copy.deepcopy(v_a).eval()
    bf = collate_verifier_batch(items, int(tok.pad_token_id), dev)
    v1.zero_grad()
    v1.compute_loss(bf, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5)[0].backward()

    v2.zero_grad()
    chunks = [
        collate_verifier_batch(items[:2], int(tok.pad_token_id), dev),
        collate_verifier_batch(items[2:], int(tok.pad_token_id), dev),
    ]
    den = compute_verifier_chunk_denominators(chunks)
    for bm in chunks:
        v2.compute_loss(bm, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5, chunk_denoms=den)[0].backward()
    g1 = torch.cat([p.grad.reshape(-1) for p in v1.parameters() if p.grad is not None])
    g2 = torch.cat([p.grad.reshape(-1) for p in v2.parameters() if p.grad is not None])
    rel_l2 = float(torch.linalg.norm(g1 - g2) / (torch.linalg.norm(g1) + 1e-12))
    assert rel_l2 < 1e-4, f"Verifier GA failed ({family}): rel_l2={rel_l2}"

    t_a = TaskView(4, 4, ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), start=(0, 0), goal=(2, 1))
    t_b = TaskView(4, 4, ((0, 1, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0)), start=(0, 0), goal=(2, 1))
    cand3 = ["down", "down", "right"]
    tw_items = prepare_verifier_examples(
        [
            {
                "sample_id": "ta",
                "task_type": "verify",
                "task": t_a.to_dict(),
                "candidate_actions": cand3,
                "exec_result": execute(t_a, cand3).to_dict(),
                "twin_pair_id": "p",
            },
            {
                "sample_id": "tb",
                "task_type": "verify",
                "task": t_b.to_dict(),
                "candidate_actions": cand3,
                "exec_result": execute(t_b, cand3).to_dict(),
                "twin_pair_id": "p",
            },
        ],
        tok,
        split_mode="train",
    )
    tw_b = collate_verifier_batch(tw_items, int(tok.pad_token_id), dev)
    v_tw = copy.deepcopy(v_a).eval()
    captured = {}
    orig_fwd = v_tw.forward

    def _hooked(*a, **kw):
        o = orig_fwd(*a, **kw)
        o["step_logits"].retain_grad()
        o["end_logits"].retain_grad()
        captured["out"] = o
        return o

    v_tw.forward = _hooked  # type: ignore[method-assign]
    v_tw.zero_grad()
    v_tw.compute_loss(tw_b, cell_lambda=0.0, end_lambda=0.0, twin_lambda=0.5)[0].backward()
    assert float(captured["out"]["step_logits"].grad[1, 2].abs().max().item()) == 0.0
    assert float(captured["out"]["end_logits"].grad[1].abs().max().item()) == 0.0


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_verifier_temperature_calibration_restores_train_and_grad_state(family: str) -> None:
    """Dev calibration clamps T >= 1.0 and restores training mode plus requires_grad flags (P1-06)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    dev = torch.device("cpu")
    base = tiny_t5(tok) if family == "t5" else tiny_bart(tok)
    v_cal = GroundedSurvivalVerifier(base, arch="grounded_survival", gru_dim=32).train()

    t = sample_task6()
    sp = shortest_path(t)
    assert sp is not None
    rows = [
        {
            "sample_id": "v0",
            "task_type": "verify",
            "task": t.to_dict(),
            "candidate_actions": sp,
            "exec_result": execute(t, sp).to_dict(),
        },
        {
            "sample_id": "v1",
            "task_type": "verify",
            "task": t.to_dict(),
            "candidate_actions": sp[:-1],
            "exec_result": execute(t, sp[:-1]).to_dict(),
        },
    ]
    bf = collate_verifier_batch(prepare_verifier_examples(rows, tok, split_mode="eval"), int(tok.pad_token_id), dev)
    orig_req = [p.requires_grad for p in v_cal.parameters()]
    temp_val = calibrate_verifier_temperature(v_cal, [bf], steps=3)
    assert temp_val >= 1.0 and v_cal.training is True
    assert [p.requires_grad for p in v_cal.parameters()] == orig_req


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_uneven_batch_ga_parity_for_twin_verifier_and_aux_planner(family: str) -> None:
    """Uneven 8+7 twin-aware verifier chunks and 2+3 auxiliary planner chunks match full-batch grads (P0-06)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    dev = torch.device("cpu")
    base = tiny_t5(tok) if family == "t5" else tiny_bart(tok)
    t, t7 = sample_task6(), sample_task7()
    sp, sp7 = shortest_path(t), shortest_path(t7)
    assert sp is not None and sp7 is not None

    cands = [
        sp,
        ["right", "down", "down", "down", "right", "right"],
        ["up", "right", "down"],
        ["jump", "down", "right"],
        sp[:-1],
    ]
    v_rows = []
    for i in range(15):
        c = cands[i % len(cands)]
        r = {
            "sample_id": f"v_{i}",
            "task_type": "verify",
            "task": t.to_dict(),
            "candidate_actions": c,
            "exec_result": execute(t, c).to_dict(),
        }
        if i in (13, 14):
            r["twin_pair_id"] = "tw_last"
        v_rows.append(r)
    v_items = prepare_verifier_examples(v_rows, tok, split_mode="train")
    raw_b = build_twin_aware_batches(v_items, 8, random.Random(7))
    assert len(raw_b) == 2 and sorted(len(x) for x in raw_b) == [7, 8]

    ver = GroundedSurvivalVerifier(copy.deepcopy(base), arch="grounded_survival", gru_dim=32)
    pad_id = int(tok.pad_token_id)
    v_chunks = [collate_verifier_batch(b, pad_id, dev) for b in raw_b]
    v_full = collate_verifier_batch([x for b in raw_b for x in b], pad_id, dev)
    v_err = run_v3._check_ga_parity(
        ver,
        v_full,
        v_chunks,
        lambda m, b, d: m.compute_loss(b, cell_lambda=0.5, end_lambda=0.2, twin_lambda=0.5, chunk_denoms=d)[0],
        compute_verifier_chunk_denominators(v_chunks),
    )
    assert v_err < 1e-4, f"8+7 Verifier GA failed ({family}): {v_err}"

    p_rows = [
        {
            "sample_id": f"g_{i}",
            "task_type": "generate",
            "rf_stratum": "rf_fail_reorder",
            "task": (t if i % 2 == 0 else t7).to_dict(),
            "reference_actions": sp if i % 2 == 0 else sp7,
        }
        for i in range(5)
    ]
    p_items = prepare_planner_examples(p_rows, tok, use_set_loss=True, use_affordance=True)
    fs, cs = get_action_token_tables(tok)
    ft = [fs[a][0] for a in ("up", "down", "left", "right")]
    ct = [cs[a][0] for a in ("up", "down", "left", "right")]
    pl = SpatialPlanner(copy.deepcopy(base), use_2d_pos=True, use_affordance=True)
    p_chunks = [collate_planner_batch(p_items[:2], pad_id, dev), collate_planner_batch(p_items[2:], pad_id, dev)]
    p_err = run_v3._check_ga_parity(
        pl,
        collate_planner_batch(p_items, pad_id, dev),
        p_chunks,
        lambda m, b, d: m.compute_loss(
            b["input_ids"],
            b["attention_mask"],
            b["labels"],
            canvas_pos=b["canvas_pos"],
            opt_action_mask=b["opt_action_mask"],
            first_action_tids=ft,
            cont_action_tids=ct,
            set_loss_lambda=0.25,
            affordance_labels=b["affordance_labels"],
            affordance_lambda=0.1,
            chunk_denoms=d,
        )[0],
        compute_planner_chunk_denominators(p_chunks),
    )
    assert p_err < 1e-4, f"2+3 Planner GA failed ({family}): {p_err}"


def test_training_loop_skips_non_finite_gradients_and_validates_pilot_hook() -> None:
    """Non-finite grads skip optimizer steps; missing/unfired pilot hooks raise ContractError (P0-07/08/P1-14)."""

    class _Toy(torch.nn.Module):
        def __init__(self, init_val: float):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(init_val))

        def backbone_parameters(self):
            return [self.p]

        def new_head_parameters(self):
            return []

    toy = _Toy(0.0)
    dummy_b = [{"input_ids": torch.zeros((2, 2), dtype=torch.long)}]
    res = run_training_loop(
        toy, lambda ep: dummy_b, lambda b, den: (toy.p.sqrt(), {}), epochs=1.0, grad_accum=1, use_bf16=False
    )
    assert res["actual_optimizer_updates"] == 0 and res["skipped_updates"] == 1 and torch.isfinite(toy.p)

    g1 = _Toy(1.0)
    with pytest.raises(ContractError):
        run_training_loop(
            g1,
            lambda ep: dummy_b,
            lambda b, d: ((b["input_ids"].float().sum() + g1.p) ** 2, {}),
            epochs=1.0,
            grad_accum=1,
            use_bf16=False,
            pilot_at_update=1,
            pilot_hook=None,
        )
    g2 = _Toy(1.0)
    with pytest.raises(ContractError):
        run_training_loop(
            g2,
            lambda ep: dummy_b,
            lambda b, d: (g2.p**2, {}),
            epochs=1.0,
            grad_accum=1,
            use_bf16=False,
            pilot_at_update=5,
            pilot_hook=lambda ctx: ctx,
        )

    g3 = _Toy(1.0)
    ep_lens = [5, 5, 4]
    s3 = run_training_loop(
        g3, lambda ep: dummy_b * ep_lens[ep], lambda b, d: (g3.p**2, {}), epochs=3.0, grad_accum=2, use_bf16=False
    )
    assert s3["planned_updates"] == 8 and s3["actual_optimizer_updates"] == 8


def test_step40_pilot_restores_all_rng_states_bit_exact() -> None:
    """Running a noisy Step-40 pilot hook must leave final weights, loss, and post-loop RNG bit-identical (P0-08)."""

    class _Lin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.5))

        def backbone_parameters(self):
            return [self.w]

        def new_head_parameters(self):
            return []

    batches = [{"input_ids": torch.tensor([[float(i)]])} for i in range(14)]
    m_a, m_b = _Lin(), _Lin()
    s_a = run_training_loop(
        m_a,
        lambda ep: batches,
        lambda b, d: ((m_a.w - 0.5) ** 2 + 0.01 * torch.rand(()), {}),
        epochs=3.0,
        grad_accum=1,
        use_bf16=False,
        seed=42,
    )
    post_a = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))

    def _noisy_pilot(ctx):
        _ = [random.random(), np.random.rand(10), torch.randn(10)]
        ctx["ran"] = True
        return ctx

    s_b = run_training_loop(
        m_b,
        lambda ep: batches,
        lambda b, d: ((m_b.w - 0.5) ** 2 + 0.01 * torch.rand(()), {}),
        epochs=3.0,
        grad_accum=1,
        use_bf16=False,
        seed=42,
        pilot_at_update=40,
        pilot_hook=_noisy_pilot,
    )
    post_b = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))
    assert s_a["actual_optimizer_updates"] == 42 and s_b["pilot_report"]["ran"] is True
    assert float(m_a.w.item()) == float(m_b.w.item())
    assert s_a["final_loss"] == s_b["final_loss"] and post_a == post_b
