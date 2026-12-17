"""Offline unit tests for stateless CPAT decoding, backtracking guards, and Arm E/S isolation."""

from __future__ import annotations

import pytest
import torch

from tests_v3.conftest import cached_tokenizer, sample_task6, tiny_bart, tiny_t5
from v3.cpat import EOS_ACTION, TabuEdge, generate_cpat_candidates
from v3.engine import run_arm_e_one, run_arm_s_one
from v3.model import GroundedSurvivalVerifier, SpatialPlanner
from v3.prompts import encode_prompt_with_spans, get_action_token_tables


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_cpat_dead_branch_pad_stripping_and_prefill_guards(family: str) -> None:
    """CPAT marks dead beam branches infeasible (incl. BART PAD) and rejects illegal prefills (P1-02/03)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    planner = SpatialPlanner(tiny_t5(tok) if family == "t5" else tiny_bart(tok), use_2d_pos=True)
    enc = encode_prompt_with_spans(tok, sample_task6(), "generate", repr_mode="beta", shift=(1, 1))
    ids = torch.tensor([enc.input_ids])
    mask = torch.tensor([enc.attention_mask])
    cpos = torch.tensor([enc.canvas_positions])

    fs, _ = get_action_token_tables(tok)
    up_tid = fs["up"][0]
    dead_bans = [TabuEdge(("up",), a) for a in ("up", "down", "left", "right", EOS_ACTION)]
    hook = planner.base.lm_head.register_forward_hook(
        lambda _m, _inp, out: out
        + torch.nn.functional.one_hot(torch.tensor(up_tid, device=out.device), num_classes=out.shape[-1]).to(out.dtype)
        * 20.0
    )
    try:
        cands = generate_cpat_candidates(
            planner, tok, ids, mask, cpos, hard_bans=dead_bans, num_beams=3, num_return=3, max_actions=2
        )
    finally:
        hook.remove()
    saw_up = False
    for acts, ok in cands:
        if acts == ["up"]:
            saw_up = True
            assert ok is False, f"Dead branch ['up'] wrongly marked feasible on {family}"
    assert saw_up, f"['up'] never appeared in {family} 3-beam candidates: {cands}"

    assert (
        generate_cpat_candidates(
            planner, tok, ids, mask, cpos, prefix_actions=["up"], hard_bans=[TabuEdge((), "up")]
        )
        == []
    )
    assert generate_cpat_candidates(planner, tok, ids, mask, cpos, prefix_actions=["up", "down"], max_actions=1) == []


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_cpat_no_backtrack_blocks_immediate_reversal_and_prefill(family: str) -> None:
    """no_backtrack blocks both decoded immediate reversals and already-backtracking prefills (Gate 3 P1-04)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    tok = cached_tokenizer(model_id)
    planner = SpatialPlanner(tiny_t5(tok) if family == "t5" else tiny_bart(tok), use_2d_pos=True)
    enc = encode_prompt_with_spans(tok, sample_task6(), "generate", repr_mode="beta", shift=(1, 1))
    ids = torch.tensor([enc.input_ids])
    mask = torch.tensor([enc.attention_mask])
    cpos = torch.tensor([enc.canvas_positions])

    assert (
        generate_cpat_candidates(planner, tok, ids, mask, cpos, prefix_actions=["up", "down"], no_backtrack=True) == []
    )

    _, cs = get_action_token_tables(tok)
    down_tid = cs["down"][0]
    hook = planner.base.lm_head.register_forward_hook(
        lambda _m, _inp, out: out
        + torch.nn.functional.one_hot(torch.tensor(down_tid, device=out.device), num_classes=out.shape[-1]).to(
            out.dtype
        )
        * 20.0
    )
    try:
        nb_cands = generate_cpat_candidates(
            planner, tok, ids, mask, cpos, prefix_actions=["up"], max_actions=3, no_backtrack=True
        )
    finally:
        hook.remove()
    assert nb_cands and all(len(a) < 2 or a[1] != "down" for a, ok in nb_cands if ok)


@pytest.mark.parametrize("family", ("t5", "bart"))
def test_arm_e_deduplicates_reciprocal_pool_and_arm_s_supports_dual_tokenizers(family: str) -> None:
    """Arm E deduplicates reciprocal candidates; Arm S executes cleanly across distinct P/V tokenizers (P1-04/P1-05)."""
    model_id = "google-t5/t5-base" if family == "t5" else "facebook/bart-base"
    other_id = "facebook/bart-base" if family == "t5" else "google-t5/t5-base"
    tok, other_tok = cached_tokenizer(model_id), cached_tokenizer(other_id)
    planner = SpatialPlanner(tiny_t5(tok) if family == "t5" else tiny_bart(tok), use_2d_pos=True)
    ver_other = GroundedSurvivalVerifier(
        tiny_t5(other_tok) if family == "bart" else tiny_bart(other_tok), arch="grounded_survival", gru_dim=32
    )
    t = sample_task6()

    e_out = run_arm_e_one(planner, tok, t, ["up"], torch.device("cpu"), max_rounds=1, use_reciprocal=True)
    pool_tuples = [tuple(x) for x in e_out["candidate_pool"]]
    assert len(pool_tuples) == len(set(pool_tuples)), f"Duplicate candidates in Arm E pool: {pool_tuples}"

    s_out = run_arm_s_one(
        planner,
        ver_other,
        tok,
        other_tok,
        t,
        ["right", "down"],
        torch.device("cpu"),
        max_rounds=1,
        skip_thresh=0.99,
        use_reciprocal_plan=True,
        use_reciprocal_verify=True,
    )
    assert s_out["candidate_pool"] and s_out["latency_ms"] >= 0.0
