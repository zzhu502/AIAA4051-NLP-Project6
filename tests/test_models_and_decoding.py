"""Offline tests for `p6_models` (prompts, constrained/CPAT decoding, pipeline, trainer, Step 5 lock)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainingArguments

from p6_core import (
    ALLOWED_SPLITS_BY_MODE,
    ContractError,
    CostLedger,
    DatasetError,
    RawTaskRecord,
    TaskView,
    build_executor_feedback,
    build_sealed_dense_split,
    compute_env_hash,
    compute_task_hash,
    execute,
    load_split_bundle,
    shortest_path,
)
from p6_models import (
    ActionSequenceLogitsProcessor,
    CounterfactualTabuLogitsProcessor,
    DecodingConfig,
    EOS_ACTION,
    HFModelRunner,
    InitialGenCache,
    PromptBuilder,
    TabuEdge,
    TrainConfig,
    assert_public_input_only,
    extract_cpat_tabu_edge,
    invoke_repair_with_cpat,
    rank_candidate_pool,
    route_violates_hard_bans,
    run_end_to_end_panel,
    run_generate_panel,
    train_one,
)

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import export_tables as export_mod  # noqa: E402
import run as run_mod  # noqa: E402

from conftest import (
    ScriptedMockRunner,
    build_tiny_seq2seq_model_dir,
    make_synthetic_pool,
    make_task_view,
    write_fake_ppnl_json,
)


class _SubwordMockTokenizer:
    """Mock tokenizer with distinct first-word vs continuation tokens AND shared prefixes!"""

    def __init__(self, *, bos_id: Optional[int] = None, eos_id: int = 2, pad_id: int = 0) -> None:
        self.pad_token_id = pad_id
        self.eos_token_id = eos_id
        self.bos_token_id = bos_id
        self.unk_token_id = 3
        self.vocab_size = 30
        self._first = {
            "down": [10, 11],
            "up": [12],
            "left": [13, 14],
            "right": [15, 16],
            "valid": [26],
            "invalid": [27],
        }
        self._cont = {
            "down": [20, 11],
            "up": [22],
            "left": [23, 14],
            "right": [25, 16],
        }
        self._id2tok = {
            0: "<pad>", 1: "<s>", 2: "</s>", 3: "<unk>",
            10: "do", 11: "wn", 12: "up", 13: "le", 14: "ft", 15: "ri", 16: "ght",
            20: " do", 22: " up", 23: " le", 25: " ri", 19: "ne", 26: "valid", 27: "invalid",
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        has_leading_space = text.startswith(" ")
        parts = text.strip().split()
        ids: List[int] = []
        for i, w in enumerate(parts):
            use_cont = has_leading_space or i > 0
            table = self._cont if use_cont else self._first
            ids.extend(table.get(w, [self.unk_token_id]))
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        out = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            out.append(self._id2tok.get(int(idx), "<unk>"))
        return "".join(out)


def test_prompt_builder_whitelist_and_delta_rendering() -> None:
    pb = PromptBuilder()
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(1, 1))

    with pytest.raises(ContractError):
        assert_public_input_only({"start": [0, 0], "reference_actions": ["down", "right"]})

    p1 = pb.render_generate(tv)
    p2 = pb.render_generate(tv)
    assert p1.prompt_hash == p2.prompt_hash

    ex = execute(tv, ["right", "down"])
    fb_state = build_executor_feedback(ex, format_name="state", public_goal=tv.goal, include_delta_to_goal=True)
    rp_state = pb.render_repair(tv, ["right", "down"], fb_state, use_state_template=True, numbered_actions=True)
    assert "delta_to_goal=" in rp_state.text and "1:right" in rp_state.text

    # state_null MUST render null for all 3 synced fields
    fb_null = build_executor_feedback(ex, format_name="state_null", public_goal=tv.goal, include_delta_to_goal=True)
    rp_null = pb.render_repair(tv, ["right", "down"], fb_null, use_state_template=True)
    assert "last_safe_position=null" in rp_null.text
    assert "attempted_position=null" in rp_null.text
    assert "delta_to_goal=null" in rp_null.text


def test_decoding_grammar_vs_cpat_infeasible_and_shared_prefixes() -> None:
    tok = _SubwordMockTokenizer(bos_id=1, eos_id=2, pad_id=0)
    g_proc = ActionSequenceLogitsProcessor(tok, max_actions=3, forced_bos_token_id=1)
    scores = torch.zeros((1, tok.vocab_size))

    # Forced BOS after decoder_start=[0]
    out0 = g_proc(torch.tensor([[0]]), scores.clone())
    assert torch.isfinite(out0[0, 1]) and not torch.isfinite(out0[0, 10])

    # First word: only first-word starts {10, 12, 13, 15} allowed
    out1 = g_proc(torch.tensor([[0, 1]]), scores.clone())
    for tid in (10, 12, 13, 15):
        assert torch.isfinite(out1[0, tid])
    for tid in (2, 11, 19, 20, 22, 23, 25):
        assert not torch.isfinite(out1[0, tid])

    # Mid-action after 'do' (10): ONLY 'wn' (11) allowed; distractor 'ne' (19) & EOS blocked
    out2 = g_proc(torch.tensor([[0, 1, 10]]), scores.clone())
    assert torch.isfinite(out2[0, 11])
    assert not torch.isfinite(out2[0, 19]) and not torch.isfinite(out2[0, 2])

    # After completed 'down' ([10, 11]): continuation starts {20, 22, 23, 25} + EOS=2 allowed
    out3 = g_proc(torch.tensor([[0, 1, 10, 11]]), scores.clone())
    for tid in (2, 20, 22, 23, 25):
        assert torch.isfinite(out3[0, tid])
    assert not torch.isfinite(out3[0, 10])

    # Grammar processor falls back cleanly to EOS at max_actions=3
    out_end = g_proc(torch.tensor([[0, 1, 12, 22, 22]]), scores.clone())
    assert torch.isfinite(out_end[0, 2]) and not torch.isfinite(out_end[0, 22])

    # CounterfactualTabuLogitsProcessor STRICTLY flags infeasible_rows when EOS is hard-banned at max_actions!
    ban_eos = TabuEdge(prefix=("up",), banned_action=EOS_ACTION)
    c_proc = CounterfactualTabuLogitsProcessor(
        tok, max_actions=1, hard_bans=[ban_eos], forced_bos_token_id=1
    )
    c_proc(torch.tensor([[0]]), scores.clone())
    c_proc(torch.tensor([[0, 1, 12]]), scores.clone())
    assert 0 in c_proc.infeasible_rows
    assert c_proc.infeasible_reasons[0] == "max_actions_eos_hard_banned"
    assert route_violates_hard_bans(["up"], [ban_eos]) is True

    # Soft penalty applies finite penalty without masking to -inf
    s_proc = CounterfactualTabuLogitsProcessor(
        tok, max_actions=2, hard_bans=[], soft_penalties={TabuEdge(prefix=(), banned_action="up"): 1.0},
        soft_lambda=4.0, forced_bos_token_id=1,
    )
    s_proc(torch.tensor([[0]]), scores.clone())
    out_soft = s_proc(torch.tensor([[0, 1]]), scores.clone())
    assert out_soft[0, 12].item() == pytest.approx(-4.0)
    assert out_soft[0, 10].item() == pytest.approx(0.0)
    assert len(s_proc.infeasible_rows) == 0

    # Exact E hard-ban boundary: collision -> step edge; goal_not_reached -> EOS ONLY
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(1, 1))
    fb_col = build_executor_feedback(execute(tv, ["right", "down"]), format_name="basic")
    assert extract_cpat_tabu_edge(["right", "down"], fb_col) == TabuEdge(prefix=(), banned_action="right")

    fb_gnr = build_executor_feedback(execute(tv, ["down"]), format_name="basic")
    assert extract_cpat_tabu_edge(["down"], fb_gnr) == TabuEdge(prefix=("down",), banned_action=EOS_ACTION)

    # DirectVerdictLogitsProcessor & StCotVerdictLogitsProcessor smoke check
    from p6_models import DirectVerdictLogitsProcessor, StCotVerdictLogitsProcessor

    dv_proc = DirectVerdictLogitsProcessor(tok, candidate_length=2, forced_bos_token_id=1)
    dv_out = dv_proc(torch.tensor([[0]]), scores.clone())
    assert torch.isfinite(dv_out[0, 1]) and not torch.isfinite(dv_out[0, 26])
    dv_out2 = dv_proc(torch.tensor([[0, 1]]), scores.clone())
    assert torch.isfinite(dv_out2[0, 26]) and torch.isfinite(dv_out2[0, 27]) and not torch.isfinite(dv_out2[0, 10])

    # Mid-action length truncation caught cleanly when decoding terminates mid-token ('do' without 'wn')
    c_mid = CounterfactualTabuLogitsProcessor(tok, max_actions=3, hard_bans=[], forced_bos_token_id=1)
    c_mid(torch.tensor([[0]]), scores.clone())
    # Force mid-action token 10 ('do'): only token 11 ('wn') is legal, EOS is strictly masked (-inf)!
    out_mid = c_mid(torch.tensor([[0, 1, 10]]), scores.clone())
    assert torch.isfinite(out_mid[0, 11]) and not torch.isfinite(out_mid[0, 2])
    # StCotVerdictLogitsProcessor enforces exact delimiter + legal verdict trie after '||'
    st_proc = StCotVerdictLogitsProcessor(tok, candidate_length=2, max_new_tokens=10, forced_bos_token_id=1)
    st_out = st_proc(torch.tensor([[0]]), scores.clone())
    assert torch.isfinite(st_out[0, 1])


def test_pipeline_shared_g_s_zero_executor_and_e_pool(small_dataset_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ContractError):
        DecodingConfig(no_repeat_ngram_size=3)

    bundle = load_split_bundle(
        small_dataset_dir, "inner_val", allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"], include_private_targets=True
    )
    pb = PromptBuilder()
    ledger = CostLedger(tmp_path / "ledger.jsonl")
    gen_cache = InitialGenCache()

    first_sid = bundle.samples_by_task["generate"][0]["sample_id"]
    second_sid = bundle.samples_by_task["generate"][1]["sample_id"]
    second_task = bundle.tasks_by_hash[bundle.samples_by_task["generate"][1]["task_hash"]]
    second_sp = shortest_path(second_task)
    assert second_sp is not None

    def gen_fn(prompt: Any, req_id: str) -> Tuple[str, Optional[str], Optional[str]]:
        if first_sid in req_id:
            return ("error", None, "mock_oom")
        return ("ok", second_sp[0], None)

    def ver_fn(prompt: Any, req_id: str, cand_len: int, cot_style: Optional[str]) -> Tuple[str, Optional[str], Optional[str]]:
        return ("ok", f"invalid; step={cand_len}; reason=goal_not_reached", None)

    def rep_fn(prompt: Any, req_id: str) -> Tuple[str, Optional[str], Optional[str]]:
        if ":r1:" in req_id and second_sid in req_id:
            return ("ok", second_sp[0], None)
        if ":r2:" in req_id and second_sid in req_id:
            return ("ok", "up up up up up up up", None)
        return ("ok", " ".join(second_sp), None)

    runner = ScriptedMockRunner(generate_fn=gen_fn, verify_fn=ver_fn, repair_fn=rep_fn)

    g_preds = run_generate_panel(bundle=bundle, runner=runner, prompt_builder=pb, condition="G", gen_cache=gen_cache, ledger=ledger)
    g_calls_after_g = runner.call_counts["generate"]
    assert g_calls_after_g == len(bundle.samples_by_task["generate"])
    assert g_preds[0]["status"] == "error"

    e_preds = run_end_to_end_panel(
        bundle=bundle, runner=runner, prompt_builder=pb, condition="E_greedy",
        mode="E", arm_mode="greedy", max_rounds=2, fallback_pool="g_r1_r2",
        gen_cache=gen_cache, ledger=ledger,
    )
    assert runner.call_counts["generate"] == g_calls_after_g
    assert e_preds[0]["status"] == "error"

    rec2 = next(r for r in e_preds if r["sample_id"] == second_sid)
    assert rec2["candidate_pool_mode"] == "g_r1_r2"
    assert rec2["final_execution"]["feasible"] is True
    assert rec2["rounds"][-1]["next_round_input"] != rec2["final_returned_route"]

    with pytest.raises(ContractError):
        run_end_to_end_panel(
            bundle=bundle, runner=runner, prompt_builder=pb, condition="S_bad",
            mode="S", arm_mode="s_greedy", fallback_pool="g_r1_r2", gen_cache=gen_cache,
        )
    run_end_to_end_panel(
        bundle=bundle, runner=runner, prompt_builder=pb, condition="S_greedy",
        mode="S", arm_mode="s_greedy", max_rounds=2, fallback_pool="none",
        gen_cache=gen_cache, ledger=ledger,
    )
    assert runner.call_counts["generate"] == g_calls_after_g
    s_online = sum(r.executor_calls_online for r in ledger.records if r.condition == "S_greedy")
    assert s_online == 0

    tv_p = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(2, 2))
    e_crash = execute(tv_p, ["right"])
    e_far = execute(tv_p, ["down"])
    e_near = execute(tv_p, ["down", "down", "right"])
    best = rank_candidate_pool([("G", ["right"], e_crash), ("R1", ["down"], e_far), ("R2", ["down", "down", "right"], e_near)], tv_p)
    assert best[0] == "R2"


def test_trainer_ga_equivalence_save_reload_and_pilot_callback(small_dataset_dir: Path, tmp_path: Path) -> None:
    model_dir = build_tiny_seq2seq_model_dir(tmp_path / "tiny_t5", arch="t5", seed=7)

    from p6_models.trainer import _WeightedSeq2SeqCollator, _WeightedSeq2SeqTrainer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    def _mk_feat(inp: str, tgt: str, tid: int, wt: float) -> Dict[str, Any]:
        in_ids = tok.encode(inp, add_special_tokens=True)
        lb_ids = tok.encode(tgt, add_special_tokens=True)
        return {
            "input_ids": in_ids,
            "attention_mask": [1] * len(in_ids),
            "labels": lb_ids,
            "task_id": tid,
            "sample_weight": wt,
            "verdict_start_pos": -1,
        }

    samples = [
        _mk_feat("Task: GENERATE Grid: 6x6", "down right", 0, 1.0),
        _mk_feat("Task: GENERATE Grid: 6x6 Start: (0,0)", "up down left right", 0, 2.0),
        _mk_feat("Task: VERIFY", "valid", 1, 1.0),
        _mk_feat("Task: REPAIR", "left up down", 2, 1.0),
    ]
    collator = _WeightedSeq2SeqCollator(tok)
    full_batch = collator(samples)
    assert (full_batch["labels"] == -100).any()

    for loss_mode in ("token_mean", "sample_mean"):
        m_full = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
        m_ga = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
        m_full.eval()
        m_ga.eval()

        t_args_full = Seq2SeqTrainingArguments(output_dir=str(tmp_path / f"ga_f_{loss_mode}"), per_device_train_batch_size=4, gradient_accumulation_steps=1, report_to="none", use_cpu=True)
        t_args_ga = Seq2SeqTrainingArguments(output_dir=str(tmp_path / f"ga_s_{loss_mode}"), per_device_train_batch_size=2, gradient_accumulation_steps=2, report_to="none", use_cpu=True)
        tr_full = _WeightedSeq2SeqTrainer(model=m_full, args=t_args_full, loss_mode=loss_mode)
        tr_ga = _WeightedSeq2SeqTrainer(model=m_ga, args=t_args_ga, loss_mode=loss_mode)

        if loss_mode == "token_mean":
            b_full = collator([{**s, "sample_weight": 1.0} for s in samples])
            b1 = collator([{**s, "sample_weight": 1.0} for s in samples[:2]])
            b2 = collator([{**s, "sample_weight": 1.0} for s in samples[2:]])
            n_items = int((b_full["labels"] != -100).sum().item())
            tr_full.compute_loss(m_full, b_full, num_items_in_batch=torch.tensor(n_items)).backward()
            tr_ga.compute_loss(m_ga, b1, num_items_in_batch=torch.tensor(n_items)).backward()
            tr_ga.compute_loss(m_ga, b2, num_items_in_batch=torch.tensor(n_items)).backward()
        else:
            b_full = collator(samples)
            b1 = collator(samples[:2])
            b2 = collator(samples[2:])
            tr_full.compute_loss(m_full, b_full).backward()
            (tr_ga.compute_loss(m_ga, b1) / 2.0).backward()
            (tr_ga.compute_loss(m_ga, b2) / 2.0).backward()

        for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_ga.named_parameters()):
            assert n1 == n2
            if p1.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"GA mismatch on {loss_mode}:{n1}"

    # Continuous Pilot Callback Step-(K+1) ZERO-SIDE-EFFECT EQUIVALENCE + save/reload parity!
    ledger_a = CostLedger(tmp_path / "ledger_a.jsonl")
    ledger_b = CostLedger(tmp_path / "ledger_b.jsonl")

    cfg_base = dict(
        model_id=str(model_dir),
        training_regime="multitask",
        task_subset="all",
        train_split="train_sub",
        eval_split="inner_val",
        num_train_epochs=1.0,
        max_steps=4,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        bf16=False,
        seed=405106,
        condition_label="equiv_test",
        save_checkpoint=True,
    )
    m_off = train_one(
        TrainConfig(**cfg_base, pilot_at_update=None),
        dataset_dir=small_dataset_dir,
        output_dir=tmp_path / "run_pilot_off",
        allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"],
        ledger=ledger_a,
    )
    m_on = train_one(
        TrainConfig(**cfg_base, pilot_at_update=2, pilot_probe_split="inner_val"),
        dataset_dir=small_dataset_dir,
        output_dir=tmp_path / "run_pilot_on",
        allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"],
        ledger=ledger_b,
    )

    assert m_on["pilot_snapshot"] is not None
    assert m_on["pilot_snapshot"]["actual_optimizer_updates"] == 2
    assert m_off["training_metrics"]["global_steps"] == m_on["training_metrics"]["global_steps"] == 4
    assert m_off["training_metrics"]["actual_optimizer_updates"] == m_on["training_metrics"]["actual_optimizer_updates"] == 4
    assert m_off["training_metrics"]["train_loss"] == pytest.approx(m_on["training_metrics"]["train_loss"], abs=1e-6)

    mod_off = AutoModelForSeq2SeqLM.from_pretrained(m_off["checkpoint_dir"])
    mod_on = AutoModelForSeq2SeqLM.from_pretrained(m_on["checkpoint_dir"])
    for (n1, p1), (n2, p2) in zip(mod_off.named_parameters(), mod_on.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6), f"Pilot callback perturbed weights on {n1}!"

    b_phases = {r.phase for r in ledger_b.records}
    assert "pilot" in b_phases and "pilot_decode" in b_phases

    runner1 = HFModelRunner.from_pretrained(m_on["checkpoint_dir"], decoding=DecodingConfig(dtype="float32"), device="cpu")
    runner2 = HFModelRunner.from_pretrained(m_on["checkpoint_dir"], decoding=DecodingConfig(dtype="float32"), device="cpu")
    pb = PromptBuilder()
    b_val = load_split_bundle(small_dataset_dir, "inner_val", allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"])
    tv0 = b_val.tasks_by_hash[b_val.samples_by_task["generate"][0]["task_hash"]]
    p0 = pb.render_generate(tv0)
    assert runner1.generate(p0, request_id="r1").raw_text == runner2.generate(p0, request_id="r2").raw_text


def test_bart_repeated_actions_not_blocked_and_cpat_infeasible_runner(tmp_path: Path) -> None:
    bart_dir = build_tiny_seq2seq_model_dir(tmp_path / "tiny_bart", arch="bart", seed=9)
    runner = HFModelRunner.from_pretrained(bart_dir, decoding=DecodingConfig(dtype="float32"), device="cpu")
    model = runner.models_by_task["generate"]
    assert model.generation_config.no_repeat_ngram_size == 0

    down_id = runner.tokenizer.encode("down", add_special_tokens=False)[0]
    with torch.no_grad():
        if hasattr(model, "final_logits_bias"):
            model.final_logits_bias.zero_()
            model.final_logits_bias[0, down_id] = 50.0
    pb = PromptBuilder()
    tv = make_task_view(obstacles=((5, 5),), start=(0, 0), goal=(4, 0))
    res = runner.generate(pb.render_generate(tv), request_id="bart_rep")
    assert res.status == "ok" and res.raw_text is not None
    assert res.raw_text.split()[:4] == ["down", "down", "down", "down"]

    all_4_bans = [TabuEdge(prefix=(), banned_action=a) for a in ("up", "down", "left", "right")]
    call, telem = invoke_repair_with_cpat(
        runner, prompt=pb.render_generate(tv), request_id="cpat_inf", hard_bans=all_4_bans
    )
    assert telem["cpat_infeasible"] is True
    assert call.status == "error" and str(call.error_code).startswith("cpat_infeasible")


def test_sealed_test_lock_fake_dense_overlap_shortfall_and_resume(small_dataset_dir: Path, tmp_path: Path) -> None:
    """Rehearse Step 5 lock, overlap error, quota shortfall, and interrupted resume strictly on fake files."""
    fake_dense_envs, fake_dense_tasks = make_synthetic_pool(80, seed=55555, tasks_per_env=8)
    fake_dense_json = write_fake_ppnl_json(tmp_path / "fake_dense.json", fake_dense_envs, fake_dense_tasks)
    missing_lock = tmp_path / "does_not_exist.lock"
    with pytest.raises(ContractError):
        build_sealed_dense_split(
            dataset_dir=small_dataset_dir, dense_json_path=fake_dense_json, lock_path=missing_lock
        )

    cfg_data = {
        "seed": 405106,
        "dataset_dir": str(small_dataset_dir),
        "runs_dir": str(tmp_path / "runs"),
        "ledger_path": str(tmp_path / "runs" / "cost_ledger.jsonl"),
        "ppnl_single_goal_dir": str(tmp_path),
        "models": {"flan_t5_small": {"model_id": "mock/small", "default_lr": 1e-3}},
        "experiments": {
            "m0_mock": {
                "model_key": "flan_t5_small",
                "training_regime": "multitask",
                "eval_arms_e": ["greedy"],
                "eval_arms_s": ["s_greedy"],
                "max_rounds": 1,
            }
        },
    }
    freeze_path = tmp_path / "freeze_manifest.json"
    freeze_path.write_text(
        json.dumps(
            {
                "seed": 405106,
                "splits": ["test_id", "test_dense"],
                "arms": [
                    {"arm_id": "arm1", "exp_name": "m0_mock", "checkpoint_dir": "mock"},
                    {"arm_id": "arm2", "exp_name": "m0_mock", "checkpoint_dir": "mock"},
                ],
            }
        ),
        encoding="utf-8",
    )
    ledger = CostLedger(tmp_path / "runs" / "cost_ledger.jsonl")

    # Refuses without BOTH flags
    with pytest.raises(ContractError):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
            lock_path=tmp_path / "l0.lock", output_dir=tmp_path / "out0", ledger=ledger,
            unlock_sealed_test=True, confirm_once=False, sealed_dense_file_override=fake_dense_json,
        )

    # Overlap rejection
    std_train = load_split_bundle(small_dataset_dir, "train")
    overlap_eh = next(iter(std_train.envs_by_hash.keys()))
    overlap_envs = dict(fake_dense_envs)
    overlap_envs[overlap_eh] = std_train.envs_by_hash[overlap_eh]
    # Find one task belonging to overlap_eh from std_train
    ov_tv = next(tv for th, tv in std_train.tasks_by_hash.items() if compute_env_hash(6, 6, tv.cells) == overlap_eh)
    ov_sp = shortest_path(ov_tv)
    assert ov_sp is not None
    ov_tasks = dict(fake_dense_tasks)
    ov_tasks[overlap_eh] = [
        RawTaskRecord(
            env_id="ov_env", env_hash=overlap_eh, task_id="ov_t1",
            task_hash=compute_task_hash(overlap_eh, ov_tv.start, ov_tv.goal),
            task=ov_tv, reference_actions=tuple(ov_sp), shortest_length=len(ov_sp),
            obstacle_count=len(ov_tv.obstacles()), source_refs=(),
        )
    ]
    overlap_json = write_fake_ppnl_json(tmp_path / "fake_dense_overlap.json", overlap_envs, ov_tasks)
    out_ov = tmp_path / "out_overlap"
    with pytest.raises(ContractError):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
            lock_path=tmp_path / "l_ov.lock", output_dir=out_ov, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=overlap_json,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    assert (out_ov / "sealed_test_failure.json").is_file()

    # Shortfall rejection (only 3 envs < 60 G)
    tiny_envs, tiny_tasks = make_synthetic_pool(3, seed=77777, tasks_per_env=4)
    tiny_json = write_fake_ppnl_json(tmp_path / "fake_dense_tiny.json", tiny_envs, tiny_tasks)
    out_sh = tmp_path / "out_shortfall"
    with pytest.raises(DatasetError):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
            lock_path=tmp_path / "l_sh.lock", output_dir=out_sh, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=tiny_json,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    assert (out_sh / "sealed_test_failure.json").is_file()

    # Valid disjoint fake dense file: simulate interruption after arm1, block double-open, then resume cleanly!
    all_std_hashes = set()
    for sp in ("train", "dev", "test_id", "test_ood"):
        all_std_hashes.update(load_split_bundle(small_dataset_dir, sp).envs_by_hash.keys())
    clean_dense_envs = {eh: v for eh, v in fake_dense_envs.items() if eh not in all_std_hashes}
    clean_dense_tasks = {eh: fake_dense_tasks[eh] for eh in clean_dense_envs}
    clean_dense_json = write_fake_ppnl_json(tmp_path / "fake_dense_clean.json", clean_dense_envs, clean_dense_tasks)

    lk_good = tmp_path / "sealed_test_opened.lock"
    out_good = tmp_path / "out_test_once"

    def flaky_factory(arm: Any, spec: Any, dec: Any) -> ScriptedMockRunner:
        if arm["arm_id"] == "arm2":
            raise RuntimeError("Simulated mid-run crash before arm2")
        return ScriptedMockRunner()

    with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
            lock_path=lk_good, output_dir=out_good, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=clean_dense_json,
            runner_factory=flaky_factory,
        )
    assert lk_good.is_file()

    with pytest.raises(ContractError, match="Double-open"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
            lock_path=lk_good, output_dir=out_good, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=False,
            sealed_dense_file_override=clean_dense_json, runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )

    calls_on_resume: List[str] = []

    def resume_factory(arm: Any, spec: Any, dec: Any) -> ScriptedMockRunner:
        calls_on_resume.append(arm["arm_id"])
        return ScriptedMockRunner()

    em = run_mod.run_sealed_test_once(
        cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_path,
        lock_path=lk_good, output_dir=out_good, ledger=ledger,
        unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
        sealed_dense_file_override=clean_dense_json, runner_factory=resume_factory,
    )
    assert em["status"] == "completed"
    assert calls_on_resume == ["arm2"]
    assert set(em["completed"].keys()) == {"arm1:test_id", "arm1:test_dense", "arm2:test_id", "arm2:test_dense"}

    bundle_rep = export_mod.build_summary_bundle(
        run_dirs=[out_good / "arm1" / "test_id", out_good / "arm1" / "test_dense"],
        ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
    )
    md = export_mod.render_markdown_tables(bundle_rep)
    assert "Standalone Compute Ledger" in md
    assert "RF_reorder" in md and "Coll Loc" in md
    assert "Deterministic Repair Case Traces" in md


def test_p1_p2_regressions_s_k1_decoupled_eval_integrity_max_steps_and_ga_tail(
    small_dataset_dir: Path, tmp_path: Path
) -> None:
    # 1) P1 #1: S-panel K=1 extraction MUST evaluate Round 1 offline and detect K=1 -> K=2 regression!
    tv = make_task_view(obstacles=((0, 1),), start=(0, 0), goal=(2, 1))
    eh = compute_env_hash(6, 6, tv.cells)
    th = compute_task_hash(eh, tv.start, tv.goal)
    bad_init = ["right", "down", "down"]
    good_r1 = ["down", "down", "right"]
    bad_r2 = ["up", "right", "down"]
    rep_samples = [
        {"sample_id": "s_reg", "env_hash": eh, "task_hash": th, "candidate_actions": bad_init},
        {"sample_id": "s_stop", "env_hash": eh, "task_hash": th, "candidate_actions": bad_init},
    ]
    targets = {
        "s_reg": {"shortest_length": 3, "reference_actions": good_r1, "gold_execution": execute(tv, bad_init).to_dict()},
        "s_stop": {"shortest_length": 3, "reference_actions": good_r1, "gold_execution": execute(tv, bad_init).to_dict()},
    }
    # S-panel predictions have NO output_execution inside rounds!
    s_preds = [
        {
            "sample_id": "s_reg", "status": "ok", "initial_actions": bad_init,
            "final_actions": bad_r2, "final_execution": execute(tv, bad_r2).to_dict(),
            "rounds": [
                {"round": 1, "input_actions": bad_init, "output_actions": good_r1},
                {"round": 2, "input_actions": good_r1, "output_actions": bad_r2},
            ],
        },
        {
            "sample_id": "s_stop", "status": "ok", "initial_actions": bad_init,
            "final_actions": bad_init, "final_execution": execute(tv, bad_init).to_dict(),
            "rounds": [
                {"round": 1, "input_actions": bad_init, "stop": "predicted_valid_early_stop"},
            ],
        },
    ]
    k1_sc, r1_map, r2_map = run_mod._extract_ctrl_k1_sr(rep_samples, s_preds, targets, {th: tv})
    assert k1_sc["n_success"] == 1  # s_reg succeeded at R1!
    assert r1_map == {"s_reg": True, "s_stop": False}
    assert r2_map == {"s_reg": False, "s_stop": False}
    from p6_core import compute_k1_to_k2_transitions
    tr = compute_k1_to_k2_transitions(r1_map, r2_map, condition="S_s_greedy", enforce_e_zero_regression=False)
    assert tr["n_regressed"] == 1 and tr["n_rescued"] == 0

    # 2) P1 #2 & #3: Single-factor config separation + decoupled train vs eval dirs
    cfg_real = json.loads((Path(__file__).resolve().parent.parent / "configs" / "experiments.json").read_text())
    exps = cfg_real["experiments"]
    assert exps["m3_std_stcot"]["loss_mode"] == "token_mean" and exps["m3_std_stcot"]["rf_fail_weight"] == 1.0
    assert exps["m3_std_sample_mean"]["loss_mode"] == "sample_mean" and exps["m3_std_sample_mean"]["rf_fail_weight"] == 1.0
    assert exps["m3_std_rf_weighted"]["loss_mode"] == "sample_mean" and exps["m3_std_rf_weighted"]["rf_fail_weight"] == 3.0
    assert exps["m3_std_verdict_weighted"]["verdict_token_weight"] == 3.0 and exps["m3_std_verdict_weighted"]["rf_fail_weight"] == 1.0
    assert exps["m3_aug_swap_4k"]["data_profile"] == "aug_swap_4k"
    assert cfg_real["data_profiles"]["standard"] == "artifacts/data/standard"

    # 3) P2 #6a: max_steps > 3 epochs MUST raise ContractError BEFORE trainer.train()
    model_dir = build_tiny_seq2seq_model_dir(tmp_path / "tiny_p2", arch="t5", seed=11)
    with pytest.raises(ContractError, match="3.0-epoch cap"):
        train_one(
            TrainConfig(
                model_id=str(model_dir), training_regime="multitask", task_subset="all",
                train_split="train_sub", eval_split="inner_val", max_steps=999999,
                per_device_train_batch_size=4, bf16=False, save_checkpoint=False,
            ),
            dataset_dir=small_dataset_dir, output_dir=tmp_path / "bad_steps",
            allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"],
        )

    # 4) P1 #5: augmented dataset with different train_sub env digest MUST be rejected by train_one!
    from p6_core import build_standard_dataset, SplitQuota
    alt_envs, alt_tasks = make_synthetic_pool(48, seed=8888, tasks_per_env=10)
    quotas = {
        "train": SplitQuota(None, 60, 40, 40, (20, 20, 20, 20), (32, 32, 32, 32), False, False, True),
        "dev": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_id": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), False, True, False),
        "test_ood": SplitQuota(6, 6, 3, 3, (2, 2, 2, 2), (3, 3, 3, 3), True, True, False),
    }
    inner_q = SplitQuota(6, 6, 2, 2, (1, 1, 1, 1), (2, 2, 2, 2), False, False, False)
    bad_aug_dir = tmp_path / "bad_aug"
    build_standard_dataset(
        envs_by_hash=alt_envs, tasks_by_env_hash=alt_tasks, output_dir=bad_aug_dir,
        dataset_version="bad-aug", base_seed=405106, quotas=quotas, inner_val_quota=inner_q,
    )
    with pytest.raises(ContractError, match="env_member_digest"):
        train_one(
            TrainConfig(
                model_id=str(model_dir), training_regime="multitask", task_subset="all",
                train_split="train_sub", eval_split="inner_val", max_steps=2,
                per_device_train_batch_size=4, bf16=False, save_checkpoint=False,
            ),
            dataset_dir=bad_aug_dir, eval_dataset_dir=small_dataset_dir, output_dir=tmp_path / "bad_aug_run",
            allowed_splits=ALLOWED_SPLITS_BY_MODE["inner_val"],
        )

    # 5) P2 #6b: sample_mean exact GA equivalence EVEN on an UNEVEN tail window (6 samples: BS=4+2 vs BS=6)!
    from p6_models.trainer import _WeightedSeq2SeqCollator, _WeightedSeq2SeqTrainer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    coll = _WeightedSeq2SeqCollator(tok)
    feats6 = [
        {
            "input_ids": tok.encode(f"Task: GENERATE Grid: 6x6 {i}", add_special_tokens=True),
            "attention_mask": [1] * len(tok.encode(f"Task: GENERATE Grid: 6x6 {i}", add_special_tokens=True)),
            "labels": tok.encode("down right" if i % 2 == 0 else "up left down", add_special_tokens=True),
            "task_id": 0, "sample_weight": 3.0 if i == 5 else 1.0, "verdict_start_pos": -1,
        }
        for i in range(6)
    ]
    m_f = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
    m_g = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
    # Disable dropout (both nn.Dropout and T5 functional attention dropout) for deterministic training-mode comparison
    for mod in (m_f, m_g):
        mod.train()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
            if hasattr(sub, "dropout") and isinstance(sub.dropout, float):
                sub.dropout = 0.0
    a_f = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "u_f"), per_device_train_batch_size=6, gradient_accumulation_steps=1, report_to="none", use_cpu=True)
    a_g = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "u_g"), per_device_train_batch_size=4, gradient_accumulation_steps=2, report_to="none", use_cpu=True)
    tr_f = _WeightedSeq2SeqTrainer(model=m_f, args=a_f, loss_mode="sample_mean")
    tr_g = _WeightedSeq2SeqTrainer(model=m_g, args=a_g, loss_mode="sample_mean")

    # Simulate exact Trainer.get_batch_samples window of 6 samples split as [4, 2]
    b_full = coll(feats6)
    b_mb1, b_mb2 = coll(feats6[:4]), coll(feats6[4:])
    tr_f._current_ga_window_samples = 6
    tr_g._current_ga_window_samples = 6
    tr_f.compute_loss(m_f, b_full).backward()
    assert tr_f.loss_is_scaled_for_ga is True
    tr_g.compute_loss(m_g, b_mb1).backward()
    tr_g.compute_loss(m_g, b_mb2).backward()
    for (n1, p1), (n2, p2) in zip(m_f.named_parameters(), m_g.named_parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Uneven GA tail mismatch on {n1}"


def test_verify_task_weight_propagation_and_ga_equivalence(tmp_path: Path) -> None:
    """Verify `verify_task_weight` propagates strictly to verify records and preserves exact GA equivalence."""
    from p6_models.trainer import _WeightedSeq2SeqCollator, _WeightedSeq2SeqTrainer, _tokenize_and_precheck

    model_dir = build_tiny_seq2seq_model_dir(tmp_path / "tiny_vw", arch="t5", seed=17)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    cfg = TrainConfig(
        model_id=str(model_dir),
        training_regime="multitask",
        task_subset="all",
        loss_mode="sample_mean",
        rf_fail_weight=1.0,
        verdict_token_weight=1.0,
        verify_task_weight=2.0,
        bf16=False,
        save_checkpoint=False,
    )
    examples = [
        {"sample_id": "g_v", "task": "generate", "rf_stratum": "rf_valid", "input_text": "Task: GENERATE 0", "target_text": "down right"},
        {"sample_id": "g_f", "task": "generate", "rf_stratum": "rf_fail_reorder", "input_text": "Task: GENERATE 1", "target_text": "right down"},
        {"sample_id": "v_0", "task": "verify", "rf_stratum": None, "input_text": "Task: VERIFY 0", "target_text": "0:0,0 1:1,0=G || valid"},
        {"sample_id": "v_1", "task": "verify", "rf_stratum": None, "input_text": "Task: VERIFY 1", "target_text": "0:0,0 1:1,0! || invalid | step=1 | reason=collision"},
        {"sample_id": "r_0", "task": "repair", "rf_stratum": None, "input_text": "Task: REPAIR 0", "target_text": "down down"},
        {"sample_id": "v_2", "task": "verify", "rf_stratum": None, "input_text": "Task: VERIFY 2", "target_text": "0:0,0 1:0,1=G || valid"},
    ]
    ds, _ = _tokenize_and_precheck(examples, tok, cfg=cfg, split_label="train_sub")
    weights = [ds[i]["sample_weight"] for i in range(len(ds))]
    assert weights == [1.0, 1.0, 2.0, 2.0, 1.0, 2.0]

    # Exact GA equivalence across uneven split [4, 2] vs full batch [6]
    coll = _WeightedSeq2SeqCollator(tok)
    feats = [ds[i] for i in range(len(ds))]
    m_full = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
    m_ga = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
    for mod in (m_full, m_ga):
        mod.train()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
            if hasattr(sub, "dropout") and isinstance(sub.dropout, float):
                sub.dropout = 0.0
    a_full = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "vw_full"), per_device_train_batch_size=6, gradient_accumulation_steps=1, report_to="none", use_cpu=True)
    a_ga = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "vw_ga"), per_device_train_batch_size=4, gradient_accumulation_steps=2, report_to="none", use_cpu=True)
    tr_full = _WeightedSeq2SeqTrainer(model=m_full, args=a_full, loss_mode="sample_mean")
    tr_ga = _WeightedSeq2SeqTrainer(model=m_ga, args=a_ga, loss_mode="sample_mean")
    tr_full._current_ga_window_samples = 6
    tr_ga._current_ga_window_samples = 6
    tr_full.compute_loss(m_full, coll(feats)).backward()
    tr_ga.compute_loss(m_ga, coll(feats[:4])).backward()
    tr_ga.compute_loss(m_ga, coll(feats[4:])).backward()
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_ga.named_parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"verify_task_weight GA mismatch on {n1}"

    # Verify config entry & validation
    cfg_real = json.loads((Path(__file__).resolve().parent.parent / "configs" / "experiments.json").read_text())
    assert cfg_real["experiments"]["m3_std_sm_vw2"]["verify_task_weight"] == 2.0
    assert cfg_real["experiments"]["m3_std_sm_vw2"]["loss_mode"] == "sample_mean"
    with pytest.raises(ContractError, match="verify_task_weight"):
        TrainConfig(model_id=str(model_dir), training_regime="multitask", task_subset="all", verify_task_weight=0.0)


def test_step4_step5_p1_p2_freeze_lock_and_export_guards(small_dataset_dir: Path, tmp_path: Path) -> None:
    """Comprehensive regression suite covering all 8 [P1] and 1 [P2] Step 4/5 audit fixes."""
    import fcntl
    import diagnose as diag_mod
    from p6_core import file_sha256
    from tests.conftest import make_synthetic_pool, write_fake_ppnl_json

    ledger = CostLedger(tmp_path / "runs" / "cost_ledger.jsonl")
    cfg_data = {
        "seed": 405106,
        "dataset_dir": str(small_dataset_dir),
        "runs_dir": str(tmp_path / "runs"),
        "ledger_path": str(tmp_path / "runs" / "cost_ledger.jsonl"),
        "ppnl_single_goal_dir": str(tmp_path),
        "models": {"flan_t5_small": {"model_id": "mock/small", "default_lr": 1e-3}},
        "experiments": {
            "m3_mock": {
                "model_key": "flan_t5_small",
                "training_regime": "multitask",
                "eval_arms_e": ["greedy", "cpat"],
                "eval_arms_s": ["s_greedy", "s_soft_tabu"],
                "max_rounds": 1,
            }
        },
    }

    # [P1 #2] Pre-lock validation MUST fail BEFORE creating sealed_test_opened.lock (empty arms or missing ckpt)
    bad_freeze = tmp_path / "bad_freeze.json"
    bad_freeze.write_text(json.dumps({"splits": ["test_id"], "arms": []}), encoding="utf-8")
    uncreated_lock = tmp_path / "must_not_exist.lock"
    with pytest.raises(ContractError, match="non-empty 'arms'"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=bad_freeze,
            lock_path=uncreated_lock, output_dir=tmp_path / "out_bad", ledger=ledger,
            unlock_sealed_test=True, confirm_once=True,
        )
    assert not uncreated_lock.exists(), "Pre-lock validation failure must NOT consume the one-shot lock!"

    # [P1 #5] Standalone diagnose.py MUST refuse test_once / test_id without a valid sealed lock!
    with pytest.raises(ContractError, match="Sealed test access denied"):
        diag_mod.diagnose_run_dir(
            dataset_dir=small_dataset_dir, run_dir=tmp_path / "out_bad",
            split="test_id", mode="test_once", lock_path=uncreated_lock,
        )

    # [P1 #6] run_primary_selection_from_dirs MUST refuse after sealed_test_opened.lock exists!
    existing_lock = tmp_path / "already_opened.lock"
    existing_lock.write_text(json.dumps({"freeze_manifest_sha256": "abc", "opened_at_utc": "now"}), encoding="utf-8")
    with pytest.raises(ContractError, match="immutable after sealed test lock"):
        run_mod.run_primary_selection_from_dirs(
            dataset_dir=small_dataset_dir, dev_run_dirs=[], output_path=tmp_path / "ps.json",
            lock_path=existing_lock,
        )

    # [P1 #7] Independent denominator check MUST reject mismatch vs frozen expected_quotas!
    with pytest.raises(ContractError, match="Independent quota mismatch"):
        run_mod.evaluate_runner_on_split(
            dataset_dir=small_dataset_dir, split="inner_val", mode="inner_val",
            runner=ScriptedMockRunner(),
            spec=run_mod.resolve_experiment_spec(cfg_data, "m3_mock"),
            output_dir=tmp_path / "bad_quota_eval",
            expected_quotas={"generate": 999, "verify": 70, "repair": 70},
        )

    # [P1 #2 + #4] Optional dense failure + continue_mandatory_on_dense_failure=True completes mandatory test_id,
    # concurrent OS flock blocks parallel process, and tampered completed summary blocks resume!
    tiny_envs, tiny_tasks = make_synthetic_pool(3, seed=91919, tasks_per_env=4)
    tiny_json = write_fake_ppnl_json(tmp_path / "tiny_dense.json", tiny_envs, tiny_tasks)
    freeze_cont = tmp_path / "freeze_cont.json"
    freeze_cont.write_text(
        json.dumps({
            "seed": 405106,
            "splits": ["test_id", "test_dense"],
            "continue_mandatory_on_dense_failure": True,
            "arms": [{"arm_id": "arm_a", "exp_name": "m3_mock", "checkpoint_dir": "mock"}],
        }),
        encoding="utf-8",
    )
    lk_cont = tmp_path / "cont.lock"
    out_cont = tmp_path / "out_cont"
    out_cont.mkdir(parents=True, exist_ok=True)

    # Concurrent OS flock check (anchored next to permanent lock path!)
    run_lk_fh = lk_cont.with_name(lk_cont.name + ".run.lock").open("a+", encoding="utf-8")
    fcntl.flock(run_lk_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(ContractError, match="concurrent execution forbidden"):
            run_mod.run_sealed_test_once(
                cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_cont,
                lock_path=lk_cont, output_dir=out_cont, ledger=ledger,
                unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=tiny_json,
                runner_factory=lambda a, s, d: ScriptedMockRunner(),
            )
    finally:
        fcntl.flock(run_lk_fh.fileno(), fcntl.LOCK_UN)
        run_lk_fh.close()
    assert not lk_cont.exists()

    # Run with graceful mandatory completion on dense shortfall
    em = run_mod.run_sealed_test_once(
        cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_cont,
        lock_path=lk_cont, output_dir=out_cont, ledger=ledger,
        unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=tiny_json,
        runner_factory=lambda a, s, d: ScriptedMockRunner(),
    )
    assert em["status"] == "completed_without_dense"
    assert "test_dense" in em["skipped_splits"]
    assert "arm_a:test_id" in em["completed"]

    # [P1 #8 & P2 #9] Export tables strict eval_manifest audit + NO max() post-hoc arm picking + exp_id keys
    em_path = out_cont / "eval_manifest.json"
    bundle_rep = export_mod.build_summary_bundle(
        ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
        eval_manifest_path=em_path,
    )
    assert bundle_rep["eval_manifest_audit"]["n_verified_cells"] == 1
    assert "test_dense" in bundle_rep["eval_manifest_audit"]["skipped_splits"]
    md = export_mod.render_markdown_tables(bundle_rep)
    assert "Pre-Registered Primary Arms Only" in md
    assert "Full Decoding-Arm Ablation" in md
    assert "Offline 1-Step Goal-Completion Counterfactual Bound" in md
    assert "Best E Ctrl" not in md

    # Tampering a completed summary MUST fail BOTH resume AND strict export!
    s_file = Path(em["completed"]["arm_a:test_id"]["summary_path"])
    s_file.write_text(s_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="summary_sha256 mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_cont,
            lock_path=lk_cont, output_dir=out_cont, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
            sealed_dense_file_override=tiny_json, runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    with pytest.raises(ContractError, match="summary_sha256 mismatch"):
        export_mod.build_summary_bundle(
            ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
            eval_manifest_path=em_path,
        )

    # [P1 #1 & #3] Train-only produces train_only_summary.json with ZERO dev reads, and build_freeze_manifest
    # cryptographically binds checkpoint_file_sha256 so tampering fails BEFORE creating sealed lock!
    import subprocess
    import sys

    tiny_t5 = build_tiny_seq2seq_model_dir(tmp_path / "tiny_trainonly", arch="t5", seed=23)
    to_cfg = {
        "seed": 405106,
        "dataset_dir": str(small_dataset_dir),
        "data_profiles": {"standard": str(small_dataset_dir)},
        "runs_dir": str(tmp_path / "to_runs"),
        "ledger_path": str(tmp_path / "to_runs" / "cost_ledger.jsonl"),
        "ppnl_single_goal_dir": str(tmp_path),
        "models": {"tiny_t5": {"model_id": str(tiny_t5), "default_lr": 1e-3}},
        "experiments": {
            "m3_tiny": {
                "data_profile": "standard",
                "model_key": "tiny_t5",
                "training_regime": "multitask",
                "verify_cot_style": None,
                "repair_use_state": False,
                "numbered_actions": False,
                "learning_rate": 5e-4,
                "num_train_epochs": 1.0,
                "per_device_train_batch_size": 4,
                "loss_mode": "sample_mean",
                "eval_arms_e": ["greedy", "cpat"],
                "eval_arms_s": ["s_greedy", "s_soft_tabu"],
            }
        },
    }
    to_cfg_path = tmp_path / "to_cfg.json"
    to_cfg_path.write_text(json.dumps(to_cfg), encoding="utf-8")
    to_out = tmp_path / "to_runs" / "dev" / "m3_tiny"
    res = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "scripts" / "run.py"),
            "--config", str(to_cfg_path),
            "--exp", "m3_tiny",
            "--mode", "dev",
            "--train-only",
            "--max-steps", "2",
            "--no-bf16",
            "--output-dir", str(to_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[train_only]" in res.stdout
    assert (to_out / "train_only_summary.json").is_file()
    assert not (to_out / "eval_summary.json").is_file(), "--train-only must NOT run formal dev evaluation!"
    assert not (to_out / "pred_G.jsonl").is_file()

    # Build freeze_manifest binding this real checkpoint, then tamper config.json -> must fail PRE-LOCK!
    ps_fake = tmp_path / "ps_fake.json"
    ps_fake.write_text(json.dumps({"primary_model_key": "tiny_t5"}), encoding="utf-8")
    fm_real_p = tmp_path / "fm_real.json"
    fm_real = run_mod.build_freeze_manifest(
        cfg_data=to_cfg,
        dataset_dir=small_dataset_dir,
        arm_run_dirs=[("m3_tiny", to_out)],
        output_path=fm_real_p,
        primary_selection_path=ps_fake,
        lock_path=tmp_path / "never_locked.lock",
        splits=("test_id",),
        expected_split_quotas={"generate": 6, "verify": 6, "repair": 6},
    )
    assert fm_real["arms"][0]["checkpoint_file_sha256"]["config.json"]
    cfg_ckpt_file = Path(fm_real["arms"][0]["checkpoint_dir"]) / "config.json"
    cfg_ckpt_file.write_text(cfg_ckpt_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    lk_tamper = tmp_path / "tamper.lock"
    with pytest.raises(ContractError, match="checkpoint file hash mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=to_cfg, dataset_dir=small_dataset_dir, freeze_manifest_path=fm_real_p,
            lock_path=lk_tamper, output_dir=tmp_path / "out_tamper", ledger=ledger,
            unlock_sealed_test=True, confirm_once=True,
        )
    assert not lk_tamper.exists(), "Tampered checkpoint must fail BEFORE creating lock!"


def test_lock_without_manifest_resume_pred_hashes_strict_scope_and_bootstrap(
    small_dataset_dir: Path, tmp_path: Path
) -> None:
    """Verify lock-without-manifest crash-window resume, pred_*.jsonl SHA-256 verification,
    strict export directory scope, explicit rf_fail split in diagnose, and paired cluster bootstrap."""
    import diagnose as diag_mod
    from p6_core import file_sha256

    ledger = CostLedger(tmp_path / "runs" / "cost_ledger.jsonl")
    cfg_data = {
        "seed": 405106,
        "dataset_dir": str(small_dataset_dir),
        "runs_dir": str(tmp_path / "runs"),
        "ledger_path": str(tmp_path / "runs" / "cost_ledger.jsonl"),
        "ppnl_single_goal_dir": str(tmp_path),
        "models": {"flan_t5_small": {"model_id": "mock/small", "default_lr": 1e-3}},
        "experiments": {
            "m3_std_sample_mean": {
                "model_key": "flan_t5_small",
                "training_regime": "multitask",
                "eval_arms_e": ["greedy", "grammar", "cpat"],
                "eval_arms_s": ["s_greedy", "s_soft_tabu"],
                "max_rounds": 1,
            },
            "m3_std_stcot": {
                "model_key": "flan_t5_small",
                "training_regime": "multitask",
                "eval_arms_e": ["greedy", "grammar", "cpat"],
                "eval_arms_s": ["s_greedy", "s_soft_tabu"],
                "max_rounds": 1,
            },
        },
    }
    freeze_p = tmp_path / "fm_boot.json"
    freeze_p.write_text(
        json.dumps({
            "seed": 405106,
            "splits": ["test_id"],
            "arms": [
                {"arm_id": "m3_std_sample_mean", "exp_name": "m3_std_sample_mean", "checkpoint_dir": "mock"},
                {"arm_id": "m3_std_stcot", "exp_name": "m3_std_stcot", "checkpoint_dir": "mock"},
            ],
        }),
        encoding="utf-8",
    )
    freeze_sha = file_sha256(freeze_p)

    # 1) Simulate crash right after writing permanent lock BEFORE eval_manifest.json exists!
    lk = tmp_path / "crash_window.lock"
    out_dir = tmp_path / "out_crash_window"
    lk.write_text(
        json.dumps({
            "freeze_manifest_sha256": freeze_sha,
            "eval_manifest_path": str((out_dir / "eval_manifest.json").resolve()),
            "opened_at_utc": "2026-12-10T00:00:00+00:00",
        }),
        encoding="utf-8",
    )
    # Resuming into a DIFFERENT output_dir under the same permanent lock MUST be rejected!
    with pytest.raises(ContractError, match="Resume output_dir mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_p,
            lock_path=lk, output_dir=tmp_path / "wrong_other_dir", ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    # Mismatched git_commit in freeze_manifest MUST be rejected BEFORE locking!
    bad_git_fm = tmp_path / "fm_bad_git.json"
    bad_git_fm.write_text(
        json.dumps({"seed": 405106, "git_commit": "0000000000000000000000000000000000000000", "splits": ["test_id"], "arms": [{"arm_id": "a", "exp_name": "m3_std_stcot", "checkpoint_dir": "mock"}]}),
        encoding="utf-8",
    )
    lk_bad_git = tmp_path / "bad_git.lock"
    with pytest.raises(ContractError, match="Git HEAD mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=bad_git_fm,
            lock_path=lk_bad_git, output_dir=tmp_path / "out_bad_git", ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    assert not lk_bad_git.exists()
    # Mismatched freeze_sha must still be rejected!
    other_fm = tmp_path / "fm_other.json"
    other_fm.write_text(
        json.dumps({"seed": 999, "splits": ["test_id"], "arms": [{"arm_id": "a", "exp_name": "m3_std_stcot", "checkpoint_dir": "mock"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="freeze_manifest_sha256 mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=other_fm,
            lock_path=lk, output_dir=out_dir, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )

    # Same freeze_sha cleanly initializes eval_manifest and completes all cells!
    em = run_mod.run_sealed_test_once(
        cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_p,
        lock_path=lk, output_dir=out_dir, ledger=ledger,
        unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
        runner_factory=lambda a, s, d: ScriptedMockRunner(),
    )
    assert em["status"] == "completed"
    cell_info = em["completed"]["m3_std_sample_mean:test_id"]
    assert "pred_G.jsonl" in cell_info["pred_files_sha256"]
    assert "pred_e2e_E_cpat.jsonl" in cell_info["pred_files_sha256"]

    # 2) Explicit rf_fail_all_solved / rf_fail_reorder_solved / rf_fail_detour_solved in diagnostics.json
    diag_obj = json.loads((out_dir / "m3_std_sample_mean" / "test_id" / "diagnostics.json").read_text())
    assert "rf_fail_all_solved" in diag_obj["direct_G"]
    assert "rf_fail_reorder_solved" in diag_obj["direct_G"]
    assert "rf_fail_detour_solved" in diag_obj["direct_G"]
    assert "rf_fail_detours_solved" not in diag_obj["direct_G"]
    assert "rf_fail_all_solved" in diag_obj["e2e_arms"]["pred_e2e_E_cpat"]

    # 3) Export with eval_manifest + dataset_dir runs paired cluster bootstrap & rejects outside run_dirs!
    em_path = out_dir / "eval_manifest.json"
    outside_dir = tmp_path / "un_audited_dir"
    outside_dir.mkdir()
    with pytest.raises(ContractError, match="outside audited manifest set"):
        export_mod.build_summary_bundle(
            run_dirs=[outside_dir],
            ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
            eval_manifest_path=em_path,
        )

    bundle = export_mod.build_summary_bundle(
        ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
        eval_manifest_path=em_path,
        dataset_dir=small_dataset_dir,
        lock_path=lk,
        bootstrap_resamples=200,
    )
    assert bundle["eval_manifest_audit"]["n_pred_files_verified"] > 0
    assert len(bundle["paired_bootstrap"]) >= 8
    md = export_mod.render_markdown_tables(bundle)
    assert "Pre-Registered Paired Cluster Bootstrap 95% CIs" in md

    # 4) Tampering pred_G.jsonl MUST fail BOTH resume AND strict export!
    pred_g = out_dir / "m3_std_sample_mean" / "test_id" / "pred_G.jsonl"
    pred_g.write_text(pred_g.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="pred_files_sha256 mismatch"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_p,
            lock_path=lk, output_dir=out_dir, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    with pytest.raises(ContractError, match="pred_files_sha256 mismatch"):
        export_mod.build_summary_bundle(
            ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
            eval_manifest_path=em_path,
        )

    # 5) Removing pred_G.jsonl key from eval_manifest pred_files_sha256 MUST fail BOTH resume AND strict export!
    em_obj = json.loads(em_path.read_text(encoding="utf-8"))
    del em_obj["completed"]["m3_std_sample_mean:test_id"]["pred_files_sha256"]["pred_G.jsonl"]
    em_path.write_text(json.dumps(em_obj, indent=2), encoding="utf-8")
    with pytest.raises(ContractError, match="pred_files_sha256 keys"):
        run_mod.run_sealed_test_once(
            cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=freeze_p,
            lock_path=lk, output_dir=out_dir, ledger=ledger,
            unlock_sealed_test=True, confirm_once=True, resume_interrupted=True,
            runner_factory=lambda a, s, d: ScriptedMockRunner(),
        )
    with pytest.raises(ContractError, match="pred_files_sha256 keys"):
        export_mod.build_summary_bundle(
            ledger_path=tmp_path / "runs" / "cost_ledger.jsonl",
            eval_manifest_path=em_path,
        )

    # 6) require_dense_layer2_parity=True with missing ppnl_executor_path MUST route to dense failure (never None+completed)!
    from tests.conftest import make_synthetic_pool, write_fake_ppnl_json
    d_envs, d_tasks = make_synthetic_pool(80, seed=61616, tasks_per_env=8)
    all_std = set()
    for sp in ("train", "dev", "test_id", "test_ood"):
        all_std.update(load_split_bundle(small_dataset_dir, sp).envs_by_hash.keys())
    clean_e = {eh: v for eh, v in d_envs.items() if eh not in all_std}
    clean_t = {eh: d_tasks[eh] for eh in clean_e}
    clean_dense_j = write_fake_ppnl_json(tmp_path / "dense_noparity.json", clean_e, clean_t)
    fm_req_par = tmp_path / "fm_req_par.json"
    fm_req_par.write_text(
        json.dumps({
            "seed": 405106,
            "splits": ["test_id", "test_dense"],
            "continue_mandatory_on_dense_failure": True,
            "require_dense_layer2_parity": True,
            "arms": [{"arm_id": "m3_std_stcot", "exp_name": "m3_std_stcot", "checkpoint_dir": "mock"}],
        }),
        encoding="utf-8",
    )
    em_par = run_mod.run_sealed_test_once(
        cfg_data=cfg_data, dataset_dir=small_dataset_dir, freeze_manifest_path=fm_req_par,
        lock_path=tmp_path / "req_par.lock", output_dir=tmp_path / "out_req_par", ledger=ledger,
        unlock_sealed_test=True, confirm_once=True, sealed_dense_file_override=clean_dense_j,
        runner_factory=lambda a, s, d: ScriptedMockRunner(),
    )
    assert em_par["status"] == "completed_without_dense"
    assert em_par["dense_unseal_status"] == "failed"
    assert "test_dense" in em_par["skipped_splits"]






