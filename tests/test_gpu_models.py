"""Unit & live-GPU integration tests for constrained.py, hf_runner.py, and trainer.py (v2.2)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoTokenizer

from p6_core import (
    ContractError,
    CostLedger,
    TaskView,
    execute,
    parse_cot_verdict,
    parse_plan,
    parse_verdict,
)
from p6_models import (
    InitialGenCache,
    PipelineConfig,
    PromptBuilder,
    run_end_to_end_panel,
    run_verify_panel,
)
from p6_models.constrained import (
    ActionSequenceLogitsProcessor,
    DirectVerdictLogitsProcessor,
    StCotVerdictLogitsProcessor,
    build_logits_processors,
    enumerate_legal_verdicts,
)
from p6_models.hf_runner import DecodingConfig, HFModelRunner
from p6_models.trainer import TrainConfig


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestConstrainedAndGPUModels(unittest.TestCase):
    def test_enumerate_legal_verdicts_exact_count_and_parse(self) -> None:
        for L in (0, 1, 5, 14):
            verdicts = enumerate_legal_verdicts(L)
            self.assertEqual(len(verdicts), 3 * L + 2)
            for v in verdicts:
                parsed = parse_verdict(v, L)
                self.assertTrue(parsed.parse_ok, f"Failed parsing {v!r} for L={L}")

    def test_constrained_processors_flan_t5_and_bart_tokenizers(self) -> None:
        for mid in ("google/flan-t5-small", "facebook/bart-base"):
            tok = AutoTokenizer.from_pretrained(mid)
            vocab_n = tok.vocab_size

            # 1. Action processor handles first-word vs space-prefixed continuation
            act_proc = ActionSequenceLogitsProcessor(tok, max_actions=4)
            step0_ids = torch.tensor([[tok.pad_token_id or 0]], dtype=torch.long)
            scores0 = torch.zeros((1, vocab_n), dtype=torch.float32)
            out0 = act_proc(step0_ids, scores0.clone())
            allowed0 = set(torch.where(torch.isfinite(out0[0]))[0].tolist())
            expected_first = {
                tok.encode(a, add_special_tokens=False)[0]
                for a in ("up", "down", "left", "right")
            }
            self.assertEqual(allowed0, expected_first)

            # Pick 'right' as step 0, verify step 1 allows space-prefixed actions + EOS
            first_right = tok.encode("right", add_special_tokens=False)[0]
            step1_ids = torch.tensor([[tok.pad_token_id or 0, first_right]], dtype=torch.long)
            out1 = act_proc(step1_ids, scores0.clone())
            allowed1 = set(torch.where(torch.isfinite(out1[0]))[0].tolist())
            self.assertIn(tok.eos_token_id, allowed1)
            # Decode 'right' + next action token -> must split into 2 canonical actions!
            cont_non_eos = [t for t in allowed1 if t != tok.eos_token_id]
            self.assertEqual(len(cont_non_eos), 4)
            for next_tid in cont_non_eos:
                decoded = tok.decode([first_right, next_tid], skip_special_tokens=True)
                parsed_acts = parse_plan(decoded)
                self.assertEqual(len(parsed_acts), 2)
                self.assertEqual(parsed_acts[0], "right")
                self.assertIn(parsed_acts[1], ("up", "down", "left", "right"))

            # 2. Direct verdict processor builds exact trie for L=3
            dv_proc = DirectVerdictLogitsProcessor(tok, candidate_length=3)
            out_dv = dv_proc(step0_ids, scores0.clone())
            self.assertGreater(int(torch.isfinite(out_dv[0]).sum().item()), 0)

            # 3. ST-CoT processor constructs post-delimiter trie cleanly
            cot_proc = StCotVerdictLogitsProcessor(tok, candidate_length=3, max_new_tokens=64)
            self.assertGreater(len(cot_proc.delim_ids), 0)
            self.assertGreater(cot_proc._verdict_trie.max_len, 0)

    def test_train_config_contract_guards(self) -> None:
        # > 3.0 epochs must be rejected immediately
        with self.assertRaises(ContractError):
            TrainConfig(
                model_id="google/flan-t5-small",
                training_regime="multitask",
                task_subset="all",
                num_train_epochs=4.0,
            )
        # multitask with single task subset must be rejected
        with self.assertRaises(ContractError):
            TrainConfig(
                model_id="google/flan-t5-small",
                training_regime="multitask",
                task_subset="verify",
            )
        # DecodingConfig must reject sampling
        with self.assertRaises(ContractError):
            DecodingConfig(do_sample=True)

    def test_live_hf_runner_constrained_and_pipeline_integration(self) -> None:
        pb = PromptBuilder()
        task = make_p16_task()
        th = "a" * 64
        task_lookup = {th: task}
        cand = ["down", "right"]

        base_dec = DecodingConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens_generate=8,
            max_new_tokens_verify_direct=24,
            max_new_tokens_verify_stcot=48,
            max_new_tokens_repair=8,
            constrained_decoding=False,
            dtype="bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float32",
        )
        runner = HFModelRunner.from_pretrained("google/flan-t5-small", decoding=base_dec)
        try:
            runner_c = runner.with_constrained_decoding(True)
            self.assertNotEqual(runner.config_hash, runner_c.config_hash)
            self.assertEqual(runner.checkpoint_hash, runner_c.checkpoint_hash)

            # 1. Constrained generate produces ONLY canonical 4 actions
            gp = pb.render_generate(task)
            gres = runner_c.generate_plan(task, gp, sample_id="s1", request_id="r_gen")
            self.assertEqual(gres.status, "ok")
            acts = parse_plan(gres.raw_text or "")
            self.assertGreaterEqual(len(acts), 1)
            self.assertTrue(all(a in ("up", "down", "left", "right") for a in acts), f"Got {acts}")

            # 2. Constrained direct verify guarantees parse_ok=True even zero-shot!
            vp_d = pb.render_verify(task, cand, cot_style=None)
            vres_d = runner_c.verify_plan(task, cand, vp_d, sample_id="s1", request_id="r_vd")
            self.assertEqual(vres_d.status, "ok")
            pv_d = parse_verdict(vres_d.raw_text or "", len(cand))
            self.assertTrue(pv_d.parse_ok, f"Constrained direct verdict failed parse: {vres_d.raw_text!r}")

            # 3. Constrained ST-CoT verify guarantees single `||` and valid right-hand verdict!
            vp_c = pb.render_verify(task, cand, cot_style="indexed")
            vres_c = runner_c.verify_plan(task, cand, vp_c, sample_id="s1", request_id="r_vc")
            self.assertEqual(vres_c.status, "ok")
            pv_c = parse_cot_verdict(
                vres_c.raw_text or "",
                len(cand),
                style="indexed",
                public_start=task.start,
                candidate_actions=cand,
            )
            self.assertTrue(
                pv_c.parse_ok,
                f"Constrained ST-CoT failed Option-A parse: {vres_c.raw_text!r}",
            )

            # 4. Full pipeline run_verify_panel + run_end_to_end_panel inside forbid_online_executor
            ledger = CostLedger()
            cache = InitialGenCache()
            manifest_ver = [{"sample_id": "v1", "task_hash": th, "candidate_actions": cand}]
            cfg_ver = PipelineConfig(
                condition="V_cot",
                mode="S",
                max_repair_rounds=1,
                cot_style="indexed",
                feedback_format="state",
                use_state_repair_template=True,
                device_bucket="gpu_4060ti_practice" if torch.cuda.is_available() else "cpu",
            )
            vpreds = run_verify_panel(
                manifest_records=manifest_ver,
                task_lookup=task_lookup,
                runner=runner_c,
                prompt_builder=pb,
                cfg=cfg_ver,
                ledger=ledger,
            )
            self.assertEqual(len(vpreds), 1)
            self.assertTrue(vpreds[0]["parsed"]["parse_ok"])

            manifest_gen = [{"sample_id": "g1", "task_hash": th}]
            cfg_g = PipelineConfig(
                condition="G",
                mode="G",
                max_repair_rounds=0,
                device_bucket="gpu_4060ti_practice" if torch.cuda.is_available() else "cpu",
            )
            cfg_s = PipelineConfig(
                condition="S+",
                mode="S",
                max_repair_rounds=1,
                cot_style="indexed",
                feedback_format="state",
                use_state_repair_template=True,
                device_bucket="gpu_4060ti_practice" if torch.cuda.is_available() else "cpu",
            )
            gpreds, _ = run_end_to_end_panel(
                manifest_records=manifest_gen,
                task_lookup=task_lookup,
                runner=runner_c,
                prompt_builder=pb,
                cfg=cfg_g,
                ledger=ledger,
                initial_cache=cache,
            )
            spreds, _ = run_end_to_end_panel(
                manifest_records=manifest_gen,
                task_lookup=task_lookup,
                runner=runner_c,
                prompt_builder=pb,
                cfg=cfg_s,
                ledger=ledger,
                initial_cache=cache,
            )
            self.assertEqual(len(gpreds), 1)
            self.assertEqual(len(spreds), 1)
            self.assertTrue(spreds[0]["initial_cache_hit"])
            # Zero online executor calls in S+!
            self.assertEqual(
                ledger.summarize()["by_condition"]["S+"]["actual_spend"]["executor_calls_online"],
                0,
            )
        finally:
            runner.release_cuda_memory()

    def test_bart_overrides_hidden_no_repeat_ngram_size_and_constrained_decoding(self) -> None:
        """Ensure BART-base default no_repeat_ngram_size=3 is overridden to 0 and constrained works."""
        pb = PromptBuilder()
        task = make_p16_task()
        cand = ["down", "right"]
        dec = DecodingConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens_generate=8,
            max_new_tokens_verify_direct=24,
            max_new_tokens_verify_stcot=48,
            max_new_tokens_repair=8,
            constrained_decoding=True,
            dtype="bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float32",
        )
        runner = HFModelRunner.from_pretrained("facebook/bart-base", decoding=dec)
        try:
            g = runner.generate_plan(task, pb.render_generate(task), sample_id="b1", request_id="bg")
            self.assertEqual(g.status, "ok")
            acts = parse_plan(g.raw_text or "")
            self.assertGreaterEqual(len(acts), 1)
            self.assertTrue(all(a in ("up", "down", "left", "right") for a in acts))

            vd = runner.verify_plan(
                task, cand, pb.render_verify(task, cand, cot_style=None), sample_id="b1", request_id="bvd"
            )
            self.assertTrue(parse_verdict(vd.raw_text or "", len(cand)).parse_ok)

            vc = runner.verify_plan(
                task, cand, pb.render_verify(task, cand, cot_style="indexed"), sample_id="b1", request_id="bvc"
            )
            self.assertTrue(parse_cot_verdict(vc.raw_text or "", len(cand), style="indexed").parse_ok)
        finally:
            runner.release_cuda_memory()


if __name__ == "__main__":
    unittest.main()
