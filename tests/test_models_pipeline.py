"""Pure-CPU unit tests for PromptBuilder, ModelRunner, and full Mock G-V-R Pipeline (v2.2)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    CostLedger,
    Feedback,
    ModelCallResult,
    TaskView,
    VALID_REASONS,
    compute_k1_to_k2_transitions,
    execute,
    score_controlled_repair,
    score_end_to_end,
    score_verification,
    select_deterministic_case_examples,
)
from p6_models import (
    InitialGenCache,
    ModelRunner,
    PipelineConfig,
    PromptBuilder,
    RenderedPrompt,
    assert_public_input_only,
    precheck_token_length,
    run_controlled_repair_panel,
    run_end_to_end_panel,
    run_verify_panel,
)


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class MockModelRunner(ModelRunner):
    """Deterministic programmable mock implementing the abstract ModelRunner interface."""

    def __init__(
        self,
        *,
        gen_fn: Optional[Callable[[TaskView, str, str], ModelCallResult]] = None,
        ver_fn: Optional[Callable[[TaskView, Sequence[str], str, str], ModelCallResult]] = None,
        rep_fn: Optional[
            Callable[[TaskView, Sequence[str], Feedback, str, str], ModelCallResult]
        ] = None,
    ) -> None:
        self._gen_fn = gen_fn
        self._ver_fn = ver_fn
        self._rep_fn = rep_fn
        self.gen_calls = 0
        self.ver_calls = 0
        self.rep_calls = 0
        self.seen_repair_feedbacks: List[Feedback] = []

    @property
    def model_id(self) -> str:
        return "mock/flan-t5-base"

    @property
    def checkpoint_hash(self) -> str:
        return "ckpt_" + "a" * 59

    @property
    def config_hash(self) -> str:
        return "cfg_" + "b" * 60

    def ok(self, request_id: str, raw_text: str, prompt: RenderedPrompt) -> ModelCallResult:
        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw_text,
            error_code=None,
            finish_reason="eos",
            input_tokens=len(prompt.text.split()),
            output_tokens=len(raw_text.split()) if raw_text else 0,
            latency_ms=10.0,
            model_id=self.model_id,
            checkpoint_hash=self.checkpoint_hash,
            config_hash=self.config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def err(self, request_id: str, error_code: str, prompt: RenderedPrompt) -> ModelCallResult:
        return ModelCallResult(
            request_id=request_id,
            status="error",
            raw_text=None,
            error_code=error_code,
            finish_reason="error",
            input_tokens=len(prompt.text.split()),
            output_tokens=None,
            latency_ms=5.0,
            model_id=self.model_id,
            checkpoint_hash=self.checkpoint_hash,
            config_hash=self.config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def generate_plan(
        self, task: TaskView, prompt: RenderedPrompt, *, sample_id: str, request_id: str
    ) -> ModelCallResult:
        self.gen_calls += 1
        if self._gen_fn is not None:
            return self._gen_fn(task, sample_id, request_id)
        return self.ok(request_id, "right right", prompt)

    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        self.ver_calls += 1
        if self._ver_fn is not None:
            return self._ver_fn(task, candidate_actions, sample_id, request_id)
        return self.ok(request_id, "valid", prompt)

    def repair_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        self.rep_calls += 1
        self.seen_repair_feedbacks.append(feedback)
        if self._rep_fn is not None:
            return self._rep_fn(task, candidate_actions, feedback, sample_id, request_id)
        return self.ok(request_id, "right right", prompt)


class TestPromptBuilder(unittest.TestCase):
    def test_whitelist_templates_train_infer_identity_and_token_precheck(self) -> None:
        pb = PromptBuilder()
        task = make_p16_task()

        # Public input whitelist blocks forbidden keys
        assert_public_input_only({"height": 6, "width": 6, "start": [0, 0], "goal": [0, 2]})
        with self.assertRaises(ContractError):
            assert_public_input_only({"start": [0, 0], "gold_execution": {"valid": True}})
        with self.assertRaises(ContractError):
            assert_public_input_only({"start": [0, 0], "reference_actions": ["right"]})

        # Grid rendering includes exact 0-based coordinates and sorted obstacles
        grid_str = pb.render_grid(task)
        self.assertIn("Size: 6x6", grid_str)
        self.assertIn("Start: [0,0]", grid_str)
        self.assertIn("Goal: [0,2]", grid_str)
        self.assertIn("Obstacles: [1,0]", grid_str)

        # Plain vs numbered candidate actions produce distinct prompt hashes
        v_plain = pb.render_verify(task, ["down", "right"], cot_style="indexed", numbered_actions=False)
        v_num = pb.render_verify(task, ["down", "right"], cot_style="indexed", numbered_actions=True)
        self.assertIn("Candidate plan: down right", v_plain.text)
        self.assertIn("Candidate plan: 1:down 2:right", v_num.text)
        self.assertNotEqual(v_plain.prompt_hash, v_num.prompt_hash)

        # Training export uses identical rendering as inference
        gold_exec = execute(task, ["down", "right"]).to_dict()
        sample_ver = {
            "sample_id": "v_001",
            "task": "verify",
            "candidate_actions": ["down", "right"],
        }
        target_ver = {
            "sample_id": "v_001",
            "reference_actions": ["right", "right"],
            "shortest_length": 2,
            "gold_execution": gold_exec,
        }
        exported_ver = pb.export_training_example(
            sample_record=sample_ver,
            target_record=target_ver,
            task=task,
            verify_cot_style="indexed",
            numbered_actions=True,
        )
        self.assertEqual(exported_ver["input_text"], v_num.text)
        self.assertEqual(
            exported_ver["target_text"],
            "0:0,0 1:1,0! || invalid | step=1 | reason=collision",
        )

        # Repair training export respects 15% coord-null mask cleanly
        sample_rep = {
            "sample_id": "r_masked",
            "task": "repair",
            "candidate_actions": ["down", "right"],
        }
        exported_masked = pb.export_training_example(
            sample_record=sample_rep,
            target_record=target_ver,
            task=task,
            repair_use_state=True,
            coord_null_ids={"r_masked"},
        )
        self.assertEqual(exported_masked["feedback_format"], "state_null")
        self.assertIn("last_safe_position=null | attempted_position=null", exported_masked["input_text"])

        exported_unmasked = pb.export_training_example(
            sample_record=sample_rep,
            target_record=target_ver,
            task=task,
            repair_use_state=True,
            coord_null_ids=set(),
        )
        self.assertEqual(exported_unmasked["feedback_format"], "state")
        self.assertIn("last_safe_position=[0,0] | attempted_position=[1,0]", exported_unmasked["input_text"])

        # Token length precheck raises ContractError instead of silent truncation
        self.assertEqual(
            precheck_token_length("a b c", tokenizer_len_fn=lambda s: len(s.split()), max_input_tokens=5),
            3,
        )
        with self.assertRaises(ContractError):
            precheck_token_length("a b c d e f", tokenizer_len_fn=lambda s: len(s.split()), max_input_tokens=5)


class TestMockPipelineEndToEnd(unittest.TestCase):
    def test_s_branch_blocks_rogue_online_executor_call(self) -> None:
        """Any attempt to invoke execute() inside S/S+ verify or repair MUST fail immediately."""
        pb = PromptBuilder()
        task = make_p16_task()
        th = "t" * 64
        task_lookup = {th: task}
        manifest = [{"sample_id": "v1", "task_hash": th, "candidate_actions": ["down", "right"]}]

        def rogue_ver(t: TaskView, cand: Sequence[str], sid: str, rid: str) -> ModelCallResult:
            # Illegal oracle peek inside S branch -> must trip forbid_online_executor!
            execute(t, cand)
            raise AssertionError("Should have raised ContractError before reaching here")

        runner = MockModelRunner(ver_fn=rogue_ver)
        cfg = PipelineConfig(
            condition="S+",
            mode="S",
            max_repair_rounds=1,
            cot_style="indexed",
            feedback_format="state",
            use_state_repair_template=True,
        )
        with self.assertRaises(ContractError):
            run_verify_panel(
                manifest_records=manifest,
                task_lookup=task_lookup,
                runner=runner,
                prompt_builder=pb,
                cfg=cfg,
                ledger=CostLedger(),
            )
        with self.assertRaises(ContractError):
            run_controlled_repair_panel(
                manifest_records=manifest,
                task_lookup=task_lookup,
                runner=runner,
                prompt_builder=pb,
                cfg=cfg,
                ledger=CostLedger(),
            )

    def test_s_plus_direction_fallback_parse_error_and_honest_worsening(self) -> None:
        pb = PromptBuilder()
        task = make_p16_task()
        th = "t" * 64
        task_lookup = {th: task}
        inv_exec = execute(task, ["down", "right"]).to_dict()

        manifest = [
            # 1. Direction counterexample: right-side valid, left-side wrong direction -> dual-null repair succeeds
            {"sample_id": "s_dir_fallback", "task_hash": th, "candidate_actions": ["down", "right"]},
            # 2. Right-side parse error -> abstain, do NOT invoke repair, preserve original route
            {"sample_id": "s_parse_err", "task_hash": th, "candidate_actions": ["down", "right"]},
            # 3. Repair returns a WORSE route -> submitted unconditionally (no oracle cherry-picking)
            {"sample_id": "s_worsen", "task_hash": th, "candidate_actions": ["right"]},
            # 4. Repair inference error -> preserves input route cleanly
            {"sample_id": "s_rep_err", "task_hash": th, "candidate_actions": ["right"]},
        ]
        targets = {
            "s_dir_fallback": {"shortest_length": 2, "gold_execution": inv_exec},
            "s_parse_err": {"shortest_length": 2, "gold_execution": inv_exec},
            "s_worsen": {"shortest_length": 2, "gold_execution": execute(task, ["right"]).to_dict()},
            "s_rep_err": {"shortest_length": 2, "gold_execution": execute(task, ["right"]).to_dict()},
        }

        def ver_fn(t: TaskView, cand: Sequence[str], sid: str, rid: str) -> ModelCallResult:
            p = pb.render_verify(t, cand, cot_style="indexed")
            if sid == "s_dir_fallback":
                return runner.ok(rid, "0:0,0 1:0,1! || invalid | step=1 | reason=collision", p)
            if sid == "s_parse_err":
                return runner.ok(rid, "0:0,0 1:1,0! || invalid | step=0 | reason=collision", p)
            return runner.ok(rid, "0:0,0 1:0,1 2:END! || invalid | step=2 | reason=goal_not_reached", p)

        def rep_fn(t: TaskView, cand: Sequence[str], fb: Feedback, sid: str, rid: str) -> ModelCallResult:
            p = pb.render_repair(t, cand, fb, use_state_template=True)
            if sid == "s_dir_fallback":
                # Confirm dual-null fallback was passed into repair!
                self.assertEqual(fb.format, "state_null")
                self.assertFalse(fb.coords_usable)
                return runner.ok(rid, "right right", p)
            if sid == "s_worsen":
                # Worse route: turns feasible goal_not_reached into infeasible collision!
                return runner.ok(rid, "down", p)
            if sid == "s_rep_err":
                return runner.err(rid, "runtime_error", p)
            raise AssertionError(f"Repair should NOT be called for {sid}")

        runner = MockModelRunner(ver_fn=ver_fn, rep_fn=rep_fn)
        ledger = CostLedger()
        cfg = PipelineConfig(
            condition="S+",
            mode="S",
            max_repair_rounds=1,
            cot_style="indexed",
            feedback_format="state",
            use_state_repair_template=True,
        )
        preds, traces = run_controlled_repair_panel(
            manifest_records=manifest,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg,
            ledger=ledger,
            targets_by_id=targets,
        )
        by_id = {p["sample_id"]: p for p in preds}

        # Zero online executor calls in S+!
        self.assertEqual(ledger.summarize()["by_condition"]["S+"]["actual_spend"]["executor_calls_online"], 0)

        # 1. Fallback triggered & repaired
        self.assertTrue(by_id["s_dir_fallback"]["coords_fallback"])
        self.assertEqual(by_id["s_dir_fallback"]["final_actions"], ["right", "right"])
        self.assertTrue(by_id["s_dir_fallback"]["final_execution"]["valid"])

        # 2. Parse error skipped repair & kept original candidate
        self.assertEqual(by_id["s_parse_err"]["final_actions"], ["down", "right"])
        self.assertEqual(runner.rep_calls, 3)  # Not called for s_parse_err!

        # 3. Worse repair route submitted honestly (feasible=False, collision@1)
        self.assertEqual(by_id["s_worsen"]["final_actions"], ["down"])
        self.assertEqual(by_id["s_worsen"]["final_execution"]["reason"], "collision")

        # 4. Repair inference error kept input route ["right"]
        self.assertEqual(by_id["s_rep_err"]["final_actions"], ["right"])
        self.assertEqual(by_id["s_rep_err"]["rounds"][0]["stop_reason"], "repair_inference_error")

        # Case traces tagged & selectable deterministically
        trace_tags = {tr["sample_id"]: tr["tags"] for tr in traces}
        self.assertIn("verdict_parse_error", trace_tags["s_parse_err"])
        self.assertIn("repair_new_error", trace_tags["s_worsen"])
        selected = select_deterministic_case_examples(traces, k=2)
        self.assertIn("verdict_parse_error", selected)

    def test_controlled_repair_70_k1_k2_ablation_and_regen_reference(self) -> None:
        pb = PromptBuilder()
        task = make_p16_task()
        th = "c" * 64
        task_lookup = {th: task}
        inv_exec = execute(task, ["down", "right"]).to_dict()

        manifest_70 = [
            {"sample_id": f"rep_{i:03d}", "task_hash": th, "candidate_actions": ["down", "right"]}
            for i in range(70)
        ]
        targets_70 = {
            r["sample_id"]: {"shortest_length": 2, "gold_execution": inv_exec} for r in manifest_70
        }

        # Repair model succeeds on Round 1 for i < 40 (only when coords are present!),
        # takes 2 rounds (Round 1 -> "right", Round 2 -> "right right") for 40 <= i < 55,
        # and stays invalid ("down") for i >= 55.
        def rep_fn(t: TaskView, cand: Sequence[str], fb: Feedback, sid: str, rid: str) -> ModelCallResult:
            p = pb.render_repair(t, cand, fb, use_state_template=True)
            idx = int(sid.split("_")[1])
            if idx < 40:
                # Demonstrate measurable coordinate gain vs state_null ablation!
                return runner.ok(rid, "right right" if fb.coords_usable else "right", p)
            if idx < 55:
                if list(cand) == ["down", "right"]:
                    return runner.ok(rid, "right", p)  # Round 1 partial fix
                return runner.ok(rid, "right right", p)  # Round 2 finishes!
            return runner.ok(rid, "down", p)

        runner = MockModelRunner(rep_fn=rep_fn)
        ledger = CostLedger()

        # 1. E+ with K=2 (early stops on Round 1 successes -> 0 regressions!)
        cfg_e_k2 = PipelineConfig(
            condition="E+",
            mode="E",
            max_repair_rounds=2,
            feedback_format="state",
            use_state_repair_template=True,
        )
        preds_e2, _ = run_controlled_repair_panel(
            manifest_records=manifest_70,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_e_k2,
            ledger=ledger,
            targets_by_id=targets_70,
        )
        score_e2 = score_controlled_repair(
            manifest_70, preds_e2, targets_70, task_lookup=task_lookup, expected_denominator=70
        )
        self.assertEqual(score_e2["n_total"], 70)
        self.assertEqual(score_e2["n_success"], 55)

        r1_valid = {p["sample_id"]: p["round1_valid"] for p in preds_e2}
        r2_valid = {p["sample_id"]: p["final_execution"]["valid"] for p in preds_e2}
        trans = compute_k1_to_k2_transitions(r1_valid, r2_valid, condition="E+")
        self.assertEqual(trans["n_rescued"], 15)
        self.assertEqual(trans["n_regressed"], 0)
        self.assertTrue(math.isclose(trans["delta_sr"], 15 / 70))

        # 2. Same-checkpoint coordinate-null ablation (K=1, state_null)
        cfg_null = PipelineConfig(
            condition="E+_null",
            mode="E",
            max_repair_rounds=1,
            feedback_format="state_null",
            use_state_repair_template=True,
        )
        preds_null, _ = run_controlled_repair_panel(
            manifest_records=manifest_70,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_null,
            ledger=ledger,
            targets_by_id=targets_70,
        )
        score_null = score_controlled_repair(
            manifest_70, preds_null, targets_70, task_lookup=task_lookup, expected_denominator=70
        )
        self.assertEqual(score_null["n_success"], 0)  # All 40 needed coords!

        # 3. C2 regen_reference baseline on the exact same 70 repair tasks
        cfg_regen = PipelineConfig(
            condition="regen_reference",
            mode="regen_reference",
            max_repair_rounds=0,
        )
        preds_regen, _ = run_controlled_repair_panel(
            manifest_records=manifest_70,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_regen,
            ledger=ledger,
        )
        score_regen = score_controlled_repair(
            manifest_70, preds_regen, targets_70, task_lookup=task_lookup, expected_denominator=70
        )
        self.assertEqual(score_regen["n_total"], 70)
        self.assertEqual(score_regen["n_success"], 70)

    def test_end_to_end_60_shared_initial_cache_unresolved_propagation_and_dual_cost(self) -> None:
        pb = PromptBuilder()
        task = make_p16_task()
        th = "e" * 64
        task_lookup = {th: task}
        manifest_60 = [{"sample_id": f"gen_{i:03d}", "task_hash": th} for i in range(60)]
        targets_60 = {
            r["sample_id"]: {"shortest_length": 2, "gold_execution": None} for r in manifest_60
        }

        # Initial G:
        #   0..29  -> valid ("right right")
        #   30..54 -> invalid ("down right")
        #   55..57 -> normal empty string "" (feasible=True, valid=False!)
        #   58..59 -> inference error (unresolved across ALL branches!)
        def gen_fn(t: TaskView, sid: str, rid: str) -> ModelCallResult:
            p = pb.render_generate(t)
            idx = int(sid.split("_")[1])
            if idx < 30:
                return runner.ok(rid, "right right", p)
            if idx < 55:
                return runner.ok(rid, "down right", p)
            if idx < 58:
                return runner.ok(rid, "", p)
            return runner.err(rid, "timeout", p)

        def rep_fn(t: TaskView, cand: Sequence[str], fb: Feedback, sid: str, rid: str) -> ModelCallResult:
            p = pb.render_repair(t, cand, fb, use_state_template=True)
            return runner.ok(rid, "right right", p)

        runner = MockModelRunner(gen_fn=gen_fn, rep_fn=rep_fn)
        cache = InitialGenCache()
        ledger = CostLedger()

        # Run G first (populates InitialGenCache)
        cfg_g = PipelineConfig(condition="G", mode="G", max_repair_rounds=0)
        preds_g, _ = run_end_to_end_panel(
            manifest_records=manifest_60,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_g,
            ledger=ledger,
            initial_cache=cache,
            targets_by_id=targets_60,
        )
        self.assertEqual(runner.gen_calls, 60)

        # Run E+ reusing exact cached G outputs (runner.gen_calls MUST stay 60!)
        cfg_e = PipelineConfig(
            condition="E+",
            mode="E",
            max_repair_rounds=1,
            feedback_format="state",
            use_state_repair_template=True,
        )
        preds_e, _ = run_end_to_end_panel(
            manifest_records=manifest_60,
            task_lookup=task_lookup,
            runner=runner,
            prompt_builder=pb,
            cfg=cfg_e,
            ledger=ledger,
            initial_cache=cache,
            targets_by_id=targets_60,
        )
        self.assertEqual(runner.gen_calls, 60)  # Zero duplicate initial generation calls!

        init_execs = {
            p["sample_id"]: p["final_execution"] for p in preds_g
        }
        score_g = score_end_to_end(
            manifest_60,
            preds_g,
            targets_60,
            initial_executions_by_id=init_execs,
            task_lookup=task_lookup,
            expected_denominator=60,
        )
        score_e = score_end_to_end(
            manifest_60,
            preds_e,
            targets_60,
            initial_executions_by_id=init_execs,
            task_lookup=task_lookup,
            expected_denominator=60,
        )

        # G: 30 valid, 3 empty feasible-invalid, 25 collision, 2 unresolved inference errors
        self.assertEqual(score_g["n_total"], 60)
        self.assertEqual(score_g["n_success"], 30)
        self.assertEqual(score_g["n_feasible"], 33)  # 30 valid + 3 normal empty routes!
        self.assertEqual(score_g["n_inference_error"], 2)

        # E+: rescues all 28 invalid (25 collision + 3 empty) -> 58/60; 2 unresolved remain errors!
        self.assertEqual(score_e["n_total"], 60)
        self.assertEqual(score_e["n_success"], 58)
        self.assertEqual(score_e["n_inference_error"], 2)
        self.assertEqual(score_e["auxiliary"]["recovery_rate_given_init_invalid"], 1.0)
        self.assertEqual(score_e["auxiliary"]["regression_rate_given_init_valid"], 0.0)

        # Verify CostLedger dual accounting: E+ actual_spend has 28 repair calls,
        # while standalone_equivalent_spend honestly counts 60 cached G + 28 repair = 88!
        e_cost = ledger.summarize()["by_condition"]["E+"]
        self.assertEqual(e_cost["cache_hits"], 60)
        self.assertEqual(e_cost["actual_spend"]["model_calls"], 28)
        self.assertEqual(e_cost["standalone_equivalent_spend"]["model_calls"], 88)
        self.assertEqual(e_cost["actual_spend"]["executor_calls_online"], 58)  # 60 - 2 unresolved


if __name__ == "__main__":
    unittest.main()
