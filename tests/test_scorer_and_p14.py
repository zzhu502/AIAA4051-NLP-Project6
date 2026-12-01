"""Unit tests for unified scorer (v1.3.1 p.14 Macro-F1, Feasibility/70/60 assertions,
K1->K2 transition identity + E zero-regression invariant, paired cluster bootstrap,
9-tag case_traces, and CostLedger dual accounting).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    CostLedger,
    CostRecord,
    ScoringError,
    TaskView,
    compute_k1_to_k2_transitions,
    execute,
    paired_cluster_bootstrap_ci,
    parse_cot_verdict,
    score_controlled_repair,
    score_end_to_end,
    score_routes,
    score_verification,
    select_deterministic_case_examples,
    tag_case_trace,
)


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestScorerAndP14(unittest.TestCase):
    def test_p14_exact_macro_f1_with_abstain(self) -> None:
        """Exact verification of v1.3.1 p.14 example:
        gold = [valid, invalid, invalid], pred = [valid, valid, abstain]
        -> F1_valid = 2/3, F1_invalid = 0, Macro-F1 = 1/3.
        """
        task = make_p16_task()
        valid_exec = execute(task, ["right", "right"]).to_dict()
        inv_exec = execute(task, ["down", "right"]).to_dict()

        manifest = [
            {"sample_id": "v1", "candidate_actions": ["right", "right"]},
            {"sample_id": "v2", "candidate_actions": ["down", "right"]},
            {"sample_id": "v3", "candidate_actions": ["down", "right"]},
        ]
        targets = {
            "v1": {"shortest_length": 2, "gold_execution": valid_exec},
            "v2": {"shortest_length": 2, "gold_execution": inv_exec},
            "v3": {"shortest_length": 2, "gold_execution": inv_exec},
        }
        preds = [
            {"sample_id": "v1", "status": "ok", "raw_text": "valid"},
            {"sample_id": "v2", "status": "ok", "raw_text": "valid"},
            {"sample_id": "v3", "status": "ok", "raw_text": "invalid | step=0 | reason=collision"},
        ]

        res = score_verification(manifest, preds, targets)
        self.assertTrue(math.isclose(res["per_class"]["valid"]["f1"], 2.0 / 3.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(res["per_class"]["invalid"]["f1"], 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(res["macro_f1"], 1.0 / 3.0, abs_tol=1e-12))
        self.assertEqual(res["confusion_2x3"]["invalid"]["abstain"], 1)
        self.assertEqual(res["n_parse_error"], 1)
        self.assertEqual(res["localization_accuracy"], 0.0)
        # Single-class gold reason subgroup MUST NOT report binary macro_f1
        self.assertIsNone(res["by_gold_reason"]["collision"]["macro_f1"])

    def test_stcot_option_a_vs_option_b_sensitivity(self) -> None:
        task = make_p16_task()
        valid_exec = execute(task, ["right", "right"]).to_dict()
        inv_exec = execute(task, ["down", "right"]).to_dict()
        th = "t" * 64
        task_lookup = {th: task}

        manifest = [
            {"sample_id": "c1", "task_hash": th, "candidate_actions": ["right", "right"]},
            {"sample_id": "c2", "task_hash": th, "candidate_actions": ["down", "right"]},
        ]
        targets = {
            "c1": {"shortest_length": 2, "gold_execution": valid_exec},
            "c2": {"shortest_length": 2, "gold_execution": inv_exec},
        }
        # c2 has wrong direction in left trace (0:0,0 1:0,1!) but correct right-hand verdict!
        preds = [
            {"sample_id": "c1", "status": "ok", "raw_text": "0:0,0 1:0,1 2:0,2=G || valid"},
            {
                "sample_id": "c2",
                "status": "ok",
                "raw_text": "0:0,0 1:0,1! || invalid | step=1 | reason=collision",
            },
        ]
        res = score_verification(manifest, preds, targets, cot_style="indexed", task_lookup=task_lookup)
        # Option A: both verdicts parse & match -> Macro-F1 = 1.0
        self.assertEqual(res["macro_f1"], 1.0)
        # Option B: c2 fails Gate 5 direction consistency -> strict_cot_macro_f1 = 0.5 (F1_valid=1, F1_invalid=0)
        self.assertEqual(res["stcot_diagnostics"]["strict_cot_macro_f1"], 0.5)
        self.assertEqual(res["stcot_diagnostics"]["s_plus_usable_coord_rate"], 0.0)

    def test_advisor_acceptance_group2_feasibility_and_70_60_denominators(self) -> None:
        """Advisor Model Acceptance Test Group 2:
        - Normal empty route on start!=goal -> feasible=True, success=False.
        - Missing / error final output -> feasible=False, success=False, sample STAYS in N.
        - Zero successes -> optimality_success is None (never 0.0 or 1.0).
        - Controlled Repair SR asserts denominator=70; End-to-End SR asserts denominator=60.
        """
        task = make_p16_task()
        th = "a" * 64
        task_lookup = {th: task}
        inv_exec = execute(task, ["down", "right"]).to_dict()

        # 1. Explicit Feasibility vs Missing Output check
        m_small = [
            {"sample_id": "s_empty", "task_hash": th},
            {"sample_id": "s_missing", "task_hash": th},
            {"sample_id": "s_err", "task_hash": th},
        ]
        t_small = {
            "s_empty": {"shortest_length": 2, "gold_execution": None},
            "s_missing": {"shortest_length": 2, "gold_execution": None},
            "s_err": {"shortest_length": 2, "gold_execution": None},
        }
        p_small = [
            # Normal empty string output -> final_actions=[] -> feasible=True, valid=False!
            {"sample_id": "s_empty", "status": "ok", "final_actions": []},
            # s_missing intentionally omitted -> synthesized inference_error!
            # s_err has status='error' -> inference_error!
            {"sample_id": "s_err", "status": "error", "final_actions": None},
        ]
        r_small = score_routes(m_small, p_small, t_small, task_lookup=task_lookup)
        self.assertEqual(r_small["n_total"], 3)
        self.assertEqual(r_small["n_missing"], 1)
        self.assertEqual(r_small["n_inference_error"], 2)
        self.assertEqual(r_small["n_feasible"], 1)
        self.assertEqual(r_small["n_success"], 0)
        self.assertTrue(math.isclose(r_small["feasibility"], 1.0 / 3.0))
        self.assertEqual(r_small["success_rate"], 0.0)
        self.assertIsNone(r_small["optimality_success"])

        # 2. Controlled Repair denominator = 70 assertion
        m_70 = [
            {"sample_id": f"rep_{i:03d}", "task_hash": th, "candidate_actions": ["down", "right"]}
            for i in range(70)
        ]
        t_70 = {
            rec["sample_id"]: {"shortest_length": 2, "gold_execution": inv_exec} for rec in m_70
        }
        p_70 = [
            {
                "sample_id": m_70[i]["sample_id"],
                "status": "ok",
                "final_actions": ["right", "right"] if i < 35 else [],
                "coords_fallback": (i >= 60),
            }
            for i in range(70)
        ]
        rep_score = score_controlled_repair(
            m_70, p_70, t_70, task_lookup=task_lookup, expected_denominator=70
        )
        self.assertEqual(rep_score["n_total"], 70)
        self.assertTrue(math.isclose(rep_score["repair_success_rate"], 35 / 70))
        self.assertEqual(rep_score["feasibility"], 1.0)
        self.assertEqual(rep_score["s_plus_fallback_count"], 10)
        self.assertEqual(rep_score["s_plus_fallback_repair_sr"], 0.0)

        # Wrong denominator (69 instead of 70) must raise ScoringError
        with self.assertRaises(ScoringError):
            score_controlled_repair(m_70[:69], p_70[:69], t_70, task_lookup=task_lookup, expected_denominator=70)

        # 3. End-to-End denominator = 60 assertion
        m_60 = [{"sample_id": f"gen_{i:03d}", "task_hash": th} for i in range(60)]
        t_60 = {rec["sample_id"]: {"shortest_length": 2, "gold_execution": None} for rec in m_60}
        p_60 = [
            {
                "sample_id": m_60[i]["sample_id"],
                "status": "ok",
                "final_actions": ["right", "right"] if i < 42 else ["right"],
            }
            for i in range(60)
        ]
        init_execs = {
            m_60[i]["sample_id"]: (
                execute(task, ["right", "right"]).to_dict() if i < 30 else inv_exec
            )
            for i in range(60)
        }
        e2e_score = score_end_to_end(
            m_60,
            p_60,
            t_60,
            initial_executions_by_id=init_execs,
            task_lookup=task_lookup,
            expected_denominator=60,
        )
        self.assertEqual(e2e_score["n_total"], 60)
        self.assertTrue(math.isclose(e2e_score["end_to_end_success"], 42 / 60))
        self.assertTrue(
            math.isclose(e2e_score["auxiliary"]["recovery_rate_given_init_invalid"], 12 / 30)
        )
        self.assertEqual(e2e_score["auxiliary"]["regression_rate_given_init_valid"], 0.0)

        # Wrong denominator (59 instead of 60) must raise ScoringError
        with self.assertRaises(ScoringError):
            score_end_to_end(m_60[:59], p_60[:59], t_60, task_lookup=task_lookup, expected_denominator=60)

        # Duplicate and extra sample_id must raise ScoringError
        with self.assertRaises(ScoringError):
            score_routes(m_small, [p_small[0], p_small[0]], t_small, task_lookup=task_lookup)
        with self.assertRaises(ScoringError):
            score_routes(
                m_small,
                p_small + [{"sample_id": "extra_id", "status": "ok", "final_actions": []}],
                t_small,
                task_lookup=task_lookup,
            )

    def test_k1_to_k2_transition_identity_and_e_zero_regression_invariant(self) -> None:
        r1 = {"a": True, "b": False, "c": False, "d": True}
        r2_e_ok = {"a": True, "b": True, "c": False, "d": True}
        tr_e = compute_k1_to_k2_transitions(r1, r2_e_ok, condition="E+")
        self.assertEqual(tr_e["n_rescued"], 1)
        self.assertEqual(tr_e["n_regressed"], 0)
        self.assertTrue(math.isclose(tr_e["delta_sr"], 0.25))

        # E condition regressing a valid Round-1 route MUST raise ContractError
        r2_regressed = {"a": False, "b": True, "c": False, "d": True}
        with self.assertRaises(ContractError):
            compute_k1_to_k2_transitions(r1, r2_regressed, condition="E+")

        # S condition regressing a valid Round-1 route is allowed & accounted honestly
        tr_s = compute_k1_to_k2_transitions(r1, r2_regressed, condition="S+")
        self.assertEqual((tr_s["n_rescued"], tr_s["n_regressed"]), (1, 1))
        self.assertTrue(math.isclose(tr_s["delta_sr"], 0.0))

    def test_paired_cluster_bootstrap_and_case_traces_and_ledger(self) -> None:
        a = {f"id_{i}": 1.0 if i < 15 else 0.0 for i in range(20)}
        b = {f"id_{i}": 1.0 if i < 5 else 0.0 for i in range(20)}
        envs = {f"id_{i}": f"env_{i % 10:02d}" for i in range(20)}
        ci1 = paired_cluster_bootstrap_ci(a, b, envs, n_resamples=500, base_seed=405106)
        ci2 = paired_cluster_bootstrap_ci(a, b, envs, n_resamples=500, base_seed=405106)
        self.assertEqual(ci1, ci2)
        self.assertTrue(math.isclose(ci1["point_diff"], 0.5))
        self.assertLessEqual(ci1["ci_low"], ci1["point_diff"])
        self.assertGreaterEqual(ci1["ci_high"], ci1["point_diff"])
        self.assertEqual(ci1["n_clusters"], 10)

        # Case trace tagging & deterministic top-k selection
        task = make_p16_task()
        in_exec = execute(task, ["down", "right"])
        out_nonopt = execute(task, ["right", "left", "right", "right"])
        tags = tag_case_trace(
            input_exec=in_exec,
            final_exec=out_nonopt,
            shortest_length=2,
            verdict_parsed=parse_cot_verdict(
                "0:0,0 1:0,1 2:0,2=G || valid", 2, style="indexed"
            ),
            final_action_count=4,
        )
        self.assertIn("false_accept", tags)
        self.assertIn("repair_nonoptimal", tags)

        selected = select_deterministic_case_examples(
            [
                {"sample_id": "s_003", "tags": ["false_accept"]},
                {"sample_id": "s_001", "tags": ["false_accept"]},
                {"sample_id": "s_002", "tags": ["false_accept"]},
            ],
            k=2,
        )
        self.assertEqual(selected["false_accept"], ["s_001", "s_002"])

        # CostLedger dual accounting (actual vs standalone equivalent)
        ledger = CostLedger()
        ledger.add(
            CostRecord(
                call_id="c1",
                device_bucket="gpu_4060ti_formal",
                phase="infer",
                condition="G",
                sample_id="s1",
                cache_hit=False,
                input_tokens=100,
                output_tokens=10,
                wall_ms=50.0,
                model_calls=1,
                peak_vram_allocated_mb=1200.0,
                peak_vram_reserved_mb=1600.0,
            )
        )
        ledger.add(
            CostRecord(
                call_id="c2",
                device_bucket="gpu_4060ti_formal",
                phase="infer",
                condition="E+",
                sample_id="s1",
                shared_source_condition="G",
                cache_hit=True,
                input_tokens=100,
                output_tokens=10,
                wall_ms=50.0,
                model_calls=1,
            )
        )
        ledger.add(
            CostRecord(
                call_id="c3",
                device_bucket="gpu_4060ti_formal",
                phase="infer",
                condition="E+",
                sample_id="s1",
                cache_hit=False,
                input_tokens=140,
                output_tokens=12,
                wall_ms=60.0,
                model_calls=1,
                executor_calls_online=1,
            )
        )
        summary = ledger.summarize()
        e_sum = summary["by_condition"]["E+"]
        self.assertEqual(e_sum["actual_spend"]["model_calls"], 1)
        self.assertEqual(e_sum["standalone_equivalent_spend"]["model_calls"], 2)
        self.assertEqual(e_sum["actual_spend"]["wall_ms"], 60.0)
        self.assertEqual(e_sum["standalone_equivalent_spend"]["wall_ms"], 110.0)
        self.assertEqual(e_sum["actual_spend"]["executor_calls_online"], 1)
        self.assertEqual(e_sum["actual_spend"]["executor_calls_offline"], 0)


if __name__ == "__main__":
    unittest.main()
