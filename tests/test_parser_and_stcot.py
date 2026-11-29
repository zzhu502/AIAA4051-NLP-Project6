"""Unit tests for v1.3.1 p.17 parsing cases, B6 priority, ST-CoT dual formats,
5-gate S+ self-consistency (direction & public-start counterexamples), NoExecutorGuard,
and 15% deterministic coord-null masking (210/1,400).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    TaskView,
    VALID_REASONS,
    assert_feedback_whitelist,
    check_trace_exact_match,
    execute,
    extract_self_feedback,
    forbid_online_executor,
    format_stcot_target,
    parse_cot_verdict,
    parse_verdict,
    select_coord_null_sample_ids,
)


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestParserAndStCot(unittest.TestCase):
    def test_all_7_p17_parsing_cases_and_b6_priority(self) -> None:
        # 1. valid
        p1 = parse_verdict("  valid  ", candidate_length=2)
        self.assertTrue(p1.parse_ok and p1.valid is True)
        self.assertIsNone(p1.step)
        self.assertIsNone(p1.reason)

        # 2. invalid | step=1 | reason=collision (with flexible spaces around | and =)
        p2 = parse_verdict("invalid|step = 1 |  reason = collision", candidate_length=2)
        self.assertTrue(p2.parse_ok and p2.valid is False)
        self.assertEqual((p2.step, p2.reason), (1, "collision"))

        # 3. invalid | step=3 | reason=goal_not_reached for L=2
        p3 = parse_verdict("invalid | step=3 | reason=goal_not_reached", candidate_length=2)
        self.assertTrue(p3.parse_ok and p3.valid is False)
        self.assertEqual((p3.step, p3.reason), (3, "goal_not_reached"))

        # 4. step=0 -> syntax
        p4 = parse_verdict("invalid | step=0 | reason=collision", candidate_length=2)
        self.assertFalse(p4.parse_ok)
        self.assertEqual(p4.parse_error_code, "syntax")

        # 5. step=3 for action error when L=2 -> step_range
        p5 = parse_verdict("invalid | step=3 | reason=collision", candidate_length=2)
        self.assertFalse(p5.parse_ok)
        self.assertEqual(p5.parse_error_code, "step_range")

        # 6. duplicate step / extra explanation / uppercase / wrong key order -> syntax
        for bad in (
            "invalid | step=1 | step=1 | reason=collision",
            "valid because it reaches the goal",
            "VALID",
            "invalid | reason=collision | step=1",
            "invalid | step=01 | reason=collision",
            "invalid | step=END | reason=goal_not_reached",
        ):
            res = parse_verdict(bad, candidate_length=2)
            self.assertFalse(res.parse_ok, msg=f"Should fail: {bad}")
            self.assertEqual(res.parse_error_code, "syntax", msg=f"Wrong code for: {bad}")

        # 7. old aliases -> unknown_reason
        for alias in ("obstacle_collision", "invalid_action_token"):
            res = parse_verdict(f"invalid | step=1 | reason={alias}", candidate_length=2)
            self.assertFalse(res.parse_ok)
            self.assertEqual(res.parse_error_code, "unknown_reason")

        # B6 strict priority: syntax > unknown_reason > step_range
        b6_1 = parse_verdict("invalid | step=0 | reason=obstacle_collision", candidate_length=2)
        self.assertEqual(b6_1.parse_error_code, "syntax")
        b6_2 = parse_verdict("invalid | step=99 | reason=obstacle_collision", candidate_length=2)
        self.assertEqual(b6_2.parse_error_code, "unknown_reason")
        b6_3 = parse_verdict("invalid | step=2 | reason=goal_not_reached", candidate_length=2)
        self.assertEqual(b6_3.parse_error_code, "step_range")

        # L=0 boundary
        self.assertEqual(
            parse_verdict("invalid | step=1 | reason=collision", 0).parse_error_code,
            "step_range",
        )
        self.assertTrue(
            parse_verdict("invalid | step=1 | reason=goal_not_reached", 0).parse_ok
        )

    def test_stcot_dual_formats_all_five_outcomes(self) -> None:
        task = make_p16_task()
        cases = [
            (["right", "right"], "0:0,0 1:0,1 2:0,2=G || valid", "0,0 0,1 0,2=G || valid"),
            (
                ["down", "right"],
                "0:0,0 1:1,0! || invalid | step=1 | reason=collision",
                "0,0 1,0! || invalid | step=1 | reason=collision",
            ),
            (
                ["up", "right"],
                "0:0,0 1:-1,0! || invalid | step=1 | reason=out_of_bounds",
                "0,0 -1,0! || invalid | step=1 | reason=out_of_bounds",
            ),
            (
                ["right", "jump"],
                "0:0,0 1:0,1 2:? || invalid | step=2 | reason=illegal_action",
                "0,0 0,1 ? || invalid | step=2 | reason=illegal_action",
            ),
            (
                ["right"],
                "0:0,0 1:0,1 2:END! || invalid | step=2 | reason=goal_not_reached",
                "0,0 0,1 END! || invalid | step=2 | reason=goal_not_reached",
            ),
            (
                [],
                "0:0,0 1:END! || invalid | step=1 | reason=goal_not_reached",
                "0,0 END! || invalid | step=1 | reason=goal_not_reached",
            ),
        ]

        for actions, exp_indexed, exp_compact in cases:
            gold = execute(task, actions)
            got_idx = format_stcot_target(gold, style="indexed")
            got_cmp = format_stcot_target(gold, style="compact")
            self.assertEqual(got_idx, exp_indexed)
            self.assertEqual(got_cmp, exp_compact)

            for style, text in (("indexed", got_idx), ("compact", got_cmp)):
                parsed = parse_cot_verdict(
                    text,
                    len(actions),
                    style=style,
                    public_start=task.start,
                    candidate_actions=actions,
                )
                self.assertTrue(parsed.parse_ok, msg=f"Failed Option A: {text}")
                self.assertTrue(parsed.trace_verdict_consistent, msg=f"Inconsistent: {text}")
                self.assertTrue(parsed.strict_parse_ok, msg=f"Failed Option B: {text}")
                self.assertTrue(check_trace_exact_match(parsed, gold))

    def test_s_plus_direction_public_start_diagonal_counterexamples_and_zero_leakage(self) -> None:
        """Advisor Model Acceptance Test Group 1:
        - Direction counterexample: first action is `down`, model writes `0:0,0 1:0,1!`
          (passes naive 4-adjacency, MUST fail Gate 5 and fall back to dual null coords).
        - Diagonal counterexample: `[0,1] -> [1,0]` MUST fail Gate 5.
        - Public start mismatch: `0:0,1 1:1,1!` when start is `[0,0]` MUST fail Gate 4.
        - Right-side parse failure -> abstain (ContractError if repair feedback requested).
        - Executed inside `forbid_online_executor()` proving 0 online executor leakage.
        """
        public_start = (0, 0)
        cand_down_right = ["down", "right"]

        with forbid_online_executor("S+ verification must never touch executor"):
            # 1. Confirm the guard itself works if anyone tries calling execute()
            with self.assertRaises(ContractError):
                execute(make_p16_task(), cand_down_right)

            # 2. Direction counterexample (down -> 0:0,0 1:0,1!)
            wrong_dir_raw = "0:0,0 1:0,1! || invalid | step=1 | reason=collision"
            p_dir = parse_cot_verdict(
                wrong_dir_raw,
                len(cand_down_right),
                style="indexed",
                public_start=public_start,
                candidate_actions=cand_down_right,
            )
            self.assertTrue(p_dir.parse_ok)  # Option A: right-hand verdict is valid
            self.assertTrue(p_dir.trace.trace_parse_ok)
            self.assertFalse(p_dir.trace_verdict_consistent)
            self.assertEqual(p_dir.consistency_error, "action_direction_mismatch")
            self.assertFalse(p_dir.strict_parse_ok)  # Option B treats as abstain

            fb_dir = extract_self_feedback(p_dir, cand_down_right, format_name="state")
            self.assertEqual(fb_dir.origin, "self")
            self.assertEqual(fb_dir.format, "state_null")
            self.assertFalse(fb_dir.coords_usable)
            self.assertIsNone(fb_dir.last_safe_position)
            self.assertIsNone(fb_dir.attempted_position)
            self.assertEqual(
                fb_dir.text,
                "invalid | step=1 | reason=collision | failed_action=down"
                " | last_safe_position=null | attempted_position=null",
            )

            # 3. Diagonal jump counterexample (0:0,0 1:0,1 2:1,0!)
            diag_raw = "0:0,0 1:0,1 2:1,0! || invalid | step=2 | reason=collision"
            p_diag = parse_cot_verdict(
                diag_raw,
                2,
                style="indexed",
                public_start=public_start,
                candidate_actions=["right", "down"],
            )
            self.assertTrue(p_diag.parse_ok)
            self.assertFalse(p_diag.trace_verdict_consistent)
            self.assertEqual(p_diag.consistency_error, "non_adjacent_transition")
            fb_diag = extract_self_feedback(p_diag, ["right", "down"], format_name="state")
            self.assertFalse(fb_diag.coords_usable)
            self.assertIsNone(fb_diag.last_safe_position)
            self.assertIsNone(fb_diag.attempted_position)

            # 4. Public-start mismatch counterexample
            bad_start_raw = "0:0,1 1:1,1! || invalid | step=1 | reason=collision"
            p_start = parse_cot_verdict(
                bad_start_raw,
                len(cand_down_right),
                style="indexed",
                public_start=public_start,
                candidate_actions=cand_down_right,
            )
            self.assertTrue(p_start.parse_ok)
            self.assertFalse(p_start.trace_verdict_consistent)
            self.assertEqual(p_start.consistency_error, "start_coord_mismatch")

            # 5. Honest self-consistent S+ trace extracts exact self-predicted coords
            good_raw = "0:0,0 1:1,0! || invalid | step=1 | reason=collision"
            p_good = parse_cot_verdict(
                good_raw,
                len(cand_down_right),
                style="indexed",
                public_start=public_start,
                candidate_actions=cand_down_right,
            )
            self.assertTrue(p_good.strict_parse_ok)
            fb_good = extract_self_feedback(p_good, cand_down_right, format_name="state")
            self.assertTrue(fb_good.coords_usable)
            self.assertEqual(fb_good.last_safe_position, (0, 0))
            self.assertEqual(fb_good.attempted_position, (1, 0))
            self.assertEqual(
                fb_good.text,
                "invalid | step=1 | reason=collision | failed_action=down"
                " | last_safe_position=[0,0] | attempted_position=[1,0]",
            )

            # 6. Right-side parse failure -> abstain, cannot trigger self-repair feedback
            bad_right = "0:0,0 1:1,0! || invalid | step=9 | reason=collision"
            p_bad_r = parse_cot_verdict(
                bad_right,
                len(cand_down_right),
                style="indexed",
                public_start=public_start,
                candidate_actions=cand_down_right,
            )
            self.assertFalse(p_bad_r.parse_ok)
            self.assertEqual(p_bad_r.parse_error_code, "step_range")
            with self.assertRaises(ContractError):
                extract_self_feedback(p_bad_r, cand_down_right, format_name="state")

            # 7. Missing or duplicate '||' delimiter -> syntax abstain
            for bad_delim in (
                "invalid | step=1 | reason=collision",
                "0:0,0 || 1:1,0! || invalid | step=1 | reason=collision",
            ):
                pd = parse_cot_verdict(bad_delim, 2, style="indexed")
                self.assertFalse(pd.parse_ok)
                self.assertEqual(pd.parse_error_code, "syntax")

            # 8. Compact style ALSO catches direction mismatch & public-start mismatch
            p_cmp_dir = parse_cot_verdict(
                "0,0 0,1! || invalid | step=1 | reason=collision",
                len(cand_down_right),
                style="compact",
                public_start=public_start,
                candidate_actions=cand_down_right,
            )
            self.assertTrue(p_cmp_dir.parse_ok)
            self.assertFalse(p_cmp_dir.trace_verdict_consistent)
            self.assertEqual(p_cmp_dir.consistency_error, "action_direction_mismatch")
            fb_cmp_dir = extract_self_feedback(p_cmp_dir, cand_down_right, format_name="state")
            self.assertFalse(fb_cmp_dir.coords_usable)
            self.assertEqual(fb_cmp_dir.format, "state_null")

            # 9. Removing all private ground-truth fields reproduces byte-for-byte identical S+ output
            full_sample = {
                "sample_id": "s_test",
                "start": [0, 0],
                "candidate_actions": ["down", "right"],
                "gold_execution": {"valid": False, "step": 1, "reason": "collision"},
                "reference_actions": ["right", "right"],
                "shortest_length": 2,
                "candidate_kind": "single_error",
            }
            public_only = {
                "sample_id": full_sample["sample_id"],
                "start": full_sample["start"],
                "candidate_actions": full_sample["candidate_actions"],
            }
            fb_with_priv = extract_self_feedback(
                parse_cot_verdict(
                    good_raw,
                    len(full_sample["candidate_actions"]),
                    style="indexed",
                    public_start=full_sample["start"],
                    candidate_actions=full_sample["candidate_actions"],
                ),
                full_sample["candidate_actions"],
                format_name="state",
            )
            fb_public_only = extract_self_feedback(
                parse_cot_verdict(
                    good_raw,
                    len(public_only["candidate_actions"]),
                    style="indexed",
                    public_start=public_only["start"],
                    candidate_actions=public_only["candidate_actions"],
                ),
                public_only["candidate_actions"],
                format_name="state",
            )
            self.assertEqual(fb_with_priv, fb_public_only)

    def test_feedback_whitelist_blocks_oracle_fields(self) -> None:
        assert_feedback_whitelist({"step": 1, "reason": "collision"})
        with self.assertRaises(ContractError):
            assert_feedback_whitelist({"step": 1, "reference_actions": ["right"]})

    def test_deterministic_15_percent_coord_null_mask_210_of_1400(self) -> None:
        reason_by_id = {}
        seq = 1
        for reason in VALID_REASONS:
            for _ in range(350):
                reason_by_id[f"p6v22_train_repair_{seq:05d}"] = reason
                seq += 1

        masked_1 = select_coord_null_sample_ids(reason_by_id, ratio=0.15, base_seed=405106)
        masked_2 = select_coord_null_sample_ids(reason_by_id, ratio=0.15, base_seed=405106)
        self.assertEqual(masked_1, masked_2)
        self.assertEqual(len(masked_1), 210)

        counts = {r: 0 for r in VALID_REASONS}
        for sid in masked_1:
            counts[reason_by_id[sid]] += 1
        self.assertEqual(
            [counts[r] for r in VALID_REASONS],
            [53, 53, 52, 52],
        )


if __name__ == "__main__":
    unittest.main()
