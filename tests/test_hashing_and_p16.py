"""Unit tests for canonical hashing, B7 sub-seeds, and v1.3.1 p.16 exact contract example."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    DatasetError,
    TaskView,
    build_executor_feedback,
    canon,
    compute_candidate_id,
    compute_env_hash,
    compute_task_hash,
    derive_seed,
    execute,
    format_verdict,
    is_optimal_route,
    shortest_path,
)


def make_p16_task() -> TaskView:
    """Reference 6x6 map from v1.3.1 p.16: start=[0,0], goal=[0,2], sole obstacle=[1,0]."""
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestHashingAndP16(unittest.TestCase):
    def test_p16_exact_three_sha256_hashes(self) -> None:
        task = make_p16_task()
        env_hash = compute_env_hash(task.height, task.width, task.cells)
        task_hash = compute_task_hash(env_hash, task.start, task.goal)
        cand_id = compute_candidate_id(task_hash, ["down", "right"])

        self.assertEqual(
            env_hash,
            "82b051bb06750419007c1279414278548967ef7e1fc7b6ae83646d6f980a3e17",
        )
        self.assertEqual(
            task_hash,
            "788d3c10fe36afa390c3f1e7a00fbf41a97c2de71ee290cbec7cac50a052426b",
        )
        self.assertEqual(
            cand_id,
            "c6ca2985f781ba7da08c52f28c427b3b7ea2f7f5dce7ca85a27893c9b58d1b00",
        )

    def test_p16_execution_and_feedback_formats(self) -> None:
        task = make_p16_task()
        ref = shortest_path(task)
        self.assertEqual(ref, ["right", "right"])

        res = execute(task, ["down", "right"])
        self.assertFalse(res.valid)
        self.assertFalse(res.feasible)
        self.assertEqual(res.step, 1)
        self.assertEqual(res.reason, "collision")
        self.assertEqual(res.completed_steps, 0)
        self.assertEqual(res.last_safe_position, (0, 0))
        self.assertEqual(res.failed_action, "down")
        self.assertEqual(res.attempted_position, (1, 0))
        self.assertEqual(res.trace, ((0, 0),))
        self.assertEqual(
            format_verdict(res.valid, res.step, res.reason),
            "invalid | step=1 | reason=collision",
        )

        fb_basic = build_executor_feedback(res, "basic")
        fb_minus = build_executor_feedback(res, "minus")
        fb_state = build_executor_feedback(res, "state")
        fb_null = build_executor_feedback(res, "state_null")

        self.assertEqual(fb_basic.text, "invalid | step=1 | reason=collision")
        self.assertEqual(
            fb_minus.text, "invalid | step=1 | reason=collision | failed_action=down"
        )
        self.assertEqual(
            fb_state.text,
            "invalid | step=1 | reason=collision | failed_action=down"
            " | last_safe_position=[0,0] | attempted_position=[1,0]",
        )
        self.assertEqual(
            fb_null.text,
            "invalid | step=1 | reason=collision | failed_action=down"
            " | last_safe_position=null | attempted_position=null",
        )

        # Repair outcomes mentioned on p.16
        repaired_good = execute(task, ["right", "right"])
        self.assertTrue(repaired_good.valid)
        self.assertTrue(repaired_good.feasible)
        self.assertIsNone(repaired_good.step)
        self.assertIsNone(repaired_good.reason)
        self.assertTrue(is_optimal_route(repaired_good, 2, len(ref)))

        repaired_short = execute(task, ["right"])
        self.assertFalse(repaired_short.valid)
        self.assertTrue(repaired_short.feasible)
        self.assertEqual(repaired_short.step, 2)
        self.assertEqual(repaired_short.reason, "goal_not_reached")
        self.assertIsNone(is_optimal_route(repaired_short, 1, len(ref)))

    def test_strict_type_rejections_and_b7_seed(self) -> None:
        # Reject floats and NaN/Inf in canon()
        with self.assertRaises(ContractError):
            canon({"x": 1.0})
        with self.assertRaises(ContractError):
            canon({"x": math.nan})

        # Reject bool masquerading as int in cells/coords/seeds
        bad_cells = [[False] * 6 for _ in range(6)]
        with self.assertRaises(DatasetError):
            compute_env_hash(6, 6, bad_cells)
        env_hash = compute_env_hash(6, 6, [[0] * 6 for _ in range(6)])
        with self.assertRaises(DatasetError):
            compute_task_hash(env_hash, [True, 0], [0, 2])
        with self.assertRaises(ContractError):
            derive_seed(True, "split_assign", "k")  # type: ignore[arg-type]

        # Determinism of B7 derive_seed
        s1 = derive_seed(405106, "split_assign", "all_envs")
        s2 = derive_seed(405106, "split_assign", "all_envs")
        s3 = derive_seed(405106, "bin_assign", "all_envs")
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)


if __name__ == "__main__":
    unittest.main()
