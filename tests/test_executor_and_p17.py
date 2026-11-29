"""Unit tests covering all 13 execution cases on v1.3.1 p.17, BFS determinism, and DatasetError guards."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    DatasetError,
    TaskView,
    execute,
    is_optimal_route,
    parse_plan,
    shortest_path,
)


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestExecutorAndP17(unittest.TestCase):
    def test_all_13_p17_execution_cases(self) -> None:
        task = make_p16_task()
        L_star = len(shortest_path(task) or [])
        self.assertEqual(L_star, 2)

        # 1. right right -> valid & optimal
        r1 = execute(task, ["right", "right"])
        self.assertTrue(r1.valid and r1.feasible)
        self.assertTrue(is_optimal_route(r1, 2, L_star))
        self.assertEqual(r1.trace, ((0, 0), (0, 1), (0, 2)))

        # 2. right left right right -> valid & non-optimal
        r2 = execute(task, ["right", "left", "right", "right"])
        self.assertTrue(r2.valid and r2.feasible)
        self.assertFalse(is_optimal_route(r2, 4, L_star))

        # 3. down jump -> collision@1 (later jump does NOT override first error)
        r3 = execute(task, ["down", "jump"])
        self.assertFalse(r3.valid)
        self.assertFalse(r3.feasible)
        self.assertEqual((r3.step, r3.reason), (1, "collision"))
        self.assertEqual(r3.attempted_position, (1, 0))
        self.assertEqual(r3.completed_steps, 0)

        # 4. up jump -> out_of_bounds@1 with negative row coordinate
        r4 = execute(task, ["up", "jump"])
        self.assertFalse(r4.valid)
        self.assertFalse(r4.feasible)
        self.assertEqual((r4.step, r4.reason), (1, "out_of_bounds"))
        self.assertEqual(r4.attempted_position, (-1, 0))
        self.assertEqual(r4.last_safe_position, (0, 0))

        # 5. jump right right -> illegal_action@1
        r5 = execute(task, ["jump", "right", "right"])
        self.assertFalse(r5.valid)
        self.assertFalse(r5.feasible)
        self.assertEqual((r5.step, r5.reason), (1, "illegal_action"))
        self.assertEqual(r5.failed_action, "jump")
        self.assertIsNone(r5.attempted_position)

        # 6. empty route -> feasible=True, valid=False, goal_not_reached@1 (END=L+1)
        r6 = execute(task, [])
        self.assertFalse(r6.valid)
        self.assertTrue(r6.feasible)
        self.assertEqual((r6.step, r6.reason), (1, "goal_not_reached"))
        self.assertEqual(r6.failed_action, "END")
        self.assertIsNone(r6.attempted_position)
        self.assertEqual(r6.trace, ((0, 0),))

        # 7. right -> feasible=True, valid=False, goal_not_reached@2
        r7 = execute(task, ["right"])
        self.assertFalse(r7.valid)
        self.assertTrue(r7.feasible)
        self.assertEqual((r7.step, r7.reason), (2, "goal_not_reached"))
        self.assertEqual(r7.completed_steps, 1)
        self.assertEqual(r7.last_safe_position, (0, 1))

        # 8. right right left -> reaches goal then leaves -> goal_not_reached@4
        r8 = execute(task, ["right", "right", "left"])
        self.assertFalse(r8.valid)
        self.assertTrue(r8.feasible)
        self.assertEqual((r8.step, r8.reason), (4, "goal_not_reached"))
        self.assertEqual(r8.last_safe_position, (0, 1))

        # 9. right right left right -> leaves goal then returns -> valid
        r9 = execute(task, ["right", "right", "left", "right"])
        self.assertTrue(r9.valid and r9.feasible)
        self.assertFalse(is_optimal_route(r9, 4, L_star))

        # 10. right right left left down -> reaches goal then collides -> collision@5
        r10 = execute(task, ["right", "right", "left", "left", "down"])
        self.assertFalse(r10.valid)
        self.assertFalse(r10.feasible)
        self.assertEqual((r10.step, r10.reason), (5, "collision"))
        self.assertEqual(r10.completed_steps, 4)
        self.assertEqual(r10.last_safe_position, (0, 0))
        self.assertEqual(r10.attempted_position, (1, 0))

        # 11. rightright -> illegal_action@1 (never split concatenated tokens)
        toks11 = parse_plan("rightright")
        self.assertEqual(toks11, ["rightright"])
        r11 = execute(task, toks11)
        self.assertEqual((r11.step, r11.reason, r11.failed_action), (1, "illegal_action", "rightright"))

        # 12. right, right -> illegal_action@1 (never strip punctuation)
        toks12 = parse_plan("right, right")
        self.assertEqual(toks12, ["right,", "right"])
        r12 = execute(task, toks12)
        self.assertEqual((r12.step, r12.reason, r12.failed_action), (1, "illegal_action", "right,"))

        # 13. start == goal with empty route -> valid in general executor
        same_sg = TaskView.from_raw(6, 6, task.cells, [0, 0], [0, 0])
        r13 = execute(same_sg, [])
        self.assertTrue(r13.valid and r13.feasible)
        self.assertIsNone(r13.step)
        self.assertEqual(r13.completed_steps, 0)
        self.assertEqual(r13.trace, ((0, 0),))
        self.assertEqual(shortest_path(same_sg), [])

    def test_multiple_equal_shortest_paths_and_bfs_order(self) -> None:
        # Empty 6x6 from [0,0] to [2,2]: many equal-length shortest paths of length 4.
        # Fixed BFS order ('up','down','left','right') must expand 'down' before 'right'.
        cells = [[0] * 6 for _ in range(6)]
        task = TaskView.from_raw(6, 6, cells, [0, 0], [2, 2])
        ref = shortest_path(task)
        self.assertEqual(ref, ["down", "down", "right", "right"])

        alt_optimal = ["right", "down", "right", "down"]
        res_alt = execute(task, alt_optimal)
        self.assertTrue(res_alt.valid)
        self.assertTrue(is_optimal_route(res_alt, len(alt_optimal), len(ref)))

    def test_dataset_errors_on_illegal_task_or_actions(self) -> None:
        cells = [[0] * 6 for _ in range(6)]
        cells[1][0] = 1
        # Start on obstacle
        with self.assertRaises(DatasetError):
            execute(TaskView.from_raw(6, 6, cells, [1, 0], [0, 2]), [])
        # Goal out of bounds
        with self.assertRaises(DatasetError):
            execute(TaskView.from_raw(6, 6, cells, [0, 0], [6, 0]), [])
        # String passed as actions sequence
        with self.assertRaises(DatasetError):
            execute(make_p16_task(), "right right")  # type: ignore[arg-type]
        # Empty token inside actions
        with self.assertRaises(DatasetError):
            execute(make_p16_task(), ["right", ""])
        # Non-string in parse_plan
        with self.assertRaises(DatasetError):
            parse_plan(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
