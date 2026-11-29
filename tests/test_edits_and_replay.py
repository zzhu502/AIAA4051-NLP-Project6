"""Unit tests for valid non-optimal round_trip, B2 canonicalization, and single/double edit replay."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    EditOp,
    TaskView,
    build_round_trip,
    canonicalize_edit,
    execute,
    get_double_edit_types,
    propose_double_error,
    propose_single_error,
    replay_edits,
    shortest_path,
    verify_perturbation_replay,
)


def make_length4_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][1] = 1
    cells[2][1] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [3, 1])


class TestEditsAndReplay(unittest.TestCase):
    def test_round_trip_valid_nonoptimal(self) -> None:
        task = make_length4_task()
        base = shortest_path(task)
        assert base is not None and len(base) >= 3
        rng = random.Random(42)
        rt = build_round_trip(task, base, rng)
        self.assertIsNotNone(rt)
        cand, meta = rt  # type: ignore[misc]
        self.assertEqual(meta["method"], "round_trip")
        self.assertEqual(len(cand), len(base) + 2)
        res = execute(task, cand)
        self.assertTrue(res.valid and res.feasible)

    def test_b2_canonicalization_rules(self) -> None:
        base = ["right", "right", "down"]
        # delete@L -> truncate@L
        op_del_last = EditOp("e1", "delete", 3, ("down",), ())
        c1 = canonicalize_edit(base, op_del_last)
        self.assertEqual((c1.edit_type, c1.anchor_original, c1.removed_suffix), ("truncate", 3, ("down",)))

        # delete inside trailing identical run -> truncate
        base_same = ["right", "right", "right"]
        c2 = canonicalize_edit(base_same, EditOp("e2", "delete", 1, ("right",), ()))
        self.assertEqual((c2.edit_type, c2.anchor_original, c2.removed_suffix), ("truncate", 3, ("right",)))

        # delete inside non-trailing identical run -> minimal anchor
        c3 = canonicalize_edit(base, EditOp("e3", "delete", 2, ("right",), ()))
        self.assertEqual((c3.edit_type, c3.anchor_original), ("delete", 1))

        # insert identical token in run -> minimal anchor
        c4 = canonicalize_edit(base, EditOp("e4", "insert", 3, (), ("right",)))
        self.assertEqual((c4.edit_type, c4.anchor_original), ("insert", 1))

    def test_double_edit_anchor_constraints_and_descending_replay(self) -> None:
        base = ["down", "down", "down", "right"]
        # |a1 - a2| < 2 forbidden
        e1 = EditOp("a", "substitute", 2, ("down",), ("left",))
        e2 = EditOp("b", "substitute", 3, ("down",), ("up",))
        with self.assertRaises(ContractError):
            replay_edits(base, [e1, e2])

        # Double truncate forbidden
        t1 = EditOp("a", "truncate", 2, ("down", "down", "right"), (), ("down", "down", "right"))
        t2 = EditOp("b", "truncate", 4, ("right",), (), ("right",))
        with self.assertRaises(ContractError):
            replay_edits(base, [t1, t2])

        # Truncate anchor smaller than other edit anchor forbidden
        t_early = EditOp("a", "truncate", 2, ("down", "down", "right"), (), ("down", "down", "right"))
        s_late = EditOp("b", "substitute", 4, ("right",), ("up",))
        with self.assertRaises(ContractError):
            replay_edits(base, [t_early, s_late])

        # Legal: insert@1 + truncate@4 -> descending replay applies truncate@4 first, then insert@1
        i_early = EditOp("prop_a", "insert", 1, (), ("up",))
        t_late = EditOp("prop_b", "truncate", 4, ("right",), (), ("right",))
        route, ordered = replay_edits(base, [i_early, t_late])
        self.assertEqual(route, ["up", "down", "down", "down"])
        # Larger anchor gets edit_order=1 while preserving original edit_id
        self.assertEqual([(op.edit_id, op.edit_order) for op in ordered], [("prop_b", 1), ("prop_a", 2)])

    def test_double_edit_rotation_never_requests_double_truncate(self) -> None:
        for reason in ("collision", "out_of_bounds", "illegal_action", "goal_not_reached"):
            for j in range(32):
                ta, tb = get_double_edit_types(reason, j)
                self.assertFalse(ta == "truncate" and tb == "truncate")

    def test_propose_single_and_double_error_replay_audit(self) -> None:
        task = make_length4_task()
        base = shortest_path(task)
        assert base is not None

        rng = random.Random(2026)
        got_single = False
        for k in range(200):
            cand, res, ops, rej = propose_single_error(
                task,
                base,
                requested_reason="collision",
                requested_edit_type="substitute",
                rng=rng,
                proposal_seed=k,
                edit_id=f"s:{k}",
            )
            if rej is None and cand is not None and ops is not None and res is not None:
                self.assertEqual(res.reason, "collision")
                verify_perturbation_replay(task, base, cand, ops)
                got_single = True
                break
        self.assertTrue(got_single)

        got_double = False
        for k in range(400):
            cand, res, ops, rej = propose_double_error(
                task,
                base,
                requested_reason="goal_not_reached",
                edit_type_a="truncate",
                edit_type_b="substitute",
                rng=rng,
                proposal_seed=1000 + k,
                edit_id_a=f"d:{k}:a",
                edit_id_b=f"d:{k}:b",
            )
            if rej is None and cand is not None and ops is not None and res is not None:
                self.assertEqual(len(ops), 2)
                self.assertEqual(res.reason, "goal_not_reached")
                verify_perturbation_replay(task, base, cand, ops)
                got_double = True
                break
        self.assertTrue(got_double)


if __name__ == "__main__":
    unittest.main()
