"""Unit tests for two-layer upstream PPNL `is_goal` parity verification (v2.2 §6)."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import ContractError, TaskView, execute, generate_synthetic_pool, shortest_path
from p6_upstream import (
    OFFICIAL_EXECUTOR_SHA256,
    check_parity_batch,
    load_upstream_is_goal_from_file,
    reference_upstream_is_goal_spec,
    task_to_upstream_world,
)
from p6_upstream.ppnl_importer import OFFICIAL_6X6_FILES, import_official_ppnl_6x6


def make_p16_task() -> TaskView:
    cells = [[0] * 6 for _ in range(6)]
    cells[1][0] = 1
    return TaskView.from_raw(6, 6, cells, [0, 0], [0, 2])


class TestUpstreamParity(unittest.TestCase):
    def test_layer1_canonical_4_action_batch_100_percent_parity(self) -> None:
        _, tasks_by_env, _ = generate_synthetic_pool(
            num_envs=40,
            tasks_per_env=6,
            base_seed=405199,
        )
        rng = random.Random(12345)
        cases = []
        moves = ("up", "down", "left", "right")
        for tasks in tasks_by_env.values():
            for rec in tasks:
                # 1. Valid optimal route
                cases.append((rec.task, list(rec.reference_actions)))
                # 2. Empty route (goal_not_reached)
                cases.append((rec.task, []))
                # 3. Random 4-action routes covering collision, OOB, goal_not_reached
                for _ in range(3):
                    length = rng.randint(1, 8)
                    cases.append((rec.task, [rng.choice(moves) for _ in range(length)]))

        report = check_parity_batch(cases)
        self.assertEqual(report["layer"], "layer1_offline_spec")
        self.assertGreaterEqual(report["canonical_checked"], 1000)
        self.assertEqual(report["canonical_mismatches"], 0)

    def test_layer1_intentional_divergences_on_jump_and_merged_tokens(self) -> None:
        task = make_p16_task()
        world = task_to_upstream_world(task)

        # `jump right right`: upstream ignores unknown token -> returns 1 (success),
        # while our strict executor returns illegal_action@1!
        self.assertEqual(reference_upstream_is_goal_spec(world, "jump right right"), 1)
        strict_jump = execute(task, ["jump", "right", "right"])
        self.assertFalse(strict_jump.valid)
        self.assertEqual((strict_jump.step, strict_jump.reason), (1, "illegal_action"))

        # `rightright`: legacy splits -> returns 1; strict -> illegal_action@1
        self.assertEqual(reference_upstream_is_goal_spec(world, "rightright"), 1)
        strict_merged = execute(task, ["rightright"])
        self.assertEqual((strict_merged.step, strict_merged.reason), (1, "illegal_action"))

        # Batch check preserves non-canonical routes and summarizes divergences explicitly
        report = check_parity_batch(
            [
                (task, ["right", "right"]),
                (task, ["down", "right"]),
                (task, ["jump", "right", "right"]),
                (task, ["rightright"]),
            ]
        )
        self.assertEqual(report["canonical_checked"], 2)
        self.assertEqual(report["canonical_mismatches"], 0)
        self.assertEqual(report["non_canonical_checked"], 2)
        self.assertEqual(report["non_canonical_divergence_count"], 2)

    def test_layer2_ast_isolation_and_sha256_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Missing file must raise ContractError
            with self.assertRaises(ContractError):
                load_upstream_is_goal_from_file(Path(tmpdir) / "missing.py")

            # 2. Tampered file fails SHA-256 verification
            fake_exec = Path(tmpdir) / "executor-point-sg.py"
            fake_exec.write_text(
                "raise RuntimeError('TOP LEVEL MUST NEVER EXECUTE')\n"
                "def is_goal(world, actions_str):\n"
                "    return 1 if actions_str == 'right right' else 0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ContractError):
                load_upstream_is_goal_from_file(
                    fake_exec, expected_sha256=OFFICIAL_EXECUTOR_SHA256, verify_sha256=True
                )

            # 3. When SHA-256 matches, AST extracts ONLY is_goal without running top-level raise!
            fn, sha = load_upstream_is_goal_from_file(fake_exec, verify_sha256=False)
            self.assertEqual(len(sha), 64)
            self.assertEqual(fn(task_to_upstream_world(make_p16_task()), "right right"), 1)

            # 4. require_real_file=True without file raises ContractError
            prev = os.environ.pop("PPNL_EXECUTOR_PATH", None)
            try:
                with self.assertRaises(ContractError):
                    check_parity_batch([(make_p16_task(), ["right", "right"])], require_real_file=True)
            finally:
                if prev is not None:
                    os.environ["PPNL_EXECUTOR_PATH"] = prev

    def test_layer2_optional_real_upstream_file_when_env_present(self) -> None:
        real_path = os.environ.get("PPNL_EXECUTOR_PATH")
        if not real_path:
            self.skipTest("PPNL_EXECUTOR_PATH not set in offline Mac environment (Layer 1 active).")
        task = make_p16_task()
        report = check_parity_batch(
            [
                (task, ["right", "right"]),
                (task, ["down", "right"]),
                (task, ["up", "right"]),
                (task, ["right"]),
                (task, ["jump", "right", "right"]),
            ],
            executor_path=real_path,
            require_real_file=True,
        )
        self.assertEqual(report["layer"], "layer2_real_file_ast")
        self.assertEqual(report["executor_sha256"], OFFICIAL_EXECUTOR_SHA256)
        self.assertEqual(report["canonical_mismatches"], 0)

    def test_ppnl_importer_filtering_and_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Valid 6x6 world with L*=4 (start=[0,0], goal=[0,4], obs=[1,0])
            w_valid = [[0] * 6 for _ in range(6)]
            w_valid[0][0] = 2
            w_valid[0][4] = 3
            w_valid[1][0] = 1

            # Too short L*=2 (start=[0,0], goal=[0,2]) -> filtered
            w_short = [[0] * 6 for _ in range(6)]
            w_short[0][0] = 2
            w_short[0][2] = 3

            # Unreachable (goal walled off at [0,5]) -> filtered
            w_unreach = [[0] * 6 for _ in range(6)]
            w_unreach[0][0] = 2
            w_unreach[0][5] = 3
            w_unreach[0][4] = 1
            w_unreach[1][5] = 1

            # Bad shape 5x5 -> filtered
            w_bad = [[0] * 5 for _ in range(5)]

            for idx, (fname, _) in enumerate(OFFICIAL_6X6_FILES):
                if idx == 0:
                    payload = [
                        {"world": w_valid, "start": [0, 0], "goals": [[0, 4]]},
                        {"world": w_short},
                        {"world": w_unreach},
                        {"world": w_bad},
                    ]
                elif idx == 1:
                    # Exact duplicate task in second file -> merged source_refs!
                    payload = [{"world": w_valid}]
                else:
                    payload = []
                (root / fname).write_text(json.dumps(payload), encoding="utf-8")

            envs, tasks_by_env, meta = import_official_ppnl_6x6(root)
            self.assertEqual(len(envs), 1)
            only_eh = next(iter(envs))
            self.assertEqual(len(tasks_by_env[only_eh]), 1)
            self.assertEqual(len(tasks_by_env[only_eh][0].source_refs), 2)
            fc = meta["filter_counts"]
            self.assertEqual(fc["total_raw_records"], 5)
            self.assertEqual(fc["bad_encoding_or_shape"], 1)
            self.assertEqual(fc["unreachable"], 1)
            self.assertEqual(fc["shortest_len_lt_min"], 1)
            self.assertEqual(fc["duplicate_task_merged"], 1)
            self.assertEqual(fc["accepted_unique_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
