"""Unit tests for geometric-prior synthetic generator, zero-overlap forbidden filter,
arbitrary HxW compatibility, and full-scale v2.2 4,000/200/200/200 build + audit.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    DEFAULT_V22_QUOTAS,
    VALID_EDIT_TYPES,
    VALID_SPLITS,
    audit_dataset,
    build_dataset,
    generate_synthetic_pool,
)


class TestSyntheticAndBuilder(unittest.TestCase):
    def test_forbidden_env_hash_zero_overlap_and_hxw_support(self) -> None:
        envs1, _, stats1 = generate_synthetic_pool(
            num_envs=30,
            height=6,
            width=6,
            min_obstacles=1,
            max_obstacles=5,
            tasks_per_env=10,
            base_seed=405199,
        )
        forbidden = set(envs1.keys())

        # Re-run with the SAME seed + forbidden set -> MUST produce 0 overlap & count rejections!
        envs2, _, stats2 = generate_synthetic_pool(
            num_envs=30,
            height=6,
            width=6,
            min_obstacles=1,
            max_obstacles=5,
            tasks_per_env=10,
            base_seed=405199,
            forbidden_env_hashes=forbidden,
        )
        self.assertEqual(len(set(envs2.keys()) & forbidden), 0)
        self.assertEqual(stats2["forbidden_overlap_count"], 0)
        self.assertGreaterEqual(stats2["rejected_forbidden"], 1)

        # Verify arbitrary HxW & dense 6x6 compatibility (Tier-2 ready at zero extra code cost)
        dense_envs, _, dense_stats = generate_synthetic_pool(
            num_envs=10, height=6, width=6, min_obstacles=6, max_obstacles=9, tasks_per_env=8, base_seed=77
        )
        self.assertEqual(len(dense_envs), 10)
        self.assertTrue(all(6 <= k <= 9 for k in dense_stats["obstacle_hist"]))

        grid7_envs, _, grid7_stats = generate_synthetic_pool(
            num_envs=10, height=7, width=7, min_obstacles=2, max_obstacles=6, tasks_per_env=8, base_seed=88
        )
        self.assertEqual(len(grid7_envs), 10)
        self.assertEqual(grid7_stats["num_envs"], 10)

    def test_full_v22_practice_dataset_4000_200_200_200_build_and_audit(self) -> None:
        """Full-scale end-to-end build of 817 synthetic 6x6 envs -> 4000/200/200/200 + full audit."""
        envs, tasks_by_env, pool_stats = generate_synthetic_pool(
            num_envs=817,
            height=6,
            width=6,
            min_obstacles=1,
            max_obstacles=5,
            min_shortest_len=3,
            tasks_per_env=24,
            base_seed=405199,
        )
        self.assertEqual(pool_stats["num_envs"], 817)
        # Geometric prior on 6x6 with 1-5 obstacles naturally aligns near ~45% / 37% / 18%
        ratios = pool_stats["bin_ratios"]
        self.assertTrue(0.35 <= ratios["3-4"] <= 0.55, msg=f"Unexpected 3-4 ratio: {ratios}")
        self.assertTrue(0.28 <= ratios["5-6"] <= 0.45, msg=f"Unexpected 5-6 ratio: {ratios}")
        self.assertTrue(0.10 <= ratios["7+"] <= 0.28, msg=f"Unexpected 7+ ratio: {ratios}")

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=tmpdir,
                track="practice",
                dataset_version="prac-v2.2-test",
                base_seed=405106,
                quotas=DEFAULT_V22_QUOTAS,
            )

            # Pairwise split env_hash overlap strictly 0
            for pair_key, ov in manifest["pairwise_split_env_overlap"].items():
                self.assertEqual(ov, 0, msg=f"Overlap on {pair_key}")

            # Exact v2.2 environment & task record quotas with 0 shortfalls
            self.assertEqual(manifest["splits"]["train"]["n_unique_env"], 637)
            self.assertEqual(manifest["splits"]["train"]["n_task_records"]["total"], 4000)
            self.assertEqual(manifest["splits"]["train"]["n_task_records"]["generate"], 1200)
            self.assertEqual(manifest["splits"]["train"]["n_task_records"]["verify"], 1400)
            self.assertEqual(manifest["splits"]["train"]["n_task_records"]["repair"], 1400)

            for eval_split in ("dev", "test_id", "test_ood"):
                st = manifest["splits"][eval_split]
                self.assertEqual(st["n_unique_env"], 60)
                self.assertEqual(st["n_task_records"]["total"], 200)
                self.assertEqual(st["n_task_records"]["generate"], 60)
                self.assertEqual(st["n_task_records"]["verify"], 70)
                self.assertEqual(st["n_task_records"]["repair"], 70)
                self.assertEqual(st["shortfalls"], [], msg=f"Shortfalls in {eval_split}")
                self.assertFalse(
                    st["bin_deviation_exceeds_10pp"],
                    msg=f"Bin deviation >10pp in {eval_split}: {st['invalid_length_bin_ratios']}",
                )

            # All 4 edit types appear in every split (contract B2)
            for split in VALID_SPLITS:
                present = set(manifest["splits"][split]["edit_type_counts"].keys())
                self.assertEqual(
                    present,
                    set(VALID_EDIT_TYPES),
                    msg=f"Missing edit types in {split}: {present}",
                )

            # Full independent on-disk audit (SHA-256, env isolation, BFS, replay, solo_execution)
            audit_res = audit_dataset(tmpdir)
            self.assertTrue(audit_res["audit_passed"])
            self.assertEqual(audit_res["total_samples_audited"], 4600)

            # Tamper check: corrupting any file must fail audit_dataset
            target_file = Path(tmpdir) / "samples" / "verify_dev.jsonl"
            target_file.write_text(target_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                audit_dataset(tmpdir)


if __name__ == "__main__":
    unittest.main()
