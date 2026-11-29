#!/usr/bin/env python3
"""Thin CLI to build and immediately audit the practice-track synthetic 6x6 dataset (v2.2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    DEFAULT_V22_QUOTAS,
    audit_dataset,
    build_dataset,
    generate_synthetic_pool,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit synthetic practice dataset (v2.2).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/practice/data_prac_v22"),
        help="Target output directory under artifacts/practice/.",
    )
    parser.add_argument("--dataset-version", default="prac-v2.2-seed405106")
    parser.add_argument("--num-envs", type=int, default=817)
    parser.add_argument("--tasks-per-env", type=int, default=24)
    parser.add_argument("--pool-seed", type=int, default=405199)
    parser.add_argument("--build-seed", type=int, default=405106)
    parser.add_argument(
        "--forbidden-hashes-file",
        type=Path,
        default=None,
        help="Optional newline-delimited file of 64-hex official env_hashes to exclude.",
    )
    args = parser.parse_args()

    forbidden = frozenset()
    if args.forbidden_hashes_file is not None:
        lines = [
            ln.strip()
            for ln in args.forbidden_hashes_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        forbidden = frozenset(lines)

    envs, tasks_by_env, pool_stats = generate_synthetic_pool(
        num_envs=args.num_envs,
        tasks_per_env=args.tasks_per_env,
        base_seed=args.pool_seed,
        forbidden_env_hashes=forbidden,
    )
    manifest = build_dataset(
        envs_by_hash=envs,
        tasks_by_env_hash=tasks_by_env,
        output_dir=args.output_dir,
        track="practice",
        dataset_version=args.dataset_version,
        base_seed=args.build_seed,
        quotas=DEFAULT_V22_QUOTAS,
        forbidden_env_hashes=forbidden,
        upstream_metadata={"synthetic_pool_stats": pool_stats},
    )
    audit_report = audit_dataset(args.output_dir, forbidden_env_hashes=forbidden)
    print(
        json.dumps(
            {
                "dataset_version": manifest["dataset_version"],
                "output_dir": str(args.output_dir),
                "target_length_bin_ratios": manifest["target_length_bin_ratios"],
                "audit": audit_report,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
