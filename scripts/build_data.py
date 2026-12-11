#!/usr/bin/env python3
"""Build & audit the standard 6x6 single-goal dataset (637/60/60/60 + 557 train_sub / 80 inner_val).

Guarantees:
- Imports ONLY the 4 standard official PPNL files from pinned commit 5fd0376...
- NEVER reads, hashes, or inspects the sealed dense test file (`1_goals_test_unseen_6x6more_obstacles_samples.json`).
- Computes B3 length-bin ratios strictly from `train_sub` unique task pool (ZERO dev/test reads).
- Writes `training_budget_manifest.json` proving `train_sub` & `inner_val` are strict disjoint subsets of the
  frozen 4,000-record `train` mother pool with 0 backfilled / newly minted records.
- Executes Layer-2 real `executor-point-sg.py` SHA-256 + AST parity audit across all unique `(task, route)` pairs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

from p6_core import (
    CostLedger,
    CostRecord,
    OFFICIAL_PPNL_COMMIT,
    SEALED_DENSE_FILENAME,
    STANDARD_SPLITS,
    TaskView,
    assert_safe_output_path,
    audit_dataset,
    build_standard_dataset,
    check_parity_batch,
    import_official_ppnl_6x6,
    load_split_bundle,
)


def _verify_git_commit(repo_dir: Path, expected: str) -> Dict[str, object]:
    actual = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != expected:
        raise RuntimeError(f"PPNL commit mismatch: expected {expected}, got {actual}")
    return {"expected_commit": expected, "actual_commit": actual, "verified": True}


def main() -> None:
    """CLI entrypoint: verify pinned PPNL commit, build standard 6x6 splits, and run Layer-2 AST audit."""
    parser = argparse.ArgumentParser(description="Build and audit standard single-goal 6x6 dataset.")
    parser.add_argument(
        "--ppnl-repo",
        default=".cache/ppnl_official/ppnl-spatial-temporal-reasoning",
        help="Path to pinned official PPNL repository checkout.",
    )
    parser.add_argument("--output-dir", default="artifacts/data/standard")
    parser.add_argument("--ledger-path", default="artifacts/runs/cost_ledger.jsonl")
    parser.add_argument("--seed", type=int, default=405106)
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo_dir = Path(args.ppnl_repo)
    single_goal_dir = repo_dir / "single_goal"
    executor_path = repo_dir / "evaluate" / "executor-point-sg.py"
    sealed_dense_path = single_goal_dir / SEALED_DENSE_FILENAME

    git_check = _verify_git_commit(repo_dir, OFFICIAL_PPNL_COMMIT)
    envs_by_hash, tasks_by_env, import_meta = import_official_ppnl_6x6(single_goal_dir)

    out_dir = assert_safe_output_path(args.output_dir)
    manifest = build_standard_dataset(
        envs_by_hash=envs_by_hash,
        tasks_by_env_hash=tasks_by_env,
        output_dir=out_dir,
        dataset_version=f"standard-6x6-seed{args.seed}",
        base_seed=args.seed,
        sealed_dense_path=sealed_dense_path,
        upstream_metadata={**import_meta, "git_commit_check": git_check},
    )

    # Full disk audit over standard splits + train_sub / inner_val
    audit_res = audit_dataset(
        out_dir, allowed_splits=("train", "train_sub", "inner_val", "dev", "test_id", "test_ood")
    )

    # Layer-2 real upstream executor parity check across all unique (task, route) pairs
    seen_pairs: Set[Tuple[str, Tuple[str, ...]]] = set()
    parity_cases: List[Tuple[TaskView, List[str]]] = []
    for split in STANDARD_SPLITS:
        bundle = load_split_bundle(out_dir, split, include_private_targets=True)
        assert bundle.targets_by_id is not None
        for task_name in ("generate", "verify", "repair"):
            for srow in bundle.samples_by_task[task_name]:
                th = srow["task_hash"]
                tv = bundle.tasks_by_hash[th]
                ref = bundle.targets_by_id[srow["sample_id"]]["reference_actions"]
                k_ref = (th, tuple(ref))
                if k_ref not in seen_pairs:
                    seen_pairs.add(k_ref)
                    parity_cases.append((tv, list(ref)))
                cand = srow.get("candidate_actions")
                if cand is not None:
                    k_cand = (th, tuple(cand))
                    if k_cand not in seen_pairs:
                        seen_pairs.add(k_cand)
                        parity_cases.append((tv, list(cand)))

    parity_res = check_parity_batch(parity_cases, executor_path=executor_path, require_real_file=True)

    # Persist parity & audit summary into data_manifest.json (without modifying data files)
    manifest_path = out_dir / "data_manifest.json"
    manifest["upstream_metadata"]["layer2_parity_audit"] = parity_res
    manifest["upstream_metadata"]["dataset_audit"] = audit_res
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ledger = CostLedger(args.ledger_path)
    ledger.add(
        CostRecord(
            call_id=f"data_build:standard:seed{args.seed}",
            device_bucket="cpu",
            phase="data_build",
            condition="data_build_standard",
            wall_ms=wall_ms,
            executor_calls_offline=len(parity_cases),
            metadata={
                "n_unique_envs": import_meta["n_unique_envs"],
                "canonical_parity_checked": parity_res["canonical_checked"],
                "non_canonical_checked": parity_res["non_canonical_checked"],
                "non_canonical_divergences": parity_res["non_canonical_divergence_count"],
                "sealed_dense_opened": False,
            },
        )
    )

    budget = json.loads((out_dir / "training_budget_manifest.json").read_text(encoding="utf-8"))
    print(f"Dataset built & audited at: {out_dir}")
    print(f"  Envs: train={manifest['splits']['train']['n_unique_env']} "
          f"(train_sub={budget['train_sub_env_count']}, inner_val={budget['inner_val_env_count']}), "
          f"dev={manifest['splits']['dev']['n_unique_env']}, "
          f"test_id={manifest['splits']['test_id']['n_unique_env']}, "
          f"test_ood={manifest['splits']['test_ood']['n_unique_env']}")
    print(f"  Records: mother={budget['arm_counts']['standard_mother']}, "
          f"train_sub={budget['arm_counts']['standard_train_sub']}, "
          f"inner_val={budget['arm_counts']['standard_inner_val_fold']}, "
          f"union={budget['unique_training_records_union']}")
    print(f"  B3 ratios ({manifest['b3_bin_ratio_source']}): {manifest['target_length_bin_ratios']}")
    print(f"  Layer-2 parity: canonical={parity_res['canonical_checked']} (0 mismatches), "
          f"non_canonical={parity_res['non_canonical_checked']} (divergences={parity_res['non_canonical_divergence_count']})")
    print(f"  Sealed dense file touched: False | Wall: {wall_ms/1000.0:.2f}s")


if __name__ == "__main__":
    main()
