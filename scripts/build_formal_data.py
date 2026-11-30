#!/usr/bin/env python3
"""Infrastructure-agnostic CLI to build & audit the formal v2.2 official PPNL 6x6 dataset.

Strict v2.2 & anti-leakage guarantees:
- Zero hardcoded machine paths or network assumptions: driven strictly by CLI flags and
  standard environment variables (`PPNL_DIR`, `PPNL_EXECUTOR_PATH`).
- Imports ONLY the 4 pinned `single_goal` 6x6 files from official PPNL commit
  `5fd0376fc50ae9860bc986085165ebac5675fd44`.
- Enforces mutually exclusive environments across `train / dev / test_id / test_ood`
  (e.g., 637 / 60 / 60 / 60 on the 817-env official pool) and exact v2.2 task quotas
  (4,000 / 200 / 200 / 200 = 1,200/1,400/1,400 train & 60/70/70 eval splits).
- Mandatory Layer-2 upstream parity gate: verifies real `executor-point-sg.py` SHA-256
  against the pinned hash, extracts ONLY `is_goal` via AST, validates 100% parity on
  all canonical 4-action routes in the built dataset (explicitly summarizing expected
  non-canonical divergences such as `jump`), writes the Layer-2 audit summary into
  `data_manifest.json`, and finishes with an independent `audit_dataset()` verification.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import (
    ContractError,
    CostLedger,
    CostRecord,
    DEFAULT_V22_QUOTAS,
    SplitQuota,
    TaskView,
    VALID_SPLITS,
    VALID_TASKS,
    audit_dataset,
    build_dataset,
)
from p6_upstream import (
    OFFICIAL_EXECUTOR_SHA256,
    OFFICIAL_PPNL_COMMIT,
    check_parity_batch,
    load_upstream_is_goal_from_file,
)
from p6_upstream.ppnl_importer import OFFICIAL_6X6_FILES, import_official_ppnl_6x6


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_single_goal_dir(ppnl_dir: Path | str) -> Path:
    """Locate the directory containing the 4 official single_goal 6x6 JSON files."""
    base = Path(ppnl_dir)
    if not base.exists():
        raise ContractError(f"PPNL directory does not exist: {base}")

    candidates = (
        base,
        base / "single_goal",
        base / "ppnl-spatial-temporal-reasoning" / "single_goal",
    )
    required_names = [fname for fname, _ in OFFICIAL_6X6_FILES]
    for cand in candidates:
        if cand.is_dir() and all((cand / fn).is_file() for fn in required_names):
            return cand

    raise ContractError(
        f"Could not find all 4 official 6x6 files ({required_names}) under {base}. "
        "Pass --ppnl-dir pointing to the PPNL repository root or its single_goal/ directory."
    )


def resolve_executor_path(
    *,
    executor_path: Optional[Path | str],
    ppnl_dir: Path | str,
    single_goal_dir: Path,
) -> Path:
    """Locate real `executor-point-sg.py` from CLI arg, env var, or repo-relative path."""
    if executor_path is not None and str(executor_path).strip():
        p = Path(executor_path)
        if not p.is_file():
            raise ContractError(f"Specified --executor-path does not exist: {p}")
        return p

    env_val = os.environ.get("PPNL_EXECUTOR_PATH")
    if env_val and env_val.strip():
        p = Path(env_val)
        if not p.is_file():
            raise ContractError(f"PPNL_EXECUTOR_PATH does not exist: {p}")
        return p

    base = Path(ppnl_dir)
    candidates = (
        base / "evaluate" / "executor-point-sg.py",
        base / "ppnl-spatial-temporal-reasoning" / "evaluate" / "executor-point-sg.py",
        single_goal_dir.parent / "evaluate" / "executor-point-sg.py",
    )
    for cand in candidates:
        if cand.is_file():
            return cand

    raise ContractError(
        "Real upstream `executor-point-sg.py` is mandatory for formal builds. "
        "Provide --executor-path or set PPNL_EXECUTOR_PATH."
    )


def verify_ppnl_git_commit(
    ppnl_dir: Path | str,
    *,
    expected_commit: str = OFFICIAL_PPNL_COMMIT,
    strict_git_commit: bool = False,
) -> Dict[str, Any]:
    """Verify git HEAD matches pinned commit whenever a `.git` directory is present."""
    base = Path(ppnl_dir).resolve()
    git_root: Optional[Path] = None
    for cand in (base, base.parent, base.parent.parent):
        if (cand / ".git").exists():
            git_root = cand
            break

    if git_root is None:
        if strict_git_commit:
            raise ContractError(
                f"No .git directory found for {base} with --strict-git-commit enabled."
            )
        return {
            "status": "snapshot_no_git_dir",
            "expected_commit": expected_commit,
            "actual_commit": None,
            "verified": False,
        }

    try:
        actual = subprocess.check_output(
            ["git", "-C", str(git_root), "rev-parse", "HEAD"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except Exception as exc:
        raise ContractError(f"Failed to query git HEAD in {git_root}: {exc}") from exc

    if actual != expected_commit:
        raise ContractError(
            f"Official PPNL commit mismatch in {git_root}: "
            f"expected {expected_commit}, got {actual}"
        )

    return {
        "status": "git_head_verified",
        "expected_commit": expected_commit,
        "actual_commit": actual,
        "verified": True,
    }


def _collect_built_dataset_routes(
    output_dir: Path,
) -> Tuple[List[Tuple[TaskView, List[str]]], Dict[str, int]]:
    """Collect every unique `(TaskView, actions)` route in the built formal dataset."""
    root = Path(output_dir)
    cases: List[Tuple[TaskView, List[str]]] = []
    seen: Set[Tuple[str, Tuple[str, ...]]] = set()
    counts = {
        "total_route_occurrences": 0,
        "unique_task_route_pairs": 0,
        "reference_route_occurrences": 0,
        "candidate_route_occurrences": 0,
    }

    for split in VALID_SPLITS:
        envs_by_hash = {
            r["env_hash"]: r for r in _read_jsonl(root / "environments" / f"{split}.jsonl")
        }
        tasks_by_hash: Dict[str, TaskView] = {}
        for tr in _read_jsonl(root / "tasks" / f"{split}.jsonl"):
            e = envs_by_hash[tr["env_hash"]]
            tasks_by_hash[tr["task_hash"]] = TaskView.from_raw(
                int(e["height"]),
                int(e["width"]),
                e["cells"],
                tr["start"],
                tr["goal"],
            )
        targets_by_id = {
            t["sample_id"]: t for t in _read_jsonl(root / "private" / "targets" / f"{split}.jsonl")
        }

        for task_name in VALID_TASKS:
            for srow in _read_jsonl(root / "samples" / f"{task_name}_{split}.jsonl"):
                th = srow["task_hash"]
                tv = tasks_by_hash[th]
                tgt = targets_by_id[srow["sample_id"]]

                ref_acts = list(tgt["reference_actions"])
                counts["total_route_occurrences"] += 1
                counts["reference_route_occurrences"] += 1
                ref_key = (th, tuple(ref_acts))
                if ref_key not in seen:
                    seen.add(ref_key)
                    cases.append((tv, ref_acts))

                cand_acts = srow.get("candidate_actions")
                if cand_acts is not None:
                    cand_list = list(cand_acts)
                    counts["total_route_occurrences"] += 1
                    counts["candidate_route_occurrences"] += 1
                    cand_key = (th, tuple(cand_list))
                    if cand_key not in seen:
                        seen.add(cand_key)
                        cases.append((tv, cand_list))

    counts["unique_task_route_pairs"] = len(cases)
    return cases, counts


def _assert_exact_quotas(
    manifest: Mapping[str, Any],
    quotas: Mapping[str, SplitQuota],
) -> None:
    """Fail loudly if any split has shortfalls or deviates from required v2.2 quotas."""
    for split in VALID_SPLITS:
        q = quotas[split]
        st = manifest["splits"][split]
        if st["shortfalls"]:
            raise ContractError(
                f"Formal build suffered {len(st['shortfalls'])} slot shortfalls in {split}: "
                f"{st['shortfalls'][:3]}"
            )
        if q.env_count is not None and st["n_unique_env"] != q.env_count:
            raise ContractError(
                f"Split {split} expected {q.env_count} unique envs, got {st['n_unique_env']}"
            )
        exp_gen = q.generate
        exp_ver = q.verify_optimal + q.verify_nonoptimal + sum(q.verify_invalid_per_reason)
        exp_rep = sum(q.repair_per_reason)
        got = st["n_task_records"]
        if (got["generate"], got["verify"], got["repair"]) != (exp_gen, exp_ver, exp_rep):
            raise ContractError(
                f"Split {split} quota mismatch: expected ({exp_gen}, {exp_ver}, {exp_rep}), "
                f"got ({got['generate']}, {got['verify']}, {got['repair']})"
            )

    for pair_key, ov in manifest["pairwise_split_env_overlap"].items():
        if ov != 0:
            raise ContractError(f"Non-zero split env overlap {pair_key}={ov}")


def build_formal_dataset(
    *,
    ppnl_dir: Path | str,
    output_dir: Path | str,
    executor_path: Optional[Path | str] = None,
    dataset_version: str = "formal-v2.2-seed405106",
    expected_commit: str = OFFICIAL_PPNL_COMMIT,
    expected_executor_sha256: str = OFFICIAL_EXECUTOR_SHA256,
    build_seed: int = 405106,
    quotas: Mapping[str, SplitQuota] = DEFAULT_V22_QUOTAS,
    strict_git_commit: bool = False,
    export_env_hashes_file: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build, Layer-2 verify, and audit the official formal v2.2 dataset."""
    t0 = time.perf_counter()
    if not dataset_version.startswith("formal-"):
        raise ContractError(
            f"Formal dataset_version must start with 'formal-', got {dataset_version!r}"
        )

    # 1. Resolve paths and run fail-fast Layer-2 SHA-256 + AST gate BEFORE building
    single_goal_dir = resolve_single_goal_dir(ppnl_dir)
    resolved_exec = resolve_executor_path(
        executor_path=executor_path,
        ppnl_dir=ppnl_dir,
        single_goal_dir=single_goal_dir,
    )
    git_check = verify_ppnl_git_commit(
        ppnl_dir,
        expected_commit=expected_commit,
        strict_git_commit=strict_git_commit,
    )
    is_goal_fn, exec_sha = load_upstream_is_goal_from_file(
        resolved_exec,
        expected_sha256=expected_executor_sha256,
        verify_sha256=True,
    )

    # 2. Import, filter, and deduplicate official PPNL 6x6 files
    envs_by_hash, tasks_by_env_hash, import_meta = import_official_ppnl_6x6(
        single_goal_dir,
        commit=expected_commit,
    )

    if export_env_hashes_file is not None:
        hp = Path(export_env_hashes_file)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text("\n".join(sorted(envs_by_hash.keys())) + "\n", encoding="utf-8")

    out_root = Path(output_dir)
    upstream_meta: Dict[str, Any] = {
        **import_meta,
        "git_commit_check": git_check,
        "executor_file_name": resolved_exec.name,
        "executor_sha256": exec_sha,
    }

    # 3. Build frozen v2.2 formal dataset splits
    manifest = build_dataset(
        envs_by_hash=envs_by_hash,
        tasks_by_env_hash=tasks_by_env_hash,
        output_dir=out_root,
        track="formal",
        dataset_version=dataset_version,
        base_seed=build_seed,
        quotas=quotas,
        upstream_metadata=upstream_meta,
    )
    _assert_exact_quotas(manifest, quotas)

    # 4. Mandatory Layer-2 per-route AST parity regression across ALL built routes
    route_cases, route_counts = _collect_built_dataset_routes(out_root)
    parity_report = check_parity_batch(
        route_cases,
        is_goal_fn=is_goal_fn,
    )
    parity_report["layer"] = "layer2_real_file_ast"
    parity_report["executor_sha256"] = exec_sha
    parity_report["executor_file_name"] = resolved_exec.name
    parity_report["route_coverage"] = route_counts

    if parity_report["canonical_mismatches"] != 0:
        raise ContractError(
            f"Layer-2 parity failed with {parity_report['canonical_mismatches']} mismatches."
        )

    # 5. Independent on-disk integrity audit
    audit_report = audit_dataset(out_root)

    # 6. Persist Layer-2 parity & audit metadata cleanly into data_manifest.json
    manifest["upstream_metadata"]["layer2_parity_audit"] = parity_report
    manifest["upstream_metadata"]["dataset_audit"] = audit_report
    manifest_path = out_root / "data_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    # 7. Final re-audit against finalized manifest
    final_audit = audit_dataset(out_root)

    # 8. Log CPU build cost separately (v2.2 §2.2 / §5.1)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ledger = CostLedger()
    ledger.add(
        CostRecord(
            call_id="build_formal_data:cpu",
            device_bucket="cpu",
            phase="data_build",
            condition="build_formal_data",
            wall_ms=wall_ms,
            executor_calls_offline=route_counts["unique_task_route_pairs"],
            metadata={
                "dataset_version": dataset_version,
                "n_unique_envs": len(envs_by_hash),
                "canonical_checked": parity_report["canonical_checked"],
                "non_canonical_checked": parity_report["non_canonical_checked"],
            },
        )
    )
    ledger.write_jsonl(out_root / "build_cost_ledger.jsonl")

    return {
        "dataset_version": manifest["dataset_version"],
        "track": manifest["track"],
        "output_dir": str(out_root),
        "n_unique_envs": len(envs_by_hash),
        "split_env_counts": {sp: manifest["splits"][sp]["n_unique_env"] for sp in VALID_SPLITS},
        "split_record_counts": {
            sp: manifest["splits"][sp]["n_task_records"] for sp in VALID_SPLITS
        },
        "target_length_bin_ratios": manifest["target_length_bin_ratios"],
        "git_commit_check": git_check,
        "layer2_parity_audit": parity_report,
        "audit": final_audit,
        "cpu_wall_seconds": round(wall_ms / 1000.0, 3),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build & Layer-2 audit the official formal v2.2 PPNL 6x6 dataset."
    )
    parser.add_argument(
        "--ppnl-dir",
        type=Path,
        default=Path(os.environ["PPNL_DIR"]) if os.environ.get("PPNL_DIR") else None,
        help="Path to cloned official PPNL repo or its single_goal/ directory (or env PPNL_DIR).",
    )
    parser.add_argument(
        "--executor-path",
        type=Path,
        default=None,
        help="Path to official evaluate/executor-point-sg.py (or env PPNL_EXECUTOR_PATH).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/formal/data_formal_v22"),
        help="Target output directory for formal dataset artifacts.",
    )
    parser.add_argument("--dataset-version", default="formal-v2.2-seed405106")
    parser.add_argument("--expected-commit", default=OFFICIAL_PPNL_COMMIT)
    parser.add_argument("--expected-executor-sha256", default=OFFICIAL_EXECUTOR_SHA256)
    parser.add_argument("--build-seed", type=int, default=405106)
    parser.add_argument(
        "--strict-git-commit",
        action="store_true",
        help="Fail if .git directory is absent (otherwise verifies HEAD whenever .git exists).",
    )
    parser.add_argument(
        "--export-env-hashes-file",
        type=Path,
        default=None,
        help="Optional path to write sorted 64-hex official env_hashes.",
    )
    args = parser.parse_args(argv)

    if args.ppnl_dir is None:
        parser.error("--ppnl-dir is required (or set PPNL_DIR environment variable).")

    summary = build_formal_dataset(
        ppnl_dir=args.ppnl_dir,
        output_dir=args.output_dir,
        executor_path=args.executor_path,
        dataset_version=args.dataset_version,
        expected_commit=args.expected_commit,
        expected_executor_sha256=args.expected_executor_sha256,
        build_seed=args.build_seed,
        strict_git_commit=args.strict_git_commit,
        export_env_hashes_file=args.export_env_hashes_file,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
