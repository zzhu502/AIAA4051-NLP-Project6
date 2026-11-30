"""Pure-Python dataset artifact loader for v2.2 practice/formal splits.

Loads environments, tasks, samples, and (optionally) private targets from a built
dataset directory while preserving strict separation between public model inputs
and offline scoring targets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from p6_core.errors import DatasetError
from p6_core.types import TaskView, VALID_SPLITS, VALID_TASKS


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise DatasetError(f"Required dataset JSONL file not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass(frozen=True)
class SplitBundle:
    """Loaded public & optional private records for one split (`train`/`dev`/`test_id`/`test_ood`)."""

    split: str
    dataset_version: str
    track: str
    envs_by_hash: Dict[str, Dict[str, Any]]
    tasks_by_hash: Dict[str, TaskView]
    samples_by_task: Dict[str, List[Dict[str, Any]]]
    targets_by_id: Optional[Dict[str, Dict[str, Any]]]


def load_split_bundle(
    dataset_dir: Path | str,
    split: str,
    *,
    include_private_targets: bool = True,
) -> SplitBundle:
    """Load one frozen split from a v2.2 dataset directory."""
    if split not in VALID_SPLITS:
        raise DatasetError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}")

    root = Path(dataset_dir)
    manifest_path = root / "data_manifest.json"
    if not manifest_path.is_file():
        raise DatasetError(f"Missing data_manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    env_rows = _read_jsonl(root / "environments" / f"{split}.jsonl")
    envs_by_hash: Dict[str, Dict[str, Any]] = {r["env_hash"]: r for r in env_rows}

    task_rows = _read_jsonl(root / "tasks" / f"{split}.jsonl")
    tasks_by_hash: Dict[str, TaskView] = {}
    for tr in task_rows:
        env = envs_by_hash[tr["env_hash"]]
        tasks_by_hash[tr["task_hash"]] = TaskView.from_raw(
            height=int(env["height"]),
            width=int(env["width"]),
            cells=env["cells"],
            start=tr["start"],
            goal=tr["goal"],
        )

    samples_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for task_name in VALID_TASKS:
        samples_by_task[task_name] = _read_jsonl(
            root / "samples" / f"{task_name}_{split}.jsonl"
        )

    targets_by_id: Optional[Dict[str, Dict[str, Any]]] = None
    if include_private_targets:
        tgt_rows = _read_jsonl(root / "private" / "targets" / f"{split}.jsonl")
        targets_by_id = {r["sample_id"]: r for r in tgt_rows}

    return SplitBundle(
        split=split,
        dataset_version=str(manifest["dataset_version"]),
        track=str(manifest["track"]),
        envs_by_hash=envs_by_hash,
        tasks_by_hash=tasks_by_hash,
        samples_by_task=samples_by_task,
        targets_by_id=targets_by_id,
    )
