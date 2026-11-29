"""Deterministic canonical JSON serialization, full 64-hex SHA-256 hashes, and B7 sub-seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .errors import ContractError, DatasetError


def is_strict_int(value: Any) -> bool:
    """Return True iff value is an int and NOT a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _assert_no_floats(obj: Any) -> None:
    """Reject floats in canonical hash inputs per contract §3.1."""
    if isinstance(obj, float):
        raise ContractError(f"Canonical hash input must not contain float: {obj!r}")
    if isinstance(obj, bool):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ContractError(f"Canonical JSON keys must be strings, got {type(k).__name__}")
            _assert_no_floats(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_floats(item)


def canon(obj: Any) -> bytes:
    """Canonical UTF-8 JSON bytes without BOM, whitespace, floats, or NaN/Infinity."""
    _assert_no_floats(obj)
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_canon(obj: Any) -> str:
    """Compute full 64-char lowercase hexadecimal SHA-256 of canon(obj)."""
    return hashlib.sha256(canon(obj)).hexdigest()


def flatten_row_major(cells: Sequence[Sequence[int]]) -> list[int]:
    """Validate and flatten a 2D 0/1 obstacle grid in row-major order."""
    if isinstance(cells, (str, bytes)) or not isinstance(cells, Sequence) or len(cells) == 0:
        raise DatasetError("cells must be a non-empty 2D sequence.")
    width = None
    flat: list[int] = []
    for r_idx, row in enumerate(cells):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) == 0:
            raise DatasetError(f"cells row {r_idx} must be a non-empty sequence.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise DatasetError(
                f"Ragged cells grid: row {r_idx} has length {len(row)}, expected {width}."
            )
        for c_idx, val in enumerate(row):
            if not is_strict_int(val) or val not in (0, 1):
                raise DatasetError(
                    f"cells[{r_idx}][{c_idx}] must be strict int 0 or 1, got {val!r}."
                )
            flat.append(val)
    return flat


def compute_env_hash(height: int, width: int, cells: Sequence[Sequence[int]]) -> str:
    """Compute full 64-hex SHA-256 for grid dimensions and obstacle layout (no start/goal)."""
    if not is_strict_int(height) or not is_strict_int(width) or height <= 0 or width <= 0:
        raise DatasetError(f"Invalid grid dimensions: height={height!r}, width={width!r}")
    flat = flatten_row_major(cells)
    if len(cells) != height or len(cells[0]) != width:
        raise DatasetError(
            f"cells shape ({len(cells)}x{len(cells[0])}) does not match {height}x{width}."
        )
    return sha256_canon({"height": height, "width": width, "obstacle_mask": flat})


def compute_task_hash(
    env_hash: str, start: Sequence[int], goal: Sequence[int]
) -> str:
    """Compute full 64-hex SHA-256 for an environment plus [start, goal] pair."""
    if not isinstance(env_hash, str) or len(env_hash) != 64:
        raise DatasetError(f"env_hash must be a 64-char hex string, got {env_hash!r}")
    for name, coord in (("start", start), ("goal", goal)):
        if (
            isinstance(coord, (str, bytes))
            or not isinstance(coord, Sequence)
            or len(coord) != 2
            or not is_strict_int(coord[0])
            or not is_strict_int(coord[1])
        ):
            raise DatasetError(f"{name} must be a pair of strict ints, got {coord!r}")
    return sha256_canon(
        {
            "env_hash": env_hash,
            "start": [start[0], start[1]],
            "goal": [goal[0], goal[1]],
        }
    )


def compute_candidate_id(task_hash: str, actions: Sequence[str]) -> str:
    """Compute full 64-hex SHA-256 for a task and candidate action token sequence."""
    if not isinstance(task_hash, str) or len(task_hash) != 64:
        raise DatasetError(f"task_hash must be a 64-char hex string, got {task_hash!r}")
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise DatasetError(f"actions must be a sequence of strings, got {type(actions).__name__}")
    action_list: list[str] = []
    for idx, tok in enumerate(actions):
        if not isinstance(tok, str):
            raise DatasetError(f"actions[{idx}] must be str, got {type(tok).__name__}")
        action_list.append(tok)
    return sha256_canon({"task_hash": task_hash, "actions": action_list})


def derive_seed(base_seed: int, purpose: str, key: Any) -> int:
    """Derive a deterministic 64-bit unsigned integer sub-seed (contract B7).

    seed_int = int.from_bytes(
        sha256(canon({"seed": base_seed, "purpose": purpose, "key": key})).digest()[:8],
        "big",
    )
    """
    if not is_strict_int(base_seed):
        raise ContractError(f"base_seed must be strict int, got {base_seed!r}")
    if not isinstance(purpose, str) or not purpose:
        raise ContractError(f"purpose must be a non-empty string, got {purpose!r}")
    digest = hashlib.sha256(
        canon({"seed": base_seed, "purpose": purpose, "key": key})
    ).digest()
    return int.from_bytes(digest[:8], "big")


def file_sha256(path: Path | str) -> str:
    """Compute full 64-hex SHA-256 of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
