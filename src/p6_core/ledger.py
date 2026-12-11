"""Single transparent per-call resource & cost ledger with Actual vs Standalone-Equivalent accounting.

Zero third-party dependencies. Separates CPU and GPU spend, keeps `pilot_decode` distinct from
training time, and tracks allocated vs reserved peak VRAM independently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .executor import ContractError, CostRecord, assert_safe_output_path

VALID_DEVICE_BUCKETS = ("cpu", "gpu_4060ti")
VALID_PHASES = (
    "data_build",
    "pilot",
    "pilot_decode",
    "tune",
    "train",
    "eval",
    "eval_offline",
)


class CostLedger:
    """Append-only structured ledger supporting disk persistence and dual accounting."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        """Create an in-memory ledger, optionally appending every new record to `path`."""
        self._records: List[CostRecord] = []
        self._path: Optional[Path] = assert_safe_output_path(path) if path is not None else None

    def add(self, record: CostRecord) -> None:
        """Validate a `CostRecord`, append it to memory, and flush one JSONL line if backed by disk."""
        if record.device_bucket not in VALID_DEVICE_BUCKETS:
            raise ContractError(
                f"Invalid device_bucket {record.device_bucket!r}; expected {VALID_DEVICE_BUCKETS}"
            )
        if record.phase not in VALID_PHASES:
            raise ContractError(f"Invalid phase {record.phase!r}; expected {VALID_PHASES}")
        if record.wall_ms < 0:
            raise ContractError(f"wall_ms must be non-negative, got {record.wall_ms}")
        self._records.append(record)
        if self._path is not None:
            self._append_one(self._path, record)

    @property
    def records(self) -> List[CostRecord]:
        """Return a shallow copy of all recorded `CostRecord` entries."""
        return list(self._records)

    @staticmethod
    def _record_to_dict(r: CostRecord) -> Dict[str, Any]:
        return {
            "call_id": r.call_id,
            "device_bucket": r.device_bucket,
            "phase": r.phase,
            "condition": r.condition,
            "sample_id": r.sample_id,
            "shared_source_condition": r.shared_source_condition,
            "cache_hit": r.cache_hit,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "wall_ms": r.wall_ms,
            "model_calls": r.model_calls,
            "executor_calls_online": r.executor_calls_online,
            "executor_calls_offline": r.executor_calls_offline,
            "peak_vram_allocated_mb": r.peak_vram_allocated_mb,
            "peak_vram_reserved_mb": r.peak_vram_reserved_mb,
            "metadata": dict(r.metadata),
        }

    @classmethod
    def _append_one(cls, path: Path, record: CostRecord) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(cls._record_to_dict(record), ensure_ascii=False, allow_nan=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: Path | str) -> "CostLedger":
        """Load an append-only JSONL compute ledger from disk into a read-only `CostLedger` instance."""
        ledger = cls()
        p = Path(path)
        if not p.is_file():
            return ledger
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                d = json.loads(s)
                ledger._records.append(
                    CostRecord(
                        call_id=d["call_id"],
                        device_bucket=d["device_bucket"],
                        phase=d["phase"],
                        condition=d["condition"],
                        sample_id=d.get("sample_id"),
                        shared_source_condition=d.get("shared_source_condition"),
                        cache_hit=bool(d.get("cache_hit", False)),
                        input_tokens=int(d.get("input_tokens", 0)),
                        output_tokens=int(d.get("output_tokens", 0)),
                        wall_ms=float(d.get("wall_ms", 0.0)),
                        model_calls=int(d.get("model_calls", 0)),
                        executor_calls_online=int(d.get("executor_calls_online", 0)),
                        executor_calls_offline=int(d.get("executor_calls_offline", 0)),
                        peak_vram_allocated_mb=d.get("peak_vram_allocated_mb"),
                        peak_vram_reserved_mb=d.get("peak_vram_reserved_mb"),
                        metadata=dict(d.get("metadata") or {}),
                    )
                )
        return ledger

    @staticmethod
    def _aggregate(records: Sequence[CostRecord]) -> Dict[str, Any]:
        max_alloc: Optional[float] = None
        max_res: Optional[float] = None
        for r in records:
            if r.peak_vram_allocated_mb is not None:
                max_alloc = (
                    r.peak_vram_allocated_mb
                    if max_alloc is None
                    else max(max_alloc, r.peak_vram_allocated_mb)
                )
            if r.peak_vram_reserved_mb is not None:
                max_res = (
                    r.peak_vram_reserved_mb
                    if max_res is None
                    else max(max_res, r.peak_vram_reserved_mb)
                )

        total_wall_ms = sum(r.wall_ms for r in records)
        return {
            "n_records": len(records),
            "input_tokens": sum(r.input_tokens for r in records),
            "output_tokens": sum(r.output_tokens for r in records),
            "wall_ms": total_wall_ms,
            "wall_seconds": total_wall_ms / 1000.0,
            "gpu_hours_if_gpu": total_wall_ms / 3_600_000.0,
            "model_calls": sum(r.model_calls for r in records),
            "executor_calls_online": sum(r.executor_calls_online for r in records),
            "executor_calls_offline": sum(r.executor_calls_offline for r in records),
            "peak_vram_allocated_mb": max_alloc,
            "peak_vram_reserved_mb": max_res,
        }

    def summarize(self) -> Dict[str, Any]:
        """Aggregate dual-accounting totals (`actual_spend` vs `standalone_equivalent_spend`).

        `actual_spend` excludes `cache_hit=True` calls saved by `InitialGenCache`, whereas
        `standalone_equivalent_spend` includes every call as if each decoding arm ran independently.
        """
        by_device: Dict[str, Any] = {}
        for bucket in VALID_DEVICE_BUCKETS:
            recs = [r for r in self._records if r.device_bucket == bucket]
            actual = [r for r in recs if not r.cache_hit]
            by_device[bucket] = {
                "actual_spend": self._aggregate(actual),
                "standalone_equivalent_spend": self._aggregate(recs),
            }

        by_phase: Dict[str, Any] = {}
        for phase in VALID_PHASES:
            recs = [r for r in self._records if r.phase == phase]
            if not recs:
                continue
            actual = [r for r in recs if not r.cache_hit]
            by_phase[phase] = {
                "actual_spend": self._aggregate(actual),
                "standalone_equivalent_spend": self._aggregate(recs),
                "cache_hits": sum(1 for r in recs if r.cache_hit),
            }

        by_condition: Dict[str, Any] = {}
        for cond in sorted({r.condition for r in self._records}):
            recs = [r for r in self._records if r.condition == cond]
            actual = [r for r in recs if not r.cache_hit]
            by_condition[cond] = {
                "actual_spend": self._aggregate(actual),
                "standalone_equivalent_spend": self._aggregate(recs),
                "cache_hits": sum(1 for r in recs if r.cache_hit),
            }

        return {
            "by_device_bucket": by_device,
            "by_phase": by_phase,
            "by_condition": by_condition,
            "total_records": len(self._records),
        }

    def write_jsonl(self, path: Path | str) -> None:
        """Write all in-memory records to `path` (protected by `assert_safe_output_path`)."""
        p = assert_safe_output_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in self._records:
                f.write(json.dumps(self._record_to_dict(r), ensure_ascii=False, allow_nan=False) + "\n")
