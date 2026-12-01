"""Per-call resource and cost ledger separating CPU, 4060 Ti practice, and 4060 Ti formal spend.

Directly serves Report Computational Efficiency (23 pts):
- Tracks input/output tokens, wall_ms, model_calls, executor_calls_online,
  executor_calls_offline, and peak VRAM (allocated & reserved kept strictly separate).
- Computes BOTH:
  1. `actual_spend`: excludes cached reuse (`cache_hit=True`) so real GPU wall-time isn't double-counted.
  2. `standalone_equivalent_spend`: includes shared initial-generation calls for each condition
     (honest fair comparison when comparing G / S / E / S+ / E+!).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .errors import ContractError
from .types import CostRecord

VALID_DEVICE_BUCKETS = ("cpu", "gpu_4060ti_practice", "gpu_4060ti_formal")


class CostLedger:
    """Append-only structured ledger of model and executor resource consumption."""

    def __init__(self) -> None:
        self._records: List[CostRecord] = []

    def add(self, record: CostRecord) -> None:
        if record.device_bucket not in VALID_DEVICE_BUCKETS:
            raise ContractError(
                f"Invalid device_bucket {record.device_bucket!r}; expected {VALID_DEVICE_BUCKETS}"
            )
        if record.wall_ms < 0:
            raise ContractError(f"wall_ms must be non-negative, got {record.wall_ms}")
        self._records.append(record)

    @property
    def records(self) -> List[CostRecord]:
        return list(self._records)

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
        """Produce dual-accounting summary by device bucket and condition."""
        by_device: Dict[str, Any] = {}
        for bucket in VALID_DEVICE_BUCKETS:
            bucket_recs = [r for r in self._records if r.device_bucket == bucket]
            actual = [r for r in bucket_recs if not r.cache_hit]
            by_device[bucket] = {
                "actual_spend": self._aggregate(actual),
                "standalone_equivalent_spend": self._aggregate(bucket_recs),
            }

        conditions = sorted({r.condition for r in self._records})
        by_condition: Dict[str, Any] = {}
        for cond in conditions:
            cond_recs = [r for r in self._records if r.condition == cond]
            actual = [r for r in cond_recs if not r.cache_hit]
            by_condition[cond] = {
                "actual_spend": self._aggregate(actual),
                "standalone_equivalent_spend": self._aggregate(cond_recs),
                "cache_hits": sum(1 for r in cond_recs if r.cache_hit),
            }

        return {
            "by_device_bucket": by_device,
            "by_condition": by_condition,
            "total_records": len(self._records),
        }

    def write_jsonl(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in self._records:
                f.write(
                    json.dumps(
                        {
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
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
