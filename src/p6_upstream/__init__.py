"""Upstream PPNL adapter and AST-isolated `is_goal` parity verifier."""

from __future__ import annotations

from .upstream_parity import (
    OFFICIAL_EXECUTOR_SHA256,
    OFFICIAL_PPNL_COMMIT,
    check_parity_batch,
    load_upstream_is_goal_from_file,
    reference_upstream_is_goal_spec,
    task_to_upstream_world,
)

__all__ = [
    "OFFICIAL_EXECUTOR_SHA256",
    "OFFICIAL_PPNL_COMMIT",
    "check_parity_batch",
    "load_upstream_is_goal_from_file",
    "reference_upstream_is_goal_spec",
    "task_to_upstream_world",
]
