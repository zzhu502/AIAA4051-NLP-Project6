"""Custom exception hierarchy for AIAA 4051 Project 6 contract enforcement."""

from __future__ import annotations


class P6Error(Exception):
    """Base exception for all Project 6 contract, dataset, and scoring errors."""


class DatasetError(P6Error):
    """Raised when a task, grid, or candidate action structure is malformed.

    Never forge a route label for an illegal task or non-string action payload.
    """


class ContractError(P6Error):
    """Raised when an interface whitelist, isolation, or anti-leakage invariant is violated."""


class ScoringError(P6Error):
    """Raised when scoring inputs violate manifest alignment or class requirements."""
