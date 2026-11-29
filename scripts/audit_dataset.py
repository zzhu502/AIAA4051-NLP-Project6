#!/usr/bin/env python3
"""Thin CLI to run full independent on-disk audit on any built Project 6 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p6_core import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a built Project 6 dataset directory.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--forbidden-hashes-file", type=Path, default=None)
    args = parser.parse_args()

    forbidden = frozenset()
    if args.forbidden_hashes_file is not None:
        forbidden = frozenset(
            ln.strip()
            for ln in args.forbidden_hashes_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )

    report = audit_dataset(args.dataset_dir, forbidden_env_hashes=forbidden)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
