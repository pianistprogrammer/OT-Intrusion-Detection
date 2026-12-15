"""Backfill Parquet counterparts for CSV artifacts in completed chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _belongs_to_completed_chunk(csv_path: Path, root: Path) -> bool:
    current = csv_path.parent
    while current != root and root in current.parents:
        if (current / ".complete").is_file():
            return True
        current = current.parent
    return (root / ".complete").is_file()


def backfill_parquet(root: Path) -> list[Path]:
    """Convert CSVs lacking Parquet only after their chunk is marked complete."""
    converted = []
    if not root.exists():
        return converted
    for csv_path in sorted(root.rglob("*.csv")):
        parquet_path = csv_path.with_suffix(".parquet")
        if parquet_path.exists() or not _belongs_to_completed_chunk(csv_path, root):
            continue
        try:
            frame = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame()
        frame.to_parquet(parquet_path, index=False, compression="snappy")
        converted.append(parquet_path)
    return converted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    converted = backfill_parquet(args.root)
    print(f"Parquet backfill: {len(converted)} completed artifact(s) converted.")


if __name__ == "__main__":
    main()