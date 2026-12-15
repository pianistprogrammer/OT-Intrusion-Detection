"""Consistent tabular artifact persistence for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_table(
    frame: pd.DataFrame,
    path_stem: Path,
    *,
    index: bool = False,
) -> tuple[Path, Path]:
    """Save a table as both portable CSV and typed, compressed Parquet."""
    stem = path_stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    parquet_path = stem.with_suffix(".parquet")
    frame.to_csv(csv_path, index=index)
    frame.to_parquet(parquet_path, index=index, compression="snappy")
    return csv_path, parquet_path


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet artifact based on its suffix."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table artifact: {path}")