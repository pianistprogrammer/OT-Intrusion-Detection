"""Combine resumable matched-model chunks into publication comparison tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from artifact_io import read_table, save_table
from experiments import (
    corrected_repeated_statistics,
    matched_statistics,
    summarize_results,
)


def aggregate_matched(input_root: Path, output_dir: Path) -> pd.DataFrame:
    parquet_files = sorted(input_root.glob("**/fold_results.parquet"))
    csv_files = [
        path
        for path in sorted(input_root.glob("**/fold_results.csv"))
        if not path.with_suffix(".parquet").exists()
    ]
    files = [*parquet_files, *csv_files]
    if not files:
        raise FileNotFoundError(f"No fold_results.csv files found under {input_root}")
    frames = [read_table(path) for path in files]
    results = pd.concat(frames, ignore_index=True)
    identity = ["dataset", "split_seed", "fold", "model_key"]
    results = results.drop_duplicates(identity, keep="last").sort_values(identity)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_table(results, output_dir / "fold_results")
    save_table(summarize_results(results), output_dir / "summary")
    diagnostics = matched_statistics(results)
    save_table(
        diagnostics["paired_tests"],
        output_dir / "paired_diagnostics",
    )
    if diagnostics["nemenyi"] is not None:
        save_table(
            diagnostics["nemenyi"],
            output_dir / "nemenyi_diagnostics",
            index=True,
        )
    save_table(
        corrected_repeated_statistics(results),
        output_dir / "corrected_repeated_tests",
    )
    with (output_dir / "aggregation_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "input_root": str(input_root),
                "source_files": [str(path) for path in files],
                "rows": len(results),
                "datasets": sorted(results["dataset"].unique().tolist()),
                "models": sorted(results["model_key"].unique().tolist()),
                "split_seeds": sorted(
                    int(seed) for seed in results["split_seed"].unique()
                ),
                "statistical_note": (
                    "corrected_repeated_tests.csv uses split-seed/fold paired blocks "
                    "with the Nadeau-Bengio variance correction. Nemenyi and Wilcoxon "
                    "files are diagnostics, not independent-dataset inference."
                ),
            },
            handle,
            indent=2,
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    aggregate_matched(args.input_root, args.output_dir)
    print(f"Aggregated matched results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()