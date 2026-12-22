# Tabular Network Intrusion Detection Experiments

This repository evaluates classical and deep classifiers on NSL-KDD, CIC-IDS 2017, and UNSW-NB15. The code and materials are released under the MIT License (see `LICENSE`). The release matching the paper is archived on Zenodo: https://doi.org/10.5281/zenodo.25519900. The publication workflow is implemented in `code/run_experiments.py`; it keeps scaling inside each training split and records the seeds and protocol configuration with every run.

## Setup

Run commands from the repository root with Python 3.10 or newer:

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
```

Datasets are not included in this repository. The code reads them from a data
root configured through the `IDS_DATA_DIR` environment variable. If
`IDS_DATA_DIR` is not set, the default is `/Volumes/AI/Datasets/Samuel-Paper`,
the local external-volume path used by the authors during development; set
`IDS_DATA_DIR` to your own dataset directory before running. The expected files
under `$IDS_DATA_DIR` are:

```text
$IDS_DATA_DIR/KDDTrain+.txt
$IDS_DATA_DIR/KDDTest+.txt
$IDS_DATA_DIR/CICIDS2017/MachineLearningCVE/*.csv
$IDS_DATA_DIR/UNSW_NB15/UNSW_NB15_training-set.csv
$IDS_DATA_DIR/UNSW_NB15/UNSW_NB15_testing-set.csv
```

The code does not fall back to repository-local data.

## Check A Run

The safest pilot entry point is the resumable shell runner. It executes one
resource-limited classical-model chunk per invocation by default:

```bash
DRY_RUN=1 ./run_pilot_experiments.sh nslkdd
./run_pilot_experiments.sh nslkdd
```

Rerun the same command to continue. Completed chunks have a `.complete` marker
and are skipped; each chunk also keeps `command.txt` and `run.log`. To reduce
load further, set `THREADS=1`. Set `MAX_CHUNKS=0` only when every remaining
chunk should run sequentially in one invocation. CIC-IDS2017 requires an
explicit memory-risk opt-in because its loader combines all source CSV files:

```bash
ALLOW_CICIDS=1 THREADS=1 ./run_pilot_experiments.sh cicids
```

After the pilot succeeds, launch the full publication queue with:

```bash
./run_publication_experiments.sh
```

It uses full datasets, five folds, five seeds, a 50-epoch cap, and two threads.
Chunks run sequentially, never concurrently. Stop it normally with `Ctrl+C` if
needed and rerun the same command to resume; completed chunks are skipped. Set
`MAX_CHUNKS=1` to stop after each individual chunk.

Tabular artifacts are saved as both CSV and Snappy-compressed Parquet. On resume,
the wrapper also backfills Parquet files for completed legacy CSV-only chunks.

A dry run loads data, reports class counts, and validates the requested configuration without fitting models:

```bash
python3 code/run_experiments.py matched --dataset nslkdd --models logistic --max-samples 1000 --dry-run
python3 code/run_experiments.py anomaly --dataset nslkdd --models isolation_forest --max-samples 1000 --dry-run
python3 code/run_experiments.py open-set --dataset nslkdd --models logistic --max-samples 1000 --dry-run
```

Use a small classical-model run to verify the complete output path without TensorFlow training:

```bash
python3 code/run_experiments.py matched --dataset nslkdd --models logistic --folds 2 --repeats 1 --max-samples 2000
python3 code/run_experiments.py anomaly --dataset nslkdd --models isolation_forest --repeats 1 --max-samples 2000
python3 code/run_experiments.py open-set --dataset nslkdd --models logistic --repeats 1 --max-samples 2000
```

## Publication Protocols

### Matched Repeated Cross-Validation

```bash
python3 code/run_experiments.py matched \
  --dataset nslkdd \
  --models logistic random_forest xgboost cnn_only attention_only cnn_attention \
  --folds 5 --repeats 5
```

All models use the same repeat-fold blocks. Outputs include `fold_results.csv`, `summary.csv`, `paired_tests.csv`, optional Nemenyi results, saved split indices, and a configuration manifest.

### Calibrated Normal-Only Detection

```bash
python3 code/run_experiments.py anomaly \
  --dataset nslkdd \
  --models autoencoder isolation_forest one_class_svm \
  --repeats 5 --calibration-size 0.2 --normal-percentile 95
```

Models fit normal training traffic only. A disjoint normal subset calibrates the threshold; the untouched benchmark test split supplies normal and attack samples. Outputs include `anomaly_results.csv`, `anomaly_summary.csv`, `per_class_detection.csv`, and `anomaly_config.json`.

### Leave-One-Attack-Family-Out Evaluation

```bash
python3 code/run_experiments.py open-set \
  --dataset nslkdd \
  --models logistic random_forest xgboost cnn_attention \
  --repeats 5
```

Each run removes one complete attack family from classifier training and evaluates that family against untouched normal test traffic. Outputs include `open_set_results.csv`, `open_set_summary.csv`, and `open_set_config.json`.

Results are written under `results/experiments/<dataset>/` unless `--output-dir` is supplied. Use these protocol outputs for manuscript claims. `code/run_all.py` remains a legacy single-split plotting workflow and is not a substitute for matched statistical evaluation.

## Reproduction artefacts

Everything needed to reproduce the manuscript results from the public
datasets is in this repository:

- `code/` — experiment code (entry point `code/run_experiments.py`).
- `reproduction/results/publication_v1/` — per-run CSV result tables, JSON
  configuration manifests, and the executed `command.txt` for every protocol
  (matched, tuning, anomaly, open-set, fusion, explainability).
- `reproduction/results/publication_v1/<dataset>/matched/splits/` —
  deduplicated matched-protocol split indices (`.npz`); see
  `reproduction/SPLIT_INDEX_MANIFEST.txt`.
- `reproduction/README.md` — data layout, split/seed specification, rerun
  commands per protocol, table-to-artefact map, and environment caveats
  (including the CIC-IDS 2017 interpreter heterogeneity).
- `reproduction/audit/` — dataset audit summaries (feature orders, class
  counts, open-set sample counts) regenerated from the loaders.
- `figures/` — manuscript figure PDFs (regenerable via
  `code/generate_manuscript_figures.py` and
  `code/generate_architecture_diagram.py`).
- `manuscript/` — clean revised manuscript source
  (`sn-article-revised.tex`, bibliography, class/style files) that defines
  the protocols and tables.

External datasets themselves are not included; obtain them from the sources
cited in the manuscript and place them as described in
`reproduction/README.md` (`IDS_DATA_DIR`).
