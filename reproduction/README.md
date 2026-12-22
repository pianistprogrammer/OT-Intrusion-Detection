# Reproducibility bundle — CNN–attention multi-dataset evaluation

This bundle accompanies the revised manuscript *“A Multi-Dataset Evaluation of
CNN–Attention Model for Network Intrusion Detection”* (Scientific Reports,
major revision). It contains everything needed to regenerate the manuscript
tables from the public benchmark datasets, subject to the environment caveats
in §5. Datasets themselves are **not** included; obtain them from the sources
cited in the manuscript’s Data availability statement and place them as in §2.
The canonical public copy of this bundle’s contents (code, split indices,
configurations, executed commands, result tables, figures, and manuscript
source) is the GitHub repository
https://github.com/pianistprogrammer/OT-Intrusion-Detection

The code and materials are released under the MIT License (see `LICENSE` in the repository).

## 1. Contents

| Path | Contents |
|---|---|
| `code/` | All experiment source code. Entry point: `code/run_experiments.py` (`run_all.py` is a legacy single-split workflow and was **not** used for the manuscript tables). |
| `pyproject.toml`, `uv.lock` | Declared dependency ranges / lockfile of the project environment. |
| `run_pilot_experiments.sh`, `run_publication_experiments.sh` | Chunked, resumable wrappers used to execute the campaign (per-seed/per-model chunks with `command.txt` per chunk). |
| `results/publication_v1/<dataset>/…` | CSV result tables, JSON configuration manifests (`run_config.json`, `*_config.json`, `best_model_config.json`, `search_space.json`, `aggregation_manifest.json`) and the `command.txt` actually executed, for the matched, tuning, anomaly, open-set, fusion and explainability protocols. Parquet duplicates of the CSVs were omitted to halve size; the code writes both formats. |
| `results/publication_v1/<dataset>/matched/splits/` | Deduplicated matched-protocol split indices (see §3 and `SPLIT_INDEX_MANIFEST.txt`). |
| `SPLIT_INDEX_MANIFEST.txt` | MD5-verified deduplication record: the 10 per-model copies of each split file are byte-identical, so one copy per dataset × seed is retained. |

Not included (not retained during the original campaign): trained model
weights/checkpoints, per-sample predictions or probabilities, per-class
metrics for the matched protocol, training-loss histories or epochs-run,
per-sample latency replicates, and raw per-sample/per-class SHAP matrices
(aggregated SHAP rankings per seed are included). Reproduction therefore
requires rerunning `code/`; the bundle pins down *what* to run and *which rows*
were used, not the fitted weights.

## 2. Data layout

The datasets are not included in this repository. The loaders (`code/preprocess.py`,
paths in `code/config.py`) read from a data root set by the `IDS_DATA_DIR`
environment variable. If `IDS_DATA_DIR` is unset, the code uses
`/Volumes/AI/Datasets/Samuel-Paper`, the local external-volume path used by the
authors during development; set `IDS_DATA_DIR` to your own dataset directory
before running. The expected layout under `$IDS_DATA_DIR` is:

- NSL-KDD: `KDDTrain+.txt`, `KDDTest+.txt`
- CIC-IDS 2017: `CICIDS2017/MachineLearningCVE/*.csv` (all files, sorted, concatenated)
- UNSW-NB15: `UNSW_NB15/UNSW_NB15_training-set.csv`, `…_testing-set.csv`

Preprocessing order (identical for every protocol): strip column names →
`±inf` to missing → drop incomplete rows → drop exact duplicate rows →
dataset-specific steps (NSL-KDD `difficulty` dropped, binary Normal/Attack
task; CIC-IDS 2017 benign capped at 300,000 rows with `random_state=42`, all
attack rows retained, combined frame shuffled with seed 42, 78 numeric
features, stratified 80/20 seed-42 split giving the 580,592-row training
partition; UNSW-NB15 `id`/`attack_cat`/`label` dropped, 42 features).
Categorical features are label-encoded once, fitted on the official training
partition (unseen official-test categories → −1); `StandardScaler` is refitted
inside every training split and never fitted on validation/test rows.

## 3. Splits and seeds

- **Matched protocol (Tables 2–4; Supplementary Table S5):** five repeats of stratified 5-fold CV
  (`StratifiedKFold(shuffle=True, random_state=s)`), `s ∈ {42, 123, 456, 789, 999}`,
  generated on the preprocessed official training partition. Every model sees
  the same 25 seed–fold blocks. Saved indices: `splits_repeat_1_seed_<s>.npz`
  with keys `train_1…train_5`, `validation_1…validation_5` (row positions in the
  preprocessed training cohort in loader order). Regenerate with the code in
  `code/experiments.py::run_matched_cv` or reuse the `.npz` files here.
- **Per-fit seed (deep models):** `model_seed = split_seed + 100·fold + model_offset`,
  where `model_offset` is the model’s position in the run’s model list. It seeds
  Python/NumPy/TensorFlow and the stratified 10% inner early-stopping split
  (outer fold held out). Classical-model factories instead use a fixed
  `random_state=42` in every fold.
- **Tuning:** one stratified 80/20 split of the official training partition,
  `random_state=42`, per model × dataset; deep candidates use a further
  stratified 10% inner split seeded 42. Selection by validation macro F1,
  ties broken by shorter training time. Four candidates per model (equal
  budget); the full search spaces are in `code/tuning_experiments.py` and the
  winners are in each `best_model_config.json` (reproduced as Table 5 of the
  revised manuscript). Tuning was performed once globally per dataset, not
  nested inside the outer folds.
- **Anomaly (Supplementary Table S1):** per repeat seed, benign official-training rows split
  80/20 (shuffled, `random_state=seed`) into fit/calibration; scaler fitted on
  the fit part only; thresholds are the 95th percentile (linear interpolation)
  of benign calibration scores; test = full official test partition.
- **Open-set (Supplementary Table S2):** deterministic given the official partitions — family
  rows removed from training, test = benign + withheld family from the official
  test partition only; scaler refitted per family on the remaining training
  rows. No resplitting occurs across seeds (see §5 for the consequence).
- **Fusion (Supplementary Table S3):** per family and seed, family-excluded training rows
  split 80/20 stratified (`random_state=seed`) into fit/calibration.
- **SHAP (Supplementary Table S4):** per seed, 100 background rows sampled without replacement
  from the scaled official training partition (`default_rng(seed)`) and 200
  explanation rows from the scaled official test partition
  (`default_rng(seed+1)`), unstratified.

## 4. Rerun commands (canonical forms of the executed `command.txt` files)

Run from the repository root (the directory containing `code/`), Python ≥ 3.10:

```bash
pip install -e .            # or: uv sync

# Tuning — one model × dataset at a time (writes best_model_config.json)
python3 code/run_experiments.py tune --dataset cicids --model cnn_attention \
  --seeds 42 --validation-size 0.2 --candidate-limit 4 --metric f1_macro

# Matched repeated CV (all ten closed-set models; NSL-KDD task is binary)
python3 code/run_experiments.py matched --dataset cicids --task multiclass \
  --models logistic random_forest xgboost mlp cnn lstm cnn_lstm attention transformer cnn_attention \
  --folds 5 --repeats 5 --seeds 42 123 456 789 999 \
  --model-config <path-to-best_model_config.json>

# Normal-only anomaly detection (Supplementary Table S1; explicit model list incl. one_class_svm)
python3 code/run_experiments.py anomaly --dataset cicids \
  --models autoencoder isolation_forest one_class_svm \
  --repeats 5 --calibration-size 0.2 --normal-percentile 95 --epochs 50 --patience 7

# Family-withheld open-set (Supplementary Table S2) and calibrated fusion (Supplementary Table S3)
python3 code/run_experiments.py open-set --dataset cicids \
  --models xgboost cnn_attention --repeats 5 --model-config <best_model_config.json>
python3 code/run_experiments.py fusion --dataset cicids \
  --models xgboost cnn_attention --repeats 5 --model-config <best_model_config.json>

# SHAP rankings (Supplementary Table S4)
python3 code/run_experiments.py explain --dataset cicids --model cnn_attention \
  --seeds 42 123 456 789 999 --background-samples 100 --explanation-samples 200 \
  --model-config <best_model_config.json>
```

Outputs are written under `results/experiments/<dataset>/` (CSV + snappy
Parquet + JSON manifest per run) unless `--output-dir` is given. The executed
per-chunk commands, including the interpreter used, are preserved in each
`command.txt`. Aggregation of the per-seed chunks into the manuscript tables
(including the Nadeau–Bengio corrected tests) is implemented in
`code/aggregate_matched.py` and `code/experiments.py`.

## 5. Environment — read this before comparing numbers

- The manuscript was produced on arm64 macOS with TensorFlow (Metal) in the
  project virtual environment (`.venv-metal`; declared ranges in
  `pyproject.toml`: TensorFlow ≥2.15,<2.18 with tensorflow-metal 1.1.0 on
  arm64, scikit-learn ≥1.4, XGBoost ≥2.0, SHAP 0.45–0.47, NumPy 1.26.x).
  Publication wrappers set `THREADS=2` (scikit-learn/XGBoost `n_jobs` and
  BLAS thread variables); the runner defaults TensorFlow inter/intra-op
  threads to 1/6. No per-run package freeze was recorded during the campaign,
  and deterministic TensorFlow operations were not enforced, so reruns in a
  different environment reproduce the *protocol and splits* exactly but deep
  training trajectories only approximately.
- **CIC-IDS 2017 executions span two interpreter environments**, as recorded
  in the bundled `command.txt` files: the seed-42 matched runs for eight of
  ten models (and all CIC tuning runs) used the system Python 3.11
  interpreter, whereas seeds 123–999 (all models) and the seed-42
  CNN–attention/Transformer matched runs used `.venv-metal`. NSL-KDD ran
  entirely in the system interpreter and UNSW-NB15 entirely in `.venv-metal`,
  consistently within each dataset. The revised manuscript reports a
  seed-by-seed diagnostic of this heterogeneity; in particular, CNN–attention
  on CIC-IDS 2017 was run in a single environment across all five seeds, so
  its deficit relative to Logistic Regression/XGBoost is not explained by the
  environment switch, whereas the seed-42 elevation seen for several other
  neural variants coincides with the switch.

## 6. Table map (revised numbering)

The main article contains Tables 1--5; additional tables are in the
Supplementary Information (Supplementary Tables S1--S7).

Table 1 datasets → dataset descriptions in the manuscript/Data availability;
Table 2 closed-set → `matched` (`aggregate/matched/results/fold_results.csv`;
seed-42-excluded column computed from `split_seed != 42`);
Table 3 ablation → same fold results, Attention vs CNN–attention rows;
Table 4 corrected tests → `aggregate/matched/results/corrected_repeated_tests.csv`;
Table 5 selected hyperparameters → `best_model_config.json` / tuning results.
Supplementary Table S1 anomaly → `anomaly/*/seed_*/results/anomaly_results.csv` (+ summaries);
Supplementary Table S2 open-set → `open_set/<family>/<model>/seed_*/results/open_set_results.csv`;
Supplementary Table S3 fusion → `fusion/<family>/<model>/seed_*/results/` (`fusion_results.csv`,
`fusion_selection` in the JSON/CSV outputs);
Supplementary Table S4 SHAP → `explainability/<model>/seed_*/results/shap_summary.csv`,
`shap_rankings_by_seed.csv`;
Supplementary Table S5 latency → `inference_ms_per_sample` in the matched fold
results (single batched pass per fold divided by N; see manuscript);
Supplementary Table S6 confusion matrix → XGBoost NSL-KDD seed-42 fold-1
matched validation results;
Supplementary Table S7 partitioning → dataset/cohort counts and open-set/fusion
family counts from `results/publication_v1` audits.

## 7. Permutation and convergence diagnostics (major-revision additions)

`permutation_convergence/` (GitHub repo) / `permutation_convergence/` in this
bundle contains the reviewer-requested diagnostic reruns executed after the
main campaign (`code/permutation_convergence_experiment.py`, single
.venv-metal environment, CIC-IDS 2017, seed-42 folds 1–3, tuned settings,
identical fit protocol with Keras histories retained):

- `cnn_attention_{original,perm1,perm2,perm3}_fold{1,2,3}/` — feature-order
  permutation runs (permutation arrays in `permutations.json`), each with
  `run.json` (epochs run, best epoch, macro F1, losses), `history.csv`
  (per-epoch loss/val_loss/accuracy), and `per_class.csv`
  (precision/recall/F1/support per class on the validation fold).
  Means: original 0.3135, perm1 0.2431, perm2 0.2918, perm3 0.3113.
- `{cnn,lstm,mlp}_original_fold{1,2,3}/` — convergence/per-class reruns with
  the same three files per run.
- `run.log` — executed log (interpreter paths redacted to `$REPO` in the
  GitHub copy).

Rerun: `python code/permutation_convergence_experiment.py --models
cnn_attention cnn lstm mlp --folds 1 2 3 --perms 1 2 3` (completed runs are
skipped on rerun). These are paired diagnostics on one split seed; they do
not replace the 25-block matched estimates.
