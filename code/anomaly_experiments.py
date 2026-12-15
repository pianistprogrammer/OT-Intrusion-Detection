"""Calibrated normal-only anomaly experiments for unknown-attack evaluation."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config import BATCH_SIZE, SEED, set_global_seed
from artifact_io import save_table
from models import (
    compute_ae_threshold,
    get_anomaly_scores,
    train_autoencoder,
)
from operating_metrics import recall_at_fixed_fpr, resource_metrics
from progress import progress
from utils import to_binary_attack_labels

ANOMALY_MODELS = ("autoencoder", "isolation_forest", "one_class_svm")


@dataclass(frozen=True)
class AnomalySettings:
    """Configuration for repeated normal-only anomaly experiments."""

    repeats: int = 5
    seeds: tuple[int, ...] = (42, 123, 456, 789, 999)
    models: tuple[str, ...] = ("autoencoder", "isolation_forest")
    calibration_size: float = 0.2
    normal_percentile: float = 95.0
    epochs: int = 30
    batch_size: int = BATCH_SIZE
    patience: int = 5
    max_normal_train: int | None = None
    fpr_targets: tuple[float, ...] = (0.001, 0.01, 0.05)

    def validate(self) -> None:
        unknown = sorted(set(self.models) - set(ANOMALY_MODELS))
        if unknown:
            raise ValueError(f"Unknown anomaly models {unknown}; choose from {ANOMALY_MODELS}")
        if self.repeats < 1 or not self.seeds:
            raise ValueError("repeats and seeds must be non-empty")
        if not 0 < self.calibration_size < 0.5:
            raise ValueError("calibration_size must be between 0 and 0.5")
        if not 50 <= self.normal_percentile < 100:
            raise ValueError("normal_percentile must be in [50, 100)")
        if not self.fpr_targets or any(not 0 < target < 1 for target in self.fpr_targets):
            raise ValueError("fpr_targets must contain values between 0 and 1")


def _subsample(features, maximum, seed):
    if maximum is None or len(features) <= maximum:
        return features
    generator = np.random.default_rng(seed)
    indices = generator.choice(len(features), maximum, replace=False)
    return features[indices]


def anomaly_metrics(
    labels_binary,
    scores,
    threshold,
    fpr_targets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, float]:
    """Calculate threshold-independent and calibrated operating-point metrics."""
    predictions = (scores > threshold).astype(int)
    normal_mask = labels_binary == 0
    attack_mask = labels_binary == 1
    false_positive_rate = float(predictions[normal_mask].mean())
    true_positive_rate = float(predictions[attack_mask].mean())
    return {
        "roc_auc": roc_auc_score(labels_binary, scores),
        "average_precision": average_precision_score(labels_binary, scores),
        "threshold": float(threshold),
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
        "precision": precision_score(labels_binary, predictions, zero_division=0),
        "recall": recall_score(labels_binary, predictions, zero_division=0),
        "f1": f1_score(labels_binary, predictions, zero_division=0),
        **recall_at_fixed_fpr(labels_binary, scores, fpr_targets),
    }


def _fit_autoencoder(normal_train, normal_calibration, test_features, seed, settings):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    set_global_seed(seed)
    started = time.perf_counter()
    model, _ = train_autoencoder(
        normal_train,
        validation_normal=normal_calibration,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        patience=settings.patience,
        verbose=0,
        progress_label=f"autoencoder seed={seed}",
    )
    train_seconds = time.perf_counter() - started
    threshold = compute_ae_threshold(
        model, normal_calibration, percentile=settings.normal_percentile
    )
    inference_started = time.perf_counter()
    scores = get_anomaly_scores(model, test_features)
    inference_seconds = time.perf_counter() - inference_started
    return model, scores, threshold, train_seconds, inference_seconds


def _fit_isolation_forest(normal_train, normal_calibration, test_features, seed, settings):
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    started = time.perf_counter()
    model.fit(normal_train)
    train_seconds = time.perf_counter() - started
    calibration_scores = -model.score_samples(normal_calibration)
    inference_started = time.perf_counter()
    scores = -model.score_samples(test_features)
    inference_seconds = time.perf_counter() - inference_started
    threshold = np.percentile(calibration_scores, settings.normal_percentile)
    return model, scores, threshold, train_seconds, inference_seconds


def _fit_one_class_svm(normal_train, normal_calibration, test_features, seed, settings):
    del seed
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    started = time.perf_counter()
    model.fit(normal_train)
    train_seconds = time.perf_counter() - started
    calibration_scores = -model.score_samples(normal_calibration)
    inference_started = time.perf_counter()
    scores = -model.score_samples(test_features)
    inference_seconds = time.perf_counter() - inference_started
    threshold = np.percentile(calibration_scores, settings.normal_percentile)
    return model, scores, threshold, train_seconds, inference_seconds


ANOMALY_FITTERS = {
    "autoencoder": _fit_autoencoder,
    "isolation_forest": _fit_isolation_forest,
    "one_class_svm": _fit_one_class_svm,
}


def _per_class_rows(
    dataset,
    repeat,
    model_name,
    multiclass_labels,
    class_names,
    scores,
    threshold,
):
    rows = []
    predictions = scores > threshold
    for class_index, class_name in enumerate(class_names):
        mask = multiclass_labels == class_index
        if not mask.any():
            continue
        rows.append(
            {
                "dataset": dataset,
                "repeat": repeat,
                "model": model_name,
                "class": class_name,
                "support": int(mask.sum()),
                "detection_rate": float(predictions[mask].mean()),
                "score_median": float(np.median(scores[mask])),
                "score_mean": float(np.mean(scores[mask])),
            }
        )
    return rows


def run_anomaly_experiment(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    dataset: str,
    class_names: list[str],
    output_dir: Path,
    settings: AnomalySettings,
) -> pd.DataFrame:
    """Fit normal-only detectors and evaluate them on the untouched test split."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_binary = to_binary_attack_labels(train_labels, class_names)
    test_binary = to_binary_attack_labels(test_labels, class_names)
    all_normal = train_features[train_binary == 0]
    rows = []
    class_rows = []
    total_fits = settings.repeats * len(settings.models)
    completed_fits = 0
    progress(
        "anomaly start | "
        f"dataset={dataset} repeats={settings.repeats} models={','.join(settings.models)} "
        f"normal_pool={len(all_normal)} test={len(test_features)} total_fits={total_fits}"
    )

    for repeat in range(settings.repeats):
        seed = settings.seeds[repeat % len(settings.seeds)]
        set_global_seed(seed)
        progress(f"anomaly repeat {repeat + 1}/{settings.repeats} | seed={seed}")
        normal_train, normal_calibration = train_test_split(
            all_normal,
            test_size=settings.calibration_size,
            random_state=seed,
            shuffle=True,
        )
        normal_train = _subsample(normal_train, settings.max_normal_train, seed)
        scaler = StandardScaler()
        normal_train_scaled = scaler.fit_transform(normal_train).astype(np.float32)
        normal_calibration_scaled = scaler.transform(normal_calibration).astype(np.float32)
        test_scaled = scaler.transform(test_features).astype(np.float32)

        for model_name in settings.models:
            model_started = time.perf_counter()
            progress(
                f"anomaly fit start {completed_fits + 1}/{total_fits} | "
                f"model={model_name} seed={seed} train={len(normal_train_scaled)} "
                f"calibration={len(normal_calibration_scaled)}"
            )
            model, scores, threshold, train_seconds, inference_seconds = ANOMALY_FITTERS[model_name](
                normal_train_scaled,
                normal_calibration_scaled,
                test_scaled,
                seed,
                settings,
            )
            metrics = anomaly_metrics(
                test_binary,
                scores,
                threshold,
                settings.fpr_targets,
            )
            completed_fits += 1
            progress(
                f"anomaly fit done {completed_fits}/{total_fits} | "
                f"model={model_name} recall={metrics['recall']:.4f} "
                f"fpr={metrics['false_positive_rate']:.4f} "
                f"elapsed={time.perf_counter() - model_started:.1f}s"
            )
            rows.append(
                {
                    "dataset": dataset,
                    "repeat": repeat + 1,
                    "seed": seed,
                    "model": model_name,
                    "normal_train": len(normal_train_scaled),
                    "normal_calibration": len(normal_calibration_scaled),
                    "test_samples": len(test_scaled),
                    "train_seconds": train_seconds,
                    **resource_metrics(model, inference_seconds, len(test_scaled)),
                    **metrics,
                }
            )
            class_rows.extend(
                _per_class_rows(
                    dataset,
                    repeat + 1,
                    model_name,
                    test_labels,
                    class_names,
                    scores,
                    threshold,
                )
            )
            del model
            gc.collect()

    progress(f"anomaly saving tables | output={output_dir}")
    results = pd.DataFrame(rows)
    save_table(results, output_dir / "anomaly_results")
    save_table(pd.DataFrame(class_rows), output_dir / "per_class_detection")
    save_table(summarize_anomaly_results(results), output_dir / "anomaly_summary")
    with (output_dir / "anomaly_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset,
                "class_names": class_names,
                "n_train": int(len(train_features)),
                "n_test": int(len(test_features)),
                **asdict(settings),
                "calibration_note": (
                    "Models are fit on normal_train. Thresholds use only the disjoint "
                    "normal_calibration subset; no attack labels select the threshold."
                ),
            },
            handle,
            indent=2,
        )
    progress(f"anomaly complete | rows={len(results)} output={output_dir}")
    return results


def summarize_anomaly_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated anomaly metrics with 95% confidence intervals."""
    metrics = [
        "roc_auc",
        "average_precision",
        "false_positive_rate",
        "true_positive_rate",
        "precision",
        "recall",
        "f1",
        "train_seconds",
        "model_size_bytes",
        "flops_per_sample",
        "throughput_samples_per_second",
        "process_peak_rss_mb",
    ]
    metrics.extend(
        column for column in results.columns
        if column.startswith("recall_at_") and column not in metrics
    )
    rows = []
    for (dataset, model), group in results.groupby(["dataset", "model"], sort=False):
        row = {"dataset": dataset, "model": model, "runs": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            half_width = (
                float(t.ppf(0.975, len(values) - 1) * std / np.sqrt(len(values)))
                if len(values) > 1
                else 0.0
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci_low"] = mean - half_width
            row[f"{metric}_ci_high"] = mean + half_width
        rows.append(row)
    return pd.DataFrame(rows)
