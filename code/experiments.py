"""Matched, repeated experiment utilities for paper-grade model comparisons."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from config import BATCH_SIZE, EPOCHS, PATIENCE, SEED, set_global_seed
from artifact_io import save_table
from models import (
    DEEP_VARIANTS,
    build_cnn_attention,
    predict_cnn_attention,
    train_deep_classifier,
)
from operating_metrics import resource_metrics
from progress import progress
from train_baselines import get_baseline_factories

BASELINE_KEYS = {
    "logistic": "Logistic Regression",
    "svm": "SVM (RBF)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
MODEL_KEYS = tuple(BASELINE_KEYS) + DEEP_VARIANTS


@dataclass(frozen=True)
class MatchedCVSettings:
    """Configuration recorded with every matched cross-validation run."""

    folds: int = 5
    repeats: int = 1
    seeds: tuple[int, ...] = (SEED,)
    models: tuple[str, ...] = ("logistic", "random_forest", "xgboost", "cnn_attention")
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    patience: int = PATIENCE
    inner_validation_size: float = 0.1
    model_params: dict[str, dict] = field(default_factory=dict)

    def validate(self) -> None:
        unknown = sorted(set(self.models) - set(MODEL_KEYS))
        if unknown:
            raise ValueError(f"Unknown models {unknown}; choose from {MODEL_KEYS}")
        if self.folds < 2:
            raise ValueError("folds must be at least 2")
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if not 0 < self.inner_validation_size < 0.5:
            raise ValueError("inner_validation_size must be between 0 and 0.5")


def classification_metrics(y_true, y_pred, probabilities=None) -> dict[str, float]:
    """Return aggregate metrics suitable for imbalanced multiclass comparison."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }

    if probabilities is None:
        return metrics

    try:
        if probabilities.shape[1] == 2:
            attack_scores = probabilities[:, 1]
            metrics["roc_auc"] = roc_auc_score(y_true, attack_scores)
            metrics["average_precision"] = average_precision_score(y_true, attack_scores)
        else:
            metrics["roc_auc"] = roc_auc_score(
                y_true, probabilities, average="macro", multi_class="ovr"
            )
    except ValueError:
        metrics["roc_auc"] = np.nan
    return metrics


def _fit_baseline(factory, train_features, train_labels, validation_features):
    model = factory()
    sample_weights = compute_sample_weight(class_weight="balanced", y=train_labels)
    started = time.perf_counter()
    model.fit(train_features, train_labels, sample_weight=sample_weights)
    train_seconds = time.perf_counter() - started

    started = time.perf_counter()
    predictions = model.predict(validation_features)
    inference_seconds = time.perf_counter() - started
    probabilities = (
        model.predict_proba(validation_features)
        if hasattr(model, "predict_proba")
        else None
    )
    return model, predictions, probabilities, train_seconds, inference_seconds


def _fit_deep_variant(
    variant,
    train_features,
    train_labels,
    validation_features,
    n_classes,
    seed,
    settings,
):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    set_global_seed(seed)
    inner_train_x, inner_validation_x, inner_train_y, inner_validation_y = train_test_split(
        train_features,
        train_labels,
        test_size=settings.inner_validation_size,
        random_state=seed,
        stratify=train_labels,
    )
    classes = np.unique(inner_train_y)
    weights = compute_class_weight("balanced", classes=classes, y=inner_train_y)
    class_weights = dict(zip(classes.tolist(), weights.tolist()))

    output_classes = 1 if n_classes == 2 else n_classes
    model = build_cnn_attention(
        train_features.shape[1],
        output_classes,
        variant=variant,
        seed=seed,
        **settings.model_params.get(variant, {}),
    )
    from progress import progress as _progress
    _progress(f"deep fit begin | model={variant} seed={seed} train={len(inner_train_x)} epochs={settings.epochs}")
    started = time.perf_counter()
    train_deep_classifier(
        model,
        inner_train_x,
        inner_train_y,
        class_weight=class_weights,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        patience=settings.patience,
        verbose=0,
        validation_data=(inner_validation_x, inner_validation_y),
        progress_label=f"model={variant} seed={seed}",
    )
    train_seconds = time.perf_counter() - started

    started = time.perf_counter()
    predictions, probabilities = predict_cnn_attention(model, validation_features)
    inference_seconds = time.perf_counter() - started
    return model, predictions, probabilities, train_seconds, inference_seconds


def _model_display_name(model_key: str) -> str:
    if model_key in BASELINE_KEYS:
        return BASELINE_KEYS[model_key]
    return model_key.replace("_", " ").title()


def fit_model_on_split(
    model_key,
    baseline_factories,
    train_features,
    train_labels,
    validation_features,
    n_classes,
    model_seed,
    settings,
):
    if model_key in BASELINE_KEYS:
        display_name = BASELINE_KEYS[model_key]
        result = _fit_baseline(
            baseline_factories[display_name],
            train_features,
            train_labels,
            validation_features,
        )
    else:
        display_name = _model_display_name(model_key)
        result = _fit_deep_variant(
            model_key,
            train_features,
            train_labels,
            validation_features,
            n_classes,
            model_seed,
            settings,
        )
    return display_name, result


def run_matched_cv(
    features: np.ndarray,
    labels: np.ndarray,
    dataset: str,
    class_names: list[str],
    output_dir: Path,
    settings: MatchedCVSettings,
) -> pd.DataFrame:
    """Run all selected models on identical repeated stratified folds."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)
    include_svm = "svm" in settings.models
    baseline_factories = get_baseline_factories(
        n_classes, include_svm, settings.model_params
    )
    rows: list[dict] = []
    total_fits = settings.repeats * settings.folds * len(settings.models)
    completed_fits = 0
    progress(
        "matched start | "
        f"dataset={dataset} samples={len(features)} features={features.shape[1]} "
        f"repeats={settings.repeats} folds={settings.folds} "
        f"models={','.join(settings.models)} total_fits={total_fits}"
    )

    for repeat in range(settings.repeats):
        split_seed = settings.seeds[repeat % len(settings.seeds)]
        progress(
            f"matched repeat {repeat + 1}/{settings.repeats} | split_seed={split_seed}"
        )
        splitter = StratifiedKFold(
            n_splits=settings.folds, shuffle=True, random_state=split_seed
        )
        split_archive = {}

        for fold, (train_index, validation_index) in enumerate(
            splitter.split(features, labels), start=1
        ):
            split_archive[f"train_{fold}"] = train_index
            split_archive[f"validation_{fold}"] = validation_index
            scaler = StandardScaler()
            train_features = scaler.fit_transform(features[train_index]).astype(np.float32)
            validation_features = scaler.transform(features[validation_index]).astype(np.float32)
            train_labels = labels[train_index]
            validation_labels = labels[validation_index]
            progress(
                f"matched fold {fold}/{settings.folds} | "
                f"train={len(train_index)} validation={len(validation_index)}"
            )

            for model_offset, model_key in enumerate(settings.models):
                model_seed = split_seed + fold * 100 + model_offset
                set_global_seed(model_seed)
                model_started = time.perf_counter()
                progress(
                    f"fit start {completed_fits + 1}/{total_fits} | "
                    f"model={model_key} repeat={repeat + 1} fold={fold} seed={model_seed}"
                )
                display_name, result = fit_model_on_split(
                    model_key,
                    baseline_factories,
                    train_features,
                    train_labels,
                    validation_features,
                    n_classes,
                    model_seed,
                    settings,
                )

                model, predictions, probabilities, train_seconds, inference_seconds = result
                metrics = classification_metrics(
                    validation_labels, predictions, probabilities
                )
                completed_fits += 1
                progress(
                    f"fit done {completed_fits}/{total_fits} | "
                    f"model={model_key} repeat={repeat + 1} fold={fold} "
                    f"f1_macro={metrics['f1_macro']:.4f} "
                    f"elapsed={time.perf_counter() - model_started:.1f}s"
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "repeat": repeat + 1,
                        "fold": fold,
                        "split_seed": split_seed,
                        "model_seed": model_seed,
                        "model_key": model_key,
                        "model": display_name,
                        "n_train": len(train_index),
                        "n_validation": len(validation_index),
                        "train_seconds": train_seconds,
                        "inference_ms_per_sample": (
                            inference_seconds * 1000 / len(validation_index)
                        ),
                        **resource_metrics(model, inference_seconds, len(validation_index)),
                        **metrics,
                    }
                )
                del model
                gc.collect()

        np.savez_compressed(
            output_dir / f"splits_repeat_{repeat + 1}_seed_{split_seed}.npz",
            **split_archive,
        )
        progress(
            f"matched repeat saved {repeat + 1}/{settings.repeats} | "
            f"seed={split_seed}"
        )

    progress(f"matched saving tables | output={output_dir}")
    results = pd.DataFrame(rows)
    save_table(results, output_dir / "fold_results")
    summary = summarize_results(results)
    save_table(summary, output_dir / "summary")
    statistics = matched_statistics(results)
    save_table(statistics["paired_tests"], output_dir / "paired_tests")
    corrected_tests = corrected_repeated_statistics(results)
    save_table(corrected_tests, output_dir / "corrected_repeated_tests")
    if statistics["nemenyi"] is not None:
        save_table(
            statistics["nemenyi"],
            output_dir / "nemenyi_p_values",
            index=True,
        )
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset,
                "class_names": class_names,
                "n_samples": int(len(features)),
                "n_features": int(features.shape[1]),
                **asdict(settings),
                "friedman": statistics["friedman"],
                "statistical_note": (
                    "Friedman, Nemenyi, and Wilcoxon fold-level outputs are paired "
                    "diagnostics. corrected_repeated_tests.csv applies the "
                    "Nadeau-Bengio variance correction for repeated cross-validation."
                ),
            },
            handle,
            indent=2,
        )
    progress(f"matched complete | rows={len(results)} output={output_dir}")
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold results with t-based 95% confidence intervals."""
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "f1_weighted",
        "mcc",
        "roc_auc",
        "train_seconds",
        "inference_ms_per_sample",
        "parameters",
        "flops_per_sample",
        "model_size_bytes",
        "throughput_samples_per_second",
        "process_peak_rss_mb",
    ]
    rows = []
    for (dataset, model_key, model), group in results.groupby(
        ["dataset", "model_key", "model"], sort=False
    ):
        row = {
            "dataset": dataset,
            "model_key": model_key,
            "model": model,
            "runs": len(group),
        }
        for metric in metric_columns:
            if metric not in group:
                continue
            values = group[metric].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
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


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running_max = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def corrected_repeated_statistics(
    results: pd.DataFrame,
    metric: str = "f1_macro",
) -> pd.DataFrame:
    """Pairwise Nadeau-Bengio corrected tests for repeated cross-validation."""
    index_columns = ["dataset", "split_seed", "fold"]
    pivot = results.pivot_table(
        index=index_columns,
        columns="model",
        values=metric,
        aggfunc="first",
    ).dropna()
    if pivot.empty:
        return pd.DataFrame()

    split_sizes = (
        results.drop_duplicates(index_columns)
        .set_index(index_columns)[["n_train", "n_validation"]]
        .reindex(pivot.index)
    )
    test_train_ratio = float(
        (split_sizes["n_validation"] / split_sizes["n_train"]).mean()
    )
    rows = []
    for model_a, model_b in combinations(pivot.columns, 2):
        differences = (pivot[model_a] - pivot[model_b]).to_numpy(dtype=float)
        blocks = len(differences)
        mean_difference = float(differences.mean())
        variance = float(differences.var(ddof=1)) if blocks > 1 else 0.0
        correction = (1 / blocks) + test_train_ratio
        standard_error = float(np.sqrt(correction * variance))
        if blocks > 1 and standard_error > 0:
            statistic = mean_difference / standard_error
            p_value = float(2 * t.sf(abs(statistic), df=blocks - 1))
            half_width = float(t.ppf(0.975, blocks - 1) * standard_error)
            effect_dz = mean_difference / np.sqrt(variance)
        else:
            statistic = 0.0
            p_value = 1.0
            half_width = 0.0
            effect_dz = 0.0
        rows.append(
            {
                "metric": metric,
                "model_a": model_a,
                "model_b": model_b,
                "blocks": blocks,
                "test_train_ratio": test_train_ratio,
                "mean_difference": mean_difference,
                "ci_low": mean_difference - half_width,
                "ci_high": mean_difference + half_width,
                "effect_dz": float(effect_dz),
                "corrected_t": float(statistic),
                "p_value": p_value,
            }
        )
    corrected = pd.DataFrame(rows)
    if len(corrected):
        corrected["p_holm"] = _holm_adjust(corrected["p_value"].tolist())
    return corrected


def matched_statistics(results: pd.DataFrame, metric: str = "f1_macro") -> dict:
    """Compute paired diagnostics across common repeat-fold blocks."""
    pivot = results.pivot_table(
        index=["dataset", "split_seed", "fold"],
        columns="model",
        values=metric,
        aggfunc="first",
    ).dropna()
    paired_rows = []
    for model_a, model_b in combinations(pivot.columns, 2):
        differences = (pivot[model_a] - pivot[model_b]).to_numpy(dtype=float)
        nonzero = differences[differences != 0]
        if len(nonzero):
            _, p_value = wilcoxon(differences, alternative="two-sided")
            rank_biserial = float(
                (np.sum(nonzero > 0) - np.sum(nonzero < 0)) / len(nonzero)
            )
        else:
            p_value = 1.0
            rank_biserial = 0.0
        paired_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "blocks": len(differences),
                "mean_difference": float(differences.mean()),
                "median_difference": float(np.median(differences)),
                "rank_biserial": rank_biserial,
                "p_value": float(p_value),
            }
        )

    paired = pd.DataFrame(paired_rows)
    if len(paired):
        paired["p_holm"] = _holm_adjust(paired["p_value"].tolist())

    friedman = None
    nemenyi = None
    if pivot.shape[1] >= 3 and len(pivot) >= 2:
        statistic, p_value = friedmanchisquare(
            *(pivot[column].to_numpy() for column in pivot.columns)
        )
        friedman = {
            "metric": metric,
            "blocks": int(len(pivot)),
            "models": pivot.columns.tolist(),
            "statistic": float(statistic),
            "p_value": float(p_value),
        }
        try:
            import scikit_posthocs as sp

            nemenyi = sp.posthoc_nemenyi_friedman(pivot)
        except ImportError:
            nemenyi = None

    return {"paired_tests": paired, "friedman": friedman, "nemenyi": nemenyi}
