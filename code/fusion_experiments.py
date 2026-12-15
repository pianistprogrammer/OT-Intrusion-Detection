"""Validation-tuned classifier and autoencoder fusion under family holdout."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import BATCH_SIZE, EPOCHS, PATIENCE, set_global_seed
from artifact_io import save_table
from experiments import MODEL_KEYS, classification_metrics, fit_model_on_split
from models import get_anomaly_scores, train_autoencoder
from open_set_experiments import attack_family_groups
from operating_metrics import (
    model_size_bytes,
    model_flops,
    process_peak_rss_mb,
    recall_at_fixed_fpr,
    trainable_parameter_count,
)
from progress import progress
from train_baselines import get_baseline_factories
from utils import normal_class_index


@dataclass(frozen=True)
class FusionSettings:
    """Configuration for held-out-family late-fusion experiments."""

    repeats: int = 5
    seeds: tuple[int, ...] = (42, 123, 456, 789, 999)
    models: tuple[str, ...] = ("xgboost", "cnn_attention")
    families: tuple[str, ...] | None = None
    calibration_size: float = 0.2
    alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    fpr_targets: tuple[float, ...] = (0.001, 0.01, 0.05)
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    patience: int = PATIENCE
    inner_validation_size: float = 0.1
    model_params: dict[str, dict] = field(default_factory=dict)

    def validate(self) -> None:
        unknown = sorted(set(self.models) - set(MODEL_KEYS))
        if unknown:
            raise ValueError(f"Unknown models {unknown}; choose from {MODEL_KEYS}")
        if self.repeats < 1 or not self.seeds:
            raise ValueError("repeats and seeds must be non-empty")
        if not 0 < self.calibration_size < 0.5:
            raise ValueError("calibration_size must be between 0 and 0.5")
        if not self.alpha_grid or any(not 0 <= alpha <= 1 for alpha in self.alpha_grid):
            raise ValueError("alpha_grid values must be between 0 and 1")
        if not self.fpr_targets or any(not 0 < target < 1 for target in self.fpr_targets):
            raise ValueError("fpr_targets must contain values between 0 and 1")


def _select_families(dataset, class_names, requested):
    families = attack_family_groups(dataset, class_names)
    if requested is None:
        return families
    missing = sorted(set(requested) - set(families))
    if missing:
        raise ValueError(f"Unknown families {missing}; available: {sorted(families)}")
    return {name: families[name] for name in requested}


def _normal_percentiles(reference_normal_scores, scores):
    reference = np.sort(np.asarray(reference_normal_scores, dtype=float))
    if not len(reference):
        raise ValueError("Normal calibration scores are required for fusion")
    return np.searchsorted(reference, scores, side="right") / len(reference)


def _best_threshold(labels, scores):
    quantiles = np.linspace(0, 1, min(201, len(scores) + 1))
    candidates = np.unique(np.quantile(scores, quantiles))
    best = (-np.inf, 0.5)
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        objective = f1_score(labels, predictions, average="macro", zero_division=0)
        if objective > best[0]:
            best = (float(objective), float(threshold))
    return best[1], best[0]


def _select_fusion(calibration_labels, classifier_scores, anomaly_scores, alpha_grid):
    rows = []
    for alpha in alpha_grid:
        combined = alpha * classifier_scores + (1 - alpha) * anomaly_scores
        threshold, objective = _best_threshold(calibration_labels, combined)
        rows.append((objective, alpha, threshold))
    objective, alpha, threshold = max(rows, key=lambda row: (row[0], -abs(row[1] - 0.5)))
    return float(alpha), float(threshold), float(objective)


def _evaluation_row(
    metadata,
    mode,
    alpha,
    threshold,
    calibration_objective,
    labels,
    scores,
    resources,
    fpr_targets,
):
    predictions = (scores >= threshold).astype(int)
    probabilities = np.column_stack([1 - scores, scores])
    normal_mask = labels == 0
    return {
        **metadata,
        "mode": mode,
        "alpha_classifier": alpha,
        "alpha_autoencoder": 1 - alpha,
        "threshold": threshold,
        "calibration_f1_macro": calibration_objective,
        "unknown_attack_test": int((labels == 1).sum()),
        "normal_test": int(normal_mask.sum()),
        "unknown_recall": recall_score(labels, predictions, zero_division=0),
        "false_positive_rate": float(predictions[normal_mask].mean()),
        **resources,
        "inference_ms_per_sample": resources["inference_seconds"] * 1000 / len(labels),
        "throughput_samples_per_second": (
            len(labels) / resources["inference_seconds"]
            if resources["inference_seconds"] > 0
            else np.inf
        ),
        "process_peak_rss_mb": process_peak_rss_mb(),
        **recall_at_fixed_fpr(labels, scores, fpr_targets),
        **classification_metrics(labels, predictions, probabilities),
    }


def run_fusion_experiment(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    dataset: str,
    class_names: list[str],
    output_dir: Path,
    settings: FusionSettings,
) -> pd.DataFrame:
    """Compare calibrated classifier, autoencoder, and fusion on unseen families."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    normal_index = normal_class_index(class_names)
    families = _select_families(dataset, class_names, settings.families)
    factories = get_baseline_factories(
        2,
        include_svm="svm" in settings.models,
        model_params=settings.model_params,
    )
    rows = []
    selection_rows = []
    total_model_fits = settings.repeats * len(families) * len(settings.models)
    completed_model_fits = 0
    progress(
        "fusion start | "
        f"dataset={dataset} families={len(families)} repeats={settings.repeats} "
        f"models={','.join(settings.models)} classifier_fits={total_model_fits}"
    )

    for repeat in range(settings.repeats):
        seed = settings.seeds[repeat % len(settings.seeds)]
        progress(f"fusion repeat {repeat + 1}/{settings.repeats} | seed={seed}")
        for family_offset, (family, family_indices) in enumerate(families.items()):
            train_mask = ~np.isin(train_labels, family_indices)
            test_mask = (test_labels == normal_index) | np.isin(test_labels, family_indices)
            available_x = train_features[train_mask]
            available_y = (train_labels[train_mask] != normal_index).astype(int)
            family_test_x = test_features[test_mask]
            family_test_y = (test_labels[test_mask] != normal_index).astype(int)
            if not family_test_y.any() or len(np.unique(available_y)) != 2:
                progress(
                    f"fusion family skipped | family={family} "
                    "missing test attacks or binary training classes"
                )
                continue

            progress(
                f"fusion family {family_offset + 1}/{len(families)} | "
                f"family={family} available={len(available_y)} test={len(family_test_y)}"
            )

            fit_x, calibration_x, fit_y, calibration_y = train_test_split(
                available_x,
                available_y,
                test_size=settings.calibration_size,
                random_state=seed,
                stratify=available_y,
            )
            scaler = StandardScaler()
            fit_x = scaler.fit_transform(fit_x).astype(np.float32)
            calibration_x = scaler.transform(calibration_x).astype(np.float32)
            family_test_x = scaler.transform(family_test_x).astype(np.float32)
            evaluation_x = np.vstack([calibration_x, family_test_x])

            set_global_seed(seed + family_offset * 1000)
            ae_total_started = time.perf_counter()
            ae_started = time.perf_counter()
            progress(
                f"fusion autoencoder start | family={family} seed={seed} "
                f"fit={len(fit_x)} calibration={len(calibration_x)}"
            )
            autoencoder, _ = train_autoencoder(
                fit_x,
                fit_y,
                validation_normal=calibration_x[calibration_y == 0],
                epochs=settings.epochs,
                batch_size=settings.batch_size,
                patience=settings.patience,
                verbose=0,
                progress_label=f"fusion autoencoder family={family} seed={seed}",
            )
            ae_train_seconds = time.perf_counter() - ae_started
            ae_started = time.perf_counter()
            anomaly_scores = get_anomaly_scores(autoencoder, evaluation_x)
            ae_inference_seconds = time.perf_counter() - ae_started
            progress(
                f"fusion autoencoder done | family={family} "
                f"elapsed={time.perf_counter() - ae_total_started:.1f}s"
            )
            split_at = len(calibration_x)
            calibration_ae_raw = anomaly_scores[:split_at]
            test_ae_raw = anomaly_scores[split_at:]
            normal_reference = calibration_ae_raw[calibration_y == 0]
            calibration_ae = _normal_percentiles(normal_reference, calibration_ae_raw)
            test_ae = _normal_percentiles(normal_reference, test_ae_raw)

            for model_offset, model_key in enumerate(settings.models):
                model_seed = seed + family_offset * 100 + model_offset
                model_started = time.perf_counter()
                progress(
                    f"fusion classifier start {completed_model_fits + 1}/{total_model_fits} | "
                    f"family={family} model={model_key} seed={model_seed}"
                )
                display_name, result = fit_model_on_split(
                    model_key,
                    factories,
                    fit_x,
                    fit_y,
                    evaluation_x,
                    2,
                    model_seed,
                    settings,
                )
                model, _, probabilities, classifier_train_seconds, classifier_inference = result
                classifier_scores = probabilities[:, 1]
                calibration_classifier = classifier_scores[:split_at]
                test_classifier = classifier_scores[split_at:]

                classifier_threshold, classifier_objective = _best_threshold(
                    calibration_y, calibration_classifier
                )
                ae_threshold, ae_objective = _best_threshold(calibration_y, calibration_ae)
                alpha, fusion_threshold, fusion_objective = _select_fusion(
                    calibration_y,
                    calibration_classifier,
                    calibration_ae,
                    settings.alpha_grid,
                )
                completed_model_fits += 1
                progress(
                    f"fusion classifier done {completed_model_fits}/{total_model_fits} | "
                    f"family={family} model={model_key} alpha={alpha:.2f} "
                    f"calibration_f1={fusion_objective:.4f} "
                    f"elapsed={time.perf_counter() - model_started:.1f}s"
                )
                test_fused = alpha * test_classifier + (1 - alpha) * test_ae
                held_out = ", ".join(str(class_names[index]) for index in family_indices)
                classifier_size = model_size_bytes(model)
                ae_size = model_size_bytes(autoencoder)
                classifier_parameters = trainable_parameter_count(model)
                ae_parameters = trainable_parameter_count(autoencoder)
                classifier_flops = model_flops(model)
                ae_flops = model_flops(autoencoder)

                configurations = (
                    (
                        "classifier_only",
                        1.0,
                        classifier_threshold,
                        classifier_objective,
                        test_classifier,
                        classifier_train_seconds,
                        classifier_inference,
                        classifier_parameters,
                        classifier_size,
                        classifier_flops,
                    ),
                    (
                        "autoencoder_only",
                        0.0,
                        ae_threshold,
                        ae_objective,
                        test_ae,
                        ae_train_seconds,
                        ae_inference_seconds,
                        ae_parameters,
                        ae_size,
                        ae_flops,
                    ),
                    (
                        "fused",
                        alpha,
                        fusion_threshold,
                        fusion_objective,
                        test_fused,
                        classifier_train_seconds + ae_train_seconds,
                        classifier_inference + ae_inference_seconds,
                        classifier_parameters + ae_parameters,
                        classifier_size + ae_size,
                        float(np.nansum([classifier_flops, ae_flops])),
                    ),
                )
                metadata = {
                    "dataset": dataset,
                    "family": family,
                    "held_out_labels": held_out,
                    "repeat": repeat + 1,
                    "seed": model_seed,
                    "model_key": model_key,
                    "model": display_name,
                }
                for (
                    mode,
                    mode_alpha,
                    mode_threshold,
                    mode_objective,
                    mode_scores,
                    mode_train_seconds,
                    mode_inference_seconds,
                    mode_parameters,
                    mode_size,
                    mode_flops,
                ) in configurations:
                    rows.append(
                        _evaluation_row(
                            metadata,
                            mode,
                            mode_alpha,
                            mode_threshold,
                            mode_objective,
                            family_test_y,
                            mode_scores,
                            {
                                "parameters": mode_parameters,
                                "model_size_bytes": mode_size,
                                "flops_per_sample": mode_flops,
                                "train_seconds": mode_train_seconds,
                                "inference_seconds": mode_inference_seconds,
                            },
                            settings.fpr_targets,
                        )
                    )
                selection_rows.append(
                    {
                        "dataset": dataset,
                        "family": family,
                        "repeat": repeat + 1,
                        "model_key": model_key,
                        "alpha": alpha,
                        "threshold": fusion_threshold,
                        "calibration_f1_macro": fusion_objective,
                    }
                )
                del model
                gc.collect()
            del autoencoder
            gc.collect()

    progress(f"fusion saving tables | output={output_dir}")
    results = pd.DataFrame(rows)
    save_table(results, output_dir / "fusion_results")
    save_table(pd.DataFrame(selection_rows), output_dir / "fusion_selection")
    with (output_dir / "fusion_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset,
                "class_names": class_names,
                "family_mapping": {
                    family: [class_names[index] for index in indices]
                    for family, indices in families.items()
                },
                **asdict(settings),
                "score_equation": "s_fused = alpha*p_classifier + (1-alpha)*percentile_AE",
                "selection_note": (
                    "Alpha and threshold maximize macro F1 on known-family calibration "
                    "data. The held-out family is absent from fitting and selection."
                ),
            },
            handle,
            indent=2,
        )
    progress(f"fusion complete | rows={len(results)} output={output_dir}")
    return results
