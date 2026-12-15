"""Bounded, equal-budget hyperparameter selection on training data only."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import BATCH_SIZE, EPOCHS, PATIENCE, SEED, set_global_seed
from artifact_io import save_table
from experiments import MODEL_KEYS, MatchedCVSettings, classification_metrics, fit_model_on_split
from operating_metrics import resource_metrics
from progress import progress
from train_baselines import get_baseline_factories


BASELINE_SEARCH_SPACES = {
    "logistic": [
        {"regularization": 0.1},
        {"regularization": 0.5},
        {"regularization": 1.0},
        {"regularization": 5.0},
    ],
    "svm": [
        {"regularization": 0.5, "gamma": "scale"},
        {"regularization": 1.0, "gamma": "scale"},
        {"regularization": 5.0, "gamma": "scale"},
        {"regularization": 1.0, "gamma": "auto"},
    ],
    "random_forest": [
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 2},
    ],
    "xgboost": [
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1},
        {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05},
        {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05},
        {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ],
}

DEEP_SEARCH_SPACE = [
    {
        "learning_rate": 0.001,
        "dense_units": [128, 64],
        "classifier_dropout": 0.4,
        "recurrent_units": 64,
    },
    {
        "learning_rate": 0.0003,
        "dense_units": [128, 64],
        "classifier_dropout": 0.4,
        "recurrent_units": 64,
    },
    {
        "learning_rate": 0.001,
        "dense_units": [64, 32],
        "classifier_dropout": 0.3,
        "recurrent_units": 32,
    },
    {
        "learning_rate": 0.0003,
        "dense_units": [256, 64],
        "classifier_dropout": 0.5,
        "recurrent_units": 128,
    },
]


@dataclass(frozen=True)
class TuningSettings:
    """Configuration for equal-budget holdout model selection."""

    model: str
    seed: int = SEED
    validation_size: float = 0.2
    candidate_limit: int = 4
    metric: str = "f1_macro"
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    patience: int = PATIENCE
    inner_validation_size: float = 0.1

    def validate(self) -> None:
        if self.model not in MODEL_KEYS:
            raise ValueError(f"Unknown model {self.model}; choose from {MODEL_KEYS}")
        if not 0 < self.validation_size < 0.5:
            raise ValueError("validation_size must be between 0 and 0.5")
        if not 1 <= self.candidate_limit <= 4:
            raise ValueError("candidate_limit must be between 1 and 4")
        if self.metric not in {"f1_macro", "balanced_accuracy", "mcc"}:
            raise ValueError("metric must be f1_macro, balanced_accuracy, or mcc")


def model_search_space(model_key: str) -> list[dict]:
    """Return the auditable four-candidate search space for a model."""
    if model_key in BASELINE_SEARCH_SPACES:
        return BASELINE_SEARCH_SPACES[model_key]
    if model_key in MODEL_KEYS:
        return DEEP_SEARCH_SPACE
    raise ValueError(f"Unknown model {model_key}; choose from {MODEL_KEYS}")


def run_tuning_experiment(
    features: np.ndarray,
    labels: np.ndarray,
    dataset: str,
    class_names: list[str],
    output_dir: Path,
    settings: TuningSettings,
) -> pd.DataFrame:
    """Select one model configuration using a fixed training-only validation split."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_x, validation_x, train_y, validation_y = train_test_split(
        features,
        labels,
        test_size=settings.validation_size,
        random_state=settings.seed,
        stratify=labels,
    )
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x).astype(np.float32)
    validation_x = scaler.transform(validation_x).astype(np.float32)
    candidates = model_search_space(settings.model)[:settings.candidate_limit]
    rows = []
    progress(
        "tuning start | "
        f"dataset={dataset} model={settings.model} seed={settings.seed} "
        f"candidates={len(candidates)} train={len(train_y)} validation={len(validation_y)}"
    )

    for candidate_index, parameters in enumerate(candidates, start=1):
        candidate_started = time.perf_counter()
        progress(
            f"tuning candidate start {candidate_index}/{len(candidates)} | "
            f"model={settings.model} params={json.dumps(parameters, sort_keys=True)}"
        )
        model_params = {settings.model: parameters}
        factories = get_baseline_factories(
            len(class_names),
            include_svm=settings.model == "svm",
            model_params=model_params,
        )
        fit_settings = MatchedCVSettings(
            folds=2,
            repeats=1,
            seeds=(settings.seed,),
            models=(settings.model,),
            epochs=settings.epochs,
            batch_size=settings.batch_size,
            patience=settings.patience,
            inner_validation_size=settings.inner_validation_size,
            model_params=model_params,
        )
        set_global_seed(settings.seed)
        display_name, result = fit_model_on_split(
            settings.model,
            factories,
            train_x,
            train_y,
            validation_x,
            len(class_names),
            settings.seed,
            fit_settings,
        )
        model, predictions, probabilities, train_seconds, inference_seconds = result
        metrics = classification_metrics(validation_y, predictions, probabilities)
        progress(
            f"tuning candidate done {candidate_index}/{len(candidates)} | "
            f"model={settings.model} {settings.metric}={metrics[settings.metric]:.4f} "
            f"fit_seconds={train_seconds:.1f} elapsed={time.perf_counter() - candidate_started:.1f}s"
        )
        rows.append(
            {
                "dataset": dataset,
                "model_key": settings.model,
                "model": display_name,
                "candidate": candidate_index,
                "parameters_json": json.dumps(parameters, sort_keys=True),
                "n_train": len(train_y),
                "n_validation": len(validation_y),
                "train_seconds": train_seconds,
                "inference_ms_per_sample": inference_seconds * 1000 / len(validation_y),
                **resource_metrics(model, inference_seconds, len(validation_y)),
                **metrics,
            }
        )
        del model
        gc.collect()

    results = pd.DataFrame(rows)
    results = results.sort_values(
        [settings.metric, "train_seconds"],
        ascending=[False, True],
    ).reset_index(drop=True)
    results["selected"] = False
    results.loc[0, "selected"] = True
    progress(
        "tuning selected | "
        f"model={settings.model} candidate={int(results.loc[0, 'candidate'])} "
        f"{settings.metric}={float(results.loc[0, settings.metric]):.4f}"
    )
    progress(f"tuning saving tables | output={output_dir}")
    save_table(results, output_dir / "tuning_results")
    best_parameters = json.loads(results.loc[0, "parameters_json"])
    with (output_dir / "best_model_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_params": {settings.model: best_parameters},
                "selection": {
                    "dataset": dataset,
                    "metric": settings.metric,
                    "score": float(results.loc[0, settings.metric]),
                    "seed": settings.seed,
                    "candidate_budget": len(candidates),
                    "validation_size": settings.validation_size,
                },
            },
            handle,
            indent=2,
        )
    with (output_dir / "search_space.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": settings.model,
                "candidate_budget": len(candidates),
                "candidates": candidates,
            },
            handle,
            indent=2,
        )
    progress(f"tuning complete | output={output_dir}")
    return results
