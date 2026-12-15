"""Dataset-specific SHAP explanations with cross-seed stability analysis."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.preprocessing import StandardScaler

from config import BATCH_SIZE, EPOCHS, PATIENCE, SEED, set_global_seed
from artifact_io import save_table
from experiments import MODEL_KEYS, MatchedCVSettings, fit_model_on_split
from progress import progress
from train_baselines import get_baseline_factories


@dataclass(frozen=True)
class ExplainabilitySettings:
    """Configuration for model-specific, dataset-specific SHAP analysis."""

    model: str
    seeds: tuple[int, ...] = (SEED,)
    background_samples: int = 100
    explanation_samples: int = 200
    max_evals: int = 1000
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    patience: int = PATIENCE
    inner_validation_size: float = 0.1
    model_params: dict[str, dict] = field(default_factory=dict)

    def validate(self) -> None:
        if self.model not in MODEL_KEYS:
            raise ValueError(f"Unknown model {self.model}; choose from {MODEL_KEYS}")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if self.background_samples < 2 or self.explanation_samples < 2:
            raise ValueError("SHAP sample sizes must be at least 2")
        if self.max_evals < 2:
            raise ValueError("max_evals must be at least 2")


def _sample_rows(features, maximum, seed):
    if len(features) <= maximum:
        return features
    generator = np.random.default_rng(seed)
    indices = generator.choice(len(features), maximum, replace=False)
    return features[indices]


def _mean_absolute_shap(values, feature_count: int) -> np.ndarray:
    """Collapse samples, outputs, and singleton channels while retaining features."""
    array = np.asarray(values)
    if array.ndim < 2:
        raise ValueError(f"Unexpected SHAP shape {array.shape}")
    feature_axes = [axis for axis, size in enumerate(array.shape) if size == feature_count]
    feature_axes = [axis for axis in feature_axes if axis != 0] or feature_axes
    if not feature_axes:
        raise ValueError(
            f"No axis in SHAP shape {array.shape} matches {feature_count} features"
        )
    feature_axis = feature_axes[0]
    reduction_axes = tuple(axis for axis in range(array.ndim) if axis != feature_axis)
    return np.mean(np.abs(array), axis=reduction_axes)


def _explain(model_key, model, background, explanation, seed, max_evals):
    import shap

    if model_key == "xgboost":
        import xgboost as xgb

        values = model.get_booster().predict(
            xgb.DMatrix(explanation),
            pred_contribs=True,
        )
        values = values[..., :-1]
    elif model_key == "random_forest":
        values = shap.TreeExplainer(model).shap_values(explanation)
    elif model_key == "logistic":
        values = shap.LinearExplainer(model, background).shap_values(explanation)
    elif model_key in {"mlp", "cnn", "lstm", "cnn_lstm", "attention", "transformer", "cnn_attention"}:
        background_3d = background.reshape(len(background), background.shape[1], 1)
        explanation_3d = explanation.reshape(len(explanation), explanation.shape[1], 1)
        values = shap.GradientExplainer(model, background_3d).shap_values(explanation_3d)
    else:
        explainer = shap.Explainer(
            model.predict_proba,
            background,
            algorithm="permutation",
            seed=seed,
        )
        values = explainer(explanation, max_evals=max_evals).values
    return _mean_absolute_shap(values, explanation.shape[1])


def _stability_rows(rankings: pd.DataFrame) -> list[dict]:
    rows = []
    pivot = rankings.pivot(index="feature", columns="seed", values="rank")
    for seed_a, seed_b in combinations(pivot.columns, 2):
        ranks_a = pivot[seed_a].to_numpy(dtype=float)
        ranks_b = pivot[seed_b].to_numpy(dtype=float)
        spearman = spearmanr(ranks_a, ranks_b)
        kendall = kendalltau(ranks_a, ranks_b)
        rows.append(
            {
                "seed_a": seed_a,
                "seed_b": seed_b,
                "spearman_rho": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue),
                "kendall_tau": float(kendall.statistic),
                "kendall_p": float(kendall.pvalue),
            }
        )
    return rows


def run_explainability_experiment(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    dataset: str,
    class_names: list[str],
    feature_names: list[str],
    output_dir: Path,
    settings: ExplainabilitySettings,
) -> pd.DataFrame:
    """Fit one model per seed and save native-feature SHAP rankings and stability."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    progress(
        "explain start | "
        f"dataset={dataset} model={settings.model} seeds={len(settings.seeds)} "
        f"background={settings.background_samples} explanation={settings.explanation_samples}"
    )

    for seed_index, seed in enumerate(settings.seeds, start=1):
        set_global_seed(seed)
        progress(f"explain seed {seed_index}/{len(settings.seeds)} | seed={seed}")
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_features).astype(np.float32)
        test_scaled = scaler.transform(test_features).astype(np.float32)
        background = _sample_rows(train_scaled, settings.background_samples, seed)
        explanation = _sample_rows(test_scaled, settings.explanation_samples, seed + 1)
        factories = get_baseline_factories(
            len(class_names),
            include_svm=settings.model == "svm",
            model_params=settings.model_params,
        )
        fit_settings = MatchedCVSettings(
            folds=2,
            repeats=1,
            seeds=(seed,),
            models=(settings.model,),
            epochs=settings.epochs,
            batch_size=settings.batch_size,
            patience=settings.patience,
            inner_validation_size=settings.inner_validation_size,
            model_params=settings.model_params,
        )
        fit_started = time.perf_counter()
        progress(f"explain fit start | model={settings.model} seed={seed}")
        display_name, result = fit_model_on_split(
            settings.model,
            factories,
            train_scaled,
            train_labels,
            explanation,
            len(class_names),
            seed,
            fit_settings,
        )
        model = result[0]
        progress(
            f"explain fit done | model={settings.model} seed={seed} "
            f"elapsed={time.perf_counter() - fit_started:.1f}s"
        )
        explain_started = time.perf_counter()
        progress(
            f"explain SHAP start | model={settings.model} seed={seed} "
            f"samples={len(explanation)}"
        )
        importance = _explain(
            settings.model,
            model,
            background,
            explanation,
            seed,
            settings.max_evals,
        )
        progress(
            f"explain SHAP done | model={settings.model} seed={seed} "
            f"elapsed={time.perf_counter() - explain_started:.1f}s"
        )
        ranks = pd.Series(importance).rank(method="average", ascending=False)
        for feature, value, rank in zip(feature_names, importance, ranks):
            rows.append(
                {
                    "dataset": dataset,
                    "model_key": settings.model,
                    "model": display_name,
                    "seed": seed,
                    "feature": feature,
                    "mean_abs_shap": float(value),
                    "rank": float(rank),
                }
            )
        del model
        gc.collect()

    progress(f"explain saving tables | output={output_dir}")
    rankings = pd.DataFrame(rows)
    save_table(rankings, output_dir / "shap_rankings_by_seed")
    summary = (
        rankings.groupby(["dataset", "model_key", "model", "feature"], as_index=False)
        .agg(
            mean_abs_shap=("mean_abs_shap", "mean"),
            std_abs_shap=("mean_abs_shap", "std"),
            mean_rank=("rank", "mean"),
            rank_std=("rank", "std"),
        )
        .sort_values("mean_rank")
    )
    save_table(summary, output_dir / "shap_summary")
    save_table(
        pd.DataFrame(_stability_rows(rankings)),
        output_dir / "shap_rank_stability",
    )
    with (output_dir / "explainability_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset,
                "class_names": class_names,
                "feature_names": feature_names,
                **asdict(settings),
                "interpretation_note": (
                    "Rankings are model- and dataset-specific. Native feature names are "
                    "not pooled across incompatible dataset schemas."
                ),
            },
            handle,
            indent=2,
        )
    progress(f"explain complete | rows={len(rankings)} output={output_dir}")
    return rankings
