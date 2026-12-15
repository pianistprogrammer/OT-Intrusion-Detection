"""Leave-one-attack-family-out experiments for unknown-attack detection."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import recall_score
from sklearn.preprocessing import StandardScaler

from config import BATCH_SIZE, EPOCHS, PATIENCE, SEED, set_global_seed
from artifact_io import save_table
from experiments import (
    BASELINE_KEYS,
    MODEL_KEYS,
    classification_metrics,
    fit_model_on_split,
)
from train_baselines import get_baseline_factories
from operating_metrics import recall_at_fixed_fpr, resource_metrics
from progress import progress
from utils import normal_class_index


@dataclass(frozen=True)
class OpenSetSettings:
    """Configuration for repeated leave-one-attack-family-out evaluation."""

    repeats: int = 5
    seeds: tuple[int, ...] = (42, 123, 456, 789, 999)
    models: tuple[str, ...] = ("logistic", "random_forest", "xgboost", "cnn_attention")
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    patience: int = PATIENCE
    inner_validation_size: float = 0.1
    families: tuple[str, ...] | None = None
    fpr_targets: tuple[float, ...] = (0.001, 0.01, 0.05)
    model_params: dict[str, dict] = field(default_factory=dict)

    def validate(self) -> None:
        unknown = sorted(set(self.models) - set(MODEL_KEYS))
        if unknown:
            raise ValueError(f"Unknown models {unknown}; choose from {MODEL_KEYS}")
        if self.repeats < 1 or not self.seeds:
            raise ValueError("repeats and seeds must be non-empty")
        if not 0 < self.inner_validation_size < 0.5:
            raise ValueError("inner_validation_size must be between 0 and 0.5")
        if not self.fpr_targets or any(not 0 < target < 1 for target in self.fpr_targets):
            raise ValueError("fpr_targets must contain values between 0 and 1")


def _group_labels(class_names, normal_index, family_lookup):
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(class_names):
        if index == normal_index:
            continue
        normalized = str(name).strip().casefold()
        family = family_lookup.get(normalized, str(name))
        groups.setdefault(family, []).append(index)
    return groups


def _cicids_family(name):
    normalized = str(name).strip().casefold()
    if "ddos" in normalized or normalized.startswith("dos "):
        return "Denial of Service"
    if "web attack" in normalized:
        return "Web Attacks"
    if "patator" in normalized:
        return "Credential Attacks"
    if "portscan" in normalized:
        return "Reconnaissance"
    if normalized == "bot":
        return "Botnet"
    if normalized in {"heartbleed", "infiltration"}:
        return "Rare Intrusions"
    return str(name)


def attack_family_groups(dataset: str, class_names: list[str]) -> dict[str, list[int]]:
    """Map dataset labels to attack families used by the holdout protocol."""
    normal_index = normal_class_index(class_names)
    if dataset == "unsw_nb15":
        family_lookup = {
            "analysis": "Reconnaissance",
            "reconnaissance": "Reconnaissance",
            "backdoor": "Exploitation",
            "exploits": "Exploitation",
            "shellcode": "Exploitation",
            "worms": "Exploitation",
            "dos": "Denial of Service",
            "fuzzers": "Fuzzing",
            "generic": "Generic",
        }
        return _group_labels(class_names, normal_index, family_lookup)
    if dataset != "cicids":
        return {
            str(name): [index]
            for index, name in enumerate(class_names)
            if index != normal_index
        }

    groups: dict[str, list[int]] = {}
    for index, name in enumerate(class_names):
        if index == normal_index:
            continue
        family = _cicids_family(name)
        groups.setdefault(family, []).append(index)
    return groups


def _selected_families(all_families, requested):
    if requested is None:
        return all_families
    missing = sorted(set(requested) - set(all_families))
    if missing:
        raise ValueError(
            f"Unknown families {missing}; available families are {sorted(all_families)}"
        )
    return {name: all_families[name] for name in requested}


def run_open_set_experiment(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    dataset: str,
    class_names: list[str],
    output_dir: Path,
    settings: OpenSetSettings,
) -> pd.DataFrame:
    """Withhold each attack family from training and test it against normal traffic."""
    settings.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    normal_index = normal_class_index(class_names)
    families = _selected_families(
        attack_family_groups(dataset, class_names), settings.families
    )
    baseline_factories = get_baseline_factories(
        n_classes=2,
        include_svm="svm" in settings.models,
        model_params=settings.model_params,
    )
    rows = []
    total_fits = settings.repeats * len(families) * len(settings.models)
    completed_fits = 0
    progress(
        "open-set start | "
        f"dataset={dataset} families={len(families)} repeats={settings.repeats} "
        f"models={','.join(settings.models)} total_fits={total_fits}"
    )

    for repeat in range(settings.repeats):
        split_seed = settings.seeds[repeat % len(settings.seeds)]
        progress(
            f"open-set repeat {repeat + 1}/{settings.repeats} | split_seed={split_seed}"
        )
        for family_offset, (family, family_indices) in enumerate(families.items()):
            train_mask = ~np.isin(train_labels, family_indices)
            test_mask = (test_labels == normal_index) | np.isin(test_labels, family_indices)
            family_train_x = train_features[train_mask]
            family_train_y = (train_labels[train_mask] != normal_index).astype(int)
            family_test_x = test_features[test_mask]
            family_test_y = (test_labels[test_mask] != normal_index).astype(int)

            if not family_test_y.any():
                progress(f"open-set family skipped | family={family} no test attacks")
                continue

            progress(
                f"open-set family {family_offset + 1}/{len(families)} | "
                f"family={family} train={len(family_train_y)} test={len(family_test_y)}"
            )

            scaler = StandardScaler()
            family_train_x = scaler.fit_transform(family_train_x).astype(np.float32)
            family_test_x = scaler.transform(family_test_x).astype(np.float32)

            for model_offset, model_key in enumerate(settings.models):
                model_seed = split_seed + family_offset * 100 + model_offset
                set_global_seed(model_seed)
                model_started = time.perf_counter()
                progress(
                    f"open-set fit start {completed_fits + 1}/{total_fits} | "
                    f"family={family} model={model_key} seed={model_seed}"
                )
                display_name, result = fit_model_on_split(
                    model_key,
                    baseline_factories,
                    family_train_x,
                    family_train_y,
                    family_test_x,
                    2,
                    model_seed,
                    settings,
                )
                model, predictions, probabilities, train_seconds, inference_seconds = result
                metrics = classification_metrics(family_test_y, predictions, probabilities)
                fixed_fpr_metrics = (
                    recall_at_fixed_fpr(
                        family_test_y,
                        probabilities[:, 1],
                        settings.fpr_targets,
                    )
                    if probabilities is not None
                    else {}
                )
                completed_fits += 1
                progress(
                    f"open-set fit done {completed_fits}/{total_fits} | "
                    f"family={family} model={model_key} unknown_recall="
                    f"{recall_score(family_test_y, predictions, zero_division=0):.4f} "
                    f"elapsed={time.perf_counter() - model_started:.1f}s"
                )
                normal_mask = family_test_y == 0
                attack_mask = family_test_y == 1
                rows.append(
                    {
                        "dataset": dataset,
                        "family": family,
                        "held_out_labels": ", ".join(
                            str(class_names[index]) for index in family_indices
                        ),
                        "repeat": repeat + 1,
                        "split_seed": split_seed,
                        "model_seed": model_seed,
                        "model_key": model_key,
                        "model": display_name,
                        "known_attack_train": int(family_train_y.sum()),
                        "normal_train": int((family_train_y == 0).sum()),
                        "unknown_attack_test": int(attack_mask.sum()),
                        "normal_test": int(normal_mask.sum()),
                        "unknown_recall": recall_score(
                            family_test_y, predictions, zero_division=0
                        ),
                        "false_positive_rate": float(predictions[normal_mask].mean()),
                        "train_seconds": train_seconds,
                        "inference_ms_per_sample": (
                            inference_seconds * 1000 / len(family_test_y)
                        ),
                        **resource_metrics(model, inference_seconds, len(family_test_y)),
                        **fixed_fpr_metrics,
                        **metrics,
                    }
                )
                del model
                gc.collect()

    progress(f"open-set saving tables | output={output_dir}")
    results = pd.DataFrame(rows)
    save_table(results, output_dir / "open_set_results")
    save_table(summarize_open_set(results), output_dir / "open_set_summary")
    with (output_dir / "open_set_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset,
                "class_names": class_names,
                "family_mapping": {
                    family: [class_names[index] for index in indices]
                    for family, indices in families.items()
                },
                **asdict(settings),
                "protocol_note": (
                    "Every held-out family is absent from classifier training and model "
                    "selection. Testing uses untouched normal traffic and that family only."
                ),
            },
            handle,
            indent=2,
        )
    progress(f"open-set complete | rows={len(results)} output={output_dir}")
    return results


def summarize_open_set(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated unknown-family operating metrics."""
    metrics = [
        "unknown_recall",
        "false_positive_rate",
        "balanced_accuracy",
        "f1_macro",
        "mcc",
        "roc_auc",
        "train_seconds",
        "inference_ms_per_sample",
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
    for (dataset, family, model_key, model), group in results.groupby(
        ["dataset", "family", "model_key", "model"], sort=False
    ):
        row = {
            "dataset": dataset,
            "family": family,
            "model_key": model_key,
            "model": model,
            "runs": len(group),
        }
        for metric in metrics:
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
