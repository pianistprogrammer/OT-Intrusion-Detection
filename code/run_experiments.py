"""Command-line entry point for matched and calibrated IDS experiments."""

from __future__ import annotations

import os
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("OMP_NUM_THREADS", "6")

# Force TF to initialize its thread pool before sklearn/XGBoost load OpenMP,
# which avoids a macOS deadlock between TF's and OpenMP's global mutexes.
import tensorflow as _tf
_tf.constant(0)

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from anomaly_experiments import ANOMALY_MODELS, AnomalySettings, run_anomaly_experiment
from config import RESULTS_DIR, validate_data_dir
from experiments import MODEL_KEYS, MatchedCVSettings, run_matched_cv
from explainability_experiments import (
    ExplainabilitySettings,
    run_explainability_experiment,
)
from fusion_experiments import FusionSettings, run_fusion_experiment
from open_set_experiments import (
    OpenSetSettings,
    attack_family_groups,
    run_open_set_experiment,
)
from preprocess import load_cicids, load_kdd99, load_nslkdd, load_unsw_nb15
from progress import progress
from tuning_experiments import TuningSettings, model_search_space, run_tuning_experiment
from utils import to_binary_attack_labels

DATASETS = ("nslkdd", "kdd99", "cicids", "unsw_nb15")


def _load_dataset(dataset: str, task: str, preserve_attack_classes: bool = False):
    binary = task == "binary" and not preserve_attack_classes
    validate_data_dir()
    progress(
        "loading dataset | "
        f"dataset={dataset} task={task} preserve_attack_classes={preserve_attack_classes}"
    )
    if dataset == "nslkdd":
        loaded = load_nslkdd(binary=binary, scale=False)
    elif dataset == "kdd99":
        loaded = load_kdd99(binary=binary, scale=False)
    elif dataset == "unsw_nb15":
        loaded = load_unsw_nb15(binary=binary, scale=False)
    else:
        loaded = load_cicids(scale=False)

    train_x, test_x, train_y, test_y, feature_names, class_names = loaded
    if task == "binary" and dataset == "cicids" and not preserve_attack_classes:
        train_y = to_binary_attack_labels(train_y, class_names)
        test_y = to_binary_attack_labels(test_y, class_names)
        class_names = ["Normal", "Attack"]
    progress(
        "dataset loaded | "
        f"dataset={dataset} train={train_x.shape} test={test_x.shape} "
        f"classes={len(class_names)}"
    )
    return train_x, test_x, train_y, test_y, feature_names, class_names


def _stratified_limit(features, labels, maximum, seed):
    if maximum is None or maximum <= 0 or len(features) <= maximum:
        return features, labels
    selected, _ = train_test_split(
        np.arange(len(labels)),
        train_size=maximum,
        random_state=seed,
        stratify=labels,
    )
    return features[selected], labels[selected]


def _default_output(dataset: str, experiment: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULTS_DIR / "experiments" / dataset / f"{experiment}_{timestamp}"


def _add_common_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--task", choices=("binary", "multiclass"), default="multiclass")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 999])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-config", type=Path)


def _load_model_params(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    parameters = payload.get("model_params", payload)
    if not isinstance(parameters, dict) or not all(
        isinstance(value, dict) for value in parameters.values()
    ):
        raise ValueError("model config must map each model key to a parameter object")
    return parameters


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run reproducible matched or normal-only IDS experiments."
    )
    subparsers = parser.add_subparsers(dest="experiment", required=True)

    tune = subparsers.add_parser(
        "tune", help="Equal-budget hyperparameter selection on training data only."
    )
    _add_common_arguments(tune)
    tune.add_argument("--model", choices=MODEL_KEYS, required=True)
    tune.add_argument("--validation-size", type=float, default=0.2)
    tune.add_argument("--candidate-limit", type=int, default=4)
    tune.add_argument(
        "--metric",
        choices=("f1_macro", "balanced_accuracy", "mcc"),
        default="f1_macro",
    )
    tune.add_argument("--epochs", type=int, default=50)
    tune.add_argument("--batch-size", type=int, default=256)
    tune.add_argument("--patience", type=int, default=7)
    tune.add_argument("--inner-validation-size", type=float, default=0.1)

    explain = subparsers.add_parser(
        "explain", help="Dataset-specific SHAP rankings and cross-seed stability."
    )
    _add_common_arguments(explain)
    explain.add_argument("--model", choices=MODEL_KEYS, required=True)
    explain.add_argument("--background-samples", type=int, default=100)
    explain.add_argument("--explanation-samples", type=int, default=200)
    explain.add_argument("--max-evals", type=int, default=1000)
    explain.add_argument("--epochs", type=int, default=50)
    explain.add_argument("--batch-size", type=int, default=256)
    explain.add_argument("--patience", type=int, default=7)
    explain.add_argument("--inner-validation-size", type=float, default=0.1)

    matched = subparsers.add_parser(
        "matched", help="Repeated matched cross-validation and architecture ablations."
    )
    _add_common_arguments(matched)
    matched.add_argument("--folds", type=int, default=5)
    matched.add_argument("--repeats", type=int, default=5)
    matched.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=["logistic", "random_forest", "xgboost", "cnn_attention"],
    )
    matched.add_argument("--epochs", type=int, default=50)
    matched.add_argument("--batch-size", type=int, default=256)
    matched.add_argument("--patience", type=int, default=7)
    matched.add_argument("--inner-validation-size", type=float, default=0.1)

    open_set = subparsers.add_parser(
        "open-set", help="Leave one complete attack family out of classifier training."
    )
    _add_common_arguments(open_set)
    open_set.add_argument("--repeats", type=int, default=5)
    open_set.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=["logistic", "random_forest", "xgboost", "cnn_attention"],
    )
    open_set.add_argument("--families", nargs="+")
    open_set.add_argument("--epochs", type=int, default=50)
    open_set.add_argument("--batch-size", type=int, default=256)
    open_set.add_argument("--patience", type=int, default=7)
    open_set.add_argument("--inner-validation-size", type=float, default=0.1)
    open_set.add_argument("--fpr-targets", nargs="+", type=float, default=[0.001, 0.01, 0.05])

    fusion = subparsers.add_parser(
        "fusion",
        help="Validation-tuned classifier/autoencoder fusion with held-out families.",
    )
    _add_common_arguments(fusion)
    fusion.add_argument("--repeats", type=int, default=5)
    fusion.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=["xgboost", "cnn_attention"],
    )
    fusion.add_argument("--families", nargs="+")
    fusion.add_argument("--calibration-size", type=float, default=0.2)
    fusion.add_argument("--alpha-grid", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1])
    fusion.add_argument("--fpr-targets", nargs="+", type=float, default=[0.001, 0.01, 0.05])
    fusion.add_argument("--epochs", type=int, default=50)
    fusion.add_argument("--batch-size", type=int, default=256)
    fusion.add_argument("--patience", type=int, default=7)
    fusion.add_argument("--inner-validation-size", type=float, default=0.1)

    anomaly = subparsers.add_parser(
        "anomaly", help="Normal-only anomaly detection with disjoint calibration."
    )
    _add_common_arguments(anomaly)
    anomaly.add_argument("--repeats", type=int, default=5)
    anomaly.add_argument(
        "--models",
        nargs="+",
        choices=ANOMALY_MODELS,
        default=["autoencoder", "isolation_forest"],
    )
    anomaly.add_argument("--calibration-size", type=float, default=0.2)
    anomaly.add_argument("--normal-percentile", type=float, default=95.0)
    anomaly.add_argument("--epochs", type=int, default=30)
    anomaly.add_argument("--batch-size", type=int, default=256)
    anomaly.add_argument("--patience", type=int, default=5)
    anomaly.add_argument("--max-normal-train", type=int)
    anomaly.add_argument("--fpr-targets", nargs="+", type=float, default=[0.001, 0.01, 0.05])
    return parser


def _print_dry_run(args, train_x, test_x, train_y, test_y, class_names, output_dir):
    train_values, train_counts = np.unique(train_y, return_counts=True)
    test_values, test_counts = np.unique(test_y, return_counts=True)
    selected_models = args.models if hasattr(args, "models") else [args.model]
    details = {
        "experiment": args.experiment,
        "dataset": args.dataset,
        "task": args.task,
        "train_shape": train_x.shape,
        "test_shape": test_x.shape,
        "train_classes": {
            str(value): int(count) for value, count in zip(train_values, train_counts)
        },
        "test_classes": {
            str(value): int(count) for value, count in zip(test_values, test_counts)
        },
        "class_names": class_names,
        "output_dir": str(output_dir),
        "models": selected_models,
        "seeds": args.seeds,
    }
    print(json.dumps(details, indent=2, default=lambda value: int(value)))


def run_matched(args):
    train_x, test_x, train_y, test_y, _, class_names = _load_dataset(
        args.dataset, args.task
    )
    del test_x, test_y
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "matched")
    if args.dry_run:
        _print_dry_run(
            args, train_x, np.empty((0, train_x.shape[1])), train_y, np.array([]),
            class_names, output_dir,
        )
        return

    settings = MatchedCVSettings(
        folds=args.folds,
        repeats=args.repeats,
        seeds=tuple(args.seeds),
        models=tuple(args.models),
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        inner_validation_size=args.inner_validation_size,
        model_params=_load_model_params(args.model_config),
    )
    run_matched_cv(train_x, train_y, args.dataset, class_names, output_dir, settings)
    print(f"Matched experiment saved to: {output_dir}")


def run_tune(args):
    train_x, test_x, train_y, test_y, _, class_names = _load_dataset(
        args.dataset, args.task
    )
    del test_x, test_y
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "tuning")
    if args.dry_run:
        _print_dry_run(
            args,
            train_x,
            np.empty((0, train_x.shape[1])),
            train_y,
            np.array([]),
            class_names,
            output_dir,
        )
        print(json.dumps({"search_space": model_search_space(args.model)}, indent=2))
        return

    settings = TuningSettings(
        model=args.model,
        seed=args.seeds[0],
        validation_size=args.validation_size,
        candidate_limit=args.candidate_limit,
        metric=args.metric,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        inner_validation_size=args.inner_validation_size,
    )
    run_tuning_experiment(
        train_x,
        train_y,
        args.dataset,
        class_names,
        output_dir,
        settings,
    )
    print(f"Tuning experiment saved to: {output_dir}")


def run_explain(args):
    train_x, test_x, train_y, _, feature_names, class_names = _load_dataset(
        args.dataset, args.task
    )
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "explainability")
    if args.dry_run:
        _print_dry_run(
            args,
            train_x,
            test_x,
            train_y,
            np.array([]),
            class_names,
            output_dir,
        )
        return

    settings = ExplainabilitySettings(
        model=args.model,
        seeds=tuple(args.seeds),
        background_samples=args.background_samples,
        explanation_samples=args.explanation_samples,
        max_evals=args.max_evals,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        inner_validation_size=args.inner_validation_size,
        model_params=_load_model_params(args.model_config),
    )
    run_explainability_experiment(
        train_x,
        train_y,
        test_x,
        args.dataset,
        class_names,
        feature_names,
        output_dir,
        settings,
    )
    print(f"Explainability experiment saved to: {output_dir}")


def run_anomaly(args):
    train_x, test_x, train_y, test_y, _, class_names = _load_dataset(
        args.dataset, "multiclass", preserve_attack_classes=True
    )
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "anomaly")
    if args.dry_run:
        _print_dry_run(
            args, train_x, test_x, train_y, test_y, class_names, output_dir
        )
        return

    settings = AnomalySettings(
        repeats=args.repeats,
        seeds=tuple(args.seeds),
        models=tuple(args.models),
        calibration_size=args.calibration_size,
        normal_percentile=args.normal_percentile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        max_normal_train=args.max_normal_train,
        fpr_targets=tuple(args.fpr_targets),
    )
    run_anomaly_experiment(
        train_x,
        train_y,
        test_x,
        test_y,
        args.dataset,
        class_names,
        output_dir,
        settings,
    )
    print(f"Anomaly experiment saved to: {output_dir}")


def run_open_set(args):
    train_x, test_x, train_y, test_y, _, class_names = _load_dataset(
        args.dataset, "multiclass", preserve_attack_classes=True
    )
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "open_set")
    if args.dry_run:
        _print_dry_run(
            args, train_x, test_x, train_y, test_y, class_names, output_dir
        )
        print(json.dumps({"family_mapping": attack_family_groups(args.dataset, class_names)}, indent=2))
        return

    settings = OpenSetSettings(
        repeats=args.repeats,
        seeds=tuple(args.seeds),
        models=tuple(args.models),
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        inner_validation_size=args.inner_validation_size,
        model_params=_load_model_params(args.model_config),
        families=tuple(args.families) if args.families else None,
        fpr_targets=tuple(args.fpr_targets),
    )
    run_open_set_experiment(
        train_x,
        train_y,
        test_x,
        test_y,
        args.dataset,
        class_names,
        output_dir,
        settings,
    )
    print(f"Open-set experiment saved to: {output_dir}")


def run_fusion(args):
    train_x, test_x, train_y, test_y, _, class_names = _load_dataset(
        args.dataset, "multiclass", preserve_attack_classes=True
    )
    train_x, train_y = _stratified_limit(
        train_x, train_y, args.max_samples, args.seeds[0]
    )
    output_dir = args.output_dir or _default_output(args.dataset, "fusion")
    if args.dry_run:
        _print_dry_run(
            args, train_x, test_x, train_y, test_y, class_names, output_dir
        )
        print(
            json.dumps(
                {"family_mapping": attack_family_groups(args.dataset, class_names)},
                indent=2,
            )
        )
        return

    settings = FusionSettings(
        repeats=args.repeats,
        seeds=tuple(args.seeds),
        models=tuple(args.models),
        families=tuple(args.families) if args.families else None,
        calibration_size=args.calibration_size,
        alpha_grid=tuple(args.alpha_grid),
        fpr_targets=tuple(args.fpr_targets),
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        inner_validation_size=args.inner_validation_size,
        model_params=_load_model_params(args.model_config),
    )
    run_fusion_experiment(
        train_x,
        train_y,
        test_x,
        test_y,
        args.dataset,
        class_names,
        output_dir,
        settings,
    )
    print(f"Fusion experiment saved to: {output_dir}")


def main():
    args = build_parser().parse_args()
    if args.experiment == "tune":
        run_tune(args)
    elif args.experiment == "explain":
        run_explain(args)
    elif args.experiment == "matched":
        run_matched(args)
    elif args.experiment == "open-set":
        run_open_set(args)
    elif args.experiment == "fusion":
        run_fusion(args)
    else:
        run_anomaly(args)


if __name__ == "__main__":
    main()
