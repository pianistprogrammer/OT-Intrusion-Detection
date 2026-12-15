"""
run_all.py — Full IDS research pipeline entry point.

Usage:
    uv run python run_all.py [--dataset nslkdd|kdd99|cicids|all]

Datasets default to /Volumes/AI/Datasets/Samuel-Paper.
Set IDS_DATA_DIR only when using another external dataset location.
"""
import argparse
from functools import partial
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from config import SEED, RESULTS_DIR
from preprocess import load_nslkdd, load_kdd99, load_cicids
from train_baselines import run_baseline_cv, fit_final_baselines
from train_deep import run_cnn_attention, run_autoencoder
from evaluate import evaluate_all, shap_tree_explainer, shap_deep_explainer
from evaluate import benchmark_inference, plot_attention_weights
from utils import (
    plot_metrics_with_ci, per_class_report,
    plot_confusion_matrix, plot_roc_curves, make_summary_table,
    to_binary_attack_labels,
)
from stats import run_statistical_tests, plot_cv_summary, make_cross_dataset_table

np.random.seed(SEED)


def run_dataset_pipeline(load_fn, dataset_tag, binary=True,
                          run_ae=True, include_svm=True):
    """Generic pipeline for one dataset."""
    print(f"\n{'='*60}")
    print(f"DATASET: {dataset_tag}")
    print(f"{'='*60}")

    try:
        X_train, X_test, y_train, y_test, feat_names, class_names = load_fn()
    except FileNotFoundError as e:
        print(f"  SKIPPED — {e}")
        return None, None

    task = "binary" if binary else "multiclass"
    n_classes = len(class_names)
    avg = "binary" if binary else "weighted"

    # ── Baselines: 5-fold CV ───────────────────────────────────────────────
    cv_results = run_baseline_cv(X_train, y_train, n_classes=n_classes,
                                  include_svm=include_svm)

    # ── CNN-attention classifier: train and predict ────────────────────────
    cah_model, cah_pred, cah_proba, _ = run_cnn_attention(
        X_train, y_train, X_test, class_names, dataset_tag
    )

    # Store CNN-attention test metrics for final table
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    cah_metrics = {
        "accuracy": accuracy_score(y_test, cah_pred),
        "precision": precision_score(y_test, cah_pred, average=avg, zero_division=0),
        "recall": recall_score(y_test, cah_pred, average=avg, zero_division=0),
        "f1": f1_score(y_test, cah_pred, average=avg, zero_division=0),
    }
    print(f"  CNN-Attention: F1={cah_metrics['f1']:.4f}, "
          f"Acc={cah_metrics['accuracy']:.4f}")

    # The matched experiment runner provides fold-level deep-model evaluation.
    # (Full DL cross-validation is very expensive; we report test-set metrics
    #  alongside the CV mean for ML models, which is standard in deep IDS papers)

    # ── Final ML models for evaluation ────────────────────────────────────
    fitted_ml, scaler = fit_final_baselines(X_train, y_train,
                                            n_classes=n_classes,
                                            include_svm=include_svm)
    test_features_scaled = scaler.transform(X_test)

    # ── Confusion matrices, per-class, ROC ────────────────────────────────
    print(f"\n── Evaluation ({dataset_tag}) ──")
    ml_summary = evaluate_all(fitted_ml, test_features_scaled, y_test, class_names,
                               dataset_tag, task=task)

    # CNN-attention confusion matrix + per-class
    plot_confusion_matrix(y_test, cah_pred, class_names,
                          f"CNN-Attention — {dataset_tag}",
                          save_name=f"cm_{dataset_tag}_CNN_Attention.png")
    per_class_report(y_test, cah_pred, class_names,
                     f"CNN-Attention — {dataset_tag}",
                     save_path=RESULTS_DIR / f"per_class_{dataset_tag}_CNN_Attention.csv")
    try:
        plot_roc_curves(y_test, cah_proba, class_names,
                        f"CNN-Attention — {dataset_tag} ROC",
                        save_name=f"roc_{dataset_tag}_CNN_Attention.png")
    except Exception as e:
        print(f"  ROC skipped for CNN-Attention: {e}")

    # ── Autoencoder ────────────────────────────────────────────────────────
    if run_ae:
        y_bin_train = to_binary_attack_labels(y_train, class_names)
        y_bin_test = to_binary_attack_labels(y_test, class_names)
        run_autoencoder(
            X_train, y_bin_train, X_test, y_bin_test, dataset_tag
        )

    # ── SHAP ───────────────────────────────────────────────────────────────
    print(f"\n── SHAP ({dataset_tag}) ──")
    for name in ["XGBoost", "Random Forest"]:
        if name in fitted_ml:
            shap_tree_explainer(fitted_ml[name], X_test_scaled, feat_names,
                                name, dataset_tag)

    shap_deep_explainer(cah_model, X_train, X_test, feat_names, dataset_tag)

    # ── Attention visualisation ────────────────────────────────────────────
    plot_attention_weights(cah_model, X_test, y_test, class_names,
                           feat_names, dataset_tag)

    # ── CV bar chart ──────────────────────────────────────────────────────
    plot_metrics_with_ci(cv_results, metric="f1",
                          title=f"5-Fold CV F1 — {dataset_tag}",
                          save_name=f"cv_f1_bar_{dataset_tag}.png")

    # ── Inference time ─────────────────────────────────────────────────────
    print(f"\n── Inference Time ({dataset_tag}) ──")
    all_models = dict(fitted_ml)
    all_models["CNN-Attention"] = cah_model
    benchmark_inference(all_models, test_features_scaled, dataset_tag)

    # ── Combine results ────────────────────────────────────────────────────
    all_metrics = dict(ml_summary)
    all_metrics["CNN-Attention"] = cah_metrics
    make_summary_table(all_metrics, dataset_tag)

    # ── CV F1 boxplot ──────────────────────────────────────────────────────
    cv_f1 = {name: df["f1"].tolist() for name, df in cv_results.items()}
    plot_cv_summary(cv_f1, dataset_tag)

    return all_metrics, cv_f1


def _dataset_specs(skip_svm):
    return {
        "nslkdd": (load_nslkdd, "NSL-KDD", "NSL-KDD", True, not skip_svm),
        "kdd99": (
            partial(load_kdd99, binary=False),
            "KDD99-multiclass",
            "KDD99",
            False,
            False,
        ),
        "cicids": (load_cicids, "CICIDS-2017", "CICIDS-2017", False, False),
    }


def _run_baseline_statistics(all_results, all_cv_f1):
    if not all_cv_f1 or not all_results:
        return
    first_dataset = next(iter(all_results))
    dataset_cv = {
        key.replace(f" ({first_dataset})", ""): values
        for key, values in all_cv_f1.items()
        if first_dataset in key
    }
    if len(dataset_cv) >= 2:
        run_statistical_tests(
            dataset_cv,
            proposed_model="XGBoost",
            baseline_model="Random Forest",
        )


def main():
    parser = argparse.ArgumentParser(description="IDS Research Pipeline")
    parser.add_argument("--dataset", choices=["nslkdd", "kdd99", "cicids", "all"],
                        default="all")
    parser.add_argument("--no-svm", action="store_true",
                        help="Skip SVM (slow on large datasets)")
    args = parser.parse_args()

    all_results = {}
    all_cv_f1 = {}
    specs = _dataset_specs(args.no_svm)
    selected = specs.items() if args.dataset == "all" else [(args.dataset, specs[args.dataset])]
    for _, (load_fn, tag, result_name, binary, include_svm) in selected:
        metrics, cv_f1 = run_dataset_pipeline(
            load_fn=load_fn,
            dataset_tag=tag,
            binary=binary,
            include_svm=include_svm,
        )
        if metrics:
            all_results[result_name] = metrics
        if cv_f1:
            all_cv_f1.update({f"{name} ({result_name})": values for name, values in cv_f1.items()})

    # ── Cross-dataset summary ──────────────────────────────────────────────
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("CROSS-DATASET COMPARISON")
        make_cross_dataset_table(all_results)

    _run_baseline_statistics(all_results, all_cv_f1)

    print(f"\n✓ All results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
