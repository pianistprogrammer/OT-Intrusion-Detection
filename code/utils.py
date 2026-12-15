"""
Utility functions shared across all dataset pipelines.
"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script runs
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc,
)
from sklearn.preprocessing import label_binarize

from config import SEED, N_FOLDS, RESULTS_DIR, FIGURES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})


def _savefig(stem: str) -> Path:
    """Save current figure as HD PNG + PDF into FIGURES_DIR. Returns PNG path."""
    path_png = FIGURES_DIR / f"{stem}.png"
    path_pdf = FIGURES_DIR / f"{stem}.pdf"
    plt.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.savefig(path_pdf, bbox_inches="tight")
    return path_png


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate_model(make_model_fn, X, y, n_splits=N_FOLDS, model_name=""):
    """
    5-fold stratified CV with per-fold scaling.

    make_model_fn: callable that returns a fresh sklearn estimator each fold
    Returns: DataFrame with per-fold metrics + mean/std summary printed.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    records = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        train_features, validation_features = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        validation_features = scaler.transform(validation_features)
        clf = make_model_fn()
        clf.fit(train_features, y_tr)
        y_pred = clf.predict(validation_features)
        records.append({
            "fold": fold,
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_val, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_val, y_pred, average="weighted", zero_division=0),
        })
    df = pd.DataFrame(records)
    print(f"  {model_name:28s} | "
          f"F1={df.f1.mean():.4f}±{df.f1.std():.4f} | "
          f"Acc={df.accuracy.mean():.4f}±{df.accuracy.std():.4f}")
    return df


def collect_cv_f1_scores(cv_df_dict):
    """Convert {model_name: cv_df} to {model_name: [f1_fold1, ...]} for stats."""
    return {name: df["f1"].tolist() for name, df in cv_df_dict.items()}


def normal_class_index(class_names):
    """Return the unique index named normal or BENIGN."""
    normal_names = {"normal", "benign"}
    normal_indices = [
        index for index, name in enumerate(class_names)
        if str(name).strip().casefold() in normal_names
    ]
    if len(normal_indices) != 1:
        raise ValueError(
            "Expected exactly one normal class named 'normal' or 'BENIGN'; "
            f"found {normal_indices} in {class_names}"
        )
    return normal_indices[0]


def to_binary_attack_labels(y, class_names):
    """Map a multiclass target to 0=normal and 1=attack by class name."""
    return (np.asarray(y) != normal_class_index(class_names)).astype(int)


# ── Evaluation helpers ────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name="Model", label="binary"):
    """Returns dict of metrics for a fitted sklearn or keras model."""
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        y_proba = None
    else:
        y_proba = None

    y_pred = model.predict(X_test)
    if hasattr(y_pred, "numpy"):
        y_pred = y_pred.numpy()
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)

    avg = "binary" if label == "binary" else "weighted"
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_test, y_pred, average=avg, zero_division=0),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def per_class_report(y_true, y_pred, class_names, title, save_path=None):
    """Print + save per-class precision/recall/F1 as a styled DataFrame."""
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report).T.round(4)
    print(f"\n── Per-class report: {title} ──")
    print(df.to_string())
    if save_path:
        df.to_csv(save_path)
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names, title, save_name=None):
    cm = confusion_matrix(y_true, y_pred)
    _, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) - 1)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5,
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    stem = Path(save_name).stem if save_name else title.replace(' ', '_') + "_cm"
    path = _savefig(stem)
    plt.close()
    print(f"  Saved: {path}")


def plot_roc_curves(y_true, y_proba, class_names, title, save_name=None):
    """One-vs-rest ROC curves + macro-average."""
    n_classes = len(class_names)
    if n_classes == 2:
        # Binary
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        _, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right")
    else:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        fprs, tprs, aucs = {}, {}, {}
        for i in range(n_classes):
            fprs[i], tprs[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
            aucs[i] = auc(fprs[i], tprs[i])
        # Macro
        all_fpr = np.unique(np.concatenate([fprs[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fprs[i], tprs[i])
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)

        _, ax = plt.subplots(figsize=(10, 7))
        for i, cls in enumerate(class_names):
            ax.plot(fprs[i], tprs[i], lw=1, alpha=0.7,
                    label=f"{cls} (AUC={aucs[i]:.3f})")
        ax.plot(all_fpr, mean_tpr, "k--", lw=2.5,
                label=f"Macro-avg (AUC={macro_auc:.3f})")
        ax.plot([0, 1], [0, 1], "r:", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    stem = Path(save_name).stem if save_name else title.replace(' ', '_') + "_roc"
    path = _savefig(stem)
    plt.close()
    print(f"  Saved: {path}")


def plot_training_history(history, model_name, save_name=None):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["loss"], lw=2, label="Train")
    ax1.plot(history.history.get("val_loss", []), lw=2, label="Val")
    ax1.set_title(f"{model_name} — Loss", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend()

    ax2.plot(history.history.get("accuracy", history.history.get("acc", [])), lw=2, label="Train")
    ax2.plot(history.history.get("val_accuracy", history.history.get("val_acc", [])), lw=2, label="Val")
    ax2.set_title(f"{model_name} — Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend()

    plt.tight_layout()
    stem = Path(save_name).stem if save_name else model_name.replace(' ', '_') + "_history"
    path = _savefig(stem)
    plt.close()
    print(f"  Saved: {path}")


def plot_metrics_with_ci(cv_df_dict, metric="f1", title="", save_name=None):
    """Bar chart of mean ± std from cross-validation results."""
    names, means, stds = [], [], []
    for name, df in cv_df_dict.items():
        names.append(name)
        means.append(df[metric].mean())
        stds.append(df[metric].std())

    _, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(names, means, yerr=stds, capsize=5,
                  color="steelblue", edgecolor="black", alpha=0.85)
    ax.set_ylim(max(0, min(means) - 0.05), min(1.01, max(means) + 0.06))
    ax.set_ylabel(f"Weighted {metric.upper()}-Score")
    ax.set_title(title or f"Model Comparison — {N_FOLDS}-Fold CV Mean ± Std",
                 fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                m + s + 0.002,
                f"{m:.4f}±{s:.4f}",
                ha="center", fontsize=8)
    plt.tight_layout()
    stem = Path(save_name).stem if save_name else (title.replace(' ', '_') or 'cv_comparison')
    path = _savefig(stem)
    plt.close()
    print(f"  Saved: {path}")


def measure_inference_time(predict_fn, X, n_runs=5):
    """Returns mean inference time in ms per sample."""
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return np.mean(times) * 1000 / len(X)


# ── Summary table ─────────────────────────────────────────────────────────────

def make_summary_table(results_dict, dataset_name):
    """
    results_dict: {model_name: {accuracy, precision, recall, f1}}
    Returns a formatted DataFrame and saves to CSV.
    """
    rows = []
    for model_name, metrics in results_dict.items():
        rows.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": round(metrics["accuracy"], 4),
            "Precision": round(metrics["precision"], 4),
            "Recall": round(metrics["recall"], 4),
            "F1": round(metrics["f1"], 4),
        })
    df = pd.DataFrame(rows)
    path = TABLES_DIR / f"{dataset_name.replace(' ', '_')}_summary.csv"
    df.to_csv(path, index=False)
    print(f"\n── {dataset_name} Summary ──")
    print(df.to_string(index=False))
    return df
