"""
Evaluation: confusion matrices, per-class metrics, ROC-AUC, SHAP, inference time.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import time

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from utils import (
    plot_confusion_matrix, per_class_report, plot_roc_curves,
    plot_metrics_with_ci, measure_inference_time, make_summary_table,
    _savefig, FIGURES_DIR,
)
from config import RESULTS_DIR, TABLES_DIR, SEED


# ── Full evaluation for one dataset ──────────────────────────────────────────

def evaluate_all(fitted_models: dict, X_test, y_test, class_names,
                 dataset_tag, task="binary"):
    """
    Runs confusion matrix, per-class report, ROC-AUC for every model in fitted_models.

    fitted_models: {name: fitted_sklearn_or_keras_model}
    dataset_tag: short string for file naming (e.g. "NSLKDD_binary")
    """
    avg = "binary" if task == "binary" else "weighted"
    summary = {}
    for name, model in fitted_models.items():
        print(f"\n  Evaluating: {name}")
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
        elif hasattr(model, "predict"):
            # Keras models are evaluated through their dedicated prediction helper.
            continue
        else:
            continue

        plot_confusion_matrix(y_test, y_pred, class_names,
                              f"{name} — {dataset_tag}",
                              save_name=f"cm_{dataset_tag}_{name.replace(' ', '_')}.png")

        per_class_report(y_test, y_pred, class_names,
                         f"{name} — {dataset_tag}",
                         save_path=TABLES_DIR / f"per_class_{dataset_tag}_{name.replace(' ', '_')}.csv")

        if y_proba is not None and len(class_names) <= 20:
            try:
                plot_roc_curves(y_test, y_proba, class_names,
                                f"{name} — {dataset_tag} ROC",
                                save_name=f"roc_{dataset_tag}_{name.replace(' ', '_')}.png")
            except Exception as e:
                print(f"    ROC skipped: {e}")

        summary[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
            "recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
            "f1": f1_score(y_test, y_pred, average=avg, zero_division=0),
        }

    return summary


# ── SHAP ──────────────────────────────────────────────────────────────────────

def shap_tree_explainer(model, X_test, feature_names, model_name, dataset_tag,
                         n_samples=1000):
    """SHAP beeswarm + bar plot for tree-based models (RF, XGBoost)."""
    print(f"\n  SHAP: {model_name} on {dataset_tag}")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
    sample_features = X_test[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample_features)

    # For multi-class RF, shap_values is a list; take mean absolute across classes
    if isinstance(shap_values, list):
        shap_plot = np.mean(np.abs(np.array(shap_values)), axis=0)
    else:
        shap_plot = shap_values

    # Beeswarm
    shap.summary_plot(shap_plot, sample_features, feature_names=feature_names,
                      show=False, max_display=20)
    plt.title(f"{model_name} SHAP — {dataset_tag}", fontweight="bold")
    plt.tight_layout()
    stem = f"shap_{dataset_tag}_{model_name.replace(' ', '_')}_beeswarm"
    path = _savefig(stem)
    plt.close()
    print(f"    Saved: {path}")

    # Bar
    shap.summary_plot(shap_plot, sample_features, feature_names=feature_names,
                      plot_type="bar", show=False, max_display=20)
    plt.title(f"{model_name} SHAP Feature Importance — {dataset_tag}", fontweight="bold")
    plt.tight_layout()
    stem = f"shap_{dataset_tag}_{model_name.replace(' ', '_')}_bar"
    path = _savefig(stem)
    plt.close()
    print(f"    Saved: {path}")


def shap_deep_explainer(keras_model, X_train, X_test, feature_names,
                         dataset_tag, n_bg=200, n_test=500):
    """SHAP GradientExplainer for the CNN-attention classifier."""
    import tensorflow as tf
    print(f"\n  SHAP: CNN-Attention on {dataset_tag}")
    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(len(X_train), min(n_bg, len(X_train)), replace=False)
    te_idx = rng.choice(len(X_test), min(n_test, len(X_test)), replace=False)

    n_feat = X_train.shape[1]
    # Keep as numpy arrays — GradientExplainer needs numpy, not EagerTensors
    background = X_train[bg_idx].reshape(-1, n_feat, 1).astype(np.float32)
    test_samples = X_test[te_idx].reshape(-1, n_feat, 1).astype(np.float32)

    try:
        tf.experimental.numpy.experimental_enable_numpy_behavior()
        # GradientExplainer is more compatible with TF2 than DeepExplainer
        explainer = shap.GradientExplainer(keras_model, background)
        shap_values = explainer.shap_values(test_samples)
        # GradientExplainer returns:
        #   single output  → (n_samples, n_feat, 1)
        #   multiple outputs → (n_samples, n_feat, 1, n_classes)
        arr = np.array(shap_values)
        if arr.ndim == 4:
            # multiclass: mean |SHAP| across output classes, then drop channel dim
            sv = np.mean(np.abs(arr), axis=-1).squeeze(-1)   # (n_samples, n_feat)
        else:
            # binary: drop channel dim
            sv = arr.squeeze(-1)                              # (n_samples, n_feat)

        shap.summary_plot(sv, X_test[te_idx], feature_names=feature_names,
                          show=False, max_display=20)
        plt.title(f"CNN-Attention SHAP — {dataset_tag}", fontweight="bold")
        plt.tight_layout()
        stem = f"shap_{dataset_tag}_CNN_Attention_bar"
        path = _savefig(stem)
        plt.close()
        print(f"    Saved: {path}")
    except Exception as e:
        print(f"    SHAP GradientExplainer skipped: {e}")


# ── Attention weight visualisation ────────────────────────────────────────────

def plot_attention_weights(keras_model, X_test, y_test, class_names,
                            feature_names, dataset_tag, n_per_class=100):
    """
    Extract mean attention weights per attack class from the MHA layer.
    Plots as a heatmap: rows=classes, columns=feature positions.
    """
    import tensorflow as tf
    try:
        mha_layer = keras_model.get_layer("mha")
        layer_input = mha_layer.input[0] if isinstance(mha_layer.input, list) else mha_layer.input
        representation_model = tf.keras.Model(
            inputs=keras_model.input,
            outputs=layer_input,
        )
    except Exception:
        print("  Attention visualisation skipped (MHA layer not found).")
        return

    n_feat = X_test.shape[1]
    class_attn = []
    for cls_idx, cls_name in enumerate(class_names):
        mask = (y_test == cls_idx)
        if mask.sum() == 0:
            class_attn.append(np.zeros(n_feat))
            continue
        class_features = X_test[mask][:n_per_class].reshape(-1, n_feat, 1)
        representations = representation_model.predict(class_features, verbose=0)
        _, attention_scores = mha_layer(
            representations,
            representations,
            return_attention_scores=True,
            training=False,
        )
        scores = np.asarray(attention_scores)
        mean_attn = scores.mean(axis=(0, 1, 2))
        class_attn.append(mean_attn)

    attn_matrix = np.array(class_attn)
    seq_len = attn_matrix.shape[1]
    if seq_len == len(feature_names):
        feat_labels = feature_names
    elif seq_len == len(feature_names) // 2:
        feat_labels = [
            "/".join(feature_names[index:index + 2])
            for index in range(0, seq_len * 2, 2)
        ]
    else:
        feat_labels = [f"pooled_{index}" for index in range(seq_len)]

    _, ax = plt.subplots(figsize=(min(24, seq_len * 0.5 + 4), max(4, len(class_names) * 0.6 + 2)))
    sns.heatmap(attn_matrix, xticklabels=feat_labels, yticklabels=class_names,
                cmap="YlOrRd", ax=ax, linewidths=0.3)
    ax.set_title(f"CNN-Attention Scores — {dataset_tag}", fontweight="bold")
    plt.xticks(rotation=60, ha="right", fontsize=7)
    plt.tight_layout()
    stem = f"attn_{dataset_tag}"
    path = _savefig(stem)
    plt.close()
    print(f"  Saved: {path}")


# ── Inference time table ──────────────────────────────────────────────────────

def benchmark_inference(models_dict: dict, X_test, dataset_tag, n_runs=5):
    """
    models_dict: {name: model}  (sklearn or keras)
    Returns a DataFrame with ms/sample for each model.
    """
    import pandas as pd

    rows = []
    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            fn = lambda features, fitted_model=model: fitted_model.predict_proba(features)
        else:
            n_feat = X_test.shape[1]
            fn = lambda features, fitted_model=model, feature_count=n_feat: fitted_model.predict(
                features.reshape(features.shape[0], feature_count, 1), verbose=0
            )

        ms = measure_inference_time(fn, X_test, n_runs=n_runs)
        rows.append({"Model": name, "ms/sample": round(ms, 4)})
        print(f"  {name:28s}: {ms:.4f} ms/sample")

    df = pd.DataFrame(rows)
    path = TABLES_DIR / f"inference_time_{dataset_tag}.csv"
    df.to_csv(path, index=False)
    return df
