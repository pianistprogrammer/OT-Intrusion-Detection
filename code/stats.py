"""
Statistical significance tests for model comparison.
  - Friedman test: omnibus test across all models
  - Nemenyi post-hoc: pairwise comparisons
    - Wilcoxon signed-rank: selected model vs baseline
  - Critical Difference diagram
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon
import scikit_posthocs as sp

from config import RESULTS_DIR, FIGURES_DIR, TABLES_DIR


def run_statistical_tests(cv_f1_dict: dict, proposed_model: str = "CNN-Attention",
                           baseline_model: str = "XGBoost"):
    """
    cv_f1_dict: {model_name: [f1_fold1, f1_fold2, ...]}
    """
    print("\n" + "=" * 60)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 60)

    model_names = list(cv_f1_dict.keys())
    scores_list = [cv_f1_dict[m] for m in model_names]

    # ── Friedman test ─────────────────────────────────────────────────────────
    stat, p = friedmanchisquare(*scores_list)
    print(f"\nFriedman test: chi2={stat:.4f}, p={p:.4e}")
    if p < 0.05:
        print("  → Significant difference between models (p < 0.05)")
    else:
        print("  → No significant difference detected (p ≥ 0.05)")

    # ── Nemenyi post-hoc ──────────────────────────────────────────────────────
    df_scores = pd.DataFrame(np.array(scores_list).T, columns=model_names)
    nemenyi = sp.posthoc_nemenyi_friedman(df_scores)
    print("\nNemenyi post-hoc p-values:")
    print(nemenyi.round(4).to_string())

    _, ax = plt.subplots(figsize=(max(6, len(model_names) * 1.2),
                                    max(5, len(model_names))))
    mask = np.zeros_like(nemenyi.values, dtype=bool)
    mask[np.triu_indices_from(mask, k=0)] = True
    sns.heatmap(nemenyi, annot=True, fmt=".3f", cmap="coolwarm_r",
                vmin=0, vmax=1, ax=ax, mask=~mask,
                xticklabels=model_names, yticklabels=model_names,
                linewidths=0.5)
    ax.set_title("Nemenyi Post-Hoc p-values\n(< 0.05 = significant difference)",
                 fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    path_png = FIGURES_DIR / "nemenyi_heatmap.png"
    path_pdf = FIGURES_DIR / "nemenyi_heatmap.pdf"
    plt.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.savefig(path_pdf, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path_png}")

    # ── Wilcoxon signed-rank ──────────────────────────────────────────────────
    if proposed_model in cv_f1_dict and baseline_model in cv_f1_dict:
        proposed_scores = cv_f1_dict[proposed_model]
        baseline_scores = cv_f1_dict[baseline_model]
        try:
            w_stat, w_p = wilcoxon(proposed_scores, baseline_scores,
                                   alternative="greater")
            print(f"\nWilcoxon ({proposed_model} > {baseline_model}): "
                  f"stat={w_stat:.4f}, p={w_p:.4f}")
            if w_p < 0.05:
                print(f"  → {proposed_model} is significantly better than {baseline_model}")
            else:
                print(f"  → No significant advantage for {proposed_model} over {baseline_model}")
        except Exception as e:
            print(f"\nWilcoxon test skipped: {e}")

    return nemenyi


def plot_cv_summary(cv_f1_dict: dict, dataset_tag: str):
    """Box + strip plot of per-fold F1 scores for each model."""
    rows = []
    for name, scores in cv_f1_dict.items():
        for s in scores:
            rows.append({"Model": name, "F1": s})
    df = pd.DataFrame(rows)

    _, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df, x="Model", y="F1", ax=ax, palette="Set2",
                order=list(cv_f1_dict.keys()))
    sns.stripplot(data=df, x="Model", y="F1", ax=ax, color="black",
                  alpha=0.6, size=5, order=list(cv_f1_dict.keys()))
    ax.set_title(f"5-Fold CV F1 Scores — {dataset_tag}", fontweight="bold")
    ax.set_ylabel("Weighted F1-Score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path_png = FIGURES_DIR / f"cv_f1_boxplot_{dataset_tag}.png"
    path_pdf = FIGURES_DIR / f"cv_f1_boxplot_{dataset_tag}.pdf"
    plt.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.savefig(path_pdf, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path_png}")


def make_cross_dataset_table(all_results: dict):
    """
    all_results: {dataset_name: {model_name: {accuracy, precision, recall, f1}}}
    Saves a combined summary CSV and prints a pivot table.
    """
    rows = []
    for ds, models in all_results.items():
        for model, metrics in models.items():
            rows.append({
                "Dataset": ds, "Model": model,
                "Accuracy": round(metrics.get("accuracy", 0), 4),
                "Precision": round(metrics.get("precision", 0), 4),
                "Recall": round(metrics.get("recall", 0), 4),
                "F1": round(metrics.get("f1", 0), 4),
            })
    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="Model", columns="Dataset", values="F1",
                           aggfunc="first")
    print("\n── Cross-Dataset F1 Summary ──")
    print(pivot.to_string())
    path = TABLES_DIR / "cross_dataset_summary.csv"
    df.to_csv(path, index=False)
    pivot.to_csv(TABLES_DIR / "cross_dataset_f1_pivot.csv")
    print(f"  Saved: {path}")
    return df, pivot
