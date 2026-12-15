"""Generate publication figures from the completed publication_v1 campaign."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "experiments" / "pilots" / "publication_v1"
OUTPUT = ROOT / "ELSEVIER" / "Figures"
DATASETS = {
    "nslkdd": "NSL-KDD",
    "cicids": "CIC-IDS 2017",
    "unsw_nb15": "UNSW-NB15",
}


def save_figure(figure: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def closed_set_comparison() -> None:
    frames = []
    for key, label in DATASETS.items():
        frame = pd.read_csv(RESULTS / key / "aggregate/matched/results/summary.csv")
        frame["dataset_label"] = label
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    model_keys = ["xgboost", "random_forest", "cnn_attention"]
    labels = ["XGBoost", "Random Forest", "CNN-Attention"]
    colors = ["#176b87", "#557153", "#d47a38"]
    positions = np.array([2, 1, 0])

    figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.8), sharey=True)
    for axis, (dataset, dataset_label) in zip(axes, DATASETS.items()):
        subset = (
            data[data["dataset"] == dataset]
            .set_index("model_key")
            .reindex(model_keys)
        )
        means = subset["f1_macro_mean"].to_numpy()
        lower = subset["f1_macro_ci_low"].to_numpy()
        upper = subset["f1_macro_ci_high"].to_numpy()
        errors = np.vstack((means - lower, upper - means))

        axis.plot(
            [means[0], means[2]],
            [positions[0], positions[2]],
            color="#9aa5ab",
            linewidth=2.2,
            zorder=1,
        )
        for position, mean, error, color in zip(positions, means, errors.T, colors):
            axis.errorbar(
                mean,
                position,
                xerr=np.array(error).reshape(2, 1),
                fmt="o",
                color=color,
                ecolor=color,
                capsize=4,
                elinewidth=1.8,
                markersize=9,
                zorder=2,
            )
            axis.text(mean, position + 0.18, f"{mean:.3f}", ha="center", fontsize=11)

        deficit = means[2] - means[0]
        axis.text(
            0.5,
            -0.27,
            f"CNN-Attention minus XGBoost: {deficit:+.3f}",
            transform=axis.transAxes,
            ha="center",
            color="#8b3a17",
            fontsize=11,
            fontweight="bold",
        )
        axis.set_title(dataset_label, fontweight="bold", fontsize=14)
        axis.set_xlabel("Macro F1 (mean and 95% CI)", fontsize=12)
        axis.set_xlim(0, 1.04)
        axis.set_ylim(-0.55, 2.5)
        axis.set_xticks(np.arange(0, 1.01, 0.2))
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", labelsize=11)
    axes[0].set_yticks(positions, labels)
    figure.tight_layout()
    save_figure(figure, "matched_rank_distributions")


def anomaly_bars() -> None:
    frames = [
        pd.read_csv(path)
        for path in RESULTS.glob("*/anomaly/*/seed_*/results/anomaly_results.csv")
    ]
    data = pd.concat(frames, ignore_index=True)
    summary = (
        data.groupby(["dataset", "model"])["roc_auc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["half_width"] = 2.776 * summary["std"] / np.sqrt(summary["count"])
    model_order = ["autoencoder", "isolation_forest", "one_class_svm"]
    labels = ["Autoencoder", "Isolation Forest", "One-Class SVM"]
    colors = ["#176b87", "#d47a38", "#557153"]

    figure, axes = plt.subplots(1, 3, figsize=(12.4, 4.6), sharey=True)
    for axis, (dataset, dataset_label) in zip(axes, DATASETS.items()):
        subset = summary[summary["dataset"] == dataset].set_index("model").reindex(model_order)
        positions = np.arange(len(model_order))
        axis.bar(positions, subset["mean"], color=colors, width=0.68)
        axis.errorbar(
            positions,
            subset["mean"],
            yerr=subset["half_width"],
            fmt="none",
            ecolor="#222222",
            capsize=4,
            elinewidth=1.8,
        )
        for position, mean in zip(positions, subset["mean"]):
            axis.text(position, mean + 0.018, f"{mean:.2f}", ha="center", va="bottom", fontsize=10)
        axis.set_xticks(positions, labels, rotation=18, ha="right")
        axis.set_title(dataset_label, fontweight="bold", fontsize=14)
        axis.set_ylim(0.5, 1.02)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", labelsize=11)
    axes[0].set_ylabel("AUROC (mean and 95% CI)", fontsize=12)
    figure.tight_layout()
    save_figure(figure, "anomaly_detection_auc")


def open_set_operating_points() -> None:
    frames = [
        pd.read_csv(path)
        for path in RESULTS.glob("*/open_set/*/*/seed_*/results/open_set_results.csv")
    ]
    data = pd.concat(frames, ignore_index=True)
    summary = data.groupby(["dataset", "family", "model_key"])[
        ["false_positive_rate", "unknown_recall"]
    ].mean().reset_index()
    colors = {"xgboost": "#176b87", "cnn_attention": "#d47a38"}
    model_labels = {"xgboost": "XGBoost", "cnn_attention": "CNN-Attention"}
    family_labels = {
        "Botnet": "Bot",
        "Credential Attacks": "Cred",
        "Denial of Service": "DoS",
        "Rare Intrusions": "Rare",
        "Reconnaissance": "Recon",
        "Web Attacks": "Web",
        "Exploitation": "Exploit",
        "Fuzzing": "Fuzz",
        "Generic": "Generic",
    }

    figure, axes = plt.subplots(3, 2, figsize=(13.2, 9.0), sharey="col")
    for row_index, (dataset, dataset_label) in enumerate(DATASETS.items()):
        subset = summary[summary["dataset"] == dataset]
        families = subset["family"].drop_duplicates().tolist()
        labels = [family_labels.get(family, family) for family in families]
        positions = np.arange(len(families))
        width = 0.38
        for column_index, metric in enumerate(("unknown_recall", "false_positive_rate")):
            axis = axes[row_index, column_index]
            for offset, model in ((-width / 2, "xgboost"), (width / 2, "cnn_attention")):
                values = (
                    subset[subset["model_key"] == model]
                    .set_index("family")
                    .reindex(families)[metric]
                )
                axis.bar(
                    positions + offset,
                    values,
                    width,
                    color=colors[model],
                    label=model_labels[model],
                )
            axis.set_xticks(positions, labels)
            axis.tick_params(axis="x", labelrotation=18, labelsize=11)
            axis.tick_params(axis="y", labelsize=11)
            axis.grid(axis="y", alpha=0.2)
            axis.set_axisbelow(True)
            axis.set_title(
                f"{dataset_label} -- " + ("Withheld-family recall" if column_index == 0 else "Benign false-positive rate"),
                fontweight="bold",
                fontsize=13,
            )
            axis.set_ylim(0, 1.04 if column_index == 0 else 0.45)
            axis.set_xlabel("Withheld family", fontsize=12)
        axes[row_index, 0].set_ylabel("Proportion", fontsize=12)

    model_handles = [
        Line2D([0], [0], color=colors[model], linewidth=10, label=model_labels[model])
        for model in ("xgboost", "cnn_attention")
    ]
    figure.legend(
        handles=model_handles,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(figure, "open_set_operating_points")


def main() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.15)
    plt.rcParams.update({
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "font.size": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    closed_set_comparison()
    anomaly_bars()
    open_set_operating_points()


if __name__ == "__main__":
    main()
