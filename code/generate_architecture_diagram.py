"""Generate the architecture diagram used by the manuscript.

Regenerated at manuscript scale (figure width ~6.8in so labels remain legible
when included at text width) in response to reviewer feedback on the original
13.5in-wide version, whose labels shrank below readable size.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = [ROOT / "ELSEVIER" / "Figures", ROOT / "Scientific-Reports"]


def box(axis, x, y, width, height, title, details, color):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        linewidth=1.4, edgecolor=color, facecolor=color, alpha=0.10,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height - 0.14, title, ha="center", va="center",
              fontweight="bold", color=color, fontsize=10)
    axis.text(x + width / 2, y + height / 2 - 0.06, details, ha="center", va="center",
              fontsize=8.5, linespacing=1.35)


def arrow(axis, start, end, dashed=False):
    axis.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13, linewidth=1.4,
        linestyle="--" if dashed else "-", color="#263238"))


def main():
    figure, axis = plt.subplots(figsize=(6.8, 3.2))
    axis.set_xlim(0, 6.8)
    axis.set_ylim(0, 3.2)
    axis.axis("off")

    input_color = "#4f8f58"
    classifier_color = "#315a91"
    attention_color = "#76509a"
    dense_color = "#b48615"
    output_color = "#b94b4b"
    autoencoder_color = "#287f86"

    box(axis, 0.10, 1.85, 1.05, 0.80, "Input", "d flow\nfeatures", input_color)
    box(axis, 1.45, 1.85, 1.45, 0.80, "Conv1D x 2", "64/128 filters\nBN+Pool+Drop 0.3", classifier_color)
    box(axis, 3.20, 1.85, 1.35, 0.80, "Attention (4h)", "key_dim 32\nresid.+LN", attention_color)
    box(axis, 4.85, 1.85, 1.05, 0.80, "GAP+Dense", "tuned*\nwidths", dense_color)
    box(axis, 6.10, 1.85, 0.60, 0.80, "Out", "sig./\nsoftmax", output_color)
    arrow(axis, (1.15, 2.25), (1.45, 2.25))
    arrow(axis, (2.90, 2.25), (3.20, 2.25))
    arrow(axis, (4.55, 2.25), (4.85, 2.25))
    arrow(axis, (5.90, 2.25), (6.10, 2.25))
    axis.text(3.40, 2.92, "CNN--Attention classifier", ha="center", fontsize=11,
              fontweight="bold", color="#263238")

    box(axis, 1.45, 0.55, 1.95, 0.80, "Autoencoder", "128-64-32-64-128-d\nBN+Drop 0.2 (enc.)", autoencoder_color)
    box(axis, 3.85, 0.55, 1.45, 0.80, "Anomaly score", "reconstr. MSE\nnormal only", autoencoder_color)
    arrow(axis, (1.00, 2.00), (1.80, 1.35), dashed=True)
    arrow(axis, (3.40, 0.95), (3.85, 0.95), dashed=True)
    axis.text(1.55, 1.58, "separate\nprotocol", ha="center", fontsize=8, color="#455a64")
    axis.text(0.10, 0.12, "Solid: classifier flow   Dashed: anomaly protocol   * tuned (Table 10)",
              fontsize=8, color="#455a64")
    figure.tight_layout(pad=0.3)
    for out in OUTPUTS:
        out.mkdir(parents=True, exist_ok=True)
        figure.savefig(out / "arch_diagram.png", dpi=300, bbox_inches="tight")
        figure.savefig(out / "arch_diagram.pdf", bbox_inches="tight")
    plt.close(figure)
    print("wrote", [str(o / "arch_diagram.pdf") for o in OUTPUTS])


if __name__ == "__main__":
    main()
