"""Generates fig8_method_comparison: a "Trained (FFP)" reference bar alongside the
baseline and our three training-free methods, so the figure itself shows the
trained-vs-training-free gap this paper's narrative is built around.

Run from the paper/ directory: python generate_comparison_figure.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent

DATASETS = ["UCSD Ped1", "UCSD Ped2", "CUHK Avenue"]

SERIES = [
    ("Trained (FFP, ours)", [0.715, 0.966, 0.863], "#555555"),
    ("Baseline", [0.620, 0.531, 0.550], "#B0B0B0"),
    ("CSG (ours)", [0.538, 0.702, 0.632], "#4C72B0"),
    ("VLR (ours)", [0.546, 0.663, 0.548], "#DD8452"),
    ("SCSG (ours)", [0.636, 0.722, 0.600], "#D8453B"),
]

plt.rcParams.update({
    "font.family": "serif", "font.size": 12, "axes.titlesize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main():
    n_groups = len(DATASETS)
    n_series = len(SERIES)
    width = 0.15
    x = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (name, values, color) in enumerate(SERIES):
        offset = (i - (n_series - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name, color=color,
                      edgecolor="white", linewidth=0.6,
                      hatch="///" if name.startswith("Trained") else None)
        for v, b in zip(values, bars):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                   ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel("Frame-level AUC")
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle=":", zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=5, fontsize=9,
             frameon=False, columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout()

    out = PAPER_DIR / "assets" / "fig8_method_comparison"
    fig.savefig(str(out) + ".jpg", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}.jpg/.pdf")


if __name__ == "__main__":
    main()
