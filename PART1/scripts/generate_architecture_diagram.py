#!/usr/bin/env python
"""Generates the pipeline architecture diagram (figures/architecture_diagram.{png,pdf}).

Plain matplotlib rather than graphviz/mermaid-cli, since neither is available/reliable
in this environment without extra system/browser dependencies -- matplotlib is already
this project's figure toolchain (vad/visualize.py), so this keeps the same 300 DPI
PNG + vector PDF convention with no new dependencies.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

BLUE = "#3B7DD8"
ORANGE = "#E08214"
GREEN = "#55A868"
RED = "#C44E52"
PURPLE = "#7C3AED"
GREY = "#6B7280"
LIGHT = "#F3F4F6"
INFRA_BG = "#DBEAFE"
INFRA_EDGE = "#1E40AF"
NOVELTY_BG = "#FDE68A"
NOVELTY_EDGE = "#92400E"


def box(ax, xy, w, h, text, facecolor=LIGHT, edgecolor="#374151", fontsize=9.5,
        fontweight="normal", zorder=3):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4, edgecolor=edgecolor, facecolor=facecolor, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
             fontweight=fontweight, zorder=zorder + 1, linespacing=1.35)
    return patch


def arrow(ax, start, end, color="#374151", style="-|>", lw=1.3, ls="solid",
          connectionstyle="arc3,rad=0.0", zorder=2):
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=13,
                          linewidth=lw, color=color, linestyle=ls, zorder=zorder,
                          connectionstyle=connectionstyle, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def main():
    fig, ax = plt.subplots(figsize=(13, 16))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 18)
    ax.axis("off")

    ax.text(6.5, 17.55, "VAD Pipeline Architecture", ha="center", fontsize=18, fontweight="bold")
    ax.text(6.5, 17.1, "GeneralSceneAnalyzer (vad/analyzer.py) — full mode, one sampled frame",
            ha="center", fontsize=10.5, color=GREY)

    # --- Input ---------------------------------------------------------
    box(ax, (6.5, 16.3), 5.0, 0.7, "Video source\n(file / webcam / benchmark dataset)",
        facecolor="#E5E7EB", fontweight="bold")

    # --- Perception row (x positions used consistently below) --------------
    px = {"yolo": 1.6, "llava": 5.0, "flow": 8.4, "resnet": 11.4}
    perc_y = 14.85
    box(ax, (px["yolo"], perc_y), 2.5, 1.05, "YOLO11\nobject detection", facecolor="white", edgecolor=GREEN, fontsize=9)
    box(ax, (px["llava"], perc_y), 2.7, 1.05, "LLaVA-Next-7B\nscene captioning (4-bit)", facecolor="white", edgecolor=ORANGE, fontsize=9)
    box(ax, (px["flow"], perc_y), 2.5, 1.05, "Farneback optical flow\nmotion analysis", facecolor="white", edgecolor=RED, fontsize=9)
    box(ax, (px["resnet"], perc_y), 2.3, 1.05, "ResNet-50\nvisual features", facecolor="white", edgecolor=BLUE, fontsize=9)
    for x in px.values():
        arrow(ax, (6.5, 15.95), (x, perc_y + 0.53))

    # --- Signal row (directly under the perception box that feeds it) ------
    sig_y = 13.1
    box(ax, (px["yolo"], sig_y), 2.5, 1.05, "Object signal\nJS divergence of\nclass distribution", facecolor="white", edgecolor=GREEN, fontsize=8.6)
    box(ax, (px["llava"], sig_y), 2.7, 1.05, "Semantic signal\ncaption embedding\ndrift", facecolor="white", edgecolor=ORANGE, fontsize=8.6)
    box(ax, (px["resnet"], sig_y), 2.3, 1.05, "Visual signal\nfeature-distance\nz-score", facecolor="white", edgecolor=BLUE, fontsize=8.6)
    arrow(ax, (px["yolo"], perc_y - 0.53), (px["yolo"], sig_y + 0.53))
    arrow(ax, (px["llava"], perc_y - 0.53), (px["llava"], sig_y + 0.53))
    arrow(ax, (px["resnet"], perc_y - 0.53), (px["resnet"], sig_y + 0.53))
    ax.text(px["flow"], sig_y, "motion status\nfeeds the LLM prompt\n(not a fusion term)",
            ha="center", va="center", fontsize=8.2, color=GREY, style="italic")
    arrow(ax, (px["flow"], perc_y - 0.53), (px["flow"], sig_y + 0.6), color=GREY, ls="dashed")

    # --- Temporal signal (fed by the composite score's own rolling history) -
    temp_xy = (6.5, 11.35)
    box(ax, temp_xy, 3.4, 0.85, "Temporal signal — score volatility\n(rolling history, per clip)", facecolor="white", edgecolor=RED, fontsize=8.6)

    ax.text(6.5, 12.15,
            "Cold-start mitigation (Novelty #3): anchor-frame fallback instead of a hard 0.0 during warm-up",
            ha="center", fontsize=8.6, color=NOVELTY_EDGE, style="italic")

    # --- Fusion ----------------------------------------------------------
    fusion_y = 9.8
    box(ax, (6.5, fusion_y), 8.4, 1.05,
        "Fusion — Novelty #1\nstatic (fixed weights)  OR  adaptive (softmax over per-modality z-score)",
        facecolor=NOVELTY_BG, edgecolor=NOVELTY_EDGE, fontweight="bold", fontsize=10)
    arrow(ax, (px["yolo"], sig_y - 0.53), (3.4, fusion_y + 0.52), connectionstyle="arc3,rad=0.12")
    arrow(ax, (px["llava"], sig_y - 0.53), (5.2, fusion_y + 0.52), connectionstyle="arc3,rad=0.06")
    arrow(ax, (px["resnet"], sig_y - 0.53), (8.6, fusion_y + 0.52), connectionstyle="arc3,rad=-0.1")
    arrow(ax, (temp_xy[0], temp_xy[1] - 0.43), (6.5, fusion_y + 0.53))

    # --- Ollama reasoning: one merged input arrow, not 3 crossing lines ----
    merge_xy = (9.9, 12.3)
    ax.text(merge_xy[0], merge_xy[1] + 0.35, "objects + caption + motion status", fontsize=8.2, color=PURPLE, ha="center", style="italic")
    arrow(ax, (px["yolo"], perc_y - 0.53), merge_xy, color=PURPLE, ls="dashed", connectionstyle="arc3,rad=-0.25", lw=1.0)
    arrow(ax, (px["llava"], perc_y - 0.53), merge_xy, color=PURPLE, ls="dashed", connectionstyle="arc3,rad=-0.12", lw=1.0)
    arrow(ax, (px["flow"], perc_y - 0.53), merge_xy, color=PURPLE, ls="dashed", connectionstyle="arc3,rad=0.15", lw=1.0)

    ollama_xy = (9.9, 10.9)
    box(ax, ollama_xy, 3.1, 1.15, "Ollama llama3:8b\nclassification + severity", facecolor="white", edgecolor=PURPLE, fontsize=9)
    arrow(ax, (merge_xy[0], merge_xy[1] - 0.15), (ollama_xy[0], ollama_xy[1] + 0.55), color=PURPLE, lw=1.3)

    # --- Composite + adjustment --------------------------------------------
    adj_y = 8.2
    box(ax, (6.5, adj_y), 7.0, 1.0, "Composite anomaly score +\nLLM classification adjustment",
        facecolor="white", edgecolor="#374151", fontweight="bold", fontsize=10)
    arrow(ax, (6.5, fusion_y - 0.53), (6.5, adj_y + 0.5))
    arrow(ax, (ollama_xy[0] - 0.3, ollama_xy[1] - 0.58), (8.6, adj_y + 0.35), connectionstyle="arc3,rad=-0.2")
    arrow(ax, (6.5, adj_y - 0.5), (temp_xy[0] + 0.3, temp_xy[1] - 0.42), connectionstyle="arc3,rad=0.4", color=GREY, ls="dotted", lw=1.1)

    # --- Decision / context validation --------------------------------------
    dec_y = 6.75
    box(ax, (6.5, dec_y), 3.6, 0.85, "Flagged as anomaly?", facecolor="#F3F4F6", edgecolor="#374151", fontsize=9.3)
    arrow(ax, (6.5, adj_y - 0.5), (6.5, dec_y + 0.42))

    ctx_y = 5.3
    box(ax, (9.8, ctx_y), 4.4, 1.05,
        "Context re-validation — Novelty #2 (ablatable)\nvs. scene overview established at frame 0",
        facecolor=NOVELTY_BG, edgecolor=NOVELTY_EDGE, fontsize=8.7)
    arrow(ax, (8.2, dec_y - 0.2), (8.0, ctx_y + 0.5), connectionstyle="arc3,rad=-0.2")
    ax.text(8.65, 6.1, "yes", fontsize=8.6, color="#374151")

    report_y = 3.7
    box(ax, (6.5, report_y), 5.4, 1.05, "EnhancedSceneSummarizer\nfinal narrative report + JSON",
        facecolor="white", edgecolor="#374151", fontweight="bold", fontsize=10)
    arrow(ax, (5.9, dec_y - 0.42), (6.2, report_y + 0.52), connectionstyle="arc3,rad=0.1")
    ax.text(5.15, 5.85, "no", fontsize=8.6, color="#374151")
    arrow(ax, (9.4, ctx_y - 0.52), (7.5, report_y + 0.35), connectionstyle="arc3,rad=0.15")

    # --- Infra layer -----------------------------------------------------
    infra_y = 1.7
    infra_x = {"hw": 2.2, "prof": 6.5, "olu": 10.8}
    box(ax, (infra_x["hw"], infra_y), 3.5, 0.95, "vad/hardware.py\nfree-VRAM-aware quantization tier",
        facecolor=INFRA_BG, edgecolor=INFRA_EDGE, fontsize=8.3)
    box(ax, (infra_x["prof"], infra_y), 3.5, 0.95, "vad/profiles.py\nconfigs/profiles.yaml",
        facecolor=INFRA_BG, edgecolor=INFRA_EDGE, fontsize=8.3)
    box(ax, (infra_x["olu"], infra_y), 3.5, 0.95, "vad/ollama_utils.py\nfrees Ollama's VRAM first",
        facecolor=INFRA_BG, edgecolor=INFRA_EDGE, fontsize=8.3)
    arrow(ax, (infra_x["prof"], infra_y + 0.48), (infra_x["prof"], infra_y + 1.0), color=INFRA_EDGE, ls="dashed")
    ax.text(infra_x["prof"], infra_y + 1.25, "selects", fontsize=7.6, color=INFRA_EDGE, ha="center", style="italic")
    ax.text(infra_x["hw"], infra_y + 0.75, "sizes LLaVA-Next/YOLO\n(quantization tier, checkpoint)",
            fontsize=7.6, color=INFRA_EDGE, ha="center", style="italic")
    ax.text(infra_x["olu"], infra_y + 0.75, "unloads Ollama's models\nbefore LLaVA-Next loads",
            fontsize=7.6, color=INFRA_EDGE, ha="center", style="italic")

    legend_elems = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=NOVELTY_BG, markeredgecolor=NOVELTY_EDGE, markersize=13, label="Novel contribution"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=INFRA_BG, markeredgecolor=INFRA_EDGE, markersize=13, label="Hardware / config layer"),
    ]
    ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.015),
              ncol=2, frameon=False, fontsize=9.5)

    fig.tight_layout()
    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "architecture_diagram.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "architecture_diagram.pdf", bbox_inches="tight")
    print(f"Saved {out_dir / 'architecture_diagram.png'} and .pdf")


if __name__ == "__main__":
    main()
