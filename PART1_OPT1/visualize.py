"""Figure gallery for Part 1 Opt1, reusing PART1/vad/visualize.py's plotting
functions directly (same palette, same 300 DPI PNG + vector PDF convention) so the
visual language matches the rest of the project.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OPT1_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT1_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART1"))
sys.path.insert(0, str(OPT1_DIR))

from vad.visualize import (  # noqa: E402
    plot_roc_curves,
    plot_roc_grid,
    plot_score_distribution,
    plot_score_timeline,
    set_publication_style,
)
from vad.datasets import normalize_avenue_clip_id  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from opt1_scorer import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    FIGURES_ROOT,
    Opt1Scorer,
    _iter_dataset_clips,
    collect_opt1_scores_labels,
    load_opt1_config,
    score_clip_opt1,
)


def pick_representative_clip(dataset_name: str, root: Path):
    """The labeled test clip with the most balanced normal/anomalous split — same
    selection principle Part 1 and Part 2 both already use for their figures."""
    gt, clips, read_fn = _iter_dataset_clips(dataset_name, root)
    best = None
    for clip_name, clip_data in clips:
        key = normalize_avenue_clip_id(clip_name) if dataset_name == "avenue" else clip_name
        labels = gt.get(key)
        if labels is None:
            continue
        balance = min(np.mean(labels), 1 - np.mean(labels))
        if best is None or balance > best[0]:
            best = (balance, clip_name, clip_data, np.asarray(labels))
    _, clip_name, clip_data, labels = best
    return clip_name, read_fn(clip_data), labels


def plot_signal_contributions(raw_scores: dict, labels: np.ndarray, save_path: Path,
                              title: str = "Per-Signal Scores") -> Path:
    """Stacked line plot of each of the four fast-mode signals across one clip, with
    ground-truth-anomalous regions shaded — shows which modality is actually driving
    the composite score, frame by frame (the Opt1 counterpart of Part 1's adaptive
    fusion-weight-evolution figure, but for raw signal values rather than weights)."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    frames = np.arange(len(labels))
    in_run, start = False, 0
    for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
        if is_anom and not in_run:
            start, in_run = i, True
        elif not is_anom and in_run:
            ax.axvspan(start, i, color="#D8453B", alpha=0.12, lw=0)
            in_run = False
    for name, values in raw_scores.items():
        ax.plot(frames[:len(values)], values, linewidth=1.3, alpha=0.85, label=name)
    ax.set(xlabel="Frame index", ylabel="Raw signal value", title=title, ylim=(-0.02, 1.02))
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(str(Path(save_path).with_suffix(".png")), dpi=300, bbox_inches="tight")
    fig.savefig(str(Path(save_path).with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


def generate_dataset_figures(dataset_name: str, root: Path, variant: str,
                             fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT,
                             max_clips: int | None = None) -> dict:
    out_dir = Path(figures_root) / variant / dataset_name
    print(f"[{dataset_name}/{variant}] generating figure gallery -> {out_dir}")
    cfg = load_opt1_config(variant, DEFAULT_CONFIG_PATH)
    scorer = Opt1Scorer(cfg)

    clip_name, frames, labels = pick_representative_clip(dataset_name, root)
    result = score_clip_opt1(frames, scorer, fusion_mode=fusion_mode)
    n = min(len(result["composite"]), len(labels))
    plot_score_timeline(result["composite"][:n], labels[:n], out_dir / "score_timeline",
                        title=f"{dataset_name} / {clip_name} — Opt1 ({variant}, {fusion_mode})")
    plot_signal_contributions({m: v[:n] for m, v in result["raw_scores"].items()}, labels[:n],
                              out_dir / "signal_contributions",
                              title=f"{dataset_name} / {clip_name} — per-signal scores")

    collected = collect_opt1_scores_labels(dataset_name, root, scorer, fusion_mode, max_clips=max_clips)
    plot_score_distribution(collected["scores"], collected["labels"], out_dir / "score_distribution",
                            title=f"{dataset_name} ({variant}, {fusion_mode}) — score separation")
    fpr, tpr, _ = roc_curve(collected["labels"], collected["scores"])
    auc = float(roc_auc_score(collected["labels"], collected["scores"]))
    plot_roc_curves({dataset_name: (fpr, tpr, auc)}, out_dir / "roc_curve",
                    title=f"{dataset_name} ({variant}, {fusion_mode}) — ROC")

    del scorer
    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def generate_all_figures(dataset_roots: dict[str, Path], variants: list[str],
                         fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT,
                         max_clips: int | None = None) -> None:
    for variant in variants:
        curves = {}
        for dataset_name, root in dataset_roots.items():
            curves[dataset_name] = generate_dataset_figures(dataset_name, root, variant, fusion_mode,
                                                            figures_root, max_clips=max_clips)
        grid_path = plot_roc_grid(
            {name: {name: (c["fpr"], c["tpr"], c["auc"])} for name, c in curves.items()},
            Path(figures_root) / variant / "roc_grid",
            suptitle=f"Part 1 Opt1 ({variant}, {fusion_mode}) — Frame-Level ROC by Dataset")
        print(f"Saved combined ROC grid -> {grid_path}")
