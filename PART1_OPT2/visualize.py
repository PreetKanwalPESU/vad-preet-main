"""Figure gallery for Part 1 Opt2, reusing PART1/vad/visualize.py's plotting
functions (same convention as Opt1/Part 2) plus one new figure unique to this tier:
a window-caption timeline, since Opt2's LLM judgment is the first fast-mode-adjacent
signal in this project that comes with a genuinely human-readable explanation (an
actual VLM caption + LLM reasoning), not just a number.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OPT2_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT2_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART1"))
sys.path.insert(0, str(REPO_ROOT / "PART1_OPT1"))
sys.path.insert(0, str(OPT2_DIR))

from vad.visualize import (  # noqa: E402
    plot_roc_curves,
    plot_roc_grid,
    plot_score_distribution,
    plot_score_timeline,
    set_publication_style,
)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from opt1_scorer import Opt1Scorer, load_opt1_config  # noqa: E402
from opt2_scorer import (  # noqa: E402
    FIGURES_ROOT,
    Opt2Config,
    compute_or_load_llm_cache,
    sample_dataset_clips,
    score_sampled_clips_opt2,
)


def plot_window_captions(windows: list[dict], labels: np.ndarray, save_path: Path,
                         title: str = "Windowed VLM Captions + LLM Judgment") -> Path:
    """Score-over-time plot annotated with the actual caption text per window — makes
    Opt2's explainability advantage over a bare CLIP score concrete: you can read
    *why* a window was judged anomalous, not just see a number."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    frames = np.arange(len(labels))
    in_run, start = False, 0
    for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
        if is_anom and not in_run:
            start, in_run = i, True
        elif not is_anom and in_run:
            ax.axvspan(start, i, color="#D8453B", alpha=0.12, lw=0)
            in_run = False
    xs = [(w["start"] + w["end"]) / 2 for w in windows]
    ys = [w["score"] for w in windows]
    ax.plot(xs, ys, marker="o", color="#4C72B0", linewidth=1.5)
    for w in windows:
        x = (w["start"] + w["end"]) / 2
        short_caption = w["caption"][:38] + ("..." if len(w["caption"]) > 38 else "")
        ax.annotate(short_caption, (x, w["score"]), fontsize=6, rotation=60,
                   ha="left", va="bottom", xytext=(2, 2), textcoords="offset points")
    ax.set(xlabel="Sampled-frame index", ylabel="LLM anomaly judgment", title=title, ylim=(-0.05, 1.15))
    fig.tight_layout()
    fig.savefig(str(Path(save_path).with_suffix(".png")), dpi=200, bbox_inches="tight")
    fig.savefig(str(Path(save_path).with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


def generate_dataset_figures(dataset_name: str, root: Path, cfg: Opt2Config,
                             fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT) -> dict:
    out_dir = Path(figures_root) / dataset_name
    print(f"[{dataset_name}] generating Opt2 figure gallery -> {out_dir}")

    opt1_cfg = load_opt1_config(cfg.opt1_variant)
    opt1_scorer = Opt1Scorer(opt1_cfg)
    sampled_clips = sample_dataset_clips(dataset_name, root, cfg)
    llm_cache = compute_or_load_llm_cache(dataset_name, sampled_clips, cfg, opt1_scorer)

    scores, labels = score_sampled_clips_opt2(sampled_clips, llm_cache, opt1_cfg, cfg, opt1_scorer, fusion_mode)

    # Score timeline + window-caption figure for the first sampled clip specifically
    first = sampled_clips[0]
    first_labels = np.asarray(first["labels"])
    first_windows = llm_cache["clips"][first["clip"]]["windows"]
    n_first = len(first["frames"])
    plot_score_timeline(scores[:n_first], first_labels, out_dir / "score_timeline",
                        title=f"{dataset_name} / {first['clip']} — Opt2 composite (sampled)")
    plot_window_captions(first_windows, first_labels, out_dir / "window_captions",
                        title=f"{dataset_name} / {first['clip']} — windowed VLM captions + LLM judgment")

    plot_score_distribution(scores, labels, out_dir / "score_distribution",
                            title=f"{dataset_name} (sampled, {fusion_mode}) — score separation")
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = float(roc_auc_score(labels, scores))
    plot_roc_curves({dataset_name: (fpr, tpr, auc)}, out_dir / "roc_curve",
                    title=f"{dataset_name} (sampled, {fusion_mode}) — ROC")
    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def generate_all_figures(dataset_roots: dict[str, Path], cfg: Opt2Config,
                         fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT) -> None:
    curves = {}
    for dataset_name, root in dataset_roots.items():
        curves[dataset_name] = generate_dataset_figures(dataset_name, root, cfg, fusion_mode, figures_root)
    grid_path = plot_roc_grid(
        {name: {name: (c["fpr"], c["tpr"], c["auc"])} for name, c in curves.items()},
        Path(figures_root) / "roc_grid",
        suptitle=f"Part 1 Opt2 (sampled, {fusion_mode}) — Frame-Level ROC by Dataset")
    print(f"Saved combined ROC grid -> {grid_path}")
