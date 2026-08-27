"""Figure gallery for Part 1 Opt3, reusing PART1/vad/visualize.py's plotting
functions (same convention as Opt1/Opt2/Part 2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OPT3_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT3_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART1"))
sys.path.insert(0, str(REPO_ROOT / "PART1_OPT1"))
sys.path.insert(0, str(OPT3_DIR))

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

from opt1_scorer import Opt1Scorer, load_opt1_config  # noqa: E402
from opt3_scorer import (  # noqa: E402
    FIGURES_ROOT,
    Opt3Config,
    _iter_dataset_clips,
    build_normal_reference,
    calibrate_clip_scores,
    score_clip_opt3,
)


def pick_representative_clip(dataset_name: str, root: Path):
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


def plot_calibration_comparison(raw_scores: np.ndarray, calibrated_scores: np.ndarray,
                                labels: np.ndarray, save_path: Path,
                                title: str = "Per-Clip Calibration: Before vs. After") -> Path:
    """Side-by-side timeline showing what the Otsu per-clip calibration actually does
    to one clip's score sequence -- makes the "confidence sharpening around this
    clip's own natural split point" mechanism concrete rather than asserted."""
    set_publication_style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    frames = np.arange(len(labels))
    for ax, scores, subtitle in zip(axes, [raw_scores, calibrated_scores], ["Raw composite", "Otsu-calibrated"]):
        in_run, start = False, 0
        for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
            if is_anom and not in_run:
                start, in_run = i, True
            elif not is_anom and in_run:
                ax.axvspan(start, i, color="#D8453B", alpha=0.12, lw=0)
                in_run = False
        ax.plot(frames[:len(scores)], scores, linewidth=1.4, color="#4C72B0")
        ax.set(ylabel="Score", title=subtitle, ylim=(-0.02, 1.02))
    axes[-1].set_xlabel("Frame index")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(str(Path(save_path).with_suffix(".png")), dpi=300, bbox_inches="tight")
    fig.savefig(str(Path(save_path).with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


def generate_dataset_figures(dataset_name: str, root: Path, cfg: Opt3Config,
                             fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT,
                             max_clips: int | None = None) -> dict:
    out_dir = Path(figures_root) / dataset_name
    print(f"[{dataset_name}] generating Opt3 figure gallery -> {out_dir}")

    opt1_cfg = load_opt1_config(cfg.opt1_variant)
    scorer = Opt1Scorer(opt1_cfg)
    normal_ref = build_normal_reference(dataset_name, root, scorer, cfg, n_frames=cfg.maha_reference_frames)

    # Headline: uncalibrated (per-clip calibration was tested and found harmful, see
    # evaluate_opt3_dataset's docstring) -- the calibration_comparison figure below
    # still shows what it *would* do, as a transparent record of that negative finding.
    clip_name, frames, labels = pick_representative_clip(dataset_name, root)
    raw = score_clip_opt3(frames, scorer, cfg, normal_ref, fusion_mode=fusion_mode)
    n = min(len(raw), len(labels))
    calibrated = calibrate_clip_scores(raw, cfg.calibration_sharpness, cfg.calibration_separability_threshold)
    plot_score_timeline(raw[:n], labels[:n], out_dir / "score_timeline",
                        title=f"{dataset_name} / {clip_name} — Opt3 ({fusion_mode}, uncalibrated)")
    plot_calibration_comparison(raw[:n], calibrated[:n], labels[:n], out_dir / "calibration_comparison",
                                title=f"{dataset_name} / {clip_name} — per-clip Otsu calibration "
                                      f"(tested, found harmful -- not used in the headline result)")

    gt, clips, read_fn = _iter_dataset_clips(dataset_name, root)
    if max_clips:
        clips = clips[:max_clips]
    all_scores, all_labels = [], []
    for cn, cd in clips:
        if cn not in gt:
            continue
        clip_labels = gt[cn]
        clip_frames = read_fn(cd)
        m = min(len(clip_frames), len(clip_labels))
        if m == 0:
            continue
        s = score_clip_opt3(clip_frames[:m], scorer, cfg, normal_ref, fusion_mode=fusion_mode)
        all_scores.append(s)
        all_labels.append(np.asarray(clip_labels[:m], dtype=int))
    scores_cat, labels_cat = np.concatenate(all_scores), np.concatenate(all_labels)

    plot_score_distribution(scores_cat, labels_cat, out_dir / "score_distribution",
                            title=f"{dataset_name} ({fusion_mode}, uncalibrated) — score separation")
    fpr, tpr, _ = roc_curve(labels_cat, scores_cat)
    auc = float(roc_auc_score(labels_cat, scores_cat))
    plot_roc_curves({dataset_name: (fpr, tpr, auc)}, out_dir / "roc_curve",
                    title=f"{dataset_name} ({fusion_mode}, uncalibrated) — ROC")
    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def generate_all_figures(dataset_roots: dict[str, Path], cfg: Opt3Config,
                         fusion_mode: str = "static", figures_root: Path = FIGURES_ROOT,
                         max_clips: int | None = None) -> None:
    curves = {}
    for dataset_name, root in dataset_roots.items():
        curves[dataset_name] = generate_dataset_figures(dataset_name, root, cfg, fusion_mode,
                                                        figures_root, max_clips=max_clips)
    grid_path = plot_roc_grid(
        {name: {name: (c["fpr"], c["tpr"], c["auc"])} for name, c in curves.items()},
        Path(figures_root) / "roc_grid",
        suptitle=f"Part 1 Opt3 ({fusion_mode}, calibrated) — Frame-Level ROC by Dataset")
    print(f"Saved combined ROC grid -> {grid_path}")
