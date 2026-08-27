"""Publication-quality figures for Part 2 (trained future-frame prediction).

Mirrors Part 1's figure gallery (`../PART1/vad/visualize.py`) — same palette, same
300 DPI PNG + vector PDF convention — for a consistent visual language across both
parts, and reuses its ROC/timeline/distribution plotting functions directly rather
than re-implementing them. Adds two figures unique to a trained predictor: training
curves (loss/PSNR vs. epoch) and a prediction-vs-actual-vs-error-map panel, which is
this method's answer to Part 1's Grad-CAM figure — the literal signal ("how wrong is
the model's prediction, where") that drives the anomaly score, made visible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PART2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PART2_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART1"))
sys.path.insert(0, str(PART2_DIR))

from vad.visualize import (  # noqa: E402
    PALETTE,
    _save,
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

from frame_prediction import (  # noqa: E402
    DatasetConfig,
    FIGURES_ROOT,
    UNetPredictor,
    _ground_truth_labels,
    collect_scores_labels,
    discover_clips,
    load_frame_gray,
    normalize_avenue_clip_id,
    psnr_to_scores,
    score_test_clip,
)


def plot_training_curves(histories: dict[str, list[dict]], save_path: str | Path,
                         title: str = "Training Curves") -> Path:
    """One figure with loss (left) and train-PSNR (right) vs. epoch, one line per dataset."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, hist in histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] + 1 for h in hist]
        color = PALETTE.get(name.lower())
        axes[0].plot(epochs, [h["loss"] for h in hist], marker="o", markersize=3, label=name, color=color)
        axes[1].plot(epochs, [h["train_psnr"] for h in hist], marker="o", markersize=3, label=name, color=color)
    axes[0].set(xlabel="Epoch", ylabel="Loss (L2 + gradient)", title="Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Train PSNR (dB)", title="Prediction quality on normal frames")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(title)
    return _save(fig, save_path)


def pick_representative_clip(dataset: str, cfg: DatasetConfig) -> tuple[str, list[Path], np.ndarray]:
    """The labeled test clip with the most balanced normal/anomalous split — same
    selection rule Part 1 uses for its per-dataset figures, so the two parts'
    illustrative clips are chosen the same principled way (not cherry-picked)."""
    gt = _ground_truth_labels(dataset)
    best = None
    for clip_name, paths in discover_clips(dataset)["test"]:
        key = normalize_avenue_clip_id(clip_name) if dataset == "avenue" else clip_name
        labels = gt.get(key)
        if labels is None or len(paths) < cfg.seq_len:
            continue
        balance = min(labels.mean(), 1 - labels.mean())
        if best is None or balance > best[0]:
            best = (balance, clip_name, paths, labels)
    if best is None:
        raise ValueError(f"No labeled test clip found for {dataset}")
    _, clip_name, paths, labels = best
    return clip_name, paths, np.asarray(labels)


@torch.no_grad()
def qualitative_prediction_figure(model: UNetPredictor, cfg: DatasetConfig, device: str,
                                  frame_paths: list[Path], frame_idx: int,
                                  save_path: str | Path, title: str = "Prediction vs. actual") -> Path:
    """Actual frame / U-Net prediction / squared-error heatmap, three panels.

    `frame_idx` is an index into `frame_paths` (must be >= seq_len - 1). The error
    map is the literal quantity the anomaly score is derived from (mean squared
    error -> PSNR -> normalized score), so unlike a generic saliency method this is
    exactly faithful to what drives the number.
    """
    set_publication_style()
    offset = cfg.seq_len - 1
    frame_idx = max(offset, min(frame_idx, len(frame_paths) - 1))
    frames = [load_frame_gray(p, cfg.image_size) for p in frame_paths[frame_idx - offset: frame_idx + 1]]
    x = torch.from_numpy(np.stack(frames[:-1])[None]).to(device)
    with torch.autocast(device_type=device, enabled=(device == "cuda")):
        pred = model(x)[0, 0].float().cpu().numpy()
    actual = frames[-1]
    error = (pred - actual) ** 2

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    axes[0].imshow(actual, cmap="gray", vmin=-1, vmax=1)
    axes[0].set_title(f"Actual (frame {frame_idx})")
    axes[1].imshow(pred, cmap="gray", vmin=-1, vmax=1)
    axes[1].set_title("U-Net prediction")
    im = axes[2].imshow(error, cmap="inferno")
    axes[2].set_title(f"Squared error (PSNR={10 * np.log10(4.0 / max(error.mean(), 1e-10)):.1f}dB)")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    return _save(fig, save_path)


def generate_dataset_figures(dataset: str, model: UNetPredictor, cfg: DatasetConfig,
                             device: str, history: list[dict],
                             figures_root: Path = FIGURES_ROOT,
                             max_clips: int | None = None) -> dict:
    """Full per-dataset figure gallery (mirrors PART1/figures/<dataset>/ layout):

    - training_curves.{png,pdf}      loss + PSNR vs. epoch
    - score_timeline.{png,pdf}       representative clip, scores + GT shading
    - prediction_error_map.{png,pdf} actual / predicted / error-map panel
    - score_distribution.{png,pdf}   normal vs. anomalous score histograms (all test clips)
    - roc_curve.{png,pdf}            this dataset's ROC curve

    Returns the dataset's (fpr, tpr, auc) tuple for use in a combined ROC grid.
    """
    out_dir = Path(figures_root) / dataset
    print(f"[{dataset}] generating figure gallery -> {out_dir}")

    plot_training_curves({dataset: history}, out_dir / "training_curves",
                         title=f"{dataset} — training curves")

    clip_name, paths, clip_labels_full = pick_representative_clip(dataset, cfg)
    psnrs = score_test_clip(model, paths, cfg, device)
    from scipy.ndimage import gaussian_filter1d
    scores_raw = psnr_to_scores(psnrs)
    scores_smooth = gaussian_filter1d(scores_raw, 3)
    offset = cfg.seq_len - 1
    clip_labels = clip_labels_full[offset:offset + len(scores_raw)]
    plot_score_timeline(scores_smooth, clip_labels, out_dir / "score_timeline",
                        title=f"{dataset} / {clip_name} — future-frame prediction",
                        extra_series={"raw": scores_raw})

    anom_idx = np.where(clip_labels)[0]
    frame_i = offset + (anom_idx[len(anom_idx) // 2] if len(anom_idx) else len(scores_raw) // 2)
    qualitative_prediction_figure(model, cfg, device, paths, frame_i,
                                  out_dir / "prediction_error_map",
                                  title=f"{dataset} / {clip_name} — prediction vs. actual")

    collected = collect_scores_labels(model, cfg, device, max_clips=max_clips)
    labels_all = collected["labels"]
    scores_all = collected["scores_by_sigma"].get(3.0, next(iter(collected["scores_by_sigma"].values())))
    plot_score_distribution(scores_all, labels_all, out_dir / "score_distribution",
                            title=f"{dataset} — score separation (all test clips, σ=3)")

    fpr, tpr, _ = roc_curve(labels_all, scores_all)
    auc = float(roc_auc_score(labels_all, scores_all))
    plot_roc_curves({dataset: (fpr, tpr, auc)}, out_dir / "roc_curve", title=f"{dataset} — ROC")

    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def generate_all_figures(results_by_dataset: dict[str, tuple[UNetPredictor, DatasetConfig, str, list[dict]]],
                         figures_root: Path = FIGURES_ROOT, max_clips: int | None = None) -> Path:
    """Per-dataset galleries plus a combined ROC grid (mirrors PART1/figures/roc_grid.png).

    `results_by_dataset`: {dataset: (model, cfg, device, history)}.
    """
    figures_root = Path(figures_root)
    figures_root.mkdir(parents=True, exist_ok=True)
    curves = {}
    for dataset, (model, cfg, device, history) in results_by_dataset.items():
        curves[dataset] = generate_dataset_figures(dataset, model, cfg, device, history,
                                                    figures_root, max_clips=max_clips)

    grid_path = plot_roc_grid(
        {name: {name: (c["fpr"], c["tpr"], c["auc"])} for name, c in curves.items()},
        figures_root / "roc_grid", suptitle="Part 2 — Frame-Level ROC by Dataset")
    print(f"Saved combined ROC grid -> {grid_path}")
    return grid_path
