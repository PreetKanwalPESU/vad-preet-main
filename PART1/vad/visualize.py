"""Publication-quality figures for the VAD pipeline: ROC curves, score timelines,
fusion-weight evolution, YOLO detections, ResNet intermediate feature maps, Grad-CAM
overlays, and an interactive 3D embedding view. Every function saves to disk (PNG at
300 DPI + PDF vector copy for print) rather than just `plt.show()`, since the goal is
figures that can be dropped straight into a paper.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PALETTE = {
    "normal": "#3B7DD8",
    "anomalous": "#D8453B",
    "static": "#3B7DD8",
    "adaptive": "#E08214",
    "semantic": "#4C72B0",
    "visual": "#DD8452",
    "object": "#55A868",
    "temporal": "#C44E52",
}


def set_publication_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
    })


def _save(fig, save_path: str | Path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path.with_suffix(".png"))
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------------------
# ROC curves
# --------------------------------------------------------------------------------------

def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], save_path: str | Path, title: str = "ROC Curve"):
    """`curves`: {series_label: (fpr, tpr, auc)}."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for label, (fpr, tpr, auc) in curves.items():
        color = PALETTE.get(label.lower(), None)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", linewidth=2, color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    return _save(fig, save_path)


def plot_roc_grid(per_dataset_curves: dict[str, dict[str, tuple]], save_path: str | Path, suptitle: str = "Frame-Level ROC by Dataset"):
    """`per_dataset_curves`: {dataset: {series_label: (fpr, tpr, auc)}} -> one subplot per dataset."""
    set_publication_style()
    n = len(per_dataset_curves)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, (dataset, curves) in zip(axes, per_dataset_curves.items()):
        for label, (fpr, tpr, auc) in curves.items():
            color = PALETTE.get(label.lower(), None)
            ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", linewidth=2, color=color)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_title(dataset)
        ax.set_xlabel("False Positive Rate")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("True Positive Rate")
    fig.suptitle(suptitle)
    return _save(fig, save_path)


# --------------------------------------------------------------------------------------
# Score timelines / distributions
# --------------------------------------------------------------------------------------

def plot_score_timeline(scores: np.ndarray, labels: np.ndarray, save_path: str | Path, title: str = "Anomaly Score Timeline", extra_series: dict[str, np.ndarray] | None = None):
    set_publication_style()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    frames = np.arange(len(scores))

    # Shade ground-truth anomalous regions
    in_run, start = False, 0
    for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
        if is_anom and not in_run:
            start, in_run = i, True
        elif not is_anom and in_run:
            ax.axvspan(start, i, color=PALETTE["anomalous"], alpha=0.12, lw=0)
            in_run = False

    ax.plot(frames, scores, color=PALETTE["static"], linewidth=1.6, label="Anomaly score")
    if extra_series:
        for name, series in extra_series.items():
            ax.plot(frames, series, linewidth=1.3, alpha=0.8, label=name)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Threshold (0.5)")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Anomaly score")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    handles = ax.get_legend_handles_labels()[0] + [Patch(facecolor=PALETTE["anomalous"], alpha=0.25, label="Ground-truth anomalous")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    return _save(fig, save_path)


def plot_score_distribution(scores: np.ndarray, labels: np.ndarray, save_path: str | Path, title: str = "Score Separation by Class"):
    set_publication_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = labels.astype(bool)
    ax.hist(scores[~labels], bins=30, alpha=0.6, density=True, color=PALETTE["normal"], label="Normal")
    ax.hist(scores[labels], bins=30, alpha=0.6, density=True, color=PALETTE["anomalous"], label="Anomalous")
    ax.set_xlabel("Anomaly score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    return _save(fig, save_path)


def plot_fusion_weight_evolution(weights_history: dict[str, list[float]], save_path: str | Path, labels: np.ndarray | None = None, title: str = "Adaptive Fusion Weight Evolution"):
    set_publication_style()
    modalities = list(weights_history.keys())
    stacked = np.array([weights_history[m] for m in modalities])
    frames = np.arange(stacked.shape[1])

    fig, ax = plt.subplots(figsize=(9, 3.2))
    colors = [PALETTE.get(m, None) for m in modalities]
    ax.stackplot(frames, stacked, labels=modalities, colors=colors, alpha=0.85)
    if labels is not None:
        in_run, start = False, 0
        for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
            if is_anom and not in_run:
                start, in_run = i, True
            elif not is_anom and in_run:
                ax.axvspan(start, i, color="black", alpha=0.08, lw=0)
                in_run = False
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Fusion weight")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    return _save(fig, save_path)


# --------------------------------------------------------------------------------------
# YOLO detections
# --------------------------------------------------------------------------------------

def draw_yolo_detections(frame_bgr: np.ndarray, boxes: list[tuple[float, float, float, float, str, float]], save_path: str | Path, title: str = "Object Detection (YOLO)", min_confidence: float = 0.35):
    """`boxes`: list of (x1, y1, x2, y2, label, confidence). Boxes below `min_confidence`
    are still drawn (thin, unlabeled) so the figure isn't misleading about what YOLO
    actually returned, but only confident detections get a text label, and labels
    alternate above/below their box, to keep dense-crowd scenes legible."""
    set_publication_style()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(9, 9 * h / w))
    ax.imshow(rgb)

    confident = [b for b in boxes if b[5] >= min_confidence]
    faint = [b for b in boxes if b[5] < min_confidence]

    for x1, y1, x2, y2, _label, _conf in faint:
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#00E676", linewidth=0.8, alpha=0.5))

    confident.sort(key=lambda b: b[0])
    for i, (x1, y1, x2, y2, label, conf) in enumerate(confident):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#00E676", linewidth=1.6))
        above = (i % 2 == 0)
        ty = max(y1 - 3, 0) if above else min(y2 + 3, h)
        va = "bottom" if above else "top"
        ax.text(x1, ty, f"{label} {conf:.2f}", color="white", fontsize=6.5, va=va,
                bbox=dict(facecolor="#00A152", alpha=0.85, pad=1.0, edgecolor="none"))

    ax.set_title(f"{title}  ({len(confident)} confident / {len(boxes)} total detections)")
    ax.axis("off")
    return _save(fig, save_path)


# --------------------------------------------------------------------------------------
# ResNet intermediate feature maps
# --------------------------------------------------------------------------------------

def plot_resnet_feature_maps(activations: dict[str, np.ndarray], save_path: str | Path, n_channels: int = 6, title: str = "ResNet50 Intermediate Layer Activations"):
    """`activations`: {layer_name: (C, H, W) array}, e.g. from vad.gradcam.capture_intermediate_activations."""
    set_publication_style()
    layer_names = list(activations.keys())
    fig, axes = plt.subplots(len(layer_names), n_channels, figsize=(1.6 * n_channels, 1.6 * len(layer_names)))
    if len(layer_names) == 1:
        axes = axes[np.newaxis, :]

    for row, layer_name in enumerate(layer_names):
        maps = activations[layer_name]
        for col in range(n_channels):
            ax = axes[row, col]
            if col < maps.shape[0]:
                fmap = maps[col]
                fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
                ax.imshow(fmap, cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(layer_name, fontsize=10)
    fig.suptitle(title)
    return _save(fig, save_path)


def plot_gradcam_figure(frame_bgr: np.ndarray, cam: np.ndarray, overlay_bgr: np.ndarray, save_path: str | Path, title: str = "Grad-CAM: Visual Anomaly Attribution"):
    set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    axes[0].imshow(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input frame")
    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    return _save(fig, save_path)


# --------------------------------------------------------------------------------------
# 3D embedding views
# --------------------------------------------------------------------------------------

def _project_3d(embeddings: np.ndarray, method: str = "pca"):
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=3, random_state=0).fit_transform(embeddings)
    from sklearn.manifold import TSNE
    return TSNE(n_components=3, random_state=0, init="pca").fit_transform(embeddings)


def plot_embedding_3d_interactive(embeddings: np.ndarray, labels: np.ndarray, save_path_html: str | Path, method: str = "pca", title: str = "3D Feature Embedding (Normal vs. Anomalous)"):
    """Interactive, rotatable 3D scatter of ResNet feature embeddings, saved as standalone HTML."""
    import plotly.graph_objects as go

    coords = _project_3d(embeddings, method=method)
    labels = labels.astype(bool)

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=coords[~labels, 0], y=coords[~labels, 1], z=coords[~labels, 2],
        mode="markers", name="Normal",
        marker=dict(size=3, color=PALETTE["normal"], opacity=0.7),
    ))
    fig.add_trace(go.Scatter3d(
        x=coords[labels, 0], y=coords[labels, 1], z=coords[labels, 2],
        mode="markers", name="Anomalous",
        marker=dict(size=3, color=PALETTE["anomalous"], opacity=0.7),
    ))
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title=f"{method.upper()}-1", yaxis_title=f"{method.upper()}-2", zaxis_title=f"{method.upper()}-3"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    save_path_html = Path(save_path_html)
    save_path_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(save_path_html.with_suffix(".html")))
    try:
        fig.write_image(str(save_path_html.with_suffix(".png")), width=1000, height=800, scale=2)
    except Exception as e:
        print(f"  (static PNG export of interactive 3D plot skipped: {e})")
    return save_path_html


def plot_embedding_3d_static(embeddings: np.ndarray, labels: np.ndarray, save_path: str | Path, method: str = "pca", title: str = "3D Feature Embedding (Normal vs. Anomalous)"):
    """Print-ready static version: the same 3D projection viewed from three fixed angles
    in one multi-panel figure, since an interactive HTML plot can't go in a paper."""
    set_publication_style()
    coords = _project_3d(embeddings, method=method)
    labels = labels.astype(bool)

    angles = [(20, -60), (20, 30), (60, -30)]
    fig = plt.figure(figsize=(4.2 * len(angles), 4.2))
    for i, (elev, azim) in enumerate(angles):
        ax = fig.add_subplot(1, len(angles), i + 1, projection="3d")
        ax.scatter(coords[~labels, 0], coords[~labels, 1], coords[~labels, 2], s=6, alpha=0.6, color=PALETTE["normal"], label="Normal")
        ax.scatter(coords[labels, 0], coords[labels, 1], coords[labels, 2], s=6, alpha=0.6, color=PALETTE["anomalous"], label="Anomalous")
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel(f"{method.upper()}-1", labelpad=2, fontsize=8)
        ax.set_ylabel(f"{method.upper()}-2", labelpad=2, fontsize=8)
        ax.set_zlabel(f"{method.upper()}-3", labelpad=2, fontsize=8)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(title)
    return _save(fig, save_path)


# --------------------------------------------------------------------------------------
# Hyperparameter search heatmap (print-ready complement to Optuna's own HTML plots)
# --------------------------------------------------------------------------------------

def plot_optuna_study(study, save_dir: str | Path, prefix: str = "hpo"):
    """Export Optuna's built-in optimization-history / param-importance / slice / parallel-
    coordinate plots. Each is saved as interactive HTML always, plus a static PNG when
    kaleido is available (falls back to HTML-only otherwise, printed as a note)."""
    import optuna.visualization as ov

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    figs = {
        "optimization_history": ov.plot_optimization_history(study),
        "param_importances": ov.plot_param_importances(study),
        "slice": ov.plot_slice(study),
        "parallel_coordinate": ov.plot_parallel_coordinate(study),
    }
    for name, fig in figs.items():
        out = save_dir / f"{prefix}_{name}"
        fig.write_html(str(out.with_suffix(".html")))
        try:
            fig.write_image(str(out.with_suffix(".png")), width=1000, height=650, scale=2)
        except Exception as e:
            print(f"  (static PNG export of {name} skipped: {e})")
    return save_dir


def plot_hpo_heatmap(param_x: np.ndarray, param_y: np.ndarray, values: np.ndarray, x_label: str, y_label: str, save_path: str | Path, title: str = "Hyperparameter Search: AUC"):
    set_publication_style()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(values, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(param_x)))
    ax.set_xticklabels([f"{v:.3g}" for v in param_x], rotation=45, ha="right")
    ax.set_yticks(range(len(param_y)))
    ax.set_yticklabels([f"{v:.3g}" for v in param_y])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label="AUC")
    return _save(fig, save_path)
