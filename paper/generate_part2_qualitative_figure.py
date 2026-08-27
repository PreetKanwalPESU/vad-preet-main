"""Generates fig17_ffp_qualitative_grid: real actual/predicted/error-map triples from
the trained future-frame-prediction model (Part 2), at several timesteps spanning a
representative clip's normal and anomalous regions -- the FFP analogue of fig9's
VLR qualitative grid, built from actual model output, not an illustration.

Run from the paper/ directory: python generate_part2_qualitative_figure.py
"""

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART2"))

from frame_prediction import DEFAULT_CONFIGS, load_frame_gray, load_trained  # noqa: E402
from visualize import pick_representative_clip  # noqa: E402

DATASET = "ucsd_ped2"


@torch.no_grad()
def actual_pred_error(model, cfg, device, frame_paths, frame_idx):
    offset = cfg.seq_len - 1
    frames = [load_frame_gray(p, cfg.image_size)
             for p in frame_paths[frame_idx - offset: frame_idx + 1]]
    x = torch.from_numpy(np.stack(frames[:-1])[None]).to(device)
    with torch.autocast(device_type=device, enabled=(device == "cuda")):
        pred = model(x)[0, 0].float().cpu().numpy()
    actual = frames[-1]
    error = (pred - actual) ** 2
    psnr = 10 * np.log10(4.0 / max(error.mean(), 1e-10))
    return actual, pred, error, psnr


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DEFAULT_CONFIGS[DATASET]
    model, _ = load_trained(cfg, device=device)
    model.eval()

    clip_name, paths, labels = pick_representative_clip(DATASET, cfg)
    offset = cfg.seq_len - 1
    n = len(paths)

    norm_idx = np.where(labels[offset:] == 0)[0] + offset
    anom_idx = np.where(labels[offset:] == 1)[0] + offset
    picks = []
    if len(norm_idx):
        picks.append(int(norm_idx[len(norm_idx) // 3]))
    if len(anom_idx):
        picks.append(int(anom_idx[0]))
        picks.append(int(anom_idx[len(anom_idx) // 2]))
        picks.append(int(anom_idx[min(len(anom_idx) - 1, 4 * len(anom_idx) // 5)]))
    picks = sorted(set(p for p in picks if offset <= p < n))[:4]

    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 2.55 * len(picks)))
    plt.rcParams.update({"font.family": "serif", "font.size": 10.5})
    if len(picks) == 1:
        axes = axes[None, :]

    for row, idx in enumerate(picks):
        actual, pred, error, psnr = actual_pred_error(model, cfg, device, paths, idx)
        is_anom = bool(labels[idx])
        tag = "ANOMALOUS" if is_anom else "normal"
        color = "#D8453B" if is_anom else "#4C72B0"

        axes[row, 0].imshow(actual, cmap="gray", vmin=-1, vmax=1)
        axes[row, 0].set_ylabel(f"frame {idx}\n{tag}", fontsize=9.5, color=color, fontweight="bold")
        axes[row, 1].imshow(pred, cmap="gray", vmin=-1, vmax=1)
        axes[row, 2].imshow(error, cmap="inferno")
        axes[row, 2].text(0.98, 0.04, f"PSNR={psnr:.1f}dB", transform=axes[row, 2].transAxes,
                          fontsize=8, color="white", ha="right", va="bottom")

        for col, title in enumerate(["Actual", "Predicted", "Squared error"]):
            if row == 0:
                axes[row, col].set_title(title, fontsize=10.5)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        for spine in axes[row, 0].spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(2.0)

    fig.suptitle(f"{DATASET} / {clip_name} -- future-frame prediction across the clip", y=0.995)
    fig.tight_layout()
    out = PAPER_DIR / "assets" / "fig17_ffp_qualitative_grid"
    fig.savefig(str(out) + ".jpg", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}.jpg/.pdf (clip={clip_name}, frames={picks})")


if __name__ == "__main__":
    main()
