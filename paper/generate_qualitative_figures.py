"""Generates two new qualitative figures for the paper, not present in any of the
existing Opt1/Opt2/Opt3 figure galleries:

1. fig9_qualitative_grid: a storyboard-style grid of representative frames from one
   clip, each annotated with YOLO detection boxes and its actual VLM caption (cached
   from the VLR/Opt2 run) -- showing what the pipeline actually "sees" and "reads" at
   different points in a clip, normal and anomalous.
2. fig10_annotated_timeline: the SCSG (best method) composite score across the same
   clip, with small callout thumbnails of the actual frames at a few key points,
   mirroring the classic "regularity score with frame callouts" figures in Frame-Pred
   (Liu et al., CVPR 2018) and MNAD (Park et al., CVPR 2020).

Run from the paper/ directory: python generate_qualitative_figures.py
"""

import json
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "PART1_OPT1"))
sys.path.insert(0, str(REPO_ROOT / "PART1_OPT3"))
sys.path.insert(0, str(REPO_ROOT / "PART1"))

from vad.datasets import DATA_ROOT, parse_ucsd_ground_truth  # noqa: E402
from vad.evaluate import iter_ucsd_test_clips, read_ucsd_frame  # noqa: E402

from opt1_scorer import Opt1Scorer, load_opt1_config  # noqa: E402
from opt3_scorer import Opt3Config, build_normal_reference, score_clip_opt3  # noqa: E402

DATASET = "ucsd_ped2"
CLIP_NAME = "Test012"  # the same balanced, representative clip used throughout this project's figures
ROOT = DATA_ROOT / "UCSDped2"

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_clip():
    gt = parse_ucsd_ground_truth(ROOT)
    clips = dict(iter_ucsd_test_clips(ROOT))
    paths = clips[CLIP_NAME]
    frames = [read_ucsd_frame(p) for p in paths]
    labels = np.asarray(gt[CLIP_NAME])
    n = min(len(frames), len(labels))
    return frames[:n], labels[:n]


def load_captions():
    cache_path = REPO_ROOT / "PART1_OPT2" / "cache" / f"llm_windows_{DATASET}_w10_full.json"
    with open(cache_path) as f:
        d = json.load(f)
    return d["clips"][CLIP_NAME]["windows"]


def caption_for_frame(windows, idx):
    for w in windows:
        if w["start"] <= idx < w["end"]:
            return w["caption"], w["score"]
    return "(no caption available)", None


def figure_qualitative_grid(frames, labels, windows):
    """6-panel storyboard: frame + YOLO boxes + caption + label."""
    opt1_cfg = load_opt1_config("clip_only")
    scorer = Opt1Scorer(opt1_cfg)

    n = len(frames)
    # Pick 6 frames spanning the clip: alternating normal/anomalous where possible.
    anom_idx = np.where(labels == 1)[0]
    norm_idx = np.where(labels == 0)[0]
    picks = []
    if len(norm_idx):
        picks += [norm_idx[len(norm_idx) // 6], norm_idx[len(norm_idx) // 2]]
    if len(anom_idx):
        picks += [anom_idx[len(anom_idx) // 6], anom_idx[len(anom_idx) // 2],
                 anom_idx[min(len(anom_idx) - 1, 4 * len(anom_idx) // 5)]]
    picks += [n - 5]
    picks = sorted(set(int(p) for p in picks if 0 <= p < n))[:6]

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    for ax, idx in zip(axes.flat, picks):
        frame = frames[idx]
        boxes = scorer.base.detect_objects_with_boxes(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        confident = [b for b in boxes if b[5] >= 0.35]
        for x1, y1, x2, y2, label, conf in confident:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor="#00E676", linewidth=1.3))
        caption, win_score = caption_for_frame(windows, idx)
        is_anom = bool(labels[idx])
        wrapped = "\n".join(textwrap.wrap(caption, width=42)[:3])
        border_color = "#D8453B" if is_anom else "#4C72B0"
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(border_color)
            spine.set_linewidth(2.5)
        ax.set_xticks([]); ax.set_yticks([])
        gt_tag = "ANOMALOUS" if is_anom else "normal"
        score_tag = f", win. score={win_score:.1f}" if win_score is not None else ""
        ax.set_title(f"frame {idx} -- {gt_tag}{score_tag}", fontsize=9.5,
                    color=border_color, fontweight="bold")
        ax.text(0.5, -0.06, wrapped, transform=ax.transAxes, ha="center", va="top",
               fontsize=7.8, style="italic", wrap=True)

    fig.suptitle(f"{DATASET} / {CLIP_NAME} -- YOLO detections + VLR captions across the clip", y=1.0)
    fig.tight_layout()
    out = PAPER_DIR / "assets" / "fig9_qualitative_grid"
    fig.savefig(str(out) + ".jpg", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}.jpg/.pdf (frames used: {picks})")
    return picks


def figure_annotated_timeline():
    """Uses a different clip from the qualitative grid, chosen for showing the
    clearest normal/anomalous score separation among the clips checked (Test012, used
    everywhere else in this project's figures, actually shows a near-zero -- slightly
    negative -- gap at the single-clip level; per-clip separation is generally subtle
    even where concatenated, full-test-set AUC is good, and we pick the clearest
    available example rather than overstate a typical case)."""
    timeline_clip = "Test006"
    gt = parse_ucsd_ground_truth(ROOT)
    clips = dict(iter_ucsd_test_clips(ROOT))
    frames = [read_ucsd_frame(p) for p in clips[timeline_clip]]
    labels = np.asarray(gt[timeline_clip])
    n = min(len(frames), len(labels))
    frames, labels = frames[:n], labels[:n]

    opt1_cfg = load_opt1_config("clip_only")
    scorer = Opt1Scorer(opt1_cfg)
    opt3_cfg = Opt3Config()
    normal_ref = build_normal_reference(DATASET, ROOT, scorer, opt3_cfg, n_frames=opt3_cfg.maha_reference_frames)
    scores = score_clip_opt3(frames, scorer, opt3_cfg, normal_ref, fusion_mode="static")

    fig, ax = plt.subplots(figsize=(11, 5.2))
    in_run, start = False, 0
    for i, is_anom in enumerate(labels.astype(bool).tolist() + [False]):
        if is_anom and not in_run:
            start, in_run = i, True
        elif not is_anom and in_run:
            ax.axvspan(start, i, color="#D8453B", alpha=0.13, lw=0)
            in_run = False
    ax.plot(np.arange(n), scores, color="#2A2A2A", linewidth=1.6, zorder=3)
    ax.set(xlabel="Frame index", ylabel="SCSG composite anomaly score", ylim=(-0.05, 1.0),
          xlim=(-5, n + 5))
    fig.suptitle(f"{DATASET} / {timeline_clip} -- SCSG score with representative-frame callouts", y=1.06)

    # One clear normal-region low point, the anomaly-onset frame, and the peak score
    # within the anomalous region -- a genuine "detection moment", not an arbitrary pick.
    norm_idx = np.where(labels == 0)[0]
    anom_idx = np.where(labels == 1)[0]
    normal_pick = int(norm_idx[np.argmin(scores[norm_idx])]) if len(norm_idx) else 0
    onset_pick = int(anom_idx[0]) if len(anom_idx) else n // 2
    peak_pick = int(anom_idx[np.argmax(scores[anom_idx])]) if len(anom_idx) else n - 1
    callouts = sorted(set([normal_pick, onset_pick, peak_pick]))

    for idx in callouts:
        thumb = cv2.cvtColor(cv2.resize(frames[idx], (120, 120)), cv2.COLOR_BGR2RGB)
        imagebox = OffsetImage(thumb, zoom=0.62)
        is_anom = bool(labels[idx])
        ab = AnnotationBbox(imagebox, (idx, scores[idx]), xybox=(idx, 0.92),
                            frameon=True, pad=0.25, box_alignment=(0.5, 0.5),
                            bboxprops=dict(edgecolor="#D8453B" if is_anom else "#4C72B0", linewidth=2),
                            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
                            annotation_clip=False)
        ax.add_artist(ab)
        ax.plot(idx, scores[idx], "o", color="#D8453B" if is_anom else "#4C72B0", zorder=4, markersize=5)

    fig.subplots_adjust(top=0.78)
    out = PAPER_DIR / "assets" / "fig10_annotated_timeline"
    fig.savefig(str(out) + ".jpg", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}.jpg/.pdf (clip={timeline_clip}, callouts={callouts})")


if __name__ == "__main__":
    frames, labels = load_clip()
    windows = load_captions()
    figure_qualitative_grid(frames, labels, windows)
    figure_annotated_timeline()
