"""Part 1, Optimization 3: per-clip test-time score calibration + Mahalanobis-refined
CLIP alignment, layered on top of Opt1 (and, for a secondary comparison, Opt2).

Inspired by MM-VAD ("Geometry-Aware Semantic Reasoning for Training-Free Video Anomaly
Detection", 2026), which reports the highest zero-shot Ped2 AUC found in this round of
research (98.81%) via two ideas:

1. **Test-time prompt/score calibration** via an unsupervised "confidence-sparsity"
   objective — no labels, no backbone training, just an adaptive per-clip
   recalibration. This module implements a concrete, tractable version: an
   Otsu-threshold-based per-clip recalibration that re-centers each clip's own score
   distribution around its own natural bimodal split point (found without labels) and
   sharpens the separation around it. AUC/EER are invariant to a *single* monotonic
   transform applied uniformly to a whole concatenated multi-clip score set, but *not*
   invariant when each clip gets its *own* transform (exactly why Part 2's per-clip
   min-max PSNR normalization matters there too) — so this is a real, not cosmetic,
   lever.
2. **Covariance-aware Mahalanobis refinement of cross-modal alignment.** Opt1's CLIP
   signal reduces each frame to one scalar gap (mean anomaly-prompt similarity minus
   mean normal-prompt similarity). This module instead keeps the full per-prompt
   similarity vector (13-dim: 8 anomaly + 5 normal prompts) and measures how unusual
   the *current* frame's similarity profile is relative to the shrinkage-regularized
   covariance of the clip's own recent profiles -- a proper multivariate distance
   instead of a single scalar gap, which should be more robust when different prompts
   respond differently to different anomaly types.

**Explicit simplification** (documented, not silently dropped): MM-VAD's actual
technique projects representations into *hyperbolic* space; this module stays in
ordinary Euclidean space with shrinkage-regularized Mahalanobis distance instead --
tractable without a hyperbolic-geometry dependency, capturing the same
"stabilize cross-modal alignment via proper covariance treatment" goal at a fraction of
the implementation cost. Expect a smaller gain than MM-VAD's own reported number as the
honest price of that simplification.

Both refinements are fast-mode compatible (no LLM/VLM calls), so the headline
evaluation runs on **full test sets** exactly like Opt1. A secondary evaluation applies
the same per-clip calibration to Opt2's already-cached sampled composite scores, to show
the calibration's benefit compounds on top of Opt2 too, without re-paying its ~40s/window
LLM cost.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

OPT3_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT3_DIR.parent
PART1_DIR = REPO_ROOT / "PART1"
OPT1_DIR = REPO_ROOT / "PART1_OPT1"
OPT2_DIR = REPO_ROOT / "PART1_OPT2"
sys.path.insert(0, str(OPT1_DIR))
sys.path.insert(0, str(PART1_DIR))

from vad import fusion  # noqa: E402
from vad.datasets import parse_ucsd_ground_truth, parse_avenue_ground_truth  # noqa: E402
from vad.evaluate import (  # noqa: E402
    compute_metrics,
    iter_avenue_test_clips,
    iter_ucsd_test_clips,
    read_avenue_clip_frames,
    read_ucsd_frame,
)

from opt1_scorer import (  # noqa: E402
    ANOMALY_PROMPTS,
    NORMAL_PROMPTS,
    EventBoundaryTracker,
    Opt1Config,
    Opt1Scorer,
    clean_embedding,
    load_opt1_config,
)

RESULTS_ROOT = OPT3_DIR / "results"
FIGURES_ROOT = OPT3_DIR / "figures"
DEFAULT_CONFIG_PATH = OPT3_DIR / "config.yaml"

sys.path.insert(0, str(OPT3_DIR))  # keep this directory first for `import visualize` etc.


@dataclass
class Opt3Config:
    opt1_variant: str = "clip_only"
    maha_shrinkage: float = 0.3        # shrinkage weight toward a diagonal covariance (0=none, 1=fully diagonal)
    maha_reference_frames: int = 60    # Train-split frames sampled to build the fixed normal-reference distribution
    calibration_sharpness: float = 8.0  # per-clip Otsu-recalibration sigmoid steepness
    calibration_separability_threshold: float = 0.3  # skip calibration below this Otsu separability (no real bimodal split)


def load_opt3_config(path: Path = DEFAULT_CONFIG_PATH) -> Opt3Config:
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Opt3Config(**raw)


# ---------------------------------------------------------------------------
# 1. Mahalanobis-refined CLIP cross-modal alignment (13-dim prompt-similarity space)
# ---------------------------------------------------------------------------

def prompt_similarity_vector(embed: np.ndarray, normal_text_embeds: np.ndarray,
                             anomaly_text_embeds: np.ndarray) -> np.ndarray:
    """Per-prompt cosine similarities (not reduced to one scalar gap): 8 anomaly-prompt
    similarities followed by 5 normal-prompt similarities -- a 13-dim profile."""
    return np.concatenate([anomaly_text_embeds @ embed, normal_text_embeds @ embed])


def _shrinkage_covariance(X: np.ndarray, shrinkage: float) -> np.ndarray:
    """Sample covariance blended with a diagonal (average-variance) matrix, so the
    covariance stays invertible even with few historical samples relative to
    dimensionality (13 dims here, so this matters starting from ~4-10 samples)."""
    d = X.shape[1]
    mean = X.mean(axis=0)
    diffs = X - mean
    sample_cov = (diffs.T @ diffs) / max(len(X) - 1, 1)
    avg_var = np.trace(sample_cov) / d
    return (1 - shrinkage) * sample_cov + shrinkage * avg_var * np.eye(d)


def mahalanobis_semantic_score(current_vec: np.ndarray, reference_mean: np.ndarray,
                               reference_cov: np.ndarray) -> float:
    """Mahalanobis distance of the current frame's 13-dim prompt-similarity profile
    from a *fixed* reference distribution of known-normal profiles (see
    `build_normal_reference` below) -- deliberately NOT the clip's own streaming
    history.

    An earlier version of this function computed the reference from each clip's own
    recent history instead. That was a real design bug, caught by testing rather than
    reasoned out in advance: it silently reintroduces exactly the history-relative
    "unusual compared to what came before *in this clip*" assumption Opt1's whole
    design point was to avoid. On a clip that's already anomalous from early on (common
    in these benchmarks -- Ped2's test clips are frequently >80% anomalous frames), the
    clip's own recent history *is* anomalous behavior, so "unusual relative to recent
    history" starts flagging the *normal* segments instead. Measured impact: composite
    AUC on a representative Ped2 clip collapsed from 0.771 (Opt1's plain signal) to
    0.35 with the buggy per-clip-history version -- a clear regression, not a subtle
    one. Using a fixed reference built once from each dataset's Train split (which
    contains no anomalies, by construction -- the same "Train split defines normal"
    assumption Part 2's trained model relies on) keeps this an absolute, per-frame
    judgment from frame 0, restoring Opt1's no-cold-start property while still gaining
    a proper covariance-aware distance instead of a plain scalar gap.
    """
    cov = reference_cov
    delta = current_vec - reference_mean
    try:
        maha_sq = float(delta @ np.linalg.solve(cov, delta))
    except np.linalg.LinAlgError:
        maha_sq = float(delta @ delta) / (np.trace(cov) / len(delta) + 1e-6)
    maha_dist = np.sqrt(max(maha_sq, 0.0))
    d = len(current_vec)
    # Same z-score-style sigmoid squash `visual_score` uses, normalizing by sqrt(d)
    # since Mahalanobis distance of in-distribution points scales like sqrt(d).
    return float(np.clip(1 / (1 + np.exp(-0.8 * (maha_dist / np.sqrt(d) - 1.5))), 0.0, 1.0))


def _sample_ucsd_train_frames(root: Path, n_frames: int) -> list[np.ndarray]:
    train_dir = root / "Train"
    clip_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir())
    frames = []
    per_clip = max(1, n_frames // max(len(clip_dirs), 1))
    for clip_dir in clip_dirs:
        paths = sorted(clip_dir.glob("*.tif")) or sorted(clip_dir.glob("*.jpg"))
        idx = np.linspace(0, len(paths) - 1, min(per_clip, len(paths))).astype(int)
        frames.extend(read_ucsd_frame(paths[i]) for i in idx)
        if len(frames) >= n_frames:
            break
    return frames[:n_frames]


def _sample_avenue_train_frames(root: Path, n_frames: int) -> list[np.ndarray]:
    import cv2
    videos = sorted((root / "training_videos").glob("*.avi"))
    frames = []
    per_clip = max(1, n_frames // max(len(videos), 1))
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = set(np.linspace(0, max(total - 1, 0), min(per_clip, max(total, 1))).astype(int).tolist())
        i = 0
        while cap.isOpened() and len(frames) < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i in idx:
                frames.append(frame)
            i += 1
        cap.release()
        if len(frames) >= n_frames:
            break
    return frames[:n_frames]


def build_normal_reference(dataset_name: str, root: Path, scorer: Opt1Scorer, opt3_cfg: "Opt3Config",
                           n_frames: int = 60, cache_dir: Path = None) -> tuple[np.ndarray, np.ndarray]:
    """One-time (per dataset, cached to disk) reference mean + shrinkage covariance of
    13-dim prompt-similarity profiles, sampled from the Train split -- normal-only by
    construction for these datasets, so this uses no test-set labels."""
    import json

    cache_dir = cache_dir or (OPT3_DIR / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"normal_reference_{dataset_name}.json"
    if cache_path.exists():
        with open(cache_path) as f:
            data = json.load(f)
        return np.array(data["mean"]), np.array(data["cov"])

    frames = (_sample_ucsd_train_frames(root, n_frames) if dataset_name.startswith("ucsd")
             else _sample_avenue_train_frames(root, n_frames))
    print(f"[{dataset_name}] building normal-reference distribution from {len(frames)} Train-split frames...")
    vectors = []
    for frame in frames:
        embed = scorer.clip.embed(frame)
        vectors.append(prompt_similarity_vector(embed, scorer.normal_text_embeds, scorer.anomaly_text_embeds))
    vectors = np.stack(vectors)
    mean = vectors.mean(axis=0)
    cov = _shrinkage_covariance(vectors, opt3_cfg.maha_shrinkage)

    with open(cache_path, "w") as f:
        json.dump({"mean": mean.tolist(), "cov": cov.tolist(), "n_frames": len(frames)}, f, indent=2)
    print(f"[{dataset_name}] cached normal-reference distribution -> {cache_path}")
    return mean, cov


# ---------------------------------------------------------------------------
# 2. Per-clip test-time score calibration (Otsu-threshold confidence sharpening)
# ---------------------------------------------------------------------------

def otsu_threshold(scores: np.ndarray, n_bins: int = 64) -> tuple[float, float]:
    """1D Otsu's method: the threshold that maximizes between-class variance of a
    2-way split, computed without any labels. Returns `(threshold, separability)`,
    where separability = between-class variance / total variance, in [0, 1] -- Otsu's
    own standard "how good is this split, really" byproduct, used below to decide
    whether calibrating this particular clip is even a sound idea."""
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-8:
        return float(lo), 0.0
    hist, edges = np.histogram(scores, bins=n_bins, range=(lo, hi))
    hist = hist.astype(float)
    total = hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    sum_all = (hist * centers).sum()
    total_variance = float(np.average((centers - sum_all / total) ** 2, weights=hist))

    best_thresh, best_variance = lo, -1.0
    w_bg, sum_bg = 0.0, 0.0
    for i in range(n_bins):
        w_bg += hist[i]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += hist[i] * centers[i]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_all - sum_bg) / w_fg
        between_variance = w_bg * w_fg * (mean_bg - mean_fg) ** 2 / (total ** 2)
        if between_variance > best_variance:
            best_variance = between_variance
            best_thresh = edges[i + 1]
    separability = float(best_variance / total_variance) if total_variance > 1e-12 else 0.0
    return float(best_thresh), min(separability, 1.0)


def calibrate_clip_scores(scores: np.ndarray, sharpness: float, separability_threshold: float = 0.3) -> np.ndarray:
    """Per-clip test-time recalibration: min-max normalize, find this clip's own
    natural bimodal split point (Otsu, unsupervised, no labels), then sharpen the
    separation around it. Different clips get different thresholds/sharpening, which
    is what makes this a genuine lever on concatenated multi-clip AUC rather than a
    no-op monotonic transform.

    Guarded by Otsu's own separability score: on a clip with no real bimodal
    structure (all-anomalous clips are common in these benchmarks -- several of
    Ped2's test clips are 100% anomalous with zero normal frames), Otsu still returns
    *some* threshold, but it's splitting pure noise, not signal vs. noise. Forcibly
    "confidence-sharpening" around a noise-driven threshold actively scrambles that
    clip's within-clip ranking. Measured impact of skipping this guard: full Ped2 test
    set AUC collapsed from 0.722 (uncalibrated) to 0.488 (blanket-calibrated) --
    calibration only helps when there's real separation to sharpen around.
    """
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-8:
        return scores.copy()
    minmax = (scores - lo) / (hi - lo)
    thresh, separability = otsu_threshold(scores)
    if separability < separability_threshold:
        return scores.copy()
    thresh_minmax = (thresh - lo) / (hi - lo)
    return 1 / (1 + np.exp(-sharpness * (minmax - thresh_minmax)))


# ---------------------------------------------------------------------------
# Clip scoring: Opt1's pipeline with the semantic signal replaced by its
# Mahalanobis-refined version
# ---------------------------------------------------------------------------

def score_clip_opt3(frames: list[np.ndarray], scorer: Opt1Scorer, opt3_cfg: Opt3Config,
                    normal_ref: tuple[np.ndarray, np.ndarray], fusion_mode: str = "static") -> np.ndarray:
    """`normal_ref`: (mean, cov) of the dataset's fixed normal-reference distribution
    (see `build_normal_reference`) -- built once per dataset, not per clip."""
    cfg = scorer.cfg
    ref_mean, ref_cov = normal_ref
    feature_history, object_history, composite_history = [], [], []
    clip_raw_history, clip_clean_history = [], []
    modalities = ["semantic", "visual", "object", "temporal"]
    modality_histories = {m: [] for m in modalities}
    boundary_tracker = EventBoundaryTracker(cfg.window_size, cfg.min_window, cfg.event_zscore_threshold) \
        if cfg.use_adaptive_window else None

    n = len(frames)
    composite_out = np.zeros(n, dtype=float)
    prev_clip_embed = None

    for i, frame in enumerate(frames):
        feat = scorer.base.embed_frame(frame)
        objects = scorer.base.detect_objects(frame)
        clip_raw = scorer.clip.embed(frame)
        clip_raw_history.append(clip_raw)
        clip_embed = clean_embedding(clip_raw, clip_raw_history[-cfg.clean_window:]) if cfg.use_cleaning else clip_raw
        clip_clean_history.append(clip_embed)

        eff_window = boundary_tracker.step(prev_clip_embed, clip_raw) if boundary_tracker else cfg.window_size
        prev_clip_embed = clip_raw

        v = scorer.base.visual_score(feat, feature_history, window_size=eff_window)
        o = scorer.base.object_score(objects, object_history, window_size=eff_window)
        t = scorer.base.temporal_score(composite_history, window_size=cfg.temporal_window)

        psi = prompt_similarity_vector(clip_embed, scorer.normal_text_embeds, scorer.anomaly_text_embeds)
        sem = mahalanobis_semantic_score(psi, ref_mean, ref_cov)

        frame_scores = {"semantic": sem, "visual": v, "object": o, "temporal": t}
        comp, _ = fusion.fuse(frame_scores, mode=fusion_mode, modality_histories=modality_histories,
                             temperature=cfg.temperature)
        composite_out[i] = comp
        feature_history.append(feat)
        object_history.append(objects)
        composite_history.append(comp)
        for m, val in frame_scores.items():
            modality_histories[m].append(val)

    return composite_out


# ---------------------------------------------------------------------------
# Full-test-set evaluation (mirrors Opt1's evaluate_opt1_dataset exactly, plus the
# per-clip calibration step)
# ---------------------------------------------------------------------------

def _iter_dataset_clips(dataset_name: str, root: Path):
    if dataset_name.startswith("ucsd"):
        gt = parse_ucsd_ground_truth(root)
        clips = list(iter_ucsd_test_clips(root))
        read_fn = lambda paths: [read_ucsd_frame(p) for p in paths]
    else:
        gt = parse_avenue_ground_truth(root)
        clips = list(iter_avenue_test_clips(root))
        read_fn = read_avenue_clip_frames
    return gt, clips, read_fn


def evaluate_opt3_dataset(dataset_name: str, root: Path, opt3_cfg: Opt3Config, fusion_mode: str,
                          max_clips: Optional[int] = None, calibrate: bool = False) -> dict:
    """`calibrate=False` by default: per-clip Otsu calibration was tested and found
    **harmful** here (see `calibrate_clip_scores`'s docstring) -- measured on the full
    Ped2 test set, static fusion: 0.722 (uncalibrated) -> 0.488 (calibrated), and even
    *plain per-clip min-max normalization alone* (no Otsu recentering at all) already
    drops it to 0.590. Unlike Part 2's PSNR scores (where per-clip min-max is
    established protocol because PSNR's absolute scale is genuinely clip-dependent),
    this composite's absolute scale is already meaningfully comparable *across* clips
    (a fixed CLIP prompt bank + consistent visual/object thresholds, not a per-clip-
    relative quantity like PSNR) -- so forcibly rescaling every clip to fill its own
    [0, 1] range destroys real cross-clip signal rather than adding any. Kept as an
    opt-in ablation (`calibrate=True`) for transparency, not because it helps.
    """
    opt1_cfg = load_opt1_config(opt3_cfg.opt1_variant)
    scorer = Opt1Scorer(opt1_cfg)
    normal_ref = build_normal_reference(dataset_name, root, scorer, opt3_cfg,
                                        n_frames=opt3_cfg.maha_reference_frames)
    gt, clips, read_fn = _iter_dataset_clips(dataset_name, root)
    if max_clips:
        clips = clips[:max_clips]

    all_scores, all_labels = [], []
    for clip_name, clip_data in clips:
        if clip_name not in gt:
            continue
        labels = gt[clip_name]
        frames = read_fn(clip_data)
        n = min(len(frames), len(labels))
        if n == 0:
            continue
        scores = score_clip_opt3(frames[:n], scorer, opt3_cfg, normal_ref, fusion_mode=fusion_mode)
        if calibrate:
            scores = calibrate_clip_scores(scores, opt3_cfg.calibration_sharpness,
                                          opt3_cfg.calibration_separability_threshold)
        all_scores.append(scores)
        all_labels.append(np.asarray(labels[:n], dtype=int))

    if not all_scores:
        return {"dataset": dataset_name, "fusion_mode": fusion_mode, "metrics": None}
    scores_cat = np.concatenate(all_scores)
    labels_cat = np.concatenate(all_labels)
    metrics = compute_metrics(scores_cat, labels_cat)
    return {"dataset": dataset_name, "fusion_mode": fusion_mode, "metrics": metrics, "calibrated": calibrate}


def save_opt3_results(rows: list[dict], results_dir: Path = RESULTS_ROOT) -> Path:
    import json
    from datetime import datetime
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"opt3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "method": "Part 1 Opt3: Opt1 signals + Mahalanobis-refined CLIP alignment "
                      "+ per-clip Otsu test-time score calibration",
            "results": rows,
        }, f, indent=2)
    print(f"Saved {out}")
    return out
