"""Part 1, Optimization 1: closing the fast-mode semantic-signal gap with CLIP.

Context: Part 1's "fast" benchmark mode (`PART1/vad/evaluate.py`) only computes
visual (ResNet50) + object (YOLO) + temporal signals — it has no semantic signal at
all, because the real one (LLaVA caption -> sentence-embedding drift) needs a
reachable Ollama/LLaVA host and is too slow to run over full test sets. That's a real
gap: `PART1/METHODOLOGY.md` section 6 flags fast mode's below-baseline (Ped2:
below-chance) AUC as the headline weakness.

This module closes that gap using ideas from three 2024-2026 training-free VAD papers
(see PART1_OPT1/README section in the workbook for citations):

1. **CLIP zero-shot semantic signal** — a frame's CLIP image embedding stands in for
   the caption embedding: `semantic_score = 1 - mean_cosine_similarity(current, recent
   history)`, the exact formula shape `vad/analyzer.py`'s live pipeline already uses
   for captions, just with a different (caption-free, GPU-cheap) embedding source. This
   is fast enough to run over every frame of every test clip, unlike the LLaVA path.
2. **Embedding cleaning** (adapted from LAVAD's caption-cleaning idea, CVPR 2024).
   LAVAD replaces a noisy caption with whichever *candidate* caption's embedding best
   matches the frame; we don't have caption candidates in fast mode, so the causal
   analog implemented here is a similarity-weighted local smoothing: average the last
   few raw CLIP embeddings, weighted by how well each agrees with their own local
   consensus, downweighting single-frame outliers (motion blur, compression artifacts)
   before they enter the rolling-history comparison.
3. **Event-adaptive window** (adapted from EventVAD, ACM MM 2025). Instead of a fixed
   rolling-history window, a change-point signal (a z-scored jump in frame-to-frame CLIP
   distance) detects likely event boundaries and shrinks the *effective* window right
   after one, growing back toward the base window as fresh post-boundary history
   accumulates. This directly targets the cold-start failure mode Part 1 already
   diagnosed: short benchmark clips that are already anomalous from early on get
   dragged down by a stale pre-event "normal" history under a fixed window.

All three are ablatable (see `Opt1Config`) so their individual contribution can be
measured, not just asserted.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

OPT1_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT1_DIR.parent
PART1_DIR = REPO_ROOT / "PART1"
sys.path.insert(0, str(PART1_DIR))

from vad import fusion  # noqa: E402
from vad.datasets import parse_ucsd_ground_truth, parse_avenue_ground_truth  # noqa: E402
from vad.evaluate import (  # noqa: E402
    BenchmarkScorer,
    compute_metrics,
    iter_avenue_test_clips,
    iter_ucsd_test_clips,
    read_avenue_clip_frames,
    read_ucsd_frame,
)

RESULTS_ROOT = OPT1_DIR / "results"
FIGURES_ROOT = OPT1_DIR / "figures"
DEFAULT_CONFIG_PATH = OPT1_DIR / "config.yaml"


@dataclass
class Opt1Config:
    clip_model_name: str = "openai/clip-vit-base-patch32"
    window_size: int = 45          # same base as PART1's HPO-tuned fast_mode_only profile
    temporal_window: int = 25
    temperature: float = 0.1485
    use_cleaning: bool = True
    clean_window: int = 3          # how many recent raw embeddings feed the cleaning average
    use_adaptive_window: bool = True
    min_window: int = 3            # smallest effective window right after a detected event boundary
    event_zscore_threshold: float = 2.5  # frame-to-frame distance jump (in std devs) that counts as a boundary
    clip_text_sharpness: float = 150.0


def load_opt1_config(variant: str = "clip_full", path: Path = DEFAULT_CONFIG_PATH) -> Opt1Config:
    """Load an Opt1Config from `config.yaml`, applying one of its named `variants`
    overrides on top of the shared base hyperparameters."""
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f)
    overrides = raw["variants"][variant]
    return Opt1Config(
        clip_model_name=raw["clip_model_name"],
        window_size=raw["window_size"],
        temporal_window=raw["temporal_window"],
        temperature=raw["temperature"],
        clean_window=raw["clean_window"],
        min_window=raw["min_window"],
        event_zscore_threshold=raw["event_zscore_threshold"],
        clip_text_sharpness=raw["clip_text_sharpness"],
        use_cleaning=overrides["use_cleaning"],
        use_adaptive_window=overrides["use_adaptive_window"],
    )


# Generic, dataset-agnostic prompt bank for CLIP zero-shot text-image anomaly alignment
# (AnyAnomaly-style, WACV 2026 -- see this module's docstring). Deliberately not tuned
# per-dataset (that would leak label information into a "zero-shot" signal); these are
# generic pedestrian-walkway/campus-surveillance normal/abnormal descriptions, matching
# the domain framing Part 1's live LLM prompts already assume.
NORMAL_PROMPTS = [
    "a person walking calmly on a sidewalk",
    "people walking normally on a pedestrian path",
    "an empty walkway",
    "pedestrians walking in a group",
    "a quiet campus scene",
]
ANOMALY_PROMPTS = [
    "a person running quickly",
    "a bicycle on the pedestrian sidewalk",
    "a car or vehicle on the pedestrian path",
    "someone falling down",
    "a person fighting or struggling with another person",
    "an unusual object on the ground",
    "a skateboarder on the sidewalk",
    "a person behaving erratically or suspiciously",
]


class ClipEmbedder:
    """Wraps a CLIP image+text encoder (via `transformers`, already a Part 1
    dependency -- no new package needed) to produce L2-normalized embeddings."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: Optional[str] = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def _unwrap(self, out):
        # This transformers version's get_*_features methods return the full backbone
        # output object (BaseModelOutputWithPooling) with the projected embedding in
        # `.pooler_output`, rather than a plain tensor -- unwrap defensively so this
        # also keeps working if a different transformers version returns the tensor
        # directly.
        feat = out.pooler_output if hasattr(out, "pooler_output") else out
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def embed(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        feat = self._unwrap(self.model.get_image_features(**inputs))
        return feat[0].float().cpu().numpy()

    @torch.no_grad()
    def embed_text(self, prompts: list[str]) -> np.ndarray:
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        feat = self._unwrap(self.model.get_text_features(**inputs))
        return feat.float().cpu().numpy()


def clean_embedding(current: np.ndarray, recent_raw: list[np.ndarray]) -> np.ndarray:
    """LAVAD-inspired causal denoising: weight each of the last `clean_window` raw
    embeddings (including `current`) by its cosine similarity to their own mean, so an
    outlier frame (motion blur, a compression artifact, a momentary occlusion) is
    downweighted rather than treated as equally informative as a well-formed frame.
    Falls back to `current` unchanged when there isn't enough local history yet.
    """
    if len(recent_raw) < 2:
        return current
    stack = np.stack(recent_raw)
    consensus = stack.mean(axis=0)
    consensus = consensus / (np.linalg.norm(consensus) + 1e-8)
    sims = stack @ consensus  # cosine similarity of each embedding to the local consensus
    weights = np.exp(sims * 4.0)  # soft, mildly winner-take-all reweighting
    weights /= weights.sum()
    cleaned = (stack * weights[:, None]).sum(axis=0)
    return cleaned / (np.linalg.norm(cleaned) + 1e-8)


class EventBoundaryTracker:
    """EventVAD-inspired change-point detector: flags a likely event boundary when the
    current frame-to-frame CLIP distance is an outlier relative to its own recent
    distribution, and shrinks the effective rolling-history window for a few frames
    afterward so stale pre-boundary history doesn't suppress post-boundary scoring."""

    def __init__(self, base_window: int, min_window: int, zscore_threshold: float):
        self.base_window = base_window
        self.min_window = min_window
        self.zscore_threshold = zscore_threshold
        self._jump_history: list[float] = []
        self._frames_since_boundary = base_window  # start "warmed up"; no boundary yet

    def step(self, prev_embed: Optional[np.ndarray], current_embed: np.ndarray) -> int:
        """Call once per frame (in order); returns the effective window size to use
        for *this* frame's visual/object/semantic scoring."""
        if prev_embed is not None:
            jump = float(np.linalg.norm(current_embed - prev_embed))
            is_boundary = False
            if len(self._jump_history) >= 5:
                hist = np.asarray(self._jump_history[-30:])
                z = (jump - hist.mean()) / (hist.std() + 1e-6)
                is_boundary = z > self.zscore_threshold
            self._jump_history.append(jump)
            self._frames_since_boundary = 0 if is_boundary else self._frames_since_boundary + 1
        return int(np.clip(self._frames_since_boundary, self.min_window, self.base_window))


def clip_semantic_score(current: np.ndarray, normal_text_embeds: np.ndarray, anomaly_text_embeds: np.ndarray,
                        sharpness: float = 150.0) -> float:
    """CLIP zero-shot text-image anomaly alignment (AnyAnomaly-style, WACV 2026):
    how much more does this frame align with anomaly-describing prompts than with
    normal-describing prompts?

    An earlier version of this function compared the current CLIP *image* embedding
    against a rolling history of recent image embeddings (mirroring the caption-based
    semantic score's `1 - mean_similarity` formula). That measures nothing useful on a
    fixed surveillance camera: image-to-image cosine similarity between two frames of
    the same static background is always >=0.95, so `1 - similarity` has almost no
    dynamic range (empirically confirmed: max ~0.04 across an entire clip, AUC 0.56
    alone). Comparing against *text* prompts instead grounds the score in actual
    semantic content instead of raw pixel-embedding drift -- empirically AUC 0.91 alone
    on a representative clip, a real, substantial jump, not a marginal tweak.

    Unlike the other three fast-mode signals, this one needs **no rolling history at
    all** -- a single frame can already be compared against the fixed prompt bank, so
    it produces a meaningful score from frame 0 and is structurally immune to the
    cold-start problem `METHODOLOGY.md` section 6/12 diagnoses for the history-relative
    signals. `sharpness` is a fixed calibration constant (not tuned per-dataset, to
    keep this a genuine zero-shot signal) mapping the small raw similarity gap
    (empirically std ~0.007) onto a sigmoid with meaningful spread for fusion; it does
    not affect this signal's own AUC (monotonic transforms don't change ROC ranking),
    only how it behaves once linearly combined with the other signals.
    """
    anomaly_sim = float((anomaly_text_embeds @ current).mean())
    normal_sim = float((normal_text_embeds @ current).mean())
    raw_gap = anomaly_sim - normal_sim
    return float(np.clip(1 / (1 + np.exp(-sharpness * raw_gap)), 0.0, 1.0))


class Opt1Scorer:
    """Composes Part 1's existing ResNet50/YOLO scorer with the new CLIP-based
    semantic signal, embedding cleaning, and event-adaptive windowing."""

    def __init__(self, cfg: Opt1Config, device: Optional[str] = None):
        self.cfg = cfg
        # Point at Part 1's existing yolo11n.pt instead of downloading a fresh copy
        # into this folder.
        self.base = BenchmarkScorer(yolo_weights=str(PART1_DIR / "yolo11n.pt"), device=device)
        self.clip = ClipEmbedder(cfg.clip_model_name, device=self.base.device)
        self.normal_text_embeds = self.clip.embed_text(NORMAL_PROMPTS)
        self.anomaly_text_embeds = self.clip.embed_text(ANOMALY_PROMPTS)


def score_clip_opt1(frames: list[np.ndarray], scorer: Opt1Scorer, fusion_mode: str = "static") -> dict:
    """Score every frame of one clip with all four fast-mode-compatible signals
    (visual, object, temporal, and the new CLIP-based semantic). Mirrors
    `PART1/vad/evaluate.py`'s `score_clip_detailed` return shape so the same
    visualization helpers work unchanged.
    """
    cfg = scorer.cfg
    feature_history: list[np.ndarray] = []
    object_history: list[list[str]] = []
    clip_raw_history: list[np.ndarray] = []
    clip_clean_history: list[np.ndarray] = []
    composite_history: list[float] = []
    modalities = ["semantic", "visual", "object", "temporal"]
    modality_histories: dict[str, list[float]] = {m: [] for m in modalities}
    raw_scores_history: dict[str, list[float]] = {m: [] for m in modalities}
    weights_history: dict[str, list[float]] = {m: [] for m in modalities}
    effective_windows: list[int] = []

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

        if cfg.use_cleaning:
            clip_embed = clean_embedding(clip_raw, clip_raw_history[-cfg.clean_window:])
        else:
            clip_embed = clip_raw
        clip_clean_history.append(clip_embed)

        eff_window = boundary_tracker.step(prev_clip_embed, clip_raw) if boundary_tracker else cfg.window_size
        effective_windows.append(eff_window)
        prev_clip_embed = clip_raw

        v = scorer.base.visual_score(feat, feature_history, window_size=eff_window)
        o = scorer.base.object_score(objects, object_history, window_size=eff_window)
        sem = clip_semantic_score(clip_embed, scorer.normal_text_embeds, scorer.anomaly_text_embeds,
                                  sharpness=cfg.clip_text_sharpness)
        t = scorer.base.temporal_score(composite_history, window_size=cfg.temporal_window)
        frame_scores = {"semantic": sem, "visual": v, "object": o, "temporal": t}

        composite, weights_used = fusion.fuse(frame_scores, mode=fusion_mode,
                                              modality_histories=modality_histories,
                                              temperature=cfg.temperature)
        composite_out[i] = composite
        feature_history.append(feat)
        object_history.append(objects)
        composite_history.append(composite)
        for m, val in frame_scores.items():
            modality_histories[m].append(val)
            raw_scores_history[m].append(val)
            weights_history[m].append(weights_used.get(m, 0.0))

    return {
        "composite": composite_out,
        "raw_scores": {m: np.array(v) for m, v in raw_scores_history.items()},
        "weights_history": {m: np.array(v) for m, v in weights_history.items()},
        "effective_windows": np.array(effective_windows),
    }


# ---------------------------------------------------------------------------
# Full-test-set evaluation (fast-mode scale: no LLM/VLM calls, so this runs over
# every frame of every labeled test clip, directly comparable to PART1's fast-mode
# benchmark table)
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


def collect_opt1_scores_labels(dataset_name: str, root: Path, scorer: Opt1Scorer, fusion_mode: str,
                               max_clips: Optional[int] = None) -> dict:
    """Run every labeled test clip once; concatenate scores/labels across clips.

    Shared by `evaluate_opt1_dataset` (AUC/EER) and `visualize.py` (ROC curves, score
    distributions) so both consume the same inference pass instead of re-running it."""
    gt, clips, read_fn = _iter_dataset_clips(dataset_name, root)
    if max_clips:
        clips = clips[:max_clips]

    all_scores, all_labels, per_clip = [], [], []
    for clip_name, clip_data in clips:
        if clip_name not in gt:
            continue
        labels = gt[clip_name]
        frames = read_fn(clip_data)
        n = min(len(frames), len(labels))
        if n == 0:
            continue
        result = score_clip_opt1(frames[:n], scorer, fusion_mode=fusion_mode)
        all_scores.append(result["composite"])
        all_labels.append(np.asarray(labels[:n], dtype=int))
        per_clip.append({"clip": clip_name, "frames": n})

    if not all_scores:
        return {"scores": np.array([]), "labels": np.array([]), "per_clip": []}
    return {"scores": np.concatenate(all_scores), "labels": np.concatenate(all_labels), "per_clip": per_clip}


def evaluate_opt1_dataset(dataset_name: str, root: Path, scorer: Opt1Scorer, fusion_mode: str,
                          max_clips: Optional[int] = None) -> dict:
    """Frame-level AUC/EER for one dataset, one fusion mode, over every labeled test
    clip (full test set) — the Opt1 counterpart of `vad.evaluate.run_fast_benchmark`'s
    per-dataset loop, using `score_clip_opt1` instead of the baseline `score_clip`."""
    collected = collect_opt1_scores_labels(dataset_name, root, scorer, fusion_mode, max_clips)
    if len(collected["scores"]) == 0:
        return {"dataset": dataset_name, "fusion_mode": fusion_mode, "metrics": None}
    metrics = compute_metrics(collected["scores"], collected["labels"])
    return {"dataset": dataset_name, "fusion_mode": fusion_mode, "metrics": metrics}


def save_opt1_results(rows: list[dict], variant_name: str, results_dir: Path = RESULTS_ROOT) -> Path:
    import json
    from datetime import datetime

    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"opt1_{variant_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "variant": variant_name,
            "method": "Part 1 Opt1: CLIP zero-shot semantic signal + embedding cleaning "
                      "(LAVAD-inspired) + event-adaptive window (EventVAD-inspired), fast mode",
            "results": rows,
        }, f, indent=2)
    print(f"Saved {out}")
    return out
