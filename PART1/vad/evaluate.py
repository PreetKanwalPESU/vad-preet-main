"""Benchmark evaluation harness: frame-level AUC/EER against ground truth, with an
ablation study over fusion strategy (static vs. adaptive, see `vad.fusion`) and a
comparison against literature-reported baselines.

Two run modes (the pipeline calls a remote LLaVA-Next VLM + Ollama LLM per frame,
which is too slow to run over thousands of benchmark frames):

  - "fast":  visual (ResNet50 feature z-score) + object (YOLO class-distribution
             divergence) + temporal (score volatility) signals only. Cheap enough
             to run over every frame of every test clip, so these are the headline,
             statistically meaningful numbers.
  - "full":  adds the LLaVA caption -> semantic-embedding-drift signal. Requires a
             GPU + reachable Ollama/LLaVA host, so it is only run over a bounded,
             stratified sample of clips/frames and reported separately, clearly
             labeled as "sampled" rather than a full-test-set number.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import torch
import cv2
from PIL import Image
from collections import Counter
from scipy.stats import entropy

from . import fusion
from .datasets import parse_ucsd_ground_truth, parse_avenue_ground_truth, normalize_avenue_clip_id
from .profiles import get_profile

# Frame-level AUC(%) reported in widely-cited VAD papers' comparison tables. Included so our
# numbers can be read in context, not as a claim of exact reproducibility (different papers use
# slightly different train/test protocols). Sources:
#   Liu et al., "Future Frame Prediction for Anomaly Detection -- A New Baseline," CVPR 2018.
#   Park et al., "Learning Memory-Guided Normality for Anomaly Detection," CVPR 2020.
BASELINES = {
    "ucsd_ped1": {"MPPCA (Mahadevan et al. 2010)": 68.4, "MDT (Mahadevan et al. 2010)": 81.8, "Frame-Pred (Liu et al. 2018)": 83.1},
    "ucsd_ped2": {"MPPCA (Mahadevan et al. 2010)": 69.3, "MDT (Mahadevan et al. 2010)": 82.9, "Frame-Pred (Liu et al. 2018)": 95.4, "MNAD-Pred (Park et al. 2020)": 97.0},
    "avenue": {"Frame-Pred (Liu et al. 2018)": 85.1, "MNAD-Pred (Park et al. 2020)": 88.5},
}


# --------------------------------------------------------------------------------------
# Frame iterators for each dataset's on-disk layout
# --------------------------------------------------------------------------------------

def iter_ucsd_test_clips(ped_root: str | Path) -> Iterator[tuple[str, list[Path]]]:
    ped_root = Path(ped_root)
    test_dir = ped_root / "Test"
    for clip_dir in sorted(p for p in test_dir.iterdir() if p.is_dir() and not p.name.endswith("_gt")):
        frame_files = sorted(clip_dir.glob("*.tif")) or sorted(clip_dir.glob("*.jpg"))
        if frame_files:
            yield clip_dir.name, frame_files


def read_ucsd_frame(path: Path) -> np.ndarray:
    img = np.array(Image.open(path).convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def iter_avenue_test_clips(avenue_root: str | Path) -> Iterator[tuple[str, Path]]:
    avenue_root = Path(avenue_root)
    video_dir = avenue_root / "testing_videos"
    if not video_dir.exists():
        video_dir = avenue_root  # some distributions place videos directly under avenue_root
    for video_path in sorted(video_dir.glob("*.avi")):
        yield normalize_avenue_clip_id(video_path.stem), video_path


def read_avenue_clip_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


# --------------------------------------------------------------------------------------
# Headless scorer (mirrors GeneralSceneAnalyzer's scoring formulas, without the cv2 GUI
# loop / Ollama dependency, and with cached embeddings so it's tractable over full test sets)
# --------------------------------------------------------------------------------------

class BenchmarkScorer:
    def __init__(self, yolo_weights: str = "yolo11n.pt", use_object: bool = True, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        from torchvision.models import resnet50
        import torchvision.transforms as transforms

        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        feature_extractor = resnet50(weights="IMAGENET1K_V2")
        feature_extractor.eval()
        self.feature_extractor = torch.nn.Sequential(*list(feature_extractor.children())[:-1]).to(self.device)

        self.use_object = use_object
        self.yolo_model = None
        if use_object:
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_weights)

    def embed_frame(self, frame: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = self.preprocess(frame).unsqueeze(0).to(self.device)
            feat = self.feature_extractor(tensor).squeeze().cpu().numpy()
        return feat

    def detect_objects(self, frame: np.ndarray) -> list[str]:
        if not self.use_object:
            return []
        results = self.yolo_model(frame, verbose=False)
        labels = []
        if results and results[0].boxes is not None:
            names = results[0].names
            for box in results[0].boxes:
                labels.append(names[int(box.cls.item())])
        return labels

    def detect_objects_with_boxes(self, frame: np.ndarray) -> list[tuple[float, float, float, float, str, float]]:
        """Same YOLO detection as `detect_objects`, but also returns box coordinates + confidence
        for drawing (see vad.visualize.draw_yolo_detections)."""
        if not self.use_object:
            return []
        results = self.yolo_model(frame, verbose=False)
        boxes_out = []
        if results and results[0].boxes is not None:
            names = results[0].names
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                label = names[int(box.cls.item())]
                conf = float(box.conf.item())
                boxes_out.append((x1, y1, x2, y2, label, conf))
        return boxes_out

    @staticmethod
    def visual_score(current_feat: np.ndarray, feature_history: list[np.ndarray], window_size: int = 30) -> float:
        # Novelty #3 (cold-start mitigation, see METHODOLOGY.md section 12): the previous
        # version returned a hard 0.0 until 3 frames of history existed. Section 6
        # identifies this warm-up gate as the likely cause of suppressed scoring on
        # short benchmark clips (already-anomalous from near frame 0). A single
        # historical frame is enough to compare against directly; only the z-score
        # below needs >=2 points to get a non-degenerate variance estimate.
        if len(feature_history) == 0:
            return 0.0
        recent = np.array(feature_history[-window_size:])
        mean_feat = recent.mean(axis=0)
        distance = np.linalg.norm(current_feat - mean_feat)
        if len(recent) < 2:
            # Bounded anchor-distance fallback instead of an unstable divide-by-~0
            # z-score: normalize by the lone anchor frame's own feature magnitude.
            anchor_scale = np.linalg.norm(mean_feat) + 1e-6
            normalized_distance = distance / anchor_scale
            return float(np.clip(1 / (1 + np.exp(-3.0 * (normalized_distance - 0.3))), 0.0, 1.0))
        recent_distances = np.linalg.norm(recent - mean_feat, axis=1)
        std_distance = recent_distances.std() + 1e-6
        z = distance / std_distance
        return float(np.clip(1 / (1 + np.exp(-0.8 * (z - 1.5))), 0.0, 1.0))

    @staticmethod
    def object_score(current_objects: list[str], object_history: list[list[str]], window_size: int = 30) -> float:
        # Novelty #3: JS divergence is well-defined with a single historical frame's
        # object distribution, so this no longer waits for 5 frames of history (see
        # visual_score above for the full rationale).
        if len(object_history) < 1:
            return 0.0
        current_dist = Counter(current_objects)
        historical_flat = [obj for frame_objs in object_history[-window_size:] for obj in frame_objs]
        historical_dist = Counter(historical_flat)
        all_objects = set(current_dist) | set(historical_dist)
        if not all_objects:
            return 0.0
        eps = 1e-10
        P = np.array([current_dist.get(o, 0) + eps for o in all_objects])
        Q = np.array([historical_dist.get(o, 0) + eps for o in all_objects])
        P, Q = P / P.sum(), Q / Q.sum()
        M = 0.5 * (P + Q)
        js_div = 0.5 * entropy(P, M) + 0.5 * entropy(Q, M)
        return float(min(js_div / 0.693, 1.0))

    @staticmethod
    def temporal_score(score_history: list[float], window_size: int = 15) -> float:
        # Novelty #3: np.diff needs >=2 points to produce a derivative at all, which is
        # the true minimum here (previously gated at 5, see visual_score above).
        if len(score_history) < 2:
            return 0.0
        recent = np.array(score_history[-window_size:])
        derivatives = np.diff(recent)
        volatility = derivatives.std()
        max_change = np.abs(derivatives).max()
        combined = 0.6 * max_change + 0.4 * volatility
        return float(np.clip(1 / (1 + np.exp(-15 * (combined - 0.1))), 0.0, 1.0))


def score_clip_detailed(
    frames: list[np.ndarray],
    scorer: BenchmarkScorer,
    fusion_mode: str = "static",
    window_size: int = 30,
    temporal_window: int = 20,
    temperature: float = 1.0,
    use_motion: bool = False,
) -> dict:
    """Score every frame of one clip in 'fast' mode (visual + object + temporal, optionally
    + motion), returning everything needed for benchmarking AND for visualization/HPO: the
    composite score, each raw per-modality score, the fusion weights actually used each
    frame, and the raw ResNet embeddings (so a caller can cache them and re-score cheaply
    under different window_size/temperature without re-running the CNN/YOLO forward passes).

    `use_motion=True` adds the Farneback optical-flow signal (`vad.optical_flow`) as a
    fifth modality -- an extension beyond the proposal, which only uses optical flow as a
    text status fed to the LLM prompt (see `vad/optical_flow.py` docstring), not as a
    numeric fusion term. Off by default to keep the original 3-modality "fast" baseline
    unchanged for existing benchmark comparisons.
    """
    from .optical_flow import MotionAnalyzer, motion_anomaly_score

    feature_history: list[np.ndarray] = []
    object_history: list[list[str]] = []
    composite_history: list[float] = []
    modalities = ["visual", "object", "temporal"] + (["motion"] if use_motion else [])
    modality_histories = {m: [] for m in modalities}
    raw_scores_history = {m: [] for m in modalities}
    weights_history = {m: [] for m in modalities}
    motion_analyzer = MotionAnalyzer(window_size=window_size) if use_motion else None

    n = len(frames)
    composite_out = np.zeros(n, dtype=float)

    for i, frame in enumerate(frames):
        feat = scorer.embed_frame(frame)
        objects = scorer.detect_objects(frame)

        v = scorer.visual_score(feat, feature_history, window_size=window_size)
        o = scorer.object_score(objects, object_history, window_size=window_size)
        t = scorer.temporal_score(composite_history, window_size=temporal_window)
        frame_scores = {"visual": v, "object": o, "temporal": t}

        if use_motion:
            magnitude, _is_significant = motion_analyzer.step(frame)
            frame_scores["motion"] = motion_anomaly_score(magnitude, motion_analyzer.magnitude_history[:-1], window_size=window_size)

        composite, weights_used = fusion.fuse(frame_scores, mode=fusion_mode, modality_histories=modality_histories, temperature=temperature)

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
        "embeddings": np.array(feature_history),
        "objects": object_history,
    }


def score_clip(frames: list[np.ndarray], scorer: BenchmarkScorer, fusion_mode: str = "static", use_motion: bool = False,
                window_size: Optional[int] = None, temporal_window: Optional[int] = None,
                temperature: Optional[float] = None) -> np.ndarray:
    """Returns a 1D float array, one composite anomaly score per frame. Thin wrapper around
    `score_clip_detailed` for callers (the benchmark harness) that only need the scores.

    window_size/temporal_window/temperature default to the "fast_mode_only" profile's
    HPO-tuned values (configs/profiles.yaml) rather than the original unguessed
    constants -- pass explicit values to override."""
    if window_size is None or temporal_window is None or temperature is None:
        prof = get_profile("fast_mode_only")
        window_size = window_size if window_size is not None else prof.window_size
        temporal_window = temporal_window if temporal_window is not None else prof.temporal_window
        temperature = temperature if temperature is not None else prof.temperature
    return score_clip_detailed(frames, scorer, fusion_mode=fusion_mode, use_motion=use_motion,
                                window_size=window_size, temporal_window=temporal_window,
                                temperature=temperature)["composite"]


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, roc_curve

    if len(np.unique(labels)) < 2:
        return {"auc": float("nan"), "eer": float("nan"), "n_frames": len(labels), "n_anomalous": int(labels.sum())}

    auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

    return {"auc": float(auc), "eer": eer, "n_frames": len(labels), "n_anomalous": int(labels.sum())}


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------

@dataclass
class BenchmarkRow:
    dataset: str
    fusion_mode: str
    mode: str  # "fast" or "full"
    auc: float
    eer: float
    n_frames: int
    n_anomalous: int


def run_fast_benchmark(
    dataset_paths: dict[str, Path],
    fusion_modes: tuple[str, ...] = ("static", "adaptive"),
    max_clips: Optional[int] = None,
    scorer: Optional[BenchmarkScorer] = None,
    window_size: Optional[int] = None,
    temporal_window: Optional[int] = None,
    temperature: Optional[float] = None,
) -> list[BenchmarkRow]:
    """Run the cheap (LLaVA/Ollama-free) scoring path over full test sets and report AUC/EER
    for each fusion strategy, per dataset. window_size/temporal_window/temperature default
    to the "fast_mode_only" profile's HPO-tuned values -- see score_clip."""
    scorer = scorer or BenchmarkScorer()
    rows: list[BenchmarkRow] = []

    for dataset_name, root in dataset_paths.items():
        if root is None:
            print(f"Skipping {dataset_name}: dataset not available locally.")
            continue

        if dataset_name.startswith("ucsd"):
            gt = parse_ucsd_ground_truth(root)
            clips = list(iter_ucsd_test_clips(root))
            read_fn = lambda paths: [read_ucsd_frame(p) for p in paths]
        else:
            gt = parse_avenue_ground_truth(root)
            clips = list(iter_avenue_test_clips(root))
            read_fn = read_avenue_clip_frames

        if max_clips:
            clips = clips[:max_clips]

        for fmode in fusion_modes:
            all_scores, all_labels = [], []
            t0 = time.time()
            for clip_name, clip_data in clips:
                if clip_name not in gt:
                    continue
                labels = gt[clip_name]
                frames = read_fn(clip_data)
                n = min(len(frames), len(labels))
                if n == 0:
                    continue
                scores = score_clip(frames[:n], scorer, fusion_mode=fmode, window_size=window_size,
                                     temporal_window=temporal_window, temperature=temperature)
                all_scores.append(scores)
                all_labels.append(np.asarray(labels[:n], dtype=int))

            if not all_scores:
                print(f"  No ground-truth-labeled clips found for {dataset_name}; skipping.")
                continue

            scores_cat = np.concatenate(all_scores)
            labels_cat = np.concatenate(all_labels)
            metrics = compute_metrics(scores_cat, labels_cat)
            elapsed = time.time() - t0
            print(f"[{dataset_name}] fusion={fmode}: AUC={metrics['auc']:.3f} EER={metrics['eer']:.3f} "
                  f"({metrics['n_frames']} frames, {metrics['n_anomalous']} anomalous, {elapsed:.1f}s)")
            rows.append(BenchmarkRow(dataset_name, fmode, "fast", metrics["auc"], metrics["eer"],
                                      metrics["n_frames"], metrics["n_anomalous"]))
    return rows


def save_results(rows: list[BenchmarkRow], results_dir: str | Path = Path(__file__).resolve().parents[1] / "results") -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "generated_at": datetime.now().isoformat(),
        "results": [asdict(r) for r in rows],
        "literature_baselines": BASELINES,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved benchmark results to {out_path}")
    return out_path


def results_to_dataframe(rows: list[BenchmarkRow]):
    import pandas as pd
    df = pd.DataFrame([asdict(r) for r in rows])
    if not df.empty:
        df["auc_pct"] = (df["auc"] * 100).round(1)
        df["eer_pct"] = (df["eer"] * 100).round(1)
    return df
