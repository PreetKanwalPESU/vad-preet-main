"""Hyperparameter optimization for the 'fast' scoring pipeline, using Optuna.

Three hyperparameters govern the fast-mode pipeline that aren't obviously "correct" by
construction: the rolling-history window size shared by the visual/object signals, the
(shorter) window used by the temporal-volatility signal, and the softmax temperature used
by adaptive fusion. None of these were tuned in the original design (they were just
reasonable-looking constants); this module searches them properly.

To make the search itself fast, raw per-frame features (ResNet50 embeddings + YOLO object
lists) are extracted ONCE per dataset and cached to disk (`extract_and_cache_features`).
Every Optuna trial then just re-runs the cheap, pure-numpy scoring math
(`rescore_from_cache`) over the cached features -- no repeated GPU forward passes -- so a
50-trial study takes seconds, not the ~10 minutes a from-scratch re-run would take.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from . import fusion as fusion_mod
from .evaluate import (
    BenchmarkScorer,
    iter_ucsd_test_clips,
    read_ucsd_frame,
    iter_avenue_test_clips,
    read_avenue_clip_frames,
)
from .datasets import DATA_ROOT, parse_ucsd_ground_truth, parse_avenue_ground_truth


def extract_and_cache_features(
    dataset_paths: dict[str, Optional[Path]],
    cache_dir: str | Path = DATA_ROOT / ".feature_cache",
    max_clips: Optional[int] = None,
    max_frames_per_clip: Optional[int] = None,
    scorer: Optional[BenchmarkScorer] = None,
) -> dict[str, dict]:
    """Extract raw (embedding, object-list, label) features once per dataset and cache
    to disk, so hyperparameter search and visualization don't need to re-run YOLO/ResNet
    for every configuration. Returns {dataset_name: {"embeddings", "objects", "labels",
    "clip_boundaries"}}; `clip_boundaries` marks where each clip starts/ends in the
    concatenated arrays so rescoring can reset rolling history at clip boundaries."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scorer = scorer or BenchmarkScorer()

    cached: dict[str, dict] = {}
    for dataset_name, root in dataset_paths.items():
        if root is None:
            continue

        cache_file = cache_dir / f"{dataset_name}.npz"
        if cache_file.exists():
            data = np.load(cache_file, allow_pickle=True)
            cached[dataset_name] = {
                "embeddings": data["embeddings"],
                "objects": data["objects"].tolist(),
                "labels": data["labels"],
                "clip_boundaries": data["clip_boundaries"],
            }
            print(f"  Loaded cached features for {dataset_name} ({len(cached[dataset_name]['labels'])} frames)")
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

        all_embeddings, all_objects, all_labels, boundaries = [], [], [], [0]
        for clip_name, clip_data in clips:
            if clip_name not in gt:
                continue
            labels = gt[clip_name]
            frames = read_fn(clip_data)
            n = min(len(frames), len(labels))
            if max_frames_per_clip:
                n = min(n, max_frames_per_clip)
            if n == 0:
                continue

            for frame in frames[:n]:
                all_embeddings.append(scorer.embed_frame(frame))
                all_objects.append(scorer.detect_objects(frame))
            all_labels.extend(np.asarray(labels[:n], dtype=int).tolist())
            boundaries.append(len(all_labels))

        if not all_labels:
            print(f"  No ground-truth-labeled clips found for {dataset_name}; skipping.")
            continue

        embeddings = np.array(all_embeddings)
        labels_arr = np.array(all_labels)
        boundaries_arr = np.array(boundaries)
        np.savez(cache_file, embeddings=embeddings, objects=np.array(all_objects, dtype=object),
                 labels=labels_arr, clip_boundaries=boundaries_arr)
        cached[dataset_name] = {"embeddings": embeddings, "objects": all_objects, "labels": labels_arr, "clip_boundaries": boundaries_arr}
        print(f"  Cached features for {dataset_name}: {len(labels_arr)} frames across {len(boundaries) - 1} clips")

    return cached


def rescore_from_cache(cache_entry: dict, fusion_mode: str, window_size: int, temporal_window: int, temperature: float = 1.0) -> np.ndarray:
    """Replay cached raw features through the scoring + fusion math with the given
    hyperparameters, resetting rolling history at each clip boundary (matching how
    `score_clip_detailed` treats clips independently). Pure numpy -- no model inference."""
    embeddings = cache_entry["embeddings"]
    objects = cache_entry["objects"]
    boundaries = cache_entry["clip_boundaries"]

    scores = np.zeros(len(embeddings), dtype=float)

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        feature_history: list[np.ndarray] = []
        object_history: list[list[str]] = []
        composite_history: list[float] = []
        modality_histories = {"visual": [], "object": [], "temporal": []}

        for i in range(start, end):
            feat = embeddings[i]
            objs = objects[i]
            v = BenchmarkScorer.visual_score(feat, feature_history, window_size=window_size)
            o = BenchmarkScorer.object_score(objs, object_history, window_size=window_size)
            t = BenchmarkScorer.temporal_score(composite_history, window_size=temporal_window)
            frame_scores = {"visual": v, "object": o, "temporal": t}

            composite, _weights = fusion_mod.fuse(frame_scores, mode=fusion_mode, modality_histories=modality_histories, temperature=temperature)

            scores[i] = composite
            feature_history.append(feat)
            object_history.append(objs)
            composite_history.append(composite)
            for m, val in frame_scores.items():
                modality_histories[m].append(val)

    return scores


def make_objective(cached: dict[str, dict], fusion_mode: str = "adaptive"):
    """Builds an Optuna objective that maximizes mean AUC across every cached dataset,
    recording each dataset's individual AUC as a trial user-attribute (so per-dataset
    breakdowns and Optuna's built-in plots both work off one study)."""

    def objective(trial) -> float:
        window_size = trial.suggest_int("window_size", 10, 60, step=5)
        temporal_window = trial.suggest_int("temporal_window", 5, 30, step=5)
        temperature = trial.suggest_float("temperature", 0.1, 5.0, log=True) if fusion_mode == "adaptive" else 1.0

        aucs = []
        for dataset_name, entry in cached.items():
            scores = rescore_from_cache(entry, fusion_mode=fusion_mode, window_size=window_size,
                                         temporal_window=temporal_window, temperature=temperature)
            labels = entry["labels"]
            if len(np.unique(labels)) < 2:
                continue
            auc = roc_auc_score(labels, scores)
            trial.set_user_attr(f"auc_{dataset_name}", float(auc))
            aucs.append(auc)

        return float(np.mean(aucs)) if aucs else 0.0

    return objective


def run_study(cached: dict[str, dict], n_trials: int = 50, fusion_mode: str = "adaptive", seed: int = 0):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(make_objective(cached, fusion_mode=fusion_mode), n_trials=n_trials, show_progress_bar=False)
    return study
