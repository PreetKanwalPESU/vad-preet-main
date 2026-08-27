#!/usr/bin/env python
"""Generate a full gallery of publication-quality figures for the VAD pipeline:
score timelines, score-separation histograms, adaptive-fusion weight evolution, ROC
curves (static vs. adaptive, per dataset), YOLO detection boxes, ResNet50 intermediate
feature maps, Grad-CAM visual-anomaly attribution, and an interactive + static 3D
feature-embedding view.

Usage:
    python scripts/generate_visualizations.py --which ucsd_ped1 ucsd_ped2 avenue
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from vad.datasets import download_benchmark_datasets, parse_ucsd_ground_truth, parse_avenue_ground_truth
from vad.evaluate import (
    BenchmarkScorer, iter_ucsd_test_clips, read_ucsd_frame,
    iter_avenue_test_clips, read_avenue_clip_frames, score_clip_detailed,
)
from vad.gradcam import GradCAM, overlay_heatmap, capture_intermediate_activations
from vad import visualize as viz


def get_clips_and_reader(dataset_name: str, root: Path):
    if dataset_name.startswith("ucsd"):
        gt = parse_ucsd_ground_truth(root)
        clips = list(iter_ucsd_test_clips(root))
        read_fn = lambda paths: [read_ucsd_frame(p) for p in paths]
    else:
        gt = parse_avenue_ground_truth(root)
        clips = list(iter_avenue_test_clips(root))
        read_fn = read_avenue_clip_frames
    return gt, clips, read_fn


def pick_representative_clip(gt: dict, clips: list):
    """Prefer a clip with a genuine mix of normal and anomalous frames (most illustrative);
    fall back to any labeled clip."""
    mixed = [(name, data) for name, data in clips if name in gt and 0 < gt[name].sum() < len(gt[name])]
    if mixed:
        # pick the one with the most balanced normal/anomalous split
        def balance(item):
            labels = gt[item[0]]
            return abs(labels.mean() - 0.5)
        name, data = min(mixed, key=balance)
        return name, data, gt[name]
    labeled = [(name, data) for name, data in clips if name in gt]
    if labeled:
        name, data = labeled[0]
        return name, data, gt[name]
    return None, None, None


def main():
    parser = argparse.ArgumentParser(description="Generate publication-quality VAD figures.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"],
                        choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--root", default="data")
    parser.add_argument("--figures-dir", default=str(Path(__file__).resolve().parent.parent / "figures"))
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which), root=args.root)
    scorer = BenchmarkScorer()
    figures_dir = Path(args.figures_dir)

    roc_grid = {}
    all_embeddings, all_labels = [], []

    for dataset_name, root in dataset_paths.items():
        if root is None:
            print(f"Skipping {dataset_name}: not available.")
            continue

        gt, clips, read_fn = get_clips_and_reader(dataset_name, root)
        clip_name, clip_data, labels_full = pick_representative_clip(gt, clips)
        if clip_name is None:
            print(f"No labeled clip found for {dataset_name}; skipping.")
            continue

        frames = read_fn(clip_data)
        n = min(len(frames), len(labels_full))
        frames = frames[:n]
        labels = np.asarray(labels_full[:n], dtype=int)
        print(f"[{dataset_name}] Using clip '{clip_name}' ({n} frames, {labels.sum()} anomalous) for figures")

        static_result = score_clip_detailed(frames, scorer, fusion_mode="static")
        adaptive_result = score_clip_detailed(frames, scorer, fusion_mode="adaptive")

        ds_dir = figures_dir / dataset_name

        viz.plot_score_timeline(static_result["composite"], labels, ds_dir / "score_timeline_static",
                                 title=f"{dataset_name}: Static Fusion Score ({clip_name})")
        viz.plot_score_timeline(adaptive_result["composite"], labels, ds_dir / "score_timeline_adaptive",
                                 title=f"{dataset_name}: Adaptive Fusion Score ({clip_name})")
        viz.plot_score_distribution(static_result["composite"], labels, ds_dir / "score_distribution_static",
                                     title=f"{dataset_name}: Score Separation by Class (Static Fusion)")
        viz.plot_fusion_weight_evolution(adaptive_result["weights_history"], ds_dir / "fusion_weights_adaptive",
                                          labels=labels, title=f"{dataset_name}: Adaptive Fusion Weight Evolution")

        curves = {}
        for series_label, result in [("Static", static_result), ("Adaptive", adaptive_result)]:
            if len(np.unique(labels)) > 1:
                fpr, tpr, _ = roc_curve(labels, result["composite"])
                auc = roc_auc_score(labels, result["composite"])
                curves[series_label] = (fpr, tpr, auc)
        if curves:
            viz.plot_roc_curves(curves, ds_dir / "roc_curve", title=f"{dataset_name}: ROC ({clip_name})")
            roc_grid[dataset_name] = curves

        anomalous_idx = np.where(labels == 1)[0]
        sample_idx = int(anomalous_idx[len(anomalous_idx) // 2]) if len(anomalous_idx) else n // 2
        sample_frame = frames[sample_idx]

        boxes = scorer.detect_objects_with_boxes(sample_frame)
        viz.draw_yolo_detections(sample_frame, boxes, ds_dir / "yolo_detections",
                                  title=f"{dataset_name}: YOLO Object Detection (frame {sample_idx})")

        activations = capture_intermediate_activations(scorer.feature_extractor, scorer.preprocess, sample_frame, scorer.device)
        viz.plot_resnet_feature_maps(activations, ds_dir / "resnet_feature_maps",
                                      title=f"{dataset_name}: ResNet50 Intermediate Activations (frame {sample_idx})")

        embeddings = static_result["embeddings"]
        history_start = max(0, sample_idx - 30)
        history_mean = embeddings[history_start:sample_idx].mean(axis=0) if sample_idx > history_start else embeddings.mean(axis=0)
        with GradCAM(scorer.feature_extractor, scorer.preprocess, scorer.device) as cam_tool:
            cam = cam_tool.compute(sample_frame, history_mean)
        overlay = overlay_heatmap(sample_frame, cam)
        viz.plot_gradcam_figure(sample_frame, cam, overlay, ds_dir / "gradcam",
                                 title=f"{dataset_name}: Grad-CAM Visual Anomaly Attribution (frame {sample_idx})")

        all_embeddings.append(embeddings)
        all_labels.append(labels)

    if roc_grid:
        viz.plot_roc_grid(roc_grid, figures_dir / "roc_grid", suptitle="Frame-Level ROC: Static vs. Adaptive Fusion")

    if all_embeddings:
        combined_emb = np.concatenate(all_embeddings, axis=0)
        combined_labels = np.concatenate(all_labels, axis=0)
        viz.plot_embedding_3d_interactive(combined_emb, combined_labels, figures_dir / "embedding_3d_interactive")
        viz.plot_embedding_3d_static(combined_emb, combined_labels, figures_dir / "embedding_3d_static")

    print(f"\nAll figures saved under {figures_dir}/")


if __name__ == "__main__":
    main()
