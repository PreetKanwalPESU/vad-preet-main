#!/usr/bin/env python
"""Runs the true "full" pipeline (LLaVA-Next caption -> semantic signal, fused with
visual/object/temporal, plus the LLM classification score adjustment) over a bounded,
stratified sample of clips/frames per dataset, and reports AUC/EER -- directly comparable
to "fast" mode's numbers, to test whether the semantic/LLM-reasoning signal that fast
mode structurally excludes actually helps.

Unlike "fast" mode (thousands of frames, no model inference beyond ResNet/YOLO), this
calls LLaVA-Next + Ollama once per sampled frame, so it is deliberately NOT run over full
test sets (would take hours) -- see METHODOLOGY.md section 6 for why "full" mode results
are reported as "sampled," not full-test-set numbers.

Usage:
    python scripts/run_full_benchmark_sample.py --which ucsd_ped1 ucsd_ped2 avenue \
        --clips-per-dataset 2 --frame-stride 5 --max-frames-per-clip 40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from vad.analyzer import GeneralSceneAnalyzer
from vad.datasets import download_benchmark_datasets, parse_ucsd_ground_truth, parse_avenue_ground_truth
from vad.evaluate import (
    iter_ucsd_test_clips, read_ucsd_frame, iter_avenue_test_clips, read_avenue_clip_frames,
    compute_metrics,
)
from vad.optical_flow import MotionAnalyzer


def score_frame_full(analyzer: GeneralSceneAnalyzer, frame: np.ndarray,
                      frame_history: list, description_history: list, object_history: list,
                      score_history: list, motion_analyzer: MotionAnalyzer) -> float:
    """One iteration of analyze_video()'s per-frame body, factored out so it can be
    driven over a sampled list of (frame, label) pairs instead of a live VideoCapture
    loop. Mirrors that method's LLM-classification score adjustment exactly, since that
    adjustment (not just the raw composite score) is what "full mode" means throughout
    this repo's docs."""
    objects = analyzer.detect_objects(frame)
    motion_magnitude, motion_significant = motion_analyzer.step(frame)
    motion_status = motion_analyzer.status_text(motion_magnitude, motion_significant)

    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    task_prompt = "Describe the scene from the image in one or two short sentences. Focus on people, vehicles, and activities."
    caption = analyzer.generate_llava_caption(pil_image, task_prompt)

    llm_result = analyzer.refine_with_llm_synchronous(objects, caption, "Not used", motion_status=motion_status)

    scores = analyzer.compute_generalized_anomaly_score(
        frame=frame, llava_description=caption, objects=objects,
        frame_history=frame_history, description_history=description_history,
        object_history=object_history, score_history=score_history,
    )
    final_score = scores["composite"]

    classification = llm_result["classification"]
    conf_sev = llm_result["confidence_severity"]
    if classification == "General Activity":
        import re
        m = re.search(r"(\d+)%", conf_sev)
        conf = float(m.group(1)) / 100 if m else 0.5
        final_score = min(final_score * (1 - conf * 0.8), 0.2)
    elif classification == "Abnormal Activity":
        sev = conf_sev.lower()
        if "high" in sev:
            final_score = max(final_score, 0.85)
        elif "medium" in sev:
            final_score = max(final_score, 0.65)
        elif "low" in sev:
            final_score = max(final_score, 0.45)
    final_score = float(np.clip(final_score, 0.0, 1.0))

    frame_history.append(frame.copy())
    description_history.append(caption)
    object_history.append(objects)
    score_history.append(final_score)
    return final_score


def sample_clip_frames(frames: list[np.ndarray], labels: list[int], stride: int, max_frames: int | None):
    n = min(len(frames), len(labels))
    idx = list(range(0, n, stride))
    if max_frames:
        idx = idx[:max_frames]
    return [frames[i] for i in idx], [labels[i] for i in idx]


def main():
    parser = argparse.ArgumentParser(description="Sampled full-mode (LLaVA+LLM) benchmark evaluation.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"],
                        choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--root", default="data")
    parser.add_argument("--clips-per-dataset", type=int, default=2)
    parser.add_argument("--frame-stride", type=int, default=5, help="Sample every Nth ground-truth-labeled frame.")
    parser.add_argument("--max-frames-per-clip", type=int, default=40)
    parser.add_argument("--fusion", default="adaptive", choices=["static", "adaptive"])
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which), root=args.root)

    print("Loading GeneralSceneAnalyzer (LLaVA-Next + YOLO + embedder)...")
    analyzer = GeneralSceneAnalyzer(fusion_mode=args.fusion, use_context_validation=False)

    rows = []
    for dataset_name, root in dataset_paths.items():
        if root is None:
            print(f"Skipping {dataset_name}: not available.")
            continue

        if dataset_name.startswith("ucsd"):
            gt = parse_ucsd_ground_truth(root)
            clips = list(iter_ucsd_test_clips(root))
            read_fn = lambda paths: [read_ucsd_frame(p) for p in paths]
        else:
            gt = parse_avenue_ground_truth(root)
            clips = list(iter_avenue_test_clips(root))
            read_fn = read_avenue_clip_frames

        labeled_clips = [(name, data) for name, data in clips if name in gt]
        # Stratify: alternate through the labeled clip list rather than just taking the
        # first N, so the sample isn't biased toward whichever clip happens to sort first.
        stride_pick = max(1, len(labeled_clips) // max(args.clips_per_dataset, 1))
        chosen = labeled_clips[::stride_pick][: args.clips_per_dataset]

        all_scores, all_labels = [], []
        t0 = time.time()
        for clip_name, clip_data in chosen:
            frames = read_fn(clip_data)
            labels = gt[clip_name]
            sampled_frames, sampled_labels = sample_clip_frames(frames, labels, args.frame_stride, args.max_frames_per_clip)
            if not sampled_frames:
                continue

            frame_history, description_history, object_history, score_history = [], [], [], []
            analyzer.modality_histories = {"semantic": [], "visual": [], "object": [], "temporal": []}
            motion_analyzer = MotionAnalyzer()

            clip_scores = []
            for frame in sampled_frames:
                s = score_frame_full(analyzer, frame, frame_history, description_history,
                                      object_history, score_history, motion_analyzer)
                clip_scores.append(s)
            print(f"  [{dataset_name}/{clip_name}] {len(sampled_frames)} frames sampled")
            all_scores.extend(clip_scores)
            all_labels.extend(sampled_labels)

        if not all_scores:
            print(f"No sampled frames for {dataset_name}; skipping.")
            continue

        metrics = compute_metrics(np.array(all_scores), np.array(all_labels, dtype=int))
        elapsed = time.time() - t0
        print(f"[{dataset_name}] full mode (sampled, fusion={args.fusion}): "
              f"AUC={metrics['auc']:.3f} EER={metrics['eer']:.3f} "
              f"({metrics['n_frames']} frames sampled, {metrics['n_anomalous']} anomalous, {elapsed:.1f}s)")
        rows.append({
            "dataset": dataset_name, "fusion_mode": args.fusion, "mode": "full_sampled",
            "clips_sampled": len(chosen), "frame_stride": args.frame_stride,
            **metrics,
        })

    out_path = Path(__file__).resolve().parent.parent / "results" / f"full_mode_sampled_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "results": rows,
                    "note": "Sampled, not full-test-set -- see METHODOLOGY.md section 6."}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
