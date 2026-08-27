#!/usr/bin/env python
"""CLI alternative to VAD_training_workbook.ipynb: train + evaluate + visualize every dataset.

Usage:
    python train_all.py                          # all three datasets
    python train_all.py --which ucsd_ped2        # just one
    python train_all.py --max-clips 2            # quick evaluation/figure subset
    python train_all.py --no-figures              # skip the figure gallery

Training resumes from PART2/checkpoints/<dataset>/last.pth automatically (and, within
an epoch, from PART2/checkpoints/<dataset>/mid.pth if interrupted mid-epoch — see
frame_prediction.train_predictor's docstring). A dataset whose training already
completed is only re-evaluated. Results are saved to PART2/results/ (same JSON the
notebook writes) and figures to PART2/figures/<dataset>/ (same layout the notebook
produces via visualize.py).
"""

import argparse
import json

import torch

from frame_prediction import (
    DEFAULT_CONFIGS,
    evaluate_dataset,
    extract_avenue_frames,
    save_part2_results,
    train_predictor,
)
from visualize import generate_all_figures


def main():
    parser = argparse.ArgumentParser(description="Train + evaluate + visualize Part 2 frame-prediction models.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped2", "ucsd_ped1", "avenue"],
                        choices=sorted(DEFAULT_CONFIGS))
    parser.add_argument("--max-clips", type=int, default=None,
                        help="Evaluate/visualize only the first N test clips per dataset (smoke runs).")
    parser.add_argument("--no-figures", action="store_true", help="Skip generating the figure gallery.")
    args = parser.parse_args()

    if "avenue" in args.which:
        extract_avenue_frames()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results, histories, for_viz = [], {}, {}
    for name in args.which:
        cfg = DEFAULT_CONFIGS[name]
        print(f"\n{'=' * 60}\nTraining {name}\n{'=' * 60}", flush=True)
        model, histories[name] = train_predictor(cfg)
        print(f"Evaluating {name} ...", flush=True)
        res = evaluate_dataset(model, cfg, max_clips=args.max_clips)
        results.append(res)
        for variant, m in res["metrics"].items():
            print(f"  {variant:18s} AUC={m['auc']:.3f}  EER={m['eer']:.3f}", flush=True)
        if args.no_figures:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for_viz[name] = (model, cfg, device, histories[name])

    save_part2_results(results, histories)

    if for_viz:
        print(f"\n{'=' * 60}\nGenerating figure gallery\n{'=' * 60}", flush=True)
        generate_all_figures(for_viz, max_clips=args.max_clips)

    print("\nFINAL SUMMARY")
    for res in results:
        print(f"  {res['dataset']}: "
              + json.dumps({k: round(v['auc'], 3) for k, v in res['metrics'].items()}))


if __name__ == "__main__":
    main()
