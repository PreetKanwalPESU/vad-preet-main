#!/usr/bin/env python
"""CLI wrapper to run the frame-level AUC/EER benchmark and print/save the ablation table.

Usage:
    python scripts/run_benchmark.py --mode fast --which ucsd_ped2
    python scripts/run_benchmark.py --mode fast --which ucsd_ped1 ucsd_ped2 avenue --max-clips 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vad.datasets import download_benchmark_datasets
from vad.evaluate import run_fast_benchmark, save_results, results_to_dataframe, BASELINES


def main():
    parser = argparse.ArgumentParser(description="Run the VAD benchmark evaluation.")
    parser.add_argument("--mode", choices=["fast"], default="fast",
                        help="'full' mode (LLaVA+Ollama) is driven from the notebook on a GPU host; "
                             "this CLI only runs the LLaVA/Ollama-free 'fast' mode.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"],
                        choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--root", default="data")
    parser.add_argument("--max-clips", type=int, default=None, help="Limit clips per dataset (for a quick smoke test).")
    parser.add_argument("--fusion", nargs="+", default=["static", "adaptive"], choices=["static", "adaptive"])
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which), root=args.root)

    rows = run_fast_benchmark(dataset_paths, fusion_modes=tuple(args.fusion), max_clips=args.max_clips)
    if not rows:
        print("No results produced (no datasets with ground truth available).")
        sys.exit(1)

    df = results_to_dataframe(rows)
    print("\nAblation results:")
    print(df.to_string(index=False))

    print("\nLiterature baselines (frame-level AUC %):")
    for dataset, entries in BASELINES.items():
        if dataset in args.which:
            print(f"  {dataset}: " + ", ".join(f"{name}={val}" for name, val in entries.items()))

    save_results(rows, results_dir=Path(__file__).resolve().parent.parent / "results")


if __name__ == "__main__":
    main()
