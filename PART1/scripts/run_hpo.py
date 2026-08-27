#!/usr/bin/env python
"""CLI to run Optuna hyperparameter search over the fast-mode pipeline and export both
Optuna's built-in interactive plots and a print-ready static heatmap.

Usage:
    python scripts/run_hpo.py --which ucsd_ped1 ucsd_ped2 avenue --n-trials 50
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from vad.datasets import download_benchmark_datasets
from vad.hpo import extract_and_cache_features, run_study, rescore_from_cache
from vad.visualize import plot_optuna_study, plot_hpo_heatmap
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter search for the fast-mode VAD pipeline.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"],
                        choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--root", default="data")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--fusion", default="adaptive", choices=["static", "adaptive"])
    parser.add_argument("--figures-dir", default=str(Path(__file__).resolve().parent.parent / "figures" / "hpo"))
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which), root=args.root)
    print("\nExtracting/caching raw features for hyperparameter search (one-time cost)...")
    cached = extract_and_cache_features(dataset_paths, max_clips=args.max_clips)

    if not cached:
        print("No datasets with cached features available; aborting.")
        sys.exit(1)

    print(f"\nRunning Optuna study ({args.n_trials} trials, fusion_mode={args.fusion})...")
    study = run_study(cached, n_trials=args.n_trials, fusion_mode=args.fusion)

    print("\nBest hyperparameters found:")
    print(json.dumps(study.best_params, indent=2))
    print(f"Best mean AUC across {list(cached.keys())}: {study.best_value:.4f}")
    for key, value in study.best_trial.user_attrs.items():
        print(f"  {key}: {value:.4f}")

    print("\nExporting Optuna visualizations (optimization history, param importances, slice, parallel coordinate)...")
    plot_optuna_study(study, save_dir=args.figures_dir)

    # Print-ready complement: a 2D AUC heatmap over (window_size, temperature) holding
    # temporal_window fixed at its best-found value, evaluated on the first cached dataset.
    first_dataset, first_entry = next(iter(cached.items()))
    window_sizes = np.array([10, 20, 30, 45, 60])
    temperatures = np.array([0.2, 0.5, 1.0, 2.0, 5.0])
    best_temporal_window = study.best_params.get("temporal_window", 20)

    grid = np.zeros((len(temperatures), len(window_sizes)))
    for i, temp in enumerate(temperatures):
        for j, ws in enumerate(window_sizes):
            scores = rescore_from_cache(first_entry, fusion_mode=args.fusion, window_size=int(ws),
                                         temporal_window=best_temporal_window, temperature=float(temp))
            labels = first_entry["labels"]
            grid[i, j] = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan")

    plot_hpo_heatmap(window_sizes, temperatures, grid, x_label="window_size", y_label="temperature",
                      save_path=Path(args.figures_dir) / "hpo_grid_heatmap",
                      title=f"AUC Grid Search ({first_dataset}, temporal_window={best_temporal_window})")

    Path(args.figures_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.figures_dir) / "best_params.json", "w") as f:
        json.dump({"best_params": study.best_params, "best_value": study.best_value,
                   "best_trial_user_attrs": study.best_trial.user_attrs}, f, indent=2)

    print(f"\nSaved HPO figures + best_params.json to {args.figures_dir}")


if __name__ == "__main__":
    main()
