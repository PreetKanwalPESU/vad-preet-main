#!/usr/bin/env python
"""CLI: run Part 1 Opt3's fast-mode benchmark (Opt1 signals + Mahalanobis-refined
CLIP alignment, with per-clip Otsu calibration as an ablated, off-by-default option)
over full test sets, all datasets, both fusion modes -- and generate the figure
gallery.

Runs BOTH calibrated=False (the headline, recommended configuration) and
calibrated=True (kept as a transparent ablation -- it was tested and found harmful;
see opt3_scorer.py's `evaluate_opt3_dataset` docstring for the measured numbers and
why) by default, so the results table itself demonstrates the finding side by side.

Usage:
    python run_all.py                          # everything, both calibration settings
    python run_all.py --which ucsd_ped2         # one dataset
    python run_all.py --calibration-settings false   # skip the (known-worse) calibrated run
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "PART1"))

from vad.datasets import DATA_ROOT, download_benchmark_datasets  # noqa: E402

from opt3_scorer import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    RESULTS_ROOT,
    evaluate_opt3_dataset,
    load_opt3_config,
    save_opt3_results,
)


def main():
    parser = argparse.ArgumentParser(description="Run Part 1 Opt3's benchmark.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--fusion-modes", nargs="+", default=["static", "adaptive"])
    parser.add_argument("--calibration-settings", nargs="+", default=["false", "true"],
                        choices=["false", "true"], help="Which calibrate=True/False settings to run.")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which))
    dataset_roots = {name: (DATA_ROOT / ("UCSDped1" if name == "ucsd_ped1" else
                                        "UCSDped2" if name == "ucsd_ped2" else "avenue"))
                     for name in args.which if dataset_paths.get(name)}

    cfg = load_opt3_config(DEFAULT_CONFIG_PATH)
    calibration_settings = [s == "true" for s in args.calibration_settings]

    # Resume support: mirrors Opt1/Opt2's run_all.py -- an early stop or crash still
    # leaves everything completed so far on disk, and re-running skips done combos.
    in_progress_path = RESULTS_ROOT / "opt3_results_in_progress.json"
    all_rows = []
    done_combos = set()
    if in_progress_path.exists():
        with open(in_progress_path) as f:
            all_rows = json.load(f)["results"]
        done_combos = {(r["dataset"], r["fusion_mode"], r["calibrated"]) for r in all_rows}
        print(f"Resuming: {len(done_combos)} combo(s) already done in {in_progress_path}")

    total_combos = len(dataset_roots) * len(args.fusion_modes) * len(calibration_settings)
    from tqdm import tqdm
    pbar = tqdm(total=total_combos, initial=len(done_combos), desc="Opt3 combos", unit="combo")

    for dataset_name, root in dataset_roots.items():
        for fmode in args.fusion_modes:
            for calibrate in calibration_settings:
                if (dataset_name, fmode, calibrate) in done_combos:
                    continue
                t0 = time.time()
                res = evaluate_opt3_dataset(dataset_name, root, cfg, fusion_mode=fmode, calibrate=calibrate)
                elapsed = time.time() - t0
                m = res["metrics"]
                print(f"[{dataset_name}] fusion={fmode} calibrated={calibrate}: "
                      f"AUC={m['auc']:.3f} EER={m['eer']:.3f} "
                      f"({m['n_frames']} frames, {m['n_anomalous']} anomalous, {elapsed:.1f}s)")
                all_rows.append({"dataset": dataset_name, "fusion_mode": fmode, "calibrated": calibrate, **m})
                RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
                with open(in_progress_path, "w") as f:
                    json.dump({"status": "in_progress", "results": all_rows}, f, indent=2)
                pbar.update(1)
    pbar.close()

    save_opt3_results(all_rows)

    print("\nFINAL SUMMARY")
    for row in all_rows:
        print(f"  {row['dataset']:10s} {row['fusion_mode']:9s} calibrated={row['calibrated']!s:5s} "
              f"AUC={row['auc']:.3f} EER={row['eer']:.3f}")

    if not args.no_figures:
        print(f"\n{'=' * 70}\nGenerating figure gallery\n{'=' * 70}")
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # see PART1_OPT2's run_all.py for why
        from visualize import generate_all_figures
        generate_all_figures(dataset_roots, cfg)


if __name__ == "__main__":
    main()
