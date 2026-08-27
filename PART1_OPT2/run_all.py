#!/usr/bin/env python
"""CLI: run Part 1 Opt2's full-dataset benchmark (Opt1 signals + LAVAD-style windowed
VLM caption / LLM anomaly judgment, 100% of every labeled clip by default) and
generate the figure gallery.

This is a many-hour operation at full-dataset scale (see opt2_scorer.py's module
docstring for the measured cost) -- resilient at window granularity (the LLM cache
saves after every window, not just every clip/dataset) and safe to interrupt: results
for each (dataset, fusion_mode) combo are written to
`results/opt2_results_in_progress.json` as soon as that combo finishes, so an early
stop (Ctrl-C) or crash still leaves everything completed so far on disk to inspect,
and re-running skips any (dataset, fusion_mode) combo already in that file.

Usage:
    python run_all.py                          # everything, full dataset
    python run_all.py --which ucsd_ped2         # one dataset
    python run_all.py --fusion-modes static     # one fusion mode
"""

import argparse
import json
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv('../.env.local')

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "PART1"))

from vad.datasets import DATA_ROOT, download_benchmark_datasets  # noqa: E402

from opt2_scorer import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    RESULTS_ROOT,
    evaluate_opt2_dataset,
    load_opt2_config,
    save_opt2_results,
    save_opt2_results_partial,
)


def main():
    parser = argparse.ArgumentParser(description="Run Part 1 Opt2's full-dataset benchmark.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--fusion-modes", nargs="+", default=["static", "adaptive"])
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which))
    dataset_roots = {name: (DATA_ROOT / ("UCSDped1" if name == "ucsd_ped1" else
                                        "UCSDped2" if name == "ucsd_ped2" else "avenue"))
                     for name in args.which if dataset_paths.get(name)}

    cfg = load_opt2_config(DEFAULT_CONFIG_PATH)

    in_progress_path = RESULTS_ROOT / "opt2_results_in_progress.json"
    all_rows = []
    done_combos = set()
    if in_progress_path.exists():
        with open(in_progress_path) as f:
            all_rows = json.load(f)["results"]
        done_combos = {(r["dataset"], r["fusion_mode"]) for r in all_rows}
        print(f"Resuming: {len(done_combos)} (dataset, fusion_mode) combo(s) already done "
              f"in {in_progress_path}")

    for dataset_name, root in dataset_roots.items():
        for fmode in args.fusion_modes:
            if (dataset_name, fmode) in done_combos:
                print(f"[{dataset_name}] fusion={fmode}: already done, skipping")
                continue
            t0 = time.time()
            res = evaluate_opt2_dataset(dataset_name, root, cfg, fusion_mode=fmode)
            elapsed = time.time() - t0
            m = res["metrics"]
            print(f"[{dataset_name}] fusion={fmode}: AUC={m['auc']:.3f} EER={m['eer']:.3f} "
                  f"({m['n_frames']} frames, {m['n_anomalous']} anomalous, {elapsed:.1f}s)")
            all_rows.append({"dataset": dataset_name, "fusion_mode": fmode, **m,
                             "clips_sampled": res["clips_sampled"], "frame_stride": res["frame_stride"]})
            save_opt2_results_partial(all_rows)

    save_opt2_results(all_rows)

    print("\nFINAL SUMMARY")
    for row in all_rows:
        print(f"  {row['dataset']:10s} {row['fusion_mode']:9s} AUC={row['auc']:.3f} EER={row['eer']:.3f}")

    if not args.no_figures:
        print(f"\n{'=' * 70}\nGenerating figure gallery\n{'=' * 70}")
        # Re-assert this directory at the front of sys.path: opt2_scorer's import of
        # Opt1Scorer inserts PART1_OPT1/ ahead of us, and PART1_OPT1 also has its own
        # visualize.py -- without this, `import visualize` resolves to the wrong one
        # (confirmed the hard way: TypeError from Opt1's generate_all_figures(dataset,
        # variants) signature being called with Opt2's (dataset, cfg) arguments).
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from visualize import generate_all_figures
        generate_all_figures(dataset_roots, cfg)


if __name__ == "__main__":
    main()
