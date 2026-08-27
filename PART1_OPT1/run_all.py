#!/usr/bin/env python
"""CLI: run Part 1 Opt1's fast-mode benchmark (CLIP zero-shot semantic signal +
embedding cleaning + event-adaptive window) over full test sets, all datasets,
both fusion modes, both ablation variants -- and generate the figure gallery.

Usage:
    python run_all.py                                  # everything
    python run_all.py --which ucsd_ped2                 # one dataset
    python run_all.py --variants clip_only              # one ablation variant
    python run_all.py --max-clips 2                     # quick smoke run
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "PART1"))

from vad.datasets import DATA_ROOT, download_benchmark_datasets  # noqa: E402

from opt1_scorer import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    RESULTS_ROOT,
    Opt1Scorer,
    evaluate_opt1_dataset,
    load_opt1_config,
    save_opt1_results,
)


def main():
    parser = argparse.ArgumentParser(description="Run Part 1 Opt1's benchmark.")
    parser.add_argument("--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"])
    parser.add_argument("--fusion-modes", nargs="+", default=["static", "adaptive"])
    parser.add_argument("--variants", nargs="+", default=["clip_only", "clip_full"],
                        help="Names from config.yaml's `variants` section.")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    dataset_paths = download_benchmark_datasets(tuple(args.which))
    dataset_roots = {name: (DATA_ROOT / ("UCSDped1" if name == "ucsd_ped1" else
                                        "UCSDped2" if name == "ucsd_ped2" else "avenue"))
                     for name in args.which if dataset_paths.get(name)}

    # Resume support: an early stop (Ctrl-C) or crash still leaves every combo
    # completed so far in results/opt1_results_in_progress.json to inspect, and
    # re-running skips whatever (variant, dataset, fusion_mode) combo is already there.
    in_progress_path = RESULTS_ROOT / "opt1_results_in_progress.json"
    all_rows = []
    done_combos = set()
    if in_progress_path.exists():
        with open(in_progress_path) as f:
            all_rows = json.load(f)["results"]
        done_combos = {(r["variant"], r["dataset"], r["fusion_mode"]) for r in all_rows}
        print(f"Resuming: {len(done_combos)} combo(s) already done in {in_progress_path}")

    total_combos = len(args.variants) * len(dataset_roots) * len(args.fusion_modes)
    from tqdm import tqdm
    pbar = tqdm(total=total_combos, initial=len(done_combos), desc="Opt1 combos", unit="combo")

    for variant in args.variants:
        cfg = load_opt1_config(variant, DEFAULT_CONFIG_PATH)
        scorer = Opt1Scorer(cfg)
        print(f"\n{'=' * 70}\nVariant: {variant}  ({cfg})\n{'=' * 70}")
        for dataset_name, root in dataset_roots.items():
            for fmode in args.fusion_modes:
                if (variant, dataset_name, fmode) in done_combos:
                    continue
                t0 = time.time()
                res = evaluate_opt1_dataset(dataset_name, root, scorer, fusion_mode=fmode,
                                            max_clips=args.max_clips)
                elapsed = time.time() - t0
                m = res["metrics"]
                if m is None:
                    print(f"[{dataset_name}] {fmode}: no labeled clips found, skipped.")
                    continue
                print(f"[{dataset_name}] variant={variant} fusion={fmode}: "
                      f"AUC={m['auc']:.3f} EER={m['eer']:.3f} "
                      f"({m['n_frames']} frames, {m['n_anomalous']} anomalous, {elapsed:.1f}s)")
                all_rows.append({"dataset": dataset_name, "variant": variant, "fusion_mode": fmode,
                                 **m})
                RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
                with open(in_progress_path, "w") as f:
                    json.dump({"status": "in_progress", "results": all_rows}, f, indent=2)
                pbar.update(1)
        del scorer
    pbar.close()

    save_opt1_results(all_rows, variant_name="+".join(args.variants))

    print("\nFINAL SUMMARY")
    for row in all_rows:
        print(f"  {row['dataset']:10s} {row['variant']:12s} {row['fusion_mode']:9s} "
              f"AUC={row['auc']:.3f} EER={row['eer']:.3f}")

    if not args.no_figures:
        print(f"\n{'=' * 70}\nGenerating figure gallery\n{'=' * 70}")
        from visualize import generate_all_figures
        generate_all_figures(dataset_roots, variants=args.variants)


if __name__ == "__main__":
    main()
