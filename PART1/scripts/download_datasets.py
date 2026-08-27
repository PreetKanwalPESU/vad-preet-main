#!/usr/bin/env python
"""CLI wrapper for automatic VAD benchmark dataset download.

Usage:
    python scripts/download_datasets.py --which ucsd_ped1 ucsd_ped2 avenue
    python scripts/download_datasets.py --which ucsd_ped2 --root data
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vad.datasets import download_benchmark_datasets


def main():
    parser = argparse.ArgumentParser(description="Download VAD benchmark datasets automatically.")
    parser.add_argument(
        "--which", nargs="+", default=["ucsd_ped1", "ucsd_ped2", "avenue"],
        choices=["ucsd_ped1", "ucsd_ped2", "avenue"],
        help="Which datasets to download.",
    )
    parser.add_argument("--root", default="data", help="Directory to download/extract datasets into.")
    args = parser.parse_args()

    paths = download_benchmark_datasets(tuple(args.which), root=args.root)
    if not any(paths.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
