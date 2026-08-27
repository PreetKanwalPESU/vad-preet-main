"""Automatic download + ground-truth parsing for standard VAD benchmark datasets.

Supported datasets:
  - UCSD Anomaly Detection Dataset (Ped1 + Ped2)
  - CUHK Avenue Dataset

Both official hosts are university servers that are frequently slow or briefly
unreachable, so every download goes through a small retry loop and, on total
failure, prints exact manual-download instructions instead of crashing the
caller. Nothing here assumes the datasets are already present.
"""

from __future__ import annotations

import re
import shutil
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests

# The datasets live at the repo root (shared between PART1 and PART2), while this
# package lives under PART1/ — anchor to the package location, not the cwd.
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

UCSD_URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"
AVENUE_URL = "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip"
# Ground truth is a separate archive from the video data on the official CUHK page.
AVENUE_GT_URL = "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip"

# Community Kaggle mirrors used only as a fallback if the official host fails.
# These require `kaggle.json` API credentials (~/.kaggle/kaggle.json) to be present;
# if kagglehub/credentials aren't available the fallback is skipped, not treated as an error.
KAGGLE_MIRRORS = {
    "ucsd": "orvile/ucsd-anomaly-dataset",
    "avenue": "vibhavvasudevan/avenue",
}


@dataclass
class DownloadResult:
    name: str
    root: Optional[Path]
    source: str  # "official", "kaggle", "cached", or "failed"
    message: str = ""


def _download_with_retry(url: str, dest: Path, retries: int = 3, timeout: int = 120, chunk_size: int = 1 << 20) -> bool:
    """Stream-download url to dest with resume-friendly retries. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            headers = {}
            resume_from = tmp_path.stat().st_size if tmp_path.exists() else 0
            if resume_from:
                headers["Range"] = f"bytes={resume_from}-"

            with requests.get(url, stream=True, timeout=timeout, headers=headers) as resp:
                if resp.status_code not in (200, 206):
                    print(f"  [attempt {attempt}/{retries}] HTTP {resp.status_code} for {url}")
                    continue

                mode = "ab" if resume_from and resp.status_code == 206 else "wb"
                total = int(resp.headers.get("content-length", 0)) + resume_from
                downloaded = resume_from
                with open(tmp_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = 100 * downloaded / total
                            print(f"\r  Downloading {dest.name}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
                print()
            tmp_path.rename(dest)
            return True
        except (requests.RequestException, OSError) as e:
            print(f"  [attempt {attempt}/{retries}] download error: {e}")

    return False


def _try_kaggle_mirror(dataset_slug: str, dest_dir: Path) -> bool:
    """Best-effort fallback via kagglehub. Silently returns False if unavailable (no credentials, package missing, etc.)."""
    try:
        import kagglehub
    except ImportError:
        print("  kagglehub not installed; skipping Kaggle mirror fallback.")
        return False

    try:
        path = kagglehub.dataset_download(dataset_slug)
    except Exception as e:
        print(f"  Kaggle mirror fallback failed ({e}). Configure ~/.kaggle/kaggle.json to enable it.")
        return False

    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(path).iterdir():
        target = dest_dir / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    return True


def download_ucsd(root: str | Path = DATA_ROOT) -> DownloadResult:
    """Download + extract the UCSD Ped1/Ped2 anomaly dataset into `root/UCSDped1`, `root/UCSDped2`."""
    root = Path(root)
    ped1_dir = root / "UCSDped1"
    ped2_dir = root / "UCSDped2"

    if ped1_dir.exists() and ped2_dir.exists():
        return DownloadResult("ucsd", root, "cached", "Already present.")

    archive_path = root / "UCSD_Anomaly_Dataset.tar.gz"
    print(f"Downloading UCSD Anomaly Detection Dataset from {UCSD_URL} ...")
    ok = _download_with_retry(UCSD_URL, archive_path)

    if ok:
        print("Extracting UCSD archive (this contains both Ped1 and Ped2, ~740MB, may take a while)...")
        with tarfile.open(archive_path) as tar:
            tar.extractall(root)
        archive_path.unlink(missing_ok=True)
        _flatten_ucsd_layout(root)
        if ped1_dir.exists() or ped2_dir.exists():
            return DownloadResult("ucsd", root, "official", "Downloaded from official UCSD host.")

    print("Official UCSD host failed or was unreachable; trying Kaggle mirror fallback...")
    if _try_kaggle_mirror(KAGGLE_MIRRORS["ucsd"], root):
        _flatten_ucsd_layout(root)
        if ped1_dir.exists() or ped2_dir.exists():
            return DownloadResult("ucsd", root, "kaggle", "Downloaded from Kaggle mirror.")

    return DownloadResult(
        "ucsd", None, "failed",
        f"Automatic download failed. Manually download {UCSD_URL} and extract so that "
        f"'{ped1_dir}' and '{ped2_dir}' exist (each with Train/ and Test/ subfolders).",
    )


def _flatten_ucsd_layout(root: Path) -> None:
    """The official tarball nests everything under UCSD_Anomaly_Dataset.v1p2/; move Ped1/Ped2 up to `root`."""
    nested = root / "UCSD_Anomaly_Dataset.v1p2"
    if not nested.exists():
        return
    for name in ("UCSDped1", "UCSDped2"):
        src, dst = nested / name, root / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
    if nested.exists() and not any(nested.iterdir()):
        nested.rmdir()


def _download_avenue_ground_truth(root: Path, avenue_dir: Path) -> bool:
    """Ground truth (pixel-level masks) is a separate archive from the video data on the
    official CUHK page, not bundled inside Avenue_Dataset.zip."""
    gt_marker = avenue_dir / "ground_truth_demo"
    if gt_marker.exists():
        return True

    gt_archive = root / "avenue_ground_truth_demo.zip"
    print(f"Downloading Avenue ground truth from {AVENUE_GT_URL} ...")
    if not _download_with_retry(AVENUE_GT_URL, gt_archive):
        print("  Ground-truth download failed; Avenue frame-level labels will be unavailable.")
        return False

    with zipfile.ZipFile(gt_archive) as zf:
        zf.extractall(avenue_dir)
    gt_archive.unlink(missing_ok=True)

    # The archive may extract as avenue_dir/ground_truth_demo/... directly, or nest one
    # level deeper (avenue_dir/ground_truth_demo/ground_truth_demo/...) depending on how
    # the zip was authored; normalize to the former.
    nested = avenue_dir / "ground_truth_demo" / "ground_truth_demo"
    if nested.exists():
        for item in nested.iterdir():
            shutil.move(str(item), str(avenue_dir / "ground_truth_demo" / item.name))
        nested.rmdir()

    return gt_marker.exists()


def download_avenue(root: str | Path = DATA_ROOT) -> DownloadResult:
    """Download + extract the CUHK Avenue dataset (videos + separately-hosted ground truth)
    into `root/avenue`."""
    root = Path(root)
    avenue_dir = root / "avenue"

    if avenue_dir.exists():
        _download_avenue_ground_truth(root, avenue_dir)
        return DownloadResult("avenue", root, "cached", "Already present.")

    archive_path = root / "Avenue_Dataset.zip"
    print(f"Downloading CUHK Avenue Dataset from {AVENUE_URL} ...")
    ok = _download_with_retry(AVENUE_URL, archive_path)

    if ok:
        print("Extracting Avenue archive (~810MB, may take a while)...")
        avenue_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(avenue_dir)
        archive_path.unlink(missing_ok=True)
        _flatten_avenue_layout(avenue_dir)
        _download_avenue_ground_truth(root, avenue_dir)
        return DownloadResult("avenue", root, "official", "Downloaded from official CUHK host.")

    print("Official CUHK host failed or was unreachable; trying Kaggle mirror fallback...")
    if _try_kaggle_mirror(KAGGLE_MIRRORS["avenue"], avenue_dir):
        _flatten_avenue_layout(avenue_dir)
        _download_avenue_ground_truth(root, avenue_dir)
        return DownloadResult("avenue", root, "kaggle", "Downloaded from Kaggle mirror.")

    return DownloadResult(
        "avenue", None, "failed",
        f"Automatic download failed. Manually download {AVENUE_URL} (+ {AVENUE_GT_URL} for ground "
        f"truth) and extract into '{avenue_dir}'.",
    )


def _flatten_avenue_layout(avenue_dir: Path) -> None:
    """If the zip extracted into a single nested 'Avenue Dataset' folder, move its contents up."""
    children = [p for p in avenue_dir.iterdir()]
    if len(children) == 1 and children[0].is_dir():
        nested = children[0]
        for item in nested.iterdir():
            shutil.move(str(item), str(avenue_dir / item.name))
        nested.rmdir()


def _extract_trailing_int(stem: str) -> Optional[int]:
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else None


def parse_ucsd_ground_truth(ped_root: str | Path) -> dict[str, np.ndarray]:
    """Derive frame-level (bool) anomaly labels per test clip from the shipped pixel-mask folders.

    UCSD ships pixel-level ground truth as `TestXXX_gt/*.bmp` (or .png) mask images alongside
    each `TestXXX` clip. A frame is labeled anomalous if a mask exists for it AND the mask has
    at least one nonzero pixel. Clips with no `_gt` folder are skipped (no ground truth shipped
    for them) and reported so callers can exclude them from metric computation.
    """
    from PIL import Image

    ped_root = Path(ped_root)
    test_dir = ped_root / "Test"
    labels: dict[str, np.ndarray] = {}
    skipped = []

    for clip_dir in sorted(p for p in test_dir.iterdir() if p.is_dir() and not p.name.endswith("_gt")):
        frame_files = sorted(clip_dir.glob("*.tif")) or sorted(clip_dir.glob("*.jpg"))
        n_frames = len(frame_files)
        if n_frames == 0:
            continue

        gt_dir = test_dir / f"{clip_dir.name}_gt"
        if not gt_dir.exists():
            skipped.append(clip_dir.name)
            continue

        label = np.zeros(n_frames, dtype=bool)
        mask_files = sorted(gt_dir.glob("*.bmp")) or sorted(gt_dir.glob("*.png"))
        for mf in mask_files:
            idx = _extract_trailing_int(mf.stem)
            if idx is None:
                continue
            frame_idx = idx - 1  # masks are typically 1-indexed
            if not (0 <= frame_idx < n_frames):
                continue
            mask = np.asarray(Image.open(mf))
            if mask.any():
                label[frame_idx] = True
        labels[clip_dir.name] = label

    if skipped:
        print(f"  Note: {len(skipped)} clip(s) in {ped_root.name} have no shipped ground-truth mask folder "
              f"and were excluded from labels: {skipped}")
    return labels


def _first_ndarray_field(mat_dict: dict) -> Optional[np.ndarray]:
    for key, value in mat_dict.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray):
            return value
    return None


def _collapse_mask_volume_to_frame_labels(arr: np.ndarray) -> np.ndarray:
    """Collapse a (H, W, T) / (T, H, W) mask volume, or an object array of per-frame masks,
    into a 1D bool array of length T (True if that frame has any nonzero pixel)."""
    if arr.dtype == object:
        return np.array([np.asarray(frame).any() for frame in arr.ravel()], dtype=bool)

    if arr.ndim == 2:
        # Single-frame mask stored without a time axis; treat as one frame.
        return np.array([arr.any()], dtype=bool)

    if arr.ndim == 3:
        # MATLAB image-stack convention: mask(:,:,k) is the k-th frame, i.e. shape (H, W, num_frames).
        # (Frame count can be smaller OR larger than H/W depending on clip length, so it can't be
        # inferred from which dimension happens to be largest.)
        n_frames = arr.shape[-1]
        return np.array([arr[:, :, i].any() for i in range(n_frames)], dtype=bool)

    raise ValueError(f"Unexpected ground-truth mask array shape: {arr.shape}")


def normalize_avenue_clip_id(name: str) -> str:
    """Avenue video files are zero-padded ("01.avi", ..., "21.avi") but the shipped ground-truth
    files are not ("1_label.mat", ..., "21_label.mat") -- normalize both to a plain integer
    string ("1", ..., "21") so they can be matched up."""
    digits = re.search(r"\d+", name)
    if not digits:
        return name
    return str(int(digits.group()))


def parse_avenue_ground_truth(avenue_root: str | Path) -> dict[str, np.ndarray]:
    """Derive frame-level (bool) anomaly labels per test clip from the shipped .mat pixel masks
    in `ground_truth_demo/testing_label_mask/*.mat`. Keys are normalized clip ids (see
    `normalize_avenue_clip_id`) so they match `iter_avenue_test_clips`' clip names."""
    from scipy.io import loadmat

    avenue_root = Path(avenue_root)
    gt_dir = avenue_root / "ground_truth_demo" / "testing_label_mask"
    labels: dict[str, np.ndarray] = {}

    if not gt_dir.exists():
        print(f"  Note: {gt_dir} not found; Avenue ground truth unavailable.")
        return labels

    for mat_file in sorted(gt_dir.glob("*.mat")):
        data = loadmat(mat_file)
        arr = _first_ndarray_field(data)
        if arr is None:
            continue
        clip_id = normalize_avenue_clip_id(mat_file.stem)
        try:
            labels[clip_id] = _collapse_mask_volume_to_frame_labels(arr)
        except ValueError as e:
            print(f"  Skipping {mat_file.name}: {e}")

    return labels


NWPU_INFO_URL = "https://campusvad.github.io/"


def download_nwpu(root: str | Path = DATA_ROOT) -> DownloadResult:
    """Placeholder for the NWPU Campus Dataset -- the proposal's own primary evaluation
    benchmark (Section 8.1.1: 43 videos, 16.5 hours, 175 annotated anomalies, 1920x1080@25fps).

    Not yet automated: NWPU is ~76.6GB, distributed only via Google Drive or Baidu Pan
    (see NWPU_INFO_URL) with no direct-download API endpoint like UCSD/Avenue have, so a
    `requests`-based streaming download isn't available. Google Drive downloads of files
    this large are also routinely blocked by Google's automated-download virus-scan
    interstitial, and Baidu Pan effectively requires a Chinese-registered account/client to
    fetch at full speed -- both unreliable to script generically.

    If `root/NWPU_Campus` already exists (e.g. downloaded manually via browser and
    extracted), this function picks it up as cached; otherwise it prints manual
    instructions and returns `root=None`, exactly like a failed automatic download
    elsewhere in this module, so callers can skip it gracefully.
    """
    root = Path(root)
    nwpu_dir = root / "NWPU_Campus"

    if nwpu_dir.exists():
        return DownloadResult("nwpu", root, "cached", "Already present.")

    return DownloadResult(
        "nwpu", None, "failed",
        f"Automatic download not implemented (see {NWPU_INFO_URL} for Google Drive / "
        f"Baidu Pan links, ~76.6GB, academic-use terms). Download and extract manually "
        f"so that '{nwpu_dir}' exists with its training/testing video folders.",
    )


DATASET_DOWNLOADERS = {
    "ucsd_ped1": download_ucsd,
    "ucsd_ped2": download_ucsd,
    "avenue": download_avenue,
    "nwpu": download_nwpu,
}


def download_benchmark_datasets(which: tuple[str, ...] = ("ucsd_ped1", "ucsd_ped2", "avenue"), root: str | Path = DATA_ROOT) -> dict[str, Optional[Path]]:
    """Orchestrate downloading the requested benchmark datasets and print a clear status table.

    Returns a dict mapping dataset name -> root path (or None if unavailable) so callers can
    skip gracefully instead of crashing.
    """
    root = Path(root)
    root.mkdir(exist_ok=True)

    results: dict[str, DownloadResult] = {}
    if "ucsd_ped1" in which or "ucsd_ped2" in which:
        results["ucsd"] = download_ucsd(root)
    if "avenue" in which:
        results["avenue"] = download_avenue(root)
    if "nwpu" in which:
        results["nwpu"] = download_nwpu(root)

    print("\n" + "=" * 60)
    print("Dataset download summary")
    print("=" * 60)
    paths: dict[str, Optional[Path]] = {}
    for name in which:
        key = "ucsd" if name.startswith("ucsd") else name
        result = results.get(key)
        if result is None:
            paths[name] = None
            continue
        if name == "ucsd_ped1":
            sub = root / "UCSDped1"
        elif name == "ucsd_ped2":
            sub = root / "UCSDped2"
        elif name == "nwpu":
            sub = root / "NWPU_Campus"
        else:
            sub = root / "avenue"
        ok = result.source != "failed" and sub.exists()
        paths[name] = sub if ok else None
        status = f"OK ({result.source})" if ok else "FAILED"
        print(f"  {name:12s} {status:20s} {result.message}")
    print("=" * 60)
    return paths
