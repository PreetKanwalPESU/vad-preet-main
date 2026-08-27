"""Part 2: trained future-frame-prediction VAD (Liu et al., CVPR 2018, simplified).

Part 1 (../PART1) is a zero-training pipeline whose anomaly signals are computed
relative to each clip's own rolling history; its best fast-mode mean AUC across
UCSD Ped1/Ped2 + Avenue is 0.550. This module instead *trains* on each dataset's
normal-only Train split: a U-Net learns to predict frame t from the previous 4
frames, and at test time frames that are poorly predicted (low PSNR) are scored
as anomalous. This is the standard "future frame prediction" paradigm; the GAN
discriminator and FlowNet optical-flow loss of the original paper are dropped so
that training fits comfortably in 12GB VRAM (and a Colab T4) — intensity (L2) +
image-gradient losses alone are known to retain most of the AUC.

Shared with Part 1 (imported from ../PART1/vad): ground-truth parsers for UCSD's
per-frame .bmp masks and Avenue's .mat mask volumes, and the AUC/EER metric
helper — so Part 2's numbers are computed against the exact same labels as
Part 1's benchmark table.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PART2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PART2_ROOT.parent
DATA_ROOT = REPO_ROOT / "data"
FRAME_CACHE = DATA_ROOT / ".frames_cache"
CHECKPOINT_ROOT = PART2_ROOT / "checkpoints"
RESULTS_ROOT = PART2_ROOT / "results"
FIGURES_ROOT = PART2_ROOT / "figures"

# Reuse Part 1's ground-truth parsers + metrics so both parts are scored
# against identical labels.
sys.path.insert(0, str(REPO_ROOT / "PART1"))
from vad.datasets import (  # noqa: E402
    normalize_avenue_clip_id,
    parse_avenue_ground_truth,
    parse_ucsd_ground_truth,
)
from vad.evaluate import compute_metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    name: str                      # "ucsd_ped1" | "ucsd_ped2" | "avenue"
    seq_len: int = 5               # 4 input frames -> predict the 5th
    image_size: tuple[int, int] = (256, 256)  # (H, W)
    batch_size: int = 8
    epochs: int = 15
    lr: float = 2e-4
    grad_loss_weight: float = 1.0
    num_workers: int = 4
    # Evaluation-time Gaussian smoothing sigmas to report (0 = raw scores).
    eval_smooth_sigmas: tuple[float, ...] = (0.0, 3.0)


DEFAULT_CONFIGS = {
    # Epochs sized so each dataset sees a comparable number of optimizer steps
    # (Ped2's train split is much smaller than Avenue's).
    "ucsd_ped1": DatasetConfig("ucsd_ped1", epochs=15),
    "ucsd_ped2": DatasetConfig("ucsd_ped2", epochs=25),
    "avenue": DatasetConfig("avenue", epochs=8),
}


# ---------------------------------------------------------------------------
# Clip discovery (UCSD ships frame folders; Avenue ships .avi videos that are
# extracted once into data/.frames_cache/)
# ---------------------------------------------------------------------------

def _ucsd_clip_dirs(split_dir: Path, prefix: str) -> list[Path]:
    return sorted(
        d for d in split_dir.iterdir()
        if d.is_dir() and d.name.startswith(prefix) and not d.name.endswith("_gt")
    )


def _frame_paths(clip_dir: Path) -> list[Path]:
    exts = (".tif", ".jpg", ".jpeg", ".png", ".bmp")
    return sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in exts)


def extract_avenue_frames(avenue_root: Path = DATA_ROOT / "avenue",
                          cache_root: Path = FRAME_CACHE / "avenue",
                          image_size: tuple[int, int] = (256, 256)) -> None:
    """One-time decode of Avenue's .avi clips into per-clip frame folders.

    Frames are stored already resized + grayscale so training epochs never pay
    video-decode or resize cost. Idempotent: clips whose folder already holds
    the expected frame count are skipped.
    """
    for split, sub in (("training", "training_videos"), ("testing", "testing_videos")):
        videos = sorted((avenue_root / sub).glob("*.avi"))
        if not videos:
            print(f"  [avenue/{split}] no videos found under {avenue_root / sub}")
            continue
        for video in videos:
            out_dir = cache_root / split / video.stem
            cap = cv2.VideoCapture(str(video))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if out_dir.exists() and len(list(out_dir.glob("*.jpg"))) >= n_frames > 0:
                cap.release()
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (image_size[1], image_size[0]))
                cv2.imwrite(str(out_dir / f"{idx:05d}.jpg"), gray, [cv2.IMWRITE_JPEG_QUALITY, 95])
                idx += 1
            cap.release()
            print(f"  [avenue/{split}] {video.stem}: {idx} frames -> {out_dir}")


def discover_clips(dataset: str) -> dict[str, list[tuple[str, list[Path]]]]:
    """Return {"train": [(clip_name, frame_paths), ...], "test": [...]}."""
    if dataset in ("ucsd_ped1", "ucsd_ped2"):
        root = DATA_ROOT / ("UCSDped1" if dataset == "ucsd_ped1" else "UCSDped2")
        if not root.exists():
            raise FileNotFoundError(f"{root} missing — run the dataset-download cell first.")
        return {
            "train": [(d.name, _frame_paths(d)) for d in _ucsd_clip_dirs(root / "Train", "Train")],
            "test": [(d.name, _frame_paths(d)) for d in _ucsd_clip_dirs(root / "Test", "Test")],
        }
    if dataset == "avenue":
        cache = FRAME_CACHE / "avenue"
        if not (cache / "training").exists():
            raise FileNotFoundError(
                f"{cache} missing — run extract_avenue_frames() (the Avenue frame-cache cell) first.")
        return {
            "train": [(d.name, _frame_paths(d)) for d in sorted((cache / "training").iterdir()) if d.is_dir()],
            "test": [(d.name, _frame_paths(d)) for d in sorted((cache / "testing").iterdir()) if d.is_dir()],
        }
    raise ValueError(f"Unknown dataset {dataset!r}")


# ---------------------------------------------------------------------------
# Dataset: sliding windows of seq_len consecutive frames within one clip
# ---------------------------------------------------------------------------

def load_frame_gray(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load one frame as float32 grayscale in [-1, 1], shape (H, W)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Failed to read frame {path}")
    if img.shape[:2] != image_size:
        img = cv2.resize(img, (image_size[1], image_size[0]))
    return img.astype(np.float32) / 127.5 - 1.0


class FramePredictionDataset(Dataset):
    """Yields (input_stack, target): seq_len-1 frames stacked as channels + the next frame."""

    def __init__(self, clips: list[tuple[str, list[Path]]], seq_len: int = 5,
                 image_size: tuple[int, int] = (256, 256)):
        self.seq_len = seq_len
        self.image_size = image_size
        self.windows: list[tuple[list[Path], int]] = []  # (clip frame paths, start idx)
        for _, paths in clips:
            for start in range(len(paths) - seq_len + 1):
                self.windows.append((paths, start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        paths, start = self.windows[idx]
        frames = [load_frame_gray(paths[start + i], self.image_size) for i in range(self.seq_len)]
        x = torch.from_numpy(np.stack(frames[:-1], axis=0))   # (seq_len-1, H, W)
        y = torch.from_numpy(frames[-1][None])                # (1, H, W)
        return x, y


# ---------------------------------------------------------------------------
# Model: plain U-Net (no GAN / FlowNet — see module docstring)
# ---------------------------------------------------------------------------

def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UNetPredictor(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1, base: int = 64):
        super().__init__()
        self.enc1 = _conv_block(in_channels, base)
        self.enc2 = _conv_block(base, base * 2)
        self.enc3 = _conv_block(base * 2, base * 4)
        self.bottleneck = _conv_block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _conv_block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _conv_block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _conv_block(base * 2, base)
        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.tanh(self.head(d1))


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 difference of horizontal/vertical image gradients (sharpness term)."""
    pred_dx = torch.abs(pred[..., :, 1:] - pred[..., :, :-1])
    pred_dy = torch.abs(pred[..., 1:, :] - pred[..., :-1, :])
    tgt_dx = torch.abs(target[..., :, 1:] - target[..., :, :-1])
    tgt_dy = torch.abs(target[..., 1:, :] - target[..., :-1, :])
    return torch.mean(torch.abs(pred_dx - tgt_dx)) + torch.mean(torch.abs(pred_dy - tgt_dy))


def psnr_per_sample(pred: torch.Tensor, target: torch.Tensor, max_val: float = 2.0) -> torch.Tensor:
    """PSNR per batch element (inputs in [-1, 1], so the dynamic range is 2)."""
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3)).clamp_min(1e-10)
    return 10.0 * torch.log10(max_val ** 2 / mse)


# ---------------------------------------------------------------------------
# Training (checkpoint/resume so power loss / Colab session resets don't lose
# progress)
# ---------------------------------------------------------------------------

def _atomic_torch_save(obj: dict, path: Path) -> None:
    """Write-to-temp-then-rename so a crash mid-write never leaves a truncated
    checkpoint — `rename` is atomic on the same filesystem, unlike a direct
    `torch.save(path)` which can be interrupted partway through."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_predictor(
    cfg: DatasetConfig,
    device: Optional[str] = None,
    checkpoint_dir: Optional[Path] = None,
    on_epoch_end: Optional[Callable[[int, float, UNetPredictor], None]] = None,
    max_steps_per_epoch: Optional[int] = None,  # for smoke tests only
    checkpoint_every_steps: int = 200,
) -> tuple[UNetPredictor, list[dict]]:
    """Train (or resume) the U-Net on cfg's Train split; returns (model, epoch history).

    Two layers of resilience against interruption (power loss, Colab session
    recycle, OOM kill):
    - `last.pth` is written after every *completed* epoch (the source of truth
      for resume: which epoch to continue from).
    - `mid.pth` is a rolling save every `checkpoint_every_steps` optimizer
      steps *within* the current epoch, so at most a few minutes of work is
      ever at risk rather than a whole epoch. On resume, if a `mid.pth` exists
      for the epoch about to run, its weights are loaded as a warm start
      before that epoch's normal loop begins (the epoch's logged loss/PSNR is
      still averaged over the full epoch — this only affects convergence
      speed, not correctness).
    Both files are written atomically (see `_atomic_torch_save`).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(checkpoint_dir or CHECKPOINT_ROOT / cfg.name)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "last.pth"
    mid_path = checkpoint_dir / "mid.pth"

    clips = discover_clips(cfg.name)["train"]
    ds = FramePredictionDataset(clips, seq_len=cfg.seq_len, image_size=cfg.image_size)
    # Python 3.14 defaults to the "forkserver" start method, which re-imports __main__
    # and breaks under notebooks/stdin scripts; the workers here only do cv2/numpy I/O
    # (no CUDA), so plain fork is safe and works everywhere on Linux.
    import multiprocessing as mp
    mp_ctx = mp.get_context("fork") if (cfg.num_workers > 0 and sys.platform.startswith("linux")) else None
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, pin_memory=(device == "cuda"),
                        drop_last=True, persistent_workers=cfg.num_workers > 0,
                        multiprocessing_context=mp_ctx)

    model = UNetPredictor(in_channels=cfg.seq_len - 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))
    history: list[dict] = []
    start_epoch = 0

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state.get("history", [])
        start_epoch = state["epoch"] + 1
        print(f"[{cfg.name}] resumed from {ckpt_path} (epoch {start_epoch}/{cfg.epochs})")
    if start_epoch >= cfg.epochs:
        print(f"[{cfg.name}] training already complete ({cfg.epochs} epochs); delete "
              f"{ckpt_path} to retrain from scratch.")
        mid_path.unlink(missing_ok=True)
        model.eval()
        return model, history

    if mid_path.exists():
        mid_state = torch.load(mid_path, map_location=device, weights_only=False)
        if mid_state.get("epoch") == start_epoch:
            model.load_state_dict(mid_state["model"])
            opt.load_state_dict(mid_state["optimizer"])
            scaler.load_state_dict(mid_state["scaler"])
            print(f"[{cfg.name}] warm-started epoch {start_epoch} from a mid-epoch safety "
                  f"checkpoint (step {mid_state['step']}) — recovering interrupted progress")
        else:
            mid_path.unlink(missing_ok=True)  # stale (from a different/earlier epoch)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg.name}] {len(ds)} training windows from {len(clips)} clips | "
          f"{n_params / 1e6:.1f}M params | device={device}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_loss, epoch_psnr, n_batches = 0.0, 0.0, 0
        t0 = time.time()
        for step, (x, y) in enumerate(loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                pred = model(x)
                loss = F.mse_loss(pred, y) + cfg.grad_loss_weight * gradient_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            epoch_loss += loss.item()
            with torch.no_grad():
                epoch_psnr += psnr_per_sample(pred.float(), y).mean().item()
            n_batches += 1
            if checkpoint_every_steps and (step + 1) % checkpoint_every_steps == 0:
                _atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step},
                                   mid_path)
        row = {
            "epoch": epoch,
            "loss": epoch_loss / max(n_batches, 1),
            "train_psnr": epoch_psnr / max(n_batches, 1),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[{cfg.name}] epoch {epoch + 1}/{cfg.epochs}  "
              f"loss={row['loss']:.4f}  train_psnr={row['train_psnr']:.2f}dB  ({row['seconds']}s)")
        _atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
                            "config": asdict(cfg)}, ckpt_path)
        mid_path.unlink(missing_ok=True)  # last.pth now supersedes any mid-epoch save
        if on_epoch_end is not None:
            on_epoch_end(epoch, row["loss"], model)

    model.eval()
    return model, history


def load_trained(cfg: DatasetConfig, device: Optional[str] = None,
                 checkpoint_dir: Optional[Path] = None) -> tuple[UNetPredictor, dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_dir or CHECKPOINT_ROOT / cfg.name) / "last.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint at {ckpt_path} — train {cfg.name} first.")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = UNetPredictor(in_channels=cfg.seq_len - 1).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


# ---------------------------------------------------------------------------
# Evaluation: PSNR -> per-clip min-max normalized anomaly score -> AUC/EER,
# against the same ground-truth labels Part 1's benchmark uses.
# ---------------------------------------------------------------------------

def _ground_truth_labels(dataset: str) -> dict[str, np.ndarray]:
    if dataset == "ucsd_ped1":
        return parse_ucsd_ground_truth(DATA_ROOT / "UCSDped1")
    if dataset == "ucsd_ped2":
        return parse_ucsd_ground_truth(DATA_ROOT / "UCSDped2")
    if dataset == "avenue":
        gt = parse_avenue_ground_truth(DATA_ROOT / "avenue")
        return {normalize_avenue_clip_id(k): v for k, v in gt.items()}
    raise ValueError(dataset)


@torch.no_grad()
def score_test_clip(model: UNetPredictor, frame_paths: list[Path], cfg: DatasetConfig,
                    device: str, batch_size: int = 16) -> np.ndarray:
    """PSNR of the model's prediction for every predictable frame of one clip.

    Returns an array of length len(frame_paths) - (seq_len - 1): frame i of the
    clip (for i >= seq_len-1) maps to index i - (seq_len-1).
    """
    frames = np.stack([load_frame_gray(p, cfg.image_size) for p in frame_paths])
    n_pred = len(frames) - (cfg.seq_len - 1)
    psnrs = np.empty(n_pred, dtype=np.float64)
    for start in range(0, n_pred, batch_size):
        idx = np.arange(start, min(start + batch_size, n_pred))
        x = np.stack([frames[i:i + cfg.seq_len - 1] for i in idx])
        y = frames[idx + cfg.seq_len - 1][:, None]
        x_t = torch.from_numpy(x).to(device)
        y_t = torch.from_numpy(y).to(device)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            pred = model(x_t)
        psnrs[idx] = psnr_per_sample(pred.float(), y_t).cpu().numpy()
    return psnrs


def psnr_to_scores(psnrs: np.ndarray) -> np.ndarray:
    """Per-clip min-max normalization (Liu et al. Eq. 6): score = 1 - normalized PSNR."""
    lo, hi = psnrs.min(), psnrs.max()
    if hi - lo < 1e-8:
        return np.zeros_like(psnrs)
    return 1.0 - (psnrs - lo) / (hi - lo)


def collect_scores_labels(model: UNetPredictor, cfg: DatasetConfig, device: Optional[str] = None,
                          max_clips: Optional[int] = None) -> dict:
    """Run every labeled test clip once; concatenate scores/labels across clips.

    Shared by `evaluate_dataset` (AUC/EER) and `visualize.py` (ROC curves, score
    distributions) so both consume the exact same inference pass rather than
    re-running the model. The first seq_len-1 frames of each clip have no
    prediction and are excluded — the standard protocol for this method family.
    """
    from scipy.ndimage import gaussian_filter1d

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    clips = discover_clips(cfg.name)["test"]
    if max_clips:
        clips = clips[:max_clips]
    gt = _ground_truth_labels(cfg.name)

    per_clip: list[dict] = []
    scores_by_sigma: dict[float, list[np.ndarray]] = {s: [] for s in cfg.eval_smooth_sigmas}
    labels_list: list[np.ndarray] = []
    skipped = []
    for name, paths in clips:
        key = normalize_avenue_clip_id(name) if cfg.name == "avenue" else name
        labels = gt.get(key)
        if labels is None or len(paths) < cfg.seq_len:
            skipped.append(name)
            continue
        psnrs = score_test_clip(model, paths, cfg, device)
        labels = np.asarray(labels)[cfg.seq_len - 1:cfg.seq_len - 1 + len(psnrs)]
        scores = psnr_to_scores(psnrs)
        if len(labels) != len(scores):  # tolerate off-by-a-few GT/decode length drift
            n = min(len(labels), len(scores))
            labels, scores, psnrs = labels[:n], scores[:n], psnrs[:n]
        for sigma in cfg.eval_smooth_sigmas:
            scores_by_sigma[sigma].append(gaussian_filter1d(scores, sigma) if sigma > 0 else scores)
        labels_list.append(labels)
        per_clip.append({"clip": name, "frames_scored": len(scores),
                         "anomalous": int(labels.sum()), "mean_psnr": float(psnrs.mean())})

    if skipped:
        print(f"[{cfg.name}] skipped {len(skipped)} clip(s) without ground truth: {skipped}")
    return {
        "scores_by_sigma": {s: np.concatenate(v) for s, v in scores_by_sigma.items()},
        "labels": np.concatenate(labels_list),
        "per_clip": per_clip,
    }


def evaluate_dataset(model: UNetPredictor, cfg: DatasetConfig, device: Optional[str] = None,
                     max_clips: Optional[int] = None) -> dict:
    """Frame-level AUC/EER over the labeled test clips (labels shared with Part 1)."""
    collected = collect_scores_labels(model, cfg, device, max_clips)
    labels_cat = collected["labels"]
    metrics = {}
    for sigma, scores in collected["scores_by_sigma"].items():
        key = "raw" if sigma == 0 else f"smoothed_sigma{sigma:g}"
        metrics[key] = compute_metrics(scores, labels_cat)
    return {
        "dataset": cfg.name,
        "metrics": metrics,
        "frames": int(len(labels_cat)),
        "anomalous_frames": int(labels_cat.sum()),
        "clips_evaluated": len(collected["per_clip"]),
        "per_clip": collected["per_clip"],
    }


def save_part2_results(results: list[dict], histories: dict[str, list[dict]],
                       results_dir: Path = RESULTS_ROOT) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"part2_frame_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                   "method": "future-frame prediction U-Net (intensity + gradient loss, no GAN/FlowNet)",
                   "results": results, "training_histories": histories}, f, indent=2)
    print(f"Saved {out}")
    return out
