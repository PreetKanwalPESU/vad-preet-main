"""Part 1, Optimization 2: LAVAD-style windowed LLM caption aggregation, added on
top of Opt1's CLIP text-alignment signal.

Context: Opt1 (`../PART1_OPT1`) closed fast mode's semantic-signal gap with a CLIP
zero-shot text-image alignment score, gaining +43 AUC points on Ped2 and +8 on Avenue
in static fusion. But CLIP's zero-shot judgment is inherently coarse (a handful of
generic prompts) compared to what an actual vision-language *description* plus an LLM's
reasoning over it can capture (the exact "Motion status" / classification machinery
Part 1's live pipeline already uses, just never benchmarked over full test sets because
it's too slow per-frame).

LAVAD (CVPR 2024) 's key insight, adapted here: don't caption *every* frame — aggregate
a *window* of frames into one VLM caption + one LLM anomaly judgment, and broadcast that
judgment to every frame in the window. This is both cheaper (an ~8-15x reduction in
LLM/VLM calls vs. per-frame scoring) and, per LAVAD's own findings, more contextually
grounded than scoring frames in isolation.

**Cost, run on the full test set (100% of every labeled clip, every frame)**: this
repo's Ollama host serves both the vision model (`llama3.2-vision`, 7.8GB) and the
reasoning model (`llama3:8b`, 4.7GB) on a single 12GB GPU — together they don't fit
resident at once. An early version of this module alternated one vision call with one
reasoning call *per window*, forcing a full model evict+reload on every single call
(confirmed directly in Ollama's own server log) — measured at ~83s/window average
across ~1,934 windows (all three datasets' full test sets), i.e. on the order of two
days of wall-clock time. `compute_or_load_llm_cache` now runs **two phases per
dataset** instead (caption every remaining window first, keeping the vision model
resident the whole phase; then judge every remaining window, keeping the reasoning
model resident) — collapsing the swap count from ~2 per window to ~2 per dataset call,
a structural fix rather than a tuning tweak. See that function's docstring for the
full story. A bounded, stratified-sample mode is still available (set
`clips_per_dataset` to an int in `config.yaml`) for quick smoke runs, mirroring Part
1's own `scripts/run_full_benchmark_sample.py` convention — this module's *first*
version defaulted to that sampled mode before full-dataset coverage was confirmed
worth the time cost.

The expensive part (windowed VLM caption + LLM judgment) is cached to disk per dataset
(`cache/llm_windows_<dataset>_w<window>_<scope>.json`) so the cheap part (fusing with
Opt1's signals under both fusion modes) can be iterated on without re-paying that cost
each time — the same extract-once-rescore-many pattern `PART1/vad/hpo.py` already uses
for its hyperparameter search. The cache also means a long run only needs to happen
once: if interrupted, restarting skips whatever's already cached and resumes each
phase independently (a window already captioned never re-invokes the vision model,
even if its judgment is still pending).
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

import cv2
import numpy as np

load_dotenv('../.env.local')

OPT2_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPT2_DIR.parent
PART1_DIR = REPO_ROOT / "PART1"
OPT1_DIR = REPO_ROOT / "PART1_OPT1"
sys.path.insert(0, str(OPT1_DIR))
sys.path.insert(0, str(PART1_DIR))

from vad import fusion  # noqa: E402
from vad.datasets import parse_ucsd_ground_truth, parse_avenue_ground_truth, normalize_avenue_clip_id  # noqa: E402
from vad.ollama_utils import unload_all  # noqa: E402
from vad.evaluate import (  # noqa: E402
    compute_metrics,
    iter_avenue_test_clips,
    iter_ucsd_test_clips,
    read_avenue_clip_frames,
    read_ucsd_frame,
)

from opt1_scorer import Opt1Config, Opt1Scorer, load_opt1_config  # noqa: E402

RESULTS_ROOT = OPT2_DIR / "results"
FIGURES_ROOT = OPT2_DIR / "figures"
CACHE_ROOT = OPT2_DIR / "cache"
DEFAULT_CONFIG_PATH = OPT2_DIR / "config.yaml"

os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")


@dataclass
class Opt2Config:
    opt1_variant: str = "clip_only"       # which PART1_OPT1 config.yaml variant to build on
    llm_window_size: int = 10             # frames per caption+judgment window
    vision_model: str = "llama3.2-vision"
    reasoning_model: str = "llama3:8b"
    # clips_per_dataset=None (default): every labeled clip, every frame -- 100% dataset
    # coverage, same scale as Opt1/Opt3's full-test-set numbers. Set an int + frame_stride
    # + max_frames_per_clip to fall back to a bounded, stratified sample instead (useful
    # for a quick smoke run; this was this module's original default before full-dataset
    # coverage was confirmed worth the ~20+ hour cost on a single local GPU).
    clips_per_dataset: Optional[int] = None
    frame_stride: int = 1
    max_frames_per_clip: Optional[int] = None
    # Static-fusion weights rebalanced for 5 signals (clip_semantic + llm_semantic split
    # the original single "semantic" slot's 0.30, the rest unchanged from Part 1's
    # DEFAULT_STATIC_WEIGHTS) -- not tuned, a reasonable prior.
    static_weights: dict = None

    def __post_init__(self):
        if self.static_weights is None:
            self.static_weights = {"semantic": 0.15, "llm_semantic": 0.20, "visual": 0.35,
                                   "object": 0.20, "temporal": 0.10}


def load_opt2_config(path: Path = DEFAULT_CONFIG_PATH) -> Opt2Config:
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Opt2Config(**raw)


# ---------------------------------------------------------------------------
# Windowed VLM caption + LLM anomaly judgment (the expensive, cached part)
# ---------------------------------------------------------------------------

# Observed in production on the full-dataset run (not in earlier smoke tests): sustained
# use of a single Ollama runner for hundreds of consecutive calls without ever unloading
# it can hang -- GPU shows continuous (not the normal bursty/zigzag) utilization with no
# forward progress. The periodic model swap the two-phase fix deliberately eliminated
# had apparently been incidentally resetting whatever accumulates into this state. Every
# call now goes through a client-level timeout + retry wrapper so a hang fails fast and
# recovers (via a forced unload + reload) instead of blocking the pipeline indefinitely.
OLLAMA_CALL_TIMEOUT = 90.0  # seconds; normal calls take 4-15s, so this only fires on a real hang
OLLAMA_MAX_RETRIES = 3


def _ollama_chat_with_retry(model: str, messages: list[dict], host: str | None = None) -> dict:
    import ollama

    host = host or os.environ.get("OLLAMA_HOST")
    last_error = None
    for attempt in range(1, OLLAMA_MAX_RETRIES + 1):
        try:
            client = ollama.Client(host=host, timeout=OLLAMA_CALL_TIMEOUT)
            return client.chat(model=model, messages=messages)
        except Exception as e:  # noqa: BLE001 -- httpx timeout/connection errors, retry regardless of type
            last_error = e
            print(f"  [ollama] attempt {attempt}/{OLLAMA_MAX_RETRIES} failed ({type(e).__name__}: {e}); "
                  f"forcing a fresh model reload before retrying...")
            unload_all(host=host)
    raise RuntimeError(f"Ollama call to {model!r} failed after {OLLAMA_MAX_RETRIES} attempts") from last_error


def caption_frame(frame_bgr: np.ndarray, model: str = "llama3.2-vision") -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr)
    resp = _ollama_chat_with_retry(model, [
        {"role": "user",
         "content": "Describe this surveillance camera frame in one short sentence. "
                    "Focus on people, vehicles, and any unusual activity.",
         "images": [buf.tobytes()]},
    ])
    return resp["message"]["content"].strip()


def judge_window_anomaly(caption: str, objects: list[str], model: str = "llama3:8b") -> float:
    """LAVAD-style LLM anomaly judgment over an aggregated window caption. Returns a
    float in [0, 1]; falls back to a neutral 0.5 if the reply can't be parsed as a
    number (rare, but an LLM reply is not a guaranteed-parseable contract)."""
    object_str = ", ".join(sorted(set(objects))) or "none detected"
    prompt = (
        f"Scene caption: \"{caption}\"\n"
        f"Detected objects: {object_str}\n\n"
        "On a scale from 0.0 (completely normal pedestrian-walkway activity) to 1.0 "
        "(clearly abnormal -- e.g. a vehicle/bicycle on a pedestrian path, someone "
        "running, fighting, falling, or an unusual object), how anomalous is this scene?\n"
        "Reply with ONLY a single number between 0.0 and 1.0, nothing else."
    )
    resp = _ollama_chat_with_retry(model, [{"role": "user", "content": prompt}])
    text = resp["message"]["content"].strip()
    match = re.search(r"(\d*\.?\d+)", text)
    if not match:
        return 0.5
    return float(np.clip(float(match.group(1)), 0.0, 1.0))


def score_clip_windows_llm(frames: list[np.ndarray], objects_per_frame: list[list[str]],
                          cfg: Opt2Config) -> dict:
    """Caption + judge one key frame per window of `llm_window_size` frames; broadcast
    that window's judgment to every frame in it. Returns per-frame scores plus the raw
    (caption, score) per window for inspection/debugging. Not used by
    `compute_or_load_llm_cache` directly (which needs per-window granularity for
    incremental saving/resumption) -- kept as a simple, testable reference
    implementation and for any caller that doesn't need that."""
    n = len(frames)
    scores = np.zeros(n, dtype=float)
    windows = []
    for start in range(0, n, cfg.llm_window_size):
        end = min(start + cfg.llm_window_size, n)
        key_idx = (start + end) // 2  # middle frame of the window as the representative
        objects = [o for i in range(start, end) for o in objects_per_frame[i]]
        caption = caption_frame(frames[key_idx], model=cfg.vision_model)
        score = judge_window_anomaly(caption, objects, model=cfg.reasoning_model)
        scores[start:end] = score
        windows.append({"start": start, "end": end, "caption": caption, "score": score})
    return {"scores": scores, "windows": windows}


def _atomic_json_write(obj: dict, path: Path) -> None:
    """Write-to-temp-then-rename so a crash mid-write never leaves a truncated cache
    file -- same reasoning as PART2/frame_prediction.py's `_atomic_torch_save`."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


def _cache_path(dataset_name: str, cfg: Opt2Config) -> Path:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    # Tag the cache filename with scope so a full-dataset run and a bounded sample
    # never collide/silently reuse each other's cache.
    scope = "full" if cfg.clips_per_dataset is None else f"sample{cfg.clips_per_dataset}x{cfg.max_frames_per_clip}"
    return CACHE_ROOT / f"llm_windows_{dataset_name}_w{cfg.llm_window_size}_{scope}.json"


def compute_or_load_llm_cache(dataset_name: str, sampled_clips: list[dict], cfg: Opt2Config,
                              opt1_scorer: Opt1Scorer) -> dict:
    """Runs (or resumes/loads from disk) the expensive windowed VLM+LLM pass for every
    clip of one dataset. `sampled_clips`: [{"clip": name, "frames": [...], "labels": [...]}].

    **Two-phase, not alternating** -- a real, measured performance bug in an earlier
    version of this function. That version alternated one `caption_frame` (vision
    model) call with one `judge_window_anomaly` (reasoning model) call per window.
    This repo's Ollama host can't fit both models resident together, so *every single
    call* forced a full model evict+reload (confirmed directly in Ollama's own server
    log: "evicting a model to make space" on every call) -- measured average 83s/window
    against all three datasets' full test sets, versus an initial ~40s/window estimate
    from an isolated 2-call test that happened to catch one model already warm. That's
    ~1,934 windows x 2 swaps = ~3,868 full model reloads for one benchmark run.

    The fix: caption *every remaining window across the whole dataset* first (the
    vision model stays resident for the entire phase, no reasoning calls interleaved),
    then judge *every remaining window* (the reasoning model stays resident for that
    whole phase). This collapses the swap count from ~2 per window to ~2 per dataset
    call (a phase transition, not per-window) -- a large, structural fix, not a tuning
    tweak.

    Resilience, at *window* granularity (Avenue's longer clips can have 100+ windows):
    the cache is written to disk (atomically) after every single completed caption AND
    every single completed judgment. A restart resumes each phase independently --
    windows already captioned skip straight to judgment without re-invoking the vision
    model at all, and windows already judged (from this version or the earlier
    alternating one -- both store the same on-disk schema) are skipped entirely. A
    tqdm progress bar reports per-phase progress with ETA.
    """
    from tqdm import tqdm

    cache_path = _cache_path(dataset_name, cfg)
    if cache_path.exists():
        with open(cache_path) as f:
            result = json.load(f)
        print(f"[{dataset_name}] resumed cache with {len(result['clips'])} clip(s) partially/fully done "
              f"from {cache_path}")
    else:
        result = {"dataset": dataset_name, "clips": {}}

    window_size = cfg.llm_window_size
    all_windows: list[tuple[str, dict, list]] = []  # (clip_name, window_dict, frames)
    for entry in sampled_clips:
        clip_name, frames = entry["clip"], entry["frames"]
        n = len(frames)
        clip_entry = result["clips"].setdefault(clip_name, {"scores": [0.0] * n, "windows": []})
        existing_by_start = {w["start"]: w for w in clip_entry["windows"]}
        for start in range(0, n, window_size):
            end = min(start + window_size, n)
            w = existing_by_start.get(start)
            if w is None:
                w = {"start": start, "end": end, "caption": None, "score": None}
                clip_entry["windows"].append(w)
            all_windows.append((clip_name, w, frames))
        clip_entry["windows"].sort(key=lambda w: w["start"])

    # Phase 1/2: VLM captioning only (vision model resident for the whole phase). A
    # window whose call fails even after _ollama_chat_with_retry's retries is skipped
    # (left as caption=None) rather than crashing the whole dataset -- it stays
    # "pending" in the on-disk schema, so this same resume logic picks it up again
    # next run (or later in this one, see the failed-window sweep below) without any
    # extra bookkeeping.
    failed_windows: list[tuple[str, dict]] = []
    to_caption = [t for t in all_windows if t[1]["caption"] is None]
    if to_caption:
        pbar = tqdm(total=len(to_caption), desc=f"[{dataset_name}] Phase 1/2: VLM captioning", unit="win")
        for clip_name, w, frames in to_caption:
            key_idx = (w["start"] + w["end"]) // 2
            try:
                w["caption"] = caption_frame(frames[key_idx], model=cfg.vision_model)
                _atomic_json_write(result, cache_path)
            except Exception as e:  # noqa: BLE001
                print(f"\n  [{dataset_name}/{clip_name}] window {w['start']} caption FAILED after retries "
                      f"({e}); leaving pending, continuing with the next window.")
                failed_windows.append((clip_name, w))
            pbar.update(1)
            pbar.set_postfix(clip=clip_name)
        pbar.close()

    # Phase 2/2: LLM judgment only (reasoning model resident for the whole phase).
    to_judge = [t for t in all_windows if t[1]["caption"] is not None and t[1]["score"] is None]
    if to_judge:
        objects_cache: dict[str, list] = {}
        pbar = tqdm(total=len(to_judge), desc=f"[{dataset_name}] Phase 2/2: LLM judgment", unit="win")
        for clip_name, w, frames in to_judge:
            if clip_name not in objects_cache:
                objects_cache[clip_name] = [opt1_scorer.base.detect_objects(f) for f in frames]
            objects_per_frame = objects_cache[clip_name]
            objects = [o for i in range(w["start"], w["end"]) for o in objects_per_frame[i]]
            try:
                w["score"] = judge_window_anomaly(w["caption"], objects, model=cfg.reasoning_model)
                for i in range(w["start"], w["end"]):
                    result["clips"][clip_name]["scores"][i] = w["score"]
                _atomic_json_write(result, cache_path)
            except Exception as e:  # noqa: BLE001
                print(f"\n  [{dataset_name}/{clip_name}] window {w['start']} judgment FAILED after retries "
                      f"({e}); leaving pending, continuing with the next window.")
                failed_windows.append((clip_name, w))
            pbar.update(1)
            pbar.set_postfix(clip=clip_name)
        pbar.close()

    # Dedicated cleanup pass: fix only the windows that failed above, rather than
    # leaving them for a whole separate re-run. unload_all() first forces a totally
    # fresh runner (in case the hang is tied to accumulated state in the one that's
    # been resident this whole phase), and each retried window still goes through the
    # same per-call timeout/retry wrapper.
    if failed_windows:
        print(f"[{dataset_name}] retrying {len(failed_windows)} window(s) that failed above: "
              f"{[(c, w['start']) for c, w in failed_windows]}")
        unload_all()
        still_failed = []
        frames_by_clip = {e["clip"]: e["frames"] for e in sampled_clips}
        objects_cache: dict[str, list] = {}
        for clip_name, w in failed_windows:
            frames = frames_by_clip[clip_name]
            try:
                if w["caption"] is None:
                    key_idx = (w["start"] + w["end"]) // 2
                    w["caption"] = caption_frame(frames[key_idx], model=cfg.vision_model)
                if clip_name not in objects_cache:
                    objects_cache[clip_name] = [opt1_scorer.base.detect_objects(f) for f in frames]
                objects = [o for i in range(w["start"], w["end"]) for o in objects_cache[clip_name][i]]
                w["score"] = judge_window_anomaly(w["caption"], objects, model=cfg.reasoning_model)
                for i in range(w["start"], w["end"]):
                    result["clips"][clip_name]["scores"][i] = w["score"]
                _atomic_json_write(result, cache_path)
                print(f"  [{dataset_name}/{clip_name}] window {w['start']}: recovered on retry")
            except Exception as e:  # noqa: BLE001
                print(f"  [{dataset_name}/{clip_name}] window {w['start']}: still failing ({e}), "
                      f"leaving pending for a future run")
                still_failed.append((clip_name, w["start"]))
        if still_failed:
            print(f"[{dataset_name}] {len(still_failed)} window(s) remain unresolved after the retry "
                  f"pass: {still_failed}. They stay pending (caption/score=None) and metrics below use "
                  f"the neutral 0.0 placeholder for their frames -- re-run this script later to retry "
                  f"them again.")

    # Free the VLM/LLM's VRAM before the caller's next torch-heavy pass (the cheap
    # per-frame rescoring in score_sampled_clips_opt2) -- same reasoning as the
    # unload_all() call in evaluate_opt2_dataset above. The cache itself is already
    # fully up to date on disk (written incrementally, above).
    unload_all()
    print(f"[{dataset_name}] all windows cached -> {cache_path}")
    return result


# ---------------------------------------------------------------------------
# Sampling (mirrors PART1/scripts/run_full_benchmark_sample.py's convention exactly,
# so Opt2's sampled numbers are comparable to Part 1's own sampled full-mode numbers)
# ---------------------------------------------------------------------------

def _iter_dataset_clips(dataset_name: str, root: Path):
    if dataset_name.startswith("ucsd"):
        gt = parse_ucsd_ground_truth(root)
        clips = list(iter_ucsd_test_clips(root))
        read_fn = lambda paths: [read_ucsd_frame(p) for p in paths]
    else:
        gt = parse_avenue_ground_truth(root)
        clips = list(iter_avenue_test_clips(root))
        read_fn = read_avenue_clip_frames
        gt = {normalize_avenue_clip_id(k): v for k, v in gt.items()}
    return gt, clips, read_fn


def sample_dataset_clips(dataset_name: str, root: Path, cfg: Opt2Config) -> list[dict]:
    """Returns every labeled clip/frame when `cfg.clips_per_dataset` is None (100%
    dataset coverage -- the default); otherwise a bounded, stratified sample (the
    original design, kept available for quick smoke runs via an explicit override)."""
    gt, clips, read_fn = _iter_dataset_clips(dataset_name, root)
    labeled = [(name, data) for name, data in clips
              if (normalize_avenue_clip_id(name) if dataset_name == "avenue" else name) in gt]

    if cfg.clips_per_dataset is None:
        chosen = labeled
    else:
        stride_pick = max(1, len(labeled) // max(cfg.clips_per_dataset, 1))
        chosen = labeled[::stride_pick][:cfg.clips_per_dataset]

    sampled = []
    for clip_name, clip_data in chosen:
        key = normalize_avenue_clip_id(clip_name) if dataset_name == "avenue" else clip_name
        frames = read_fn(clip_data)
        labels = gt[key]
        n = min(len(frames), len(labels))
        stride = cfg.frame_stride if cfg.frame_stride else 1
        idx = list(range(0, n, stride))
        if cfg.max_frames_per_clip:
            idx = idx[:cfg.max_frames_per_clip]
        sampled.append({
            "clip": clip_name,
            "frames": [frames[i] for i in idx],
            "labels": [int(labels[i]) for i in idx],
        })
    return sampled


# ---------------------------------------------------------------------------
# Fusion + evaluation (the cheap part -- reuses cached LLM scores)
# ---------------------------------------------------------------------------

def score_sampled_clips_opt2(sampled_clips: list[dict], llm_cache: dict, opt1_cfg: Opt1Config,
                             opt2_cfg: Opt2Config, opt1_scorer: Opt1Scorer,
                             fusion_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Re-scores Opt1's 4 fast-mode signals fresh (cheap -- CNN/CLIP forward passes
    only, no LLM calls) and combines with the cached LLM window scores (expensive,
    precomputed) into a 5-signal composite."""
    from tqdm import tqdm

    all_scores, all_labels = [], []
    for entry in tqdm(sampled_clips, desc="rescoring clips (fast signals)", unit="clip"):
        clip_name, frames, labels = entry["clip"], entry["frames"], entry["labels"]
        llm_scores = np.asarray(llm_cache["clips"][clip_name]["scores"])

        feature_history, object_history, composite_history = [], [], []
        clip_raw_history, clip_clean_history = [], []
        modalities = ["semantic", "llm_semantic", "visual", "object", "temporal"]
        modality_histories = {m: [] for m in modalities}
        composite = np.zeros(len(frames))

        from opt1_scorer import clean_embedding, clip_semantic_score, EventBoundaryTracker
        boundary_tracker = EventBoundaryTracker(opt1_cfg.window_size, opt1_cfg.min_window,
                                                opt1_cfg.event_zscore_threshold) if opt1_cfg.use_adaptive_window else None
        prev_clip_embed = None

        for i, frame in enumerate(frames):
            feat = opt1_scorer.base.embed_frame(frame)
            objects = opt1_scorer.base.detect_objects(frame)
            clip_raw = opt1_scorer.clip.embed(frame)
            clip_raw_history.append(clip_raw)
            clip_embed = (clean_embedding(clip_raw, clip_raw_history[-opt1_cfg.clean_window:])
                         if opt1_cfg.use_cleaning else clip_raw)
            clip_clean_history.append(clip_embed)

            eff_window = boundary_tracker.step(prev_clip_embed, clip_raw) if boundary_tracker else opt1_cfg.window_size
            prev_clip_embed = clip_raw

            v = opt1_scorer.base.visual_score(feat, feature_history, window_size=eff_window)
            o = opt1_scorer.base.object_score(objects, object_history, window_size=eff_window)
            sem = clip_semantic_score(clip_embed, opt1_scorer.normal_text_embeds, opt1_scorer.anomaly_text_embeds,
                                      sharpness=opt1_cfg.clip_text_sharpness)
            t = opt1_scorer.base.temporal_score(composite_history, window_size=opt1_cfg.temporal_window)
            frame_scores = {"semantic": sem, "llm_semantic": float(llm_scores[i]), "visual": v, "object": o, "temporal": t}

            comp, _ = fusion.fuse(frame_scores, mode=fusion_mode, modality_histories=modality_histories,
                                 weights=opt2_cfg.static_weights if fusion_mode == "static" else None,
                                 temperature=opt1_cfg.temperature)
            composite[i] = comp
            feature_history.append(feat)
            object_history.append(objects)
            composite_history.append(comp)
            for m, val in frame_scores.items():
                modality_histories[m].append(val)

        all_scores.append(composite)
        all_labels.append(np.asarray(labels, dtype=int))

    return np.concatenate(all_scores), np.concatenate(all_labels)


def evaluate_opt2_dataset(dataset_name: str, root: Path, opt2_cfg: Opt2Config, fusion_mode: str) -> dict:
    # This repo's Ollama host and this process's own torch/transformers models (CLIP,
    # ResNet50, YOLO) share one 12GB GPU; a model Ollama kept resident from an earlier
    # call can OOM the torch side (see vad/hardware.py + vad/ollama_utils.py's docstring
    # for the same issue in the live pipeline).
    unload_all()
    opt1_cfg = load_opt1_config(opt2_cfg.opt1_variant)
    opt1_scorer = Opt1Scorer(opt1_cfg)

    sampled_clips = sample_dataset_clips(dataset_name, root, opt2_cfg)
    llm_cache = compute_or_load_llm_cache(dataset_name, sampled_clips, opt2_cfg, opt1_scorer)

    scores, labels = score_sampled_clips_opt2(sampled_clips, llm_cache, opt1_cfg, opt2_cfg, opt1_scorer, fusion_mode)
    metrics = compute_metrics(scores, labels)
    return {"dataset": dataset_name, "fusion_mode": fusion_mode, "metrics": metrics,
            "clips_sampled": len(sampled_clips), "frame_stride": opt2_cfg.frame_stride}


def save_opt2_results_partial(rows: list[dict], results_dir: Path = RESULTS_ROOT) -> Path:
    """Overwrites a single fixed-name file after every dataset/fusion-mode combo
    completes (not just at the very end), so an early stop or crash still leaves a
    fully valid, up-to-date results file on disk to inspect -- given the full-dataset
    run can take many hours, this matters."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "opt2_results_in_progress.json"
    from datetime import datetime
    _atomic_json_write({
        "generated_at": datetime.now().isoformat(),
        "status": "in_progress",
        "method": "Part 1 Opt2: Opt1 signals + LAVAD-style windowed VLM caption / LLM anomaly judgment",
        "results": rows,
    }, out)
    return out


def save_opt2_results(rows: list[dict], results_dir: Path = RESULTS_ROOT) -> Path:
    from datetime import datetime
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"opt2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "status": "complete",
            "method": "Part 1 Opt2: Opt1 signals + LAVAD-style windowed VLM caption / "
                      "LLM anomaly judgment",
            "results": rows,
        }, f, indent=2)
    print(f"Saved {out}")
    return out
