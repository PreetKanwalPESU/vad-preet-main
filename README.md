# VAD-PREET — Video Anomaly Detection

Two-part video anomaly detection project, benchmarked end-to-end on **UCSD Ped1/Ped2**
and **CUHK Avenue** with frame-level AUC/EER against each dataset's shipped ground truth.
Part 1 is the zero-training track (baseline + three incremental optimizations, Opt1-3);
Part 2 is the trained track.

```
VAD-PREET/
├── PART1/       Zero-training multi-modal pipeline (YOLO + ResNet50 + LLaVA/Ollama,
│                adaptive attention fusion, LLM context re-validation, HPO, full
│                figure gallery). See PART1/README.md and PART1/METHODOLOGY.md.
├── PART1\\\\\\\_OPT1/  + CLIP zero-shot semantic signal (closes fast mode's biggest gap).
├── PART1\\\\\\\_OPT2/  + LAVAD-style windowed VLM caption / LLM judgment (sampled).
├── PART1\\\\\\\_OPT3/  + Mahalanobis-refined CLIP alignment (fixed Train-split reference).
├── PART2/       Trained future-frame prediction (U-Net, Liu et al. CVPR'18 simplified):
│                train on each dataset's normal-only Train split, flag poorly-predicted
│                frames at test time. See PART2/VAD\\\\\\\_training\\\\\\\_workbook.ipynb.
```

## Part 1 — zero-training multi-modal pipeline

Watches a video frame by frame and scores anomalies **relative to the clip's own rolling
history** using four signals (semantic caption embedding, ResNet50 visual features, YOLO
object distribution, temporal volatility), fused either statically or with novel adaptive
attention fusion, with optional per-incident LLM context re-validation.

* Entry points: `PART1/VAD\\\\\\\_setup\\\\\\\_workbook.ipynb` (local), `PART1/Colab\\\\\\\_Runner.ipynb` (Colab)
* Full methodology, ablations, and honest results: `PART1/METHODOLOGY.md`,
`PART1/results/RESULTS.md`
* Best-known fast-mode result per dataset (full test sets, best fusion mode/config from
`PART1/results/RESULTS.md`'s own ablation grid — Ped1/Ped2: adaptive fusion,
HPO-tuned; Avenue: static fusion, v1 baseline): mean AUC **0.567** (Ped1 0.620, Ped2
0.531, Avenue 0.550) — zero training, general-scene, explainable. (`METHODOLOGY.md`
section 12 separately reports **0.550** as the mean under one single fusion
config applied uniformly across all three datasets — a stricter, different
comparison than this per-dataset best-of-grid number.)

### Opt1 / Opt2 / Opt3 — incremental zero-shot optimizations

Three follow-on rounds, each building on the last, targeting fast mode's biggest
diagnosed weakness (no semantic signal at all — the real one needs a live LLaVA/Ollama
call and is too slow for full test sets). Ideas drawn from three 2024-2026 training-free
VAD papers (`docs/`): **AnyAnomaly** (WACV 2026), **LAVAD** (CVPR 2024), and
**"Geometry-Aware Semantic Reasoning"/MM-VAD** (2026, the highest zero-shot Ped2 AUC
found in this research, 98.81%).

|Tier|What it adds|Ped1|Ped2|Avenue|Mean|
|-|-|-|-|-|-|
|**Baseline** (Part 1, full test sets)|—|0.620|0.531|0.550|0.567|
|**Opt1** (full test sets)|CLIP zero-shot text-image semantic signal|0.538|**0.702**|0.632|0.624|
|**Opt2** (*sampled* — see below)|+ windowed VLM caption / LLM judgment|0.688|0.806|0.651|0.715|
|**Opt3** (full test sets)|+ Mahalanobis-refined CLIP alignment|**0.636**|**0.722**|0.600|**0.653**|

(All static fusion — the standout fusion mode across every Opt tier; see each tier's own
results for why adaptive fusion, tuned around the original 3-signal setup, doesn't
clearly benefit from these new, largely history-independent signals.)

* **Opt1** (`PART1\\\\\\\_OPT1/`): fills fast mode's semantic-signal gap with a CLIP zero-shot
text-image anomaly-alignment score. A first attempt (image-to-image similarity vs.
rolling history, mirroring the caption-based formula) failed — same-camera frames are
always >99% similar, so it had almost no dynamic range. Comparing against a small bank
of normal/anomaly text prompts instead was the real fix (+43 AUC points on Ped2,
+8 on Avenue, vs. baseline).
* **Opt2** (`PART1\\\\\\\_OPT2/`, **sampled, not full-test-set**): adds an actual VLM caption +
LLM anomaly judgment, aggregated per window of frames (LAVAD-style) rather than
scored per-frame. This repo's Ollama host can't fit both the vision model and the
reasoning model resident in 12GB at once, so each window costs \~40s — cheap enough for
a bounded, stratified sample (mirrors `PART1/scripts/run\\\\\\\_full\\\\\\\_benchmark\\\\\\\_sample.py`'s
own sampling convention) but not thousands of frames per dataset. Its numbers are on a
different sample scale from the other rows, so treat the comparison as directional.
* **Opt3** (`PART1\\\\\\\_OPT3/`, full test sets): refines Opt1's single-scalar CLIP gap into a
proper Mahalanobis distance over the full per-prompt similarity profile, measured
against a **fixed reference built once from Train-split frames** (not each clip's own
streaming history — an earlier version that used per-clip history was a real, tested
design bug: it reintroduces the exact history-relative cold-start assumption Opt1 was
built to avoid, and collapsed one clip's AUC from 0.77 to 0.35). Also implements
MM-VAD's per-clip test-time score calibration — tested, found to measurably **hurt**
Ped1/Ped2 (kept off by default) but **help** Avenue, an honestly-flagged, unresolved
nuance rather than a cherry-picked number.

Each `PART1\\\\\\\_OPT\\\\\\\*/` folder is self-contained, mirroring Part 1/Part 2's own structure:
a scorer module, `visualize.py` (figure gallery reusing `PART1/vad/visualize.py`),
`config.yaml`, `run\\\\\\\_all.py` (CLI), a workbook notebook, a `Colab\\\\\\\_Runner.ipynb`, and its
own `results/`/`figures/`.

## Part 2 — trained future-frame prediction

The natural next stage: one **U-Net** per dataset (\~7.7M params, 4 grayscale frames →
predict the 5th) trained only on the normal Train split with intensity + gradient losses
(the GAN/FlowNet extras of the original paper are dropped to fit 12GB VRAM / a Colab T4).
At test time, low prediction PSNR = anomaly; scores are min-max normalized per clip and
evaluated with **the same ground-truth parsers and metric code as Part 1**
(`PART1/vad/datasets.py`, `PART1/vad/evaluate.py`), so the two parts are directly
comparable.

* Entry points: `PART2/VAD\\\\\\\_training\\\\\\\_workbook.ipynb` (local, interactive),
`PART2/Colab\\\\\\\_Runner.ipynb` (Colab, mirrors `PART1/Colab\\\\\\\_Runner.ipynb`), or
`PART2/train\\\\\\\_all.py` (CLI, for unattended/`nohup` runs)
* Core code: `PART2/frame\\\\\\\_prediction.py` (train/eval), `PART2/visualize.py` (figure gallery)
* Checkpoints/results/figures land in `PART2/checkpoints|results|figures/`
* **Resilient to interruption:** checkpoints save after every epoch, plus a rolling
save every 200 steps *within* the current epoch (both written atomically), so a
crash/power-loss/Colab-recycle loses at most a few minutes — re-running any entry
point resumes automatically. See the notebook's intro cell for details.
* **Explainability:** a full per-dataset figure gallery (training curves, anomaly-score
timeline, prediction-vs-actual-vs-error-map, score distribution, ROC curves) mirroring
Part 1's gallery convention, generated via `PART2/visualize.py`.

## Quick start

```bash
pip install -r requirements.txt

# Part 1: zero-training benchmark (fast mode, full test sets)
cd PART1
python scripts/download\\\\\\\_datasets.py --which ucsd\\\\\\\_ped1 ucsd\\\\\\\_ped2 avenue
python scripts/run\\\\\\\_benchmark.py --mode fast --which ucsd\\\\\\\_ped1 ucsd\\\\\\\_ped2 avenue

# Part 1 Opt1 / Opt2 / Opt3: incremental zero-shot optimizations
cd ../PART1\\\\\\\_OPT1 \\\\\\\&\\\\\\\& python run\\\\\\\_all.py   # CLIP semantic signal, full test sets
cd ../PART1\\\\\\\_OPT2 \\\\\\\&\\\\\\\& python run\\\\\\\_all.py   # + windowed VLM/LLM judgment, sampled (needs Ollama)
cd ../PART1\\\\\\\_OPT3 \\\\\\\&\\\\\\\& python run\\\\\\\_all.py   # + Mahalanobis-refined alignment, full test sets

# Part 2: train + evaluate + visualize the frame-prediction models
cd ../PART2 \\\\\\\&\\\\\\\& python train\\\\\\\_all.py
# or open any VAD\\\\\\\_\\\\\\\*\\\\\\\_workbook.ipynb / Colab\\\\\\\_Runner.ipynb and run top-to-bottom
```

All parts share `data/` at the repo root; datasets download automatically (official
host → Kaggle mirror fallback → manual instructions).

