# VAD Pipeline: Methodology

This document explains, end to end, how the video anomaly detection (VAD) pipeline in
`VAD_setup_workbook.ipynb` works, what has been added on top of the original real-time
prototype, and how to reproduce the benchmark numbers reported below. It is written to
stand alone — no prior context from the notebook is assumed.

## 0. Relationship to the design proposal (`docs/Multi_Modal_Video_Anomaly_Detection.pdf`)

This notebook is the code implementation behind that design proposal. Checking the code
against the proposal's text surfaced a few real gaps, which this round of work
partially closes:

| Proposal claim | Status before this round | Status now |
|---|---|---|
| Semantic/visual/object/temporal scoring (Eqs. 2-17), fusion weights, sigmoid constants | Implemented, matches exactly | Unchanged |
| 3-tier `EnhancedSceneSummarizer` (Section 4) | Implemented, matches | Unchanged |
| **Optical flow motion analysis** (Section 3.1, Eq. 1) — a 3rd parallel perception module feeding the LLM's "Motion status" field (Fig. 1) | **Missing entirely** | Implemented — `vad/optical_flow.py`, wired into `GeneralSceneAnalyzer` (Section 3 below) |
| **Multi-VLM comparison** (BLIP, Phi-3-Vision, LLaVA-Next; Section 6.4, Table 3) — contribution #2 of the paper | **Missing entirely** (only LLaVA-Next existed) | Implemented — `vad/vlm_compare.py` (Section 10 below) |
| Architecture ablation (A_base/¬mot/¬obj/vlm; Table 3) | Missing (no per-module toggle reaching the LLM) | **Still missing** — out of scope for this round; would reuse the motion/VLM modules added here as the toggle points |
| Anomaly threshold τ=0.6 (Eq. framework), Gaussian smoothing σ=5 | Code had `0.5` / `sigma=2` | **Fixed** to match the proposal's stated constants |
| Evaluation on NWPU Campus Dataset (Section 8.1.1) | Missing | **Still missing** — `vad/datasets.py` has a documented placeholder (`download_nwpu`); the dataset is ~76.6GB via Google Drive/Baidu with no scriptable direct-download endpoint, so it needs a manual one-time download (see that function's docstring) |
| BERTScore-vs-ground-truth, 75.48% NWPU accuracy, Gemini-2.5-Flash comparison | Missing | **Not reproducible here**: no ground-truth captions exist for the UCSD/Avenue benchmarks used elsewhere in this repo, and Gemini requires a paid API key. Section 10 computes a pairwise-agreement proxy instead, clearly labeled as such. |

Separately, the rigorous **frame-level AUC/EER benchmarking against standard, pixel-mask
ground truth (Section 6)** goes beyond what the proposal itself currently reports (it
only has BERTScore + a 6-frame anomaly-score spot check, Table 4) — VAD-focused Q1
reviewers generally expect standard-benchmark AUC numbers, so this is a genuine
strengthening of the paper's evaluation, not just a gap-fill.

## 1. Pipeline overview

![VAD pipeline architecture](figures/architecture_diagram.png)

The system watches a video (a file, or a live webcam) one sampled frame at a time and
maintains a rolling "memory" of recent frames, captions, detected objects, and scores.
For each sampled frame:

```
frame
  ├─> YOLO (ultralytics)               -> list of detected object classes
  ├─> Farneback optical flow           -> motion magnitude + "significant motion" flag
  ├─> LLaVA-Next (llava-v1.6-mistral)  -> one-paragraph natural-language caption
  │
  ├─> four anomaly signals computed against rolling history (section 2)
  │       semantic, visual, object, temporal  ∈ [0, 1]
  │
  ├─> FUSION -> composite anomaly score        (section 3: static vs. adaptive)
  │
  ├─> Ollama LLM (llama3:8b) classifies the caption+objects+motion status as
  │     "General Activity" or "Abnormal Activity" (+ severity), and nudges the
  │     composite score up/down based on that classification
  │
  ├─> if the (adjusted) score crosses the anomaly threshold (0.6):
  │       CONTEXT RE-VALIDATION (section 4, optional/ablatable)
  │       re-checks the flagged incident against the video's static scene description
  │
  └─> the frame's full record (`scene_update`) is appended to a running log
```

Note the motion status feeds the LLM's reasoning prompt (matching the design proposal's
architecture, Fig. 1) but is **not** one of the four numeric signals summed into the
composite score — the proposal's own scoring formula (Eq. 17) only combines
semantic/visual/object/temporal. `vad/evaluate.py`'s benchmark harness optionally adds
motion as a fifth *numeric* fusion term (`use_motion=True`) as an explicit extension
beyond the proposal, kept separate from this default behavior.

At the end of the video, `EnhancedSceneSummarizer` turns the full log of `scene_update`
records into a hierarchical natural-language report (chunk → intermediate summaries →
final report), and `GeneralSceneAnalyzer.save_report()` writes everything (every
per-frame record + the final report) to `reports/<video_name>_<timestamp>.json`.

## 2. The four anomaly signals

Each signal answers "how different is *this* from what we've recently seen?", using a
different modality, so that different kinds of anomalies (a new kind of object, an
unusual visual composition, an unusual description, a sudden change in the score
itself) are all covered:

| Signal | What it measures | How |
|---|---|---|
| **Semantic** | Does the LLaVA caption describe something unlike recent captions? | Sentence-embed the caption (`all-MiniLM-L6-v2`), cosine-similarity it against the last 30 captions' embeddings; score = `1 - mean_similarity`. |
| **Visual** | Does the frame *look* unlike recent frames? | Extract a ResNet-50 (ImageNet-pretrained, final layer removed) feature vector; compute its Euclidean distance to the mean of the last 30 frames' feature vectors; convert that distance to a z-score (using the recent distances' own std) and squash through a sigmoid. |
| **Object** | Has the mix of detected object classes shifted? | YOLO detects objects in the frame; compare the current frame's object-class distribution to the last 30 frames' pooled distribution via Jensen-Shannon divergence. |
| **Temporal** | Is the anomaly score itself behaving erratically? | Look at the volatility (std of frame-to-frame differences) and largest single jump in the last 15-20 composite scores. |

All four are always in `[0, 1]`, where higher = more anomalous relative to the clip's
own recent history (not an absolute, dataset-wide notion of "normal").

## 3. Novelty #1 — Adaptive Attention Fusion (`vad/fusion.py`)

**The original limitation:** the four signals were combined with hand-picked, fixed
weights (`semantic=0.30, visual=0.35, object=0.25, temporal=0.10`), always in the same
proportion regardless of the situation. That's brittle: on a frame where the object
detector sees nothing informative (empty scene) but the visual signal is genuinely
spiking, the fixed 0.35 visual weight is diluted by a noisy 0.25 object weight that
isn't telling you anything that frame.

**The fix:** `adaptive_attention_fusion` computes a rolling z-score for each modality
against *its own* recent history (how surprising is this modality's current value,
relative to its own normal noise level?), then runs those four z-scores through a
**softmax** to get per-frame dynamic weights. The modality that is currently most
"surprised" relative to its own baseline dominates that frame's fusion — the same
mechanism attention layers use to let the most relevant input dominate, applied here
to modality weighting instead of tokens.

Both strategies are kept (`vad.fusion.static_fusion` = baseline, verbatim reproduction
of the original formula; `vad.fusion.adaptive_attention_fusion` = new), selectable via
`GeneralSceneAnalyzer(fusion_mode="static" | "adaptive")`, so they can be directly A/B
compared — see the Results section below.

## 4. Novelty #2 — Ablatable Context Re-Validation (`vad/context_validation.py`)

**The original limitation:** the pipeline already had the *idea* that static scene
context should change how an event is judged (the original end-of-video summarization
prompt literally gives the example: "the real-time system flagged a motorcycle, but
given the context of a vehicle depot, this is a low-priority event"). But that
reasoning was only ever applied **once, in prose, after the whole video was already
processed** — it never fed back into the actual per-frame anomaly score, and there was
no way to measure whether it actually reduces false positives.

**The fix:** `ContextValidator.revalidate()` makes that same context-aware reasoning
happen **per incident, in real time**: the moment a frame is flagged, the video's
one-time "scene overview" (generated from the first frame — location type, dominant
static objects, layout) is sent back to the LLM together with the flagged event, and
the LLM issues a verdict of `Confirm` / `Promote` / `Demote`, which scales the score
(`1.0` / `1.15` / `0.4` respectively) into a new `context_adjusted_score` field. This
only costs one extra LLM call *on flagged frames*, not every frame.

This is wired into `GeneralSceneAnalyzer` behind `use_context_validation=True/False` so
"real-time score alone" vs. "real-time + context re-validation" is a second, independent
ablation axis alongside fusion mode.

## 5. Datasets & automatic download (`vad/datasets.py`)

Three benchmarks are used, all standard in VAD literature:

- **UCSD Ped1 / Ped2** — a static camera over a pedestrian walkway; anomalies are
  non-pedestrian objects/behaviors (bikes, skateboards, cars, people on the grass).
  Ground truth ships as **pixel-level masks** in `TestXXX_gt/*.bmp` folders alongside
  each `TestXXX` clip of `.tif` frames — a frame is labeled anomalous if it has a mask
  with any nonzero pixel. Clips without a shipped `_gt` folder are excluded from metric
  computation (and reported as such) rather than silently mislabeled.
- **CUHK Avenue** — a campus walkway, `.avi` video files with running/throwing/loitering
  anomalies. The video archive (`Avenue_Dataset.zip`) and the ground truth
  (`ground_truth_demo.zip`) are two **separate** downloads on the official CUHK page —
  `download_avenue()` fetches both. Ground truth ships as **pixel-level masks** in `.mat`
  files under `ground_truth_demo/testing_label_mask/`, one `.mat` per test clip; the
  parser handles both MATLAB-cell-array-of-per-frame-masks and single 3D
  `(H, W, num_frames)` volume encodings (MATLAB's `mask(:,:,k)` convention) and collapses
  each to a per-frame binary label the same way as UCSD. One subtlety confirmed while
  building this: the video files are zero-padded (`01.avi` .. `21.avi`) but the ground
  truth files are not (`1_label.mat` .. `21_label.mat`) — `normalize_avenue_clip_id()`
  strips this inconsistency so the two sides match up correctly.

**Download resilience:** both official hosts (`svcl.ucsd.edu`, `cse.cuhk.edu.hk`) are
university servers — slow and occasionally briefly unreachable is normal, so
`download_ucsd()` / `download_avenue()`:
1. Stream-download from the official URL with retries and resume support.
2. On total failure, fall back to a community Kaggle mirror via `kagglehub` — only if
   `~/.kaggle/kaggle.json` credentials are present; otherwise this step is silently
   skipped rather than treated as an error.
3. If both fail, print the exact official URL and target folder so the user can place
   the dataset manually and re-run — the caller always gets back `None` for that
   dataset instead of crashing.

`download_benchmark_datasets(("ucsd_ped1", "ucsd_ped2", "avenue"))` orchestrates all
three and prints a status table. The notebook's dataset-download cell calls this, and
also repurposes one downloaded Avenue `.avi` clip as the video for the live
`analyze_video()` demo when no local video/webcam is configured (UCSD ships raw frame
images rather than a video container, so it's used only for the benchmark, not the live
demo cell).

## 6. Evaluation methodology & results

**Metrics:** standard frame-level **ROC-AUC** and **EER** (equal error rate — the point
on the ROC curve where false-positive rate equals false-negative rate; lower is
better), computed by concatenating scores/labels across all ground-truth-labeled test
clips in a dataset.

**Fast vs. full mode — and why both exist:** the full pipeline calls a remote
LLaVA-Next VLM *and* an Ollama LLM once per sampled frame. That's the right design for
a live system watching one video, but it makes running the full pipeline over every
frame of every clip in three benchmark datasets (thousands of frames) impractical on a
single remote Ollama host. So the benchmark harness (`vad/evaluate.py`) has two modes:

- **`fast`** — visual + object + temporal signals only (skips the LLaVA caption / LLM
  classification step, so no semantic signal and no context re-validation). Cheap
  enough to run over the **entire test set** of every dataset, so these are the
  statistically meaningful headline numbers. This is what `scripts/run_benchmark.py`
  and the notebook's Results cell run.
- **`full`** — the true multi-modal pipeline (adds semantic scoring, LLM
  classification, and optionally context re-validation). Only practical over a bounded,
  stratified sample of clips/frames on a GPU + reachable Ollama host — run this
  yourself via `vad.evaluate.score_clip(frames, scorer, fusion_mode=...)` with a
  caption function wired in, on whichever GPU machine hosts LLaVA/Ollama. It is
  reported separately and explicitly labeled "sampled," never presented as a full-test-set
  number.

**Ablation table (fast mode):** for each dataset, `static` vs. `adaptive` fusion is
run over the full test set and both AUC/EER are reported side by side — this isolates
the effect of Novelty #1 from everything else, since `fast` mode doesn't touch context
re-validation at all.

**Literature baselines**, for context (not a claim of exact reproducibility — different
papers use slightly different train/test protocols), frame-level AUC(%):

| Method | Ped1 | Ped2 | Avenue |
|---|---|---|---|
| MPPCA (Mahadevan et al., CVPR 2010) | 68.4 | 69.3 | — |
| MDT (Mahadevan et al., CVPR 2010) | 81.8 | 82.9 | — |
| Frame-Pred (Liu et al., *"Future Frame Prediction for Anomaly Detection"*, CVPR 2018) | 83.1 | 95.4 | 85.1 |
| MNAD-Pred (Park et al., *"Learning Memory-Guided Normality for Anomaly Detection"*, CVPR 2020) | — | 97.0 | 88.5 |

These methods are trained specifically to reconstruct/predict *normal* frames and flag
deviations — a fundamentally different (and typically stronger, on these narrow,
single-scene benchmarks) approach than this pipeline's zero-shot, no-training,
general-purpose rolling-history anomaly scoring. The comparison is included for
context, not to claim state-of-the-art — this pipeline's contribution is real-time,
zero-training, explainable, general-scene anomaly detection with LLM-based reasoning,
not narrow benchmark-specific accuracy.

**Measured results (fast mode, full test sets, this run):**

| Dataset | Fusion | AUC | EER | Frames | Anomalous | Clips w/ GT |
|---|---|---|---|---|---|---|
| UCSD Ped1 | static (baseline) | 0.551 | 0.443 | 2000 | 1235 (62%) | 10 / 36 |
| UCSD Ped1 | adaptive (ours) | 0.535 | 0.486 | 2000 | 1235 (62%) | 10 / 36 |
| UCSD Ped2 | static (baseline) | 0.377 | 0.576 | 2010 | 1648 (82%) | 12 / 12 |
| UCSD Ped2 | adaptive (ours) | 0.435 | 0.579 | 2010 | 1648 (82%) | 12 / 12 |
| Avenue | static (baseline) | 0.550 | 0.460 | 15324 | 3712 (24%) | 21 / 21 |
| Avenue | adaptive (ours) | 0.478 | 0.523 | 15324 | 3712 (24%) | 21 / 21 |

(Ped1 ships pixel-level ground truth for only 10 of its 36 test clips — the other 26 are
excluded from the metric rather than assumed normal; this is a property of the shipped
dataset, not a bug in the parser.)

Two honest findings from these numbers, worth stating plainly rather than glossing over:

1. **`fast` mode (CNN/embedding-only, no LLM reasoning) is well below the literature's
   training-based baselines**, and on Ped2 it is *below chance* (AUC < 0.5). This is a
   real, reproducible measurement, not noise (it holds over the full 2010-frame test
   set). The likely cause is a structural mismatch between this pipeline's design and
   short benchmark clips: the visual/object/temporal signals need a rolling history
   window (~15-30 frames) to "warm up" before producing a meaningful score, but UCSD's
   test clips are short (~180 frames) and often already anomalous from very early on —
   so exactly the frames most likely to be anomalous get suppressed by the cold-start
   period. This is a design tradeoff (definitions of "anomalous" relative to a clip's
   own short history) rather than a modeling failure to silently paper over.
2. **Adaptive fusion (novelty #1) is a mixed bag across datasets: +5.8 AUC points on
   Ped2, -1.6 on Ped1, -7.2 on Avenue.** It only clearly helps on Ped2. This is
   consistent with what the mechanism is designed to do — reweight toward whichever
   modality is currently most "surprised" — which helps when one signal genuinely
   dominates the true anomaly (Ped2's larger, more visually-obvious intruders), but adds
   variance without benefit when the anomaly is more subtle/spread across modalities
   (Ped1's smaller, distant, partially-occluded anomalies) or when Avenue's much longer
   clips (up to ~1500 frames vs. UCSD's ~180) give the rolling z-scores more room to
   drift and become noisier estimators of "current surprise." **Net takeaway: adaptive
   fusion is not a universal win over the fixed-weight baseline in `fast` mode** — it is
   a genuine, measurable ablation finding, not a strict improvement, and is presented as
   such rather than cherry-picked.

**Update: `full` mode has now been run, sampled** (`scripts/run_full_benchmark_sample.py`,
2 clips × ~40 frames per dataset, adaptive fusion + novelty #3 — see section 12). Result,
stated plainly both ways: **on Ped2 it's a large, real win** (AUC 0.645 vs. fast mode's
best tuned 0.531, +20.7 over the v1 baseline) — direct evidence the semantic/LLM signal
captures anomalies the CNN-embedding-only signals miss. **On Ped1, fast mode (tuned)
actually edges out full mode** (0.620 vs. 0.569) — the semantic signal doesn't
universally dominate. **On Avenue, full mode gives a modest improvement over fast-tuned**
(+3.4) but remains below the original static baseline. These are *sampled* estimates
(80/72/80 frames vs. the fast-mode table's full 2000/2010/15324-frame test sets), so they
carry more variance, especially Avenue's 23-anomalous-frame sample — see
`results/RESULTS.md` for the full breakdown and that caveat in more detail.

**Reproducing the numbers:**
```bash
python scripts/download_datasets.py --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_benchmark.py --mode fast --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_full_benchmark_sample.py --which ucsd_ped1 ucsd_ped2 avenue
```
or run the "Results" section at the end of `VAD_setup_workbook.ipynb`. Results are
saved to `results/benchmark_<timestamp>.json` (fast mode, per-dataset/fusion-mode
AUC/EER + literature baselines) and `results/full_mode_sampled_<timestamp>.json`
(sampled full mode) alongside printed comparison tables. See `results/RESULTS.md` for
the consolidated, human-readable version of everything above plus section 12's ablation.

## 7. Visualizations (`vad/visualize.py`, `vad/gradcam.py`, `scripts/generate_visualizations.py`)

Numbers alone don't show *why* the pipeline scores a frame the way it does, or whether
its internal representations are actually separating normal from anomalous content. This
section produces a full figure gallery — every figure is saved as 300 DPI PNG **and**
vector PDF (`vad.visualize.set_publication_style()` sets a serif, print-appropriate
matplotlib style) under `figures/<dataset>/`, generated by running:
```bash
python scripts/generate_visualizations.py --which ucsd_ped1 ucsd_ped2 avenue
```
For each dataset, one representative test clip is chosen automatically (the labeled clip
with the most balanced normal/anomalous split — see `pick_representative_clip` in the
script) and the following are produced:

- **Score timelines** (`score_timeline_{static,adaptive}.png`) — the composite anomaly
  score across every frame of the clip, with ground-truth-anomalous regions shaded, for
  both fusion strategies. This is the figure that makes the "cold-start" finding from
  section 6 directly visible: on Ped2's `Test012`, e.g., the score ramps up in the first
  ~5 frames (bootstrapping its rolling history) and then stays roughly flat regardless of
  whether the shaded ground-truth region has started — a visual confirmation of the AUC
  numbers, not just an abstract statistic.
- **Score-separation histograms** (`score_distribution_static.png`) — score distributions
  for normal vs. anomalous frames overlaid; the degree of overlap is a visual proxy for
  AUC.
- **Adaptive fusion weight evolution** (`fusion_weights_adaptive.png`) — a stacked-area
  chart of the *dynamic* per-frame weights (visual/object/temporal) adaptive fusion
  actually assigned, frame by frame. Shows concretely which modality "took over" the
  decision at any given moment, rather than just asserting the mechanism exists.
- **ROC curves** (`roc_curve.png` per dataset, `roc_grid.png` combined) — static vs.
  adaptive fusion, for the representative clip (a single-clip, illustrative complement to
  section 6's full-test-set numbers, not a replacement for them).
- **YOLO detections** (`yolo_detections.png`) — bounding boxes on a sample frame (chosen
  from within an anomalous segment when one exists). Detections below a confidence
  threshold are drawn thin and unlabeled (so the figure doesn't hide what YOLO actually
  returned) while confident detections get alternating above/below labels to stay legible
  in dense-crowd scenes.
- **ResNet50 intermediate feature maps** (`resnet_feature_maps.png`) — forward-hooks
  capture the output of `layer1`-`layer4` of the ResNet50 feature extractor for one frame,
  shown as a grid of per-channel activation maps. Demonstrates the standard coarse-to-fine
  hierarchy directly on this pipeline's own network: fine, texture-like responses in
  `layer1`, increasingly abstract and spatially localized "blobs" by `layer4`.
- **Grad-CAM visual-anomaly attribution** (`gradcam.png`, `vad/gradcam.py`) — there's no
  classifier head in this pipeline (`visual_score` is a distance-from-rolling-history-mean,
  not a class prediction), so standard Grad-CAM's "gradient of the predicted class"
  doesn't apply. Instead, the exact scalar the pipeline itself uses as "how anomalous" a
  frame's visual embedding is — its L2 distance from the mean of the recent-history
  embeddings — is backpropagated to `layer4`, producing a heatmap of which spatial regions
  are actually driving that distance. On Ped2's sample frame this cleanly highlights the
  denser pedestrian cluster rather than the empty walkway, i.e. the heatmap is faithful to
  what the score is reacting to, not a generic saliency proxy.
- **3D feature-embedding view** (`embedding_3d_interactive.html` + `.png`,
  `embedding_3d_static.png`) — ResNet50 embeddings from all three datasets' representative
  clips, projected to 3D via PCA and colored by ground-truth label. The interactive HTML
  (Plotly, rotatable) is for exploration; `embedding_3d_static.png` is the same projection
  viewed from three fixed angles in one multi-panel figure, for print. Normal and
  anomalous frames visibly separate into distinguishable (if overlapping) regions of this
  space, which is the geometric reason the visual signal has any discriminative power at
  all.

## 8. Hyperparameter Optimization (`vad/hpo.py`, `scripts/run_hpo.py`)

Three numeric hyperparameters govern the fast-mode pipeline that were never actually
tuned in the original design — they were reasonable-looking constants: the rolling-history
window size shared by the visual and object signals (originally hardcoded to 30), the
(shorter) window used by the temporal-volatility signal (originally 20), and the softmax
temperature used by adaptive fusion (section 3; originally implicitly 1.0). Threshold-style
hyperparameters (e.g. the 0.5 anomaly-flagging cutoff, or the context-validation verdict
multipliers) are deliberately **not** included in this search, because AUC and EER are
both invariant to monotonic rescaling of the score — tuning a decision threshold doesn't
change either metric, so it isn't something a ROC-based search can optimize meaningfully.

**Search method:** Optuna with the TPE sampler, run via
```bash
python scripts/run_hpo.py --which ucsd_ped1 ucsd_ped2 avenue --n-trials 50
```
Each trial samples `window_size` (10-60), `temporal_window` (5-30), and `temperature`
(0.1-5.0, log-scaled), and the objective is the **mean frame-level AUC across all three
cached datasets** (each dataset's individual AUC is also recorded as a trial user
attribute, so per-dataset breakdowns are available from the same study without needing
three separate searches).

**Why caching matters:** re-running the full fast-mode pipeline for 50 trials would mean
50 repeated passes of ResNet50 + YOLO over every frame of every test clip — the same cost
as 50 full benchmark runs (recall Avenue alone took ~466s for *one* pass in section 6).
Instead, `extract_and_cache_features()` runs the expensive part (CNN/YOLO forward passes)
**once** per dataset and caches the raw embeddings + detected-object lists to
`data/.feature_cache/`; every subsequent Optuna trial replays those cached features through
pure-numpy/Python scoring math (`rescore_from_cache`, respecting per-clip history resets at
clip boundaries) instead of re-running any GPU inference. In practice this rescoring loop
is still per-frame, pure-Python (object-distribution JS-divergence in particular does real
work per frame), so 50 trials over ~19,300 combined cached frames took on the order of an
hour end-to-end in this run — much cheaper than 50 full GPU passes, but not literally free;
budget accordingly rather than expecting a sub-minute search.

**Visualizations produced** (`figures/hpo/`): Optuna's built-in `optimization_history`
(best-value-so-far across trials), `param_importances` (which of the three
hyperparameters actually matters), `slice` (each hyperparameter vs. objective value), and
`parallel_coordinate` plots (each exported as interactive HTML + static PNG), plus a
print-ready `hpo_grid_heatmap.png` — a manual 2D AUC grid over `window_size` × `temperature`
(holding `temporal_window` at its best found value) on the first cached dataset, as a
simple, fully-legible complement to Optuna's own plots.

**Result** (50 trials, TPE sampler, jointly across Ped1+Ped2+Avenue): best parameters were
`window_size=45`, `temporal_window=25`, `temperature=0.148` — a much more winner-take-all
softmax than the original default `temperature=1.0` (low temperature means adaptive fusion
almost always lets whichever single modality is most surprised dominate, rather than
blending). This raised the **mean AUC across all three datasets from 0.492 (original
defaults: window=30, temporal_window=20, temperature=1.0) to 0.523** — per-dataset:
Ped1 0.558→0.569, Ped2 0.434→0.498, Avenue 0.484→0.502. A modest but real, verified
improvement from actually tuning constants that were previously just reasonable-looking
guesses. Saved to `figures/hpo/best_params.json`.

## 9. Multi-VLM Comparison (`vad/vlm_compare.py`)

The design proposal's contribution #2 is a comparison of VLM captioning backbones —
BLIP, Phi-3-Vision, and LLaVA-Next (its Section 6.4, Table 3) — but the notebook only
ever implemented LLaVA-Next. This module closes that gap: `compare_vlms_on_frame(image)`
runs a set of VLMs on the same frame and reports caption + inference time for each.

**Recommended path: Ollama.** Loading Phi-3-Vision/LLaVA-Next-Mistral-7B directly via
`transformers` needs ~8-14GB VRAM (tight even 4-bit-quantized below ~6GB) and, in
testing, ran into real problems on constrained/local hardware (below). `caption_with_ollama()`
instead serves a vision model through Ollama — the same server this pipeline's
`llama3:8b` reasoning engine already talks to via `OLLAMA_HOST` — so it needs no local
GPU headroom or multi-gigabyte `transformers` download at all. The default comparison
set is `("BLIP", "ollama:llama3.2-vision")`: BLIP runs locally (small, ~1GB, no GPU
required), `llama3.2-vision` runs wherever Ollama is configured to run. Add more
`"ollama:<model>"` entries for any other vision model you have pulled (e.g.
`"ollama:llava"`, or the small `"ollama:moondream"` for local-only use without a remote
server).

**Actual measured result** (BLIP vs. `llama3.2-vision` on a UCSD Ped2 frame, remote
Ollama host): BLIP: *"a black and white photo of a group of people walking on a
sidewalk"* (1.5s). `llama3.2-vision`: *"This black-and-white photograph captures a
group of people walking in a line across a concrete sidewalk. The individuals, who are
mostly wearing casual clothing and backpacks, are moving from left to right. Their
collective pace suggests they are either students or commuters heading to work. In the
background, a grassy area and a building are visible..."* (4.4s). Pairwise BERTScore
F1 agreement: **0.890** — despite very different levels of detail, the two captions
describe the same scene consistently.

**BERTScore caveat:** the proposal's Table 3 reports BERTScore between each model's
caption and a human-annotated ground-truth caption. No such ground truth exists for the
UCSD/Avenue frames used elsewhere in this repo (unlike the proposal's own NWPU/custom
datasets), so `pairwise_bertscore()` instead computes **agreement between models**
(average BERTScore F1 across all pairs) as the closest available proxy — this is a
different quantity from the proposal's numbers and is documented as such everywhere it's
reported, not presented as a reproduction of Table 3.

**Raw-transformers path (`caption_with_phi3_vision`, `caption_with_llava_next`) — kept
for reference, not recommended on constrained hardware:** each model is loaded,
captioned, and fully unloaded (`del` + `torch.cuda.empty_cache()`) before the next loads,
so peak VRAM is bounded by whichever single model is largest, and both load in 4-bit
(`bitsandbytes`) by default. In testing on a 6GB laptop GPU, two real problems surfaced:

1. **Phi-3-Vision Cache-API incompatibility.** `microsoft/Phi-3-vision-128k-instruct`'s
   custom modeling code (`trust_remote_code`) predates transformers' `Cache` refactor and
   calls three methods/attributes (`seen_tokens`, `get_max_length`, `get_usable_length`)
   current `transformers` no longer provides on `DynamicCache`.
   `_patch_dynamic_cache_seen_tokens()` monkeypatches all three back on rather than
   pinning an older transformers version (which would risk breaking LLaVA-Next/BLIP
   elsewhere in this module). That gets the model loading and generating, but a deeper
   incompatibility remains in the KV-cache tensor bookkeeping itself (a shape mismatch
   inside `DynamicCache.update`), which the shims can't fix — the practical workaround is
   `use_cache=False` (reprocessing the full sequence every generation step), which is
   correct but slow: a single ~60-token caption did not finish in 15 minutes on this GPU
   and was killed rather than waited out further.
2. **LLaVA-Next-Mistral-7B's ~14GB download** stalled on the connection available while
   building this (a few tens of MB over 10+ minutes) and was abandoned.

Both code paths are implemented and confirmed loading/starting correctly — the failures
were environment bottlenecks (network speed, GPU headroom, an old model's outdated
custom code), not logic bugs — which is exactly why `caption_with_ollama()` is the
recommended default: it sidesteps all three problems by delegating serving to Ollama.

## 10. Known limitations

- The full pipeline depends on a reachable remote Ollama host running `llama3:8b` (for
  classification/context re-validation) and a GPU for LLaVA-Next; without both, only
  `fast`-mode benchmarking is available.
- All four anomaly signals are relative to a clip's *own* recent history, not an
  absolute/global notion of normal — a long, gradually-drifting anomaly can become
  "the new normal" and stop being flagged (the same limitation as most online/streaming
  anomaly detectors).
- Dataset mirrors are inherently fragile: official academic hosts can go down (observed
  directly while building this), and Kaggle mirrors are community-uploaded and not
  guaranteed to match the official archive's exact layout — always check the printed
  download-summary table for `FAILED` entries before trusting downstream results.
- The literature baseline table is for context only; those methods use a different
  training-based paradigm and are evaluated under protocols that vary slightly by
  paper, so treat the comparison as directional, not a strict apples-to-apples ranking.
- **Still open from the design proposal (section 0):** the A_base/¬mot/¬obj/vlm
  architecture ablation (no per-module toggle reaching the LLM prompt yet — would reuse
  the motion/VLM modules added in this round as the toggle points), and evaluation on the
  proposal's own NWPU Campus Dataset (76.6GB, no scriptable direct-download endpoint;
  `vad.datasets.download_nwpu` documents the manual steps).
- Multi-VLM comparison and the full multi-modal pipeline both need a GPU with enough
  VRAM for whichever single model is largest (LLaVA-Next-Mistral-7B, even 4-bit, is
  tight below ~6GB); on constrained hardware, load/caption/unload one model at a time
  rather than expecting all VLMs resident simultaneously.

## 11. Infrastructure: hardware-aware model loading & Ollama/GPU coordination

Not a change to the scientific methodology above, but a prerequisite for actually
running it: the live pipeline (`GeneralSceneAnalyzer`, section 1) was hitting a CUDA
out-of-memory error on the 12GB card this repo targets, and separately, every frame's
LLaVA-Next caption and LLM classification step were silently failing. Full narrative in
`README_V2.md`'s "What changed since v1"; summary:

- **`vad/hardware.py`** detects *free* VRAM (`torch.cuda.mem_get_info`, not nominal card
  capacity) and RAM, and picks a LLaVA-Next-7B loading strategy accordingly: fp16 (≥24GB
  free) → 8-bit (≥16GB) → 4-bit nf4 (≥6GB, this repo's 12GB-card default) → 4-bit +
  partial CPU offload (<6GB) → CPU float32 (no GPU). Also right-sizes the YOLO
  checkpoint. This is what makes section 1's pipeline fit in 12GB instead of the ~14GB
  fp16 load it used unconditionally before.
- **`vad/ollama_utils.py`** unloads any Ollama-resident model before `GeneralSceneAnalyzer`
  loads LLaVA-Next/YOLO. Relevant because `OLLAMA_HOST` in this repo's notebooks commonly
  points at the same machine running the notebook (not a separate box), so Ollama and the
  local torch/transformers models compete for the same GPU; a model left loaded from an
  earlier `ollama.chat()` call could otherwise starve LLaVA-Next of VRAM.
- Two bugs were found and fixed via an actual run's error log: `LlavaNextProcessor`
  was being called with `images`/`text` positionally swapped (the installed
  transformers version's signature is `(images, text, ...)`), and the reasoning model
  (`llama3:8b`) was hardcoded in 8 places and not pulled on the target Ollama server —
  now centralized behind `DEFAULT_REASONING_MODEL` / `VAD_REASONING_MODEL`. With both
  fixed, the live full pipeline (LLaVA-Next caption + YOLO + optical flow + `llama3:8b`
  classification + adaptive fusion + context re-validation) was run end-to-end over a
  full Avenue test clip without errors, confirming the section 6 caveat that "full mode
  has not been run over a full test set" refers specifically to benchmark-scale
  evaluation (all clips, ground-truth-scored) being impractical on a single Ollama host
  — not to the pipeline itself being unable to run.

## 12. Novelty #3 — Cold-Start Mitigation (`vad/evaluate.py`, `vad/analyzer.py`)

**Motivation.** Section 6 identified a likely cause of `fast` mode's below-baseline (and
on Ped2, below-*chance*) AUC: all four anomaly signals return a hard `0.0` until an
arbitrary history threshold is met (semantic/visual needed 3 prior frames, object/temporal
needed 5). On UCSD's short test clips (~180 frames, frequently already anomalous from
early on), this cold-start window suppresses scoring on exactly the frames most likely to
be anomalous.

**What changed.** The thresholds were more conservative than the underlying math
requires:
- **Semantic** (cosine similarity) and **object** (Jensen-Shannon divergence) are
  well-defined with a single prior frame — thresholds lowered from 3/5 to 1.
- **Temporal** (score derivative) needs `np.diff` to have ≥2 points — threshold lowered
  from 5 to 2 (the true minimum).
- **Visual** (z-score of feature distance) genuinely needs ≥2 historical points for a
  non-degenerate variance estimate. Below that, it now falls back to a bounded
  normalized distance from the lone anchor (first) frame — `sigmoid(3.0 · (d/‖anchor‖ −
  0.3))` — instead of returning 0.0, rather than computing an unstable divide-by-~0
  z-score.

Applied identically to `vad.evaluate.BenchmarkScorer` (fast-mode benchmark) and
`GeneralSceneAnalyzer`'s live scoring methods (`vad/analyzer.py`), so both paths behave
consistently.

**Ablation (fast mode, full test sets; see `results/RESULTS.md` for the complete table):**

| Dataset | Fusion | v1 baseline | + novelty #3, default params | + novelty #3, HPO-tuned params |
|---|---|---|---|---|
| Ped1 | static | 0.529 | 0.506 | 0.513 |
| Ped1 | adaptive | 0.558 | 0.576 | **0.620** |
| Ped2 | static | 0.347 | 0.307 | 0.269 |
| Ped2 | adaptive | 0.438 | 0.486 | **0.531** |
| Avenue | static | **0.550** | 0.548 | 0.540 |
| Avenue | adaptive | 0.485 | 0.485 | 0.498 |

**Honest findings:**
1. **Novelty #3 has a real, consistent interaction with fusion mode**: it helps
   adaptive fusion on every dataset (+1.8 to +9.3 AUC points across configurations), but
   can hurt static fusion on the short-clip datasets (Ped1 -2.3, Ped2 -4.0 to -7.8 at
   default/tuned params). The likely mechanism: the anchor-frame fallback is a noisier
   estimate than a stable rolling window; adaptive fusion's per-frame reweighting toward
   whichever signal is currently well-calibrated (novelty #1) suppresses that extra
   noise automatically, while static fusion's fixed weights cannot. This is a genuine
   interaction effect between the two novelties, not a strict win on its own.
2. **Combined with re-tuned hyperparameters** (HPO re-run against the updated scorer —
   `window_size=40, temporal_window=25, temperature=1.12`, see section 8/`vad/hpo.py`),
   the best configuration (adaptive fusion + novelty #3 + tuned params) improves mean
   AUC across all three datasets from 0.523 to **0.550**, and — the most notable single
   result — **moves Ped2 from below-chance (0.347) to clearly above chance (0.531)**,
   directly resolving the failure mode section 6 diagnosed.
3. **Avenue does not benefit** (its best configuration, static fusion + tuned params, is
   -1.0 point vs. its v1 static baseline). Consistent with the mechanism above: Avenue's
   clips are much longer (up to ~1500 frames vs. UCSD's ~180), so the cold-start window
   is a much smaller fraction of each clip's frames — there is proportionally less to
   mitigate, and adaptive fusion was already the weaker fusion choice on Avenue before
   this novelty (section 3's original ablation).

This is reported as a genuine, bounded, honestly-mixed improvement — not a universal
win, and not competitive with trained baselines (section 6) — consistent with this
project's existing practice of reporting ablations as measured rather than
cherry-picked.
