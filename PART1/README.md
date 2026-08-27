# VAD-SATISH — README (v2)

## What this is

A real-time, multi-modal video anomaly detection (VAD) system: it watches a video (file
or webcam), and for each sampled frame combines four signals — a vision-language caption,
object detection, visual novelty, and temporal volatility — into an anomaly score,
refined by an LLM, then summarized into a report.

The base pipeline implements `docs/Multi_Modal_Video_Anomaly_Detection.pdf` (the design
proposal). On top of that, this repo adds: automatic benchmark dataset downloading, three
novel scoring mechanisms, rigorous quantitative evaluation against standard benchmarks,
a full visualization gallery, hyperparameter optimization, an optical flow module,
multi-VLM comparison, hardware-aware model loading, and a Colab entry point. See
`METHODOLOGY.md` for the full write-up of every design decision and every measured
result — this file is the map and the "how do I run it."

![VAD pipeline architecture](figures/architecture_diagram.png)

**v2 changes from v1**: v1 covered the scientific/algorithmic side (fusion, context
validation, evaluation, HPO, VLM comparison). v2 documents what changed to make the
pipeline actually *run* reliably: it was hitting a CUDA out-of-memory error on a 12GB
GPU, silently swallowing a caption-generation bug that made every frame's LLaVA-Next
caption fail, and hardcoding a reasoning model that wasn't pulled on the target Ollama
server. All three are fixed; see "What changed since v1" below.

## File-by-file map

| Path | What it does |
|---|---|
| **`VAD_setup_workbook.ipynb`** | The main local entry point — run this top to bottom |
| **`Colab_Runner.ipynb`** | The Colab entry point — syncs code from GitHub (optionally onto Google Drive), then runs the pipeline |
| `vad/analyzer.py` | `GeneralSceneAnalyzer` (core live pipeline) + `EnhancedSceneSummarizer` (report writer) |
| `vad/hardware.py` | Detects free VRAM/RAM and picks a LLaVA-Next-7B loading strategy (fp16/8-bit/4-bit/CPU-offload) and YOLO checkpoint size that actually fit |
| `vad/ollama_utils.py` | Frees GPU memory Ollama is holding before loading local models (relevant when Ollama shares a GPU with this pipeline) |
| `vad/datasets.py` | Auto-downloads UCSD Ped1/Ped2 + CUHK Avenue, parses ground truth |
| `vad/fusion.py` | Static (fixed-weight) vs. adaptive (novel) anomaly-score fusion |
| `vad/context_validation.py` | Real-time LLM re-check of flagged incidents against scene context |
| `vad/optical_flow.py` | Farnebäck motion analysis (feeds the LLM's "Motion status") |
| `vad/evaluate.py` | Benchmark harness: frame-level AUC/EER against ground truth |
| `vad/visualize.py`, `vad/gradcam.py` | Publication-quality figures (ROC curves, Grad-CAM, 3D embeddings, etc.) |
| `vad/hpo.py` | Optuna hyperparameter search over the fast-mode scorer |
| `vad/vlm_compare.py` | Compares BLIP vs. Ollama vision models on the same frame |
| `vad/profiles.py`, `configs/profiles.yaml` | Named model-size + tuned-hyperparameter profiles (`local_12gb`/`colab_t4_16gb`/`colab_a100_40gb`/`low_resource`) |
| `scripts/*.py` | CLI versions of the above, runnable outside Jupyter |
| `scripts/run_full_benchmark_sample.py` | Sampled "full mode" (LLaVA+LLM) AUC/EER, comparable to `run_benchmark.py`'s fast-mode numbers |
| `requirements.txt` | Pinned-free dependency list, shared by the local notebook, Colab, and CI-style runs |
| `.env.example` | Template for `HF_TOKEN`, `OLLAMA_HOST`, `VAD_USE_GDRIVE`, `HF_FAST_DOWNLOAD`, `VAD_REASONING_MODEL`, `VAD_PROFILE` — copy to `.env` (gitignored) |
| `METHODOLOGY.md` | Full write-up: every design decision, every measured result |
| `results/RESULTS.md` | Tabular benchmark results (fast mode ablation + sampled full mode) |
| `docs/Multi_Modal_Video_Anomaly_Detection.pdf` | The original research proposal this implements |

## What changed since v1

**1. Hardware-aware model loading (`vad/hardware.py`).** The pipeline used to
unconditionally load LLaVA-Next-7B in fp16 (~14GB) regardless of the GPU, which OOMs on
anything under ~24GB VRAM — including the 12GB card this repo targets. It now detects
*free* VRAM (not nominal card capacity — see point 2) and picks:

| Free VRAM | Strategy |
|---|---|
| ≥24GB | fp16/bf16, no quantization |
| ≥16GB | 8-bit quantized |
| ≥6GB (12GB card's tier) | 4-bit quantized (nf4), ~4-5GB footprint |
| <6GB | 4-bit quantized + partial CPU offload (`llm_int8_enable_fp32_cpu_offload`) |
| no GPU | CPU, float32 |

It also right-sizes the YOLO checkpoint (nano vs. medium) and prints a report of what it
chose and why.

**2. Ollama/GPU memory coordination (`vad/ollama_utils.py`).** `OLLAMA_HOST` in this
repo's notebooks points at an address that, on the target dev machine, turns out to be
that machine's own LAN IP — so Ollama and the LLaVA/YOLO pipeline share one GPU, not two
separate boxes. A model left resident from an earlier `ollama.chat()` call (e.g. the
notebook's connection-test cell) can occupy several GB right up until `GeneralSceneAnalyzer`
tries to load LLaVA-Next. `vad/hardware.py`'s `detect_hardware()` now reports *free* VRAM
(`torch.cuda.mem_get_info`) instead of total capacity, and `GeneralSceneAnalyzer.__init__`
calls `vad.ollama_utils.unload_all()` first to reclaim whatever Ollama is holding.

**3. Two real bugs found and fixed from an actual run's error log:**
- Every frame's LLaVA-Next caption was failing with a torchvision `decode_image`
  error. Root cause: the installed transformers version's `LlavaNextProcessor.__call__`
  signature is `(images, text, ...)`, but the code called it positionally as
  `(prompt, image)` — silently swapping them. Fixed by calling with explicit
  `images=`/`text=` keywords everywhere `LlavaNextProcessor` is used.
- Every frame's LLM reasoning step failed with `model 'llama3:8b' not found (404)` —
  hardcoded in 8 places, and not pulled on the target Ollama server. Centralized into
  `DEFAULT_REASONING_MODEL`, overridable via the `VAD_REASONING_MODEL` env var or a
  constructor arg, so fixing this for a different server is a one-line change instead of
  an eight-site edit. Still needs `ollama pull llama3:8b` (or point
  `VAD_REASONING_MODEL` at a model your server already has).

**4. Removed two hardcoded HuggingFace tokens** (one write-scoped) that were committed
in plaintext in the notebook. Secrets now load from `.env`/environment/Colab secrets —
see `.env.example`. **If you're reading this after that commit, rotate both tokens.**

**5. `Colab_Runner.ipynb`** — a single Colab entry point with a `USE_GDRIVE` flag:
`0` = ephemeral `/content` storage, `1` = mounts Drive and clones/pulls the repo into
`MyDrive/VAD-SATISH` so code, downloaded datasets, and results persist across sessions.
Reads `HF_TOKEN`/`OLLAMA_HOST`/`VAD_REASONING_MODEL`/`GITHUB_TOKEN` from Colab secrets.

**6. Repo made git-ready**: `.gitignore` (datasets, model weights, `.env`, venvs,
`__pycache__`), `requirements.txt`, no secrets in history from this point forward.

**7. Novelty #3: cold-start mitigation (`vad/evaluate.py`, `vad/analyzer.py`).** All four
anomaly signals used to return a hard `0.0` until an arbitrary history threshold was met
(3-5 frames), which section 6 of METHODOLOGY.md identified as the likely cause of
suppressed scoring on short benchmark clips. The thresholds are now the true minimum the
underlying statistics need (1-2 frames), with a bounded anchor-frame fallback for the one
signal (visual) that genuinely needs ≥2 points. Combined with hyperparameters re-tuned
against the updated scorer, this moves UCSD Ped2 from *below-chance* AUC (0.347) to
clearly above chance (0.531) — see `METHODOLOGY.md` section 12 and `results/RESULTS.md`
for the full ablation (it's a real, mixed result: helps adaptive fusion consistently,
can hurt static fusion, and doesn't help Avenue's much longer clips).

**8. YAML model/hyperparameter profiles (`configs/profiles.yaml`, `vad/profiles.py`).**
Named profiles (`local_12gb`, `colab_t4_16gb`, `colab_a100_40gb`, `low_resource`,
`fast_mode_only`) bundle a LLaVA-Next quantization tier, YOLO checkpoint size, reasoning
model, and the HPO-tuned scoring hyperparameters together, selectable via `VAD_PROFILE`
(env var / `.env` / Colab secret) instead of only auto-detecting from VRAM. Useful for
forcing a bigger/smaller model explicitly (e.g. comparing quality on a free-tier Colab T4
vs. a Pro+ A100) rather than always deferring to automatic detection.

## How to run it locally: open `VAD_setup_workbook.ipynb` and run cells in order

1. **Install dependencies** — pip installs everything needed (`requirements.txt`-equivalent list).
2. **HuggingFace token** — loaded from `.env`/environment, never hardcoded.
3. **Configure Ollama host** — points at your Ollama server (`OLLAMA_HOST`); defaults to
   this machine's own address, since Ollama is commonly run locally.
4. **List available Ollama models** / **5. Test Ollama connection** — smoke test; unloads
   its test model afterward so it doesn't compete with LLaVA/YOLO for GPU memory.
5. **Load imports** — pulls in the `vad/` package alongside the usual libraries.
6. **Setup video/dataset path** — set `LOCAL_VIDEO_PATH` if you have your own video, otherwise leave blank.
7. **Automatic dataset download** — if no video was set, downloads UCSD/Avenue and repurposes an Avenue clip as your demo video.
8. **Import `EnhancedSceneSummarizer`/`GeneralSceneAnalyzer`** from `vad.analyzer`.
9. **Run live analysis** — `GeneralSceneAnalyzer(fusion_mode="adaptive", use_context_validation=True).analyze_video(...)` — the live demo. Shows an OpenCV window with live scores if a display is available (skipped automatically in headless/Colab environments), writes a JSON report to `reports/`.
10. **Results: benchmark** — runs frame-level AUC/EER over the full UCSD/Avenue test sets, prints a table, saves to `results/`.
11. **Visualizations** — generates the full figure gallery into `figures/`.
12. **Hyperparameter optimization** — runs the Optuna search, saves best params + plots to `figures/hpo/`.
13. **Multi-VLM comparison** — captions one frame with BLIP and your Ollama vision model, reports agreement.

## Before running the live demo or VLM comparison cells

Both need a **reachable Ollama server** with `llama3:8b` pulled (`ollama pull llama3:8b`)
— or point `VAD_REASONING_MODEL` (env var / `.env`) at a model your server already has.
VLM comparison additionally wants `llama3.2-vision`. If `OLLAMA_HOST` points at the same
machine running this notebook, Ollama and LLaVA-Next/YOLO share one GPU — see "What
changed since v1" above for how that's now handled automatically.

## Running it on Colab

Open `Colab_Runner.ipynb` in Colab. Set `GITHUB_REPO_URL`/`BRANCH` and `USE_GDRIVE` in
the first code cell, add `HF_TOKEN`/`OLLAMA_HOST` (and `VAD_REASONING_MODEL` if needed)
as Colab secrets (key icon, left sidebar), then run top to bottom. It syncs the repo from
GitHub, installs dependencies, prints a hardware report for whatever GPU Colab assigned
(T4/A100/CPU), and runs the live demo.

## If you don't want to use Jupyter

Everything in steps 7, 10, 11, 12 also has a CLI equivalent:
```bash
python scripts/download_datasets.py --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_benchmark.py --mode fast --which ucsd_ped1 ucsd_ped2 avenue
python scripts/generate_visualizations.py --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_hpo.py --which ucsd_ped1 ucsd_ped2 avenue --n-trials 50
```
(The live analyzer and VLM comparison are notebook-only — they need `GeneralSceneAnalyzer`'s
heavy models and, for the live demo's optional preview window, an interactive display.)

## What you get out of it

- `reports/*.json` — full per-frame analysis + narrative summary from a live run.
- `results/*.json` — AUC/EER benchmark numbers; `results/RESULTS.md` — the same numbers
  as a readable table.
- `figures/**` — every plot, 300 DPI PNG + vector PDF, ready to drop into a paper.
- `figures/hpo/best_params.json` — tuned hyperparameters.
- `METHODOLOGY.md` — the document that explains and justifies every one of the above,
  including where things are still incomplete (architecture ablation, NWPU dataset).
