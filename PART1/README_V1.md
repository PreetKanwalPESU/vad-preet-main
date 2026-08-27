# VAD-SATISH — README (v1)

## What this is

A real-time, multi-modal video anomaly detection (VAD) system: it watches a video (file
or webcam), and for each sampled frame combines four signals — a vision-language caption,
object detection, visual novelty, and temporal volatility — into an anomaly score,
refined by an LLM, then summarized into a report.

The base pipeline implements `docs/Multi_Modal_Video_Anomaly_Detection.pdf` (the design
proposal). On top of that, this repo adds: automatic benchmark dataset downloading, two
novel scoring mechanisms, rigorous quantitative evaluation against standard benchmarks,
a full visualization gallery, hyperparameter optimization, an optical flow module, and
multi-VLM comparison. See `METHODOLOGY.md` for the full write-up of every design decision
and every measured result — this file is just the map and the "how do I run it."

## File-by-file map

| Path | What it does |
|---|---|
| **`VAD_setup_workbook.ipynb`** | The main entry point — run this top to bottom |
| `vad/datasets.py` | Auto-downloads UCSD Ped1/Ped2 + CUHK Avenue, parses ground truth |
| `vad/fusion.py` | Static (fixed-weight) vs. adaptive (novel) anomaly-score fusion |
| `vad/context_validation.py` | Real-time LLM re-check of flagged incidents against scene context |
| `vad/optical_flow.py` | Farnebäck motion analysis (feeds the LLM's "Motion status") |
| `vad/evaluate.py` | Benchmark harness: frame-level AUC/EER against ground truth |
| `vad/visualize.py`, `vad/gradcam.py` | Publication-quality figures (ROC curves, Grad-CAM, 3D embeddings, etc.) |
| `vad/hpo.py` | Optuna hyperparameter search over the fast-mode scorer |
| `vad/vlm_compare.py` | Compares BLIP vs. Ollama vision models on the same frame |
| `scripts/*.py` | CLI versions of the above, runnable outside Jupyter |
| `METHODOLOGY.md` | Full write-up: every design decision, every measured result |
| `docs/Multi_Modal_Video_Anomaly_Detection.pdf` | The original research proposal this implements |

## How to run it: open `VAD_setup_workbook.ipynb` and run cells in order

1. **Install dependencies** — pip installs everything needed.
2. **Configure Ollama host** — points at your remote Ollama server (`OLLAMA_HOST`).
3. **Load imports** — pulls in the `vad/` package alongside the usual libraries.
4. **Setup video/dataset path** — set `LOCAL_VIDEO_PATH` if you have your own video, otherwise leave blank.
5. **Automatic dataset download** — if no video was set, downloads UCSD/Avenue and repurposes an Avenue clip as your demo video.
6. **`EnhancedSceneSummarizer` class definition** — the 3-tier adaptive summarization engine.
7. **`GeneralSceneAnalyzer` class definition** — the core pipeline (scoring, fusion, LLM reasoning).
8. **Run live analysis** — `GeneralSceneAnalyzer(fusion_mode="adaptive", use_context_validation=True).analyze_video(...)` — this is the actual live demo, watches the video, shows an OpenCV window with live scores, writes a JSON report to `reports/`.
9. **Results: benchmark** — runs frame-level AUC/EER over the full UCSD/Avenue test sets, prints a table, saves to `results/`.
10. **Visualizations** — generates the full figure gallery into `figures/`.
11. **Hyperparameter optimization** — runs the Optuna search, saves best params + plots to `figures/hpo/`.
12. **Multi-VLM comparison** — captions one frame with BLIP and your Ollama vision model, reports agreement.

## If you don't want to use Jupyter

Everything in steps 5, 9, 10, 11 also has a CLI equivalent:
```bash
python scripts/download_datasets.py --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_benchmark.py --mode fast --which ucsd_ped1 ucsd_ped2 avenue
python scripts/generate_visualizations.py --which ucsd_ped1 ucsd_ped2 avenue
python scripts/run_hpo.py --which ucsd_ped1 ucsd_ped2 avenue --n-trials 50
```
(Step 8, the live analyzer, and step 12, VLM comparison, are notebook-only — they need
`GeneralSceneAnalyzer`'s heavy models and interactive display, respectively, so there's
no separate script for those.)

## What you get out of it

- `reports/*.json` — full per-frame analysis + narrative summary from a live run.
- `results/*.json` — AUC/EER benchmark numbers. Current best: adaptive fusion beats
  static on Ped2 but not Ped1/Avenue (a real, honestly-reported mixed result, not
  cherry-picked).
- `figures/**` — every plot, 300 DPI PNG + vector PDF, ready to drop into a paper.
- `figures/hpo/best_params.json` — tuned hyperparameters (+3.1 AUC points over the
  original guessed constants).
- `METHODOLOGY.md` — the document that explains and justifies every one of the above,
  including where things are still incomplete (architecture ablation, NWPU dataset).

## Before running cell 8 or cell 12

Both need a **reachable Ollama server** with `llama3:8b` pulled (and `llama3.2-vision`
additionally for cell 12's VLM comparison). Check the `ollama_host` variable in cell 2
points at yours.
