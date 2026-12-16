# SatQuery AI

**An Agentic Vision-Language Assistant for Multi-Sensor Earth Observation (Optical, Multispectral & SAR) Imagery**

> *Turn raw satellite imagery into instant, visually grounded answers, change maps, multi-sensor fusion overlays, and audit-ready reports using plain English.*

---

## Table of Contents
1. [Problem Statement & Solution](#1-problem-statement--solution)
2. [Real-World Use Cases](#2-real-world-use-cases)
3. [System Architecture](#3-system-architecture)
4. [Tech Stack](#4-tech-stack)
5. [Core Capabilities](#5-core-capabilities)
6. [Remote-Sensing VLM Adaptation (QLoRA)](#6-remote-sensing-vlm-adaptation-qlora)
7. [Agentic Orchestration, Validation & Reporting](#7-agentic-orchestration-validation--reporting)
8. [Interactive Web Interface & CLI](#8-interactive-web-interface--cli)
9. [Evaluation & Benchmarks](#9-evaluation--benchmarks)
10. [Quick Start (Local, Colab & Kaggle)](#10-quick-start-local-colab--kaggle)
11. [Project Structure](#11-project-structure)
12. [Demo Presets & Sample Prompts](#12-demo-presets--sample-prompts)
13. [Limitations & Future Scope](#13-limitations--future-scope)
14. [Acceptance Checklist](#14-acceptance-checklist)

---

## 1. Problem Statement & Solution

### The Problem
- **High GIS barrier:** Extracting actionable insights from Sentinel-2 optical and Sentinel-1 SAR GeoTIFFs typically requires specialized GIS software and custom scripting.
- **Sensor limitations:** Optical satellites are frequently blocked by cloud cover during critical events (such as floods), whereas SAR radar is difficult for non-experts to interpret visually.
- **Unreliable generic chatbots:** Off-the-shelf VLMs lack remote-sensing domain terminology, do not perform quantitative pixel/geospatial analysis, hallucinate on mismatched inputs, and produce no auditable execution trace.

### The SatQuery AI Solution
SatQuery AI combines a **Vision-Language Model (Qwen2.5-VL-3B-Instruct)** with **classical geospatial & computer-vision pipelines** under a **validated agentic orchestrator**:
- Accepts **single images**, **bi-temporal before/after pairs**, and **co-registered Optical–SAR pairs** (GeoTIFF, TIFF, PNG, JPEG).
- Automatically validates format, modality, and spatial alignment before routing the query to the right tool.
- Produces **visual evidence overlays**, **quantitative area metrics**, **confidence scores**, and **downloadable HTML + JSON audit reports**.

---

## 2. Real-World Use Cases

| Domain | Mode / Tool | How SatQuery AI Helps |
|---|---|---|
| **Disaster Response & Flood Mapping** | Optical–SAR Fusion (`optsar_analyze`) | Penetrates cloud cover with SAR radar + optical cues to map standing floodwater (blue) and impacted buildings (orange) with coverage percentages. |
| **Urban Planning & Encroachment Detection** | Bi-Temporal Change (`change_analyze`) | Compares before/after satellite captures to highlight new construction or clearing (red overlay) and answer *"Did built-up area increase?"* |
| **Environmental & Deforestation Tracking** | Bi-Temporal + VQA (`change_analyze`, `vqa`) | Monitors forest loss, wildfire scars, shrinking water bodies, and wetland shifts using CORINE Land Cover terminology. |
| **Infrastructure, Maritime & Agriculture** | Single-Image VQA & Captioning (`vqa`, `caption`) | Summarizes ports, waterways, croplands, and industrial zones in plain English for planners, insurers, and policymakers. |
| **Auditable Decision Support** | Agent + Report Generator | Blocks mismatched queries instead of guessing, and exports self-contained HTML reports + `trace.json` audit logs for review. |

---

## 3. System Architecture

```mermaid
flowchart TD
    U["User Input: 1-2 Satellite Images + Natural-Language Query"] --> IO["I/O & Modality Engine (satquery/io.py)<br/>GeoTIFF/PNG Load • Band Resolution • Auto Modality"]
    IO --> VAL["Compatibility Validator (satquery/validator.py)<br/>Mode, Modality, Size, CRS & Extent Check"]
    VAL -->|Validation Failed| ERR["Clear Conflict / Error Feedback (No Hallucination)"]
    VAL -->|Passed| ROUTER["Agentic Router (satquery/agent.py)<br/>Rule-Based Intent Routing + configs/registry.yaml"]

    ROUTER --> T1["vqa<br/>Single-Image Visual QA"]
    ROUTER --> T2["caption<br/>Brief / Detailed Scene Caption"]
    ROUTER --> T3["change_analyze<br/>Bi-Temporal Diff + Otsu Mask + Dual-Image VLM"]
    ROUTER --> T4["optsar_analyze<br/>NDWI/NDBI + SAR VV/Texture Fusion + Dual-Image VLM"]

    T1 & T2 & T3 & T4 --> FUSE["Result Fuser & Trace Logger<br/>Answer • Visual Overlay • Metrics • Confidence"]
    FUSE --> UI["Gradio Web Dashboard (app.py) / CLI (cli.py)"]
    FUSE --> REP["Audit Outputs (satquery/report.py)<br/>Standalone HTML Report + trace.json"]
```

---

## 4. Tech Stack

| Layer | Technologies |
|---|---|
| **Vision-Language Model** | `Qwen/Qwen2.5-VL-3B-Instruct` (fallbacks: `PaliGemma-2-3B`, `InternVL3-2B`) |
| **Fine-Tuning / Adaptation** | PyTorch, HuggingFace `transformers`, PEFT QLoRA (`bitsandbytes` 4-bit NF4 / fp16) |
| **Inference Backends** | HuggingFace `transformers` (GPU/CPU), **Ollama** (`qwen2.5vl:3b` for laptops), OpenAI-compatible API, explicit `mock` mode |
| **Geospatial & Classical CV** | `rasterio` (GeoTIFF CRS/reprojection), `NumPy`, `SciPy`, `scikit-image` (Otsu, morphology), `Pillow` |
| **Agentic Orchestration** | Custom deterministic router, YAML tool registry (`configs/registry.yaml`), parameter validator, JSON audit tracer |
| **Interface & Reporting** | **Gradio** web app (`app.py`), CLI (`cli.py`), self-contained HTML report generator (`satquery/report.py`) |
| **Testing & Deployment** | `pytest` (8 test suites), Google Colab / Kaggle T4 GPU notebooks |

---

## 5. Core Capabilities

### 1. Single-Image VQA & Captioning (`vqa`, `caption`)
- **Unified Band Resolution:** Automatically maps 3-band RGB, 4–5 band BGRN(+SWIR), 12+ band Sentinel-2 L1C/L2A, or single-band SAR into 2–98% percentile-stretched RGB previews for the VLM.
- **VQA:** Answers targeted spatial and land-cover questions (water presence, urban layout, vegetation, agriculture).
- **Captioning:** Generates `brief` (one-sentence) or `detailed` (spatial layout + land-cover breakdown) descriptions.

### 2. Bi-Temporal Change Detection (`change_analyze`)
- **Geospatial Alignment:** Reprojects GeoTIFFs when CRS/transforms exist, or aligns image grids cleanly.
- **Classical Change Pipeline:** Per-band radiometric normalization → multi-channel absolute difference → Gaussian smoothing → adaptive Otsu thresholding (or clamped `diff_threshold ∈ [0.1, 0.5]`) → morphological opening/closing and small-blob removal.
- **Grounded VLM Narration:** Computes quadrant concentrations and per-pixel brightness direction (bright → dark vs. dark → bright) to guide dual-image VLM narration and prevent direction errors.
- **Visual Evidence:** Translucent **red overlay** (`#FF0000`) rendered over the "after" image with exact `change_pct`.

### 3. Optical–SAR Multi-Sensor Fusion (`optsar_analyze`)
- **Optical Feature Extraction:**
  - *Water:* **NDWI** = `(Green - NIR) / (Green + NIR)` when NIR exists, with blue-ratio RGB fallback.
  - *Built-up:* **NDBI** = `(SWIR - NIR) / (SWIR + NIR)` when SWIR exists, with low-NDVI / brightness fallback.
- **SAR Feature Extraction (Sentinel-1 VV):**
  - *Water:* Low-mode Otsu thresholding on VV backscatter to capture specular reflection off calm water.
  - *Built-up:* High VV backscatter combined with high local spatial texture variance (`5×5` std) to capture double-bounce corner reflections from buildings.
- **Sensor Fusion & Agreement:** Combines both sensors (`opt | sar`), measures cross-sensor agreement (`opt & sar`), adjusts confidence accordingly, and renders a dual-color overlay: **Blue** (`#1E90FF`) for water and **Orange** (`#FF8C00`) for built-up infrastructure.
- **Dual-Image VLM Narration:** Explains what optical reflectance vs. SAR radar structure each contributed.

---

## 6. Remote-Sensing VLM Adaptation (QLoRA)

- **Dataset Schema (BigEarthNet / BigEarthNet.txt):** Harmonized **19-class CORINE Land Cover (CLC 2018)** taxonomy (*Urban fabric, Industrial/commercial units, Arable land, Broad-leaved / Coniferous / Mixed forest, Inland / Marine waters, Wetlands*, etc.) across Sentinel-2 and Sentinel-1 patches.
- **Dataset Builder (`data/prepare_bigearthnet_txt.py`):** Builds chat-format pairs for captions, scene descriptions, land-cover VQA, and spatial reasoning (supports real BigEarthNet archives plus a schema-faithful synthetic fallback).
- **QLoRA Configuration (`training/finetune_lora.py`):**

| Parameter | Value |
|---|---|
| Base Model | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Quantization / Precision | 4-bit NF4 (`bitsandbytes`) on CUDA / bf16–fp16 mixed precision |
| LoRA Rank / Alpha / Dropout | $r = 16$, $\alpha = 32$, dropout $= 0.05$ |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Max Resolution | Capped at `448 × 448` pixels for memory safety |
| Outputs | Adapter saved to `models/lora_adapter/`, metrics logged to `training/training_log.json` |

> **Safe Adapter Guard:** `is_compatible_peft_adapter()` in `satquery/vlm.py` validates adapter compatibility before loading—automatically skipping placeholder CPU proxy adapters and falling back cleanly to base weights until a GPU-trained adapter is generated.

---

## 7. Agentic Orchestration, Validation & Reporting

### Tool Registry (`configs/registry.yaml`)
Every tool and its permitted parameter ranges are strictly bounded:
- `vqa` — `single_image` (`max_new_tokens: [16, 128]`)
- `caption` — `single_image` (`detail: [brief, detailed]`)
- `change_analyze` — `bitemporal` (`mode: [describe, vqa]`, `diff_threshold: [0.1, 0.5]`)
- `optsar_analyze` — `optical_sar` (`targets: [built_up, water, both]`)

### Deterministic Routing & Safety (`satquery/agent.py`)
1. `mode == "bitemporal"` or query mentions change/before/after/increase/decrease → `change_analyze`
2. `mode == "optical_sar"` or query mentions SAR/radar/both sensors/optical together → `optsar_analyze`
3. Single image + query asks to describe/caption/summarize → `caption`
4. Otherwise single image → `vqa`
5. **Conflict Detection:** Rejects incompatible combinations (e.g., asking for bi-temporal change with only 1 image, or running `optical_sar` with two optical images) with clear, actionable messages rather than hallucinating.

### Auditable Reports (`satquery/report.py`)
Every run automatically generates:
- **Standalone HTML Report (`satquery_report.html`):** Self-contained report embedding base64 visual overlays, confidence meter, extracted area metrics, and step-by-step execution timeline.
- **Structured JSON Trace (`trace.json`):** Full audit record of inputs, validator output, selected tool, clamped parameters, latency, confidence, and stats.

---

## 8. Interactive Web Interface & CLI

### Gradio Web App (`app.py`)
- **Dual File Upload:** Supports `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`.
- **Live Compatibility Pre-Check:** Instantly inspects modality, band count, dimensions, CRS, and spatial extents on upload.
- **Optional Per-File Metadata:** Override auto-detected modality (`auto`, `optical`, `sar`) and attach acquisition dates (`YYYY-MM-DD`).
- **One-Click Example Queries:** Preset prompts for captioning, change analysis, and optical–SAR fusion.
- **Visual Evidence & Downloads:** Displays rendered overlays, confidence score, extracted metrics, and one-click HTML/JSON report downloads.

### Command-Line Interface (`cli.py`)
```bash
python cli.py vqa demo/single_optical.png "What land cover is visible?"
python cli.py caption demo/single_optical.png --detail detailed
```

---

## 9. Evaluation & Benchmarks

Run the automated test suite and evaluation pipeline:
```bash
python -m pytest tests
python eval/quick_eval.py
```

| Evaluation Metric | Result | Reference / Notes |
|---|---|---|
| **Agent Router Accuracy** | **100.0%** (26 / 26 queries) | Deterministic router benchmark (`docs/eval_results.json`) |
| **Bi-Temporal Change Detection IoU** | **0.9937** (Target $\ge 0.80$: **PASS**) | 10-pair synthetic benchmark (`docs/eval_results.json`) |
| **VQA Accuracy (Eval Harness)** | **40.0% → 50.0%** (+10.0% gain) | BigEarthNet.txt subset ($n=5$, `docs/eval_results.json`, `--backend mock`) |
| **Caption BLEU-2 (Eval Harness)** | **0.0747 → 0.0889** (+1.4% gain) | BigEarthNet.txt subset ($n=3$, `docs/eval_results.json`, `--backend mock`) |
| **Unit Test Suite** | **77 tests across 8 modules** | `74/74` pass locally via `pytest -m "not slow"` (3 `@pytest.mark.slow` live-VLM tests) |

---

## 10. Quick Start (Local, Colab & Kaggle)

### Option A: Local Setup (CPU / Ollama Laptop)
```bash
git clone https://github.com/NizzyStark/SatQuery.git
cd SatQuery
pip install -r requirements.txt
python -m pytest tests

# Optional: fast local VLM inference (~2.8 GB RAM) via Ollama
# ollama pull qwen2.5vl:3b

python app.py
```

### Option B: Google Colab (T4 GPU — Recommended for Live Demo)
1. Set **Runtime → Change runtime type → T4 GPU**.
2. Clone the repo and install dependencies:
   ```bash
   !git clone https://github.com/NizzyStark/SatQuery.git /content/SatQuery
   %cd /content/SatQuery
   !pip uninstall -y kernels
   !pip install -q -U transformers peft accelerate qwen-vl-utils gradio rasterio scipy scikit-image pillow pyyaml
   !pip install -q -e . --no-deps
   ```
3. Launch with preloaded fp16 Qwen2.5-VL:
   ```python
   import os, sys, tempfile
   os.environ["SATQUERY_USE_4BIT"] = "0"
   sys.path.insert(0, "/content/SatQuery")

   from satquery.tools import get_vlm
   from app import build_app, get_theme

   get_vlm()._load_model()
   build_app().launch(server_name="0.0.0.0", server_port=7860, share=True, height=900, prevent_thread_lock=True, theme=get_theme(), allowed_paths=[tempfile.gettempdir()])
   ```

### Option C: Kaggle GPU (T4 — Training + Demo)
Open [`notebooks/kaggle_satquery.ipynb`](notebooks/kaggle_satquery.ipynb) with **GPU T4** enabled to:
1. Prepare the BigEarthNet chat dataset (`data/prepare_bigearthnet_txt.py`).
2. Run 4-bit QLoRA fine-tuning (`training/finetune_lora.py`) in ~5–10 minutes.
3. Download the trained adapter to `models/lora_adapter/` and launch the Gradio demo (`python app.py --share`).

---

## 11. Project Structure

```text
SatQuery/
├── app.py                              # Gradio interactive web dashboard
├── cli.py                              # Terminal CLI for VQA & captioning
├── configs/
│   └── registry.yaml                   # Allowed tools & parameter bounds
├── satquery/
│   ├── io.py                           # GeoTIFF/PNG loading, band resolution, overlays
│   ├── validator.py                    # Input compatibility, CRS & parameter validator
│   ├── vlm.py                          # Multi-backend VLM wrapper (HF, Ollama, OpenAI, Mock)
│   ├── tools.py                        # vqa, caption, change_analyze, optsar_analyze
│   ├── agent.py                        # Query router, conflict checker, trace logger
│   └── report.py                       # Standalone HTML & JSON trace report generator
├── data/
│   └── prepare_bigearthnet_txt.py      # BigEarthNet 19-class CLC dataset builder
├── training/
│   ├── finetune_lora.py                # QLoRA fine-tuning pipeline (Qwen2.5-VL-3B)
│   └── training_log.json               # Recorded training metrics
├── models/lora_adapter/                # Saved PEFT LoRA adapter config & weights
├── notebooks/kaggle_satquery.ipynb     # End-to-end Kaggle T4 GPU notebook
├── eval/quick_eval.py                  # Automated evaluation benchmark runner
├── docs/                               # Baseline, post-finetune & eval JSON logs
├── demo/                               # Built-in optical, bi-temporal & optical-SAR samples
└── tests/                              # 8 pytest unit-test modules
```

---

## 12. Demo Presets & Sample Prompts

| Mode | Built-in Demo Files (`demo/`) | Sample Query to Show in Demo |
|---|---|---|
| **Single Optical** | `demo/single_optical.png` | *"Describe the land-cover and major objects visible in this image."* |
| **Bi-Temporal Change** | `demo/bitemporal_before.png` + `demo/bitemporal_after.png` | *"What changed between these two dates, and did built-up area increase or decrease?"* |
| **Optical–SAR Fusion** | `demo/optsar_optical.png` + `demo/optsar_sar.png` | *"Use the optical and SAR images together to identify built-up and water-covered regions."* |

Real-world Sentinel-2 (Optical) & Sentinel-1 (SAR) GeoTIFF pairs can also be exported directly from [Copernicus Browser](https://browser.dataspace.copernicus.eu/) (Analytical → `TIFF 32-bit float`, `EPSG:4326`, `Clip extra bands: ON`).

---

## 13. Limitations & Future Scope

### Current Scope / Limitations
- **Stateless queries:** Each query runs independently on the uploaded image(s) without multi-turn chat memory.
- **Classical pixel baselines:** Change detection and optical–SAR masks use classical indices (Otsu, NDWI/NDBI, VV texture) rather than heavy dedicated segmentation backbones.
- **Prototype adapter:** Full multi-epoch QLoRA training requires a GPU runtime (Colab/Kaggle T4) with real BigEarthNet archives for maximum real-world generalization.

### Future Enhancements
- **Multi-turn conversational memory** for iterative follow-up analysis on the same scene.
- **Text-guided spatial grounding & segmentation** (e.g., SAM / bounding-box highlighting).
- **Direct satellite API ingestion** (Copernicus STAC / Google Earth Engine) by coordinates and date range.
- **Learned multi-sensor encoders** (e.g., DOFA / CROMA) and PDF/GeoJSON vector exports.

---

## 14. Acceptance Checklist

- [x] GeoTIFF/TIFF upload works; PNG/JPEG accepted for benchmark samples
- [x] Compatibility check gives clear messages (modality, bands, size, CRS, extent)
- [x] QLoRA fine-tuning pipeline built on BigEarthNet 19-class schema with training log & before/after comparison
- [x] Single-image VQA works
- [x] Single-image Captioning works (`brief` & `detailed`)
- [x] Bi-temporal change description / change-VQA works with red change overlay & `change_pct`
- [x] Optical–SAR analysis produces blue/orange water & built-up overlay with sensor-agreement stats
- [x] Agent routes automatically via tool registry; conflict checks prevent guessing; trace logs every step
- [x] Confidence score and visual evidence shown for each result
- [x] Downloadable standalone HTML report and JSON trace
- [x] Interactive Gradio dashboard, CLI, automated `pytest` suite, and Colab/Kaggle GPU setup
