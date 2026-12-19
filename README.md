# SatQuery AI

**An Agentic Vision-Language Assistant for Multi-Sensor Earth Observation (Optical, Multispectral & SAR) Imagery**

> *Turn raw satellite imagery into clear, visually grounded plain-English answers, change maps, multi-sensor fusion overlays, and audit-ready reports.*

---

## Table of Contents
1. [Problem Statement & Solution](#1-problem-statement--solution)
2. [Real-World Use Cases](#2-real-world-use-cases)
3. [System Architecture](#3-system-architecture)
4. [Tech Stack](#4-tech-stack)
5. [Core Capabilities](#5-core-capabilities)
6. [Remote-Sensing VLM Adaptation (QLoRA)](#6-remote-sensing-vlm-adaptation-qlora)
7. [Agentic Orchestration, Validation & Reporting](#7-agentic-orchestration-validation--reporting)
8. [Interactive Web Interface (Orbital Telemetry HUD) & CLI](#8-interactive-web-interface-orbital-telemetry-hud--cli)
9. [Configuration, CLI Flags & Environment Variables](#9-configuration-cli-flags--environment-variables)
10. [Evaluation & Benchmarks](#10-evaluation--benchmarks)
11. [Quick Start (Local, Colab & Kaggle)](#11-quick-start-local-colab--kaggle)
12. [Project Structure](#12-project-structure)
13. [Demo Presets & Sample Prompts](#13-demo-presets--sample-prompts)
14. [Limitations & Future Scope](#14-limitations--future-scope)
15. [Acceptance Checklist](#15-acceptance-checklist)

---

## 1. Problem Statement & Solution

### The Problem
- **High GIS barrier:** Extracting actionable insights from Sentinel-2 optical and Sentinel-1 SAR GeoTIFFs typically requires specialized GIS software and custom scripting.
- **Sensor limitations:** Optical satellites are frequently blocked by cloud cover during critical events (such as floods), whereas SAR radar is difficult for non-experts to interpret visually.
- **Unreliable generic chatbots:** Off-the-shelf VLMs lack remote-sensing domain adaptation, do not perform quantitative pixel/geospatial analysis, hallucinate on mismatched inputs (or memorize dataset metadata like countries/climate zones), and produce no auditable execution trace.

### The SatQuery AI Solution
SatQuery AI combines a **Vision-Language Model (`Qwen2.5-VL-3B-Instruct` / `7B-Instruct`)** with **classical geospatial & computer-vision pipelines** under a **validated agentic orchestrator**:
- Accepts **single images**, **bi-temporal before/after pairs**, and **co-registered Optical–SAR pairs** (GeoTIFF, TIFF, PNG, JPEG).
- Automatically validates format, modality, band structure, dimensions, CRS, and spatial extent before routing the query to the right tool.
- Uses **plain-English, anti-hallucination prompts**, **VLM output sanitization**, and optional **LoRA adapter strength scaling** (`--adapter-scale`) to keep answers accurate and readable.
- Produces **visual evidence overlays**, **quantitative area metrics**, **confidence scores**, and **downloadable standalone HTML + JSON audit reports**.

---

## 2. Real-World Use Cases

| Domain | Mode / Tool | How SatQuery AI Helps |
|---|---|---|
| **Disaster Response & Flood Mapping** | Optical–SAR Fusion (`optsar_analyze`) | Penetrates cloud cover with SAR radar + optical cues to map standing floodwater (blue) and impacted buildings (orange) with combined and two-sensor overlap coverage percentages. |
| **Urban Planning & Encroachment Detection** | Bi-Temporal Change (`change_analyze`) | Compares before/after satellite captures to highlight new construction or clearing (red overlay) with directional brightness hints and answers *"Did built-up area increase?"* |
| **Environmental & Deforestation Tracking** | Bi-Temporal + VQA (`change_analyze`, `vqa`) | Monitors forest loss, wildfire scars, shrinking water bodies, and wetland shifts using CORINE Land Cover terminology and plain-English summaries. |
| **Infrastructure, Maritime & Agriculture** | Single-Image VQA & Captioning (`vqa`, `caption`) | Summarizes ports, waterways, croplands, and industrial zones in accessible everyday English for planners, insurers, and policymakers. |
| **Auditable Decision Support** | Agent + Report Generator | Blocks mismatched queries instead of guessing, and exports self-contained HTML reports + `trace.json` audit logs for review. |

---

## 3. System Architecture

```mermaid
flowchart TD
    U["User Input: 1-2 Satellite Images + Optional Dates/Tags + Natural-Language Query"] --> IO["I/O & Modality Engine (satquery/io.py)<br/>GeoTIFF/PNG Load • Band Resolution • Auto Modality (dB + Filename Hints)"]
    IO --> VAL["Compatibility Validator (satquery/validator.py)<br/>Mode, Modality, Size, CRS & Extent Check"]
    VAL -->|Validation Failed| ERR["Clear Conflict / Error Feedback (No Hallucination)"]
    VAL -->|Passed| ROUTER["Agentic Router (satquery/agent.py)<br/>Deterministic Intent Routing + configs/registry.yaml"]

    ROUTER --> T1["vqa<br/>Single-Image Visual QA (up to 256 tokens)"]
    ROUTER --> T2["caption<br/>Brief (64 tok) / Detailed (320 tok) Scene Caption"]
    ROUTER --> T3["change_analyze<br/>GeoTIFF Reproject + Otsu Mask + Quadrant/Brightness Hints + Dual-Image VLM"]
    ROUTER --> T4["optsar_analyze<br/>NDWI/NDBI + SAR VV/Texture Fusion + Agreement Stats + Dual-Image VLM"]

    T1 & T2 & T3 & T4 --> FUSE["Result Fuser, Output Sanitizer & Trace Logger<br/>Structured Markdown • Visual Overlay • Metrics • Confidence"]
    FUSE --> UI["Orbital Telemetry HUD (app.py, Gradio 4/5/6) / CLI (cli.py)"]
    FUSE --> REP["Audit Outputs (satquery/report.py)<br/>Standalone HTML Report (Safe Markdown + Base64 Preview) + trace.json"]
```

---

## 4. Tech Stack

| Layer | Technologies |
|---|---|
| **Vision-Language Models** | `Qwen/Qwen2.5-VL-3B-Instruct` (default) & `Qwen/Qwen2.5-VL-7B-Instruct` (via `--model`); fallbacks: `google/paligemma2-3b-pt-448`, `OpenGVLab/InternVL3-2B` |
| **Fine-Tuning / Adaptation** | PyTorch, HuggingFace `transformers`, PEFT QLoRA (`bitsandbytes` 4-bit NF4 / bf16–fp16), assistant-only loss masking, LoRA adapter scaling |
| **Inference Backends** | HuggingFace `transformers` (GPU/CPU), **Ollama** (`qwen2.5vl:3b` for 16 GB laptops), OpenAI-compatible HTTP API (`llama-server`, LM Studio, vLLM), explicit `mock` mode |
| **Geospatial & Classical CV** | `rasterio` (GeoTIFF CRS/reprojection via `rasterio.warp.reproject`), `NumPy`, `SciPy`, `scikit-image` (Otsu, morphology), `Pillow`, `opencv-python-headless` |
| **Agentic Orchestration** | Custom deterministic router, YAML tool registry (`configs/registry.yaml`), parameter validator/clipper, JSON audit tracer |
| **Interface & Reporting** | **Gradio** (`>=4.40,<7.0`) Orbital Telemetry HUD (`app.py`), CLI (`cli.py`), standalone HTML report generator with safe Markdown rendering (`satquery/report.py`) |
| **Testing & Cloud Notebooks** | `pytest` (79 tests across 8 modules), Google Colab A100/L4 real-data notebook & Kaggle T4 notebook |

---

## 5. Core Capabilities

### 1. Single-Image VQA & Captioning (`vqa`, `caption`)
- **Unified Band Resolution (`resolve_optical_bands`):** Reads GeoTIFF band descriptions (`B2`/`B3`/`B4`/`B8`/`B11` or `Blue`/`Green`/`Red`/`NIR`/`SWIR`) when present, and falls back consistently across 3-band RGB, 4–5 band BGRN(+SWIR), 12+ band Sentinel-2 L1C/L2A, and single/dual-band SAR (rendered as `R=VV, G=VH, B=VV-VH` with 2–98% percentile stretch).
- **SAR Auto-Detection (`detect_modality`):** Recognizes negative dB backscatter values as well as explicit SAR filename tokens (`sar`, `radar`, `s1`, `sentinel1`, `vv`, `vh`) for 1–2 band PNG/TIFF inputs.
- **Plain-English, Grounded Prompts:** Both `vqa` (up to `256` tokens) and `caption` (`brief`: `64` tokens; `detailed`: `320` tokens) instruct the VLM to describe only directly visible features in clear everyday English and never guess countries, seasons, square-meter areas, or climate zones.

### 2. Bi-Temporal Change Detection (`change_analyze`)
- **Geospatial Co-Registration:** Reprojects GeoTIFFs onto Image 1's exact CRS/transform grid via `rasterio.warp.reproject` (bilinear) when CRS/transforms exist, or aligns image dimensions and band counts cleanly.
- **Classical Change Pipeline:** Joint per-band radiometric normalization → NaN-safe multi-channel absolute difference → Gaussian smoothing (`sigma=1.5`) → adaptive Otsu thresholding on valid pixels (or clamped `diff_threshold ∈ [0.1, 0.5]`) → morphological open/close (`disk(2)`) and tiny-blob removal (`min_blob_area=50`).
- **Grounded Dual-Image VLM Narration (280 tokens):** Computes quadrant change concentrations (`upper-left`, `upper-right`, `lower-left`, `lower-right`), per-pixel bidirectional brightness deltas (bright → dark vs. dark → bright so opposing changes do not cancel out), and optional acquisition dates (`dates`) to prevent change-direction errors.
- **Visual Evidence:** Translucent **red overlay** (`#FF0000`, `alpha=0.45`) rendered over the aligned "after" image with exact `change_pct`, `changed_pixels`, and `threshold_used`.

### 3. Optical–SAR Multi-Sensor Fusion (`optsar_analyze`)
- **Optical Feature Extraction:**
  - *Water:* **NDWI** = `(Green - NIR) / (Green + NIR)` when NIR exists, with a blue-ratio RGB fallback (`b / (r+g+b) > 0.38` and `b > 1.1*r`).
  - *Built-up:* **NDBI** = `(SWIR - NIR) / (SWIR + NIR)` when SWIR exists, with low-NDVI + brightness fallback on 4-band imagery and brightness fallback on 3-band RGB.
- **SAR Feature Extraction (Sentinel-1 VV):**
  - *Water:* NaN-safe Otsu thresholding on the lower mode of VV backscatter to isolate specular reflection from calm water.
  - *Built-up:* High VV backscatter (`> 75th percentile`) combined with high local spatial texture (`5×5` std `> 70th percentile`) to capture double-bounce corner reflections from structures.
- **Sensor Fusion & Agreement:** Combines both sensors (`opt | sar`), computes direct two-sensor overlap (`opt & sar`) and agreement ratios (`water_agreement_ratio`, `built_up_agreement_ratio`), calibrates confidence accordingly, and renders a dual-color overlay: **Blue** (`#1E90FF`) for water and **Orange** (`#FF8C00`) for built-up infrastructure.
- **Dual-Image VLM Narration (320 tokens):** Explicitly distinguishes combined fused estimates from two-sensor overlap percentages and summarizes what the optical view and radar view each contributed.

---

## 6. Remote-Sensing VLM Adaptation (QLoRA)

SatQuery AI includes two complementary training paths built on the same QLoRA trainer ([`training/finetune_lora.py`](training/finetune_lora.py)):

1. **Real-Data `BigEarthNet.txt` + BigEarthNet v2.0 Pipeline ([`notebooks/colab_real_bigearthnet_finetune.ipynb`](notebooks/colab_real_bigearthnet_finetune.ipynb)):**
   - Downloads real 12-channel Sentinel-2 + Sentinel-1 Parquet shards from [`tanishas14/benvqa-shards`](https://huggingface.co/datasets/tanishas14/benvqa-shards) (~200 MB per shard, zero image leakage across train/val patch splits).
   - Strips European country, season, square-meter area, and climate-zone boilerplate from captions so the adapter learns visual land-cover concepts rather than rigid geographic templates.
   - Fine-tunes `Qwen/Qwen2.5-VL-7B-Instruct` on Colab A100/L4 (`--lr 5e-5`, 1 epoch, effective batch size 8) and runs a **3-way A/B benchmark** (Base 7B vs. Synthetic Adapter vs. Real-Data Adapter) on held-out satellite patches.
2. **Local / Kaggle 19-Class CORINE Builder ([`data/prepare_bigearthnet_txt.py`](data/prepare_bigearthnet_txt.py) + [`notebooks/kaggle_satquery.ipynb`](notebooks/kaggle_satquery.ipynb)):**
   - Builds chat-format JSONL pairs (`caption`, `scene_description`, `vqa_water`, `vqa_urban`, `vqa_landcover`, `vqa_rsvqa`) across the harmonized **19-class CORINE Land Cover (CLC 2018)** taxonomy, supporting real BigEarthNet metadata archives plus a schema-faithful synthetic fallback.

### QLoRA Training Architecture (`training/finetune_lora.py`)

| Parameter / Feature | Value / Behavior |
|---|---|
| Default Base Model | `Qwen/Qwen2.5-VL-3B-Instruct` (supports `--model-name Qwen/Qwen2.5-VL-7B-Instruct`) |
| Quantization & Precision | 4-bit NF4 (`bitsandbytes`, double-quant) + bf16 (Ampere+) or fp16 + `GradScaler` (Tesla T4) |
| LoRA Config | $r = 16$, $\alpha = 32$, dropout $= 0.05$ across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Multimodal Collation | Real image+chat collation via `AutoProcessor` with assistant-only `-100` loss masking and `truncation=False` (prevents `<\|image_pad\|>` mismatch crashes) |
| Memory & Stability | Non-reentrant gradient checkpointing, `enable_input_require_grads()`, cosine LR schedule with warmup, gradient clipping (`max_norm=1.0`) |
| Optional Merge Export | `--merge-and-save <dir>` reloads clean fp16 base weights and merges LoRA for GGUF / Ollama export |
| Strict Safety Guard | Refuses silent CPU proxy fallback unless `--allow-proxy` is explicitly passed for unit tests |

> **Safe Adapter Loading & Strength Scaling (`satquery/vlm.py`):**
> - `is_compatible_peft_adapter()` validates every adapter before loading—automatically skipping placeholder `QwenDecoderLayerProxy` checkpoints or mismatched base-model adapters.
> - `--adapter-scale <float>` / `SATQUERY_ADAPTER_SCALE` scales LoRA module weights at load time (e.g., `0.25` preserves remote-sensing domain vocabulary while preventing memorized BigEarthNet geographic templates; `0` or `--no-adapter` runs pure base weights).

---

## 7. Agentic Orchestration, Validation & Reporting

### Tool Registry (`configs/registry.yaml`)
Every tool and its permitted parameter bounds are strictly enforced by `validate_params()`:
- `vqa` — `single_image` (`max_new_tokens: [16, 256]`)
- `caption` — `single_image` (`detail: [brief, detailed]`)
- `change_analyze` — `bitemporal` (`mode: [describe, vqa]`, `diff_threshold: [0.1, 0.5]`)
- `optsar_analyze` — `optical_sar` (`targets: [built_up, water, both]`)

### Deterministic Routing & Conflict Prevention (`satquery/agent.py`)
1. Explicit operational modes (`single`, `bitemporal`, `optical_sar`) enforce compatible image counts and reject contradictory intents (e.g., a change query under `optical_sar` mode).
2. In `auto` mode:
   - Change keywords (`change`, `before`, `after`, `increase`, `decrease`, `deforestation`, etc.) → `change_analyze` (conflicts cleanly if only 1 image was uploaded).
   - Two-sensor fusion keywords (`optical and SAR`, `both sensors`, `complementary`, etc.) or SAR keywords with 2 images → `optsar_analyze` (conflicts cleanly if only 1 image was uploaded, while allowing single-image SAR questions to route to `vqa`).
   - Neutral 2-image queries auto-route to `optsar_analyze` for optical+SAR pairs or `change_analyze` for same-modality pairs.
   - Single image + description/caption/overview keywords → `caption`; otherwise → `vqa`.
3. **Smart Parameter Inference:** When callers omit optional parameters, the agent infers `caption` `detail` (`brief` vs. `detailed`), `change_analyze` `mode` (`vqa` for direct questions starting with `has/is/are/did/does/how/where`, else `describe`), and `optsar_analyze` `targets` (`water`, `built_up`, or `both`), and forwards optional acquisition `dates` to tools and traces.

### Auditable Reports (`satquery/report.py`)
Every analysis run automatically exports:
- **Standalone HTML Report (`satquery_report.html`):** Self-contained HTML with safe escaped Markdown-to-HTML rendering (`_render_markdown_safe` supporting headings, blockquotes, lists, Markdown tables, bold, and inline code), embedded base64 visual overlay (or rendered input scene preview for single-image tasks), confidence bar, VLM backend badge, acquisition dates, explicit mock-mode warning banner when applicable, geospatial metrics table, execution step timings, and collapsible raw JSON trace.
- **Structured JSON Trace (`trace.json`):** Machine-readable audit record of inputs, validation messages, selected tool, clamped parameters, VLM backend/mock status, latency, confidence, and stats.

---

## 8. Interactive Web Interface (Orbital Telemetry HUD) & CLI

### Gradio Web App (`app.py`)
- **Orbital Telemetry HUD Theme:** Deep-space dark console (`Space Grotesk`, `Inter`, `JetBrains Mono`) with cyan optical and amber SAR status pills, compatible with Gradio 4, 5, and 6.
- **1-Click Demo Presets:** Instantly load `Demo: Single Optical`, `Demo: Bi-Temporal Pair`, or `Demo: Optical-SAR Pair` with matching files, operational mode, modality tags, and prompt.
- **Live Compatibility Pre-Check:** Inspects modality, band count, spatial dimensions, CRS, and spatial extents immediately on upload or mode/tag change.
- **Optional Metadata Controls:** Per-image modality overrides (`auto`, `optical`, `sar`) and acquisition dates (`YYYY-MM-DD`).
- **Structured Analysis Card & Sanitizer:** Cleans stray code fences, malformed pipe-table fragments, and repeated phrases; escapes `~` to prevent Markdown strikethrough; formats responses into clear summary callouts, bulleted findings, and measured scene tables.
- **Visual Evidence & Audit Exports:** Displays computed red/blue/orange overlays (or rendered input previews for single-image tasks), confidence score meter, execution trace summary, and one-click HTML report & JSON trace downloads.

### Command-Line Interface (`cli.py`)
```bash
# Single-image VQA
python cli.py vqa demo/single_optical.png "What land cover is visible?" --max-tokens 128

# Single-image captioning (brief or detailed)
python cli.py caption demo/single_optical.png --detail detailed

# Explicitly select backend, device, or LoRA adapter
python cli.py vqa demo/single_optical.png "Is there water?" --backend ollama
python cli.py caption demo/single_optical.png --detail brief --backend transformers --adapter models/lora_adapter
```

---

## 9. Configuration, CLI Flags & Environment Variables

### `app.py` Launch Flags
| Flag | Description |
|---|---|
| `--share` | Generate a public `gradio.live` URL (auto-enabled on Kaggle). |
| `--port <int>` / `--server-name <host>` | Bind address and port (default `127.0.0.1:7860`). |
| `--backend {auto,ollama,openai,transformers,mock}` | Override VLM backend (`auto` prefers Ollama on CPU laptops and `transformers` on CUDA GPUs). |
| `--model <hf_id>` | Override HuggingFace model ID (e.g., `Qwen/Qwen2.5-VL-7B-Instruct`). |
| `--adapter <dir>` | Path to a PEFT LoRA adapter directory. |
| `--adapter-scale <float>` | Scale LoRA adapter strength (e.g., `0.25` blends domain tuning without rigid templates; `0` disables). |
| `--no-adapter` | Disable auto-loading `models/lora_adapter` and use clean base weights. |
| `--preload` | Pre-load the VLM into GPU/RAM at startup so the first query is fast. |
| `--no-4bit` | Load weights in `bfloat16`/`float16` instead of 4-bit NF4 (faster inference on 16–40 GB GPUs). |

### Environment Variables
| Variable | Purpose |
|---|---|
| `SATQUERY_VLM_BACKEND` | Backend selector: `auto`, `ollama`, `openai`, `transformers`, or `mock`. |
| `SATQUERY_MODEL` | HuggingFace model ID (default: `Qwen/Qwen2.5-VL-3B-Instruct`). |
| `SATQUERY_ADAPTER` | Path to PEFT LoRA adapter directory (default auto-check: `models/lora_adapter`). |
| `SATQUERY_ADAPTER_SCALE` | Multiplier for LoRA layer scaling (default: `1.0`; `<= 0` disables adapter). |
| `SATQUERY_DISABLE_ADAPTER` | Set to `1` / `true` to disable LoRA adapters completely. |
| `SATQUERY_USE_4BIT` | Set to `0` / `false` to disable 4-bit NF4 quantization on CUDA. |
| `SATQUERY_MAX_PIXELS` | Override VLM image pixel cap (default: `672×672` on CUDA, `448×448` on CPU). |
| `SATQUERY_OLLAMA_URL` / `SATQUERY_OLLAMA_MODEL` | Ollama server URL (default `http://127.0.0.1:11434`) and tag (default `qwen2.5vl:3b`). |
| `SATQUERY_OPENAI_BASE_URL` / `SATQUERY_OPENAI_MODEL` / `SATQUERY_OPENAI_API_KEY` | Configuration for OpenAI-compatible multimodal servers (`llama-server`, LM Studio, vLLM). |
| `SATQUERY_MOCK_VLM` | Set to `1` to opt into deterministic offline mock mode for testing. |

---

## 10. Evaluation & Benchmarks

Run the automated test suite and evaluation harness:
```bash
# Fast unit & integration tests (no model download required)
python -m pytest tests -m "not slow"

# Full evaluation harness (supports --backend mock|ollama|transformers|openai)
python eval/quick_eval.py --backend mock
```

| Evaluation Metric | Result | Reference / Notes |
|---|---|---|
| **Agent Router Accuracy** | **100.0%** (26 / 26 queries) | Deterministic router benchmark ([`docs/eval_results.json`](docs/eval_results.json)) |
| **Bi-Temporal Change Detection IoU** | **0.9937** (Target $\ge 0.80$: **PASS**) | 10-pair synthetic benchmark ([`docs/eval_results.json`](docs/eval_results.json)) |
| **VQA Accuracy (Eval Harness)** | **40.0% → 50.0%** (+10.0% gain) | BigEarthNet.txt subset ($n=5$, [`docs/eval_results.json`](docs/eval_results.json), `--backend mock`) |
| **Caption BLEU-2 (Eval Harness)** | **0.0747 → 0.0889** (+1.4% gain) | BigEarthNet.txt subset ($n=3$, [`docs/eval_results.json`](docs/eval_results.json), `--backend mock`) |
| **Automated Test Suite** | **79 tests across 8 modules** | 76 fast tests (`pytest -m "not slow"`) + 3 `@pytest.mark.slow` live-VLM integration tests |

---

## 11. Quick Start (Local, Colab & Kaggle)

### Option A: Local Setup (CPU Laptop + Ollama)
```bash
git clone https://github.com/NizzyStark/SatQuery.git
cd SatQuery
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest tests -m "not slow"

# Recommended on 16 GB laptops (~2.8 GB RAM):
ollama pull qwen2.5vl:3b

python app.py
```

### Option B: Google Colab (A100 / L4 / T4 GPU — Recommended)
- **Full Real-Data Fine-Tuning + A/B Benchmark + Orbital HUD:** Open [`notebooks/colab_real_bigearthnet_finetune.ipynb`](notebooks/colab_real_bigearthnet_finetune.ipynb) on an **A100 (40 GB)** or **L4 (24 GB)** runtime to download real `BigEarthNet.txt` + BigEarthNet v2.0 Parquet shards, fine-tune `Qwen/Qwen2.5-VL-7B-Instruct`, compare Base vs. Fine-Tuned adapters, and launch the Gradio HUD with `--adapter-scale 0.25`.
- **Quick Live Demo on T4 / L4 / A100:**
  ```bash
  !git clone https://github.com/NizzyStark/SatQuery.git /content/SatQuery
  %cd /content/SatQuery
  !pip uninstall -y kernels
  !pip install -q -U transformers peft accelerate qwen-vl-utils gradio rasterio scipy scikit-image pillow pyyaml
  !pip install -q -e . --no-deps

  # Launch Orbital Telemetry HUD with preloaded fp16/bf16 Qwen2.5-VL-3B (or swap to 7B on L4/A100)
  !python app.py --share --backend transformers --preload --no-4bit
  ```

### Option C: Kaggle GPU (T4 — 3B QLoRA Training + Demo)
Open [`notebooks/kaggle_satquery.ipynb`](notebooks/kaggle_satquery.ipynb) with **GPU T4** enabled to:
1. Build the BigEarthNet chat dataset (`data/prepare_bigearthnet_txt.py`).
2. Run 4-bit QLoRA fine-tuning on `Qwen/Qwen2.5-VL-3B-Instruct` (`training/finetune_lora.py`).
3. Evaluate before/after metrics (`eval/quick_eval.py`), package `satquery_adapter.zip`, and optionally launch the public Gradio app (`python app.py --share --backend transformers`).

---

## 12. Project Structure

```text
SatQuery/
├── app.py                                       # Gradio Orbital Telemetry HUD web dashboard
├── cli.py                                       # Terminal CLI for single-image VQA & captioning
├── pyproject.toml                               # Package metadata & pytest markers
├── requirements.txt                             # Pinned dependencies
├── configs/
│   └── registry.yaml                            # Allowed tools & parameter bounds
├── satquery/
│   ├── __init__.py                              # Package version
│   ├── io.py                                    # GeoTIFF/PNG loading, band resolution, SAR detection, overlays
│   ├── validator.py                             # Input compatibility, CRS & parameter validator
│   ├── vlm.py                                   # Multi-backend VLM wrapper (HF, Ollama, OpenAI, Mock) + adapter scaling
│   ├── tools.py                                 # vqa, caption, change_analyze, optsar_analyze
│   ├── agent.py                                 # Deterministic router, conflict checker, trace logger
│   └── report.py                                # Standalone HTML (safe Markdown + base64) & JSON trace exporter
├── data/
│   └── prepare_bigearthnet_txt.py               # BigEarthNet 19-class CORINE chat dataset builder
├── training/
│   ├── finetune_lora.py                         # QLoRA fine-tuning pipeline (Qwen2.5-VL-3B / 7B) + fp16 merge export
│   └── training_log.json                        # Recorded training metrics
├── models/lora_adapter/                         # PEFT LoRA adapter config, weights & model card
├── notebooks/
│   ├── colab_real_bigearthnet_finetune.ipynb    # Real BigEarthNet.txt 7B QLoRA, 3-way A/B eval & HUD launcher
│   └── kaggle_satquery.ipynb                    # End-to-end Kaggle T4 GPU 3B QLoRA & demo notebook
├── eval/
│   └── quick_eval.py                            # Automated router, VQA, caption BLEU-2 & change IoU evaluator
├── docs/                                        # Baseline, post-finetune & evaluation JSON logs
├── demo/                                        # Built-in optical, bi-temporal & optical-SAR demo imagery
├── stitch_frontend_extracted/                   # Orbital Telemetry HUD design spec & static HTML mockup
├── SatQuery.html                                # Standalone Orbital HUD landing concept
└── tests/                                       # 8 pytest test modules (79 tests total)
```

---

## 13. Demo Presets & Sample Prompts

| Mode | Built-in Demo Files (`demo/`) | Sample Query to Show in Demo |
|---|---|---|
| **Single Optical** | `demo/single_optical.png` | *"Describe the land-cover and major objects visible in this image."* |
| **Bi-Temporal Change** | `demo/bitemporal_before.png` + `demo/bitemporal_after.png` | *"What changed between these two dates, and where did the change occur?"* |
| **Optical–SAR Fusion** | `demo/optsar_optical.png` + `demo/optsar_sar.png` | *"Use the optical and SAR images together to identify built-up and water-covered regions."* |

Real-world Sentinel-2 (Optical) & Sentinel-1 (SAR) GeoTIFF pairs can also be exported directly from [Copernicus Browser](https://browser.dataspace.copernicus.eu/) (Analytical → `TIFF 32-bit float`, `EPSG:4326`, `Clip extra bands: ON`).

---

## 14. Limitations & Future Scope

### Current Scope / Limitations
- **Stateless queries:** Each query runs independently on the uploaded image(s) without multi-turn conversational memory.
- **Classical pixel baselines:** Change detection and optical–SAR masks use classical indices (Otsu, NDWI/NDBI, VV backscatter/texture) rather than dedicated deep segmentation backbones.
- **Repository placeholder adapter:** The tracked `models/lora_adapter/` contains a small CPU proxy placeholder (`QwenDecoderLayerProxy`) that `VLMClient` safely skips; run the Colab or Kaggle GPU notebook to train and attach a real QLoRA adapter.

### Future Enhancements
- **Multi-turn conversational memory** for iterative follow-up analysis on the same scene.
- **Text-guided spatial grounding & segmentation** (e.g., SAM / bounding-box highlighting).
- **Direct satellite API ingestion** (Copernicus STAC / Google Earth Engine) by coordinates and date range.
- **Learned multi-sensor encoders** (e.g., DOFA / CROMA) and PDF/GeoJSON vector exports.

---

## 15. Acceptance Checklist

- [x] GeoTIFF/TIFF upload works; PNG/JPEG accepted for benchmark samples
- [x] Compatibility check gives clear messages (modality, bands, size, CRS, extent)
- [x] QLoRA fine-tuning pipeline built for BigEarthNet 19-class & real `BigEarthNet.txt` Parquet shards with training logs, adapter compatibility checks, and `--adapter-scale`
- [x] Single-image VQA works (`max_new_tokens: [16, 256]`)
- [x] Single-image Captioning works (`brief` & `detailed`)
- [x] Bi-temporal change description / change-VQA works with geospatial reprojection, red change overlay, brightness direction hints & `change_pct`
- [x] Optical–SAR analysis produces blue/orange water & built-up overlay with combined vs. two-sensor overlap agreement stats
- [x] Agent routes automatically via tool registry; conflict checks prevent guessing; trace logs every step
- [x] Confidence score, sanitized structured Markdown output, and visual evidence shown for each result
- [x] Downloadable standalone HTML report (safe Markdown + embedded base64 preview/overlay) and JSON trace
- [x] Orbital Telemetry HUD Gradio dashboard, CLI, automated `pytest` suite (79 tests), and Colab/Kaggle GPU notebooks
