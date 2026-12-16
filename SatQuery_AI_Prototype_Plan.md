# SatQuery AI — Prototype Plan (for Antigravity)

> Goal: a working end-to-end prototype, not the full system. One VLM, a few lightweight tools, a rule-based agent, a simple GUI. Keep every piece small and runnable.

---

## 1. Scope

### Keep (the minimum that still satisfies the problem statement)

| Feature | Prototype approach |
|---|---|
| Remote-sensing adaptation | Short LoRA fine-tune of one VLM on a **small subset** of BigEarthNet.txt |
| Single-image VQA | Fine-tuned VLM |
| One extra single-image task | **Captioning** (same VLM, different prompt) |
| Change analysis (bi-temporal) | Classical change map + VLM change description / change-VQA (2 images in one prompt) |
| Optical–SAR analysis | NDWI + SAR backscatter threshold + simple fusion, VLM narrates the result |
| Agentic orchestration | Rule-based router + tool registry + execution trace (JSON) |
| GUI | Gradio app with upload, query, result, trace |

### Cut for the prototype

- Text-guided grounding and SAM
- Separate controller LLM (use rules; optional: reuse the VLM for ambiguous queries)
- Pretrained change-detection networks (ChangeFormer, BIT, etc.)
- DOFA / CROMA encoders and Stage 3 optical–SAR fine-tuning
- PDF reports (export HTML or JSON instead)
- Full benchmark evaluation (use small test subsets only)
- Confidence calibration (use a simple heuristic)

---

## 2. Models (just two)

| Role | Model | Notes |
|---|---|---|
| Main VLM | **Qwen2.5-VL-3B-Instruct** | Fits on 16 GB GPU with 4-bit LoRA; supports multiple images per prompt. Use 7B only if you have 24 GB+ |
| Reference (optional) | GeoChat or EarthDial | Only to compare outputs or copy prompt/data formats. Do not integrate |

Fallback if Qwen2.5-VL fails to load: PaliGemma 2 (3B) or InternVL3-2B. Verify the checkpoint and licence on Hugging Face first.

No other pretrained models. Everything else is classical (NumPy / rasterio / scikit-image / OpenCV).

---

## 3. Architecture

```
Gradio UI ──▶ Agent (router → validator → executor → fuser → trace)
                        │
      ┌─────────────────┼──────────────────────────┐
      ▼                 ▼                          ▼
  vlm_vqa /         change_analyze             optsar_analyze
  vlm_caption       (differencing map +        (NDWI + SAR threshold
  (Qwen2.5-VL       VLM description/VQA)        + fusion + VLM narration)
   + LoRA)
```

---

## 4. Repo structure

```
satquery-proto/
├── README.md
├── requirements.txt
├── configs/registry.yaml
├── data/prepare_bigearthnet_txt.py     # build small instruction JSONL
├── training/finetune_lora.py           # one script, one run
├── satquery/
│   ├── io.py                # load GeoTIFF/TIFF/PNG/JPEG, render to RGB
│   ├── validator.py         # image count, modality, size, CRS check
│   ├── vlm.py               # load Qwen2.5-VL (+ adapter), generate()
│   ├── tools.py             # vqa, caption, change_analyze, optsar_analyze
│   ├── agent.py             # router, executor, fuser, trace
│   └── report.py            # HTML/JSON export
├── app.py                   # Gradio UI
├── eval/quick_eval.py       # small-subset checks
├── tests/
└── demo/                    # 1 single, 1 optical–SAR pair, 1 bi-temporal pair
```

---

## 5. Tool registry (`configs/registry.yaml`)

```yaml
tools:
  vqa:            {inputs: single_image,  params: {max_new_tokens: [16, 128]}}
  caption:        {inputs: single_image,  params: {detail: [brief, detailed]}}
  change_analyze: {inputs: bitemporal,    params: {mode: [describe, vqa], diff_threshold: [0.1, 0.5]}}
  optsar_analyze: {inputs: optical_sar,   params: {targets: [built_up, water, both]}}
```

Every tool returns: `{tool, text, overlay_png, confidence, params_used, latency_s}`.

---

## 6. Implementation steps

### Step 1 — Scaffold and I/O (small)
- Loaders with rasterio (GeoTIFF/TIFF) and Pillow (PNG/JPEG).
- Render Sentinel-2 to true-colour (B4, B3, B2) and Sentinel-1 to a 3-channel image (VV, VH, VV/VH) with percentile stretch.
- Validator: checks image count, modality (by band count/metadata or user tag), matching size/CRS for pairs. Returns clear pass/fail messages.

### Step 2 — Baseline VLM
- Load Qwen2.5-VL-3B (4-bit). Implement `generate(images, prompt)` with support for 1–2 images.
- Zero-shot VQA and captioning working in a notebook/CLI. Save outputs as the "before fine-tuning" baseline.

### Step 3 — Small fine-tune
- Inspect the BigEarthNet.txt schema first. Convert ~5k–20k samples to chat-format JSONL: caption prompts, scene-description prompts, and simple VQA prompts (e.g., "Is there water?" derived from labels).
- Optionally mix in ~2k samples from VRSBench or RSVQA if available.
- LoRA (r=16, QLoRA 4-bit, 1–2 epochs, max image size ~448 px). Save the adapter and the training log.
- Re-run the Step 2 prompts with the adapter and compare.

### Step 4 — Change tool
- Align the two images (resize to the same size; check CRS if GeoTIFF).
- Change map: absolute difference → Gaussian blur → Otsu/threshold → morphological cleanup. Overlay in red.
- Send both images (and optionally the overlay) to the VLM with a prompt like: "Image 1 is earlier, Image 2 is later. Describe what changed." For VQA mode, append the user question.
- Report change percentage from the mask (supports "increased / decreased / unchanged" style answers using simple rules on the built-up or water index when available).

### Step 5 — Optical–SAR tool
- Optical: NDWI (needs green + NIR); if only RGB is available, fall back to a simple colour-based water heuristic and flag lower confidence.
- SAR: water = low VV backscatter (Otsu on dB image); built-up = high backscatter.
- Fusion: water = optical water AND SAR water (high confidence), either one (medium); built-up from SAR high backscatter plus optical brightness/NDBI if SWIR is available.
- Colour-coded overlay (blue = water, orange = built-up) plus area percentages; pass the stats to the VLM for a short narration.

### Step 6 — Agent
- **Router (rules):** keywords + input configuration.
  - 2 images tagged bi-temporal, or query contains "change/changed/between dates" → `change_analyze`
  - optical + SAR pair, or query contains "SAR/optical together" → `optsar_analyze`
  - single image, query contains "describe/caption" → `caption`; otherwise → `vqa`
- **Executor:** validates params against the registry, runs the tool, catches errors.
- **Fuser:** combines text + overlay + stats; confidence = VLM answer token probability, adjusted up if index evidence agrees with the answer.
- **Trace:** write `trace.json` with task, tools, params, inputs, timings, outputs.
- Optional stretch: if no rule matches, ask the VLM to pick one tool name from the registry (constrain output to the list).

### Step 7 — GUI
- Gradio app: upload 1–2 files, mode dropdown (Auto / Single / Optical–SAR / Bi-temporal), query box with the five example queries as buttons.
- Show: answer, overlay image, confidence, execution summary (from trace), and a **download** button for the HTML/JSON report.

### Step 8 — Quick evaluation and demo
- 100–200 samples each from RSVQA and VRSBench (or the test split of whatever you have): report baseline vs fine-tuned accuracy.
- A handful of CDVQA samples through the change tool for a sanity check.
- Qualitative demo: the three sample inputs in `demo/` with the five representative queries, plus a screenshot or short recording.
- 20–30 hand-written queries to check router accuracy.

---

## 7. Acceptance checklist (prototype)

- [ ] Upload and compatibility check for GeoTIFF/TIFF (and PNG/JPEG for benchmark samples)
- [ ] LoRA adapter trained on a BigEarthNet.txt subset, with log, and before/after comparison
- [ ] VQA works
- [ ] Captioning works
- [ ] Bi-temporal change description / change-VQA works with a change overlay
- [ ] Optical–SAR pair gives water/built-up overlay and a short explanation
- [ ] Agent auto-selects the tool; trace shows task, tool, params, outputs
- [ ] Confidence value and visual evidence shown
- [ ] Downloadable report (HTML/JSON)
- [ ] README with setup and demo steps

---

## 8. Suggested timeline (adjust to your deadline)

| Block | Work |
|---|---|
| 1 | Scaffold, I/O, validator, Gradio shell |
| 2 | Baseline VLM, VQA + caption tools |
| 3 | Data prep + LoRA fine-tune (run training in the background while building tools) |
| 4 | Change tool + optical–SAR tool |
| 5 | Agent + trace + report, connect to UI |
| 6 | Quick eval, demo files, README |

If time runs out, drop in this order: HTML report → hand-written router tests → captioning polish. Do not drop the fine-tune, change tool, optical–SAR tool, or trace.

---

## 9. Prompts to give Antigravity

**1:** "Read `SatQuery_AI_Prototype_Plan.md`. Create the repo scaffold from section 4, `requirements.txt`, and `configs/registry.yaml`. Implement `satquery/io.py` and `validator.py` with unit tests on synthetic rasters."

**2:** "Implement `satquery/vlm.py` to load Qwen2.5-VL-3B in 4-bit with an optional LoRA adapter, supporting 1–2 images per prompt. Add `vqa` and `caption` tools in `tools.py` and a CLI to test them."

**3:** "Inspect the BigEarthNet.txt format, then write `data/prepare_bigearthnet_txt.py` to produce a chat-format JSONL subset and `training/finetune_lora.py` for a short QLoRA run. Log results."

**4:** "Implement `change_analyze` and `optsar_analyze` in `tools.py` as described in steps 4 and 5, each returning text, overlay image, stats, and confidence."

**5:** "Implement `agent.py` (rule-based router, executor with registry param validation, fuser, trace) and `app.py` (Gradio UI with upload, query, results, trace view, report download)."

**6:** "Write `eval/quick_eval.py` for small-subset VQA/caption comparison (baseline vs adapter) and a router test with 20–30 labelled queries. Add `demo/` samples and finalise the README."
