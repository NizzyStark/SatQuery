# SatQuery AI — Implementation Plan (for Antigravity)

> Build an agentic vision-language assistant for single, optical–SAR, and bi-temporal remote-sensing imagery, with a web GUI. Work phase by phase. After each phase, run its tests and only then move on.

---

## 0. Ground rules for the agent

1. Every claim in the problem statement must map to a **demonstrable feature** (see the Acceptance Checklist, section 12).
2. A generic VLM is **not enough**. At least one component must be fine-tuned on BigEarthNet.txt (or other open RS data). Log the training run and keep the adapter weights.
3. The controller may only call tools from a **predefined registry** with **whitelisted parameters**. Only the observable execution trace is judged.
4. Prefer small, working, tested increments. No placeholder tools in the final demo.
5. Pin all dependency versions. Keep a `README.md` with setup, run, and demo steps.
6. Verify every model name, checkpoint, license, and dataset link on Hugging Face / GitHub before using it. Do not assume it exists.

---

## 1. Capabilities to deliver

| # | Capability | Input | Output |
|---|-----------|-------|--------|
| A | Single-image VQA (mandatory) | 1 optical/MS or SAR image + question | Answer + confidence |
| B | Captioning **or** text-guided grounding (implement both if time allows) | 1 image + prompt | Caption / box + mask overlay |
| C | Change description + change-VQA (mandatory) | Bi-temporal pair + question | Text answer + change map (when possible) |
| D | Optical–SAR joint analysis (mandatory) | Co-registered optical + SAR | Built-up / water map + explanation |
| E | Agentic orchestration (mandatory) | Any of the above + NL query | Task routing, tool trace, evidence |
| F | Report export | All results | PDF/HTML with images, text, trace |

---

## 2. Architecture

```
 ┌────────────┐   ┌───────────────────┐   ┌────────────────────────┐
 │  Web GUI   │──▶│  FastAPI backend  │──▶│  Agent Controller      │
 │ (upload,   │   │  /upload /query   │   │  1. Task classifier    │
 │  query,    │◀──│  /report /trace   │   │  2. Input validator    │
 │  results)  │   └───────────────────┘   │  3. Planner (registry) │
 └────────────┘                           │  4. Executor           │
                                          │  5. Fusion + confidence│
                                          │  6. Trace logger       │
                                          └──────────┬─────────────┘
                                                     │ tool calls
        ┌───────────────┬───────────────┬────────────┴──┬───────────────┐
        ▼               ▼               ▼               ▼               ▼
   rs_vqa          rs_caption      rs_ground       change_analyze   optsar_analyze
 (fine-tuned     (same VLM,      (VLM boxes +    (CD model +      (spectral idx +
  VLM, LoRA)      caption mode)   SAM mask)       change-VQA VLM)  SAR + fusion)
```

**Key design choice:** one shared fine-tuned VLM serves VQA, captioning, grounding, and change-VQA via different prompts and image inputs. Specialist models handle pixel-level work (change maps, masks, optical–SAR indices). This keeps GPU memory manageable.

---

## 3. Recommended pretrained models

Pick the **primary** unless it fails verification; keep the fallback.

### 3.1 Backbone VLM (to fine-tune with LoRA/QLoRA)

| Role | Primary | Fallbacks |
|------|---------|-----------|
| Main VLM (VQA, caption, change-VQA, grounding) | **Qwen2.5-VL-7B-Instruct** (or Qwen2.5-VL-3B if GPU < 24 GB) | InternVL3 (2B/8B), LLaVA-OneVision-7B, PaliGemma 2 (3B) |

Why Qwen2.5-VL: handles multiple images per prompt (needed for bi-temporal and optical–SAR), outputs bounding boxes natively (grounding), and has good LoRA tooling (LLaMA-Factory, ms-swift, TRL, Unsloth).

### 3.2 Remote-sensing-specific models (use for init, comparison, or as tools)

| Model | Use | Notes |
|-------|-----|-------|
| **GeoChat** | RS VQA / grounding baseline, data format reference | LLaVA-based, trained on RS instruction data |
| **EarthDial** | Multispectral, multi-temporal, SAR dialogue | Closest to this problem; check weights/licence |
| **TEOChat** | Temporal (bi-temporal) RS chat | Good change-VQA reference |
| **RemoteCLIP / GeoRSCLIP / SkyCLIP** | RS image–text embeddings for retrieval, zero-shot, confidence | Useful for the BigEarthNet.txt image–text alignment step |
| **DOFA** | Multimodal foundation encoder (optical, SAR, MS) | Strong choice for optical–SAR features |
| **CROMA / SatMAE / Prithvi-EO** | Optical–SAR / multispectral encoders | Optional, for the fusion tool |

### 3.3 Pixel-level specialist tools

| Task | Model/Method | Fallback |
|------|-------------|----------|
| Text-guided mask | VLM box → **SAM 2 / SAM** mask | Florence-2 or GroundingDINO → SAM |
| Change detection (map) | **ChangeFormer / BIT / SNUNet-CD** (pretrained on LEVIR-CD or similar) | Classical: image differencing + Otsu |
| Water extraction (optical) | NDWI / MNDWI index + threshold | — |
| Built-up extraction (optical) | NDBI / NDBI-based or small segmentation head | — |
| Water extraction (SAR) | VV/VH backscatter threshold (Otsu) | — |
| Built-up (SAR) | High backscatter + texture (GLCM) | — |
| Optical–SAR fusion | Rule-based fusion of the above + DOFA/CROMA features → light classifier | — |

### 3.4 Controller LLM (task routing)

| Option | Notes |
|--------|-------|
| **Qwen2.5-7B-Instruct** or **Qwen3-8B** | Local, supports function-calling, JSON output |
| Llama 3.1 8B Instruct | Alternative |
| Qwen2.5-3B / Phi-3.5-mini | If GPU is tight |
| Reuse the Qwen2.5-VL text path | Saves memory; use it as the controller too |

**Make routing robust:** use JSON-schema-constrained decoding (vLLM guided decoding, Outlines, or `response_format`), plus a **keyword/rule-based fallback router**. The controller must never pass parameters outside the whitelist.

---

## 4. Data and fine-tuning plan

### 4.1 Datasets

| Dataset | Purpose |
|---------|---------|
| **BigEarthNet.txt** (primary) | Image–text adaptation for Sentinel-1/2 multisensor |
| BigEarthNet-MM (S1+S2) | Paired optical–SAR patches, labels (for fusion tool and QA generation) |
| **VRSBench** | Captioning, grounding, VQA train/eval |
| **RSVQA** (LR / HR) | VQA eval and extra training |
| **CDVQA** | Change-VQA train/eval |
| LEVIR-CD / SECOND / OSCD (optional) | Change-map tool training/eval |
| SEN12MS / SEN1Floods11 (optional) | Optical–SAR water/built-up evidence |

### 4.2 Fine-tuning stages

1. **Stage 1 — Domain alignment (mandatory):** use BigEarthNet.txt to build instruction samples (caption, multi-label scene description, S2-only, S1-only, S1+S2). LoRA on the VLM (r=16–64, all linear layers of the LLM; optionally train the projector).
2. **Stage 2 — Task SFT:** mix VRSBench (caption/ground/VQA) + RSVQA + CDVQA in a single instruction-tuning run. Sample balanced across tasks.
3. **Stage 3 — Optical–SAR instructions:** synthesize Q&A from BigEarthNet-MM labels (e.g., "Which land-cover classes appear in both?"). Input as two images in one prompt.
4. Save adapters separately per stage. Keep eval numbers after each stage in `docs/results.md`.

### 4.3 Handling multispectral / SAR in a VLM

- Convert to **3-channel renderings** for the VLM: S2 → true-color (B4,B3,B2) and optionally false-color (B8,B4,B3); S1 → VV, VH, VV/VH ratio as R, G, B (percentile-stretched in dB).
- Keep the **raw bands** for the index-based tools (NDWI, NDBI, SAR thresholds).
- Always record in the trace which rendering was fed to the VLM.

### 4.4 Training setup

- Frameworks: LLaMA-Factory or ms-swift (both support Qwen2.5-VL), or HF TRL + PEFT.
- QLoRA 4-bit on a single 24 GB GPU for 7B; 3B fits in 16 GB. Use Colab/Kaggle/cloud if no local GPU.
- Mixed precision bf16, gradient checkpointing, max image resolution capped (e.g., 448–768 px) to control tokens.
- Log with Weights & Biases or TensorBoard.

---

## 5. Repository structure

```
satquery-ai/
├── README.md
├── pyproject.toml / requirements.txt
├── configs/
│   ├── models.yaml            # model IDs, paths, dtype, device
│   ├── registry.yaml          # tool registry + allowed params
│   └── train_*.yaml
├── data/                      # scripts only, no raw data in git
│   ├── prepare_bigearthnet_txt.py
│   ├── prepare_vrsbench.py
│   ├── prepare_rsvqa.py
│   ├── prepare_cdvqa.py
│   └── synth_optsar_qa.py
├── training/
│   ├── stage1_align.py
│   ├── stage2_tasks.py
│   └── stage3_optsar.py
├── satquery/
│   ├── io/                    # GeoTIFF/TIFF/PNG/JPEG loaders, metadata
│   │   ├── loader.py
│   │   ├── validator.py       # count, modality, CRS, size, co-registration
│   │   └── render.py          # S2/S1 → RGB renderings
│   ├── models/
│   │   ├── vlm.py             # shared fine-tuned VLM wrapper
│   │   ├── sam_wrapper.py
│   │   └── change_net.py
│   ├── tools/
│   │   ├── base.py            # Tool interface (name, schema, run())
│   │   ├── rs_vqa.py
│   │   ├── rs_caption.py
│   │   ├── rs_ground.py
│   │   ├── change_analyze.py
│   │   └── optsar_analyze.py
│   ├── agent/
│   │   ├── router.py          # LLM + rule-based fallback
│   │   ├── planner.py         # registry lookup, workflow templates
│   │   ├── executor.py
│   │   ├── fusion.py          # combine text + spatial outputs, confidence
│   │   └── trace.py           # auditable execution summary (JSON)
│   ├── report/
│   │   └── builder.py         # PDF/HTML report
│   └── api/
│       └── main.py            # FastAPI
├── app/                       # frontend (Gradio or React)
├── eval/
│   ├── eval_vqa.py            # RSVQA, VRSBench
│   ├── eval_caption.py        # BLEU/CIDEr/METEOR/ROUGE
│   ├── eval_ground.py         # IoU / Acc@0.5
│   ├── eval_cdvqa.py
│   ├── eval_change_map.py     # IoU/F1
│   └── eval_router.py         # task-routing accuracy
├── tests/
├── demo/                      # sample GeoTIFFs + scripted queries
└── docs/
```

---

## 6. Tool registry (the contract)

Define in `configs/registry.yaml`. The controller can only select from here.

```yaml
tools:
  rs_vqa:
    inputs: [single_image]
    modalities: [optical, multispectral, sar]
    params: {max_new_tokens: [16, 256], rendering: [true_color, false_color, sar_rgb]}
  rs_caption:
    inputs: [single_image]
    params: {detail: [brief, detailed]}
  rs_ground:
    inputs: [single_image]
    params: {return_mask: [true, false], box_threshold: [0.2, 0.6]}
  change_analyze:
    inputs: [bitemporal_pair]
    params: {mode: [describe, vqa, map], threshold: [0.3, 0.7]}
  optsar_analyze:
    inputs: [optical_sar_pair]
    params: {targets: [built_up, water, both], sar_threshold: [auto, manual]}
```

Each tool returns a standard object:

```json
{
  "tool": "change_analyze",
  "text": "...",
  "artifacts": {"overlay_png": "...", "mask_tif": "...", "boxes": []},
  "confidence": 0.0,
  "params_used": {},
  "latency_s": 0.0
}
```

---

## 7. Agent controller workflow

1. **Classify task:** `vqa | caption | ground | change | optsar` using the query + input config. Router = constrained-JSON LLM, with keyword rules as fallback and sanity check (e.g., "what changed" + 2 temporal images ⇒ `change`).
2. **Validate inputs:** number of images, modality (optical/MS/SAR from band count, metadata, or user tag), format, CRS, extent, resolution, co-registration, date order. If incompatible, return a clear error and suggest a fix (never silently proceed).
3. **Plan:** choose tool(s) from the registry. Examples:
   - "What changed and where?" → `change_analyze(mode=describe)` + `change_analyze(mode=map)`
   - "Use optical and SAR together to find built-up and water" → `optsar_analyze(targets=both)` then `rs_caption` for narration
   - "Highlight the water body" → `rs_ground(return_mask=true)`
4. **Execute:** run tools in sequence, validate params against the whitelist, catch failures and retry with a fallback tool.
5. **Fuse:** merge text and masks into one answer; compute confidence (see below).
6. **Trace:** write `trace.json` with task, tools, params, timings, outputs, confidence.

**Confidence estimation** (keep simple and documented): token-level probability of the answer for VQA, mask score from SAM / change model for spatial outputs, agreement between VLM answer and index-based evidence (e.g., VLM says "water" and NDWI mask covers the region → higher). Report as a 0–1 score with a label (low/med/high).

---

## 8. Frontend (GUI)

Use **Gradio** for speed (or React + FastAPI if time permits). Screens/sections:

1. **Upload panel:** 1–2 images, mode selector (Auto / Single / Optical–SAR / Bi-temporal), role tags (Image 1 / Image 2, date, modality). Immediate compatibility check with green/red status.
2. **Query box + example query chips** (the five representative queries).
3. **Results:** text answer, visual overlay (mask/boxes/change map) with opacity slider, side-by-side image viewer, confidence badge.
4. **Execution summary:** selected task, tools, parameters, timings (rendered from `trace.json`).
5. **Download report** button (PDF/HTML).

---

## 9. Evaluation plan

| Task | Dataset | Metrics |
|------|---------|---------|
| VQA | RSVQA, VRSBench | Accuracy (per question type), average accuracy |
| Captioning | VRSBench | BLEU-4, METEOR, ROUGE-L, CIDEr |
| Grounding | VRSBench | Acc@0.5, mIoU |
| Change-VQA | CDVQA | Accuracy per question type |
| Change map | LEVIR-CD / CDVQA masks | IoU, F1 |
| Optical–SAR | BigEarthNet-MM subset / SEN12 subset | F1/IoU for water & built-up, qualitative |
| Router | Hand-made 100+ queries | Task accuracy, parameter validity rate |

Always report: base (zero-shot) VLM vs. fine-tuned VLM, to prove adaptation helps. Normalise metrics as required by the judges and keep a script that outputs one combined table.

---

## 10. Phased roadmap

| Phase | Deliverable | Done when |
|-------|------------|-----------|
| 1. Scaffold | Repo, config, loaders, validator, render utils, Gradio skeleton | Upload GeoTIFF/PNG, see validation result |
| 2. Baseline VLM | Qwen2.5-VL loaded, zero-shot VQA/caption working through `rs_vqa`, `rs_caption` | Baseline eval numbers saved |
| 3. Data prep | All dataset scripts + unified instruction JSONL | Samples visually verified |
| 4. Fine-tuning | Stage 1 + Stage 2 adapters | Eval beats baseline on RSVQA/VRSBench |
| 5. Grounding | `rs_ground` (box + SAM mask) | Acc@0.5 measured, overlay in GUI |
| 6. Change analysis | `change_analyze` (describe, VQA, map) | CDVQA eval + change map overlay |
| 7. Optical–SAR | `optsar_analyze` + Stage 3 data | Water/built-up maps from a pair |
| 8. Agent | Router, planner, executor, fusion, trace | Router accuracy ≥ 90% on test queries |
| 9. Reports + polish | PDF export, confidence, error handling | End-to-end demo with the 5 sample queries |
| 10. Eval + docs | Full eval scripts, results table, README, demo video script | All checklist items ticked |

If time is short, **cut order**: skip Stage 3 fine-tuning (use rule-based optical–SAR), skip PDF (use HTML), then skip change-map training (use pretrained or classical). Never cut: BigEarthNet.txt adaptation, VQA, change-VQA, optical–SAR, controller, trace.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|------|-----------|
| GPU memory with several models | Share one VLM for all text tasks; load SAM/CD model lazily; 4-bit quantisation |
| BigEarthNet.txt format unknown | Inspect first; write the loader against the actual schema; fall back to BigEarthNet-MM + label-derived captions |
| Hallucinated answers | Cross-check with index-based evidence; show confidence; allow "unsure" |
| Misaligned optical–SAR or temporal pairs | Validator checks CRS/extent/resolution; resample on request and log it |
| Router errors | Rule-based fallback + whitelisted params + schema-validated JSON |
| ISRO/SAC data is GeoTIFF with unusual bands/scales | Robust loader (rasterio), per-band percentile stretch, metadata-based modality detection |

---

## 12. Acceptance checklist

- [ ] GeoTIFF/TIFF upload works; PNG/JPEG accepted for benchmark data
- [ ] Compatibility checker flags wrong counts/modalities/CRS mismatches
- [ ] VLM fine-tuned with BigEarthNet.txt (adapter + training log saved)
- [ ] Single-image VQA works and is evaluated on RSVQA/VRSBench
- [ ] Captioning **or** grounding works and is evaluated (VRSBench)
- [ ] Bi-temporal change description / change-VQA works (CDVQA eval)
- [ ] Change map overlay shown where possible
- [ ] Optical–SAR pair analysis produces built-up/water output with evidence
- [ ] Controller routes automatically; trace shows task, tools, params, outputs
- [ ] Confidence and visual evidence in every result
- [ ] Downloadable report
- [ ] Demo script covers the five representative queries
- [ ] README, eval results table, test suite

---

## 13. Prompts to hand Antigravity (one per phase)

**Kickoff:** "Read `SatQuery_AI_Implementation_Plan.md`. Create the repository scaffold from section 5, `requirements.txt`, `configs/models.yaml`, and `configs/registry.yaml` from section 6. Do not implement models yet. Add a README with setup steps and run the tests."

**Phase 1:** "Implement `satquery/io/loader.py`, `validator.py`, and `render.py` per sections 4.3 and 7. Support GeoTIFF/TIFF via rasterio and PNG/JPEG via Pillow. Add unit tests with synthetic rasters covering: wrong image count, CRS mismatch, extent mismatch, SAR vs optical detection."

**Phase 2:** "Implement `satquery/models/vlm.py` that loads Qwen2.5-VL with optional LoRA adapters, supports multi-image prompts and returns token log-probs. Implement `rs_vqa` and `rs_caption` tools following the Tool interface in section 6. Add a CLI to run them."

**Phases 3–4:** "Write dataset preparation scripts for BigEarthNet.txt, VRSBench, RSVQA, CDVQA into a unified chat-format JSONL, then a LoRA training script (LLaMA-Factory or TRL). Inspect the actual dataset schema before writing loaders."

**Phases 5–7:** "Implement `rs_ground` (VLM boxes + SAM mask), `change_analyze` (describe/vqa/map), `optsar_analyze` (NDWI/NDBI/SAR threshold + fusion) with overlays, confidence, and tests."

**Phase 8:** "Implement the agent (router with JSON-schema output + rule-based fallback, planner, executor, fusion, trace). Add `eval_router.py` with 100+ labelled queries and report accuracy."

**Phases 9–10:** "Build the Gradio GUI per section 8, the report builder, all eval scripts per section 9, and the demo script."
