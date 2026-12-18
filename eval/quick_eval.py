"""Evaluation pipeline for SatQuery AI.

Evaluates:
1. Router evaluation (26 queries): Intent routing accuracy across all modes.
2. VQA evaluation: Real VLM inference on BigEarthNet.txt VQA samples
   (yes/no accuracy and land-cover class recall — NO random simulation).
3. Captioning evaluation: Real VLM inference on BigEarthNet.txt caption samples
   (BLEU-1/2 geometric proxy & unigram F1 against ground-truth references).
4. Change detection evaluation (10 pairs): Real IoU of ``_compute_change_mask``.

Outputs structured metrics to ``docs/eval_results.json`` with explicit
``vlm_backend`` and ``is_mock`` flags.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
from PIL import Image

from satquery.agent import SatQueryAgent
from satquery.io import load_image
from satquery.tools import _compute_change_mask, caption, vqa
from satquery.vlm import VLMClient, is_compatible_peft_adapter
from tests.test_step6_agent import LABELLED_ROUTER_DATASET

logger = logging.getLogger(__name__)


# ── Real NLP Metrics ────────────────────────────────────────────────────────


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _compute_bleu_score(prediction: str, reference: str) -> float:
    """Compute smoothed BLEU-2 score (unigram + bigram precision with brevity penalty)."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0

    # Unigram precision
    pred_1 = Counter(pred_toks)
    ref_1 = Counter(ref_toks)
    overlap_1 = sum((pred_1 & ref_1).values())
    p1 = (overlap_1 + 1.0) / (len(pred_toks) + 1.0)

    # Bigram precision
    if len(pred_toks) >= 2 and len(ref_toks) >= 2:
        pred_2 = Counter(zip(pred_toks, pred_toks[1:]))
        ref_2 = Counter(zip(ref_toks, ref_toks[1:]))
        overlap_2 = sum((pred_2 & ref_2).values())
        p2 = (overlap_2 + 1.0) / (len(pred_toks) - 1 + 1.0)
        geo_mean = math.sqrt(p1 * p2)
    else:
        geo_mean = p1

    # Brevity penalty
    bp = 1.0 if len(pred_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(pred_toks))
    return float(min(1.0, max(0.0, bp * geo_mean)))


def _strip_leading_markdown(text: str) -> str:
    """Strip leading Markdown headings, bullets, blockquotes, and emphasis markers."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Skip standalone Markdown headings like "### Direct Answer" when followed by content
    while len(lines) > 1 and re.match(r"^#{1,6}\s+", lines[0]):
        lines.pop(0)
    first = lines[0]
    first = re.sub(r"^(?:[-*+•]\s+|>\s+|\d+\.\s+|#{1,6}\s+)+", "", first).strip()
    first = re.sub(r"^[\*_`]+", "", first).strip()
    first = re.sub(r"^(?:direct\s+)?answer\s*:\s*", "", first).strip()
    first = re.sub(r"^[\*_`]+", "", first).strip()
    return first


def _score_vqa_answer(prediction: str, reference: str, labels: list[str] | None = None) -> float:
    """Score a VQA prediction against its ground-truth answer and CORINE labels.

    - For yes/no questions (reference starts with 'yes' or 'no'): checks exact
      polarity match at the start of the response (tolerating leading Markdown).
    - For open land-cover questions: computes recall of ground-truth class keywords.
    """
    pred_norm = prediction.lower().strip()
    ref_norm = reference.lower().strip()

    # Strip explicit mock prefix if present
    if pred_norm.startswith("[mock]"):
        pred_norm = pred_norm[len("[mock]"):].strip()

    pred_lead = _strip_leading_markdown(pred_norm)

    if ref_norm.startswith("yes"):
        return 1.0 if re.match(r"^(yes|there is|there are|detected|present)\b", pred_lead) else 0.0
    if ref_norm.startswith("no"):
        return 1.0 if re.match(r"^(no|none|not|absent|there is no|there are no)\b", pred_lead) else 0.0

    # Open land-cover / multi-label question: keyword recall over labels or reference tokens
    if labels:
        hits = 0
        for lbl in labels:
            keywords = [t for t in _tokenize(lbl) if len(t) > 3]
            if keywords and any(k in pred_norm for k in keywords):
                hits += 1
        return float(hits / len(labels))

    ref_set = set(_tokenize(ref_norm))
    pred_set = set(_tokenize(pred_norm))
    return float(len(ref_set & pred_set) / len(ref_set)) if ref_set else 0.0


def _load_eval_samples(dataset_path: str) -> list[dict[str, Any]]:
    """Load chat samples from JSONL (generating a small deterministic set if absent)."""
    p = Path(dataset_path)
    if not p.exists():
        logger.info("Dataset %s not found; generating deterministic evaluation split...", p)
        from data.prepare_bigearthnet_txt import prepare_dataset
        prepare_dataset(output_path=str(p), max_samples=60, seed=42)

    samples: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def _extract_qa_pair(sample: dict[str, Any]) -> tuple[str, str]:
    user_text, assistant_text = "", ""
    for msg in sample.get("messages", []):
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            text = " ".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text").strip()
        else:
            text = str(content).strip()
        if role == "user" and not user_text:
            user_text = text
        elif role == "assistant" and not assistant_text:
            assistant_text = text
    return user_text, assistant_text


# ── Benchmark Runners ───────────────────────────────────────────────────────


def evaluate_router() -> dict[str, Any]:
    """Evaluate router accuracy on the 26-query labelled benchmark dataset."""
    total = len(LABELLED_ROUTER_DATASET)
    correct = 0

    for item in LABELLED_ROUTER_DATASET:
        tool, conflict = SatQueryAgent.route_query(
            query=item["query"],
            num_images=item["num_images"],
            mode=item["mode"],
            modalities=item["modalities"],
        )
        has_conflict = conflict is not None
        if has_conflict == item["expected_conflict"] and tool == item["expected_tool"]:
            correct += 1

    accuracy = round(correct / total, 4)
    return {
        "benchmark": "SatQuery Router Benchmark",
        "total_queries": total,
        "correct_predictions": correct,
        "accuracy": accuracy,
        "accuracy_pct": round(accuracy * 100.0, 1),
    }


def _evaluate_client_on_samples(
    client: VLMClient,
    vqa_samples: list[dict[str, Any]],
    cap_samples: list[dict[str, Any]],
    base_dir: Path,
) -> dict[str, Any]:
    """Run real VLMClient inference across VQA and caption samples."""
    vqa_scores: list[float] = []
    cap_bleus: list[float] = []

    for sample in vqa_samples:
        img_path = Path(sample["image"])
        if not img_path.is_absolute() and not img_path.exists():
            img_path = base_dir / img_path
        if not img_path.exists():
            continue
        question, ref_answer = _extract_qa_pair(sample)
        img_dict = load_image(img_path)
        res = vqa(img_dict, question=question, max_new_tokens=64, vlm=client)
        score = _score_vqa_answer(res.text, ref_answer, labels=sample.get("labels"))
        vqa_scores.append(score)

    for sample in cap_samples:
        img_path = Path(sample["image"])
        if not img_path.is_absolute() and not img_path.exists():
            img_path = base_dir / img_path
        if not img_path.exists():
            continue
        _, ref_caption = _extract_qa_pair(sample)
        img_dict = load_image(img_path)
        detail = "brief" if sample.get("task_type") == "caption" else "detailed"
        res = caption(img_dict, detail=detail, vlm=client)
        cap_bleus.append(_compute_bleu_score(res.text, ref_caption))

    return {
        "vqa_evaluated": len(vqa_scores),
        "vqa_accuracy": round(float(np.mean(vqa_scores)), 4) if vqa_scores else 0.0,
        "caption_evaluated": len(cap_bleus),
        "caption_bleu": round(float(np.mean(cap_bleus)), 4) if cap_bleus else 0.0,
        "vlm_backend": client.backend,
        "is_mock": client.is_mock,
    }


def evaluate_vqa_and_caption(
    dataset_path: str = "data/bigearthnet_chat.jsonl",
    num_vqa_samples: int = 20,
    num_caption_samples: int = 10,
    adapter_path: str | None = "models/lora_adapter",
    backend: str | None = None,
) -> dict[str, Any]:
    """Evaluate VQA and captioning using real VLMClient inference (baseline and optional adapter)."""
    samples = _load_eval_samples(dataset_path)
    base_dir = _project_root

    vqa_pool = [s for s in samples if "vqa" in str(s.get("task_type", "")).lower()]
    cap_pool = [s for s in samples if s.get("task_type") in ("caption", "scene_description")]

    # Use tail of dataset as a held-out evaluation slice (avoiding overlap with training head)
    vqa_eval = vqa_pool[-num_vqa_samples:] if len(vqa_pool) > num_vqa_samples else vqa_pool
    cap_eval = cap_pool[-num_caption_samples:] if len(cap_pool) > num_caption_samples else cap_pool

    base_client = VLMClient(adapter_path=None, backend=backend)
    base_metrics = _evaluate_client_on_samples(base_client, vqa_eval, cap_eval, base_dir)
    base_client.unload()

    result: dict[str, Any] = {
        "vqa_benchmark": "BigEarthNet.txt Held-Out Remote Sensing Subset",
        "vlm_backend": base_metrics["vlm_backend"],
        "is_mock": base_metrics["is_mock"],
        "vqa_samples": base_metrics["vqa_evaluated"],
        "vqa_baseline_accuracy": base_metrics["vqa_accuracy"],
        "caption_samples": base_metrics["caption_evaluated"],
        "caption_baseline_bleu": base_metrics["caption_bleu"],
    }

    # Evaluate fine-tuned adapter if a genuine compatible adapter exists (or in explicit mock test)
    adapter_valid, adapter_reason = is_compatible_peft_adapter(adapter_path)
    if adapter_path and (adapter_valid or base_metrics["is_mock"]):
        ft_client = VLMClient(adapter_path=adapter_path, backend=backend)
        ft_metrics = _evaluate_client_on_samples(ft_client, vqa_eval, cap_eval, base_dir)
        ft_client.unload()
        result["adapter_evaluated"] = True
        result["vqa_finetuned_accuracy"] = ft_metrics["vqa_accuracy"]
        result["vqa_gain"] = round((ft_metrics["vqa_accuracy"] - base_metrics["vqa_accuracy"]) * 100.0, 1)
        result["caption_finetuned_bleu"] = ft_metrics["caption_bleu"]
        result["caption_gain"] = round((ft_metrics["caption_bleu"] - base_metrics["caption_bleu"]) * 100.0, 1)
    else:
        result["adapter_evaluated"] = False
        result["adapter_skip_reason"] = adapter_reason

    return result


def evaluate_cdvqa_change(num_pairs: int = 10, seed: int = 42) -> dict[str, Any]:
    """Evaluate bi-temporal change detection mask IoU on synthetic pairs."""
    rng = np.random.default_rng(seed)
    h, w, bands = 128, 128, 3
    ious: list[float] = []

    for _ in range(num_pairs):
        arr_before = rng.uniform(20, 50, size=(bands, h, w)).astype(np.float32)
        arr_after = arr_before.copy()

        r0 = int(rng.integers(10, 30))
        c0 = int(rng.integers(10, 30))
        r1 = r0 + int(rng.integers(30, 60))
        c1 = c0 + int(rng.integers(30, 60))

        arr_after[:, r0:r1, c0:c1] = rng.uniform(180, 240, size=(bands, r1 - r0, c1 - c0))

        gt = np.zeros((h, w), dtype=bool)
        gt[r0:r1, c0:c1] = True

        mask, _, _ = _compute_change_mask(arr_before, arr_after)
        inter = np.sum(mask & gt)
        union = np.sum(mask | gt)
        iou = float(inter / union) if union > 0 else 0.0
        ious.append(iou)

    mean_iou = round(float(np.mean(ious)), 4)
    return {
        "benchmark": "Synthetic Bi-Temporal Change Detection Subset",
        "evaluated_pairs": num_pairs,
        "mean_iou": mean_iou,
        "target_iou_met": mean_iou >= 0.80,
    }


def run_eval(
    output_path: str = "docs/eval_results.json",
    dataset_path: str = "data/bigearthnet_chat.jsonl",
    vqa_samples: int = 20,
    caption_samples: int = 10,
    adapter_path: str | None = "models/lora_adapter",
    backend: str | None = None,
) -> dict[str, Any]:
    """Run complete evaluation suite and output genuine results."""
    t0 = time.perf_counter()

    print("=" * 60)
    print("SatQuery AI — Evaluation Suite")
    print("=" * 60)

    print("--> 1. Evaluating Router Intent Classification...")
    router_res = evaluate_router()
    print(f"    Router Accuracy: {router_res['accuracy_pct']}% ({router_res['correct_predictions']}/{router_res['total_queries']})")

    print("--> 2. Evaluating VQA & Captioning via VLMClient...")
    vqa_res = evaluate_vqa_and_caption(
        dataset_path=dataset_path,
        num_vqa_samples=vqa_samples,
        num_caption_samples=caption_samples,
        adapter_path=adapter_path,
        backend=backend,
    )
    print(f"    Backend: {vqa_res['vlm_backend']} (mock={vqa_res['is_mock']})")
    print(f"    VQA Baseline Accuracy ({vqa_res['vqa_samples']} samples): {vqa_res['vqa_baseline_accuracy'] * 100:.1f}%")
    print(f"    Caption Baseline BLEU ({vqa_res['caption_samples']} samples): {vqa_res['caption_baseline_bleu']:.4f}")
    if vqa_res.get("adapter_evaluated"):
        print(f"    VQA Fine-Tuned Accuracy: {vqa_res['vqa_finetuned_accuracy'] * 100:.1f}% ({vqa_res['vqa_gain']:+.1f}%)")
        print(f"    Caption Fine-Tuned BLEU: {vqa_res['caption_finetuned_bleu']:.4f} ({vqa_res['caption_gain']:+.1f}%)")
    else:
        print(f"    Adapter skipped: {vqa_res.get('adapter_skip_reason')}")

    print("--> 3. Evaluating Bi-Temporal Change Detection...")
    cdvqa_res = evaluate_cdvqa_change(num_pairs=10)
    print(f"    Mean Change Mask IoU: {cdvqa_res['mean_iou']:.4f} (Target >= 0.80: {'PASS' if cdvqa_res['target_iou_met'] else 'FAIL'})")

    total_time = round(time.perf_counter() - t0, 2)
    print("=" * 60)
    print(f"Evaluation Completed in {total_time}s")
    print("=" * 60)

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": total_time,
        "vlm_backend": vqa_res["vlm_backend"],
        "is_mock": vqa_res["is_mock"],
        "router_evaluation": router_res,
        "vqa_and_caption_evaluation": vqa_res,
        "change_detection_evaluation": cdvqa_res,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {out_p.resolve()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SatQuery Real Evaluation Suite")
    parser.add_argument("--output", type=str, default="docs/eval_results.json")
    parser.add_argument("--dataset", type=str, default="data/bigearthnet_chat.jsonl")
    parser.add_argument("--vqa-samples", type=int, default=20)
    parser.add_argument("--caption-samples", type=int, default=10)
    parser.add_argument("--adapter", type=str, default="models/lora_adapter")
    parser.add_argument("--backend", type=str, default=None, choices=["auto", "ollama", "openai", "transformers", "mock"])
    args = parser.parse_args()
    run_eval(
        output_path=args.output,
        dataset_path=args.dataset,
        vqa_samples=args.vqa_samples,
        caption_samples=args.caption_samples,
        adapter_path=args.adapter,
        backend=args.backend,
    )
