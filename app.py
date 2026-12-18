"""SatQuery AI — Interactive Web Application (Gradio).

Implements Step 7:
- Upload 1-2 remote-sensing files (GeoTIFF, TIFF, PNG, JPEG).
- Mode dropdown: Auto, Single, Optical-SAR, Bi-temporal.
- Per-file tags for modality and date.
- Real-time compatibility and alignment pre-check on file upload.
- Example query buttons for one-click demonstration.
- Visual evidence overlay viewer with side-by-side or layered rendering.
- Confidence score meter and execution trace audit summary.
- One-click download of self-contained HTML analysis reports and JSON traces.
- Supports --share for cloud hosting on Kaggle/Colab.
"""

from __future__ import annotations

import argparse
import atexit
import html
import inspect
import json
import logging
import os
import re
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image

from satquery.agent import SatQueryAgent
from satquery.io import load_image, render_for_vlm
from satquery.report import export_json_trace, generate_html_report
from satquery.validator import validate_inputs

logger = logging.getLogger(__name__)

# Bounded temp-dir tracker so Gradio downloads work without leaking disk space
_MAX_SESSION_DIRS = 10
_session_temp_dirs: deque[Path] = deque()
_agent_singleton: SatQueryAgent | None = None


def _register_temp_dir(path: Path) -> None:
    """Track UI temp directories and prune old ones beyond _MAX_SESSION_DIRS."""
    _session_temp_dirs.append(path)
    while len(_session_temp_dirs) > _MAX_SESSION_DIRS:
        old = _session_temp_dirs.popleft()
        shutil.rmtree(old, ignore_errors=True)


def _cleanup_all_temp_dirs() -> None:
    """Clean up remaining UI temp directories on process exit."""
    while _session_temp_dirs:
        old = _session_temp_dirs.popleft()
        shutil.rmtree(old, ignore_errors=True)


atexit.register(_cleanup_all_temp_dirs)


def get_agent() -> SatQueryAgent:
    """Return a cached SatQueryAgent instance to avoid reloading config per click."""
    global _agent_singleton
    if _agent_singleton is None:
        _agent_singleton = SatQueryAgent()
    return _agent_singleton


def reset_agent() -> None:
    """Clear the cached agent (useful for tests or reconfiguration)."""
    global _agent_singleton
    _agent_singleton = None

# Preset demonstration queries & sample demo assets
EXAMPLE_QUERIES = [
    "Describe the land-cover and major objects visible in this image.",
    "What changed between these two dates, and where did the change occur?",
    "Use the optical and SAR images together to identify built-up and water-covered regions.",
    "Has the built-up area increased, decreased, or remained unchanged?",
    "Is there water or standing floodwater present in this scene?",
    "Provide a detailed description of terrain features and vegetation distribution.",
]

DEMO_DIR = Path(__file__).resolve().parent / "demo"

_TASK_LABELS = {
    "vqa": "Image Q&A",
    "caption": "Scene Overview",
    "change_analyze": "Before vs. After Change Summary",
    "optsar_analyze": "Optical + Radar Combined Analysis",
    "conflict_error": "Input / Query Conflict",
    "error": "Execution Error",
}

_SUMMARY_HEADINGS = {
    "vqa": "Direct Answer",
    "caption": "Quick Summary",
    "change_analyze": "Main Change",
    "optsar_analyze": "Quick Summary",
}

_DETAIL_HEADINGS = {
    "vqa": "Key Details",
    "caption": "What's Visible in This Scene",
    "change_analyze": "What Changed",
    "optsar_analyze": "Key Findings",
}

_CUSTOM_HUD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap');

.gradio-container {
    background: radial-gradient(circle at 15% 0%, #0f1c36 0%, #090d16 48%, #05080f 100%) !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    max-width: 1400px !important;
    margin: 0 auto !important;
}
.sq-hero {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(11, 19, 36, 0.96));
    border: 1px solid rgba(0, 229, 255, 0.28);
    border-radius: 12px;
    padding: 1.15rem 1.5rem;
    margin-bottom: 0.75rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    box-shadow: 0 8px 28px -8px rgba(0, 229, 255, 0.16);
}
.sq-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 0;
}
.sq-hero-sub {
    color: #94a3b8;
    font-size: 0.9rem;
    margin: 0.25rem 0 0 0;
}
.sq-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.sq-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.28rem 0.65rem;
    border-radius: 6px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.sq-pill-live {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
}
.sq-pill-opt {
    background: rgba(0, 229, 255, 0.12);
    border: 1px solid rgba(0, 229, 255, 0.35);
    color: #67e8f9;
}
.sq-pill-sar {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.38);
    color: #fbbf24;
}
.sq-panel {
    background: rgba(15, 23, 42, 0.72) !important;
    border: 1px solid rgba(51, 65, 85, 0.75) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
.sq-section-hdr {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #38bdf8;
    border-bottom: 1px solid rgba(51, 65, 85, 0.8);
    padding-bottom: 0.4rem;
    margin-bottom: 0.65rem;
}
.sq-answer-card {
    background: rgba(10, 15, 28, 0.90) !important;
    border: 1px solid rgba(56, 189, 248, 0.34) !important;
    border-radius: 12px !important;
    padding: 1.25rem 1.4rem !important;
    font-size: 0.96rem !important;
    line-height: 1.72 !important;
}
.sq-answer-card h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #67e8f9 !important;
    margin: 0 0 0.45rem 0 !important;
    font-size: 1.25rem !important;
    letter-spacing: -0.01em !important;
}
.sq-answer-card h4 {
    color: #93c5fd !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.86rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin: 1.05rem 0 0.45rem 0 !important;
}
.sq-answer-card blockquote {
    border-left: 3px solid #00e5ff !important;
    background: rgba(0, 229, 255, 0.09) !important;
    padding: 0.75rem 1.05rem !important;
    border-radius: 0 8px 8px 0 !important;
    color: #f8fafc !important;
    font-size: 1.0rem !important;
    line-height: 1.65 !important;
    margin: 0.4rem 0 0.85rem 0 !important;
}
.sq-answer-card ul, .sq-answer-card ol {
    margin: 0.35rem 0 0.8rem 1.25rem !important;
    line-height: 1.72 !important;
}
.sq-answer-card li {
    margin: 0.4rem 0 !important;
    color: #e2e8f0 !important;
}
.sq-answer-card li strong {
    color: #f8fafc !important;
}
.sq-answer-card table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 0.6rem 0 !important;
    font-size: 0.86rem !important;
}
.sq-answer-card th {
    background: rgba(30, 41, 59, 0.95) !important;
    color: #93c5fd !important;
    text-align: left !important;
    padding: 0.45rem 0.65rem !important;
    border-bottom: 1px solid #334155 !important;
}
.sq-answer-card td {
    padding: 0.45rem 0.65rem !important;
    border-bottom: 1px solid rgba(51, 65, 85, 0.6) !important;
    color: #e2e8f0 !important;
}
.gradio-container code,
.prose code,
.sq-panel code,
.sq-answer-card code {
    background-color: #1e293b !important;
    background: #1e293b !important;
    color: #67e8f9 !important;
    border: 1px solid #334155 !important;
    padding: 0.12rem 0.4rem !important;
    border-radius: 5px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
}
.gradio-container pre,
.gradio-container pre code {
    background: #0b1120 !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
}
.sq-panel table {
    width: 100% !important;
    border-collapse: collapse !important;
    font-size: 0.86rem !important;
}
.sq-panel th {
    background: #1e293b !important;
    color: #93c5fd !important;
    text-align: left !important;
    padding: 0.45rem 0.65rem !important;
    border-bottom: 1px solid #334155 !important;
}
.sq-panel td {
    padding: 0.45rem 0.65rem !important;
    border-bottom: 1px solid rgba(51, 65, 85, 0.6) !important;
    color: #e2e8f0 !important;
}
</style>
"""
_RAW_HUD_CSS = _CUSTOM_HUD_CSS.replace("<style>", "").replace("</style>", "").strip()


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into clean sentences without breaking decimal numbers."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _sanitize_vlm_text(raw_text: str) -> str:
    """Clean stray code fences, malformed pipe-table fragments, and empty list markers from VLM text."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    # Strip triple-backtick code fences (e.g. ```markdown or ```) that render as broken empty code boxes
    text = re.sub(r"```[a-zA-Z0-9_-]*", "", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        # Drop malformed table separator / degenerate pipe-table lines (e.g. "---|--- land cover | ...")
        if re.search(r"-{2,}\s*\|\s*-{2,}", line):
            continue
        if line.count("|") >= 2 and not (line.startswith("|") and line.endswith("|")):
            continue
        # Drop empty dangling list markers or lone backticks (e.g. "2.", "2. `", "`", "-")
        if re.match(r"^(?:\d+\.|[-*•>])?\s*`*\s*$", line):
            continue
        # Collapse immediate duplicate phrases (e.g. "arable land arable land")
        line = re.sub(r"\b(\w+(?:\s+\w+)?)\s+\1\b", r"\1", line, flags=re.IGNORECASE)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def _format_bullet_item(item: str) -> str:
    """Format a bullet item cleanly, bolding a short 'Label:' lead-in if present."""
    cleaned = re.sub(r"^(?:[-*•]\s+|\d+\.\s+)", "", item.strip()).strip()
    # Avoid double-bolding if already bolded
    if not cleaned.startswith("**"):
        m = re.match(r"^([A-Za-z][A-Za-z0-9 &/\-]{1,32}):\s+(.+)$", cleaned)
        if m:
            cleaned = f"**{m.group(1)}:** {m.group(2)}"
    return f"- {cleaned}"


def _format_structured_output(
    raw_text: str,
    task: str,
    confidence: float,
    latency_s: float,
    vlm_backend: str,
    is_mock: bool,
    stats: dict[str, Any],
) -> str:
    """Format VLM/tool text into clean, easy-to-read structured Markdown."""
    clean_text = _sanitize_vlm_text(raw_text).replace("~", r"\~")
    task_label = _TASK_LABELS.get(task, task.replace("_", " ").title())
    summary_hdr = _SUMMARY_HEADINGS.get(task, "Quick Summary")
    detail_hdr = _DETAIL_HEADINGS.get(task, "Key Details")
    conf_pct = round(max(0.0, min(1.0, float(confidence))) * 100.0, 1)

    lines: list[str] = [
        f"### {task_label}",
        f"**Confidence:** `{conf_pct}%` &nbsp;•&nbsp; **Response Time:** `{latency_s}s` &nbsp;•&nbsp; **Engine:** `{vlm_backend}`{' *(mock)*' if is_mock else ''}",
    ]

    if is_mock:
        lines.append(
            "> **Simulated Mock VLM Mode:** Outputs are deterministic placeholders "
            "(`SATQUERY_MOCK_VLM=1`). Run Ollama (`ollama pull qwen2.5vl:3b`) or GPU `transformers` for real inference."
        )

    if not clean_text:
        lines.append("> No response text generated.")
    else:
        raw_lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
        is_bullet = lambda s: bool(re.match(r"^(?:[-*•]\s+|\d+\.\s+)", s))
        bullet_lines = [ln for ln in raw_lines if is_bullet(ln)]
        prose_lines = [ln for ln in raw_lines if not is_bullet(ln) and not ln.startswith("#")]

        if prose_lines and bullet_lines:
            # Ideal VLM output: opening summary sentence(s) + supporting bullets
            summary_text = " ".join(ln.lstrip("> ").strip() for ln in prose_lines)
            lines.append(f"#### {summary_hdr}\n> {summary_text}")
            lines.append("\n".join([f"#### {detail_hdr}", *[_format_bullet_item(b) for b in bullet_lines]]))
        elif bullet_lines:
            # Bullet-only output: promote explicit Summary/Overview bullet or render all bullets cleanly
            formatted_bullets = [_format_bullet_item(b) for b in bullet_lines]
            first_plain = re.sub(r"^- (?:\*\*)?(?:Summary|Overview|Direct Answer)(?:\*\*)?:\s*", "", formatted_bullets[0], flags=re.IGNORECASE)
            if first_plain != formatted_bullets[0] and len(formatted_bullets) > 1:
                lines.append(f"#### {summary_hdr}\n> {first_plain.lstrip('* ')}")
                lines.append("\n".join([f"#### {detail_hdr}", *formatted_bullets[1:]]))
            else:
                lines.append("\n".join([f"#### {detail_hdr}", *formatted_bullets]))
        else:
            # Plain prose paragraph(s): highlight sentence 1 as summary, turn rest into readable bullets
            full_prose = " ".join(ln.lstrip("> ").strip() for ln in prose_lines)
            sentences = _split_sentences(full_prose)
            if len(sentences) <= 1:
                lines.append(f"#### {summary_hdr}\n> {full_prose}")
            else:
                lines.append(f"#### {summary_hdr}\n> {sentences[0]}")
                obs_lines = [f"#### {detail_hdr}", *[_format_bullet_item(s) for s in sentences[1:]]]
                lines.append("\n".join(obs_lines))

    # Add quantitative metrics table when present (change detection / optical-SAR fusion)
    metric_rows: list[tuple[str, str]] = []
    metric_specs = [
        ("change_pct", "Area That Changed", lambda v: f"{v}%"),
        ("changed_pixels", "Changed Pixels", lambda v: f"{v:,}"),
        ("threshold_used", "Detection Sensitivity", lambda v: f"{v}"),
        ("water_pct", "Estimated Water Coverage", lambda v: f"{v}%"),
        ("water_both_pct", "Water Confirmed by Both Sensors", lambda v: f"{v}%"),
        ("water_agreement_ratio", "Water Sensor Agreement", lambda v: f"{round(float(v) * 100, 1)}%"),
        ("built_up_pct", "Estimated Built-Up Coverage", lambda v: f"{v}%"),
        ("built_up_both_pct", "Built-Up Confirmed by Both Sensors", lambda v: f"{v}%"),
        ("built_up_agreement_ratio", "Built-Up Sensor Agreement", lambda v: f"{round(float(v) * 100, 1)}%"),
    ]
    for key, label, fmt in metric_specs:
        if key in stats and stats[key] is not None:
            metric_rows.append((label, fmt(stats[key])))

    if stats.get("dates"):
        metric_rows.append(("Image Dates", " → ".join(str(d) for d in stats["dates"] if d)))

    if metric_rows:
        table_lines = [
            "#### Measured Scene Numbers",
            "| Measurement | Value |",
            "| :--- | :--- |",
            *[f"| {label} | `{val}` |" for label, val in metric_rows],
        ]
        lines.append("\n".join(table_lines))

    return "\n\n".join(lines)


def _format_trace_summary(
    trace: dict[str, Any],
    vlm_backend: str,
    is_mock: bool,
    stats: dict[str, Any],
) -> str:
    """Format execution summary and extracted metrics as structured Markdown tables."""
    val_passed = bool(trace.get("validation", {}).get("passed"))
    lines = [
        "| Execution Property | Value |",
        "| :--- | :--- |",
        f"| **Selected Task** | `{trace.get('task', 'N/A')}` |",
        f"| **VLM Backend** | `{vlm_backend}`{' *(mock)*' if is_mock else ''} |",
        f"| **Total Latency** | `{trace.get('latency_s', 0.0)}s` |",
        f"| **Validation Status** | `{'Passed' if val_passed else 'Failed'}` |",
    ]
    if stats:
        scalar_items = [(k, v) for k, v in stats.items() if isinstance(v, (int, float, str, bool))]
        if scalar_items:
            lines.append("")
            lines.append("**Extracted Metrics:**")
            for k, v in scalar_items:
                lines.append(f"- `{k}`: `{v}`")
    return "\n".join(lines)


def _load_demo_preset(preset: str) -> tuple[str | None, str | None, str, str, str, str]:
    """Load bundled demo images and matching prompt for 1-click testing."""
    presets = {
        "single": (
            str(DEMO_DIR / "single_optical.png"),
            None,
            "single",
            "optical",
            "auto",
            EXAMPLE_QUERIES[0],
        ),
        "bitemporal": (
            str(DEMO_DIR / "bitemporal_before.png"),
            str(DEMO_DIR / "bitemporal_after.png"),
            "bitemporal",
            "optical",
            "optical",
            EXAMPLE_QUERIES[1],
        ),
        "optsar": (
            str(DEMO_DIR / "optsar_optical.png"),
            str(DEMO_DIR / "optsar_sar.png"),
            "optical_sar",
            "optical",
            "sar",
            EXAMPLE_QUERIES[2],
        ),
    }
    f1, f2, mode, mod1, mod2, q = presets[preset]
    if f1 and not Path(f1).exists():
        f1 = None
    if f2 and not Path(f2).exists():
        f2 = None
    return f1, f2, mode, mod1, mod2, q


def _extract_file_path(file_obj: Any) -> str | None:
    """Normalize Gradio 4/5/6 file inputs (str, Path, FileData dict, or file object) to a path string."""
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, Path)):
        s = str(file_obj).strip()
        return s or None
    if isinstance(file_obj, dict):
        for key in ("path", "name"):
            val = file_obj.get(key)
            if isinstance(val, (str, Path)) and str(val).strip():
                return str(val).strip()
        return None
    for attr in ("path", "name"):
        val = getattr(file_obj, attr, None)
        if isinstance(val, (str, Path)) and str(val).strip():
            return str(val).strip()
    return None


def check_compatibility(
    file1: Any,
    file2: Any,
    mode: str = "auto",
    modality1: str = "auto",
    modality2: str = "auto",
) -> str:
    """Perform instant compatibility pre-check on uploaded imagery."""
    p1 = _extract_file_path(file1)
    p2 = _extract_file_path(file2)
    if not p1 and not p2:
        return "Upload at least one satellite/aerial image to perform a compatibility check."

    files = [f for f in (p1, p2) if f]
    raw_mod_tags = [
        modality1 if modality1 and modality1 != "auto" else None,
        modality2 if modality2 and modality2 != "auto" else None,
    ]
    active_mod_tags = [t for f, t in zip((p1, p2), raw_mod_tags) if f]
    safe_mode = (mode or "auto").lower().replace("-", "_")

    try:
        images: list[dict[str, Any]] = []
        for i, f_path in enumerate(files):
            tag = active_mod_tags[i] if i < len(active_mod_tags) else None
            img_dict = load_image(f_path, modality=tag)
            images.append(img_dict)

        val_result = validate_inputs(images, mode=safe_mode)

        status = "PASSED" if val_result["passed"] else "FAILED"
        status_color = "#34d399" if val_result["passed"] else "#f87171"
        border_bg = "rgba(16, 185, 129, 0.10)" if val_result["passed"] else "rgba(239, 68, 68, 0.10)"
        inferred_mode = html.escape(str(val_result.get("inferred_mode", mode)))

        lines = [
            f"<div style='border: 1px solid {status_color}; border-left: 4px solid {status_color}; padding: 0.75rem 1rem; background: {border_bg}; color: #e2e8f0; border-radius: 8px;'>",
            f"<h4 style='margin: 0; color: {status_color}; font-family: \"Space Grotesk\", sans-serif; font-size: 0.95rem;'>Compatibility Pre-Check: {status} &nbsp;|&nbsp; Mode: <code>{inferred_mode}</code></h4>",
            "<ul style='margin: 0.5rem 0 0 0; padding-left: 1.25rem; font-size: 0.85rem; color: #cbd5e1;'>",
        ]

        for img in images:
            p_name = html.escape(Path(img.get("path", "file")).name)
            mod = html.escape(str(img.get("modality", "unknown")))
            size = html.escape(str(img.get("meta", {}).get("size", "N/A")))
            bands = html.escape(str(img.get("meta", {}).get("bands", "N/A")))
            lines.append(f"<li><strong>{p_name}</strong>: Modality <code>{mod}</code>, {bands} bands, size {size}</li>")

        for msg in val_result.get("messages", []):
            lines.append(f"<li>{html.escape(str(msg))}</li>")

        lines.append("</ul></div>")
        return "".join(lines)

    except Exception as e:
        return f"<div style='padding: 0.75rem 1rem; border-left: 4px solid #f87171; background: rgba(239, 68, 68, 0.10); color: #fca5a5; border-radius: 8px;'>Error reading file: {html.escape(str(e))}</div>"


def analyze_query(
    query: str | None,
    file1: Any,
    file2: Any,
    mode: str | None = "auto",
    modality1: str | None = "auto",
    modality2: str | None = "auto",
    date1: str | None = "",
    date2: str | None = "",
) -> tuple[str, Image.Image | None, float, str, str | None, str | None]:
    """Execute SatQuery analysis pipeline via SatQueryAgent."""
    query_str = (query or "").strip()
    if not query_str:
        return (
            "Please enter a natural-language query.",
            None,
            0.0,
            "No query provided.",
            None,
            None,
        )

    p1 = _extract_file_path(file1)
    p2 = _extract_file_path(file2)
    files = [f for f in (p1, p2) if f]
    if not files:
        return (
            "Please upload at least one image file.",
            None,
            0.0,
            "No images uploaded.",
            None,
            None,
        )

    out_dir = Path(tempfile.mkdtemp(prefix="satquery_ui_"))
    _register_temp_dir(out_dir)

    try:
        agent = get_agent()

        # Load images with per-slot tags aligned to active uploads
        raw_mod_tags = [
            modality1 if modality1 and modality1 != "auto" else None,
            modality2 if modality2 and modality2 != "auto" else None,
        ]
        active_mod_tags = [t for f, t in zip((p1, p2), raw_mod_tags) if f]
        raw_dates = [(date1 or "").strip(), (date2 or "").strip()]
        active_dates = [d for f, d in zip((p1, p2), raw_dates) if f]

        image_dicts: list[dict[str, Any]] = []
        for i, f_path in enumerate(files):
            tag = active_mod_tags[i] if i < len(active_mod_tags) else None
            img_dict = load_image(f_path, modality=tag)
            image_dicts.append(img_dict)

        clean_mode = (mode or "auto").lower().replace("-", "_")

        # Run agent with optional acquisition dates
        run_kwargs: dict[str, Any] = {
            "query": query_str,
            "images": image_dicts,
            "mode": clean_mode,
            "output_dir": out_dir,
        }
        if any(active_dates):
            run_kwargs["dates"] = active_dates

        result = agent.run(**run_kwargs)

        raw_answer = result.get("text", "")
        confidence = float(result.get("confidence", 0.0))
        overlay_path = result.get("overlay")

        overlay_img: Image.Image | None = None
        preview_path: Path | None = None
        if overlay_path and Path(overlay_path).exists():
            try:
                with Image.open(overlay_path) as im:
                    overlay_img = im.copy()
            except Exception:
                overlay_img = None
        elif image_dicts:
            # Single-image tools (VQA / caption) have no computed mask; show the rendered input image
            try:
                overlay_img = render_for_vlm(image_dicts[0])
                preview_path = out_dir / "input_preview.png"
                overlay_img.save(str(preview_path))
            except Exception:
                overlay_img = None
                preview_path = None

        trace = result.get("trace", {})
        outputs_meta = trace.get("outputs", {})
        stats = result.get("stats", {})
        vlm_backend = outputs_meta.get("vlm_backend") or stats.get("vlm_backend") or "unknown"
        is_mock = bool(outputs_meta.get("mock") or stats.get("vlm_mock"))
        task_name = str(trace.get("task") or result.get("task") or "vqa")
        latency_s = float(trace.get("latency_s", 0.0))

        answer_text = _format_structured_output(
            raw_text=raw_answer,
            task=task_name,
            confidence=confidence,
            latency_s=latency_s,
            vlm_backend=str(vlm_backend),
            is_mock=is_mock,
            stats=stats,
        )

        summary_text = _format_trace_summary(
            trace=trace,
            vlm_backend=str(vlm_backend),
            is_mock=is_mock,
            stats=stats,
        )

        # Export report & trace files for download (embed structured text in HTML report too)
        report_trace = dict(trace)
        if isinstance(trace.get("outputs"), dict):
            report_trace["outputs"] = {**trace["outputs"], "text": answer_text}
        report_html_path = out_dir / "satquery_report.html"
        generate_html_report(report_trace, report_html_path, preview_image_path=preview_path)

        trace_json_path = out_dir / "trace.json"
        export_json_trace(trace, trace_json_path)

        return (
            answer_text,
            overlay_img,
            round(confidence, 2),
            summary_text,
            str(report_html_path),
            str(trace_json_path),
        )
    except Exception as exc:
        logger.exception("Error in analyze_query: %s", exc)
        return (
            f"Error running analysis: {exc}",
            None,
            0.0,
            f"**Error:** `{exc}`",
            None,
            None,
        )


def get_theme():
    """Return the Orbital Telemetry HUD Gradio theme used by SatQuery AI."""
    import gradio as gr

    return gr.themes.Base(
        primary_hue="cyan",
        secondary_hue="amber",
        neutral_hue="slate",
    ).set(
        body_background_fill="#070b14",
        body_background_fill_dark="#070b14",
        body_text_color="#e2e8f0",
        body_text_color_dark="#e2e8f0",
        background_fill_primary="#0f172a",
        background_fill_primary_dark="#0f172a",
        background_fill_secondary="#172033",
        background_fill_secondary_dark="#172033",
        code_background_fill="#1e293b",
        code_background_fill_dark="#1e293b",
        block_background_fill="#0f172a",
        block_background_fill_dark="#0f172a",
        block_border_color="#1e293b",
        block_border_color_dark="#1e293b",
        block_label_text_color="#94a3b8",
        block_label_text_color_dark="#94a3b8",
        block_title_text_color="#f8fafc",
        block_title_text_color_dark="#f8fafc",
        input_background_fill="#0b1120",
        input_background_fill_dark="#0b1120",
        input_border_color="#334155",
        input_border_color_dark="#334155",
        table_text_color="#e2e8f0",
        table_text_color_dark="#e2e8f0",
        button_primary_background_fill="#00e5ff",
        button_primary_background_fill_hover="#38bdf8",
        button_primary_text_color="#030712",
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_hover="#334155",
        button_secondary_text_color="#e2e8f0",
    )


def _theme_in_launch(gr_module: Any) -> bool:
    """Return True on Gradio 6+, where `theme` belongs on `launch()` rather than `Blocks()`."""
    try:
        return "theme" in inspect.signature(gr_module.Blocks.launch).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _css_in_launch(gr_module: Any) -> bool:
    """Return True on Gradio 6+, where `css` belongs on `launch()` rather than `Blocks()`."""
    try:
        return "css" in inspect.signature(gr_module.Blocks.launch).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def build_app():
    """Construct Gradio Interface with Orbital Telemetry HUD layout and structured outputs."""
    import gradio as gr

    blocks_kwargs: dict[str, Any] = {"title": "SatQuery AI — Remote Sensing Assistant"}
    if not _theme_in_launch(gr):
        blocks_kwargs["theme"] = get_theme()
    if not _css_in_launch(gr):
        blocks_kwargs["css"] = _RAW_HUD_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            _CUSTOM_HUD_CSS
            + """
            <div class="sq-hero">
              <div>
                <h1 class="sq-hero-title">🛰️ SatQuery AI — Orbital Telemetry Console</h1>
                <p class="sq-hero-sub">Agentic Vision-Language Intelligence for Optical, Multispectral &amp; SAR Earth Observation</p>
              </div>
              <div class="sq-badges">
                <span class="sq-pill sq-pill-live">● SYSTEM ONLINE</span>
                <span class="sq-pill sq-pill-opt">OPTICAL / S2</span>
                <span class="sq-pill sq-pill-sar">SAR / S1</span>
              </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # Left Column: Inputs, Demo Presets & Compatibility
            with gr.Column(scale=5, elem_classes=["sq-panel"]):
                gr.HTML("<div class='sq-section-hdr'>1. Imagery Ingestion &amp; Telemetry Pre-Check</div>")
                with gr.Row():
                    file1 = gr.File(
                        label="Image 1 (Base / Earlier / Optical)",
                        file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"],
                    )
                    file2 = gr.File(
                        label="Image 2 (Later / SAR — Optional)",
                        file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"],
                    )

                with gr.Row():
                    btn_demo_single = gr.Button("Demo: Single Optical", size="sm")
                    btn_demo_chg = gr.Button("Demo: Bi-Temporal Pair", size="sm")
                    btn_demo_sar = gr.Button("Demo: Optical-SAR Pair", size="sm")

                with gr.Row():
                    mode_dropdown = gr.Dropdown(
                        label="Operational Mode",
                        choices=["auto", "single", "optical_sar", "bitemporal"],
                        value="auto",
                    )

                with gr.Accordion("Optional Per-File Modality Tags & Acquisition Dates", open=False):
                    with gr.Row():
                        modality1 = gr.Dropdown(label="Image 1 Modality", choices=["auto", "optical", "sar"], value="auto")
                        date1 = gr.Textbox(label="Date 1 (YYYY-MM-DD)", placeholder="e.g. 2023-01-15")
                    with gr.Row():
                        modality2 = gr.Dropdown(label="Image 2 Modality", choices=["auto", "optical", "sar"], value="auto")
                        date2 = gr.Textbox(label="Date 2 (YYYY-MM-DD)", placeholder="e.g. 2023-08-20")

                compat_box = gr.HTML(
                    value=(
                        "<div style='padding: 0.75rem 1rem; border: 1px dashed #334155; border-radius: 8px; "
                        "color: #94a3b8; font-size: 0.85rem;'>"
                        "Upload GeoTIFF/PNG imagery or load a Demo Pair above to run format &amp; CRS validation.</div>"
                    ),
                    label="Compatibility Status",
                )

                # Event listener for live compatibility check
                for trigger in [file1.change, file2.change, mode_dropdown.change, modality1.change, modality2.change]:
                    trigger(
                        fn=check_compatibility,
                        inputs=[file1, file2, mode_dropdown, modality1, modality2],
                        outputs=[compat_box],
                    )

            # Right Column: Query & Structured Outputs
            with gr.Column(scale=7, elem_classes=["sq-panel"]):
                gr.HTML("<div class='sq-section-hdr'>2. Natural Language Query &amp; Structured Analysis</div>")
                query_input = gr.Textbox(
                    label="Query",
                    placeholder="Ask about land cover, water presence, bi-temporal changes, or optical-SAR fusion...",
                    lines=2,
                )

                with gr.Row():
                    btn_desc = gr.Button("Describe Scene", size="sm")
                    btn_chg = gr.Button("Change Analysis", size="sm")
                    btn_sar = gr.Button("Optical-SAR Fusion", size="sm")
                    btn_water = gr.Button("Water Detection", size="sm")

                run_btn = gr.Button("🚀 Run SatQuery Analysis", variant="primary", size="lg")

                answer_output = gr.Markdown(
                    value="*Upload imagery and run a query to view structured findings, observations, and geospatial metrics.*",
                    label="Structured Analysis Output",
                    elem_classes=["sq-answer-card"],
                )

                with gr.Row():
                    with gr.Column(scale=3):
                        overlay_output = gr.Image(label="Visual Evidence Overlay / Scene Preview", type="pil")
                    with gr.Column(scale=2):
                        conf_slider = gr.Slider(label="Confidence Score", minimum=0.0, maximum=1.0, value=0.0, interactive=False)
                        with gr.Accordion("Execution Summary & Metrics Trace", open=True):
                            summary_output = gr.Markdown()

                with gr.Row():
                    if hasattr(gr, "DownloadButton"):
                        download_html = gr.DownloadButton(label="Download HTML Report")
                        download_json = gr.DownloadButton(label="Download JSON Trace")
                    else:
                        download_html = gr.File(label="Download HTML Report", interactive=False)
                        download_json = gr.File(label="Download JSON Trace", interactive=False)

        # Demo preset loaders
        btn_demo_single.click(
            fn=lambda: _load_demo_preset("single"),
            outputs=[file1, file2, mode_dropdown, modality1, modality2, query_input],
        )
        btn_demo_chg.click(
            fn=lambda: _load_demo_preset("bitemporal"),
            outputs=[file1, file2, mode_dropdown, modality1, modality2, query_input],
        )
        btn_demo_sar.click(
            fn=lambda: _load_demo_preset("optsar"),
            outputs=[file1, file2, mode_dropdown, modality1, modality2, query_input],
        )

        # Preset query button handlers
        btn_desc.click(fn=lambda: EXAMPLE_QUERIES[0], outputs=[query_input])
        btn_chg.click(fn=lambda: EXAMPLE_QUERIES[1], outputs=[query_input])
        btn_sar.click(fn=lambda: EXAMPLE_QUERIES[2], outputs=[query_input])
        btn_water.click(fn=lambda: EXAMPLE_QUERIES[4], outputs=[query_input])

        # Execution handler
        run_btn.click(
            fn=analyze_query,
            inputs=[query_input, file1, file2, mode_dropdown, modality1, modality2, date1, date2],
            outputs=[
                answer_output,
                overlay_output,
                conf_slider,
                summary_output,
                download_html,
                download_json,
            ],
        )

    return demo


def main() -> None:
    """Launch Gradio application."""
    parser = argparse.ArgumentParser(description="SatQuery AI Gradio Interface")
    parser.add_argument("--share", action="store_true", help="Generate public URL (Kaggle/Colab)")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind to")
    parser.add_argument("--server-name", type=str, default="127.0.0.1", help="Server name or IP")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["auto", "ollama", "openai", "transformers", "mock"],
        help="Override VLM backend (default: auto-detect Ollama on CPU / transformers on CUDA)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override HuggingFace VLM model ID (e.g. Qwen/Qwen2.5-VL-7B-Instruct)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Path to a PEFT LoRA adapter directory (e.g. /content/drive/MyDrive/SatQuery_Cache/lora_adapter_7b)",
    )
    parser.add_argument(
        "--adapter-scale",
        type=float,
        default=None,
        help="Scale LoRA adapter strength (e.g. 0.25 blends domain tuning without rigid dataset templates; 0 disables)",
    )
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="Disable auto-loading models/lora_adapter (use clean base model weights)",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Pre-load the VLM into GPU/RAM at startup so the first query is fast",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Load model in float16/bfloat16 instead of 4-bit NF4 (faster inference on 16 GB T4 GPU)",
    )
    args = parser.parse_args()

    if args.backend:
        os.environ["SATQUERY_VLM_BACKEND"] = args.backend
        if args.backend == "mock":
            os.environ["SATQUERY_MOCK_VLM"] = "1"
    if args.model:
        os.environ["SATQUERY_MODEL"] = args.model
    if args.adapter:
        os.environ["SATQUERY_ADAPTER"] = args.adapter
    if args.adapter_scale is not None:
        os.environ["SATQUERY_ADAPTER_SCALE"] = str(args.adapter_scale)
    if args.no_adapter:
        os.environ["SATQUERY_DISABLE_ADAPTER"] = "1"
    if args.no_4bit:
        os.environ["SATQUERY_USE_4BIT"] = "0"

    if args.preload:
        from satquery.tools import get_vlm

        print("Pre-loading VLM model into memory...")
        get_vlm()._load_model()
        print("VLM ready.")

    is_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
    share_url = args.share or is_kaggle

    print("=" * 60)
    print("SatQuery AI — Gradio Web Interface")
    print(f"  Mode: {'Cloud / Kaggle Public Link' if share_url else 'Local'}")
    print(f"  Host: {args.server_name}:{args.port}")
    print("=" * 60)

    import gradio as gr

    demo = build_app()
    launch_kwargs: dict[str, Any] = {
        "server_name": args.server_name,
        "server_port": args.port,
        "share": share_url,
        "allowed_paths": [tempfile.gettempdir()],
    }
    if _theme_in_launch(gr):
        launch_kwargs["theme"] = get_theme()
    if _css_in_launch(gr):
        launch_kwargs["css"] = _RAW_HUD_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
