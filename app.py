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

# Preset demonstration queries
EXAMPLE_QUERIES = [
    "Describe the land-cover and major objects visible in this image.",
    "What changed between these two dates, and where did the change occur?",
    "Use the optical and SAR images together to identify built-up and water-covered regions.",
    "Has the built-up area increased, decreased, or remained unchanged?",
    "Is there water or standing floodwater present in this scene?",
    "Provide a detailed description of terrain features and vegetation distribution.",
]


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
        status_color = "#16a34a" if val_result["passed"] else "#dc2626"
        inferred_mode = html.escape(str(val_result.get("inferred_mode", mode)))

        lines = [
            f"<div style='border-left: 4px solid {status_color}; padding: 0.5rem 1rem; background: #f8fafc; color: #0f172a; border-radius: 4px;'>",
            f"<h4 style='margin: 0; color: {status_color};'>Compatibility Pre-Check: {status} (Mode: {inferred_mode})</h4>",
            "<ul style='margin: 0.5rem 0 0 0; padding-left: 1.25rem; font-size: 0.875rem; color: #1e293b;'>",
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
        return f"<div style='color: #dc2626;'>Error reading file: {html.escape(str(e))}</div>"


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

        answer_text = result.get("text", "")
        # Escape tildes so Gradio's GFM Markdown parser doesn't turn '~144,088 ... ~112,800' into strikethrough
        answer_text = answer_text.replace("~", r"\~")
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

        if is_mock:
            answer_text = (
                "> **Warning — Simulated Mock VLM Mode:** Outputs are placeholders "
                "(`SATQUERY_MOCK_VLM=1`). Run Ollama (`ollama pull qwen2.5vl:3b`) for real local inference.\n\n"
                + answer_text
            )

        summary_lines = [
            f"**Selected Task:** `{trace.get('task', 'N/A')}`",
            f"**VLM Backend:** `{vlm_backend}`{' *(mock)*' if is_mock else ''}",
            f"**Latency:** `{trace.get('latency_s', 0.0)}s`",
            f"**Validation:** `{'Passed' if trace.get('validation', {}).get('passed') else 'Failed'}`",
        ]
        if stats:
            summary_lines.append("**Extracted Metrics:**")
            for k, v in stats.items():
                if isinstance(v, (int, float, str, bool)):
                    summary_lines.append(f"- {k}: `{v}`")

        summary_text = "\n\n".join(summary_lines)

        # Export report & trace files for download
        report_html_path = out_dir / "satquery_report.html"
        generate_html_report(trace, report_html_path, preview_image_path=preview_path)

        trace_json_path = out_dir / "trace.json"
        export_json_trace(trace, trace_json_path)

        return (
            answer_text,
            overlay_img,
            confidence,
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
    """Return the Gradio UI theme used by SatQuery AI."""
    import gradio as gr

    return gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    )


def _theme_in_launch(gr_module: Any) -> bool:
    """Return True on Gradio 6+, where `theme` belongs on `launch()` rather than `Blocks()`."""
    try:
        return "theme" in inspect.signature(gr_module.Blocks.launch).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def build_app():
    """Construct Gradio Interface."""
    import gradio as gr

    blocks_kwargs: dict[str, Any] = {"title": "SatQuery AI — Remote Sensing Assistant"}
    if not _theme_in_launch(gr):
        blocks_kwargs["theme"] = get_theme()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            """
            # 🛰️ SatQuery AI — Agentic Remote Sensing Assistant
            **Analyze Optical, Multispectral, and Synthetic Aperture Radar (SAR) Earth Observation Imagery**
            """
        )

        with gr.Row():
            # Left Column: Inputs & Compatibility
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload Imagery")
                with gr.Row():
                    file1 = gr.File(label="Image 1 (Base / Earlier / Optical)", file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"])
                    file2 = gr.File(label="Image 2 (Later / SAR)", file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"])

                with gr.Row():
                    mode_dropdown = gr.Dropdown(
                        label="Operational Mode",
                        choices=["auto", "single", "optical_sar", "bitemporal"],
                        value="auto",
                    )

                with gr.Accordion("Optional Per-File Tags & Metadata", open=False):
                    with gr.Row():
                        modality1 = gr.Dropdown(label="Image 1 Modality", choices=["auto", "optical", "sar"], value="auto")
                        date1 = gr.Textbox(label="Date 1 (YYYY-MM-DD)", placeholder="e.g. 2023-01-15")
                    with gr.Row():
                        modality2 = gr.Dropdown(label="Image 2 Modality", choices=["auto", "optical", "sar"], value="auto")
                        date2 = gr.Textbox(label="Date 2 (YYYY-MM-DD)", placeholder="e.g. 2023-08-20")

                compat_box = gr.HTML(
                    value="<div style='color: #64748b; font-size: 0.875rem;'>Upload images to preview format compatibility.</div>",
                    label="Compatibility Status",
                )

                # Event listener for live compatibility check
                for trigger in [file1.change, file2.change, mode_dropdown.change, modality1.change, modality2.change]:
                    trigger(
                        fn=check_compatibility,
                        inputs=[file1, file2, mode_dropdown, modality1, modality2],
                        outputs=[compat_box],
                    )

            # Right Column: Query & Outputs
            with gr.Column(scale=1):
                gr.Markdown("### 2. Natural Language Query")
                query_input = gr.Textbox(
                    label="Query",
                    placeholder="Enter a remote-sensing question or click an example below...",
                    lines=2,
                )

                gr.Markdown("**Example Prompts:**")
                with gr.Row():
                    btn_desc = gr.Button("Describe Scene", size="sm")
                    btn_chg = gr.Button("Change Analysis", size="sm")
                    btn_sar = gr.Button("Optical-SAR Fusion", size="sm")
                    btn_water = gr.Button("Water Detection", size="sm")

                run_btn = gr.Button("🚀 Run SatQuery AI", variant="primary", size="lg")

                gr.Markdown("### 3. Analysis Results")
                answer_output = gr.Markdown(label="Analysis Output")
                conf_slider = gr.Slider(label="Confidence Score", minimum=0.0, maximum=1.0, value=0.0, interactive=False)
                overlay_output = gr.Image(label="Visual Evidence Overlay", type="pil")

                with gr.Accordion("Execution Summary & Trace", open=False):
                    summary_output = gr.Markdown()

                with gr.Row():
                    if hasattr(gr, "DownloadButton"):
                        download_html = gr.DownloadButton(label="Download HTML Report")
                        download_json = gr.DownloadButton(label="Download JSON Trace")
                    else:
                        download_html = gr.File(label="Download HTML Report", interactive=False)
                        download_json = gr.File(label="Download JSON Trace", interactive=False)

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
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
