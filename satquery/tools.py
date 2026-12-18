"""Tool implementations for SatQuery AI.

Contains tools:
- vqa: Single-image visual question answering using fine-tuned VLM.
- caption: Remote-sensing scene captioning and description.
- change_analyze: Bi-temporal image difference mapping and VLM change analysis (Step 4).
- optsar_analyze: Complementary optical-SAR feature extraction (Step 5).
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter, label as ndimage_label
from skimage.filters import threshold_otsu
from skimage.morphology import opening, closing, disk

from satquery.io import (
    percentile_stretch,
    render_for_vlm,
    render_overlay,
    resolve_optical_bands,
)
from satquery.vlm import VLMClient, is_compatible_peft_adapter

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Standardized result returned by all SatQuery tools."""

    tool: str
    text: str
    overlay_png: str | None  # path to evidence image or None
    stats: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0  # 0.0 to 1.0
    params_used: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


# ── Shared VLM singleton ────────────────────────────────────────────────────

_vlm_instance: VLMClient | None = None


def get_vlm(
    adapter_path: str | None = None,
    model_name: str | None = None,
    **kwargs: Any,
) -> VLMClient:
    """Return (and lazily create) the shared VLM instance.

    The singleton is reused across tool calls to avoid reloading the heavy
    model. Call ``reset_vlm()`` to force a fresh load.
    """
    global _vlm_instance
    if _vlm_instance is not None:
        req_backend = kwargs.get("backend")
        needs_recreate = (
            (model_name is not None and model_name != _vlm_instance.model_name)
            or (adapter_path is not None and adapter_path != _vlm_instance.adapter_path)
            or (req_backend is not None and req_backend.strip().lower() != _vlm_instance._requested_backend)
        )
        if needs_recreate:
            logger.warning(
                "get_vlm() called with updated configuration (model=%s, adapter=%s, backend=%s); "
                "reinitializing shared VLM singleton.",
                model_name,
                adapter_path,
                req_backend,
            )
            _vlm_instance.unload()
            _vlm_instance = None

    if _vlm_instance is None:
        resolved_model = model_name or os.environ.get("SATQUERY_MODEL") or "Qwen/Qwen2.5-VL-3B-Instruct"
        disable_adapter = os.environ.get("SATQUERY_DISABLE_ADAPTER", "0").strip().lower() in {"1", "true", "yes"}
        # Auto-detect adapter from SATQUERY_ADAPTER or default models/lora_adapter if compatible
        if adapter_path is None and not disable_adapter:
            candidate_adapter = os.environ.get("SATQUERY_ADAPTER") or "models/lora_adapter"
            valid_adapter, _ = is_compatible_peft_adapter(
                candidate_adapter,
                expected_base_model=resolved_model,
            )
            if valid_adapter:
                adapter_path = candidate_adapter
        _vlm_instance = VLMClient(
            model_name=resolved_model,
            adapter_path=None if disable_adapter else adapter_path,
            **kwargs,
        )
    return _vlm_instance


def reset_vlm() -> None:
    """Unload the shared VLM and clear the singleton."""
    global _vlm_instance
    if _vlm_instance is not None:
        _vlm_instance.unload()
        _vlm_instance = None


# ═══════════════════════════════════════════════════════════════════════════
#  Tool 1 — VQA
# ═══════════════════════════════════════════════════════════════════════════


def vqa(
    image_dict: dict[str, Any],
    question: str,
    max_new_tokens: int = 256,
    vlm: VLMClient | None = None,
) -> ToolResult:
    """Visual Question Answering on a single remote-sensing image.

    Parameters
    ----------
    image_dict : dict
        An image dict returned by ``satquery.io.load_image``.
    question : str
        Natural-language question about the image.
    max_new_tokens : int
        Maximum tokens for the answer (clamped to 16-256).
    vlm : VLMClient | None
        Optional pre-initialised VLM. Uses shared singleton if *None*.

    Returns
    -------
    ToolResult
    """
    t0 = time.perf_counter()

    max_new_tokens = max(16, min(256, int(max_new_tokens)))
    vlm_client = vlm or get_vlm()

    # Render image for the VLM
    pil_image = render_for_vlm(image_dict)

    # Build prompt — plain everyday English so anyone can understand the answer
    prompt = (
        "Answer the following question about this satellite image in clear, simple everyday English that anyone can easily understand. "
        "Avoid heavy technical jargon (use simple words like 'water', 'trees and greenery', 'farmland', 'buildings', and 'roads'). "
        "Respond in plain text (no code blocks or Markdown tables):\n"
        "- Start with one clear, direct answer sentence.\n"
        "- Follow with 2-3 short bullet points using '- ' explaining what is visible and where (e.g. top-left, center, bottom-right).\n"
        "Describe only what you can directly see — never guess country names, seasons, area in square meters, or climate zones.\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    result = vlm_client.generate(
        images=[pil_image],
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )

    latency = time.perf_counter() - t0

    return ToolResult(
        tool="vqa",
        text=result["text"],
        overlay_png=None,
        stats={
            "token_count": result["token_count"],
            "vlm_backend": result.get("backend", getattr(vlm_client, "backend", "unknown")),
            "vlm_mock": bool(result.get("mock", getattr(vlm_client, "is_mock", False))),
        },
        confidence=result["confidence"],
        params_used={"max_new_tokens": max_new_tokens},
        latency_s=max(0.01, round(latency, 2)),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Tool 2 — Caption
# ═══════════════════════════════════════════════════════════════════════════


_CAPTION_PROMPTS = {
    "brief": (
        "You are a helpful remote-sensing assistant. "
        "Write one simple, easy-to-understand sentence describing the main things visible in this satellite image "
        "(such as greenery, water, farmland, roads, or buildings). "
        "Describe only what is visible — never guess country names, seasons, area in square meters, or climate zones."
    ),
    "detailed": (
        "You are a helpful remote-sensing assistant. "
        "Describe what is visible in this satellite image in simple, everyday English that anyone can easily understand. "
        "Avoid heavy technical jargon (say 'farmland' instead of 'arable land', 'buildings and roads' instead of 'urban fabric', 'trees and greenery' instead of 'vegetation canopy'). "
        "Write in plain text (no code blocks or tables): start with one clear summary sentence of the overall scene, "
        "then write 3-4 short bullet points using '- ' explaining what appears in different parts of the image "
        "(such as top-left, center, bottom-right) covering greenery, water, farms, roads, or buildings. "
        "Describe only what is clearly visible — never guess country names, seasons, area in square meters, or climate zones."
    ),
}


def caption(
    image_dict: dict[str, Any],
    detail: str = "detailed",
    vlm: VLMClient | None = None,
) -> ToolResult:
    """Generate a caption / scene description for a remote-sensing image.

    Parameters
    ----------
    image_dict : dict
        An image dict returned by ``satquery.io.load_image``.
    detail : str
        ``"brief"`` for a one-liner or ``"detailed"`` for a full description.
    vlm : VLMClient | None
        Optional pre-initialised VLM. Uses shared singleton if *None*.

    Returns
    -------
    ToolResult
    """
    t0 = time.perf_counter()

    detail = detail.strip().lower()
    if detail not in _CAPTION_PROMPTS:
        logger.warning("Unknown detail level '%s'; defaulting to 'detailed'.", detail)
        detail = "detailed"

    vlm_client = vlm or get_vlm()
    pil_image = render_for_vlm(image_dict)
    prompt = _CAPTION_PROMPTS[detail]

    # Use more tokens for detailed captions so multi-sentence descriptions finish cleanly
    max_tokens = 64 if detail == "brief" else 320

    result = vlm_client.generate(
        images=[pil_image],
        prompt=prompt,
        max_new_tokens=max_tokens,
    )

    latency = time.perf_counter() - t0

    return ToolResult(
        tool="caption",
        text=result["text"],
        overlay_png=None,
        stats={
            "token_count": result["token_count"],
            "vlm_backend": result.get("backend", getattr(vlm_client, "backend", "unknown")),
            "vlm_mock": bool(result.get("mock", getattr(vlm_client, "is_mock", False))),
        },
        confidence=result["confidence"],
        params_used={"detail": detail},
        latency_s=max(0.01, round(latency, 2)),
    )



# ═══════════════════════════════════════════════════════════════════════════
#  Tool 3 — Change Analyze (Bi-temporal)
# ═══════════════════════════════════════════════════════════════════════════


def _resize_multiband_array(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a (bands, H, W) array to (bands, target_h, target_w) via bilinear interpolation."""
    resized_bands = []
    for b in range(arr.shape[0]):
        pil_band = Image.fromarray(arr[b].astype(np.float32), mode="F")
        pil_resized = pil_band.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        resized_bands.append(np.array(pil_resized))
    return np.stack(resized_bands, axis=0)


def _align_pair(
    arr1: np.ndarray, arr2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Resize / align two raster arrays to the same (bands, H, W) grid.

    Both arrays are expected in (bands, H, W) format.
    Returns the aligned pair and a list of warning messages.
    """
    warnings: list[str] = []

    # Match band count — take the minimum number of bands
    b1, h1, w1 = arr1.shape
    b2, h2, w2 = arr2.shape
    min_bands = min(b1, b2)
    if b1 != b2:
        warnings.append(
            f"Band count mismatch ({b1} vs {b2}); using first {min_bands} bands."
        )
        arr1 = arr1[:min_bands]
        arr2 = arr2[:min_bands]

    # Resize to smaller spatial extent if sizes differ
    if (h1, w1) != (h2, w2):
        warnings.append(
            f"Spatial size mismatch ({w1}×{h1} vs {w2}×{h2}); "
            f"resizing to ({min(w1, w2)}×{min(h1, h2)})."
        )
        target_h, target_w = min(h1, h2), min(w1, w2)
        if (h1, w1) != (target_h, target_w):
            arr1 = _resize_multiband_array(arr1, target_h, target_w)
        if (h2, w2) != (target_h, target_w):
            arr2 = _resize_multiband_array(arr2, target_h, target_w)

    return arr1, arr2, warnings


def _align_image_dicts(
    img1: dict[str, Any],
    img2: dict[str, Any],
    match_bands: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Geospatially co-register two image dicts when GeoTIFF CRS/transform exist.

    - If both images carry valid ``crs`` and ``transform`` metadata and differ in
      CRS, transform, or grid shape, reprojects ``img2`` onto ``img1``'s exact
      geospatial grid using ``rasterio.warp.reproject`` (bilinear resampling).
    - Otherwise falls back to pixel-grid alignment (``_align_pair`` / resize).
    """
    arr1 = img1["array"]
    arr2 = img2["array"]
    meta1 = img1.get("meta") or {}
    meta2 = img2.get("meta") or {}
    crs1, crs2 = meta1.get("crs"), meta2.get("crs")
    tf1, tf2 = meta1.get("transform"), meta2.get("transform")

    warnings: list[str] = []

    needs_geowarp = (
        crs1 is not None
        and crs2 is not None
        and tf1 is not None
        and tf2 is not None
        and (
            crs1 != crs2
            or tuple(tf1[:6]) != tuple(tf2[:6])
            or arr1.shape[1:] != arr2.shape[1:]
        )
    )

    if needs_geowarp:
        try:
            from affine import Affine
            from rasterio.crs import CRS
            from rasterio.warp import Resampling, reproject

            dst_h, dst_w = arr1.shape[1], arr1.shape[2]
            dst_tf = Affine(*tf1[:6])
            src_tf = Affine(*tf2[:6])
            dst_crs = CRS.from_user_input(crs1)
            src_crs = CRS.from_user_input(crs2)

            warped = np.zeros((arr2.shape[0], dst_h, dst_w), dtype=np.float32)
            for b in range(arr2.shape[0]):
                reproject(
                    source=arr2[b].astype(np.float32),
                    destination=warped[b],
                    src_transform=src_tf,
                    src_crs=src_crs,
                    dst_transform=dst_tf,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )
            arr2 = warped
            warnings.append(
                f"Geospatially reprojected image 2 ({crs2}) onto image 1 grid ({crs1}, {dst_w}×{dst_h})."
            )
        except Exception as exc:
            logger.warning("GeoTIFF reprojection failed (%s); falling back to pixel resize.", exc)
            warnings.append(f"GeoTIFF reprojection failed ({exc}); fell back to pixel resize.")

    if match_bands:
        arr1, arr2, fallback_warns = _align_pair(arr1, arr2)
        warnings.extend(fallback_warns)
    else:
        h1, w1 = arr1.shape[1], arr1.shape[2]
        h2, w2 = arr2.shape[1], arr2.shape[2]
        if (h1, w1) != (h2, w2):
            target_h, target_w = min(h1, h2), min(w1, w2)
            warnings.append(
                f"Optical-SAR size mismatch ({w1}×{h1} vs {w2}×{h2}); "
                f"aligning to ({target_w}×{target_h})."
            )
            if (h1, w1) != (target_h, target_w):
                arr1 = _resize_multiband_array(arr1, target_h, target_w)
            if (h2, w2) != (target_h, target_w):
                arr2 = _resize_multiband_array(arr2, target_h, target_w)

    return arr1, arr2, warnings


def _compute_change_mask(
    arr1: np.ndarray,
    arr2: np.ndarray,
    diff_threshold: float | None = None,
    min_blob_area: int = 50,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute a binary change mask from two aligned arrays.

    Parameters
    ----------
    arr1, arr2 : np.ndarray
        Aligned arrays of shape (bands, H, W).
    diff_threshold : float | None
        Fixed threshold (0.0–1.0) on the normalised difference.
        If *None*, Otsu's method is used.
    min_blob_area : int
        Blobs smaller than this (in pixels) are removed.
    sigma : float
        Gaussian blur sigma applied before thresholding.

    Returns
    -------
    mask : np.ndarray
        Binary change mask (H, W), dtype bool.
    diff_map : np.ndarray
        Single-channel normalised difference image (H, W), range [0, 1].
    threshold_used : float
        The threshold value that was applied.
    """
    # Convert to float for safe arithmetic
    a1 = arr1.astype(np.float64)
    a2 = arr2.astype(np.float64)

    # Joint per-band normalisation to [0, 1]
    # Both images are normalised using the same min/max per band so that
    # real intensity changes are preserved in the difference.
    a1_norm = np.empty_like(a1)
    a2_norm = np.empty_like(a2)
    for b in range(a1.shape[0]):
        finite1 = a1[b][np.isfinite(a1[b])]
        finite2 = a2[b][np.isfinite(a2[b])]
        if finite1.size == 0 or finite2.size == 0:
            a1_norm[b] = np.zeros_like(a1[b])
            a2_norm[b] = np.zeros_like(a2[b])
            continue
        lo = min(float(np.min(finite1)), float(np.min(finite2)))
        hi = max(float(np.max(finite1)), float(np.max(finite2)))
        if hi - lo > 1e-8:
            a1_norm[b] = (a1[b] - lo) / (hi - lo)
            a2_norm[b] = (a2[b] - lo) / (hi - lo)
        else:
            a1_norm[b] = np.zeros_like(a1[b])
            a2_norm[b] = np.zeros_like(a2[b])

    # Absolute difference, then mean across bands → single channel (NaN-safe)
    abs_diff = np.abs(a2_norm - a1_norm)
    valid_mask = np.all(np.isfinite(abs_diff), axis=0)
    diff_map = np.where(valid_mask, np.mean(np.nan_to_num(abs_diff, nan=0.0), axis=0), 0.0)  # (H, W) in [0, 1]

    # Gaussian blur to suppress noise (NaNs already masked to 0.0)
    diff_smooth = gaussian_filter(diff_map, sigma=sigma)

    # Threshold (run Otsu strictly on finite/valid pixels)
    if diff_threshold is not None:
        thr = float(np.clip(diff_threshold, 0.1, 0.5))
    elif not np.any(valid_mask):
        thr = 1.0
    else:
        valid_smooth = diff_smooth[valid_mask]
        diff_range = float(np.max(valid_smooth) - np.min(valid_smooth))
        if diff_range < 1e-8:
            # Constant diff → no change at all
            thr = 1.0  # nothing exceeds this → empty mask
        else:
            try:
                thr = float(threshold_otsu(valid_smooth))
            except ValueError:
                thr = 0.2  # fallback

    mask = valid_mask & (diff_smooth >= thr)

    # Morphological open then close to clean up
    selem = disk(2)
    mask = opening(mask.astype(np.uint8), selem).astype(bool)
    mask = closing(mask.astype(np.uint8), selem).astype(bool)

    # Remove tiny blobs
    if min_blob_area > 0:
        labelled, num_features = ndimage_label(mask)
        for region_id in range(1, num_features + 1):
            if np.sum(labelled == region_id) < min_blob_area:
                mask[labelled == region_id] = False

    return mask, diff_map, thr


def change_analyze(
    image_dict_before: dict[str, Any],
    image_dict_after: dict[str, Any],
    query: str = "",
    mode: str = "describe",
    diff_threshold: float | None = None,
    vlm: VLMClient | None = None,
    output_dir: str | None = None,
    dates: list[str] | tuple[str, ...] | None = None,
) -> ToolResult:
    """Bi-temporal change analysis: difference mask + VLM description.

    Implements Spec §8.2:
    1. Align the pair to the same grid.
    2. Normalise per band; compute absolute difference → single channel.
    3. Gaussian blur, threshold (Otsu or diff_threshold), morphological
       open/close, remove tiny blobs.
    4. Overlay change mask in red on the later image. Report change_pct.
    5. Prompt VLM with both images for change description / VQA.

    Parameters
    ----------
    image_dict_before : dict
        Image dict (from ``satquery.io.load_image``) for the earlier date.
    image_dict_after : dict
        Image dict for the later date.
    query : str
        User question (used in ``vqa`` mode).
    mode : str
        ``"describe"`` for free-form change description,
        ``"vqa"`` to append the user query.
    diff_threshold : float | None
        Manual threshold (clamped to 0.1–0.5).  None → Otsu.
    vlm : VLMClient | None
        Pre-initialised VLM.  Uses shared singleton if *None*.
    output_dir : str | None
        Directory to save the overlay PNG.  Defaults to a temp directory.

    Returns
    -------
    ToolResult
    """
    t0 = time.perf_counter()

    # ── Validate & clamp params ──────────────────────────────────────────
    mode = mode.strip().lower()
    if mode not in ("describe", "vqa"):
        logger.warning("Unknown change mode '%s'; defaulting to 'describe'.", mode)
        mode = "describe"

    if diff_threshold is not None:
        diff_threshold = float(np.clip(diff_threshold, 0.1, 0.5))

    # ── 1. Align the pair (geospatial reprojection when CRS/transform exist) ──
    arr_before, arr_after, align_warnings = _align_image_dicts(
        image_dict_before, image_dict_after, match_bands=True
    )

    for w in align_warnings:
        logger.warning("change_analyze alignment: %s", w)

    # ── 2–3. Compute change mask ─────────────────────────────────────────
    change_mask, diff_map, threshold_used = _compute_change_mask(
        arr_before, arr_after, diff_threshold=diff_threshold
    )

    total_pixels = change_mask.size
    changed_pixels = int(np.sum(change_mask))
    change_pct = round(100.0 * changed_pixels / total_pixels, 2) if total_pixels > 0 else 0.0

    # ── 4. Overlay change mask on the aligned/reprojected later image ────
    aligned_before_dict = {
        **image_dict_before,
        "array": arr_before,
        "meta": {
            **image_dict_before.get("meta", {}),
            "size": (int(arr_before.shape[2]), int(arr_before.shape[1])),
            "bands": int(arr_before.shape[0]),
        },
    }
    aligned_after_dict = {
        **image_dict_after,
        "array": arr_after,
        "meta": {
            **image_dict_after.get("meta", {}),
            "size": (int(arr_after.shape[2]), int(arr_after.shape[1])),
            "bands": int(arr_after.shape[0]),
        },
    }
    overlay_img = render_overlay(aligned_after_dict, change_mask, color=(255, 0, 0), alpha=0.45)

    # Save overlay
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="satquery_change_")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / f"change_overlay_{uuid.uuid4().hex[:8]}.png"
    overlay_img.save(str(overlay_path))

    # ── 5. VLM narration ─────────────────────────────────────────────────
    vlm_client = vlm or get_vlm()

    pil_before = render_for_vlm(aligned_before_dict)
    pil_after = render_for_vlm(aligned_after_dict)

    # Compute grounded spatial & brightness summary from the computed change mask
    h_m, w_m = change_mask.shape
    mid_h, mid_w = max(1, h_m // 2), max(1, w_m // 2)
    region_shares: list[tuple[str, float]] = []
    if changed_pixels > 0:
        quadrants = [
            ("upper-left", change_mask[:mid_h, :mid_w]),
            ("upper-right", change_mask[:mid_h, mid_w:]),
            ("lower-left", change_mask[mid_h:, :mid_w]),
            ("lower-right", change_mask[mid_h:, mid_w:]),
        ]
        for q_name, q_mask in quadrants:
            share = 100.0 * float(np.sum(q_mask)) / float(changed_pixels)
            if share >= 15.0:
                region_shares.append((q_name, round(share, 1)))
        region_shares.sort(key=lambda item: item[1], reverse=True)

    region_hint = (
        "Most change pixels are concentrated in: "
        + ", ".join(f"{name} ({pct}%)" for name, pct in region_shares)
        + ". "
        if region_shares
        else ""
    )

    brightness_hint = ""
    if changed_pixels > 0:
        # Per-pixel brightness delta across channels (NaN-safe) so opposing changes
        # (e.g. river ice melting dark + clouds/snow brightening land) don't cancel out
        pix_before = np.nanmean(arr_before[:, change_mask], axis=0)
        pix_after = np.nanmean(arr_after[:, change_mask], axis=0)
        finite_delta_mask = np.isfinite(pix_before) & np.isfinite(pix_after)
        if np.any(finite_delta_mask):
            pix_delta = pix_after[finite_delta_mask] - pix_before[finite_delta_mask]
            finite_before = arr_before[np.isfinite(arr_before)]
            raw_range = float(np.max(finite_before) - np.min(finite_before)) if finite_before.size > 0 else 1.0
            scale = max(1.0, raw_range)
            thr = 0.05 * scale
            denom = float(pix_delta.size)
            darker_pct = round(100.0 * float(np.sum(pix_delta < -thr)) / denom, 1)
            brighter_pct = round(100.0 * float(np.sum(pix_delta > thr)) / denom, 1)
            parts: list[str] = []
            if darker_pct >= 15.0:
                parts.append(f"{darker_pct}% of changed pixels became darker in Image 2 (bright in Image 1 → dark in Image 2)")
            if brighter_pct >= 15.0:
                parts.append(f"{brighter_pct}% of changed pixels became brighter in Image 2 (dark in Image 1 → bright in Image 2)")
            if parts:
                brightness_hint = "Brightness direction: " + "; ".join(parts) + ". "

    d1 = dates[0].strip() if dates and len(dates) >= 1 and dates[0] else ""
    d2 = dates[1].strip() if dates and len(dates) >= 2 and dates[1] else ""
    t1_label = f"Image 1 (BEFORE, acquired {d1})" if d1 else "Image 1 (BEFORE / earlier)"
    t2_label = f"Image 2 (AFTER, acquired {d2})" if d2 else "Image 2 (AFTER / later)"

    if mode == "describe":
        user_focus = f" User request: {query}\n" if query else ""
        vlm_prompt = (
            "You are an expert remote-sensing change analyst. "
            f"{t1_label} is the FIRST image and {t2_label} is the SECOND image. "
            f"Pixel-difference analysis detected change across approximately {change_pct}% of the scene. "
            f"{region_hint}{brightness_hint}{user_focus}"
            "Carefully pay attention to the direction of change from Image 1 (BEFORE) to Image 2 (AFTER): "
            "explicitly distinguish features that disappeared or turned darker (e.g. bright ice/snow melting into dark open water) "
            "from features that appeared or turned brighter (e.g. new clouds, snow cover on land, clearing, or construction). "
            "Report ONLY changes clearly visible between the two images in simple, everyday English that anyone can understand. "
            "Do not repeat points, and never guess country names, area in square meters, or climate zones.\n"
            "Respond in plain text (no code blocks or tables):\n"
            "- Start with one clear summary sentence explaining the main change from Before to After.\n"
            "- Follow with 2-4 short bullet points using '- ' explaining what appeared, disappeared, grew, or shrank and where it happened."
        )
    else:  # vqa mode
        vlm_prompt = (
            "You are a helpful remote-sensing assistant comparing two satellite images. "
            f"{t1_label} is the FIRST image and {t2_label} is the SECOND image. "
            f"Pixel-difference analysis detected change across approximately {change_pct}% of the scene. "
            f"{region_hint}{brightness_hint}"
            "Pay careful attention to the direction from Image 1 (BEFORE) to Image 2 (AFTER) and answer in clear, everyday English based only on what is visible.\n"
            "Respond in plain text (no code blocks or tables) with one direct answer sentence followed by 2-3 short supporting bullet points using '- '.\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

    vlm_result = vlm_client.generate(
        images=[pil_before, pil_after],
        prompt=vlm_prompt,
        max_new_tokens=280,
    )

    # ── Confidence ───────────────────────────────────────────────────────
    # Base confidence from VLM token probability
    confidence = vlm_result["confidence"]
    # Boost slightly if the change_pct is in a reasonable range (not 0% or 100%)
    if 1.0 < change_pct < 95.0:
        confidence = min(1.0, confidence + 0.05)
    # Lower if alignment had warnings (quality degradation)
    if align_warnings:
        confidence = max(0.0, confidence - 0.1)

    latency = time.perf_counter() - t0

    return ToolResult(
        tool="change_analyze",
        text=vlm_result["text"],
        overlay_png=str(overlay_path),
        stats={
            "change_pct": change_pct,
            "changed_pixels": changed_pixels,
            "total_pixels": total_pixels,
            "threshold_used": round(threshold_used, 4),
            "alignment_warnings": align_warnings,
            "token_count": vlm_result["token_count"],
            "vlm_backend": vlm_result.get("backend", getattr(vlm_client, "backend", "unknown")),
            "vlm_mock": bool(vlm_result.get("mock", getattr(vlm_client, "is_mock", False))),
            **({"dates": [d1, d2]} if (d1 or d2) else {}),
        },
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        params_used={
            "mode": mode,
            "diff_threshold": diff_threshold,
            "threshold_actual": round(threshold_used, 4),
        },
        latency_s=max(0.01, round(latency, 2)),
    )



# ═══════════════════════════════════════════════════════════════════════════
#  Tool 4 — Optical–SAR Analysis (Multi-sensor Fusion)
# ═══════════════════════════════════════════════════════════════════════════


def _extract_optical_features(
    arr_opt: np.ndarray,
    band_descriptions: tuple[str, ...] | list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, bool]]:
    """Extract water and built-up masks from optical raster data.

    Uses ``satquery.io.resolve_optical_bands`` so band indices stay consistent
    with ``render_for_vlm`` across 3-band RGB, 4-5 band BGRN(+SWIR), and
    12+ band Sentinel-2 GeoTIFFs.
    """
    bands, h, w = arr_opt.shape
    arr = arr_opt.astype(np.float64)
    fallbacks = {"optical_water_fallback": False, "optical_buildup_fallback": False}

    bmap = resolve_optical_bands(bands, band_descriptions=band_descriptions)

    if bands >= 4 and "nir" in bmap:
        blue = arr[bmap["blue"]]
        green = arr[bmap["green"]]
        red = arr[bmap["red"]]
        nir = arr[bmap["nir"]]

        # NDWI = (Green - NIR) / (Green + NIR)
        denom_water = green + nir + 1e-8
        ndwi = (green - nir) / denom_water
        water_mask = ndwi > 0.0

        if "swir" in bmap:
            swir = arr[bmap["swir"]]
            ndbi = (swir - nir) / (swir + nir + 1e-8)
            buildup_mask = (ndbi > 0.0) & (~water_mask)
        else:
            # 4-band fallback: low NDVI + high visible brightness
            fallbacks["optical_buildup_fallback"] = True
            ndvi = (nir - red) / (nir + red + 1e-8)
            vis_brightness = (blue + green + red) / 3.0
            p70 = float(np.percentile(vis_brightness, 70))
            buildup_mask = (vis_brightness > p70) & (ndvi < 0.2) & (~water_mask)
    elif bands == 3:
        # RGB colour-based fallback
        fallbacks["optical_water_fallback"] = True
        fallbacks["optical_buildup_fallback"] = True

        r, g, b = arr[bmap["red"]], arr[bmap["green"]], arr[bmap["blue"]]
        total = r + g + b + 1e-8
        blue_ratio = b / total

        # Water: dominant blue reflectance and blue > red
        water_mask = (blue_ratio > 0.38) & (b > r * 1.1)

        # Built-up: high overall brightness + moderate/low saturation
        brightness = total / 3.0
        p70 = float(np.percentile(brightness, 70))
        buildup_mask = (brightness > p70) & (~water_mask)
    else:
        # Single-band grayscale fallback
        fallbacks["optical_water_fallback"] = True
        fallbacks["optical_buildup_fallback"] = True

        gray = arr[0]
        lo = float(np.percentile(gray, 20))
        hi = float(np.percentile(gray, 80))
        water_mask = gray < lo
        buildup_mask = gray > hi

    # Morphological cleanup
    selem = disk(1)
    water_mask = opening(water_mask.astype(np.uint8), selem).astype(bool)
    buildup_mask = opening(buildup_mask.astype(np.uint8), selem).astype(bool)

    return water_mask, buildup_mask, fallbacks


def _extract_sar_features(
    arr_sar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract water and built-up masks from SAR raster data.

    Parameters
    ----------
    arr_sar : np.ndarray
        SAR array of shape (bands, H, W). Band 0 is VV backscatter.

    Returns
    -------
    water_mask : np.ndarray (H, W) bool
    buildup_mask : np.ndarray (H, W) bool
    """
    vv = arr_sar[0].astype(np.float64)
    valid = np.isfinite(vv)
    if not np.any(valid):
        empty = np.zeros_like(vv, dtype=bool)
        return empty, empty

    vv_valid = vv[valid]

    # Water has specular reflection → very low backscatter (NaN-safe)
    vv_range = float(np.max(vv_valid) - np.min(vv_valid))
    med = float(np.median(vv_valid))
    if vv_range > 1e-5:
        try:
            # Otsu on the lower mode of backscatter separates specular water from terrain/urban
            lower_mode = vv_valid[vv_valid < med]
            if len(lower_mode) > 10 and float(np.max(lower_mode) - np.min(lower_mode)) > 1e-5:
                thr_otsu = float(threshold_otsu(lower_mode))
            else:
                thr_otsu = float(threshold_otsu(vv_valid))
            water_mask = valid & (vv < thr_otsu)
        except ValueError:
            water_mask = valid & (vv < float(np.percentile(vv_valid, 20)))
    else:
        water_mask = np.zeros_like(vv, dtype=bool)

    # Built-up has double-bounce corner reflection → high backscatter + high local texture
    # Fill NaN swath borders with finite median before spatial filtering
    vv_filled = np.where(valid, vv, med)
    mean_vv = uniform_filter(vv_filled, size=5)
    sqr_mean = uniform_filter(vv_filled**2, size=5)
    var_vv = np.maximum(0.0, sqr_mean - mean_vv**2)
    std_vv = np.sqrt(var_vv)

    hi_backscatter = valid & (vv > float(np.percentile(vv_valid, 75)))
    hi_texture = valid & (std_vv > float(np.percentile(std_vv[valid], 70)))
    buildup_mask = hi_backscatter & hi_texture & (~water_mask)

    # Morphological cleanup
    selem = disk(1)
    water_mask = opening(water_mask.astype(np.uint8), selem).astype(bool)
    buildup_mask = opening(buildup_mask.astype(np.uint8), selem).astype(bool)

    return water_mask, buildup_mask


def _fuse_optsar(
    opt_water: np.ndarray,
    sar_water: np.ndarray,
    opt_buildup: np.ndarray,
    sar_buildup: np.ndarray,
    targets: str = "both",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fuse optical and SAR detections and compute agreement statistics.

    Parameters
    ----------
    opt_water, sar_water : np.ndarray (H, W) bool
    opt_buildup, sar_buildup : np.ndarray (H, W) bool
    targets : str
        "built_up", "water", or "both".

    Returns
    -------
    final_water : np.ndarray (H, W) bool
    final_buildup : np.ndarray (H, W) bool
    stats : dict[str, Any]
    """
    total_pixels = opt_water.size

    if total_pixels == 0:
        empty_w = np.zeros_like(opt_water, dtype=bool)
        empty_b = np.zeros_like(opt_buildup, dtype=bool)
        return empty_w, empty_b, {
            "water_pct": 0.0,
            "water_both_pct": 0.0,
            "water_agreement_ratio": 1.0,
            "built_up_pct": 0.0,
            "built_up_both_pct": 0.0,
            "built_up_agreement_ratio": 1.0,
            "total_pixels": 0,
        }

    # Water fusion
    water_both = opt_water & sar_water
    water_any = opt_water | sar_water
    water_agreement = (
        float(np.sum(water_both) / np.sum(water_any)) if np.sum(water_any) > 0 else 1.0
    )

    # Built-up fusion (excluding water)
    buildup_both = (opt_buildup & sar_buildup) & (~water_any)
    buildup_any = (opt_buildup | sar_buildup) & (~water_any)
    buildup_agreement = (
        float(np.sum(buildup_both) / np.sum(buildup_any)) if np.sum(buildup_any) > 0 else 1.0
    )

    final_water = water_any if targets in ("water", "both") else np.zeros_like(opt_water, dtype=bool)
    final_buildup = buildup_any if targets in ("built_up", "both") else np.zeros_like(opt_buildup, dtype=bool)

    water_pct = round(100.0 * float(np.sum(water_any)) / total_pixels, 2)
    water_both_pct = round(100.0 * float(np.sum(water_both)) / total_pixels, 2)
    buildup_pct = round(100.0 * float(np.sum(buildup_any)) / total_pixels, 2)
    buildup_both_pct = round(100.0 * float(np.sum(buildup_both)) / total_pixels, 2)

    stats = {
        "water_pct": water_pct,
        "water_both_pct": water_both_pct,
        "water_agreement_ratio": round(water_agreement, 4),
        "built_up_pct": buildup_pct,
        "built_up_both_pct": buildup_both_pct,
        "built_up_agreement_ratio": round(buildup_agreement, 4),
        "total_pixels": total_pixels,
    }

    return final_water, final_buildup, stats


def optsar_analyze(
    image_dict_optical: dict[str, Any],
    image_dict_sar: dict[str, Any],
    targets: str = "both",
    query: str = "",
    vlm: VLMClient | None = None,
    output_dir: str | None = None,
) -> ToolResult:
    """Complementary optical–SAR analysis and feature extraction.

    Implements Spec §8.3:
    1. Optical water: NDWI when NIR exists, else colour-based fallback.
    2. SAR water: low backscatter (Otsu threshold on dB VV).
    3. SAR built-up: high backscatter combined with local texture.
    4. Optical built-up: NDBI if SWIR exists, else brightness/texture fallback.
    5. Fusion: both agree (high confidence), one only (medium confidence).
    6. Overlay: blue = water, orange = built-up. Report area percentages.
    7. VLM narration: summary of what each sensor contributes.

    Parameters
    ----------
    image_dict_optical : dict
        Image dict from ``satquery.io.load_image`` (optical/multispectral).
    image_dict_sar : dict
        Image dict from ``satquery.io.load_image`` (SAR).
    targets : str
        Target classes to detect: ``"built_up"``, ``"water"``, or ``"both"``.
    query : str
        Optional user query to include in the narration prompt.
    vlm : VLMClient | None
        Pre-initialised VLM singleton.
    output_dir : str | None
        Output directory for the overlay PNG.

    Returns
    -------
    ToolResult
    """
    t0 = time.perf_counter()

    # ── Validate & clamp parameters ──────────────────────────────────────
    targets = targets.strip().lower()
    valid_targets = ("built_up", "water", "both")
    if targets not in valid_targets:
        logger.warning(
            "Unknown target '%s' for optsar_analyze; defaulting to 'both'.", targets
        )
        targets = "both"

    # ── 1. Spatial alignment (geospatial reprojection when CRS/transform exist) ──
    arr_opt, arr_sar, align_warnings = _align_image_dicts(
        image_dict_optical, image_dict_sar, match_bands=False
    )

    # ── 2–4. Feature extraction ──────────────────────────────────────────
    opt_band_descs = image_dict_optical.get("meta", {}).get("band_descriptions")
    opt_water, opt_buildup, fallbacks = _extract_optical_features(
        arr_opt, band_descriptions=opt_band_descs
    )
    sar_water, sar_buildup = _extract_sar_features(arr_sar)

    # ── 5. Sensor fusion ─────────────────────────────────────────────────
    final_water, final_buildup, fusion_stats = _fuse_optsar(
        opt_water, sar_water, opt_buildup, sar_buildup, targets=targets
    )

    # ── 6. Evidence overlay (Blue = water, Orange = built-up) ────────────
    # Base image is the rendered optical image
    base_pil = render_for_vlm(image_dict_optical)
    # Ensure base image matches aligned dimensions
    if base_pil.size != (final_water.shape[1], final_water.shape[0]):
        base_pil = base_pil.resize(
            (final_water.shape[1], final_water.shape[0]),
            resample=Image.Resampling.BILINEAR,
        )

    overlay_img = base_pil
    if targets in ("water", "both") and np.any(final_water):
        # Blue overlay for water: (30, 144, 255)
        overlay_img = render_overlay(
            overlay_img, final_water, color=(30, 144, 255), alpha=0.45
        )
    if targets in ("built_up", "both") and np.any(final_buildup):
        # Orange overlay for built-up: (255, 140, 0)
        overlay_img = render_overlay(
            overlay_img, final_buildup, color=(255, 140, 0), alpha=0.45
        )

    # Save overlay PNG
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="satquery_optsar_")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / f"optsar_overlay_{uuid.uuid4().hex[:8]}.png"
    overlay_img.save(str(overlay_path))

    # ── 7. VLM narration ─────────────────────────────────────────────────
    vlm_client = vlm or get_vlm()

    pil_opt = render_for_vlm(image_dict_optical)
    pil_sar = render_for_vlm(image_dict_sar)

    water_pct = fusion_stats["water_pct"]
    buildup_pct = fusion_stats["built_up_pct"]
    water_both_pct = fusion_stats["water_both_pct"]
    buildup_both_pct = fusion_stats["built_up_both_pct"]

    query_context = f"\nUser Query: {query}" if query else ""
    vlm_prompt = (
        "You are an expert remote-sensing analyst specializing in optical and SAR fusion. "
        "Image 1 is the optical image and Image 2 is the co-registered Synthetic Aperture Radar (SAR) image. "
        "Automated multi-sensor feature extraction produced these fused percentages of total scene area:\n"
        f"- Combined water estimate (optical + SAR fusion): {water_pct}% of the scene "
        f"(direct two-sensor overlap where both agree: {water_both_pct}%)\n"
        f"- Combined built-up estimate (optical + SAR fusion): {buildup_pct}% of the scene "
        f"(direct two-sensor overlap where both agree: {buildup_both_pct}%)\n"
        f"- Target focus: {targets}.{query_context}\n\n"
        "Note: 'combined estimate' is the fused total, while 'two-sensor overlap' is the subset where both sensors agree — do not confuse them.\n"
        "Explain the results in clear, everyday English that anyone can understand (no code blocks or tables, and never guess country names, seasons, area in square meters, or climate zones).\n"
        "Start with one clear summary sentence, then write 3 short bullet points using '- ':\n"
        "- How Both Views Help: Briefly explain in plain words how the color photo and radar view complement each other here.\n"
        "- Water: Where water appears and its combined vs. two-sensor overlap percentage.\n"
        "- Buildings & Roads: Where built-up areas appear and their combined vs. two-sensor overlap percentage.\n"
        "Keep each bullet short (1-2 sentences) and finish cleanly."
    )

    vlm_result = vlm_client.generate(
        images=[pil_opt, pil_sar],
        prompt=vlm_prompt,
        max_new_tokens=320,
    )

    # ── Confidence calculation ───────────────────────────────────────────
    confidence = vlm_result["confidence"]
    # Boost if high sensor agreement
    if fusion_stats["water_agreement_ratio"] > 0.5 or fusion_stats["built_up_agreement_ratio"] > 0.5:
        confidence = min(1.0, confidence + 0.05)
    # Lower if fallbacks were used
    if fallbacks["optical_water_fallback"] or fallbacks["optical_buildup_fallback"]:
        confidence = max(0.0, confidence - 0.05)
    if align_warnings:
        confidence = max(0.0, confidence - 0.05)

    stats = {
        **fusion_stats,
        **fallbacks,
        "alignment_warnings": align_warnings,
        "token_count": vlm_result["token_count"],
        "vlm_backend": vlm_result.get("backend", getattr(vlm_client, "backend", "unknown")),
        "vlm_mock": bool(vlm_result.get("mock", getattr(vlm_client, "is_mock", False))),
    }

    latency = time.perf_counter() - t0

    return ToolResult(
        tool="optsar_analyze",
        text=vlm_result["text"],
        overlay_png=str(overlay_path),
        stats=stats,
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        params_used={"targets": targets},
        latency_s=max(0.01, round(latency, 2)),
    )
