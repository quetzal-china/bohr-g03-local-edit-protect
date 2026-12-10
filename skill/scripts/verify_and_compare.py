#!/usr/bin/env python3
"""Quantitative G03 local-edit & protected-region verifier + before/after comparison generator.

Pure Python stdlib + PIL + numpy + scipy.ndimage (zero cv2).
Checks target-region edit confirmation, protected-region MAE / drift ratio / SSIM-like score,
aspect ratio, non-blankness, edge clipping, and generates /app/output/before_after.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label as nd_label
from scipy.ndimage import uniform_filter


def _resolve_bbox(bbox: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0 and (x1 > 0 or y1 > 0):
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h
    ix0 = max(0, min(w, int(round(min(x0, x1)))))
    iy0 = max(0, min(h, int(round(min(y0, y1)))))
    ix1 = max(0, min(w, int(round(max(x0, x1)))))
    iy1 = max(0, min(h, int(round(max(y0, y1)))))
    return ix0, iy0, ix1, iy1


def _compute_ssim_like(a_gray: np.ndarray, b_gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Pure numpy+scipy SSIM-like structural similarity index in [-1, 1]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    # Prevent target-region changes outside `mask` from leaking across the 7x7 window boundary
    b_eval = np.where(mask, b_gray, a_gray) if mask is not None else b_gray
    mu_a = uniform_filter(a_gray, size=7)
    mu_b = uniform_filter(b_eval, size=7)
    sigma_a2 = np.maximum(0.0, uniform_filter(a_gray * a_gray, size=7) - mu_a * mu_a)
    sigma_b2 = np.maximum(0.0, uniform_filter(b_eval * b_eval, size=7) - mu_b * mu_b)
    sigma_ab = uniform_filter(a_gray * b_eval, size=7) - mu_a * mu_b

    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-8)
    if mask is not None and np.any(mask):
        return float(np.mean(ssim_map[mask]))
    return float(np.mean(ssim_map))


def _color_hist_cosine(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    bins = 16
    ha = np.concatenate([np.histogram(a_rgb[:, :, c], bins=bins, range=(0, 256))[0] for c in range(3)]).astype(np.float64)
    hb = np.concatenate([np.histogram(b_rgb[:, :, c], bins=bins, range=(0, 256))[0] for c in range(3)]).astype(np.float64)
    denom = float(np.linalg.norm(ha) * np.linalg.norm(hb))
    return float(np.dot(ha, hb) / denom) if denom > 0 else 0.0


def _detect_changed_regions(diff_mask: np.ndarray, min_pixels: int = 25) -> list[dict[str, Any]]:
    labeled, ncomp = nd_label(diff_mask)
    regions: list[dict[str, Any]] = []
    h, w = diff_mask.shape
    for cid in range(1, ncomp + 1):
        ys, xs = np.where(labeled == cid)
        if ys.size < min_pixels:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        regions.append({
            "bbox_px": [x0, y0, x1, y1],
            "bbox_norm": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
            "pixel_count": int(ys.size),
        })
    regions.sort(key=lambda r: -r["pixel_count"])
    return regions[:12]


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 5,
) -> None:
    x0, y0, x1, y1 = box
    step = max(1, dash + gap)
    for x in range(x0, x1, step):
        xe = min(x1, x + dash)
        draw.line([(x, y0), (xe, y0)], fill=color, width=width)
        draw.line([(x, y1), (xe, y1)], fill=color, width=width)
    for y in range(y0, y1, step):
        ye = min(y1, y + dash)
        draw.line([(x0, y), (x0, ye)], fill=color, width=width)
        draw.line([(x1, y), (x1, ye)], fill=color, width=width)


def make_comparison_image(
    base_rgb: Image.Image,
    edited_rgb: Image.Image,
    diff_mag: np.ndarray,
    out_path: Path,
    base_label: str = "Base",
    case_id: str = "",
    target_bboxes_px: list[tuple[int, int, int, int]] | None = None,
    protect_bboxes_px: list[tuple[int, int, int, int]] | None = None,
    metrics: dict[str, Any] | None = None,
    status: str = "PASS",
) -> Path:
    """Create a high-resolution 3-panel Before / After / Diff Highlight annotated comparison PNG."""
    w, h = base_rgb.size
    if edited_rgb.size != (w, h):
        edited_vis = edited_rgb.resize((w, h), Image.Resampling.LANCZOS)
    else:
        edited_vis = edited_rgb

    # Preserve native crispness up to 1200px per panel (avoid blurry downscaling)
    max_panel_w = 1200
    scale = min(1.0, max_panel_w / float(w)) if w > 0 else 1.0
    pw = max(120, int(round(w * scale)))
    ph = max(90, int(round(h * scale)))

    p_before = base_rgb.copy() if (pw, ph) == (w, h) else base_rgb.resize((pw, ph), Image.Resampling.LANCZOS)
    p_after = edited_vis.copy() if (pw, ph) == (w, h) else edited_vis.resize((pw, ph), Image.Resampling.LANCZOS)

    # Build Diff Highlight panel: desaturated base + bright magenta/red diff overlay
    base_gray = np.asarray(base_rgb.convert("L"), dtype=np.float32)
    base_desat = np.stack([base_gray, base_gray, base_gray], axis=2) * 0.55 + 110.0
    norm_diff = np.clip(diff_mag / 60.0, 0.0, 1.0)
    heat_r = np.clip(base_desat[:, :, 0] * (1.0 - norm_diff) + 245.0 * norm_diff, 0, 255)
    heat_g = np.clip(base_desat[:, :, 1] * (1.0 - norm_diff) + 35.0 * norm_diff, 0, 255)
    heat_b = np.clip(base_desat[:, :, 2] * (1.0 - norm_diff) + 95.0 * norm_diff, 0, 255)
    diff_img = Image.fromarray(np.stack([heat_r, heat_g, heat_b], axis=2).astype(np.uint8), mode="RGB")
    p_diff = diff_img if (pw, ph) == (w, h) else diff_img.resize((pw, ph), Image.Resampling.LANCZOS)

    # Draw red dashed boxes for modified target regions & green boxes for protected regions
    box_w = max(2, int(round(pw / 320.0)) + 1)
    if target_bboxes_px:
        for panel_img in (p_before, p_after, p_diff):
            d = ImageDraw.Draw(panel_img)
            for (x0, y0, x1, y1) in target_bboxes_px:
                sx0, sy0 = int(round(x0 * scale)), int(round(y0 * scale))
                sx1, sy1 = int(round(x1 * scale)), int(round(y1 * scale))
                _draw_dashed_rect(
                    d,
                    (sx0, sy0, max(sx0 + 1, sx1 - 1), max(sy0 + 1, sy1 - 1)),
                    color=(220, 38, 38),
                    width=box_w,
                )

    if protect_bboxes_px:
        for panel_img in (p_before, p_after, p_diff):
            d = ImageDraw.Draw(panel_img)
            for (x0, y0, x1, y1) in protect_bboxes_px:
                sx0, sy0 = int(round(x0 * scale)), int(round(y0 * scale))
                sx1, sy1 = int(round(x1 * scale)), int(round(y1 * scale))
                d.rectangle(
                    [sx0, sy0, max(sx0 + 1, sx1 - 1), max(sy0 + 1, sy1 - 1)],
                    outline=(22, 163, 74),
                    width=box_w,
                )

    pad = 18
    header_h = 46
    label_h = 30
    footer_h = 38
    total_w = pw * 3 + pad * 4
    total_h = header_h + label_h + ph + footer_h + pad * 2

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(16)
    font_label = _load_font(14)
    font_small = _load_font(12)

    # Header bar
    draw.rectangle([0, 0, total_w, header_h], fill=(24, 34, 48))
    legend_hint = ""
    if target_bboxes_px and protect_bboxes_px:
        legend_hint = " | Red Dashed = Target Edit, Green = Protected"
    elif target_bboxes_px:
        legend_hint = " | Red Dashed = Target Edit"
    header_txt = f"G03 Local Edit Verification | {case_id or 'Case'} | Base: {base_label}{legend_hint}"
    draw.text((pad, 13), header_txt, fill=(255, 255, 255), font=font_title)

    # Status badge
    badge_color = (22, 163, 74) if status == "PASS" else (220, 38, 38)
    badge_w = 88
    draw.rounded_rectangle([total_w - pad - badge_w, 9, total_w - pad, header_h - 9], radius=6, fill=badge_color)
    draw.text((total_w - pad - badge_w + 22, 14), status, fill=(255, 255, 255), font=font_label)

    # Panel headers and images
    y_label = header_h + pad // 2
    y_img = y_label + label_h
    panels = [
        (f"Before ({base_label})", p_before),
        ("After (Modified)", p_after),
        ("Diff Highlight (Magenta = Changed)", p_diff),
    ]
    for i, (ptitle, pimg) in enumerate(panels):
        x = pad + i * (pw + pad)
        draw.text((x, y_label + 4), ptitle, fill=(30, 41, 59), font=font_label)
        canvas.paste(pimg, (x, y_img))
        draw.rectangle([x - 1, y_img - 1, x + pw, y_img + ph], outline=(203, 213, 225), width=1)

    # Footer metrics strip
    y_foot = y_img + ph + pad // 2
    draw.rectangle([0, y_foot, total_w, total_h], fill=(241, 245, 249))
    m = metrics or {}
    foot_txt = (
        f"Target Change: {m.get('target_changed_ratio', m.get('global_changed_ratio', 0.0)) * 100:.2f}% | "
        f"Protected MAE: {m.get('protected_mae', 0.0):.3f} | "
        f"Protected Drift: {m.get('protected_drift_ratio', 0.0) * 100:.3f}% | "
        f"Protected SSIM-like: {m.get('protected_ssim_like', 1.0):.4f} | "
        f"Size: {w}x{h}"
    )
    draw.text((pad, y_foot + 11), foot_txt, fill=(51, 65, 85), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def verify_and_compare(
    base_path: Path,
    edited_path: Path,
    target_bboxes: list[list[float]] | None = None,
    protect_bboxes: list[list[float]] | None = None,
    comparison_out: Path | None = None,
    base_label: str = "base",
    case_id: str = "",
    expected_base_sha256: str | None = None,
    pixel_diff_threshold: float = 12.0,
    min_target_change: float = 0.005,
    max_protected_drift: float = 0.005,
    max_protected_mae: float = 1.5,
    max_protected_local_peak: float = 12.0,
) -> dict[str, Any]:
    if not base_path.exists():
        raise FileNotFoundError(f"Base image not found: {base_path}")
    if not edited_path.exists():
        raise FileNotFoundError(f"Edited image not found: {edited_path}")

    actual_base_sha256 = _sha256_file(base_path)
    base_sha256_match = (
        True if not expected_base_sha256 else (actual_base_sha256.lower() == expected_base_sha256.strip().lower())
    )

    with Image.open(base_path) as b_im:
        base_rgb = b_im.convert("RGB")
        bw, bh = base_rgb.size
    with Image.open(edited_path) as e_im:
        edited_rgb = e_im.convert("RGB")
        ew, eh = edited_rgb.size

    base_aspect = bw / float(bh) if bh else 0.0
    edit_aspect = ew / float(eh) if eh else 0.0
    aspect_delta = abs(base_aspect - edit_aspect) / max(base_aspect, 1e-6)
    aspect_ok = aspect_delta <= 0.02

    edited_aligned = edited_rgb if (ew, eh) == (bw, bh) else edited_rgb.resize((bw, bh), Image.Resampling.LANCZOS)
    a = np.asarray(base_rgb, dtype=np.float32)
    b = np.asarray(edited_aligned, dtype=np.float32)

    non_blank = float(np.std(b)) > 1.5
    diff_abs = np.abs(b - a)
    diff_mag = np.max(diff_abs, axis=2)  # max channel abs diff per pixel
    diff_mask = diff_mag > pixel_diff_threshold

    global_mae = float(np.mean(diff_abs))
    global_changed_ratio = float(np.mean(diff_mask))
    hist_cos = _color_hist_cosine(a, b)

    a_gray = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    b_gray = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]

    # Build target vs protected masks
    resolved_bboxes_px: list[tuple[int, int, int, int]] = []
    resolved_protect_px: list[tuple[int, int, int, int]] = []
    has_explicit_target = bool(target_bboxes)
    if has_explicit_target:
        target_mask = np.zeros((bh, bw), dtype=bool)
        for bb in target_bboxes or []:
            ix0, iy0, ix1, iy1 = _resolve_bbox(bb, bw, bh)
            if ix1 > ix0 and iy1 > iy0:
                target_mask[iy0:iy1, ix0:ix1] = True
                resolved_bboxes_px.append((ix0, iy0, ix1, iy1))
        protected_mask = ~target_mask
    else:
        target_mask = diff_mask
        protected_mask = ~diff_mask

    if protect_bboxes:
        for pbb in protect_bboxes:
            px0, py0, px1, py1 = _resolve_bbox(pbb, bw, bh)
            if px1 > px0 and py1 > py0:
                resolved_protect_px.append((px0, py0, px1, py1))
                protected_mask[py0:py1, px0:px1] = True
                target_mask[py0:py1, px0:px1] = False

    # Per-target-bbox independent metrics
    per_target_metrics: list[dict[str, Any]] = []
    for idx, (ix0, iy0, ix1, iy1) in enumerate(resolved_bboxes_px, start=1):
        sub_mask = np.zeros((bh, bw), dtype=bool)
        sub_mask[iy0:iy1, ix0:ix1] = True
        sub_mask &= ~np.zeros((bh, bw), dtype=bool)
        if resolved_protect_px:
            for (px0, py0, px1, py1) in resolved_protect_px:
                sub_mask[py0:py1, px0:px1] = False
        if np.any(sub_mask):
            sub_mae = float(np.mean(diff_abs[sub_mask]))
            sub_ratio = float(np.mean(diff_mask[sub_mask]))
        else:
            sub_mae = 0.0
            sub_ratio = 0.0
        per_target_metrics.append({
            "index": idx,
            "bbox_px": [ix0, iy0, ix1, iy1],
            "mae": round(sub_mae, 4),
            "changed_ratio": round(sub_ratio, 6),
        })

    if np.any(target_mask):
        target_mae = float(np.mean(diff_abs[target_mask]))
        target_changed_ratio = float(np.mean(diff_mask[target_mask]))
    else:
        target_mae = 0.0
        target_changed_ratio = 0.0

    if np.any(protected_mask):
        protected_mae = float(np.mean(diff_abs[protected_mask]))
        protected_max_diff = float(np.max(diff_mag[protected_mask]))
        protected_drift_ratio = float(np.mean(diff_mask[protected_mask]))
        protected_ssim = _compute_ssim_like(a_gray, b_gray, mask=protected_mask)
        # Local 16x16 window peak drift inside protected region (catches small tampered labels/icons)
        win = max(8, min(16, bh // 4, bw // 4))
        prot_f = protected_mask.astype(np.float32)
        prot_diff_mean = np.where(protected_mask, np.mean(diff_abs, axis=2), 0.0).astype(np.float32)
        num_win = uniform_filter(prot_diff_mean, size=win)
        den_win = uniform_filter(prot_f, size=win)
        valid_win = (den_win >= 0.25) & protected_mask
        if np.any(valid_win):
            protected_local_peak_mae = float(np.max(num_win[valid_win] / den_win[valid_win]))
        else:
            protected_local_peak_mae = protected_mae
    else:
        protected_mae = 0.0
        protected_max_diff = 0.0
        protected_drift_ratio = 0.0
        protected_ssim = 1.0
        protected_local_peak_mae = 0.0

    # 2px outer border edge clipping check
    edge_mask = np.zeros((bh, bw), dtype=bool)
    edge_mask[:2, :] = True
    edge_mask[-2:, :] = True
    edge_mask[:, :2] = True
    edge_mask[:, -2:] = True
    edge_protected = edge_mask & protected_mask
    edge_mae = float(np.mean(diff_abs[edge_protected])) if np.any(edge_protected) else 0.0
    edge_clip_ok = edge_mae <= 5.0

    changed_regions = _detect_changed_regions(diff_mask)

    issues: list[str] = []
    warnings: list[str] = []
    if not base_sha256_match:
        issues.append(
            f"base_sha256_mismatch: actual={actual_base_sha256[:16]} != expected={str(expected_base_sha256)[:16]}; "
            "verify you passed the exact locked base image from edit_plan.json"
        )
    if not non_blank:
        issues.append("edited_image_is_blank_or_constant")
    if not aspect_ok:
        issues.append(f"aspect_ratio_mismatch: base={base_aspect:.4f}, edited={edit_aspect:.4f}")
    if global_changed_ratio == 0.0:
        issues.append("no_pixel_changes_detected_between_base_and_edited")
    if has_explicit_target:
        if target_changed_ratio < min_target_change:
            issues.append(f"target_region_insufficient_change: {target_changed_ratio:.4f} < {min_target_change}")
        for pt in per_target_metrics:
            if pt["changed_ratio"] < min_target_change:
                issues.append(
                    f"target_bbox_missed: target[{pt['index']}] bbox={pt['bbox_px']} "
                    f"changed_ratio={pt['changed_ratio']:.4f} < {min_target_change}"
                )
        if protected_drift_ratio > max_protected_drift:
            issues.append(
                f"protected_region_drift_detected: drift_ratio={protected_drift_ratio:.4f} > {max_protected_drift}; "
                "run compose_masked_edit.py to lock protected pixels to base"
            )
        if protected_mae > max_protected_mae:
            issues.append(
                f"protected_region_mae_too_high: mae={protected_mae:.3f} > {max_protected_mae}; "
                "run compose_masked_edit.py to lock protected pixels to base"
            )
        if protected_local_peak_mae > max_protected_local_peak:
            issues.append(
                f"protected_local_peak_drift_detected: local_peak_mae={protected_local_peak_mae:.3f} > {max_protected_local_peak}; "
                "run compose_masked_edit.py to lock protected pixels to base"
            )
    else:
        warnings.append("no_target_bbox_supplied: pass --target-bbox on locked base for strict protected-region certification")
        if global_changed_ratio > 0.35:
            issues.append(
                f"excessive_global_change_without_target_bbox: global_changed_ratio={global_changed_ratio:.4f} > 0.35; "
                "locate --target-bbox on locked base and re-verify"
            )
        if len(changed_regions) > 6:
            issues.append(
                f"scattered_changes_without_target_bbox: changed_regions={len(changed_regions)} > 6; "
                "specify --target-bbox and run compose_masked_edit.py if protected areas drifted"
            )
    if not edge_clip_ok:
        issues.append(f"protected_border_edge_drift: edge_mae={edge_mae:.2f}")

    status = "PASS" if not issues else "FAIL"

    metrics = {
        "base_size": [bw, bh],
        "edited_size": [ew, eh],
        "exact_size_match": (bw, bh) == (ew, eh),
        "base_sha256": actual_base_sha256,
        "expected_base_sha256": expected_base_sha256,
        "base_sha256_match": base_sha256_match,
        "aspect_ratio_delta": round(aspect_delta, 5),
        "aspect_ok": aspect_ok,
        "non_blank": non_blank,
        "global_mae": round(global_mae, 4),
        "global_changed_ratio": round(global_changed_ratio, 6),
        "color_hist_cosine": round(hist_cos, 6),
        "has_explicit_target_mask": has_explicit_target,
        "target_mae": round(target_mae, 4),
        "target_changed_ratio": round(target_changed_ratio, 6),
        "per_target_metrics": per_target_metrics,
        "protected_mae": round(protected_mae, 4),
        "protected_local_peak_mae": round(protected_local_peak_mae, 4),
        "protected_max_abs_diff": round(protected_max_diff, 2),
        "protected_drift_ratio": round(protected_drift_ratio, 6),
        "protected_ssim_like": round(protected_ssim, 6),
        "edge_protected_mae": round(edge_mae, 4),
        "edge_clip_ok": edge_clip_ok,
    }

    comp_path_str: str | None = None
    if comparison_out is not None:
        make_comparison_image(
            base_rgb=base_rgb,
            edited_rgb=edited_aligned,
            diff_mag=diff_mag,
            out_path=comparison_out,
            base_label=base_label,
            case_id=case_id,
            target_bboxes_px=resolved_bboxes_px or None,
            protect_bboxes_px=resolved_protect_px or None,
            metrics=metrics,
            status=status,
        )
        comp_path_str = str(comparison_out)

    return {
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "base_path": str(base_path),
        "edited_path": str(edited_path),
        "comparison_path": comp_path_str,
        "target_bboxes_px": [list(b) for b in resolved_bboxes_px],
        "protect_bboxes_px": [list(b) for b in resolved_protect_px],
        "changed_regions": changed_regions,
        "metrics": metrics,
    }


def _parse_bbox_str(s: str) -> list[float]:
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 4:
        raise ValueError(f"Invalid bbox '{s}': expected x0,y0,x1,y1")
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify G03 local edit & protected regions and render before_after.png.")
    parser.add_argument("--base", required=True, help="Path to locked base image.")
    parser.add_argument("--edited", required=True, help="Path to edited output figure (e.g., /app/output/figure.png).")
    parser.add_argument("--edit-plan", default=None, help="Optional path to edit_plan.json to auto-load case_id, base_label, target_regions.")
    parser.add_argument("--target-bbox", action="append", default=[], help="Target bbox x0,y0,x1,y1 (px or 0..1); repeatable.")
    parser.add_argument("--protect-bbox", action="append", default=[], help="Optional protected bbox x0,y0,x1,y1 (px or 0..1) drawn in green; repeatable.")
    parser.add_argument("--comparison-out", default="/app/output/before_after.png", help="Output path for before_after.png.")
    parser.add_argument("--out", default=None, help="Optional JSON report path (e.g., /app/work/verify_report.json).")
    parser.add_argument("--max-protected-drift", type=float, default=0.005, help="Max allowed drifted pixel ratio in protected area (default 0.005).")
    parser.add_argument("--max-protected-mae", type=float, default=1.5, help="Max allowed MAE in protected area (default 1.5).")
    parser.add_argument("--max-protected-local-peak", type=float, default=12.0, help="Max allowed 16x16 local window MAE in protected area (default 12.0).")
    parser.add_argument("--min-target-change", type=float, default=0.005, help="Min required changed pixel ratio in target area.")
    args = parser.parse_args()

    bboxes = [_parse_bbox_str(b) for b in args.target_bbox]
    protect_bboxes = [_parse_bbox_str(b) for b in args.protect_bbox]
    base_label = Path(args.base).name
    case_id = ""
    expected_base_sha256: str | None = None

    if args.edit_plan and Path(args.edit_plan).exists():
        plan = json.loads(Path(args.edit_plan).read_text(encoding="utf-8"))
        case_id = str(plan.get("case_id") or "")
        lb = plan.get("locked_base", {})
        if lb.get("version_id"):
            base_label = f"{lb['version_id']} ({lb.get('name', base_label)})"
        if lb.get("sha256"):
            expected_base_sha256 = str(lb["sha256"])
        if not bboxes:
            for tr in plan.get("target_regions", []):
                if isinstance(tr, dict) and tr.get("bbox"):
                    bboxes.append(tr["bbox"])

    report = verify_and_compare(
        base_path=Path(args.base),
        edited_path=Path(args.edited),
        target_bboxes=bboxes or None,
        protect_bboxes=protect_bboxes or None,
        comparison_out=Path(args.comparison_out) if args.comparison_out else None,
        base_label=base_label,
        case_id=case_id,
        expected_base_sha256=expected_base_sha256,
        min_target_change=args.min_target_change,
        max_protected_drift=args.max_protected_drift,
        max_protected_mae=args.max_protected_mae,
        max_protected_local_peak=args.max_protected_local_peak,
    )

    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
