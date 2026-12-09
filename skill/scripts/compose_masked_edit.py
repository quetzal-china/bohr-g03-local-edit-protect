#!/usr/bin/env python3
"""Deterministic local-edit compositor & protected-region pixel locker (zero cv2).

Pure PIL + numpy + scipy.ndimage.
Modes:
1. feather_composite: Composites an AI-edited candidate image back onto the locked base image
   strictly within target bbox/polygon masks (feathered with Gaussian blur), locking all
   protected pixels to 100% bit-identical values from the base image.
2. pil_local_edit: Deterministic local recolor / asset-paste fallback when no image-edit model
   is available or for surgical legend/icon replacement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, gaussian_filter


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_bbox(bbox: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    # Treat coordinates in [0, 1] with max <= 1.0 as normalized
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0 and (x1 > 0 or y1 > 0):
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h
    ix0 = max(0, min(w, int(round(min(x0, x1)))))
    iy0 = max(0, min(h, int(round(min(y0, y1)))))
    ix1 = max(0, min(w, int(round(max(x0, x1)))))
    iy1 = max(0, min(h, int(round(max(y0, y1)))))
    return ix0, iy0, ix1, iy1


def _resolve_polygon(poly: list[list[float]], w: int, h: int) -> list[tuple[float, float]]:
    flat = [abs(v) for pt in poly for v in pt]
    is_norm = bool(flat) and max(flat) <= 1.0
    out: list[tuple[float, float]] = []
    for pt in poly:
        x, y = float(pt[0]), float(pt[1])
        if is_norm:
            x, y = x * w, y * h
        out.append((max(0.0, min(float(w), x)), max(0.0, min(float(h), y))))
    return out


def _build_alpha_mask(
    w: int,
    h: int,
    bboxes: list[list[float]],
    polygons: list[list[list[float]]],
    feather_px: float = 8.0,
    inset_px: int = 0,
    protect_bboxes: list[list[float]] | None = None,
) -> np.ndarray:
    """Build float32 alpha mask in [0, 1] of shape (h, w)."""
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)

    for bb in bboxes:
        ix0, iy0, ix1, iy1 = _resolve_bbox(bb, w, h)
        if ix1 > ix0 and iy1 > iy0:
            draw.rectangle([ix0, iy0, ix1 - 1, iy1 - 1], fill=255)

    for poly in polygons:
        pts = _resolve_polygon(poly, w, h)
        if len(pts) >= 3:
            draw.polygon(pts, fill=255)

    binary = (np.asarray(mask_img, dtype=np.uint8) > 127)
    if inset_px > 0 and np.any(binary):
        binary = binary_erosion(binary, iterations=inset_px)

    alpha = binary.astype(np.float32)
    if feather_px > 0.0 and np.any(binary):
        # Keep feathering strictly inside the target union so protected pixels outside stay 0.0
        sigma = max(0.5, float(feather_px) / 2.5)
        blurred = gaussian_filter(alpha, sigma=sigma)
        # Hard-clamp outside original target union to 0.0 so zero spillover occurs
        alpha = np.where(binary, blurred, 0.0).astype(np.float32)
        # Re-normalize peak inside interior to 1.0 if interior was slightly attenuated
        max_val = float(alpha.max())
        if max_val > 0.0 and max_val < 1.0:
            alpha = np.clip(alpha / max_val, 0.0, 1.0)

    if protect_bboxes:
        for pbb in protect_bboxes:
            px0, py0, px1, py1 = _resolve_bbox(pbb, w, h)
            alpha[py0:py1, px0:px1] = 0.0

    return np.clip(alpha, 0.0, 1.0)


def feather_composite(
    base_path: Path,
    edited_path: Path,
    out_path: Path,
    bboxes: list[list[float]],
    polygons: list[list[list[float]]],
    feather_px: float = 8.0,
    inset_px: int = 0,
    protect_bboxes: list[list[float]] | None = None,
    auto_align_size: bool = True,
) -> dict[str, Any]:
    with Image.open(base_path) as b_im:
        base_mode = b_im.mode
        base_rgb = b_im.convert("RGB")
        w, h = base_rgb.size
        base_arr = np.asarray(base_rgb, dtype=np.float32)

    with Image.open(edited_path) as e_im:
        edit_rgb = e_im.convert("RGB")
        ew, eh = edit_rgb.size
        resized = False
        if (ew, eh) != (w, h):
            if not auto_align_size:
                raise ValueError(f"Edited image size {(ew, eh)} does not match base size {(w, h)}")
            edit_rgb = edit_rgb.resize((w, h), Image.Resampling.LANCZOS)
            resized = True
        edit_arr = np.asarray(edit_rgb, dtype=np.float32)

    if not bboxes and not polygons:
        raise ValueError("feather_composite requires at least one target --bbox, --polygon, or --regions-json")

    alpha = _build_alpha_mask(
        w, h, bboxes, polygons,
        feather_px=feather_px,
        inset_px=inset_px,
        protect_bboxes=protect_bboxes,
    )
    alpha3 = alpha[:, :, None]
    comp = np.round(alpha3 * edit_arr + (1.0 - alpha3) * base_arr).clip(0, 255).astype(np.uint8)

    # Guarantee exact base pixel equality where alpha == 0
    zero_mask = (alpha == 0.0)
    base_u8 = np.asarray(base_rgb, dtype=np.uint8)
    comp[zero_mask] = base_u8[zero_mask]

    out_img = Image.fromarray(comp, mode="RGB")
    if base_mode == "RGBA":
        with Image.open(base_path) as b_im:
            out_img.putalpha(b_im.convert("RGBA").split()[3])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path)

    total_px = float(w * h)
    active_px = int(np.count_nonzero(alpha > 0.0))
    locked_px = int(np.count_nonzero(zero_mask))
    return {
        "status": "OK",
        "mode": "feather_composite",
        "base_path": str(base_path),
        "base_sha256": _sha256_file(base_path),
        "edited_path": str(edited_path),
        "output_path": str(out_path),
        "output_sha256": _sha256_file(out_path),
        "width": w,
        "height": h,
        "edited_resized_to_base": resized,
        "feather_px": feather_px,
        "mask_coverage_ratio": round(active_px / total_px, 6) if total_px else 0.0,
        "locked_protected_ratio": round(locked_px / total_px, 6) if total_px else 0.0,
    }


def _parse_hex_or_rgb(val: Any) -> tuple[int, int, int]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return int(val[0]), int(val[1]), int(val[2])
    s = str(val).strip().lstrip("#")
    if len(s) == 6:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    raise ValueError(f"Unsupported color specification: {val}")


def pil_local_edit(
    base_path: Path,
    out_path: Path,
    ops: list[dict[str, Any]],
    default_asset_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministic PIL+numpy local recolor / asset paste fallback."""
    with Image.open(base_path) as b_im:
        base_rgb = b_im.convert("RGB")
        w, h = base_rgb.size
        canvas = np.asarray(base_rgb, dtype=np.float32).copy()

    # Estimate global border background color for foreground detection
    b = max(2, min(8, w // 50, h // 50))
    border = np.concatenate([
        canvas[:b, :, :].reshape(-1, 3),
        canvas[-b:, :, :].reshape(-1, 3),
        canvas[:, :b, :].reshape(-1, 3),
        canvas[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(border, axis=0)

    applied_ops: list[dict[str, Any]] = []
    touched_mask = np.zeros((h, w), dtype=bool)

    for idx, op in enumerate(ops, start=1):
        action = str(op.get("action", "recolor")).lower()
        bbox = op.get("bbox")
        if not bbox or len(bbox) != 4:
            raise ValueError(f"Op #{idx} missing valid 4-element bbox")
        ix0, iy0, ix1, iy1 = _resolve_bbox(bbox, w, h)
        feather_px = float(op.get("feather_px", 4.0))
        local_alpha = _build_alpha_mask(w, h, [bbox], [], feather_px=feather_px)
        roi_alpha = local_alpha[iy0:iy1, ix0:ix1]

        if action == "recolor":
            target_rgb = np.array(_parse_hex_or_rgb(op["target_color"]), dtype=np.float32)
            roi = canvas[iy0:iy1, ix0:ix1]
            if "source_color" in op and op["source_color"] is not None:
                src_rgb = np.array(_parse_hex_or_rgb(op["source_color"]), dtype=np.float32)
                tol = float(op.get("tolerance", 70.0))
                dist = np.linalg.norm(roi - src_rgb[None, None, :], axis=2)
                fg = (dist <= tol).astype(np.float32)
            else:
                bg_tol = float(op.get("bg_tolerance", 25.0))
                dist_bg = np.linalg.norm(roi - bg_rgb[None, None, :], axis=2)
                fg = (dist_bg > bg_tol).astype(np.float32)

            # Preserve relative luminance / shading when recoloring
            lum_orig = (0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2])
            lum_tgt = max(1.0, float(0.299 * target_rgb[0] + 0.587 * target_rgb[1] + 0.114 * target_rgb[2]))
            preserve_shading = bool(op.get("preserve_shading", True))
            if preserve_shading and np.any(fg > 0.5):
                fg_mean_lum = max(1.0, float(np.mean(lum_orig[fg > 0.5])))
                scale = np.clip(lum_orig / fg_mean_lum, 0.4, 1.5)[:, :, None]
                recolored = np.clip(target_rgb[None, None, :] * scale, 0.0, 255.0)
            else:
                recolored = np.broadcast_to(target_rgb[None, None, :], roi.shape)

            strength = float(op.get("strength", 1.0))
            eff_alpha = (roi_alpha * fg * strength)[:, :, None]
            canvas[iy0:iy1, ix0:ix1] = eff_alpha * recolored + (1.0 - eff_alpha) * roi
            touched_mask[iy0:iy1, ix0:ix1] |= (eff_alpha[:, :, 0] > 0.01)
            applied_ops.append({"id": op.get("id", f"OP{idx:02d}"), "action": action, "bbox_px": [ix0, iy0, ix1, iy1]})

        elif action == "paste_asset":
            asset_p = Path(op["asset_path"]) if op.get("asset_path") else default_asset_path
            if asset_p is None or not asset_p.exists():
                raise FileNotFoundError(f"paste_asset op #{idx} missing asset file: {asset_p}")
            with Image.open(asset_p) as a_im:
                a_rgba = a_im.convert("RGBA")
                if op.get("source_bbox"):
                    aw, ah = a_rgba.size
                    sx0, sy0, sx1, sy1 = _resolve_bbox(op["source_bbox"], aw, ah)
                    a_rgba = a_rgba.crop((sx0, sy0, sx1, sy1))
                tw, th = max(1, ix1 - ix0), max(1, iy1 - iy0)
                a_resized = a_rgba.resize((tw, th), Image.Resampling.LANCZOS)
                a_arr = np.asarray(a_resized, dtype=np.float32)

            a_rgb = a_arr[:, :, :3]
            a_alpha = a_arr[:, :, 3] / 255.0
            if op.get("key_out_bg", False):
                key_rgb = np.array(_parse_hex_or_rgb(op.get("key_color", "#ffffff")), dtype=np.float32)
                key_tol = float(op.get("key_tolerance", 20.0))
                is_bg = np.linalg.norm(a_rgb - key_rgb[None, None, :], axis=2) <= key_tol
                a_alpha = np.where(is_bg, 0.0, a_alpha)

            eff_alpha = (roi_alpha * a_alpha)[:, :, None]
            roi = canvas[iy0:iy1, ix0:ix1]
            canvas[iy0:iy1, ix0:ix1] = eff_alpha * a_rgb + (1.0 - eff_alpha) * roi
            touched_mask[iy0:iy1, ix0:ix1] |= (eff_alpha[:, :, 0] > 0.01)
            applied_ops.append({"id": op.get("id", f"OP{idx:02d}"), "action": action, "asset": str(asset_p), "bbox_px": [ix0, iy0, ix1, iy1]})

        else:
            raise ValueError(f"Unsupported pil_local_edit action: {action}")

    # Guarantee untouched pixels are 100% identical to base
    base_u8 = np.asarray(base_rgb, dtype=np.uint8)
    out_u8 = np.round(canvas).clip(0, 255).astype(np.uint8)
    out_u8[~touched_mask] = base_u8[~touched_mask]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(out_path)

    total_px = float(w * h)
    return {
        "status": "OK",
        "mode": "pil_local_edit",
        "base_path": str(base_path),
        "base_sha256": _sha256_file(base_path),
        "output_path": str(out_path),
        "output_sha256": _sha256_file(out_path),
        "width": w,
        "height": h,
        "applied_ops": applied_ops,
        "mask_coverage_ratio": round(int(np.count_nonzero(touched_mask)) / total_px, 6) if total_px else 0.0,
        "locked_protected_ratio": round(int(np.count_nonzero(~touched_mask)) / total_px, 6) if total_px else 0.0,
    }


def _parse_bbox_str(s: str) -> list[float]:
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 4:
        raise ValueError(f"Invalid bbox '{s}': expected x0,y0,x1,y1")
    return vals


def _parse_polygon_str(s: str) -> list[list[float]]:
    pts = []
    for pair in s.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        xy = [float(v.strip()) for v in pair.split(",")]
        if len(xy) != 2:
            raise ValueError(f"Invalid polygon point '{pair}'")
        pts.append(xy)
    return pts


def main() -> int:
    parser = argparse.ArgumentParser(description="Protected-region feathered compositor & PIL local edit tool (zero cv2).")
    parser.add_argument("--mode", choices=("feather_composite", "pil_local_edit"), default="feather_composite")
    parser.add_argument("--base", default=None, help="Path to locked base image (auto-loaded from --edit-plan if omitted).")
    parser.add_argument("--edited", default=None, help="Path to AI-edited candidate image (for feather_composite).")
    parser.add_argument("--out", required=True, help="Output image path (e.g., /app/output/figure.png).")
    parser.add_argument("--edit-plan", default=None, help="Optional edit_plan.json to auto-load locked_base.path and target_regions.")
    parser.add_argument("--bbox", action="append", default=[], help="Target bbox x0,y0,x1,y1 (px or 0..1); repeatable.")
    parser.add_argument("--polygon", action="append", default=[], help="Target polygon 'x1,y1;x2,y2;...'; repeatable.")
    parser.add_argument("--protect-bbox", action="append", default=[], help="Explicitly protected bbox forced to alpha=0; repeatable.")
    parser.add_argument("--regions-json", default=None, help="JSON file with target_regions/bboxes/polygons/protect_bboxes.")
    parser.add_argument("--feather", type=float, default=8.0, help="Gaussian feather radius in pixels (default 8.0).")
    parser.add_argument("--inset", type=int, default=0, help="Optional binary erosion inset in pixels before feathering.")
    parser.add_argument("--ops-json", default=None, help="JSON list/dict of ops for pil_local_edit mode.")
    parser.add_argument("--asset", default=None, help="Default replacement asset image path for paste_asset ops.")
    parser.add_argument("--report-out", default=None, help="Optional JSON path to save compose report (e.g., /app/work/compose_report.json).")
    args = parser.parse_args()

    try:
        base_path_str = args.base
        plan_regions: list[dict[str, Any]] = []
        if args.edit_plan and Path(args.edit_plan).exists():
            plan = json.loads(Path(args.edit_plan).read_text(encoding="utf-8"))
            if not base_path_str:
                base_path_str = (plan.get("locked_base") or {}).get("path")
            if isinstance(plan.get("target_regions"), list):
                plan_regions = plan["target_regions"]

        if not base_path_str:
            raise ValueError("--base is required (or provide --edit-plan with locked_base.path)")

        if args.mode == "feather_composite":
            if not args.edited:
                raise ValueError("--edited is required in feather_composite mode")
            bboxes = [_parse_bbox_str(b) for b in args.bbox]
            polygons = [_parse_polygon_str(p) for p in args.polygon]
            protect_bboxes = [_parse_bbox_str(b) for b in args.protect_bbox]
            feather_px = args.feather

            if not bboxes and not polygons and plan_regions:
                for r in plan_regions:
                    if isinstance(r, dict) and r.get("bbox"):
                        bboxes.append(r["bbox"])
                    if isinstance(r, dict) and r.get("polygon"):
                        polygons.append(r["polygon"])

            if args.regions_json:
                rdata = json.loads(Path(args.regions_json).read_text(encoding="utf-8"))
                if isinstance(rdata, dict):
                    for r in rdata.get("target_regions", []):
                        if isinstance(r, dict) and r.get("bbox"):
                            bboxes.append(r["bbox"])
                        if isinstance(r, dict) and r.get("polygon"):
                            polygons.append(r["polygon"])
                    for b in rdata.get("bboxes", []):
                        bboxes.append(b)
                    for p in rdata.get("polygons", []):
                        polygons.append(p)
                    for pb in rdata.get("protect_bboxes", []):
                        protect_bboxes.append(pb)
                    if "feather_px" in rdata and args.feather == 8.0:
                        feather_px = float(rdata["feather_px"])

            summary = feather_composite(
                base_path=Path(base_path_str),
                edited_path=Path(args.edited),
                out_path=Path(args.out),
                bboxes=bboxes,
                polygons=polygons,
                feather_px=feather_px,
                inset_px=args.inset,
                protect_bboxes=protect_bboxes or None,
            )
        else:
            if not args.ops_json:
                raise ValueError("--ops-json is required in pil_local_edit mode")
            raw_ops = json.loads(Path(args.ops_json).read_text(encoding="utf-8"))
            ops = raw_ops["ops"] if isinstance(raw_ops, dict) and "ops" in raw_ops else raw_ops
            summary = pil_local_edit(
                base_path=Path(base_path_str),
                out_path=Path(args.out),
                ops=ops,
                default_asset_path=Path(args.asset) if args.asset else None,
            )
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
