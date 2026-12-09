#!/usr/bin/env python3
"""Inspect G03 case inputs, version history, base-image lock, images, and environment resources.

Pure Python stdlib + PIL + numpy (zero cv2). Outputs a deterministic JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

IMAGE_GEN_KEYWORDS = (
    "image", "img", "edit", "gen", "flux", "gpt-image", "gemini", "imagen",
    "seedream", "qwen-image", "dall", "sdxl", "diffusion", "nanobanana", "inpaint",
)
VLM_KEYWORDS = (
    "vlm", "vision", "ocr", "qwen-vl", "gpt-4o", "gemini", "claude",
    "multimodal", "read_image", "inspect_image",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "_parse_error": str(exc),
            "_raw_preview": path.read_text(encoding="utf-8", errors="replace")[:500],
        }


def _find_resources_yaml(explicit: str | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([
        Path("/app/environment/resources.yaml"),
        Path("environment/resources.yaml"),
        Path("/environment/resources.yaml"),
        Path("/input/resources.yaml"),
    ])
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _parse_resources_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"found": False, "path": None, "image_edit_tools": [], "vlm_tools": [], "entries": []}
    raw = path.read_text(encoding="utf-8", errors="replace")
    parsed: Any = None
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(raw)
    except Exception:
        parsed = None

    entries: list[dict[str, str]] = []
    if isinstance(parsed, dict):
        for key in ("resources", "tools", "models", "services", "endpoints"):
            val = parsed.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        entries.append({str(k): str(v) for k, v in item.items()})
                    else:
                        entries.append({"name": str(item)})
            elif isinstance(val, dict):
                for k, v in val.items():
                    entries.append({"name": str(k), "detail": str(v)})
        if not entries:
            for k, v in parsed.items():
                entries.append({"name": str(k), "detail": str(v)[:200]})
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                entries.append({str(k): str(v) for k, v in item.items()})
            else:
                entries.append({"name": str(item)})
    else:
        current_item: dict[str, str] | None = None
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("- "):
                if current_item:
                    entries.append(current_item)
                current_item = {}
                rest = stripped[2:].strip()
                if ":" in rest:
                    k, v = rest.split(":", 1)
                    current_item[k.strip()] = v.strip().strip("\"'")
                else:
                    current_item["name"] = rest.strip("\"'")
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                val = v.strip().strip("\"'")
                if current_item is not None and (line.startswith(" ") or line.startswith("\t")):
                    if val:
                        current_item[k.strip()] = val
                else:
                    if current_item:
                        entries.append(current_item)
                        current_item = None
                    if val:
                        entries.append({k.strip(): val})
        if current_item:
            entries.append(current_item)

    image_edit_tools: list[dict[str, str]] = []
    vlm_tools: list[dict[str, str]] = []
    for entry in entries:
        blob = " ".join(entry.values()).lower()
        if any(kw in blob for kw in IMAGE_GEN_KEYWORDS):
            image_edit_tools.append(entry)
        if any(kw in blob for kw in VLM_KEYWORDS):
            vlm_tools.append(entry)

    return {
        "found": True,
        "path": str(path),
        "raw_lines": len(raw.splitlines()),
        "image_edit_tools": image_edit_tools,
        "vlm_tools": vlm_tools,
        "entries": entries[:40],
    }


def _inspect_image(img_path: Path) -> dict[str, Any]:
    if not img_path.exists():
        return {"exists": False, "path": str(img_path)}
    with Image.open(img_path) as im:
        width, height = im.size
        mode = im.mode
        fmt = im.format
        dpi = im.info.get("dpi")
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)

    b = max(2, min(8, width // 50, height // 50))
    border_pixels = np.concatenate(
        [
            arr[:b, :, :].reshape(-1, 3),
            arr[-b:, :, :].reshape(-1, 3),
            arr[:, :b, :].reshape(-1, 3),
            arr[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = [int(round(float(c))) for c in np.median(border_pixels, axis=0)]
    bg_hex = "#{:02x}{:02x}{:02x}".format(*bg_rgb)

    small = np.asarray(
        rgb.resize((min(width, 256), min(height, 256)), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    quant = (small // 32) * 32 + 16
    flat = quant.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)[:6]
    total = float(flat.shape[0])
    palette = [
        {
            "rgb": [int(c) for c in colors[idx]],
            "hex": "#{:02x}{:02x}{:02x}".format(*[int(c) for c in colors[idx]]),
            "ratio": round(float(counts[idx]) / total, 4),
        }
        for idx in order
    ]

    aspect = round(width / float(height), 4) if height else 0.0
    orientation = "landscape" if width > height * 1.05 else ("portrait" if height > width * 1.05 else "square")

    return {
        "exists": True,
        "name": img_path.name,
        "path": str(img_path),
        "bytes": img_path.stat().st_size,
        "sha256": _sha256_file(img_path),
        "format": fmt,
        "mode": mode,
        "width": width,
        "height": height,
        "aspect_ratio": aspect,
        "orientation": orientation,
        "dpi": [float(d) for d in dpi] if isinstance(dpi, (tuple, list)) else None,
        "estimated_bg_rgb": bg_rgb,
        "estimated_bg_hex": bg_hex,
        "dominant_palette": palette,
    }


def _resolve_input_path(input_dir: Path, raw_ref: str | None) -> Path | None:
    if not raw_ref:
        return None
    p = Path(str(raw_ref))
    if p.exists() and p.is_file():
        return p
    cand = input_dir / p.name
    if cand.exists() and cand.is_file():
        return cand
    cand2 = input_dir / str(raw_ref).lstrip("/")
    if cand2.exists() and cand2.is_file():
        return cand2
    return None


def _normalize_changes_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                desc = item.get("description") or item.get("summary") or item.get("change") or item.get("edit")
                if desc:
                    out.append(str(desc).strip())
                else:
                    out.append(json.dumps(item, ensure_ascii=False))
        return out
    return [str(raw)]


def _parse_versions_manifest(
    versions_raw: Any,
    input_dir: Path,
    task_text: str,
    available_images: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Normalize diverse versions.json schemas and deterministically lock base version."""
    entries: list[dict[str, Any]] = []
    explicit_base_id: str | None = None
    explicit_base_key: str | None = None
    explicit_base_path: str | None = None
    top_confirmed_edits: list[str] = []
    reference_hints: list[str] = []

    def _add_entry(
        vid: str,
        raw_path: str | None,
        status: str = "confirmed",
        parent: str | None = None,
        changes: Any = None,
        is_base: bool = False,
        notes: str = "",
    ) -> None:
        resolved = _resolve_input_path(input_dir, raw_path) if raw_path else None
        if resolved is None and vid:
            for ext in IMAGE_EXTS:
                cand = input_dir / f"{vid}{ext}"
                if cand.exists():
                    resolved = cand
                    break
        entries.append({
            "version_id": str(vid),
            "raw_path": str(raw_path) if raw_path else (resolved.name if resolved else ""),
            "resolved_path": str(resolved) if resolved else None,
            "exists": resolved is not None,
            "sha256": _sha256_file(resolved) if resolved else None,
            "status": str(status).lower(),
            "parent": str(parent) if parent else None,
            "changes": _normalize_changes_list(changes),
            "is_base": bool(is_base),
            "notes": str(notes),
        })

    if isinstance(versions_raw, list):
        for idx, item in enumerate(versions_raw, start=1):
            if isinstance(item, dict):
                vid = str(item.get("id") or item.get("version") or item.get("version_id") or item.get("round") or item.get("name") or item.get("tag") or item.get("label") or f"v{idx}")
                rpath = item.get("path") or item.get("file") or item.get("image") or item.get("filename") or item.get("src") or item.get("image_path")
                status = item.get("status") or ("confirmed" if item.get("confirmed", True) else "draft")
                parent = item.get("parent") or item.get("based_on") or item.get("base") or item.get("parent_version") or item.get("from")
                changes = item.get("changes") or item.get("edits") or item.get("confirmed_edits") or item.get("modifications") or item.get("applied_edits") or item.get("summary") or item.get("description")
                is_base = bool(item.get("is_base") or item.get("selected") or item.get("active") or item.get("current"))
                _add_entry(vid, rpath, status=status, parent=parent, changes=changes, is_base=is_base, notes=str(item.get("notes") or ""))
    elif isinstance(versions_raw, dict):
        for k in ("selected_version", "base_version", "target_base", "use_version", "active_version", "current_version", "target_version", "start_from", "from_version", "base", "selected"):
            val = versions_raw.get(k)
            if isinstance(val, str) and val.strip():
                explicit_base_key = k
                if any(val.lower().endswith(ext) for ext in IMAGE_EXTS) or "/" in val or "\\" in val:
                    explicit_base_path = val.strip()
                else:
                    explicit_base_id = val.strip()
                break
        for k in ("base_image", "base_file", "base_path", "current_image", "current"):
            val = versions_raw.get(k)
            if isinstance(val, str) and val.strip():
                if not explicit_base_path:
                    explicit_base_path = val.strip()
                    explicit_base_key = explicit_base_key or k
        for k in ("confirmed_edits", "inherited_edits", "prior_edits", "preserved_changes"):
            if k in versions_raw:
                top_confirmed_edits.extend(_normalize_changes_list(versions_raw.get(k)))
        for k in ("reference", "reference_image", "asset", "replacement_asset", "reference_assets"):
            val = versions_raw.get(k)
            if isinstance(val, str) and val.strip():
                reference_hints.append(val.strip())
            elif isinstance(val, list):
                for x in val:
                    if isinstance(x, str):
                        reference_hints.append(x)
                    elif isinstance(x, dict) and (x.get("path") or x.get("file")):
                        reference_hints.append(str(x.get("path") or x.get("file")))

        list_val = None
        for lk in ("versions", "history", "rounds", "items", "revisions", "chain", "snapshots"):
            if isinstance(versions_raw.get(lk), list):
                list_val = versions_raw[lk]
                break

        if list_val is not None:
            for idx, item in enumerate(list_val, start=1):
                if isinstance(item, dict):
                    vid = str(item.get("id") or item.get("version") or item.get("version_id") or item.get("round") or item.get("name") or item.get("tag") or item.get("label") or f"v{idx}")
                    rpath = item.get("path") or item.get("file") or item.get("image") or item.get("filename") or item.get("src") or item.get("image_path")
                    status = item.get("status") or ("confirmed" if item.get("confirmed", True) else "draft")
                    parent = item.get("parent") or item.get("based_on") or item.get("base") or item.get("parent_version") or item.get("from")
                    changes = item.get("changes") or item.get("edits") or item.get("confirmed_edits") or item.get("modifications") or item.get("applied_edits") or item.get("summary") or item.get("description")
                    is_base = bool(item.get("is_base") or item.get("selected") or item.get("active") or item.get("current"))
                    _add_entry(vid, rpath, status=status, parent=parent, changes=changes, is_base=is_base, notes=str(item.get("notes") or ""))
                elif isinstance(item, str):
                    _add_entry(Path(item).stem, item)
        else:
            # Flat mapping e.g. {"v1": "v1.png", "v2": "v2.png"}
            skip_keys = {
                "base_version", "selected_version", "target_base", "use_version",
                "active_version", "current_version", "target_version", "start_from",
                "from_version", "base", "selected",
                "base_image", "base_file", "base_path", "current_image", "current",
                "confirmed_edits", "inherited_edits", "prior_edits", "preserved_changes",
                "reference", "reference_image", "asset", "replacement_asset", "reference_assets",
                "notes", "description", "schema",
            }
            for k, v in versions_raw.items():
                if k in skip_keys:
                    continue
                if isinstance(v, str) and any(v.lower().endswith(ext) for ext in IMAGE_EXTS):
                    _add_entry(k, v)
                elif isinstance(v, dict):
                    rpath = v.get("path") or v.get("file") or v.get("image") or v.get("src")
                    if rpath:
                        _add_entry(
                            k,
                            rpath,
                            status=str(v.get("status", "confirmed")),
                            parent=v.get("parent") or v.get("based_on") or v.get("parent_version"),
                            changes=v.get("changes") or v.get("edits") or v.get("confirmed_edits") or v.get("summary"),
                            is_base=bool(v.get("is_base") or v.get("selected") or v.get("active")),
                        )

    # Also detect explicit version or base-file mention in task.md (ignoring reference/replacement assets)
    task_mentioned_vid: str | None = None
    task_mentioned_path: str | None = None
    base_trigger = r"(?:基于(?:历史版本|指定历史版本|指定版本|版本)?|使用(?:历史版本|底图)?|选用(?:历史版本|底图)?|回退到(?:历史版本|版本)?|底图(?:为|版本)?|base(?:d)?\s+on|start\s+from|use\s+(?:base|version)|from\s+version)\s*[:：]?\s*[`\"']?"
    if task_text:
        for ent in entries:
            vid = ent["version_id"]
            if re.search(rf"{base_trigger}{re.escape(vid)}(?:[`\"']|\b)", task_text, re.IGNORECASE):
                task_mentioned_vid = vid
                break
            if ent["raw_path"]:
                fname = Path(ent["raw_path"]).name
                if "ref" not in fname.lower() and "asset" not in fname.lower():
                    if re.search(rf"{base_trigger}(?:/input/)?{re.escape(fname)}[`\"']?", task_text, re.IGNORECASE):
                        task_mentioned_vid = vid
                        break
        if task_mentioned_vid is None:
            for fname in sorted(available_images):
                if any(tok in fname.lower() for tok in ("ref", "asset", "legend", "icon", "swatch")):
                    continue
                if re.search(rf"{base_trigger}(?:/input/)?{re.escape(fname)}[`\"']?", task_text, re.IGNORECASE):
                    task_mentioned_path = fname
                    break

    # Decision tree for locking the base image
    selected: dict[str, Any] | None = None
    selection_reason = ""

    def _find_by_id(vid: str) -> dict[str, Any] | None:
        for ent in entries:
            if ent["version_id"].lower() == vid.lower():
                return ent
        return None

    def _find_by_path(raw_p: str) -> dict[str, Any] | None:
        target_name = Path(raw_p).name.lower()
        for ent in entries:
            if ent["resolved_path"] and Path(ent["resolved_path"]).name.lower() == target_name:
                return ent
            if ent["raw_path"] and Path(ent["raw_path"]).name.lower() == target_name:
                return ent
        return None

    if explicit_base_id:
        selected = _find_by_id(explicit_base_id)
        if selected:
            selection_reason = f"Explicitly designated by versions.json.{explicit_base_key} ({explicit_base_id})"
    if selected is None and explicit_base_path:
        selected = _find_by_path(explicit_base_path)
        if selected:
            selection_reason = f"Explicitly designated by versions.json.{explicit_base_key} path ({explicit_base_path})"
        else:
            rp = _resolve_input_path(input_dir, explicit_base_path)
            if rp is not None:
                selected = {
                    "version_id": Path(rp).stem,
                    "raw_path": explicit_base_path,
                    "resolved_path": str(rp),
                    "exists": True,
                    "sha256": _sha256_file(rp),
                    "status": "confirmed",
                    "parent": None,
                    "changes": list(top_confirmed_edits),
                    "is_base": True,
                    "notes": "",
                }
                selection_reason = f"Explicit base path from versions.json.{explicit_base_key} ({explicit_base_path})"

    if selected is None and task_mentioned_vid:
        selected = _find_by_id(task_mentioned_vid)
        if selected:
            selection_reason = f"Explicitly referenced in task.md ({task_mentioned_vid})"

    if selected is None and task_mentioned_path:
        rp = _resolve_input_path(input_dir, task_mentioned_path)
        if rp is not None:
            selected = {
                "version_id": Path(rp).stem,
                "raw_path": task_mentioned_path,
                "resolved_path": str(rp),
                "exists": True,
                "sha256": _sha256_file(rp),
                "status": "confirmed",
                "parent": None,
                "changes": list(top_confirmed_edits),
                "is_base": True,
                "notes": "",
            }
            selection_reason = f"Explicitly referenced base file in task.md ({task_mentioned_path})"

    if selected is None:
        flagged = [e for e in entries if e["is_base"] and e["exists"]]
        if flagged:
            selected = flagged[-1]
            selection_reason = f"Marked as active/base in versions.json ({selected['version_id']})"

    if selected is None:
        confirmed = [e for e in entries if e["exists"] and e["status"] not in ("rejected", "discarded", "superseded_error")]
        if confirmed:
            selected = confirmed[-1]
            selection_reason = f"Latest confirmed version in versions.json ({selected['version_id']})"

    if selected is None:
        # Fallback to current.png / original.png / base.png / first non-reference image
        preferred_names = ("current.png", "base.png", "original.png", "v2.png", "v1.png")
        chosen_name = None
        for pname in preferred_names:
            if pname in available_images:
                chosen_name = pname
                break
        if chosen_name is None:
            non_ref = [k for k in sorted(available_images) if "ref" not in k.lower() and "asset" not in k.lower()]
            chosen_name = non_ref[0] if non_ref else (sorted(available_images)[0] if available_images else None)
        if chosen_name:
            info = available_images[chosen_name]
            selected = {
                "version_id": Path(chosen_name).stem,
                "raw_path": chosen_name,
                "resolved_path": info["path"],
                "exists": True,
                "sha256": info["sha256"],
                "status": "confirmed",
                "parent": None,
                "changes": list(top_confirmed_edits),
                "is_base": True,
                "notes": "",
            }
            selection_reason = f"Fallback to input image ({chosen_name})"

    # Collect inherited confirmed edits along ancestry up to selected version
    inherited_edits: list[str] = []
    if top_confirmed_edits:
        inherited_edits.extend(top_confirmed_edits)

    if selected and entries:
        by_id = {e["version_id"]: e for e in entries}
        has_parents = any(e.get("parent") for e in entries)
        if has_parents and selected["version_id"] in by_id:
            chain: list[dict[str, Any]] = []
            cur: dict[str, Any] | None = by_id[selected["version_id"]]
            visited: set[str] = set()
            while cur is not None and cur["version_id"] not in visited:
                visited.add(cur["version_id"])
                chain.append(cur)
                p = cur.get("parent")
                cur = by_id.get(p) if p else None
            chain.reverse()
            for node in chain:
                for ch in node.get("changes", []):
                    if ch not in inherited_edits:
                        inherited_edits.append(ch)
        else:
            # Linear history up to selected entry
            for ent in entries:
                if ent["status"] not in ("rejected", "discarded"):
                    for ch in ent.get("changes", []):
                        if ch not in inherited_edits:
                            inherited_edits.append(ch)
                if ent["version_id"] == selected["version_id"]:
                    break

    # Identify reference / replacement assets
    base_resolved = selected["resolved_path"] if selected else None
    reference_assets: list[dict[str, Any]] = []
    seen_ref: set[str] = set()
    for rh in reference_hints:
        rp = _resolve_input_path(input_dir, rh)
        if rp and str(rp) != base_resolved and str(rp) not in seen_ref:
            seen_ref.add(str(rp))
            info = available_images.get(rp.name) or _inspect_image(rp)
            reference_assets.append({
                "name": rp.name,
                "path": str(rp),
                "sha256": info.get("sha256"),
                "width": info.get("width"),
                "height": info.get("height"),
                "role": "declared_reference_asset",
            })

    version_paths = {e["resolved_path"] for e in entries if e.get("resolved_path")}
    for fname, info in sorted(available_images.items()):
        if info["path"] == base_resolved or info["path"] in seen_ref:
            continue
        lname = fname.lower()
        if any(tok in lname for tok in ("ref", "asset", "legend", "icon", "replace", "patch", "swatch")):
            seen_ref.add(info["path"])
            reference_assets.append({
                "name": fname,
                "path": info["path"],
                "sha256": info.get("sha256"),
                "width": info.get("width"),
                "height": info.get("height"),
                "role": "inferred_reference_asset",
            })
        elif info["path"] not in version_paths:
            seen_ref.add(info["path"])
            reference_assets.append({
                "name": fname,
                "path": info["path"],
                "sha256": info.get("sha256"),
                "width": info.get("width"),
                "height": info.get("height"),
                "role": "auxiliary_image",
            })

    return {
        "versions_file_present": versions_raw is not None,
        "version_count": len(entries),
        "versions": entries,
        "locked_base": selected,
        "selection_reason": selection_reason,
        "inherited_edits": inherited_edits,
        "reference_assets": reference_assets,
    }


def _extract_task_signals(task_text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in task_text.splitlines() if ln.strip()]
    mentions_color_material = bool(re.search(r"(颜色|色彩|配色|材质|质感|金属|透明|半透明|玻璃|哑光|color|colour|material|texture|metallic|glossy|matte)", task_text, re.IGNORECASE))
    mentions_shape = bool(re.search(r"(形状|轮廓|角度|大小|比例|结构|弯曲|拉直|shape|geometry|contour|resize|reshape)", task_text, re.IGNORECASE))
    mentions_replace_asset = bool(re.search(r"(替换|换成|参考图|素材|replace|swap|reference\s*image|asset)", task_text, re.IGNORECASE))
    mentions_multi_round = bool(re.search(r"(上一轮|前几轮|保留.*修改|继续|延续|历史版本|v\d+|round|previous|prior|inherit|preserve)", task_text, re.IGNORECASE))
    mentions_protection = bool(re.search(r"(保护|不要改|保持原样|不得修改|禁止修改|其余|非目标|protect|unchanged|preserve|keep\s+intact|do\s+not\s+modify)", task_text, re.IGNORECASE))
    return {
        "line_count": len(lines),
        "char_count": len(task_text),
        "mentions_color_material": mentions_color_material,
        "mentions_shape": mentions_shape,
        "mentions_replace_asset": mentions_replace_asset,
        "mentions_multi_round": mentions_multi_round,
        "mentions_protection": mentions_protection,
    }


def inspect_case(
    input_dir: Path,
    resources_yaml: str | None = None,
) -> dict[str, Any]:
    case_json = _load_json_safe(input_dir / "case.json")
    versions_raw = _load_json_safe(input_dir / "versions.json")
    capability_scope = _load_json_safe(input_dir / "capability_scope.json")
    task_md_path = input_dir / "task.md"
    task_text = task_md_path.read_text(encoding="utf-8", errors="replace") if task_md_path.exists() else ""

    images: dict[str, dict[str, Any]] = {}
    if input_dir.exists():
        for p in sorted(input_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                images[p.name] = _inspect_image(p)

    version_lock = _parse_versions_manifest(versions_raw, input_dir, task_text, images)
    res_path = _find_resources_yaml(resources_yaml)
    resources_info = _parse_resources_yaml(res_path)

    return {
        "case_id": case_json.get("case_id") if isinstance(case_json, dict) else None,
        "title": case_json.get("title") if isinstance(case_json, dict) else None,
        "output_root": case_json.get("output_root", "/app/output") if isinstance(case_json, dict) else "/app/output",
        "output_contract": case_json.get("output_contract", {}) if isinstance(case_json, dict) else {},
        "input_files_present": sorted([p.name for p in input_dir.iterdir() if p.is_file()]) if input_dir.exists() else [],
        "version_lock": version_lock,
        "images": images,
        "capability_scope": capability_scope,
        "task_signals": _extract_task_signals(task_text),
        "resources": resources_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect G03 inputs, lock base version, and parse resources.")
    parser.add_argument("--input-dir", default="/input", help="Directory containing case.json, versions.json, task.md, images.")
    parser.add_argument("--resources-yaml", default=None, help="Optional path to environment/resources.yaml.")
    parser.add_argument("--out", default=None, help="Optional output JSON report path (e.g., /app/work/inspect_report.json).")
    args = parser.parse_args()

    report = inspect_case(Path(args.input_dir), args.resources_yaml)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
