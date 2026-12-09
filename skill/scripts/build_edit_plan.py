#!/usr/bin/env python3
"""Build a locked G03 local-edit & version-protection plan and image-edit prompt.

Pure Python stdlib (zero cv2). Consumes inspect_report.json + /input/task.md + optional edits.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def _load_json_safe(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _detect_scenario(task_signals: dict[str, Any], version_lock: dict[str, Any], has_ref_assets: bool) -> str:
    if has_ref_assets or task_signals.get("mentions_replace_asset"):
        return "asset_legend_replace"
    if version_lock.get("version_count", 0) >= 2 or len(version_lock.get("inherited_edits", [])) > 0:
        return "multi_round_continuation"
    if task_signals.get("mentions_color_material"):
        return "color_material_edit"
    if task_signals.get("mentions_shape"):
        return "shape_structure_edit"
    return "general_local_edit"


def _extract_bullets_from_task(task_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Heuristic extraction of target edits and protected-region rules from task.md."""
    edits: list[dict[str, Any]] = []
    protected: list[str] = []

    protect_kw = re.compile(r"(保护|保持原样|不要改|不得修改|禁止修改|保留|不变|unchanged|protect|keep\s+intact|preserve|do\s+not\s+modify)", re.IGNORECASE)
    edit_kw = re.compile(r"(修改|改为|替换|换成|调整|变为|重绘|更新|着色|change|replace|modify|recolor|swap|update|adjust)", re.IGNORECASE)

    idx = 1
    for raw_line in task_text.splitlines():
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", raw_line).strip()
        if not line or line.startswith("#") or len(line) < 4:
            continue
        if protect_kw.search(line) and not edit_kw.search(line):
            protected.append(line)
        elif edit_kw.search(line):
            edits.append({
                "id": f"E{idx:02d}",
                "action": "local_edit",
                "target_object": "",
                "instruction": line,
                "location_hint": "",
            })
            idx += 1
        elif protect_kw.search(line):
            protected.append(line)

    if not protected:
        protected.append("All non-target objects, background, layout, labels, and prior confirmed edits must remain identical to the locked base image.")
    return edits, protected


def _parse_bbox_arg(raw: str) -> list[float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated numbers for bbox, got: {raw}")
    return parts


def build_plan(
    input_dir: Path,
    inspect_report: dict[str, Any],
    edits_override: list[dict[str, Any]] | None = None,
    base_version_override: str | None = None,
    target_bboxes: list[list[float]] | None = None,
    protected_regions_override: list[str] | None = None,
) -> tuple[dict[str, Any], str]:
    task_path = input_dir / "task.md"
    task_text = task_path.read_text(encoding="utf-8", errors="replace") if task_path.exists() else ""

    version_lock = inspect_report.get("version_lock", {})
    locked_base = dict(version_lock.get("locked_base") or {})
    selection_reason = version_lock.get("selection_reason", "")

    if base_version_override:
        for ent in version_lock.get("versions", []):
            if ent.get("version_id") == base_version_override or Path(ent.get("raw_path", "")).name == base_version_override:
                locked_base = dict(ent)
                selection_reason = f"Explicit CLI override ({base_version_override})"
                break

    base_img_meta: dict[str, Any] = {}
    if locked_base.get("resolved_path"):
        bname = Path(locked_base["resolved_path"]).name
        base_img_meta = inspect_report.get("images", {}).get(bname, {})

    reference_assets = version_lock.get("reference_assets", [])
    inherited_edits = list(version_lock.get("inherited_edits", []))
    task_signals = inspect_report.get("task_signals", {})
    scenario = _detect_scenario(task_signals, version_lock, bool(reference_assets))

    parsed_edits, parsed_protected = _extract_bullets_from_task(task_text)
    target_edits = edits_override if edits_override else parsed_edits
    protected_regions = protected_regions_override if protected_regions_override else parsed_protected

    target_regions: list[dict[str, Any]] = []
    if target_bboxes:
        for idx, bbox in enumerate(target_bboxes, start=1):
            target_regions.append({
                "id": f"R{idx:02d}",
                "bbox": bbox,
                "feather_px": 8.0,
            })

    # Construct high-precision image-edit prompt
    base_name = Path(locked_base["resolved_path"]).name if locked_base.get("resolved_path") else "base_image.png"
    w = base_img_meta.get("width")
    h = base_img_meta.get("height")
    dims_str = f"{w}x{h}" if w and h else "exact original dimensions"

    prompt_lines = [
        "TASK: Surgical local edit on a scientific figure with strict non-target region protection and version continuity.",
        f"LOCKED BASE IMAGE: {base_name} (version_id={locked_base.get('version_id', 'unknown')}, sha256={str(locked_base.get('sha256') or 'unknown')[:16]}, size={dims_str}).",
        "CRITICAL RULE 1 (VERSION LOCK): Start strictly from the locked base image above. Do NOT revert to any earlier version and do NOT drop previously confirmed edits.",
    ]

    if inherited_edits:
        prompt_lines.append("INHERITED CONFIRMED EDITS THAT MUST REMAIN 100% INTACT:")
        for i, ie in enumerate(inherited_edits, start=1):
            prompt_lines.append(f"  {i}. {ie}")

    if reference_assets:
        prompt_lines.append("REFERENCE / REPLACEMENT ASSETS:")
        for ra in reference_assets:
            prompt_lines.append(f"  - {ra.get('name')} ({ra.get('role', 'asset')}, {ra.get('width')}x{ra.get('height')})")

    prompt_lines.append("TARGET MODIFICATIONS (APPLY ONLY THESE):")
    if target_edits:
        for ed in target_edits:
            eid = ed.get("id", "E")
            obj = ed.get("target_object", "")
            loc = ed.get("location_hint", "")
            instr = ed.get("instruction") or ed.get("description") or ""
            prefix = f"  - [{eid}]"
            if obj:
                prefix += f" Target={obj};"
            if loc:
                prefix += f" Location={loc};"
            prompt_lines.append(f"{prefix} {instr}".strip())
    else:
        prompt_lines.append(f"  - Follow exact modification instructions in task.md:\n{task_text.strip()[:1200]}")

    prompt_lines.append("PROTECTED REGIONS & INVARIANTS (ZERO DRIFT ALLOWED):")
    for pr in protected_regions:
        prompt_lines.append(f"  - {pr}")
    prompt_lines.extend([
        f"  - Preserve exact canvas aspect ratio and resolution ({dims_str}), background color ({base_img_meta.get('estimated_bg_hex', 'original')}), framing, margins, and all untouched objects/arrows/labels.",
        "  - Seamless lighting, anti-aliasing, and visual integration at the edited boundary; do NOT hallucinate or fabricate new scientific data, symbols, or experimental details.",
    ])

    prompt_text = "\n".join(prompt_lines) + "\n"

    plan = {
        "case_id": inspect_report.get("case_id"),
        "title": inspect_report.get("title"),
        "scenario": scenario,
        "locked_base": {
            "version_id": locked_base.get("version_id"),
            "path": locked_base.get("resolved_path"),
            "name": base_name,
            "sha256": locked_base.get("sha256"),
            "width": w,
            "height": h,
            "selection_reason": selection_reason,
        },
        "reference_assets": reference_assets,
        "inherited_edits": inherited_edits,
        "target_edits": target_edits,
        "target_regions": target_regions,
        "protected_regions": protected_regions,
        "capability_scope": inspect_report.get("capability_scope"),
        "prompt_preview": prompt_text[:500],
    }
    return plan, prompt_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Build G03 locked edit plan and precision local-edit prompt.")
    parser.add_argument("--input-dir", default="/input", help="Input directory containing task.md.")
    parser.add_argument("--inspect-report", required=True, help="Path to inspect_report.json from inspect_g03.py.")
    parser.add_argument("--edits-json", default=None, help="Optional JSON file with explicit target edits list.")
    parser.add_argument("--base-version", default=None, help="Optional explicit base version ID override.")
    parser.add_argument("--target-bbox", action="append", default=[], help="Optional target bbox x0,y0,x1,y1 (px or 0..1); repeatable.")
    parser.add_argument("--protected-region", action="append", default=[], help="Optional explicit protected region note; repeatable.")
    parser.add_argument("--out", required=True, help="Path to write edit_plan.json.")
    parser.add_argument("--prompt-out", required=True, help="Path to write local_edit_prompt.txt.")
    args = parser.parse_args()

    inspect_report = _load_json_safe(Path(args.inspect_report))
    if not isinstance(inspect_report, dict):
        print("ERROR: invalid inspect_report.json", file=sys.stderr)
        return 1

    edits_override = _load_json_safe(Path(args.edits_json)) if args.edits_json else None
    if isinstance(edits_override, dict) and isinstance(edits_override.get("edits"), list):
        edits_override = edits_override["edits"]

    bboxes = [_parse_bbox_arg(b) for b in args.target_bbox] if args.target_bbox else None
    prot_override = args.protected_region if args.protected_region else None

    plan, prompt_text = build_plan(
        input_dir=Path(args.input_dir),
        inspect_report=inspect_report,
        edits_override=edits_override if isinstance(edits_override, list) else None,
        base_version_override=args.base_version,
        target_bboxes=bboxes,
        protected_regions_override=prot_override,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    prompt_path = Path(args.prompt_out)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt_text, encoding="utf-8")

    print(json.dumps({"status": "OK", "scenario": plan["scenario"], "locked_base": plan["locked_base"], "out": str(out_path), "prompt_out": str(prompt_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
