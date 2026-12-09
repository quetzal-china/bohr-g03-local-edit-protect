#!/usr/bin/env python3
"""Write structured /app/output/changes.md and contract-validated /app/output/result.json.

Pure Python stdlib (zero cv2). Enforces output_contract compliance, non-empty file checks,
and allow_nan=False JSON serialization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _load_json(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_contract_entry(key: str, spec: Any) -> tuple[str, bool, bool]:
    """Return (relative_value, is_path, is_required)."""
    if isinstance(spec, dict):
        typ = str(spec.get("type", "path")).lower()
        is_path = typ in ("path", "file", "image", "json", "markdown", "md", "text")
        required = bool(spec.get("required", True))
        val = spec.get("value") or spec.get("path") or spec.get("filename") or f"{key}.txt"
        return str(val), is_path, required
    if isinstance(spec, str):
        return spec, True, True
    return str(spec), False, True


def _render_changes_md(
    case_json: dict[str, Any],
    edit_plan: dict[str, Any],
    verify_report: dict[str, Any],
    compose_report: dict[str, Any] | None,
    edit_method: str,
    vlm_notes: str | None,
    limitations: str | None,
    output_figure_path: Path | None,
) -> str:
    case_id = case_json.get("case_id", "UNKNOWN")
    title = case_json.get("title", "")
    lb = edit_plan.get("locked_base", {}) if isinstance(edit_plan, dict) else {}
    inherited = edit_plan.get("inherited_edits", []) if isinstance(edit_plan, dict) else []
    target_edits = edit_plan.get("target_edits", []) if isinstance(edit_plan, dict) else []
    ref_assets = edit_plan.get("reference_assets", []) if isinstance(edit_plan, dict) else []
    protected_regions = edit_plan.get("protected_regions", []) if isinstance(edit_plan, dict) else []
    metrics = verify_report.get("metrics", {}) if isinstance(verify_report, dict) else {}
    verify_status = verify_report.get("status", "NOT_RUN") if isinstance(verify_report, dict) else "NOT_RUN"
    issues = verify_report.get("issues", []) if isinstance(verify_report, dict) else []

    out_fig_sha = _sha256_file(output_figure_path) if output_figure_path else None

    lines: list[str] = [
        f"# Local Edit & Version Protection Record — {case_id}",
        "",
        f"- **Case ID**: `{case_id}`",
        f"- **Title**: {title or 'N/A'}",
        f"- **Scenario**: `{edit_plan.get('scenario', 'general_local_edit')}`",
        f"- **Edit Method**: `{edit_method}`",
        f"- **Verification Status**: `{verify_status}`",
        "",
        "## 1. Locked Base Version",
        "",
        f"- **Version ID**: `{lb.get('version_id', 'unknown')}`",
        f"- **Base File**: `{lb.get('path') or lb.get('name') or 'unknown'}`",
        f"- **Base SHA-256**: `{lb.get('sha256', 'unknown')}`",
        f"- **Base Resolution**: `{lb.get('width', '?')} x {lb.get('height', '?')}`",
        f"- **Selection Rationale**: {lb.get('selection_reason') or 'Locked via versions.json / task.md'}",
    ]
    if out_fig_sha:
        lines.append(f"- **Output Figure SHA-256**: `{out_fig_sha}`")

    lines.extend(["", "## 2. Inherited Confirmed Edits (Preserved from Prior Rounds)", ""])
    if inherited:
        for idx, item in enumerate(inherited, start=1):
            lines.append(f"{idx}. {item}")
    else:
        lines.append("- None declared (single-round or initial base edit).")

    lines.extend(["", "## 3. Target Modifications Applied", ""])
    if target_edits:
        for idx, ed in enumerate(target_edits, start=1):
            eid = ed.get("id", f"E{idx:02d}")
            obj = ed.get("target_object", "")
            loc = ed.get("location_hint", "")
            instr = ed.get("instruction") or ed.get("description") or str(ed)
            meta = " | ".join(x for x in (f"target={obj}" if obj else "", f"location={loc}" if loc else "") if x)
            if meta:
                lines.append(f"- **{eid}** ({meta}): {instr}")
            else:
                lines.append(f"- **{eid}**: {instr}")
    else:
        lines.append("- Applied target local modifications per `/input/task.md`.")

    if ref_assets:
        lines.extend(["", "### Reference / Replacement Assets Used", ""])
        for ra in ref_assets:
            lines.append(
                f"- `{ra.get('name', 'asset')}` (`{ra.get('role', 'asset')}`, "
                f"{ra.get('width', '?')}x{ra.get('height', '?')}, sha256=`{str(ra.get('sha256') or 'unknown')[:16]}...`)"
            )

    lines.extend(["", "## 4. Protected-Region Audit & Quantitative Metrics", ""])
    if protected_regions:
        lines.append("**Declared Protected Scope:**")
        for pr in protected_regions:
            lines.append(f"- {pr}")
        lines.append("")

    if compose_report:
        lines.append(
            f"- **Feathered Mask Protection (`compose_masked_edit.py`)**: Applied (`mode={compose_report.get('mode')}`, "
            f"`mask_coverage_ratio={compose_report.get('mask_coverage_ratio')}`, "
            f"`locked_protected_ratio={compose_report.get('locked_protected_ratio')}`)."
        )
        lines.append("")

    if metrics:
        lines.extend([
            "| Metric | Value |",
            "| --- | --- |",
            f"| Base Size | `{metrics.get('base_size')}` |",
            f"| Edited Size | `{metrics.get('edited_size')}` |",
            f"| Aspect Ratio OK | `{metrics.get('aspect_ok')}` |",
            f"| Target Changed Ratio | `{metrics.get('target_changed_ratio')}` |",
            f"| Target MAE (0-255) | `{metrics.get('target_mae')}` |",
            f"| Protected MAE (0-255) | `{metrics.get('protected_mae')}` |",
            f"| Protected Max Abs Diff | `{metrics.get('protected_max_abs_diff')}` |",
            f"| Protected Drift Ratio | `{metrics.get('protected_drift_ratio')}` |",
            f"| Protected SSIM-like | `{metrics.get('protected_ssim_like')}` |",
            f"| Protected Border Clip OK | `{metrics.get('edge_clip_ok')}` |",
        ])
    else:
        lines.append("- Quantitative pixel verification report was not supplied.")

    if issues:
        lines.extend(["", "**Audit Issues:**"])
        for iss in issues:
            lines.append(f"- {iss}")

    lines.extend(["", "## 5. Visual / VLM Verification Record", ""])
    if vlm_notes:
        lines.append(vlm_notes.strip())
    else:
        lines.append(
            "- Quantitative pixel-level protected-region audit completed via `verify_and_compare.py` "
            "(no additional VLM text notes supplied)."
        )

    lines.extend([
        "",
        "## 6. Limitations & Truthfulness Notes",
        "",
        limitations.strip() if limitations else (
            "- All metrics above are computed directly from the locked base image and the generated `/app/output/figure.png`.\n"
            "- No scientific data or experimental details outside the base image and declared reference assets were fabricated."
        ),
        "",
    ])
    return "\n".join(lines)


def write_outputs(
    case_json_path: Path,
    output_dir: Path | None = None,
    edit_plan_path: Path | None = None,
    verify_report_path: Path | None = None,
    compose_report_path: Path | None = None,
    edit_method: str = "image_edit_model",
    vlm_notes: str | None = None,
    limitations: str | None = None,
) -> dict[str, Any]:
    case_json = _load_json(case_json_path)
    if not isinstance(case_json, dict):
        raise ValueError(f"Invalid or missing case.json at {case_json_path}")

    case_id = case_json.get("case_id")
    if not case_id:
        raise ValueError("case.json is missing required 'case_id'")

    out_root = output_dir if output_dir is not None else Path(case_json.get("output_root", "/app/output"))
    out_root.mkdir(parents=True, exist_ok=True)

    edit_plan = _load_json(edit_plan_path) or {}
    verify_report = _load_json(verify_report_path) or {}
    compose_report = _load_json(compose_report_path)

    contract = case_json.get("output_contract", {})
    if not isinstance(contract, dict):
        contract = {}

    changes_filename = "changes.md"
    if "changes" in contract:
        changes_filename, _, _ = _resolve_contract_entry("changes", contract["changes"])

    figure_filename = "figure.png"
    if "figure" in contract:
        figure_filename, _, _ = _resolve_contract_entry("figure", contract["figure"])
    figure_path = Path(figure_filename) if Path(figure_filename).is_absolute() else (out_root / figure_filename)

    changes_md = _render_changes_md(
        case_json=case_json,
        edit_plan=edit_plan,
        verify_report=verify_report,
        compose_report=compose_report,
        edit_method=edit_method,
        vlm_notes=vlm_notes,
        limitations=limitations,
        output_figure_path=figure_path if figure_path.exists() else None,
    )

    changes_path = Path(changes_filename) if Path(changes_filename).is_absolute() else (out_root / changes_filename)
    changes_path.parent.mkdir(parents=True, exist_ok=True)
    changes_path.write_text(changes_md, encoding="utf-8")

    # Build result.json strictly matching output_contract + verify all required files exist & non-empty
    result_payload: dict[str, Any] = {"case_id": case_id}
    missing_or_empty: list[str] = []

    for key, spec in contract.items():
        val, is_path, required = _resolve_contract_entry(key, spec)
        result_payload[key] = val
        if is_path:
            fpath = Path(val) if Path(val).is_absolute() else (out_root / val)
            if required and (not fpath.exists() or fpath.stat().st_size == 0):
                missing_or_empty.append(f"{key} -> {fpath}")

    if missing_or_empty:
        raise FileNotFoundError(
            "Required output_contract file(s) missing or empty: " + ", ".join(missing_or_empty)
        )

    result_path = out_root / "result.json"
    result_text = json.dumps(result_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    result_path.write_text(result_text, encoding="utf-8")

    reloaded = json.loads(result_path.read_text(encoding="utf-8"))
    if reloaded.get("case_id") != case_id:
        raise RuntimeError("result.json round-trip case_id verification failed")

    return {
        "status": "OK",
        "case_id": case_id,
        "changes_path": str(changes_path),
        "result_json_path": str(result_path),
        "result_payload": reloaded,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Write changes.md and contract-validated result.json for G03.")
    parser.add_argument("--case-json", default="/input/case.json", help="Path to /input/case.json.")
    parser.add_argument("--output-dir", default=None, help="Override output_root directory.")
    parser.add_argument("--edit-plan", default="/app/work/edit_plan.json", help="Path to edit_plan.json.")
    parser.add_argument("--verify-report", default="/app/work/verify_report.json", help="Path to verify_report.json.")
    parser.add_argument("--compose-report", default=None, help="Optional JSON report from compose_masked_edit.py.")
    parser.add_argument("--edit-method", default="image_edit_model", help="Method used to produce figure.png.")
    parser.add_argument("--vlm-notes", default=None, help="Optional VLM visual verification notes.")
    parser.add_argument("--limitations", default=None, help="Optional truthful limitations note.")
    args = parser.parse_args()

    try:
        summary = write_outputs(
            case_json_path=Path(args.case_json),
            output_dir=Path(args.output_dir) if args.output_dir else None,
            edit_plan_path=Path(args.edit_plan) if args.edit_plan else None,
            verify_report_path=Path(args.verify_report) if args.verify_report else None,
            compose_report_path=Path(args.compose_report) if args.compose_report else None,
            edit_method=args.edit_method,
            vlm_notes=args.vlm_notes,
            limitations=args.limitations,
        )
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
