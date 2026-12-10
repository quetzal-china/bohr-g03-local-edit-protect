#!/usr/bin/env python3
"""One-command live roadshow CLI demo for Bohr G03 (Local Edit & Version Protection).

Demonstrates the complete 5-step closed loop using G03's actual `skill/scripts/` modules
(Python stdlib + PIL + numpy + scipy, ZERO `cv2`):
  1. Synthetic scientific catalysis mechanism figure generation (v0, 640x400 PNG)
  2. Round 1 (v0 -> v1): SHA-256 base lock + local catalyst sphere recolor + 0.000 drift PASS
  3. Round 2 (v1 -> v2): Multi-round inheritance (skips rejected branch `v1_rejected`) +
     legend replacement with `reference.png` + 0.000 drift PASS preserving Round 1 edits
  4. Security & Integrity Interception:
     - Unauthorized out-of-ROI mutation (global tint + 20x20 local patch) -> FAIL intercepted
     - Wrong base image SHA-256 tamper -> FAIL intercepted (`base_sha256_mismatch`)
  5. Mandatory Auto Zero-Drift Repair (`feather_composite` + `--protect-bbox`) -> PASS (0.000 MAE)
     + full Harbor contract emission (`figure.png`, `before_after.png`, `changes.md`, `result.json`)

Usage:
    PYTHONDONTWRITEBYTECODE=1 python examples/roadshow_demo.py
    PYTHONDONTWRITEBYTECODE=1 python examples/roadshow_demo.py --out-dir ./demo_out
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skill" / "scripts"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"g03_demo_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load G03 script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _make_catalysis_diagram(
    path: Path,
    *,
    catalyst_color: tuple[int, int, int] = (45, 110, 200),
    support_color: tuple[int, int, int] = (205, 82, 62),
    legend_swatch: tuple[int, int, int] = (95, 105, 120),
    bg_color: tuple[int, int, int] = (248, 250, 252),
    tamper_patch: bool = False,
) -> Path:
    """Render a clean 640x400 synthetic heterogeneous catalysis schematic PNG."""
    w, h = 640, 400
    img = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(img)

    # Outer panel frame & header band (protected scientific layout)
    draw.rectangle([12, 12, w - 13, h - 13], outline=(203, 213, 225), width=2)
    draw.rectangle([24, 22, w - 25, 58], fill=(238, 242, 247), outline=(148, 163, 184), width=1)
    draw.text((38, 34), "Fig. 3 | CO2 Electroreduction Pathway (Protected Layout)", fill=(15, 23, 42))

    # Left Target ROI-1: Catalyst Nanoparticle Sphere [48, 96, 216, 264]
    draw.ellipse([58, 106, 206, 254], fill=catalyst_color, outline=(20, 30, 48), width=3)
    draw.ellipse([86, 128, 126, 166], fill=(
        min(255, catalyst_color[0] + 55),
        min(255, catalyst_color[1] + 55),
        min(255, catalyst_color[2] + 55),
    ))

    # Middle Reaction Arrow (protected)
    draw.line([(228, 180), (348, 180)], fill=(51, 65, 85), width=4)
    draw.polygon([(354, 180), (336, 170), (336, 190)], fill=(51, 65, 85))
    draw.text((246, 152), "e- / H+ transfer", fill=(51, 65, 85))

    # Right Protected Object: Oxide Support Substrate [370, 96, 592, 256]
    draw.rectangle([376, 102, 586, 250], fill=support_color, outline=(30, 20, 20), width=3)
    draw.line([(392, 146), (570, 146)], fill=(248, 226, 220), width=2)
    draw.line([(392, 196), (570, 196)], fill=(248, 226, 220), width=2)
    draw.text((410, 262), "Protected CeO2 Support", fill=(51, 65, 85))

    if tamper_patch:
        # Simulate unauthorized out-of-ROI 20x20 mutation inside protected support block
        draw.rectangle([470, 160, 490, 180], fill=(15, 15, 25))

    # Bottom-left Scale Bar (protected)
    draw.line([(48, 340), (148, 340)], fill=(15, 23, 42), width=4)
    draw.text((66, 350), "Scale: 5 nm", fill=(51, 65, 85))

    # Bottom-right Target ROI-2: Legend Card [416, 294, 608, 372]
    draw.rectangle([420, 298, 604, 368], fill=(241, 245, 249), outline=(71, 85, 105), width=2)
    draw.rectangle([436, 318, 468, 348], fill=legend_swatch, outline=(30, 41, 59), width=1)
    draw.text((480, 326), "Legacy Legend", fill=(30, 41, 59))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_replacement_legend_asset(path: Path) -> Path:
    """Create a crisp 192x78 replacement legend PNG (`reference.png`)."""
    img = Image.new("RGB", (192, 78), (236, 253, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, 189, 75], outline=(16, 128, 92), width=3)
    draw.ellipse([18, 20, 56, 58], fill=(16, 150, 105), outline=(6, 78, 59), width=2)
    draw.line([(72, 30), (170, 30)], fill=(6, 95, 70), width=3)
    draw.text((72, 42), "Ref: Cu-Active", fill=(6, 78, 59))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _fmt_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    lines = [sep, hdr, sep]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    return "\n".join(lines)


def run_demo(workspace: Path) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Load all 5 actual G03 skill scripts (verifying zero cv2 requirement)
    inspect_mod = _load_script("inspect_g03")
    plan_mod = _load_script("build_edit_plan")
    comp_mod = _load_script("compose_masked_edit")
    verify_mod = _load_script("verify_and_compare")
    write_mod = _load_script("write_g03_outputs")

    roi_sphere = [48, 96, 216, 264]
    roi_legend = [416, 294, 608, 372]
    protect_support = [370, 96, 592, 260]

    # ------------------------------------------------------------------
    # Round 1 (v0 -> v1): Lock v0 SHA-256 & recolor catalyst sphere only
    # ------------------------------------------------------------------
    r1_in = workspace / "round1" / "input"
    r1_work = workspace / "round1" / "work"
    r1_out = workspace / "round1" / "output"
    r1_in.mkdir(parents=True, exist_ok=True)
    r1_work.mkdir(parents=True, exist_ok=True)

    v0_png = _make_catalysis_diagram(r1_in / "v0.png", catalyst_color=(45, 110, 200))
    (r1_in / "versions.json").write_text(
        json.dumps(
            {
                "base_version": "v0",
                "versions": [
                    {
                        "id": "v0",
                        "path": "v0.png",
                        "status": "confirmed",
                        "changes": ["Initial baseline catalysis schematic"],
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (r1_in / "task.md").write_text(
        "Round 1: Recolor left catalyst nanoparticle sphere to emerald green (#1E8C4A); "
        "strictly protect CeO2 oxide support, arrow, scale bar, and legend.\n",
        encoding="utf-8",
    )
    (r1_in / "capability_scope.json").write_text(
        json.dumps({"allowed": ["local_color_edit", "asset_legend_replace"]}), encoding="utf-8"
    )
    r1_case = r1_in / "case.json"
    r1_case.write_text(
        json.dumps(
            {
                "case_id": "G03-DEMO-R1",
                "title": "Round 1 Local Catalyst Recolor",
                "output_root": str(r1_out),
                "output_contract": {
                    "figure": {"type": "path", "required": True, "value": "figure.png"},
                    "comparison": {"type": "path", "required": True, "value": "before_after.png"},
                    "changes": {"type": "path", "required": True, "value": "changes.md"},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r1_inspect = inspect_mod.inspect_case(r1_in)
    r1_plan, _ = plan_mod.build_plan(r1_in, r1_inspect, target_bboxes=[roi_sphere])
    r1_plan_path = r1_work / "edit_plan.json"
    r1_plan_path.write_text(json.dumps(r1_plan, ensure_ascii=False, indent=2), encoding="utf-8")

    v1_png = r1_out / "figure.png"
    comp_mod.pil_local_edit(
        base_path=v0_png,
        out_path=v1_png,
        ops=[{"id": "E01", "action": "recolor", "bbox": roi_sphere, "target_color": "#1E8C4A", "feather_px": 2.0}],
    )
    r1_verify = verify_mod.verify_and_compare(
        base_path=v0_png,
        edited_path=v1_png,
        target_bboxes=[roi_sphere],
        protect_bboxes=[protect_support],
        comparison_out=r1_out / "before_after.png",
        base_label="v0",
        case_id="G03-DEMO-R1",
        expected_base_sha256=r1_inspect["version_lock"]["locked_base"]["sha256"],
    )
    assert r1_verify["status"] == "PASS", f"Round 1 unexpectedly failed: {r1_verify['issues']}"
    r1_vrep_path = r1_work / "verify_report.json"
    r1_vrep_path.write_text(json.dumps(r1_verify, ensure_ascii=False, indent=2), encoding="utf-8")
    r1_write = write_mod.write_outputs(
        case_json_path=r1_case,
        output_dir=r1_out,
        edit_plan_path=r1_plan_path,
        verify_report_path=r1_vrep_path,
        edit_method="pil_local_edit",
    )
    assert r1_write["status"] == "OK"

    # ------------------------------------------------------------------
    # Round 2 (v1 -> v2): Skip rejected `v1_rejected`, lock v1, inherit R1,
    # replace bottom-right legend card via reference.png
    # ------------------------------------------------------------------
    r2_in = workspace / "round2" / "input"
    r2_work = workspace / "round2" / "work"
    r2_out = workspace / "round2" / "output"
    r2_in.mkdir(parents=True, exist_ok=True)
    r2_work.mkdir(parents=True, exist_ok=True)

    (r2_in / "v0.png").write_bytes(v0_png.read_bytes())
    v1_locked_path = r2_in / "v1.png"
    v1_locked_path.write_bytes(v1_png.read_bytes())
    _make_catalysis_diagram(r2_in / "v1_rejected.png", catalyst_color=(240, 220, 20), support_color=(40, 40, 40))
    ref_legend = _make_replacement_legend_asset(r2_in / "reference.png")

    (r2_in / "versions.json").write_text(
        json.dumps(
            {
                "selected_version": "v1",
                "reference_image": "reference.png",
                "versions": [
                    {"id": "v0", "path": "v0.png", "status": "confirmed", "changes": ["Initial baseline schematic"]},
                    {
                        "id": "v1",
                        "path": "v1.png",
                        "parent": "v0",
                        "status": "confirmed",
                        "changes": ["Round 1: recolored catalyst sphere to emerald green (#1E8C4A)"],
                    },
                    {
                        "id": "v1_rejected",
                        "path": "v1_rejected.png",
                        "parent": "v0",
                        "status": "rejected",
                        "changes": ["Rejected noisy draft with corrupted support color"],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (r2_in / "task.md").write_text(
        "Round 2: Based on confirmed `v1`, replace bottom-right legend card using `reference.png`; "
        "preserve Round 1 emerald catalyst sphere and CeO2 support 100% intact.\n",
        encoding="utf-8",
    )
    r2_case = r2_in / "case.json"
    r2_case.write_text(
        json.dumps(
            {
                "case_id": "G03-DEMO-R2",
                "title": "Round 2 Multi-Round Legend Replace",
                "output_root": str(r2_out),
                "output_contract": {
                    "figure": {"type": "path", "required": True, "value": "figure.png"},
                    "comparison": {"type": "path", "required": True, "value": "before_after.png"},
                    "changes": {"type": "path", "required": True, "value": "changes.md"},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r2_inspect = inspect_mod.inspect_case(r2_in)
    assert r2_inspect["version_lock"]["locked_base"]["version_id"] == "v1"
    r2_plan, _ = plan_mod.build_plan(r2_in, r2_inspect, target_bboxes=[roi_legend])
    r2_plan_path = r2_work / "edit_plan.json"
    r2_plan_path.write_text(json.dumps(r2_plan, ensure_ascii=False, indent=2), encoding="utf-8")

    v2_png = r2_out / "figure.png"
    comp_mod.pil_local_edit(
        base_path=v1_locked_path,
        out_path=v2_png,
        ops=[{"id": "LEG01", "action": "paste_asset", "bbox": roi_legend, "feather_px": 1.0}],
        default_asset_path=ref_legend,
    )
    r2_verify = verify_mod.verify_and_compare(
        base_path=v1_locked_path,
        edited_path=v2_png,
        target_bboxes=[roi_legend],
        protect_bboxes=[roi_sphere, protect_support],
        comparison_out=r2_out / "before_after.png",
        base_label="v1 (confirmed)",
        case_id="G03-DEMO-R2",
        expected_base_sha256=r2_inspect["version_lock"]["locked_base"]["sha256"],
    )
    assert r2_verify["status"] == "PASS", f"Round 2 unexpectedly failed: {r2_verify['issues']}"
    r2_vrep_path = r2_work / "verify_report.json"
    r2_vrep_path.write_text(json.dumps(r2_verify, ensure_ascii=False, indent=2), encoding="utf-8")
    r2_write = write_mod.write_outputs(
        case_json_path=r2_case,
        output_dir=r2_out,
        edit_plan_path=r2_plan_path,
        verify_report_path=r2_vrep_path,
        edit_method="pil_local_edit",
    )
    assert r2_write["status"] == "OK"

    # ------------------------------------------------------------------
    # Guardrail 1: Catch unauthorized out-of-ROI drift & local tamper
    # ------------------------------------------------------------------
    raw_drifted = r2_work / "raw_model_edit_drifted.png"
    # Simulate diffusion model: edits target legend correctly, BUT tints background & mutates support patch
    _make_catalysis_diagram(
        raw_drifted,
        catalyst_color=(30, 140, 74),
        support_color=(196, 86, 68),
        bg_color=(244, 246, 250),
        tamper_patch=True,
    )
    # Paste the reference legend onto the drifted candidate so target ROI is genuinely edited
    comp_mod.pil_local_edit(
        base_path=raw_drifted,
        out_path=raw_drifted,
        ops=[{"id": "SIM_MODEL", "action": "paste_asset", "bbox": roi_legend, "feather_px": 1.0}],
        default_asset_path=ref_legend,
    )
    drift_verify = verify_mod.verify_and_compare(
        base_path=v1_locked_path,
        edited_path=raw_drifted,
        target_bboxes=[roi_legend],
        protect_bboxes=[roi_sphere, protect_support],
        expected_base_sha256=r2_inspect["version_lock"]["locked_base"]["sha256"],
    )
    assert drift_verify["status"] == "FAIL", "Drift check must intercept out-of-ROI mutation!"

    # ------------------------------------------------------------------
    # Guardrail 2: Catch wrong base image SHA-256 mismatch
    # ------------------------------------------------------------------
    sha_tamper_verify = verify_mod.verify_and_compare(
        base_path=v0_png,  # wrong historical base!
        edited_path=v2_png,
        target_bboxes=[roi_legend],
        expected_base_sha256=r2_inspect["version_lock"]["locked_base"]["sha256"],
    )
    assert sha_tamper_verify["status"] == "FAIL"
    assert sha_tamper_verify["metrics"]["base_sha256_match"] is False

    # ------------------------------------------------------------------
    # Guardrail 3: Auto Zero-Drift Feather Repair -> PASS (0.000 MAE)
    # ------------------------------------------------------------------
    repaired_png = r2_work / "figure_auto_repaired.png"
    comp_rep = comp_mod.feather_composite(
        base_path=v1_locked_path,
        edited_path=raw_drifted,
        out_path=repaired_png,
        bboxes=[roi_legend],
        polygons=[],
        feather_px=4.0,
        protect_bboxes=[roi_sphere, protect_support],
    )
    assert comp_rep["status"] == "OK"
    repaired_verify = verify_mod.verify_and_compare(
        base_path=v1_locked_path,
        edited_path=repaired_png,
        target_bboxes=[roi_legend],
        protect_bboxes=[roi_sphere, protect_support],
        comparison_out=r2_work / "before_after_repaired.png",
        base_label="v1 (repaired)",
        case_id="G03-DEMO-REPAIR",
        expected_base_sha256=r2_inspect["version_lock"]["locked_base"]["sha256"],
    )
    assert repaired_verify["status"] == "PASS"
    assert repaired_verify["metrics"]["protected_mae"] == 0.0
    assert repaired_verify["metrics"]["protected_drift_ratio"] == 0.0
    assert repaired_verify["metrics"]["protected_local_peak_mae"] == 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    rows = [
        [
            "Round 1 (v0 -> v1)",
            f"v0 ({_sha256_short(v0_png)})",
            f"{r1_verify['metrics']['target_changed_ratio']*100:.1f}%",
            f"{r1_verify['metrics']['protected_mae']:.3f}",
            f"{r1_verify['metrics']['protected_local_peak_mae']:.2f}",
            f"{r1_verify['metrics']['protected_ssim_like']:.4f}",
            "PASS (Zero Drift)",
        ],
        [
            "Round 2 (v1 -> v2)",
            f"v1 ({_sha256_short(v1_locked_path)})",
            f"{r2_verify['metrics']['target_changed_ratio']*100:.1f}%",
            f"{r2_verify['metrics']['protected_mae']:.3f}",
            f"{r2_verify['metrics']['protected_local_peak_mae']:.2f}",
            f"{r2_verify['metrics']['protected_ssim_like']:.4f}",
            "PASS (Inherited R1)",
        ],
        [
            "Attack: Out-of-ROI Drift",
            f"v1 ({_sha256_short(v1_locked_path)})",
            f"{drift_verify['metrics']['target_changed_ratio']*100:.1f}%",
            f"{drift_verify['metrics']['protected_mae']:.3f}",
            f"{drift_verify['metrics']['protected_local_peak_mae']:.2f}",
            f"{drift_verify['metrics']['protected_ssim_like']:.4f}",
            "FAIL (Blocked!)",
        ],
        [
            "Attack: Base SHA Tamper",
            f"v0 != v1 lock",
            f"{sha_tamper_verify['metrics']['target_changed_ratio']*100:.1f}%",
            f"{sha_tamper_verify['metrics']['protected_mae']:.3f}",
            f"{sha_tamper_verify['metrics']['protected_local_peak_mae']:.2f}",
            f"{sha_tamper_verify['metrics']['protected_ssim_like']:.4f}",
            "FAIL (SHA Mismatch)",
        ],
        [
            "Auto Feather Repair",
            f"v1 ({_sha256_short(v1_locked_path)})",
            f"{repaired_verify['metrics']['target_changed_ratio']*100:.1f}%",
            f"{repaired_verify['metrics']['protected_mae']:.3f}",
            f"{repaired_verify['metrics']['protected_local_peak_mae']:.2f}",
            f"{repaired_verify['metrics']['protected_ssim_like']:.4f}",
            "PASS (Bit-Exact)",
        ],
    ]

    print("=" * 102)
    print(" BOHR G03 ROADSHOW DEMO | Scientific Figure Local Edit & Continuous Version Protection (Zero cv2)")
    print("=" * 102)
    print(f" Version Chain   : v0 -> v1 (confirmed) -> v2 | Skipped rejected branch: v1_rejected")
    print(f" Inherited Edits : {r2_inspect['version_lock']['inherited_edits']}")
    print(f" Protected Lock  : ROI-1 sphere={roi_sphere} | ROI-2 legend={roi_legend} | Protect={protect_support}")
    print()
    print(
        _fmt_table(
            ["Stage", "Base Lock (SHA)", "ROI Delta", "Prot MAE", "Peak 16x16", "SSIM-like", "Gate Verdict"],
            rows,
        )
    )
    print()
    print(" Contract Deliverables (Round 2):")
    for fname in ("figure.png", "before_after.png", "changes.md", "result.json"):
        fpath = r2_out / fname
        print(f"   - {fname:<18} {fpath.stat().st_size:>8,} bytes  [OK]")
    print(f"\n Total closed-loop runtime: {elapsed_ms:.1f} ms | cv2 imported: {'cv2' in sys.modules}")
    print("=" * 102)

    return {
        "elapsed_ms": round(elapsed_ms, 2),
        "r1_status": r1_verify["status"],
        "r2_status": r2_verify["status"],
        "drift_blocked": drift_verify["status"] == "FAIL",
        "sha_blocked": sha_tamper_verify["status"] == "FAIL",
        "repaired_status": repaired_verify["status"],
        "repaired_protected_mae": repaired_verify["metrics"]["protected_mae"],
    }


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Run the Bohr G03 interactive roadshow demo.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to persist demo artifacts (defaults to an ephemeral temp directory).",
    )
    args = parser.parse_args(argv)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        run_demo(args.out_dir.resolve())
        print(f" Artifacts saved to: {args.out_dir.resolve()}")
    else:
        with tempfile.TemporaryDirectory(prefix="bohr_g03_demo_") as tmp:
            run_demo(Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
