"""Comprehensive end-to-end tests for G03 Local Edit & Continuous Version Protection skill."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / "skill"
SCRIPTS_DIR = SKILL_DIR / "scripts"
TOOLS_DIR = ROOT / "tools"
PUBLIC_CASE_JSON = (
    ROOT
    / "challenge-0000dcf9"
    / "datasets"
    / "paper2arm-task-challenge-0000dcf9-bf873c32"
    / "1"
    / "resources"
    / "cases"
    / "G03-R02"
    / "case.json"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_scientific_diagram(
    path: Path,
    *,
    obj_color: tuple[int, int, int] = (45, 110, 200),
    second_obj_color: tuple[int, int, int] = (210, 80, 60),
    legend_color: tuple[int, int, int] = (90, 90, 90),
    bg: tuple[int, int, int] = (250, 250, 250),
    size: tuple[int, int] = (320, 220),
) -> Path:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    # Left target object (e.g., catalyst nanoparticle / sphere)
    draw.ellipse([30, 50, 120, 140], fill=obj_color, outline=(25, 25, 25), width=2)
    # Right protected object (e.g., substrate block)
    draw.rectangle([165, 50, 265, 140], fill=second_obj_color, outline=(25, 25, 25), width=2)
    # Bottom-right legend box
    draw.rectangle([210, 160, 305, 205], fill=(240, 240, 240), outline=(60, 60, 60), width=1)
    draw.rectangle([220, 172, 245, 193], fill=legend_color, outline=(20, 20, 20), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_legend_asset(path: Path, color: tuple[int, int, int] = (20, 160, 110)) -> Path:
    img = Image.new("RGB", (95, 45), (242, 246, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 94, 44], outline=(30, 80, 60), width=2)
    draw.ellipse([10, 10, 34, 34], fill=color, outline=(10, 40, 30), width=2)
    draw.line([44, 22, 84, 22], fill=(30, 80, 60), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def test_single_round_color_material_pipeline(tmp_path: Path) -> None:
    inspect_mod = _load_module("inspect_g03", SCRIPTS_DIR / "inspect_g03.py")
    plan_mod = _load_module("build_edit_plan", SCRIPTS_DIR / "build_edit_plan.py")
    comp_mod = _load_module("compose_masked_edit", SCRIPTS_DIR / "compose_masked_edit.py")
    verify_mod = _load_module("verify_and_compare", SCRIPTS_DIR / "verify_and_compare.py")
    write_mod = _load_module("write_g03_outputs", SCRIPTS_DIR / "write_g03_outputs.py")

    inp = tmp_path / "input"
    out = tmp_path / "output"
    work = tmp_path / "work"
    inp.mkdir()
    work.mkdir()

    base_png = _make_scientific_diagram(inp / "current.png", obj_color=(45, 110, 200))
    (inp / "task.md").write_text(
        "# Task\n- 将左侧蓝色球体的颜色修改为深绿色 (#1E8C4A)。\n- 保护右侧红色方块和右下角图例保持原样，不得修改。\n",
        encoding="utf-8",
    )
    (inp / "capability_scope.json").write_text(json.dumps({"allowed": ["local_color_edit"]}), encoding="utf-8")
    (inp / "versions.json").write_text(
        json.dumps({"base_version": "v1", "versions": [{"id": "v1", "path": "/input/current.png", "status": "confirmed"}]}),
        encoding="utf-8",
    )
    case_json_path = inp / "case.json"
    case_json_path.write_text(
        json.dumps({
            "case_id": "G03-T01",
            "title": "单轮局部颜色修改",
            "output_root": str(out),
            "output_contract": {
                "figure": {"type": "path", "required": True, "value": "figure.png"},
                "comparison": {"type": "path", "required": True, "value": "before_after.png"},
                "changes": {"type": "path", "required": True, "value": "changes.md"},
            },
        }),
        encoding="utf-8",
    )

    res_yaml = tmp_path / "resources.yaml"
    res_yaml.write_text("resources:\n  - name: gemini-image-edit\n    type: image_edit\n", encoding="utf-8")

    report = inspect_mod.inspect_case(inp, str(res_yaml))
    assert report["version_lock"]["locked_base"]["version_id"] == "v1"
    assert report["version_lock"]["locked_base"]["sha256"]
    assert len(report["resources"]["image_edit_tools"]) == 1

    target_bbox = [25, 45, 125, 145]
    plan, prompt = plan_mod.build_plan(inp, report, target_bboxes=[target_bbox])
    assert plan["scenario"] == "color_material_edit"
    assert "LOCKED BASE IMAGE" in prompt

    plan_path = work / "edit_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    fig_path = out / "figure.png"
    comp_res = comp_mod.pil_local_edit(
        base_path=base_png,
        out_path=fig_path,
        ops=[{"id": "E01", "action": "recolor", "bbox": target_bbox, "target_color": "#1E8C4A", "feather_px": 2.0}],
    )
    assert comp_res["status"] == "OK"

    before_after = out / "before_after.png"
    vrep = verify_mod.verify_and_compare(
        base_path=base_png,
        edited_path=fig_path,
        target_bboxes=[target_bbox],
        comparison_out=before_after,
        base_label="v1",
        case_id="G03-T01",
    )
    assert vrep["status"] == "PASS"
    assert vrep["metrics"]["target_changed_ratio"] > 0.2
    assert vrep["metrics"]["protected_mae"] == 0.0
    assert vrep["metrics"]["protected_drift_ratio"] == 0.0
    assert before_after.exists() and before_after.stat().st_size > 1000

    vrep_path = work / "verify_report.json"
    vrep_path.write_text(json.dumps(vrep, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = write_mod.write_outputs(
        case_json_path=case_json_path,
        output_dir=out,
        edit_plan_path=plan_path,
        verify_report_path=vrep_path,
        edit_method="pil_local_edit",
    )
    assert summary["status"] == "OK"
    assert (out / "changes.md").exists()
    changes_txt = (out / "changes.md").read_text(encoding="utf-8")
    assert "G03-T01" in changes_txt
    assert report["version_lock"]["locked_base"]["sha256"] in changes_txt

    result_data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result_data == {
        "case_id": "G03-T01",
        "figure": "figure.png",
        "comparison": "before_after.png",
        "changes": "changes.md",
    }


def test_g03_r02_historical_version_legend_replace(tmp_path: Path) -> None:
    """Mirror public G03-R02 case.json schema: designated historical version + reference legend asset."""
    inspect_mod = _load_module("inspect_g03", SCRIPTS_DIR / "inspect_g03.py")
    plan_mod = _load_module("build_edit_plan", SCRIPTS_DIR / "build_edit_plan.py")
    comp_mod = _load_module("compose_masked_edit", SCRIPTS_DIR / "compose_masked_edit.py")
    verify_mod = _load_module("verify_and_compare", SCRIPTS_DIR / "verify_and_compare.py")
    write_mod = _load_module("write_g03_outputs", SCRIPTS_DIR / "write_g03_outputs.py")

    public_case = json.loads(PUBLIC_CASE_JSON.read_text(encoding="utf-8"))
    inp = tmp_path / "input"
    out = tmp_path / "output"
    work = tmp_path / "work"
    inp.mkdir()
    work.mkdir()

    cur_png = _make_scientific_diagram(inp / "current.png", legend_color=(90, 90, 90))
    ref_png = _make_legend_asset(inp / "reference.png", color=(20, 160, 110))
    (inp / "capability_scope.json").write_text(json.dumps({"scope": "local_legend_replace"}), encoding="utf-8")
    (inp / "versions.json").write_text(
        json.dumps({
            "selected_version": "v2_confirmed",
            "versions": [
                {"id": "v1_init", "path": "/input/v1.png", "status": "confirmed", "changes": ["Initial diagram"]},
                {"id": "v2_confirmed", "path": "/input/current.png", "parent": "v1_init", "status": "confirmed", "changes": ["Updated catalyst sphere to steel blue"]},
            ],
            "reference_image": "/input/reference.png",
        }),
        encoding="utf-8",
    )
    (inp / "task.md").write_text(
        "基于指定历史版本 v2_confirmed (/input/current.png)，使用 /input/reference.png 替换右下角图例区域，保持其余所有区域不变。\n",
        encoding="utf-8",
    )

    case_copy = dict(public_case)
    case_copy["output_root"] = str(out)
    case_json_path = inp / "case.json"
    case_json_path.write_text(json.dumps(case_copy, ensure_ascii=False, indent=2), encoding="utf-8")

    report = inspect_mod.inspect_case(inp)
    assert report["case_id"] == "G03-R02"
    assert report["version_lock"]["locked_base"]["version_id"] == "v2_confirmed"
    assert Path(report["version_lock"]["locked_base"]["resolved_path"]).name == "current.png"
    assert "Updated catalyst sphere to steel blue" in report["version_lock"]["inherited_edits"]
    assert any(a["name"] == "reference.png" for a in report["version_lock"]["reference_assets"])

    legend_bbox = [210, 160, 305, 205]
    plan, prompt = plan_mod.build_plan(inp, report, target_bboxes=[legend_bbox])
    assert plan["scenario"] == "asset_legend_replace"
    assert "Updated catalyst sphere to steel blue" in prompt
    assert "reference.png" in prompt

    fig_path = out / "figure.png"
    comp_mod.pil_local_edit(
        base_path=cur_png,
        out_path=fig_path,
        ops=[{"id": "LEG01", "action": "paste_asset", "bbox": legend_bbox, "feather_px": 1.0}],
        default_asset_path=ref_png,
    )

    vrep = verify_mod.verify_and_compare(
        base_path=cur_png,
        edited_path=fig_path,
        target_bboxes=[legend_bbox],
        comparison_out=out / "before_after.png",
        base_label="v2_confirmed",
        case_id="G03-R02",
    )
    assert vrep["status"] == "PASS"
    assert vrep["metrics"]["protected_mae"] == 0.0

    plan_path = work / "edit_plan.json"
    vrep_path = work / "verify_report.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    vrep_path.write_text(json.dumps(vrep, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = write_mod.write_outputs(
        case_json_path=case_json_path,
        output_dir=out,
        edit_plan_path=plan_path,
        verify_report_path=vrep_path,
        edit_method="pil_local_edit",
    )
    assert summary["status"] == "OK"
    result_data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result_data["case_id"] == "G03-R02"
    assert set(result_data.keys()) == {"case_id", "figure", "comparison", "changes"}


def test_multi_round_version_lock_and_inheritance(tmp_path: Path) -> None:
    """Round 3 must lock onto v2 (skipping v1 and rejected v2_bad) and inherit R1+R2 edits."""
    inspect_mod = _load_module("inspect_g03", SCRIPTS_DIR / "inspect_g03.py")
    plan_mod = _load_module("build_edit_plan", SCRIPTS_DIR / "build_edit_plan.py")

    inp = tmp_path / "input"
    inp.mkdir()
    _make_scientific_diagram(inp / "v1.png", obj_color=(45, 110, 200), second_obj_color=(210, 80, 60))
    v2_path = _make_scientific_diagram(inp / "v2.png", obj_color=(20, 150, 90), second_obj_color=(210, 80, 60))
    _make_scientific_diagram(inp / "v2_bad.png", obj_color=(250, 250, 0), second_obj_color=(0, 0, 0))

    (inp / "versions.json").write_text(
        json.dumps({
            "versions": [
                {"id": "v1", "path": "v1.png", "status": "confirmed", "changes": ["Initial baseline figure"]},
                {"id": "v2", "path": "v2.png", "parent": "v1", "status": "confirmed", "changes": ["Round 1: recolored left sphere to emerald green"]},
                {"id": "v2_bad", "path": "v2_bad.png", "parent": "v1", "status": "rejected", "changes": ["Accidental yellow spill"]},
            ]
        }),
        encoding="utf-8",
    )
    (inp / "task.md").write_text(
        "基于 v2 继续进行第 2 轮局部修改：将右侧方块改为紫色，保留第 1 轮已确认的左侧绿色球体。\n",
        encoding="utf-8",
    )

    report = inspect_mod.inspect_case(inp)
    assert report["version_lock"]["locked_base"]["version_id"] == "v2"
    assert Path(report["version_lock"]["locked_base"]["resolved_path"]) == v2_path
    inherited = report["version_lock"]["inherited_edits"]
    assert "Round 1: recolored left sphere to emerald green" in inherited
    assert "Accidental yellow spill" not in inherited

    plan, prompt = plan_mod.build_plan(inp, report)
    assert plan["scenario"] == "multi_round_continuation"
    assert "Round 1: recolored left sphere to emerald green" in prompt
    assert "Accidental yellow spill" not in prompt


def test_protected_drift_interception_and_feather_repair(tmp_path: Path) -> None:
    """Simulate model drift outside target bbox -> FAIL -> compose_masked_edit -> PASS with 0.0 MAE."""
    comp_mod = _load_module("compose_masked_edit", SCRIPTS_DIR / "compose_masked_edit.py")
    verify_mod = _load_module("verify_and_compare", SCRIPTS_DIR / "verify_and_compare.py")

    base_png = _make_scientific_diagram(tmp_path / "base.png", obj_color=(45, 110, 200))
    # Simulate an AI model edit that recolored the target sphere AND shifted the whole background/right box
    drifted_png = _make_scientific_diagram(
        tmp_path / "raw_model_edit.png",
        obj_color=(220, 140, 20),
        second_obj_color=(180, 100, 90),  # unintended drift!
        bg=(230, 235, 245),               # unintended global tint!
    )
    target_bbox = [25, 45, 125, 145]
    protect_bbox = [160, 45, 270, 145]

    # Step A: verify_and_compare MUST intercept the drift
    v_fail = verify_mod.verify_and_compare(
        base_path=base_png,
        edited_path=drifted_png,
        target_bboxes=[target_bbox],
        comparison_out=tmp_path / "before_after_fail.png",
    )
    assert v_fail["status"] == "FAIL"
    assert any("protected_region_drift_detected" in iss for iss in v_fail["issues"])
    assert v_fail["metrics"]["protected_mae"] > 5.0

    # Step B: Repair with compose_masked_edit.py (feather_composite + protect_bbox)
    repaired_png = tmp_path / "figure_repaired.png"
    comp_res = comp_mod.feather_composite(
        base_path=base_png,
        edited_path=drifted_png,
        out_path=repaired_png,
        bboxes=[target_bbox],
        polygons=[],
        feather_px=6.0,
        protect_bboxes=[protect_bbox],
    )
    assert comp_res["status"] == "OK"
    assert comp_res["locked_protected_ratio"] > 0.7

    # Step C: Re-verify -> PASS with 0.0 protected MAE & 0.0 drift
    v_pass = verify_mod.verify_and_compare(
        base_path=base_png,
        edited_path=repaired_png,
        target_bboxes=[target_bbox],
        comparison_out=tmp_path / "before_after_pass.png",
    )
    assert v_pass["status"] == "PASS"
    assert v_pass["metrics"]["target_changed_ratio"] > 0.3
    assert v_pass["metrics"]["protected_mae"] == 0.0
    assert v_pass["metrics"]["protected_drift_ratio"] == 0.0
    assert v_pass["metrics"]["protected_ssim_like"] > 0.999


def test_missing_required_output_blocked(tmp_path: Path) -> None:
    """write_g03_outputs.py must raise FileNotFoundError when required figure/comparison is missing."""
    write_mod = _load_module("write_g03_outputs", SCRIPTS_DIR / "write_g03_outputs.py")
    out = tmp_path / "output"
    case_json = tmp_path / "case.json"
    case_json.write_text(
        json.dumps({
            "case_id": "G03-MISS",
            "output_root": str(out),
            "output_contract": {
                "figure": {"type": "path", "required": True, "value": "figure.png"},
                "comparison": {"type": "path", "required": True, "value": "before_after.png"},
                "changes": {"type": "path", "required": True, "value": "changes.md"},
            },
        }),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="figure"):
        write_mod.write_outputs(case_json_path=case_json, output_dir=out)


def test_no_cv2_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 5 scripts must import cleanly even when cv2 is explicitly blocked."""
    monkeypatch.setitem(sys.modules, "cv2", None)
    for script_name in (
        "inspect_g03.py",
        "build_edit_plan.py",
        "compose_masked_edit.py",
        "verify_and_compare.py",
        "write_g03_outputs.py",
    ):
        mod = _load_module(f"nocv2_{script_name[:-3]}", SCRIPTS_DIR / script_name)
        assert mod is not None


def test_pack_check_passes() -> None:
    pack_mod = _load_module("pack_check", TOOLS_DIR / "pack_check.py")
    ok, report = pack_mod.check_skill_dir(SKILL_DIR)
    assert ok, f"pack_check failed: {report['errors']}"
    assert report["file_count"] <= 50
    assert report["total_bytes"] <= 2 * 1024 * 1024
