---
name: scientific-figure-local-edit-protect
description: >-
  Perform surgical local edits (color, material, shape, legend/asset replacement)
  on scientific figures with strict base-version locking, multi-round edit
  inheritance, and zero-drift protected-region pixel verification. Produces
  figure.png, before_after.png, changes.md, and result.json.
---

# Scientific Figure Local Edit & Version Protection (G03)

This skill guides an AI agent through a deterministic 5-step closed loop for surgical local edits on scientific figures while locking the exact base version, preserving all prior-round confirmed edits, and guaranteeing zero unintended drift in protected regions.

All helper scripts live under `/skills/weekly-skill/scripts/` (or `./scripts/` relative to this file) and rely strictly on Python stdlib + `PIL + numpy + scipy` (**zero `cv2`**).

## Mandatory Step 0 — Read All Inputs & Environment Resources First

Before calling any model or editing any file, read:
1. `/input/task.md` — target object/region to modify, requested visual change, protected regions, and any explicit version instruction.
2. `/input/case.json` — `case_id`, `input_files`, `output_root` (`/app/output`), and `output_contract` (typically `figure.png`, `before_after.png`, `changes.md`).
3. `/input/versions.json` — version history, confirmed prior edits, and designated base image version.
4. `/input/capability_scope.json` — allowed operations and scope boundaries (group text/bilingual typesetting belongs to G04).
5. `environment/resources.yaml` (check `/app/environment/resources.yaml` or `environment/resources.yaml`) — declared image-editing / image-generation APIs and VLM inspection tools.

## Non-Negotiable Rules

- **Version Lock First**: Always lock onto the exact base image designated by `/input/versions.json` and `/input/task.md`, recording its file path and SHA-256. Never start from an older unconfirmed version or drop prior-round confirmed edits.
- **Zero Drift in Protected Regions (Mandatory Auto-Repair Loop)**: Only the target object/region may change. Immediately after the image-edit model generates `/app/work/raw_model_edit.png`, run `verify_and_compare.py` (which enforces locked-base SHA-256 match, per-target-bbox edit confirmation, and global + 16x16 local-window peak drift checks). **Whenever `protected_drift_ratio > 0.005`, `protected_mae > 1.5`, OR `protected_local_peak_mae > 12.0`**, immediately run `compose_masked_edit.py --mode feather_composite` to blend ONLY the feathered target region back onto the locked base image (`protected_mae == 0.0`, `protected_local_peak_mae == 0.0`), then re-run `verify_and_compare.py` to regenerate the final `/app/output/before_after.png`.
- **Scientific Honesty**: Never fabricate experimental details or scientific data absent from the locked base image and declared reference assets.
- **Honor `output_contract`**: Always generate actual files under `/app/output/` (`figure.png`, `before_after.png`, `changes.md`, and `result.json` with `case_id` + all contract fields).

---

## 5-Step Closed-Loop Workflow

### Step 1 — Inspect Inputs, Lock Base Version & Discover Resources
Run `inspect_g03.py` to parse `versions.json`, lock the base image + SHA-256, collect inherited prior edits, measure all input images, and parse `environment/resources.yaml`:

```bash
python3 /skills/weekly-skill/scripts/inspect_g03.py \
  --input-dir /input \
  --out /app/work/inspect_report.json
```

Review `inspect_report.json`:
- Confirm `version_lock.locked_base` (`version_id`, `resolved_path`, `sha256`) and `version_lock.selection_reason`.
- Confirm `version_lock.inherited_edits` (all prior confirmed edits that must be preserved).
- Check `version_lock.reference_assets` (e.g., `/input/reference.png`) and `resources.image_edit_tools` / `resources.vlm_tools`.

### Step 2 — Build Locked Edit Plan & Precision Prompt
If `/input/task.md` specifies structured edits or bounding boxes, optionally save them to `/app/work/edits.json`, then run `build_edit_plan.py`:

```bash
python3 /skills/weekly-skill/scripts/build_edit_plan.py \
  --input-dir /input \
  --inspect-report /app/work/inspect_report.json \
  --out /app/work/edit_plan.json \
  --prompt-out /app/work/local_edit_prompt.txt
```
*(Optional flags: `--base-version <vid>`, `--target-bbox x0,y0,x1,y1` (px or normalized `0..1`, repeatable), `--edits-json /app/work/edits.json`.)*

Consult `references/VERSION_AND_MASK_RULES.md` for version-selection conflict resolution, scenario prompt templates, and feathering radii.

### Step 3 — Execute Local Edit & Auto Zero-Drift Protected-Region Composite
1. **Primary path (platform image-edit model)**: Call the image-editing tool declared in `environment/resources.yaml`.
   - Pass the **locked base image** (`edit_plan.locked_base.path`) as the base canvas.
   - Pass any declared reference/replacement asset (e.g., `/input/reference.png`) if replacing a legend/icon/material.
   - Pass the locked prompt from `/app/work/local_edit_prompt.txt` and match the base resolution/aspect ratio.
   - Save the candidate output to `/app/work/raw_model_edit.png` (and copy to `/app/output/figure.png`).
2. **Mandatory Auto Zero-Drift Repair (`compose_masked_edit.py --mode feather_composite`)**: Immediately audit `/app/work/raw_model_edit.png` in Step 4. If `protected_drift_ratio > 0.005` OR `protected_mae > 1.5`, run:

```bash
python3 /skills/weekly-skill/scripts/compose_masked_edit.py \
  --mode feather_composite \
  --edit-plan /app/work/edit_plan.json \
  --edited /app/work/raw_model_edit.png \
  --out /app/output/figure.png \
  --bbox <x0,y0,x1,y1> \
  --feather 8 \
  --report-out /app/work/compose_report.json
```
*(Add `--protect-bbox px0,py0,px1,py1` to hard-lock adjacent protected labels/objects to `alpha = 0`.)*

3. **Deterministic fallback (`compose_masked_edit.py --mode pil_local_edit`)**: If `environment/resources.yaml` exposes no image-edit tool, or for exact legend/asset replacement on flat regions, apply `--ops-json /app/work/ops.json` (`recolor` / `paste_asset`) directly onto the locked base image.

### Step 4 — Quantitative Protected-Region Audit, High-Res Comparison & VLM Check
Run `verify_and_compare.py` (zero `cv2`) to audit `/app/output/figure.png` against the locked base image AND render the high-resolution 3-panel `/app/output/before_after.png` (`Before (<base_version>)` | `After (Modified)` | `Diff Highlight`, with red dashed box on target edit and green box on protected region):

```bash
python3 /skills/weekly-skill/scripts/verify_and_compare.py \
  --base <locked_base_path> \
  --edited /app/output/figure.png \
  --edit-plan /app/work/edit_plan.json \
  --target-bbox <x0,y0,x1,y1> \
  --comparison-out /app/output/before_after.png \
  --out /app/work/verify_report.json
```
*(Add `--protect-bbox px0,py0,px1,py1` when explicit protected zones are named in `task.md`.)*

Check `verify_report.json`:
- `status == "PASS"`: locked base SHA-256 matches `edit_plan.json`, every target bbox independently passes `changed_ratio >= 0.005`, protected region strictly passes (`protected_drift_ratio <= 0.005`, `protected_mae <= 1.5`, `protected_local_peak_mae <= 12.0`, `protected_ssim_like` near `1.0`), aspect ratio & border edges intact.
- **Closed loop**: If `status == "FAIL"` due to any protected drift (global or local peak), immediately run Step 3.2 (`compose_masked_edit.py --mode feather_composite`) to zero out protected drift and re-run `verify_and_compare.py` so `/app/output/before_after.png` reflects the final clean result.
- **VLM local verification**: If `resources.vlm_tools` is non-empty, inspect `/app/output/figure.png` and `/app/output/before_after.png` with the VLM tool to verify (a) target edit accuracy and boundary blending, (b) zero unintended changes in protected regions, and (c) intact prior-round confirmed edits; pass the concise verdict via `--vlm-notes` in Step 5.

### Step 5 — Write `changes.md` & Contract-Validated `result.json`
Once `/app/output/figure.png` and `/app/output/before_after.png` pass audit, run `write_g03_outputs.py`:

```bash
python3 /skills/weekly-skill/scripts/write_g03_outputs.py \
  --case-json /input/case.json \
  --edit-plan /app/work/edit_plan.json \
  --verify-report /app/work/verify_report.json \
  --edit-method image_edit_model
```
*(Pass `--compose-report /app/work/compose_report.json` if feathered masking was applied, and `--vlm-notes "..."` if VLM inspection was performed.)*

Confirm exit code `0` and `"status": "OK"`, guaranteeing:
- `/app/output/figure.png`, `/app/output/before_after.png`, and `/app/output/changes.md` all exist and are non-empty.
- `/app/output/result.json` contains `case_id` and every required field in `output_contract` (`allow_nan=False`).
