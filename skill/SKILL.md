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
- **Zero Drift in Protected Regions**: Only the target object/region may change. Background, layout, aspect ratio, untouched objects, labels, and inherited prior edits must remain identical to the locked base image.
- **Deterministic Drift Repair**: If the image-editing model edits the target well but introduces global color tinting or spillover into protected areas, immediately run `compose_masked_edit.py` (`--mode feather_composite`) to blend ONLY the target region back onto the locked base image (`protected_mae == 0.0`).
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

### Step 3 — Execute Local Edit & Optional Protected-Region Composite
1. **Primary path (platform image-edit model)**: Call the image-editing tool declared in `environment/resources.yaml`.
   - Pass the **locked base image** (`edit_plan.locked_base.path`) as the base canvas.
   - Pass any declared reference/replacement asset (e.g., `/input/reference.png`) if replacing a legend/icon/material.
   - Pass the locked prompt from `/app/work/local_edit_prompt.txt` and match the base resolution/aspect ratio.
   - Save the candidate output to `/app/work/raw_model_edit.png` (and copy to `/app/output/figure.png`).
2. **Drift-repair path (`compose_masked_edit.py --mode feather_composite`)**: If `verify_and_compare.py` reports protected-region drift, composite ONLY the target region back onto the locked base image:

```bash
python3 /skills/weekly-skill/scripts/compose_masked_edit.py \
  --mode feather_composite \
  --base <locked_base_path> \
  --edited /app/work/raw_model_edit.png \
  --out /app/output/figure.png \
  --bbox <x0,y0,x1,y1> \
  --feather 8
```
*(Add `--protect-bbox px0,py0,px1,py1` to hard-lock adjacent protected labels/objects to `alpha = 0`.)*

3. **Deterministic fallback (`compose_masked_edit.py --mode pil_local_edit`)**: If `environment/resources.yaml` exposes no image-edit tool, or for exact legend/asset replacement on flat regions, apply `--ops-json /app/work/ops.json` (`recolor` / `paste_asset`) directly onto the locked base image.

### Step 4 — Quantitative Protected-Region Audit & Comparison Rendering
Run `verify_and_compare.py` (zero `cv2`) to audit `/app/output/figure.png` against the locked base image AND render the annotated 3-panel `/app/output/before_after.png`:

```bash
python3 /skills/weekly-skill/scripts/verify_and_compare.py \
  --base <locked_base_path> \
  --edited /app/output/figure.png \
  --edit-plan /app/work/edit_plan.json \
  --comparison-out /app/output/before_after.png \
  --out /app/work/verify_report.json
```
*(Pass `--target-bbox x0,y0,x1,y1` if not already saved in `edit_plan.json`.)*

Check `verify_report.json`:
- `status == "PASS"`: target region changed (`target_changed_ratio >= 0.005`), protected region preserved (`protected_drift_ratio <= 0.015`, `protected_mae <= 2.5`, `protected_ssim_like` near `1.0`), aspect ratio & border edges intact.
- If `status == "FAIL"` due to protected-region drift, run `compose_masked_edit.py` (Step 3.2) and re-run `verify_and_compare.py` until `PASS`.
- If `resources.vlm_tools` is non-empty, inspect `/app/output/figure.png` and `/app/output/before_after.png` with the VLM tool to verify visual realism, boundary blending, and prior-round edit continuity.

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
