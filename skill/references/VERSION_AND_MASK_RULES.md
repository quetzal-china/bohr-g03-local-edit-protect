# Version Selection, Local-Edit Prompting & Protected-Region Masking Rules (G03)

## 1. Version Selection Decision Tree (Version Lock)

Never guess the base image. Always resolve the locked base image in strict priority order:

1. **Explicit manifest pointer**: `base_version`, `selected_version`, `target_base`, `use_version`, or `base_image` in `/input/versions.json`.
2. **Explicit task instruction**: A version ID or filename explicitly named in `/input/task.md` (e.g., "基于 v2 继续修改", "use `current.png` as base", "rollback to `v1.png`"). If `task.md` explicitly requests a historical rollback (e.g., discarding a broken `v3` and branching from `v2`), pass `--base-version v2` to `build_edit_plan.py` and record the rationale.
3. **Active flag in version list**: Entry marked `is_base: true`, `selected: true`, or `active: true` in `versions.json`.
4. **Latest confirmed version**: The most recent entry in `versions.json` whose `status` is not `rejected` or `discarded`.
5. **Input filename fallback**: `current.png` -> `base.png` -> `original.png` -> first non-reference image.

**Ancestry & Inherited Edits**:
- Walk `parent` / `based_on` links (or linear history up to the locked version) to collect every confirmed prior-round modification.
- Never include edits from rejected/discarded branches or later unconfirmed drafts.
- Record the locked base's exact **file path** and **SHA-256** hash in `edit_plan.json` and `changes.md`.

---

## 2. Scenario Prompt Templates

### A. Color / Material Local Edit (`color_material_edit`)
- Specify exact target object, location, and desired color/material (e.g., matte deep teal `#1B6B7A`, brushed aluminum, translucent glass).
- Preserve original lighting direction, specular shading, perspective, silhouette, and cast shadows unless explicitly asked to change them.
- Explicitly lock all neighboring objects, connectors, background, and labels.

### B. Shape / Structure Local Edit (`shape_structure_edit`)
- Describe the exact geometric change (e.g., curve -> straight arrow, sphere -> octahedron, angle/scale adjustment) within a bounded region.
- Explicitly forbid shifting adjacent components, re-laying out panels, or altering global framing.

### C. Legend / Reference Asset Replacement (`asset_legend_replace`)
- Pass BOTH the locked base image (e.g., `current.png`) and the replacement asset (`reference.png`) to the image-edit model, clearly labeling which is the **base canvas** and which is the **source asset to transplant**.
- Specify the exact target bounding box or corner where the legend/icon belongs, matching background tone, border weight, and alignment.
- If the image-edit model alters any non-legend region or distorts the reference asset, use `compose_masked_edit.py` (`feather_composite` or `pil_local_edit` `paste_asset`) to guarantee zero drift outside the legend region.

### D. Multi-Round Continuation (`multi_round_continuation`)
- Enumerate every inherited edit from prior rounds in the prompt under `INHERITED CONFIRMED EDITS THAT MUST REMAIN 100% INTACT`.
- After generation, verify both (1) the new round's target edit landed cleanly and (2) the pixel regions of prior-round edits still match the locked base image (`protected_mae` near 0).

---

## 3. Protected-Region Masking & Feathered Composite Guide

When an image-edit model produces a great edit inside the target region but introduces subtle global color shifts, background tinting, or accidental changes to protected objects:

1. **Detect drift**: Run `verify_and_compare.py` with `--target-bbox x0,y0,x1,y1` (pixel coords or normalized `0..1`). If `status == "FAIL"` due to `protected_region_drift_detected` or `protected_region_mae_too_high`, do NOT accept the raw output.
2. **Repair via feathered composite**:
   ```bash
   python3 /skills/weekly-skill/scripts/compose_masked_edit.py \
     --mode feather_composite \
     --base <locked_base_path> \
     --edited /app/work/raw_model_edit.png \
     --out /app/output/figure.png \
     --bbox <x0,y0,x1,y1> \
     --feather 8
   ```
   - **Feather radius**: Use `4-6 px` for crisp icons/legends/boxes; `8-14 px` for organic/shaded 3D objects with soft shadows.
   - **Hard protection (`--protect-bbox`)**: If a protected label or neighboring object sits right next to the target bbox, add `--protect-bbox px0,py0,px1,py1` to force `alpha = 0.0` there.
   - **Guarantee**: Every pixel outside the mask is copied bit-identically from the locked base (`protected_mae == 0.0`, `protected_drift_ratio == 0.0`).
3. **Re-verify**: Re-run `verify_and_compare.py` on `/app/output/figure.png` to confirm `status == "PASS"` and regenerate `/app/output/before_after.png`.
