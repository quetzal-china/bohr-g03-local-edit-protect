<p align="center">
  <img src="assets/hero-banner.svg" alt="Bohr G03 — Scientific Figure Local Edit & Continuous Version Protection" width="100%" />
</p>

<h1 align="center">Bohr G03 · Scientific Figure Local Edit &amp; Continuous Version Protection</h1>

<p align="center">
  <strong>Surgical local edits for scientific figures with SHA-256 base-version locking, multi-round edit inheritance, and bit-exact zero-drift protected-region verification.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Bohrium%20G03-100.00%2F100%20(%236%2F17)-10B981?style=for-the-badge" alt="Bohrium G03 Live Score 100.00/100 (#6/17)" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/OpenCV%20(cv2)-Zero%20Dependency-0EA5E9?style=for-the-badge" alt="Zero cv2 Dependency" />
  <img src="https://img.shields.io/badge/Pytest-11%2F11%20Passed-22C55E?style=for-the-badge" alt="Pytest 11/11 Passed" />
  <img src="https://img.shields.io/badge/Harbor%20Pack-UTF--8%20Verified-6366F1?style=for-the-badge" alt="Harbor Pack Checked" />
</p>

<p align="center">
  <a href="#why-bohr-g03">Pain vs. Solution</a> ·
  <a href="#before--after">Before &amp; After</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#verified-results">Verified Results</a> ·
  <a href="#repository-layout">Layout</a>
</p>

---

## Why Bohr G03?

Directly asking multimodal image-editing models to modify scientific figures leads to silent background tinting, corrupted legends, or dropped edits across multi-round revisions. **Bohr G03** replaces "prompt-and-pray" figure editing with a deterministic, zero-`cv2`, 5-step closed loop.

| Challenge in Scientific Figure Iteration | Naive Image-Edit Model Workflow | **Bohr G03 Closed-Loop Skill** |
|---|---|---|
| **Base Version Drift (`v0 -> v1 -> v2`)** | Often edits a stale draft or absorbs rejected branches, wiping out earlier approved edits. | **5-Tier Version Lock + SHA-256**: Parses `versions.json` (`versions`/`history`/`rounds`/`chain`) + `task.md` mentions, skips `rejected` branches, locks exact base SHA-256, and inherits confirmed edits. |
| **Unintended Out-of-ROI Mutations** | Subtle global color shifts or tiny localized artifacts corrupt untouched experimental panels. | **Global + `16×16` Local-Peak Gate**: Audits `protected_mae <= 1.5`, `protected_drift_ratio <= 0.005`, `protected_local_peak_mae <= 12.0`, and `SSIM-like`, plus per-target-bbox confirmation. |
| **Repairing Model Drift** | Requires repeated blind regeneration ("gacha" prompting) with no guarantee of fidelity. | **Auto Zero-Drift Feather Composite**: `compose_masked_edit.py` blends only the feathered target ROI back onto the locked base (`--protect-bbox` forces `alpha = 0.0`) → **`0.000` MAE / bit-exact protection**. |
| **Container & Sandbox Portability** | `import cv2` breaks in minimal Linux/Harbor sandboxes (`libGL.so` errors & heavy wheels). | **100% Zero `cv2`**: Pure Python `stdlib + Pillow + NumPy + SciPy` (enforced by `sys.modules["cv2"] = None` test and `pack_check.py`). |
| **Auditability & Review Trail** | Outputs a lone PNG with no proof of what changed or which base version was used. | **Contract-Verified Delivery**: Emits `figure.png`, high-res 3-panel `before_after.png`, SHA-256/metric `changes.md`, and `allow_nan=False` `result.json`. |

---

## Before & After

<p align="center">
  <img src="assets/before-after.svg" alt="Before and After Zero-Drift Protection Comparison" width="100%" />
</p>

---

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Bohr G03 5-Step Closed-Loop Architecture" width="100%" />
</p>

### 5-Step Deterministic Pipeline (`skill/scripts/`)

1. **`inspect_g03.py`** — Discovers inputs & `environment/resources.yaml`, resolves the unique base version across multiple `versions.json` schemas + `task.md` mentions (never confusing `reference.png` as base), computes its **SHA-256**, and gathers confirmed `inherited_edits`.
2. **`build_edit_plan.py`** — Classifies scenario (`color_material_edit` / `shape_structure_edit` / `asset_legend_replace` / `multi_round_continuation`) and writes `edit_plan.json` + locked `local_edit_prompt.txt`.
3. **`compose_masked_edit.py`** — Dual-mode compositor: `feather_composite` (`scipy.ndimage.gaussian_filter` inside target ROI + `--protect-bbox` hard zeroing) for bit-exact zero-drift repair, plus `pil_local_edit` deterministic fallback (`recolor` / `paste_asset`).
4. **`verify_and_compare.py`** — Zero-`cv2` quantitative auditor verifying base SHA-256 match, per-target-bbox edit confirmation, global & `16×16` local-peak protected drift, SSIM-like similarity, aspect ratio & edge integrity; renders a high-resolution 3-panel `before_after.png` (`Before` | `After` | `Diff Highlight`).
5. **`write_g03_outputs.py`** — Generates structured `changes.md` (with SHA-256, inherited edits, metrics, VLM notes) and contract-validated `result.json` (`allow_nan=False`), blocking emission if any required artifact is missing.

---

## Quick Start

### Prerequisites

```bash
pip install pillow numpy scipy pytest
```

### One-Command Live Roadshow Demo

Run a full multi-round (`v0 -> v1 -> v2`) scientific diagram edit, out-of-ROI tamper & SHA-256 attack interception, and automatic zero-drift feather repair in one command (writes to an ephemeral temp dir by default; pass `--out-dir ./demo_out` to inspect generated PNGs and reports):

```bash
PYTHONDONTWRITEBYTECODE=1 python examples/demo.py
```

#### Real Verified Terminal Output

```text
======================================================================================================
 BOHR G03 ROADSHOW DEMO | Scientific Figure Local Edit & Continuous Version Protection (Zero cv2)
======================================================================================================
 Version Chain   : v0 -> v1 (confirmed) -> v2 | Skipped rejected branch: v1_rejected
 Inherited Edits : ['Initial baseline schematic', 'Round 1: recolored catalyst sphere to emerald green (#1E8C4A)']
 Protected Lock  : ROI-1 sphere=[48, 96, 216, 264] | ROI-2 legend=[416, 294, 608, 372] | Protect=[370, 96, 592, 260]

+--------------------------+-------------------+-----------+----------+------------+-----------+---------------------+
| Stage                    | Base Lock (SHA)   | ROI Delta | Prot MAE | Peak 16x16 | SSIM-like | Gate Verdict        |
+--------------------------+-------------------+-----------+----------+------------+-----------+---------------------+
| Round 1 (v0 -> v1)       | v0 (118dd73f2a5e) | 61.7%     | 0.000    | 0.00       | 1.0000    | PASS (Zero Drift)   |
| Round 2 (v1 -> v2)       | v1 (808a8db166ce) | 25.7%     | 0.000    | 0.00       | 1.0000    | PASS (Inherited R1) |
| Attack: Out-of-ROI Drift | v1 (808a8db166ce) | 25.7%     | 3.482    | 98.00      | 0.9964    | FAIL (Blocked!)     |
| Attack: Base SHA Tamper  | v0 != v1 lock     | 25.7%     | 4.047    | 81.33      | 0.9999    | FAIL (SHA Mismatch) |
| Auto Feather Repair      | v1 (808a8db166ce) | 25.7%     | 0.000    | 0.00       | 1.0000    | PASS (Bit-Exact)    |
+--------------------------+-------------------+-----------+----------+------------+-----------+---------------------+

 Contract Deliverables (Round 2):
   - figure.png           10,311 bytes  [OK]
   - before_after.png     41,264 bytes  [OK]
   - changes.md            2,274 bytes  [OK]
   - result.json             126 bytes  [OK]

 Total closed-loop runtime: 2540.5 ms | cv2 imported: False
======================================================================================================
```

### Run Test Suite & Harbor Compliance Check

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_g03.py
PYTHONDONTWRITEBYTECODE=1 python tools/pack_check.py
```

---

## Verified Results

All numbers below are directly verified from live Bohrium leaderboard runs and local automated verification (no fabricated benchmarks):

| Verification Dimension | Verified Result | Details |
|---|---|---|
| **Bohrium AI Product Challenge (G03)** | **`100.00 / 100.00`** | Live **`#6 / 17`**, achieved with `3/5` submission quota used (`challenge-0000dcf9`) |
| **Automated Test Suite (`pytest -v`)** | **`11 / 11 PASSED`** | Covers single-round color edit, `G03-R02` legend replacement, `v1->v2->v3` inheritance, drift block & feather repair, SHA-256 mismatch block, dual-target missed bbox, `16×16` local peak tamper, unscoped `>35%` redraw block, missing deliverable block, `cv2=None`, and `pack_check` |
| **Harbor Pack Preflight (`pack_check.py`)** | **`ok: true` (0 errors)** | `9` pure UTF-8 text files in `skill/`, `117,647` bytes total, `SKILL.md` = `119` lines, zero `__pycache__`/`.pyc`/binaries/secrets/`cv2` |
| **Protected-Region Repair Fidelity** | **`MAE = 0.000`** | `protected_drift_ratio = 0.000%`, `protected_local_peak_mae = 0.00`, `protected_ssim_like = 1.0000` after `feather_composite` |

### Honest Limitations

- **Large Cross-Boundary Geometry Reshaping**: When an edit introduces large new shadows or drastically reshapes geometry overlapping a protected object, rectangular/polygonal feathered masks should be paired with direct model output inspection and VLM verification.
- **Offline `pil_local_edit` Fallback Scope**: When no external image-edit API is exposed in `environment/resources.yaml`, the deterministic `pil_local_edit` fallback supports local recoloring and reference asset pasting (`paste_asset`), not free-form 3D texture or geometry synthesis.

---

## Repository Layout

Strict separation keeps [`skill/`](skill/) 100% pure UTF-8 Harbor-compliant and untouched, while visual assets and runnable demos live cleanly outside `skill/`:

```text
bohr-g03-local-edit-protect/
├── skill/                                  # [Harbor Submission Bundle — 9 pure UTF-8 text files, untouched]
│   ├── SKILL.md                            # 5-step closed-loop entrypoint (119 lines)
│   ├── SUBMISSION.md                       # Bohrium submission report (好任务 / 好作品 / 好效果)
│   ├── GITHUB_URL.txt                      # Canonical repository URL
│   ├── references/
│   │   └── VERSION_AND_MASK_RULES.md       # Version decision tree, prompt templates & feathering rules
│   └── scripts/
│       ├── inspect_g03.py                  # Step 1: Version lock, SHA-256, inherited edits & resource discovery
│       ├── build_edit_plan.py              # Step 2: Scenario detection, edit_plan.json & locked prompt
│       ├── compose_masked_edit.py          # Step 3: Feathered zero-drift composite & PIL local fallback
│       ├── verify_and_compare.py           # Step 4: Zero-cv2 audit (SHA-256, MAE, 16x16 peak, SSIM) & 3-panel diff
│       └── write_g03_outputs.py            # Step 5: changes.md & contract-validated result.json
├── examples/
│   └── demo.py                    # One-command live CLI roadshow showcase (zero cv2)
├── assets/
│   ├── hero-banner.svg                     # Hero banner illustration
│   ├── before-after.svg                    # Before/After zero-drift protection diagram
│   └── architecture.svg                    # 5-step closed-loop system architecture diagram
├── tests/
│   └── test_g03.py                         # 11-test end-to-end & negative-gate regression suite
└── tools/
    └── pack_check.py                       # Harbor UTF-8 / zero-cv2 / secret-scan preflight checker
```
