# Bohr G03: Local Figure Editing & Multi-Round Version Protection (`challenge-0000dcf9`)

Zero-OpenCV (`cv2`-free) closed-loop skill for version-locked local scientific figure editing, feathered protected-region compositing, before/after comparison generation, and structured changelog delivery.

## Layout
- [`skill/`](skill/) — Submission-ready pure UTF-8 text Skill package (`SKILL.md`, `SUBMISSION.md`, `GITHUB_URL.txt`, `references/VERSION_AND_MASK_RULES.md`, `scripts/*.py`)
- [`tests/test_g03.py`](tests/test_g03.py) — 7-test regression suite covering `G03-R02`, multi-round inheritance, drift interception & feathered restore, contract validation, and `cv2=None`
- [`tools/pack_check.py`](tools/pack_check.py) — Pure-text & contract preflight verifier
