#!/usr/bin/env python3
"""Validate G03 skill package against Harbor text-only submission rules."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MAX_FILES = 50
MAX_FILE_BYTES = 500 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
ALLOWED_EXTS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".csv",
    ".tex", ".py", ".sh", ".js", ".html", ".css", ".svg",
}
SECRET_PATTERNS = (
    r"ghp_[A-Za-z0-9]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"PLAYGROUND_TOKEN\s*=",
    r"API_KEY\s*=\s*['\"][^'\"]{8,}",
)


def check_skill_dir(skill_dir: Path) -> tuple[bool, dict]:
    errors: list[str] = []
    warnings: list[str] = []

    if not skill_dir.exists() or not skill_dir.is_dir():
        return False, {"errors": [f"skill_dir not found: {skill_dir}"]}

    files: list[Path] = []
    total_bytes = 0

    for p in sorted(skill_dir.rglob("*")):
        rel = p.relative_to(skill_dir).as_posix()
        if p.is_symlink():
            errors.append(f"symlink forbidden: {rel}")
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            errors.append(f"bytecode artifact forbidden: {rel}")
            continue
        if p.is_file():
            files.append(p)
            sz = p.stat().st_size
            total_bytes += sz
            if sz > MAX_FILE_BYTES:
                errors.append(f"file exceeds 500KB: {rel} ({sz} bytes)")
            ext = p.suffix.lower()
            if ext not in ALLOWED_EXTS and p.name != "LICENSE":
                errors.append(f"disallowed file extension: {rel}")
            raw = p.read_bytes()
            if b"\x00" in raw:
                errors.append(f"binary null byte detected: {rel}")
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                errors.append(f"non-UTF-8 file: {rel} ({exc})")
                continue

            if ext == ".py":
                if re.search(r"^\s*(import\s+cv2|from\s+cv2\b)", text, re.MULTILINE):
                    errors.append(f"forbidden cv2 import in {rel}")
            for pat in SECRET_PATTERNS:
                if re.search(pat, text):
                    errors.append(f"potential credential leak in {rel} matching {pat}")

    if len(files) > MAX_FILES:
        errors.append(f"file count {len(files)} exceeds {MAX_FILES}")
    if total_bytes > MAX_TOTAL_BYTES:
        errors.append(f"total bytes {total_bytes} exceeds {MAX_TOTAL_BYTES}")

    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        errors.append("missing root SKILL.md")
    else:
        sm_text = skill_md.read_text(encoding="utf-8")
        sm_lines = sm_text.splitlines()
        if len(sm_lines) > 220:
            errors.append(f"SKILL.md too long: {len(sm_lines)} lines (limit 220)")
        if not sm_text.startswith("---\n") or "\n---\n" not in sm_text[4:]:
            errors.append("SKILL.md missing valid YAML frontmatter")
        else:
            fm = sm_text.split("---", 2)[1]
            if "name:" not in fm or "description:" not in fm:
                errors.append("SKILL.md frontmatter missing name or description")

    sub_md = skill_dir / "SUBMISSION.md"
    if not sub_md.exists():
        errors.append("missing root SUBMISSION.md")
    else:
        sub_text = sub_md.read_text(encoding="utf-8")
        for heading in ("好任务", "好作品", "好效果"):
            if heading not in sub_text:
                errors.append(f"SUBMISSION.md missing required section: {heading}")

    gh_txt = skill_dir / "GITHUB_URL.txt"
    if not gh_txt.exists():
        errors.append("missing root GITHUB_URL.txt")
    else:
        lines = gh_txt.read_text(encoding="utf-8").splitlines()
        first_line = lines[0].strip() if lines else ""
        if not first_line.startswith("https://github.com/"):
            errors.append(f"GITHUB_URL.txt first line must be an https://github.com/ URL, got: {first_line!r}")

    report = {
        "ok": len(errors) == 0,
        "skill_dir": str(skill_dir),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": [f.relative_to(skill_dir).as_posix() for f in files],
        "errors": errors,
        "warnings": warnings,
    }
    return len(errors) == 0, report


def main() -> int:
    default_skill = Path(__file__).resolve().parent.parent / "skill"
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else default_skill
    ok, report = check_skill_dir(target)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
