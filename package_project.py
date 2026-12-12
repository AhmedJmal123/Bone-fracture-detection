
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist" / "bone-fracture-detection.zip"
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "dist", "raw", "variants"}
EXCLUDE_FILES = {"yolo11n.pt", "yolo11n-seg.pt"}
EXCLUDE_SUFFIX = {".pyc", ".cache"}


def keep(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]):
        return False
    return p.name not in EXCLUDE_FILES and p.suffix not in EXCLUDE_SUFFIX


def main() -> int:
    OUT.parent.mkdir(exist_ok=True)
    files = [p for p in ROOT.rglob("*") if p.is_file() and keep(p)]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, Path("bone-fracture-detection") / p.relative_to(ROOT))
    print(f"{OUT} - {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
