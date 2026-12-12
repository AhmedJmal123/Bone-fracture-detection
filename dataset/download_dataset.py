
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_ID = 22363012
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
USER_AGENT = "fracatlas-downloader/1.0"


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_size: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if expected_size and existing == expected_size:
        print(f"[download] {dest.name} already complete ({existing} bytes)")
        return
    headers = {"User-Agent": USER_AGENT}
    mode = "wb"
    if existing and expected_size and existing < expected_size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"[download] resuming at {existing} bytes")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, mode) as f:
        if mode == "ab" and r.status != 206:  # server ignored Range -> restart
            f.seek(0)
            f.truncate()
            existing = 0
        total = expected_size or int(r.headers.get("Content-Length", 0))
        done = existing
        last_pct = -1
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                pct = int(done * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    print(f"[download] {pct}% ({done/1e6:.1f}/{total/1e6:.1f} MB)", flush=True)
                    last_pct = pct


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (out_dir / member.filename).resolve()
            if not str(target).startswith(str(out_dir)):
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(out_dir)
    print(f"[extract] extracted to {out_dir}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args(argv)

    meta = _get_json(API_URL)
    print(f"[figshare] {meta['title']} (version {meta.get('version')})")
    for fmeta in meta["files"]:
        dest = args.out / fmeta["name"]
        download(fmeta["download_url"], dest, fmeta.get("size"))
        expected = fmeta.get("supplied_md5") or fmeta.get("computed_md5")
        if expected:
            got = md5sum(dest)
            if got != expected:
                print(f"[verify] MD5 mismatch for {dest.name}: {got} != {expected}")
                return 1
            print(f"[verify] MD5 OK for {dest.name}")
        if not args.no_extract and dest.suffix.lower() == ".zip":
            safe_extract(dest, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
