"""Download lake-map PDFs listed in mi_lakes.jsonl with rate limiting + on-disk cache."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "mi_lakes.jsonl"
PDF_DIR = ROOT / "data" / "pdfs" / "mi"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
SLEEP_SECONDS = 0.4
TIMEOUT = 60

session = requests.Session()
session.headers["User-Agent"] = UA


def load_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def target_path(row: dict) -> Path:
    return PDF_DIR / row["county_slug"] / row["pdf_filename"]


def download_one(row: dict) -> tuple[str, str]:
    """Returns (status, message). status in {"ok", "cached", "fail"}."""
    dest = target_path(row)
    if dest.exists() and dest.stat().st_size > 0:
        return "cached", str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = session.get(row["pdf_url"], timeout=TIMEOUT, stream=True)
        resp.raise_for_status()
        # Write to a temp file then rename so partial files don't poison the cache.
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.rename(dest)
        return "ok", str(dest)
    except (requests.RequestException, OSError) as e:
        return "fail", f"{row['pdf_url']}: {e}"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--county", help="only download a specific county slug (e.g. alcona)"
    )
    parser.add_argument("--limit", type=int, help="cap number of downloads (testing)")
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="path to mi_lakes.jsonl",
    )
    args = parser.parse_args(argv)

    rows = list(load_rows(args.input))
    if args.county:
        rows = [r for r in rows if r["county_slug"] == args.county]
    if args.limit:
        rows = rows[: args.limit]

    print(f"Downloading {len(rows)} PDFs to {PDF_DIR}", file=sys.stderr)
    counts = {"ok": 0, "cached": 0, "fail": 0}
    failures: list[str] = []

    for row in tqdm(rows, unit="pdf"):
        status, msg = download_one(row)
        counts[status] += 1
        if status == "fail":
            failures.append(msg)
        if status == "ok":
            time.sleep(SLEEP_SECONDS)

    print(f"\nResults: {counts}", file=sys.stderr)
    if failures:
        print(f"\nFirst 10 failures:", file=sys.stderr)
        for f in failures[:10]:
            print(f"  {f}", file=sys.stderr)
    return 0 if counts["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
