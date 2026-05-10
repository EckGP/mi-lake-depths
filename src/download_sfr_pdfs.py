"""Download every Status of the Fishery Resource PDF listed in the SFR index
to a local cache. Polite rate limit, resumable, ~few hundred MB total.

Run after pull_sfr_index.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "processed" / "mi_sfr_index.jsonl"
PDF_DIR = ROOT / "data" / "sfr_pdfs"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
SLEEP_SECONDS = 0.4

session = requests.Session()
session.headers["User-Agent"] = UA


def target_path(row: dict) -> Path:
    fname = row["pdf_url"].rsplit("/", 1)[-1]
    return PDF_DIR / fname


def download_one(row: dict) -> tuple[str, str]:
    dest = target_path(row)
    if dest.exists() and dest.stat().st_size > 0:
        return "cached", str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = session.get(row["pdf_url"], timeout=60, stream=True)
        resp.raise_for_status()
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
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    if not INDEX_PATH.exists():
        sys.exit(f"Missing {INDEX_PATH}; run pull_sfr_index.py first")

    rows = [json.loads(l) for l in INDEX_PATH.open() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    print(f"Downloading {len(rows)} SFR PDFs to {PDF_DIR}", file=sys.stderr)
    counts = {"ok": 0, "cached": 0, "fail": 0}
    failures: list[str] = []
    started = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one, r) for r in rows]
        for f in tqdm(as_completed(futs), total=len(futs), unit="pdf"):
            status, msg = f.result()
            counts[status] += 1
            if status == "fail":
                failures.append(msg)
            if status == "ok":
                time.sleep(SLEEP_SECONDS)

    print(f"\nDone in {int(time.time()-started)}s. {counts}", file=sys.stderr)
    if failures:
        print("First failures:", file=sys.stderr)
        for f in failures[:5]:
            print(f"  - {f}", file=sys.stderr)
    return 0 if counts["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
