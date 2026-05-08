"""Crawl Michigan DNR inland lake map pages and emit one JSONL row per lake."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "mi"
OUT_PATH = ROOT / "data" / "processed" / "mi_lakes.jsonl"
INDEX_URL = "https://www.michigan.gov/dnr/things-to-do/fishing/where/inland-lake-maps-list"
BASE = "https://www.michigan.gov"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
SLEEP_SECONDS = 0.75

session = requests.Session()
session.headers["User-Agent"] = UA


def fetch_cached(url: str, cache_path: Path) -> str:
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    cache_path.write_text(resp.text, encoding="utf-8")
    time.sleep(SLEEP_SECONDS)
    return resp.text


def parse_county_links(html: str) -> list[tuple[str, str, str]]:
    """Return [(slug, display_name, url), ...] for each county."""
    soup = BeautifulSoup(html, "lxml")
    seen: dict[str, tuple[str, str, str]] = {}
    for a in soup.find_all("a", href=re.compile(r"/counties/[a-z\-]+-county$")):
        href = a["href"]
        slug = href.rsplit("/", 1)[-1].removesuffix("-county")
        display = a.get_text(strip=True) or slug.replace("-", " ").title() + " County"
        url = urljoin(BASE, href)
        seen.setdefault(slug, (slug, display, url))
    return sorted(seen.values())


PDF_LINK_RE = re.compile(r"/Inland_Lake_Maps/[^\"']+\.PDF", re.IGNORECASE)


def parse_lake_links(html: str) -> list[tuple[str, str]]:
    """Return [(lake_name, pdf_url), ...]."""
    soup = BeautifulSoup(html, "lxml")
    out: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for a in soup.find_all("a", href=PDF_LINK_RE):
        url = a["href"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        name = a.get_text(strip=True)
        if not name:
            # fall back to the filename
            fname = url.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            name = fname.replace("_", " ").title()
        out.append((name, url))
    return out


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching county index: {INDEX_URL}", file=sys.stderr)
    index_html = fetch_cached(INDEX_URL, RAW_DIR / "index.html")
    counties = parse_county_links(index_html)
    print(f"Found {len(counties)} counties", file=sys.stderr)

    n_lakes = 0
    n_county_misses = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for slug, display, url in counties:
            try:
                html = fetch_cached(url, RAW_DIR / f"{slug}.html")
            except requests.HTTPError as e:
                print(f"  [WARN] {slug}: {e}", file=sys.stderr)
                n_county_misses += 1
                continue
            lakes = parse_lake_links(html)
            if not lakes:
                print(f"  [WARN] {slug}: no lake PDFs found", file=sys.stderr)
            for name, pdf_url in lakes:
                pdf_filename = pdf_url.rsplit("/", 1)[-1]
                row = {
                    "state": "MI",
                    "county_slug": slug,
                    "county_display": display,
                    "lake_name": name,
                    "pdf_url": pdf_url,
                    "pdf_filename": pdf_filename,
                }
                out.write(json.dumps(row) + "\n")
                n_lakes += 1
            print(f"  {slug}: {len(lakes)} lakes", file=sys.stderr)

    print(
        f"\nDone. {n_lakes} lakes across {len(counties) - n_county_misses}/{len(counties)} counties.",
        file=sys.stderr,
    )
    print(f"Output: {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
