"""Scrape MI DNR's Status of the Fishery Resource Reports landing page,
extract every (lake name, county, year, SFR id, PDF url), join to our
existing NHD lake set by name+county, and emit a manifest.

The actual fishery survey data lives inside each PDF — species lists,
catch-per-unit-effort numbers, abundance ratings, stocking history.
That extraction is a separate step (extract_sfr_llm.py).

Output:
  data/processed/mi_sfr_index.jsonl   one line per SFR report
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
INDEX_URL = "https://www.michigan.gov/dnr/managing-resources/fisheries/status-of-the-fishery-resource-reports"
OUT_PATH = ROOT / "data" / "processed" / "mi_sfr_index.jsonl"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


SFR_FILENAME_RE = re.compile(
    r"/StatusoftheFisheryResourceReports/(\d+)_(\d{4})_([A-Za-z0-9]+)\.pdf",
    re.IGNORECASE,
)
DISPLAY_RE = re.compile(r"^(.*?)\s*:\s*(.+?)$")  # "Lake Name: County"


def parse_landing(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    out = []
    seen_urls = set()
    for a in soup.find_all("a", href=re.compile(r"StatusoftheFisheryResourceReports/.*\.pdf$", re.IGNORECASE)):
        url = a["href"]
        if url in seen_urls:
            continue
        seen_urls.add(url)

        text = a.get_text(strip=True)
        m_disp = DISPLAY_RE.match(text)
        if m_disp:
            lake_name, county = m_disp.group(1).strip(), m_disp.group(2).strip()
        else:
            lake_name, county = text, None

        m_fn = SFR_FILENAME_RE.search(url)
        sfr_id, year = (None, None)
        if m_fn:
            sfr_id = m_fn.group(1)
            year = int(m_fn.group(2))

        out.append({
            "sfr_id": sfr_id,
            "year": year,
            "lake_name": lake_name,
            "county_text": county,
            "pdf_url": url,
        })
    return out


def normalize_lake_name(name: str) -> str:
    """Normalize for cross-matching against our NHD lake set."""
    s = name.lower().strip()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Strip generic suffixes that vary across sources.
    for suf in ("lake", "pond", "reservoir", "river", "creek", "flowage", "impoundment"):
        if s.endswith(" " + suf):
            s = s[:-(len(suf) + 1)].strip()
    return s


def normalize_county(text: str | None) -> str | None:
    if not text:
        return None
    s = text.lower()
    # Strip common framings.
    s = re.sub(r"\s+counties$", "", s)
    s = re.sub(r"\s+county$", "", s)
    # "Alcona and Iosco" → take first one for primary match.
    s = re.split(r"\s+and\s+", s)[0]
    s = s.strip()
    return s or None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {INDEX_URL}", file=sys.stderr)
    r = requests.get(INDEX_URL, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    rows = parse_landing(r.text)
    print(f"  parsed {len(rows)} SFR report links", file=sys.stderr)

    # Add normalized fields for downstream join against our lake set.
    for row in rows:
        row["norm_name"] = normalize_lake_name(row["lake_name"])
        row["norm_county"] = normalize_county(row.get("county_text"))

    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
