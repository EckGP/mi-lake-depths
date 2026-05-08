"""Geocode scraped MI lakes by joining against USGS GNIS Domestic Names.

Reads:
  data/processed/mi_lakes.jsonl       (from harvest_mi.py)
  data/gnis/Text/DomesticNames_MI.txt (USGS pipe-delimited)

Writes:
  data/processed/mi_lakes_geocoded.json   (array, for bundling in the app)
  data/processed/mi_lakes_unmatched.jsonl (rows we couldn't geocode)
"""

from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from difflib import get_close_matches
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAKES_PATH = ROOT / "data" / "processed" / "mi_lakes.jsonl"
GNIS_PATH = ROOT / "data" / "gnis" / "Text" / "DomesticNames_MI.txt"
OUT_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
UNMATCHED_PATH = ROOT / "data" / "processed" / "mi_lakes_unmatched.jsonl"

# GNIS feature classes that correspond to fishable inland waters.
# (DNR maps include ponds and impoundments; include them here too.)
WATER_CLASSES = {"Lake", "Reservoir", "Pond"}

# Suffixes to strip from both sides during name normalization.
_SUFFIXES = ("LAKE", "POND", "RESERVOIR", "FLOWAGE", "POOL", "IMPOUNDMENT")


def normalize_name(name: str) -> str:
    """Lowercase, strip diacritics, drop water-body suffix, collapse spaces."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = s.upper()
    # Drop parenthetical map-version annotations like "(Version 2)".
    s = re.sub(r"\([^)]*\)", " ", s)
    # Drop trailing positional annotations like ", Middle" / ", North".
    s = re.sub(r",\s*(NORTH|SOUTH|EAST|WEST|MIDDLE|UPPER|LOWER|CENTRAL|BIG|LITTLE)\b", " ", s)
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Drop trailing water-body suffix once.
    for suf in _SUFFIXES:
        if s.endswith(" " + suf):
            s = s[: -(len(suf) + 1)].strip()
            break
        if s == suf:
            return ""
    return s


def load_gnis(path: Path):
    """Yield rows from the GNIS pipe-delimited file, restricted to lakes/reservoirs."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            if row.get("feature_class") not in WATER_CLASSES:
                continue
            try:
                lat = float(row["prim_lat_dec"])
                lon = float(row["prim_long_dec"])
            except (KeyError, ValueError):
                continue
            yield {
                "feature_id": row["feature_id"],
                "name": row["feature_name"],
                "class": row["feature_class"],
                "county": row.get("county_name", "").strip(),
                "lat": lat,
                "lon": lon,
            }


def build_index(gnis_rows):
    """Return:
        by_county_and_name: {(county_lower, normalized_name)} -> [gnis_row, ...]
        by_county:          {county_lower}                     -> [(normalized_name, gnis_row), ...]
    """
    by_county_and_name: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_county: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for r in gnis_rows:
        cnty = r["county"].lower()
        norm = normalize_name(r["name"])
        if not norm:
            continue
        by_county_and_name[(cnty, norm)].append(r)
        by_county[cnty].append((norm, r))
    return by_county_and_name, by_county


def lookup(
    lake_name: str,
    county: str,
    by_county_and_name: dict[tuple[str, str], list[dict]],
    by_county: dict[str, list[tuple[str, dict]]],
):
    """Return (gnis_row, match_type) or (None, None)."""
    cnty = county.lower()
    norm = normalize_name(lake_name)
    if not norm:
        return None, None

    candidates = by_county_and_name.get((cnty, norm))
    if candidates:
        # If there are duplicates (e.g., two "Bear Lake" in the same county),
        # we still return one — pick the first; flag as exact-but-ambiguous.
        return candidates[0], ("exact" if len(candidates) == 1 else "exact-ambiguous")

    # Fuzzy fallback: same county, closest name match.
    pool = by_county.get(cnty, [])
    names = [p[0] for p in pool]
    matches = get_close_matches(norm, names, n=1, cutoff=0.85)
    if matches:
        for n, r in pool:
            if n == matches[0]:
                return r, "fuzzy"
    return None, None


def main() -> int:
    if not LAKES_PATH.exists():
        print(f"Missing {LAKES_PATH}; run harvest_mi.py first", file=sys.stderr)
        return 1
    if not GNIS_PATH.exists():
        print(f"Missing {GNIS_PATH}; download GNIS data first", file=sys.stderr)
        return 1

    print("Loading GNIS...", file=sys.stderr)
    gnis = list(load_gnis(GNIS_PATH))
    print(f"  {len(gnis)} MI lakes/reservoirs in GNIS", file=sys.stderr)

    by_cn, by_c = build_index(gnis)

    print("Joining against scraped lakes...", file=sys.stderr)
    matched: list[dict] = []
    unmatched: list[dict] = []
    counts = {"exact": 0, "exact-ambiguous": 0, "fuzzy": 0, "unmatched": 0}

    with LAKES_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # county_display in our scrape is e.g. "Alcona County" — strip the suffix.
            # Also split run-together names that GNIS spells with a space ("VanBuren" -> "Van Buren").
            cnty = re.sub(r"\s*COUNTY\s*$", "", row["county_display"], flags=re.IGNORECASE).strip()
            cnty = re.sub(r"([a-z])([A-Z])", r"\1 \2", cnty)
            cnty = re.sub(r"\s+", " ", cnty)
            r, kind = lookup(row["lake_name"], cnty, by_cn, by_c)
            if r is None:
                counts["unmatched"] += 1
                unmatched.append(row)
                continue
            counts[kind] += 1
            matched.append({
                "lake_name": row["lake_name"],
                "county_slug": row["county_slug"],
                "county_display": row["county_display"],
                "latitude": r["lat"],
                "longitude": r["lon"],
                "pdf_url": row["pdf_url"],
                "pdf_filename": row["pdf_filename"],
                "gnis_feature_id": r["feature_id"],
                "gnis_class": r["class"],
                "match_type": kind,
            })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(matched, separators=(",", ":")) + "\n", encoding="utf-8")
    with UNMATCHED_PATH.open("w", encoding="utf-8") as f:
        for r in unmatched:
            f.write(json.dumps(r) + "\n")

    total = sum(counts.values())
    print(f"\nResults ({total} input lakes):", file=sys.stderr)
    for k, v in counts.items():
        print(f"  {k:18s}: {v:>5}  ({100*v//total}%)", file=sys.stderr)
    print(f"\nMatched -> {OUT_PATH}", file=sys.stderr)
    print(f"Unmatched -> {UNMATCHED_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
