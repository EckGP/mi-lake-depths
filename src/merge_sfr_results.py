"""Join SFR extraction results to our lake set and emit a single JSON file
the app fetches once: maps lake_slug → fishery data (species, abundance, etc).

When multiple SFR reports exist for the same lake (different years), the
most recent year wins — older reports sit in `prior_surveys`.

Reads:
  data/processed/mi_sfr_results.jsonl  (from extract_sfr_llm.py)
  data/overlays/<slug>/bounds.json     (canonical lake set)

Writes:
  data/processed/mi_lake_fishery.json  (uploaded to Firebase as depth_overlays/mi_lake_fishery.json)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFR_RESULTS = ROOT / "data" / "processed" / "mi_sfr_results.jsonl"
OVERLAYS_DIR = ROOT / "data" / "overlays"
OUT_PATH = ROOT / "data" / "processed" / "mi_lake_fishery.json"


def normalize(name: str) -> str:
    s = (name or "").lower().strip()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for suf in ("lake", "pond", "reservoir", "river", "creek", "flowage", "impoundment"):
        if s.endswith(" " + suf):
            s = s[: -(len(suf) + 1)].strip()
    return s


def load_overlay_lakes() -> dict[tuple[str, str], str]:
    """Index overlays by (norm_name, norm_county_slug) → lake_slug."""
    out: dict[tuple[str, str], str] = {}
    for slug_dir in sorted(p for p in OVERLAYS_DIR.iterdir() if p.is_dir()):
        b = slug_dir / "bounds.json"
        if not b.exists():
            continue
        try:
            data = json.loads(b.read_text())
        except Exception:
            continue
        name = normalize(data.get("lake_name", ""))
        # county_slug here is "nhd" for the NHD-pulled lakes (we don't have a
        # county field on those). We'll fall back to a name-only match.
        if name:
            key = (name, "")
            out.setdefault(key, slug_dir.name)
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    if not SFR_RESULTS.exists():
        sys.exit(f"Missing {SFR_RESULTS}; run extract_sfr_llm.py first")

    overlay_index = load_overlay_lakes()
    print(f"Indexed {len(overlay_index)} overlays by name", file=sys.stderr)

    by_slug: dict[str, dict] = {}
    counts = {"matched": 0, "unmatched": 0, "no_extracted": 0}

    with SFR_RESULTS.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("status") != "ok" or not rec.get("extracted"):
                counts["no_extracted"] += 1
                continue
            ex = rec["extracted"]
            sfr_name = ex.get("lake_name") or rec.get("lake_name") or ""
            norm = normalize(sfr_name)
            slug = overlay_index.get((norm, ""))
            if not slug:
                counts["unmatched"] += 1
                continue
            counts["matched"] += 1
            year = ex.get("year_surveyed") or rec.get("year")
            entry = by_slug.get(slug)
            if entry is None or (year and (entry.get("year_surveyed") or 0) < year):
                # Newer survey wins; older becomes prior_surveys.
                if entry is not None:
                    entry.setdefault("prior_surveys", []).append({
                        "year_surveyed": entry.get("year_surveyed"),
                        "summary": entry.get("summary"),
                    })
                by_slug[slug] = {
                    "year_surveyed": year,
                    "summary": ex.get("summary"),
                    "species": ex.get("species") or [],
                    "stocking_history": ex.get("stocking_history"),
                    "sfr_id": rec.get("sfr_id"),
                    "prior_surveys": entry.get("prior_surveys", []) if entry else [],
                }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(by_slug, separators=(",", ":")))
    size_kb = args.out.stat().st_size // 1024
    print(f"\nMatched {counts['matched']} reports → {len(by_slug)} unique lakes", file=sys.stderr)
    print(f"  unmatched (no overlay):       {counts['unmatched']}", file=sys.stderr)
    print(f"  no extracted data (errors):   {counts['no_extracted']}", file=sys.stderr)
    print(f"  output: {args.out} ({size_kb} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
