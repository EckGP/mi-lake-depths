"""Fold the LLM-extracted depths back into lake_depth_data.json.

Reads:
  data/processed/depth_llm_results.jsonl    (output from extract_depth_llm.py)
  data/lake_depth_data.json                 (current overrides; pilots stay manual)

Writes:
  data/lake_depth_data.json                 (updated, ready for bulk_render.py)
  data/processed/depth_merge_report.json    (audit of decisions)

Conflict resolution:
  - If a lake already has manual data (the 5 pilots), keep manual (don't overwrite with LLM).
  - If LLM returned null max_depth or "low" confidence, leave the entry out (bulk_render
    will fall back to the area-based heuristic for that lake).
  - Otherwise write the LLM result with depth_source: "llm:<model>".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLM_RESULTS = ROOT / "data" / "processed" / "depth_llm_results.jsonl"
DEPTH_DATA_PATH = ROOT / "data" / "lake_depth_data.json"
GEOCODED_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
REPORT_PATH = ROOT / "data" / "processed" / "depth_merge_report.json"

PILOT_SLUGS = {"houghton_lake", "higgins_lake", "burt_lake", "mullett_lake", "hubbard_lake"}


def slugify_lake(lake_name: str, county_slug: str) -> str:
    import re
    base = re.sub(r"[^a-z0-9]+", "_", lake_name.lower()).strip("_")
    return f"{base}__{county_slug}"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium",
                        help="drop LLM results below this confidence (default: medium)")
    parser.add_argument("--max-depth-ft", type=int, default=500,
                        help="reject implausibly large extracted values")
    args = parser.parse_args(argv)

    if not LLM_RESULTS.exists():
        sys.exit(f"No LLM results at {LLM_RESULTS}; run extract_depth_llm.py first")

    existing = json.loads(DEPTH_DATA_PATH.read_text())
    geo = json.loads(GEOCODED_PATH.read_text())
    geo_by_gnis = {r["gnis_feature_id"]: r for r in geo}

    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    threshold = confidence_rank[args.min_confidence]

    decisions = {"kept_manual": 0, "added_from_llm": 0, "dropped_low_conf": 0,
                 "dropped_no_value": 0, "dropped_implausible": 0,
                 "ollama_error": 0, "missing_geo": 0}
    samples_added: list[dict] = []
    samples_dropped: list[dict] = []

    pilot_truth_by_gnis = {
        "628664": ("houghton_lake", 20),
        "628219": ("higgins_lake", 135),
        "1618893": ("burt_lake", 75),
        "633106": ("mullett_lake", 145),
        "628741": ("hubbard_lake", 85),
    }

    with LLM_RESULTS.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("status") != "ok":
                decisions["ollama_error"] += 1
                continue
            gnis = rec.get("gnis_feature_id")
            geo_row = geo_by_gnis.get(gnis)
            if not geo_row:
                decisions["missing_geo"] += 1
                continue

            # Pilot lakes — always keep their manual entry.
            if gnis in pilot_truth_by_gnis:
                decisions["kept_manual"] += 1
                continue

            slug = slugify_lake(geo_row["lake_name"], geo_row["county_slug"])
            depth = rec.get("max_depth_ft")
            conf = rec.get("confidence", "low")

            if depth is None or not isinstance(depth, (int, float)):
                decisions["dropped_no_value"] += 1
                continue
            if depth < 1 or depth > args.max_depth_ft:
                decisions["dropped_implausible"] += 1
                if len(samples_dropped) < 8:
                    samples_dropped.append({"slug": slug, "depth": depth, "reason": "implausible"})
                continue
            if confidence_rank.get(conf, 0) < threshold:
                decisions["dropped_low_conf"] += 1
                continue

            entry: dict = {
                "max_depth_ft": int(depth),
                "depth_source_detail": f"llm:{rec.get('model', 'unknown')}",
                "llm_confidence": conf,
                "llm_notes": rec.get("notes", "")[:200],
            }
            anchors = rec.get("deep_anchors") or []
            # Filter anchors to valid [0,1] tuples; skip otherwise.
            cleaned_anchors = []
            for a in anchors:
                try:
                    x, y = float(a[0]), float(a[1])
                    if 0 <= x <= 1 and 0 <= y <= 1:
                        cleaned_anchors.append([x, y])
                except (TypeError, ValueError, IndexError):
                    continue
            if cleaned_anchors:
                entry["deep_anchors"] = cleaned_anchors

            existing[slug] = entry
            decisions["added_from_llm"] += 1
            if len(samples_added) < 8:
                samples_added.append({"slug": slug, "depth": int(depth), "conf": conf})

    DEPTH_DATA_PATH.write_text(json.dumps(existing, indent=2) + "\n")
    REPORT_PATH.write_text(json.dumps({
        "decisions": decisions,
        "samples_added": samples_added,
        "samples_dropped": samples_dropped,
    }, indent=2))

    print("Merge complete. Decisions:", file=sys.stderr)
    for k, v in decisions.items():
        print(f"  {k:24s}: {v}", file=sys.stderr)
    print(f"\nUpdated -> {DEPTH_DATA_PATH}", file=sys.stderr)
    print(f"Report  -> {REPORT_PATH}", file=sys.stderr)
    print("\nNext: run `python src/bulk_render.py` to re-render with new depths.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
