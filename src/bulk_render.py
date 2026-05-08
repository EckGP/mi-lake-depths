"""Render synthetic depth overlays for every geocoded MI lake.

Reads:
  data/processed/mi_lakes_geocoded.json    (2,193 lakes with NHD-confirmed coords)
  data/lake_depth_data.json                (manual depth overrides, keyed by gnis_id or lake_slug)

For each lake:
  - Slug = first-suitable form ('houghton_lake' for pilots, else <slug>__<county> on collision)
  - If depth_data has an entry for that gnis_id or slug → use those values (manual)
  - Else → use heuristic_max_depth_ft based on NHD areasqkm

Resumable: skips lakes whose overlay.png already exists with non-trivial size.

Logs progress every N lakes; writes a summary at the end.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# Allow running as a script from data-pipeline/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_synthetic import render_lake  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAKES_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
DEPTH_DATA_PATH = ROOT / "data" / "lake_depth_data.json"
OUT_DIR = ROOT / "data" / "overlays"
LOG_PATH = ROOT / "logs" / "bulk_render.log"


def slugify_lake(lake_name: str, county_slug: str) -> str:
    """Stable per-lake filesystem slug. Includes county for uniqueness."""
    base = re.sub(r"[^a-z0-9]+", "_", lake_name.lower()).strip("_")
    return f"{base}__{county_slug}"


def build_depth_lookup(depth_data: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (by_gnis, by_slug). Pilots are keyed by their legacy slug
    ("houghton_lake"); LLM-added bulk entries are keyed by the auto slug
    ("<name>__<county>"). Both forms are queryable so process_one can find a
    match regardless of who wrote the entry.
    """
    by_gnis: dict[str, dict] = {}
    by_slug: dict[str, dict] = {}
    for slug, entry in depth_data.items():
        if slug.startswith("_"):
            continue
        by_slug[slug] = entry
        # Pilot legacy slug → resolve to gnis_id via pilot_lakes.json.
        for cfg in PILOT_CFG:
            if cfg.get("lake_slug") == slug:
                by_gnis[cfg["gnis_id"]] = entry
                break
    return by_gnis, by_slug


def load_pilot_cfg() -> list[dict]:
    p = ROOT / "data" / "pilot_lakes.json"
    if p.exists():
        return json.loads(p.read_text())
    return []


PILOT_CFG = load_pilot_cfg()
# Reuse the existing slug ("houghton_lake") for pilot lakes so we don't orphan
# the files already uploaded to Firebase Storage.
PILOT_SLUG_BY_GNIS: dict[str, str] = {cfg["gnis_id"]: cfg["lake_slug"] for cfg in PILOT_CFG}


def lake_already_rendered(slug: str) -> bool:
    p = OUT_DIR / slug / "overlay.png"
    return p.exists() and p.stat().st_size > 1024  # > 1 KB == real render


def process_one(row: dict, manual_by_gnis: dict, manual_by_slug: dict, session: requests.Session) -> dict:
    gnis_id = row["gnis_feature_id"]
    lake_name = row["lake_name"]
    county_slug = row["county_slug"]
    lake_slug = PILOT_SLUG_BY_GNIS.get(gnis_id) or slugify_lake(lake_name, county_slug)
    override = manual_by_gnis.get(gnis_id) or manual_by_slug.get(lake_slug)

    # If we have a fresh override from the LLM merge but already rendered with the
    # old (heuristic) value, bust the on-disk cache so this lake re-renders.
    if override and lake_already_rendered(lake_slug):
        bounds_path = OUT_DIR / lake_slug / "bounds.json"
        if bounds_path.exists():
            try:
                existing_meta = json.loads(bounds_path.read_text())
                if existing_meta.get("max_depth_ft") != override.get("max_depth_ft"):
                    # Re-render needed — depth changed.
                    pass
                else:
                    existing_meta["_status"] = "skipped"
                    return existing_meta
            except Exception:
                pass
    elif lake_already_rendered(lake_slug):
        try:
            existing = json.loads((OUT_DIR / lake_slug / "bounds.json").read_text())
            existing["_status"] = "skipped"
            return existing
        except Exception:
            pass
    try:
        meta = render_lake(
            lake_slug=lake_slug,
            lake_name=lake_name,
            gnis_id=gnis_id,
            county_slug=county_slug,
            depth_override=override,
            session=session,
        )
        meta["_status"] = "ok"
        return meta
    except Exception as e:
        return {
            "_status": "error",
            "error": f"{type(e).__name__}: {e}"[:300],
            "lake_slug": lake_slug,
            "lake_name": lake_name,
            "gnis_id": gnis_id,
            "county_slug": county_slug,
        }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="parallel NHD fetches")
    parser.add_argument("--limit", type=int, help="cap number of lakes (for testing)")
    parser.add_argument("--start", type=int, default=0, help="start offset")
    args = parser.parse_args(argv)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a", encoding="utf-8")

    rows = json.loads(LAKES_PATH.read_text())
    rows = rows[args.start : args.start + args.limit if args.limit else None]
    print(f"Bulk-rendering {len(rows)} lakes with {args.workers} workers", file=sys.stderr)

    depth_data = json.loads(DEPTH_DATA_PATH.read_text())
    manual_by_gnis, manual_by_slug = build_depth_lookup(depth_data)
    print(f"  overrides: {len(manual_by_gnis)} pilots + {len(manual_by_slug)-len(manual_by_gnis)} bulk-added", file=sys.stderr)

    session = requests.Session()
    counts = {"ok": 0, "skipped": 0, "error": 0}
    error_samples: list[str] = []
    started = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(process_one, row, manual_by_gnis, manual_by_slug, session): row
            for row in rows
        }
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            status = res.get("_status", "error")
            counts[status] += 1
            if status == "error" and len(error_samples) < 10:
                error_samples.append(f"{res.get('lake_name')}: {res.get('error')}")
            if i % 50 == 0 or i == len(rows):
                elapsed = time.time() - started
                rate = i / max(elapsed, 0.01)
                eta = (len(rows) - i) / max(rate, 0.01)
                msg = (f"[{i}/{len(rows)}] ok={counts['ok']} skip={counts['skipped']} "
                       f"err={counts['error']} ({rate:.1f}/s, eta {int(eta)}s)")
                print(msg, file=sys.stderr)
                log.write(f"{time.time():.0f} {msg}\n"); log.flush()

    print(f"\nDone in {int(time.time()-started)}s. {counts}", file=sys.stderr)
    if error_samples:
        print("First errors:", file=sys.stderr)
        for e in error_samples:
            print(f"  - {e}", file=sys.stderr)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
