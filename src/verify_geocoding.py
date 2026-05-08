"""Cross-check our geocoded MI lakes against USGS NHD waterbody polygons.

For each geocoded lake (by gnis_id), look up the NHDWaterbody polygon and:
  - confirm a polygon exists (catches stale GNIS ids)
  - compare GNIS centroid to NHD polygon centroid (catches wrong-id matches)
  - report polygon area in km² (so the user can sanity-check obvious mismatches)

Output:
  data/processed/mi_lakes_verified.jsonl   one row per input lake with verification fields
  Stderr summary categorising lakes as:
    - ok            NHD polygon found, GNIS centroid within ~2 km of polygon centroid
    - far           NHD polygon found, but GNIS centroid is suspiciously far away
    - no_nhd        no NHD polygon for this gnis_id (stale id; centroid still usable)
    - error         API failure

Notes on cost: 2,193 lakes × ~1 req/sec respectful rate = ~37 min for a full pass.
Restartable: skips rows already in the output file.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
GEO_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
OUT_PATH = ROOT / "data" / "processed" / "mi_lakes_verified.jsonl"

NHD_URL = (
    "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/9/query"
)
SLEEP = 0.4
FAR_KM = 2.0  # GNIS centroid > this far from NHD centroid -> flagged


def haversine_km(a_lat, a_lng, b_lat, b_lng) -> float:
    R = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dphi = math.radians(b_lat - a_lat)
    dlam = math.radians(b_lng - a_lng)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def polygon_centroid_and_area(geojson_geom):
    """Return (lat, lng, areasqkm-ish) using a flattened-coordinate average.

    We don't need a true geodesic centroid — only good enough to sanity-check
    that the GNIS id points at the same waterbody.
    """
    pts = []

    def flatten(o):
        if isinstance(o[0], (int, float)):
            yield o
        else:
            for x in o:
                yield from flatten(x)

    for p in flatten(geojson_geom["coordinates"]):
        pts.append(p)
    if not pts:
        return None, None
    lngs = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return (sum(lats) / len(lats), sum(lngs) / len(lngs))


def fetch_nhd_for(gnis_id: str):
    params = {
        "where": f"gnis_id='{gnis_id}'",
        "outFields": "gnis_id,gnis_name,areasqkm",
        "f": "geojson",
        "returnGeometry": "true",
        "outSR": 4326,
    }
    r = requests.get(NHD_URL, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def main() -> int:
    rows = json.loads(GEO_PATH.read_text())
    print(f"Verifying {len(rows)} geocoded lakes...", file=sys.stderr)

    # Restartable: load already-processed gnis_ids.
    seen: set[str] = set()
    if OUT_PATH.exists():
        with OUT_PATH.open() as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["gnis_feature_id"])
                except Exception:
                    pass
        print(f"  resuming, {len(seen)} already verified", file=sys.stderr)

    counts = {"ok": 0, "far": 0, "no_nhd": 0, "error": 0}
    with OUT_PATH.open("a", encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            gnis_id = row["gnis_feature_id"]
            if gnis_id in seen:
                continue
            # NHD requires zero-padded 8-digit gnis ids.
            padded = gnis_id.zfill(8)
            try:
                data = fetch_nhd_for(padded)
            except requests.RequestException as e:
                rec = {**row, "status": "error", "error": str(e)[:200]}
                counts["error"] += 1
                out.write(json.dumps(rec) + "\n")
                out.flush()
                time.sleep(SLEEP * 2)
                continue

            features = data.get("features", [])
            if not features:
                rec = {**row, "status": "no_nhd", "nhd_polygon_count": 0}
                counts["no_nhd"] += 1
                out.write(json.dumps(rec) + "\n")
                out.flush()
                time.sleep(SLEEP)
                continue

            # Pick the largest polygon (in case of multi-feature lakes).
            best = max(
                features,
                key=lambda f: f["properties"].get("areasqkm") or 0,
            )
            cent = polygon_centroid_and_area(best["geometry"])
            distance_km = None
            if cent and cent[0] is not None:
                distance_km = haversine_km(row["latitude"], row["longitude"], cent[0], cent[1])

            status = "ok"
            if distance_km is not None and distance_km > FAR_KM:
                status = "far"

            rec = {
                **row,
                "status": status,
                "nhd_polygon_count": len(features),
                "nhd_areasqkm": best["properties"].get("areasqkm"),
                "nhd_centroid_lat": cent[0] if cent else None,
                "nhd_centroid_lng": cent[1] if cent else None,
                "centroid_distance_km": distance_km,
            }
            counts[status] += 1
            out.write(json.dumps(rec) + "\n")
            out.flush()

            if i % 50 == 0:
                print(
                    f"  [{i}/{len(rows)}] ok={counts['ok']} far={counts['far']} "
                    f"no_nhd={counts['no_nhd']} error={counts['error']}",
                    file=sys.stderr,
                )
            time.sleep(SLEEP)

    total = sum(counts.values())
    print(f"\nDone. {total} processed:", file=sys.stderr)
    for k, v in counts.items():
        pct = 100 * v // total if total else 0
        print(f"  {k:8s}: {v:>5}  ({pct}%)", file=sys.stderr)
    print(f"\nOutput -> {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
