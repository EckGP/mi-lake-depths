"""Pull all 1,486 Michigan public boat-launch sites from MI DNR's open ArcGIS
feature service, slim to fields the app actually uses, save as one GeoJSON
file ready to upload to Firebase Storage.

Public source (no API key, no licensing):
    services3.arcgis.com/Jdnp1TjADvSDxMAX/ArcGIS/rest/services/Boat_Launches/FeatureServer/0

Output: data/boat_ramps/mi_boat_ramps.geojson  (single FeatureCollection)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "boat_ramps" / "mi_boat_ramps.geojson"

SERVICE_URL = (
    "https://services3.arcgis.com/Jdnp1TjADvSDxMAX/ArcGIS/rest/services/"
    "Boat_Launches/FeatureServer/0/query"
)
PAGE_SIZE = 1000

# MI DNR records boats launches with way more fields than we need to render
# a map pin + tap-card. Keep only the user-facing ones.
KEEP_PROPERTIES = (
    "SiteName",
    "WaterBody",
    "Owner",
    "Type",
    "PublicPhone",
    "OperationalDays",
    "OperationalHours",
    "NumLaunchLanes",
    "TrailerParking",
    "Restrooms",
    "AccessFee",
    "AccessCost",
    "ImprovedRamp",
    "FullAcessible",     # sic — that's how MI DNR spells it in the schema
    "CarryDown",
    "BoatRentals",
    "FishPier",
)


def fetch_count() -> int:
    r = requests.get(SERVICE_URL, params={
        "where": "1=1",
        "returnCountOnly": "true",
        "f": "json",
    }, timeout=60)
    r.raise_for_status()
    return r.json().get("count", 0)


def fetch_page(offset: int) -> list[dict]:
    r = requests.get(SERVICE_URL, params={
        "where": "1=1",
        "outFields": ",".join(KEEP_PROPERTIES),
        "f": "geojson",
        "returnGeometry": "true",
        "outSR": 4326,
        "resultOffset": offset,
        "resultRecordCount": PAGE_SIZE,
        "orderByFields": "OBJECTID",
    }, timeout=120)
    r.raise_for_status()
    return r.json().get("features", [])


def slim_feature(f: dict) -> dict | None:
    """Drop OBJECTID/null fields, keep only the user-visible ones."""
    p = f.get("properties", {})
    if not p:
        return None
    geom = f.get("geometry") or {}
    if geom.get("type") != "Point":
        return None
    coords = geom.get("coordinates")
    if not coords or len(coords) < 2:
        return None
    # MI DNR sometimes returns extreme outliers (lat=0); filter those out.
    lng, lat = coords[0], coords[1]
    if not (40.0 <= lat <= 50.0 and -92.0 <= lng <= -82.0):
        return None

    slim = {}
    for key in KEEP_PROPERTIES:
        v = p.get(key)
        if v not in (None, "", " ", "Unknown"):
            slim[key] = v

    return {
        "type": "Feature",
        "properties": slim,
        "geometry": {"type": "Point", "coordinates": [lng, lat]},
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    total = fetch_count()
    print(f"MI DNR reports {total} public boat launches", file=sys.stderr)

    features: list[dict] = []
    offset = 0
    started = time.time()

    while offset < total:
        page = fetch_page(offset)
        if not page:
            break
        for f in page:
            slim = slim_feature(f)
            if slim:
                features.append(slim)
        offset += PAGE_SIZE
        rate = len(features) / max(time.time() - started, 0.01)
        print(f"  pulled {len(features)}/{total} ({rate:.0f}/s)", file=sys.stderr)
        time.sleep(0.4)

    fc = {"type": "FeatureCollection", "features": features}
    args.out.write_text(json.dumps(fc, separators=(",", ":")))
    size_kb = args.out.stat().st_size // 1024
    print(f"\nWrote {len(features)} boat-ramp features to {args.out} ({size_kb} KB)",
          file=sys.stderr)

    # Quick stats on what we got
    with_phone = sum(1 for f in features if f["properties"].get("PublicPhone"))
    with_ramps = sum(1 for f in features if f["properties"].get("NumLaunchLanes"))
    accessible = sum(1 for f in features if f["properties"].get("FullAcessible") == "Yes")
    print(f"  with phone:        {with_phone}", file=sys.stderr)
    print(f"  with launch-lane data: {with_ramps}", file=sys.stderr)
    print(f"  ADA accessible:    {accessible}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
