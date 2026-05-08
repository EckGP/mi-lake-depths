"""Render synthetic depth-band overlays for lakes using NHD polygon + extracted depth data.

Pipeline (per lake from pilot_lakes.json + lake_depth_data.json):
  1. Fetch NHD polygon for the gnis_id.
  2. Compute lat/long bbox + render dimensions (preserving lake aspect ratio).
  3. Build a binary mask of "in lake" pixels by rasterizing the polygon.
  4. Compute distance-from-shore for every interior pixel via Euclidean distance transform.
  5. (Optional) bias depth by a "deep anchor" offset so depth doesn't have to be centered.
  6. Map per-pixel depth (in feet) to RGBA via a fixed bathymetric color ramp.
  7. Save PNG + bounds.json compatible with the existing app overlay loader.

Color ramp uses absolute depth (not max-relative) so colors mean the same thing
across lakes — anglers can compare a 20ft lake to a 200ft lake at a glance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
PILOT_PATH = ROOT / "data" / "pilot_lakes.json"
DEPTH_DATA_PATH = ROOT / "data" / "lake_depth_data.json"
OUT_DIR = ROOT / "data" / "overlays"

NHD_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/9/query"

# Target longest-side resolution for the rendered overlay PNG. 1500 is plenty for
# mobile display; pixel area scales with lake aspect ratio.
TARGET_LONG_SIDE = 1500

# Discrete bathymetric depth bands — (max_depth_ft_for_band, RGBA color).
# Each pixel's depth is snapped to the smallest band whose threshold it doesn't exceed,
# producing solid-color zones with visible steps between depths (like commercial
# bathymetric charts: Navionics SonarChart, Lakemaster, etc.).
#
# Tighter intervals at shallow depths (where most fish structure lives) and
# coarser at deep so the color scale doesn't run out for 200ft+ lakes.
DEPTH_BANDS = [
    (3,    (214, 241, 255, 210)),  # 0-3 ft   very shallow flats
    (6,    (162, 217, 245, 215)),  # 3-6 ft
    (10,   (108, 188, 226, 220)),  # 6-10 ft
    (15,   (66,  150, 203, 225)),  # 10-15 ft
    (20,   (40,  113, 178, 230)),  # 15-20 ft
    (30,   (28,  84,  150, 235)),  # 20-30 ft
    (50,   (20,  62,  120, 240)),  # 30-50 ft
    (80,   (14,  44,  92,  243)),  # 50-80 ft
    (120,  (10,  31,  70,  246)),  # 80-120 ft
    (200,  (7,   22,  52,  248)),  # 120-200 ft
    (400,  (4,   14,  36,  250)),  # 200+ ft (Torch Lake territory)
]
CONTOUR_LINE_RGBA = (8, 30, 64, 220)  # thin dark line between adjacent bands


def fetch_nhd(gnis_id: str, session: requests.Session | None = None):
    """Return (bounds=(south,west,north,east), polygons=[...], areasqkm=float|None).

    Pass `session` to reuse an HTTPS connection across many calls in bulk mode.
    NHD's gnis_id field is a zero-padded 8-character string; we pad on the way in.
    """
    padded = gnis_id.zfill(8)
    params = {
        "where": f"gnis_id='{padded}'",
        "outFields": "gnis_id,gnis_name,areasqkm",
        "f": "geojson",
        "returnGeometry": "true",
        "outSR": 4326,
    }
    s = session or requests
    r = s.get(NHD_URL, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data.get("features"):
        raise ValueError(f"No NHD waterbody for gnis_id={padded}")

    polygons: list[list[tuple[float, float]]] = []
    lats: list[float] = []
    lngs: list[float] = []
    areasqkm: float | None = None
    for f in data["features"]:
        if areasqkm is None:
            areasqkm = f["properties"].get("areasqkm")
        geom = f["geometry"]
        if geom["type"] == "Polygon":
            rings = [geom["coordinates"][0]]
        elif geom["type"] == "MultiPolygon":
            rings = [poly[0] for poly in geom["coordinates"]]
        else:
            continue
        for ring in rings:
            poly = [(pt[1], pt[0]) for pt in ring]
            polygons.append(poly)
            for lat, lng in poly:
                lats.append(lat); lngs.append(lng)
    return ((min(lats), min(lngs), max(lats), max(lngs)), polygons, areasqkm)


def heuristic_max_depth_ft(areasqkm: float | None) -> float:
    """Rough max-depth estimate by lake surface area, calibrated against MI averages.

    Underestimates glacial troughs (Torch, Crystal) and overestimates shallow flowages.
    Acceptable for v0 bulk rendering; replace with measured values when available.
    """
    if areasqkm is None:
        return 25.0
    if areasqkm < 0.05:   # < ~12 acres
        return 12.0
    if areasqkm < 0.5:    # < ~125 acres
        return 22.0
    if areasqkm < 2.0:    # < ~500 acres
        return 35.0
    if areasqkm < 10.0:   # < ~2500 acres
        return 55.0
    if areasqkm < 30.0:   # < ~7500 acres
        return 75.0
    return 95.0           # ~7500+ acres (Houghton/Mullett territory)


def compute_render_size(bounds: tuple[float, float, float, float]) -> tuple[int, int]:
    """Pick (width, height) preserving lake's true aspect ratio at this latitude."""
    south, west, north, east = bounds
    # 1 deg lat ~ 111 km; 1 deg lng ~ 111 km × cos(latitude).
    mid_lat = (south + north) / 2
    height_km = (north - south) * 111
    width_km = (east - west) * 111 * np.cos(np.radians(mid_lat))
    if width_km >= height_km:
        w = TARGET_LONG_SIDE
        h = int(round(TARGET_LONG_SIDE * height_km / width_km))
    else:
        h = TARGET_LONG_SIDE
        w = int(round(TARGET_LONG_SIDE * width_km / height_km))
    return (w, h)


def latlng_to_pixel(lat, lng, bounds, img_size):
    south, west, north, east = bounds
    w, h = img_size
    return (
        (lng - west) / (east - west) * w,
        (north - lat) / (north - south) * h,
    )


def rasterize_polygon_mask(polygons, bounds, img_size) -> np.ndarray:
    """True where inside any polygon, False outside."""
    w, h = img_size
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for poly in polygons:
        pts = [latlng_to_pixel(lat, lng, bounds, (w, h)) for lat, lng in poly]
        draw.polygon(pts, fill=255)
    return np.array(img) > 0


def compute_depth_ft(mask: np.ndarray, max_depth_ft: float, anchors: list[tuple[float, float]]) -> np.ndarray:
    """Per-pixel depth in feet, 0 outside mask.

    Strategy: distance-from-shore × max_depth, optionally biased toward one or more
    "deep anchor" points so multi-basin lakes (e.g. Higgins) read correctly.

    anchors is a list of (x_frac, y_frac) where 0=west/south, 1=east/north.
    Empty list = pure concentric shore-distance model.
    """
    if not mask.any():
        return np.zeros_like(mask, dtype=np.float32)

    dist_from_shore = distance_transform_edt(mask)
    max_dist = float(dist_from_shore.max())
    if max_dist <= 0:
        return np.zeros_like(mask, dtype=np.float32)
    base = (dist_from_shore / max_dist).astype(np.float32)

    if anchors:
        h, w = mask.shape
        ys, xs = np.indices(mask.shape, dtype=np.float32)
        # For each anchor, compute proximity in [0,1] (1 = at anchor). Take max
        # across anchors so multi-basin lakes have multiple deep zones.
        max_anchor_weight = np.zeros_like(base)
        for ax_frac, ay_frac in anchors:
            ax = ax_frac * w
            ay = (1 - ay_frac) * h  # y_frac=1 means NORTH, pixel y grows downward
            d = np.sqrt((xs - ax) ** 2 + (ys - ay) ** 2)
            d_max = float(d[mask].max()) if mask.any() else 1.0
            weight = np.clip(1.0 - d / d_max, 0, 1)
            max_anchor_weight = np.maximum(max_anchor_weight, weight)
        # Blend: 60% shore-distance, 40% anchor-proximity.
        depth_norm = 0.6 * base + 0.4 * max_anchor_weight
    else:
        depth_norm = base

    depth_ft = depth_norm * max_depth_ft
    depth_ft[~mask] = 0
    return depth_ft


def depth_to_rgba(depth_ft: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Map per-pixel depth to RGBA using discrete DEPTH_BANDS + contour lines.

    Each pixel snaps to the band whose threshold it falls below, producing
    flat-color zones. A 1-pixel dark line is drawn at every band boundary so
    the depth structure reads clearly against any basemap.
    """
    h, w = depth_ft.shape
    band_thresholds = np.array([b[0] for b in DEPTH_BANDS], dtype=np.float32)
    band_colors = np.array([b[1] for b in DEPTH_BANDS], dtype=np.uint8)  # (N, 4)

    # Per-pixel band index = first threshold the depth doesn't exceed.
    band_idx = np.searchsorted(band_thresholds, depth_ft, side="left")
    band_idx = np.clip(band_idx, 0, len(DEPTH_BANDS) - 1)

    out = band_colors[band_idx]  # shape (h, w, 4)

    # Draw contour lines: any pixel whose band differs from its neighbor to the
    # right or below gets the contour color. Cheap and crisp.
    diff_h = np.zeros_like(band_idx, dtype=bool)
    diff_h[:, :-1] = band_idx[:, :-1] != band_idx[:, 1:]
    diff_v = np.zeros_like(band_idx, dtype=bool)
    diff_v[:-1, :] = band_idx[:-1, :] != band_idx[1:, :]
    contour = (diff_h | diff_v) & mask
    out[contour] = np.array(CONTOUR_LINE_RGBA, dtype=np.uint8)

    out[~mask] = 0  # outside lake -> fully transparent
    return out


def render_lake(
    lake_slug: str,
    lake_name: str,
    gnis_id: str,
    county_slug: str,
    depth_override: dict | None = None,
    session: requests.Session | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Render a single lake's synthetic depth overlay. Reusable by pilot + bulk pipelines.

    `depth_override` is a dict with optional max_depth_ft and deep_anchors. If max_depth_ft
    is missing, falls back to heuristic_max_depth_ft(areasqkm from NHD).
    """
    bounds, polygons, areasqkm = fetch_nhd(gnis_id, session=session)
    south, west, north, east = bounds

    dd = depth_override or {}
    if "max_depth_ft" in dd:
        max_depth_ft = float(dd["max_depth_ft"])
        depth_source = "manual"
    else:
        max_depth_ft = heuristic_max_depth_ft(areasqkm)
        depth_source = "heuristic_area"

    if "deep_anchors" in dd:
        anchors = [(float(a[0]), float(a[1])) for a in dd["deep_anchors"]]
    elif "deep_anchor_xy" in dd:
        a = dd["deep_anchor_xy"]
        anchors = [(float(a[0]), float(a[1]))]
    else:
        anchors = []  # concentric (no offset)

    img_size = compute_render_size(bounds)
    mask = rasterize_polygon_mask(polygons, bounds, img_size)
    if not mask.any():
        raise ValueError(f"empty polygon mask for {lake_slug}")
    depth_ft = compute_depth_ft(mask, max_depth_ft, anchors)
    rgba = depth_to_rgba(depth_ft, mask)
    out_img = Image.fromarray(rgba, "RGBA")

    target_dir = (out_dir or OUT_DIR) / lake_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / "overlay.png"
    out_img.save(png_path, optimize=True)

    bounds_meta = {
        "south": south, "west": west, "north": north, "east": east,
        "lake_slug": lake_slug,
        "lake_name": lake_name,
        "gnis_id": gnis_id,
        "county_slug": county_slug,
        "max_depth_ft": max_depth_ft,
        "depth_source": depth_source,
        "areasqkm": areasqkm,
        "render_kind": "synthetic_v0",
        "image_size_px": list(out_img.size),
    }
    (target_dir / "bounds.json").write_text(json.dumps(bounds_meta, indent=2))
    return bounds_meta


def process_lake(cfg: dict, depth_data: dict) -> dict:
    """Pilot-config wrapper around render_lake (uses lake_depth_data.json overrides)."""
    slug = cfg["lake_slug"]
    print(f"\n[{slug}] fetching NHD (gnis_id={cfg['gnis_id']})", file=sys.stderr)
    override = depth_data.get(slug)
    if override is None:
        raise KeyError(f"No depth data for {slug} in lake_depth_data.json")
    meta = render_lake(
        lake_slug=slug,
        lake_name=cfg["lake_name"],
        gnis_id=cfg["gnis_id"],
        county_slug=cfg["county_slug"],
        depth_override=override,
    )
    png_path = OUT_DIR / slug / "overlay.png"
    print(f"[{slug}] {meta['image_size_px']} max_depth={meta['max_depth_ft']}ft -> {png_path.stat().st_size // 1024} KB", file=sys.stderr)
    return meta


def main() -> int:
    pilots = json.loads(PILOT_PATH.read_text())
    depth_data = json.loads(DEPTH_DATA_PATH.read_text())
    print(f"Rendering {len(pilots)} synthetic overlays", file=sys.stderr)
    index = []
    for cfg in pilots:
        try:
            index.append(process_lake(cfg, depth_data))
        except Exception as e:
            print(f"[{cfg.get('lake_slug')}] FAILED: {e}", file=sys.stderr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=2))
    print(f"\nDone. Index -> {OUT_DIR / 'index.json'}", file=sys.stderr)
    return 0 if len(index) == len(pilots) else 1


if __name__ == "__main__":
    sys.exit(main())
