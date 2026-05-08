"""Build depth-map overlays from MI lake PDFs for the in-app map.

Pipeline (per lake, driven by data/pilot_lakes.json):
  1. Look up the lake's NHD waterbody bbox by zero-padded gnis_id.
  2. Render the PDF page 1 to a high-res PNG.
  3. Crop to the lake region (per-lake pixel bbox, manually identified).
  4. Make near-white background transparent so the basemap shows through.
  5. Write overlay PNG + bounds JSON to data/overlays/<lake_slug>/

Config schema (pilot_lakes.json):
  [
    {
      "lake_slug": "houghton_lake",
      "gnis_id": "00628664",
      "county_slug": "roscommon",
      "pdf_filename": "HOUGHTON_LAKE.PDF",
      "lake_name": "Houghton Lake",
      "pixel_bbox": [x_min, y_min, x_max, y_max]   // in the rendered PNG at DPI below
    },
    ...
  ]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests
from pdf2image import convert_from_path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "data" / "pilot_lakes.json"
PDF_DIR = ROOT / "data" / "pdfs" / "mi"
OUT_DIR = ROOT / "data" / "overlays"

DPI = 200  # render resolution; pixel_bbox in config must use this DPI
NHD_QUERY_URL = (
    "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/9/query"
)
WHITE_THRESHOLD = 235  # pixels with all RGB >= this become transparent
MAX_OUTPUT_DIMENSION = 1500  # final overlay max width/height in px (mobile-appropriate)


def fetch_nhd_geometry(gnis_id: str) -> tuple[tuple[float, float, float, float], list[list[tuple[float, float]]]]:
    """Return ((south, west, north, east), [polygon, polygon, ...]).

    Each polygon is a list of (lat, lng) vertices forming a closed ring.
    Multi-feature lakes return all polygons; we only take outer rings (no holes).
    """
    params = {
        "where": f"gnis_id='{gnis_id}'",
        "outFields": "gnis_id,gnis_name,areasqkm",
        "f": "geojson",
        "returnGeometry": "true",
        "outSR": 4326,
    }
    r = requests.get(NHD_QUERY_URL, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data.get("features"):
        raise ValueError(f"No NHD waterbody for gnis_id={gnis_id}")

    polygons: list[list[tuple[float, float]]] = []
    lats: list[float] = []
    lngs: list[float] = []
    for f in data["features"]:
        geom = f["geometry"]
        # GeoJSON: Polygon = [outer_ring, hole, hole, ...]; MultiPolygon = [Polygon, Polygon, ...]
        if geom["type"] == "Polygon":
            rings = [geom["coordinates"][0]]  # outer ring only
        elif geom["type"] == "MultiPolygon":
            rings = [poly[0] for poly in geom["coordinates"]]
        else:
            continue
        for ring in rings:
            poly = [(pt[1], pt[0]) for pt in ring]  # (lat, lng)
            polygons.append(poly)
            for lat, lng in poly:
                lats.append(lat)
                lngs.append(lng)
    return ((min(lats), min(lngs), max(lats), max(lngs)), polygons)


def latlng_to_pixel(lat: float, lng: float, bounds: tuple[float, float, float, float], img_size: tuple[int, int]) -> tuple[float, float]:
    """Map a (lat, lng) to pixel (x, y) within an image pinned to bounds.

    bounds = (south, west, north, east). image_size = (width, height).
    Pixel y increases downward; lat increases northward, so y is flipped.
    """
    south, west, north, east = bounds
    w, h = img_size
    x = (lng - west) / (east - west) * w
    y = (north - lat) / (north - south) * h
    return (x, y)


def clip_to_polygons(img: Image.Image, polygons_latlng: list[list[tuple[float, float]]], bounds: tuple[float, float, float, float]) -> Image.Image:
    """Mask the image so only pixels inside one of the polygons keep their alpha.

    Polygon vertices are in (lat, lng); the image is pinned to `bounds`.
    """
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for poly in polygons_latlng:
        pixel_pts = [latlng_to_pixel(lat, lng, bounds, (w, h)) for lat, lng in poly]
        draw.polygon(pixel_pts, fill=255)
    rgba = np.array(img.convert("RGBA"))
    mask_arr = np.array(mask)
    # Final alpha = min(existing alpha, polygon mask) — only keep pixels that are
    # both non-white from make_transparent AND inside the lake polygon.
    rgba[..., 3] = np.minimum(rgba[..., 3], mask_arr)
    return Image.fromarray(rgba, "RGBA")


def make_transparent(img: Image.Image) -> Image.Image:
    """Make near-white pixels transparent so the basemap shows through."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    near_white = (arr[..., 0] >= WHITE_THRESHOLD) & (arr[..., 1] >= WHITE_THRESHOLD) & (arr[..., 2] >= WHITE_THRESHOLD)
    arr[near_white, 3] = 0
    return Image.fromarray(arr, "RGBA")


def apply_depth_colormap(img: Image.Image) -> Image.Image:
    """Recolor the scan as a blue depth ramp.

    Heuristic, NOT true depth extraction: darker grayscale pixels in the
    original survey shading (deeper water) become darker/cooler blue;
    lighter pixels become lighter/warmer blue. Out-of-water pixels
    (already alpha=0 from make_transparent) stay transparent.

    For real depth bands we'd need to vectorize contours and OCR depth
    labels — that's the deferred Phase-2 CV work.
    """
    rgba = np.array(img.convert("RGBA"))
    gray = rgba[..., :3].mean(axis=2).astype(np.float32)  # 0=black 255=white
    # Map gray -> a blue ramp.
    # Dark (deep): #0A2A4D  ->  Light (shallow): #C3E4FF
    deep = np.array([10, 42, 77], dtype=np.float32)
    shallow = np.array([195, 228, 255], dtype=np.float32)
    t = np.clip(gray / 255.0, 0, 1)[..., None]
    rgb = deep * (1 - t) + shallow * t
    out = np.zeros_like(rgba)
    out[..., :3] = rgb.astype(np.uint8)
    out[..., 3] = rgba[..., 3]  # preserve transparency from make_transparent
    return Image.fromarray(out, "RGBA")


def apply_mask_rects(img: Image.Image, rects_in_crop: list[list[int]]) -> Image.Image:
    """Make rectangular regions fully transparent (used to hide title blocks/legends)."""
    if not rects_in_crop:
        return img
    rgba = np.array(img.convert("RGBA"))
    for x0, y0, x1, y1 in rects_in_crop:
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(rgba.shape[1], x1); y1 = min(rgba.shape[0], y1)
        rgba[y0:y1, x0:x1, 3] = 0
    return Image.fromarray(rgba, "RGBA")


def process_lake(cfg: dict) -> dict:
    slug = cfg["lake_slug"]
    print(f"\n[{slug}] looking up NHD geometry (gnis_id={cfg['gnis_id']})", file=sys.stderr)
    bounds, polygons = fetch_nhd_geometry(cfg["gnis_id"])
    south, west, north, east = bounds
    print(f"[{slug}] {len(polygons)} polygon(s), bounds {south:.4f}..{north:.4f} / {west:.4f}..{east:.4f}", file=sys.stderr)
    time.sleep(0.5)

    pdf_path = PDF_DIR / cfg["county_slug"] / cfg["pdf_filename"]
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    print(f"[{slug}] rendering PDF at {DPI} DPI", file=sys.stderr)
    img = convert_from_path(str(pdf_path), dpi=DPI, first_page=1, last_page=1)[0]
    print(f"[{slug}] full PNG: {img.size}", file=sys.stderr)

    x0, y0, x1, y1 = cfg["pixel_bbox"]
    cropped = img.crop((x0, y0, x1, y1))
    print(f"[{slug}] cropped to: {cropped.size}", file=sys.stderr)

    transparent = make_transparent(cropped)
    masked = apply_mask_rects(transparent, cfg.get("mask_rects_in_crop", []))
    # Clip the cropped overlay to the actual lake polygon so the visible boundary
    # exactly matches the modern shoreline (instead of the PDF's raw bbox).
    clipped = clip_to_polygons(masked, polygons, bounds)
    colored = apply_depth_colormap(clipped)

    # Downscale for mobile delivery — tiles are drawn at most ~1000px at typical zoom.
    w, h = colored.size
    if max(w, h) > MAX_OUTPUT_DIMENSION:
        scale = MAX_OUTPUT_DIMENSION / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        colored = colored.resize(new_size, Image.LANCZOS)
        print(f"[{slug}] resized to: {colored.size}", file=sys.stderr)

    # Quantize to a 256-color palette while preserving alpha — typical 4-8x file size win
    # versus full RGBA on these depth-shaded overlays.
    quantized = colored.quantize(colors=256, method=Image.Quantize.FASTOCTREE)

    out_dir = OUT_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "overlay.png"
    quantized.save(png_path, optimize=True)

    bounds = {
        "south": south, "west": west, "north": north, "east": east,
        "lake_slug": slug,
        "lake_name": cfg["lake_name"],
        "gnis_id": cfg["gnis_id"],
        "county_slug": cfg["county_slug"],
        "source_pdf": cfg["pdf_filename"],
        "image_size_px": list(cropped.size),
    }
    (out_dir / "bounds.json").write_text(json.dumps(bounds, indent=2))

    size_kb = png_path.stat().st_size // 1024
    print(f"[{slug}] -> {png_path} ({size_kb} KB)", file=sys.stderr)
    print(f"[{slug}]    bbox lat/lng: {south:.4f}..{north:.4f}, {west:.4f}..{east:.4f}", file=sys.stderr)
    return bounds


def main() -> int:
    if not CONFIG_PATH.exists():
        print(f"Missing {CONFIG_PATH}", file=sys.stderr)
        return 1

    config = json.loads(CONFIG_PATH.read_text())
    print(f"Building overlays for {len(config)} lakes", file=sys.stderr)

    index = []
    for cfg in config:
        try:
            bounds = process_lake(cfg)
            index.append(bounds)
        except Exception as e:
            print(f"[{cfg.get('lake_slug')}] FAILED: {e}", file=sys.stderr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=2))
    print(f"\nWrote index for {len(index)} lakes -> {OUT_DIR / 'index.json'}", file=sys.stderr)
    return 0 if len(index) == len(config) else 1


if __name__ == "__main__":
    sys.exit(main())
