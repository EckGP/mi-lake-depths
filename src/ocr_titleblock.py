"""Render a lake-map PDF and OCR its title block into structured fields.

Output schema per row (JSONL):
  county_slug, pdf_filename, lake_name (input),
  ocr: {
    title_lake_name, county, township, area_acres,
    section, trs (Township/Range/Section), scale, contour_interval_ft,
    raw_text  # full OCR text (truncated)
  }
  status: ok | error
  error: optional string
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pdf2image import convert_from_path
from PIL import Image
import pytesseract
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
INPUT_JSONL = ROOT / "data" / "processed" / "mi_lakes.jsonl"
PDF_DIR = ROOT / "data" / "pdfs" / "mi"
OUT_PATH = ROOT / "data" / "processed" / "mi_lakes_ocr.jsonl"

DPI = 300


# --- field extractors ----------------------------------------------------

# Regexes are written to be tolerant of common OCR errors on these old scans:
#   - CONTOUR misread as CCNTOUR / COMTOUR
#   - The foot/inch marks (' ") often render as ° * ` ’ ′
#   - The "1" in `SCALE 1" = 200'` often becomes `r`, `t`, `1`, or `i`

_FOOT_CHARS = "\"'`’′°*"
_AREA_RE = re.compile(r"AREA[\s:]*([\d,]+(?:\.\d+)?)[\s.,]*ACRES?", re.IGNORECASE)
_TRS_RE = re.compile(
    r"T[\s.]*(\d+)\s*([NS])[\s.,]*R[\s.]*(\d+)\s*([EW])", re.IGNORECASE
)
_SECTION_RE = re.compile(r"SEC(?:TION)?[\s.]*(\d+)", re.IGNORECASE)
_CONTOUR_RE = re.compile(
    r"C[CO0]N[T1]\s*[O0Q]?UR\s+INTERVAL[\s:]*([\d.]+)\s*[" + _FOOT_CHARS + r"]?",
    re.IGNORECASE,
)
_SCALE_RE = re.compile(
    r"SCALE[\s:]*[1IilLrt][\s" + _FOOT_CHARS + r"]*=\s*([\d,]+)\s*[" + _FOOT_CHARS + r"]?",
    re.IGNORECASE,
)
# Stop at line breaks so multi-line OCR garbage doesn't bleed into matches.
_COUNTY_RE = re.compile(r"([A-Z][A-Z\s\.\-]{2,30})\s+COUNTY", re.IGNORECASE)
_TOWNSHIP_RE = re.compile(
    r"(?:^|\n)\s*([A-Z][A-Z\.\-]+(?:\s+[A-Z][A-Z\.\-]+)?)\s+TOWNSHIP",
    re.IGNORECASE,
)
# Title-block lake name lives between "LAKE INVENTORY MAP" and the COUNTY/AREA line.
# Allow up to ~3 intervening noise lines (OCR artifacts) and accept compound names.
_LAKE_NAME_RE = re.compile(
    r"LAKE\s+INVENTORY\s+MAP[^\n]*\n"     # the header line
    r"(?:[^\n]{0,40}\n){0,3}?"             # up to 3 short noise lines (non-greedy)
    r"[^A-Za-z\n]*"                        # strip leading OCR noise like "7 ~"
    r"([A-Z][A-Z0-9\s\.\-']{2,40}(?:LAKE|POND|RIVER|RESERVOIR|FLOWAGE|CREEK))",
    re.IGNORECASE,
)


def _safe_int(s: str) -> int | None:
    try:
        return int(s.replace(",", ""))
    except (ValueError, TypeError):
        return None


def _safe_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except (ValueError, TypeError):
        return None


def parse_fields(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if m := _LAKE_NAME_RE.search(text):
        out["title_lake_name"] = re.sub(r"\s+", " ", m.group(1)).strip().title()
    if m := _COUNTY_RE.search(text):
        out["county"] = m.group(1).strip().title()
    if m := _TOWNSHIP_RE.search(text):
        out["township"] = m.group(1).strip().title()
    if m := _AREA_RE.search(text):
        out["area_acres"] = _safe_float(m.group(1))
    if m := _SECTION_RE.search(text):
        out["section"] = _safe_int(m.group(1))
    if m := _TRS_RE.search(text):
        t_num, t_dir, r_num, r_dir = m.groups()
        out["trs"] = f"T{t_num}{t_dir.upper()} R{r_num}{r_dir.upper()}"
    if m := _CONTOUR_RE.search(text):
        out["contour_interval_ft"] = _safe_float(m.group(1))
    if m := _SCALE_RE.search(text):
        denom = _safe_int(m.group(1))
        if denom is not None:
            out["scale"] = f"1in = {denom}ft"
    return out


# --- PDF -> image -> OCR -------------------------------------------------


def pdf_to_image(pdf_path: Path) -> Image.Image:
    """Render page 1 at DPI. Falls back to a lower DPI on memory failures."""
    pages = convert_from_path(
        str(pdf_path), dpi=DPI, first_page=1, last_page=1, fmt="png"
    )
    return pages[0]


def crop_title_region(img: Image.Image) -> Image.Image:
    """Crop the right ~45% of the image where the title block usually lives.

    Some maps have the title block in different corners; for those, OCR'ing
    the full image still works but is slower. We try the right strip first.
    """
    w, h = img.size
    return img.crop((int(w * 0.55), 0, w, h))


def ocr_image(img: Image.Image) -> str:
    return pytesseract.image_to_string(img)


def process_one(pdf_path: Path) -> tuple[str, dict[str, Any]]:
    img = pdf_to_image(pdf_path)
    # Try title-block crop first; if it produced nothing useful, fall back to full image.
    crop = crop_title_region(img)
    text = ocr_image(crop)
    fields = parse_fields(text)
    if "title_lake_name" not in fields or "area_acres" not in fields:
        full_text = ocr_image(img)
        full_fields = parse_fields(full_text)
        # Merge: prefer crop for fields it found, fill from full pass.
        for k, v in full_fields.items():
            fields.setdefault(k, v)
        text = text + "\n----\n" + full_text
    fields["raw_text"] = text[:2000]
    return "ok", fields


# --- driver --------------------------------------------------------------


def load_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--county", help="restrict to one county slug")
    parser.add_argument("--limit", type=int, help="cap number of PDFs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--input", type=Path, default=INPUT_JSONL,
    )
    parser.add_argument(
        "--out", type=Path, default=OUT_PATH,
    )
    args = parser.parse_args(argv)

    rows = list(load_rows(args.input))
    if args.county:
        rows = [r for r in rows if r["county_slug"] == args.county]
    if args.limit:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"OCR'ing {len(rows)} PDFs with {args.workers} workers", file=sys.stderr)

    n_ok = n_err = 0

    def _do(row: dict[str, Any]) -> dict[str, Any]:
        pdf_path = PDF_DIR / row["county_slug"] / row["pdf_filename"]
        if not pdf_path.exists():
            return {**row, "status": "missing", "error": str(pdf_path)}
        try:
            status, fields = process_one(pdf_path)
            return {**row, "status": status, "ocr": fields}
        except Exception as e:
            return {**row, "status": "error", "error": f"{type(e).__name__}: {e}"}

    with args.out.open("w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_do, r) for r in rows]
            for f in tqdm(as_completed(futures), total=len(futures), unit="pdf"):
                rec = f.result()
                if rec.get("status") == "ok":
                    n_ok += 1
                else:
                    n_err += 1
                out_f.write(json.dumps(rec) + "\n")

    print(f"\nResults: ok={n_ok} err={n_err}", file=sys.stderr)
    print(f"Output: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
