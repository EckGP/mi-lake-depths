"""Extract max_depth_ft from each lake's bathymetric PDF using OCR (free, fast).

Strategy:
  1. Render PDF page 1 at high DPI.
  2. Mask out the title-block region (configurable per-lake or auto-skip top-right corner).
  3. Run Tesseract in sparse-text mode to harvest every number-like token + its confidence.
  4. Filter candidates to plausible depth values (1-500 ft) and confidence > threshold.
  5. The largest surviving value is our max_depth estimate.

Confidence levels:
  high     - 5+ depth-like numbers found, OCR confidence > 70 on max
  medium   - 2-4 depth-like numbers found
  low      - 0-1 depth-like numbers found (the LLM pass should retry these)
  failed   - PDF render or OCR errored

Output: data/processed/depth_ocr_results.jsonl  (one row per lake)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
LAKES_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
PDF_DIR = ROOT / "data" / "pdfs" / "mi"
OUT_PATH = ROOT / "data" / "processed" / "depth_ocr_results.jsonl"

DPI = 300
MIN_DEPTH = 1
MAX_DEPTH = 500    # MI inland lakes don't exceed this in feet
MIN_CONF = 35      # tesseract conf in 0-100; below this is mostly garbage
NUMBER_RE = re.compile(r"^-?(\d{1,3})(?:[''`’]|ft)?$")


def render_pdf(pdf_path: Path) -> Image.Image:
    pages = convert_from_path(str(pdf_path), dpi=DPI, first_page=1, last_page=1)
    return pages[0]


def preprocess(img: Image.Image) -> Image.Image:
    """Boost contrast + lightly sharpen so OCR can find faint contour labels.

    Note: heavy preprocessing tends to hurt these scans more than it helps —
    they have hand-drawn contour lines that thresholding turns into solid blobs.
    Modest sharpening is a sweet spot.
    """
    g = img.convert("L")
    return g.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=2))


def mask_title_block(img: Image.Image) -> Image.Image:
    """Wipe out the upper-right ~30% × 25% region (where most title blocks live)
    so we don't pick up "AREA 17,360 ACRES"-type numbers as depths.
    """
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    draw.rectangle([(int(w * 0.70), 0), (w, int(h * 0.25))], fill=255)
    return img


def extract_one(pdf_path: Path) -> dict:
    started = time.time()
    img = render_pdf(pdf_path)
    img = preprocess(img)
    img = mask_title_block(img)

    data = pytesseract.image_to_data(img, config="--psm 11", output_type=pytesseract.Output.DICT)
    candidates: list[tuple[int, float]] = []
    for i, txt in enumerate(data["text"]):
        if not txt or not txt.strip():
            continue
        m = NUMBER_RE.match(txt.strip())
        if not m:
            continue
        try:
            val = int(m.group(1))
        except ValueError:
            continue
        if not (MIN_DEPTH <= val <= MAX_DEPTH):
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, KeyError):
            continue
        if conf < MIN_CONF:
            continue
        candidates.append((val, conf))

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    elapsed = time.time() - started

    if not candidates:
        return {"max_depth_ft": None, "candidate_count": 0, "ocr_confidence": 0, "confidence": "low", "elapsed_s": elapsed}

    top_val, top_conf = candidates[0]
    n = len(candidates)
    if n >= 5 and top_conf >= 70:
        bucket = "high"
    elif n >= 2:
        bucket = "medium"
    else:
        bucket = "low"
    return {
        "max_depth_ft": top_val,
        "candidate_count": n,
        "ocr_confidence": top_conf,
        "confidence": bucket,
        "top_candidates": candidates[:8],
        "elapsed_s": elapsed,
    }


def process_one(row: dict) -> dict:
    pdf_path = PDF_DIR / row["county_slug"] / row["pdf_filename"]
    if not pdf_path.exists():
        return {**row, "status": "missing_pdf"}
    try:
        result = extract_one(pdf_path)
        return {**row, "status": "ok", **result}
    except Exception as e:
        return {**row, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--resume", action="store_true",
                        help="skip lakes already in --out")
    args = parser.parse_args(argv)

    rows = json.loads(LAKES_PATH.read_text())
    if args.start or args.limit:
        rows = rows[args.start: args.start + args.limit if args.limit else None]

    seen: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["gnis_feature_id"])
                except Exception:
                    pass
        print(f"Resuming, {len(seen)} already processed", file=sys.stderr)

    todo = [r for r in rows if r["gnis_feature_id"] not in seen]
    print(f"OCR-extracting depth from {len(todo)} PDFs ({args.workers} workers)", file=sys.stderr)

    counts = {"ok": 0, "missing_pdf": 0, "error": 0}
    confidence_counts = {"high": 0, "medium": 0, "low": 0}
    started = time.time()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, r): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                if rec["status"] == "ok":
                    confidence_counts[rec["confidence"]] += 1
                out.write(json.dumps(rec) + "\n"); out.flush()
                if i % 50 == 0 or i == len(todo):
                    elapsed = time.time() - started
                    rate = i / max(elapsed, 0.01)
                    eta = (len(todo) - i) / max(rate, 0.01)
                    print(f"  [{i}/{len(todo)}] {counts} conf={confidence_counts} ({rate:.1f}/s, eta {int(eta)}s)", file=sys.stderr)

    print(f"\nDone in {int(time.time()-started)}s.", file=sys.stderr)
    print(f"  Status: {counts}", file=sys.stderr)
    print(f"  Confidence: {confidence_counts}", file=sys.stderr)
    print(f"  Output: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
