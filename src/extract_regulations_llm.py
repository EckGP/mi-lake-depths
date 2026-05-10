"""Extract structured fishing-regulations data from MI's annual Fishing Guide
PDF using a local vision LLM via Ollama.

Same Ollama-based pattern as extract_depth_llm.py / extract_sfr_llm.py.

The MI Fishing Guide is one big PDF (~80-150 pages typically). We render
each page individually and extract per-species rules + lake-specific
exceptions, then merge.

Output JSON shape:
{
  "year": 2026,
  "statewide": {
    "<species>": {
      "season": "...",
      "minimum_size_in": null|number,
      "daily_limit": null|number,
      "possession_limit": null|number,
      "notes": "..."
    }
  },
  "exceptions": [
    {
      "water_body": "Houghton Lake",
      "species": "Walleye",
      "rule": "..."
    }
  ]
}

Stored at: data/processed/mi_regulations.json
Then uploaded to Firebase: depth_overlays/mi_regulations.json

Usage:
  # Download once:
  curl -o data/regulations/mi_2026_guide.pdf 'https://www.michigan.gov/dnr/-/media/Project/Websites/dnr/Documents/LED/digests/2026-Michigan-Fishing-Regulations_web_accessible.pdf'

  # Extract:
  python extract_regulations_llm.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import requests
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GUIDE_PDF = ROOT / "data" / "regulations" / "mi_fishing_guide.pdf"
PAGE_RESULTS = ROOT / "data" / "processed" / "mi_regulations_pages.jsonl"
MERGED_OUT = ROOT / "data" / "processed" / "mi_regulations.json"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"
RENDER_DPI = 150
MAX_DIM = 1280

GUIDE_URL = (
    "https://www.michigan.gov/dnr/-/media/Project/Websites/dnr/Documents/"
    "LED/digests/2026-Michigan-Fishing-Regulations_web_accessible.pdf"
)

PROMPT = """This image is one page of Michigan's annual statewide fishing-regulations guide.

Extract any structured rules you can read into JSON. The page may contain:
- A statewide species table (species name, season, size limit, daily limit, possession limit)
- Lake-specific or stream-specific exceptions
- Generic info text — return empty arrays/objects for those pages

Schema (JSON only, no prose):
{
  "page_kind": "statewide_table" | "exceptions" | "other",
  "statewide": [
    {
      "species": "<common name, e.g. 'Walleye'>",
      "season": "<exact text or null>",
      "minimum_size_in": <number or null>,
      "daily_limit": <number or null>,
      "possession_limit": <number or null>,
      "notes": "<brief, or null>"
    }
  ],
  "exceptions": [
    {
      "water_body": "<exact water-body name>",
      "county": "<county or null>",
      "species": "<species or null if applies to all>",
      "rule": "<one short sentence>"
    }
  ]
}

Rules:
- Use null for missing fields, never invent.
- If a species has multiple seasons (open/closed dates), put them all in `season`.
- Don't expand abbreviations — keep them as printed.
"""


def render_page_to_jpeg_b64(pdf_path: Path, page_num: int) -> str:
    img = convert_from_path(str(pdf_path), dpi=RENDER_DPI, first_page=page_num, last_page=page_num)[0]
    if max(img.size) > MAX_DIM:
        scale = MAX_DIM / max(img.size)
        img = img.resize((int(img.size[0] * scale), int(img.size[1] * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_ollama(ollama_url: str, model: str, image_b64: str, timeout: int = 180) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT, "images": [image_b64]}],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1},
    }
    r = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    body = r.json()
    content = body.get("message", {}).get("content", "")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"_parse_error": True, "raw": content[:500]}


def merge_pages(pages: list[dict], year: int) -> dict:
    """Combine per-page extractions into a single regulations.json."""
    statewide: dict[str, dict] = {}
    exceptions: list[dict] = []

    for p in pages:
        ext = p.get("extracted") or {}
        for sp in ext.get("statewide") or []:
            name = (sp.get("species") or "").strip()
            if not name:
                continue
            existing = statewide.get(name)
            # Merge — prefer non-null values from later pages.
            merged = dict(existing) if existing else {}
            for k, v in sp.items():
                if v is not None:
                    merged[k] = v
            statewide[name] = merged
        for ex in ext.get("exceptions") or []:
            if ex.get("water_body") or ex.get("species"):
                exceptions.append(ex)

    return {"year": year, "statewide": statewide, "exceptions": exceptions}


def check_ollama(ollama_url: str, model: str) -> None:
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=5)
        r.raise_for_status()
    except Exception as e:
        sys.exit(f"Cannot reach Ollama at {ollama_url}: {e}\n  Is `ollama serve` running?")
    available = [m["name"] for m in r.json().get("models", [])]
    if model not in available and not any(m.startswith(model + ":") for m in available):
        sys.exit(f"Model {model!r} not found in Ollama.\n  Pull it first: `ollama pull {model}`")


def download_guide(out: Path) -> None:
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading guide: {GUIDE_URL}", file=sys.stderr)
    r = requests.get(GUIDE_URL, timeout=120, stream=True,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with out.open("wb") as f:
        for chunk in r.iter_content(64 * 1024):
            f.write(chunk)
    print(f"  → {out} ({out.stat().st_size // 1024} KB)", file=sys.stderr)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--end-page", type=int)
    parser.add_argument("--guide", type=Path, default=GUIDE_PDF)
    args = parser.parse_args(argv)

    check_ollama(args.ollama_url, args.model)
    download_guide(args.guide)

    info = pdfinfo_from_path(str(args.guide))
    total_pages = info["Pages"]
    end_page = args.end_page or total_pages
    print(f"Guide has {total_pages} pages; processing {args.start_page}..{end_page}",
          file=sys.stderr)

    PAGE_RESULTS.parent.mkdir(parents=True, exist_ok=True)

    seen_pages: set[int] = set()
    if PAGE_RESULTS.exists():
        for line in PAGE_RESULTS.open():
            try:
                seen_pages.add(json.loads(line)["page"])
            except Exception:
                pass

    started = time.time()
    n_done = 0
    with PAGE_RESULTS.open("a", encoding="utf-8") as out:
        for page_num in range(args.start_page, end_page + 1):
            if page_num in seen_pages:
                continue
            try:
                image_b64 = render_page_to_jpeg_b64(args.guide, page_num)
            except Exception as e:
                row = {"page": page_num, "status": "render_error", "error": str(e)[:200]}
                out.write(json.dumps(row) + "\n"); out.flush()
                continue

            try:
                result = call_ollama(args.ollama_url, args.model, image_b64)
                row = {
                    "page": page_num,
                    "status": "ok",
                    "extracted": result if "_parse_error" not in result else None,
                    "parse_error": "_parse_error" in result,
                }
            except requests.RequestException as e:
                row = {"page": page_num, "status": "ollama_error", "error": str(e)[:200]}
            out.write(json.dumps(row) + "\n"); out.flush()
            n_done += 1
            if n_done % 5 == 0:
                elapsed = time.time() - started
                rate = n_done / max(elapsed, 0.01)
                remaining = (end_page - page_num)
                print(f"  page {page_num}/{end_page} ({rate:.2f}/s, eta {int(remaining/max(rate,0.01)/60)}m)",
                      file=sys.stderr)

    # Merge.
    pages: list[dict] = []
    if PAGE_RESULTS.exists():
        for line in PAGE_RESULTS.open():
            try:
                pages.append(json.loads(line))
            except Exception:
                continue
    merged = merge_pages([p for p in pages if p.get("status") == "ok"], args.year)
    MERGED_OUT.parent.mkdir(parents=True, exist_ok=True)
    MERGED_OUT.write_text(json.dumps(merged, indent=2))
    print(f"\nMerged {len(merged['statewide'])} statewide species rules and "
          f"{len(merged['exceptions'])} exceptions → {MERGED_OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
