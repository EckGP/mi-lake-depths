"""Extract structured fishery-survey data from Status of the Fishery Resource
PDFs using a local vision LLM via Ollama.

Same pattern as extract_depth_llm.py — tested with qwen2.5vl:7b.

For each PDF:
  1. Render page 1 to a JPEG (downsampled).
  2. POST to {ollama_url}/api/chat with the image + structured prompt.
  3. Parse {species: [...], summary, stocking_history} into a row.
  4. Append to mi_sfr_results.jsonl.

We only render page 1 to keep it fast; the SFR reports' summary / sampling
results are usually on the first 1-2 pages. For lakes with key data on
later pages, run with --pages 2 or 3.

Usage:
  python extract_sfr_llm.py --pilots-only          # 5 known pilots first
  python extract_sfr_llm.py                        # full set (~459 PDFs)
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
from pdf2image import convert_from_path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "processed" / "mi_sfr_index.jsonl"
PDF_DIR = ROOT / "data" / "sfr_pdfs"
OUT_PATH = ROOT / "data" / "processed" / "mi_sfr_results.jsonl"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"
RENDER_DPI = 150
MAX_DIM = 1280

PROMPT = """This image is page 1 of a Michigan DNR "Status of the Fishery Resource" report for one inland lake or river.

Extract the structured fishery-survey data shown. Read carefully and return JSON ONLY in this schema:

{
  "lake_name": "<exact lake or river name from the title>",
  "year_surveyed": <integer year or null>,
  "summary": "<one to two short sentences describing the overall fishery status>",
  "species": [
    {
      "name": "<common species name, e.g. 'Walleye', 'Largemouth Bass', 'Yellow Perch', 'Bluegill', 'Northern Pike'>",
      "abundance": "<exact word used: 'abundant', 'common', 'moderate', 'sparse', 'rare', or null if not stated>",
      "size_class_in": "<size range in inches if given, e.g. '8-14', or null>",
      "stocked": <true if the report says this species is stocked, false otherwise>,
      "notes": "<one short sentence with the most useful detail (year-class strength, growth rate, average catch, etc.)>"
    }
  ],
  "stocking_history": "<one short sentence summarizing recent stocking activity, or null>"
}

Rules:
- If a section is unreadable or missing, use null. Do not invent.
- Include every species mentioned in the survey results, even if abundance isn't stated.
- "abundance" must be one of those exact words or null. Don't paraphrase.
- Don't include units in numeric fields (year_surveyed = 2020, not "2020").
"""


def render_pdf_to_jpeg_b64(pdf_path: Path, page: int = 1) -> str:
    img = convert_from_path(str(pdf_path), dpi=RENDER_DPI, first_page=page, last_page=page)[0]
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


def process_one(row: dict, ollama_url: str, model: str) -> dict:
    started = time.time()
    pdf_filename = row["pdf_url"].rsplit("/", 1)[-1]
    pdf_path = PDF_DIR / pdf_filename
    if not pdf_path.exists():
        return {**row, "status": "missing_pdf"}
    try:
        image_b64 = render_pdf_to_jpeg_b64(pdf_path)
    except Exception as e:
        return {**row, "status": "render_error", "error": f"{type(e).__name__}: {e}"[:300]}

    try:
        result = call_ollama(ollama_url, model, image_b64)
    except requests.RequestException as e:
        return {**row, "status": "ollama_error", "error": f"{type(e).__name__}: {e}"[:300]}

    out = {
        **row,
        "status": "ok",
        "elapsed_s": round(time.time() - started, 2),
        "model": model,
        "extracted": result if "_parse_error" not in result else None,
    }
    if "_parse_error" in result:
        out["parse_error"] = True
        out["raw_response"] = result.get("raw")
    return out


def load_seen(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    seen = set()
    for line in out_path.open():
        try:
            seen.add(json.loads(line)["sfr_id"])
        except Exception:
            pass
    return seen


def check_ollama(ollama_url: str, model: str) -> None:
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=5)
        r.raise_for_status()
    except Exception as e:
        sys.exit(f"Cannot reach Ollama at {ollama_url}: {e}\n  Is `ollama serve` running?")
    available = [m["name"] for m in r.json().get("models", [])]
    if model not in available and not any(m.startswith(model + ":") for m in available):
        sys.exit(f"Model {model!r} not found in Ollama.\n  Pull it first: `ollama pull {model}`\n  Available: {available}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    check_ollama(args.ollama_url, args.model)

    rows = [json.loads(l) for l in INDEX_PATH.open() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    seen = load_seen(args.out)
    todo = [r for r in rows if r["sfr_id"] not in seen]
    print(f"Extracting fishery data from {len(todo)} SFR PDFs via {args.model} @ {args.ollama_url}",
          file=sys.stderr)
    if seen:
        print(f"  ({len(seen)} already in {args.out}, skipping)", file=sys.stderr)

    counts = {"ok": 0, "missing_pdf": 0, "render_error": 0, "ollama_error": 0}
    started = time.time()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, r, args.ollama_url, args.model): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                out.write(json.dumps(rec) + "\n")
                out.flush()
                if i % 10 == 0 or i == len(todo):
                    elapsed = time.time() - started
                    rate = i / max(elapsed, 0.01)
                    eta = (len(todo) - i) / max(rate, 0.01)
                    print(f"  [{i}/{len(todo)}] {counts} ({rate:.2f}/s, eta {int(eta/60)}m)",
                          file=sys.stderr)

    elapsed = int(time.time() - started)
    print(f"\nDone in {elapsed//60}m {elapsed%60}s. {counts}", file=sys.stderr)
    print(f"Output -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
