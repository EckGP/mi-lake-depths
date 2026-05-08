"""Extract real depth data from each lake's bathymetric PDF using a local
vision LLM via Ollama (free, runs on the user's GPU).

Tested against Qwen2.5-VL 7B but works with any Ollama vision model
(pass `--model llama3.2-vision:11b` etc.).

For each lake:
  1. Render PDF page 1 to a JPEG (downsampled to ~1024px longest side).
  2. POST to {ollama_url}/api/chat with the image + a strict-JSON prompt.
  3. Parse the response into {max_depth_ft, deep_anchors, confidence, notes}.
  4. Append to depth_llm_results.jsonl.

Resumable: skip lakes already present in the output file.

Performance on RTX 3070 + qwen2.5vl:7b:  ~3-5 sec per lake.
Performance on M2 Mac (16GB) + qwen2.5vl:7b:  ~10-30 sec per lake.

Usage:
  # On the same machine as Ollama (default):
  python extract_depth_llm.py

  # If Ollama is on another machine on your LAN:
  python extract_depth_llm.py --ollama-url http://192.168.1.42:11434

  # Test on the 5 pilots first:
  python extract_depth_llm.py --pilots-only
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
LAKES_PATH = ROOT / "data" / "processed" / "mi_lakes_geocoded.json"
PDF_DIR = ROOT / "data" / "pdfs" / "mi"
OUT_PATH = ROOT / "data" / "processed" / "depth_llm_results.jsonl"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"

# Render the PDF at modest DPI then downscale — vision models work well at
# ~1024px and it's much faster than huge images.
RENDER_DPI = 150
MAX_DIM = 1280

# Pilot lakes (gnis_feature_id) — we know real depths for these, so the
# extractor can self-validate when --pilots-only is set.
PILOT_TRUTH = {
    "628664": ("Houghton Lake", 20),
    "628219": ("Higgins Lake", 135),
    "1618893": ("Burt Lake", 75),
    "633106": ("Mullett Lake", 145),
    "628741": ("Hubbard Lake", 85),
}

PROMPT = """This image is a bathymetric (depth) survey map of a lake. Depths are shown in feet using curving contour lines, with small numerical labels along each contour.

Look at every contour label you can read inside the lake outline. Identify:
1. The MAXIMUM depth shown — i.e. the largest contour value labeled anywhere on the map.
2. The approximate location of the deepest area within the lake's bounding box, as fractions where x=0 is the WEST edge, x=1 is EAST, y=0 is SOUTH, y=1 is NORTH.
3. Whether the lake has multiple distinct deep basins (e.g. a bilobal or multi-pool layout). If so, give an anchor for each.

Notes for accuracy:
- Some maps show depth in feet labeled like 20', 35, 50ft etc.
- The deepest contour is often a tightly-nested innermost loop with a single label.
- Ignore anything outside the lake outline (title block, drainage area, roads).
- If you cannot read any contour labels, return max_depth_ft: null.

Respond with JSON ONLY, no prose, in exactly this schema:
{
  "max_depth_ft": <integer or null>,
  "deep_anchors": [[<x_frac>, <y_frac>]],
  "confidence": "high" | "medium" | "low",
  "notes": "<one short sentence>"
}"""


def render_pdf_to_jpeg_b64(pdf_path: Path) -> str:
    img = convert_from_path(str(pdf_path), dpi=RENDER_DPI, first_page=1, last_page=1)[0]
    if max(img.size) > MAX_DIM:
        scale = MAX_DIM / max(img.size)
        img = img.resize((int(img.size[0] * scale), int(img.size[1] * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_ollama(ollama_url: str, model: str, image_b64: str, timeout: int = 120) -> dict:
    """POST one chat request and parse the JSON-formatted response.

    Ollama's `format: "json"` constrains the model to emit valid JSON, so we
    just json.loads the message content directly.
    """
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [image_b64],
            },
        ],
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


def process_lake(row: dict, ollama_url: str, model: str) -> dict:
    started = time.time()
    pdf_path = PDF_DIR / row["county_slug"] / row["pdf_filename"]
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

    out = {**row, "status": "ok", "elapsed_s": round(time.time() - started, 2), "model": model}
    out.update({
        "max_depth_ft": result.get("max_depth_ft"),
        "deep_anchors": result.get("deep_anchors") or [],
        "confidence": result.get("confidence"),
        "notes": result.get("notes"),
    })
    if "_parse_error" in result:
        out["parse_error"] = True
        out["raw_response"] = result.get("raw")
    return out


def load_seen(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    seen = set()
    with out_path.open() as f:
        for line in f:
            try:
                seen.add(json.loads(line)["gnis_feature_id"])
            except Exception:
                pass
    return seen


def check_ollama(ollama_url: str, model: str) -> None:
    """Fast sanity check before we fan out hundreds of requests."""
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
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--pilots-only", action="store_true",
                        help="run only the 5 manually-verified lakes for accuracy testing")
    parser.add_argument("--workers", type=int, default=2,
                        help="parallel inference requests (Ollama loads model once and reuses)")
    args = parser.parse_args(argv)

    check_ollama(args.ollama_url, args.model)

    rows = json.loads(LAKES_PATH.read_text())
    if args.pilots_only:
        rows = [r for r in rows if r["gnis_feature_id"] in PILOT_TRUTH]
    elif args.start or args.limit:
        rows = rows[args.start: args.start + args.limit if args.limit else None]

    seen = load_seen(args.out)
    todo = [r for r in rows if r["gnis_feature_id"] not in seen]
    print(f"Extracting depth from {len(todo)} lakes via {args.model} @ {args.ollama_url}", file=sys.stderr)
    if seen:
        print(f"  ({len(seen)} already in {args.out}, skipping)", file=sys.stderr)

    counts = {"ok": 0, "missing_pdf": 0, "render_error": 0, "ollama_error": 0}
    started = time.time()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_lake, r, args.ollama_url, args.model): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                out.write(json.dumps(rec) + "\n"); out.flush()

                # Pilot accuracy print-out
                if args.pilots_only and rec["status"] == "ok":
                    truth = PILOT_TRUTH.get(rec["gnis_feature_id"])
                    if truth:
                        ok = "OK" if rec["max_depth_ft"] == truth[1] else "XX"
                        print(f"  {ok} {truth[0]:14s} got={rec['max_depth_ft']!s:<5} expected={truth[1]:<3} conf={rec['confidence']} ({rec['elapsed_s']}s)", file=sys.stderr)

                if not args.pilots_only and (i % 25 == 0 or i == len(todo)):
                    elapsed = time.time() - started
                    rate = i / max(elapsed, 0.01)
                    eta = (len(todo) - i) / max(rate, 0.01)
                    print(f"  [{i}/{len(todo)}] {counts} ({rate:.2f}/s, eta {int(eta/60)}m)", file=sys.stderr)

    elapsed = int(time.time() - started)
    print(f"\nDone in {elapsed//60}m {elapsed%60}s. {counts}", file=sys.stderr)
    print(f"Output -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
