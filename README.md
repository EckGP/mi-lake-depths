# mi-lake-depths

Extract real `max_depth_ft` from ~2,100 Michigan inland lake bathymetric PDFs using a local vision LLM (Ollama + Qwen2.5-VL). Free, runs on your own GPU, no API keys.

Pipeline source for **TackleAI / LureX**. Runtime ~2.5–4 hr on an RTX 3070; ~3–5 hr on a 16 GB Apple Silicon Mac.

## Run it on the 3070 PC with one Claude Code prompt

Open Claude Code in any directory on the PC and paste:

> Set up and run the depth extractor from https://github.com/EckGP/mi-lake-depths .
> Steps:
> 1. Clone the repo into the current directory and `cd` into it.
> 2. Install Ollama if it isn't installed (https://ollama.com/download), make sure `ollama serve` is running, and `ollama pull qwen2.5vl:7b`.
> 3. Create a Python 3.10+ venv at `.venv`, activate it, install `requirements.txt`. Make sure `poppler` is on PATH (Windows users: download poppler-windows from https://github.com/oschwartz10612/poppler-windows/releases and add its `bin/` to PATH; Linux users: `sudo apt install poppler-utils`).
> 4. Run `python src/download.py` — this downloads ~2,200 lake PDFs from michigan.gov DNR (~1 GB, takes ~25–30 min). Resumable.
> 5. Run `python src/extract_depth_llm.py --pilots-only` and report the accuracy on the 5 pilot lakes (Houghton 20', Higgins 135', Burt 75', Mullett 145', Hubbard 85').
> 6. If 3+ of 5 pilots are within ±15% of expected, run `python src/extract_depth_llm.py` for the full set (~3–4 hr). It's resumable; you can re-run if interrupted.
> 7. When complete, the output is at `data/processed/depth_llm_results.jsonl`. Tell me the final stats.

That's it. Claude Code does the rest.

## Manual setup (if you don't want to use Claude Code)

Same steps but you run them yourself. See [DOCS/local_llm_extractor.md](DOCS/local_llm_extractor.md) for the long-form version.

```sh
git clone https://github.com/EckGP/mi-lake-depths
cd mi-lake-depths

# 1. Ollama + model
ollama pull qwen2.5vl:7b

# 2. Python env
python -m venv .venv
.venv\Scripts\activate            # Windows
# OR:  source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt

# 3. Get the PDFs (~25-30 min, ~1 GB)
python src/download.py

# 4. Smoke test on the 5 pilots (we know real answers)
python src/extract_depth_llm.py --pilots-only

# 5. Full run (~3-4 hr on a 3070)
python src/extract_depth_llm.py
```

Output: `data/processed/depth_llm_results.jsonl` (one JSON object per lake).

## What's in the repo

| Path | Purpose |
|---|---|
| `src/extract_depth_llm.py` | The vision-LLM extractor — the main thing |
| `src/download.py` | Fetches the PDFs from michigan.gov DNR (rate-limited, resumable) |
| `src/harvest_mi.py` | Crawls the MI DNR site to build the lake list (already done; `mi_lakes.jsonl` is checked in) |
| `src/geocode_mi.py` | Joins scraped lakes against USGS GNIS for lat/long (already done; `mi_lakes_geocoded.json` is checked in) |
| `src/render_synthetic.py` / `src/bulk_render.py` | Render colored depth-band PNG overlays from polygon + extracted depth |
| `src/upload_overlays.py` | Push overlays to Firebase Storage (TackleAI internal — likely irrelevant on the PC) |
| `src/merge_depth_results.py` | Fold extractor output into `lake_depth_data.json` |
| `data/pilot_lakes.json` | 5 manually-verified lakes used as accuracy benchmark |
| `data/lake_depth_data.json` | Per-lake depth overrides (manual + extracted) |

## After the extractor finishes

Move `data/processed/depth_llm_results.jsonl` back to wherever you'll re-render the overlays. On the rendering machine:

```sh
python src/merge_depth_results.py     # fold extracted depths into lake_depth_data.json
python src/bulk_render.py             # re-renders only lakes whose depth changed
python src/upload_overlays.py         # uploads only changed PNGs (md5-skip)
```

## When you're done with this repo

```sh
gh repo delete EckGP/mi-lake-depths --yes
```
