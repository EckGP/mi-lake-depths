# mi-lake-depths — TackleAI data extraction pipelines

Local-LLM-driven extraction of MI fishing data for the TackleAI / LureX app.
Three pipelines, all using Ollama + Qwen2.5-VL on your own GPU. No API keys, no per-request fees.

| Pipeline | What it extracts | Source | Runtime (RTX 3070) |
|---|---|---|---|
| **Lake depths** | `max_depth_ft` per lake | MI DNR archived contour PDFs | ~3–4 hr (~2,700 PDFs) |
| **Fishery survey** | species, abundance, stocking per lake | MI DNR Status of the Fishery Resource Reports | ~2–3 hr (~459 PDFs) |
| **Regulations** | statewide species rules + lake exceptions | MI Annual Fishing Guide (one PDF) | ~30 min |

## Run it on the 3070 PC with one Claude Code prompt

Open Claude Code in any directory on the PC and paste this all-in-one prompt:

> Set up and run all three TackleAI extraction pipelines from https://github.com/EckGP/mi-lake-depths .
> Steps:
> 1. Clone the repo into the current directory and `cd` into it.
> 2. Install Ollama if not already (https://ollama.com/download). Make sure `ollama serve` is running, and run `ollama pull qwen2.5vl:7b`.
> 3. Create a Python 3.10+ venv at `.venv`, activate it, install `requirements.txt`. Make sure `poppler` is on PATH (Windows: download poppler-windows from https://github.com/oschwartz10612/poppler-windows/releases and add its `bin/` to PATH; Linux: `sudo apt install poppler-utils`).
>
> 4. **Lake depths pipeline (~3–4 hr)**:
>    - `python src/download.py` — pulls ~2,700 MI DNR lake-contour PDFs (~1 GB, resumable).
>    - `python src/extract_depth_llm.py --pilots-only` — sanity check on 5 known lakes.
>    - If 3+ of 5 within ±15% of expected, run full `python src/extract_depth_llm.py`.
>    - Output: `data/processed/depth_llm_results.jsonl`.
>
> 5. **Fishery survey pipeline (~2–3 hr)**:
>    - `python src/pull_sfr_index.py` — scrapes the MI DNR SFR landing page (459 reports). Fast.
>    - `python src/download_sfr_pdfs.py` — downloads all 459 PDFs (~few hundred MB).
>    - `python src/extract_sfr_llm.py` — extracts species/abundance/stocking from each.
>    - `python src/merge_sfr_results.py` — joins to lake set.
>    - Outputs: `data/processed/mi_sfr_results.jsonl` (raw) + `data/processed/mi_lake_fishery.json` (merged for app).
>
> 6. **Regulations pipeline (~30 min)**:
>    - `python src/extract_regulations_llm.py` — auto-downloads the 2026 MI Fishing Guide PDF and extracts statewide rules + exceptions per page.
>    - Output: `data/processed/mi_regulations.json`.
>
> 7. When all three complete, report the row counts in each output file. Then tell me where to copy the three result files (`depth_llm_results.jsonl`, `mi_lake_fishery.json`, `mi_regulations.json`) so I can integrate them.

Claude Code drives everything.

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
