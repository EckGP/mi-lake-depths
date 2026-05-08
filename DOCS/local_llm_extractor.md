# Local LLM depth extractor — setup + run guide

Extracts real `max_depth_ft` per lake from the bathymetric PDFs using a vision LLM running locally on your hardware. **Free, no API key.** Tuned for an RTX 3070 + Qwen2.5-VL 7B but works with any Ollama vision model.

Expected runtime: ~2.5–4 hr for all 2,097 lakes on a 3070.
Expected accuracy: ~75–85% on `max_depth_ft`.

---

## 1. Install Ollama on the 3070 PC

Windows or Linux: https://ollama.com/download — single installer, takes ~2 min.

After install, Ollama auto-starts and listens on `http://localhost:11434`. Verify:

```sh
curl http://localhost:11434/api/tags
# should return JSON with an empty "models" array if you haven't pulled any yet
```

## 2. Pull the vision model

```sh
ollama pull qwen2.5vl:7b
```

This downloads ~5 GB. Takes ~5 min on a decent connection. The 3070's 8 GB VRAM fits it comfortably with room for the image input.

If you hit memory issues, try the smaller `qwen2.5vl:3b` (~2.5 GB) — slightly worse accuracy but still beats OCR.

## 3. Get the pipeline + PDFs onto the 3070 PC

You need three things on the PC:

- `data-pipeline/src/extract_depth_llm.py` (the script)
- `data-pipeline/data/processed/mi_lakes_geocoded.json` (which lakes to process)
- `data-pipeline/data/pdfs/mi/` (the actual PDFs — about 2,200 files, ~1 GB total)

Easiest: **zip the whole `data-pipeline` directory and copy it.** From this Mac:

```sh
cd /Users/dt-gp-1/Developer/Justin/TackleAI/TackleAI
tar --exclude='data-pipeline/.venv' \
    --exclude='data-pipeline/data/raw' \
    --exclude='data-pipeline/data/overlays' \
    --exclude='data-pipeline/data/gnis' \
    -czf /tmp/data-pipeline.tar.gz data-pipeline/
# Then move /tmp/data-pipeline.tar.gz to the PC by whatever means
# (Dropbox, USB drive, scp, Tailscale, etc.)
```

Unpack on the PC into a working directory.

## 4. Set up Python on the PC

```sh
cd data-pipeline
python -m venv .venv
.venv\Scripts\activate              # Windows
# OR:  source .venv/bin/activate    # Linux

pip install requests pdf2image pillow
```

`pdf2image` needs **poppler** installed. Windows: download from https://github.com/oschwartz10612/poppler-windows/releases, unzip, add `bin\` to PATH. Linux: `sudo apt install poppler-utils`.

## 5. Smoke-test on the 5 pilots first (sanity check)

```sh
python src/extract_depth_llm.py --pilots-only
```

This runs against the 5 lakes we manually verified (Houghton 20', Higgins 135', Burt 75', Mullett 145', Hubbard 85'). Output looks like:

```
Extracting depth from 5 lakes via qwen2.5vl:7b @ http://localhost:11434
  OK Houghton Lake  got=20    expected=20  conf=high (3.4s)
  XX Burt Lake      got=72    expected=75  conf=medium (4.1s)
  ...
```

If 3+ are within ±10% of expected, the model is reading these scans well — proceed.
If most are nonsense, check that Ollama is using the GPU (`ollama ps` should show "100% GPU") and that the model loaded properly.

## 6. Full run (all 2,097 lakes)

```sh
python src/extract_depth_llm.py
```

It's resumable — if interrupted, re-run and it skips lakes already in `data/processed/depth_llm_results.jsonl`.

Progress prints every 25 lakes:
```
[25/2097] {'ok': 25} (0.32/s, eta 108m)
```

## 7. Copy results back to the Mac

When the run completes, move `data/processed/depth_llm_results.jsonl` back to this Mac, into the same path. Then on the Mac:

```sh
cd data-pipeline
.venv/bin/python src/merge_depth_results.py    # folds LLM depths into lake_depth_data.json
.venv/bin/python src/bulk_render.py            # re-renders only lakes whose depth changed
.venv/bin/python src/upload_overlays.py        # md5-skips unchanged, uploads the new ones
```

The map will pick up the updated overlays on next launch (or when you toggle Depth off/on).

---

## Troubleshooting

**"Cannot reach Ollama at http://localhost:11434"** → Ollama isn't running. On Windows it should auto-start; if not, `ollama serve` in a terminal.

**"Model qwen2.5vl:7b not found"** → run `ollama pull qwen2.5vl:7b` first.

**Slow throughput (<5 sec/lake)** → check `ollama ps` — model should be 100% on GPU. If on CPU, the GPU driver may need an update or the model spilled to RAM. Try `qwen2.5vl:3b`.

**Lots of "ollama_error"** → can happen if Ollama OOMs mid-run. The script is resumable; just re-run.

**Want to use the Mac instead?** Same script, same flags, just `pip install` and `ollama pull` on the Mac. M-series Macs run vision LLMs surprisingly well via Ollama's MLX-backed inference.
