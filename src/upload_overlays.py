"""Upload depth-overlay assets to Firebase Storage using the locally-authenticated
firebase CLI's stored OAuth tokens.

Reads tokens from ~/.config/configstore/firebase-tools.json. If the access token
is expired, refreshes it via Google's OAuth endpoint using the public client ID
that firebase-tools uses.

Generates a top-level `index.json` containing every overlay's metadata + its
public download URL (pre-baked, so the app doesn't need a `getDownloadURL` call
per lake — critical for performance with thousands of overlays).

Resumable: skips files whose remote MD5 matches the local MD5 (Storage stores
md5Hash in object metadata).

Parallel: uploads several files at a time. Refreshes the access token when it
gets close to expiry (token lifetime is typically ~1 hour).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
OVERLAYS_DIR = ROOT / "data" / "overlays"
BUCKET = "tackleai-d45eb.firebasestorage.app"

CONFIG_PATH = Path.home() / ".config" / "configstore" / "firebase-tools.json"
# Public OAuth client id used by firebase-tools (well-documented constant).
FIREBASE_CLI_CLIENT_ID = (
    "563584335869-fgrhgmd47bqnekij5i8b5pr03ho849e6.apps.googleusercontent.com"
)
FIREBASE_CLI_CLIENT_SECRET = "j9iVZfS8kkCEFUPaAeJV0sAi"  # also public; embedded in firebase-tools

REFRESH_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = f"https://firebasestorage.googleapis.com/v0/b/{BUCKET}/o"


_token_lock = threading.Lock()
_cached_token: dict = {"access_token": None, "expires_at": 0}


def get_access_token() -> str:
    """Thread-safe access-token getter with on-demand refresh."""
    with _token_lock:
        now_ms = int(time.time() * 1000)
        if _cached_token["access_token"] and (_cached_token["expires_at"] - 60_000) > now_ms:
            return _cached_token["access_token"]

        if not CONFIG_PATH.exists():
            sys.exit(f"firebase-tools config not found at {CONFIG_PATH} — run `firebase login` first")
        cfg = json.loads(CONFIG_PATH.read_text())
        tokens = cfg.get("tokens") or {}
        access_token = tokens.get("access_token")
        refresh_token = tokens.get("refresh_token")
        expires_at_ms = tokens.get("expires_at", 0)

        if not access_token or (expires_at_ms - 60_000) < now_ms:
            if not refresh_token:
                sys.exit("No refresh token — run `firebase login --reauth`")
            print("Refreshing access token...", file=sys.stderr)
            r = requests.post(
                REFRESH_URL,
                data={
                    "client_id": FIREBASE_CLI_CLIENT_ID,
                    "client_secret": FIREBASE_CLI_CLIENT_SECRET,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            r.raise_for_status()
            new = r.json()
            access_token = new["access_token"]
            expires_at_ms = now_ms + int(new.get("expires_in", 3600)) * 1000
            tokens["access_token"] = access_token
            tokens["expires_at"] = expires_at_ms
            cfg["tokens"] = tokens
            CONFIG_PATH.write_text(json.dumps(cfg))

        _cached_token["access_token"] = access_token
        _cached_token["expires_at"] = expires_at_ms
        return access_token


def file_md5_b64(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode("ascii")


def remote_md5(remote_path: str) -> str | None:
    """Get the existing object's md5Hash from Firebase Storage metadata, or None if missing."""
    name_q = quote(remote_path, safe="")
    url = f"{UPLOAD_URL}/{name_q}"
    try:
        r = requests.get(url, headers={"Authorization": f"Bearer {get_access_token()}"}, timeout=30)
        if r.status_code == 200:
            return r.json().get("md5Hash")
    except requests.RequestException:
        pass
    return None


def public_download_url(remote_path: str) -> str:
    """Public-read URL (no auth token required since storage rules allow read)."""
    name_q = quote(remote_path, safe="")
    return f"https://firebasestorage.googleapis.com/v0/b/{BUCKET}/o/{name_q}?alt=media"


def upload_file(local_path: Path, remote_path: str, content_type: str, skip_if_unchanged: bool = True) -> str:
    """Upload one file. Returns "ok" / "skipped" / "fail:<reason>"."""
    if skip_if_unchanged:
        local_md5 = file_md5_b64(local_path)
        if remote_md5(remote_path) == local_md5:
            return "skipped"

    name_q = quote(remote_path, safe="")
    url = f"{UPLOAD_URL}?uploadType=media&name={name_q}"
    with local_path.open("rb") as f:
        body = f.read()
    try:
        r = requests.post(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {get_access_token()}",
                "Content-Type": content_type,
            },
            timeout=120,
        )
    except requests.RequestException as e:
        return f"fail:{type(e).__name__}"
    if not r.ok:
        return f"fail:{r.status_code} {r.text[:160]}"
    return "ok"


def build_index() -> list[dict]:
    """Walk every <slug>/bounds.json and assemble the top-level index.

    Slim form: only fields the app actually uses for rendering and
    tap-to-identify. `polygons_url` is omitted — the app reconstructs it
    from `lake_slug` (saves ~145 bytes/entry × 82k entries = ~12 MB).
    """
    KEEP = (
        "south", "west", "north", "east",
        "lake_slug", "lake_name",
        "max_depth_ft", "depth_source", "areasqkm",
    )
    entries: list[dict] = []
    for slug_dir in sorted(p for p in OVERLAYS_DIR.iterdir() if p.is_dir()):
        slug = slug_dir.name
        bounds_path = slug_dir / "bounds.json"
        polygons_path = slug_dir / "polygons.json"
        if not (bounds_path.exists() and polygons_path.exists()):
            continue
        full = json.loads(bounds_path.read_text())
        meta = {k: full[k] for k in KEEP if k in full}
        entries.append(meta)
    return entries


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-skip", action="store_true", help="upload even if md5 matches remote")
    parser.add_argument("--index-only", action="store_true", help="rebuild + upload index.json only")
    args = parser.parse_args(argv)

    if not OVERLAYS_DIR.exists():
        sys.exit(f"No overlays at {OVERLAYS_DIR}")

    # Always rebuild the top-level index from current on-disk state.
    index = build_index()
    index_path = OVERLAYS_DIR / "index.json"
    index_path.write_text(json.dumps(index, separators=(",", ":")))
    print(f"Built index with {len(index)} overlays ({index_path.stat().st_size//1024} KB)", file=sys.stderr)

    files: list[tuple[Path, str, str]] = [
        (index_path, "depth_overlays/index.json", "application/json"),
    ]
    if not args.index_only:
        for slug_dir in sorted(p for p in OVERLAYS_DIR.iterdir() if p.is_dir()):
            slug = slug_dir.name
            for fname, ctype in [
                ("polygons.json", "application/json"),
                ("overlay.png", "image/png"),
                ("bounds.json", "application/json"),
            ]:
                p = slug_dir / fname
                if p.exists():
                    files.append((p, f"depth_overlays/{slug}/{fname}", ctype))

    # Warm token before fanning out.
    get_access_token()

    print(f"Uploading {len(files)} files with {args.workers} workers", file=sys.stderr)
    counts = {"ok": 0, "skipped": 0, "fail": 0}
    failures: list[str] = []
    started = time.time()

    def _do(local: Path, remote: str, ctype: str) -> tuple[str, str]:
        return (remote, upload_file(local, remote, ctype, skip_if_unchanged=not args.no_skip))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_do, l, r, c) for l, r, c in files]
        for i, fut in enumerate(as_completed(futs), 1):
            remote, status = fut.result()
            if status == "ok":
                counts["ok"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            else:
                counts["fail"] += 1
                if len(failures) < 10:
                    failures.append(f"{remote}: {status}")
            if i % 100 == 0 or i == len(files):
                rate = i / max(time.time() - started, 0.01)
                print(f"  [{i}/{len(files)}] ok={counts['ok']} skip={counts['skipped']} fail={counts['fail']} ({rate:.1f}/s)", file=sys.stderr)

    print(f"\nDone in {int(time.time()-started)}s. {counts}", file=sys.stderr)
    if failures:
        print("First failures:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
    return 0 if counts["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
