"""Shared download helpers for the external-data rebuild.

* Generic User-Agent only (no personal name / email in any request).
* Idempotent: a file that already exists and whose sha256 matches the sha256
  recorded in the source's download_manifest.json is not fetched again unless
  ``force=True``.
* Every attempt (success, skip or failure) is recorded in
  ``data/external/<source>/metadata/download_manifest.json`` with URL, query
  parameters, UTC timestamp, HTTP status, message, sha256, size, license/terms
  and filters. Failures are recorded, never papered over with hand-typed data.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

USER_AGENT = "Mozilla/5.0 (compatible; academic-research-script)"
REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
TIMEOUT = 180


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_dirs(source: str) -> dict[str, Path]:
    base = EXTERNAL_DIR / source
    if base.resolve() == EXTERNAL_DIR.resolve():
        raise ValueError("source must be a subdirectory of data/external")
    dirs = {k: base / k for k in ("raw", "processed", "mappings", "metadata")}
    for k in ("raw", "metadata"):
        dirs[k].mkdir(parents=True, exist_ok=True)
    return dirs


def manifest_path(source: str) -> Path:
    return source_dirs(source)["metadata"] / "download_manifest.json"


def load_manifest(source: str) -> dict[str, Any]:
    p = manifest_path(source)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"source": source, "user_agent": USER_AGENT, "entries": {}}


def save_manifest(source: str, manifest: dict[str, Any]) -> None:
    manifest["last_updated_utc"] = utc_now()
    p = manifest_path(source)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def fetch(
    source: str,
    entry: str,
    url: str,
    filename: str,
    *,
    params: dict[str, Any] | None = None,
    method: str = "GET",
    json_body: Any = None,
    license_terms: str = "",
    filters: dict[str, Any] | None = None,
    notes: str = "",
    force: bool = False,
    validate=None,
) -> dict[str, Any]:
    """Download ``url`` into data/external/<source>/raw/<filename>.

    ``validate(bytes) -> str | None`` may return an error message for a
    response that is HTTP 200 but not usable (e.g. an HTML error page); the
    attempt is then recorded as failed and the file is not written.
    Returns the manifest entry.
    """
    dirs = source_dirs(source)
    out = dirs["raw"] / filename
    manifest = load_manifest(source)
    prev = manifest["entries"].get(entry)

    if (not force and prev and prev.get("status") == "ok" and out.exists()
            and prev.get("sha256") == sha256_file(out)):
        prev["last_checked_utc"] = utc_now()
        prev["last_action"] = "skipped: file exists with matching sha256 (use --force to re-download)"
        save_manifest(source, manifest)
        print(f"[skip] {entry}: {rel(out)} (sha256 matches manifest)")
        return prev

    rec: dict[str, Any] = {
        "url": url,
        "method": method,
        "params": params or {},
        "json_body": json_body,
        "filters": filters or {},
        "license_terms": license_terms,
        "notes": notes,
        "download_timestamp_utc": utc_now(),
        "local_path": rel(out),
    }
    try:
        if method == "POST":
            r = requests.post(url, json=json_body, params=params,
                              headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
        else:
            r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT},
                             timeout=TIMEOUT)
        rec["http_status"] = r.status_code
        rec["final_url"] = r.url
        rec["content_type"] = r.headers.get("Content-Type", "")
        problem = None
        if r.status_code != 200:
            problem = f"HTTP {r.status_code}: {r.text[:300].strip()}"
        elif validate is not None:
            problem = validate(r.content)
        if problem:
            rec.update(status="failed", message=problem, sha256=None, bytes=None)
            rec["local_path"] = None
            print(f"[fail] {entry}: {problem[:160]}")
        else:
            out.write_bytes(r.content)
            rec.update(status="ok", message="downloaded", sha256=sha256_file(out),
                       bytes=out.stat().st_size)
            print(f"[ok]   {entry}: {rel(out)} ({rec['bytes']} bytes)")
    except requests.RequestException as exc:  # network error
        rec.update(status="failed", http_status=None, message=f"{type(exc).__name__}: {exc}",
                   sha256=None, bytes=None, local_path=None)
        print(f"[fail] {entry}: {rec['message'][:160]}")

    rec["last_action"] = "downloaded" if rec["status"] == "ok" else "attempt failed"
    # Keep a previous good download on disk if a forced re-download fails.
    if rec["status"] != "ok" and prev and prev.get("status") == "ok" and out.exists():
        prev.setdefault("failed_refresh_attempts", []).append(
            {k: rec[k] for k in ("download_timestamp_utc", "http_status", "message")})
        manifest["entries"][entry] = prev
    else:
        manifest["entries"][entry] = rec
    save_manifest(source, manifest)
    return manifest["entries"][entry]


def looks_like_csv(header_token: str):
    def _v(content: bytes):
        head = content[:2000].decode("utf-8-sig", errors="replace")
        if header_token not in head:
            return f"response does not look like the expected CSV (missing '{header_token}'): {head[:200]!r}"
        return None
    return _v
