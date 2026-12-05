"""Shared download helpers for the external-data rebuild (Track A).

* Honest, generic User-Agent naming this client only (no personal name or e-mail,
  no browser impersonation).
* Idempotent: a file that already exists and whose sha256 matches the sha256
  recorded in the source's manifest is not fetched again unless ``force=True``.
* Every attempt (success, skip or failure) is recorded in
  ``data/external/<source>/metadata/manifest.json`` with URL, query
  parameters, access timestamp (UTC), HTTP status, message, sha256, size,
  licence/terms and filters. Failures are recorded, never papered over with
  hand-typed data, and never worked around (no alternative user agents, no
  mirrors): a refused download is reported with manual instructions.
* Never writes into a pre-existing data/external file: ``fetch`` refuses any
  target path listed in data/external/integrity/preexisting_files_sha256.json.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

USER_AGENT = "credit-default-risk-research-script/1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
INTEGRITY_MANIFEST = EXTERNAL_DIR / "integrity" / "preexisting_files_sha256.json"
TIMEOUT = 300


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def preexisting_paths() -> set[str]:
    """Repo-relative posix paths of files that existed before the rebuild."""
    if not INTEGRITY_MANIFEST.exists():
        return set()
    return set(json.loads(INTEGRITY_MANIFEST.read_text(encoding="utf-8"))["files"])


def assert_not_preexisting(path: Path) -> None:
    if rel(path) in preexisting_paths():
        raise PermissionError(f"refusing to write pre-existing external file {rel(path)}")


def source_dirs(source: str) -> dict[str, Path]:
    base = EXTERNAL_DIR / source
    if base.resolve() == EXTERNAL_DIR.resolve():
        raise ValueError("source must be a subdirectory of data/external")
    dirs = {k: base / k for k in ("raw", "processed", "metadata")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def manifest_path(source: str) -> Path:
    return source_dirs(source)["metadata"] / "manifest.json"


def load_manifest(source: str) -> dict[str, Any]:
    p = manifest_path(source)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"source": source, "user_agent": USER_AGENT, "entries": {}}


def save_manifest(source: str, manifest: dict[str, Any]) -> None:
    manifest["last_updated_utc"] = utc_now()
    manifest["user_agent"] = USER_AGENT
    p = manifest_path(source)
    assert_not_preexisting(p)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fetch(
    source: str,
    entry: str,
    url: str,
    filename: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    licence: str = "",
    licence_url: str = "",
    filters: dict[str, Any] | None = None,
    notes: str = "",
    manual_instructions: str = "",
    force: bool = False,
    validate: Callable[[bytes], str | None] | None = None,
) -> dict[str, Any]:
    """Download ``url`` into data/external/<source>/raw/<filename>.

    ``validate(bytes) -> str | None`` may return an error message for a
    response that is HTTP 200 but not usable (e.g. an HTML error page); the
    attempt is then recorded as failed and the file is not written.
    A file placed manually at the expected path (after a refused download)
    is registered as ``status=manual`` with its sha256.
    Returns the manifest entry.
    """
    dirs = source_dirs(source)
    out = dirs["raw"] / filename
    assert_not_preexisting(out)
    manifest = load_manifest(source)
    prev = manifest["entries"].get(entry)

    if (not force and prev and prev.get("status") in ("ok", "manual") and out.exists()
            and prev.get("sha256") == sha256_file(out)):
        prev["last_checked_utc"] = utc_now()
        prev["last_action"] = "skipped: file exists with matching sha256 (use --force to re-download)"
        save_manifest(source, manifest)
        print(f"[skip] {entry}: {rel(out)} (sha256 matches manifest)")
        return prev

    base = {
        "url": url,
        "params": params or {},
        "filters": filters or {},
        "licence": licence,
        "licence_url": licence_url,
        "notes": notes,
        "expected_path": rel(out),
    }
    if out.exists() and not force and not (prev and prev.get("status") == "ok"):
        # A file the user placed by hand after an automatic download was refused.
        rec = dict(base, status="manual", access_date_utc=None,
                   registered_utc=utc_now(), http_status=None,
                   message="file present on disk but not downloaded by this script "
                           "(assumed manual download); provenance per manual instructions",
                   sha256=sha256_file(out), bytes=out.stat().st_size, local_path=rel(out),
                   previous_attempt=prev)
        manifest["entries"][entry] = rec
        save_manifest(source, manifest)
        print(f"[manual] {entry}: registered {rel(out)}")
        return rec

    rec: dict[str, Any] = dict(base, access_date_utc=utc_now(), local_path=rel(out))
    try:
        hdr = {"User-Agent": USER_AGENT}
        hdr.update(headers or {})
        r = requests.get(url, params=params, headers=hdr, timeout=TIMEOUT)
        rec["http_status"] = r.status_code
        rec["final_url"] = r.url
        rec["content_type"] = r.headers.get("Content-Type", "")
        problem = None
        if r.status_code != 200:
            problem = f"HTTP {r.status_code}: {r.text[:300].strip()}"
        elif validate is not None:
            problem = validate(r.content)
        if problem:
            rec.update(status="failed", message=problem, sha256=None, bytes=None, local_path=None)
            if manual_instructions:
                rec["manual_instructions"] = manual_instructions
            print(f"[fail] {entry}: {problem[:160]}")
        else:
            out.write_bytes(r.content)
            rec.update(status="ok", message="downloaded", sha256=sha256_file(out),
                       bytes=out.stat().st_size)
            print(f"[ok]   {entry}: {rel(out)} ({rec['bytes']} bytes)")
    except requests.RequestException as exc:  # network error
        rec.update(status="failed", http_status=None, message=f"{type(exc).__name__}: {exc}",
                   sha256=None, bytes=None, local_path=None)
        if manual_instructions:
            rec["manual_instructions"] = manual_instructions
        print(f"[fail] {entry}: {rec['message'][:160]}")

    rec["last_action"] = "downloaded" if rec["status"] == "ok" else "attempt failed"
    # Keep a previous good download on disk if a forced re-download fails.
    if rec["status"] != "ok" and prev and prev.get("status") in ("ok", "manual") and out.exists():
        prev.setdefault("failed_refresh_attempts", []).append(
            {k: rec.get(k) for k in ("access_date_utc", "http_status", "message")})
        manifest["entries"][entry] = prev
    else:
        manifest["entries"][entry] = rec
    save_manifest(source, manifest)
    return manifest["entries"][entry]


def looks_like_csv(header_token: str) -> Callable[[bytes], str | None]:
    def _v(content: bytes) -> str | None:
        head = content[:2000].decode("utf-8-sig", errors="replace")
        if header_token not in head:
            return f"response does not look like the expected CSV (missing '{header_token}'): {head[:200]!r}"
        return None
    return _v


def looks_like_zip(content: bytes) -> str | None:
    return None if content[:2] == b"PK" else f"response is not a zip archive: {content[:120]!r}"
