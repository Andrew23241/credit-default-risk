"""Idempotent dispatcher for the Track A external-data downloads.

For every source in scripts/external/sources.py it downloads into a NEW
subfolder data/external/<source>/raw/ and records URL, parameters, access date
(UTC), licence, HTTP status and sha256 in data/external/<source>/metadata/manifest.json.

* A file already present with the sha256 recorded in the manifest is skipped.
* A refused download (HTTP 403, authentication, empty result) is recorded as
  ``failed`` with the server's message and, where relevant, manual instructions.
  It is NOT retried with another User-Agent or a mirror.
* The Czech macro files downloaded in step A3 (data/external/macro_cze/raw/) are
  NOT re-downloaded or rewritten. ``--source macro_cze`` only verifies them
  against data/external/integrity/preexisting_files_sha256.json and writes their
  provenance to data/external/macro_cze_processed/metadata/manifest.json.

Usage:
    .venv/Scripts/python.exe scripts/download_external_data.py [--source all|ilostat_cze|bls_oews|oecd_cze|macro_cze] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.external import download_utils as du  # noqa: E402
from scripts.external.sources import SOURCES  # noqa: E402


def _validator(spec):
    if spec is None:
        return None
    kind, token = spec
    if kind == "csv":
        return du.looks_like_csv(token)
    if kind == "zip":
        return du.looks_like_zip
    raise ValueError(kind)


def run_downloads(selected: str, force: bool) -> list[dict]:
    results = []
    for s in SOURCES:
        if selected not in ("all", s["source"]):
            continue
        rec = du.fetch(
            s["source"], s["entry"], s["url"], s["filename"],
            params=s.get("params"), headers=s.get("headers"),
            licence=s["licence"], licence_url=s["licence_url"],
            filters=dict(s.get("filters", {}), description=s["description"]),
            notes=s.get("notes", ""), manual_instructions=s.get("manual_instructions", ""),
            force=force, validate=_validator(s.get("validate")))
        results.append({"source": s["source"], "entry": s["entry"], "status": rec.get("status"),
                        "http_status": rec.get("http_status"),
                        "message": (rec.get("last_action") or rec.get("message") or "")[:200]
                        + ("" if rec.get("status") != "failed" else f" | {rec.get('message', '')[:150]}")})
    return results


def register_macro() -> list[dict]:
    """Verify (never rewrite) the A3 macro raw files and record their provenance."""
    from scripts.external.macro_sources import _sources as macro_defs

    integrity = json.loads(du.INTEGRITY_MANIFEST.read_text(encoding="utf-8"))["files"]
    raw = du.EXTERNAL_DIR / "macro_cze" / "raw"
    man = du.load_manifest("macro_cze_processed")
    man["note"] = ("Provenance of files downloaded in step A3 by scripts/external/macro_sources.py "
                   "into data/external/macro_cze/raw/. The original A3 manifest is not on disk, so "
                   "the access date below is the file modification time (UTC), not a logged timestamp. "
                   "A3 used the User-Agent 'Mozilla/5.0 (compatible; academic-research-script)'; "
                   "from A4 on the honest client name in user_agent is used.")
    out = []
    for d in macro_defs():
        if not d.get("filename"):
            man["entries"][d["id"]] = {"url": d["url"], "status": "not_downloaded",
                                       "message": d.get("license_note", ""), "licence_url": d["terms_url"]}
            out.append({"source": "macro_cze", "entry": d["id"], "status": "not_downloaded"})
            continue
        p = raw / d["filename"]
        key = du.rel(p)
        if not p.exists():
            rec = {"status": "missing", "url": d["url"], "expected_path": key}
        else:
            h = du.sha256_file(p)
            mtime = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rec = {"status": "ok" if integrity.get(key, {}).get("sha256") == h else "sha256_mismatch",
                   "url": d["url"], "provider": d["provider"], "series_id": d["series_id"],
                   "description": d["description"], "filters": d["filters"],
                   "licence": d["license_note"], "licence_url": d["terms_url"],
                   "access_date_utc": mtime, "access_date_basis": "file mtime (A3 manifest not on disk)",
                   "local_path": key, "sha256": h, "bytes": p.stat().st_size,
                   "integrity_sha256": integrity.get(key, {}).get("sha256")}
        man["entries"][d["id"]] = rec
        out.append({"source": "macro_cze", "entry": d["id"], "status": rec["status"]})
        print(f"[{rec['status']}] macro_cze/{d['id']}")
    du.save_manifest("macro_cze_processed", man)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="all",
                    choices=["all", "ilostat_cze", "bls_oews", "oecd_cze", "macro_cze"])
    ap.add_argument("--force", action="store_true", help="re-download even if sha256 matches")
    a = ap.parse_args(argv)
    results = []
    if a.source != "macro_cze":
        results += run_downloads(a.source, a.force)
    if a.source in ("all", "macro_cze"):
        results += register_macro()
    print("\nsummary:")
    for r in results:
        print(f"  {r['source']:<20} {r['entry']:<22} {r['status']:<15} {r.get('http_status') or ''} {r.get('message', '')[:90]}")
    n_fail = sum(r["status"] in ("failed", "missing", "sha256_mismatch") for r in results)
    print(f"{len(results)} entries, {n_fail} failed/missing (failures are recorded, not fabricated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
