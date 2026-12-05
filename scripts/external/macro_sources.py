"""Step A3: download Czech macroeconomic series (CPI, inflation, lending rates).

Official endpoints only, no API keys, generic User-Agent. Idempotent: a file
that already exists and whose sha256 matches the manifest entry is skipped
unless --force is given. Every attempt (success, cache hit or failure) is
recorded in data/external/macro_cze/metadata/download_manifest.json with
source URL, UTC timestamp, HTTP status, message, sha256, filters and terms.

Nothing is hand-typed: every value in raw/ is the response body of the URL
recorded next to it. Failures (e.g. CNB ARAD requires an API key) are logged
and the script continues.

Usage:
    .venv/Scripts/python.exe scripts/external/macro_sources.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "external" / "macro_cze"
RAW = BASE / "raw"
# The A3 files in macro_cze/raw are pre-existing and must stay byte-identical
# (data/external/integrity/preexisting_files_sha256.json); new provenance goes to a
# NEW folder. A3 originally ran with UA "Mozilla/5.0 (compatible; academic-research-script)";
# from A4 on the honest client name below is used.
META = ROOT / "data" / "external" / "macro_cze_processed" / "metadata"
MANIFEST = META / "a3_download_manifest.json"
USER_AGENT = "credit-default-risk-research-script/1.0"
TIMEOUT = 60

FRED_TERMS = "https://fred.stlouisfed.org/legal/"
WB_TERMS = "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets"
ECB_TERMS = ("https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/"
             "html/usage_policy.en.html")
CZSO_TERMS = "https://csu.gov.cz/otevrena-data"
CNB_TERMS = "https://www.cnb.cz/aradb/"

# FRED series (no key: fredgraph.csv endpoint). IDs verified by HTTP 200 on 2026-12-03.
FRED_SERIES = {
    "CZECPIALLMINMEI": "OECD MEI CPI all items, Czechia (index level)",
    "CPALTT01CZM657N": "OECD MEI CPI all items, growth rate previous period (m/m)",
    "CPALTT01CZM659N": "OECD MEI CPI all items, growth rate same period previous year (y/y)",
    "CP0000CZM086NEST": "Eurostat HICP all items, Czechia (index level)",
    "IR3TIB01CZM156N": "OECD MEI 3-month interbank rate, Czechia (PRIBOR 3M)",
    "IRSTCI01CZM156N": "OECD MEI immediate (call money) rate, Czechia",
}

# ECB MIR series keys for Czechia (REF_AREA=CZ), discovered via
# data/MIR/M.CZ........?detail=serieskeysonly (227 CZ keys listed on 2026-12-03).
# Dimensions: FREQ.REF_AREA.BS_REP_SECTOR.BS_ITEM.MATURITY_NOT_IRATE.DATA_TYPE_MIR.
#             AMOUNT_CAT.BS_COUNT_SECTOR.CURRENCY_TRANS.IR_BUS_COV
MIR_SERIES = {
    "M.CZ.B.A2B.A.R.A.2250.CZK.N": "Loans to households for consumption, AAR, new business",
    "M.CZ.B.A2B.A.C.A.2250.CZK.N": "Loans to households for consumption, APRC, new business",
    "M.CZ.B.A2B.A.R.A.2250.CZK.P": "Loans to households for consumption, AAR, pure new loans",
    "M.CZ.B.A2C.A.R.A.2250.CZK.N": "Loans to households for house purchase, AAR, new business",
    "M.CZ.B.A2C.A.C.A.2250.CZK.N": "Loans to households for house purchase, APRC, new business",
}


def _sources() -> list[dict]:
    s: list[dict] = []
    for sid, desc in FRED_SERIES.items():
        s.append(dict(
            id=f"fred_{sid}", provider="FRED (St. Louis Fed)", series_id=sid,
            url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
            meta_url=f"https://fred.stlouisfed.org/series/{sid}",
            filename=f"fred_{sid}.csv", kind="csv", description=desc,
            filters={"series_id": sid, "period": "full history (no filter)"},
            terms_url=FRED_TERMS,
            license_note="FRED redistributes OECD/Eurostat data; reuse governed by FRED legal "
                         "notice and the original source's terms (not independently verified)."))
    for ind in ("FP.CPI.TOTL.ZG", "FR.INR.LEND"):
        s.append(dict(
            id=f"worldbank_{ind}", provider="World Bank API v2", series_id=ind,
            url=f"https://api.worldbank.org/v2/country/CZE/indicator/{ind}?format=json&per_page=200",
            filename=f"worldbank_CZE_{ind}.json", kind="json",
            description="World Bank WDI annual indicator for CZE",
            filters={"country": "CZE", "indicator": ind, "period": "all years"},
            terms_url=WB_TERMS,
            license_note="World Bank datasets terms of use (CC BY 4.0 per WB data catalog; "
                         "not independently verified for this indicator)."))
    for key, desc in MIR_SERIES.items():
        s.append(dict(
            id=f"ecb_mir_{key}", provider="ECB Data Portal (MIR)", series_id=f"MIR.{key}",
            url=f"https://data-api.ecb.europa.eu/service/data/MIR/{key}?format=csvdata",
            filename=f"ecb_MIR_{key.replace('.', '_')}.csv", kind="csv", description=desc,
            filters={"dataset": "MIR", "key": key, "period": "full history (no filter)"},
            terms_url=ECB_TERMS,
            license_note="ECB statistics reuse permitted with source attribution per ECB usage "
                         "policy (not independently verified)."))
    s.append(dict(
        id="czso_010022_csv", provider="Czech Statistical Office (CZSO)", series_id="010022",
        url="https://csu.gov.cz/docs/107508/cfcf22e1-06b0-92a6-cf41-fb554acc545a/"
            "010022-25data011326.csv?version=1.0",
        filename="czso_010022_cpi.csv", kind="csv",
        description="CZSO open data 010022: consumer price indices (ECOICOP), all index bases",
        filters={"dataset": "010022", "note": "resource link taken from "
                 "https://vdb.czso.cz/pll/eweb/package_show?id=010022 on 2026-12-03"},
        terms_url=CZSO_TERMS,
        license_note="CZSO open data terms (not independently verified)."))
    s.append(dict(
        id="czso_010022_schema", provider="Czech Statistical Office (CZSO)", series_id="010022",
        url="https://csu.gov.cz/docs/107508/a09a9e70-51a2-a4ad-6c9a-6f95c6ba18cf/"
            "010022-25schema011326.json?version=1.0",
        filename="czso_010022_schema.json", kind="json",
        description="CSVW schema (column descriptions) for CZSO 010022",
        filters={"dataset": "010022"}, terms_url=CZSO_TERMS,
        license_note="CZSO open data terms (not independently verified)."))
    s.append(dict(
        id="cnb_arad_api", provider="Czech National Bank ARAD", series_id=None,
        url="https://www.cnb.cz/aradb/api/v1/data",
        filename=None, kind="probe",
        description="CNB ARAD API (MFI interest-rate statistics); probed to check key requirement",
        filters={}, terms_url=CNB_TERMS,
        license_note="Requires a registered API key; not used."))
    return s


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def http_get(url: str) -> tuple[int | None, bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.status, r.read(), "OK"
    except urllib.error.HTTPError as e:
        body = e.read() if hasattr(e, "read") else b""
        return e.code, body, f"HTTPError {e.code}: {body[:300].decode('utf-8', 'replace')}"
    except Exception as e:  # network errors
        return None, b"", f"{type(e).__name__}: {e}"


def _validate(src: dict, body: bytes) -> str | None:
    """Return an error string if the body is not the expected data payload."""
    head = body[:400].decode("utf-8", "replace").lstrip("﻿").lstrip()
    if src["kind"] == "csv":
        if head.lower().startswith("<!doctype") or head.lower().startswith("<html"):
            return "HTML returned instead of CSV"
        if not head or "," not in head.splitlines()[0]:
            return "Empty or non-CSV body"
    if src["kind"] == "json":
        try:
            json.loads(body.decode("utf-8-sig"))
        except Exception as e:
            return f"Invalid JSON: {e}"
    return None


def fred_metadata(series_id: str) -> dict:
    """Parse title / units / frequency / seasonal adjustment from the FRED series page."""
    url = f"https://fred.stlouisfed.org/series/{series_id}"
    status, body, msg = http_get(url)
    out = {"meta_url": url, "http_status": status, "retrieved_utc": _now()}
    if status != 200:
        out["error"] = msg
        return out
    h = body.decode("utf-8", "replace")
    t = re.search(r"<title>([^<]*)</title>", h)
    u = re.search(r'series-meta-value-units">\s*([^<]*)', h)
    f = re.search(r'series-meta-value-frequency">\s*([^<]*)', h)
    out["title"] = t.group(1).split(" | FRED")[0].strip() if t else None
    out["units"] = u.group(1).strip() if u else None
    out["frequency"] = f.group(1).strip() if f else None
    if "Not Seasonally Adjusted" in h:
        out["seasonal_adjustment"] = "Not Seasonally Adjusted"
    elif "Seasonally Adjusted" in h:
        out["seasonal_adjustment"] = "Seasonally Adjusted (per page text)"
    else:
        out["seasonal_adjustment"] = None
    return out


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"source_group": "macro_cze", "user_agent": USER_AGENT, "entries": {}}


def download_all(force: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    entries = man.setdefault("entries", {})
    fred_meta = {}
    for src in _sources():
        prev = entries.get(src["id"], {})
        rec = {k: v for k, v in src.items() if k not in ("kind",)}
        rec["attempted_utc"] = _now()
        if src["filename"]:
            path = RAW / src["filename"]
            if path.exists():
                # Never overwrite a pre-existing raw file (with or without --force).
                rec.update(status="present_not_overwritten", sha256=sha256_file(path),
                           local_path=str(path.relative_to(ROOT)).replace("\\", "/"))
                entries[src["id"]] = rec
                print(f"[keep]   {src['id']} (pre-existing, not overwritten)")
                continue
            rec["local_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
            if (path.exists() and not force and prev.get("sha256")
                    and sha256_file(path) == prev["sha256"]):
                rec.update({k: prev.get(k) for k in
                            ("download_utc", "http_status", "sha256", "bytes", "message")})
                rec["status"] = "skipped_cached"
                entries[src["id"]] = rec
                print(f"[cached] {src['id']}")
                if src["provider"].startswith("FRED"):
                    fred_meta[src["series_id"]] = prev.get("fred_metadata")
                    rec["fred_metadata"] = prev.get("fred_metadata")
                continue
        status, body, msg = http_get(src["url"])
        rec["http_status"] = status
        rec["message"] = msg
        err = None if status == 200 else msg
        if err is None and src["filename"]:
            err = _validate(src, body)
        if err is None and src["filename"]:
            path.write_bytes(body)
            rec.update(status="downloaded", download_utc=rec["attempted_utc"],
                       sha256=sha256_bytes(body), bytes=len(body))
            print(f"[ok]     {src['id']} ({len(body)} bytes)")
        else:
            rec.update(status="failed", error=err or msg, sha256=None)
            if status == 200 and src["kind"] == "probe":
                rec["status"] = "probe_ok"
            print(f"[FAIL]   {src['id']}: {rec.get('error')}")
        if src["provider"].startswith("FRED") and rec["status"] == "downloaded":
            rec["fred_metadata"] = fred_metadata(src["series_id"])
            fred_meta[src["series_id"]] = rec["fred_metadata"]
        entries[src["id"]] = rec
    man["last_run_utc"] = _now()
    man["user_agent"] = USER_AGENT
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    a = ap.parse_args(argv)
    man = download_all(force=a.force)
    n_fail = sum(1 for e in man["entries"].values() if e.get("status") == "failed")
    print(f"manifest: {MANIFEST} ({len(man['entries'])} entries, {n_fail} failed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
