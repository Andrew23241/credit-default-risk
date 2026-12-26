"""R3 macro overlay: download the pre-specified World Bank WDI annual series (NPL ratio, unemployment, inflation).

Pre-specification: configs/macro_overlay.yaml (pre-specified in commit 4994130; amendment 1 in commit 6819431),
keys `countries` (baseline CZE; sensitivity USA, RUS, KAZ, SVK, POL) and `series` (npl FB.AST.NPER.ZS,
unemployment SL.UEM.TOTL.ZS, inflation FP.CPI.TOTL.ZG). Both lists are read from that file, not retyped here.
The 4994130 config named the npl code FS.AST.NPER.ZS, which the World Bank API rejects. The downloads used
CODE_FIXES (below) to fetch the World Development Indicators series the config describes, FB.AST.NPER.ZS "Bank
nonperforming loans to total gross loans (%)", in its place. Amendment 1 (6819431) then corrected series.npl to
FB.AST.NPER.ZS, so with the current config CODE_FIXES changes nothing and no deviation is reported. CODE_FIXES is
kept only to explain the six failed FS.AST.NPER.ZS entries in the manifest; a run against the 4994130 config
would request the same files.

Downloads (public World Bank API v2, no account or key; the honest User-Agent, manifest handling and refusal to
overwrite pre-existing files of scripts/external/download_utils.py) go to the NEW directory
data/external/macro_r3/ (raw/ + metadata/manifest.json with URL, access date and SHA-256):
  raw/worldbank_<ISO3>_<INDICATOR>.json    one per (indicator, country): the unmodified response body of
      https://api.worldbank.org/v2/country/<ISO3>/indicator/<INDICATOR>?format=json&per_page=200
      (all years, no date filter)
  raw/metadata_worldbank_<INDICATOR>.json  one per indicator: the unmodified response body of
      https://api.worldbank.org/v2/indicator/<INDICATOR>?format=json (name, source database, source organisation)
A data response is accepted only if it is World Bank API JSON ([page metadata, records]) that fits on one page,
every record carries the expected indicator id and ISO3 country code, the dates are distinct four-digit years and
the values are numbers or null; a metadata response only if it holds the one record of the expected indicator.
Otherwise the attempt is recorded as failed in the manifest and no file is written. A file whose SHA-256 matches
the manifest is skipped, so a re-run downloads and overwrites nothing.

After the downloads the script reports coverage only: per (country, series) the first and last year with a
non-null value, the number of non-null years and the missing years inside that span, plus the same count for the
years in which all series of the primary / secondary satellite model are present (the `years` rule of the
config). No data are transformed or written here. The satellite and the overlay belong to src/macro_overlay.py.

Usage (from the repo root)
  .venv/Scripts/python.exe scripts/revision/r3_fetch_worldbank.py                (download, then coverage)
  .venv/Scripts/python.exe scripts/revision/r3_fetch_worldbank.py --no-fetch     (coverage from files on disk)
  add --coverage-json PATH to also write the coverage report as JSON to PATH
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from external.download_utils import fetch, rel, sha256_file  # noqa: E402

CONFIG = ROOT / "configs" / "macro_overlay.yaml"
SOURCE = "macro_r3"
BASE = ROOT / "data" / "external" / SOURCE
MANIFEST = BASE / "metadata" / "manifest.json"
SERIES_KEYS = ("npl", "unemployment", "inflation")                 # configs/macro_overlay.yaml, `series`
MODELS = {"primary": ("npl", "unemployment"),                       # configs/macro_overlay.yaml, `satellite`
          "secondary": ("npl", "unemployment", "inflation")}
API = "https://api.worldbank.org/v2/country/{iso3}/indicator/{indicator}?format=json&per_page=200"
META_API = "https://api.worldbank.org/v2/indicator/{indicator}?format=json"
WB_LICENCE = "World Bank open data: CC BY 4.0 (stated by provider; not re-verified by script)"
WB_TERMS = "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets"
NOTES = "R3 macro overlay (configs/macro_overlay.yaml)"
PAUSE_S = 1.0                                                       # between network requests

# Config code -> code downloaded. With amendment 1 (commit 6819431, series.npl: FB.AST.NPER.ZS) this mapping is a
# no-op; it applied only to the pre-amendment config (commit 4994130), whose npl code was FS.AST.NPER.ZS.
# The manifest records two sets of requests by this script: 2026-12-24 19:39:03-19:39:59 UTC (2026-12-25 03:39
# +0800), in which the data endpoint answered error 120 "Invalid value" for FS.AST.NPER.ZS for all six countries
# (failed entries worldbank_<ISO3>_FS.AST.NPER.ZS, kept in the manifest), and 19:44:33-19:45:48 UTC, which
# downloaded FB.AST.NPER.ZS and the three indicator-metadata files. In between, four requests were made OUTSIDE
# this script and are not in the manifest (response files written 19:41:04-19:42:08 UTC, kept outside the
# repository): the indicator endpoint for FS.AST.NPER.ZS and the CZE data endpoint for FS.AST.NPER.ZS with
# source=2 (both error 120), and the indicator endpoint for FB.AST.NPER.ZS and SL.UEM.TOTL.ZS (one record each).
# src/macro_overlay.py writes this account to summary.json (npl_code_history). The repository's evidence for the
# FB.AST.NPER.ZS description is raw/metadata_worldbank_FB.AST.NPER.ZS.json: "Bank nonperforming loans to total
# gross loans (%)", source id 2 "World Development Indicators", the series the config names in its comment.
CODE_FIXES = {"FS.AST.NPER.ZS": "FB.AST.NPER.ZS"}
# Used only when the config code differs from the code downloaded (the pre-amendment config).
FIX_NOTE = ("Config code {cfg} replaced: the World Bank API rejected it (error 120 'Invalid value' from the data "
            "endpoint for all six countries, 2026-12-24 19:39 UTC); {ind} is the World Development Indicators "
            "series 'Bank nonperforming loans to total gross loans (%)' that the config describes. Amendment 1 "
            "(commit 6819431) adopted {ind} in configs/macro_overlay.yaml.")


def load_spec() -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Countries and {series: (config code, code downloaded)} from configs/macro_overlay.yaml."""
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    countries = [cfg["countries"]["baseline"], *cfg["countries"]["sensitivity"]]
    if str(cfg["series"]["download_dir"]).strip("/") != f"data/external/{SOURCE}":
        raise ValueError(f"{rel(CONFIG)}: download_dir {cfg['series']['download_dir']!r} is not "
                         f"data/external/{SOURCE}/")
    series = {k: (cfg["series"][k], CODE_FIXES.get(cfg["series"][k], cfg["series"][k])) for k in SERIES_KEYS}
    return countries, series


def filename(iso3: str, indicator: str) -> str:
    return f"worldbank_{iso3}_{indicator}.json"


def entry_key(iso3: str, indicator: str) -> str:
    return f"worldbank_{iso3}_{indicator}"


def meta_filename(indicator: str) -> str:
    return f"metadata_worldbank_{indicator}.json"


def meta_entry(indicator: str) -> str:
    return f"worldbank_indicator_{indicator}"


def notes_for(cfg_code: str, ind: str) -> str:
    return NOTES if cfg_code == ind else f"{NOTES}. " + FIX_NOTE.format(cfg=cfg_code, ind=ind)


def _is_year(d) -> bool:
    return isinstance(d, str) and len(d) == 4 and d.isdigit()


def _is_value(v) -> bool:
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))


def _parse(content: bytes) -> tuple[list | None, str | None]:
    """World Bank API v2 JSON is [page metadata, records]; errors come as [{"message": [...]}]."""
    try:
        doc = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        return None, f"not JSON ({type(exc).__name__}): {content[:200]!r}"
    if isinstance(doc, list) and len(doc) == 1 and isinstance(doc[0], dict) and "message" in doc[0]:
        return None, f"World Bank API error message: {json.dumps(doc[0]['message'])[:300]}"
    if not (isinstance(doc, list) and len(doc) == 2 and isinstance(doc[0], dict)):
        return None, f"not World Bank API v2 JSON [page metadata, records]: {content[:200]!r}"
    lacking = [k for k in ("page", "pages", "per_page", "total") if k not in doc[0]]
    if lacking:
        return None, f"page metadata lacks {lacking}: {str(doc[0])[:200]}"
    return doc, None


def wb_validator(iso3: str, indicator: str):
    """``validate(bytes)`` for a data response: None if it is the expected World Bank JSON, else why not."""
    def _v(content: bytes) -> str | None:
        doc, err = _parse(content)
        if err:
            return err
        meta, recs = doc
        if not isinstance(recs, list) or not recs:
            return f"no records (total={meta.get('total')!r})"
        if str(meta["pages"]) != "1" or str(meta["total"]) != str(len(recs)):
            return (f"incomplete response: pages={meta['pages']!r}, total={meta['total']!r}, "
                    f"records returned={len(recs)}")
        if not all(isinstance(r, dict) for r in recs):
            return "records are not JSON objects"
        ind = sorted({str(r["indicator"].get("id")) if isinstance(r.get("indicator"), dict) else "None"
                      for r in recs})
        if ind != [indicator]:
            return f"indicator id(s) {ind}, expected [{indicator!r}]"
        cty = sorted({str(r.get("countryiso3code")) for r in recs})
        if cty != [iso3]:
            return f"countryiso3code(s) {cty}, expected [{iso3!r}]"
        dates = [r.get("date") for r in recs]
        if not all(_is_year(d) for d in dates):
            return f"non-annual dates, e.g. {[d for d in dates if not _is_year(d)][:3]}"
        if len(set(dates)) != len(dates):
            return "duplicate years"
        bad = [r.get("value") for r in recs if not _is_value(r.get("value"))]
        if bad:
            return f"non-numeric values, e.g. {bad[:3]}"
        return None
    return _v


def wb_meta_validator(indicator: str):
    """``validate(bytes)`` for an indicator-metadata response: exactly one record, of the expected indicator."""
    def _v(content: bytes) -> str | None:
        doc, err = _parse(content)
        if err:
            return err
        recs = doc[1]
        if not (isinstance(recs, list) and len(recs) == 1 and isinstance(recs[0], dict)):
            return f"expected one indicator record, got {str(recs)[:200]}"
        if recs[0].get("id") != indicator:
            return f"indicator id {recs[0].get('id')!r}, expected {indicator!r}"
        if not isinstance(recs[0].get("source"), dict):
            return "indicator record has no source"
        return None
    return _v


def _pause(rec: dict) -> None:
    if rec.get("last_action") in ("downloaded", "attempt failed"):     # a request was made
        time.sleep(PAUSE_S)


def download(countries: list[str], series: dict[str, tuple[str, str]]) -> None:
    for iso3 in countries:
        for name, (cfg_code, ind) in series.items():
            filters = {"country": iso3, "series": name, "indicator": ind, "frequency": "annual",
                       "period": "all years returned by the API (no date filter)"}
            if cfg_code != ind:
                filters["config_code"] = cfg_code
            _pause(fetch(SOURCE, entry_key(iso3, ind), API.format(iso3=iso3, indicator=ind), filename(iso3, ind),
                         licence=WB_LICENCE, licence_url=WB_TERMS, filters=filters,
                         notes=notes_for(cfg_code, ind), validate=wb_validator(iso3, ind)))
    for name, (cfg_code, ind) in series.items():
        filters = {"series": name, "indicator": ind,
                   "content": "indicator metadata (name, source database, source organisation)"}
        if cfg_code != ind:
            filters["config_code"] = cfg_code
        _pause(fetch(SOURCE, meta_entry(ind), META_API.format(indicator=ind), meta_filename(ind),
                     licence=WB_LICENCE, licence_url=WB_TERMS, filters=filters,
                     notes=notes_for(cfg_code, ind), validate=wb_meta_validator(ind)))


def _ranges(years: list[int]) -> str:
    if not years:
        return "none"
    out, start, prev = [], years[0], years[0]
    for y in years[1:]:
        if y != prev + 1:
            out.append(str(start) if start == prev else f"{start}-{prev}")
            start = y
        prev = y
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(out)


def span(years: set[int]) -> dict:
    ys = sorted(years)
    if not ys:
        return {"first_year": None, "last_year": None, "n_years": 0, "missing_years_inside": "none"}
    gaps = sorted(set(range(ys[0], ys[-1] + 1)) - set(ys))
    return {"first_year": ys[0], "last_year": ys[-1], "n_years": len(ys), "missing_years_inside": _ranges(gaps)}


def read_raw(path: Path) -> tuple[set[int], dict]:
    meta, recs = json.loads(path.read_text(encoding="utf-8-sig"))
    years = {int(r["date"]) for r in recs if r["value"] is not None}
    dates = sorted(int(r["date"]) for r in recs)
    info = {"indicator_name": recs[0]["indicator"]["value"], "country_name": recs[0]["country"]["value"],
            "api_years_returned": f"{dates[0]}-{dates[-1]}", "api_records": len(recs),
            "sourceid": meta.get("sourceid"), "lastupdated": meta.get("lastupdated")}
    return years, info


def read_meta(indicator: str) -> dict:
    p = BASE / "raw" / meta_filename(indicator)
    if not p.exists():
        return {"indicator": indicator, "available": False}
    r = json.loads(p.read_text(encoding="utf-8-sig"))[1][0]
    return {"indicator": indicator, "available": True, "file": rel(p), "name": r.get("name"),
            "source_id": (r.get("source") or {}).get("id"), "source": (r.get("source") or {}).get("value"),
            "source_organization": r.get("sourceOrganization")}


def coverage(countries: list[str], series: dict[str, tuple[str, str]]) -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"entries": {}}
    rows, joint, superseded = [], [], []
    for iso3 in countries:
        got: dict[str, set[int]] = {}
        for name, (cfg_code, ind) in series.items():
            p = BASE / "raw" / filename(iso3, ind)
            ent = manifest["entries"].get(entry_key(iso3, ind), {})
            row = {"country": iso3, "series": name, "indicator": ind, "config_code": cfg_code, "file": rel(p),
                   "manifest_status": ent.get("status")}
            if cfg_code != ind and entry_key(iso3, cfg_code) in manifest["entries"]:
                old = manifest["entries"][entry_key(iso3, cfg_code)]
                superseded.append({"entry": entry_key(iso3, cfg_code), "url": old.get("url"),
                                   "status": old.get("status"), "http_status": old.get("http_status"),
                                   "access_date_utc": old.get("access_date_utc"), "message": old.get("message")})
            if not p.exists():
                rows.append(dict(row, available=False, **span(set())))
                continue
            years, info = read_raw(p)
            sha = sha256_file(p)
            rows.append(dict(row, available=True, **span(years), **info, sha256=sha,
                             sha256_matches_manifest=sha == ent.get("sha256")))
            got[name] = years
        for model, need in MODELS.items():
            ok = all(n in got for n in need)
            common = set.intersection(*(got[n] for n in need)) if ok else set()
            joint.append({"country": iso3, "model": model, "series": "+".join(need), "available": ok,
                          **span(common)})
    deviations = [{"series": name, "config_code": c, "downloaded_code": i,
                   "reason": FIX_NOTE.format(cfg=c, ind=i)} for name, (c, i) in series.items() if c != i]
    return {"config": rel(CONFIG), "countries": countries,
            "series": {k: {"config_code": c, "downloaded_code": i} for k, (c, i) in series.items()},
            "deviations": deviations, "superseded_failed_entries": superseded,
            "indicator_metadata": [read_meta(i) for _, i in series.values()],
            "per_series": rows, "joint_model_years": joint}


def show(cov: dict) -> None:
    for d in cov["deviations"]:
        print(f"\nDEVIATION ({d['series']}): {d['reason']}")
    for s in cov["superseded_failed_entries"]:
        print(f"  superseded failed entry {s['entry']}: status={s['status']} http={s['http_status']} "
              f"at {s['access_date_utc']}: {str(s['message'])[:110]}")
    print("\ncoverage per (country, series): years with a non-null value")
    print(f"{'country':7} {'series':12} {'indicator':15} {'first':>5} {'last':>5} {'n':>3}  "
          f"{'api span':9} {'src':>3} {'lastupdated':11} {'sha ok':6} missing inside")
    for r in cov["per_series"]:
        if not r["available"]:
            print(f"{r['country']:7} {r['series']:12} {r['indicator']:15}  file missing "
                  f"(manifest status {r['manifest_status']})")
            continue
        print(f"{r['country']:7} {r['series']:12} {r['indicator']:15} {r['first_year'] or '-':>5} "
              f"{r['last_year'] or '-':>5} {r['n_years']:>3}  {r['api_years_returned']:9} {r['sourceid']!s:>3} "
              f"{r['lastupdated']!s:11} {r['sha256_matches_manifest']!s:6} {r['missing_years_inside']}")
    print("\njoint coverage: years in which every series of the model is non-null (config `years` rule)")
    print(f"{'country':7} {'model':9} {'series':31} {'first':>5} {'last':>5} {'n':>3}  missing inside")
    for j in cov["joint_model_years"]:
        print(f"{j['country']:7} {j['model']:9} {j['series']:31} {j['first_year'] or '-':>5} "
              f"{j['last_year'] or '-':>5} {j['n_years']:>3}  {j['missing_years_inside']}")
    print("\nindicator metadata as returned by the API:")
    for m in cov["indicator_metadata"]:
        if not m["available"]:
            print(f"  {m['indicator']}: metadata file missing")
            continue
        org = str(m["source_organization"]).encode("ascii", "replace").decode("ascii")
        print(f"  {m['indicator']}: {m['name']} | source {m['source_id']} {m['source']} | {org[:150]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true", help="report coverage from the files on disk (no network)")
    ap.add_argument("--coverage-json", type=Path, help="also write the coverage report as JSON to this path")
    a = ap.parse_args(argv)
    countries, series = load_spec()
    if not a.no_fetch:
        download(countries, series)
    cov = coverage(countries, series)
    show(cov)
    if a.coverage_json:
        a.coverage_json.parent.mkdir(parents=True, exist_ok=True)
        a.coverage_json.write_text(json.dumps(cov, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    missing = [f"{r['country']}/{r['series']}" for r in cov["per_series"] if not r["available"]]
    missing += [f"metadata/{m['indicator']}" for m in cov["indicator_metadata"] if not m["available"]]
    if missing:
        print(f"\nmissing files: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
