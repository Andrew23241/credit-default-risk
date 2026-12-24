"""R2.4 (b) country sensitivity: ILOSTAT major-group earnings for more countries, and the benchmark table.

Pre-registration: configs/external_r2.yaml, r24_placebo.variants.country. Downloads (public endpoint, no
account; the User-Agent and manifest handling of scripts/external/download_utils.py) go to the NEW directory
data/external/ilostat_multi/ (raw/ + metadata/manifest.json with URL, access date and SHA-256). Existing
external files are never written (download_utils refuses pre-existing paths).

Benchmark: a major group's relative wage = its mean monthly earnings / the all-occupations mean, ILOSTAT
EAR_EMTA_SEX_OCU_CUR_NB_A, both sexes (SEX_T), local currency (CUR_TYPE_LCU), ISCO-08 major groups 1-9,
averaged over the years 2014-2018 in which all nine groups and the total are reported. If a country has
several sources, the one with the most such years is used (ties: first in sorted order).
Output: results/revision/r2_country_benchmarks.csv and results/revision/r2_country_availability.json.

Usage
  .venv/Scripts/python.exe scripts/revision/r2_fetch_ilostat.py            (download + build)
  .venv/Scripts/python.exe scripts/revision/r2_fetch_ilostat.py --no-fetch (build from files on disk)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from external.download_utils import fetch, looks_like_csv  # noqa: E402
from external.sources import ILO_LICENCE, ILO_TERMS, RPLUMBER  # noqa: E402

DATASET = "EAR_EMTA_SEX_OCU_CUR_NB_A"
SOURCE = "ilostat_multi"
CANDIDATES = ["RUS", "KAZ", "SVK", "POL"]          # pre-registered order
CZE_FILE = ROOT / "data" / "external" / "ilostat_cze" / "raw" / f"ilostat_{DATASET}_CZE.csv"
OUT = ROOT / "results" / "revision"
YEARS = range(2014, 2019)
GROUPS = [f"OCU_ISCO08_{g}" for g in range(1, 10)]


def path_for(country):
    return ROOT / "data" / "external" / SOURCE / "raw" / f"ilostat_{DATASET}_{country}.csv"


def download():
    for c in CANDIDATES:
        fetch(SOURCE, f"ear_emta_{c.lower()}", RPLUMBER, f"ilostat_{DATASET}_{c}.csv",
              params={"id": DATASET, "format": ".csv", "ref_area": c},
              licence=ILO_LICENCE, licence_url=ILO_TERMS, filters={"ref_area": c, "dataset": DATASET},
              notes="R2.4 (b) country sensitivity (configs/external_r2.yaml)",
              validate=looks_like_csv("ref_area"))


def benchmark(path, country):
    d = pd.read_csv(path)
    d = d[(d["sex"] == "SEX_T") & (d["classif2"] == "CUR_TYPE_LCU") & d["time"].isin(YEARS)
          & d["classif1"].isin(GROUPS + ["OCU_ISCO08_TOTAL"])]
    best = None
    for src, g in sorted(d.groupby("source"), key=lambda t: str(t[0])):
        piv = g.pivot_table(index="time", columns="classif1", values="obs_value", aggfunc="mean")
        piv = piv.dropna(subset=[c for c in GROUPS + ["OCU_ISCO08_TOTAL"] if c in piv.columns])
        if not all(c in piv.columns for c in GROUPS + ["OCU_ISCO08_TOTAL"]):
            continue
        if best is None or len(piv) > len(best[1]):
            best = (src, piv)
    if best is None or best[1].empty:
        return None, {"country": country, "available": False,
                      "reason": "no source with all nine ISCO-08 major groups and the total in 2014-2018"}
    src, piv = best
    rel = piv[GROUPS].div(piv["OCU_ISCO08_TOTAL"], axis=0).mean(axis=0)
    years = ";".join(str(int(y)) for y in piv.index)
    rows = [{"country": country, "major_group": int(c.rsplit("_", 1)[1]), "wage_rel": float(v),
             "years_used": years, "n_years": int(len(piv)), "source": src} for c, v in rel.items()]
    return pd.DataFrame(rows), {"country": country, "available": True, "source": src, "years": years}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_fetch:
        download()
    tabs, avail = [], []
    for c, p in [("CZE", CZE_FILE)] + [(c, path_for(c)) for c in CANDIDATES]:
        if not p.exists():
            avail.append({"country": c, "available": False, "reason": "file not downloaded"})
            continue
        t, info = benchmark(p, c)
        avail.append(info)
        if t is not None:
            tabs.append(t)
    OUT.mkdir(parents=True, exist_ok=True)
    tab = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame()
    tab.to_csv(OUT / "r2_country_benchmarks.csv", index=False)
    chosen = [x["country"] for x in avail if x["available"] and x["country"] != "CZE"][:2]
    (OUT / "r2_country_availability.json").write_text(
        json.dumps({"dataset": DATASET, "candidates_in_order": CANDIDATES, "used_besides_cze_usa": chosen,
                    "countries": avail}, indent=1), encoding="utf-8")
    print(json.dumps(avail, indent=1))
    if not tab.empty:
        print(tab.pivot_table(index="major_group", columns="country", values="wage_rel").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
