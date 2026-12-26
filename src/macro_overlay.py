"""R3 macro scenario overlay: World Bank satellite -> scenario default rate pi' -> prior-shifted PDs -> ECL.

A labelled SCENARIO module, not a model feature. Home Credit rows carry no date and no country, so the macro
series cannot be joined to applicants and the overlay cannot be validated against Home Credit labels.

Pre-specification
-----------------
configs/macro_overlay.yaml (pre-specified in commit 4994130; amendment 1 in commit 6819431, made after the first run)
is read at run time and binds every choice below. Any deviation from it is produced by deviations() and written to
results/revision/r3_macro/summary.json, together with the config commit and the amendments in force at run time.
The pre-specification first named the NPL code FS.AST.NPER.ZS, copied from the revision plan. The World Bank API
rejects it (error 120 "Invalid value"; the failed entries are in data/external/macro_r3/metadata/manifest.json).
The first run therefore read FB.AST.NPER.ZS "Bank nonperforming loans to total gross loans (%)", the WDI series the
config describes, through CODE_FIXES. Amendment 1 (6819431) corrected series.npl to FB.AST.NPER.ZS. CODE_FIXES now
changes nothing; it is kept only so that a run against the 4994130 config reproduces the first run. The re-run
after amendment 1 reads the same 18 files.
The household lending rate, which the revision plan (docs/CLAUDE_CODE_REVISION_PLAN.md line 90) also lists, is
not an input: the pre-specification (4994130, written before any R3 download) names only npl, unemployment and
inflation (see summary.json revision_plan_inputs_not_used).

Steps
-----
1. Series: World Bank WDI annual data in data/external/macro_r3/raw (read-only; the SHA-256 of every file is checked
   against the manifest). Countries: CZE (baseline) and USA, RUS, KAZ, SVK, POL (sensitivity). Series: NPL ratio,
   unemployment (modelled ILO estimate) and CPI inflation.
2. Satellite, per country: OLS of logit(NPL / 100) on 1 + unemployment (primary) and on 1 + unemployment +
   inflation (secondary). Each model uses every year in which all of its series are present. Reported: n, year
   range, coefficients with OLS SE and Newey-West SE (HAC, 1 lag), R^2, adjusted R^2, Durbin-Watson and the
   leave-one-year-out RMSE on the logit scale. A country/model with fewer than `minimum_years` complete years is
   reported as skipped. There is no model selection on fit: the primary model drives the headline numbers
   whatever its fit. A descriptive flag (added after review, not in the config; it selects nothing) marks a weak
   slope: nominal p >= 0.05 for the unemployment slope in the OLS t test or the HAC normal test. Neither test is
   a valid significance test here (the residuals are strongly autocorrelated), so passing them establishes nothing.
3. Scenarios, per country, from its own unemployment history: baseline = mean of 2014-2018, adverse = baseline +
   1 SD, severe = baseline + 2 SD, where SD is the SD of the annual level over the satellite's fit years. Inflation
   (secondary model) is held at its 2014-2018 mean in every scenario. The scenario portfolio default rate is
       pi'_s = logistic(logit(pi) + b_u * (u_s - u_base)),   pi = 24,825 / 307,511 (observed training rate),
   so the baseline gives pi' = pi exactly. That case is an identity branch, with no logit/logistic round trip.
   The SD is of the unemployment LEVEL, so it includes trend; it is not a shock size, and no probability or
   horizon is attached to the paths. A scenario value outside the unemployment range of the fit years is flagged
   (u_scenario_outside_fit_range, added after review; it changes no number).
4. PD overlay: the I8 prior shift (scripts/findings/i8_prior_shift.py), logit p' = logit p + logit pi'_s -
   logit pi. It is applied to the st7 cross-fitted OOF PDs (results/push/stack/st7/oof.npy, in the order of
   results/push/cache/meta.json train_ids). That alignment is checked against sigmoid(c_lr) of
   oof_combiners.npz through its `rows` index. The U1 3-seed bag OOF (u1_bag3, aligned by SK_ID_CURR) is a
   descriptive sensitivity for CZE only. The shift is re-implemented here with the same formula, the same clip
   (1e-6) and the same identity at zero shift, and it is checked against i8_prior_shift.prior_correct on the data.
5. ECL_s = sum_i PD'_i * LGD * EAD_i, with EAD_i = AMT_CREDIT (data/raw/application_train.csv, read-only:
   SK_ID_CURR, TARGET and AMT_CREDIT only) and LGD in the U8 cells {0.45, 0.75}. The probability-weighted ECL uses
   the config's ILLUSTRATIVE weights: baseline 0.6, adverse 0.3, severe 0.1.
6. Decisions: under the break-even rule (approve if PD' < margin / (margin + LGD), U8 cells margin {0.05, 0.15} x
   LGD {0.45, 0.75}), the approval rate, the expected default rate among approved (mean PD') and the realised OOF
   default rate among approved. Also (i) the PD' cut-off at 80 % approval in each scenario and (ii) the approval
   rate when the baseline 80 % cut-off is held fixed (approve if PD' <= cut-off).

IFRS 9 link
-----------
IFRS 9 paragraph 5.5.17 as endorsed in the EU: Commission Regulation (EU) 2016/2067 of 22 November 2016,
Official Journal of the European Union L 323/1, 29.11.2016,
https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R2067 . The R3 lookup returned the paragraph
verbatim only as these quoted segments (because of a quote-length cap, item (c) came as two segments):
    "An entity shall measure expected credit losses of a financial instrument in a way that reflects:"
    (a) "an unbiased and probability-weighted amount that is determined by evaluating a range of possible outcomes;"
    (b) "the time value of money; and"
    (c) "reasonable and supportable information that is available without undue cost or effort at the reporting date"
        "about past events, current conditions and forecasts of future economic conditions."
This module follows (a) only in a stylised way: three macro scenarios with illustrative weights. It ignores (b):
there is no discounting. For (c) it uses public macro history, not forecasts. It is not an IFRS 9 ECL calculation.

Assumptions (also written into the table, the summary and the figure caption)
----------------------------------------------------------------------------
* Single period: PD is read as a one-period default probability. No IFRS 9 staging, no lifetime PD, no
  discounting, no prepayment. EAD = AMT_CREDIT, in the data's currency units; the currency is not stated in the
  data. LGD is constant.
* Pure prior shift: P(x | y) is unchanged, and the OOF PDs are treated as calibrated at the training rate pi.
* Anchor: the training default rate pi is taken as the rate under each country's 2014-2018 mean unemployment. The
  data carry no dates, so this cannot be checked; the baseline is a historical reference state, not current
  conditions or a forecast.
* Event: TARGET = 1 means "payment difficulties", not a 90-day default or a loss event; the ECL treats it as a
  default.
* Transfer: the satellite slope, estimated on the logit of the bank-system NPL ratio, is applied unchanged to the
  logit of this portfolio's default rate.
* Scenario values come from each country's own history. A scenario enters only through its difference to the
  baseline value.
* Scenario weights 0.6 / 0.3 / 0.1 and the U8 margins/LGDs are ILLUSTRATIVE, not estimates.
* Choices the first run made where the pre-specification was silent, recorded in amendment 1 (6819431): SD with
  ddof = 1. Newey-West uses Bartlett weights with 1 lag (weight 0.5) and no small-sample correction (the
  statsmodels default for cov_type="HAC"). The lag-1 pairs in Newey-West and Durbin-Watson are pairs of
  consecutive CALENDAR years, so SVK's 2005 -> 2008 gap is not counted as a lag of 1 year; the row-adjacent values
  are reported next to them. The 80 % cut-off is numpy's default ("linear") quantile of PD'.
* No randomness is involved, so no seed is needed (the project default would be 42). No calendar date is derived
  from any DAYS_* column, and no DAYS_* column is read.

Run (from the repo root)
------------------------
  mkdir -p results/revision/r3_macro
  .venv/Scripts/python.exe -m src.macro_overlay > results/revision/r3_macro/run.log 2>&1
Outputs (paths from the config `outputs`): tables/macro_scenarios.csv, figures/macro_scenario_ecl.pdf and .png,
results/revision/r3_macro/summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "macro_overlay.yaml"
MACRO_DIR = ROOT / "data" / "external" / "macro_r3"
RAW_DIR = MACRO_DIR / "raw"
MANIFEST = MACRO_DIR / "metadata" / "manifest.json"
APP_TRAIN = ROOT / "data" / "raw" / "application_train.csv"
META = ROOT / "results" / "push" / "cache" / "meta.json"
ST7_OOF = ROOT / "results" / "push" / "stack" / "st7" / "oof.npy"
ST7_COMB = ROOT / "results" / "push" / "stack" / "st7" / "oof_combiners.npz"

SERIES_KEYS = ("npl", "unemployment", "inflation")
MODELS = {"primary": ("unemployment",), "secondary": ("unemployment", "inflation")}
SCENARIOS = ("baseline", "adverse", "severe")
PW = "probability_weighted"
EPS = 1e-6                     # clip of scripts/findings/i8_prior_shift.py
HAC_LAGS = 1                   # config: Newey-West (HAC, 1 lag)
APPROVAL_Q = 0.80              # config: 80 % approval cut-off
NOMINAL_ALPHA = 0.05           # descriptive weak-slope flag only (added after review); selects and drops nothing
# Config code -> code used. With amendment 1 (commit 6819431, series.npl: FB.AST.NPER.ZS) this mapping changes
# nothing. It is kept only so that a run against the pre-amendment config (commit 4994130) reproduces the first
# run, which read FB.AST.NPER.ZS through it. See the module docstring and scripts/revision/r3_fetch_worldbank.py.
CODE_FIXES = {"FS.AST.NPER.ZS": "FB.AST.NPER.ZS"}
NPL_METADATA = RAW_DIR / "metadata_worldbank_FB.AST.NPER.ZS.json"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT1, SLOT2 = "#257de0", "#f47230"

ASSUMPTIONS = [
    "single period: PD read as a one-period default probability",
    "no IFRS 9 staging, no lifetime PD, no discounting (time value of money ignored), no prepayment",
    "EAD = AMT_CREDIT (currency units of the data; currency not stated); LGD constant (U8 cells 0.45 / 0.75)",
    "pure prior shift: P(x | y) unchanged; OOF PDs treated as calibrated at the training rate pi = 24,825/307,511",
    "anchor: the training default rate pi = 24,825/307,511 is taken as the portfolio rate under each country's "
    "2014-2018 mean unemployment, so baseline pi' = pi by construction; the data carry no dates, so this cannot be "
    "checked; the baseline is a historical reference state, not current conditions or a forecast",
    "event: TARGET = 1 means 'payment difficulties', not a 90-day default or a loss event; the ECL treats the "
    "payment-difficulty probability as a PD",
    "transfer: the satellite slope on logit(bank-system NPL ratio) is applied unchanged to logit(portfolio "
    "default rate)",
    "scenarios from each country's own unemployment history (2014-2018 mean, +1 / +2 SD over the fit years, "
    "SD ddof = 1); inflation held at its 2014-2018 mean",
    "scenario weights 0.6 / 0.3 / 0.1 and U8 margins / LGDs are ILLUSTRATIVE, not estimates",
    "Newey-West: Bartlett weights, 1 lag, no small-sample correction; lag-1 pairs (also for Durbin-Watson) are "
    "consecutive calendar years",
]
ASSUMPTIONS_SHORT = ("scenario overlay, not validated against Home Credit labels; single period; no IFRS 9 "
                     "staging, no lifetime PD, no discounting, no prepayment; EAD = AMT_CREDIT; LGD constant; "
                     "TARGET = 1 ('payment difficulties') treated as default; pure prior shift; baseline anchored "
                     "at the training rate under 2014-2018 mean unemployment (cannot be checked, no dates); "
                     "satellite slope transferred from bank-system NPL to this portfolio; ILLUSTRATIVE scenario "
                     "weights and U8 cells")


def assumptions_short(spec: dict) -> str:
    """The assumptions column of the table, with any series substitution appended."""
    subs = [f"{k} series {spec['series_used'][k]} used for the config's {spec['series_config'][k]} (deviation, "
            f"see summary.json)" for k in SERIES_KEYS if spec["series_used"][k] != spec["series_config"][k]]
    return "; ".join([ASSUMPTIONS_SHORT, *subs])


# Static limitations; limitations() inserts the ones computed from the fits between HEAD and TAIL.
LIMITATIONS_HEAD = [
    "No date and no country key in the Home Credit data, so the overlay cannot be validated against its labels; "
    "the realised OOF default rates among approved are the observed labels and move between scenarios only "
    "through the approved set.",
    "The bank-system NPL ratio is a stock measure for all bank loans (it lags defaults and reflects write-off and "
    "resolution policy), not this portfolio's PD.",
    "Event definitions differ. TARGET = 1 is Home Credit 'payment difficulties' (docs/MODEL_CARD.md), not a 90-day "
    "default or a loss event, so the ECL treats a payment-difficulty probability as a PD. The NPL ratio counts loans "
    "past due by 90 days or more or otherwise unlikely to be repaid in full ({npl_meta}, sourceNote), so its slope "
    "is transferred to a differently defined event. NPL ratios are national compilations (source organisation: IMF "
    "Financial Soundness Indicators) whose definitions and write-off practices differ between countries, so the "
    "slopes and the figure panels are not comparable across countries.",
    "The shift assumes a pure prior shift (P(x | y) unchanged); a macro shock also changes who applies and how "
    "features relate to default.",
]
LIMITATIONS_TAIL = [
    "CZE as the portfolio's country is itself an assumption of the project (reports/external_data_audit.md).",
    "Unemployment is the World Bank's modelled ILO estimate; the WDI vintage is recorded per file (lastupdated).",
]
NPL_CODE_HISTORY = {
    "pre_specified_code": "FS.AST.NPER.ZS (configs/macro_overlay.yaml at commit 4994130, copied from "
                          "docs/CLAUDE_CODE_REVISION_PLAN.md line 90)",
    "data_endpoint": "Rejected with error 120 'Invalid value' for all six countries. The failed attempts are the six "
                     "worldbank_<ISO3>_FS.AST.NPER.ZS entries of data/external/macro_r3/metadata/manifest.json "
                     "(URLs and access times under series.manifest_check.failed_entries).",
    "requests_not_in_the_manifest": (
        "Four World Bank API requests were made outside scripts/revision/r3_fetch_worldbank.py, between the two "
        "sets of fetch-script requests in the manifest (2026-12-24 19:39:03-19:39:59 UTC and 19:44:33-19:45:48 UTC), "
        "and are not in the manifest. Their response files were written at 2026-12-24 19:41:04, 19:41:06, 19:42:07 "
        "and 19:42:08 UTC (2026-12-25 03:41-03:42 +0800) and were kept outside the repository: "
        "(1) https://api.worldbank.org/v2/indicator/FS.AST.NPER.ZS?format=json -> error 120 'Invalid value'; "
        "(2) https://api.worldbank.org/v2/country/CZE/indicator/FS.AST.NPER.ZS?format=json&per_page=200&source=2 "
        "-> error 120 'Invalid value'; (3) https://api.worldbank.org/v2/indicator/FB.AST.NPER.ZS?format=json -> one "
        "indicator record, 'Bank nonperforming loans to total gross loans (%)', source 2 World Development "
        "Indicators; (4) https://api.worldbank.org/v2/indicator/SL.UEM.TOTL.ZS?format=json -> one indicator record."),
    "code_used": "FB.AST.NPER.ZS: downloaded in the second set of fetch-script requests (manifest entries "
                 "worldbank_<ISO3>_FB.AST.NPER.ZS, 2026-12-24 19:44:33-19:45:41 UTC) and adopted in the config by "
                 "amendment 1 (commit 6819431).",
}
REVISION_PLAN_INPUTS_NOT_USED = [{
    "input": "household lending rate",
    "revision_plan": "docs/CLAUDE_CODE_REVISION_PLAN.md line 90: '... plus the household lending rate already "
                     "downloaded ... keep it to 1-2 regressors'",
    "status": "not used",
    "record": ("Left out in the pre-specification: configs/macro_overlay.yaml at commit 4994130 (written before any "
               "R3 download or fit) lists the series npl, unemployment and inflation and does not mention the lending "
               "rate. No reason is recorded in the config, this module or the fetch script. Two facts bear on it: "
               "the plan caps the satellite at 1-2 regressors, which the secondary model (unemployment + inflation) "
               "already uses; and the lending-rate series on disk are for CZE only "
               "(data/external/macro_cze/raw/worldbank_CZE_FR.INR.LEND.json and five ecb_MIR_M_CZ_* files), so "
               "they could not enter the five sensitivity countries' satellites."),
}]
IFRS9_5_5_17 = {
    "found": True,
    "paragraph": "IFRS 9, paragraph 5.5.17",
    "source_title": ("Commission Regulation (EU) 2016/2067 of 22 November 2016 amending Regulation (EC) No "
                     "1126/2008 ... as regards International Financial Reporting Standard 9 (Text with EEA "
                     "relevance). Official Journal of the European Union, L 323/1, 29.11.2016."),
    "source_url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R2067",
    "verbatim_segments": [
        {"item": "lead-in", "text": "An entity shall measure expected credit losses of a financial instrument "
                                    "in a way that reflects:"},
        {"item": "(a)", "text": "an unbiased and probability-weighted amount that is determined by evaluating a "
                                "range of possible outcomes;"},
        {"item": "(b)", "text": "the time value of money; and"},
        {"item": "(c), first segment", "text": "reasonable and supportable information that is available without "
                                               "undue cost or effort at the reporting date"},
        {"item": "(c), second segment", "text": "about past events, current conditions and forecasts of future "
                                                "economic conditions."},
    ],
    "note": ("Quoted only in the segments the R3 lookup returned verbatim. The lookup capped quotes from this "
             "non-preapproved source at 125 characters, so item (c) came as two segments. The lookup fetched the "
             "EUR-Lex HTML (HTTP 200) and took the paragraph from verbatim page text, not from a model summary. "
             "Characters 79,836-139,918 and the final part of the document were not read. No access time is "
             "recorded in the lookup result."),
    "how_this_module_relates": ("(a) only in a stylised way, with three macro scenarios and ILLUSTRATIVE weights; "
                                "(b) ignored, with no discounting; (c) public macro history, not forecasts. "
                                "This is not an IFRS 9 ECL."),
}


# ----------------------------------------------------------------------------- small helpers
def _rel(p) -> str:
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def year_ranges(years) -> str:
    ys = sorted(int(y) for y in years)
    if not ys:
        return "none"
    out, start, prev = [], ys[0], ys[0]
    for y in ys[1:]:
        if y != prev + 1:
            out.append(str(start) if start == prev else f"{start}-{prev}")
            start = y
        prev = y
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(out)


def gaps_inside(years) -> str:
    ys = sorted(int(y) for y in years)
    return year_ranges(sorted(set(range(ys[0], ys[-1] + 1)) - set(ys))) if ys else "none"


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logistic(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _clean(o):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, paths to repo-relative strings."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, Path):
        return _rel(o)
    return o


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- pre-specification
def read_spec(path: Path = CONFIG) -> dict:
    """Everything the run uses, read from configs/macro_overlay.yaml; fails loudly on text it cannot parse."""
    text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)

    def grab(pattern, value, what):
        m = re.search(pattern, str(value))
        if not m:
            raise ValueError(f"{_rel(path)}: cannot read {what} from {value!r}")
        return m

    sc = cfg["scenarios"]
    w0, w1 = (int(g) for g in grab(r"(\d{4})\s*-\s*(\d{4})", sc["baseline"], "the baseline window").groups())
    mult = {"baseline": 0.0}
    for s in ("adverse", "severe"):
        mult[s] = float(grab(r"baseline \+ (\d+(?:\.\d+)?) SD", sc[s], f"the {s} rule").group(1))
    num, den = (int(g.replace(",", "")) for g in
                grab(r"pi = ([\d,]+) / ([\d,]+)", sc["portfolio_rate"], "pi").groups())
    weights = {k: float(v) for k, v in sc["weights"].items()}
    if set(weights) != set(SCENARIOS) or abs(sum(weights.values()) - 1.0) > 1e-12:
        raise ValueError(f"{_rel(path)}: scenario weights {weights} are not a distribution over {SCENARIOS}")
    m = grab(r"column (\w+) of (\S+\.csv)", cfg["pd_overlay"]["sensitivity_scores"], "the U1 OOF file")
    u1_col, u1_path = m.group(1), ROOT / m.group(2)
    scores_text = " ".join(str(cfg["pd_overlay"]["scores"]).split())
    for needle in (_rel(ST7_OOF), _rel(META), "sigmoid(c_lr)", _rel(ST7_COMB)):
        if needle not in scores_text:
            raise ValueError(f"{_rel(path)}: pd_overlay.scores does not mention {needle!r}")
    if "AMT_CREDIT" not in str(cfg["ecl"]["formula"]):
        raise ValueError(f"{_rel(path)}: ecl.formula does not name AMT_CREDIT")
    if str(cfg["series"]["download_dir"]).strip("/") != _rel(MACRO_DIR):
        raise ValueError(f"{_rel(path)}: series.download_dir is not {_rel(MACRO_DIR)}/")
    codes = {k: str(cfg["series"][k]) for k in SERIES_KEYS}
    # outputs values may carry a remark, e.g. "figures/macro_scenario_ecl.pdf (and .png)": keep the first path
    outputs = {k: ROOT / grab(r"(\S+\.\w+)", v, f"outputs.{k}").group(1) for k, v in cfg["outputs"].items()}
    return {
        "config": _rel(path), "config_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "config_status": cfg.get("status"), "amendments": cfg.get("amendments") or [],
        "baseline_country": cfg["countries"]["baseline"],
        "countries": [cfg["countries"]["baseline"], *cfg["countries"]["sensitivity"]],
        "series_config": codes, "series_used": {k: CODE_FIXES.get(c, c) for k, c in codes.items()},
        "minimum_years": int(cfg["satellite"]["minimum_years"]),
        "baseline_window": (w0, w1), "sd_multiplier": mult,
        "pi_num": num, "pi_den": den, "weights": weights,
        "lgd": [float(x) for x in cfg["ecl"]["lgd"]], "margin": [float(x) for x in cfg["ecl"]["margin"]],
        "u1_col": u1_col, "u1_path": u1_path,
        "outputs": outputs,
    }


# ----------------------------------------------------------------------------- World Bank series
def load_wb_series(iso3: str, indicator: str, raw_dir: Path = RAW_DIR) -> tuple[pd.Series, dict]:
    """Non-null annual values {year: value} of one World Bank API v2 JSON file (read-only)."""
    path = raw_dir / f"worldbank_{iso3}_{indicator}.json"
    page, recs = json.loads(path.read_text(encoding="utf-8-sig"))
    vals = {}
    for r in recs:
        if r["indicator"]["id"] != indicator or r["countryiso3code"] != iso3:
            raise ValueError(f"{_rel(path)}: record {r['indicator']['id']}/{r['countryiso3code']}")
        if r["value"] is not None:
            vals[int(r["date"])] = float(r["value"])
    s = pd.Series(vals, dtype=float).sort_index()
    info = {"file": _rel(path), "sha256": sha256_file(path), "indicator": indicator,
            "indicator_name": recs[0]["indicator"]["value"], "country_name": recs[0]["country"]["value"],
            "sourceid": page.get("sourceid"), "lastupdated": page.get("lastupdated"), "n_records": len(recs),
            "n_values": int(s.size), "first_year": int(s.index.min()), "last_year": int(s.index.max()),
            "missing_years_inside": gaps_inside(s.index),
            "values": {int(k): float(v) for k, v in s.items()}}
    return s, info


def indicator_meta(indicator: str) -> dict:
    """Name, source database and source organisation from raw/metadata_worldbank_<INDICATOR>.json (read-only)."""
    p = RAW_DIR / f"metadata_worldbank_{indicator}.json"
    if not p.exists():
        return {"indicator": indicator, "available": False}
    r = json.loads(p.read_text(encoding="utf-8-sig"))[1][0]
    return {"indicator": indicator, "available": True, "file": _rel(p), "sha256": sha256_file(p),
            "name": r.get("name"), "source": (r.get("source") or {}).get("value"),
            "source_id": (r.get("source") or {}).get("id"), "source_organization": r.get("sourceOrganization")}


def _and(items) -> str:
    items = [str(i) for i in items]
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _outside_txt(sv: dict, scenario: str) -> str:
    """'8.03 % vs fit-year max 7.28 % in 2010' for a scenario value outside the fit-year range."""
    v = sv["scenarios"][scenario]["u_value"]
    edge = sv["u_fit_max"] if v > sv["u_fit_max"]["value"] else sv["u_fit_min"]
    side = "max" if v > sv["u_fit_max"]["value"] else "min"
    return f"{v:.2f} % vs fit-year {side} {edge['value']:.2f} % in {edge['year']}"


def limitations(fits: dict, scen: dict, spec: dict) -> list[str]:
    """Static limitations plus the ones computed from the fits and scenarios (autocorrelation, weak slopes,
    scenario size and extrapolation, anchor)."""
    countries, base_c = spec["countries"], spec["baseline_country"]
    w0, w1 = spec["baseline_window"]
    ok = [(c, m, fits[c][m]) for m in MODELS for c in countries if fits[c][m].get("status") == "ok"]
    ns = [f["n_years"] for _, _, f in ok]
    n_range = (f"{min(ns)}-{max(ns)}" if min(ns) != max(ns) else str(ns[0])) if ns else "no"
    prim = [(c, f) for c, m, f in ok if m == "primary"]
    out = [s.replace("{npl_meta}", _rel(NPL_METADATA)) for s in LIMITATIONS_HEAD]

    if prim:
        dws = [f["durbin_watson"] for _, f in prim]
        bf = fits[base_c]["primary"]
        s = (f"The satellite is a contemporaneous regression (no lags) of two persistent annual series in levels on "
             f"{n_range} points per country; it is not a forecast model. Durbin-Watson is "
             + ("below 2 in every primary fit" if max(dws) < 2 else "reported per fit")
             + f" ({min(dws):.2f}-{max(dws):.2f}; 2 means no lag-1 autocorrelation of the residuals, values near 0 "
               f"strong positive autocorrelation)"
             + (f"; {base_c}: Durbin-Watson {bf['durbin_watson']:.2f} with R^2 {bf['r2']:.2f}"
                if bf.get("status") == "ok" else "") + ".")
        r2_gt = [c for c, f in prim if f["r2"] > f["durbin_watson"]]
        if r2_gt:
            s += (f" R^2 exceeds Durbin-Watson in the {_and(r2_gt)} primary fit{'s' if len(r2_gt) > 1 else ''}, "
                  f"the usual warning sign that a regression of persistent series in levels may be partly spurious.")
        s += (f" With n = {n_range}, a 1-lag Newey-West SE may understate the slope's uncertainty, so neither the OLS "
              f"nor the HAC t statistics and p-values should be read as significance tests.")
        out.append(s)

    weak = [(c, m, f) for c, m, f in ok if f["weak_slope_flag"]["flag"]]
    rule = (f"nominal p >= {NOMINAL_ALPHA:g} for the unemployment slope in the OLS t test or the HAC normal test; "
            f"the flag selects nothing, and the primary model drives the headline numbers whatever its fit")
    if weak:
        def item(c, m, f):
            wk = f["weak_slope_flag"]
            both = len(wk["tests_with_p_at_or_above_alpha"]) == len(WEAK_TEST_NAMES)
            return (f"{c} {m} (R^2 {f['r2']:.3f}; OLS t test p {wk['p_ols_t_df']:.3f}, HAC normal test p "
                    f"{wk['p_hac_normal']:.3f}; p >= {NOMINAL_ALPHA:g} in "
                    + ("both tests)" if both else f"{weak_tests_txt(wk)} only)"))
        n_prim = sum(m == "primary" for _, m, _ in weak)
        shown = ("table rows and figure panels" if n_prim == len(weak)
                 else "table rows (and, for the primary fits, figure panels; the figure shows primary fits only)"
                 if n_prim else "table rows (the figure shows primary fits only)")
        out.append(f"Weak satellite slopes, flagged descriptively ({rule}): {'; '.join(item(*w) for w in weak)}. "
                   f"Their {shown} show the arithmetic of a slope that at least one of the two nominal tests does "
                   f"not distinguish from 0. The other slopes pass both nominal tests, which, given the "
                   f"autocorrelation above, does not establish them.")
    elif ok:
        out.append(f"No satellite slope is flagged as weak ({rule}); given the autocorrelation above, this does not "
                   f"establish the slopes.")

    sp = {c: scen[c]["primary"] for c in countries if "primary" in scen.get(c, {})}
    if sp:
        ex = max(sp, key=lambda c: abs(sp[c]["u_fit_first"]["value"] - sp[c]["u_fit_last"]["value"]))
        e = sp[ex]
        s = (f"Scenario sizes are +1 / +2 SD of the unemployment LEVEL over the fit years. That SD includes trend "
             f"(e.g. {ex}: {e['u_fit_first']['value']:.1f} % in {e['u_fit_first']['year']} to "
             f"{e['u_fit_last']['value']:.1f} % in {e['u_fit_last']['year']}, SD {e['u_sd']:.2f} points), so it is "
             f"not a shock size, and no probability or horizon is attached to the paths.")
        for sname in ("severe", "adverse"):
            outs = [c for c in sp if sp[c]["scenarios"][sname]["outside_fit_range"]]
            if outs:
                s += (f" In the primary model the {sname} path lies outside the unemployment range of the fit years "
                      f"for {_and(f'{c} ({_outside_txt(sp[c], sname)})' for c in outs)}, so those ECLs extrapolate "
                      f"the satellite.")
            else:
                s += f" The {sname} path stays inside the fit-year unemployment range for every country."
        s += " Every scenario row of the table carries the flag u_scenario_outside_fit_range."
        out.append(s)

    s = (f"Anchor: the training default rate pi = {spec['pi_num']:,}/{spec['pi_den']:,} is equated with the default "
         f"rate under each country's {w0}-{w1} mean unemployment. That presumes the Home Credit sample period "
         f"matches {w0}-{w1} macro conditions, which cannot be checked because the data carry no dates. The baseline "
         f"is a historical reference state, not current conditions or a forecast")
    b = scen.get(base_c, {}).get("primary")
    if b:
        s += (f" ({base_c}: {w0}-{w1} mean {b['u_baseline']:.2f} %, latest value {b['u_latest']['value']:.2f} % in "
              f"{b['u_latest']['year']})")
    out.append(s + ".")
    return out + LIMITATIONS_TAIL


WEAK_TEST_NAMES = {"OLS": "the OLS t test", "HAC": "the HAC normal test"}


def weak_tests_txt(wk: dict) -> str:
    """'the OLS t test' or 'the OLS t test and the HAC normal test': the test(s) behind a weak-slope flag."""
    return " and ".join(WEAK_TEST_NAMES[t] for t in wk["tests_with_p_at_or_above_alpha"])


def weak_shows_txt(wk: dict) -> str:
    """What a flagged row shows, worded by how many of the two nominal tests have p >= alpha."""
    both = len(wk["tests_with_p_at_or_above_alpha"]) == len(WEAK_TEST_NAMES)
    return ("a slope that neither nominal test distinguishes from 0" if both
            else "a slope that one of the two nominal tests does not distinguish from 0")


def weak_slope(fit: dict, alpha: float = NOMINAL_ALPHA) -> dict:
    """Descriptive flag: nominal p >= alpha for the unemployment slope in the OLS t or the HAC normal test."""
    u = fit["coefficients"]["unemployment"]
    tests = [nm for nm, p in (("OLS", u["p_ols_t_df"]), ("HAC", u["p_hac_normal"])) if p >= alpha]
    return {"flag": bool(tests), "tests_with_p_at_or_above_alpha": tests, "alpha": alpha,
            "p_ols_t_df": u["p_ols_t_df"], "p_hac_normal": u["p_hac_normal"], "r2": fit["r2"],
            "rule": (f"descriptive flag added after review (not in the config): nominal p >= {alpha:g} for the "
                     f"unemployment slope in the OLS t test (n - k df) or the HAC normal test. It selects nothing. "
                     f"Neither test is a valid significance test here (autocorrelated residuals), so an unflagged "
                     f"slope is not established either.")}


def check_manifest(infos: list[dict]) -> dict:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ents = man["entries"]
    by_path = {e.get("local_path"): (k, e) for k, e in ents.items() if e.get("local_path")}
    files = []
    for inf in infos:
        k, e = by_path.get(inf["file"], (None, {}))
        files.append({"file": inf["file"], "manifest_entry": k, "status": e.get("status"), "url": e.get("url"),
                      "access_date_utc": e.get("access_date_utc"),
                      "config_code": (e.get("filters") or {}).get("config_code"),
                      "sha256": inf["sha256"], "sha256_matches_manifest": inf["sha256"] == e.get("sha256")})
    failed = [{"entry": k, "url": e.get("url"), "access_date_utc": e.get("access_date_utc"),
               "message": e.get("message")} for k, e in ents.items() if e.get("status") == "failed"]
    return {"manifest": _rel(MANIFEST), "user_agent": man.get("user_agent"), "n_entries": len(ents),
            "n_ok": sum(e.get("status") == "ok" for e in ents.values()), "n_failed": len(failed),
            "failed_entries": failed, "files_used": files,
            "all_used_files_status_ok": all(f["status"] == "ok" for f in files),
            "all_used_files_sha256_match": all(f["sha256_matches_manifest"] for f in files)}


# ----------------------------------------------------------------------------- satellite
def lag_pairs(years, year_aware: bool = True) -> list[tuple[int, int]]:
    """(t, s) index pairs with s one step before t: consecutive calendar years, or adjacent rows."""
    years = [int(y) for y in years]
    if year_aware:
        pos = {y: i for i, y in enumerate(years)}
        return [(pos[y], pos[y - 1]) for y in years if (y - 1) in pos]
    return [(i, i - 1) for i in range(1, len(years))]


def hac_cov(X, e, xtx_inv, pairs, lags: int = HAC_LAGS):
    """Newey-West covariance, Bartlett weight 1 - 1/(lags+1) for lag 1, no small-sample correction."""
    if lags != 1:
        raise ValueError("only the pre-specified 1-lag Newey-West is implemented")
    xe = X * e[:, None]
    s = xe.T @ xe
    g = np.zeros_like(s)
    for t, u in pairs:
        g += np.outer(xe[t], xe[u])
    s = s + (1.0 - 1.0 / (lags + 1)) * (g + g.T)
    return xtx_inv @ s @ xtx_inv


def durbin_watson(e, pairs) -> float:
    return float(sum((e[t] - e[u]) ** 2 for t, u in pairs) / float(e @ e))


def fit_satellite(data: pd.DataFrame, regressors: tuple[str, ...], min_years: int) -> dict:
    """OLS of logit(NPL/100) on 1 + regressors over the years where all of them and NPL are present."""
    from scipy import stats

    d = data[["npl", *regressors]].dropna().sort_index()
    years = [int(y) for y in d.index]
    limits = {c: int(data[c].dropna().index.max()) for c in ("npl", *regressors)}
    out = {"regressors": list(regressors), "n_years": len(years),
           "year_first": years[0] if years else None, "year_last": years[-1] if years else None,
           "fit_years": year_ranges(years), "years_missing_inside": gaps_inside(years),
           "last_year_by_series": limits}
    if len(years) < min_years:
        out.update(status="skipped", reason=f"{len(years)} complete years < minimum_years {min_years}")
        return out
    y = logit(d["npl"].to_numpy(float) / 100.0)
    X = np.column_stack([np.ones(len(d))] + [d[r].to_numpy(float) for r in regressors])
    names = ["intercept", *regressors]
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    xtx_inv = np.linalg.inv(X.T @ X)
    e = y - X @ beta
    ssr, sst = float(e @ e), float(((y - y.mean()) ** 2).sum())
    se_ols = np.sqrt(np.diag(ssr / (n - k) * xtx_inv))
    p_year, p_row = lag_pairs(years, True), lag_pairs(years, False)
    se_hac = np.sqrt(np.diag(hac_cov(X, e, xtx_inv, p_year)))
    se_hac_row = np.sqrt(np.diag(hac_cov(X, e, xtx_inv, p_row)))
    loo = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        loo[i] = X[i] @ np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    press = e / (1.0 - h)
    r2 = 1.0 - ssr / sst
    coefs = {}
    for j, nm in enumerate(names):
        t_ols, t_hac = beta[j] / se_ols[j], beta[j] / se_hac[j]
        coefs[nm] = {"coef": beta[j], "se_ols": se_ols[j], "se_hac": se_hac[j],
                     "se_hac_row_adjacent": se_hac_row[j], "t_ols": t_ols, "t_hac": t_hac,
                     "p_ols_t_df": float(2 * stats.t.sf(abs(t_ols), n - k)),
                     "p_hac_normal": float(2 * stats.norm.sf(abs(t_hac)))}
    out.update(
        status="ok", n_params=k, coefficients=coefs, r2=r2, adj_r2=1.0 - (1.0 - r2) * (n - 1) / (n - k),
        durbin_watson=durbin_watson(e, p_year), durbin_watson_row_adjacent=durbin_watson(e, p_row),
        n_lag1_pairs_calendar=len(p_year), n_lag1_pairs_row=len(p_row),
        loo_rmse_logit=float(np.sqrt(np.mean((y - loo) ** 2))),
        loo_refit_vs_press_max_abs_diff=float(np.max(np.abs((y - loo) - press))),
        resid_sd_logit=float(np.sqrt(ssr / (n - k))),
        data=[{"year": yr, "npl_pct": float(d["npl"].iloc[i]), "logit_npl": float(y[i]),
               **{r: float(d[r].iloc[i]) for r in regressors}, "fitted": float(X[i] @ beta),
               "residual": float(e[i]), "loo_prediction": float(loo[i])} for i, yr in enumerate(years)])
    return out


# ----------------------------------------------------------------------------- scenarios and overlay
def scenario_values(u: pd.Series, fit_years, window: tuple[int, int], mult: dict) -> dict:
    """Baseline = mean over the window; scenario = baseline + k * SD(level over the fit years, ddof 1)."""
    win = [y for y in range(window[0], window[1] + 1) if y in u.index]
    if not win:
        raise ValueError(f"no unemployment value in {window}")
    u_base = float(u.loc[win].mean())
    u_sd = float(u.loc[list(fit_years)].std(ddof=1))
    sc = {s: {"sd_multiplier": k, "u_delta": k * u_sd, "u_value": u_base + k * u_sd} for s, k in mult.items()}
    # Descriptive only (added after review): the fit-year range, and whether a scenario value lies outside it.
    fu = u.loc[list(fit_years)]
    fy = sorted(int(y) for y in fit_years)
    rng = {"u_fit_min": {"year": int(fu.idxmin()), "value": float(fu.min())},
           "u_fit_max": {"year": int(fu.idxmax()), "value": float(fu.max())},
           "u_fit_first": {"year": fy[0], "value": float(u.loc[fy[0]])},
           "u_fit_last": {"year": fy[-1], "value": float(u.loc[fy[-1]])},
           "u_latest": {"year": int(max(u.index)), "value": float(u.loc[int(max(u.index))])}}
    for v in sc.values():
        v["outside_fit_range"] = bool(v["u_value"] < rng["u_fit_min"]["value"]
                                      or v["u_value"] > rng["u_fit_max"]["value"])
    return {"u_baseline": u_base, "baseline_years": win, "u_sd": u_sd, **rng, "scenarios": sc}


def pi_prime(pi: float, b_u: float, delta_u: float) -> float:
    """pi'_s = logistic(logit(pi) + b_u * delta_u); exactly pi when the shift is zero."""
    z = float(b_u) * float(delta_u)
    if z == 0.0:
        return float(pi)
    return float(logistic(math.log(pi / (1.0 - pi)) + z))


def logit_shift(pi_new: float, pi_base: float) -> float:
    return float(np.log(pi_new / (1 - pi_new)) - np.log(pi_base / (1 - pi_base)))


def prior_shift(p, pi_new: float, pi_base: float):
    """The I8 prior shift: logit p' = logit p + logit pi_new - logit pi_base (identity at zero shift)."""
    s = logit_shift(pi_new, pi_base)
    if s == 0.0:
        return np.asarray(p, dtype=float).copy()
    return logistic(logit(p) + s)


def ecl(pd_prime, ead, lgd: float) -> float:
    return float(np.sum(np.asarray(pd_prime, float) * lgd * np.asarray(ead, float)))


def cell_key(margin: float, lgd: float) -> str:
    return f"be_m{margin:g}_lgd{lgd:g}"


def decision_metrics(pdp, y, cells, cutoff_base: float, q: float = APPROVAL_Q) -> dict:
    out = {}
    for margin, lgd in cells:
        a = pdp < margin / (margin + lgd)
        k = cell_key(margin, lgd)
        out[f"{k}_approval"] = float(a.mean())
        out[f"{k}_expected_dr"] = float(pdp[a].mean()) if a.any() else float("nan")
        out[f"{k}_realised_dr"] = float(y[a].mean()) if a.any() else float("nan")
    c = float(np.quantile(pdp, q))
    a80 = pdp <= c
    out.update({"cutoff80_pd_prime": c, "approval_at_cutoff80": float(a80.mean()),
                "expected_dr_approved_at80": float(pdp[a80].mean()),
                "realised_dr_approved_at80": float(y[a80].mean()),
                "approval_at_baseline_cutoff80": float((pdp <= cutoff_base).mean())})
    return out


# ----------------------------------------------------------------------------- portfolio
def load_portfolio(spec: dict) -> tuple[pd.DataFrame, dict]:
    """SK_ID_CURR, TARGET, AMT_CREDIT, st7 OOF PD and U1 bag OOF PD, with alignment checks."""
    meta = json.loads(META.read_text(encoding="utf-8"))
    train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    y_meta = np.asarray(meta["y"], dtype=np.int64)
    oof = np.asarray(np.load(ST7_OOF, allow_pickle=False), dtype=np.float64)
    comb = np.load(ST7_COMB, allow_pickle=False)
    rows = np.asarray(comb["rows"], dtype=np.int64)
    c_lr = np.asarray(comb["c_lr"], dtype=np.float64)
    st7 = pd.Series(oof, index=train_ids)
    via = pd.Series(logistic(c_lr), index=train_ids[rows]).reindex(st7.index)
    diff = (st7 - via).abs()
    chk = {"st7_alignment": {
        "method": "oof.npy indexed by meta.json train_ids (meta order) vs sigmoid(c_lr) indexed by "
                  "train_ids[rows], reindexed by SK_ID_CURR",
        "n_train_ids": int(train_ids.size), "train_ids_unique": bool(pd.Index(train_ids).is_unique),
        "oof_len": int(oof.size), "oof_finite": int(np.isfinite(oof).sum()), "n_rows": int(rows.size),
        "rows_unique": bool(pd.Index(rows).is_unique), "rows_cover_all": bool(np.array_equal(np.sort(rows),
                                                                                           np.arange(oof.size))),
        "n_unmatched": int(diff.isna().sum()), "max_abs_diff": float(diff.max())}}
    app = pd.read_csv(APP_TRAIN, usecols=["SK_ID_CURR", "TARGET", "AMT_CREDIT"])
    df = pd.DataFrame({"SK_ID_CURR": train_ids, "y_meta": y_meta, "st7": oof})
    df = df.merge(app, on="SK_ID_CURR", how="left", validate="1:1")
    u1 = pd.read_csv(spec["u1_path"], usecols=["SK_ID_CURR", "TARGET", spec["u1_col"]])
    u1 = u1.rename(columns={"TARGET": "TARGET_u1", spec["u1_col"]: "u1_bag3"})
    df = df.merge(u1, on="SK_ID_CURR", how="left", validate="1:1")
    chk["labels"] = {"n_application_train": int(len(app)), "n_merged": int(len(df)),
                     "target_missing": int(df["TARGET"].isna().sum()),
                     "meta_y_vs_target_mismatches": int((df["y_meta"] != df["TARGET"]).sum()),
                     "n": int(len(df)), "n_pos": int(df["TARGET"].sum())}
    chk["u1_alignment"] = {"file": _rel(spec["u1_path"]), "column": spec["u1_col"],
                           "n_file": int(len(u1)), "missing_after_merge": int(df["u1_bag3"].isna().sum()),
                           "target_mismatches": int((df["TARGET_u1"] != df["TARGET"]).sum()),
                           "finite": int(np.isfinite(df["u1_bag3"]).sum())}
    ead = df["AMT_CREDIT"]
    chk["ead"] = {"missing": int(ead.isna().sum()), "min": float(ead.min()), "max": float(ead.max()),
                  "total": float(ead.sum())}
    bad = (chk["st7_alignment"]["n_unmatched"] or chk["st7_alignment"]["oof_finite"] != len(df)
           or chk["labels"]["target_missing"] or chk["labels"]["meta_y_vs_target_mismatches"]
           or chk["u1_alignment"]["missing_after_merge"] or chk["u1_alignment"]["target_mismatches"]
           or chk["ead"]["missing"] or chk["ead"]["min"] <= 0)
    if bad:
        raise ValueError(f"alignment failed: {json.dumps(_clean(chk))}")
    return df[["SK_ID_CURR", "TARGET", "AMT_CREDIT", "st7", "u1_bag3"]].copy(), chk


# ----------------------------------------------------------------------------- figure
FIG_W = 6.27                   # A4 text width (in): the figure is placed at 100 % width, so font sizes are final
FS_TEXT = 7.0                  # smallest font size in the figure (pt at final size)
CAP_WRAP = 140                 # caption characters per line at FS_TEXT over FIG_W (checked on the PNG)


def figure_caption(fits: dict, scen: dict, spec: dict) -> str:
    """Caption printed under the figure and written to summary.json (outputs.figure_caption)."""
    w0, w1 = spec["baseline_window"]
    fitted = [c for c in spec["countries"] if fits[c]["primary"].get("status") == "ok"]
    slope = {c: fits[c]["primary"]["coefficients"]["unemployment"]["coef"] for c in fitted}
    neg = [c for c in fitted if slope[c] < 0]
    weak = [c for c in fitted if fits[c]["primary"]["weak_slope_flag"]["flag"]]
    ext = [c for c in fitted if scen[c]["primary"]["scenarios"]["severe"]["outside_fit_range"]]
    cap = ("Satellite per country: OLS of logit(NPL/100) on 1 + unemployment, World Bank WDI annual series "
           f"(NPL ratio {spec['series_used']['npl']}, unemployment {spec['series_used']['unemployment']}). "
           f"Scenarios: {w0}\u2013{w1} mean unemployment + 0 / 1 / 2 SD of its level over the fit years (the SD "
           "includes trend, so it is not a shock size; no probability or horizon is attached). "
           "\u03c0\u2032 = logistic(logit \u03c0 + slope \u00d7 \u0394u); PD\u2032 = I8 prior shift of the st7 OOF "
           "PDs to \u03c0\u2032; ECL = \u03a3 PD\u2032 \u00d7 LGD \u00d7 AMT_CREDIT. Assumptions: single period; no "
           "IFRS 9 staging, no lifetime PD, no discounting, no prepayment; LGD constant; pure prior shift; the "
           f"training rate \u03c0 is taken as the rate at {w0}\u2013{w1} unemployment (cannot be checked: the data "
           "have no dates); the slope on bank-system NPL (90+ days past due or unlikely to pay) is transferred to "
           "TARGET = 1, which means payment difficulties, not default. NPL definitions and write-off practices "
           "differ by country, so slopes are not comparable across panels.")
    if fitted:
        dws = [fits[c]["primary"]["durbin_watson"] for c in fitted]
        if neg:
            cap += (f" The estimated slope is negative for {_and(neg)} (ECL falls under stress, shown as estimated) "
                    f"and positive elsewhere")
        else:
            cap += f" The estimated slope is positive in all {len(fitted)} panels"
        if weak:
            both = all(len(fits[c]["primary"]["weak_slope_flag"]["tests_with_p_at_or_above_alpha"])
                       == len(WEAK_TEST_NAMES) for c in weak)
            cap += (f"; for {_and(weak)} it is not distinguishable from 0 "
                    + ("even by the nominal" if both else "by at least one of the two nominal")
                    + f" {100 * NOMINAL_ALPHA:g} % tests (\u2018weak fit\u2019)")
        cap += (f". The residuals are autocorrelated (Durbin\u2013Watson {min(dws):.2f}\u2013{max(dws):.2f}), so "
                f"no panel\u2019s slope should be read as established.")
    if ext:
        cap += f" Severe lies outside the fit-year unemployment range for {_and(ext)} (extrapolation)."
    return cap


def make_figure(table: pd.DataFrame, fits: dict, spec: dict, stem: Path, caption: str) -> list[str]:
    """Small multiples (CZE first) of scenario ECL as % of total EAD, primary satellite, st7 scores.

    Drawn at the report's text width (FIG_W in, no tight bounding box), so every font size is its printed size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False})
    countries, base_c = spec["countries"], spec["baseline_country"]
    lo, hi = sorted(spec["lgd"])
    style = {lo: (SLOT1, "o", 4.6), hi: (SLOT2, "D", 4.1)}          # colour + marker shape (print/CVD)
    d = table[(table["scores"] == "st7") & (table["satellite_model"] == "primary")
              & table["scenario"].isin(SCENARIOS)]
    cols = {g: f"ecl_lgd{g:g}_pct_ead" for g in (lo, hi)}
    ymax = float(np.nanmax(d[list(cols.values())].to_numpy(float))) if len(d) else 1.0
    span = ymax * 1.15
    ncol = 3
    nrow = math.ceil(len(countries) / ncol)
    cap_txt = textwrap.fill(caption, CAP_WRAP)
    n_cap = cap_txt.count("\n") + 1
    # layout in inches
    left, right, gap = 0.44, 0.04, 0.26
    top_h, head_h, plot_h, tick_h = 0.80, 0.60, 1.12, 0.40
    cap_h = n_cap * FS_TEXT * 1.32 / 72 + 0.16
    row_h = head_h + plot_h + tick_h
    fig_h = top_h + nrow * row_h - 0.12 + cap_h        # the last row needs less space below its ticks
    pw = (FIG_W - left - right - (ncol - 1) * gap) / ncol
    fig = plt.figure(figsize=(FIG_W, fig_h))
    axes = []
    for i in range(nrow * ncol):
        r, j = divmod(i, ncol)
        y0 = fig_h - top_h - r * row_h - head_h - plot_h
        rect = [(left + j * (pw + gap)) / FIG_W, y0 / fig_h, pw / FIG_W, plot_h / fig_h]
        axes.append(fig.add_axes(rect, sharey=axes[0] if axes else None))
    for ax in axes[len(countries):]:
        ax.set_visible(False)

    def above(ax, text, pts, **kw):                 # text at a fixed height (points) above the axes' top left
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, pts), textcoords="offset points",
                    ha="left", va="baseline", annotation_clip=False, **kw)

    for i, (ax, iso3) in enumerate(zip(axes, countries)):
        fit = fits[iso3]["primary"]
        head = f"{iso3}  (baseline country)" if iso3 == base_c else f"{iso3}  (sensitivity)"
        above(ax, head, 34.5, fontsize=8.0, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="y", length=0, labelsize=FS_TEXT, colors=INK2, labelleft=i % ncol == 0)
        ax.tick_params(axis="x", length=0, labelsize=FS_TEXT, colors=INK2, pad=2.5)
        ax.set_xlim(-0.28, 2.95)
        ax.set_xticks([0, 1, 2], ["Baseline", "Adverse\n+1 SD", "Severe\n+2 SD"])
        if fit.get("status") != "ok":
            ax.text(0.5, 0.5, textwrap.fill(f"skipped: {fit.get('reason')}", 30), transform=ax.transAxes,
                    ha="center", va="center", fontsize=FS_TEXT, color=INK2)
            continue
        b = fit["coefficients"]["unemployment"]
        above(ax, f"slope {b['coef']:+.3f} (HAC SE {b['se_hac']:.3f})", 24.0, fontsize=FS_TEXT, color=INK2)
        above(ax, f"R\u00b2 {fit['r2']:.2f}, {fit['fit_years'].replace('-', '\u2013')}, n = {fit['n_years']}",
              15.0, fontsize=FS_TEXT, color=INK2)
        wk = fit["weak_slope_flag"]
        if wk["flag"]:
            above(ax, f"weak fit: slope p \u2265 {wk['alpha']:g} ({', '.join(wk['tests_with_p_at_or_above_alpha'])})",
                  6.0, fontsize=FS_TEXT, color=INK, fontweight="bold")
        sub = d[d["country"] == iso3].set_index("scenario").reindex(list(SCENARIOS))
        for g in (hi, lo):
            col, mk, ms = style[g]
            yv = sub[cols[g]].to_numpy(float)
            ax.plot([0, 1, 2], yv, color=col, lw=1.4, marker=mk, ms=ms, mec="white", mew=0.9, zorder=3,
                    solid_capstyle="round", solid_joinstyle="round")
            ax.text(2.14, yv[-1], f"{yv[-1]:.2f} %", ha="left", va="center", fontsize=FS_TEXT, color=INK)
            if iso3 == base_c:                       # direct series names, once, beside the adverse marks
                up = g == hi
                ax.text(1.0, yv[1] + (0.07 if up else -0.07) * span, f"LGD {g:g}", ha="center",
                        va="bottom" if up else "top", fontsize=FS_TEXT, color=INK2)
    for ax in axes[::ncol]:
        ax.set_ylabel("ECL, % of total EAD", fontsize=7.5, color=INK2, labelpad=3)
    axes[0].set_ylim(0, span)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    x0 = 0.05 / FIG_W
    fig.text(x0, 1 - 0.06 / fig_h, "Scenario ECL as % of total EAD by country: primary satellite, st7 OOF PDs",
             ha="left", va="top", fontsize=9.5, color=INK, fontweight="bold")
    fig.text(x0, 1 - 0.29 / fig_h, "Scenario overlay, not validated against Home Credit labels", ha="left",
             va="top", fontsize=8.0, color=INK2)
    bl = d[d["scenario"] == "baseline"]
    if len(bl):
        vals = {g: sorted(set(np.round(bl[cols[g]].to_numpy(float), 2))) for g in (lo, hi)}
        same = all(len(v) == 1 for v in vals.values())
        txt = (f"Baseline {vals[lo][0]:.2f} % (LGD {lo:g}) and {vals[hi][0]:.2f} % (LGD {hi:g}) in every panel, "
               f"by construction (\u03c0\u2032 = {100 * spec['pi_num'] / spec['pi_den']:.2f} %)") if same else \
              "Baseline differs between panels"
        fig.text(x0, 1 - 0.49 / fig_h, txt, ha="left", va="top", fontsize=7.5, color=INK2)
    handles = [Line2D([0], [0], color=style[g][0], lw=1.4, marker=style[g][1], ms=style[g][2], mec="white",
                      mew=0.9, label=f"LGD {g:g}") for g in (lo, hi)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1 - 0.03 / FIG_W, 1 - 0.25 / fig_h), ncol=2,
               frameon=False, fontsize=7.5, labelcolor=INK2, handlelength=2.0, borderaxespad=0.0,
               columnspacing=1.2)
    fig.text(x0, 0.07 / fig_h, cap_txt, ha="left", va="bottom", fontsize=FS_TEXT, color=INK2, linespacing=1.32)
    written = []
    for ext in ("pdf", "png"):
        p = stem.with_suffix(f".{ext}")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, facecolor="white",                       # no tight bbox: width stays FIG_W
                    metadata={"CreationDate": None} if ext == "pdf" else None)   # byte-stable PDF
        written.append(_rel(p))
    plt.close(fig)
    return written


# ----------------------------------------------------------------------------- driver
def build(spec: dict) -> dict:
    """All computations; returns the rows of the table and the parts of the summary."""
    countries, base_c = spec["countries"], spec["baseline_country"]
    series, infos = {}, []
    for iso3 in countries:
        frame = {}
        for key in SERIES_KEYS:
            s, info = load_wb_series(iso3, spec["series_used"][key])
            info.update(country=iso3, series=key, config_code=spec["series_config"][key])
            frame[key] = s
            infos.append(info)
        series[iso3] = pd.DataFrame(frame).sort_index()
    manifest = check_manifest(infos)
    log(f"series: {len(infos)} files, manifest status ok for all: {manifest['all_used_files_status_ok']}, "
        f"sha256 match for all: {manifest['all_used_files_sha256_match']}")
    if not (manifest["all_used_files_status_ok"] and manifest["all_used_files_sha256_match"]):
        raise ValueError("a World Bank file does not match data/external/macro_r3/metadata/manifest.json")

    port, chk = load_portfolio(spec)
    y = port["TARGET"].to_numpy(int)
    ead = port["AMT_CREDIT"].to_numpy(float)
    pi = spec["pi_num"] / spec["pi_den"]
    chk["pi"] = {"config": f"{spec['pi_num']:,} / {spec['pi_den']:,}", "value": pi,
                 "labels": f"{int(y.sum()):,} / {len(y):,}",
                 "labels_equal_config": bool(int(y.sum()) == spec["pi_num"] and len(y) == spec["pi_den"])}
    if not chk["pi"]["labels_equal_config"]:
        raise ValueError(f"observed default rate {y.sum()}/{len(y)} differs from the config's pi")
    scores = {"st7": port["st7"].to_numpy(float), "u1_bag3": port["u1_bag3"].to_numpy(float)}
    chk["mean_pd_vs_pi"] = {k: {"mean_pd": float(v.mean()), "pi": pi, "diff": float(v.mean() - pi),
                                "ratio": float(v.mean() / pi)} for k, v in scores.items()}
    log(f"st7 alignment max |oof.npy - sigmoid(c_lr)| = {chk['st7_alignment']['max_abs_diff']:.3e}; "
        f"mean st7 PD {scores['st7'].mean():.6f} vs pi {pi:.6f}; mean u1_bag3 {scores['u1_bag3'].mean():.6f}")

    cells = [(m, g) for m in spec["margin"] for g in spec["lgd"]]
    ead_total = float(ead.sum())
    fits, scen, rows = {}, {}, []
    for iso3 in countries:
        fits[iso3], scen[iso3] = {}, {}
        data = series[iso3]
        for model, regs in MODELS.items():
            fit = fit_satellite(data, regs, spec["minimum_years"])
            fits[iso3][model] = fit
            ident = {"country": iso3, "country_role": "baseline" if iso3 == base_c else "sensitivity",
                     "satellite_model": model}
            sat = {"n_years": fit["n_years"], "year_first": fit["year_first"], "year_last": fit["year_last"],
                   "fit_years": fit["fit_years"], "years_missing_inside": fit["years_missing_inside"],
                   "npl_indicator": spec["series_used"]["npl"]}
            if fit["status"] != "ok":
                log(f"{iso3} {model}: SKIPPED ({fit['reason']})")
                rows.append({**ident, "scores": "", "scenario": "", "status": "skipped", **sat,
                             "notes": f"skipped: {fit['reason']}", "assumptions": assumptions_short(spec)})
                continue
            co = fit["coefficients"]
            b_u = float(co["unemployment"]["coef"])
            fit["weak_slope_flag"] = weak_slope(fit)
            sat.update({"intercept": co["intercept"]["coef"], "b_unemployment": b_u,
                        "se_ols_b_unemployment": co["unemployment"]["se_ols"],
                        "se_hac_b_unemployment": co["unemployment"]["se_hac"],
                        "b_inflation": co.get("inflation", {}).get("coef", np.nan),
                        "se_ols_b_inflation": co.get("inflation", {}).get("se_ols", np.nan),
                        "se_hac_b_inflation": co.get("inflation", {}).get("se_hac", np.nan),
                        "r2": fit["r2"], "adj_r2": fit["adj_r2"], "durbin_watson": fit["durbin_watson"],
                        "loo_rmse_logit": fit["loo_rmse_logit"]})
            fit_years = [r["year"] for r in fit["data"]]
            sv = scenario_values(data["unemployment"].dropna(), fit_years, spec["baseline_window"],
                                 spec["sd_multiplier"])
            infl_base = None
            if "inflation" in regs:
                win = [yr for yr in range(spec["baseline_window"][0], spec["baseline_window"][1] + 1)
                       if yr in data["inflation"].dropna().index]
                infl_base = float(data["inflation"].loc[win].mean())
            for s in SCENARIOS:
                sv["scenarios"][s]["logit_shift_formula"] = b_u * sv["scenarios"][s]["u_delta"]
                sv["scenarios"][s]["pi_prime"] = pi_prime(pi, b_u, sv["scenarios"][s]["u_delta"])
                sv["scenarios"][s]["pi_prime_no_identity_branch"] = float(
                    logistic(math.log(pi / (1 - pi)) + b_u * sv["scenarios"][s]["u_delta"]))
            sv["inflation_baseline"] = infl_base
            scen[iso3][model] = sv
            pis = {s: sv["scenarios"][s]["pi_prime"] for s in SCENARIOS}
            log(f"{iso3} {model:9s} n={fit['n_years']:2d} {fit['fit_years']:16s} b_u={b_u:+.4f} "
                f"(OLS SE {co['unemployment']['se_ols']:.4f}, HAC SE {co['unemployment']['se_hac']:.4f}) "
                f"R2={fit['r2']:.3f} DW={fit['durbin_watson']:.2f} LOO-RMSE={fit['loo_rmse_logit']:.3f} | "
                f"u_base={sv['u_baseline']:.3f} sd={sv['u_sd']:.3f} | pi' "
                + " ".join(f"{s}={pis[s]:.5f}" for s in SCENARIOS)
                + (f" | WEAK slope (p >= {NOMINAL_ALPHA:g}: "
                   f"{', '.join(fit['weak_slope_flag']['tests_with_p_at_or_above_alpha'])})"
                   if fit["weak_slope_flag"]["flag"] else "")
                + "".join(f" | {s} u outside fit-year range" for s in SCENARIOS
                          if sv["scenarios"][s]["outside_fit_range"]))
            notes_fit = []
            wk = fit["weak_slope_flag"]
            if wk["flag"]:
                notes_fit.append(f"WEAK satellite: R^2 {fit['r2']:.3f}, unemployment slope not distinguishable from "
                                 f"0 at the nominal {NOMINAL_ALPHA:g} level in {weak_tests_txt(wk)} (OLS t test p "
                                 f"{wk['p_ols_t_df']:.3f}; HAC normal test p {wk['p_hac_normal']:.3f}); this row "
                                 f"shows the arithmetic of {weak_shows_txt(wk)} (flag selects nothing; see "
                                 f"summary.json limitations)")
            short = [c for c, yr in fit["last_year_by_series"].items() if yr == fit["year_last"]
                     and fit["year_last"] < max(fit["last_year_by_series"].values())]
            if short:
                notes_fit.append(f"fit ends {fit['year_last']}, the last year of {' and '.join(short)}")
            if fit["years_missing_inside"] != "none":
                notes_fit.append(f"fit years not contiguous ({fit['fit_years']}): Newey-West and Durbin-Watson "
                                 f"pair consecutive calendar years only (row-adjacent values in summary.json)")
            if b_u < 0:
                notes_fit.append("b_unemployment < 0: the stress scenarios LOWER pi' and ECL (reported as "
                                 "estimated, not changed)")
            if infl_base is not None:
                notes_fit.append(f"inflation held at its {spec['baseline_window'][0]}-{spec['baseline_window'][1]}"
                                 f" mean ({infl_base:.4f} %) in every scenario")
            for sname in (["st7", "u1_bag3"] if iso3 == base_c else ["st7"]):
                p = scores[sname]
                c_base = float(np.quantile(prior_shift(p, pis["baseline"], pi), APPROVAL_Q))
                notes_sc = list(notes_fit)
                if sname != "st7":
                    notes_sc.append(f"{sname}: U1 3-seed bag OOF, CZE-only descriptive sensitivity")
                per = {}
                for s in SCENARIOS:
                    pdp = prior_shift(p, pis[s], pi)
                    r = {**ident, "scores": sname, "scenario": s, "status": "ok", **sat,
                         "u_baseline_2014_2018": sv["u_baseline"], "u_sd_fit_years": sv["u_sd"],
                         "sd_multiplier": sv["scenarios"][s]["sd_multiplier"],
                         "u_scenario": sv["scenarios"][s]["u_value"],
                         "u_delta_vs_baseline": sv["scenarios"][s]["u_delta"],
                         "u_scenario_outside_fit_range": sv["scenarios"][s]["outside_fit_range"],
                         "inflation_baseline_2014_2018": infl_base if infl_base is not None else np.nan,
                         "scenario_weight_illustrative": spec["weights"][s],
                         "logit_shift": logit_shift(pis[s], pi), "pi_prime": pis[s],
                         "mean_pd_prime": float(pdp.mean()), "ead_total": ead_total}
                    for g in spec["lgd"]:
                        r[f"ecl_lgd{g:g}"] = ecl(pdp, ead, g)
                        r[f"ecl_lgd{g:g}_pct_ead"] = 100.0 * r[f"ecl_lgd{g:g}"] / ead_total
                    r.update(decision_metrics(pdp, y, cells, c_base))
                    note = list(notes_sc)
                    if s == "baseline":
                        note.insert(0, f"baseline: pi' = pi = {spec['pi_num']:,}/{spec['pi_den']:,} by "
                                       f"construction, so PD' = PD")
                    if sv["scenarios"][s]["outside_fit_range"]:
                        note.append(f"u_scenario {_outside_txt(sv, s)}: outside the fit-year unemployment range, so "
                                    f"this row extrapolates the satellite")
                    r["notes"] = "; ".join(note)
                    r["assumptions"] = assumptions_short(spec)
                    rows.append(r)
                    per[s] = r
                w = spec["weights"]
                # scenario_weight_illustrative is a per-scenario field: blank on this row (the weights are in
                # the notes and in summary.json portfolio.scenario_weights_illustrative), so a sum over the
                # four rows of a group of weight x ECL does not count the weighted ECL twice.
                pw = {**ident, "scores": sname, "scenario": PW, "status": "ok", **sat,
                      "u_baseline_2014_2018": sv["u_baseline"], "u_sd_fit_years": sv["u_sd"],
                      "u_scenario_outside_fit_range": np.nan,
                      "inflation_baseline_2014_2018": infl_base if infl_base is not None else np.nan,
                      "scenario_weight_illustrative": np.nan,
                      "pi_prime": sum(w[s] * per[s]["pi_prime"] for s in SCENARIOS),
                      "mean_pd_prime": sum(w[s] * per[s]["mean_pd_prime"] for s in SCENARIOS),
                      "ead_total": ead_total}
                for g in spec["lgd"]:
                    for c in (f"ecl_lgd{g:g}", f"ecl_lgd{g:g}_pct_ead"):
                        pw[c] = sum(w[s] * per[s][c] for s in SCENARIOS)
                pw_notes = [f"probability-weighted with ILLUSTRATIVE weights baseline {w['baseline']:g} / adverse "
                            f"{w['adverse']:g} / severe {w['severe']:g} (configs/macro_overlay.yaml); pi_prime, "
                            f"mean_pd_prime and ECL are the weighted averages; scenario_weight_illustrative, the "
                            f"scenario fields and the decision metrics are not defined for this row", *notes_sc]
                ext_s = [s for s in SCENARIOS if sv["scenarios"][s]["outside_fit_range"]]
                if ext_s:
                    pw_notes.append(f"includes the {_and(ext_s)} scenario, which extrapolates beyond the fit-year "
                                    f"unemployment range")
                pw["notes"] = "; ".join(pw_notes)
                pw["assumptions"] = assumptions_short(spec)
                rows.append(pw)
    return {"rows": rows, "fits": fits, "scenarios": scen, "series_info": infos, "manifest": manifest,
            "checks": chk, "port": port, "pi": pi, "cells": cells, "scores": scores}


def run_checks(res: dict, spec: dict) -> dict:
    """Post-hoc checks on the computed rows (the alignment checks are done while loading)."""
    chk = res["checks"]
    tab = pd.DataFrame(res["rows"])
    ok = tab[(tab["status"] == "ok") & tab["scenario"].isin(SCENARIOS)]
    base = ok[ok["scenario"] == "baseline"]
    pi = res["pi"]
    roundoff = [abs(res["scenarios"][c][m]["scenarios"]["baseline"]["pi_prime_no_identity_branch"] - pi)
                for c in res["scenarios"] for m in res["scenarios"][c]]
    chk["baseline_pi_prime"] = {
        "pi": pi, "rounded_4dp": round(pi, 4), "n_rows": int(len(base)),
        "all_exactly_pi": bool((base["pi_prime"] == pi).all()),
        "all_logit_shift_zero": bool((base["logit_shift"] == 0.0).all()),
        "max_roundoff_without_identity_branch": float(max(roundoff)) if roundoff else None}
    for sname in ("st7", "u1_bag3"):
        b = base[base["scores"] == sname]
        if len(b):
            chk.setdefault("baseline_mean_pd_prime_equals_mean_pd", {})[sname] = bool(
                (b["mean_pd_prime"] == float(res["scores"][sname].mean())).all())
    mono, neg = [], []
    lg = [f"ecl_lgd{g:g}" for g in spec["lgd"]]
    for (c, m, s), g in ok.groupby(["country", "satellite_model", "scores"], sort=False):
        g = g.set_index("scenario").reindex(list(SCENARIOS))
        b_u = float(g["b_unemployment"].iloc[0])
        inc = all(bool(np.all(np.diff(g[col].to_numpy(float)) > 0)) for col in lg)
        dec = all(bool(np.all(np.diff(g[col].to_numpy(float)) < 0)) for col in lg)
        rec = {"country": c, "satellite_model": m, "scores": s, "b_unemployment": b_u,
               "ecl_increasing": inc, "ecl_decreasing": dec,
               "consistent_with_slope_sign": bool(inc if b_u > 0 else dec if b_u < 0 else not (inc or dec))}
        mono.append(rec)
        if b_u < 0:
            neg.append(rec)
    chk["ecl_monotonicity"] = {"rule": "ECL must rise baseline < adverse < severe when b_unemployment > 0 "
                                       "(and fall when it is < 0; negative slopes are reported, not fixed)",
                               "all_consistent": all(r["consistent_with_slope_sign"] for r in mono),
                               "negative_slopes": neg, "groups": mono}
    # I8 implementation check against scripts/findings/i8_prior_shift.prior_correct
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.findings.i8_prior_shift import prior_correct  # noqa: E402  (read-only reuse)
        diffs = []
        p = res["scores"]["st7"]
        for c in res["scenarios"]:
            for m in res["scenarios"][c]:
                for s in SCENARIOS:
                    pn = res["scenarios"][c][m]["scenarios"][s]["pi_prime"]
                    diffs.append(float(np.max(np.abs(prior_shift(p, pn, pi) - prior_correct(p, pn, pi)))))
        chk["prior_shift_vs_i8"] = {"n_comparisons": len(diffs), "max_abs_diff": max(diffs)}
    except Exception as exc:  # recorded, not fatal
        chk["prior_shift_vs_i8"] = {"error": f"{type(exc).__name__}: {exc}"}
    # 80 % cut-off: the shift is monotone, so the scenario cut-off is the shifted baseline cut-off
    n = len(res["scores"]["st7"])
    devs = []
    for (c, m, s), g in ok.groupby(["country", "satellite_model", "scores"], sort=False):
        g = g.set_index("scenario")
        cb = float(g.loc["baseline", "cutoff80_pd_prime"])
        for sc in SCENARIOS:
            devs.append(abs(float(logit(g.loc[sc, "cutoff80_pd_prime"])) - float(logit(cb))
                            - float(g.loc[sc, "logit_shift"])))
    chk["cutoff80"] = {"quantile_method": "numpy default ('linear')", "n": n,
                       "virtual_index": APPROVAL_Q * (n - 1),
                       "max_abs_dev_logit_cutoff_vs_shifted_baseline": max(devs) if devs else None,
                       "baseline_approval_at_own_cutoff": sorted(set(
                           float(v) for v in ok.loc[ok["scenario"] == "baseline", "approval_at_cutoff80"]))}
    loo = [f["loo_refit_vs_press_max_abs_diff"] for c in res["fits"] for f in res["fits"][c].values()
           if f.get("status") == "ok"]
    chk["loo_refit_vs_press"] = {"max_abs_diff": max(loo) if loo else None}
    hac_same = {f"{c}/{m}": bool(np.isclose(f["coefficients"]["unemployment"]["se_hac"],
                                             f["coefficients"]["unemployment"]["se_hac_row_adjacent"],
                                             rtol=0, atol=1e-15))
                for c in res["fits"] for m, f in res["fits"][c].items() if f.get("status") == "ok"}
    chk["hac_calendar_vs_row_adjacent_identical"] = hac_same
    return chk


def write_table(rows: list[dict], spec: dict, path: Path) -> pd.DataFrame:
    lead = ["country", "country_role", "satellite_model", "scores", "scenario", "status", "n_years",
            "year_first", "year_last", "fit_years", "years_missing_inside", "npl_indicator", "intercept",
            "b_unemployment", "se_ols_b_unemployment", "se_hac_b_unemployment", "b_inflation",
            "se_ols_b_inflation", "se_hac_b_inflation", "r2", "adj_r2", "durbin_watson", "loo_rmse_logit",
            "u_baseline_2014_2018", "u_sd_fit_years", "sd_multiplier", "u_scenario", "u_delta_vs_baseline",
            "u_scenario_outside_fit_range", "inflation_baseline_2014_2018", "scenario_weight_illustrative", "logit_shift", "pi_prime",
            "mean_pd_prime", "ead_total"]
    lead += [c for g in spec["lgd"] for c in (f"ecl_lgd{g:g}", f"ecl_lgd{g:g}_pct_ead")]
    lead += [f"{cell_key(m, g)}_{x}" for m in spec["margin"] for g in spec["lgd"]
             for x in ("approval", "expected_dr", "realised_dr")]
    lead += ["cutoff80_pd_prime", "approval_at_cutoff80", "expected_dr_approved_at80",
             "realised_dr_approved_at80", "approval_at_baseline_cutoff80", "notes", "assumptions"]
    tab = pd.DataFrame(rows)
    tab = tab.reindex(columns=lead + [c for c in tab.columns if c not in lead])
    path.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(path, index=False, lineterminator="\n")
    return tab


def deviations(spec: dict) -> list[dict]:
    out = []
    for k in SERIES_KEYS:
        c, u = spec["series_config"][k], spec["series_used"][k]
        if c != u:
            out.append({
                "item": f"series.{k}", "config": c, "used": u,
                "what": f"The config's {k} code {c} is rejected by the World Bank API: error 120 'Invalid value' "
                        f"on the data endpoint for all six countries (failed entries kept in "
                        f"{_rel(MANIFEST)}) and on the indicator endpoint (a request made outside the fetch "
                        f"script, not in the manifest; see npl_code_history). The WDI series the config describes, {u} 'Bank "
                        f"nonperforming loans to total gross loans (%)' (source 2, World Development Indicators; "
                        f"source organisation IMF Financial Soundness Indicators, per "
                        f"{_rel(RAW_DIR)}/metadata_worldbank_{u}.json), was downloaded and used instead "
                        f"(scripts/revision/r3_fetch_worldbank.py and this module, CODE_FIXES).",
                "binding_rule_not_met": "The config requires a later change to be committed before the run that "
                                        "uses it and to be listed under `amendments`. At this run `amendments` "
                                        f"was {spec['amendments']!r}"
                                        + (": the series was substituted without a committed amendment (the job "
                                           "that wrote this module may not edit configs/ or commit)."
                                           if not spec["amendments"] else "."),
                "action_needed": f"The owner should commit an amendment (series.npl: {u}, listed under "
                                 f"`amendments`) and re-run. CODE_FIXES then does nothing and the same files "
                                 f"are read."})
    return out


# Choices the first run made where the pre-specification was silent. Amendment 1 (6819431) records the ones it
# names; the others are listed as such. Written to summary.json `implementation_choices`.
IMPLEMENTATION_CHOICES = [
    "SD of the unemployment level: sample SD (ddof = 1) over the model's fit years. The pre-specification did not "
    "say which; amendment 1 records this choice.",
    "Newey-West: Bartlett weights with 1 lag (weight 0.5), no small-sample correction (the statsmodels default "
    "for cov_type='HAC'; statsmodels is not installed, so this is implemented with numpy). Amendment 1 records "
    "this choice.",
    "Lag-1 pairs for Newey-West and Durbin-Watson are consecutive calendar years. This matters only for SVK, "
    "whose fit years are 2005 and 2008-2025, where the 2005 -> 2008 step is not treated as a lag of 1 year. The "
    "row-adjacent values (statsmodels' behaviour) are in summary.json. Amendment 1 records this choice.",
    "Scenario delta = k * SD (k = 0, 1, 2), computed directly, so the baseline delta is exactly 0; pi' at zero "
    "shift and PD' at zero shift are identity branches (as in i8_prior_shift.prior_correct).",
    "The 80 % cut-off is np.quantile(PD', 0.8) with numpy's default 'linear' method; approval under a cut-off is "
    "PD' <= cut-off. The break-even rule uses the config's strict PD' < margin / (margin + LGD). Amendment 1 "
    "records this choice.",
    "The U1 sensitivity is run for both satellite models of CZE. The pre-specification said 'CZE only, descriptive' "
    "without naming a model; amendment 1 records this choice.",
    "Reported beyond the config: t statistics and p-values (OLS: t with n - k df; HAC: normal), the residual SD, "
    "the expected and realised default rates among approved at the 80 % cut-off, the probability-weighted "
    "pi' and mean PD', and the World Bank values used.",
    "Added after the R3 review (2026-12-26; not in the config; they select nothing and change no estimate): the "
    "descriptive weak_slope_flag per fit (nominal p >= 0.05 for the unemployment slope in the OLS t test or the "
    "HAC normal test), shown in the notes, the limitations, the run log and the figure; the column "
    "u_scenario_outside_fit_range (scenario unemployment outside the min-max over the fit years) with the "
    "fit-year range in `scenarios`; R^2 in the figure panels; and a blank scenario_weight_illustrative on "
    "probability_weighted rows (it held the sum of the weights, 1.0, before; the weights are in the notes and "
    "in portfolio.scenario_weights_illustrative).",
]


def _config_commit(path: Path) -> dict:
    """Last commit that touched the config and whether the working copy differs from it (None outside git)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        rel = _rel(path)
        return {"last_commit": git("log", "-1", "--format=%h %s", "--", rel),
                "working_copy_differs": bool(git("status", "--porcelain", "--", rel))}
    except Exception:  # noqa: BLE001
        return {"last_commit": None, "working_copy_differs": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--table", default=None, help="override outputs.table")
    ap.add_argument("--figure", default=None, help="override outputs.figure (the .pdf path; .png is written too)")
    ap.add_argument("--summary", default=None, help="override outputs.summary")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):          # a redirected Windows console must not crash the run log
        sys.stdout.reconfigure(errors="backslashreplace")
    t0 = time.time()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    spec = read_spec(Path(a.config))
    table_p = Path(a.table) if a.table else spec["outputs"]["table"]
    fig_p = Path(a.figure) if a.figure else spec["outputs"]["figure"]
    summ_p = Path(a.summary) if a.summary else spec["outputs"]["summary"]
    log(f"R3 macro overlay | config {spec['config']} (sha256 {spec['config_sha256'][:12]}) | started {started}")
    log(f"countries {spec['countries']} | series used {spec['series_used']} (config {spec['series_config']})")
    for dv in deviations(spec):
        log(f"DEVIATION {dv['item']}: config {dv['config']} -> used {dv['used']}; amendments {spec['amendments']}")
    res = build(spec)
    chk = run_checks(res, spec)
    tab = write_table(res["rows"], spec, table_p)
    log(f"table: {_rel(table_p)} ({len(tab)} rows, {tab.shape[1]} columns)")
    caption = figure_caption(res["fits"], res["scenarios"], spec)
    figs = [] if a.no_figure else make_figure(tab, res["fits"], spec, fig_p.with_suffix(""), caption)
    if figs:
        log(f"figure: {', '.join(figs)}")

    base_c = spec["baseline_country"]
    head = tab[(tab["country"] == base_c) & (tab["satellite_model"] == "primary") & (tab["scores"] == "st7")]
    hl = {}
    for _, r in head.iterrows():
        hl[r["scenario"]] = {"pi_prime": r["pi_prime"], "mean_pd_prime": r["mean_pd_prime"],
                             **{f"ecl_lgd{g:g}": r[f"ecl_lgd{g:g}"] for g in spec["lgd"]},
                             **{f"ecl_lgd{g:g}_pct_ead": r[f"ecl_lgd{g:g}_pct_ead"] for g in spec["lgd"]},
                             **{k: r[k] for k in r.index if k.startswith("be_m") or k.startswith("cutoff80")
                                or k.startswith("approval_at")}}
    summary = {
        "phase": "R3 macro scenario overlay", "module": "src/macro_overlay.py",
        "run": {"started_utc": started, "runtime_s": round(time.time() - t0, 1),
                "command": "mkdir -p results/revision/r3_macro && .venv/Scripts/python.exe -m src.macro_overlay "
                           "> results/revision/r3_macro/run.log 2>&1",
                "run_log": "results/revision/r3_macro/run.log (shell redirect of stdout and stderr)",
                "python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__, "randomness": "none (no seed needed)"},
        "pre_specification": {"config": spec["config"], "config_sha256": spec["config_sha256"],
                              "config_commit": _config_commit(Path(a.config)),
                              "config_status": spec["config_status"],
                              "amendments_at_run": spec["amendments"]},
        "label": "scenario overlay, NOT a model feature; not validated against Home Credit labels",
        "ifrs9_5_5_17": IFRS9_5_5_17,
        "deviations_from_config": deviations(spec),
        "implementation_choices": IMPLEMENTATION_CHOICES,
        "npl_code_history": NPL_CODE_HISTORY,
        "revision_plan_inputs_not_used": REVISION_PLAN_INPUTS_NOT_USED,
        "assumptions": ASSUMPTIONS, "limitations": limitations(res["fits"], res["scenarios"], spec),
        "outputs": {"table": _rel(table_p), "figure": figs, "figure_caption": caption, "summary": _rel(summ_p)},
        "inputs": {"config": spec["config"], "macro_raw_dir": _rel(RAW_DIR), "manifest": _rel(MANIFEST),
                   "application_train": {"file": _rel(APP_TRAIN), "columns_read": ["SK_ID_CURR", "TARGET",
                                                                                   "AMT_CREDIT"]},
                   "st7_oof": {"file": _rel(ST7_OOF), "sha256": sha256_file(ST7_OOF)},
                   "st7_combiners": {"file": _rel(ST7_COMB), "sha256": sha256_file(ST7_COMB)},
                   "meta": {"file": _rel(META), "sha256": sha256_file(META)},
                   "u1_oof": {"file": _rel(spec["u1_path"]), "column": spec["u1_col"],
                              "sha256": sha256_file(spec["u1_path"])}},
        "portfolio": {"n": int(len(res["port"])), "n_pos": int(res["port"]["TARGET"].sum()), "pi": res["pi"],
                      "ead_total_amt_credit": float(res["port"]["AMT_CREDIT"].sum()),
                      "u8_cells": [{"margin": m, "lgd": g, "breakeven_pd": m / (m + g)} for m, g in res["cells"]],
                      "scenario_weights_illustrative": spec["weights"]},
        "series": {"config_codes": spec["series_config"], "codes_used": spec["series_used"],
                   "indicator_metadata": [indicator_meta(spec["series_used"][k]) for k in SERIES_KEYS],
                   "manifest_check": res["manifest"], "files": res["series_info"]},
        "satellite": res["fits"], "scenarios": res["scenarios"],
        "headline_baseline_country": {"country": base_c, "satellite_model": "primary", "scores": "st7",
                                      "by_scenario": hl, "source_table": _rel(table_p)},
        "overlay_rows": tab.to_dict(orient="records"),
        "checks": chk,
    }
    summ_p.parent.mkdir(parents=True, exist_ok=True)
    summ_p.write_text(json.dumps(_clean(summary), indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    log(f"summary: {_rel(summ_p)}")

    log("\nchecks")
    s7 = chk["st7_alignment"]
    log(f"  st7 alignment: max |oof.npy - sigmoid(c_lr)| = {s7['max_abs_diff']:.3e} over {s7['n_rows']} rows "
        f"(unmatched {s7['n_unmatched']}, rows cover all {s7['rows_cover_all']})")
    log(f"  labels: meta y vs TARGET mismatches {chk['labels']['meta_y_vs_target_mismatches']}; "
        f"n {chk['labels']['n']}, n_pos {chk['labels']['n_pos']}; pi {chk['pi']['value']:.10f} "
        f"({chk['pi']['labels']})")
    for k, v in chk["mean_pd_vs_pi"].items():
        log(f"  mean {k} PD {v['mean_pd']:.6f} vs pi {v['pi']:.6f}: diff {v['diff']:+.6f}, ratio {v['ratio']:.4f}")
    bp = chk["baseline_pi_prime"]
    log(f"  baseline pi' == pi exactly in all {bp['n_rows']} baseline rows: {bp['all_exactly_pi']} "
        f"(roundoff without the identity branch <= {bp['max_roundoff_without_identity_branch']:.2e})")
    em = chk["ecl_monotonicity"]
    log(f"  ECL monotone in the direction of b_u for all groups: {em['all_consistent']}; negative slopes: "
        + (", ".join(f"{r['country']}/{r['satellite_model']} b_u={r['b_unemployment']:+.4f}"
                     for r in em["negative_slopes"]) or "none"))
    log(f"  prior shift vs i8 prior_correct: {chk['prior_shift_vs_i8']}")
    log(f"  80% cut-off: {chk['cutoff80']['quantile_method']}, virtual index {chk['cutoff80']['virtual_index']}, "
        f"max |logit c_s - logit c_base - shift| = {chk['cutoff80']['max_abs_dev_logit_cutoff_vs_shifted_baseline']}"
        f"; baseline approval at its own cut-off {chk['cutoff80']['baseline_approval_at_own_cutoff']}")
    log(f"  LOO refit vs PRESS max abs diff: {chk['loo_refit_vs_press']['max_abs_diff']}")
    log(f"  HAC calendar-year pairs == row-adjacent pairs: {chk['hac_calendar_vs_row_adjacent_identical']}")
    for c in res["fits"]:
        for m, f in res["fits"][c].items():
            if f.get("status") == "ok" and f["years_missing_inside"] != "none":
                u = f["coefficients"]["unemployment"]
                log(f"    {c}/{m} ({f['fit_years']}): HAC SE calendar {u['se_hac']:.6f} vs row-adjacent "
                    f"{u['se_hac_row_adjacent']:.6f}; DW calendar {f['durbin_watson']:.4f} vs row-adjacent "
                    f"{f['durbin_watson_row_adjacent']:.4f} ({f['n_lag1_pairs_calendar']} vs "
                    f"{f['n_lag1_pairs_row']} lag-1 pairs)")
    log(f"\nheadline {base_c} primary st7")
    for s, v in hl.items():
        log(f"  {s:20s} pi'={v['pi_prime']:.6f} mean PD'={v['mean_pd_prime']:.6f} "
            + " ".join(f"ECL@{g:g}={v[f'ecl_lgd{g:g}']:.6e} ({v[f'ecl_lgd{g:g}_pct_ead']:.4f} % EAD)"
                       for g in spec["lgd"]))
    log(f"done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
