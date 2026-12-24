"""Gate for results/push/queue_r1.sh: project the R1 wall time from the fresh R0 timing and refuse to start
above the ceiling the user approved (13 h, Checkpoint R1, 2026-12-24).

Measured (results/runs/<stamp>_r0_timing/timing.json, n_jobs 16, machine otherwise idle):
  E  encoder seconds per fold (R3 protocol, arm I), mean of 5 folds; x1.05 for arms with up to 12 more columns
  F  default LightGBM fit + predict seconds per fold, mean of 5 folds
  U  U1 fit + predict seconds, fold 1 (696 columns)
  load  application load + features
Assumed (not measured; stated in the output): E2 preprocessing 240 s per call, E2 logistic 90 s per fit,
WoE scorecard 30 s each, the st7 re-stack member = f5_v3's own fit time (results/push/runs/f5_v3/metrics.csv),
each stack 2 x st7's time (results/push/stack/st7/summary.json), analysis 300 s.

Counts: 35 encodings, 355 default fits (350 + 5 parity), 10 E2 + 10 U1 + 10 logistic, 15 WoE, 1 member, 2 stacks.
Exit 0 = start; exit 3 = projection above the ceiling; exit 4 = no fresh timing found.
Writes results/revision/r1_projection.json.

Usage: .venv/Scripts/python.exe scripts/revision/r1_gate.py --ceiling-h 13 --after <unix time>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ASSUMED = {"e2_s": 240.0, "logistic_s": 90.0, "woe_s": 30.0, "analysis_s": 300.0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ceiling-h", type=float, default=13.0)
    ap.add_argument("--after", type=float, default=0.0, help="only timing runs written after this unix time")
    ap.add_argument("--timing", default=None, help="code-path test only: explicit timing.json (smoke allowed)")
    a = ap.parse_args(argv)
    runs = [Path(a.timing)] if a.timing else sorted(
        p for p in (ROOT / "results" / "runs").glob("*_r0_timing/timing.json") if p.stat().st_mtime > a.after)
    if not runs:
        print("gate: no fresh R0 timing found", flush=True)
        return 4
    path = runs[-1]
    t = json.loads(path.read_text(encoding="utf-8"))
    if not a.timing and (t.get("smoke") or float(t.get("sample_frac", 0)) != 1.0):
        print(f"gate: {path} is not a full-data timing", flush=True)
        return 4
    A, B = t["A_default_lgbm_r3_config"], t["B_u1_one_fold"]
    pf = A["per_fold"]
    E = sum(p["encoder_s"] for p in pf) / len(pf)
    F = sum(p["fit_s"] + p["predict_s"] for p in pf) / len(pf)
    U = B["fit_s"] + B["predict_s"]
    member = float(pd.read_csv(ROOT / "results" / "push" / "runs" / "f5_v3" / "metrics.csv")["fit_s"].sum())
    stack = 2 * float(json.loads((ROOT / "results" / "push" / "stack" / "st7" / "summary.json")
                                 .read_text(encoding="utf-8"))["timing_s"]["total"])
    parts = {
        "load_s": 1.2 * A["load_and_features_s"],
        "encodings_s": 35 * 1.05 * E,
        "default_fits_s": 355 * F,
        "r14_e2_u1_logistic_s": 10 * (ASSUMED["e2_s"] + U + ASSUMED["logistic_s"]),
        "r14_woe_s": 15 * ASSUMED["woe_s"],
        "st7_member_s": member,
        "st7_stacks_s": 2 * stack,
        "analysis_s": ASSUMED["analysis_s"],
    }
    total = sum(parts.values())
    res = {"timing_file": str(path), "test_only": bool(a.timing), "measured": {"E_encoder_s": round(E, 1),
           "F_default_fit_predict_s": round(F, 1), "U_u1_fit_predict_s": round(U, 1),
           "load_s": A["load_and_features_s"]},
           "assumed": ASSUMED, "parts_s": {k: round(v, 1) for k, v in parts.items()},
           "total_h": round(total / 3600, 2), "ceiling_h": a.ceiling_h,
           "decision": "start" if total / 3600 <= a.ceiling_h else "stop (above ceiling)",
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = ROOT / "results" / "revision" / ("r1_projection_test.json" if a.timing else "r1_projection.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)
    return 0 if res["decision"] == "start" else 3


if __name__ == "__main__":
    sys.exit(main())
