"""Run a single-fold finding script over several folds, logging wall time and peak memory.

The finding scripts (s4_ebm, c7_perturbation_stability, n2_topk_curve, c1_feature_corrclust,
n1_missingness_only) are NOT modified: this launcher runs ``<script> --sample-frac F --fold k
--n-jobs J [extra args]`` as a subprocess per fold, sequentially, polls the process tree's
resident memory (psutil, every ``--poll`` seconds) and writes one JSON log per series to
``results/findings/_fold_series_logs/<stamp>_<finding>_frac<F>.json`` (a new file; nothing is
overwritten). Each child writes its own run dir via scripts/pilots/common.pilot_run_dir
(results/smoke/..., never official); pool the folds afterwards with pool_folds.py.

Peak memory is the maximum observed sum of RSS over the child and its descendants (joblib /
loky workers included) at the polling instants, so it can miss very short spikes.

  .venv/Scripts/python.exe scripts/findings/run_fold_series.py --finding n1 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2
  .venv/Scripts/python.exe scripts/findings/run_fold_series.py --finding n1 --dry-run
Stops at the first failing fold (exit code recorded) unless --keep-going.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "results" / "findings" / "_fold_series_logs"

SCRIPTS = {
    "s4": "scripts/findings/s4_ebm.py",
    "c7": "scripts/findings/c7_perturbation_stability.py",
    "n2": "scripts/findings/n2_topk_curve.py",
    "c1": "scripts/findings/c1_feature_corrclust.py",
    "n1": "scripts/findings/n1_missingness_only.py",
}
MAX_N_JOBS = {"c7": 2}  # c7 itself refuses --n-jobs > 2


def build_commands(finding: str, sample_frac: float, folds, n_jobs: int, extra=(),
                   python: str = sys.executable) -> list[list[str]]:
    if finding not in SCRIPTS:
        raise ValueError(f"unknown finding {finding}")
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac must be in (0, 1]")
    bad = [k for k in folds if k not in (1, 2, 3, 4, 5)]
    if bad:
        raise ValueError(f"folds must be in 1..5, got {bad}")
    if n_jobs > MAX_N_JOBS.get(finding, 64):
        raise ValueError(f"{finding}: --n-jobs must be <= {MAX_N_JOBS[finding]}")
    return [[python, SCRIPTS[finding], "--sample-frac", str(sample_frac), "--fold", str(k),
             "--n-jobs", str(n_jobs), *extra] for k in folds]


def tree_rss_mb(proc) -> float:
    import psutil
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0.0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2 ** 20


def run_one(cmd: list[str], poll: float = 2.0) -> dict:
    import psutil
    start = time.perf_counter()
    child = subprocess.Popen(cmd, cwd=ROOT)
    ps = psutil.Process(child.pid)
    peak = 0.0
    while child.poll() is None:
        peak = max(peak, tree_rss_mb(ps))
        time.sleep(poll)
    return {"cmd": cmd, "returncode": child.returncode,
            "wall_seconds": time.perf_counter() - start, "peak_tree_rss_mb": peak}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--finding", required=True, choices=sorted(SCRIPTS))
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    a, extra = ap.parse_known_args(argv)
    cmds = build_commands(a.finding, a.sample_frac, a.folds, a.n_jobs, extra)
    if a.dry_run:
        for c in cmds:
            print(" ".join(c))
        return None

    log_dir = Path(a.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = log_dir / f"{stamp}_{a.finding}_frac{a.sample_frac}.json"
    log = {"finding": a.finding, "sample_frac": a.sample_frac, "folds": a.folds,
           "n_jobs": a.n_jobs, "extra_args": extra, "started_utc": stamp, "runs": []}
    for fold, cmd in zip(a.folds, cmds):
        print(f"[fold {fold}] {' '.join(cmd)}", flush=True)
        r = run_one(cmd, a.poll)
        r["fold"] = fold
        log["runs"].append(r)
        path.write_text(json.dumps(log, indent=2), encoding="utf-8")  # rewritten after each fold
        print(f"[fold {fold}] rc={r['returncode']} {r['wall_seconds']:.0f}s "
              f"peak {r['peak_tree_rss_mb']:.0f} MB", flush=True)
        if r["returncode"] != 0 and not a.keep_going:
            break
    log["total_wall_seconds"] = sum(r["wall_seconds"] for r in log["runs"])
    log["max_peak_tree_rss_mb"] = max(r["peak_tree_rss_mb"] for r in log["runs"])
    path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"log: {path}")
    return 0 if all(r["returncode"] == 0 for r in log["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main() or 0)
