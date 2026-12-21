"""CLI for the evolutionary feature-search evaluator (src/evo_eval.py).

Evaluations are serialised across processes with a file lock (results/push/evo/eval.lock), so
parallel proposers can call this safely; each call appends one JSON line to
results/push/evo/leaderboard.jsonl and prints it.

Usage: python -m scripts.push.evo_eval --file results/push/evo/cands/x.py --id x --lens repay --round 1
       python -m scripts.push.evo_eval --setup        (build the parquet cache + REF once)
"""
from __future__ import annotations

import argparse
import json
import msvcrt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import evo_eval as ev  # noqa: E402


class Lock:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        self.f = open(self.path, "a+b")
        while True:
            try:
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                return self
            except OSError:
                time.sleep(5)

    def __exit__(self, *a):
        self.f.seek(0)
        msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        self.f.close()


def main(a):
    if a.setup:
        with Lock(ev.EVO / "eval.lock"):
            T = ev.Tables()
            for n in ["application", *ev.TABLES]:
                t0 = time.perf_counter(); df = T(n)
                print(n, df.shape, f"{time.perf_counter() - t0:.0f}s", flush=True)
            R = ev.ref_setup(a.n_jobs)
            from sklearn.metrics import roc_auc_score
            print("REF", R["X"].shape, "inner-eval AUROC", roc_auc_score(R["y"][R["ie"]], R["ref"]))
        return
    t0 = time.perf_counter()
    with Lock(ev.EVO / "eval.lock"):
        waited = time.perf_counter() - t0
        res = ev.evaluate(a.file, n_jobs=a.n_jobs)
    res.update(id=a.id, lens=a.lens, round=a.round, file=str(a.file), wait_s=waited)
    with open(ev.EVO / "leaderboard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file")
    p.add_argument("--id", default="cand")
    p.add_argument("--lens", default="")
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--setup", action="store_true")
    main(p.parse_args())
