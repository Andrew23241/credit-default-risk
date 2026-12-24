"""Full-data refit, Phase 2 stack (pre-registered in docs/plan_beyond_u1.md, 2026-12-24).

Same members and the same c_lr weights as the base stack (all-row fit on the members' OOF logits,
exactly as stack_multi), but the test input of each refitted member is the logit of the mean
probability of its full-data seeds (results/push/runs_full/<tag>/seed{s}_test.npy) instead of the
5-fold average. Members without full-data predictions keep their 5-fold-average test inputs.
Check first: with nothing replaced, the submission must equal the base stack's submission.

Usage: python -m scripts.push.stack_full --base st7 --name st7f [--refit TAG ...] [--check-only]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import stack_multi as sm  # noqa: E402

PUSH = ROOT / "results" / "push"
REFIT = ["f5_v3", "f5_v2lllpd_lr02", "f5m_xgb", "f5m_cat", "f5m_lin", "f5v_hist", "f5v_noext"]
N_SEEDS = 3


def main(o):
    base = json.loads((PUSH / "stack" / o.base / "summary.json").read_text(encoding="utf-8"))
    assert base["chosen"] == "c_lr", "only the c_lr combiner is supported"
    a = sm.parse(["--name", o.name, "--tags", *base["tags"]] + (["--nn"] if base["nn"] else []))
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y_all = np.asarray(meta["y"], dtype=int)
    train_ids, test_ids = np.asarray(meta["train_ids"], np.int64), np.asarray(meta["test_ids"], np.int64)
    members, common, _ = sm.build_members(a, meta)
    assert common == [1, 2, 3, 4, 5]
    names = list(members)
    rows = np.ones(len(y_all), bool)
    for m in members.values():
        rows &= m["mask"]
    ridx = np.flatnonzero(rows)
    y = y_all[ridx]
    Z = np.column_stack([members[n]["oof"][ridx] for n in names])
    cells = sm.cached_segments(sm.RAW, np.r_[train_ids, test_ids], PUSH / "stack" / "_cache" / "segments.parquet")
    cell, cell_te = cells[: len(train_ids)][ridx], cells[len(train_ids):]
    clr = sm.FACTORY["c_lr"]().fit(Z, y, cell)

    def test_inputs(replace):
        Zt = []
        for n in names:
            m = members[n]
            if n in replace:
                Zt.append(sm.logit(np.mean([np.load(f) for f in replace[n]], axis=0)))
            else:
                v = np.mean([t for k in common for t in m["tests"][k]], axis=0)
                Zt.append(sm.logit(v) if m["kind"] == "run" else v)
        return np.column_stack(Zt)

    Z0 = test_inputs({})
    p0 = clr.prob(Z0, cell_te)
    ref = pd.read_csv(PUSH / "stack" / o.base / f"submission_{o.base}.csv")
    assert (ref.SK_ID_CURR.to_numpy() == test_ids).all()
    diff = float(np.abs(p0 - ref.TARGET.to_numpy()).max())
    print(f"reproduction of {o.base}: max |p - submission| = {diff:.3g}", flush=True)
    if diff > 1e-9:
        raise SystemExit("base stack not reproduced; stop")
    if o.check_only:
        return
    replace = {}
    for n in o.refit:
        fs = sorted((PUSH / "runs_full" / n).glob("seed*_test.npy"))
        if len(fs) != N_SEEDS:
            raise SystemExit(f"{n}: {len(fs)} full-data seeds found, {N_SEEDS} required")
        replace[n] = fs
    Z1 = test_inputs(replace)
    p1 = clr.prob(Z1, cell_te)
    out = PUSH / "stack" / o.name
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"submission_{o.name}.csv"
    pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": p1}).to_csv(f, index=False)
    sp = lambda u, v: float(pd.Series(u).corr(pd.Series(v), method="spearman"))  # noqa: E731
    summ = {"name": o.name, "base": o.base, "tags": base["tags"], "nn": base["nn"], "members": names,
            "chosen": f"c_lr ({o.base} weights; full-data refit test inputs for {len(replace)} members)",
            "chosen_auroc": base["combiners"]["c_lr"]["auroc"],
            "note": "OOF AUROC is the base stack's (model unchanged; only test-time member fits differ)",
            "refit_members": {n: [str(x.name) for x in fs] for n, fs in replace.items()},
            "reproduction_max_abs_diff": diff,
            "test_spearman_vs_base": sp(p1, p0),
            "member_test_logit": {n: {"spearman_vs_5fold": sp(Z1[:, j], Z0[:, j]),
                                      "mean_shift": float((Z1[:, j] - Z0[:, j]).mean()),
                                      "sd_ratio": float(Z1[:, j].std() / Z0[:, j].std())}
                                  for j, n in enumerate(names) if n in replace},
            "test": {"written": True, "path": str(f), "rows": int(len(test_ids))}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("test_spearman_vs_base", "member_test_logit")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="st7")
    ap.add_argument("--name", default="st7f")
    ap.add_argument("--refit", nargs="+", default=REFIT)
    ap.add_argument("--check-only", action="store_true")
    main(ap.parse_args())
