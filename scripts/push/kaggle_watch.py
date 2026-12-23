"""Submit every new complete push prediction to Kaggle once (user request 2026-12-21: "submit to
kaggle anyway, as long as we have new model / predictions"). Descriptive only: the leaderboard is
never used for selection; scores are appended to tables/kaggle_submissions.csv.

Sources scanned:
  results/push/runs/<tag>/        all 5 folds with test predictions -> make_submission (seeds found)
  results/push/stack/<name>/      submission_<name>.csv + summary.json
  results/push/nn/                SEQ-MIL history-only net: sigmoid(mean over folds of nn_logit)
Already-submitted files are tracked in results/push/kaggle_submitted.json.

Usage: python -m scripts.push.kaggle_watch [--loop 300] [--dry]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PUSH = ROOT / "results" / "push"
STATE = PUSH / "kaggle_submitted.json"
KAGGLE = str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
COMP = "home-credit-default-risk"
TABLE = ROOT / "tables" / "kaggle_submissions.csv"


def _state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(s):
    STATE.write_text(json.dumps(s, indent=1), encoding="utf-8")


def candidates():
    out = []
    for d in sorted((PUSH / "runs").glob("*")):
        if d.name.startswith(("s_", "smoke_")):
            continue  # fold-1 screens and smoke runs are not full predictions
        tests = list(d.glob("fold*_seed*_test.npy"))
        folds = {p.name.split("_")[0] for p in tests}
        per_fold = {}
        for p in tests:
            per_fold.setdefault(p.name.split("_")[0], set()).add(int(p.name.split("_seed")[1].split("_")[0]))
        # only complete bags: every fold must have the same seed set (no partial seed bags)
        if len(folds) == 5 and len({frozenset(v) for v in per_fold.values()}) == 1:
            seeds = sorted(next(iter(per_fold.values())))
            n = len(tests)
            out.append(("run", d.name, f"{d.name}@{n}", seeds))
    for d in sorted((PUSH / "stack").glob("*")):
        f = d / f"submission_{d.name}.csv"
        if f.exists() and (d / "summary.json").exists():
            out.append(("stack", d.name, f"stack:{d.name}@{int(f.stat().st_mtime)}", None))
    if all((PUSH / "nn" / f"fold{k}_test.npy").exists() for k in range(1, 6)):
        out.append(("nn", "nn", "nn@5", None))
    return out


def build(kind, name, seeds):
    """Return (csv path, cv_oof, description)."""
    if kind == "run":
        r = subprocess.run([sys.executable, "-m", "scripts.push.make_submission", name, "--seeds",
                            *map(str, seeds)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        d = PUSH / "runs" / name
        summ = json.loads((d / "oof_summary.json").read_text(encoding="utf-8"))
        f = d / f"submission_{name}.csv"
        if not f.exists():
            raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
        return f, summ["AUROC"], f"push run {name} (seeds {seeds}), 5-fold OOF {summ['AUROC']:.5f}"
    if kind == "stack":
        d = PUSH / "stack" / name
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        ch = summ.get("chosen") or summ.get("choice") or "?"
        auc = None
        for key in ("chosen_auroc", "chosen_AUROC"):
            auc = summ.get(key, auc)
        if auc is None:
            comb = summ.get("combiners", {})
            if isinstance(comb, dict) and isinstance(comb.get(ch), dict):
                auc = comb[ch].get("auroc") or comb[ch].get("AUROC")
        desc = f"push stack {name}: members {summ.get('members')}; combiner {ch}; OOF {auc}"
        return d / f"submission_{name}.csv", auc, desc[:480]
    if kind == "nn":
        m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
        names = json.loads((PUSH / "nn" / "fold1_names.json").read_text(encoding="utf-8"))
        j = names.index("nn_logit")
        z = np.mean([np.load(PUSH / "nn" / f"fold{k}_test.npy")[:, j] for k in range(1, 6)], axis=0)
        f = PUSH / "nn" / "submission_nn.csv"
        pd.DataFrame({"SK_ID_CURR": m["test_ids"], "TARGET": 1 / (1 + np.exp(-z))}).to_csv(f, index=False)
        y = np.asarray(m["y"]); oof = np.full(len(y), np.nan)
        for k in range(1, 6):
            va = np.asarray(m["folds"][k - 1]["valid"])
            oof[va] = np.load(PUSH / "nn" / f"fold{k}_valid.npy")[:, j]
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, oof))
        return f, auc, f"push SEQ-MIL history-only network alone (no application inputs), OOF {auc:.5f}"
    raise ValueError(kind)


def _submissions():
    """Parsed `kaggle competitions submissions --csv`; skips any lines printed before the CSV header
    (e.g. the CLI's 'outdated kaggle version' warning, which goes to stdout)."""
    r = subprocess.run([KAGGLE, "competitions", "submissions", "-c", COMP, "--csv"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = r.stdout.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("ref,")), None)
    if start is None:
        raise RuntimeError("cannot parse kaggle submissions: " + (r.stdout + r.stderr)[-300:])
    return list(csv.DictReader(lines[start:]))


def _scored(f, desc):
    """Earliest COMPLETE submission of this file name with this exact description, else None."""
    done = [x for x in _submissions() if x.get("fileName") == f.name
            and (x.get("description") or "").strip() == desc.strip() and "COMPLETE" in (x.get("status") or "")]
    return min(done, key=lambda x: int(x["ref"])) if done else None


def submit(f, desc):
    sub = pd.read_csv(f)
    assert sub.shape == (48744, 2) and sub.TARGET.notna().all(), "bad submission shape"
    row = _scored(f, desc)  # already uploaded and scored (e.g. an earlier pass timed out): no re-upload
    if row:
        return row
    r = subprocess.run([KAGGLE, "competitions", "submit", "-c", COMP, "-f", str(f), "-m", desc],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "Successfully" not in r.stdout + r.stderr:
        raise RuntimeError((r.stdout + r.stderr)[-400:])
    for _ in range(60):
        time.sleep(30)
        row = _scored(f, desc)
        if row:
            return row
    raise RuntimeError("scoring timed out (no re-upload next pass: _scored adopts it once complete)")


def record(name, cv, row, f, desc):
    with open(TABLE, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([name, "push", f"{cv:.6f}" if isinstance(cv, float) else "",
                                 row.get("publicScore"), row.get("privateScore"),
                                 f"Kaggle CLI late submission {row.get('date')} UTC (user-approved: "
                                 "'submit to kaggle anyway, as long as we have new model/predictions'); "
                                 "scores read back via kaggle competitions submissions",
                                 f"File {f.relative_to(ROOT).as_posix()}; Kaggle ref {row.get('ref')}; "
                                 f"{desc}. Descriptive only: leaderboard not used for model selection."])


def once(dry=False):
    st = _state()
    for kind, name, key, seeds in candidates():
        if key in st:
            continue
        try:
            f, cv, desc = build(kind, name, seeds)
            if dry:
                print("would submit", key, f, cv); continue
            row = submit(f, desc)
            record(name, cv, row, f, desc)
            st[key] = {"file": str(f), "public": row.get("publicScore"),
                       "private": row.get("privateScore"), "ref": row.get("ref"), "cv": cv}
            _save(st)
            print(time.strftime("%H:%M"), "submitted", key, "public", row.get("publicScore"),
                  "private", row.get("privateScore"), flush=True)
        except Exception as e:  # noqa: BLE001
            print(time.strftime("%H:%M"), "failed", key, e, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--loop", type=int, default=0)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    while True:
        once(a.dry)
        if not a.loop:
            break
        time.sleep(a.loop)
