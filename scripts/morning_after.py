"""Morning-after runner for the overnight U1 Kaggle run (analysis only; never uploads).

Steps (each a subprocess; output tee'd to logs/morning_<step>.log, or
logs/morning_smoke_<step>.log with --smoke):

1. find the newest *complete* official ``results/runs/*_predict_kaggle_u1`` dir (or take
   ``--u1-run``) and print ``summary.json["parity_vs_r1"]`` (seed-42 U1 vs R1's U1 OOF);
2. ``scripts/findings/u4_blend_calibrate.py``: cross-fitted blend over the R6 OOF columns
   + the U1 OOF columns (u1_*), with both kaggle_test_predictions.csv files as --test;
3. ``src.posthoc_full``, ``u8_profit_curve`` (``u8_profit_curve_full.py`` wrapper for official
   runs), ``h5_shift_coverage.py`` and ``h7_fairness.py`` on the U1 bag OOF column;
4. a candidate table (every candidate that has a submission file) sorted by pooled OOF
   AUROC on the rows all candidates share; the top row is the CV pick. It lists the
   submission files to upload. Kaggle leaderboard scores from tables/kaggle_submissions.csv
   are shown for reference only and are never used to sort or pick.

Nothing is uploaded. ``--dry-run`` only prints the commands. ``--smoke`` routes every
output to results/smoke (each underlying script has its own smoke/pilot path).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

R6_RUN = Path("results/runs/20261205T065127Z_predict_kaggle")
R1_U1_OOF = Path("results/runs/20261205T113854Z_run_experiments_baselines/oof/"
                 "lightgbm_tuned_u1_all_features.csv")
KAGGLE_TABLE = Path("tables/kaggle_submissions.csv")
# predict_kaggle.py writes these submission names for the R6 OOF columns
# (cross-checked against the file names in tables/kaggle_submissions.csv notes).
R6_SUBMISSIONS = {"lightgbm": "sub_lightgbm.csv", "xgboost": "sub_xgboost.csv",
                  "catboost": "sub_catboost.csv", "dual": "sub_dual_manifold_prototype.csv",
                  "hybrid": "sub_hybrid_prototype_gbdt.csv", "stacked": "sub_stacked_l2_logit.csv"}
U1_REQUIRED = ("summary.json", "kaggle_oof_predictions.csv", "kaggle_test_predictions.csv")
STEPS = ("u4", "posthoc", "u8", "h5", "h7", "table")
LB_NOTE = ("Kaggle LB columns are descriptive only (copied from tables/kaggle_submissions.csv); "
           "they are never used to sort or pick.")


# --------------------------------------------------------------------------- U1 run
def u1_run_complete(run_dir):
    return all((Path(run_dir) / f).exists() for f in U1_REQUIRED)


def find_latest_u1_run(runs_root=ROOT / "results" / "runs"):
    """Newest complete official *_predict_kaggle_u1 dir (names start with a UTC stamp)."""
    dirs = sorted(Path(runs_root).glob("*_predict_kaggle_u1*"), key=lambda p: p.name)
    complete = [d for d in dirs if d.is_dir() and u1_run_complete(d)]
    incomplete = [d for d in dirs if d.is_dir() and not u1_run_complete(d)]
    for d in incomplete:
        print(f"skipping incomplete U1 run (missing outputs): {d}")
    if not complete:
        raise SystemExit(f"no complete *_predict_kaggle_u1 run under {runs_root}")
    return complete[-1]


def u1_columns(summary):
    cols = list(summary["columns"])
    bag = [c for c in cols if c.startswith("u1_bag")]
    return cols, (bag[-1] if bag else cols[0])


def report_parity(summary, official):
    parity = summary.get("parity_vs_r1")
    print("\n== U1 parity vs R1 (seed-42 OOF vs R1 lightgbm_tuned_u1_all_features) ==")
    if parity is None:
        msg = "parity_vs_r1 ABSENT in summary.json (run was started without --r1-oof)"
        print(("WARNING: " if official else "") + msg)
        return None
    print(json.dumps(parity, indent=2))
    print("(same config and folds as R1: expect pearson near 1 and |delta| small; "
          "judge by eye, no threshold is applied here)")
    return parity


# --------------------------------------------------------------------------- commands
def build_commands(u1_run, r6_run, bag, smoke, n_jobs, stamp):
    py = sys.executable
    u1_oof = (Path(u1_run) / "kaggle_oof_predictions.csv").as_posix()
    u1_test = (Path(u1_run) / "kaggle_test_predictions.csv").as_posix()
    r6_oof = (Path(r6_run) / "kaggle_oof_predictions.csv").as_posix()
    r6_test = (Path(r6_run) / "kaggle_test_predictions.csv").as_posix()
    u1_prefix = Path(u1_run).name.split("_", 1)[-1]   # u8 column prefix (load_oofs)
    r6_prefix = Path(r6_run).name.split("_", 1)[-1]
    frac = "0.05" if smoke else "1.0"
    cmds = {}
    cmds["u4"] = [py, "scripts/findings/u4_blend_calibrate.py", "--oof", r6_oof, u1_oof,
                  "--test", r6_test, u1_test, "--n-random", "300", "--sample-frac", frac]
    if smoke:
        cmds["u4"].append("--smoke")
    # posthoc_full marks the run as smoke on its own when an input path contains "smoke"
    cmds["posthoc"] = [py, "-m", "src.posthoc_full", "--oof", u1_oof,
                       "--model-column", f"{bag},u1_seed42", "--n-jobs", str(n_jobs)]
    u8_models = [f"{u1_prefix}:{bag}", f"{u1_prefix}:u1_seed42", f"{r6_prefix}:lightgbm",
                 f"{r6_prefix}:xgboost", f"{r6_prefix}:stacked"]
    u8_script = "scripts/findings/u8_profit_curve.py" if smoke else \
        "scripts/findings/u8_profit_curve_full.py"
    cmds["u8"] = [py, u8_script, "--oof", u1_oof, r6_oof, "--models", *u8_models,
                  "--reference", f"{r6_prefix}:lightgbm",
                  "--n-boot", "200" if smoke else "1000", "--sample-frac", frac]
    cmds["h5"] = [py, "scripts/findings/h5_shift_coverage.py", "--oof", u1_oof, "--model", bag]
    if not smoke:
        out = Path("results/findings/h5_shift_coverage_full") / f"{Path(u1_run).name}__{bag}_{stamp}"
        cmds["h5"] += ["--full", "--out", out.as_posix()]
    cmds["h7"] = [py, "scripts/findings/h7_fairness.py", "--oof", u1_oof, "--p-col", bag,
                  "--n-jobs", str(n_jobs)]
    if not smoke:
        cmds["h7"].append("--full")
    return cmds


RUN_DIR_PATTERNS = (r"^run_dir:?\s+(\S.*)$", r"^posthoc_full run directory:\s+(\S.*)$",
                    r"^output:\s+(\S.*)$")


def parse_run_dir(text):
    found = None
    for line in text.splitlines():
        for pat in RUN_DIR_PATTERNS:
            m = re.match(pat, line.strip())
            if m:
                found = m.group(1).strip()
    return found


def run_logged(name, cmd, log_path):
    """Run cmd from the repo root, streaming stdout+stderr into log_path (appended)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== START {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
                  f":: {subprocess.list2cmdline(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace")
        for line in proc.stdout:
            log.write(line)
            lines.append(line)
        code = proc.wait()
        log.write(f"=== END exit={code}\n")
    print(f"[{name}] exit={code} log={log_path}")
    return code, "".join(lines)


# --------------------------------------------------------------------------- candidates
def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _repo_rel(path):
    """Repo-relative posix path when under ROOT (kaggle_submissions.csv notes use those)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def build_candidate_table(sources, kaggle_table=None):
    """sources: list of dicts {label, oof (path), columns: {oof_column: submission path}}.

    Candidates whose submission file does not exist are dropped (returned separately).
    AUROC is pooled OOF AUROC on the SK_ID_CURR rows shared by every candidate, so all rows
    are comparable. Sorted by that AUROC, descending: row 0 is the CV pick. DeLong vs the top
    row is added. Kaggle LB numbers are attached by exact submission path, descriptive only.
    """
    from src.metrics import delong_test

    frames, cands, missing = [], [], []
    for src in sources:
        df = pd.read_csv(src["oof"])
        ycol = "TARGET" if "TARGET" in df.columns else "y"
        for col, sub in src["columns"].items():
            if sub is None or not Path(sub).exists():
                missing.append({"candidate": f"{src['label']}:{col}", "submission": str(sub)})
                continue
            key = f"{src['label']}:{col}"
            frames.append(df[["SK_ID_CURR", ycol, col]].rename(
                columns={ycol: f"y__{key}", col: key}))
            cands.append({"candidate": key, "source": src["label"], "oof_file": str(src["oof"]),
                          "oof_column": col, "submission": _repo_rel(sub)})
    if not cands:
        return pd.DataFrame(), pd.DataFrame(missing)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="SK_ID_CURR", how="inner")
    ycols = [c for c in merged.columns if c.startswith("y__")]
    y = merged[ycols[0]].astype(int).to_numpy()
    for c in ycols[1:]:
        if not np.array_equal(merged[c].astype(int).to_numpy(), y):
            raise ValueError(f"TARGET mismatch between OOF files ({c})")
    for c in cands:
        c["n_rows"] = int(len(merged))
        c["oof_auroc"] = _auc(y, merged[c["candidate"]].to_numpy())
    table = pd.DataFrame(cands).sort_values("oof_auroc", ascending=False, kind="mergesort")
    table = table.reset_index(drop=True)
    top = table.loc[0, "candidate"]
    deltas, pvals = [], []
    for key in table["candidate"]:
        if key == top:
            deltas.append(0.0); pvals.append(np.nan); continue
        t = delong_test(y, merged[top].to_numpy(), merged[key].to_numpy())
        deltas.append(float(t["delta"])); pvals.append(float(t["p"]))
    table["delta_top_minus_this"] = deltas
    table["delong_p_vs_top"] = pvals
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["cv_pick"] = table["rank"] == 1
    table["public_lb_descriptive"] = np.nan
    table["private_lb_descriptive"] = np.nan
    if kaggle_table is not None and Path(kaggle_table).exists():
        kt = pd.read_csv(kaggle_table)
        for i, sub in table["submission"].items():
            hit = kt[kt["notes"].fillna("").str.contains(f"File {sub}", regex=False)]
            if len(hit) == 1:
                table.loc[i, "public_lb_descriptive"] = hit["public_lb"].iloc[0]
                table.loc[i, "private_lb_descriptive"] = hit["private_lb"].iloc[0]
    return table, pd.DataFrame(missing)


def write_blend_submission(u4_dir, out_dir, test_raw=ROOT / "data" / "raw" / "application_test.csv"):
    """Validated submission from u4's blend_test_predictions.csv (TARGET = Platt-calibrated)."""
    from src.predict_kaggle import validate_submission

    blend = pd.read_csv(Path(u4_dir) / "blend_test_predictions.csv")
    ids = pd.read_csv(test_raw, usecols=["SK_ID_CURR"])["SK_ID_CURR"].to_numpy()
    sub = pd.DataFrame({"SK_ID_CURR": ids}).merge(blend[["SK_ID_CURR", "TARGET"]],
                                                  on="SK_ID_CURR", how="left")
    validate_submission(sub, ids)
    path = Path(out_dir) / "submissions" / "sub_u4_blend_platt.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    validate_submission(pd.read_csv(path), ids)
    return path


def candidate_sources(u1_run, r6_run, u1_cols, u4_dir=None, blend_sub=None):
    r6 = Path(r6_run)
    sources = [{"label": "R6", "oof": r6 / "kaggle_oof_predictions.csv",
                "columns": {c: r6 / "submissions" / s for c, s in R6_SUBMISSIONS.items()}},
               {"label": "U1", "oof": Path(u1_run) / "kaggle_oof_predictions.csv",
                "columns": {c: Path(u1_run) / "submissions" / f"sub_lightgbm_tuned_{c}.csv"
                            for c in u1_cols}}]
    if u4_dir is not None:
        sources.append({"label": "U4", "oof": Path(u4_dir) / "blend_oof.csv",
                        "columns": {"blend_platt": blend_sub}})
    return sources


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--u1-run", default=None, help="U1 run dir (default: newest complete official)")
    ap.add_argument("--r6-run", default=str(R6_RUN))
    ap.add_argument("--smoke", action="store_true", help="route all outputs to results/smoke")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma subset of {STEPS}")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = set(steps) - set(STEPS)
    if bad:
        raise SystemExit(f"unknown steps {sorted(bad)}")

    u1_run = Path(args.u1_run) if args.u1_run else find_latest_u1_run()
    if not u1_run_complete(u1_run):
        raise SystemExit(f"U1 run {u1_run} lacks one of {U1_REQUIRED}")
    meta_path = u1_run / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not args.smoke and not meta.get("official", False):
        msg = f"{u1_run} is not an official run; pass --smoke for smoke inputs"
        if not args.dry_run:
            raise SystemExit(msg)
        print(f"DRY RUN WARNING: {msg} (showing the official commands anyway)")
    if args.smoke and meta.get("official", False):
        print("NOTE: official U1 run with --smoke: downstream outputs still go to results/smoke")
    summary = json.loads((u1_run / "summary.json").read_text(encoding="utf-8"))
    cols, bag = u1_columns(summary)
    print(f"U1 run: {u1_run.as_posix()}  (official={meta.get('official')}, "
          f"sample_frac={meta.get('sample_frac')}, n_train={summary.get('n_train')})")
    print(f"U1 columns: {cols}; analysis column: {bag}")
    report_parity(summary, official=not args.smoke)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cmds = build_commands(u1_run, args.r6_run, bag, args.smoke, args.n_jobs, stamp)
    log_prefix = "morning_smoke_" if args.smoke else "morning_"
    if args.dry_run:
        print("\n== DRY RUN: commands (cwd = repo root, PYTHONIOENCODING=utf-8) ==")
        for name in steps:
            if name in cmds:
                print(f"[{name}] {subprocess.list2cmdline(cmds[name])}\n"
                      f"        > logs/{log_prefix}{name}.log")
        if "table" in steps:
            print("[table] candidate table from R6 + U1 (+ U4 blend_platt) OOF; no upload")
        return 0

    results = {}
    for name in steps:
        if name not in cmds:
            continue
        code, text = run_logged(name, cmds[name], ROOT / "logs" / f"{log_prefix}{name}.log")
        results[name] = {"exit": code, "run_dir": parse_run_dir(text)}

    from src.results_log import make_run_dir
    out_dir = make_run_dir("morning_after", sample_frac=0.05 if args.smoke else 1.0,
                           smoke=args.smoke, seed=42,
                           args={**vars(args), "u1_run": u1_run.as_posix(), "steps_run": results})
    failed = [n for n, r in results.items() if r["exit"] != 0]
    if "table" in steps:
        u4_dir = results.get("u4", {}).get("run_dir") if results.get("u4", {}).get("exit") == 0 else None
        blend_sub = None
        if u4_dir:
            try:
                blend_sub = write_blend_submission(u4_dir, out_dir)
            except Exception as exc:  # noqa: BLE001 - report and keep the other candidates
                print(f"blend submission not written: {exc}")
        sources = candidate_sources(u1_run, args.r6_run, cols, u4_dir if blend_sub else None,
                                    blend_sub)
        table, missing = build_candidate_table(sources, ROOT / KAGGLE_TABLE)
        table.to_csv(out_dir / "candidate_table.csv", index=False)
        if len(missing):
            missing.to_csv(out_dir / "candidates_without_submission.csv", index=False)
            print("candidates without a submission file (excluded):")
            print(missing.to_string(index=False))
        show = ["rank", "candidate", "n_rows", "oof_auroc", "delta_top_minus_this",
                "delong_p_vs_top", "public_lb_descriptive", "private_lb_descriptive"]
        print("\n== Candidates, sorted by pooled OOF AUROC (CV pick = rank 1) ==")
        if args.smoke:
            print("SMOKE: U1 was trained on a sample; AUROCs are on the shared sample rows only "
                  "and are NOT comparable with full-data numbers.")
        print(table[show].to_string(index=False))
        print(LB_NOTE)
        if len(table):
            print(f"\nCV pick: {table.loc[0, 'candidate']} -> {table.loc[0, 'submission']}")
            done = table["private_lb_descriptive"].notna()   # already in kaggle_submissions.csv
            todo = table.loc[~done, "submission"].tolist()
            print("\nSubmission files to upload (NOT uploaded by this script; needs the user's OK; "
                  "* = CV pick):")
            if args.smoke:
                print("  SMOKE: these files come from sample runs; do NOT upload them.")
            for _, r in table.loc[~done].iterrows():
                print(f"  {'*' if r['cv_pick'] else ' '} {r['submission']}")
            if done.any():
                print("Already recorded in tables/kaggle_submissions.csv (no re-upload needed):")
                for _, r in table.loc[done].iterrows():
                    print(f"  {'*' if r['cv_pick'] else ' '} {r['submission']}")
            (out_dir / "upload_list.txt").write_text(
                "# Not uploaded. Not-yet-submitted files, sorted by pooled OOF AUROC; "
                "LB is descriptive only.\n" + "".join(f"{s}\n" for s in todo), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(
        {"u1_run": u1_run.as_posix(), "bag_column": bag, "parity_vs_r1": summary.get("parity_vs_r1"),
         "steps": results, "failed_steps": failed, "smoke": args.smoke, "note": LB_NOTE},
        indent=2, default=str), encoding="utf-8")
    print(f"\nmorning_after run dir: {out_dir.as_posix()}")
    if failed:
        print(f"FAILED steps: {failed} (see logs/{log_prefix}<step>.log)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
