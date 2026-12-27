"""R6 CPU-light modifications, batch 1: six level-2 changes to st7's c_lr combiner (4 confirmatory, 2 exploratory),
5 negative controls, the pre-specified tests, and the separate Kaggle step.

The binding specification is configs/light_mods_b1.yaml (committed in 029b6c5 with
results/revision/r6_light_b1/disclosed_probes/ before any batch-1 run; amendment 1, the Wald encompassing test of
b1_u1enc fitted to the MLE, committed in 9e0fc22 before any batch-1 run). The settings used here come from that file:
the numbers and lists the code uses are read from the YAML values and their prose with regular expressions, and the
run exits 2 before reading any data if a pattern does not match or a value differs from what the code implements
(read_settings). Helpers the config cites are imported unchanged: scripts.push.stack_multi (load_run_member,
load_nn_member, logit), src.metrics.delong_test, scripts.push.kaggle_watch.submit (--kaggle only).

Modes
  default   the batch run (config common.*, modifications, negative_controls, selection, test_predictions, outputs).
            Order: config guard -> settings -> run lock -> run guard -> R6 N2 start condition -> run log (ceiling
            written before the first data read) -> watchdog (90-min wall-clock ceiling) -> inputs -> P0 -> c_lr
            rebuild (P1, P2, P3) -> one-time inputs (rule flags from data/raw, seed spreads, U1, EXT, permutations,
            noise) -> fold 1 of every arm and control -> gate -> folds 2-5 -> all-rows fits of the 6 primary arms
            (with their descriptive arms) -> event blinding_released_utc -> release_and_report() (all outcome code:
            DeLong, Holm, labels, TOST, tables, summaries, oof files, submissions).
  --smoke   code-path check only, never a reported result: --out-root must lie outside the repository; P0-P3 run on
            the full data and are enforced (they reproduce st7's own numbers); the arms and controls run on a
            stratified (fold x label) row fraction (--smoke-frac, default 0.05, seed 42) with the full test rows; the
            gate is computed and logged but not enforced; blinding follows the same code path; outcome values are not
            printed to the console (only file paths and structure). The R6 N2 start condition is logged, not enforced.
  --kaggle  the separate Kaggle step (config kaggle): config guard, then exit 2 before any upload unless
            tables/light_mods_b1.csv, tables/light_mods_b1_rules.csv, the 6 summaries and decision.json are tracked
            and clean, decision.json `adopted` equals the arms with adopted = yes, and every submission file's SHA-256
            equals the one recorded in its committed summary. --dry prints the plan and uploads nothing.

Exit codes: 0 done; 1 crashed (an unexpected exception after the run log was opened; the run log gets status
"crashed" with the traceback; a crash inside the outcome step can leave part of the outputs written);
2 config guard / settings / refusal (run guard, run lock, N2 still running, Kaggle checks); 3 stopped (P0/P1/P2
failure, fold-1 gate, wall-clock ceiling; only the run log is written); 4 Kaggle step failed; 130 interrupted
(KeyboardInterrupt or another non-Exception stop after the run log was opened; the run log gets status
"interrupted"). A hard kill (taskkill /F, a closed console) cannot write a stop record: its run log stays at status
"running", and the next run that replaces its stale lock names that run log in its own header (replaced_stale_lock).
Before the run log exists (config guard, settings, lock, run guard, N2 check), exits 2 write nothing.

Full run (coordinator, after the R6 N2 process has ended; repository root as working directory):
  C:/Users/andrew/AppData/Local/Programs/Python/Python311/python.exe -X faulthandler -m scripts.revision.light_mods_b1
Smoke:
  <same interpreter> -m scripts.revision.light_mods_b1 --smoke --out-root <dir outside the repository>
Kaggle step (only after commits (2) and (3) of config kaggle):
  <same interpreter> -m scripts.revision.light_mods_b1 --kaggle [--dry]
"""
from __future__ import annotations

import os
import time

# Clock of the wall-clock ceiling (config common.resources: "counted from process start"): T0 is this module's
# monotonic start, PROC_START_OFFSET_S the wall time from process creation (psutil create_time) to T0, so
# since_start() = time since process creation.
T0 = time.perf_counter()
try:
    import psutil as _psutil
    PROC_CREATE_TIME = float(_psutil.Process().create_time())
    PROC_START_OFFSET_S = max(0.0, time.time() - PROC_CREATE_TIME)
except Exception:  # noqa: BLE001
    PROC_CREATE_TIME, PROC_START_OFFSET_S = None, 0.0

# config common.resources: BLAS and OpenMP threads = 2, set before numpy is first imported
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import date, datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

START_UTC = datetime.now(timezone.utc)


def since_start() -> float:
    """Seconds since process creation (the ceiling's clock; config common.resources)."""
    return PROC_START_OFFSET_S + (time.perf_counter() - T0)


CONFIG_REL = "configs/light_mods_b1.yaml"
MANIFEST_REL = "results/revision/r6_light_b1/disclosed_probes/MANIFEST.txt"
OUT_REL = Path("results/revision/r6_light_b1")
TABLE_REL = Path("tables/light_mods_b1.csv")
RULES_REL = Path("tables/light_mods_b1_rules.csv")
DECISION_REL = OUT_REL / "decision.json"
PUSH = ROOT / "results" / "push"
RAW = ROOT / "data" / "raw"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
ST7 = PUSH / "stack" / "st7"
LEDGER = ROOT / "tables" / "kaggle_submissions.csv"
STATE = PUSH / "kaggle_submitted.json"
LEDGER_HEADER = ["model", "submission_stage", "cv_auroc_oof", "public_lb", "private_lb", "source", "notes"]
CODE_FILES = ("scripts/revision/light_mods_b1.py", "scripts/push/stack_multi.py", "src/metrics.py",
              "scripts/push/kaggle_watch.py")

NAMES = ("b1_pair", "b1_gam", "b1_seedsd", "b1_rules", "b1_u1enc", "b1_fwls")
PRIMARY = {"b1_pair": "pairwise_logistic", "b1_gam": "spline_additive", "b1_seedsd": "seedsd_interaction",
           "b1_rules": "rules_joint", "b1_u1enc": "u1_as_input", "b1_fwls": "fwls_ext13"}
ROLE = {"b1_pair": "confirmatory", "b1_gam": "confirmatory", "b1_seedsd": "exploratory", "b1_rules": "confirmatory",
        "b1_u1enc": "confirmatory", "b1_fwls": "exploratory"}
DESCRIPTIVE = {"b1_pair": ("su_liu", "caruana"), "b1_gam": ("copula_lr",), "b1_rules": ("hard_decline",)}
CONTROLS = {"ctl_seedsd_perm": "b1_seedsd", "ctl_rules_perm": "b1_rules", "ctl_u1enc_perm": "b1_u1enc",
            "ctl_fwls_perm": "b1_fwls", "ctl_gam_noise": "b1_gam"}
CONTROL_OFFSET = {"ctl_seedsd_perm": 5001, "ctl_rules_perm": 5002, "ctl_u1enc_perm": 5003, "ctl_fwls_perm": 5004,
                  "ctl_gam_noise": 5005}
N_REP = 3
RULES = ("R1_bureau_overdue_now", "R2_bb_serious_13m", "R3_hc_refusal_12m", "R4_hc_late_12m", "R5_credit_hunger",
         "R6_payment_to_income", "R7_credit_to_goods")
EXT_COLS = ("EXT_SOURCE_1", "EXT_SOURCE_3")
APP_COLS = ["SK_ID_CURR", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "AMT_CREDIT",
            "AMT_GOODS_PRICE", *EXT_COLS]
MAX_ITER = 2000
EXIT_CRASH, EXIT_GUARD, EXIT_STOP, EXIT_KAGGLE, EXIT_INTERRUPT = 1, 2, 3, 4, 130
SMOKE_SEED = 42
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)

warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")

INTERP: list[str] = [
    "Settings: the numbers and lists the code uses (members and seeds, fold hash, row counts, P1/P2 tolerances, "
    "margins, ceiling and gate constants, pair/Caruana/permutation/noise seeds and sizes, spline settings, rule "
    "thresholds, file paths, names, family) are parsed from the YAML values with regular expressions and compared "
    "with what the code implements; a missing pattern or a different value exits 2 before any data is read.",
    "Interpreter: the Python, scikit-learn, scipy, numpy and pandas versions listed in common.interpreter are "
    "enforced (exit 2 on mismatch); the executable path is recorded, not enforced.",
    "Members are loaded with scripts.push.stack_multi.load_run_member(run_dir, meta, seeds=set(member_folds[t]['1'])) "
    "and load_nn_member(..., 'nn_logit'); OOF Z = logit(where(isnan(p), 0.5, p)) for run members and nan_to_num for "
    "nn, test Z = mean over all fold x seed test vectors, then logit for run members, exactly as stack_multi "
    "build_members and l.526-530.",
    "Every fitted object of an arm is fitted on the fitting rows (fold != k) in ascending train-row order and scores "
    "fold k; the all-rows fit (k = 0) uses all rows. Rows are always indexed in ascending meta train order.",
    "Standardisations the config writes out by hand (b1_seedsd ls_j/zs_j, b1_fwls e and zs) use the population SD "
    "(ddof 0, as StandardScaler) and replace a zero SD by 1 (as StandardScaler).",
    "b1_pair: the start values are the coef_std of c_lr refitted inside the arm on the same fitting rows (identical "
    "to the rebuilt fold model, lbfgs being deterministic); this c_lr fit is part of the arm's fit seconds. The "
    "gradient used is -(D' expit(-D w)) / N + 2e-6 w. The positive and negative fitting rows are indexed in "
    "ascending train-row order within each class.",
    "b1_pair Caruana: the bag-row AUROC of the multiset mean logit (running sum of the selected members' logits "
    "divided by the multiset size) is computed exactly as a Mann-Whitney rank sum with midranks (integer sums, one "
    "division), so equal AUROCs are exact ties and go to the lowest member index; roc_auc_score can differ from it "
    "by one unit in the last place. The bag rows are rng.choice(n_fit, n_fit // 2, replace=False) in draw order.",
    "b1_pair descriptive arms (Su-Liu, Caruana) and b1_gam's copula_lr are fitted in each fold and in the all-rows "
    "fit (all-rows weights are reported; the gate factor 5.25 and the time budget assume this); only the 6 primary "
    "arms get test predictions. pair_replicate_spread uses each replicate's own Platt map on the same fitting rows.",
    "b1_gam shapes: f_j on the grid is the decision function with member j set to the grid value and every other "
    "member at its training median, minus its value at the medians (the model is additive, so f_j does not depend "
    "on the other members' values); the nonlinearity index is 1 - corr(f_j(z_j), z_j)^2 over the training rows (the "
    "R^2 of the least-squares line with intercept). c_lr's linear term on the grid uses st7's all-rows coef_raw "
    "(summary.json all_rows_fit.c_lr.coef_raw), centred at the same median. They are stored under the top-level key "
    "`shapes` of b1_gam/summary.json (config b1_gam.shapes; null if spline_additive failed).",
    "b1_rules R4: instalment keys are grouped by (SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, "
    "NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) with missing key parts kept as a group; the number of "
    "(SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) keys that span more than one "
    "SK_ID_CURR is recorded (summary.json rules_build); when it is 0 the grouping equals the config's 4-part key.",
    "b1_rules R2: bureau_balance rows are read in chunks with dtype={'STATUS': str}; MONTHS_BALANCE in [-12, 0] is "
    "inclusive at both ends; bureau_balance SK_ID_BUREAU values without a bureau.csv row join to no applicant.",
    "b1_rules R6/R7: ratio = numerator / denominator in float64 under numpy errstate; flag = finite ratio, non-zero "
    "denominator and ratio > threshold (strict); NaN inputs give 0.",
    "b1_rules table: covered_share = covered rows / n_rows of that row's population (1.0 for population 'covered'); "
    "on test rows only n_rows, covered_share, flagged_share and n_flagged are filled. oe_flagged = observed defaults "
    "/ sum of st7 PDs among flagged rows.",
    "Tests: src.metrics.delong_test(y, score_mod, score_st7) once per comparison (alpha 0.05); the 90 % CI is "
    "delta +/- norm.ppf(0.95) x SE from the same call (identical to delong_test(..., alpha=0.10)). Inputs are "
    "checked to be finite before every call (delong_test loops forever on NaN). Per fold, DeLong is computed on all "
    "fold rows and on the fold's TL2 rows.",
    "Labels outside the Holm family carry a role marker: '(exploratory)' for b1_seedsd and b1_fwls, '(descriptive)' "
    "for descriptive arms, '(control)' for the 5 negative controls; pair replicates (pair_replicate_spread) are "
    "labelled 'not_a_test (replicate spread)'.",
    "Pooled-only wording (selection.labels): tables/light_mods_b1.csv keeps the config's column list, so its "
    "pooled_label column holds the bare Holm label of the pooled lens, which is secondary (pooled) by definition. "
    "When a confirmatory primary arm has pooled label helps and TL2 label not helps, its summary.json arm record and "
    "batch.labels carry pooled_note 'pooled-only gain (secondary), not adopted'; batch.labels_note states the "
    "primary/secondary reading.",
    "A descriptive arm or control whose fit raises or whose scores are non-finite in any fold is 'failed'; for the "
    "all-rows fit, an exception (and, for primary arms, non-finite test scores) counts.",
    "Outputs are computed in memory after blinding_released_utc and then written in one pass (tables, summaries, "
    "oof files, submissions), so a ceiling stop during the outcome step leaves as few partial files as possible.",
    "oof_arms.npz holds, per modification, rows, c_lr_rebuilt and the cross-fitted logits of its primary, "
    "descriptive (and replicate) arms and of the control(s) shadowing it; hard_decline is included (it has no fit).",
    "Each summary.json records the SHA-256 of its submission file; --kaggle refuses (exit 2) if the file on disk "
    "differs from the committed record, or if a summary comes from a smoke run.",
    "Kaggle ledger notes: 'File <path>; Kaggle ref <ref>; <description without its final period>. Descriptive only: "
    "leaderboard not used for model selection.' (avoids a double period).",
    "R6 N2 start condition: the default mode exits 2 before reading data while a python process whose command line "
    "contains r6_n2_distill is alive (its Kaggle polling included); --smoke only logs it.",
    "Run lock: results/revision/r6_light_b1/run.lock (PID, process create time and the run log name, O_CREAT | "
    "O_EXCL) refuses a second concurrent run; a lock whose process is gone is replaced, and the replaced lock's "
    "contents (including the run log name of the run that held it) go into the new run log's header "
    "replaced_stale_lock, so a hard-killed run's log (left at status running, as no code can run at a hard kill) "
    "is linked from the next run's record.",
    "Stop records: a gate, parity or ceiling stop writes status stopped (exit 3); an unexpected exception writes "
    "status crashed with the traceback (exit 1); KeyboardInterrupt or another non-Exception stop writes status "
    "interrupted (exit 130). These exit codes are listed in the module docstring.",
    "Wall-clock ceiling: a watchdog thread started before the first data read writes the run log and ends the "
    "process (exit 3) when the time since process creation (psutil Process.create_time) reaches the ceiling, at any "
    "point of the run. The offset from process creation to the module's monotonic clock is measured once at import "
    "and recorded (run log ceiling.process_start_to_module_clock_s); every elapsed_s in the run log, the gate's "
    "elapsed and elapsed_at_release_s count from process creation.",
    "Gate: F1 = sum of the fold-1 wall seconds of the 11 fit units (6 arms with their descriptive arms, replicates "
    "and Platt maps, and 5 controls), each covering slicing of the fold's rows, the fit and the scoring of fold 1; "
    "elapsed is measured at the gate from process creation (interpreter start, imports, loads, P0-P3, raw-table "
    "reads, seed spreads included).",
    "n_design_cols = number of columns entering the logistic regression (77 for spline_additive and ctl_gam_noise); "
    "11 for the Platt-mapped direction arms (pairwise, replicates, Su-Liu, Caruana) and copula_lr; empty for "
    "hard_decline, which has no fit and uses the unpermuted R1/R2 flags and st7's saved c_lr logit.",
    "The b1_seedsd l_j/ls_j distributions (OOF vs test), the b1_rules build counts, rule shares and coefficients, "
    "the b1_gam shapes and the b1_u1enc Wald test are computed after blinding_released_utc and written only to the "
    "summaries / rules table; the run log holds no outcome statistic.",
    "b1_u1enc Wald test (amendment 1): LogisticRegression(C=1e10, max_iter=2000, tol=1e-10) on standardised [Z, u] "
    "(StandardScaler, all rows), then Newton steps beta <- beta + solve(X'WX, X'(y - p)) with X = [1, Xs] and W, p "
    "at the current beta (the unpenalised score and Hessian), stopping after the first step whose max |step| < "
    "1e-10 or after 50 steps; SE, z and p use X'WX at the final p. summary.json reports.wald_encompassing records "
    "the lbfgs n_iter and warnings, the number of Newton steps, each step's and the final max |step|, the max |mean "
    "score| X'(y - p) / n at the solution, and the largest |beta_solution - beta_lbfgs| / SE.",
    "Code provenance: the run log header and every summary.json record, per CODE_FILES entry, its SHA-256 at start, "
    "whether git tracks it and its `git status --porcelain` line (code_provenance, as r6_n2_distill), next to "
    "git_commit (HEAD). Nothing is refused on it; committing the script before the batch run makes git_commit "
    "contain the code.",
    "Smoke (--smoke): P0-P3 on the full data, enforced; arms and controls on a stratified row sample (round(frac x "
    "n) rows per outer fold x label cell, numpy default_rng(42)), all 48,744 test rows; permutations and noise are "
    "drawn on the full 307,511 rows before sampling; gate computed and logged, not enforced; outcome values are not "
    "printed to the console; summaries carry smoke = true and --kaggle refuses them.",
]


# ----------------------------------------------------------------------------- small helpers
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} {since_start():8.1f}s] {msg}", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def is_tracked(rel: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel], cwd=ROOT, capture_output=True,
                          text=True).returncode == 0


def porcelain(rel: str) -> str:
    return git("status", "--porcelain", "--", rel).strip()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [jsonable(v) for v in sorted(x)]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, Path):
        return x.as_posix()
    if isinstance(x, (date, datetime)):   # unquoted YAML dates (e.g. amendments[].date)
        return x.isoformat()
    return x


def _tmp(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f"{path.name}.tmp{os.getpid()}")


def _replace(tmp: Path, path: Path) -> None:
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    os.replace(tmp, path)


def save_text(path: Path, text: str) -> None:
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    _replace(tmp, path)


def save_json(path: Path, obj) -> None:
    save_text(path, json.dumps(jsonable(obj), indent=1, allow_nan=False) + "\n")


def save_npy(path: Path, arr) -> None:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(arr))
    _replace(tmp, path)


def save_npz(path: Path, **arrs) -> None:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrs)
    _replace(tmp, path)


def mem() -> dict:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return {"rss_gb": round(mi.rss / 2**30, 3), "peak_rss_gb": round(getattr(mi, "peak_wset", mi.rss) / 2**30, 3)}
    except Exception as e:  # noqa: BLE001
        return {"rss_error": str(e)}


def expit(z):
    from scipy.special import expit as _e
    return _e(np.asarray(z, dtype=np.float64))


def _flat(v) -> str:
    return " ".join(str(v).split())


def safe_sd(x: np.ndarray) -> np.ndarray:
    sd = np.asarray(x, dtype=np.float64).std(axis=0)
    return np.where(sd == 0, 1.0, sd)


def auc_exact(yb: np.ndarray, s: np.ndarray) -> float:
    """Exact AUROC (Mann-Whitney with midranks): integer rank sums, one division."""
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    yo = yb[order]
    n = len(ss)
    d = np.empty(n, dtype=bool)
    d[0] = True
    np.not_equal(ss[1:], ss[:-1], out=d[1:])
    starts = np.flatnonzero(d)
    ends = np.r_[starts[1:], n]
    r = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    n1 = int(yo.sum())
    n0 = n - n1
    return float((r[yo].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def code_hashes() -> dict:
    return {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in CODE_FILES}


def code_provenance(hashes: dict) -> dict:
    """Per CODE_FILES entry: SHA-256 at start, tracked flag and `git status --porcelain` (as r6_n2_distill
    code_provenance); a provenance record only, nothing is refused on it."""
    out = {}
    for rel in CODE_FILES:
        try:
            po = porcelain(rel)
        except subprocess.CalledProcessError as e:
            po = f"<git status failed: {e.returncode}>"
        out[rel] = {"sha256": hashes.get(rel), "tracked": is_tracked(rel), "git_status_porcelain": po}
    return out


# ----------------------------------------------------------------------------- 1. config guard + settings
def config_guard() -> tuple[dict, dict]:
    """Exit 2 before reading any data if the config or the probe MANIFEST is missing, untracked or modified."""
    import yaml
    bad = []
    for rel in (CONFIG_REL, MANIFEST_REL):
        if not (ROOT / rel).is_file():
            bad.append(f"{rel}: not found")
            continue
        tr, po = is_tracked(rel), porcelain(rel)
        if not tr or po:
            bad.append(f"{rel}: tracked={tr}, git status --porcelain={po!r}")
    if bad:
        log("CONFIG GUARD: " + "; ".join(bad) + f"; exit {EXIT_GUARD}")
        sys.exit(EXIT_GUARD)
    raw = (ROOT / CONFIG_REL).read_bytes()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    info = {"config": CONFIG_REL, "sha256": hashlib.sha256(raw).hexdigest(),
            "git_blob_hash_object": git("hash-object", CONFIG_REL).strip(),
            "last_commit": git("log", "-1", "--format=%H %s", "--", CONFIG_REL).strip(),
            "manifest": MANIFEST_REL, "manifest_sha256": sha256_file(ROOT / MANIFEST_REL),
            "manifest_git_blob_hash_object": git("hash-object", MANIFEST_REL).strip(),
            "version": cfg.get("version"), "created": cfg.get("created"),
            "amendments_at_run": cfg.get("amendments") or []}
    return cfg, info


def read_settings(cfg: dict) -> dict:
    """Parse the settings from the config and compare them with what the code implements (exit 2 on any problem)."""
    errs: list[str] = []

    def node(path):
        n = cfg
        for p in path.split("."):
            if isinstance(n, list):
                if not (p.isdigit() and int(p) < len(n)):
                    errs.append(f"{path}: list item missing")
                    return ""
                n = n[int(p)]
            elif not isinstance(n, dict) or p not in n:
                errs.append(f"{path}: key missing")
                return ""
            else:
                n = n[p]
        return _flat(n)

    def g(path, pat, conv=str):
        s = node(path)
        m = re.search(pat, s)
        if not m:
            errs.append(f"{path}: pattern {pat!r} not found")
            return None
        vals = [conv(x) for x in m.groups()] if m.groups() else [m.group(0)]
        return vals[0] if len(vals) == 1 else vals

    def has(path, *subs):
        s = node(path)
        for sub in subs:
            if _flat(sub) not in s:
                errs.append(f"{path}: text {sub!r} not found")

    def ic(x):
        return int(x.replace(",", "").replace("_", ""))

    def lst(x):
        return [t.strip() for t in x.split(",")]

    S: dict = {}
    S["interpreter"] = g("common.interpreter", r"^(\S+python\.exe) \(Python ([\d.]+); scikit-learn ([\d.]+), "
                                               r"scipy ([\d.]+), numpy ([\d.]+), pandas ([\d.]+)\)")
    S["folds_sha256"] = g("common.folds", r"SHA-256 ([0-9a-f]{64})")
    S["fold_sizes"] = g("common.folds", r"sizes ([\d,]+) / ([\d,]+) x 4", ic)
    S["n_train"] = g("common.rows", r"All ([\d,]+) training rows", ic)
    S["first_train_id"] = g("common.rows", r"train_ids, starting (\d+)\)", int)
    S["n_test"] = g("common.rows", r"Test: ([\d,]+) rows", ic)
    S["first_test_id"] = g("common.rows", r"test_ids order \(starting (\d+)\)", int)
    S["n_pos"] = g("common.rows", r"\(([\d,]+) positives", ic)
    m = g("common.inputs.members", r"The 11 st7 members in summary\.json order: ([\w, ]+?)\. Seeds", lst)
    S["members"] = m
    sd = g("common.inputs.members", r"\{1, 2, 42\} for ([\w, ]+?) and (\w+); \{42\} for the other 6 run members "
                                    r"\(([\w, ]+?)\)")
    if sd:
        S["three_seed_members"] = lst(sd[0]) + [sd[1]]
        S["one_seed_members"] = lst(sd[2])
    S["tl2_counts"] = g("common.inputs.tl2", r"marks ([\d,]+) rows with ([\d,]+) defaults", ic)
    S["st7_auroc"] = g("question", r"combiners\.c_lr\.auroc ([\d.]+)\)", float)
    has("common.c_lr_rebuild", "make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))")
    S["p1_tol"] = g("common.parity_checks.P1", r"<= ([\d.]+e-\d+) \(logit scale\)", float)
    S["p2_tol"] = g("common.parity_checks.P2", r"<= ([\d.]+e-\d+)$", float)
    has("common.tests", "default alpha = 0.05", "the 90 % CI delta +/- 1.645 SE", "scipy.stats.norm.sf(x)",
        'if p_TOST < 0.05')
    S["margins"] = g("common.tests", r"Two margins, both fixed before any batch-1 result: d = ([\d.]+) \(.*?\) and "
                                     r"d = ([\d.]+) \(the project convention", float)
    S["ceiling_min"] = g("common.resources", r"Wall-time ceiling: (\d+) min", int)
    gate = g("common.resources", r"projected = elapsed \+ ([\d.]+) x F1 \+ (\d+) min and stops if projected exceeds "
                                 r"(\d+) min")
    if gate:
        S["gate_mult"], S["gate_add_min"], S["gate_limit_min"] = float(gate[0]), int(gate[1]), int(gate[2])
    has("common.resources", "OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 2", "n_jobs <= 2")
    S["pair_seed"] = g("modifications.b1_pair.primary_arm.pairs", r"For replicate r in \{0, 1, 2\}: rng = "
                                                                 r"numpy\.random\.default_rng\((\d+) \+ 100\*k \+ r\)",
                       int)
    S["n_pairs"] = g("modifications.b1_pair.primary_arm.pairs", r"pos = rng\.integers\(0, n_pos_fit, ([\d_]+)\)", ic)
    n_neg = g("modifications.b1_pair.primary_arm.pairs", r"neg = rng\.integers\(0, n_neg_fit, ([\d_]+)\)", ic)
    S["pair_lambda"] = g("modifications.b1_pair.primary_arm.objective",
                         r"L\(w\) = mean\(logaddexp\(0, -D @ w\)\) \+ ([\d.e-]+) \* \|\|w\|\|\^2", float)
    S["pair_maxiter"] = g("modifications.b1_pair.primary_arm.objective", r"options \{maxiter: (\d+)\}", int)
    has("modifications.b1_pair.primary_arm.objective", "method L-BFGS-B, jac=True")
    has("modifications.b1_pair.primary_arm.combine", "w = mean_r (w_r / ||w_r||_2); score = Zs @ w")
    platt = g("modifications.b1_pair.primary_arm.output_scale", r"LogisticRegression\(C=([\de.]+), max_iter=(\d+)\)")
    if platt:
        S["platt_C"], S["platt_max_iter"] = float(platt[0]), int(platt[1])
    car = g("modifications.b1_pair.descriptive_arms.caruana",
            r"(\d+) bags; bag b: rng = default_rng\((\d+) \+ (\d+) \+ 100\*k \+ b\), rows = rng\.choice\(n_fit, "
            r"n_fit // 2, replace=False\)", int)
    if car:
        S["caruana_bags"], car_seed, S["caruana_offset"] = car
        if car_seed != S.get("pair_seed"):
            errs.append("caruana seed base differs from the pair seed base")
    S["caruana_steps"] = g("modifications.b1_pair.descriptive_arms.caruana", r"Within a bag, (\d+) greedy steps", int)
    steps2 = g("modifications.b1_pair.descriptive_arms.caruana", r"Bag weights = counts / (\d+)", int)
    has("modifications.b1_pair.descriptive_arms.caruana", "(ties: lowest member index)")
    has("modifications.b1_pair.descriptive_arms.su_liu", "searchsorted(s, x, 'left') + searchsorted(s, x, 'right')",
        "1/(n_fit+1), n_fit/(n_fit+1)", "(ddof 1)", "w = solve(Sigma_0 + Sigma_1, mu_1 - mu_0)")
    spl = g("modifications.b1_gam.primary_arm.design",
            r'SplineTransformer\(n_knots=(\d+), degree=(\d+), knots="quantile", extrapolation="linear", '
            r'include_bias=False\)', int)
    if spl:
        S["n_knots"], S["degree"] = spl
    has("modifications.b1_gam.primary_arm.design", "(7 bases x 11 members = 77 columns), then StandardScaler")
    has("modifications.b1_gam.primary_arm.learner", "LogisticRegression(C=1.0, max_iter=2000)")
    sh = g("modifications.b1_gam.shapes", r"f_j on a (\d+)-point grid from the ([\d.]+)th to the ([\d.]+)th training "
                                          r"percentile of z_j, centred at f_j\(median\)")
    if sh:
        S["shape_grid"], S["shape_lo"], S["shape_hi"] = int(sh[0]), float(sh[1]), float(sh[2])
    S["seedsd_members"] = g("modifications.b1_seedsd.extra_inputs", r"three-seed members j in \(([\w, ]+)\)", lst)
    S["seedsd_eps"] = g("modifications.b1_seedsd.extra_inputs", r"OOF l_j = log\(sd_j \+ ([\de.-]+)\)", float)
    has("modifications.b1_seedsd.extra_inputs", "population SD (ddof 0)", "test l_j = mean over k of log(sd_{j,k} + 1e-4)")
    has("modifications.b1_seedsd.primary_arm.design", "X = [Z (11), ls (4), zs_j * ls_j for the 4 members (4)] = 19 "
                                                      "columns, then StandardScaler (fitting rows).")
    rl = cfg.get("modifications", {}).get("b1_rules", {}).get("rule_list", {})
    if list(rl) != list(RULES):
        errs.append(f"b1_rules.rule_list keys {list(rl)} != {list(RULES)}")
    has("modifications.b1_rules.rule_list.R1_bureau_overdue_now",
        'CREDIT_ACTIVE == "Active" and (CREDIT_DAY_OVERDUE > 0 or AMT_CREDIT_SUM_OVERDUE > 0)')
    has("modifications.b1_rules.rule_list.R2_bb_serious_13m", 'dtype={"STATUS": str}',
        "MONTHS_BALANCE in [-12, 0]", 'STATUS in {"2", "3", "4", "5"}')
    has("modifications.b1_rules.rule_list.R3_hc_refusal_12m",
        'NAME_CONTRACT_STATUS == "Refused" and DAYS_DECISION >= -365')
    has("modifications.b1_rules.rule_list.R4_hc_late_12m", "at least 2 late instalments",
        "(SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) key with DAYS_INSTALMENT >= -365",
        "minus DAYS_INSTALMENT, is > 30")
    has("modifications.b1_rules.rule_list.R5_credit_hunger", "AMT_REQ_CREDIT_BUREAU_QRT >= 3 (missing -> 0)")
    has("modifications.b1_rules.rule_list.R6_payment_to_income", "AMT_ANNUITY / AMT_INCOME_TOTAL > 0.35, strict")
    has("modifications.b1_rules.rule_list.R7_credit_to_goods", "AMT_CREDIT / AMT_GOODS_PRICE > 1.2, strict")
    has("modifications.b1_rules.primary_arm.design", "[Z (11), R1..R7 (7)] = 18 columns, StandardScaler")
    S["hard_decline_add"] = g("modifications.b1_rules.descriptive_arms.hard_decline",
                              r"score = st7 c_lr logit \+ (\d+) \* 1\{R1 or R2\}", int)
    S["u1_oof_rel"] = g("modifications.b1_u1enc.extra_inputs", r"^(\S+/kaggle_oof_predictions\.csv) u1_bag3")
    has("modifications.b1_u1enc.extra_inputs", "Test: kaggle_test_predictions.csv u1_bag3")
    has("modifications.b1_u1enc.primary_arm.design", "[Z (11), u (1)] = 12 columns, StandardScaler")
    has("modifications.b1_u1enc.descriptive", "LogisticRegression(C=1e10, max_iter=2000)",
        "X = [1, standardised Z, standardised u] (13 columns, intercept included)")
    wl = g("modifications.b1_u1enc.descriptive", r"LogisticRegression\(C=([\de.]+), max_iter=(\d+)\)")
    if wl:
        S["wald_C"], S["wald_max_iter"] = float(wl[0]), int(wl[1])
    # amendments: the code implements exactly amendment 1 (Wald fitted to the MLE); any other list exits 2
    am = cfg.get("amendments")
    S["amendment_ids"] = [a.get("id") for a in am] if isinstance(am, list) and all(isinstance(a, dict) for a in am) \
        else am
    has("amendments.0.section", "modifications.b1_u1enc.descriptive (Wald encompassing test)")
    has("amendments.0.change", "The Wald model is fitted to the maximum-likelihood estimate.",
        "LogisticRegression(C=1e10, max_iter=2000) is run with tol=",
        "Newton (IRLS) steps on the unpenalised log-likelihood follow until max |step| <",
        "summary.json records the number of Newton steps, the final max |step| and the max |mean score| "
        "(X'(y - p) / n) at the solution.", "SE, z and p are then computed as written (X'WX at the fitted p).")
    S["wald_tol"] = g("amendments.0.change", r"is run with tol=([\de.+-]+), then Newton", float)
    nw = g("amendments.0.change", r"until max \|step\| < ([\de.+-]+) \(at most (\d+) steps\)")
    if nw:
        S["newton_step_tol"], S["newton_max_steps"] = float(nw[0]), int(nw[1])
    has("modifications.b1_fwls.primary_arm.design", "C = [e1, m1, e3, m3]",
        "X = [Z (11), C (4), zs_j * C_c for all 11 x 4 pairs (44)] = 59 columns")
    for name, off in CONTROL_OFFSET.items():
        v = g(f"negative_controls.{name}", r"default_rng\((\d+) \+ (\d+)\)", int)
        if v and (v[0] != S.get("pair_seed") or v[1] != off):
            errs.append(f"negative_controls.{name}: seed {v} != ({S.get('pair_seed')}, {off})")
    S["noise_shape"] = g("negative_controls.ctl_gam_noise", r"standard_normal\(\((\d+), (\d+)\)\)", int)
    has("negative_controls.pipeline_suspect_rule", "pooled delta > 0 and raw two-sided DeLong p < 0.05")
    fam = cfg.get("selection", {}).get("family")
    S["family"] = fam
    has("selection.holm", "min(1, (4 - j + 1) * p_(j))")
    S["test_prediction_names"] = g("test_predictions", r"for name in \[([\w, ]+)\]", lst)
    S["out_names"] = g("outputs.run.per_modification.directory", r"for name in \[([\w, ]+)\]", lst)
    S["approval_quote"] = node("standing_user_instructions.0.text")
    S["approval_date"] = node("standing_user_instructions.0.date")
    has("kaggle", '"EXPLORATORY (not eligible for adoption)"', '"Descriptive only, not used for selection."',
        "<= 480 characters", '"light_b1:<name>@<int mtime of the submission file>"', 'model "light_b1_<name>"',
        'submission_stage "revision"')

    # compare with the code
    want = {"fold_sizes": [61503, 61502], "n_train": 307511, "n_test": 48744, "first_train_id": 100002,
            "first_test_id": 100001, "n_pos": 24825, "tl2_counts": [91849, 7497], "p1_tol": 1.0e-6,
            "p2_tol": 1.0e-8, "margins": [0.0005, 0.001], "ceiling_min": 90, "gate_mult": 5.25, "gate_add_min": 5,
            "gate_limit_min": 90, "pair_seed": 20261226, "n_pairs": 2000000, "pair_lambda": 1e-6,
            "pair_maxiter": 1000, "platt_C": 1e10, "platt_max_iter": 2000, "caruana_bags": 8,
            "caruana_offset": 1000, "caruana_steps": 25, "n_knots": 6, "degree": 3, "shape_grid": 41,
            "shape_lo": 0.5, "shape_hi": 99.5, "seedsd_eps": 1e-4, "hard_decline_add": 100,
            "noise_shape": [307511, 66], "family": ["b1_pair", "b1_gam", "b1_rules", "b1_u1enc"],
            "test_prediction_names": list(NAMES), "out_names": list(NAMES),
            "u1_oof_rel": "results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv",
            "seedsd_members": ["f5_v2lllpd_lr02", "f5m_xgb", "f5m_cat", "f5m_tabm"],
            "three_seed_members": ["f5_v2lllpd_lr02", "f5m_xgb", "f5m_cat", "f5m_tabm"],
            "wald_C": 1e10, "wald_max_iter": 2000, "amendment_ids": [1], "wald_tol": 1e-10,
            "newton_step_tol": 1e-10, "newton_max_steps": 50}
    for k, v in want.items():
        if S.get(k) != v:
            errs.append(f"setting {k}: config {S.get(k)!r} != code {v!r}")
    if n_neg != S.get("n_pairs"):
        errs.append("pair counts of pos and neg differ")
    if steps2 != S.get("caruana_steps"):
        errs.append("Caruana steps and weight divisor differ")
    if S.get("members") and len(S["members"]) != 11:
        errs.append("members: not 11")
    if errs:
        for e in errs:
            log(f"SETTINGS: {e}")
        log(f"SETTINGS: {len(errs)} problem(s); exit {EXIT_GUARD}")
        sys.exit(EXIT_GUARD)
    import scipy
    import sklearn
    env = {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
           "numpy": np.__version__, "pandas": pd.__version__}
    cfgv = dict(zip(["python", "scikit-learn", "scipy", "numpy", "pandas"], S["interpreter"][1:]))
    S["interpreter_path"] = S["interpreter"][0]
    S["versions_config"] = cfgv
    diff = {k: (cfgv[k], env[k]) for k in cfgv if cfgv[k] != env[k]}
    if diff:
        log(f"SETTINGS: library versions differ from common.interpreter (config, running): {diff}; "
            f"interpreter {sys.executable}; exit {EXIT_GUARD}")
        sys.exit(EXIT_GUARD)
    return S


def versions() -> dict:
    import scipy
    import sklearn
    import yaml
    out = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
           "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
           "scipy": scipy.__version__, "pyyaml": yaml.__version__,
           "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                          "OPENBLAS_NUM_THREADS")}, "n_jobs": 1}
    try:
        import psutil
        out["psutil"] = psutil.__version__
    except Exception:  # noqa: BLE001
        pass
    return out


# ----------------------------------------------------------------------------- 2. run log, lock, watchdog, guards
class RunLog:
    """results/revision/r6_light_b1/run_log_<UTC start>.json; created with O_EXCL (never overwrites another run's
    log), updated by this run after every event (tmp file + os.replace)."""

    def __init__(self, path: Path, header: dict):
        self.path = path
        self.lock = threading.RLock()   # re-entrant: a stop record can follow an interrupt raised inside event()
        self.doc = {**header, "status": "running", "events": []}
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        self._write()

    def _write(self) -> None:
        save_json(self.path, self.doc)

    def event(self, name: str, quiet: bool = False, **kw) -> dict:
        with self.lock:
            e = {"utc": utc_now(), "elapsed_s": round(since_start(), 2), "event": name, **kw}
            self.doc["events"].append(jsonable(e))
            self._write()
        if not quiet:
            extra = ", ".join(f"{k}={v}" for k, v in kw.items() if not isinstance(v, (dict, list)))
            log(f"{name}" + (f": {extra}" if extra else ""))
        return e

    def set(self, **kw) -> None:
        with self.lock:
            self.doc.update(jsonable(kw))
            self._write()

    def stop(self, status: str, reason: str, code: int, **kw) -> None:
        with self.lock:
            self.doc["status"] = status
            self.doc["stop"] = jsonable({"reason": reason, "exit_code": code, **kw})
            self.doc["events"].append(jsonable({"utc": utc_now(), "elapsed_s": round(since_start(), 2),
                                                "event": f"stop: {reason}", "exit_code": code}))
            self._write()
        log(f"STOP ({status}): {reason}; exit {code}")


LOCK: list = [None]


def acquire_lock(out: Path, run_log_name: str) -> tuple[bool, list[dict]]:
    """Create out/run.lock (O_CREAT | O_EXCL). Returns (acquired, replaced): replaced lists the contents of stale
    locks (process gone) that were replaced, each naming the run log of the run that held it, so the next run's
    run log links a hard-killed run's log (which stays at status "running")."""
    import atexit
    import psutil
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "run.lock"
    me = {"pid": os.getpid(), "create_time": psutil.Process().create_time(), "started_utc": utc_now(),
          "argv": sys.argv[1:], "run_log": run_log_name}
    replaced: list[dict] = []
    for _ in range(3):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old = json.loads(lock.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(2.0)
                try:
                    old = json.loads(lock.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    old = {}
            alive = False
            try:
                p = psutil.Process(int(old["pid"]))
                alive = abs(p.create_time() - float(old.get("create_time", 0.0))) < 1.0
            except (psutil.Error, KeyError, ValueError, TypeError):
                alive = False
            if alive:
                log(f"REFUSED: another batch-1 run holds {lock} (PID {old.get('pid')}, started "
                    f"{old.get('started_utc')}); exit {EXIT_GUARD}")
                return False, replaced
            log(f"run lock {lock}: stale (PID {old.get('pid')} not running, run log {old.get('run_log')}), replaced")
            replaced.append({"lock_contents": old, "replaced_utc": utc_now(),
                             "note": "the process that held this lock is gone; if it was killed, its run log "
                                     "(lock_contents.run_log) has no stop record"})
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(me))
        LOCK[0] = lock
        atexit.register(release_lock)
        return True, replaced
    return False, replaced


def release_lock() -> None:
    lock = LOCK[0]
    if lock is None:
        return
    try:
        if json.loads(lock.read_text(encoding="utf-8")).get("pid") == os.getpid():
            lock.unlink()
    except (OSError, ValueError):
        pass
    LOCK[0] = None


def start_watchdog(RL: RunLog, limit_s: float, label: str) -> threading.Timer:
    def fire():
        with RL.lock:
            RL.doc["status"] = "stopped"
            RL.doc["stop"] = {"reason": f"wall-clock ceiling reached ({label})", "exit_code": EXIT_STOP,
                              "elapsed_since_process_start_s": round(since_start(), 1), "limit_s": limit_s}
            RL.doc["events"].append({"utc": utc_now(), "elapsed_s": round(since_start(), 2),
                                     "event": "stop: wall-clock ceiling reached", "exit_code": EXIT_STOP})
            try:
                RL._write()
            finally:
                log(f"STOP: wall-clock ceiling reached ({label}, {limit_s:.0f} s); exit {EXIT_STOP}")
                release_lock()
                os._exit(EXIT_STOP)
    t = threading.Timer(max(0.0, limit_s - since_start()), fire)   # counted from process creation
    t.daemon = True
    t.start()
    return t


def n2_processes() -> list[dict]:
    """Python processes whose command line contains r6_n2_distill (the R6 N2 runner)."""
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            if p.pid == os.getpid() or "python" not in (p.info["name"] or "").lower():
                continue
            cmd = " ".join(p.info["cmdline"] or [])
            if "r6_n2_distill" in cmd:
                out.append({"pid": p.pid, "cmdline": cmd[:300],
                            "started": datetime.fromtimestamp(p.info["create_time"], timezone.utc).isoformat()})
        except (psutil.Error, OSError):
            continue
    return out


def run_guard_paths(out_root: Path) -> list[Path]:
    return [out_root / OUT_REL / n for n in NAMES] + [out_root / TABLE_REL, out_root / RULES_REL]


# ----------------------------------------------------------------------------- 3. inputs, P0, c_lr rebuild
class Ctx:
    pass


def load_inputs(S: dict, C: Ctx) -> None:
    from scripts.push.stack_multi import load_nn_member, load_run_member, logit
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    C.meta = meta
    C.train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    C.test_ids = np.asarray(meta["test_ids"], dtype=np.int64)
    C.y = np.asarray(meta["y"], dtype=int)
    n = len(C.y)
    C.fold = np.zeros(n, dtype=int)
    for k in range(1, 6):
        C.fold[np.asarray(meta["folds"][k - 1]["valid"])] = k
    C.summ = json.loads((ST7 / "summary.json").read_text(encoding="utf-8"))
    oofc = np.load(ST7 / "oof_combiners.npz")
    C.oofc_rows = np.asarray(oofc["rows"])
    C.st7_full = np.asarray(oofc["c_lr"], dtype=np.float64)
    C.st7_oof_npy = np.load(ST7 / "oof.npy")
    C.sub7 = pd.read_csv(ST7 / "submission_st7.csv")
    t = np.load(PUSH / "analysis" / "tl2_mask.npz")
    C.tl2_ids, C.tl2 = np.asarray(t["ids"]), np.asarray(t["tl2"]).astype(bool)
    C.member_names = list(C.summ["members"])
    mf = C.summ["member_folds"]
    cols, tcols, C.member_load = [], [], {}
    for name in C.member_names:
        if name == "nn":
            oof, tests, used = load_nn_member(PUSH / "nn", meta, "nn_logit")
            cols.append(np.nan_to_num(oof))
            v = np.mean([tt for k in range(1, 6) for tt in tests.get(k, [])], axis=0)
            tcols.append(v)
            C.member_load[name] = {"kind": "nn", "folds_rows": used, "oof_nan": int(np.isnan(oof).sum()),
                                   "n_test_vectors": {k: len(tests.get(k, [])) for k in range(1, 6)}}
        else:
            listed = set(mf[name]["1"])
            oof, tests, used = load_run_member(PUSH / "runs" / name, meta, seeds=listed)
            cols.append(logit(np.where(np.isnan(oof), 0.5, oof)))
            v = np.mean([tt for k in range(1, 6) for tt in tests.get(k, [])], axis=0)
            tcols.append(logit(v))
            C.member_load[name] = {"kind": "run", "listed": {k: sorted(mf[name][k]) for k in mf[name]},
                                   "used_valid": {k: list(v) for k, v in used.items()},
                                   "n_test_vectors": {k: len(tests.get(k, [])) for k in range(1, 6)},
                                   "oof_nan": int(np.isnan(oof).sum())}
    C.Z = np.column_stack(cols).astype(np.float64)
    C.Zt = np.column_stack(tcols).astype(np.float64)
    u1 = ROOT / S["u1_oof_rel"]
    C.u1_oof = pd.read_csv(u1, usecols=["SK_ID_CURR", "TARGET", "fold", "u1_bag3"])
    C.u1_test = pd.read_csv(u1.with_name("kaggle_test_predictions.csv"), usecols=["SK_ID_CURR", "u1_bag3"])
    t0 = time.perf_counter()
    dt = {c: np.float64 for c in APP_COLS if c != "SK_ID_CURR"}
    C.app_tr = pd.read_csv(RAW / "application_train.csv", usecols=APP_COLS, dtype=dt)
    C.app_te = pd.read_csv(RAW / "application_test.csv", usecols=APP_COLS, dtype=dt)
    C.read_seconds = {"application": round(time.perf_counter() - t0, 2)}


def p0_checks(S: dict, C: Ctx) -> list[dict]:
    out: list[dict] = []

    def chk(name, ok, **detail):
        out.append({"name": name, "ok": bool(ok), **jsonable(detail)})

    meta, summ = C.meta, C.summ
    n, nte = len(C.y), len(C.test_ids)
    # (a)
    sha = sha256_file(FOLDS_CSV)
    chk("a_folds_sha256", sha == meta["folds_sha256"] == S["folds_sha256"], folds_csv=sha,
        meta=meta["folds_sha256"], config=S["folds_sha256"])
    fc = pd.read_csv(FOLDS_CSV)
    ids_ok = fc["SK_ID_CURR"].is_unique and len(fc) == n and bool(np.isin(C.train_ids, fc["SK_ID_CURR"]).all())
    chk("a_folds_csv_ids", ids_ok, n=len(fc))
    fk = fc.set_index("SK_ID_CURR")["fold"].reindex(C.train_ids).to_numpy()
    for k in range(1, 6):
        va = np.sort(np.asarray(meta["folds"][k - 1]["valid"]))
        chk(f"a_fold{k}_valid_equals_folds_csv", np.array_equal(va, np.flatnonzero(fk == k)), n_valid=len(va))
    sizes = [len(meta["folds"][k]["valid"]) for k in range(5)]
    chk("a_fold_sizes", sizes == [S["fold_sizes"][0]] + [S["fold_sizes"][1]] * 4, sizes=sizes)
    chk("rows", n == S["n_train"] and nte == S["n_test"] and C.train_ids[0] == S["first_train_id"]
        and C.test_ids[0] == S["first_test_id"] and int(C.y.sum()) == S["n_pos"] == summ["n_pos"]
        and summ["n_rows"] == n, n_train=n, n_test=nte, n_pos=int(C.y.sum()))
    # (b)
    chk("b_tl2_ids", np.array_equal(C.tl2_ids, C.train_ids) and int(C.tl2.sum()) == S["tl2_counts"][0]
        and int(C.y[C.tl2].sum()) == S["tl2_counts"][1], n_tl2=int(C.tl2.sum()), n_tl2_pos=int(C.y[C.tl2].sum()))
    chk("b_oof_combiners_rows", np.array_equal(C.oofc_rows, np.arange(n)))
    chk("b_expit_c_lr_equals_oof_npy", np.allclose(expit(C.st7_full), C.st7_oof_npy),
        max_abs_diff=float(np.max(np.abs(expit(C.st7_full) - C.st7_oof_npy))))
    chk("b_submission_st7_ids", len(C.sub7) == nte and np.array_equal(C.sub7["SK_ID_CURR"].to_numpy(), C.test_ids))
    chk("members_order", C.member_names == S["members"], summary=C.member_names, config=S["members"])
    # (c)
    mf = summ["member_folds"]
    for name in C.member_names:
        if name == "nn":
            continue
        sets = {k: sorted(mf[name][str(k)]) for k in range(1, 6)}
        same = len({tuple(v) for v in sets.values()}) == 1
        want = [1, 2, 42] if name in S["three_seed_members"] else [42]
        missing = [f"fold{k}_seed{s}_{kind}.npy" for k in range(1, 6) for s in sets[k] for kind in ("valid", "test")
                   if not (PUSH / "runs" / name / f"fold{k}_seed{s}_{kind}.npy").is_file()]
        used = C.member_load[name]["used_valid"]
        used_ok = all(sorted(used.get(k, [])) == sets[k] for k in range(1, 6))
        ntv = C.member_load[name]["n_test_vectors"]
        test_ok = all(ntv[k] == len(sets[k]) for k in range(1, 6))
        chk(f"c_seeds_{name}", same and sets[1] == want and not missing and used_ok and test_ok
            and C.member_load[name]["oof_nan"] == 0, listed=sets[1], config=want, same_every_fold=same,
            missing=missing, used_equals_listed=used_ok, test_vectors_equal_listed=test_ok)
    # (d) nn
    idx, ok_nn, det = [], True, {}
    for k in range(1, 6):
        names = json.loads((PUSH / "nn" / f"fold{k}_names.json").read_text(encoding="utf-8"))
        has_col = "nn_logit" in names
        j = names.index("nn_logit") if has_col else None
        va = np.load(PUSH / "nn" / f"fold{k}_valid.npy", mmap_mode="r")
        te = np.load(PUSH / "nn" / f"fold{k}_test.npy", mmap_mode="r")
        nva = len(meta["folds"][k - 1]["valid"])
        okk = (has_col and va.shape == (nva, 7) and te.shape[0] == nte and not np.isnan(va[:, j]).any()
               and not np.isnan(te[:, j]).any())
        ok_nn &= bool(okk)
        idx.append(j)
        det[k] = {"nn_logit_index": j, "valid_shape": list(va.shape), "test_shape": list(te.shape)}
    chk("d_nn", ok_nn, per_fold=det)
    # (e) U1
    o, tt = C.u1_oof, C.u1_test
    oi = o.set_index("SK_ID_CURR")
    e_ok = (o["SK_ID_CURR"].is_unique and bool(np.isin(C.train_ids, o["SK_ID_CURR"]).all()) and len(o) == n)
    if e_ok:
        r = oi.reindex(C.train_ids)
        e_ok = (np.array_equal(r["fold"].to_numpy(), C.fold) and np.array_equal(r["TARGET"].to_numpy(), C.y)
                and not r["u1_bag3"].isna().any())
    t_ok = (tt["SK_ID_CURR"].is_unique and bool(np.isin(C.test_ids, tt["SK_ID_CURR"]).all())
            and not tt.set_index("SK_ID_CURR")["u1_bag3"].reindex(C.test_ids).isna().any())
    chk("e_u1", e_ok and t_ok, train_ok=e_ok, test_ok=t_ok)
    # (f) application files
    a_tr, a_te = C.app_tr["SK_ID_CURR"], C.app_te["SK_ID_CURR"]
    chk("f_application_ids", a_tr.is_unique and a_te.is_unique and bool(np.isin(C.train_ids, a_tr).all())
        and bool(np.isin(C.test_ids, a_te).all()), n_train_file=len(a_tr), n_test_file=len(a_te))
    chk("Z_finite", np.isfinite(C.Z).all() and np.isfinite(C.Zt).all(), Z_shape=list(C.Z.shape),
        Zt_shape=list(C.Zt.shape))
    return out


def clr_pipe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=MAX_ITER))


def clr_info(m) -> dict:
    sc, lr = m[0], m[1]
    std = lr.coef_.ravel()
    return {"coef_std": std, "coef_raw": std / sc.scale_,
            "intercept_raw": float(lr.intercept_[0] - np.sum(std * sc.mean_ / sc.scale_)),
            "n_iter": int(np.max(lr.n_iter_))}


def rebuild_clr(S: dict, C: Ctx) -> dict:
    from sklearn.metrics import roc_auc_score
    t0 = time.perf_counter()
    out = np.full(len(C.y), np.nan)
    fits = {}
    for k in np.unique(C.fold):
        h = C.fold == k
        m = clr_pipe().fit(C.Z[~h], C.y[~h])
        out[h] = m.decision_function(C.Z[h])
        fits[int(k)] = clr_info(m)
    full = clr_pipe().fit(C.Z, C.y)
    test = full.decision_function(C.Zt)
    C.clr_rebuilt = out
    p1 = float(np.max(np.abs(out - C.st7_full)))
    p2 = float(np.max(np.abs(expit(test) - C.sub7["TARGET"].to_numpy())))
    ff = C.summ["combiners"]["c_lr"]["fold_fits"]
    p3 = {k: float(np.max(np.abs(np.asarray(fits[k]["coef_raw"]) - np.asarray(ff[str(k)]["coef_raw"]))))
          for k in fits}
    p3_all = float(np.max(np.abs(clr_info(full)["coef_raw"] - np.asarray(C.summ["all_rows_fit"]["c_lr"]["coef_raw"]))))
    auc_rebuilt = float(roc_auc_score(C.y, out))
    return {"P1": {"max_abs_diff_logit": p1, "tol": S["p1_tol"], "ok": bool(p1 <= S["p1_tol"]),
                   "rebuilt_pooled_auroc": auc_rebuilt, "st7_pooled_auroc": S["st7_auroc"]},
            "P2": {"max_abs_diff_prob": p2, "tol": S["p2_tol"], "ok": bool(p2 <= S["p2_tol"])},
            "P3": {"per_fold_coef_raw_max_abs_diff": p3, "all_rows_coef_raw_max_abs_diff": p3_all,
                   "gating": False},
            "lbfgs_n_iter": {**{str(k): v["n_iter"] for k, v in fits.items()}, "all_rows": clr_info(full)["n_iter"]},
            "seconds": round(time.perf_counter() - t0, 2)}


# ----------------------------------------------------------------------------- 4. one-time inputs
def build_rules(S: dict, C: Ctx) -> None:
    """R1..R7 flags and coverage for train and test applicants, row by row from data/raw, no fitting."""
    secs, info = {}, {}
    t = time.perf_counter()
    bur = pd.read_csv(RAW / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE",
                                                    "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM_OVERDUE"])
    r1 = bur.loc[(bur["CREDIT_ACTIVE"] == "Active") & ((bur["CREDIT_DAY_OVERDUE"] > 0)
                                                        | (bur["AMT_CREDIT_SUM_OVERDUE"] > 0)), "SK_ID_CURR"].unique()
    c1 = bur["SK_ID_CURR"].unique()
    secs["bureau"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    bad, anyb = [], []
    for ch in pd.read_csv(RAW / "bureau_balance.csv", usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
                          dtype={"STATUS": str}, chunksize=4_000_000):
        ids = ch["SK_ID_BUREAU"].to_numpy()
        anyb.append(np.unique(ids))
        m = (ch["MONTHS_BALANCE"].between(-12, 0) & ch["STATUS"].isin(["2", "3", "4", "5"])).to_numpy()
        bad.append(np.unique(ids[m]))
    bad_b, any_b = np.unique(np.concatenate(bad)), np.unique(np.concatenate(anyb))
    r2 = bur.loc[bur["SK_ID_BUREAU"].isin(bad_b), "SK_ID_CURR"].unique()
    c2 = bur.loc[bur["SK_ID_BUREAU"].isin(any_b), "SK_ID_CURR"].unique()
    info["bb_bureau_ids_without_bureau_row"] = int((~np.isin(any_b, bur["SK_ID_BUREAU"].to_numpy())).sum())
    secs["bureau_balance"] = round(time.perf_counter() - t, 2)
    del bur
    t = time.perf_counter()
    prev = pd.read_csv(RAW / "previous_application.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS",
                                                                   "DAYS_DECISION"])
    r3 = prev.loc[(prev["NAME_CONTRACT_STATUS"] == "Refused") & (prev["DAYS_DECISION"] >= -365), "SK_ID_CURR"].unique()
    c3 = prev["SK_ID_CURR"].unique()
    del prev
    secs["previous_application"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    keys = ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT"]
    keep, c4l = [], []
    for ch in pd.read_csv(RAW / "installments_payments.csv", usecols=["SK_ID_CURR", *keys, "DAYS_ENTRY_PAYMENT"],
                          chunksize=3_000_000):
        c4l.append(np.unique(ch["SK_ID_CURR"].to_numpy()))
        keep.append(ch.loc[ch["DAYS_INSTALMENT"] >= -365])
    inst = pd.concat(keep, ignore_index=True)
    del keep
    c4 = np.unique(np.concatenate(c4l))
    span = inst.groupby(keys, dropna=False, sort=False)["SK_ID_CURR"].nunique()
    info["instalment_keys_12m"] = int(len(span))
    info["instalment_keys_spanning_several_applicants"] = int((span > 1).sum())
    del span
    agg = inst.groupby(["SK_ID_CURR", *keys], dropna=False, sort=False)["DAYS_ENTRY_PAYMENT"].max().reset_index()
    late = (agg["DAYS_ENTRY_PAYMENT"] - agg["DAYS_INSTALMENT"]) > 30
    n_late = late.groupby(agg["SK_ID_CURR"]).sum()
    r4 = n_late.index[n_late.to_numpy() >= 2].to_numpy()
    del inst, agg
    secs["installments_payments"] = round(time.perf_counter() - t, 2)

    def app_flags(app: pd.DataFrame, ids: np.ndarray):
        a = app.set_index("SK_ID_CURR").reindex(ids)
        q = a["AMT_REQ_CREDIT_BUREAU_QRT"].to_numpy()
        ann, inc = a["AMT_ANNUITY"].to_numpy(), a["AMT_INCOME_TOTAL"].to_numpy()
        cre, goo = a["AMT_CREDIT"].to_numpy(), a["AMT_GOODS_PRICE"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            r6r = ann / inc
            r7r = cre / goo
        f5 = np.nan_to_num(q, nan=0.0) >= 3
        f6 = np.isfinite(r6r) & (inc != 0) & (r6r > 0.35)
        f7 = np.isfinite(r7r) & (goo != 0) & (r7r > 1.2)
        k5 = ~np.isnan(q)
        k6 = ~np.isnan(ann) & ~np.isnan(inc) & (inc > 0)
        k7 = ~np.isnan(cre) & ~np.isnan(goo) & (goo > 0)
        return (f5, f6, f7), (k5, k6, k7)

    def assemble(ids, app):
        (f5, f6, f7), (k5, k6, k7) = app_flags(app, ids)
        F = np.column_stack([np.isin(ids, r1), np.isin(ids, r2), np.isin(ids, r3), np.isin(ids, r4), f5, f6, f7])
        K = np.column_stack([np.isin(ids, c1), np.isin(ids, c2), np.isin(ids, c3), np.isin(ids, c4), k5, k6, k7])
        return F.astype(np.float64), K.astype(bool)

    C.R, C.cov = assemble(C.train_ids, C.app_tr)
    C.Rt, C.covt = assemble(C.test_ids, C.app_te)
    C.rules_build = {"read_seconds": secs, "info": info}   # info is written after the blinding release


def build_seedsd(S: dict, C: Ctx) -> None:
    from scripts.push.stack_multi import logit
    eps = S["seedsd_eps"]
    mf = C.summ["member_folds"]
    n, nte = len(C.y), len(C.test_ids)
    L = np.full((n, 4), np.nan)
    Lt = np.zeros((nte, 4))
    for jj, name in enumerate(S["seedsd_members"]):
        seeds = sorted(mf[name]["1"])
        acc = np.zeros(nte)
        for k in range(1, 6):
            va = np.asarray(C.meta["folds"][k - 1]["valid"])
            V = np.stack([logit(np.load(PUSH / "runs" / name / f"fold{k}_seed{s}_valid.npy")) for s in seeds])
            L[va, jj] = np.log(V.std(axis=0) + eps)
            T = np.stack([logit(np.load(PUSH / "runs" / name / f"fold{k}_seed{s}_test.npy")) for s in seeds])
            acc += np.log(T.std(axis=0) + eps)
        Lt[:, jj] = acc / 5.0
    C.L, C.Lt = L, Lt


def build_other_inputs(S: dict, C: Ctx) -> None:
    from scripts.push.stack_multi import logit
    o = C.u1_oof.set_index("SK_ID_CURR")["u1_bag3"].reindex(C.train_ids).to_numpy()
    tt = C.u1_test.set_index("SK_ID_CURR")["u1_bag3"].reindex(C.test_ids).to_numpy()
    C.u, C.ut = logit(o), logit(tt)
    C.E = C.app_tr.set_index("SK_ID_CURR").reindex(C.train_ids)[list(EXT_COLS)].to_numpy(dtype=np.float64)
    C.Et = C.app_te.set_index("SK_ID_CURR").reindex(C.test_ids)[list(EXT_COLS)].to_numpy(dtype=np.float64)
    n = len(C.y)
    base = S["pair_seed"]
    perm = {name: np.random.default_rng(base + off).permutation(n) for name, off in CONTROL_OFFSET.items()
            if name != "ctl_gam_noise"}
    C.Lp = C.L[perm["ctl_seedsd_perm"]]
    C.Rp = C.R[perm["ctl_rules_perm"]]
    C.up = C.u[perm["ctl_u1enc_perm"]]
    C.Ep = C.E[perm["ctl_fwls_perm"]]
    C.N = np.random.default_rng(base + CONTROL_OFFSET["ctl_gam_noise"]).standard_normal(tuple(S["noise_shape"]))


# ----------------------------------------------------------------------------- 5. arms
def lr_pipe():
    return clr_pipe()


def gam_pipe(S: dict):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    return make_pipeline(StandardScaler(),
                         SplineTransformer(n_knots=S["n_knots"], degree=S["degree"], knots="quantile",
                                           extrapolation="linear", include_bias=False),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=MAX_ITER))


def platt_fit(S: dict, s: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=S["platt_C"], max_iter=S["platt_max_iter"]).fit(s[:, None], y)


def platt_info(m) -> dict:
    return {"a": float(m.intercept_[0]), "b": float(m.coef_.ravel()[0]), "n_iter": int(np.max(m.n_iter_))}


def lr_diag(lr) -> dict:
    it = int(np.max(lr.n_iter_))
    return {"n_iter": it, "converged": bool(it < lr.max_iter)}


def gauss_ecdf(sorted_s: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtri
    n = len(sorted_s)
    q = (np.searchsorted(sorted_s, x, side="left") + np.searchsorted(sorted_s, x, side="right")) / (2.0 * n)
    return ndtri(np.clip(q, 1.0 / (n + 1), n / (n + 1.0)))


class StackDesign:
    """X = the listed inputs side by side (no fitted constants)."""

    def __init__(self, keys, names):
        self.keys, self.names = keys, names

    def fit(self, v):
        return self

    def X(self, v):
        return np.column_stack([v[k] for k in self.keys])

    def consts(self):
        return {}


class CopulaDesign:
    def __init__(self, names):
        self.names = [f"G({m})" for m in names]

    def fit(self, v):
        Z = v["Z"]
        self.sorted_ = [np.sort(Z[:, j]) for j in range(Z.shape[1])]
        return self

    def X(self, v):
        Z = v["Z"]
        return np.column_stack([gauss_ecdf(self.sorted_[j], Z[:, j]) for j in range(Z.shape[1])])

    def consts(self):
        return {"n_fit": len(self.sorted_[0])}


class SeedSDDesign:
    def __init__(self, idx4, members, sd_members):
        self.idx4 = idx4
        self.names = (list(members) + [f"ls_{m}" for m in sd_members] + [f"zs_{m}*ls_{m}" for m in sd_members])

    def fit(self, v):
        L, Z4 = v["L"], v["Z"][:, self.idx4]
        self.mu_l, self.sd_l = L.mean(axis=0), safe_sd(L)
        self.mu_z, self.sd_z = Z4.mean(axis=0), safe_sd(Z4)
        return self

    def X(self, v):
        ls = (v["L"] - self.mu_l) / self.sd_l
        zs = (v["Z"][:, self.idx4] - self.mu_z) / self.sd_z
        return np.hstack([v["Z"], ls, zs * ls])

    def consts(self):
        return {"l_mean": self.mu_l, "l_sd": self.sd_l, "z_mean": self.mu_z, "z_sd": self.sd_z}


class FWLSDesign:
    CNAMES = ("e1", "m1", "e3", "m3")

    def __init__(self, members):
        self.names = (list(members) + list(self.CNAMES) + [f"zs_{m}*{c}" for m in members for c in self.CNAMES])

    def fit(self, v):
        E = v["E"]
        self.obs_mean = np.nanmean(E, axis=0)
        V = np.where(np.isnan(E), self.obs_mean, E)
        self.v_mean, self.v_sd = V.mean(axis=0), safe_sd(V)
        self.z_mean, self.z_sd = v["Z"].mean(axis=0), safe_sd(v["Z"])
        return self

    def cov(self, v):
        E = v["E"]
        miss = np.isnan(E)
        V = np.where(miss, self.obs_mean, E)
        e = (V - self.v_mean) / self.v_sd
        return np.column_stack([e[:, 0], miss[:, 0].astype(np.float64), e[:, 1], miss[:, 1].astype(np.float64)])

    def X(self, v):
        Cv = self.cov(v)
        zs = (v["Z"] - self.z_mean) / self.z_sd
        prod = (zs[:, :, None] * Cv[:, None, :]).reshape(len(zs), -1)
        return np.hstack([v["Z"], Cv, prod])

    def consts(self):
        return {"observed_mean": self.obs_mean, "v_mean": self.v_mean, "v_sd": self.v_sd, "z_mean": self.z_mean,
                "z_sd": self.z_sd}


class PipeArm:
    def __init__(self, design, pipe_factory):
        self.design, self.pipe_factory = design, pipe_factory

    def fit(self, v, y):
        self.design.fit(v)
        X = self.design.X(v)
        self.pipe = self.pipe_factory()
        self.pipe.fit(X, y)
        self.ncols = int(self.pipe[-1].coef_.shape[1])   # columns entering the logistic regression (77 for b1_gam)
        return self

    def score(self, v):
        return self.pipe.decision_function(self.design.X(v))

    def diag(self):
        return {**lr_diag(self.pipe[-1]), "n_design_cols": self.ncols}

    def params(self):
        sc, lr = self.pipe[-2], self.pipe[-1]
        std = lr.coef_.ravel()
        return {"columns": self.design.names, "coef_std": std, "coef_raw_design": std / sc.scale_,
                "intercept": float(lr.intercept_[0]), "n_design_cols": self.ncols, "n_iter": lr_diag(lr)["n_iter"],
                "design_constants": self.design.consts()}


def pair_objective(w, D, lam):
    from scipy.special import expit as _e
    m = D @ w
    f = float(np.mean(np.logaddexp(0.0, -m)) + lam * (w @ w))
    g = -(D.T @ _e(-m)) / len(m) + 2.0 * lam * w
    return f, g


class PairArm:
    def __init__(self, S):
        self.S = S

    def fit(self, v, y, k):
        from scipy.optimize import minimize
        from sklearn.preprocessing import StandardScaler
        S = self.S
        Z = v["Z"]
        self.clr = clr_pipe().fit(Z, y)
        start = self.clr[1].coef_.ravel().copy()
        self.start = start
        self.sc = StandardScaler().fit(Z)
        Zs = self.sc.transform(Z)
        Zp, Zn = Zs[y == 1], Zs[y == 0]
        self.w_reps, self.lbfgs = [], []
        for r in range(N_REP):
            rng = np.random.default_rng(S["pair_seed"] + 100 * k + r)
            pos = rng.integers(0, len(Zp), S["n_pairs"])
            neg = rng.integers(0, len(Zn), S["n_pairs"])
            D = Zp[pos] - Zn[neg]
            del pos, neg
            res = minimize(pair_objective, start, args=(D, S["pair_lambda"]), jac=True, method="L-BFGS-B",
                           options={"maxiter": S["pair_maxiter"]})
            del D
            self.w_reps.append(np.asarray(res.x, dtype=np.float64))
            self.lbfgs.append({"replicate": r, "nit": int(res.nit), "success": bool(res.success),
                               "converged": bool(res.success and res.nit < S["pair_maxiter"])})
        self.U = [w / np.linalg.norm(w) for w in self.w_reps]
        self.w = np.mean(self.U, axis=0)
        self.platt = platt_fit(S, Zs @ self.w, y)
        self.rep_platt = [platt_fit(S, Zs @ u, y) for u in self.U]
        return self

    def score(self, v):
        return self.platt.decision_function((self.sc.transform(v["Z"]) @ self.w)[:, None])

    def score_rep(self, r, v):
        return self.rep_platt[r].decision_function((self.sc.transform(v["Z"]) @ self.U[r])[:, None])

    def diag(self):
        return {"lbfgs": self.lbfgs, "c_lr_start": lr_diag(self.clr[1]),
                "platt": lr_diag(self.platt), "rep_platt": [lr_diag(p) for p in self.rep_platt]}

    def params(self):
        def cos(a, b):
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        return {"w_std": self.w, "w_raw": self.w / self.sc.scale_, "platt": platt_info(self.platt),
                "c_lr_coef_std_same_rows": self.start, "cosine_w_vs_c_lr_coef_std": cos(self.w, self.start),
                "w_replicates_std": self.w_reps, "w_replicates_normalised": self.U,
                "replicate_cosines": {f"{a}-{b}": cos(self.U[a], self.U[b]) for a in range(N_REP)
                                      for b in range(a + 1, N_REP)},
                "replicate_platt": [platt_info(p) for p in self.rep_platt], "lbfgs": self.lbfgs}


class SuLiu:
    def __init__(self, S, names):
        self.S, self.cop = S, CopulaDesign(names)

    def fit(self, v, y):
        self.cop.fit(v)
        G = self.cop.X(v)
        mu1, mu0 = G[y == 1].mean(axis=0), G[y == 0].mean(axis=0)
        S1 = np.cov(G[y == 1], rowvar=False, ddof=1)
        S0 = np.cov(G[y == 0], rowvar=False, ddof=1)
        self.w = np.linalg.solve(S0 + S1, mu1 - mu0)
        self.platt = platt_fit(self.S, G @ self.w, y)
        return self

    def score(self, v):
        return self.platt.decision_function((self.cop.X(v) @ self.w)[:, None])

    def diag(self):
        return {"platt": lr_diag(self.platt)}

    def params(self):
        return {"w": self.w, "platt": platt_info(self.platt)}


class Caruana:
    def __init__(self, S):
        self.S = S

    def fit(self, v, y, k):
        S = self.S
        Z = v["Z"]
        n, M = Z.shape
        W = np.zeros((S["caruana_bags"], M))
        for b in range(S["caruana_bags"]):
            rng = np.random.default_rng(S["pair_seed"] + S["caruana_offset"] + 100 * k + b)
            rows = rng.choice(n, n // 2, replace=False)
            Zb, yb = Z[rows], y[rows].astype(bool)
            tot = np.zeros(len(rows))
            cnt = np.zeros(M, dtype=int)
            for step in range(S["caruana_steps"]):
                best_j, best_a = -1, -np.inf
                for j in range(M):
                    a = auc_exact(yb, (tot + Zb[:, j]) / (step + 1))
                    if a > best_a:
                        best_j, best_a = j, a
                tot = tot + Zb[:, best_j]
                cnt[best_j] += 1
            W[b] = cnt / S["caruana_steps"]
        self.W = W
        self.w = W.mean(axis=0)
        self.platt = platt_fit(S, Z @ self.w, y)
        return self

    def score(self, v):
        return self.platt.decision_function((v["Z"] @ self.w)[:, None])

    def diag(self):
        return {"platt": lr_diag(self.platt)}

    def params(self):
        return {"bag_counts": np.rint(self.W * self.S["caruana_steps"]).astype(int), "w": self.w,
                "platt": platt_info(self.platt)}


@dataclass
class SubFit:
    name: str
    ok: bool
    score: Callable | None = None
    params: Callable | None = None
    diag: dict = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    obj: object = None


def _sub(name: str, fn: Callable) -> SubFit:
    t = time.perf_counter()
    try:
        obj = fn()
        return SubFit(name, True, score=obj.score, params=obj.params, diag=obj.diag(),
                      seconds=time.perf_counter() - t, obj=obj)
    except Exception as e:  # noqa: BLE001
        return SubFit(name, False, seconds=time.perf_counter() - t, error=f"{type(e).__name__}: {e}")


@dataclass
class Unit:
    name: str
    modification: str
    kind: str                 # "arm" | "control"
    data: dict
    test: dict | None
    fit: Callable             # (v, y, k) -> list[SubFit]
    subs: tuple = ()          # sub-arm names this unit produces


def make_units(S: dict, C: Ctx) -> list[Unit]:
    names = C.member_names
    idx4 = [names.index(m) for m in S["seedsd_members"]]

    def pair_fit(v, y, k):
        t = time.perf_counter()
        subs = []
        try:
            pa = PairArm(S).fit(v, y, k)
            sec = time.perf_counter() - t
            subs.append(SubFit("pairwise_logistic", True, score=pa.score, params=pa.params, diag=pa.diag(),
                               seconds=sec, obj=pa))
            for r in range(N_REP):
                subs.append(SubFit(f"pair_rep{r}", True, score=(lambda vv, r=r: pa.score_rep(r, vv)), params=None,
                                   diag={}, seconds=0.0))
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            sec = time.perf_counter() - t
            subs += [SubFit("pairwise_logistic", False, seconds=sec, error=err)]
            subs += [SubFit(f"pair_rep{r}", False, error=err) for r in range(N_REP)]
        subs.append(_sub("su_liu", lambda: SuLiu(S, names).fit(v, y)))
        subs.append(_sub("caruana", lambda: Caruana(S).fit(v, y, k)))
        return subs

    def gam_fit(v, y, k):
        return [_sub("spline_additive", lambda: PipeArm(StackDesign(("Z",), [f"{m}_b{i}" for m in names
                                                                          for i in range(S["n_knots"] + S["degree"]
                                                                                         - 2)]),
                                                        lambda: gam_pipe(S)).fit(v, y)),
                _sub("copula_lr", lambda: PipeArm(CopulaDesign(names), lr_pipe).fit(v, y))]

    def pipe_fit(arm, design_factory, pipe_factory=lr_pipe):
        return lambda v, y, k: [_sub(arm, lambda: PipeArm(design_factory(), pipe_factory).fit(v, y))]

    seedsd = lambda: SeedSDDesign(idx4, names, S["seedsd_members"])  # noqa: E731
    rules = lambda: StackDesign(("Z", "R"), list(names) + list(RULES))  # noqa: E731
    u1 = lambda: StackDesign(("Z", "u"), list(names) + ["u1"])  # noqa: E731
    fwls = lambda: FWLSDesign(names)  # noqa: E731
    noise = lambda: StackDesign(("Z", "N"), list(names) + [f"noise{i}" for i in range(S["noise_shape"][1])])  # noqa
    Ztr, Zte = {"Z": C.Z}, {"Z": C.Zt}
    units = [
        Unit("b1_pair", "b1_pair", "arm", Ztr, Zte, pair_fit,
             ("pairwise_logistic", *[f"pair_rep{r}" for r in range(N_REP)], "su_liu", "caruana")),
        Unit("b1_gam", "b1_gam", "arm", Ztr, Zte, gam_fit, ("spline_additive", "copula_lr")),
        Unit("b1_seedsd", "b1_seedsd", "arm", {"Z": C.Z, "L": C.L}, {"Z": C.Zt, "L": C.Lt},
             pipe_fit("seedsd_interaction", seedsd)),
        Unit("b1_rules", "b1_rules", "arm", {"Z": C.Z, "R": C.R}, {"Z": C.Zt, "R": C.Rt},
             pipe_fit("rules_joint", rules)),
        Unit("b1_u1enc", "b1_u1enc", "arm", {"Z": C.Z, "u": C.u}, {"Z": C.Zt, "u": C.ut},
             pipe_fit("u1_as_input", u1)),
        Unit("b1_fwls", "b1_fwls", "arm", {"Z": C.Z, "E": C.E}, {"Z": C.Zt, "E": C.Et},
             pipe_fit("fwls_ext13", fwls)),
        Unit("ctl_seedsd_perm", "b1_seedsd", "control", {"Z": C.Z, "L": C.Lp}, None,
             pipe_fit("ctl_seedsd_perm", seedsd)),
        Unit("ctl_rules_perm", "b1_rules", "control", {"Z": C.Z, "R": C.Rp}, None, pipe_fit("ctl_rules_perm", rules)),
        Unit("ctl_u1enc_perm", "b1_u1enc", "control", {"Z": C.Z, "u": C.up}, None, pipe_fit("ctl_u1enc_perm", u1)),
        Unit("ctl_fwls_perm", "b1_fwls", "control", {"Z": C.Z, "E": C.Ep}, None, pipe_fit("ctl_fwls_perm", fwls)),
        Unit("ctl_gam_noise", "b1_gam", "control", {"Z": C.Z, "N": C.N}, None, pipe_fit("ctl_gam_noise", noise)),
    ]
    for u in units:
        if not u.subs:
            u.subs = (PRIMARY[u.modification],) if u.kind == "arm" else (u.name,)
    return units


def view(data: dict, idx) -> dict:
    return {k: v[idx] for k, v in data.items()}


def arm_key(unit: Unit, sub: str) -> str:
    return f"{unit.modification}/{sub}"


def fit_fold(C: Ctx, RL: RunLog, unit: Unit, k: int) -> float:
    """Fit unit on the fitting rows of outer fold k (k = 0: all rows) and score fold k (k = 0: test, primary only)."""
    rows = C.rows
    t0 = time.perf_counter()
    subs: list[SubFit] = []
    try:
        if k == 0:
            fit_idx = rows
        else:
            fit_idx = rows[C.fold[rows] != k]
            sc_idx = rows[C.fold[rows] == k]
        v_fit = view(unit.data, fit_idx)
        subs = unit.fit(v_fit, C.y[fit_idx], k)
        del v_fit
        if k > 0:
            v_sc = view(unit.data, sc_idx)
        for sf in subs:
            key = arm_key(unit, sf.name)
            st = C.status.setdefault(key, {"failed": False, "errors": []})
            if not sf.ok:
                st["failed"] = True
                st["errors"].append({"fold": k, "error": sf.error})
                continue
            ts = time.perf_counter()
            try:
                if k > 0:
                    s = np.asarray(sf.score(v_sc), dtype=np.float64)
                    if not np.isfinite(s).all():
                        st["failed"] = True
                        st["errors"].append({"fold": k, "error": "non-finite scores"})
                    else:
                        C.XF.setdefault(key, np.full(len(C.y), np.nan))[sc_idx] = s
                elif unit.kind == "arm" and sf.name == PRIMARY[unit.modification]:
                    s = np.asarray(sf.score(unit.test), dtype=np.float64)
                    if not np.isfinite(s).all():
                        st["failed"] = True
                        st["errors"].append({"fold": 0, "error": "non-finite test scores"})
                    else:
                        C.TEST[unit.modification] = s
            except Exception as e:  # noqa: BLE001  (scoring failure of this sub-arm only)
                st["failed"] = True
                st["errors"].append({"fold": k, "error": f"scoring: {type(e).__name__}: {e}"})
            sf.seconds += time.perf_counter() - ts
            C.sub_seconds[key] = C.sub_seconds.get(key, 0.0) + sf.seconds
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        for name in unit.subs:
            st = C.status.setdefault(arm_key(unit, name), {"failed": False, "errors": []})
            st["failed"] = True
            st["errors"].append({"fold": k, "error": err, "trace": traceback.format_exc()[-800:]})
    sec = time.perf_counter() - t0
    C.fits[(unit.name, k)] = subs
    C.unit_seconds[(unit.name, k)] = sec
    RL.event("fit", unit=unit.name, fold=k, seconds=round(sec, 2),
             sub_seconds={sf.name: round(sf.seconds, 2) for sf in subs},
             diag={sf.name: sf.diag for sf in subs if sf.diag},
             failed=[sf.name for sf in subs if not sf.ok], **mem())
    return sec


def run_all_fits(S: dict, C: Ctx, RL: RunLog, smoke: bool) -> dict:
    units = C.units
    C.fits, C.unit_seconds, C.sub_seconds, C.status, C.XF, C.TEST = {}, {}, {}, {}, {}, {}
    for u in units:
        fit_fold(C, RL, u, 1)
    F1 = sum(C.unit_seconds[(u.name, 1)] for u in units)
    elapsed = since_start()   # from process creation, as the ceiling
    projected = elapsed + S["gate_mult"] * F1 + S["gate_add_min"] * 60
    limit = S["gate_limit_min"] * 60
    would_stop = projected > limit
    car = next((sf.seconds for sf in C.fits[("b1_pair", 1)] if sf.name == "caruana"), None)
    gate = {"elapsed_s": round(elapsed, 1), "F1_s": round(F1, 1),
            "F1_by_unit_s": {u.name: round(C.unit_seconds[(u.name, 1)], 2) for u in units},
            "caruana_fold1_s": None if car is None else round(car, 2),
            "raw_table_read_s": C.rules_build["read_seconds"],
            "projected_s": round(projected, 1), "limit_s": limit,
            "rule": f"stop if elapsed + {S['gate_mult']} x F1 + {S['gate_add_min']} min > {S['gate_limit_min']} min "
                    "(fit times only)",
            "would_stop_if_enforced": bool(would_stop), "enforced": not smoke,
            "decision": ("stopped" if would_stop and not smoke else
                         "passed (smoke: not enforced)" if smoke and would_stop else "passed")}
    RL.event("gate", **{k: v for k, v in gate.items() if not isinstance(v, dict)}, F1_by_unit_s=gate["F1_by_unit_s"],
             raw_table_read_s=gate["raw_table_read_s"])
    RL.set(gate=gate)
    if would_stop and not smoke:
        RL.stop("stopped", "fold-1 gate: projected time exceeds the ceiling", EXIT_STOP, gate=gate)
        sys.exit(EXIT_STOP)
    for k in range(2, 6):
        for u in units:
            fit_fold(C, RL, u, k)
    for u in units:
        if u.kind == "arm":
            fit_fold(C, RL, u, 0)
    return gate


# ----------------------------------------------------------------------------- 6. outcome step (after release)
def dl(y, a, b) -> dict | None:
    from scipy.stats import norm
    from src.metrics import delong_test
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite scores passed to delong_test")
    if len(np.unique(y)) < 2:
        return None
    r = delong_test(y, a, b)
    z90 = float(norm.ppf(0.95))
    out = {k: float(r[k]) for k in ("auc1", "auc2", "delta", "se", "z", "p", "ci_low", "ci_high")}
    out["ci90_low"], out["ci90_high"] = out["delta"] - z90 * out["se"], out["delta"] + z90 * out["se"]
    return out


def tost_p(delta, se, d) -> float:
    from scipy.stats import norm
    if not (se is not None and se > 0 and np.isfinite(delta)):
        return float("nan")
    return float(max(norm.sf((delta + d) / se), norm.cdf((delta - d) / se)))


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def label_of(p, delta) -> str:
    if p is None or delta is None or not np.isfinite(p):
        return "not_significant"
    if p < 0.05 and delta > 0:
        return "helps"
    if p < 0.05 and delta < 0:
        return "hurts"
    return "not_significant"


def quantiles(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {f"q{q:g}": float(np.quantile(x, q)) for q in QUANTILES}


def dist(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(x.mean()), "sd": float(x.std()), **quantiles(x)}


def comparisons(C: Ctx, s: np.ndarray, margins) -> dict:
    rows = C.rows
    y, f, t2, ref = C.y[rows], C.fold[rows], C.tl2[rows], C.st7_full[rows]
    s = s[rows]
    res = {"pooled": dl(y, s, ref), "tl2": dl(y[t2], s[t2], ref[t2]), "per_fold": {}}
    for k in range(1, 6):
        h = f == k
        res["per_fold"][k] = {"pooled": dl(y[h], s[h], ref[h]), "tl2": dl(y[h & t2], s[h & t2], ref[h & t2])}
    res["tost"] = {}
    for lens in ("pooled", "tl2"):
        r = res[lens]
        for d in margins:
            p = tost_p(r["delta"], r["se"], d) if r else float("nan")
            res["tost"][f"{lens}_d{d:g}"] = {"p_tost": p, "result": (f"equivalent at {d:g}" if p < 0.05 else
                                                                      f"inconclusive at {d:g}")}
    return res


def gam_shapes(S: dict, C: Ctx, model: PipeArm) -> dict:
    rows = C.rows
    Z = C.Z[rows]
    med = np.median(Z, axis=0)
    coef = np.asarray(C.summ["all_rows_fit"]["c_lr"]["coef_raw"])
    base = model.score({"Z": med[None, :]})[0]
    out = {}
    for j, m in enumerate(C.member_names):
        lo, hi = np.percentile(Z[:, j], [S["shape_lo"], S["shape_hi"]])
        grid = np.linspace(lo, hi, S["shape_grid"])
        Xg = np.tile(med, (len(grid), 1))
        Xg[:, j] = grid
        fg = model.score({"Z": Xg}) - base
        Xa = np.tile(med, (len(Z), 1))
        Xa[:, j] = Z[:, j]
        fa = model.score({"Z": Xa}) - base
        r = np.corrcoef(fa, Z[:, j])[0, 1] if np.std(fa) > 0 else 0.0
        out[m] = {"grid": grid, "f": fg, "c_lr_linear": coef[j] * (grid - med[j]), "median": float(med[j]),
                  "nonlinearity_index": float(1.0 - r * r)}
    return out


def wald_u1(S: dict, C: Ctx) -> dict:
    """Encompassing Wald test of u (config b1_u1enc.descriptive with amendment 1): LogisticRegression(C=1e10,
    max_iter=2000, tol=1e-10) of y on standardised [Z, u] over all rows, then Newton (IRLS) steps on the unpenalised
    log-likelihood until max |step| < 1e-10 (at most 50); SE from (X'WX)^-1 at the fitted p, X = [1, Xs]."""
    from scipy.special import expit as _e
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = C.rows
    X = StandardScaler().fit_transform(np.column_stack([C.Z[rows], C.u[rows]]))
    y = C.y[rows].astype(np.float64)
    n = len(y)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        m = LogisticRegression(C=S["wald_C"], max_iter=S["wald_max_iter"], tol=S["wald_tol"]).fit(X, y)
    lbfgs_iter = int(np.max(m.n_iter_))
    X1 = np.column_stack([np.ones(n), X])
    beta_lbfgs = np.r_[m.intercept_, m.coef_.ravel()].astype(np.float64)
    beta = beta_lbfgs.copy()
    step_max: list[float] = []
    for _ in range(S["newton_max_steps"]):
        p = _e(X1 @ beta)
        grad = X1.T @ (y - p)                                  # score of the unpenalised log-likelihood
        H = (X1 * (p * (1.0 - p))[:, None]).T @ X1
        step = np.linalg.solve(H, grad)
        beta = beta + step
        step_max.append(float(np.max(np.abs(step))))
        if step_max[-1] < S["newton_step_tol"]:
            break
    p = _e(X1 @ beta)
    mean_score = X1.T @ (y - p) / n
    H = (X1 * (p * (1.0 - p))[:, None]).T @ X1
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    z = beta[-1] / se[-1]
    newton_ok = bool(step_max and step_max[-1] < S["newton_step_tol"])
    return {"beta_u_std": float(beta[-1]), "se_u": float(se[-1]), "z": float(z),
            "p_two_sided": float(2 * norm.sf(abs(z))),
            "coef_std_all": beta[1:], "se_all": se[1:], "intercept": float(beta[0]),
            "columns": list(C.member_names) + ["u1"],
            "lbfgs": {"C": S["wald_C"], "max_iter": S["wald_max_iter"], "tol": S["wald_tol"], "n_iter": lbfgs_iter,
                      "converged": bool(lbfgs_iter < S["wald_max_iter"]),
                      "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in wl})},
            "newton": {"n_steps": len(step_max), "max_steps": S["newton_max_steps"],
                       "step_tol": S["newton_step_tol"], "final_max_abs_step": step_max[-1] if step_max else None,
                       "max_abs_step_per_step": step_max, "converged": newton_ok,
                       "max_abs_mean_score_at_solution": float(np.max(np.abs(mean_score))),
                       "max_abs_dbeta_over_se_lbfgs_to_solution": float(np.max(np.abs(beta - beta_lbfgs) / se))},
            "n_rows": int(n),
            "note": ("in-sample, descriptive only (config b1_u1enc.descriptive; amendment 1: fitted to the MLE by "
                     "lbfgs at tol=1e-10 followed by Newton steps)")}


def rules_table(C: Ctx, coef: dict | None) -> pd.DataFrame:
    rows = C.rows
    y = C.y[rows]
    pd7 = expit(C.st7_full[rows])
    t2 = C.tl2[rows]
    Rr, Kr = C.R[rows].astype(bool), C.cov[rows]
    out = []
    empty = {c: None for c in ("default_rate_flagged", "default_rate_unflagged", "mean_pd_flagged",
                               "mean_pd_unflagged", "oe_flagged", "coef_std_allrows", "coef_raw_allrows",
                               "coef_raw_fold_min", "coef_raw_fold_max")}
    for j, rule in enumerate(RULES):
        cf = (coef or {}).get(rule, {})
        for lens, lm in (("pooled", np.ones(len(rows), bool)), ("tl2", t2)):
            for pop in ("all", "covered"):
                m = lm & Kr[:, j] if pop == "covered" else lm
                fl = m & Rr[:, j]
                un = m & ~Rr[:, j]
                nf, nr = int(fl.sum()), int(m.sum())
                out.append({"rule": rule, "sample": "train", "lens": lens, "population": pop, "n_rows": nr,
                            "covered_share": float((m & Kr[:, j]).sum() / nr) if nr else None,
                            "flagged_share": nf / nr if nr else None, "n_flagged": nf,
                            "default_rate_flagged": float(y[fl].mean()) if nf else None,
                            "default_rate_unflagged": float(y[un].mean()) if un.any() else None,
                            "mean_pd_flagged": float(pd7[fl].mean()) if nf else None,
                            "mean_pd_unflagged": float(pd7[un].mean()) if un.any() else None,
                            "oe_flagged": float(y[fl].sum() / pd7[fl].sum()) if nf else None,
                            "coef_std_allrows": cf.get("coef_std"), "coef_raw_allrows": cf.get("coef_raw"),
                            "coef_raw_fold_min": cf.get("fold_min"), "coef_raw_fold_max": cf.get("fold_max")})
        Rt, Kt = C.Rt.astype(bool), C.covt
        for pop in ("all", "covered"):
            m = Kt[:, j] if pop == "covered" else np.ones(len(Rt), bool)
            nr, nf = int(m.sum()), int((m & Rt[:, j]).sum())
            out.append({"rule": rule, "sample": "test", "lens": "all", "population": pop, "n_rows": nr,
                        "covered_share": float((m & Kt[:, j]).sum() / nr) if nr else None,
                        "flagged_share": nf / nr if nr else None, "n_flagged": nf, **empty})
    cols = ["rule", "sample", "lens", "population", "n_rows", "covered_share", "flagged_share", "n_flagged",
            "default_rate_flagged", "default_rate_unflagged", "mean_pd_flagged", "mean_pd_unflagged", "oe_flagged",
            "coef_std_allrows", "coef_raw_allrows", "coef_raw_fold_min", "coef_raw_fold_max"]
    return pd.DataFrame(out, columns=cols)


def write_submission(path: Path, ids, p) -> str:
    sub = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": p})
    assert len(sub) == 48744 and sub["TARGET"].notna().all() and np.array_equal(sub["SK_ID_CURR"].to_numpy(), ids)
    save_text(path, sub.to_csv(index=False, lineterminator="\n"))
    return sha256_file(path)


def release_and_report(S: dict, C: Ctx, RL: RunLog, base: dict) -> dict:
    """ALL outcome code: runs only after the event blinding_released_utc."""
    from scipy.stats import spearmanr
    margins = S["margins"]
    rows = C.rows
    out_root = C.out_root
    # ---- arm list: (modification, arm, role, kind, key, control_unit)
    arms = []
    for mod in NAMES:
        arms.append((mod, PRIMARY[mod], ROLE[mod], "primary"))
        for d in DESCRIPTIVE.get(mod, ()):
            arms.append((mod, d, "descriptive", "descriptive"))
        if mod == "b1_pair":
            for r in range(N_REP):
                arms.append((mod, f"pair_rep{r}", "control (replicate spread)", "replicate"))
        for ctl, m2 in CONTROLS.items():
            if m2 == mod:
                arms.append((mod, ctl, "control", "control"))
    # hard_decline: no fit, computed here (st7 logit + 100 * 1{R1 or R2})
    hd = C.st7_full + S["hard_decline_add"] * ((C.R[:, 0] > 0) | (C.R[:, 1] > 0)).astype(np.float64)
    C.XF["b1_rules/hard_decline"] = np.where(np.isin(np.arange(len(C.y)), rows), hd, np.nan)
    C.status.setdefault("b1_rules/hard_decline", {"failed": False, "errors": []})
    C.sub_seconds.setdefault("b1_rules/hard_decline", 0.0)

    def ok(key):
        st = C.status.get(key)
        return st is not None and not st["failed"] and key in C.XF and np.isfinite(C.XF[key][rows]).all()

    R: dict = {}
    for mod, arm, role, kind in arms:
        key = f"{mod}/{arm}"
        rec = {"modification": mod, "arm": arm, "role": role, "kind": kind, "status": "ok" if ok(key) else "failed",
               "errors": (C.status.get(key) or {}).get("errors", []), "seconds": round(C.sub_seconds.get(key, 0.0), 2)}
        if rec["status"] == "ok":
            rec["tests"] = comparisons(C, C.XF[key], margins)
        R[key] = rec
    # ---- Holm over the family (primary arms), TL2 primary and pooled secondary
    fam = S["family"]
    holm_res = {}
    for lens in ("tl2", "pooled"):
        pv = {}
        for mod in fam:
            r = R[f"{mod}/{PRIMARY[mod]}"]
            pv[mod] = r["tests"][lens]["p"] if r["status"] == "ok" else 1.0
        holm_res[lens] = {"raw_p": pv, "holm_p": holm(pv)}
    # ---- labels
    for key, r in R.items():
        mod, arm, kind = r["modification"], r["arm"], r["kind"]
        in_family = kind == "primary" and mod in fam
        for lens in ("tl2", "pooled"):
            t = (r.get("tests") or {}).get(lens)
            delta = t["delta"] if t else None
            if in_family:
                ph = holm_res[lens]["holm_p"][mod]
                r[f"{lens}_p_holm"] = ph
                r[f"{lens}_label"] = label_of(ph, delta) if r["status"] == "ok" else "not_significant"
            elif kind == "replicate":
                r[f"{lens}_p_holm"] = None
                r[f"{lens}_label"] = "not_a_test (replicate spread)"
            else:
                marker = {"primary": "exploratory", "descriptive": "descriptive", "control": "control"}[kind]
                r[f"{lens}_p_holm"] = None
                r[f"{lens}_label"] = (f"raw_p_{label_of(t['p'], delta)} ({marker})" if t else
                                      f"raw_p_not_significant ({marker})")
        if in_family and r["pooled_label"] == "helps" and r["tl2_label"] != "helps":
            r["pooled_note"] = "pooled-only gain (secondary), not adopted"
        if kind == "primary" and ROLE[mod] == "exploratory":
            r["marking"] = ("exploratory: this exact design was fitted in-sample on all OOF labels before "
                            "pre-registration (ea/vc3.py)" if mod == "b1_seedsd" else
                            "exploratory: covariates chosen after in-sample scans")
        t2, tp = (r.get("tests") or {}).get("tl2"), (r.get("tests") or {}).get("pooled")
        r["passes_stack_hier_rule_descriptive"] = bool(t2 and tp and t2["delta"] > 0 and t2["p"] < 0.05
                                                       and tp["delta"] >= 0)
        if r.get("tests"):
            r["wording"] = {f"{lens}_d{d:g}": ("no misspecification larger than +/- " f"{d:g} shown along this "
                                                "direction (descriptive)" if r["tests"]["tost"][f"{lens}_d{d:g}"]
                                                ["p_tost"] < 0.05 else f"inconclusive at {d:g}")
                            for lens in ("pooled", "tl2") for d in margins}
    # ---- pipeline suspect
    flagged = []
    for ctl in CONTROLS:
        r = R[f"{CONTROLS[ctl]}/{ctl}"]
        if r["status"] == "ok" and r["tests"]["pooled"]["delta"] > 0 and r["tests"]["pooled"]["p"] < 0.05:
            flagged.append(ctl)
    suspect = bool(flagged)
    # ---- adoption
    parity_ok = bool(C.parity_ok)
    adopted = []
    for key, r in R.items():
        if r["kind"] == "primary" and r["modification"] in fam:
            yes = (r["status"] == "ok" and r["tl2_label"] == "helps" and r["tests"]["pooled"]["delta"] >= 0
                   and parity_ok and not suspect)
            r["adopted"] = "yes" if yes else "no"
            r["adoption_conditions"] = {
                "i_tl2_label_helps": r["tl2_label"] == "helps",
                "ii_pooled_delta_ge_0": bool(r["status"] == "ok" and r["tests"]["pooled"]["delta"] >= 0),
                "iii_parity_P0_P2": parity_ok, "iv_not_pipeline_suspect": not suspect}
            if yes:
                adopted.append(r["modification"])
        else:
            r["adopted"] = "not_eligible"
    cand = None
    if adopted:
        cand = max(adopted, key=lambda m: (R[f"{m}/{PRIMARY[m]}"]["tests"]["tl2"]["delta"],
                                           R[f"{m}/{PRIMARY[m]}"]["tests"]["pooled"]["delta"]))
    joint = {}
    for lens in ("pooled", "tl2"):
        for d in margins:
            okk = all(R[f"{m}/{PRIMARY[m]}"]["status"] == "ok"
                      and R[f"{m}/{PRIMARY[m]}"]["tests"]["tost"][f"{lens}_d{d:g}"]["p_tost"] < 0.05 for m in fam)
            joint[f"{lens}_d{d:g}"] = (f"no misspecification larger than +/- {d:g} shown along the 4 confirmatory "
                                       f"directions ({lens})" if okk else
                                       f"not shown: at least one confirmatory TOST is inconclusive at {d:g} ({lens})")
    # ---- params per arm (per fold and all rows)
    def arm_params(mod, arm):
        unit = mod if arm in (PRIMARY[mod], *DESCRIPTIVE.get(mod, ()), *[f"pair_rep{r}" for r in range(N_REP)]) \
            else arm
        res = {}
        for k in (1, 2, 3, 4, 5, 0):
            for sf in C.fits.get((unit, k), []):
                if sf.name == arm and sf.ok:
                    res["all_rows" if k == 0 else f"fold{k}"] = {"params": sf.params() if sf.params else None,
                                                                 "diag": sf.diag}
        return res
    params = {key: arm_params(r["modification"], r["arm"]) for key, r in R.items() if r["arm"] != "hard_decline"}
    # ---- modification-specific reports
    reports: dict = {m: {} for m in NAMES}
    # b1_pair replicate spread
    rep = {}
    for r_ in range(N_REP):
        rr = R[f"b1_pair/pair_rep{r_}"]
        if rr["status"] == "ok":
            rep[r_] = {"pooled_delta": rr["tests"]["pooled"]["delta"], "tl2_delta": rr["tests"]["tl2"]["delta"],
                       "per_fold_pooled_delta": {k: v["pooled"]["delta"] for k, v in rr["tests"]["per_fold"].items()},
                       "per_fold_tl2_delta": {k: (v["tl2"] or {}).get("delta") for k, v in
                                              rr["tests"]["per_fold"].items()}}
    if len(rep) == N_REP:
        rep["spread_max_minus_min"] = {
            "pooled": max(rep[i]["pooled_delta"] for i in range(N_REP)) - min(rep[i]["pooled_delta"] for i in range(N_REP)),
            "tl2": max(rep[i]["tl2_delta"] for i in range(N_REP)) - min(rep[i]["tl2_delta"] for i in range(N_REP)),
            "per_fold_pooled": {k: max(rep[i]["per_fold_pooled_delta"][k] for i in range(N_REP))
                                - min(rep[i]["per_fold_pooled_delta"][k] for i in range(N_REP)) for k in range(1, 6)}}
    reports["b1_pair"]["pair_replicate_spread"] = rep
    reports["b1_pair"]["weights"] = {a: params.get(f"b1_pair/{a}") for a in ("pairwise_logistic", "su_liu", "caruana")}
    # b1_gam shapes: the config's summary.json key `shapes` (top level of b1_gam's summary)
    gm = next((sf for sf in C.fits.get(("b1_gam", 0), []) if sf.name == "spline_additive" and sf.ok), None)
    shapes = None
    if gm is not None and R["b1_gam/spline_additive"]["status"] == "ok":
        shapes = gam_shapes(S, C, gm.obj)
    # b1_seedsd distributions
    sm = next((sf for sf in C.fits.get(("b1_seedsd", 0), []) if sf.ok), None)
    dd = {}
    for jj, m in enumerate(S["seedsd_members"]):
        dd[m] = {"l_oof": dist(C.L[rows, jj]), "l_test": dist(C.Lt[:, jj])}
        if sm is not None:
            d = sm.obj.design
            dd[m]["ls_oof"] = dist((C.L[rows, jj] - d.mu_l[jj]) / d.sd_l[jj])
            dd[m]["ls_test"] = dist((C.Lt[:, jj] - d.mu_l[jj]) / d.sd_l[jj])
    reports["b1_seedsd"]["l_distributions"] = dd
    # b1_rules coefficients and table
    rcoef = None
    pr = params.get("b1_rules/rules_joint") or {}
    if "all_rows" in pr and R["b1_rules/rules_joint"]["status"] == "ok":
        p0 = pr["all_rows"]["params"]
        rcoef = {}
        for j, rule in enumerate(RULES):
            c = 11 + j
            fr = [pr[f"fold{k}"]["params"]["coef_raw_design"][c] for k in range(1, 6) if f"fold{k}" in pr]
            rcoef[rule] = {"coef_std": float(p0["coef_std"][c]), "coef_raw": float(p0["coef_raw_design"][c]),
                           "fold_min": float(min(fr)) if fr else None, "fold_max": float(max(fr)) if fr else None}
    rtab = rules_table(C, rcoef)
    reports["b1_rules"]["coefficients"] = rcoef
    reports["b1_rules"]["rules_build"] = C.rules_build
    # b1_u1enc Wald
    try:
        reports["b1_u1enc"]["wald_encompassing"] = wald_u1(S, C)
    except Exception as e:  # noqa: BLE001
        reports["b1_u1enc"]["wald_encompassing"] = {"failed": f"{type(e).__name__}: {e}"}
    # b1_fwls interactions
    pf = params.get("b1_fwls/fwls_ext13") or {}
    if "all_rows" in pf:
        p0 = pf["all_rows"]["params"]
        inter = {}
        for jm, m in enumerate(C.member_names):
            inter[m] = {c: {"coef_std": float(p0["coef_std"][15 + 4 * jm + jc]),
                            "coef_raw_design": float(p0["coef_raw_design"][15 + 4 * jm + jc])}
                        for jc, c in enumerate(FWLSDesign.CNAMES)}
        reports["b1_fwls"]["interactions_all_rows"] = inter
    # ---- test predictions
    st7_test = C.sub7["TARGET"].to_numpy()
    test_info = {}
    for mod in NAMES:
        key = f"{mod}/{PRIMARY[mod]}"
        if R[key]["status"] == "ok" and mod in C.TEST:
            p = expit(C.TEST[mod])
            test_info[mod] = {"p": p, "spearman_vs_st7": float(spearmanr(p, st7_test).statistic),
                              "quantiles": quantiles(p)}
    # ---- table rows
    def g2(r, lens, k):
        t = (r.get("tests") or {}).get(lens)
        return None if t is None else t[k]
    trows = []
    for key, r in R.items():
        mod, arm = r["modification"], r["arm"]
        pf_ = (r.get("tests") or {}).get("per_fold", {})
        nd = None
        if arm in ("pairwise_logistic", "su_liu", "caruana", "copula_lr") or arm.startswith("pair_rep"):
            nd = 11
        else:
            for k in (1, 0):
                for sf in C.fits.get((mod if r["kind"] != "control" else arm, k), []):
                    if sf.name == arm and sf.ok and "n_design_cols" in sf.diag:
                        nd = sf.diag["n_design_cols"]
        tst = r.get("tests", {}).get("tost", {})
        sub_path = None
        if r["kind"] == "primary" and mod in test_info:
            sub_path = (OUT_REL / mod / f"submission_{mod}.csv").as_posix()
        trows.append({
            "modification": mod, "arm": arm, "role": r["role"], "n_design_cols": nd,
            "tl2_auroc": g2(r, "tl2", "auc1"), "tl2_delta": g2(r, "tl2", "delta"),
            "tl2_ci_low": g2(r, "tl2", "ci_low"), "tl2_ci_high": g2(r, "tl2", "ci_high"),
            "tl2_ci90_low": g2(r, "tl2", "ci90_low"), "tl2_ci90_high": g2(r, "tl2", "ci90_high"),
            "tl2_p": g2(r, "tl2", "p"), "tl2_p_holm": r.get("tl2_p_holm"), "tl2_label": r.get("tl2_label"),
            "pooled_auroc": g2(r, "pooled", "auc1"), "pooled_delta": g2(r, "pooled", "delta"),
            "pooled_ci_low": g2(r, "pooled", "ci_low"), "pooled_ci_high": g2(r, "pooled", "ci_high"),
            "pooled_ci90_low": g2(r, "pooled", "ci90_low"), "pooled_ci90_high": g2(r, "pooled", "ci90_high"),
            "pooled_p": g2(r, "pooled", "p"), "pooled_p_holm": r.get("pooled_p_holm"),
            "pooled_label": r.get("pooled_label"),
            **{f"p_tost_{lens}_d{tag}": (tst.get(f"{lens}_d{d:g}") or {}).get("p_tost")
               for lens in ("tl2", "pooled") for d, tag in zip(margins, ("0005", "001"))},
            **{f"tost_{lens}_d{tag}": (tst.get(f"{lens}_d{d:g}") or {}).get("result")
               for lens in ("tl2", "pooled") for d, tag in zip(margins, ("0005", "001"))},
            "passes_stack_hier_rule_descriptive": r["passes_stack_hier_rule_descriptive"],
            "fold1_tl2_delta": ((pf_.get(1) or {}).get("tl2") or {}).get("delta"),
            "fold1_pooled_delta": ((pf_.get(1) or {}).get("pooled") or {}).get("delta"),
            "per_fold_pooled_delta": json.dumps({str(k): (v["pooled"] or {}).get("delta") for k, v in pf_.items()}),
            "per_fold_tl2_delta": json.dumps({str(k): (v["tl2"] or {}).get("delta") for k, v in pf_.items()}),
            "adopted": r["adopted"], "status": r["status"], "pipeline_suspect": suspect,
            "test_spearman_vs_st7": test_info[mod]["spearman_vs_st7"] if sub_path else None,
            "submission": sub_path, "seconds": r["seconds"]})
    cols = ["modification", "arm", "role", "n_design_cols", "tl2_auroc", "tl2_delta", "tl2_ci_low", "tl2_ci_high",
            "tl2_ci90_low", "tl2_ci90_high", "tl2_p", "tl2_p_holm", "tl2_label", "pooled_auroc", "pooled_delta",
            "pooled_ci_low", "pooled_ci_high", "pooled_ci90_low", "pooled_ci90_high", "pooled_p", "pooled_p_holm",
            "pooled_label", "p_tost_tl2_d0005", "tost_tl2_d0005", "p_tost_tl2_d001", "tost_tl2_d001",
            "p_tost_pooled_d0005", "tost_pooled_d0005", "p_tost_pooled_d001", "tost_pooled_d001",
            "passes_stack_hier_rule_descriptive", "fold1_tl2_delta", "fold1_pooled_delta", "per_fold_pooled_delta",
            "per_fold_tl2_delta", "adopted", "status", "pipeline_suspect", "test_spearman_vs_st7", "submission",
            "seconds"]
    table = pd.DataFrame(trows, columns=cols)
    batch = {"holm": holm_res, "pipeline_suspect": suspect, "pipeline_suspect_controls": flagged,
             "adopted": adopted, "batch_candidate": cand,
             "batch_candidate_note": ("selected maximum of delta_TL2 among adopted arms (limitations)" if cand else
                                      "nothing adopted; st7 stays final"),
             "joint_sentences": joint, "parity_P0_P2_ok": parity_ok,
             "skipped": [k for k, r in R.items() if r["status"] == "failed"],
             "labels": {k: {"tl2": r.get("tl2_label"), "pooled": r.get("pooled_label"), "adopted": r["adopted"],
                            "status": r["status"], **({"pooled_note": r["pooled_note"]} if "pooled_note" in r else {})}
                        for k, r in R.items()},
             "labels_note": ("TL2 labels are the primary labels (Holm over the 4 family arms). Pooled labels are "
                             "secondary (pooled): family-wise error controlled per lens only, never findings on their "
                             "own; a pooled helps label without a TL2 helps label carries pooled_note 'pooled-only "
                             "gain (secondary), not adopted' (config selection.labels).")}
    # ---- write everything (one pass)
    written = []
    out_dir = out_root / OUT_REL
    for mod in NAMES:
        d = out_dir / mod
        d.mkdir(parents=True, exist_ok=True)
        key = f"{mod}/{PRIMARY[mod]}"
        tinfo = {"written": False}
        if mod in test_info:
            sha = write_submission(d / f"submission_{mod}.csv", C.test_ids, test_info[mod]["p"])
            tinfo = {"written": True, "path": (OUT_REL / mod / f"submission_{mod}.csv").as_posix(),
                     "submission_sha256": sha, "rows": len(C.test_ids),
                     "spearman_vs_st7": test_info[mod]["spearman_vs_st7"], "quantiles": test_info[mod]["quantiles"]}
            written.append(d / f"submission_{mod}.csv")
        if R[key]["status"] == "ok":
            o = np.full(len(C.y), np.nan)
            o[rows] = expit(C.XF[key][rows])
            save_npy(d / "oof.npy", o)
            written.append(d / "oof.npy")
        arrs = {"rows": rows, "c_lr_rebuilt": C.clr_rebuilt[rows]}
        for key2, r in R.items():
            if r["modification"] == mod and r["status"] == "ok":
                arrs[r["arm"]] = C.XF[key2][rows]
        save_npz(d / "oof_arms.npz", **arrs)
        written.append(d / "oof_arms.npz")
        mine = {k: v for k, v in R.items() if v["modification"] == mod}
        summ = {**base, "modification": mod, "role": ROLE[mod], "chosen": PRIMARY[mod],
                "chosen_auroc": g2(R[key], "pooled", "auc1"),
                "arms": {v["arm"]: {**v, "fits": params.get(k)} for k, v in mine.items() if v["kind"] != "control"},
                "controls": {v["arm"]: {**v, "fits": params.get(k)} for k, v in mine.items() if v["kind"] == "control"},
                "adoption": {"adopted": R[key]["adopted"], "conditions": R[key].get("adoption_conditions"),
                             "rule": "config selection.adoption_rule"},
                "reports": reports[mod], "test": tinfo, "batch": batch, "skipped": batch["skipped"]}
        if mod == "b1_gam":
            summ["shapes"] = shapes   # config b1_gam.shapes: f_j grid, c_lr_linear, median, nonlinearity_index
        save_json(d / "summary.json", summ)
        written.append(d / "summary.json")
    (out_root / TABLE_REL).parent.mkdir(parents=True, exist_ok=True)
    save_text(out_root / TABLE_REL, table.to_csv(index=False, lineterminator="\n"))
    save_text(out_root / RULES_REL, rtab.to_csv(index=False, lineterminator="\n"))
    written += [out_root / TABLE_REL, out_root / RULES_REL]
    return {"written": [p.as_posix() for p in written], "n_arm_rows": len(table), "n_rule_rows": len(rtab),
            "adopted": adopted, "pipeline_suspect": suspect, "batch_candidate": cand,
            "failed": batch["skipped"], "table": table}


# ----------------------------------------------------------------------------- 7. Kaggle step
def kaggle_description(name: str, row: pd.Series) -> str:
    pre = "EXPLORATORY (not eligible for adoption). " if ROLE[name] == "exploratory" else ""
    return (f"{pre}R6 light-mods batch 1: {name}, arm {PRIMARY[name]} ({ROLE[name]}), a modification of st7's "
            f"level-2 combiner. OOF AUROC TL2 {float(row['tl2_auroc']):.5f}, pooled {float(row['pooled_auroc']):.5f}; "
            f"TL2 label {row['tl2_label']}; adoption: {row['adopted']}. Descriptive only, not used for selection.")


def kaggle_main(a, S: dict, cinfo: dict) -> int:
    out_root = Path(a.out_root).resolve()
    if a.smoke or out_root != ROOT.resolve():
        log(f"REFUSED: --kaggle runs only with the default --out-root and without --smoke; exit {EXIT_GUARD}")
        return EXIT_GUARD
    need = [TABLE_REL.as_posix(), RULES_REL.as_posix()] + [(OUT_REL / n / "summary.json").as_posix() for n in NAMES] \
        + [DECISION_REL.as_posix()]
    bad = []
    for rel in need:
        if not (ROOT / rel).is_file():
            bad.append(f"{rel}: missing")
        elif not is_tracked(rel):
            bad.append(f"{rel}: untracked")
        elif porcelain(rel):
            bad.append(f"{rel}: git status --porcelain {porcelain(rel)!r}")
    if bad:
        for b in bad:
            log(f"KAGGLE CHECK: {b}")
        log(f"REFUSED: {len(bad)} required file(s) not committed and clean; nothing uploaded; exit {EXIT_GUARD}")
        return EXIT_GUARD
    tbl = pd.read_csv(ROOT / TABLE_REL)
    dec = json.loads((ROOT / DECISION_REL).read_text(encoding="utf-8"))
    yes = set(tbl.loc[tbl["adopted"].astype(str) == "yes", "modification"])
    if set(dec.get("adopted") or []) != yes:
        log(f"REFUSED: decision.json adopted {dec.get('adopted')} != table adopted=yes {sorted(yes)}; exit {EXIT_GUARD}")
        return EXIT_GUARD
    head = LEDGER.read_text(encoding="utf-8")
    if head.splitlines()[0].split(",") != LEDGER_HEADER or not head.endswith("\n"):
        log(f"REFUSED: {LEDGER} header differs from {LEDGER_HEADER} or no final newline; exit {EXIT_GUARD}")
        return EXIT_GUARD
    plan = []
    for name in NAMES:
        summ = json.loads((ROOT / OUT_REL / name / "summary.json").read_text(encoding="utf-8"))
        if summ.get("smoke"):
            log(f"REFUSED: {name} summary.json comes from a smoke run; exit {EXIT_GUARD}")
            return EXIT_GUARD
        row = tbl[(tbl["modification"] == name) & (tbl["arm"] == PRIMARY[name])]
        if len(row) != 1:
            log(f"REFUSED: {name}: {len(row)} primary rows in {TABLE_REL}; exit {EXIT_GUARD}")
            return EXIT_GUARD
        row = row.iloc[0]
        if row["status"] != "ok" or not (summ.get("test") or {}).get("written"):
            log(f"kaggle {name}: arm failed / no submission; skipped")
            continue
        f = ROOT / OUT_REL / name / f"submission_{name}.csv"
        if not f.is_file() or sha256_file(f) != summ["test"].get("submission_sha256"):
            log(f"REFUSED: {f} missing or its SHA-256 differs from the committed summary; exit {EXIT_GUARD}")
            return EXIT_GUARD
        desc = kaggle_description(name, row)
        ok = (len(desc) <= 480 and desc.endswith("Descriptive only, not used for selection.")
              and (desc.startswith("EXPLORATORY (not eligible for adoption)") == (ROLE[name] == "exploratory")))
        if not ok:
            log(f"REFUSED: description of {name} breaks the config rules ({len(desc)} chars); exit {EXIT_GUARD}")
            return EXIT_GUARD
        cv = float(row["pooled_auroc"])
        key = f"light_b1:{name}@{int(f.stat().st_mtime)}"
        plan.append((name, f, desc, cv, key))
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    for name, f, desc, cv, key in plan:
        log(f"kaggle plan {name}: {f.relative_to(ROOT).as_posix()} key {key} ({len(desc)} chars)"
            + (" [already in state]" if key in state else ""))
        log(f"  description: {desc}")
    if a.dry:
        log("--dry: nothing uploaded, no ledger written")
        return 0
    from scripts.push import kaggle_watch
    for name, f, desc, cv, key in plan:
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        if key in state:
            log(f"kaggle {name}: already submitted ({key})")
            continue
        try:
            row = kaggle_watch.submit(f, desc)
        except Exception as e:  # noqa: BLE001
            log(f"KAGGLE FAILED: {name}: {e}; exit {EXIT_KAGGLE}")
            return EXIT_KAGGLE
        ref = str(row.get("ref"))
        rel = f.relative_to(ROOT).as_posix()
        txt = LEDGER.read_text(encoding="utf-8")
        if f"Kaggle ref {ref};" not in txt:
            model = f"light_b1_{name}" + (" (exploratory)" if ROLE[name] == "exploratory" else "")
            with open(LEDGER, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([
                    model, "revision", f"{cv:.6f}", row.get("publicScore"), row.get("privateScore"),
                    f"Kaggle CLI late submission {row.get('date')} UTC (user-approved {S['approval_date']}: "
                    f"'{S['approval_quote']}'; uploaded after the R6 decision commit per configs/light_mods_b1.yaml); "
                    "scores read back via kaggle competitions submissions",
                    f"File {rel}; Kaggle ref {ref}; {desc.rstrip('.')}. Descriptive only: leaderboard not used for "
                    "model selection."])
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        state[key] = {"file": str(f), "public": row.get("publicScore"), "private": row.get("privateScore"),
                      "ref": row.get("ref"), "cv": cv}
        tmp = _tmp(STATE)
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        _replace(tmp, STATE)
        log(f"kaggle {name}: public {row.get('publicScore')} private {row.get('privateScore')} ref {ref}")
    return 0


# ----------------------------------------------------------------------------- 8. main
def smoke_rows(C: Ctx, frac: float) -> np.ndarray:
    rng = np.random.default_rng(SMOKE_SEED)
    sel = []
    for k in range(1, 6):
        for c in (0, 1):
            idx = np.flatnonzero((C.fold == k) & (C.y == c))
            sel.append(rng.choice(idx, int(round(frac * len(idx))), replace=False))
    return np.sort(np.concatenate(sel))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT), help="root of every output path (default: the repository)")
    ap.add_argument("--smoke", action="store_true", help="code-path check on a row fraction; --out-root outside the "
                                                         "repository; never a reported result")
    ap.add_argument("--smoke-frac", type=float, default=0.05, help="smoke row fraction (default 0.05)")
    ap.add_argument("--smoke-ceiling-s", type=float, default=None,
                    help="smoke only: a shorter wall-clock ceiling, to exercise the stop path")
    ap.add_argument("--kaggle", action="store_true", help="the separate Kaggle step (config kaggle)")
    ap.add_argument("--dry", action="store_true", help="with --kaggle: run every check, print the plan, upload nothing")
    a = ap.parse_args(argv)
    code = code_hashes()
    prov = code_provenance(code)
    log(f"code: {CODE_FILES[0]} sha256 {(code[CODE_FILES[0]] or '?')[:16]}..., tracked "
        f"{prov[CODE_FILES[0]]['tracked']}, git status {prov[CODE_FILES[0]]['git_status_porcelain']!r}")
    cfg, cinfo = config_guard()
    log(f"config {CONFIG_REL}: sha256 {cinfo['sha256'][:16]}..., blob {cinfo['git_blob_hash_object'][:12]}, "
        f"last commit {cinfo['last_commit'][:70]}; amendments {len(cinfo['amendments_at_run'])}")
    S = read_settings(cfg)
    log(f"settings: parsed from the config and matched with the code; ceiling {S['ceiling_min']} min, gate "
        f"{S['gate_mult']} x F1 + {S['gate_add_min']} min")
    if a.kaggle:
        return kaggle_main(a, S, cinfo)
    if a.dry:
        log(f"REFUSED: --dry only applies to --kaggle; exit {EXIT_GUARD}")
        return EXIT_GUARD
    out_root = Path(a.out_root).resolve()
    in_repo = out_root == ROOT.resolve() or ROOT.resolve() in out_root.parents
    if a.smoke and in_repo:
        log(f"REFUSED: --smoke needs --out-root outside the repository; exit {EXIT_GUARD}")
        return EXIT_GUARD
    if not a.smoke and out_root != ROOT.resolve():
        log(f"REFUSED: the batch run writes into the repository (default --out-root only); exit {EXIT_GUARD}")
        return EXIT_GUARD
    if a.smoke_ceiling_s is not None and not a.smoke:
        log(f"REFUSED: --smoke-ceiling-s needs --smoke; exit {EXIT_GUARD}")
        return EXIT_GUARD
    if a.smoke and not (0.0 < a.smoke_frac < 0.5):
        log(f"REFUSED: --smoke-frac must lie in (0, 0.5); exit {EXIT_GUARD}")
        return EXIT_GUARD
    OUT = out_root / OUT_REL
    stamp = START_UTC.strftime("%Y%m%dT%H%M%SZ")
    run_log_name = f"run_log_{stamp}.json"
    got, replaced = acquire_lock(OUT, run_log_name)
    if not got:
        return EXIT_GUARD
    existing = [p for p in run_guard_paths(out_root) if p.exists()]
    if existing:
        log("RUN GUARD: output(s) exist: " + ", ".join(p.as_posix() for p in existing)
            + f"; a re-run needs an amendment; exit {EXIT_GUARD}")
        return EXIT_GUARD
    n2 = n2_processes()
    if n2 and not a.smoke:
        log(f"REFUSED: the R6 N2 run is still running ({n2}); batch 1 starts only after it has ended "
            f"(config common.resources); exit {EXIT_GUARD}")
        return EXIT_GUARD
    limit_s = float(a.smoke_ceiling_s) if a.smoke_ceiling_s is not None else S["ceiling_min"] * 60.0
    RL = RunLog(OUT / run_log_name, {
        "phase": "R6 light mods batch 1", "script": "scripts/revision/light_mods_b1.py",
        "mode": "smoke" if a.smoke else "batch", "smoke_frac": a.smoke_frac if a.smoke else None,
        "started_utc": START_UTC.strftime("%Y-%m-%dT%H:%M:%SZ"), "pid": os.getpid(), "argv": sys.argv[1:],
        "out_root": out_root.as_posix(), "config": cinfo, "settings": S, "versions": versions(),
        "code_sha256": code, "code_provenance": prov, "git_commit": git("rev-parse", "HEAD").strip(),
        "replaced_stale_lock": replaced or None,
        "ceiling": {"limit_s": limit_s, "counted_from": "process start (psutil create_time)",
                    "process_created_utc": (None if PROC_CREATE_TIME is None else
                                            datetime.fromtimestamp(PROC_CREATE_TIME, timezone.utc)
                                            .strftime("%Y-%m-%dT%H:%M:%S.%fZ")),
                    "process_start_to_module_clock_s": round(PROC_START_OFFSET_S, 3),
                    "elapsed_s_in_events": "seconds since process creation",
                    "approved": "user 2026-12-27, '90 min (Recommended)'",
                    "smoke_override": a.smoke_ceiling_s},
        "start_condition": {"r6_n2_python_processes": n2,
                            "enforced": not a.smoke, "rule": "batch 1 starts only after the R6 N2 run has ended"},
        "blinding": "until blinding_released_utc only parity P0-P3, per-fit seconds, n_iter/convergence, RSS and the "
                    "gate projection are written (config common.outcome_blinding)"})
    C = Ctx()
    C.out_root, C.smoke = out_root, a.smoke
    try:
        log(f"run log {RL.path}")
        if replaced:
            log(f"replaced stale lock(s) recorded in the run log header: "
                f"{[r['lock_contents'].get('run_log') for r in replaced]}")
        start_watchdog(RL, limit_s, "smoke override" if a.smoke_ceiling_s is not None else f"{S['ceiling_min']} min")
        RL.event("start", ceiling_s=limit_s, smoke=a.smoke)
        t = time.perf_counter()
        load_inputs(S, C)
        RL.event("inputs_loaded", seconds=round(time.perf_counter() - t, 2), read_seconds=C.read_seconds, **mem())
        checks = p0_checks(S, C)
        p0_ok = all(c["ok"] for c in checks)
        RL.event("P0", ok=p0_ok, checks=checks, quiet=True)
        log(f"P0: {'ok' if p0_ok else 'FAILED'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
        if not p0_ok:
            for c in checks:
                if not c["ok"]:
                    log(f"P0 FAILED: {c}")
            RL.stop("stopped", "P0 input check failed", EXIT_STOP)
            return EXIT_STOP
        par = rebuild_clr(S, C)
        C.parity = {"P0": {"ok": p0_ok, "checks": checks}, **par}
        C.parity_ok = p0_ok and par["P1"]["ok"] and par["P2"]["ok"]
        RL.event("c_lr_rebuild", P1=par["P1"], P2=par["P2"], P3=par["P3"], lbfgs_n_iter=par["lbfgs_n_iter"],
                 seconds=par["seconds"], quiet=True)
        log(f"P1: max|diff| {par['P1']['max_abs_diff_logit']:.3e} (tol {S['p1_tol']:g}), rebuilt pooled AUROC "
            f"{par['P1']['rebuilt_pooled_auroc']:.16f} vs {S['st7_auroc']}; P2: {par['P2']['max_abs_diff_prob']:.3e} "
            f"(tol {S['p2_tol']:g}); P3 per fold max {max(par['P3']['per_fold_coef_raw_max_abs_diff'].values()):.2e}, "
            f"all rows {par['P3']['all_rows_coef_raw_max_abs_diff']:.2e}")
        RL.set(parity=C.parity)
        if not C.parity_ok:
            RL.stop("stopped", "parity P1/P2 failed", EXIT_STOP)
            return EXIT_STOP
        t = time.perf_counter()
        build_rules(S, C)
        build_seedsd(S, C)
        build_other_inputs(S, C)
        C.read_seconds.update(C.rules_build["read_seconds"])
        RL.event("one_time_inputs", seconds=round(time.perf_counter() - t, 2),
                 raw_table_read_s=C.rules_build["read_seconds"], **mem())
        C.rows = smoke_rows(C, a.smoke_frac) if a.smoke else np.arange(len(C.y))
        if a.smoke:
            RL.event("smoke_rows", n_rows=int(len(C.rows)), n_test=int(len(C.test_ids)), frac=a.smoke_frac,
                     seed=SMOKE_SEED)
        C.units = make_units(S, C)
        gate = run_all_fits(S, C, RL, a.smoke)
        fits_s = {f"{u}|{k}": round(v, 2) for (u, k), v in C.unit_seconds.items()}
        rel = RL.event("blinding_released_utc", n_fits=len(C.unit_seconds), **mem())
        RL.set(blinding_released_utc=rel["utc"])
        base = {"phase": "R6 light mods batch 1", "script": "scripts/revision/light_mods_b1.py",
                "smoke": a.smoke, "smoke_frac": a.smoke_frac if a.smoke else None,
                "smoke_note": ("SMOKE: code-path check on a row fraction; numbers are not results and are never "
                               "reported") if a.smoke else None,
                "config": cinfo, "settings": S, "parity": C.parity, "versions": versions(), "code_sha256": code,
                "code_provenance": prov, "git_commit": RL.doc["git_commit"],
                "run_log": RL.path.relative_to(out_root).as_posix(),
                "blinding_released_utc": rel["utc"], "gate": gate,
                "timing": {"fit_seconds": fits_s, "read_seconds": C.read_seconds,
                           "elapsed_at_release_s": round(since_start(), 1),
                           "elapsed_counted_from": "process creation (psutil create_time)"},
                "n_rows": int(len(C.rows)), "n_pos": int(C.y[C.rows].sum()),
                "n_tl2": int(C.tl2[C.rows].sum()), "n_interpretations": len(INTERP),
                "deviations_or_interpretations": INTERP}
        t = time.perf_counter()
        res = release_and_report(S, C, RL, base)
        RL.event("outputs_written", seconds=round(time.perf_counter() - t, 2), files=res["written"],
                 n_arm_rows=res["n_arm_rows"], n_rule_rows=res["n_rule_rows"], **mem())
        if not a.smoke:
            log(f"adopted: {res['adopted']}; pipeline suspect: {res['pipeline_suspect']}; failed: {res['failed']}")
            tb = res["table"]
            for _, r in tb.iterrows():
                log(f"  {r['modification']}/{r['arm']}: TL2 {r['tl2_label']}, pooled {r['pooled_label']}, "
                    f"adopted {r['adopted']}, status {r['status']}")
        else:
            log(f"smoke: {len(res['written'])} files written under {out_root.as_posix()}; failed arms: "
                f"{len(res['failed'])}; outcome values are not printed in smoke mode")
        RL.set(status="done", finished_utc=utc_now(), peak_memory=mem())
        RL.event("done", total_s=round(since_start(), 1))
        return 0
    except SystemExit:
        raise   # gate stop: RL.stop was written before sys.exit
    except Exception as e:  # noqa: BLE001
        RL.stop("crashed", f"{type(e).__name__}: {e}", EXIT_CRASH, trace=traceback.format_exc()[-3000:])
        traceback.print_exc()
        return EXIT_CRASH
    except BaseException as e:  # noqa: BLE001  (KeyboardInterrupt and other non-Exception stops)
        RL.stop("interrupted", type(e).__name__, EXIT_INTERRUPT, trace=traceback.format_exc()[-3000:])
        traceback.print_exc()
        return EXIT_INTERRUPT


if __name__ == "__main__":
    sys.exit(main())
