"""R6 N2: distil st7 into one model. LightGBM and EBM students on st7's c_lr logit (soft labels), each with its
hard-label control, a fold-1 proxy leak calibration, the pre-specified tests and the Kaggle step.

The binding pre-specification is configs/st7_distill.yaml (committed in 100385a before any N2 run). Every setting is
read from it: lists and scalars via YAML, numbers inside the prose via regular expressions that must match (else
exit 2). Settings the config calls "unchanged" or "defaults" are compared with the code they name
(TunedLightGBMClassifier, ExplainableBoostingClassifier, stack_multi.C_FIXED, the f5_v3 / s_y_ll2 run files); a
mismatch exits 2 before any data is read. Helper code the config cites is imported, never edited:
scripts.push.stack_multi (LogitLR, crossfit, load_nn_member, logit), scripts.push.run_push.block_matrices,
scripts.push.kaggle_watch.submit, src.traditional_models.TunedLightGBMClassifier (parameters; _booster for the
proxy teachers), src.metrics (calculate_metrics, delong_test, _delong_components), src.folds,
scripts.findings.s4_ebm.top_k_by_gain.

Order (config fold1_screen.order)
  S0  config guard (exit 2 if configs/st7_distill.yaml is untracked or listed by `git status --porcelain`),
      settings, alignment checks (any failure: gate.json, exit 3, before the first fit), teacher combiner refit
      (design e1, 20 c_lr fits) and its check (failure: gate.json, exit 3);
  S1-S3 fold 1 of L_hard (parity check; failure: gate.json, exit 3), L_soft, E_hard, E_soft;
  S4  leak calibration on outer fold 1 (8 proxy teachers, 4 students);
  gate  stop (gate.json, exit 3) if a check failed or elapsed + 4 x (fold-1 seconds of the four arms) > 120 min;
        never conditions on fold-1 AUROCs; --accept-gate (the user's go-ahead after a time stop) skips only the
        time criterion;
  folds 2-5 of the four arms; then oof_{arm}.npy / test_{arm}.npy;
  S5  analysis: metrics (raw and cross-fitted Platt Brier), paired DeLong contrasts, Holm m = 4 on TL2, TOST,
      leak-adjusted D - L (c'Sc), leak-adjusted H2 / H4, survival shares with Fieller CIs, reading-rule labels,
      EBM lists and the deployable-EBM shape figure; summary.json, tables/st7_distill.csv;
  Kaggle  results/revision/r6_n2/submission_n2_{lgbm,ebm}_student.csv via kaggle_watch.submit (unchanged), one
      7-column row each in tables/kaggle_submissions.csv, key distil:<name>@<mtime> in
      results/push/kaggle_submitted.json; only with the default --out-root, never with --smoke or --no-submit.

Exit codes: 0 done; 2 config guard / settings / CLI refusal / config version mismatch on resume; 3 stopped by a
check or the fold-1 gate (gate.json, "ask the user"); 4 Kaggle step failed (all other outputs written; a rerun
resumes, kaggle_watch.submit adopts a COMPLETE upload with the same file name and description instead of uploading
again; an upload still being scored is not adopted, so after "scoring timed out" rerun only once Kaggle shows it
COMPLETE; the queue does not retry that case).

Resumable per fit: a fit writes its predictions (parts/<fit>.npz, leak_c/<fit>.npz), its model (models/) and, last,
its record (parts/<fit>.json), each as tmp file + os.replace; a fit whose record exists is skipped.
Code provenance: the SHA-256 of this script, the queue and the imported helper files (CODE_FILES) go to summary.json
(code), to every fit record, to parts/teacher_e1_info.json and to gate.json; on resume, fits (and the teacher / gate)
recorded under other code are listed in summary.json code.from_other_code (mixed versions disclosed, not refused).
Config provenance: the config version (SHA-256 of configs/st7_distill.yaml and its git blob id) goes to every fit
record, parts/teacher_e1_info.json, parts/ebm_select_fold<k>.json and gate.json. Before any data is read, a resume
compares the reusable fits, the teacher and a passed fold-1 gate with the current config ("CONFIG VERSION" log lines);
any mismatch refuses (exit 2) unless --reuse-other-config is given (only when the committed amendment states that the
earlier fits are kept); reused ones are then listed in summary.json config.from_other_config (config.mixed_versions).
Single run per output directory: results/revision/r6_n2/run.lock (PID + process start time, created with
O_CREAT | O_EXCL) refuses a second concurrent run (exit 2); a lock whose process is gone is replaced.

Full run (queue results/push/queue_n2.sh, after R2; threads env unset, LightGBM n_jobs 16, EBM n_jobs 8):
  .venv/Scripts/python.exe -X faulthandler scripts/revision/r6_n2_distill.py >> results/revision_r6_n2.log 2>&1
Smoke (never the reported result; --out-root outside the repository; never submits, never writes the ledgers):
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/Scripts/python.exe \\
    scripts/revision/r6_n2_distill.py --smoke --out-root <scratch dir>
  stratified 2 % row sample (seed 42; test: 2 % random rows, seed 42), tiny LightGBM / EBM / proxy budgets,
  LightGBM n_jobs <= 2, EBM n_jobs 1 (in process), teacher / parity / time checks reported but not enforced.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG_REL = "configs/st7_distill.yaml"
OUT_REL = Path("results/revision/r6_n2")
TABLE_REL = Path("tables/st7_distill.csv")
LEDGER = ROOT / "tables" / "kaggle_submissions.csv"
STATE = ROOT / "results" / "push" / "kaggle_submitted.json"
PUSH = ROOT / "results" / "push"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
ARMS = ("L_hard", "L_soft", "E_hard", "E_soft")
EXIT_GUARD, EXIT_GATE, EXIT_KAGGLE = 2, 3, 4
SMOKE_FRAC = 0.02
SMOKE_BUDGET = {"max_estimators": 40, "patience": 10, "ebm_max_rounds": 60, "leak_trees": 20}
Z975 = 1.959963984540054

warnings.filterwarnings("ignore", message="Missing values detected")
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

CODE_FILES = ("scripts/revision/r6_n2_distill.py", "results/push/queue_n2.sh", "scripts/push/kaggle_watch.py",
              "scripts/push/stack_multi.py", "scripts/push/run_push.py", "src/traditional_models.py", "src/metrics.py",
              "src/folds.py", "scripts/findings/s4_ebm.py")
CODE: dict[str, str | None] = {}   # rel path -> sha256 of the bytes on disk at start (filled in main)
CONFIG: dict[str, str] = {}   # config version: sha256 and git_blob_hash_object of CONFIG_REL (filled in main)
NO_CONFIG_VERSION = "<no config version recorded>"

T0 = time.perf_counter()
TIMINGS: dict[str, float] = {}
SKIPPED_FIT_SECONDS = [0.0]
SKIPPED_FITS: list[str] = []   # fits reused (skipped) in this process, in order
INTERP: list[str] = []   # deviations_or_interpretations (fixed texts, written to summary.json)


# ----------------------------------------------------------------------------- small helpers
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} {time.perf_counter() - T0:8.1f}s] {msg}", flush=True)


class Timer:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        log(f"{self.name}: start")
        return self

    def __exit__(self, *exc):
        TIMINGS[self.name] = round(TIMINGS.get(self.name, 0.0) + time.perf_counter() - self.t, 1)
        log(f"{self.name}: done ({time.perf_counter() - self.t:.1f}s)")
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def code_hashes() -> dict:
    """SHA-256 of each CODE_FILES entry as it is on disk now (None if the file is missing)."""
    return {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in CODE_FILES}


def code_provenance() -> dict:
    """Per CODE_FILES entry: sha256 at start, tracked flag and git status (summary.json code.files)."""
    out = {}
    for rel in CODE_FILES:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel], cwd=ROOT,
                                 capture_output=True, text=True).returncode == 0
        ignored = subprocess.run(["git", "check-ignore", "-q", "--", rel], cwd=ROOT,
                                 capture_output=True, text=True).returncode == 0
        out[rel] = {"sha256": CODE.get(rel), "tracked": tracked, "gitignored": ignored,
                    "git_status_porcelain": git("status", "--porcelain", "--", rel).strip() if not ignored else None}
    return out


def code_diff(recorded) -> list[str] | None:
    """CODE_FILES entries whose recorded sha256 differs from the current one; None if nothing differs. A record
    without code hashes (written before they were recorded) gives ['<no code hashes recorded>']."""
    if not isinstance(recorded, dict) or not recorded:
        return ["<no code hashes recorded>"]
    diff = [rel for rel in CODE_FILES if recorded.get(rel) != CODE.get(rel)]
    return diff or None


def config_diff(recorded):
    """None if `recorded` (a config_version dict) equals the current CONFIG (sha256 and git blob id); otherwise the
    recorded version, or NO_CONFIG_VERSION if none was recorded."""
    if not isinstance(recorded, dict) or not recorded:
        return NO_CONFIG_VERSION
    if all(recorded.get(k) == CONFIG.get(k) for k in ("sha256", "git_blob_hash_object")):
        return None
    return {"sha256": recorded.get("sha256"), "git_blob_hash_object": recorded.get("git_blob_hash_object")}


def short_cfg(v) -> str:
    if isinstance(v, str):
        return v
    return f"sha256 {str(v.get('sha256'))[:12]}, blob {str(v.get('git_blob_hash_object'))[:12]}"


def other_config_versions(OUT: Path) -> dict:
    """Reusable artifacts in OUT recorded under a config version other than the current one: every fit record
    (parts/*.json), the teacher (teacher_e1.npz + parts/teacher_e1_info.json) and a passed fold-1 gate (gate.json);
    {name: recorded version or NO_CONFIG_VERSION}. A stopped gate is not reused, so it is not listed."""
    out = {}
    tinfo = OUT / "parts" / "teacher_e1_info.json"
    if tinfo.exists() and (OUT / "teacher_e1.npz").exists():
        d = config_diff(json.loads(tinfo.read_text(encoding="utf-8")).get("config_version"))
        if d:
            out["teacher_e1"] = d
    if (OUT / "gate.json").exists():
        g = json.loads((OUT / "gate.json").read_text(encoding="utf-8"))
        if g.get("decision") == "passed" and g.get("stage") == "fold-1 gate":
            d = config_diff(g.get("config_version"))
            if d:
                out["gate"] = d
    for p in sorted((OUT / "parts").glob("*.json")):
        if p.name.startswith(("teacher_", "ebm_select", "s0_")):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        d = config_diff(r.get("config_version"))
        if d:
            out[r.get("fit", p.stem)] = d
    return out


LOCK: list = [None]   # path of the run lock this process holds


def acquire_lock(OUT: Path) -> bool:
    """One run per output directory: OUT/run.lock created with O_CREAT | O_EXCL, holding PID and process start
    time. An existing lock whose process (same PID and start time) is alive refuses; otherwise it is stale and is
    replaced. Released at exit (atexit) only by its holder."""
    import atexit
    import psutil
    lock = OUT / "run.lock"
    me = {"pid": os.getpid(), "create_time": psutil.Process().create_time(),
          "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": sys.argv[1:]}
    for _ in range(3):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            old = None
            for _wait in range(2):
                try:
                    old = json.loads(lock.read_text(encoding="utf-8"))
                    break
                except FileNotFoundError:
                    old = {}
                    break
                except (ValueError, OSError):
                    time.sleep(2.0)   # the holder may be writing it right now
            alive = False
            if isinstance(old, dict) and old.get("pid") is not None:
                try:
                    p = psutil.Process(int(old["pid"]))
                    alive = abs(p.create_time() - float(old.get("create_time", 0.0))) < 1.0
                except (psutil.Error, ValueError, TypeError):
                    alive = False
            if alive:
                log(f"REFUSED: another N2 run holds {lock} (PID {old.get('pid')}, started {old.get('started_at')}, "
                    f"argv {old.get('argv')}); exit {EXIT_GUARD}")
                return False
            log(f"run lock {lock}: stale (PID {(old or {}).get('pid')} not running), replaced")
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(me))
        LOCK[0] = lock
        atexit.register(release_lock)
        return True
    log(f"REFUSED: could not take {lock}; exit {EXIT_GUARD}")
    return False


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


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [jsonable(v) for v in sorted(x)]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, Path):
        return x.as_posix()
    return x


def _tmp(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f"{path.name}.tmp{os.getpid()}")


def save_text(path: Path, text: str) -> None:
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def save_json(path: Path, obj) -> None:
    save_text(path, json.dumps(jsonable(obj), indent=1, allow_nan=False) + "\n")


def save_npy(path: Path, arr) -> None:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(arr))
    os.replace(tmp, path)


def save_npz(path: Path, **arrs) -> None:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrs)
    os.replace(tmp, path)


def save_joblib(path: Path, obj) -> None:
    import joblib
    tmp = _tmp(path)
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def mem() -> dict:
    try:
        import psutil
        p = psutil.Process()
        mi = p.memory_info()
        ch_rss = ch_peak = 0
        for c in p.children(recursive=True):
            try:
                cm = c.memory_info()
                ch_rss += cm.rss
                ch_peak += getattr(cm, "peak_wset", cm.rss)
            except Exception:  # noqa: BLE001
                pass
        return {"rss_gb": round(mi.rss / 2**30, 3),
                "peak_rss_gb": round(getattr(mi, "peak_wset", mi.rss) / 2**30, 3),
                "children_rss_gb": round(ch_rss / 2**30, 3), "children_peak_rss_gb": round(ch_peak / 2**30, 3)}
    except Exception as e:  # noqa: BLE001
        return {"rss_error": str(e)}


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def expit(z):
    from scipy.special import expit as _e
    return _e(np.asarray(z, dtype=np.float64))


# ----------------------------------------------------------------------------- 1. config guard + settings
def config_guard() -> tuple[dict, str, dict]:
    """Exit 2 (before any data is read) if the config is missing, untracked or modified."""
    path = ROOT / CONFIG_REL
    if not path.is_file():
        log(f"CONFIG GUARD: {CONFIG_REL} not found; exit 2")
        sys.exit(EXIT_GUARD)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", CONFIG_REL], cwd=ROOT,
                             capture_output=True, text=True).returncode == 0
    porcelain = git("status", "--porcelain", "--", CONFIG_REL).strip()
    if not tracked or porcelain:
        log(f"CONFIG GUARD: {CONFIG_REL} tracked={tracked}, git status --porcelain={porcelain!r}; exit 2")
        sys.exit(EXIT_GUARD)
    import yaml
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    cfg = yaml.safe_load(text)
    head = subprocess.run(["git", "show", f"HEAD:{CONFIG_REL}"], cwd=ROOT, capture_output=True).stdout
    info = {"config": CONFIG_REL, "tracked": tracked, "git_status_porcelain": porcelain,
            "sha256": hashlib.sha256(raw).hexdigest(), "sha256_git_head_bytes": hashlib.sha256(head).hexdigest(),
            "working_copy_equals_git_head": raw == head,
            "git_blob_hash_object": git("hash-object", CONFIG_REL).strip(),
            "git_blob_index": git("ls-files", "-s", CONFIG_REL).split()[1],
            "last_commit": git("log", "-1", "--format=%H %s", "--", CONFIG_REL).strip(),
            "created": cfg.get("created"), "amendments_at_run": cfg.get("amendments") or []}
    return cfg, text, info


def _flat(v) -> str:
    return " ".join(str(v).split())


def read_settings(cfg: dict, text: str) -> dict:
    def g(pat, s, what, conv=float):
        m = re.search(pat, s)
        if not m:
            log(f"SETTINGS: cannot read {what} from the config (pattern {pat!r}); exit 2")
            sys.exit(EXIT_GUARD)
        vals = [x if conv is str else conv(x.replace(",", "")) for x in m.groups()]
        return vals[0] if len(vals) == 1 else vals

    inp, st = cfg["inputs"], cfg["students"]
    lg, eb = st["lgbm"], st["ebm"]
    refs = _flat(inp["references"])
    chk = _flat(" | ".join(inp["alignment_checks"]))
    S: dict = {"meta": _flat(inp["meta"]), "tl2_path": _flat(inp["tl2"])}
    S["teacher_path"], S["teacher_key"] = g(r"^(\S+\.npz), key (\w+)", _flat(inp["teacher"]), "teacher", str)
    S["blocks"] = [b.strip() for b in g(r"^((?:\w+ \+ )+\w+) via", _flat(inp["student_matrix"]),
                                        "student blocks", str).split("+")]
    S["ref_st7"] = g(r"pooled (0\.\d+)", refs, "st7 pooled reference")
    S["ref_st7_tl2"] = g(r"TL2 (0\.\d+)", refs, "st7 TL2 reference")
    S["u1_path"] = g(r"u1_bag3 of (\S+\.csv)", refs, "U1 path", str)
    S["ref_u1"] = g(r"by SK_ID_CURR: (0\.\d+)", refs, "U1 reference")
    S["f5_dir"] = g(r"f5_v3 = (runs/\w+)/fold\{k\}_seed42_valid\.npy", refs, "f5_v3 dir", str)
    S["ref_f5"] = g(r"_valid\.npy: (0\.\d+)", refs, "f5_v3 reference")
    S["tl2_n"] = g(r"tl2\.sum\(\) == (\d+)", chk, "TL2 size", int)
    S["auc_tol"] = g(r"\(\|diff\| < ([0-9.e-]+)\)", chk, "reference AUROC tolerance")
    S["crossfit_tol"] = g(r"max \|diff\| <= ([0-9.e-]+)", chk, "c_lr cross-fit tolerance")
    S["n_cols"] = g(r"per fold: ([\d,]+) columns", chk, "column count", int)
    S["n_test"] = g(r"([\d,]+) test rows in test_ids order", chk, "test rows", int)
    S["teacher_C"] = g(r"C = ([\d.]+)", _flat(cfg["teacher"]["signal"]), "teacher C")
    S["teacher_tol"] = g(r"AUROC\(y, c_lr\)\| > (0\.\d+) on fold k", _flat(cfg["teacher"]["check"]),
                         "teacher check tolerance")
    S["seed"] = g(r"^(\d+) everywhere", _flat(cfg["fold_protocol"]["seed"]), "seed", int)
    learner = _flat(lg["learner"])
    S["lgbm"] = {}
    for key, conv in (("learning_rate", float), ("num_leaves", int), ("colsample_bytree", float),
                      ("subsample", float), ("subsample_freq", int), ("min_child_samples", int),
                      ("reg_lambda", float), ("max_estimators", int), ("patience", int),
                      ("inner_holdout", float)):
        S["lgbm"][key] = g(rf"\b{key} ([\d.]+)", learner, f"lgbm {key}", conv)
    S["lgbm_objective"] = g(r'objective "(\w+)"', learner, "lgbm objective", str)
    S["lgbm_n_jobs"] = int(lg["n_jobs"])
    S["lgbm_targets"] = dict(lg["targets"])
    par = _flat(lg["parity_check"])
    S["parity_auc"], S["parity_tol"] = g(r"\|AUROC\(L_hard\) - (0\.\d+)\| <= (0\.\d+)", par, "parity AUROC")
    S["parity_spearman"] = g(r"\) >= (0\.\d+)", par, "parity Spearman")
    S["parity_trees"] = g(r"\(([\d,]+) at fold 1\)", par, "parity trees", int)
    S["ebm_K"] = g(r"K = (\d+) per fold", _flat(eb["features"]), "EBM K", int)
    es = _flat(eb["settings"])
    S["ebm_interactions"], S["ebm_outer_bags"] = g(r"interactions (\d+), outer_bags (\d+)", es, "EBM bags", int)
    S["ebm_random_state"], S["ebm_n_jobs"] = g(r"random_state (\d+); n_jobs (\d+)", es, "EBM seed/n_jobs", int)
    S["ebm_version"] = g(r"else ([\d.]+) defaults", es, "EBM version", str)
    d = g(r"max_bins (\d+), max_interaction_bins (\d+), learning_rate ([\d.]+), smoothing_rounds (\d+), "
          r"max_rounds (\d+), early_stopping_rounds (\d+), min_samples_leaf (\d+), max_leaves (\d+), "
          r"missing \"(\w+)\"", es, "EBM defaults", str)
    S["ebm_defaults"] = {"max_bins": int(d[0]), "max_interaction_bins": int(d[1]), "learning_rate": float(d[2]),
                         "smoothing_rounds": int(d[3]), "max_rounds": int(d[4]),
                         "early_stopping_rounds": int(d[5]), "min_samples_leaf": int(d[6]),
                         "max_leaves": int(d[7]), "missing": d[8]}
    S["ebm_objective"] = g(r"ExplainableBoostingClassifier \((\w+)\)", _flat(eb["learner"]), "EBM objective", str)
    S["bag_test_size"], S["bag_seed"] = g(r"test_size ([\d.]+), stratify y, random_state (\d+) \+ b",
                                          _flat(eb["bags"]), "EBM bags")
    S["bag_seed"] = int(S["bag_seed"])
    S["ebm_targets"] = dict(eb["targets"])
    leak = _flat(cfg["leakage"]["controls"]["leak_calibration"])
    mm = g(r"m\(2\) = (\d), m\(3\) = (\d), m\(4\) = (\d), m\(5\) = (\d)", leak, "leak m(j)", int)
    S["leak_m"] = {2: mm[0], 3: mm[1], 4: mm[2], 5: mm[3]}
    S["leak_lr"], S["leak_trees"] = g(r"lr ([\d.]+)\), fixed (\d+) trees", leak, "proxy teacher")
    S["leak_trees"] = int(S["leak_trees"])
    S["leak_teacher_dir"] = g(r"\((runs/\w+)/metrics\.csv, fold 1\)", leak, "proxy teacher run", str)
    ev = cfg["evaluation"]
    S["platt_C"] = g(r"LogisticRegression\(C ([0-9.e+-]+)\)", _flat(ev["metrics"]), "Platt C")
    tested = _flat(ev["tested"])
    S["holm_m"] = g(r"Holm family of (\d+)", tested, "Holm m", int)
    S["alpha"] = g(r"alpha ([\d.]+)\)", tested, "alpha")
    S["tost_delta"] = g(r"TOST at delta ([\d.]+)", tested, "TOST delta")
    S["tost_config"] = g(r"\((configs/\S+\.yaml)\)", tested, "TOST config", str)
    S["gate_mult"], S["gate_min"] = g(r"elapsed \+ (\d+) x \(fold-1 seconds of the four arms\) > (\d+) min",
                                      _flat(cfg["fold1_screen"]["gate"]), "gate")
    kd = _flat(cfg["outputs"]["kaggle_description"])
    S["kaggle_template"] = g(r'^"(.+?selection\.)"', kd, "Kaggle description", str)
    S["kaggle_max_chars"] = g(r"<= (\d+) characters", kd, "description length", int)
    kr = g(r"st7 (0\.\d+) / (0\.\d+), f5_v3 (0\.\d+) / (0\.\d+), U1 bag3 (0\.\d+) / (0\.\d+)",
           _flat(cfg["outputs"]["kaggle_references"]), "Kaggle references")
    S["kaggle_refs"] = {"st7": kr[0:2], "f5_v3": kr[2:4], "U1": kr[4:6]}
    S["approval_date"], S["approval_quote"] = g(r'user approval (\d{4}-\d{2}-\d{2}): "([^"]+)"',
                                                _flat(cfg["status"]), "user approval", str)
    # package versions: the config lists them in the comment of its `python:` line, which YAML drops, so they are
    # read from the raw text (recorded against the environment, not enforced)
    pyline = g(r"(?m)^python:[^\n#]*#([^\n]*)$", text, "python line package versions", str)
    S["python_exe"] = str(cfg["python"])
    S["env_ref_versions"] = {pkg: g(rf"\b{pat} ([\d.]+)", pyline, f"{pkg} version (python line)", str)
                             for pkg, pat in (("lightgbm", "lightgbm"), ("scikit-learn", "sklearn"),
                                              ("interpret", "interpret"), ("pyarrow", "pyarrow"))}
    return S


def settings_vs_code(S: dict) -> list[dict]:
    """Config values that must equal the code / files they cite (enforced) or the environment (recorded)."""
    import interpret
    import lightgbm
    import pyarrow
    import sklearn
    import yaml
    from interpret.glassbox import ExplainableBoostingClassifier
    from scripts.push import stack_multi
    from src.traditional_models import TunedLightGBMClassifier
    rows = []

    def add(name, cfg_val, code_val, enforce=True, tol=None):
        if tol is None:
            ok = cfg_val == code_val
        else:
            ok = abs(float(cfg_val) - float(code_val)) <= tol
        rows.append({"setting": name, "config": cfg_val, "code": code_val, "ok": bool(ok), "enforced": enforce})

    tp = TunedLightGBMClassifier().get_params()
    for key, val in S["lgbm"].items():
        add(f"lgbm.{key} vs TunedLightGBMClassifier", val, tp[key])
    add("seed vs TunedLightGBMClassifier.random_state", S["seed"], tp["random_state"])
    ep = ExplainableBoostingClassifier().get_params()
    for key, val in S["ebm_defaults"].items():
        add(f"ebm.{key} vs ExplainableBoostingClassifier default", val, ep[key])
    add("ebm.objective vs default", S["ebm_objective"], ep["objective"])
    add("ebm.random_state == seed", S["ebm_random_state"], S["seed"])
    add("ebm bag seed base == seed", S["bag_seed"], S["seed"])
    add("teacher C vs stack_multi.C_FIXED", S["teacher_C"], stack_multi.C_FIXED)
    add("lgbm targets", S["lgbm_targets"], {"L_soft": "p_k", "L_hard": "y"})
    add("ebm targets", S["ebm_targets"], {"E_soft": "p_k", "E_hard": "y"})
    add("lgbm objective", S["lgbm_objective"], "cross_entropy")
    f5 = PUSH / S["f5_dir"]
    info = json.loads((f5 / "info.json").read_text(encoding="utf-8"))
    met = pd.read_csv(f5 / "metrics.csv")
    m1 = met[met["fold"] == 1].iloc[0]
    add("student blocks vs f5_v3 info.json args.blocks", S["blocks"], info["args"]["blocks"])
    add("lgbm n_jobs vs f5_v3 info.json args.n_jobs", S["lgbm_n_jobs"], info["args"]["n_jobs"])
    add("lgbm learning_rate vs f5_v3 args.lr", S["lgbm"]["learning_rate"], info["args"]["lr"])
    add("columns vs f5_v3 folds.*.n_features", [S["n_cols"]],
        sorted({int(v["n_features"]) for v in info["folds"].values()}))
    add("parity AUROC vs f5_v3 metrics.csv fold 1 (7 decimals)", S["parity_auc"], float(m1["AUROC"]), tol=5e-8)
    add("parity trees vs f5_v3 metrics.csv fold 1", S["parity_trees"], int(m1["trees"]))
    sy = PUSH / S["leak_teacher_dir"]
    sinfo = json.loads((sy / "info.json").read_text(encoding="utf-8"))
    smet = pd.read_csv(sy / "metrics.csv")
    add("proxy teacher trees vs s_y_ll2 metrics.csv fold 1", S["leak_trees"],
        int(smet[smet["fold"] == 1].iloc[0]["trees"]))
    add("proxy teacher lr vs s_y_ll2 args.lr", S["leak_lr"], sinfo["args"]["lr"])
    add("proxy teacher blocks vs s_y_ll2 args.blocks", S["blocks"], sinfo["args"]["blocks"])
    eq = yaml.safe_load((ROOT / S["tost_config"]).read_text(encoding="utf-8"))
    add(f"TOST delta vs {S['tost_config']} margin.delta_auroc", S["tost_delta"], eq["margin"]["delta_auroc"])
    add(f"alpha vs {S['tost_config']} margin.alpha", S["alpha"], eq["margin"]["alpha"])
    add("interpret version (environment) vs ebm settings 'else <v> defaults'", S["ebm_version"],
        interpret.__version__, enforce=False)
    env_now = {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__,
               "interpret": interpret.__version__, "pyarrow": pyarrow.__version__}
    for pkg, ref in S["env_ref_versions"].items():
        add(f"{pkg} version (environment) vs config python line", ref, env_now[pkg], enforce=False)
    return rows


# ----------------------------------------------------------------------------- 2. inputs + alignment checks
def load_inputs(S: dict) -> dict:
    meta = json.loads((ROOT / S["meta"]).read_text(encoding="utf-8"))
    D = {"meta": meta, "y": np.asarray(meta["y"], dtype=np.int64),
         "train_ids": np.asarray(meta["train_ids"], dtype=np.int64),
         "test_ids": np.asarray(meta["test_ids"], dtype=np.int64),
         "folds": [(np.asarray(f["train"], dtype=np.int64), np.asarray(f["valid"], dtype=np.int64))
                   for f in meta["folds"]]}
    n = len(D["y"])
    fold_all = np.zeros(n, dtype=np.int64)
    for k, (_, va) in enumerate(D["folds"], start=1):
        fold_all[va] = k
    D["fold_all"] = fold_all
    st7 = (ROOT / S["teacher_path"]).parent
    D["st7_summary"] = json.loads((st7 / "summary.json").read_text(encoding="utf-8"))
    comb = np.load(ROOT / S["teacher_path"])
    D["comb_rows"] = comb["rows"]
    D["c_lr"] = np.asarray(comb[S["teacher_key"]], dtype=np.float64)
    D["st7_oof"] = np.load(st7 / "oof.npy")
    t = np.load(ROOT / S["tl2_path"])
    D["tl2_ids"], D["tl2"] = t["ids"], t["tl2"].astype(bool)
    o = pd.read_csv(ROOT / S["u1_path"])
    D["u1"] = pd.Series(o["u1_bag3"].to_numpy(), index=o["SK_ID_CURR"].to_numpy()).reindex(
        D["train_ids"]).to_numpy(dtype=np.float64)
    D["hier"] = json.loads((PUSH / "analysis" / "stack_hier.json").read_text(encoding="utf-8"))
    f5 = PUSH / S["f5_dir"]
    D["f5_oof"] = np.full(n, np.nan)
    for k, (_, va) in enumerate(D["folds"], start=1):
        D["f5_oof"][va] = np.load(f5 / f"fold{k}_seed42_valid.npy")
    return D


def rebuild_members(D: dict) -> tuple[np.ndarray, list[str], list[dict]]:
    """st7's 11 member OOF logits, as stack_multi.build_members does, seeds from summary.json:member_folds."""
    from scripts.push.stack_multi import load_nn_member, logit
    s7, meta, folds = D["st7_summary"], D["meta"], D["folds"]
    cols, names, notes = [], [], []
    for tag in s7["tags"]:
        oof = np.full(len(D["y"]), np.nan)
        for k, (_, va) in enumerate(folds, start=1):
            seeds = s7["member_folds"][tag][str(k)]
            oof[va] = np.mean([np.load(PUSH / "runs" / tag / f"fold{k}_seed{s}_valid.npy") for s in seeds], axis=0)
        notes.append({"member": tag, "seeds_per_fold": s7["member_folds"][tag], "nan_rows": int(np.isnan(oof).sum())})
        cols.append(logit(np.where(np.isnan(oof), 0.5, oof)))
        names.append(tag)
    if s7.get("nn"):
        oof, _, used = load_nn_member(PUSH / "nn", meta, "nn_logit")
        want = {int(k): int(v) for k, v in s7["member_folds"]["nn"].items()}
        notes.append({"member": "nn", "rows_per_fold": used, "expected": want, "match": used == want,
                      "nan_rows": int(np.isnan(oof).sum())})
        cols.append(np.nan_to_num(oof))
        names.append("nn")
    return np.column_stack(cols), names, notes


def fold_shapes(S: dict, D: dict, k: int) -> dict:
    """Header-only shapes of the cached blocks of fold k (np.load mmap) + v2 column count (parquet schema)."""
    import pyarrow.parquet as pq
    tr, va = D["folds"][k - 1]
    out, ncol, ok = {}, 0, True
    for b in S["blocks"]:
        if b == "v2":
            sch = pq.read_schema(PUSH / "features_v2.parquet")
            idx = set(sch.pandas_metadata.get("index_columns", []))
            c = len([x for x in sch.names if x not in idx])
            out[b] = {"columns": c}
            ncol += c
            continue
        d = PUSH / ("cache" if b == "base" else "loanlevel" if b == "ll" else b)
        names = json.loads((d / f"fold{k}_names.json").read_text(encoding="utf-8"))
        sh = [np.load(d / f"fold{k}_{p}.npy", mmap_mode="r").shape for p in ("fit", "valid", "test")]
        good = (sh[0] == (len(tr), len(names)) and sh[1] == (len(va), len(names))
                and sh[2] == (S["n_test"], len(names)))
        ok &= good
        out[b] = {"columns": len(names), "shapes": sh, "ok": good}
        ncol += len(names)
    ok &= ncol == S["n_cols"] and len(D["test_ids"]) == S["n_test"]
    return {"fold": k, "blocks": out, "columns": ncol, "ok": bool(ok)}


def block_of_map(S: dict, k: int = 1) -> dict:
    """Column name -> block (first occurrence), from the names files / v2 schema (no matrix is read)."""
    import pyarrow.parquet as pq
    out = {}
    for b in S["blocks"]:
        if b == "v2":
            sch = pq.read_schema(PUSH / "features_v2.parquet")
            idx = set(sch.pandas_metadata.get("index_columns", []))
            names = [x for x in sch.names if x not in idx]
        else:
            d = PUSH / ("cache" if b == "base" else "loanlevel" if b == "ll" else b)
            names = json.loads((d / f"fold{k}_names.json").read_text(encoding="utf-8"))
        for nm in names:
            out.setdefault(nm, b)
    return out


def alignment_checks(S: dict, D: dict) -> tuple[list[dict], np.ndarray, list[str], list[dict]]:
    from scripts.push.stack_multi import LogitLR, crossfit
    from src.folds import folds_sha256, load_folds
    checks: list[dict] = []

    def chk(name, ok, **detail):
        checks.append({"name": name, "ok": bool(ok), **detail})
        log(f"check {name}: {'ok' if ok else 'FAILED'} {json.dumps(jsonable(detail))[:300]}")

    y, n = D["y"], len(D["y"])
    sha = folds_sha256(FOLDS_CSV)
    fdf = load_folds(FOLDS_CSV, create=False)
    fmap = fdf.set_index("SK_ID_CURR")["fold"].reindex(D["train_ids"]).to_numpy()
    same = not np.isnan(fmap.astype(float)).any()
    for k, (tr, va) in enumerate(D["folds"], start=1):
        same &= np.array_equal(np.sort(va), np.flatnonzero(fmap == k))
        same &= np.array_equal(np.sort(tr), np.flatnonzero(fmap != k))
    chk("folds_sha256_and_valid_rows", sha == D["meta"]["folds_sha256"] and same, folds_sha256=sha,
        meta_folds_sha256=D["meta"]["folds_sha256"], valid_rows_match_folds_csv=bool(same))
    rows_ok = np.array_equal(D["comb_rows"], np.arange(n))
    close = bool(np.allclose(expit(D["c_lr"]), D["st7_oof"]))
    chk("oof_combiners_rows_and_expit_c_lr_eq_st7_oof", rows_ok and close, rows_eq_arange=bool(rows_ok),
        allclose=close, max_abs=float(np.max(np.abs(expit(D["c_lr"]) - D["st7_oof"]))))
    a_pool, a_tl2 = auc(y, D["c_lr"]), auc(y[D["tl2"]], D["c_lr"][D["tl2"]])
    r_pool = D["st7_summary"]["combiners"]["c_lr"]["auroc"]
    r_tl2 = D["hier"]["arms"]["c_lr"]["tl2_auroc"]
    chk("c_lr_auroc_reproduces_st7_references",
        abs(a_pool - r_pool) < S["auc_tol"] and abs(a_tl2 - r_tl2) < S["auc_tol"]
        and abs(a_pool - S["ref_st7"]) < 5e-8 and abs(a_tl2 - S["ref_st7_tl2"]) < 5e-8,
        pooled=a_pool, pooled_ref=r_pool, tl2=a_tl2, tl2_ref=r_tl2, tol=S["auc_tol"],
        config_values=[S["ref_st7"], S["ref_st7_tl2"]])
    a_u1 = auc(y, D["u1"]) if not np.isnan(D["u1"]).any() else float("nan")
    r_u1 = D["st7_summary"]["u1_auroc_same_rows"]
    chk("tl2_mask_and_u1", np.array_equal(D["tl2_ids"], D["train_ids"]) and int(D["tl2"].sum()) == S["tl2_n"]
        and not np.isnan(D["u1"]).any() and abs(a_u1 - r_u1) < S["auc_tol"] and abs(a_u1 - S["ref_u1"]) < 5e-8,
        tl2_ids_eq_train_ids=bool(np.array_equal(D["tl2_ids"], D["train_ids"])), tl2_sum=int(D["tl2"].sum()),
        u1_nan=int(np.isnan(D["u1"]).sum()), u1_auroc=a_u1, u1_ref=r_u1, config_value=S["ref_u1"])
    Z, names, mnotes = rebuild_members(D)
    cf, _ = crossfit(LogitLR, Z, y.astype(int), np.zeros(n, dtype=int), D["fold_all"])
    md = float(np.max(np.abs(cf - D["c_lr"])))
    members_ok = names == D["st7_summary"]["members"] and all(m.get("nan_rows", 0) == 0 for m in mnotes) \
        and all(m.get("match", True) for m in mnotes)
    chk("c_lr_crossfit_on_rebuilt_members", md <= S["crossfit_tol"] and members_ok, max_abs_diff=md,
        tol=S["crossfit_tol"], members=names, members_ok=bool(members_ok))
    shapes = [fold_shapes(S, D, k) for k in range(1, 6)]
    f5_ok = all(len(np.load(PUSH / S["f5_dir"] / f"fold{k}_seed42_valid.npy", mmap_mode="r")) == len(va)
                for k, (_, va) in enumerate(D["folds"], start=1))
    chk("per_fold_columns_rows_test", all(s["ok"] for s in shapes) and f5_ok, folds=shapes,
        f5_v3_valid_lengths_ok=bool(f5_ok),
        note="test order: v2 is reindexed by test_ids in block_matrices; cached blocks carry no ids (row count "
             "checked)")
    a_f5 = auc(y, D["f5_oof"])
    chk("f5_v3_reference_descriptive", abs(a_f5 - S["ref_f5"]) < 5e-8, auroc=a_f5, config_value=S["ref_f5"],
        enforced=False)
    for c in checks:
        c.setdefault("enforced", True)
    return checks, Z, names, mnotes


# ----------------------------------------------------------------------------- 3. teacher (design e1)
def teacher_e1(S: dict, D: dict, Z: np.ndarray, OUT: Path) -> tuple[dict, dict, dict]:
    from scripts.push.stack_multi import LogitLR
    f = OUT / "teacher_e1.npz"
    finfo = OUT / "parts" / "teacher_e1_info.json"
    y, fold_all, n = D["y"].astype(int), D["fold_all"], len(D["y"])
    if f.exists() and finfo.exists():
        z = np.load(f)
        T = {k: z[f"T_fold{k}"] for k in range(1, 6)}
        if all(len(T[k]) == len(D["folds"][k - 1][0]) for k in T):
            info = json.loads(finfo.read_text(encoding="utf-8"))
            fits, code = (info["fits"], info.get("code_sha256")) if "fits" in info else (info, None)
            diff = code_diff(code)
            cver = info.get("config_version") if "fits" in info else None
            cdiff = config_diff(cver)
            log("teacher e1: loaded teacher_e1.npz (resume)"
                + (f"; recorded under other code (differs: {diff})" if diff else "")
                + (f"; CONFIG VERSION: recorded under another config ({short_cfg(cdiff)})" if cdiff else ""))
            return T, fits, {"resumed": True, "code_sha256_at_fit": code, "differs_from_current": diff,
                             "config_version_at_fit": cver, "config_differs_from_current": cdiff}
    T, fits = {}, {}
    for k in range(1, 6):
        tr = D["folds"][k - 1][0]
        full = np.full(n, np.nan)
        for j in range(1, 6):
            if j == k:
                continue
            fit = ~np.isin(fold_all, (j, k))
            sc = fold_all == j
            m = LogitLR().fit(Z[fit], y[fit])
            full[sc] = m.score(Z[sc])
            fits[f"k{k}_j{j}"] = {"n_fit": int(fit.sum()), "n_scored": int(sc.sum()), **m.info()}
        T[k] = full[tr]
        if not np.isfinite(T[k]).all():
            raise RuntimeError(f"teacher T_{k} has non-finite values")
    save_npz(f, **{f"T_fold{k}": T[k] for k in T},
             **{f"fit_rows_fold{k}": D["folds"][k - 1][0] for k in T})
    save_json(finfo, {"code_sha256": dict(CODE), "config_version": dict(CONFIG), "fits": fits})
    return T, fits, {"resumed": False, "code_sha256_at_fit": dict(CODE), "differs_from_current": None,
                     "config_version_at_fit": dict(CONFIG), "config_differs_from_current": None}


def teacher_check(S: dict, D: dict, T: dict) -> list[dict]:
    out = []
    for k in range(1, 6):
        tr = D["folds"][k - 1][0]
        a_t, a_c = auc(D["y"][tr], T[k]), auc(D["y"][tr], D["c_lr"][tr])
        out.append({"fold": k, "n_rows": int(len(tr)), "auroc_T": a_t, "auroc_c_lr": a_c,
                    "abs_diff": abs(a_t - a_c), "ok": abs(a_t - a_c) <= S["teacher_tol"],
                    "max_abs_T_minus_c_lr": float(np.max(np.abs(T[k] - D["c_lr"][tr]))),
                    "spearman_T_c_lr": spearman(T[k], D["c_lr"][tr])})
        log(f"teacher fold {k}: AUROC(T) {a_t:.6f} vs AUROC(c_lr) {a_c:.6f} |diff| {abs(a_t - a_c):.2e}")
    return out


# ----------------------------------------------------------------------------- 4. learners
def fit_lgbm_student(S: dict, X: np.ndarray, target: np.ndarray, y: np.ndarray, k: int, n_jobs: int,
                     budget: dict):
    """U1 protocol (TunedLightGBMClassifier.fit, parameters unchanged) with LGBMRegressor(objective
    'cross_entropy') so that the target may be fractional; inner split stratified on y (seed + k), early stopping on
    AUC against y on the inner holdout (first_metric_only), refit round(best / 0.9) trees on all fit rows."""
    import lightgbm as lgb
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import train_test_split
    from src.traditional_models import TunedLightGBMClassifier
    P = S["lgbm"]
    tp = TunedLightGBMClassifier().get_params()

    def booster(n_est):
        return LGBMRegressor(objective=S["lgbm_objective"], n_estimators=int(n_est),
                             learning_rate=P["learning_rate"], num_leaves=P["num_leaves"],
                             colsample_bytree=P["colsample_bytree"], subsample=P["subsample"],
                             subsample_freq=P["subsample_freq"], min_child_samples=P["min_child_samples"],
                             reg_lambda=P["reg_lambda"], reg_alpha=tp["reg_alpha"], max_depth=tp["max_depth"],
                             random_state=S["seed"], n_jobs=n_jobs, verbosity=-1, metric="auc")

    X = np.asarray(X, dtype=np.float32)
    target = np.asarray(target, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    inner_fit, inner_hold = train_test_split(np.arange(len(y)), test_size=P["inner_holdout"], stratify=y,
                                             random_state=int(S["seed"]) + int(k))
    es = booster(budget["max_estimators"]).fit(
        X[inner_fit], target[inner_fit], eval_set=[(X[inner_hold], y[inner_hold].astype(np.float64))],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(int(budget["patience"]), first_metric_only=True, verbose=False)])
    curve = np.asarray(es.evals_result_["valid_0"]["auc"])
    tracked = sorted(es.evals_result_["valid_0"].keys())
    best = int(es.best_iteration_ or len(curve))
    refit = max(1, int(round(best / (1.0 - P["inner_holdout"]))))
    inner_auc = auc(y[inner_hold], es.predict(X[inner_hold], num_iteration=best))
    del es
    gc.collect()
    model = booster(refit).fit(X, target)
    info = {"best_iteration": best, "refit_trees": refit, "inner_auc": inner_auc,
            "inner_auc_curve_argmax": int(np.argmax(curve)) + 1, "es_metrics_tracked": ",".join(tracked),
            "inner_split_seed": int(S["seed"]) + int(k), "inner_fit_rows": int(len(inner_fit)),
            "inner_holdout_rows": int(len(inner_hold)), "n_jobs": n_jobs,
            "max_estimators": int(budget["max_estimators"]), "patience": int(budget["patience"])}
    return model, info


def make_marks(y: np.ndarray, S: dict) -> np.ndarray:
    """EBM bags over the fit rows: +1 train, -1 validation; bag b validation = train_test_split(test_size 0.15,
    stratify y, random_state seed + b), b = 0..outer_bags-1."""
    from sklearn.model_selection import train_test_split
    n = len(y)
    marks = np.ones((n, S["ebm_outer_bags"]), dtype=np.int8)
    for b in range(S["ebm_outer_bags"]):
        _, val = train_test_split(np.arange(n), test_size=S["bag_test_size"], stratify=y,
                                  random_state=S["bag_seed"] + b)
        marks[val, b] = -1
    return marks


def duplicate_soft(X: np.ndarray, t: np.ndarray, marks: np.ndarray):
    """Every fit row twice, (x, 1) with weight t and (x, 0) with weight 1 - t; zero-weight copies dropped. t = y gives
    the original rows (weight 1). Both copies share the row's bag marks."""
    n = len(t)
    t = np.asarray(t, dtype=np.float64)
    w = np.r_[t, 1.0 - t]
    keep = w > 0
    X2 = np.vstack([X, X])[keep]
    y2 = np.r_[np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)][keep]
    B2 = np.vstack([marks, marks])[keep]
    return X2, y2, w[keep], B2


def select_ebm_features(S: dict, names: list[str], n_base: int, Xf: np.ndarray, gain: np.ndarray) -> dict:
    """K features from fold k's fit rows and the L_hard refit booster's gain (config students.ebm.features)."""
    from scripts.findings.s4_ebm import top_k_by_gain
    gain = np.asarray(gain, dtype=np.float64)
    flag_pos: dict[str, list[int]] = {}
    for j, nm in enumerate(names):
        if nm.startswith("is_missing_"):
            flag_pos.setdefault(nm, []).append(j)
    base_first = {}
    for j in range(n_base):
        base_first.setdefault(names[j], j)
    restorable, n_two_valued = {}, 0
    for f, plist in flag_pos.items():
        c = f[len("is_missing_"):]
        pc = base_first.get(c)
        pf = plist[0]
        if pc is None or pc == pf:
            continue
        v = Xf[:, pf]
        u = np.unique(v)
        if len(u) != 2:
            continue
        n_two_valued += 1
        hi = u.max()
        col = Xf[v == hi, pc]
        if np.unique(col).size == 1 and np.isfinite(col[0]):
            restorable[c] = {"col": int(pc), "flag": int(pf), "flag_copies": [int(p) for p in plist],
                             "flag_hi": float(hi), "flag_lo": float(u.min()), "value_at_hi": float(col[0]),
                             "copies_identical": bool(all(np.array_equal(Xf[:, p], v) for p in plist))}
    score = gain.copy()
    removed: set[int] = set()
    for r in restorable.values():
        score[r["col"]] += gain[r["flag_copies"]].sum()
        removed.update(r["flag_copies"])
    cand, seen = [], set()
    for j, nm in enumerate(names):
        if j in removed or nm in seen:
            continue
        seen.add(nm)
        cand.append(j)
    cand = np.asarray(cand, dtype=np.int64)

    class _GainShim:  # lets s4_ebm.top_k_by_gain rank the candidate scores (ties by candidate = column order)
        def __init__(self, g):
            self.booster_ = self
            self._g = g

        def feature_importance(self, importance_type="gain"):
            return self._g

    local, _ = top_k_by_gain(_GainShim(score[cand]), S["ebm_K"])
    sel = [int(cand[i]) for i in local]
    sel_names = [names[j] for j in sel]
    rest_sel = {names[j]: restorable[names[j]] for j in sel if names[j] in restorable and j < n_base}
    return {"columns": sel, "names": sel_names, "scores": [float(score[j]) for j in sel],
            "gain_raw": [float(gain[j]) for j in sel], "restorable_all": sorted(restorable),
            "n_restorable": len(restorable), "n_two_valued_flags": n_two_valued,
            "n_candidates": int(len(cand)), "restored": rest_sel}


def ebm_matrix(X: np.ndarray, sel: dict) -> tuple[np.ndarray, dict]:
    """Selected columns (float64); a selected restorable column is NaN where its flag takes the fit-row larger value."""
    Xs = np.asarray(X[:, sel["columns"]], dtype=np.float64).copy()
    counts = {}
    for c, r in sel["restored"].items():
        i = sel["names"].index(c)
        fv = X[:, r["flag"]]
        m = fv == np.float32(r["flag_hi"])
        Xs[m, i] = np.nan
        counts[c] = {"nan_rows": int(m.sum()),
                     "flag_values_outside_fit_pair": int((~np.isin(fv, np.float32([r["flag_lo"], r["flag_hi"]]))).sum())}
    return Xs, counts


def make_ebm(S: dict, names: list[str], n_jobs: int, max_rounds=None):
    from interpret.glassbox import ExplainableBoostingClassifier
    kw = dict(feature_names=list(names), interactions=S["ebm_interactions"], outer_bags=S["ebm_outer_bags"],
              random_state=S["ebm_random_state"], n_jobs=n_jobs)
    if max_rounds is not None:
        kw["max_rounds"] = int(max_rounds)
    return ExplainableBoostingClassifier(**kw)


def ebm_pairs(m) -> list[list[str]]:
    fn = list(m.feature_names_in_)
    return [sorted(fn[i] for i in tf) for tf in m.term_features_ if len(tf) == 2]


# ----------------------------------------------------------------------------- 5. run context
class Ctx:
    pass


def rec_path(C, name):
    return C.OUT / "parts" / f"{name}.json"


def load_rec(C, name):
    p = rec_path(C, name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_rec(C, name, rec):
    rec = {"fit": name, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec, **mem(), "code_sha256": dict(CODE),
           "config_version": dict(CONFIG)}
    save_json(rec_path(C, name), rec)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((C.OUT / "parts").glob("*.json"))
            if not p.name.startswith(("teacher_", "ebm_select", "s0_"))]
    recs.sort(key=lambda r: (r.get("finished_at", ""), r.get("fit", "")))
    save_text(C.OUT / "fits.jsonl", "".join(json.dumps(jsonable(r), allow_nan=False) + "\n" for r in recs))
    return rec


def gate_stop(C, stage: str, reason: str, detail: dict) -> None:
    g = {"decision": "stopped", "stage": stage, "reason": reason, "ask_the_user": True, "detail": detail,
         "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke": C.smoke, "code_sha256": dict(CODE),
         "config_version": dict(CONFIG)}
    save_json(C.OUT / "gate.json", g)
    log(f"GATE: stopped at {stage}: {reason} (gate.json); exit {EXIT_GATE}")
    sys.exit(EXIT_GATE)


def load_fold(C, k: int):
    from scripts.push.run_push import block_matrices
    S, D = C.S, C.D
    tr, va = D["folds"][k - 1]
    part_ids = (D["train_ids"][tr], D["train_ids"][va], D["test_ids"])
    if C.v2 is None:
        t0 = time.perf_counter()
        C.v2 = pd.read_parquet(PUSH / "features_v2.parquet")
        TIMINGS["v2_read"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    mats = [block_matrices(b, k, part_ids, C.v2, ()) for b in S["blocks"]]
    names = sum((mb[0][1] for mb in mats), [])
    want = (len(tr), len(va), len(D["test_ids"]))
    rows_ok = all(mb[i][0].shape[0] == want[i] for mb in mats for i in range(3))
    if not rows_ok or len(names) != S["n_cols"]:
        gate_stop(C, f"fold {k} load", "alignment check failed: per fold columns / rows",
                  {"columns": len(names), "rows": [[mb[i][0].shape[0] for i in range(3)] for mb in mats]})
    sf, sv, st = C.sel[k]
    X = [np.hstack([mb[i][0][s] for mb in mats]).astype(np.float32, copy=False) for i, s in enumerate((sf, sv, st))]
    n_base = len(mats[0][0][1])
    block_of = {}
    for b, mb in zip(S["blocks"], mats):
        for nm in mb[0][1]:
            block_of.setdefault(nm, b)
    del mats
    gc.collect()
    F = Ctx()
    F.k, F.names, F.n_base, F.block_of = k, names, n_base, block_of
    F.Xf, F.Xv, F.Xt = X
    F.tr_idx, F.va_idx = tr[sf], va[sv]
    F.te_idx = np.arange(len(D["test_ids"]))[st]
    F.yf, F.yv = D["y"][F.tr_idx], D["y"][F.va_idx]
    F.load_s = round(time.perf_counter() - t0, 1)
    log(f"fold {k}: matrices fit {F.Xf.shape} valid {F.Xv.shape} test {F.Xt.shape} ({F.load_s}s) {mem()}")
    return F


def done(C, name, pred_dir="parts"):
    return load_rec(C, name) is not None and (C.OUT / pred_dir / f"{name}.npz").exists()


def skip_note(C, name):
    rec = load_rec(C, name)
    SKIPPED_FIT_SECONDS[0] += float(rec.get("seconds", 0.0))
    SKIPPED_FITS.append(name)
    diff = code_diff(rec.get("code_sha256"))
    cdiff = config_diff(rec.get("config_version"))
    log(f"{name}: done earlier ({rec.get('seconds', 0):.0f}s), skipped"
        + (f"; CODE VERSION: recorded under other code (differs: {diff})" if diff else "")
        + (f"; CONFIG VERSION: recorded under another config ({short_cfg(cdiff)})" if cdiff else ""))
    return rec


def run_L(C, arm: str, F, target: np.ndarray):
    name = f"{arm}_fold{F.k}"
    if done(C, name):
        return skip_note(C, name)
    log(f"{name}: fit (rows {len(F.yf)}, n_jobs {C.n_jobs})")
    t0 = time.perf_counter()
    model, info = fit_lgbm_student(C.S, F.Xf, target, F.yf, F.k, C.n_jobs, C.budget)
    pv, pt = model.predict(F.Xv), model.predict(F.Xt)
    sec = time.perf_counter() - t0
    save_text(C.OUT / "models" / f"{name}.txt", model.booster_.model_to_string())
    save_npz(C.OUT / "parts" / f"{name}.npz", valid=pv, test=pt, valid_idx=F.va_idx, test_idx=F.te_idx)
    rec = save_rec(C, name, {"arm": arm, "fold": F.k, "seconds": round(sec, 1), **info,
                             "n_fit_rows": int(len(F.yf)), "n_valid": int(len(F.yv)), "n_test": int(len(pt)),
                             "n_features": int(F.Xf.shape[1]), "valid_auroc": auc(F.yv, pv),
                             "target": "p_k" if arm.endswith("soft") else "y", "load_s": F.load_s})
    log(f"{name}: {sec:.0f}s, best {info['best_iteration']}, refit {info['refit_trees']} trees {mem()}")
    del model
    gc.collect()
    return rec


def get_selection(C, F) -> dict:
    """EBM feature list of fold k from the saved L_hard refit booster (the same in fresh and resumed runs)."""
    import lightgbm as lgb
    if F.k in C.sel_cache:
        return C.sel_cache[F.k]
    bst = lgb.Booster(model_str=(C.OUT / "models" / f"L_hard_fold{F.k}.txt").read_text(encoding="utf-8"))
    gain = bst.feature_importance(importance_type="gain")
    sel = select_ebm_features(C.S, F.names, F.n_base, F.Xf, gain)
    save_json(C.OUT / "parts" / f"ebm_select_fold{F.k}.json", {**sel, "config_version": dict(CONFIG)})
    C.sel_cache[F.k] = sel
    log(f"fold {F.k}: EBM features {sel['names'][:6]}... restored {sorted(sel['restored'])} "
        f"({sel['n_restorable']} restorable of {sel['n_two_valued_flags']} two-valued flags)")
    return sel


def fit_ebm_student(C, name, F, t, sel, marks, Xv, Xt, extra=None, pred_dir="parts"):
    S = C.S
    Xs_f, cnt_f = ebm_matrix(F.Xf, sel)
    X2, y2, w2, B2 = duplicate_soft(Xs_f, t, marks)
    log(f"{name}: EBM fit (rows {len(y2)} after duplication, n_jobs {C.ebm_n_jobs})")
    t0 = time.perf_counter()
    m = make_ebm(S, sel["names"], C.ebm_n_jobs, C.budget.get("ebm_max_rounds"))
    m.fit(X2, y2, sample_weight=w2, bags=B2)
    mm = mem()
    out = {}
    for part, X in (("valid", Xv), ("test", Xt)):
        if X is None:
            continue
        Xs, cnt = ebm_matrix(X, sel)
        out[part] = m.predict_proba(Xs)[:, 1]
        out[part + "_logit"] = m.decision_function(Xs)
        out["cnt_" + part] = cnt
    sec = time.perf_counter() - t0
    save_joblib(C.OUT / "models" / f"{name}.joblib", m)
    arrs = {"valid": out["valid"], "valid_logit": out["valid_logit"], "valid_idx": F.va_idx}
    if "test" in out:
        arrs.update(test=out["test"], test_logit=out["test_logit"], test_idx=F.te_idx)
    save_npz(C.OUT / pred_dir / f"{name}.npz", **arrs)
    rec = {"fold": F.k, "seconds": round(sec, 1), "n_fit_rows": int(len(t)), "n_rows_after_duplication": int(len(y2)),
           "weight_sum": float(w2.sum()), "n_valid": int(len(out["valid"])), "ebm_features": sel["names"],
           "restored_columns": sorted(sel["restored"]),
           "restored_nan_rows": {"fit": cnt_f, "valid": out["cnt_valid"], "test": out.get("cnt_test")},
           "pairs": ebm_pairs(m), "n_terms": len(m.term_names_),
           "best_iteration": np.asarray(getattr(m, "best_iteration_", [])).tolist(),
           "ebm_params": {k: v for k, v in m.get_params().items() if k != "feature_names"},
           "valid_auroc": auc(F.yv, out["valid"]), "fit_end_memory": mm, **(extra or {})}
    log(f"{name}: {sec:.0f}s, {len(rec['pairs'])} pairs {mm}")
    del m
    gc.collect()
    return rec


def run_E(C, arm: str, F, t: np.ndarray, sel: dict, marks: np.ndarray):
    name = f"{arm}_fold{F.k}"
    if done(C, name):
        return skip_note(C, name)
    rec = fit_ebm_student(C, name, F, t, sel, marks, F.Xv, F.Xt,
                          extra={"arm": arm, "target": "p_k" if arm.endswith("soft") else "y", "load_s": F.load_s})
    return save_rec(C, name, rec)


def parity_check(C) -> dict:
    S, D = C.S, C.D
    z = np.load(C.OUT / "parts" / "L_hard_fold1.npz")
    pv = z["valid"]
    va = D["folds"][0][1][C.sel[1][1]]
    if not np.array_equal(z["valid_idx"], va):
        raise RuntimeError("L_hard_fold1.npz valid rows differ from fold 1's valid rows")
    yv = D["y"][va]
    f5 = np.load(PUSH / S["f5_dir"] / "fold1_seed42_valid.npy")[C.sel[1][1]]
    rec = load_rec(C, "L_hard_fold1")
    a = auc(yv, pv)
    rho = spearman(pv, f5)
    ok = abs(a - S["parity_auc"]) <= S["parity_tol"] and rho >= S["parity_spearman"]
    res = {"fold1_auroc_L_hard": a, "reference": S["parity_auc"], "abs_diff": abs(a - S["parity_auc"]),
           "tol": S["parity_tol"], "spearman_vs_f5_v3": rho, "spearman_min": S["parity_spearman"],
           "refit_trees": rec.get("refit_trees"), "f5_v3_trees_fold1": S["parity_trees"],
           "max_abs_diff_fold1": float(np.max(np.abs(pv - f5))), "ok": bool(ok), "enforced": not C.smoke}
    log(f"parity (fold 1): AUROC(L_hard) {a:.7f} vs {S['parity_auc']} (|diff| {abs(a - S['parity_auc']):.2e}), "
        f"Spearman vs f5_v3 {rho:.5f}, trees {rec.get('refit_trees')} vs {S['parity_trees']}: "
        f"{'ok' if ok else 'FAILED'}")
    return res


def smoke_code_path_parity(C, F) -> dict:
    """Smoke only: TunedLightGBMClassifier (binary) vs the cross_entropy student on 0/1 targets, same tiny budget."""
    from src.traditional_models import TunedLightGBMClassifier
    m = TunedLightGBMClassifier(max_estimators=C.budget["max_estimators"], patience=C.budget["patience"],
                                random_state=C.S["seed"], fold=F.k, n_jobs=C.n_jobs).fit(F.Xf, F.yf)
    p = m.predict_proba(F.Xv)[:, 1]
    q = np.load(C.OUT / "parts" / f"L_hard_fold{F.k}.npz")["valid"]
    rec = load_rec(C, f"L_hard_fold{F.k}")
    return {"max_abs_diff_valid": float(np.max(np.abs(p - q))), "classifier_refit_trees": m.refit_n_estimators_,
            "student_refit_trees": rec.get("refit_trees"), "classifier_best": m.best_iteration_,
            "student_best": rec.get("best_iteration")}


def run_fold_arms(C, F):
    k = F.k
    pk = expit(C.T[k][C.sel[k][0]])
    run_L(C, "L_hard", F, F.yf.astype(np.float64))
    if k == 1:
        C.parity = parity_check(C)
        if C.smoke:
            C.smoke_checks["code_path_parity_binary_vs_cross_entropy"] = smoke_code_path_parity(C, F)
        elif not C.parity["ok"]:
            gate_stop(C, "fold 1 L_hard", "parity check failed (code path)", C.parity)
    run_L(C, "L_soft", F, pk)
    sel = get_selection(C, F)
    marks = make_marks(F.yf, C.S)
    if C.smoke and k == 1:
        X2, y2, w2, _ = duplicate_soft(np.zeros((len(F.yf), 1)), F.yf.astype(float), marks)
        C.smoke_checks["hard_duplication_gives_original_rows"] = bool(len(y2) == len(F.yf) and np.all(w2 == 1.0))
    run_E(C, "E_hard", F, F.yf.astype(np.float64), sel, marks)
    run_E(C, "E_soft", F, pk, sel, marks)


# ----------------------------------------------------------------------------- 6. leak calibration (fold 1)
LEAK_STUDENTS = ("leak_L_clean", "leak_L_leaky", "leak_E_clean", "leak_E_leaky")


def leak_names(S):
    return [f"leak_teacher_{kind}_j{j}" for j in sorted(S["leak_m"]) for kind in ("clean", "leaky")] + \
        list(LEAK_STUDENTS)


def leak_done(C):
    return all(done(C, n, "leak_c") for n in leak_names(C.S))


def leak_stage(C, F):
    """Design (c): proxy teacher (s_y_ll2 settings, fixed trees) on the fold-1 cache; clean_j on folds {2..5}-{j},
    leaky_j on fold 1 (valid matrix + labels) + folds {2..5}-{j, m(j)}; both score the fold-j fit rows; L and E
    students on the clean and leaky targets are scored on the fold-1 valid rows."""
    from src.traditional_models import TunedLightGBMClassifier
    S, D = C.S, C.D
    fold_of = D["fold_all"][F.tr_idx]
    others = sorted(S["leak_m"])
    targets = {"clean": np.full(len(F.yf), np.nan), "leaky": np.full(len(F.yf), np.nan)}
    for j in others:
        rows_j = fold_of == j
        for kind in ("clean", "leaky"):
            name = f"leak_teacher_{kind}_j{j}"
            if done(C, name, "leak_c"):
                skip_note(C, name)
                targets[kind][rows_j] = np.load(C.OUT / "leak_c" / f"{name}.npz")["pred"]
                continue
            if kind == "clean":
                trn = np.isin(fold_of, [f for f in others if f != j])
                Xtr, ytr = F.Xf[trn], F.yf[trn]
                train_folds = [f for f in others if f != j]
            else:
                trn = np.isin(fold_of, [f for f in others if f not in (j, S["leak_m"][j])])
                Xtr = np.vstack([F.Xv, F.Xf[trn]])
                ytr = np.r_[F.yv, F.yf[trn]]
                train_folds = [1] + [f for f in others if f not in (j, S["leak_m"][j])]
            t0 = time.perf_counter()
            tm = TunedLightGBMClassifier(learning_rate=S["leak_lr"], random_state=S["seed"], n_jobs=C.n_jobs)
            teacher = tm._booster(C.budget["leak_trees"]).fit(Xtr, ytr.astype(np.int32))
            p = teacher.predict_proba(F.Xf[rows_j])[:, 1]
            sec = time.perf_counter() - t0
            save_text(C.OUT / "models" / f"{name}.txt", teacher.booster_.model_to_string())
            save_npz(C.OUT / "leak_c" / f"{name}.npz", pred=p, rows=F.tr_idx[rows_j])
            save_rec(C, name, {"arm": name, "fold": 1, "seconds": round(sec, 1), "train_folds": train_folds,
                               "scored_fold": j, "n_train": int(len(ytr)), "n_scored": int(rows_j.sum()),
                               "trees": C.budget["leak_trees"], "learning_rate": S["leak_lr"],
                               "auroc_scored_rows": auc(F.yf[rows_j], p)})
            log(f"{name}: train folds {train_folds} ({len(ytr)} rows), {sec:.0f}s {mem()}")
            targets[kind][rows_j] = p
            del Xtr, ytr, teacher
            gc.collect()
    for kind in ("clean", "leaky"):
        if not np.isfinite(targets[kind]).all():
            raise RuntimeError(f"leak target {kind} incomplete")
    save_npz(C.OUT / "leak_c" / "targets.npz", clean=targets["clean"], leaky=targets["leaky"], rows=F.tr_idx,
             fold=fold_of)
    for kind in ("clean", "leaky"):
        name = f"leak_L_{kind}"
        if done(C, name, "leak_c"):
            skip_note(C, name)
        else:
            t0 = time.perf_counter()
            model, info = fit_lgbm_student(S, F.Xf, targets[kind], F.yf, 1, C.n_jobs, C.budget)
            pv = model.predict(F.Xv)
            sec = time.perf_counter() - t0
            save_text(C.OUT / "models" / f"{name}.txt", model.booster_.model_to_string())
            save_npz(C.OUT / "leak_c" / f"{name}.npz", valid=pv, valid_idx=F.va_idx)
            save_rec(C, name, {"arm": name, "fold": 1, "seconds": round(sec, 1), **info,
                               "n_fit_rows": int(len(F.yf)), "valid_auroc": auc(F.yv, pv)})
            log(f"{name}: {sec:.0f}s refit {info['refit_trees']} trees")
            del model
            gc.collect()
    sel = get_selection(C, F)
    marks = make_marks(F.yf, S)
    for kind in ("clean", "leaky"):
        name = f"leak_E_{kind}"
        if done(C, name, "leak_c"):
            skip_note(C, name)
            continue
        rec = fit_ebm_student(C, name, F, targets[kind], sel, marks, F.Xv, None, extra={"arm": name},
                              pred_dir="leak_c")
        save_rec(C, name, rec)


# ----------------------------------------------------------------------------- 7. gate
def fold1_gate(C) -> dict:
    S = C.S
    f1 = {a: float(load_rec(C, f"{a}_fold1")["seconds"]) for a in ARMS}
    elapsed = time.perf_counter() - T0 + SKIPPED_FIT_SECONDS[0]
    projected = elapsed + S["gate_mult"] * sum(f1.values())
    checks_ok = all(c["ok"] for c in C.checks if c.get("enforced", True)) and \
        all(t["ok"] for t in C.teacher_checks) and C.parity["ok"]
    time_ok = projected <= S["gate_min"] * 60
    g = {"stage": "fold-1 gate", "fold1_seconds": f1, "elapsed_s": round(elapsed, 1),
         "elapsed_includes_skipped_fit_seconds": round(SKIPPED_FIT_SECONDS[0], 1),
         "projected_s": round(projected, 1), "limit_s": S["gate_min"] * 60, "rule":
         f"stop if a check failed or elapsed + {S['gate_mult']} x (fold-1 seconds of the four arms) > "
         f"{S['gate_min']} min; fold-1 AUROCs are not used", "checks_ok": bool(checks_ok),
         "time_ok": bool(time_ok), "accept_gate_flag": bool(C.accept_gate), "smoke": C.smoke,
         "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "code_sha256": dict(CODE),
         "config_version": dict(CONFIG)}
    would_stop = not checks_ok or not time_ok
    stop = would_stop and not C.smoke
    if stop and checks_ok and not time_ok and C.accept_gate:
        stop = False
        g["note"] = "time criterion exceeded; continued because --accept-gate was given (user go-ahead)"
    g["would_stop_if_enforced"] = bool(would_stop)
    g["decision"] = "stopped" if stop else ("passed (smoke: not enforced)" if C.smoke and would_stop else "passed")
    g["ask_the_user"] = bool(stop)
    save_json(C.OUT / "gate.json", g)
    log(f"GATE: elapsed {elapsed / 60:.1f} min + {S['gate_mult']} x {sum(f1.values()) / 60:.1f} min = "
        f"{projected / 60:.1f} min (limit {S['gate_min']}), checks {'ok' if checks_ok else 'FAILED'}: "
        f"{g['decision']}")
    if stop:
        log(f"gate: ask the user; exit {EXIT_GATE}")
        sys.exit(EXIT_GATE)
    return g


# ----------------------------------------------------------------------------- 8. analysis
def platt_probs(S, y, p, fold):
    from scripts.push.stack_multi import logit
    from sklearn.linear_model import LogisticRegression
    z = logit(p)
    out = np.empty(len(y))
    for k in np.unique(fold):
        h = fold == k
        m = LogisticRegression(C=S["platt_C"]).fit(z[~h, None], y[~h])
        out[h] = m.predict_proba(z[h, None])[:, 1]
    return out


def metric_block(S, y, p, fold, mask):
    from sklearn.metrics import brier_score_loss
    from src.metrics import calculate_metrics
    pc = platt_probs(S, y, p, fold)
    res = {}
    for pop, m in (("pooled", np.ones(len(y), bool)), ("tl2", mask)):
        if len(np.unique(y[m])) < 2:
            res[pop] = None
            continue
        cm = calculate_metrics(y[m], p[m])
        res[pop] = {"AUROC": cm["AUROC"], "PR-AUC": cm["PR-AUC"], "Brier": cm["Brier"], "ECE": cm["ECE"],
                    "Brier_platt": float(brier_score_loss(y[m], pc[m])), "n": int(m.sum()), "n_pos": int(y[m].sum())}
    res["per_fold_auroc"] = {int(k): auc(y[fold == k], p[fold == k]) for k in np.unique(fold)}
    return res


def dl(y, a, b):
    from src.metrics import delong_test
    if len(np.unique(y)) < 2:
        return None
    r = delong_test(y, a, b)
    return {k: float(r[k]) for k in ("auc1", "auc2", "delta", "se", "z", "p", "ci_low", "ci_high")}


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def tost_p(delta, se, margin):
    from scipy.stats import norm
    if not (se is not None and se > 0 and np.isfinite(delta)):
        return float("nan")
    return float(max(norm.sf((delta + margin) / se), norm.cdf((delta - margin) / se)))


def fieller(a, b, va, vb, cab, z=Z975):
    est = a / b if b != 0 else float("nan")
    A = b * b - z * z * vb
    res = {"estimate": est, "numerator": a, "denominator": b, "se_num": float(np.sqrt(max(va, 0))),
           "se_den": float(np.sqrt(max(vb, 0))), "cov_num_den": cab,
           "den_z": b / np.sqrt(vb) if vb > 0 else float("nan")}
    if not A > 0:
        return {**res, "ci_low": None, "ci_high": None, "ci": "unbounded"}
    B = a * b - z * z * cab
    Cq = a * a - z * z * va
    disc = max(B * B - A * Cq, 0.0)
    return {**res, "ci_low": (B - np.sqrt(disc)) / A, "ci_high": (B + np.sqrt(disc)) / A, "ci": "bounded"}


def comps(y, vecs):
    from src.metrics import _delong_components
    return _delong_components(np.asarray(y), np.vstack([np.asarray(v, dtype=np.float64) for v in vecs]))


SHARE_ADJ_RULE = "numerator minus L; numerator SE = SE_num + SE_L; Cov(L, denominator) = 0"
EBM_DUP_TEMPLATE = ("soft-label duplication (E_soft, leak_E students: every fit row twice, weights t and 1 - t) keeps "
                    "loss, gradient, hessian, intercept and bag weights equal to the cross-entropy to t, but doubles "
                    "the sample counts that min_samples_leaf ({msl}) checks, so in E_soft the leaf limit is about "
                    "{half} original rows against {msl} in E_hard; the fit is not changed (pre-specified design)")
ADJ_TEST_SE_RULE = ("pooled TL2 difference minus L (fold-1 TL2); SE = SE_diff + SE_L (Cauchy-Schwarz bound, valid for "
                    "any correlation; they share the fold-1 rows)")


def share_block(y, s, u1, st7):
    aucs, S_ = comps(y, [s, u1, st7])
    a, b = aucs[0] - aucs[1], aucs[2] - aucs[1]
    va = S_[0, 0] + S_[1, 1] - 2 * S_[0, 1]
    vb = S_[2, 2] + S_[1, 1] - 2 * S_[1, 2]
    cab = S_[0, 2] - S_[0, 1] - S_[1, 2] + S_[1, 1]
    return a, b, va, vb, cab


def stack_share_block(y, ls, lh, st7):
    aucs, S_ = comps(y, [ls, lh, st7])
    a, b = aucs[0] - aucs[1], aucs[2] - aucs[1]
    va = S_[0, 0] + S_[1, 1] - 2 * S_[0, 1]
    vb = S_[2, 2] + S_[1, 1] - 2 * S_[1, 2]
    cab = S_[0, 2] - S_[0, 1] - S_[1, 2] + S_[1, 1]
    return a, b, va, vb, cab


def leak_block(y, soft, hard, leaky, clean):
    aucs, S_ = comps(y, [soft, hard, leaky, clean])
    c = np.array([1.0, -1.0, -1.0, 1.0])
    cl = np.array([0.0, 0.0, 1.0, -1.0])
    cd = np.array([1.0, -1.0, 0.0, 0.0])
    D_, L_ = aucs[0] - aucs[1], aucs[2] - aucs[3]
    se = float(np.sqrt(max(c @ S_ @ c, 0)))
    return {"auc_soft": aucs[0], "auc_hard": aucs[1], "auc_leaky": aucs[2], "auc_clean": aucs[3],
            "D": D_, "se_D": float(np.sqrt(max(cd @ S_ @ cd, 0))), "L": L_, "se_L": float(np.sqrt(max(cl @ S_ @ cl, 0))),
            "D_minus_L": D_ - L_, "se_D_minus_L": se, "ci_low": D_ - L_ - Z975 * se, "ci_high": D_ - L_ + Z975 * se,
            "n": int(len(y)), "n_pos": int(np.sum(y))}


def assemble(C):
    D = C.D
    n = len(D["y"])
    vec, tests, fold_parts = {}, {}, {}
    for arm in ARMS:
        oof = np.full(n, np.nan)
        tl = []
        for k in range(1, 6):
            z = np.load(C.OUT / "parts" / f"{arm}_fold{k}.npz")
            oof[z["valid_idx"]] = z["valid"]
            tl.append(z["test_logit"] if arm.startswith("E") else z["test"])
        test = expit(np.mean(tl, axis=0)) if arm.startswith("E") else np.mean(tl, axis=0)
        save_npy(C.OUT / f"oof_{arm}.npy", oof)
        save_npy(C.OUT / f"test_{arm}.npy", test)
        vec[arm], tests[arm] = oof, test
        fold_parts[arm] = tl
    return vec, tests


def reading_rules(R) -> dict:
    T, LK, ADJ = R["tests"], R["leak"], R["leak_adjusted_tests"]
    out = {}
    for h, learner, soft, hard in (("H1", "lgbm", "L_soft", "L_hard"), ("H3", "ebm", "E_soft", "E_hard")):
        t = T[h]
        dlt = LK.get(learner, {}).get("tl2")
        nums = (f"{soft} - {hard} on TL2 {t['delta']:+.5f} (95 % CI {t['ci_low']:+.5f} to {t['ci_high']:+.5f}, "
                f"Holm p {t['p_holm']:.3g})")
        if t["label"] == "higher" and dlt is not None:
            if dlt["ci_low"] > 0:
                txt = ("soft labels score higher OOF than hard labels by more than the proxy leak estimate "
                       "(partial)")
            else:
                txt = "soft labels score higher OOF, within the proxy leak estimate"
            out[h] = f"{txt}: {nums}; fold-1 TL2 D - L {dlt['D_minus_L']:+.5f} (95 % CI {dlt['ci_low']:+.5f} to " \
                     f"{dlt['ci_high']:+.5f})"
        else:
            out[h] = f"{t['label']}: {nums}"
    t2, a2 = T["H2"], ADJ.get("H2")
    eq2 = t2["tost_label"] == "equivalent" and t2["label"] != "lower" and a2 is not None \
        and a2["tost_label"] == "equivalent"
    nums2 = (f"L_soft - st7 on TL2 {t2['delta']:+.5f} (95 % CI {t2['ci_low']:+.5f} to {t2['ci_high']:+.5f}; Holm: "
             f"{t2['label']}; TOST p {t2['tost_p']:.3g})"
             + (f"; leak-adjusted {a2['adjusted']:+.5f} (95 % CI {a2['ci_low']:+.5f} to {a2['ci_high']:+.5f}, "
                f"TOST p {a2['tost_p']:.3g})" if a2 else ""))
    out["H2"] = (f"The single student matches st7 after a partial (proxy) leak adjustment: {nums2}" if eq2
                 else nums2)
    t4, a4 = T["H4"], ADJ.get("H4")
    eh = R["contrasts"].get("E_hard - U1", {}).get("tl2")
    reach = (t4["label"] == "higher" or t4["tost_label"] == "equivalent") and a4 is not None and \
        (a4["ci_low"] > 0 or a4["tost_label"] == "equivalent")
    nums4 = (f"E_soft - U1 on TL2 {t4['delta']:+.5f} (95 % CI {t4['ci_low']:+.5f} to {t4['ci_high']:+.5f}; Holm: "
             f"{t4['label']}; TOST p {t4['tost_p']:.3g})"
             + (f"; leak-adjusted {a4['adjusted']:+.5f} (95 % CI {a4['ci_low']:+.5f} to {a4['ci_high']:+.5f}, "
                f"TOST p {a4['tost_p']:.3g})" if a4 else "")
             + (f"; E_hard - U1 on TL2 {eh['delta']:+.5f} (95 % CI {eh['ci_low']:+.5f} to {eh['ci_high']:+.5f})"
                if eh else ""))
    out["H4"] = (f"the EBM reaches U1 after a partial (proxy) leak adjustment: {nums4}" if reach else nums4)
    out["rules"] = ("raw soft-label numbers are never written as gains; 'distillation adds' is never written; "
                    "labels from configs/st7_distill.yaml evaluation.reading_rules")
    return out


def analyse(C, vec: dict) -> dict:
    S, D = C.S, C.D
    y_all, fold_all, tl2_all = D["y"], D["fold_all"], D["tl2"]
    ok = np.ones(len(y_all), bool)
    for v in vec.values():
        ok &= np.isfinite(v)
    rows = np.flatnonzero(ok)
    if not C.smoke and len(rows) != len(y_all):
        raise RuntimeError("OOF vectors incomplete outside smoke mode")
    y, fold, tl2 = y_all[rows].astype(int), fold_all[rows], tl2_all[rows]
    V = {a: vec[a][rows] for a in ARMS}
    V["st7"] = D["st7_oof"][rows]
    V["U1"] = D["u1"][rows]
    V["f5_v3"] = D["f5_oof"][rows]
    R: dict = {"rows": int(len(rows)), "n_pos": int(y.sum()), "tl2_rows": int(tl2.sum()),
               "tl2_pos": int(y[tl2].sum())}
    log(f"analysis on {len(rows)} rows ({tl2.sum()} TL2)")
    R["metrics"] = {name: metric_block(S, y, p, fold, tl2) for name, p in V.items()}
    pairs = [(a, "st7") for a in ARMS] + [(a, "U1") for a in ARMS] + \
        [("L_soft", "L_hard"), ("E_soft", "E_hard"), ("L_hard", "f5_v3"), ("E_soft", "L_soft")]
    R["contrasts"] = {}
    for a, b in pairs:
        R["contrasts"][f"{a} - {b}"] = {"pooled": dl(y, V[a], V[b]), "tl2": dl(y[tl2], V[a][tl2], V[b][tl2])}
    hyp = {"H1": "L_soft - L_hard", "H2": "L_soft - st7", "H3": "E_soft - E_hard", "H4": "E_soft - U1"}
    if len(hyp) != S["holm_m"]:
        raise RuntimeError(f"Holm family size {len(hyp)} != config m {S['holm_m']}")
    raw = {}
    for h, c in hyp.items():
        r = R["contrasts"][c]["tl2"]
        raw[h] = r["p"] if r is not None and np.isfinite(r["p"]) else 1.0
    adj = holm(raw)
    tests = {}
    for h, c in hyp.items():
        r = R["contrasts"][c]["tl2"] or {"delta": float("nan"), "se": float("nan"), "p": float("nan"),
                                         "ci_low": float("nan"), "ci_high": float("nan")}
        lab = ("higher" if r["delta"] > 0 else "lower") if adj[h] < S["alpha"] else "not significant"
        tests[h] = {"contrast": c, "population": "TL2", "delta": r["delta"], "se": r["se"], "p_raw": r["p"],
                    "p_holm": adj[h], "label": lab, "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
        if h in ("H2", "H4"):
            tp = tost_p(r["delta"], r["se"], S["tost_delta"])
            tests[h]["tost_p"] = tp
            tests[h]["tost_label"] = "equivalent" if tp < S["alpha"] else "not equivalent"
            rp = R["contrasts"][c]["pooled"]
            tests[h]["tost_p_pooled_descriptive"] = tost_p(rp["delta"], rp["se"], S["tost_delta"]) if rp else None
    R["tests"] = tests
    R["holm"] = {"family": list(hyp), "m": S["holm_m"], "alpha": S["alpha"], "raw_p": raw, "adjusted_p": adj,
                 "population": "TL2 rows (primary lens), two-sided"}
    # leak
    f1 = fold == 1
    n = len(y_all)
    leakv = {}
    for nm in LEAK_STUDENTS:
        z = np.load(C.OUT / "leak_c" / f"{nm}.npz")
        full = np.full(n, np.nan)
        full[z["valid_idx"]] = z["valid"]
        leakv[nm] = full[rows]
    R["leak"] = {}
    for learner, soft, hard, lk, cl in (("lgbm", "L_soft", "L_hard", "leak_L_leaky", "leak_L_clean"),
                                        ("ebm", "E_soft", "E_hard", "leak_E_leaky", "leak_E_clean")):
        R["leak"][learner] = {}
        for pop, m in (("tl2", f1 & tl2), ("all_fold1", f1)):
            if len(np.unique(y[m])) < 2 or not np.isfinite(leakv[lk][m]).all():
                R["leak"][learner][pop] = None
                continue
            R["leak"][learner][pop] = leak_block(y[m], V[soft][m], V[hard][m], leakv[lk][m], leakv[cl][m])
    adj_t = {}
    for h, learner in (("H2", "lgbm"), ("H4", "ebm")):
        t, lb = tests[h], R["leak"][learner].get("tl2")
        if lb is None or not np.isfinite(t["delta"]):
            adj_t[h] = None
            continue
        a_ = t["delta"] - lb["L"]
        se = t["se"] + lb["se_L"]
        tp = tost_p(a_, se, S["tost_delta"])
        adj_t[h] = {"contrast": t["contrast"], "pooled_tl2_delta": t["delta"], "se_diff": t["se"],
                    "L_fold1_tl2": lb["L"], "se_L": lb["se_L"], "adjusted": a_, "se": se,
                    "se_rule": ADJ_TEST_SE_RULE,
                    "ci_low": a_ - Z975 * se, "ci_high": a_ + Z975 * se, "tost_p": tp,
                    "tost_label": "equivalent" if tp < S["alpha"] else "not equivalent"}
    R["leak_adjusted_tests"] = adj_t
    R["next_to_H4"] = {"E_hard - U1": R["contrasts"]["E_hard - U1"]}
    # survival shares
    R["shares"] = {}
    pops = {"pooled": np.ones(len(y), bool), "tl2": tl2}
    leak_for_pop = {"pooled": "all_fold1", "tl2": "tl2"}
    for pop, m in pops.items():
        R["shares"][pop] = {}
        for arm in ARMS:
            a_, b_, va, vb, cab = share_block(y[m], V[arm][m], V["U1"][m], V["st7"][m])
            ent = {"raw": fieller(a_, b_, va, vb, cab)}
            if arm.endswith("soft"):
                lb = R["leak"]["lgbm" if arm.startswith("L") else "ebm"].get(leak_for_pop[pop])
                if lb is not None:
                    se_n = np.sqrt(max(va, 0)) + lb["se_L"]
                    ent["leak_adjusted"] = {**fieller(a_ - lb["L"], b_, se_n ** 2, vb, cab), "L": lb["L"],
                                            "se_L": lb["se_L"], "L_population": leak_for_pop[pop],
                                            "rule": SHARE_ADJ_RULE}
            R["shares"][pop][arm] = ent
        a_, b_, va, vb, cab = stack_share_block(y[m], V["L_soft"][m], V["L_hard"][m], V["st7"][m])
        ent = {"raw": fieller(a_, b_, va, vb, cab)}
        lb = R["leak"]["lgbm"].get(leak_for_pop[pop])
        if lb is not None:
            se_n = np.sqrt(max(va, 0)) + lb["se_L"]
            ent["leak_adjusted"] = {**fieller(a_ - lb["L"], b_, se_n ** 2, vb, cab), "L": lb["L"], "se_L": lb["se_L"],
                                    "L_population": leak_for_pop[pop],
                                    "rule": SHARE_ADJ_RULE}
        R["shares"][pop]["stacking_only"] = ent
    R["reading"] = reading_rules(R)
    # descriptive extras
    R["parity_all_folds"] = {"max_abs_L_hard_minus_f5_v3": float(np.max(np.abs(V["L_hard"] - V["f5_v3"]))),
                             "spearman_L_hard_f5_v3": spearman(V["L_hard"], V["f5_v3"])}
    R["_V"], R["_y"], R["_rows"] = V, y, rows
    return R


def ebm_lists(C) -> dict:
    out = {}
    for arm in ("E_soft", "E_hard"):
        recs = [load_rec(C, f"{arm}_fold{k}") for k in range(1, 6)]
        lists = [r["ebm_features"] for r in recs]
        pairs = [[tuple(p) for p in r["pairs"]] for r in recs]
        union = sorted(set().union(*lists))
        upairs = sorted(set().union(*pairs))
        cnt = {f: sum(f in L for L in lists) for f in union}
        out[arm] = {"u": len(union), "q": len(upairs), "union_features": union, "union_pairs": upairs,
                    "folds_per_feature": dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))),
                    "overlap_counts": [[len(set(a) & set(b)) for b in lists] for a in lists],
                    "per_fold_features": {k + 1: L for k, L in enumerate(lists)},
                    "per_fold_pairs": {k + 1: [list(p) for p in P] for k, P in enumerate(pairs)},
                    "restored_per_fold": {k + 1: r["restored_columns"] for k, r in enumerate(recs)}}
    return out


def axis_label(name: str, block: str) -> str:
    if block == "base":
        if name.startswith("EXT_SOURCE_") and name.rsplit("_", 1)[-1].isdigit():
            return "raw value (wins. 1/99 %)"
        return "model scale: (x - median)/IQR, wins. 1/99 %, clip +-10"
    return f"raw value ({block} block)"


def plot_ebm_shapes(C, lists: dict, block_of: dict) -> tuple[list[str], dict]:
    """Shape functions of the deployable E_soft EBM (mean of the 5 fold models' logits): per feature in the union,
    (1/5) x sum over the fold models that contain it of its main-effect term; missing as its own bin, drawn for every
    feature whose missing bin had fit-row weight > 0 or a non-zero score in at least one fold model (restored base
    columns and natively missing columns of the other blocks)."""
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    models = [joblib.load(C.OUT / "models" / f"E_soft_fold{k}.joblib") for k in range(1, 6)]
    restored = set().union(*[set(v) for v in lists["E_soft"]["restored_per_fold"].values()])
    feats = lists["E_soft"]["union_features"]
    imp = {}
    for f in feats:
        s = 0.0
        for m in models:
            fn = list(m.feature_names_in_)
            if f in fn:
                s += float(m.term_importances()[m.term_features_.index((fn.index(f),))])
        imp[f] = s / len(models)
    order = sorted(feats, key=lambda f: (-imp[f], f))
    ncols = 5
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.5 * nrows), squeeze=False)
    blue, ink, ink2 = "#257de0", "#191919", "#666666"
    miss_info: dict = {}
    for ax, f in zip(axes.flat, order):
        cuts = []
        for m in models:
            fn = list(m.feature_names_in_)
            if f in fn:
                b = m.bins_[fn.index(f)][0]
                if not isinstance(b, dict):
                    cuts.extend(np.asarray(b, dtype=float).tolist())
        c = np.unique(np.asarray(cuts, dtype=float))
        if len(c) == 0:
            grid = np.array([0.0])
        else:
            span = (c[-1] - c[0]) or 1.0
            grid = np.r_[c[0] - 0.03 * span, (c[:-1] + c[1:]) / 2, c[-1] + 0.03 * span] if len(c) > 1 else \
                np.r_[c[0] - 0.5, c[0] + 0.5]
        val, miss, miss_folds, miss_w = np.zeros(len(grid)), 0.0, [], 0.0
        for k, m in enumerate(models, start=1):
            fn = list(m.feature_names_in_)
            if f not in fn:
                continue
            fi = fn.index(f)
            ti = m.term_features_.index((fi,))
            # bin 0 of a main-effect term is the missing bin (interpret 0.7.8): its fit-row weight and score
            w0, s0 = float(m.bin_weights_[ti][0]), float(m.term_scores_[ti][0])
            if w0 > 0 or s0 != 0:
                miss_folds.append(k)
                miss_w += w0
            Xg = np.zeros((len(grid) + 1, len(fn)))
            Xg[:-1, fi] = grid
            Xg[-1, fi] = np.nan
            et = m.eval_terms(Xg)[:, ti]
            val += et[:-1] / len(models)
            miss += et[-1] / len(models)
        draw_miss = f in restored or bool(miss_folds)
        if draw_miss:
            miss_info[f] = {"missing_score_deployable": float(miss), "folds_with_missing_bin": miss_folds,
                            "missing_bin_fit_weight_sum": miss_w, "restored_in_a_fold": f in restored,
                            "block": block_of.get(f, "?")}
        ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
        ax.step(grid, val, where="mid", color=blue, lw=1.8)
        if draw_miss:
            xm = grid[0] - 0.12 * ((grid[-1] - grid[0]) or 1.0)
            ax.plot([xm], [miss], marker="D", ms=6, color=blue, mec="white", mew=1.0, ls="none")
            y0, y1 = ax.get_ylim()
            high = miss > y0 + 0.75 * (y1 - y0)   # label below the point near the top (keeps the title clear)
            ax.annotate("missing", (xm, miss), xytext=(6, -4 if high else 6), textcoords="offset points",
                        fontsize=7, color=ink2, va="top" if high else "baseline")
        ax.set_title(f"{f}  (folds {lists['E_soft']['folds_per_feature'][f]}/5)", fontsize=8, color=ink)
        ax.set_xlabel(axis_label(f, block_of.get(f, "?")), fontsize=6.5, color=ink2)
        ax.tick_params(labelsize=7, colors=ink2)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    fig.supylabel("contribution to the logit (mean of the 5 fold EBMs)", fontsize=9, color=ink)
    fig.suptitle("Deployable EBM student (E_soft): shape functions on the model scale"
                 + ("  [SMOKE: 2 % rows, tiny budget]" if C.smoke else ""), fontsize=11, color=ink)
    fig.tight_layout(rect=(0.01, 0, 1, 0.98))
    outs = []
    for ext in ("png", "pdf"):
        p = C.OUT / "figures" / f"ebm_student_shapes.{ext}"
        tmp = _tmp(p).with_suffix(f".tmp.{ext}")
        fig.savefig(tmp, dpi=150)
        os.replace(tmp, p)
        outs.append(p.relative_to(C.out_root).as_posix())
    plt.close(fig)
    return outs, miss_info


def kaggle_description(S, which: str, x: float, h: float, L: float, u=None, q=None) -> str:
    tpl = S["kaggle_template"]
    m = re.search(r"\{(mean of 5 fold LightGBM[^|]*?) \| (mean of 5 fold EBMs.*?pairs\))\}", tpl)
    if not m:
        raise RuntimeError("Kaggle description template: alternatives not found")
    alt = m.group(1) if which == "lgbm" else m.group(2)
    d = tpl.replace(m.group(0), alt)
    if which == "ebm":
        d = d.replace("{u}", str(u)).replace("{q}", str(q))
    d = d.replace("{x}", f"{x:.5f}").replace("{h}", f"{h:.5f}").replace("{L}", f"{L:+.5f}")
    if "{" in d or len(d) > S["kaggle_max_chars"]:
        raise RuntimeError(f"Kaggle description invalid ({len(d)} chars): {d}")
    return d


def fmt_ci(f):
    if f is None:
        return None, None, None
    return f.get("ci_low"), f.get("ci_high"), f.get("ci")


def build_table(C, R, kag: dict) -> pd.DataFrame:
    S = C.S
    roles = {"L_soft": ("student", "LightGBM cross_entropy, 1,531 inputs", "st7 c_lr soft labels (p_k)"),
             "L_hard": ("student (hard control)", "LightGBM cross_entropy, 1,531 inputs", "y"),
             "E_soft": ("student", f"EBM, {S['ebm_K']} features + {S['ebm_interactions']} pairs per fold",
                        "st7 c_lr soft labels (p_k)"),
             "E_hard": ("student (hard control)", f"EBM, {S['ebm_K']} features + {S['ebm_interactions']} pairs per fold",
                        "y"),
             "st7": ("reference", "stack c_lr over 11 members (cross-fitted)", "y"),
             "U1": ("reference", "U1 tuned LightGBM, 3-seed bag", "y"),
             "f5_v3": ("reference (descriptive)", "LightGBM, 1,531 inputs, seed 42", "y")}
    hard_of = {"L_soft": "L_hard", "E_soft": "E_hard"}
    hyp_hard = {"L_soft": "H1", "E_soft": "H3"}
    hyp_ref = {"L_soft": ("H2", "st7"), "E_soft": ("H4", "U1")}
    learner = {"L_soft": "lgbm", "E_soft": "ebm"}
    desc_c = {"L_hard": "L_hard - f5_v3", "E_soft": "E_soft - L_soft"}
    rows = []
    for name in ("L_soft", "L_hard", "E_soft", "E_hard", "st7", "U1", "f5_v3"):
        M = R["metrics"][name]
        r = {"row": name, "role": roles[name][0], "model": roles[name][1], "target": roles[name][2]}
        for pop, pre in (("pooled", ""), ("tl2", "tl2_")):
            mm = M[pop] or {}
            for key, col in (("AUROC", "auroc"), ("PR-AUC", "pr_auc"), ("Brier", "brier"), ("ECE", "ece"),
                             ("Brier_platt", "brier_platt")):
                r[pre + col] = mm.get(key)
        for k in range(1, 6):
            r[f"auroc_fold{k}"] = M["per_fold_auroc"].get(k)

        def put(prefix, cname):
            c = R["contrasts"].get(cname)
            for pop, pre in (("pooled", ""), ("tl2", "tl2_")):
                v = (c or {}).get(pop) or {}
                r[f"{pre}{prefix}_delta"] = v.get("delta")
                r[f"{pre}{prefix}_se"] = v.get("se")
                r[f"{pre}{prefix}_p"] = v.get("p")
        if name in ARMS:
            put("vs_st7", f"{name} - st7")
            put("vs_u1", f"{name} - U1")
        if name in hard_of:
            put("vs_hard", f"{name} - {hard_of[name]}")
        if name in desc_c:
            r["descriptive_contrast"] = desc_c[name]
            put("desc", desc_c[name])
        if name in hyp_hard:
            t = R["tests"][hyp_hard[name]]
            r["test_vs_hard"] = hyp_hard[name]
            r["test_vs_hard_p_holm"] = t["p_holm"]
            r["test_vs_hard_label"] = t["label"]
            h, ref = hyp_ref[name]
            t = R["tests"][h]
            r["test_vs_ref"] = f"{h} ({name} - {ref})"
            r["test_vs_ref_p_holm"] = t["p_holm"]
            r["test_vs_ref_label"] = t["label"]
            r["test_vs_ref_tost_p"] = t["tost_p"]
            r["test_vs_ref_tost_label"] = t["tost_label"]
            for pop, pre in (("tl2", "leak_tl2_"), ("all_fold1", "leak_fold1_")):
                lb = R["leak"][learner[name]].get(pop) or {}
                r[pre + "L"] = lb.get("L")
                r[pre + "se_L"] = lb.get("se_L")
                r[pre + "D"] = lb.get("D")
                r[pre + "D_minus_L"] = lb.get("D_minus_L")
                r[pre + "D_minus_L_ci_low"] = lb.get("ci_low")
                r[pre + "D_minus_L_ci_high"] = lb.get("ci_high")
            a = R["leak_adjusted_tests"].get(h) or {}
            r["adj_vs_ref_tl2"] = a.get("adjusted")
            r["adj_vs_ref_se"] = a.get("se")
            r["adj_vs_ref_ci_low"] = a.get("ci_low")
            r["adj_vs_ref_ci_high"] = a.get("ci_high")
            r["adj_vs_ref_tost_p"] = a.get("tost_p")
            r["adj_vs_ref_tost_label"] = a.get("tost_label")
            r["adj_vs_ref_se_rule"] = a.get("se_rule")
            r["reading"] = R["reading"][hyp_hard[name]] + " | " + R["reading"][h]
        adj_pre = []
        if name in ARMS:
            for pop, pre in (("pooled", "share_"), ("tl2", "tl2_share_")):
                sh = R["shares"][pop][name]
                lo, hi, kind = fmt_ci(sh["raw"])
                r[pre + "est"], r[pre + "ci_low"], r[pre + "ci_high"], r[pre + "ci"] = \
                    sh["raw"]["estimate"], lo, hi, kind
                if "leak_adjusted" in sh:
                    la = sh["leak_adjusted"]
                    lo, hi, kind = fmt_ci(la)
                    r[pre + "adj_est"], r[pre + "adj_ci_low"], r[pre + "adj_ci_high"], r[pre + "adj_ci"] = \
                        la["estimate"], lo, hi, kind
                    r[pre + "adj_L"], r[pre + "adj_se_L"] = la["L"], la["se_L"]
                    r[pre + "adj_L_population"] = la["L_population"]
                    adj_pre.append(pre)
        if name == "L_soft":
            for pop, pre in (("pooled", "stack_share_"), ("tl2", "tl2_stack_share_")):
                sh = R["shares"][pop]["stacking_only"]
                lo, hi, kind = fmt_ci(sh["raw"])
                r[pre + "est"], r[pre + "ci_low"], r[pre + "ci_high"], r[pre + "ci"] = \
                    sh["raw"]["estimate"], lo, hi, kind
                if "leak_adjusted" in sh:
                    la = sh["leak_adjusted"]
                    lo, hi, kind = fmt_ci(la)
                    r[pre + "adj_est"], r[pre + "adj_ci_low"], r[pre + "adj_ci_high"], r[pre + "adj_ci"] = \
                        la["estimate"], lo, hi, kind
                    r[pre + "adj_L"], r[pre + "adj_se_L"] = la["L"], la["se_L"]
                    r[pre + "adj_L_population"] = la["L_population"]
                    adj_pre.append(pre)
        if adj_pre:
            # config evaluation.survival_share: the leak-adjustment rules are stated in the table
            r["share_adj_rule"] = (
                f"{SHARE_ADJ_RULE}; applies to {', '.join(p + 'adj_*' for p in adj_pre)}; L = fold-1 proxy leak "
                f"estimate of the {'LightGBM' if name.startswith('L') else 'EBM'} students (adj_L, adj_se_L): "
                "all_fold1 = L on all fold-1 rows (pooled shares), tl2 = L on the fold-1 TL2 rows (TL2 shares) "
                "(adj_L_population)")
        kg = kag.get(name) or {}
        r["kaggle_public"], r["kaggle_private"] = kg.get("public"), kg.get("private")
        r["kaggle_ref"], r["kaggle_source"] = kg.get("ref"), kg.get("source")
        msl = S["ebm_defaults"]["min_samples_leaf"]
        ebm_dup_note = EBM_DUP_TEMPLATE.format(msl=msl, half=f"{msl / 2:g}")
        r["notes"] = {"L_soft": "soft OOF AUROC optimistic (member leak not removed); see leak columns; "
                                "leak-adjustment rules in share_adj_rule and adj_vs_ref_se_rule",
                      "E_soft": "soft OOF AUROC optimistic (member leak not removed); see leak columns; "
                                "leak-adjustment rules in share_adj_rule and adj_vs_ref_se_rule; " + ebm_dup_note,
                      "L_hard": "same code, rows, split, settings and seed as L_soft; target y",
                      "E_hard": "same code, rows, bags, settings and seed as E_soft; target y; free of member leak; "
                                + ebm_dup_note,
                      "st7": "teacher; test vector from an all-row combiner",
                      "U1": "u1_bag3 of the U1 Kaggle run", "f5_v3": "descriptive reference"}[name]
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 9. Kaggle
def kaggle_refs_from_ledger(S) -> dict:
    t = pd.read_csv(LEDGER)
    names = {"st7": "st7", "f5_v3": "f5_v3", "U1": "LightGBM tuned U1, 3-seed bag"}
    out = {}
    for key, model in names.items():
        sub = t[(t["model"] == model) & t["public_lb"].notna()]
        row = sub.iloc[0] if len(sub) else None
        pub = round(float(row["public_lb"]), 5) if row is not None else None
        prv = round(float(row["private_lb"]), 5) if row is not None else None
        cfg = [round(float(v), 5) for v in S["kaggle_refs"][key]]
        out[key] = {"public": pub, "private": prv, "config": cfg, "matches_config": [pub, prv] == cfg,
                    "source": "tables/kaggle_submissions.csv (first row of this model)", "ref": None}
    return out


def write_submission(path: Path, ids, p) -> bool:
    """Write only when the content changes (keeps the mtime, hence the state key, stable on reruns)."""
    text = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": p}).to_csv(index=False, lineterminator="\n")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    save_text(path, text)
    return True


def kaggle_step(C, subs: dict) -> dict:
    from scripts.push import kaggle_watch
    S = C.S
    out = {}
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    for name, (f, cv, desc) in subs.items():
        key = f"distil:{name}@{int(f.stat().st_mtime)}"
        if key in state:
            v = state[key]
            out[name] = {"key": key, "public": v.get("public"), "private": v.get("private"), "ref": v.get("ref"),
                         "status": "already submitted (state key present)"}
            log(f"kaggle {name}: already submitted ({key})")
            continue
        log(f"kaggle {name}: submit {f.name} ({len(desc)} chars)")
        row = kaggle_watch.submit(f, desc)
        ref = str(row.get("ref"))
        rel = f.relative_to(ROOT).as_posix()
        ledger_txt = LEDGER.read_text(encoding="utf-8")
        if f"Kaggle ref {ref};" not in ledger_txt:
            if not ledger_txt.endswith("\n"):
                raise RuntimeError("tables/kaggle_submissions.csv does not end with a newline; not appended")
            with open(LEDGER, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([
                    f"{name} (OOF = leak upper bound)", "revision", f"{cv:.6f}", row.get("publicScore"),
                    row.get("privateScore"),
                    f"Kaggle CLI late submission {row.get('date')} UTC (user approval {S['approval_date']}: "
                    f"'{S['approval_quote']}'); scores read back via kaggle competitions submissions",
                    f"File {rel}; Kaggle ref {ref}; {desc}"])
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        state[key] = {"file": str(f), "public": row.get("publicScore"), "private": row.get("privateScore"),
                      "ref": row.get("ref"), "cv": cv}
        tmp = _tmp(STATE)
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, STATE)
        out[name] = {"key": key, "public": row.get("publicScore"), "private": row.get("privateScore"), "ref": ref,
                     "date": row.get("date"), "status": "submitted"}
        log(f"kaggle {name}: public {row.get('publicScore')} private {row.get('privateScore')} ref {ref}")
    return out


# ----------------------------------------------------------------------------- 10. main
def env_info(C) -> dict:
    import interpret
    import lightgbm
    import pyarrow
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__, "lightgbm": lightgbm.__version__, "interpret": interpret.__version__,
            "pyarrow": pyarrow.__version__, "config_python_line_versions": C.S["env_ref_versions"],
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                           "OPENBLAS_NUM_THREADS")},
            "lgbm_n_jobs": C.n_jobs, "ebm_n_jobs": C.ebm_n_jobs}


def write_summary(C, R, extra) -> None:
    body = {k: v for k, v in R.items() if not k.startswith("_")}
    save_json(C.OUT / "summary.json", {**extra, **body})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-jobs", type=int, default=None, help="LightGBM n_jobs (default: config, 16); EBM uses "
                                                             "min(config EBM n_jobs, this)")
    ap.add_argument("--out-root", default=str(ROOT), help="root of every output path (default: repository)")
    ap.add_argument("--smoke", action="store_true", help="2 %% stratified rows, tiny budgets; never submits")
    ap.add_argument("--no-submit", action="store_true", help="skip the Kaggle step")
    ap.add_argument("--accept-gate", action="store_true",
                    help="continue past a fold-1 time-gate stop (only after the user's go-ahead); never skips a "
                         "failed check")
    ap.add_argument("--reuse-other-config", action="store_true",
                    help="resume although fits / teacher / passed gate were recorded under another config version "
                         "(only if the committed amendment states that earlier fits are kept); they are listed in "
                         "summary.json config.from_other_config")
    a = ap.parse_args(argv)
    t_start = time.strftime("%Y-%m-%dT%H:%M:%S")
    CODE.clear()
    CODE.update(code_hashes())
    log(f"code: {CODE_FILES[0]} sha256 {(CODE[CODE_FILES[0]] or '?')[:16]}..., "
        f"{sum(v is not None for v in CODE.values())} of {len(CODE)} code files hashed")
    cfg, text, cinfo = config_guard()
    CONFIG.clear()
    CONFIG.update({"sha256": cinfo["sha256"], "git_blob_hash_object": cinfo["git_blob_hash_object"]})
    log(f"config {CONFIG_REL}: sha256 {cinfo['sha256'][:16]}..., blob {cinfo['git_blob_hash_object'][:12]}, "
        f"last commit {cinfo['last_commit'][:60]}")
    S = read_settings(cfg, text)
    out_root = Path(a.out_root).resolve()
    in_repo = out_root == ROOT.resolve() or ROOT.resolve() in out_root.parents
    if a.smoke and in_repo:
        log("REFUSED: --smoke needs --out-root outside the repository; exit 2")
        return EXIT_GUARD
    if not a.smoke and out_root != ROOT.resolve() and in_repo:
        log("REFUSED: a non-default --out-root must lie outside the repository; exit 2")
        return EXIT_GUARD
    C = Ctx()
    C.S, C.smoke, C.out_root, C.accept_gate = S, a.smoke, out_root, a.accept_gate
    C.OUT = out_root / OUT_REL
    for sub in ("parts", "models", "leak_c", "figures"):
        (C.OUT / sub).mkdir(parents=True, exist_ok=True)
    if not acquire_lock(C.OUT):
        return EXIT_GUARD
    n_jobs = a.n_jobs if a.n_jobs is not None else S["lgbm_n_jobs"]
    C.n_jobs = min(n_jobs, 2) if a.smoke else n_jobs
    C.ebm_n_jobs = 1 if a.smoke else min(S["ebm_n_jobs"], n_jobs)
    C.budget = dict(SMOKE_BUDGET) if a.smoke else {"max_estimators": S["lgbm"]["max_estimators"],
                                                   "patience": S["lgbm"]["patience"], "ebm_max_rounds": None,
                                                   "leak_trees": S["leak_trees"]}
    submit_ok = not a.smoke and not a.no_submit and out_root == ROOT.resolve()
    C.v2, C.sel_cache, C.smoke_checks = None, {}, {}
    C.block_of = block_of_map(S, 1)
    sv = settings_vs_code(S)
    bad = [r for r in sv if r["enforced"] and not r["ok"]]
    for r in sv:
        if not r["ok"]:
            log(f"settings vs code: {r['setting']}: config {r['config']} vs code {r['code']} "
                f"({'ENFORCED' if r['enforced'] else 'recorded'})")
    if bad:
        save_json(C.OUT / "settings_failure.json", {"failed": bad, "all": sv})
        log(f"SETTINGS: {len(bad)} enforced mismatch(es); settings_failure.json; exit 2")
        return EXIT_GUARD
    log(f"settings: {len(sv)} compared with code/files, enforced ones ok; smoke={a.smoke}, LightGBM n_jobs "
        f"{C.n_jobs}, EBM n_jobs {C.ebm_n_jobs}, budget {C.budget}, submit={submit_ok}")
    # resume under another config version: refused before any data is read unless --reuse-other-config
    other_cfg0 = other_config_versions(C.OUT)
    if other_cfg0:
        log(f"CONFIG VERSION: {len(other_cfg0)} reusable fit(s)/stage(s) in {C.OUT} recorded under another config "
            f"version than the current one ({short_cfg(CONFIG)}): "
            + "; ".join(f"{k} ({short_cfg(v)})" for k, v in sorted(other_cfg0.items())))
        if not a.reuse_other_config:
            log(f"REFUSED: resuming would mix fits made under two config versions. Move {C.OUT} aside (or delete "
                "every listed record) to rerun under the current config, or, only if the committed amendment states "
                f"that the earlier fits are kept, rerun with --reuse-other-config; exit {EXIT_GUARD}")
            return EXIT_GUARD
        log("CONFIG VERSION: reused because --reuse-other-config was given (summary.json config.from_other_config)")
    INTERP.extend([
        "Settings are parsed from configs/st7_distill.yaml (YAML values plus regular expressions over its prose); "
        "values the config calls unchanged/defaults are compared with TunedLightGBMClassifier, "
        "ExplainableBoostingClassifier, stack_multi.C_FIXED and the f5_v3 / s_y_ll2 run files (exit 2 on mismatch).",
        "'runs/<tag>' in the config is read as results/push/runs/<tag> (where run_push writes).",
        "Reference AUROCs (alignment checks): the |diff| < 1e-9 tolerance is applied against the full-precision "
        "source values the config cites (st7 summary.json combiners.c_lr.auroc and u1_auroc_same_rows, "
        "stack_hier.json arms.c_lr.tl2_auroc); the 7-decimal numbers written in the config are checked to "
        "rounding precision (|diff| < 5e-8). The f5_v3 reference is descriptive (reported, not enforced).",
        "Members: per tag and fold the seeds of st7 summary.json member_folds; the run files are averaged and logit "
        "transformed exactly as stack_multi.load_run_member/build_members; nn via stack_multi.load_nn_member.",
        "L students: LGBMRegressor(objective cross_entropy) with the U1 parameters; reg_alpha 0 and max_depth -1 "
        "(not listed in the config) are TunedLightGBMClassifier's defaults; metric 'auc' as in U1; the inner holdout "
        "labels passed to LightGBM are y, so early stopping is AUC against y.",
        "Fold matrices: run_push.block_matrices per block, columns concatenated as run_push does (all blocks are "
        "float32, so the result is bit-identical); --smoke selects rows after loading.",
        "EBM bags: b = 0..7, random_state seed + b; the restorability check uses the first copy of a flag "
        "(copies_identical is recorded); 'repeated names: first kept' is applied to all candidates; restoration "
        "uses equality with the fit-row larger flag value (rows of valid/test outside the fit pair are counted).",
        "EBM selection is computed from the saved L_hard model string (lgb.Booster(model_str)) so fresh and resumed "
        "runs use the same gains; ranking via s4_ebm.top_k_by_gain on the candidate scores (ties by column index).",
        "EBM test vector: per fold decision_function, mean over the 5 folds, then expit; OOF probabilities from "
        "predict_proba. LightGBM test: mean of the 5 fold probabilities.",
        "Leak calibration: proxy teacher = TunedLightGBMClassifier(learning_rate 0.05)._booster(821), i.e. the "
        "s_y_ll2 refit stage (U1 parameters, LGBMClassifier, seed 42, no early stopping); soft targets = its "
        "predict_proba; E leak students use fold 1's feature list and bags. Each of the 8 proxy teachers is saved "
        "like the other boosters: models/leak_teacher_<kind>_j<j>.txt (model_to_string), its predictions in "
        "leak_c/leak_teacher_<kind>_j<j>.npz.",
        "EBM soft-label duplication (E_soft and both leak_E students): the copies (x, 1) with weight t and (x, 0) "
        "with weight 1 - t keep the loss, gradient, hessian (t + (1 - t) = 1, so min_hessian is unchanged), the "
        "intercept and the bag weights equal to the cross-entropy to t, but EBM's count-based min_samples_leaf (4) "
        "counts the duplicated rows, so in E_soft and the leak_E students it acts as about 2 original rows, against "
        "4 in E_hard (t = y keeps one copy per row). This is a small non-target difference between the H3 arms; L_ebm "
        "is not affected (both leak_E students are duplicated). The fit is not changed (the pre-specified "
        "duplication design); the table notes of E_soft and E_hard say so.",
        "Teacher selection: st7 / c_lr was itself chosen on pooled cross-fitted OOF AUROC over all rows and folds "
        "(results/push/stack/st7/summary.json rule: highest cross-fitted pooled AUROC if it beats the best single "
        "member with DeLong p < 0.05). The combiner refit (e1) removes the combiner weights' use of fold-k labels, "
        "not this choice, so the soft OOF AUROCs carry a further small optimism that the config's "
        "leakage.channels (i)-(iii) do not list.",
        "Platt map fitted on all OOF rows of the other 4 folds (not only TL2) and evaluated on all rows and on the "
        "TL2 rows; logit = stack_multi.logit (clip 1e-7) for every vector.",
        "Survival-share leak adjustment: pooled shares subtract L on all fold-1 rows, TL2 shares subtract L on the "
        "fold-1 TL2 rows; the stacking-only share is adjusted with L_lgbm as well.",
        "TOST for H2/H4 on the TL2 DeLong delta/SE (primary); the pooled TOST p is reported as descriptive.",
        "A Holm p-value that cannot be computed counts as p = 1.",
        "Per-fit predictions for resumption live in results/revision/r6_n2/parts/ (with the fit records), figures "
        "in results/revision/r6_n2/figures/ (the config describes the EBM figures but lists no path).",
        "Check failures (alignment, teacher, parity) stop at the point of detection with gate.json and exit 3; the "
        "time gate is evaluated after the leak stage; elapsed includes the seconds of fits skipped on resume.",
        "--n-jobs sets LightGBM n_jobs; EBM uses min(8, n_jobs). --accept-gate (not in the task CLI list) lets a "
        "rerun continue past a time-gate stop after the user's go-ahead; it never skips a failed check.",
        "Config versions on resume: fits, teacher and a passed gate recorded under another config version (sha256 / "
        "git blob id of configs/st7_distill.yaml) refuse a resume (exit 2) unless --reuse-other-config (not in the "
        "task CLI list) is given, to be used only if the committed amendment states that the earlier fits are kept; "
        "reused ones are listed in summary.json config.from_other_config.",
        "Kaggle submission and both ledgers only with the default --out-root (never with --smoke / --no-submit); "
        "submission CSVs are rewritten only when their content changes, so the state key stays stable; a ledger row "
        "is not appended twice for the same Kaggle ref; a non-finite x, h or L stops the Kaggle step before any "
        "upload (exit 4), so 'nan' never reaches the public description.",
        "The deployable EBM is kept as its 5 fold models: the mean of their logits is exactly one additive model on "
        "the union of the 5 feature and pair lists (u, q in ebm_lists; the Kaggle text uses E_soft's u, q; E_hard "
        "shares the feature lists, its pairs may differ); no merged EBM object is written. The shape figure "
        "(figures/ebm_student_shapes.{png,pdf}) shows per feature (1/5) x the sum of its main-effect term over the "
        "fold models that contain it; the missing point (the missing bin, averaged in the same way) is drawn for every "
        "feature whose missing bin had fit-row weight > 0 or a non-zero score in at least one fold model: restored "
        "base columns and natively missing columns of the v2 / ll / lpd / ll2 blocks (summary.json "
        "ebm_shape_missing_bins).",
        "Shape-figure axes: EXT_SOURCE_<n> base columns are labelled 'raw value (wins. 1/99 %)': FoldFeatures skips "
        "the robust scaling for them but still clips every column to the fit-row 1/99 percentiles "
        "(src/preprocessing.py:583-584 fit, :690 transform, :674-676 keeps the clipped raw values); the config's "
        "'EXT_SOURCE_* raw' is read as raw after that winsorising. Other base columns: model scale; other blocks: raw "
        "value of the block.",
        "Package versions: the config lists them in the comment of its python: line (dropped by YAML), so the "
        "lightgbm, scikit-learn, interpret and pyarrow reference versions are read from the raw config text; they are "
        "compared with the environment and recorded (settings_vs_code, versions), not enforced.",
        "fits.jsonl holds every fit record (4 arms x 5 folds and the 12 leak-stage fits), rewritten after each fit.",
        "Kaggle reference scores for st7, f5_v3 and U1 in the table are read from the first ledger row of each "
        "model and compared with the config's kaggle_references (summary.json kaggle.references_from_ledger).",
        "Smoke: train rows = train_test_split(train_size floor(2 % of 307,511), stratify y, random_state 42); test "
        "rows = 2 % random (seed 42); EBM n_jobs 1 (in process, one Python process); teacher/parity/time checks are "
        "reported but not enforced; alignment checks run on the full data and are enforced.",
    ])

    # ---- S0
    with Timer("S0_checks_teacher"):
        D = load_inputs(S)
        C.D = D
        checks, Z, mnames, mnotes = alignment_checks(S, D)
        C.checks = checks
        failed = [c["name"] for c in checks if c["enforced"] and not c["ok"]]
        save_json(C.OUT / "parts" / "s0_alignment.json", {"checks": checks, "member_notes": mnotes})
        if failed:
            gate_stop(C, "S0 alignment", f"alignment check(s) failed: {failed}", {"checks": checks})
        T, tfits, tcode = teacher_e1(S, D, Z, C.OUT)
        C.T = T
        C.teacher_checks = teacher_check(S, D, T)
        if not all(t["ok"] for t in C.teacher_checks) and not a.smoke:
            gate_stop(C, "S0 teacher", "teacher combiner-refit check failed", {"teacher": C.teacher_checks})
        del Z
    n, nte = len(D["y"]), len(D["test_ids"])
    if a.smoke:
        from sklearn.model_selection import train_test_split
        keep = np.sort(train_test_split(np.arange(n), train_size=int(SMOKE_FRAC * n), stratify=D["y"],
                                        random_state=S["seed"])[0])
        tsel = np.sort(np.random.default_rng(S["seed"]).choice(nte, int(SMOKE_FRAC * nte), replace=False))
        insel = np.zeros(n, bool)
        insel[keep] = True
        C.sel = {k: (np.flatnonzero(insel[tr]), np.flatnonzero(insel[va]), tsel)
                 for k, (tr, va) in enumerate(D["folds"], start=1)}
        log(f"smoke: {len(keep)} train rows ({int(D['y'][keep].sum())} pos), {len(tsel)} test rows")
    else:
        C.sel = {k: (slice(None), slice(None), slice(None)) for k in range(1, 6)}
    C.parity = None

    # ---- fold 1 + leak stage + gate
    F = None
    need1 = not all(done(C, f"{arm}_fold1") for arm in ARMS) or not leak_done(C)
    if need1:
        F = load_fold(C, 1)
        with Timer("S1_S3_fold1_arms"):
            run_fold_arms(C, F)
        with Timer("S4_leak_fold1"):
            leak_stage(C, F)
    else:
        log("fold 1 and the leak stage: done earlier")
    if C.parity is None:
        C.parity = parity_check(C)
        if not C.parity["ok"] and not a.smoke:
            gate_stop(C, "fold 1 L_hard", "parity check failed (code path)", C.parity)
    gate_prev = json.loads((C.OUT / "gate.json").read_text(encoding="utf-8")) if (C.OUT / "gate.json").exists() else {}
    if gate_prev.get("decision") == "passed" and gate_prev.get("stage") == "fold-1 gate":
        gate = gate_prev
        gdiff = code_diff(gate_prev.get("code_sha256"))
        gcdiff = config_diff(gate_prev.get("config_version"))
        log("gate: passed earlier (gate.json)" + (f"; CODE VERSION: written under other code (differs: {gdiff})"
                                                   if gdiff else "")
            + (f"; CONFIG VERSION: written under another config ({short_cfg(gcdiff)})" if gcdiff else ""))
    else:
        gate = fold1_gate(C)
    del F
    gc.collect()

    # ---- folds 2-5
    with Timer("S1_S3_folds2_5"):
        for k in range(2, 6):
            if all(done(C, f"{arm}_fold{k}") for arm in ARMS):
                for arm in ARMS:
                    skip_note(C, f"{arm}_fold{k}")
                continue
            F = load_fold(C, k)
            run_fold_arms(C, F)
            del F
            gc.collect()
    C.v2 = None
    gc.collect()

    # ---- S5 analysis
    with Timer("S5_analysis_files"):
        vec, tests = assemble(C)
        R = analyse(C, vec)
        lists = ebm_lists(C)
        R["ebm_lists"] = lists
        R["ebm_selection_per_fold"] = {k: json.loads((C.OUT / "parts" / f"ebm_select_fold{k}.json").read_text(
            encoding="utf-8")) for k in range(1, 6)}
        figs, R["ebm_shape_missing_bins"] = plot_ebm_shapes(C, lists, C.block_of)
        x_l = R["metrics"]["L_soft"]["pooled"]["AUROC"]
        h_l = R["metrics"]["L_hard"]["pooled"]["AUROC"]
        x_e = R["metrics"]["E_soft"]["pooled"]["AUROC"]
        h_e = R["metrics"]["E_hard"]["pooled"]["AUROC"]
        L_l = (R["leak"]["lgbm"].get("tl2") or {}).get("L", float("nan"))
        L_e = (R["leak"]["ebm"].get("tl2") or {}).get("L", float("nan"))
        u, q = lists["E_soft"]["u"], lists["E_soft"]["q"]
        desc = {"n2_lgbm_student": kaggle_description(S, "lgbm", x_l, h_l, L_l),
                "n2_ebm_student": kaggle_description(S, "ebm", x_e, h_e, L_e, u, q)}
        test_ids = D["test_ids"][C.sel[1][2]]
        sub_files = {"n2_lgbm_student": C.OUT / "submission_n2_lgbm_student.csv",
                     "n2_ebm_student": C.OUT / "submission_n2_ebm_student.csv"}
        changed = {"n2_lgbm_student": write_submission(sub_files["n2_lgbm_student"], test_ids, tests["L_soft"]),
                   "n2_ebm_student": write_submission(sub_files["n2_ebm_student"], test_ids, tests["E_soft"])}
        kag = kaggle_refs_from_ledger(S)
        cv = {"n2_lgbm_student": x_l, "n2_ebm_student": x_e}
        kaggle_info = {"descriptions": desc, "description_chars": {k: len(v) for k, v in desc.items()},
                       "files": {k: v.relative_to(out_root).as_posix() for k, v in sub_files.items()},
                       "file_rewritten": changed, "references_from_ledger": kag,
                       "submit": submit_ok, "hard_controls_submitted": False}
        if not submit_ok:
            kaggle_info["status"] = ("skipped: smoke" if a.smoke else "skipped: --no-submit" if a.no_submit
                                     else "skipped: non-default --out-root")
        tbl = build_table(C, R, kag)
        save_text(out_root / TABLE_REL, tbl.to_csv(index=False, lineterminator="\n"))
        timings_fit, other_code = {}, {}
        if tcode.get("differs_from_current"):
            other_code["teacher_e1"] = tcode["differs_from_current"]
        gd = code_diff(gate.get("code_sha256"))
        if gd:
            other_code["gate"] = gd
        for p in sorted((C.OUT / "parts").glob("*.json")):
            if p.name.startswith(("teacher_", "ebm_select", "s0_")):
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            timings_fit[r["fit"]] = r.get("seconds")
            d = code_diff(r.get("code_sha256"))
            if d:
                other_code[r["fit"]] = d
        if other_code:
            log(f"CODE VERSIONS: {len(other_code)} fit(s)/stage(s) recorded under other code: {sorted(other_code)} "
                "(summary.json code.from_other_code)")
        other_cfg = other_config_versions(C.OUT)
        if other_cfg:
            log(f"CONFIG VERSIONS: {len(other_cfg)} fit(s)/stage(s) recorded under another config version: "
                f"{sorted(other_cfg)} (summary.json config.from_other_config)")
        config_out = {**cinfo, "version": dict(CONFIG), "from_other_config": other_cfg,
                      "mixed_versions": bool(other_cfg), "reuse_other_config_flag": bool(a.reuse_other_config),
                      "rule": "every fit record, the teacher, parts/ebm_select_fold<k>.json and gate.json carry the "
                              "config version (sha256, git blob id); a resume with reusable fits, teacher or passed "
                              "gate under another version is refused (exit 2) unless --reuse-other-config is given; "
                              "reused ones are listed in from_other_config"}
        extra = {"phase": "R6 N2", "script": "scripts/revision/r6_n2_distill.py", "started_at": t_start,
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke": a.smoke,
                 "smoke_budget": C.budget if a.smoke else None, "out_root": out_root.as_posix(),
                 "config": config_out, "settings": S, "settings_vs_code": sv, "versions": env_info(C),
                 "git": {"commit": git("rev-parse", "HEAD").strip(),
                         "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip()},
                 "alignment_checks": checks, "member_notes": mnotes, "teacher": {
                     "design": "e1 (combiner refit per outer fold k and each j != k on folds outside {j, k})",
                     "checks": C.teacher_checks, "n_fits": len(tfits), "fits": tfits, "provenance": tcode},
                 "code": {"files": code_provenance(), "current_sha256": dict(CODE),
                          "from_other_code": other_code, "mixed_versions": bool(other_code),
                          "rule": "fits, teacher and gate recorded under code whose sha256 differs from the current "
                                  "files are listed (resume reuses them; disclosed, not refused)"},
                 "parity": C.parity, "gate": gate, "smoke_checks": C.smoke_checks,
                 "timings_stage_s": TIMINGS, "timings_fit_s": timings_fit,
                 "resume": {"process_started_at": t_start, "fits_skipped_in_this_process": list(SKIPPED_FITS),
                            "n_fits_skipped": len(SKIPPED_FITS),
                            "skipped_fit_seconds": round(SKIPPED_FIT_SECONDS[0], 1),
                            "teacher_resumed": bool(tcode.get("resumed")),
                            "gate_reused": gate is gate_prev,
                            "note": "summary.json describes the last process: timings_stage_s cover this process "
                                    "only; the seconds of every fit (also those reused here) are in timings_fit_s "
                                    "and fits.jsonl"},
                 "kaggle": kaggle_info, "figures": figs,
                 "outputs": {"table": TABLE_REL.as_posix(), "dir": OUT_REL.as_posix()},
                 "deviations_or_interpretations": INTERP}
        write_summary(C, R, extra)
    log(f"analysis written: {OUT_REL.as_posix()}/summary.json, {TABLE_REL.as_posix()}")
    for h in ("H1", "H2", "H3", "H4"):
        log(f"reading {h}: {R['reading'][h]}")

    # ---- Kaggle
    if submit_ok:
        try:
            desc_vals = {"x_lgbm": x_l, "h_lgbm": h_l, "L_lgbm": L_l, "x_ebm": x_e, "h_ebm": h_e, "L_ebm": L_e}
            bad_vals = sorted(k for k, v in desc_vals.items() if v is None or not np.isfinite(float(v)))
            if bad_vals:   # never write 'nan' into the public Kaggle text
                raise RuntimeError(f"non-finite value(s) for the Kaggle descriptions: {bad_vals}; nothing uploaded")
            subs = {nm: (sub_files[nm], float(cv[nm]), desc[nm]) for nm in ("n2_lgbm_student", "n2_ebm_student")}
            kres = kaggle_step(C, subs)
        except Exception as e:  # noqa: BLE001
            kaggle_info["status"] = f"failed: {e}"
            write_summary(C, R, extra)
            log(f"KAGGLE FAILED: {e}; exit {EXIT_KAGGLE} (rerun resumes; submit de-duplicates)")
            return EXIT_KAGGLE
        kaggle_info["status"] = "done"
        kaggle_info["results"] = kres
        kag2 = dict(kag)
        kag2["L_soft"] = {"public": kres["n2_lgbm_student"]["public"], "private": kres["n2_lgbm_student"]["private"],
                          "ref": kres["n2_lgbm_student"]["ref"], "source": "this run"}
        kag2["E_soft"] = {"public": kres["n2_ebm_student"]["public"], "private": kres["n2_ebm_student"]["private"],
                          "ref": kres["n2_ebm_student"]["ref"], "source": "this run"}
        tbl = build_table(C, R, kag2)
        save_text(out_root / TABLE_REL, tbl.to_csv(index=False, lineterminator="\n"))
        extra["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_summary(C, R, extra)
    log(f"done; peak memory {mem()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
