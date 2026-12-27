"""R6 N1: post-hoc analyses A-F for st7 (final model) side by side with U1 (u1_bag3). Analysis only.

No training, no test predictions, no test features, no Kaggle API. The pre-specification is
configs/st7_posthoc.yaml (committed in c447f03 before any N1 run); every setting is read from it (lists via
YAML, numbers inside the prose via a regex that must match, else exit 2). The helper functions the config names
(file:line) are imported and called; main(), run(), load() and posthoc() of those modules are never called
(they write into results/, docs/qa or tables/main_metrics_full.csv).

Order of the run
  0. provenance at start: SHA-256 and git blob id of this script;
  1. config guard: exit 2 before reading data if the config is untracked, listed by `git status --porcelain`,
     differs from the bytes at git HEAD (after CRLF -> LF), or has commits after its prereg commit while
     `amendments` is empty; git HEAD at that moment is recorded (git.commit_at_start), the settings are parsed
     from the HEAD bytes, and the config's SHA-256 and git blob id are recorded;
     then the SHA-256 of every input and parity target, taken before the adapter reads them;
  2. adapter frame (meta train_ids order) + alignment checks: any failure -> alignment_failure.json, exit 2;
     plus informational row-order checks (each file's SK_ID_CURR in stored order vs train_ids; never a stop);
  3. analyses A (calibration), B (cross-fitted recalibration), C (80 % approval, bootstrap, tests T1-T2 with
     Holm m = 2), D (H7 subgroups), E (I8 prior shift), F (F3 conformal reject option), thresholds table;
     an in-memory diagnostic compares every calib_intercept / calib_slope (sklearn lbfgs, tol 1e-4) with the
     exact MLE and finds, per table, the decimals at which the rounded values agree (summary.json diagnostics;
     an addition, not pre-specified; no table value changes);
     the F3 all-rows re-driver check and the internal consistency checks are logged; any failure of a fatal
     check -> f3_redriver_failure.json / checks_failure.json, exit 2, before any table is written;
  4. parity checks (U1 and the H7 / F3 code paths through the same code vs the existing files): a failing
     deterministic value or count -> parity_failure.json, exit 2, before any table is written;
     every *_failure.json records the input and parity-target SHA-256 at start, the smoke flag, and which
     existing outputs in the output folders come from an earlier run (its started_utc);
  5. tables/st7_posthoc_*.csv (each analysis table with a `status` column, tested / descriptive, and, where the
     config lists same-rows fits with labels, a `same_rows_fit_columns` column), figures/st7_reliability*.{pdf,png},
     figures/st7_f3_conformal.{pdf,png}, results/revision/r6_n1/{summary.json, f3_per_repeat.csv}; the end-of-run
     git HEAD, script, config, input and parity-target hashes are compared with the start values and any
     mismatch is listed in summary.json provenance_flags; on success, *_failure.json files that this script
     wrote in an earlier failed run are removed from the output folder (listed in run.log and summary.json).

Run from the repository root (one process, one core):
  mkdir -p results/revision/r6_n1 && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe scripts/revision/r6_n1_st7_posthoc.py \\
    > results/revision/r6_n1/run.log 2>&1
Smoke run (never the reported result; outputs under --out-root, which must not be the repository or lie
inside it):
  ... r6_n1_st7_posthoc.py --smoke --out-root <scratch dir> [--smoke-frac 0.05]
  stratified row sample (seed 42) after the alignment checks, reduced bootstrap / repeat counts, parity checks
  reported but not enforced.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"          # one core: R2 and the user's own app share this machine

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import textwrap  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG_REL = "configs/st7_posthoc.yaml"
SCRIPT_REL = "scripts/revision/r6_n1_st7_posthoc.py"
OUT_DIR_REL = "results/revision/r6_n1"
REF = "u1_bag3"
CONTRAST = "st7 - u1_bag3"
RAW_COLS = ["SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "NAME_CONTRACT_TYPE",
            "NAME_EDUCATION_TYPE", "AMT_CREDIT"]
FIG_W = 6.27                       # report text width (in); figures are placed at 100 %, so font sizes are final
FS_MIN = 7.0
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_ST7, C_U1, C_3 = "#257de0", "#f47230", "#00b894"
F3_DODGE, F3_TARGET_HALF = 0.004, 0.012   # F3 coverage panel: class x offset, half-width of the target bar
SMOKE = {"A_n_boot": 20, "C_n_boot": 50, "D_n_boot": 20, "F_n_repeats": 3}
CANONICAL_COMMAND = ("mkdir -p results/revision/r6_n1 && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                     "PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe scripts/revision/r6_n1_st7_posthoc.py "
                     "> results/revision/r6_n1/run.log 2>&1")
# the only failure files this script writes (all in OUT_DIR_REL); a stale one is removed on success only if its
# content shows that this script wrote it
FAILURE_FILES = ("alignment_failure.json", "f3_redriver_failure.json", "checks_failure.json", "parity_failure.json")
# alignment checks of build_adapter that the config's alignment_checks do not list (they also exit 2)
EXTRA_ALIGNMENT_CHECKS = ("every row in one meta fold", "U1 u1_bag3 finite in (0, 1)")

# parity targets (config parity_checks.targets); each must be named in the config text
PARITY_FILES = {
    "posthoc_calibration_summary": "results/runs/20261206T014254Z_posthoc_full/calibration_summary.csv",
    "posthoc_calibration_bins": "results/runs/20261206T014254Z_posthoc_full/calibration.csv",
    "posthoc_summary": "results/runs/20261206T014254Z_posthoc_full/summary.json",
    "d3_overall": "results/findings/d3_calibration_shift/20261206T014442Z/d3_overall.csv",
    "u4_summary": "results/runs/20261206T013143Z_u4_blend_calibrate/summary.json",
    "main_metrics": "tables/main_metrics_full.csv",
    "qa_counts": "results/findings/qa_cost_80/20261214T000000Z/approve80_counts.csv",
    "qa_summary": "results/findings/qa_cost_80/20261214T000000Z/summary.json",
    "i8_calibration": "results/findings/i8_prior_shift_full/20261206T015334Z/prior_shift_calibration.csv",
    "i8_by_fold": "results/findings/i8_prior_shift_full/20261206T015334Z/prior_shift_by_fold.csv",
    "i8_thresholds": "results/findings/i8_prior_shift_full/20261206T015334Z/prior_shift_thresholds.csv",
    "i8_contract": "results/findings/i8_prior_shift_full/20261206T015334Z/contract_type_calibration.csv",
    "i8_contract_profit": "results/findings/i8_prior_shift_full/20261206T015334Z/contract_type_profit.csv",
    "h7_subgroups": "results/runs/20261205T161414Z_findings_h7_fairness/h7_subgroups.csv",
    "h7_gaps": "results/runs/20261205T161414Z_findings_h7_fairness/h7_gaps.csv",
    "h7_summary": "results/runs/20261205T161414Z_findings_h7_fairness/summary.json",
    "f3_smoke_pooled": "results/smoke/20261205T110028Z_findings_f3_conformal_reject_lightgbm/per_repeat_pooled.csv",
    "f3_smoke_by_alpha": "results/smoke/20261205T110028Z_findings_f3_conformal_reject_lightgbm/summary_by_alpha.csv",
    "gap_members": "results/push/analysis/gap_members.csv",
    "st7_summary": "results/push/stack/st7/summary.json",
}
PARITY_MENTION = {
    "posthoc_calibration_summary": "20261206T014254Z_posthoc_full/calibration_summary.csv",
    "posthoc_calibration_bins": "calibration.csv, model u1_bag3",
    "posthoc_summary": "posthoc_full summary.json models.u1_bag3.thresholds_by_fold",
    "d3_overall": "d3_calibration_shift/20261206T014442Z/d3_overall.csv",
    "u4_summary": "20261206T013143Z_u4_blend_calibrate/summary.json",
    "main_metrics": "tables/main_metrics_full.csv",
    "qa_counts": "qa_cost_80/20261214T000000Z approve80_counts.csv",
    "qa_summary": "crossfit80_thresholds_by_fold.u1_bag3",
    "i8_calibration": "i8_prior_shift_full/20261206T015334Z",
    "i8_by_fold": "i8_prior_shift_full/20261206T015334Z",
    "i8_thresholds": "i8_prior_shift_full/20261206T015334Z",
    "i8_contract": "i8_prior_shift_full/20261206T015334Z",
    "i8_contract_profit": "i8_prior_shift_full/20261206T015334Z",
    "h7_subgroups": "20261205T161414Z_findings_h7_fairness h7_subgroups.csv",
    "h7_gaps": "h7_gaps.csv",
    "h7_summary": "summary.json threshold",
    "f3_smoke_pooled": "per_repeat_pooled.csv",
    "f3_smoke_by_alpha": "summary_by_alpha.csv",
    "gap_members": "gap_members.csv",
    "st7_summary": "st7/summary.json combiners.c_lr.auroc",
}

T0 = time.perf_counter()
TIMINGS: dict[str, float] = {}


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:8.1f}s] {msg}", flush=True)


class Timer:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        log(f"{self.name}: start")
        return self

    def __exit__(self, *exc):
        TIMINGS[self.name] = round(time.perf_counter() - self.t, 1)
        log(f"{self.name}: done in {TIMINGS[self.name]:.1f}s")
        return False


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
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


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def earlier_outputs(out_root: Path, out_dir: Path, started: str) -> dict:
    """For a failure JSON: which outputs in the output folders come from an earlier run. A failed run writes no
    table, figure, f3_per_repeat.csv or summary.json, so any such file on disk is older; the earlier
    summary.json (if any) gives that run's started_utc and the SHA-256 it recorded for each file."""
    p = out_dir / "summary.json"
    base = {"this_run_started_utc": str(started),
            "this_run_wrote": "run.log (shell redirect) and this failure JSON only; no table, figure, "
                              "f3_per_repeat.csv or summary.json"}
    if not p.exists():
        return {**base, "earlier_summary_json": None,
                "note": "no summary.json from an earlier run in the output folder; any st7_posthoc_* table or "
                        "st7_* figure under this out-root is not from this run"}
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
        prev = s.get("run", {}).get("started_utc")
        outs = s.get("outputs", {}) or {}
        files = []
        for rel, sha in outs.items():
            q = out_root / rel
            files.append({"path": rel, "exists": q.exists(),
                          "sha256_equals_earlier_summary": (sha256_file(q) == sha) if q.exists() else None})
        return {**base, "earlier_summary_json": p.relative_to(out_root).as_posix(),
                "earlier_run_started_utc": prev, "earlier_run_smoke": s.get("smoke"),
                "earlier_run_script_sha256": (s.get("script") or {}).get("sha256"),
                "files_listed_by_earlier_summary": files,
                "note": f"the existing tables, figures, f3_per_repeat.csv and summary.json are from the earlier run "
                        f"started {prev}, not from this failed run (started {started})"}
    except Exception as e:  # noqa: BLE001
        return {**base, "earlier_summary_json": p.relative_to(out_root).as_posix(),
                "note": f"summary.json from an earlier run exists but could not be read ({type(e).__name__}: {e}); "
                        "the existing tables, figures and summary.json are not from this run"}


def remove_stale_failures(out_dir: Path) -> tuple[list[dict], list[dict]]:
    """On success: remove *_failure.json files in out_dir that this script wrote in an earlier failed run (name in
    FAILURE_FILES and content naming SCRIPT_REL). Any other *_failure.json is kept and reported."""
    removed, kept = [], []
    for p in sorted(out_dir.glob("*_failure.json")):
        info = {"path": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            ours = (p.name in FAILURE_FILES and isinstance(obj, dict)
                    and (obj.get("written_by") == SCRIPT_REL
                         or (isinstance(obj.get("script"), dict) and obj["script"].get("path") == SCRIPT_REL)))
            info["started_utc"] = obj.get("started_utc") if isinstance(obj, dict) else None
        except Exception as e:  # noqa: BLE001
            ours, info["read_error"] = False, f"{type(e).__name__}: {e}"
        if ours:
            p.unlink()
            removed.append(info)
        else:
            kept.append({**info, "reason": "not identified as written by this script; left in place"})
    return removed, kept


# ----------------------------------------------------------------------------- 0. provenance at start / end
def file_provenance(rel: str) -> dict:
    """SHA-256 of the bytes on disk, git blob id (git hash-object), tracked flag and git status of one file."""
    p = ROOT / rel
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT,
                             capture_output=True, text=True).returncode == 0
    return {"path": rel, "sha256": sha256_bytes(p.read_bytes()),
            "git_blob_hash_object": git("hash-object", "--", rel).strip(), "tracked": tracked,
            "git_status_porcelain": git("status", "--porcelain", "--", rel).strip()}


def hash_files(files: dict) -> dict:
    return {k: {"path": v, "sha256": sha256_file(ROOT / v), "bytes": (ROOT / v).stat().st_size}
            for k, v in files.items()}


def git_state() -> dict:
    try:
        return {"commit": git("rev-parse", "HEAD").strip(),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "status_porcelain": git("status", "--porcelain").splitlines()}
    except Exception as e:  # noqa: BLE001
        return {"commit": None, "branch": None, "status_porcelain": None, "error": f"{type(e).__name__}: {e}"}


# ----------------------------------------------------------------------------- 1. config guard + settings
def config_guard() -> tuple[dict, str, dict]:
    """Exit 2 (before any data is read) if the config is missing, untracked, modified (git status, or bytes that
    differ from git HEAD after CRLF -> LF, e.g. with assume-unchanged / skip-worktree set), or changed by a commit
    after its prereg commit while `amendments` is empty. git HEAD is resolved once (git.commit_at_start) and the
    settings are parsed from the config bytes of that commit."""
    path = ROOT / CONFIG_REL
    if not path.is_file():
        log(f"CONFIG GUARD: {CONFIG_REL} not found; exit 2")
        sys.exit(2)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", CONFIG_REL], cwd=ROOT,
                             capture_output=True, text=True).returncode == 0
    porcelain = git("status", "--porcelain", "--", CONFIG_REL).strip()
    if not tracked or porcelain:
        log(f"CONFIG GUARD: {CONFIG_REL} tracked={tracked}, git status --porcelain={porcelain!r}; exit 2")
        sys.exit(2)
    head_commit = git("rev-parse", "HEAD").strip()           # git.commit_at_start
    raw = path.read_bytes()
    head = subprocess.run(["git", "show", f"{head_commit}:{CONFIG_REL}"], cwd=ROOT, capture_output=True,
                          check=True).stdout
    norm = raw.replace(b"\r\n", b"\n")
    if norm != head:
        log(f"CONFIG GUARD: {CONFIG_REL} working copy (sha256 {sha256_bytes(raw)[:16]}, after CRLF -> LF "
            f"{sha256_bytes(norm)[:16]}) differs from git HEAD {head_commit[:12]} (sha256 {sha256_bytes(head)[:16]}) "
            f"although git status is clean (assume-unchanged / skip-worktree?); exit 2")
        sys.exit(2)
    import yaml
    text = head.decode("utf-8")                              # settings from the committed bytes
    cfg = yaml.safe_load(text)
    amendments = cfg.get("amendments") or []
    added = git("log", "--diff-filter=A", "--format=%H", head_commit, "--", CONFIG_REL).split()
    prereg = added[-1] if added else None                     # oldest commit that added the file
    later = (git("rev-list", f"{prereg}..{head_commit}", "--", CONFIG_REL).split() if prereg else [])
    if later and not amendments:
        log(f"CONFIG GUARD: {len(later)} commit(s) changed {CONFIG_REL} after its prereg commit {prereg[:12]} "
            f"({', '.join(c[:12] for c in later)}) but `amendments` is empty; exit 2")
        sys.exit(2)
    if len(later) > len(amendments):
        log(f"CONFIG GUARD WARNING: {len(later)} commit(s) after the prereg commit, {len(amendments)} amendment(s) "
            f"listed; recorded in summary.json")
    ls_v = git("ls-files", "-v", "--", CONFIG_REL).split()
    info = {"config": CONFIG_REL, "tracked": tracked, "git_status_porcelain": porcelain,
            "git_ls_files_v_tag": ls_v[0] if ls_v else None,
            "git_commit_at_guard": head_commit,
            "sha256": sha256_bytes(raw), "sha256_git_head_bytes": sha256_bytes(head),
            "working_copy_equals_git_head": raw == head,
            "working_copy_equals_git_head_after_crlf_to_lf": norm == head,
            "settings_parsed_from": f"git show {head_commit}:{CONFIG_REL} (bytes equal to the working copy "
                                    f"after CRLF -> LF; checked)",
            "git_blob_hash_object": git("hash-object", CONFIG_REL).strip(),
            "git_blob_index": git("ls-files", "-s", CONFIG_REL).split()[1],
            "last_commit": git("log", "-1", "--format=%H %s", head_commit, "--", CONFIG_REL).strip(),
            "prereg_commit": prereg,
            "commits_after_prereg": later,
            "amendments_at_run": amendments,
            "amendment_check": (f"{len(later)} commit(s) changed the config after the prereg commit; "
                                f"{len(amendments)} amendment(s) listed"),
            "before_any_result": cfg.get("before_any_result"), "created": cfg.get("created")}
    return cfg, text, info


def _flat(s) -> str:
    return " ".join(str(s).split())


def grab(pattern: str, text, what: str) -> re.Match:
    m = re.search(pattern, _flat(text))
    if not m:
        log(f"CONFIG: cannot read {what} (pattern {pattern!r}); exit 2")
        sys.exit(2)
    return m


def _num_list(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def read_settings(cfg: dict, text: str) -> dict:
    S: dict = {}
    S["models"] = list(cfg["models"])
    S["populations"] = list(cfg["populations"])
    if S["models"] != ["st7", REF] or S["populations"] != ["all", "tl2"]:
        log(f"CONFIG: models {S['models']} / populations {S['populations']} unexpected; exit 2")
        sys.exit(2)
    S["inputs"] = {k: str(v) for k, v in cfg["inputs"].items() if k != "not_read"}
    al = " ".join(cfg["alignment_checks"])
    S["n_rows"] = int(grab(r"oof\.npy ([\d,]+) finite", al, "alignment n_rows").group(1).replace(",", ""))
    S["oof_tol"] = float(grab(r"expit\(c_lr\)\| <= ([0-9.eE-]+)", al, "alignment oof tol").group(1))
    S["n_tl2"] = int(grab(r"tl2 ids = train_ids, ([\d,]+)", al, "alignment n_tl2").group(1).replace(",", ""))
    S["n_pos"] = int(grab(r"sum\(y\) = ([\d,]+)", al, "alignment n_pos").group(1).replace(",", ""))
    an = cfg["analyses"]
    A = an["A_calibration"]
    S["A_n_boot"] = int(grab(r"n_boot (\d+)", A["bootstrap"], "A n_boot").group(1))
    S["A_seed"] = int(grab(r"default_rng\((\d+)\)", A["bootstrap"], "A seed").group(1))
    S["A_bins"] = int(grab(r"calibration_bins, (\d+) bins", A["reliability"], "A reliability bins").group(1))
    S["A_bd_bins"] = int(grab(r"(\d+) quantile bins", A["brier_decomposition"], "A decomposition bins").group(1))
    S["A_boot_metrics"] = ["mean_pd", "pd_minus_dr", "ece_uniform10", "ece_quantile20", "brier"]
    grab(r"mean_pd, pd_minus_dr, both ECEs, brier", A["bootstrap"], "A bootstrap metrics")
    C = an["C_approve80"]
    S["C_q"] = float(grab(r"np\.quantile\(p\[fold != k\], ([\d.]+)\)", C["primary_rule"], "C quantile").group(1))
    S["C_reject_share"] = float(grab(r"round\(([\d.]+) n\)", C["secondary_rules"]["global80"],
                                     "C global80 share").group(1))
    S["C_n_boot"] = int(grab(r"n_boot (\d+)", C["bootstrap"], "C n_boot").group(1))
    S["C_batch"] = int(grab(r"batch (\d+)", C["bootstrap"], "C batch").group(1))
    S["C_seed"] = int(grab(r"default_rng\((\d+)\)", C["bootstrap"], "C seed").group(1))
    m = grab(r"margins \[([^\]]+)\] x LGD \[([^\]]+)\]", C["bootstrap"], "C margins / LGD")
    S["C_margins"], S["C_lgds"] = _num_list(m.group(1)), _num_list(m.group(2))
    D = an["D_h7_subgroups"]
    S["D_q"] = float(grab(r"np\.quantile\(all pooled OOF p, ([\d.]+)\)", D["cutoff"], "D cutoff").group(1))
    S["D_n_boot"] = int(grab(r"n_boot (\d+)", D["metrics"], "D n_boot").group(1))
    S["D_seed"] = int(grab(r"default_rng\((\d+)\)", D["metrics"], "D seed").group(1))
    S["D_min_n"] = int(grab(r"gaps over n >= (\d+)", D["metrics"], "D min n").group(1))
    S["D_age_edges"] = [int(float(x)) for x in grab(r"edges \[([\d, ]+)\)", D["attributes"],
                                                    "D age edges").group(1).split(",")]
    S["D_attributes"] = [s.strip() for s in grab(r"^(.*?) \(L32\)", D["attributes"],
                                                 "D attributes").group(1).split(",")]
    E = an["E_i8_prior_shift"]
    S["E_priors"] = [None if str(x).strip() == "base" else float(x) for x in E["priors"]]
    m = grab(r"margins \[([^\]]+)\] x LGD \[([^\]]+)\]", E["economics"], "E margins / LGD")
    S["E_margins"], S["E_lgds"] = _num_list(m.group(1)), _num_list(m.group(2))
    F = an["F_f3_conformal"]
    S["F_alphas"] = [float(a) for a in F["alphas"]]
    S["F_n_repeats"] = int(F["n_repeats"])
    S["F_headline_alpha"] = float(grab(r"alphas: \[[^\]]*\] # L59; headline ([\d.]+)", text,
                                       "F headline alpha").group(1))
    S["F_seed_base"] = int(grab(r"seed (\d+) \+ 1000 \* fold \+ repeat", F["calibration"], "F seed").group(1))
    S["T_m"], S["T_alpha"] = (int(x) if i == 0 else float(x) for i, x in enumerate(
        grab(r"one Holm family, m = (\d+), alpha ([\d.]+)", text, "tests family").groups()))
    T = cfg["descriptive_vs_tested"]["tests"]
    S["T_n_pos"] = int(grab(r"on the ([\d,]+) defaulters", T["T1"], "T1 n").group(1).replace(",", ""))
    S["T_n_neg"] = int(grab(r"on the ([\d,]+) non-defaulters", T["T2"], "T2 n").group(1).replace(",", ""))
    stop = cfg["parity_checks"]["stop_rule"]
    S["tol_det"] = float(grab(r"Deterministic values \(tol ([0-9.eE-]+)\)", stop, "parity tol").group(1))
    S["tol_flag"] = float(grab(r"flagged above ([0-9.eE-]+)", stop, "parity flag tol").group(1))
    targets = " ".join(str(t) for t in cfg["parity_checks"]["targets"])
    S["f3_smoke_repeats"] = int(grab(r"n_repeats (\d+)", targets, "F3 smoke n_repeats").group(1))
    S["f3_smoke_rows"] = int(grab(r"f3_conformal_reject_lightgbm \(([\d,]+) rows\)", targets,
                                  "F3 smoke OOF row count").group(1).replace(",", ""))
    S["F_caveat"] = grab(r"Auto-reject not recommended \([^)]*\)", F["summary"], "F3 auto-reject caveat").group(0)
    S["seed"] = int(grab(r"^(\d+) for every resampling", cfg["seeds"], "seeds").group(1))
    flat_targets = _flat(targets)
    for key, mention in PARITY_MENTION.items():
        if _flat(mention) not in flat_targets:
            log(f"CONFIG: parity target {key} ({mention!r}) is not named in parity_checks.targets; exit 2")
            sys.exit(2)
    return S


def settings_vs_code(S, mods) -> list[dict]:
    """Config values that the imported code hard-codes; a mismatch is recorded, never silently resolved."""
    d3, h7, i8, f3, qa, u4 = (mods[k] for k in ("d3", "h7", "i8", "f3", "qa", "u4"))
    pairs = [
        ("D age edges (h7.AGE_EDGES)", S["D_age_edges"], list(h7.AGE_EDGES)),
        ("D attributes (h7.GROUP_COLUMNS)", S["D_attributes"], list(h7.GROUP_COLUMNS)),
        ("E margins (i8.MARGINS)", S["E_margins"], list(i8.MARGINS)),
        ("E LGD (i8.LGDS)", S["E_lgds"], list(i8.LGDS)),
        ("C margins (qa.MARGINS)", S["C_margins"], list(qa.MARGINS)),
        ("C LGD (qa.LGDS)", S["C_lgds"], list(qa.LGDS)),
        ("C seed (qa.SEED)", S["C_seed"], qa.SEED),
        ("C quantile (qa.decide_crossfit80 uses approve=0.80)", S["C_q"], 0.80),
        ("C global80 share (qa.decide_global80 default; L283 literal 0.2)", S["C_reject_share"], 0.20),
        ("F alphas (f3.ALPHAS)", S["F_alphas"], list(f3.ALPHAS)),
        ("F n_repeats (f3.N_SPLITS)", S["F_n_repeats"], f3.N_SPLITS),
        ("F seed base (scripts/pilots/common.py SEED via f3.SEED)", S["F_seed_base"], f3.SEED),
        ("EPS (d3.EPS)", 1e-6, d3.EPS), ("EPS (u4.EPS)", 1e-6, u4.EPS), ("EPS (i8.EPS)", 1e-6, i8.EPS),
        ("seeds", S["seed"], 42), ("A seed", S["A_seed"], S["seed"]), ("D seed", S["D_seed"], S["seed"]),
    ]
    return [{"item": n, "config": c, "code": k, "equal": bool(c == k)} for n, c, k in pairs]


# ----------------------------------------------------------------------------- 2. adapter + alignment
def row_order_entry(label: str, rel: str, file_ids, ids: np.ndarray, error: str | None = None) -> dict:
    """Informational (non-fatal) positional check: is the file's SK_ID_CURR column, in stored row order,
    identical to meta train_ids (np.array_equal)? The adapter itself merges on SK_ID_CURR, so its frame does
    not depend on this; the check backs the row-order statements in summary.json."""
    if error is not None:
        return {"check": f"row order: {label} SK_ID_CURR = meta train_ids (positional, np.array_equal)",
                "pass": False, "fatal": False, "file": rel, "error": error}
    fid = np.asarray(file_ids, dtype=np.int64)
    same = bool(len(fid) == len(ids) and np.array_equal(fid, ids))
    first = (int(np.flatnonzero(fid != ids)[0]) if len(fid) == len(ids) and not same else None)
    return {"check": f"row order: {label} SK_ID_CURR = meta train_ids (positional, np.array_equal)",
            "pass": same, "fatal": False, "file": rel, "n_rows_file": int(len(fid)), "n_train_ids": int(len(ids)),
            "first_differing_position": first}


def build_adapter(S: dict) -> tuple[pd.DataFrame | None, list[dict], list[dict]]:
    from scipy.special import expit
    from src.folds import folds_sha256

    inp = S["inputs"]
    checks: list[dict] = []
    order: list[dict] = []           # informational row-order checks (non-fatal), see row_order_entry

    def chk(name, ok, **detail):
        checks.append({"check": name, "pass": bool(ok), **detail})
        return bool(ok)

    try:
        meta = json.loads((ROOT / inp["meta"]).read_text(encoding="utf-8"))
        ids = np.asarray(meta["train_ids"], dtype=np.int64)
        y = np.asarray(meta["y"], dtype=np.int64)
        fold = np.zeros(len(ids), dtype=np.int64)
        for k in range(1, 6):                                   # as stack_multi.py:425-427
            fold[np.asarray(meta["folds"][k - 1]["valid"])] = k
        oof = np.load(ROOT / inp["st7_oof"])
        comb = np.load(ROOT / inp["st7_combiners"])
        rows, c_lr = comb["rows"], comb["c_lr"]
        n = S["n_rows"]
        chk("oof.npy length", len(oof) == n, value=len(oof), expected=n)
        fin = np.isfinite(oof)
        chk("oof.npy finite values in (0, 1)", fin.all() and bool(((oof > 0) & (oof < 1))[fin].all()),
            n_nonfinite=int((~fin).sum()), min=float(np.nanmin(oof)), max=float(np.nanmax(oof)))
        d = float(np.max(np.abs(oof[rows] - expit(c_lr))))
        chk("max |oof.npy[rows] - expit(c_lr)|", d <= S["oof_tol"], value=d, tol=S["oof_tol"],
            n_combiner_rows=int(len(rows)), combiner_rows_cover_all=bool(len(np.unique(rows)) == n))
        tl = np.load(ROOT / inp["tl2_mask"])
        chk("tl2 ids = train_ids", np.array_equal(tl["ids"], ids))
        tl2 = np.asarray(tl["tl2"], dtype=bool)
        chk("tl2 rows", int(tl2.sum()) == S["n_tl2"], value=int(tl2.sum()), expected=S["n_tl2"])
        chk("train_ids unique, strictly ascending", len(ids) == n and bool(np.all(np.diff(ids) > 0)),
            n_ids=int(len(ids)))
        chk("sum(y)", int(y.sum()) == S["n_pos"], value=int(y.sum()), expected=S["n_pos"])
        chk("every row in one meta fold", bool((fold > 0).all()), n_unassigned=int((fold == 0).sum()))
        raw = pd.read_csv(ROOT / inp["raw"], usecols=RAW_COLS)
        frame = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "st7": oof})
        frame = frame.merge(raw.rename(columns={"TARGET": "TARGET_raw"}), on="SK_ID_CURR", how="left",
                            validate="1:1")
        ok_raw = bool(frame["TARGET_raw"].notna().all()
                      and (frame["TARGET_raw"].to_numpy() == frame["TARGET"].to_numpy()).all())
        chk("y equals raw TARGET (merge validate 1:1)", ok_raw,
            n_missing=int(frame["TARGET_raw"].isna().sum()),
            n_mismatch=int((frame["TARGET_raw"].fillna(-1).to_numpy() != frame["TARGET"].to_numpy()).sum()))
        fc = pd.read_csv(ROOT / inp["folds"], dtype={"SK_ID_CURR": np.int64, "fold": np.int64})
        fm = frame[["SK_ID_CURR", "fold"]].merge(fc.rename(columns={"fold": "fold_csv"}), on="SK_ID_CURR",
                                                 how="left", validate="1:1")
        chk("meta fold = data/processed/folds.csv on every row",
            len(fc) == n and bool((fm["fold_csv"].to_numpy() == fm["fold"].to_numpy()).all()),
            n_rows_folds_csv=int(len(fc)),
            n_mismatch=int((fm["fold_csv"].fillna(-1).to_numpy() != fm["fold"].to_numpy()).sum()))
        sha_now = folds_sha256()
        chk("src.folds.folds_sha256() = meta folds_sha256", sha_now == meta["folds_sha256"], value=sha_now,
            expected=meta["folds_sha256"])
        u1 = pd.read_csv(ROOT / inp["u1_oof"], usecols=["SK_ID_CURR", "TARGET", "fold", REF])
        um = frame[["SK_ID_CURR"]].merge(u1, on="SK_ID_CURR", how="left", validate="1:1")
        same_ids = len(u1) == n and bool(um[REF].notna().all()) and set(u1["SK_ID_CURR"]) == set(ids.tolist())
        chk("U1 CSV covers the same ids (merge 1:1)", same_ids, n_rows_u1=int(len(u1)),
            n_missing=int(um[REF].isna().sum()))
        chk("U1 TARGET = adapter TARGET", bool((um["TARGET"].to_numpy() == y).all()))
        chk("U1 fold = adapter fold", bool((um["fold"].to_numpy() == fold).all()))
        pu = um[REF].to_numpy(dtype=float)
        chk("U1 u1_bag3 finite in (0, 1)", bool(np.isfinite(pu).all() and ((pu > 0) & (pu < 1)).all()))
        frame[REF] = pu
        frame["tl2"] = tl2
        frame = frame.drop(columns=["TARGET_raw"])
        frame = frame[["SK_ID_CURR", "TARGET", "fold", "st7", REF, "CODE_GENDER", "DAYS_BIRTH",
                       "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "AMT_CREDIT", "tl2"]]
        frame = frame.reset_index(drop=True)
        # stored row order of the files read above (each frame is in file order, read_csv keeps it)
        order.append(row_order_entry("U1 CSV (u1_oof)", inp["u1_oof"], u1["SK_ID_CURR"].to_numpy(), ids))
        order.append(row_order_entry("raw CSV (application_train.csv)", inp["raw"], raw["SK_ID_CURR"].to_numpy(),
                                     ids))
        order.append(row_order_entry("folds.csv", inp["folds"], fc["SK_ID_CURR"].to_numpy(), ids))
    except Exception as e:  # noqa: BLE001  (any failure is an alignment failure)
        chk("adapter built without error", False, error=f"{type(e).__name__}: {e}")
        return None, checks, order
    try:                             # h7_parity_oof is read in full later by h7.load_oof (CSV row order)
        hid = pd.read_csv(ROOT / inp["h7_parity_oof"], usecols=["SK_ID_CURR"])["SK_ID_CURR"].to_numpy()
        order.append(row_order_entry("h7_parity_oof", inp["h7_parity_oof"], hid, ids))
    except Exception as e:  # noqa: BLE001  (informational only)
        order.append(row_order_entry("h7_parity_oof", inp["h7_parity_oof"], None, ids,
                                     error=f"{type(e).__name__}: {e}"))
    return frame, checks, order


# ----------------------------------------------------------------------------- 3. analyses
def analysis_A_B(F: pd.DataFrame, S: dict, mods: dict, masks: dict, n_boot: int):
    """A calibration (+ per fold, reliability bins, bootstrap) and B cross-fitted recalibration."""
    d3, ph, u4, met = mods["d3"], mods["ph"], mods["u4"], mods["metrics"]
    y_all = F["TARGET"].to_numpy(dtype=int)
    fold_all = F["fold"].to_numpy(dtype=int)
    cal_rows, rel_rows, posthoc_rows, checks = [], [], [], []
    recal = {}
    for m in S["models"]:
        p_all = F[m].to_numpy(dtype=float)
        # B: fold k calibrated by a calibrator fitted on the other folds (u4_blend_calibrate.py:208-217)
        rc = {}
        for kind in ("platt", "isotonic"):
            out = np.zeros(len(y_all))
            for k in np.unique(fold_all):
                tr, te = fold_all != k, fold_all == k
                out[te] = u4.fit_calibrator(kind, p_all[tr], y_all[tr])(p_all[te])
            rc[kind] = out
        recal[m] = rc
        for pop, mask in masks.items():
            y, fo = y_all[mask], fold_all[mask]
            for variant, q_all in (("raw", p_all), ("platt_crossfit", rc["platt"]),
                                   ("isotonic_crossfit", rc["isotonic"])):
                q = q_all[mask]
                cm = d3.calib_metrics(y, q, None, slope=True)
                um = u4.metrics(y, q, fo)
                row = {"model": m, "population": pop, "variant": variant, "scope": "pooled", "fold": "all",
                       "n": int(len(y)), "n_default": int(y.sum()), **cm,
                       "auroc_pooled": um["auroc_pooled"], "auroc_fold_mean": um["auroc_fold_mean"],
                       "auroc_fold_std": um["auroc_fold_std"]}
                if variant == "raw":
                    bd = ph.brier_decomposition(y, q, S["A_bd_bins"])
                    row.update({f"bd_{k}": v for k, v in bd.items()})
                    ece_src = met.expected_calibration_error(y, q)
                    checks.append({"check": f"A {m} {pop}: d3 ece_uniform10 = src.metrics ECE",
                                   "abs_diff": abs(ece_src - cm["ece_uniform10"]),
                                   "pass": bool(abs(ece_src - cm["ece_uniform10"]) <= 1e-12)})
                    # the posthoc_full.run calibration_summary row (src/posthoc_full.py:724-727)
                    posthoc_rows.append({"model": m, "population": pop, "n": int(len(y)),
                                         "ece_uniform10": ece_src, "mean_pd": float(q.mean()),
                                         "default_rate": float(y.mean()), **bd})
                    for binning in ("uniform", "quantile"):
                        rel_rows.extend({"model": m, "population": pop, **r}
                                        for r in ph.calibration_bins(y, q, S["A_bins"], binning))
                cal_rows.append(row)
        # per outer fold, population all, raw (d3:194-202, unweighted)
        for k in np.unique(fold_all):
            msk = fold_all == k
            cm = d3.calib_metrics(y_all[msk], p_all[msk], None, slope=False)
            cal_rows.append({"model": m, "population": "all", "variant": "raw", "scope": "fold", "fold": int(k),
                             "n": int(msk.sum()), "n_default": int(y_all[msk].sum()), **cm})
    cal = pd.DataFrame(cal_rows)
    cal["calib_intercept_label"] = np.where(cal["scope"] == "pooled", "intercept of the joint recalibration", "")
    rel = pd.DataFrame(rel_rows)

    # A bootstrap (population all): d3:204-225, one rng, both models on one draw
    log(f"A bootstrap: n_boot {n_boot}, default_rng({S['A_seed']})")
    keys = S["A_boot_metrics"]
    P = {m: F[m].to_numpy(dtype=float) for m in S["models"]}
    rng = np.random.default_rng(S["A_seed"])
    n = len(y_all)
    est = {m: d3.calib_metrics(y_all, P[m], None, slope=False) for m in P}
    draws = {m: {k: np.empty(n_boot) for k in keys} for m in P}
    t = time.perf_counter()
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for m in P:
            mm = d3.calib_metrics(y_all, P[m], cnt, slope=False)
            for k in keys:
                draws[m][k][b] = mm[k]
        if (b + 1) % max(1, n_boot // 4) == 0:
            log(f"  A bootstrap {b + 1}/{n_boot} ({time.perf_counter() - t:.1f}s)")
    boot_rows = []

    def brow(model, metric, estimate, arr, reading):
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        return {"model": model, "population": "all", "metric": metric, "estimate": float(estimate),
                "boot_mean": float(np.mean(arr)), "ci_low": lo, "ci_high": hi,
                "estimate_inside_ci": bool(lo <= estimate <= hi), "n_boot": n_boot, "seed": S["A_seed"],
                "reading": reading}

    for k in keys:
        for m in P:
            boot_rows.append(brow(m, k, est[m][k], draws[m][k],
                                  "level CI, descriptive (resampling biases ECE upward)"))
        boot_rows.append(brow(CONTRAST, k, est["st7"][k] - est[REF][k], draws["st7"][k] - draws[REF][k],
                              "paired st7 - U1 contrast (the CI that is read)"))
    return cal, rel, pd.DataFrame(boot_rows), pd.DataFrame(posthoc_rows), recal, checks


def metrics_from_counts(tp, fp, tn, fn) -> dict:
    """Formulas of scripts/make_metrics_table.py:80-92 (apply_thresholds), copied unchanged; used for the
    rank rule global80, which has no per-fold threshold."""
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"F1": 2 * tp / (2 * tp + fp + fn), "Sensitivity": sens, "Specificity": spec, "Precision": prec,
            "BalancedAcc": (sens + spec) / 2, "MCC": (tp * tn - fp * fn) / denom if denom else float("nan"),
            "FlagRate": (tp + fp) / (tp + fp + tn + fn), "TP": tp, "FP": fp, "TN": tn, "FN": fn}


def threshold_free(met, y, p, fold) -> dict:
    """make_metrics_table.model_row L97-104 on arrays: calculate_metrics without KS_grid, fold AUROC mean, SD."""
    folds_auc = [met.calculate_metrics(y[fold == k], p[fold == k])["AUROC"] for k in np.unique(fold)]
    return {"n": int(len(y)), **{k: v for k, v in met.calculate_metrics(y, p).items() if k != "KS_grid"},
            "AUROC_fold_mean": float(np.mean(folds_auc)), "AUROC_fold_sd": float(np.std(folds_auc, ddof=1))}


def analysis_C(F: pd.DataFrame, S: dict, mods: dict, masks: dict):
    mmt, qa, met = mods["mmt"], mods["qa"], mods["metrics"]
    y_all = F["TARGET"].to_numpy(dtype=int)
    fold_all = F["fold"].to_numpy(dtype=int)
    credit_all = F["AMT_CREDIT"].to_numpy(dtype=float)
    rows, dec, thr, counts_all, checks = [], {}, {}, {}, []
    for m in S["models"]:
        p_all = F[m].to_numpy(dtype=float)
        th80 = mmt.crossfit_approval_thresholds(p_all, fold_all, approve=S["C_q"])
        app_cf, th80_qa = qa.decide_crossfit80(p_all, fold_all)
        checks.append({"check": f"C {m}: qa.decide_crossfit80 thresholds = crossfit_approval_thresholds(q)",
                       "pass": bool(th80 == th80_qa)})
        thf1 = mmt.crossfit_f1_thresholds(y_all, p_all, fold_all)
        app_gl = qa.decide_global80(p_all, reject_share=S["C_reject_share"])
        dec[("crossfit80", m)], dec[("global80", m)] = app_cf, app_gl
        thr[m] = {"crossfit80": th80, "f1": thf1,
                  "global80_lowest_rejected": float(p_all[~app_gl].min()),
                  "global80_highest_approved": float(p_all[app_gl].max())}
        for pop, mask in masks.items():
            y, p, fo, cr = y_all[mask], p_all[mask], fold_all[mask], credit_all[mask]
            base = threshold_free(met, y, p, fo)
            for rule in ("crossfit80", "global80", "f1"):
                qc = None
                if rule == "crossfit80":
                    tm = mmt.apply_thresholds(y, p, fo, th80)
                    qc = qa.counts(y, app_cf[mask], cr)
                    src = "crossfit_other_folds: quantile 0.80 of folds != k; reject iff p >= cut-off"
                elif rule == "f1":
                    tm = mmt.apply_thresholds(y, p, fo, thf1)
                    src = "crossfit_other_folds: F1-optimal on folds != k; flag iff p >= threshold"
                else:
                    a = app_gl[mask]
                    tp, fp = int(np.sum(~a & (y == 1))), int(np.sum(~a & (y == 0)))
                    tn, fn = int(np.sum(a & (y == 0))), int(np.sum(a & (y == 1)))
                    tm = metrics_from_counts(tp, fp, tn, fn)
                    qc = qa.counts(y, a, cr)
                    src = "pooled rank rule: reject the round(0.2 n) highest full-data scores (mergesort)"
                    if pop == "all" and m == S["models"][0]:
                        cf_counts = mmt.apply_thresholds(y, p, fo, th80)
                        a2 = app_cf[mask]
                        rep = metrics_from_counts(int(np.sum(~a2 & (y == 1))), int(np.sum(~a2 & (y == 0))),
                                                  int(np.sum(a2 & (y == 0))), int(np.sum(a2 & (y == 1))))
                        checks.append({"check": "C metrics_from_counts (copy of make_metrics_table L80-92) = "
                                                "apply_thresholds on the crossfit80 decisions",
                                       "pass": bool(all((np.isnan(rep[k]) and np.isnan(cf_counts[k]))
                                                        or rep[k] == cf_counts[k] for k in rep))})
                row = {"model": m, "population": pop, "rule": rule, "threshold_source": src, **base, **tm}
                if qc is not None:
                    row.update({k: v for k, v in qc.items() if k != "n"})
                    row["caught_per_100k_applicants"] = qc["caught_defaulters_rejected"] / len(y) * 1e5
                    row["sensitivity_qa"] = qc["caught_defaulters_rejected"] / qc["defaulters_total"]
                    if rule == "crossfit80":
                        checks.append({"check": f"C {m} {pop}: apply_thresholds TP/FP = qa counts caught/good_rejected",
                                       "pass": bool(tm["TP"] == qc["caught_defaulters_rejected"]
                                                    and tm["FP"] == qc["good_rejected"])})
                    if pop == "all":
                        counts_all[(rule, m)] = qc
                rows.append(row)
    return pd.DataFrame(rows), dec, thr, counts_all, checks


def bootstrap_C(F: pd.DataFrame, S: dict, mods: dict, dec: dict, counts_all: dict, n_boot: int, batch: int):
    """qa_cost_80.py:252-345 (inline in its main(), so re-implemented) for {crossfit80, global80} x
    {st7, u1_bag3}; contrast st7 - u1_bag3 (config choice). Same RNG use: one default_rng(seed), batches of
    np.bincount(rng.integers(0, n, n)); crossfit80 decisions fixed, global80 top share recomputed."""
    qa = mods["qa"]
    models = S["models"]
    y = F["TARGET"].to_numpy(dtype=int)
    credit = F["AMT_CREDIT"].to_numpy(dtype=float)
    scores = {m: F[m].to_numpy(dtype=float) for m in models}
    n = len(y)
    keys = [(r, m) for r in ("crossfit80", "global80") for m in models]
    good = (y == 0).astype(np.float32)
    bad = (y == 1).astype(np.float32)
    M_cnt = np.empty((n, 2 * len(keys)), np.float32)
    for j, key in enumerate(keys):
        M_cnt[:, 2 * j] = bad * dec[key]
        M_cnt[:, 2 * j + 1] = good * (~dec[key])
    a80 = list(keys)
    M_cr = np.empty((n, 2 * len(a80)), np.float64)
    for j, key in enumerate(a80):
        M_cr[:, 2 * j] = credit * (y == 1) * dec[key]
        M_cr[:, 2 * j + 1] = credit * (y == 0) * dec[key]
    order_desc = {m: np.argsort(-scores[m], kind="mergesort") for m in models}
    rng = np.random.default_rng(S["C_seed"])
    B = n_boot
    S_cnt = np.empty((B, M_cnt.shape[1]), np.float64)
    S_cr = np.empty((B, M_cr.shape[1]), np.float64)
    S_glob = {m: np.empty((B, 2)) for m in models}
    ybad_credit = credit * (y == 1)
    share = S["C_reject_share"]
    t = time.perf_counter()
    for b0 in range(0, B, batch):
        bs = range(b0, min(B, b0 + batch))
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in bs]).astype(np.float32)
        S_cnt[b0:b0 + len(bs)] = W @ M_cnt
        S_cr[b0:b0 + len(bs)] = W.astype(np.float64) @ M_cr
        for i, b in enumerate(bs):
            w = W[i].astype(np.float64)
            tot_bad_credit = w @ ybad_credit
            for m, o in order_desc.items():
                wo = w[o]
                cw = np.cumsum(wo)
                cut = int(np.searchsorted(cw, share * cw[-1], side="right"))
                caught = (wo[:cut] * y[o][:cut]).sum()
                exp_missed = tot_bad_credit - (wo[:cut] * ybad_credit[o][:cut]).sum()
                S_glob[m][b] = (caught, exp_missed)
        done = b0 + len(bs)
        if done % max(batch, (B // 8) // batch * batch or batch) == 0 or done == B:
            log(f"  C bootstrap {done}/{B} ({time.perf_counter() - t:.1f}s)")
    col = {key: j for j, key in enumerate(keys)}
    colc = {key: j for j, key in enumerate(a80)}

    def missed(key):
        return S_cnt[:, 2 * col[key]]

    def exposure(key):
        return S_cr[:, 2 * colc[key]]

    def cred_good(key):
        return S_cr[:, 2 * colc[key] + 1]

    diffs = []
    m = "st7"
    for rule in ("crossfit80", "global80"):
        km, kr = (rule, m), (rule, REF)
        if rule == "crossfit80":
            d_caught = -(missed(km) - missed(kr))
            d_exp = exposure(km) - exposure(kr)
            boot_kind = "decisions fixed"
        else:
            d_caught = S_glob[m][:, 0] - S_glob[REF][:, 0]
            d_exp = S_glob[m][:, 1] - S_glob[REF][:, 1]
            boot_kind = "top-20% recomputed per resample"
        pt_m, pt_r = counts_all[km], counts_all[kr]
        point_c = int(pt_m["caught_defaulters_rejected"] - pt_r["caught_defaulters_rejected"])
        point_e = float(pt_m["exposure_approved_defaulters"] - pt_r["exposure_approved_defaulters"])
        for metric, point, arr in (("caught_defaulters", point_c, d_caught),
                                   ("caught_per_100k_applicants", point_c / n * 1e5, d_caught / n * 1e5),
                                   ("exposure_approved_defaulters", point_e, d_exp)):
            mean, lo, hi = qa.ci(arr)
            diffs.append({"rule": rule, "metric": metric, "point": point, "boot_mean": mean, "ci_low": lo,
                          "ci_high": hi, "share_boot_gt0": float((arr > 0).mean()), "bootstrap": boot_kind})
        if rule == "crossfit80":
            for lgd in S["C_lgds"]:
                mean, lo, hi = qa.ci(lgd * d_exp)
                diffs.append({"rule": rule, "metric": f"illustrative_loss_lgd{lgd}", "point": lgd * point_e,
                              "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                              "share_boot_gt0": float((lgd * d_exp > 0).mean()), "bootstrap": boot_kind})
                for mg in S["C_margins"]:
                    prof = (mg * (cred_good(km) - cred_good(kr)) - lgd * d_exp)
                    pt = (mg * float(pt_m["credit_approved_goods"] - pt_r["credit_approved_goods"])
                          - lgd * point_e)
                    mean, lo, hi = qa.ci(prof)
                    diffs.append({"rule": rule, "metric": f"net_profit_margin{mg}_lgd{lgd}", "point": pt,
                                  "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                                  "share_boot_gt0": float((prof > 0).mean()), "bootstrap": boot_kind})
    out = pd.DataFrame(diffs)
    out.insert(0, "kind", "bootstrap_contrast")
    out.insert(1, "model", CONTRAST)
    out.insert(2, "population", "all")
    out["reference"] = REF
    out["n_boot"] = B
    out["seed"] = S["C_seed"]
    return out


def tests_T1_T2(F: pd.DataFrame, S: dict, dec: dict, c_table: pd.DataFrame):
    """Exact McNemar (scipy binomtest on the discordant pairs, p = 0.5, two-sided) on the crossfit80
    decisions of C, population all; one Holm family (m = 2)."""
    from scipy.stats import binomtest
    y = F["TARGET"].to_numpy(dtype=int)
    flag_s = ~dec[("crossfit80", "st7")]
    flag_u = ~dec[("crossfit80", REF)]
    pos, neg = y == 1, y == 0
    fr = c_table[(c_table["population"] == "all") & (c_table["rule"] == "crossfit80")].set_index("model")
    specs = [
        ("T1", "Sensitivity", pos, int(np.sum(pos & flag_s & ~flag_u)), int(np.sum(pos & ~flag_s & flag_u)),
         float(flag_s[pos].mean()), float(flag_u[pos].mean()), S["T_n_pos"]),
        ("T2", "Specificity", neg, int(np.sum(neg & ~flag_s & flag_u)), int(np.sum(neg & flag_s & ~flag_u)),
         float((~flag_s)[neg].mean()), float((~flag_u)[neg].mean()), S["T_n_neg"]),
    ]
    rows = []
    for name, metric, cls, b, c, r_s, r_u, n_expected in specs:
        nd = b + c
        pval = float(binomtest(b, nd, 0.5, alternative="two-sided").pvalue) if nd else 1.0
        rows.append({"kind": "test", "model": CONTRAST, "population": "all", "rule": "crossfit80",
                     "test": name, "metric": metric, "n_class": int(cls.sum()), "n_class_expected": n_expected,
                     "st7_correct_only": b, "u1_bag3_correct_only": c, "n_discordant": nd,
                     "st7_rate": r_s, "u1_bag3_rate": r_u, "point": r_s - r_u,
                     "rate_check": bool(abs((r_s - r_u) - (b - c) / cls.sum()) < 1e-12),
                     "st7_rate_table": float(fr.loc["st7", metric]), "u1_bag3_rate_table": float(fr.loc[REF, metric]),
                     "flag_rate_st7": float(fr.loc["st7", "FlagRate"]),
                     "flag_rate_u1_bag3": float(fr.loc[REF, "FlagRate"]),
                     "p_value": pval,
                     "method": "exact McNemar: scipy.stats.binomtest(st7_correct_only, n_discordant, 0.5), "
                               "two-sided"})
    m_family = len(rows)
    order = np.argsort([r["p_value"] for r in rows], kind="mergesort")
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m_family - rank) * rows[i]["p_value"])
        running = max(running, adj)
        rows[i]["holm_rank"] = rank + 1
        rows[i]["p_holm"] = running
    for r in rows:
        r["holm_m"] = m_family
        r["alpha"] = S["T_alpha"]
        if r["p_holm"] < S["T_alpha"]:
            r["label"] = "st7 higher" if r["st7_correct_only"] > r["u1_bag3_correct_only"] else "st7 lower"
        else:
            r["label"] = "no difference shown"
    return pd.DataFrame(rows), m_family


def analysis_D(F: pd.DataFrame, S: dict, mods: dict, dec: dict, n_boot: int):
    h7, met = mods["h7"], mods["metrics"]
    raw_path = ROOT / S["inputs"]["raw"]
    G = h7.attach_groups(pd.DataFrame({"SK_ID_CURR": F["SK_ID_CURR"].to_numpy(),
                                       "y": F["TARGET"].to_numpy(), "p": F["st7"].to_numpy()}), raw_path)
    checks = []
    for c in ("CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "DAYS_BIRTH"):
        a, b = G[c], F[c]
        same = bool(((a == b) | (a.isna() & b.isna())).all())
        checks.append({"check": f"D attach_groups {c} = adapter column", "pass": same})
    groups = {c: G[c].to_numpy() for c in h7.GROUP_COLUMNS}
    groups["tl2"] = np.where(F["tl2"].to_numpy(), "tl2", "non-tl2")
    y = F["TARGET"].to_numpy(dtype=int)
    P = {m: F[m].to_numpy(dtype=float) for m in S["models"]}
    sub_tabs, gap_tabs, cutoffs = [], [], {}
    for m in S["models"]:
        t = h7.global_threshold(P[m], S["D_q"])
        cutoffs[m] = t
        t0 = time.perf_counter()
        tab = h7.group_table(y, P[m], groups, t, n_boot=n_boot, seed=S["D_seed"])
        log(f"  D {m}: group_table ({len(tab)} groups, n_boot {n_boot}) {time.perf_counter() - t0:.1f}s")
        gaps = h7.gap_table(tab, min_n=S["D_min_n"])
        app_cf = dec[("crossfit80", m)]
        extra = []
        for column, values in groups.items():
            vals = pd.Series(values).fillna("<missing>").astype(str).to_numpy()   # as h7_fairness.py:67
            for g in sorted(set(vals)):
                msk = vals == g
                yg, pg, ag = y[msk], P[m][msk], app_cf[msk]
                pos, neg = yg == 1, yg == 0
                small = int(msk.sum()) < S["D_min_n"]
                extra.append({
                    "attribute": column, "group": g,
                    "approval_rate_cf80": float(ag.mean()),
                    "default_rate_approved_cf80": float(yg[ag].mean()) if ag.any() else np.nan,
                    "tpr_reject_defaulters_cf80": float((~ag[pos]).mean()) if pos.any() else np.nan,
                    "fpr_reject_nondefaulters_cf80": float((~ag[neg]).mean()) if neg.any() else np.nan,
                    "mean_pd": np.nan if small else float(pg.mean()),
                    "ece_uniform10": np.nan if small else met.expected_calibration_error(yg, pg),
                    "small_group": small})
        tab = tab.merge(pd.DataFrame(extra), on=["attribute", "group"], how="left", validate="1:1")
        tab.insert(0, "model", m)
        tab.insert(3, "h7_cutoff", t)
        gaps.insert(0, "model", m)
        sub_tabs.append(tab)
        gap_tabs.append(gaps)
    # (c) paired DeLong st7 - u1_bag3 per group (src/metrics.py:160-182), no p-value
    dl = []
    for column, values in groups.items():
        vals = pd.Series(values).fillna("<missing>").astype(str).to_numpy()
        for g in sorted(set(vals)):
            msk = vals == g
            yg = y[msk]
            npos = int(yg.sum())
            nneg = int(len(yg) - npos)
            small = int(msk.sum()) < S["D_min_n"]
            ok = (not small) and min(npos, nneg) >= 2
            row = {"model": CONTRAST, "attribute": column, "group": g, "n": int(msk.sum()), "n_default": npos,
                   "small_group": small, "two_rows_per_class": min(npos, nneg) >= 2}
            if ok:
                r = met.delong_test(yg, P["st7"][msk], P[REF][msk])
                row.update({"auroc_st7": r["auc1"], "auroc_u1_bag3": r["auc2"], "delta": r["delta"],
                            "se": r["se"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
            else:
                row.update({k: np.nan for k in ("auroc_st7", "auroc_u1_bag3", "delta", "se", "ci_low", "ci_high")})
            row["ci"] = "nominal 95 % (normal), no p-value, descriptive"
            dl.append(row)
    return (pd.concat(sub_tabs, ignore_index=True), pd.concat(gap_tabs, ignore_index=True), pd.DataFrame(dl),
            cutoffs, checks)


def h7_parity_frames(S: dict, mods: dict, n_boot: int):
    """H7 on h7_parity_oof exactly as h7_fairness.main L160-166 builds it (CSV row order)."""
    h7 = mods["h7"]
    data = h7.attach_groups(h7.load_oof(ROOT / S["inputs"]["h7_parity_oof"], "SK_ID_CURR", "TARGET", "PREDICTION"),
                            ROOT / S["inputs"]["raw"])
    t = h7.global_threshold(data["p"], S["D_q"])
    groups = {c: data[c] for c in h7.GROUP_COLUMNS}
    table = h7.group_table(data["y"], data["p"], groups, t, n_boot)
    gaps = h7.gap_table(table)
    return table, gaps, t


def analysis_E(F: pd.DataFrame, S: dict, mods: dict):
    i8 = mods["i8"]
    out = {k: [] for k in ("cal", "folds", "thr", "ct", "ctp")}
    fold_counts = {}
    old = i8.BAG
    try:
        for m in S["models"]:
            df = pd.DataFrame({"SK_ID_CURR": F["SK_ID_CURR"].to_numpy(), "TARGET": F["TARGET"].to_numpy(),
                               "fold": F["fold"].to_numpy(), m: F[m].to_numpy(dtype=float),
                               "NAME_CONTRACT_TYPE": F["NAME_CONTRACT_TYPE"].to_numpy(),
                               "AMT_CREDIT": F["AMT_CREDIT"].to_numpy()})      # RangeIndex (i8:233)
            i8.BAG = m                                                         # module global (i8:152, :191)
            t0 = time.perf_counter()
            cal, folds, thr = i8.prior_shift_tables(df, S["E_priors"])
            ct, ctp = i8.contract_tables(df)
            log(f"  E {m}: prior_shift_tables + contract_tables {time.perf_counter() - t0:.1f}s")
            fc = folds.assign(corr_better=folds["ece_corrected"] < folds["ece_raw"])      # i8:248-254
            fold_counts[m] = {str(k): int(v) for k, v in fc.groupby("target_rate")["corr_better"].sum().items()}
            for key, t in (("cal", cal), ("folds", folds), ("thr", thr), ("ct", ct), ("ctp", ctp)):
                t = t.copy()
                t.insert(0, "model", m)
                out[key].append(t)
    finally:
        i8.BAG = old
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}, fold_counts


# ----------------------------------------------------------------------------- diagnostic: lbfgs vs exact MLE
# calib_intercept / calib_slope come from d3.calib_slope_intercept (d3:90-93): sklearn LogisticRegression(C=1e6,
# max_iter=1000) with its default tol=1e-4 (L-BFGS-B gtol on the per-weight gradient). The tables keep exactly
# those values (the config's code). This diagnostic solves the same problem to convergence (Newton-Raphson, in
# memory) and records how far the table values are from the exact optimum. Nothing in any table changes.
RECAL_C = 1e6                     # d3:92 LogisticRegression(C=1e6, ...)


def _recal_z(p, eps: float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(pc / (1 - pc))                       # the expression of d3:91


def _recal_grad(y, z, w, b0: float, b1: float, C: float) -> np.ndarray:
    from scipy.special import expit
    r = w * (expit(b0 + b1 * z) - y)
    return np.array([r.sum(), (r * z).sum() + b1 / C])


def exact_recal_mle(y, p, w, eps: float, C: float = RECAL_C, max_iter: int = 100) -> tuple[float, float, dict]:
    """Minimiser of sum_i w_i * logloss_i(b0 + b1 z_i) + b1^2 / (2C) (sklearn's lbfgs objective times sum(w);
    intercept unpenalised), z = logit(clip(p, eps, 1 - eps)) as d3:91. Newton-Raphson with step halving."""
    from scipy.special import expit
    y = np.asarray(y, dtype=float)
    z = _recal_z(p, eps)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)

    def obj(b):
        eta = b[0] + b[1] * z
        return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)) + b[1] ** 2 / (2 * C))

    b = np.array([0.0, 1.0])
    f = obj(b)
    it, converged = 0, False
    for it in range(1, max_iter + 1):
        mu = expit(b[0] + b[1] * z)
        g = _recal_grad(y, z, w, b[0], b[1], C)
        s = w * mu * (1 - mu)
        H = np.array([[s.sum(), (s * z).sum()], [(s * z).sum(), (s * z * z).sum() + 1 / C]])
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-10:
            f_new = obj(b - t * step)
            if f_new <= f + 1e-12 * abs(f):
                break
            t /= 2
        b, f = b - t * step, obj(b - t * step)
        if np.max(np.abs(t * step)) < 1e-13:
            converged = True
            break
    g = _recal_grad(y, z, w, b[0], b[1], C)
    return float(b[0]), float(b[1]), {"newton_iterations": it, "converged": converged,
                                      "grad_max_per_weight_at_mle": float(np.max(np.abs(g)) / w.sum())}


def recal_mle_diagnostic(F: pd.DataFrame, S: dict, mods: dict, masks: dict, res: dict) -> dict:
    """Every table row with calib_intercept / calib_slope (A calibration pooled rows; I8 prior_shift_calibration,
    weighted; I8 contract_type_calibration, unweighted on each group's rows): table value (sklearn lbfgs,
    tol 1e-4) vs exact MLE of the same objective; gradient per unit weight at both points."""
    d3, i8 = mods["d3"], mods["i8"]
    eps = float(d3.EPS)
    y_all = F["TARGET"].to_numpy(dtype=int)
    cal, ecal, ect = res["cal"], res["E"]["cal"], res["E"]["ct"]
    rows: list[dict] = []

    def one(table, keys, y, q, w, r):
        b0, b1, info = exact_recal_mle(y, q, w, eps)
        z = _recal_z(q, eps)
        ww = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        ti, ts = float(r["calib_intercept"]), float(r["calib_slope"])
        g_tab = _recal_grad(np.asarray(y, dtype=float), z, ww, ti, ts, RECAL_C)
        rows.append({"table": table, **keys, "n": int(len(y)), "weighted": w is not None,
                     "intercept_table": ti, "intercept_mle": b0, "intercept_abs_diff": abs(ti - b0),
                     "slope_table": ts, "slope_mle": b1, "slope_abs_diff": abs(ts - b1),
                     "grad_max_per_weight_at_table": float(np.max(np.abs(g_tab)) / ww.sum()), **info})

    for m in S["models"]:
        p_all = F[m].to_numpy(dtype=float)
        for pop, mask in masks.items():
            for variant, q_all in (("raw", p_all), ("platt_crossfit", res["recal"][m]["platt"]),
                                   ("isotonic_crossfit", res["recal"][m]["isotonic"])):
                r = cal[(cal["model"] == m) & (cal["population"] == pop) & (cal["variant"] == variant)
                        & (cal["scope"] == "pooled")]
                one("tables/st7_posthoc_calibration.csv", {"model": m, "population": pop, "variant": variant},
                    y_all[mask], q_all[mask], None, r.iloc[0])
        pi = float(y_all.mean())                                           # as i8:153-158
        sub = ecal[ecal["model"] == m]
        for pr in S["E_priors"]:
            pi_new = pi if pr is None else float(pr)
            w = i8.prior_weights(y_all, pi_new, pi)
            pc = i8.prior_correct(p_all, pi_new, pi)
            for variant, q in (("raw", p_all), ("prior_corrected", pc)):
                r = sub[(sub["target_rate"] == pi_new) & (sub["variant"] == variant)]
                if len(r) != 1:
                    raise RuntimeError(f"i8_calibration row {m} {pi_new} {variant}: {len(r)} matches")
                one("tables/st7_posthoc_i8_calibration.csv", {"model": m, "target_rate": pi_new,
                                                              "variant": variant}, y_all, q, w, r.iloc[0])
        df = pd.DataFrame({"TARGET": y_all, "NAME_CONTRACT_TYPE": F["NAME_CONTRACT_TYPE"].to_numpy()})
        sub = ect[ect["model"] == m]
        for g, part in [("ALL", df)] + list(df.groupby("NAME_CONTRACT_TYPE", sort=True)):   # as i8:194-196
            k = df.index.isin(part.index)
            r = sub[sub["contract_type"] == g]
            if len(r) != 1:
                raise RuntimeError(f"i8_contract row {m} {g}: {len(r)} matches")
            one("tables/st7_posthoc_i8_contract.csv", {"model": m, "contract_type": g}, y_all[k], p_all[k], None,
                r.iloc[0])
    D = pd.DataFrame(rows)
    by_table = {}
    cal_t = "tables/st7_posthoc_calibration.csv"
    groups = list(D.groupby("table", sort=False)) + [
        (f"{cal_t}, variant raw only", D[(D["table"] == cal_t) & (D["variant"] == "raw")])]
    stability = {}
    for t, part in groups:
        by_table[t] = {"n_rows": int(len(part)),
                       "max_intercept_abs_diff": float(part["intercept_abs_diff"].max()),
                       "max_slope_abs_diff": float(part["slope_abs_diff"].max()),
                       "grad_max_per_weight_at_table_range": [float(part["grad_max_per_weight_at_table"].min()),
                                                              float(part["grad_max_per_weight_at_table"].max())],
                       "grad_max_per_weight_at_mle_max": float(part["grad_max_per_weight_at_mle"].max()),
                       "all_newton_converged": bool(part["converged"].all())}
        stability[t] = decimal_stability(part)
    pairs = []
    ic = D[D["table"] == "tables/st7_posthoc_i8_calibration.csv"]
    for (m, tr), part in ic.groupby(["model", "target_rate"], sort=False):
        a, b = part[part["variant"] == "raw"].iloc[0], part[part["variant"] == "prior_corrected"].iloc[0]
        pairs.append({"model": m, "target_rate": float(tr),
                      "slope_raw_minus_prior_corrected_table": float(a["slope_table"] - b["slope_table"]),
                      "slope_raw_minus_prior_corrected_mle": float(a["slope_mle"] - b["slope_mle"])})
    # solver check: the Newton optimum vs sklearn lbfgs run to tol 1e-12 (same objective) on two rows
    from sklearn.linear_model import LogisticRegression
    solver_check = []
    for label, q, w in (("st7, population all, raw, unweighted", F["st7"].to_numpy(dtype=float), None),
                        (f"st7, I8 weighted, target_rate {S['E_priors'][0]}, raw", F["st7"].to_numpy(dtype=float),
                         i8.prior_weights(y_all, float(S["E_priors"][0]), float(y_all.mean())))):
        lr = LogisticRegression(C=RECAL_C, max_iter=100000, tol=1e-12).fit(_recal_z(q, eps).reshape(-1, 1), y_all,
                                                                           sample_weight=w)
        b0, b1, _ = exact_recal_mle(y_all, q, w, eps)
        solver_check.append({"row": label, "sklearn_lbfgs_tol_1e-12": [float(lr.intercept_[0]), float(lr.coef_[0, 0])],
                             "newton": [b0, b1],
                             "max_abs_diff": float(max(abs(lr.intercept_[0] - b0), abs(lr.coef_[0, 0] - b1)))})
    return {"rows": D, "by_table": by_table, "decimal_stability": stability, "i8_slope_pairs": pairs,
            "solver_check": solver_check}


RECAL_KEY_COLS = ("model", "population", "variant", "target_rate", "contract_type")
STABILITY_MAX_DECIMALS = 10


def decimal_stability(part: pd.DataFrame) -> dict:
    """Per row group: for d = 0..STABILITY_MAX_DECIMALS, the calib_intercept / calib_slope values whose table value
    and exact MLE round differently (Python round(x, d), i.e. correctly rounded, half to even). stable_decimals is
    the largest d at which round(table, d) == round(mle, d) for both columns on every row (it cannot exceed
    -log10 of the largest |table - MLE|, since equal roundings are at most 10^-d apart); deciding_values are the
    values that differ at stable_decimals + 1; coarser_decimals_with_differences lists d < stable_decimals at which
    some value still rounds differently (agreement is not monotone in d)."""
    keys = [c for c in RECAL_KEY_COLS if c in part.columns and part[c].notna().any()]

    def differing(d: int) -> list[dict]:
        out = []
        for _, r in part.iterrows():
            for col in ("intercept", "slope"):
                t, m = float(r[f"{col}_table"]), float(r[f"{col}_mle"])
                if round(t, d) != round(m, d):
                    out.append({**{k: r[k] for k in keys}, "column": f"calib_{col}",
                                "table_value": t, "mle_value": m, "decimals": d,
                                "table_rounded": round(t, d), "mle_rounded": round(m, d)})
        return out

    diff = {d: differing(d) for d in range(STABILITY_MAX_DECIMALS + 1)}
    ok = [d for d, v in diff.items() if not v]
    stable = max(ok) if ok else None
    return {"n_rows": int(len(part)), "n_values": int(2 * len(part)),
            "stable_decimals": stable,
            "stable_decimals_is_search_cap": stable == STABILITY_MAX_DECIMALS,
            "n_values_differing_by_decimals": {str(d): len(v) for d, v in diff.items()},
            "deciding_values": ([] if stable is None or stable >= STABILITY_MAX_DECIMALS else diff[stable + 1]),
            "coarser_decimals_with_differences": {str(d): diff[d] for d in range(0, stable if stable is not None
                                                                                  else STABILITY_MAX_DECIMALS + 1)
                                                  if diff[d]}}


def f3_masked_rows(f3, oof: pd.DataFrame, alphas, n_repeats: int, row_mask: np.ndarray):
    """Re-driver of f3_conformal_reject.py:338-362: the same halves (seed 42 + 1000*fold + repeat) and the same
    decisions (calibration on the fold's whole calibration half); statistics only over evaluation rows with
    row_mask. With an all-rows mask it must reproduce posthoc_rows exactly."""
    pooled, per_fold = [], []
    folds = sorted(oof["fold"].unique())
    data = {}
    for f in folds:
        sel = (oof["fold"] == f).to_numpy()
        data[f] = (oof.loc[sel, "score"].to_numpy(), oof.loc[sel, "TARGET"].to_numpy(), row_mask[sel])
    for k in range(n_repeats):
        halves = {f: f3.stratified_half(data[f][1], f3.split_seed(f, k)) for f in folds}
        for alpha in alphas:
            collected = {}
            for f in folds:
                p, y, keep = data[f]
                cal = halves[f]
                dec = f3.fold_decisions(p[cal], y[cal], p[~cal], alpha)
                kev = keep[~cal]
                yev = y[~cal][kev]
                for method, masks in dec.items():
                    sub = tuple(None if mm is None else mm[kev] for mm in masks)
                    per_fold.append({"repeat": k, "fold": int(f), "alpha": alpha, "method": method,
                                     "n_eval": int(kev.sum()), **f3.masks_stats(yev, *sub)})
                    collected.setdefault(method, []).append((yev, sub))
            for method, parts in collected.items():
                y_all = np.concatenate([yy for yy, _ in parts])
                cat = []
                for j in range(6):
                    pieces = [mm[j] for _, mm in parts]
                    cat.append(None if pieces[0] is None else np.concatenate(pieces))
                pooled.append({"repeat": k, "alpha": alpha, "method": method,
                               "n_eval": int(len(y_all)), **f3.masks_stats(y_all, *cat)})
    return pd.DataFrame(pooled), pd.DataFrame(per_fold)


def frames_identical(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True, ""
    except AssertionError as e:
        return False, str(e)[:500]


def analysis_F(F: pd.DataFrame, S: dict, mods: dict, n_repeats: int):
    f3 = mods["f3"]
    agg, agg_fold, per_repeat, exact = [], [], [], []
    tl2 = F["tl2"].to_numpy(dtype=bool)
    for m in S["models"]:
        oof = pd.DataFrame({"SK_ID_CURR": F["SK_ID_CURR"].to_numpy(), "fold": F["fold"].to_numpy(),
                            "TARGET": F["TARGET"].to_numpy(), "score": F[m].to_numpy(dtype=float)})
        t0 = time.perf_counter()
        pooled, per_fold = f3.posthoc_rows(oof, S["F_alphas"], n_repeats)
        p_all, f_all = f3_masked_rows(f3, oof, S["F_alphas"], n_repeats, np.ones(len(oof), dtype=bool))
        ok_p, msg_p = frames_identical(pooled, p_all)
        ok_f, msg_f = frames_identical(per_fold, f_all)
        exact.append({"model": m, "pooled_identical": ok_p, "per_fold_identical": ok_f,
                      "message": (msg_p + " " + msg_f).strip()})
        p_tl2, f_tl2 = f3_masked_rows(f3, oof, S["F_alphas"], n_repeats, tl2)
        log(f"  F {m}: posthoc_rows + re-driver (all, tl2), {n_repeats} repeats, {time.perf_counter() - t0:.1f}s; "
            f"all-rows re-driver identical: pooled {ok_p}, per fold {ok_f}")
        for pop, pr, pf in (("all", pooled, per_fold), ("tl2", p_tl2, f_tl2)):
            a = f3.aggregate(pr, ["method", "alpha"])
            af = f3.aggregate(pf, ["method", "alpha", "fold"])
            for t in (a, af):
                t.insert(0, "model", m)
                t.insert(1, "population", pop)
                t["n_repeats"] = n_repeats
            agg.append(a)
            agg_fold.append(af)
            pr2 = pr.copy()
            pr2.insert(0, "model", m)
            pr2.insert(1, "population", pop)
            pr2.insert(2, "scope", "pooled")
            pf2 = pf.copy()
            pf2.insert(0, "model", m)
            pf2.insert(1, "population", pop)
            pf2.insert(2, "scope", "fold")
            per_repeat.extend([pr2, pf2])
    return (pd.concat(agg, ignore_index=True), pd.concat(agg_fold, ignore_index=True),
            pd.concat(per_repeat, ignore_index=True), exact)


def thresholds_table(S: dict, thr: dict, cutoffs: dict) -> pd.DataFrame:
    rows = []
    for m in S["models"]:
        for k, t in thr[m]["crossfit80"].items():
            rows.append({"model": m, "rule": "crossfit80", "fold": int(k), "threshold": t,
                         "decision": "reject iff p >= threshold (fold k; cut-off from folds != k)",
                         "source": "make_metrics_table.py:68-70; src/metrics.py:105"})
        for k, t in thr[m]["f1"].items():
            rows.append({"model": m, "rule": "f1", "fold": int(k), "threshold": t,
                         "decision": "flag iff p >= threshold (fold k; F1-optimal on folds != k)",
                         "source": "make_metrics_table.py:63-65; src/metrics.py:77-99"})
        rows.append({"model": m, "rule": "h7_global", "fold": "all", "threshold": cutoffs[m],
                     "decision": f"approve iff p <= threshold (np.quantile of pooled OOF p, {S['D_q']})",
                     "source": "h7_fairness.py:42-44, :64"})
        rows.append({"model": m, "rule": "global80", "fold": "all", "threshold": np.nan,
                     "lowest_rejected_score": thr[m]["global80_lowest_rejected"],
                     "highest_approved_score": thr[m]["global80_highest_approved"],
                     "decision": "reject the round(0.2 n) highest pooled scores (mergesort order); rank rule",
                     "source": "qa_cost_80.py:112-118"})
        for mg in S["E_margins"]:
            for lgd in S["E_lgds"]:
                rows.append({"model": m, "rule": "i8_breakeven", "fold": "all", "threshold": mg / (mg + lgd),
                             "margin": mg, "lgd": lgd,
                             "decision": "approve iff PD < margin / (margin + LGD); context, model-independent",
                             "source": "i8_prior_shift.py:125"})
    cols = ["model", "rule", "fold", "threshold", "lowest_rejected_score", "highest_approved_score", "margin", "lgd",
            "decision", "source"]
    return pd.DataFrame(rows).reindex(columns=cols)


# ----------------------------------------------------------------------------- disclosure columns (tables)
# config same_rows_fits, items "labels yes": the columns of each table that come from a fit with labels on the
# same rows they are reported on. The "labels no" item (H7 t, global80, quantile bin edges) is not flagged in
# the tables; summary.json carries the config text.
SAME_ROWS_COLUMNS = {
    "calibration": "calib_intercept, calib_slope (joint recalibration fitted on the rows it is evaluated on, "
                   "d3:90-93; a diagnostic)",
    "i8_calibration": "calib_intercept, calib_slope (weighted joint recalibration on all rows, d3:90-93; a "
                      "diagnostic)",
    "i8_contract": "calib_intercept, calib_slope (on the contract type's own rows, d3:90-93; a diagnostic); "
                   "ece_after_global_to_group_correction, mean_pd_after_correction (correction to the contract "
                   "type's own default rate, i8:197-199)",
    "i8_thresholds": "oracle_raw_threshold, oracle_insample_approval, oracle_insample_profit_pa (oracle cut-off "
                     "chosen on all rows, i8:126; 'in-sample (optimistic)', i8:261)",
    "i8_contract_profit": "oracle_threshold, oracle_approval, oracle_profit_pa (oracle cut-off chosen per contract "
                          "type on its own rows, i8:211)",
    "f3": "every metric column: the target shares a, r come from the calibration half scored against itself "
          "(f3:314-316); the cut-offs are then applied to the evaluation half",
}
SAME_ROWS_COLUMNS["f3_by_fold"] = SAME_ROWS_COLUMNS["f3"]
F3_THRESHOLD_METHODS = ("threshold_matched", "threshold_symmetric")
STATUS_LEGEND = ("'tested' on the T1 / T2 rows of tables/st7_posthoc_approve80_boot.csv (kind test; config "
                 "descriptive_vs_tested.tests, one Holm family m = 2); 'descriptive' on every other row of every "
                 "analysis table (config descriptive_vs_tested.descriptive: all of A-F except T1-T2, every bootstrap "
                 "CI, every per-group DeLong and every TL2 number). Not added to st7_posthoc_parity.csv (a check, "
                 "not an analysis) or results/revision/r6_n1/f3_per_repeat.csv (raw per-repeat rows).")


def same_rows_rows(name: str, t: pd.DataFrame) -> np.ndarray:
    """Rows of a table that carry the same-rows-fit columns of SAME_ROWS_COLUMNS[name]."""
    if name == "calibration":
        return (t["scope"] == "pooled").to_numpy()            # per-fold rows: calib_metrics(slope=False)
    if name in ("f3", "f3_by_fold"):
        return t["method"].isin(F3_THRESHOLD_METHODS).to_numpy()
    return np.ones(len(t), dtype=bool)


def disclose(name: str, t: pd.DataFrame) -> pd.DataFrame:
    """Append `status` (tested / descriptive) to every analysis table and, where the config lists a same-rows
    fit with labels, `same_rows_fit_columns`. Existing columns and values are unchanged."""
    if name == "parity":
        return t
    t = t.copy()
    status = np.full(len(t), "descriptive", dtype=object)
    if name == "approve80_boot":
        status[(t["kind"] == "test").to_numpy()] = "tested"
    t["status"] = status
    if name in SAME_ROWS_COLUMNS:
        t["same_rows_fit_columns"] = np.where(same_rows_rows(name, t), SAME_ROWS_COLUMNS[name], "")
    return t


# ----------------------------------------------------------------------------- 4. parity
class Parity:
    def __init__(self, tol_det: float, tol_flag: float, enforce: bool):
        self.tol_det, self.tol_flag, self.enforce = tol_det, tol_flag, enforce
        self.rows: list[dict] = []

    def add(self, target, file, model, compared, kind, new, ref, enforce=True, note=""):
        new = np.atleast_1d(np.asarray(new, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        if new.shape != ref.shape:
            mx, mrel, nval = float("inf"), float("inf"), int(ref.size)
            note = (note + f" shape {new.shape} vs {ref.shape}").strip()
        else:
            both = np.isnan(new) & np.isnan(ref)
            d = np.where(both, 0.0, np.abs(new - ref))
            d = np.where(np.isnan(d), np.inf, d)
            mx = float(d.max()) if d.size else 0.0
            scale = np.where(np.abs(ref) > 0, np.abs(ref), 1.0)
            mrel = float((d / scale).max()) if d.size else 0.0
            nval = int(ref.size)
        if kind == "count":
            tol, ok = 0.0, mx == 0.0
        elif kind == "deterministic":
            tol, ok = self.tol_det, mx <= self.tol_det
        else:                                  # lbfgs fits, bootstrap CIs: flagged above tol_flag
            tol, ok = self.tol_flag, mx <= self.tol_flag
        hard = kind in ("count", "deterministic") and enforce
        if ok:
            status = "pass"
        elif hard and self.enforce:
            status = "FAIL"
        elif hard:
            status = "fail_not_enforced_smoke"
        else:
            status = "flag"
        self.rows.append({"model": model, "target": target, "file": file, "compared": compared, "kind": kind,
                          "enforced": bool(hard and self.enforce), "n_values": nval, "max_abs_diff": mx,
                          "max_rel_diff": mrel, "tol": tol, "status": status, "note": note})

    def add_text(self, target, file, model, compared, new, ref, enforce=True, note=""):
        new, ref = [str(x) for x in np.atleast_1d(new)], [str(x) for x in np.atleast_1d(ref)]
        ok = new == ref
        hard = enforce
        status = "pass" if ok else ("FAIL" if hard and self.enforce else
                                    ("fail_not_enforced_smoke" if hard else "flag"))
        self.rows.append({"model": model, "target": target, "file": file, "compared": compared, "kind": "text",
                          "enforced": bool(hard and self.enforce), "n_values": len(ref),
                          "max_abs_diff": 0.0 if ok else float("inf"), "max_rel_diff": 0.0 if ok else float("inf"),
                          "tol": 0.0, "status": status, "note": note})

    def frames(self, target, file, model, new, ref, keys, kind_of, enforce=True, skip=(), note=""):
        new = new.reset_index(drop=True)
        ref = ref.reset_index(drop=True)
        if len(new) != len(ref):
            self.add(target, file, model, "row count", "count", [len(new)], [len(ref)], enforce, note)
            return
        if keys:
            new = new.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
            ref = ref.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
            for k in keys:
                if pd.api.types.is_numeric_dtype(ref[k]) and pd.api.types.is_numeric_dtype(new[k]):
                    self.add(target, file, model, f"key {k}", "deterministic", new[k].to_numpy(float),
                             ref[k].to_numpy(float), enforce, note)
                else:
                    self.add_text(target, file, model, f"key {k}", new[k].astype(str).to_numpy(),
                                  ref[k].astype(str).to_numpy(), enforce, note)
        for c in ref.columns:
            if c in keys or c in skip:
                continue
            if c not in new.columns:
                self.add_text(target, file, model, c, ["<missing in new>"], ["<present>"], enforce, note)
                continue
            if pd.api.types.is_numeric_dtype(ref[c]) or pd.api.types.is_bool_dtype(ref[c]):
                self.add(target, file, model, c, kind_of(c), pd.to_numeric(new[c]).to_numpy(float),
                         ref[c].to_numpy(float), enforce, note)
            else:
                self.add_text(target, file, model, c, new[c].astype(str).to_numpy(), ref[c].astype(str).to_numpy(),
                              enforce, note)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def run_parity(S, mods, par: Parity, res: dict, F_full_auc: dict, smoke: bool):
    PF = {k: ROOT / v for k, v in PARITY_FILES.items()}
    rel = {k: v for k, v in PARITY_FILES.items()}

    def det(_c):
        return "deterministic"

    # 1 posthoc_full calibration_summary / calibration.csv (model u1_bag3)
    ref = pd.read_csv(PF["posthoc_calibration_summary"])
    ref = ref[ref["model"] == REF]
    new = res["posthoc_rows"]
    new = new[(new["model"] == REF) & (new["population"] == "all")].drop(columns=["population"])
    par.frames("posthoc_full calibration_summary", rel["posthoc_calibration_summary"], REF, new, ref, ["model"],
               lambda c: "count" if c == "n" else "deterministic")
    ref = pd.read_csv(PF["posthoc_calibration_bins"])
    ref = ref[ref["model"] == REF]
    new = res["rel"]
    new = new[(new["model"] == REF) & (new["population"] == "all")].drop(columns=["population"])
    par.frames("posthoc_full calibration.csv", rel["posthoc_calibration_bins"], REF, new, ref,
               ["model", "binning", "bin"], lambda c: "count" if c == "n" else "deterministic")
    # 2 D3 overall, row unweighted
    ref = pd.read_csv(PF["d3_overall"])
    ref = ref[ref["weighting"] == "unweighted"].drop(columns=["weighting"])
    cal = res["cal"]
    new = cal[(cal["model"] == REF) & (cal["population"] == "all") & (cal["variant"] == "raw")
              & (cal["scope"] == "pooled")]
    new = new[[c for c in ref.columns]]
    par.frames("d3_calibration_shift d3_overall (unweighted)", rel["d3_overall"], REF, new, ref, [],
               lambda c: "lbfgs" if c in ("calib_intercept", "calib_slope") else "deterministic")
    # 3 U4 calibration.best_single_platt (u1_bag3)
    u4s = json.loads(PF["u4_summary"].read_text(encoding="utf-8"))
    if u4s.get("best_single_model") != REF:
        par.add_text("u4_blend_calibrate best_single_platt", rel["u4_summary"], REF, "best_single_model",
                     [REF], [u4s.get("best_single_model")])
    y = res["F"]["TARGET"].to_numpy(dtype=int)
    fold = res["F"]["fold"].to_numpy(dtype=int)
    got = mods["u4"].metrics(y, res["recal"][REF]["platt"], fold)
    for k, v in u4s["calibration"]["best_single_platt"].items():
        par.add("u4_blend_calibrate best_single_platt", rel["u4_summary"], REF, k,
                "deterministic" if k == "default_rate" else "lbfgs", [got[k]], [v])
    # 4 tables/main_metrics_full.csv row u1_bag3 (all numeric columns) + model_row on the U1 CSV
    mm = pd.read_csv(PF["main_metrics"])
    ref = mm[mm["source"].astype(str).str.endswith("kaggle_oof_predictions.csv:u1_bag3")]
    ct = res["c_table"]
    sub = ct[(ct["model"] == REF) & (ct["population"] == "all")].set_index("rule")
    wide = {c: sub.loc["crossfit80", c] for c in ("n", "AUROC", "Gini", "PR-AUC", "Brier", "KS", "ECE",
                                                  "AUROC_fold_mean", "AUROC_fold_sd")}
    wide["f1_threshold_source"] = "crossfit_other_folds"
    for prefix, rule in (("f1", "f1"), ("approve80", "crossfit80")):
        for k in ("F1", "Sensitivity", "Specificity", "Precision", "BalancedAcc", "MCC", "FlagRate",
                  "TP", "FP", "TN", "FN"):
            wide[f"{prefix}_{k}"] = sub.loc[rule, k]
    new = pd.DataFrame([wide])
    count_cols = {"n"} | {f"{p}_{k}" for p in ("f1", "approve80") for k in ("TP", "FP", "TN", "FN")}
    par.frames("tables/main_metrics_full.csv (u1_bag3 row)", rel["main_metrics"], REF, new, ref, [],
               lambda c: "count" if c in count_cols else "deterministic", skip=("model", "source"))
    if not smoke:
        mr = mods["mmt"].model_row("U1", ROOT / S["inputs"]["u1_oof"], REF, None)
        ref2 = pd.DataFrame([{k: v for k, v in mr.items() if k not in ("model", "source")}])
        par.frames("make_metrics_table.model_row(U1 CSV) vs in-memory replica", S["inputs"]["u1_oof"], REF,
                   new, ref2, [], lambda c: "count" if c in count_cols else "deterministic",
                   note="replica of model_row L96-112 used for st7 (no CSV)")
    # 5 qa_cost_80 approve80_counts (u1_bag3), crossfit80 thresholds; posthoc f1 thresholds
    ref = pd.read_csv(PF["qa_counts"])
    ref = ref[ref["model_key"] == REF].drop(columns=["model_key", "model"]).rename(columns={"sensitivity": "sensitivity_qa"})
    cols = [c for c in ref.columns if c != "rule"]
    new = ct[(ct["model"] == REF) & (ct["population"] == "all") & ct["rule"].isin(["crossfit80", "global80"])]
    new = new[["rule", *cols]]
    cnt_cols = {"n", "defaulters_total", "caught_defaulters_rejected", "missed_defaulters_approved",
                "good_rejected", "good_approved"}
    par.frames("qa_cost_80 approve80_counts.csv (u1_bag3)", rel["qa_counts"], REF, new, ref, ["rule"],
               lambda c: "count" if c in cnt_cols else "deterministic")
    qas = json.loads(PF["qa_summary"].read_text(encoding="utf-8"))
    tq = qas["crossfit80_thresholds_by_fold"][REF]
    th = res["thr"][REF]
    ks = sorted(tq, key=int)
    par.add("qa_cost_80 summary crossfit80_thresholds_by_fold.u1_bag3", rel["qa_summary"], REF, "threshold (5 folds)",
            "deterministic", [th["crossfit80"].get(int(k), np.nan) for k in ks], [tq[k] for k in ks])
    phs = json.loads(PF["posthoc_summary"].read_text(encoding="utf-8"))
    if phs.get("threshold_rule") != "f1":
        par.add_text("posthoc_full summary thresholds_by_fold", rel["posthoc_summary"], REF, "threshold_rule",
                     ["f1"], [phs.get("threshold_rule")])
    tp = phs["models"][REF]["thresholds_by_fold"]
    ks = sorted(tp, key=int)
    par.add("posthoc_full summary models.u1_bag3.thresholds_by_fold (f1)", rel["posthoc_summary"], REF,
            "threshold (5 folds)", "deterministic", [th["f1"].get(int(k), np.nan) for k in ks], [tp[k] for k in ks])
    # 6 I8, five tables
    E = res["E"]
    i8kind = lambda c: ("lbfgs" if c in ("calib_intercept", "calib_slope")  # noqa: E731
                        else "count" if c in ("n", "fold", "is_base") else "deterministic")
    for key, ekey, keys in (("i8_calibration", "cal", ["target_rate", "variant"]),
                            ("i8_by_fold", "folds", ["target_rate", "fold"]),
                            ("i8_thresholds", "thr", ["target_rate", "margin", "lgd"]),
                            ("i8_contract", "ct", ["contract_type"]),
                            ("i8_contract_profit", "ctp", ["contract_type", "margin", "lgd"])):
        ref = pd.read_csv(PF[key])
        new = E[ekey]
        new = new[new["model"] == REF].drop(columns=["model"])
        par.frames(f"i8_prior_shift_full {Path(rel[key]).name}", rel[key], REF, new, ref, keys, i8kind)
    # 7 H7 on h7_parity_oof
    h7tab, h7gaps, h7t = res["h7_parity"]
    mname = "lightgbm_tuned_u1_all_features (PREDICTION)"
    ref = pd.read_csv(PF["h7_subgroups"])
    par.frames("h7_fairness h7_subgroups.csv", rel["h7_subgroups"], mname, h7tab, ref, ["attribute", "group"],
               lambda c: ("count" if c in ("n", "n_default") else
                          "bootstrap" if c in ("auroc_ci_low", "auroc_ci_high") else "deterministic"))
    ref = pd.read_csv(PF["h7_gaps"])
    par.frames("h7_fairness h7_gaps.csv", rel["h7_gaps"], mname, h7gaps, ref, ["attribute"],
               lambda c: "count" if c in ("groups_used", "min_n") else "deterministic")
    h7s = json.loads(PF["h7_summary"].read_text(encoding="utf-8"))
    par.add("h7_fairness summary.json threshold", rel["h7_summary"], mname, "threshold", "deterministic",
            [h7t], [h7s["threshold"]])
    # 8 F3 code path on the smoke OOF (flag only)
    pooled_s, agg_s = res["f3_smoke"]
    fkind = lambda c: ("count" if c in ("n_eval", "n_defaulters_approved", "repeat") else "deterministic")  # noqa: E731
    ref = pd.read_csv(PF["f3_smoke_pooled"])
    par.frames("f3_conformal_reject smoke per_repeat_pooled.csv", rel["f3_smoke_pooled"], "lightgbm (smoke OOF)",
               pooled_s, ref, ["repeat", "alpha", "method"], fkind, enforce=False,
               note="flag only: run had git_dirty true at 34714d3; f3 committed later in 5a803fd")
    ref = pd.read_csv(PF["f3_smoke_by_alpha"])
    par.frames("f3_conformal_reject smoke summary_by_alpha.csv", rel["f3_smoke_by_alpha"], "lightgbm (smoke OOF)",
               agg_s, ref, ["method", "alpha"], lambda c: "deterministic", enforce=False,
               note="flag only: run had git_dirty true at 34714d3; f3 committed later in 5a803fd")
    par.add("f3_conformal_reject smoke OOF row count (config parity target)", S["inputs"]["f3_smoke_oof"],
            "lightgbm (smoke OOF)", f"len(load_oof(f3_smoke_oof, 'lightgbm')) vs the config's "
            f"'({S['f3_smoke_rows']:,} rows)'", "count", [res["f3_smoke_n_rows"]], [S["f3_smoke_rows"]],
            enforce=False, note="flag only, like the other F3 smoke checks; reference value from the config text")
    # 9 st7 pooled and TL2 AUROC
    gm = pd.read_csv(PF["gap_members"])
    g = gm[gm["name"] == "st7"].iloc[0]
    st7s = json.loads(PF["st7_summary"].read_text(encoding="utf-8"))
    par.add("gap_members.csv st7 pooled", rel["gap_members"], "st7", "AUROC pooled", "deterministic",
            [F_full_auc["all"]], [g["pooled"]])
    par.add("st7/summary.json combiners.c_lr.auroc", rel["st7_summary"], "st7", "AUROC pooled", "deterministic",
            [F_full_auc["all"]], [st7s["combiners"]["c_lr"]["auroc"]])
    par.add("gap_members.csv st7 cash_bb (= TL2)", rel["gap_members"], "st7", "AUROC tl2", "deterministic",
            [F_full_auc["tl2"]], [g["cash_bb"]])


# ----------------------------------------------------------------------------- 5. figures
def _style(plt):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
                         "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.unicode_minus": False, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def _save(fig, stem: Path) -> list[Path]:
    out = []
    for ext in ("pdf", "png"):
        p = stem.with_suffix(f".{ext}")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, facecolor="white", metadata={"CreationDate": None} if ext == "pdf" else None)
        out.append(p)
    return out


def plot_reliability(rel: pd.DataFrame, population: str, n_rows: int, stem: Path, smoke: bool) -> list[Path]:
    """Copy of src/posthoc_full.py:295-319 (quantile bins, Wilson 95 % CI, st7 and U1 in one panel) with a
    per-population title, drawn at the report width (6.27 in) with the report palette."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    data = rel[(rel["population"] == population) & (rel["binning"] == "quantile")]
    fig = plt.figure(figsize=(FIG_W, 4.35))
    ax = fig.add_axes([0.095, 0.25, 0.875, 0.64])
    top = max(float(data["mean_predicted"].max()), float(data["observed_ci_high"].max()), 0.05) * 1.05
    ax.plot([0, top], [0, top], color=INK2, lw=0.9, ls=(0, (4, 3)), label="Perfect calibration", zorder=1)
    for model, color, marker, label in (("st7", C_ST7, "o", "st7 (final model)"),
                                        (REF, C_U1, "s", "U1 (u1_bag3)")):
        part = data[data["model"] == model]
        ax.errorbar(part["mean_predicted"], part["observed_rate"],
                    yerr=[part["observed_rate"] - part["observed_ci_low"],
                          part["observed_ci_high"] - part["observed_rate"]],
                    color=color, lw=1.4, marker=marker, ms=4.6, mec="white", mew=0.7, capsize=2, elinewidth=0.9,
                    label=label, zorder=3)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Mean predicted PD in the bin (10 quantile bins of each model's own scores)")
    ax.set_ylabel("Observed default rate (95 % Wilson CI)")
    who = "all applicants" if population == "all" else "TL2 rows"
    ax.set_title(f"Reliability diagram, pooled OOF: {who} (n = {n_rows:,})" + (" [SMOKE]" if smoke else ""),
                 loc="left", color=INK, pad=6)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    note = ("Bins: deciles of the model's pooled out-of-fold PD (src/posthoc_full.py calibration_bins, quantile). "
            "Each point is one bin: mean predicted PD (x) against the observed default rate (y); bars are 95 % "
            "Wilson intervals. Points on the dashed line are calibrated. Scores are the raw st7 c_lr probability "
            "and the U1 bag; no recalibration.")
    if population == "tl2":
        note += (" TL2 = cash loan with a bureau_balance record (the test-like lens); bin edges come from the TL2 "
                 "scores, and the scores come from models fitted on all rows.")
    fig.text(0.095, 0.03, textwrap.fill(note, 128), ha="left", va="bottom", fontsize=FS_MIN, color=INK2,
             linespacing=1.3)
    out = _save(fig, stem)
    plt.close(fig)
    return out


def plot_f3(agg: pd.DataFrame, alphas, n_repeats: int, stem: Path, smoke: bool, caveat: str) -> list[Path]:
    """Copy of f3_conformal_reject.py:135-169 (coverage and set shares vs alpha, mean +- SD over repeats),
    st7, population all, drawn at the report width (6.27 in). `caveat` (the config's F3 caveat) is the second
    subtitle line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    d = agg[(agg["model"] == "st7") & (agg["population"] == "all")
            & (agg["method"] == "conformal_mondrian")].sort_values("alpha")
    al = d["alpha"].to_numpy()
    # layout in inches: title block 0.82 (title + two subtitle lines), axes 1.71, ticks + legend 1.08
    H = 3.61
    fig = plt.figure(figsize=(FIG_W, H))
    bottom, top = 1.08 / H, 1 - 0.82 / H
    ax = fig.add_axes([0.085, bottom, 0.38, top - bottom])
    ax2 = fig.add_axes([0.595, bottom, 0.38, top - bottom])
    # the two classes agree to ~1e-3 (SD <= 0.005): drawn at the same x, class 1 and the target hid class 0
    # (review R2-FIG1). Classes side by side (x -/+ F3_DODGE); target as a short horizontal bar at each alpha,
    # so the offset does not move a point off its target. Same data as f3 L135-169.
    ax.hlines(1 - al, al - F3_TARGET_HALF, al + F3_TARGET_HALF, color=INK, lw=1.3, label="Target 1 \u2212 alpha",
              zorder=2)
    ax.errorbar(al + F3_DODGE, d["coverage_class1_mean"], yerr=d["coverage_class1_std"], color=C_U1, marker="s",
                ms=5, mec="white", mew=0.7, lw=1.4, capsize=3, label="Coverage, defaulters (y = 1)", zorder=3)
    ax.errorbar(al - F3_DODGE, d["coverage_class0_mean"], yerr=d["coverage_class0_std"], color=C_ST7, marker="o",
                ms=5.5, mfc="white", mec=C_ST7, mew=1.3, lw=1.4, capsize=3, label="Coverage, non-defaulters (y = 0)",
                zorder=4)
    ax.set_title("Per-class coverage vs alpha", loc="left", color=INK)
    ax.set_ylabel("Coverage (evaluation halves)")
    for col, lab, color, mk in (("share_singleton", "Singleton (auto decision)", C_ST7, "o"),
                                ("share_review", "{0, 1} (manual review)", C_U1, "s"),
                                ("share_empty", "Empty set", C_3, "^")):
        ax2.errorbar(al, d[col + "_mean"], yerr=d[col + "_std"], color=color, marker=mk, ms=5, mec="white",
                     mew=0.7, lw=1.4, capsize=3, label=lab, zorder=3)
    ax2.set_title("Prediction-set shares vs alpha", loc="left", color=INK)
    ax2.set_ylabel("Share of evaluation-half applicants")
    ax2.set_ylim(-0.03, 1.03)
    for a in (ax, ax2):
        a.set_xlabel("alpha" if a is ax2 else f"alpha (y = 0 at alpha \u2212 {F3_DODGE:g}, y = 1 at alpha + "
                                              f"{F3_DODGE:g})")
        a.set_xticks(alphas)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        h, lab = a.get_legend_handles_labels()
        if a is ax:                      # legend order: y = 0, y = 1, target (drawing order differs)
            first = ["Coverage, non-defaulters (y = 0)", "Coverage, defaulters (y = 1)"]
            idx = [lab.index(s) for s in first] + [i for i, s in enumerate(lab) if s not in first]
            h, lab = [h[i] for i in idx], [lab[i] for i in idx]
        a.legend(h, lab, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, labelcolor=INK,
                 handlelength=2.2)
    fig.text(0.085, 1 - 0.07 / H, "F3: Mondrian (class-conditional) split-conformal reject option on the st7 OOF"
             + (" [SMOKE]" if smoke else ""), ha="left", va="top", fontsize=9, color=INK)
    sub = (f"Fold-wise 50/50 calibration per outer fold (seed 42 + 1000 \u00d7 fold + repeat); mean \u00b1 SD "
           f"over {n_repeats} repeats; " + ("smoke sample" if smoke else "all 307,511 rows"))
    fig.text(0.085, 1 - 0.27 / H, sub + "\n" + caveat, ha="left", va="top", fontsize=FS_MIN, color=INK2,
             linespacing=1.35)
    out = _save(fig, stem)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- main
def env_info() -> dict:
    import matplotlib
    import scipy
    import sklearn
    import yaml
    return {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__,
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                           "OPENBLAS_NUM_THREADS")},
            "n_jobs": 1, "processes": 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT), help="root for every output path (default: repository)")
    ap.add_argument("--smoke", action="store_true", help="stratified row sample, reduced n_boot; parity not enforced")
    ap.add_argument("--smoke-frac", type=float, default=0.05, help="smoke row fraction (stratified, seed 42)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    warnings.filterwarnings("ignore", message="invalid value encountered")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_root = Path(a.out_root).resolve()
    cwd_at_start = Path.cwd().resolve()
    if cwd_at_start != ROOT:
        os.chdir(ROOT)                    # src.folds uses paths relative to the repository root
    if a.smoke and (out_root == ROOT or ROOT in out_root.parents):
        log(f"--smoke must write under a scratch --out-root outside the repository (got {out_root.as_posix()}); "
            "exit 2")
        return 2
    out_dir = out_root / OUT_DIR_REL
    log(f"R6 N1 st7 post-hoc | started {started} | smoke={a.smoke} | out_root={out_root.as_posix()}")

    # 0. provenance at start: the code that runs (the script is read once by the interpreter at start)
    script_start = file_provenance(SCRIPT_REL)
    log(f"script {SCRIPT_REL}: sha256 {script_start['sha256']} | git blob {script_start['git_blob_hash_object']} "
        f"| tracked {script_start['tracked']} | git status {script_start['git_status_porcelain']!r}")

    # 1. config guard (before any data is read); git HEAD resolved inside it
    cfg, text, cfg_info = config_guard()
    git_start = git_state()
    log(f"config guard ok: {CONFIG_REL} sha256 {cfg_info['sha256'][:16]} blob {cfg_info['git_blob_hash_object'][:12]} "
        f"| last commit {cfg_info['last_commit'][:60]} | prereg commit {str(cfg_info['prereg_commit'])[:12]} | "
        f"{cfg_info['amendment_check']} | amendments {cfg_info['amendments_at_run']}")
    log(f"git HEAD at start {cfg_info['git_commit_at_guard']} (branch {git_start['branch']})")
    S = read_settings(cfg, text)
    # the config's F3 caveat (analyses.F_f3_conformal.summary), verbatim, plus what it implies for the outputs
    f3_caveat = f"{S['F_caveat']}; the singleton {{1}} share is descriptive"
    n_boot_A = SMOKE["A_n_boot"] if a.smoke else S["A_n_boot"]
    n_boot_C = SMOKE["C_n_boot"] if a.smoke else S["C_n_boot"]
    n_boot_D = SMOKE["D_n_boot"] if a.smoke else S["D_n_boot"]
    n_rep_F = SMOKE["F_n_repeats"] if a.smoke else S["F_n_repeats"]
    log(f"settings: A n_boot {n_boot_A}, C n_boot {n_boot_C} batch {S['C_batch']}, H7 n_boot {n_boot_D}, "
        f"F3 alphas {S['F_alphas']} repeats {n_rep_F}, priors {S['E_priors']}, tol {S['tol_det']} / {S['tol_flag']}")

    # imports of the cited helpers (module import has no side effects beyond sys.path / env defaults)
    with Timer("imports"):
        import src.metrics as met
        import src.posthoc_full as ph
        from scripts import make_metrics_table as mmt
        from scripts.findings import d3_calibration_shift as d3
        from scripts.findings import h7_fairness as h7
        from scripts.findings import i8_prior_shift as i8
        from scripts.findings import u4_blend_calibrate as u4
        from scripts.pilots import f3_conformal_reject as f3
        from scripts.qa import qa_cost_80 as qa
    mods = {"metrics": met, "ph": ph, "mmt": mmt, "d3": d3, "h7": h7, "i8": i8, "u4": u4, "f3": f3, "qa": qa}
    svc = settings_vs_code(S, mods)
    deviations = []
    for r in svc:
        if not r["equal"]:
            deviations.append({"item": f"config vs code: {r['item']}", "config": r["config"], "used": r["code"],
                               "reason": "the cited code hard-codes this value; the code value is used and the "
                                         "mismatch is reported (no silent choice)"})
            log(f"DEVIATION config vs code: {r}")

    # SHA-256 of every input and parity target, taken before the adapter (and later the parity step) reads them
    with Timer("input + parity-target SHA-256 (start)"):
        inputs_sha_start = hash_files(S["inputs"])
        parity_sha_start = hash_files(PARITY_FILES)
    for k, v in inputs_sha_start.items():
        log(f"  input {k}: {v['path']} sha256 {v['sha256'][:16]} ({v['bytes']:,} bytes)")

    def write_failure(name: str, payload: dict) -> Path:
        """Every *_failure.json: the failure-specific payload plus provenance, the smoke flag, the input and
        parity-target SHA-256 at start, and which existing outputs come from an earlier run."""
        assert name in FAILURE_FILES, name
        p = out_dir / name
        others = sorted(q.name for q in out_dir.glob("*_failure.json") if q.name != name) if out_dir.exists() else []
        write_json(p, {"written_by": SCRIPT_REL, "failure": name, "started_utc": started,
                       "smoke": bool(a.smoke), "smoke_frac": a.smoke_frac if a.smoke else None,
                       "reported_result": False, "argv": sys.argv[1:], "out_root": out_root.as_posix(),
                       "config": cfg_info, "script": script_start,
                       "inputs_sha256_at_start": inputs_sha_start,
                       "parity_targets_sha256_at_start": parity_sha_start,
                       "existing_outputs": earlier_outputs(out_root, out_dir, started),
                       "other_failure_files_in_output_folder": others,
                       **payload})
        return p

    # 2. adapter + alignment
    with Timer("adapter + alignment"):
        F_full, align, row_order = build_adapter(S)
    for c in align:
        log(f"  alignment {'ok  ' if c['pass'] else 'FAIL'} {c['check']}"
            + (f" | {', '.join(f'{k}={v}' for k, v in c.items() if k not in ('check', 'pass'))}"
               if len(c) > 2 else ""))
    if F_full is None or not all(c["pass"] for c in align):
        p = write_failure("alignment_failure.json", {"alignment_checks": align})
        log(f"ALIGNMENT FAILURE: wrote {p.as_posix()}; exit 2")
        return 2
    from sklearn.metrics import roc_auc_score
    full_auc = {"all": float(roc_auc_score(F_full["TARGET"], F_full["st7"])),
                "tl2": float(roc_auc_score(F_full.loc[F_full["tl2"], "TARGET"], F_full.loc[F_full["tl2"], "st7"]))}
    if a.smoke and a.smoke_frac < 1.0:
        F = (F_full.groupby("TARGET", group_keys=False).sample(frac=a.smoke_frac, random_state=42)
             .sort_values("SK_ID_CURR").reset_index(drop=True))
        log(f"SMOKE: stratified {a.smoke_frac:.0%} sample, {len(F):,} rows ({int(F['TARGET'].sum()):,} defaulters, "
            f"{int(F['tl2'].sum()):,} TL2)")
    else:
        F = F_full
    masks = {"all": np.ones(len(F), dtype=bool), "tl2": F["tl2"].to_numpy(dtype=bool)}

    # 3. analyses
    res: dict = {"F": F}
    checks: list[dict] = list(row_order)   # informational (fatal False): not counted as failures, see below
    with Timer("A calibration + B recalibration"):
        cal, rel, cal_boot, posthoc_rows, recal, ck = analysis_A_B(F, S, mods, masks, n_boot_A)
        res.update(cal=cal, rel=rel, cal_boot=cal_boot, posthoc_rows=posthoc_rows, recal=recal)
        checks += ck
    with Timer("C approve80"):
        c_table, dec, thr, counts_all, ck = analysis_C(F, S, mods, masks)
        res.update(c_table=c_table, thr=thr)
        checks += ck
    with Timer("C bootstrap"):
        c_boot = bootstrap_C(F, S, mods, dec, counts_all, n_boot_C, S["C_batch"])
    with Timer("tests T1-T2"):
        tests, m_family = tests_T1_T2(F, S, dec, c_table)
        if m_family != S["T_m"]:
            deviations.append({"item": "Holm family size", "config": S["T_m"], "used": m_family,
                               "reason": "number of tests computed"})
        for _, r in tests.iterrows():
            log(f"  {r['test']} {r['metric']}: st7 {r['st7_rate']:.6f} vs U1 {r['u1_bag3_rate']:.6f}; discordant "
                f"{r['st7_correct_only']} / {r['u1_bag3_correct_only']}; p {r['p_value']:.4g}, Holm {r['p_holm']:.4g}"
                f" -> {r['label']}")
        if not a.smoke:
            for _, r in tests.iterrows():
                checks.append({"check": f"{r['test']}: class size = config ({r['n_class_expected']})",
                               "pass": bool(r["n_class"] == r["n_class_expected"])})
        checks += [{"check": f"{r['test']}: rate difference = (b - c) / n_class", "pass": bool(r["rate_check"])}
                   for _, r in tests.iterrows()]
    approve_boot = pd.concat([c_boot, tests], ignore_index=True, sort=False)
    with Timer("D H7 subgroups"):
        h7_sub, h7_gaps, h7_delong, cutoffs, ck = analysis_D(F, S, mods, dec, n_boot_D)
        checks += ck
    with Timer("D H7 parity run (h7_parity_oof)"):
        res["h7_parity"] = h7_parity_frames(S, mods, n_boot_D)
    with Timer("E I8 prior shift"):
        E, i8_fold_counts = analysis_E(F, S, mods)
        res["E"] = E
    with Timer("diagnostic: calib_intercept / calib_slope (lbfgs tol 1e-4) vs exact MLE"):
        try:
            recal_diag = recal_mle_diagnostic(F, S, mods, masks, res)
            for t, v in recal_diag["by_table"].items():
                log(f"  {t}: {v['n_rows']} rows, max |table - MLE| intercept {v['max_intercept_abs_diff']:.3g}, "
                    f"slope {v['max_slope_abs_diff']:.3g}; max |grad| / sum(w) at the table values "
                    f"{v['grad_max_per_weight_at_table_range'][0]:.2g} to "
                    f"{v['grad_max_per_weight_at_table_range'][1]:.2g}, at the MLE "
                    f"{v['grad_max_per_weight_at_mle_max']:.2g}; Newton converged {v['all_newton_converged']}")
            for t, v in recal_diag["decimal_stability"].items():
                log(f"  {t}: round(table, d) == round(MLE, d) on every row up to d = {v['stable_decimals']}; "
                    f"values differing by d {v['n_values_differing_by_decimals']}")
            for sc in recal_diag["solver_check"]:
                log(f"  solver check ({sc['row']}): Newton vs sklearn lbfgs tol 1e-12, max |diff| "
                    f"{sc['max_abs_diff']:.3g}")
        except Exception as e:  # noqa: BLE001  (a diagnostic: recorded, never changes a table)
            recal_diag = {"error": f"{type(e).__name__}: {e}"}
            log(f"  DIAGNOSTIC ERROR (recorded in summary.json, no table affected): {recal_diag['error']}")
    with Timer("F F3 conformal"):
        f3_agg, f3_fold, f3_rep, f3_exact = analysis_F(F, S, mods, n_rep_F)
    with Timer("F F3 smoke-OOF parity run"):
        oof_s, _ = f3.load_oof(ROOT / S["inputs"]["f3_smoke_oof"], "lightgbm")
        pooled_s, _ = f3.posthoc_rows(oof_s, S["F_alphas"], S["f3_smoke_repeats"])
        res["f3_smoke"] = (pooled_s, f3.aggregate(pooled_s, ["method", "alpha"]))
        res["f3_smoke_n_rows"] = int(len(oof_s))
        log(f"  F3 smoke OOF: {len(oof_s):,} rows (config: {S['f3_smoke_rows']:,}), {S['f3_smoke_repeats']} "
            "repeats")
    thr_tab = thresholds_table(S, thr, cutoffs)

    # F3 re-driver exactness (config: else exit 2)
    if not all(e["pooled_identical"] and e["per_fold_identical"] for e in f3_exact):
        write_failure("f3_redriver_failure.json", {"f3_all_rows_redriver": f3_exact})
        log(f"F3 RE-DRIVER FAILURE (all-rows mask differs from posthoc_rows): {f3_exact}; exit 2")
        return 2
    checks.append({"check": "F3 all-rows re-driver = posthoc_rows", "pass": True, "detail": f3_exact})

    # internal consistency checks: logged one by one; any failure of a fatal check (every check except the
    # informational row-order entries, fatal False) stops the run before any table is written
    for c in checks:
        detail = {k: v for k, v in c.items() if k not in ("check", "pass", "detail")}
        tag = (("ok  " if c["pass"] else "FAIL") if c.get("fatal", True)
               else ("info ok" if c["pass"] else "info DIFFERS (non-fatal)"))
        log(f"  check {tag} {c['check']}"
            + (f" | {', '.join(f'{k}={v}' for k, v in detail.items())}" if detail else ""))
    n_check_fail = sum(not c["pass"] for c in checks if c.get("fatal", True))
    n_info = sum(not c.get("fatal", True) for c in checks)
    n_info_differs = sum((not c.get("fatal", True)) and not c["pass"] for c in checks)
    log(f"internal checks: {len(checks)} ({n_info} informational), FAIL {n_check_fail}, informational "
        f"differs {n_info_differs}")
    if n_check_fail:
        write_failure("checks_failure.json", {
            "n_fail": n_check_fail, "failures": [c for c in checks if not c["pass"] and c.get("fatal", True)],
            "all": checks})
        log(f"CHECKS FAILURE: wrote {(out_dir / 'checks_failure.json').as_posix()}; no table written; exit 2")
        return 2

    # 4. parity
    with Timer("parity"):
        par = Parity(S["tol_det"], S["tol_flag"], enforce=not a.smoke)
        run_parity(S, mods, par, res, full_auc, a.smoke)
        ptab = par.table()
    n_fail = int((ptab["status"] == "FAIL").sum())
    n_flag = int((ptab["status"] == "flag").sum())
    n_fne = int((ptab["status"] == "fail_not_enforced_smoke").sum())
    for _, r in ptab.iterrows():
        if r["status"] != "pass":
            log(f"  parity {r['status']}: {r['target']} | {r['compared']} | {r['kind']} | max |diff| "
                f"{r['max_abs_diff']:.3g} (tol {r['tol']:g}) {r['note']}")
    by_target = (ptab.groupby("target", sort=False)
                 .agg(model=("model", "first"), file=("file", "first"), n_compared=("compared", "size"),
                      max_abs_diff=("max_abs_diff", "max"),
                      statuses=("status", lambda s: ",".join(sorted(set(s)))))
                 .reset_index())
    for _, r in by_target.iterrows():
        log(f"  parity target {r['target']}: {r['n_compared']} compared, max |diff| {r['max_abs_diff']:.3g}, "
            f"status {r['statuses']}")
    log(f"parity: {len(ptab)} comparisons, FAIL {n_fail}, flag {n_flag}, not enforced (smoke) {n_fne}")
    if n_fail:
        write_failure("parity_failure.json", {
            "n_fail": n_fail, "failures": ptab[ptab["status"] == "FAIL"].to_dict(orient="records"),
            "all": ptab.to_dict(orient="records")})
        log(f"PARITY FAILURE: wrote {(out_dir / 'parity_failure.json').as_posix()}; no table written; exit 2")
        return 2

    # 5. outputs
    with Timer("write tables + figures"):
        tables = {
            "calibration": cal, "reliability": rel, "calibration_boot": cal_boot, "approve80": c_table,
            "approve80_boot": approve_boot, "thresholds": thr_tab, "h7_subgroups": h7_sub, "h7_gaps": h7_gaps,
            "h7_delong": h7_delong, "i8_calibration": E["cal"], "i8_by_fold": E["folds"],
            "i8_thresholds": E["thr"], "i8_contract": E["ct"], "i8_contract_profit": E["ctp"],
            "f3": f3_agg, "f3_by_fold": f3_fold, "parity": ptab}
        written = []
        for name, t in tables.items():
            t = disclose(name, t)          # status (tested / descriptive), same_rows_fit_columns; appended last
            p = out_root / "tables" / f"st7_posthoc_{name}.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            t.to_csv(p, index=False, lineterminator="\n")
            written.append(p)
            log(f"  wrote {p.relative_to(out_root).as_posix()} ({len(t)} rows, {t.shape[1]} columns)")
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / "f3_per_repeat.csv"
        f3_rep.to_csv(p, index=False, lineterminator="\n")
        written.append(p)
        figs = []
        figs += plot_reliability(rel, "all", int(masks["all"].sum()), out_root / "figures" / "st7_reliability", a.smoke)
        figs += plot_reliability(rel, "tl2", int(masks["tl2"].sum()), out_root / "figures" / "st7_reliability_tl2",
                                 a.smoke)
        figs += plot_f3(f3_agg, S["F_alphas"], n_rep_F, out_root / "figures" / "st7_f3_conformal", a.smoke,
                        f3_caveat)
        written += figs
        for p in figs:
            log(f"  wrote {p.relative_to(out_root).as_posix()}")

    # headline numbers
    def calrow(m, pop):
        r = cal[(cal["model"] == m) & (cal["population"] == pop) & (cal["variant"] == "raw")
                & (cal["scope"] == "pooled")].iloc[0]
        return {k: float(r[k]) for k in ("mean_pd", "default_rate", "pd_minus_dr", "ece_uniform10", "ece_quantile20",
                                         "brier", "calib_intercept", "calib_slope", "auroc_pooled")}

    def crow(m, pop, rule):
        r = c_table[(c_table["model"] == m) & (c_table["population"] == pop) & (c_table["rule"] == rule)].iloc[0]
        return {k: float(r[k]) for k in ("approval_rate", "default_rate_among_approved", "Sensitivity",
                                         "Specificity", "FlagRate", "caught_defaulters_rejected")}

    def f3row(m, pop):
        r = f3_agg[(f3_agg["model"] == m) & (f3_agg["population"] == pop) & (f3_agg["method"] == "conformal_mondrian")
                   & np.isclose(f3_agg["alpha"], S["F_headline_alpha"])].iloc[0]
        return {k: float(r[k]) for k in ("coverage_class0_mean", "coverage_class0_std", "coverage_class1_mean",
                                         "coverage_class1_std", "share_review_mean", "share_review_std",
                                         "share_singleton_mean", "share_approve_mean", "share_reject_mean",
                                         "share_empty_mean", "default_rate_approved_mean")}

    cb = cal_boot[cal_boot["model"] == CONTRAST].set_index("metric")
    headline = {
        "A_calibration (tables/st7_posthoc_calibration.csv, variant raw, scope pooled)": {
            m: {pop: calrow(m, pop) for pop in ("all", "tl2")} for m in S["models"]},
        "A_bootstrap_st7_minus_u1 (tables/st7_posthoc_calibration_boot.csv, model 'st7 - u1_bag3')": {
            k: {"estimate": float(cb.loc[k, "estimate"]), "ci_low": float(cb.loc[k, "ci_low"]),
                "ci_high": float(cb.loc[k, "ci_high"])} for k in cb.index},
        "C_crossfit80 (tables/st7_posthoc_approve80.csv, rule crossfit80)": {
            m: {pop: crow(m, pop, "crossfit80") for pop in ("all", "tl2")} for m in S["models"]},
        "T1_T2 (tables/st7_posthoc_approve80_boot.csv, kind test)": tests[
            ["test", "metric", "st7_rate", "u1_bag3_rate", "st7_correct_only", "u1_bag3_correct_only", "p_value",
             "p_holm", "label", "flag_rate_st7", "flag_rate_u1_bag3"]].to_dict(orient="records"),
        f"F3_alpha_{S['F_headline_alpha']} (tables/st7_posthoc_f3.csv, conformal_mondrian)": {
            m: {pop: f3row(m, pop) for pop in ("all", "tl2")} for m in S["models"]},
        f"F3_alpha_{S['F_headline_alpha']}_caveat (config analyses.F_f3_conformal.summary)": f3_caveat,
        "D_h7_cutoffs (tables/st7_posthoc_thresholds.csv, rule h7_global)": cutoffs,
        "E_i8_folds_where_correction_lowers_ece (i8_prior_shift.py:248-254)": i8_fold_counts,
    }

    # inputs and parity targets: SHA-256 at start (before they were read) and again now; any change is flagged
    inputs_sha_end = hash_files(S["inputs"])
    parity_sha_end = hash_files(PARITY_FILES)

    def with_end(start: dict, end: dict) -> dict:
        return {k: {**v, "sha256_at_end": end[k]["sha256"], "unchanged_during_run": v["sha256"] == end[k]["sha256"]}
                for k, v in start.items()}

    inputs_sha = with_end(inputs_sha_start, inputs_sha_end)
    parity_sha = with_end(parity_sha_start, parity_sha_end)

    det_rows = ptab[ptab["kind"] == "deterministic"]
    det_abs = float(det_rows["max_abs_diff"].max()) if len(det_rows) else float("nan")
    det_rel = float(det_rows["max_rel_diff"].max()) if len(det_rows) else float("nan")
    det_enf = det_rows[det_rows["enforced"]]
    det_enf_abs = float(det_enf["max_abs_diff"].max()) if len(det_enf) else float("nan")
    det_enf_rel = float(det_enf["max_rel_diff"].max()) if len(det_enf) else float("nan")
    n_rel_fail = int((det_enf["max_rel_diff"] > S["tol_det"]).sum())
    n_abs_fail = int((det_enf["max_abs_diff"] > S["tol_det"]).sum())
    n_reading_differs = int(((det_enf["max_abs_diff"] > S["tol_det"])
                             != (det_enf["max_rel_diff"] > S["tol_det"])).sum())

    # row-order statements: generated from the informational row-order checks of this run
    ro_differs = [e for e in row_order if not e["pass"]]
    ro_u1 = next((e for e in row_order if e["file"] == S["inputs"]["u1_oof"]), None)
    u1_in_order = bool(ro_u1 is not None and ro_u1["pass"])
    if not ro_differs and len(row_order) == 4:
        ro_note = ("Row order: every analysis uses the adapter frame in meta train_ids order (RangeIndex); the "
                   "adapter merges on SK_ID_CURR and does not depend on file order. The U1 CSV, the raw CSV, "
                   "folds.csv and h7_parity_oof are stored in the same order as meta train_ids: checked in this run "
                   "(np.array_equal of each file's SK_ID_CURR column, in stored row order, with train_ids: 4 of 4 "
                   "True; informational entries 'row order: ...' in summary.json checks, logged in run.log), so U1 "
                   "parity runs see the same rows in the same order as the original runs.")
    else:
        ro_note = ("Row order: every analysis uses the adapter frame in meta train_ids order (RangeIndex); the "
                   "adapter merges on SK_ID_CURR and does not depend on file order. Row-order check in this run "
                   f"(np.array_equal of each file's SK_ID_CURR with train_ids): {len(row_order) - len(ro_differs)} "
                   f"of {len(row_order)} files in train_ids order; NOT in that order: "
                   f"{[e['file'] for e in ro_differs]}. Statements that rely on file order (U1 runs seeing the "
                   "rows in the original order; C-bootstrap resample weights equal to those of qa_cost_80) do not "
                   "hold for those files.")
    if isinstance(recal_diag, dict) and "error" not in recal_diag:
        bt, ds = recal_diag["by_table"], recal_diag["decimal_stability"]
        kA, kR = "tables/st7_posthoc_calibration.csv", "tables/st7_posthoc_calibration.csv, variant raw only"
        kI, kC = "tables/st7_posthoc_i8_calibration.csv", "tables/st7_posthoc_i8_contract.csv"
        vA, vR, vI, vC = bt[kA], bt[kR], bt[kI], bt[kC]

        def _vdesc(v: dict) -> str:
            where = ", ".join(f"target_rate {v[k]:g}" if k == "target_rate" else str(v[k])
                              for k in RECAL_KEY_COLS if k in v)
            d = v["decimals"]
            return (f"{where}, {v['column']}: table {v['table_value']:.9g} -> {v['table_rounded']:.{d}f}, exact MLE "
                    f"{v['mle_value']:.9g} -> {v['mle_rounded']:.{d}f}")

        def _vals(vals: list) -> str:
            return (": " + "; ".join(_vdesc(v) for v in vals)) if len(vals) <= 2 else " (listed in diagnostics)"

        def _stab(key: str, label: str) -> str:
            s = ds[key]
            d = s["stable_decimals"]
            if d is None:
                return f"{label}: none (the rounded values differ even at 0 decimals)"
            txt = f"{label} {d}" + (" (search cap)" if s["stable_decimals_is_search_cap"] else "")
            if s["deciding_values"]:
                txt += (f" (decided by {len(s['deciding_values'])} of {s['n_values']} values that round differently "
                        f"at {d + 1}{_vals(s['deciding_values'])})")
            for dd, vals in s["coarser_decimals_with_differences"].items():
                txt += f" [not monotone: at {dd} decimal(s) {len(vals)} value(s) round differently{_vals(vals)}]"
            return txt

        stab_txt = "; ".join([_stab(kA, f"calibration ({vA['n_rows']} pooled rows)"),
                              _stab(kR, f"its {vR['n_rows']} raw rows (the summary.json headline values)"),
                              _stab(kI, f"i8_calibration ({vI['n_rows']} rows)"),
                              _stab(kC, f"i8_contract ({vC['n_rows']} rows)")])
        prs = recal_diag["i8_slope_pairs"]
        tab_pair = max(abs(r["slope_raw_minus_prior_corrected_table"]) for r in prs)
        mle_pair = max(abs(r["slope_raw_minus_prior_corrected_mle"]) for r in prs)
        recal_note = (
            "Precision of calib_intercept / calib_slope (tables/st7_posthoc_calibration.csv, "
            "st7_posthoc_i8_calibration.csv, st7_posthoc_i8_contract.csv; summary.json headline): the values are "
            "those of the config's code, d3.calib_slope_intercept (d3:90-93), i.e. sklearn LogisticRegression(C=1e6, "
            "max_iter=1000) at its default tol=1e-4 (L-BFGS-B stops once the largest gradient component per unit "
            "weight is below 1e-4), not the converged MLE. They are written with full float digits but are not "
            "that precise. In this run the exact optimum of the same objective (Newton-Raphson in memory; "
            "diagnostics.recalibration_lbfgs_vs_exact_mle) differs from the table values by at most "
            f"{vA['max_intercept_abs_diff']:.2g} (intercept) / {vA['max_slope_abs_diff']:.2g} (slope) in the "
            f"calibration table ({vA['n_rows']} pooled rows, unweighted; {vR['max_intercept_abs_diff']:.2g} / "
            f"{vR['max_slope_abs_diff']:.2g} over its {vR['n_rows']} raw rows, the summary.json headline values), "
            f"{vI['max_intercept_abs_diff']:.2g} / "
            f"{vI['max_slope_abs_diff']:.2g} in i8_calibration ({vI['n_rows']} rows, prior weights) and "
            f"{vC['max_intercept_abs_diff']:.2g} / {vC['max_slope_abs_diff']:.2g} in i8_contract ({vC['n_rows']} "
            "rows, unweighted on each group's rows). The raw vs prior_corrected slope differences in "
            f"i8_calibration (table: up to {tab_pair:.2g} in absolute value) are optimiser artefacts, not effects: "
            "the prior correction is a pure logit shift, so the exact slopes are equal (exact-MLE difference at "
            f"most {mle_pair:.2g}). Decimals to quote, computed in code per table: the largest d at which "
            "round(table value, d) == round(exact MLE, d) for both columns on every row (Python round, i.e. correctly "
            "rounded, half to even; searched over d = 0.."
            f"{STABILITY_MAX_DECIMALS}; diagnostics.recalibration_lbfgs_vs_exact_mle.decimal_stability). In this "
            f"run: {stab_txt}. Quote these two columns at these decimals, not more (where a 'not monotone' entry is "
            "listed, that value also rounds differently at the coarser precision named there); a value needed more "
            "precisely can be taken from the exact MLE in diagnostics rows. At any larger precision the last digit "
            "of a table value can differ from the converged optimum. This check, like the diagnostic itself, is an "
            "addition made after the results were seen (deviations_or_interpretations). The table values and the fit "
            "are unchanged: they are the config's code (d3:90-93), and another solver or tol would depart from it; "
            "the U1 parity comparisons of these columns are of kind 'lbfgs' (flagged above the config's 1e-6, never "
            "enforced).")
    else:
        recal_note = ("Precision of calib_intercept / calib_slope: sklearn LogisticRegression(C=1e6, max_iter=1000) "
                      "at its default tol=1e-4 (d3:90-93), not the converged MLE; the in-memory exact-MLE "
                      f"diagnostic failed in this run ({recal_diag.get('error') if isinstance(recal_diag, dict) else recal_diag}), "
                      "so the size of the gap is not quantified here.")
    implementation_notes = [
        ro_note,
        recal_note,
        "F TL2: f3_masked_rows re-drives f3_conformal_reject.py:338-362 with the same halves and decisions "
        "(calibration on the fold's whole calibration half) and keeps only TL2 evaluation rows in the statistics; "
        "with an all-rows mask it reproduced posthoc_rows exactly (pooled and per-fold, every repeat, alpha, "
        "method).",
        f"F3 caveat (config analyses.F_f3_conformal.summary): {f3_caveat}. share_reject (the {{1}} singleton) and "
        "share_singleton (= share_approve + share_reject, labelled 'auto decision' in figures/st7_f3_conformal) are "
        "reported as descriptive set shares, not as a recommended auto-reject rule; the caveat is also the second "
        "subtitle line of that figure and the F3 caveat entry of the summary.json headline.",
        "E: i8.BAG set to the model column before each prior_shift_tables / contract_tables call and restored "
        "afterwards; i8.load() and i8.main() are not called.",
        "D: attach_groups is called once on the adapter ids (group columns do not depend on the model) and its "
        "columns are checked equal to the adapter's raw columns.",
        "Provenance: the script's SHA-256 and git blob id are read at start; git HEAD is resolved inside the config "
        "guard (git.commit_at_start) and the config bytes of that commit are compared with the working copy; "
        "input and parity-target SHA-256 values are taken before the adapter reads them and again at the end. "
        "Any difference between start and end is listed in provenance_flags.",
        "Internal checks (checks) are logged one by one in run.log; any failure of a fatal check exits 2 with "
        "checks_failure.json before any table is written. The row-order entries (fatal false) are informational: "
        "the config's alignment_checks do not list them, so a difference is reported, not a stop.",
    ]
    deviations += [
        {"item": "parity tolerance: absolute or relative",
         "config": "parity_checks.stop_rule: 'Deterministic values (tol 1e-9) and counts (exact) that fail stop the "
                   "run ...; lbfgs fits and bootstrap CIs: max |diff|, flagged above 1e-6' (absolute or relative "
                   "is not stated for the 1e-9 tolerance)",
         "used": f"absolute bound: a deterministic value passes iff |new - target| <= {S['tol_det']:g}; counts "
                 f"exact; lbfgs fits and bootstrap CIs flagged iff max |diff| > {S['tol_flag']:g} (the config's "
                 f"'max |diff|'). max_rel_diff (|diff| / |target|, target 0 -> 1) is reported next to it in "
                 f"tables/st7_posthoc_parity.csv",
         "reason": "closest literal reading ('max |diff|' is the only metric the stop rule names). "
                   + ("In this run the outcome is the same under either reading: " if n_reading_differs == 0
                      else f"In this run the two readings DIFFER on {n_reading_differs} comparison(s): ")
                   + (f"over the {len(det_enf)} enforced deterministic comparisons the largest absolute |diff| is "
                      f"{det_enf_abs:.3g} and the largest relative diff {det_enf_rel:.3g} ({n_abs_fail} above "
                      f"{S['tol_det']:g} absolute, {n_rel_fail} above {S['tol_det']:g} relative)" if len(det_enf)
                      else "no deterministic comparison is enforced (smoke run)")
                   + f"; over all {len(det_rows)} deterministic comparisons, including the flag-only F3 smoke ones, "
                     f"{det_abs:.3g} absolute and {det_rel:.3g} relative (the two maxima can come from different "
                     f"rows)."},
        {"item": "C bootstrap: qa_cost_80.py L252-286 / L302-345 re-implemented",
         "config": "C_approve80.bootstrap: 'qa_cost_80.py L252-286: n_boot 2000, batch 25, default_rng(42) (L65, "
                   "L165-166), multinomial (L274), crossfit80 decisions fixed (L311), global80 recomputed, 2.5/97.5 "
                   "(L158-160), metrics L302-345'; outputs.never_called includes main() of qa_cost_80",
         "used": "bootstrap_C in this script: a re-implementation of the inline bootstrap loop (L252-286) and the "
                 "contrast metrics (L302-345) for {crossfit80, global80} x {st7, u1_bag3}, contrast st7 - u1_bag3. "
                 "RNG use unchanged: one default_rng(42), batches of 25 rows of np.bincount(rng.integers(0, n, n)) "
                 "(the 'multinomial' of L274), "
                 + ("so the resample weights equal those of the qa_cost_80 run (which drew them for 4 models from "
                    "the same stream; qa_cost_80.load() keeps the U1 CSV row order, which equals meta train_ids "
                    "order in this run: informational row-order check in summary.json checks)" if u1_in_order else
                    "but the U1 CSV row order differs from meta train_ids order in this run (row-order check in "
                    "summary.json checks), so the weights are NOT row-for-row those of the qa_cost_80 run "
                    "(qa_cost_80.load() keeps the U1 CSV order)")
                 + "; crossfit80 decisions fixed, global80 top share recomputed per resample; qa.ci (L158-160) "
                   "gives mean and 2.5/97.5 percentiles",
         "reason": "the bootstrap and its metrics are inline in qa_cost_80.main(), which the config forbids calling "
                   "(it writes into results/ and docs/qa); there is no helper function to import."},
        {"item": "same-rows / descriptive labels in the tables",
         "config": "same_rows_fits (labels yes / labels no), cross_fitted, descriptive_vs_tested",
         "used": "each analysis table gets a last column `status` ('tested' / 'descriptive') and, where the config "
                 "lists a same-rows fit with labels, a column `same_rows_fit_columns` naming the affected columns on "
                 "that row; the three config entries are copied verbatim into summary.json (disclosure)",
         "reason": "the config lists these properties but names no table column for them; appended columns leave "
                   "every existing column and value unchanged."},
        {"item": "config guard: exit conditions beyond the config_guard text",
         "config": "config_guard: 'exits 2 before reading data if the file is untracked or listed by `git status "
                   "--porcelain`'; header (L4): 'Any later change must be committed before the run that uses it and "
                   "listed under `amendments`'",
         "used": "also exit 2 if the working copy differs from the config bytes at git HEAD after CRLF -> LF (e.g. "
                 "assume-unchanged / skip-worktree set), and if a commit changed the config after its prereg commit "
                 "(the oldest commit that added it) while `amendments` is empty; more such commits than amendments "
                 "with `amendments` non-empty is a warning only (pre_specification.amendment_check). Settings are "
                 "parsed from the config bytes of the HEAD commit resolved in the guard (git.commit_at_start)",
         "reason": "review finding P3 (guard bypasses); the extra stops enforce the header rule (L4). A commit-by-"
                   "commit match of amendments is not possible (an amendment commit cannot name its own hash), so "
                   "only an empty list is a hard stop. In this run: "
                   f"{cfg_info['amendment_check']}; working copy equal to the HEAD bytes: "
                   f"{cfg_info['working_copy_equals_git_head']} (after CRLF -> LF: "
                   f"{cfg_info['working_copy_equals_git_head_after_crlf_to_lf']}); git ls-files -v tag "
                   f"{cfg_info['git_ls_files_v_tag']!r}."},
    ]
    deviations += [
        {"item": "C row: make_metrics_table.model_row (L95-112)",
         "config": "row: make_metrics_table.model_row (L95-112)",
         "used": "in-memory replica of model_row L96-112 (threshold_free + apply_thresholds with the same helpers)",
         "reason": "model_row reads a CSV and calls path.relative_to(ROOT); st7 exists only as oof.npy and the "
                   "config adapter is in memory (no file). model_row itself is called on the U1 CSV and its "
                   "output equals the replica's U1 row (parity target 'make_metrics_table.model_row(U1 CSV) vs "
                   "in-memory replica')."},
        {"item": "C global80 F1 ... FN",
         "config": "per rule F1, Sensitivity, ..., TP, FP, TN, FN (L73-92)",
         "used": "metrics_from_counts: the formulas of make_metrics_table.py:80-92 copied unchanged",
         "reason": "apply_thresholds needs per-fold thresholds; global80 is a rank rule (decision vector). The "
                   "copy is checked equal to apply_thresholds on the crossfit80 decisions (checks)."},
        {"item": "C TL2 rows",
         "config": "tl2 rows at the full-data cut-offs",
         "used": "crossfit80 / F1 full-data per-fold thresholds and the full-data global80 decisions, restricted "
                 "to TL2 rows; threshold-free metrics, fold AUROC and qa counts on the TL2 rows",
         "reason": "closest literal reading; caught_per_100k_applicants uses the TL2 row count."},
        {"item": "D tl2 attribute",
         "config": "plus tl2 / non-tl2 (choice: test-like lens)",
         "used": "a fifth group_table attribute named 'tl2' with groups 'tl2' and 'non-tl2' (strings)",
         "reason": "labels are not specified in the config."},
        {"item": "A/B table layout",
         "config": "B has no separate output table",
         "used": "B rows are in tables/st7_posthoc_calibration.csv with variant platt_crossfit / "
                 "isotonic_crossfit; brier decomposition (bd_*) only for variant raw, scope pooled; per-fold rows "
                 "only for population all, variant raw",
         "reason": "the outputs list has no B table; brier_decomposition and per_fold are listed under A only."},
        {"item": "A calib_intercept label",
         "config": "calib_intercept labelled 'intercept of the joint recalibration'",
         "used": "column calib_intercept_label = 'intercept of the joint recalibration' on pooled rows",
         "reason": "a CSV column cannot carry a label otherwise."},
        {"item": "approve80_boot table content",
         "config": "approve80_boot (T1-T2, Holm)",
         "used": "bootstrap contrast rows (kind bootstrap_contrast) and the two McNemar tests (kind test) in one "
                 "table; columns that do not apply are empty",
         "reason": "the config puts both in this table."},
        {"item": "thresholds table, i8_breakeven rows",
         "config": "I8 break-even PD m/(m+LGD) per U8 cell (i8:125), context",
         "used": "listed once per model (identical values) to keep the model column",
         "reason": "the config asks for a model column in every table."},
        {"item": "figures",
         "config": "a copy of plot_calibration (L295-319) with a per-population title; st7_f3_conformal (f3 L135-169)",
         "used": "same data, binning (quantile), Wilson CIs, series and panels, drawn at the report width 6.27 in "
                 "(minimum font 7 pt; grid #e7e7e7; ink #191919 / #666666; st7 #257de0, U1 #f47230; markers "
                 "differ by series; legends of the F3 panels below the axes; a note line under the reliability "
                 "panel) instead of 6.2 x 5.2 in / 11 x 4.2 in. F3 left panel (coverage): the two class series are "
                 f"drawn side by side, x offset -{F3_DODGE:g} (y = 0, hollow circles, drawn last) and "
                 f"+{F3_DODGE:g} (y = 1, filled squares) around each alpha, and the target 1 - alpha is a short "
                 f"horizontal bar at each alpha (width +-{F3_TARGET_HALF:g}) instead of a line joining the alphas, "
                 "so the offset does not move a point off its target; the x label states the offset. F3 second "
                 "subtitle line: the config's caveat (analyses.F_f3_conformal.summary, 'Auto-reject not "
                 "recommended') with '; the singleton {1} share is descriptive' (figure 6.27 x 3.61 in, title "
                 "block 0.82 in; axes size as before)",
         "reason": "the coordinator's print specification for report figures; the plotted numbers are unchanged. "
                   "F3: the class-0 and class-1 coverages agree to about 1e-3 with SD <= 0.005 on a y-range of "
                   "about 0.17, so drawn at the same x the class-1 series and the target line hid the class-0 "
                   "series (review finding R2-FIG1)."},
        {"item": "F3 TL2 per-fold rows",
         "config": "a re-driver of L342-362 applies the same masks to TL2 rows",
         "used": "the re-driver also yields per-fold TL2 rows (L351-353 lie inside L342-362); they are in "
                 "tables/st7_posthoc_f3_by_fold.csv with population tl2; the exactness check covers pooled and "
                 "per-fold rows",
         "reason": "closest literal reading of L342-362."},
    ]
    # extra hard stops: alignment checks the config does not list, and the fatal internal consistency checks
    extra_align = [{"check": c["check"], "pass": c["pass"]} for c in align if c["check"] in EXTRA_ALIGNMENT_CHECKS]
    n_fatal_all = sum(1 for c in checks if c.get("fatal", True))
    internal_fatal = [c["check"] for c in checks
                      if c.get("fatal", True) and c["check"] != "F3 all-rows re-driver = posthoc_rows"]
    contrast_tables = [f"st7_posthoc_{k}.csv" for k, t in tables.items()
                       if k != "parity" and "model" in t.columns and (t["model"] == CONTRAST).any()]
    parity_models = [str(m) for m in pd.unique(ptab["model"])]
    deviations += [
        {"item": "addition, not pre-specified: exact-MLE recalibration diagnostic and decimal-stability check",
         "config": "not in configs/st7_posthoc.yaml (config_guard: 'Settings come only from configs/st7_posthoc.yaml'; "
                   "outputs.results lists no diagnostics block); calib_intercept / calib_slope come from "
                   "d3.calib_slope_intercept (d3:90-93)",
         "used": "summary.json diagnostics.recalibration_lbfgs_vs_exact_mle (every table row with calib_intercept / "
                 "calib_slope vs the exact optimum of the same objective, Newton-Raphson in memory) and its "
                 "decimal_stability block (per table, the largest d with round(table, d) == round(MLE, d) on every "
                 "row); the precision note in implementation_notes is generated from it",
         "reason": "addition, not pre-specified; added after the results were seen (review RC2-1: the lbfgs values "
                   "at tol 1e-4 are not the converged MLE; the decimal-stability check after review round 3, "
                   "R3-SC-2 / R3-RC-1 / R3-PR1); summary.json only; no table value changed; the fit stays "
                   "d3:90-93."},
        {"item": "extra hard stops beyond the config's stop rules",
         "config": "stop rules: config_guard (exit 2), alignment_checks (any failure: exit 2), the F3 re-driver "
                   "('else exit 2', analyses.F_f3_conformal.summary), parity_checks.stop_rule",
         "used": f"{len(extra_align)} alignment checks the config's alignment_checks do not list, "
                 f"{[c['check'] for c in extra_align]}, and any exception while the adapter is built (check "
                 f"'adapter built without error'), exit 2 with alignment_failure.json; {n_fatal_all} entries of "
                 f"summary.json checks are fatal, and {len(internal_fatal)} of them (all except 'F3 all-rows "
                 "re-driver = posthoc_rows', which is the config's own stop and exits with f3_redriver_failure.json) "
                 "are internal consistency checks beyond the config's stop rules: any failure exits 2 with "
                 "checks_failure.json before any table is written",
         "reason": "a failed cross-check between two code paths or against a config count means a table could be "
                   "wrong, so nothing is written. In this run every one passed: extra alignment checks "
                   f"{[c['pass'] for c in extra_align]}, internal checks FAIL {n_check_fail}; no number is "
                   "affected."},
        {"item": "model column values",
         "config": "outputs.tables: 'each with a model column (st7, u1_bag3)'",
         "used": f"analysis rows carry st7 or u1_bag3; contrast rows carry model '{CONTRAST}' (in this run in "
                 f"{contrast_tables}); st7_posthoc_parity.csv rows name the model whose scores and existing file are "
                 f"compared (in this run {parity_models})",
         "reason": "a contrast or a parity comparison belongs to neither model alone; the value says which scores "
                   "the row is about."},
    ]
    if a.smoke:
        deviations.append({"item": "SMOKE RUN", "config": "full data", "used": f"{a.smoke_frac} stratified sample, "
                           f"n_boot A {n_boot_A}, C {n_boot_C}, H7 {n_boot_D}, F3 repeats {n_rep_F}",
                           "reason": "smoke test of the code path; never the reported result"})

    outputs_sha = {p.relative_to(out_root).as_posix(): sha256_file(p) for p in written}

    # provenance at end: compare with the start values; every difference becomes a provenance flag
    git_end = git_state()
    script_end = file_provenance(SCRIPT_REL)
    config_end_sha = sha256_bytes((ROOT / CONFIG_REL).read_bytes())
    c_start, c_end = cfg_info["git_commit_at_guard"], git_end["commit"]
    git_block = {"commit_at_start": c_start, "commit_at_end": c_end,
                 "head_moved_during_run": c_start != c_end,
                 "branch_at_start": git_start["branch"], "branch_at_end": git_end["branch"],
                 "status_porcelain_at_start": git_start["status_porcelain"],
                 "status_porcelain_at_end": git_end["status_porcelain"]}
    flags = []
    if c_start != c_end:
        try:
            moved = git("log", "--format=%H %cI %s", f"{c_start}..{c_end}").splitlines()
            changed = git("diff", "--name-only", c_start, c_end).splitlines()
        except Exception as e:  # noqa: BLE001
            moved, changed = [f"<git error: {e}>"], []
        watched = ({CONFIG_REL, SCRIPT_REL} | set(S["inputs"].values()) | set(PARITY_FILES.values()))
        touching = [f for f in changed if f in watched or f.startswith(("src/", "scripts/"))]
        git_block.update({"commits_during_run": moved, "files_changed_during_run": changed,
                          "changed_files_touching_src_scripts_config_inputs_or_parity_targets": touching})
        flags.append(f"git HEAD moved during the run: {c_start[:12]} -> {str(c_end)[:12]} ({len(moved)} commit(s), "
                     f"{len(changed)} file(s) changed; touching src/, scripts/, the config, an input or a parity "
                     f"target: {touching if touching else 'none'})")
    if script_end["sha256"] != script_start["sha256"]:
        flags.append(f"{SCRIPT_REL} changed on disk during the run (sha256 {script_start['sha256'][:16]} -> "
                     f"{script_end['sha256'][:16]}); the start value identifies the code that ran")
    if config_end_sha != cfg_info["sha256"]:
        flags.append(f"{CONFIG_REL} changed on disk during the run (sha256 {cfg_info['sha256'][:16]} -> "
                     f"{config_end_sha[:16]}); the settings were parsed at start")
    for label, block in (("input", inputs_sha), ("parity target", parity_sha)):
        for k, v in block.items():
            if not v["unchanged_during_run"]:
                flags.append(f"{label} {k} ({v['path']}) changed during the run (sha256 {v['sha256'][:16]} -> "
                             f"{v['sha256_at_end'][:16]})")
    for f in flags:
        log(f"PROVENANCE FLAG: {f}")
    log(f"provenance: git HEAD start {c_start[:12]} / end {str(c_end)[:12]}; script, config, "
        f"{len(inputs_sha)} inputs, {len(parity_sha)} parity targets compared start vs end; {len(flags)} flag(s)")
    # success: failure files that this script wrote in an earlier failed run are its own stale outputs
    stale_removed, stale_kept = remove_stale_failures(out_dir)
    for s_ in stale_removed:
        log(f"removed stale {(out_dir / s_['path']).relative_to(out_root).as_posix()} (written by this script, "
            f"earlier run started {s_.get('started_utc')}, sha256 {s_['sha256']})")
    for s_ in stale_kept:
        log(f"kept {(out_dir / s_['path']).relative_to(out_root).as_posix()}: {s_['reason']}")
    log(f"stale failure files: {len(stale_removed)} removed, {len(stale_kept)} kept")
    runtime = round(time.perf_counter() - T0, 1)
    summary = {
        "phase": "R6 N1 st7 post-hoc analyses (A-F), analysis only",
        "script": {**{k: v for k, v in script_start.items()},
                   "read_at": "start of main(), before the config guard and before any data is read",
                   "sha256_at_end": script_end["sha256"],
                   "unchanged_during_run": script_end["sha256"] == script_start["sha256"]},
        "provenance_flags": flags,
        "smoke": bool(a.smoke), "smoke_frac": a.smoke_frac if a.smoke else None,
        "reported_result": not a.smoke,
        "run": {"started_utc": started, "runtime_s": runtime, "argv": sys.argv[1:],
                "canonical_command": CANONICAL_COMMAND,
                "canonical_command_note": "the documented command for the reported result (run from the "
                                          "repository root); actual_command is what this process was started with",
                "actual_command": shlex.join([sys.executable, *sys.argv]),
                "actual_command_note": "sys.executable and sys.argv of this process, joined with shlex.join; "
                                       "environment variables and the shell redirect are not visible to the "
                                       "process (see env.threads_env, python_dont_write_bytecode and run_log)",
                "cwd_at_start": cwd_at_start.as_posix(),
                "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
                "env_PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                "run_log": f"{OUT_DIR_REL}/run.log (shell redirect of stdout and stderr)",
                "out_root": out_root.as_posix(), "timings_s": TIMINGS,
                "stale_failure_files": {
                    "removed": stale_removed, "kept_not_written_by_this_script": stale_kept,
                    "rule": f"on success only: *_failure.json in {OUT_DIR_REL} under out_root whose name is one of "
                            f"{list(FAILURE_FILES)} and whose content names {SCRIPT_REL} (written_by or "
                            "script.path) is removed; any other is kept"}},
        "pre_specification": {**cfg_info, "sha256_at_end": config_end_sha,
                              "unchanged_during_run": config_end_sha == cfg_info["sha256"]},
        "git": git_block,
        "env": env_info(),
        "settings": {"from_config": S, "used": {"A_n_boot": n_boot_A, "C_n_boot": n_boot_C, "C_batch": S["C_batch"],
                                                "D_n_boot": n_boot_D, "F_n_repeats": n_rep_F,
                                                "f3_smoke_parity_repeats": S["f3_smoke_repeats"]},
                     "settings_vs_code": svc},
        "inputs": inputs_sha, "parity_targets": parity_sha,
        "input_hashes_taken": "sha256: before the adapter reads the inputs (and before the parity step reads the "
                              "targets); sha256_at_end: after the outputs were written",
        "inputs_not_read": "test predictions (submission_st7.csv, kaggle_test_predictions.csv), test features; no "
                           "Kaggle API. meta.json also holds test_ids (ids only); they are not used.",
        "alignment": {"all_pass": True, "checks": align},
        "checks": {"all_pass": all(c["pass"] for c in checks if c.get("fatal", True)), "n": len(checks),
                   "n_fatal": sum(c.get("fatal", True) for c in checks), "n_informational": n_info,
                   "informational_all_pass": n_info_differs == 0,
                   "enforced": "logged in run.log; any failure of a fatal check exits 2 (checks_failure.json) before "
                               "any table is written; entries with fatal false (row order: each file's SK_ID_CURR "
                               "in stored order vs meta train_ids) are informational and never stop the run",
                   "rows": checks},
        "parity": {"n_comparisons": int(len(ptab)), "n_fail": n_fail, "n_flag": n_flag,
                   "n_fail_not_enforced_smoke": n_fne, "enforced": not a.smoke,
                   "by_target": by_target.to_dict(orient="records"),
                   "non_pass": ptab[ptab["status"] != "pass"].to_dict(orient="records"),
                   "table": "tables/st7_posthoc_parity.csv"},
        "tests": {"family": f"Holm, m = {m_family}, alpha {S['T_alpha']}, two-sided; population all; crossfit80 "
                            f"decisions", "rows": tests.to_dict(orient="records")},
        "headline": headline,
        "column_labels": {"calib_intercept": "intercept of the joint recalibration (calibration-in-the-large is "
                                             "pd_minus_dr); sklearn lbfgs at its default tol 1e-4 (d3:90-93), not "
                                             "the converged MLE: precision in implementation_notes and "
                                             "diagnostics.recalibration_lbfgs_vs_exact_mle",
                          "calib_slope": "slope of the joint recalibration (logistic regression of y on logit p); "
                                         "same solver and precision note as calib_intercept"},
        "diagnostics": {"recalibration_lbfgs_vs_exact_mle": (
            recal_diag if "error" in recal_diag else {
                "what": "Addition, not pre-specified (added after the results were seen, review RC2-1; see "
                        "deviations_or_interpretations): every table row with calib_intercept / calib_slope: the "
                        "table value (d3.calib_slope_intercept, sklearn LogisticRegression(C=1e6, max_iter=1000), "
                        "default tol 1e-4) vs the exact optimum of the same objective; no table value is changed",
                "method": "Newton-Raphson with step halving on sum_i w_i * logloss_i(b0 + b1 z_i) + b1^2 / (2C), "
                          "C = 1e6, intercept unpenalised (sklearn's lbfgs objective times sum(w)), z = "
                          "log(clip(p, 1e-6, 1 - 1e-6) / (1 - clip(p, 1e-6, 1 - 1e-6))) as d3:91; w = prior weights "
                          "(i8 prior_weights) for i8_calibration, 1 otherwise; stop when max |step| < 1e-13. "
                          "grad_max_per_weight = max |gradient| / sum(w), the quantity L-BFGS-B compares with tol",
                "by_table": recal_diag["by_table"],
                "decimal_stability": {
                    "rule": "per table (and for the raw rows of the calibration table): stable_decimals = the "
                            "largest d in 0.." f"{STABILITY_MAX_DECIMALS} with round(table value, d) == round(exact "
                            "MLE, d) for calib_intercept and calib_slope on every row (Python round: correctly "
                            "rounded, half to even); deciding_values differ at stable_decimals + 1; "
                            "coarser_decimals_with_differences: smaller d at which a value still rounds differently. "
                            "At a larger precision the last digit of a table value can differ from the converged "
                            "optimum.",
                    "tables": recal_diag["decimal_stability"]},
                "i8_raw_vs_prior_corrected_slope": recal_diag["i8_slope_pairs"],
                "solver_check_vs_sklearn_lbfgs_tol_1e-12": recal_diag["solver_check"],
                "rows": recal_diag["rows"].to_dict(orient="records")})},
        "deviations_or_interpretations": deviations,
        "implementation_notes": implementation_notes,
        "not_done": [
            "I8: TL2 and the EM estimate of pi' (config analyses.E_i8_prior_shift.not_done).",
            "Kept U1-only (config limitations 13): SHAP, medoids, D2, D3 reweighting, O9, H5, thin-file, C3/D1, "
            "asymmetric costs, U8.",
            "submission_st7.csv is not re-made (B is descriptive).",
            "C bootstrap: only the st7 - u1_bag3 contrasts of qa_cost_80.py:302-345 (no per-model level CIs; the "
            "asymmetric-cost block L346-359 is not part of the config).",
        ],
        "outputs": outputs_sha,
        "disclosure": {
            "same_rows_fits": cfg.get("same_rows_fits"),
            "cross_fitted": cfg.get("cross_fitted"),
            "descriptive_vs_tested": cfg.get("descriptive_vs_tested"),
            "source": f"copied verbatim from {CONFIG_REL}",
            "table_columns": {
                "status": STATUS_LEGEND,
                "same_rows_fit_columns": {
                    f"tables/st7_posthoc_{k}.csv": {
                        "rows": ("scope pooled (every variant and population)" if k == "calibration" else
                                 f"method {' / '.join(F3_THRESHOLD_METHODS)}" if k in ("f3", "f3_by_fold") else
                                 "every row"),
                        "value": v} for k, v in SAME_ROWS_COLUMNS.items()},
                "not_flagged_in_tables": "label-free same-rows fits (config same_rows_fits, 'labels no'): H7 t "
                                         "(h7:42-44), global80 (qa_cost_80.py:112-118), quantile bin edges "
                                         "(posthoc_full.py:263, d3:81)"},
        },
        "limitations": cfg.get("limitations"),
    }
    write_json(out_dir / "summary.json", summary)
    log(f"wrote {(out_dir / 'summary.json').relative_to(out_root).as_posix()} | runtime {runtime:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
