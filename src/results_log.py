"""Run-isolated output directories, append-only results_master logging and env provenance.

Every experiment writer goes through a :class:`RunContext`:

* full runs (``sample_frac == 1`` and not ``smoke``) write into
  ``results/runs/<UTC timestamp>_<exp>/`` and then *publish* copies to the legacy
  locations (``results/*.csv``, ``results/oof_predictions/``, ``results/submissions/``,
  ``data/processed/``) so existing readers keep working;
* smoke or sampled runs write into ``results/smoke/<UTC timestamp>_<exp>/`` only and
  never publish, so they cannot overwrite full-run artifacts.

``append_results_master`` appends to ``results/results_master.csv`` for official runs
and to ``results/smoke/results_master_smoke.csv`` for smoke/sampled rows.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

RESULTS_ROOT = Path("results")
MASTER_PATH = RESULTS_ROOT / "results_master.csv"
SMOKE_MASTER_PATH = RESULTS_ROOT / "smoke" / "results_master_smoke.csv"
PROCESSED_DIR = Path("data/processed")

MASTER_COLUMNS = [
    "exp_id", "model", "feature_set", "external_sources", "ablation_tag", "fold", "seed",
    "auroc", "gini", "pr_auc", "brier", "ks", "f1", "sensitivity", "specificity",
    "threshold", "n_features", "n_prototypes", "train_time_s", "git_commit", "timestamp",
    "sample_frac", "smoke", "run_dir",
    # provenance extensions (audit R3.2-2): which fold file and how many rows were scored
    "folds_sha256", "n_rows", "threshold_rule", "threshold_source",
]

_PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost", "scipy")


def is_official(sample_frac: float, smoke: bool) -> bool:
    """A run may publish to the shared results/ and data/processed/ only when it is full-data."""
    return float(sample_frac) >= 1.0 and not bool(smoke)


def slugify(name: str) -> str:
    """Stable identifier: lowercase alphanumerics separated by single underscores."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def _cpu_model() -> str:
    if sys.platform.startswith("win"):
        try:
            import winreg  # noqa: PLC0415

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def git_info() -> dict:
    """Current commit sha and whether tracked files differ from it."""
    def _git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  timeout=20, check=False).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    sha = _git("rev-parse", "HEAD") or "unknown"
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return {"git_commit": sha, "git_dirty": dirty}


def env_info() -> dict:
    """Python, platform, hardware and package versions for provenance (audit R2-2)."""
    info = {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "n_cores_logical": os.cpu_count(),
    }
    try:
        import psutil  # noqa: PLC0415

        info["n_cores_physical"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
    except ImportError:
        info["n_cores_physical"] = None
        info["ram_total_gb"] = None
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    info["packages"] = versions
    info.update(git_info())
    return info


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_run_dir(exp_name: str, sample_frac: float = 1.0, smoke: bool = False,
                 args=None, folds_sha256: str | None = None, seed: int = 42,
                 root: Path | str = RESULTS_ROOT) -> Path:
    """Create a fresh run directory and write run_meta.json (args, env, folds hash)."""
    root = Path(root)
    parent = root / ("runs" if is_official(sample_frac, smoke) else "smoke")
    base = f"{_utc_stamp()}_{slugify(exp_name)}"
    run_dir = parent / base
    suffix = 2
    while run_dir.exists():
        run_dir = parent / f"{base}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    if args is not None and not isinstance(args, dict):
        args = vars(args) if hasattr(args, "__dict__") else {"args": repr(args)}
    meta = {
        "exp_name": exp_name,
        "run_id": run_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_frac": float(sample_frac),
        "smoke": bool(smoke),
        "official": is_official(sample_frac, smoke),
        "seed": seed,
        "args": args or {},
        "folds_sha256": folds_sha256,
        "env": env_info(),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return run_dir


class RunContext:
    """Paths for one run. Everything is written under ``run_dir``; ``publish`` mirrors to
    the legacy shared locations only for official (full, non-smoke) runs."""

    def __init__(self, exp_name: str, sample_frac: float = 1.0, smoke: bool = False,
                 args=None, folds_sha256: str | None = None, seed: int = 42,
                 root: Path | str = RESULTS_ROOT, run_dir: Path | str | None = None):
        self.exp_name = exp_name
        self.sample_frac = float(sample_frac)
        self.smoke = bool(smoke)
        self.seed = int(seed)
        self.root = Path(root)
        self.official = is_official(sample_frac, smoke)
        self.folds_sha256 = folds_sha256
        self.run_dir = Path(run_dir) if run_dir is not None else make_run_dir(
            exp_name, sample_frac, smoke, args=args, folds_sha256=folds_sha256,
            seed=seed, root=self.root)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = self.run_dir.name
        self.git_commit = git_info()["git_commit"]

    # ----- paths -----------------------------------------------------------------
    def path(self, relative: str | Path) -> Path:
        """Path inside the run dir (parent directories are created)."""
        target = self.run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def processed_dir(self) -> Path:
        """data/processed for official runs, otherwise <run_dir>/processed."""
        target = PROCESSED_DIR if self.official else self.run_dir / "processed"
        target.mkdir(parents=True, exist_ok=True)
        return target

    def oof_path(self, exp_id: str) -> Path:
        return self.path(Path("oof") / f"{slugify(exp_id)}.csv")

    # ----- publishing --------------------------------------------------------------
    def publish(self, relative: str | Path, legacy_relative: str | Path | None = None) -> Path | None:
        """Copy run-dir file/dir to results/<legacy_relative> for official runs only."""
        if not self.official:
            return None
        source = self.run_dir / relative
        target = self.root / (legacy_relative if legacy_relative is not None else relative)
        if not source.exists():
            return None
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        return target

    # ----- results master ----------------------------------------------------------
    def master_row(self, **values) -> dict:
        row = {
            "seed": self.seed, "git_commit": self.git_commit,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sample_frac": self.sample_frac, "smoke": self.smoke,
            "run_dir": self.run_dir.as_posix(), "folds_sha256": self.folds_sha256,
        }
        row.update(values)
        return row

    def log(self, rows) -> Path:
        return append_results_master(rows, root=self.root)


def _row_is_official(row: dict) -> bool:
    smoke = row.get("smoke", False)
    if isinstance(smoke, str):
        smoke = smoke.strip().lower() in {"1", "true", "yes"}
    frac = row.get("sample_frac", 1.0)
    try:
        frac = float(frac)
    except (TypeError, ValueError):
        frac = 0.0
    return is_official(frac, bool(smoke))


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
        if header != MASTER_COLUMNS:
            raise ValueError(f"{path} has an unexpected header; refusing to append "
                             f"(expected {MASTER_COLUMNS}, found {header})")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MASTER_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: _clean(row.get(column)) for column in MASTER_COLUMNS})


def _clean(value):
    if value is None:
        return ""
    try:
        import numpy as np  # noqa: PLC0415

        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:
        pass
    return value


def append_results_master(rows, root: Path | str = RESULTS_ROOT) -> Path:
    """Append rows (dicts with MASTER_COLUMNS keys). Smoke or sampled rows go to
    results/smoke/results_master_smoke.csv, never to the real master."""
    if isinstance(rows, dict):
        rows = [rows]
    rows = list(rows)
    root = Path(root)
    official = [row for row in rows if _row_is_official(row)]
    smoke = [row for row in rows if not _row_is_official(row)]
    master = root / MASTER_PATH.relative_to(RESULTS_ROOT)
    smoke_master = root / SMOKE_MASTER_PATH.relative_to(RESULTS_ROOT)
    if official:
        _append(master, official)
    if smoke:
        _append(smoke_master, smoke)
    return master if official and not smoke else smoke_master


def metrics_to_master(metrics: dict) -> dict:
    """Map calculate_metrics/threshold_metrics keys onto results_master column names."""
    mapping = {"AUROC": "auroc", "Gini": "gini", "PR-AUC": "pr_auc", "Brier": "brier",
               "KS": "ks", "F1": "f1", "Sensitivity": "sensitivity",
               "Specificity": "specificity", "threshold": "threshold"}
    return {target: metrics[source] for source, target in mapping.items() if source in metrics}
