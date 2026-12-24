"""R1 provenance check: does the analyse() of a given commit reproduce the committed R1 tables byte for byte?

Background (audit/R1_code_review.md, "Post-run disclosures"): the R1 analyse stage ran on 2026-12-25 02:14-02:16
with the amendment-3 code in the working tree, and that code was committed afterwards (a0dcb7b, 02:27). This script
takes scripts/revision/r1_external_ablation.py and configs/external_equivalence.yaml as they are in the given commit
(git show), runs that analyse() on the saved fit output results/external_v2/fold*_preds.npz, and compares the
SHA-256 of what it writes with the committed tables/external_per_source.csv, tables/external_tost.csv and
results/external_v2/summary.json. Every write goes to a temporary directory except the JSON record.

Run (about 2 min): .venv/Scripts/python.exe -B -W ignore scripts/revision/r1_repro_check.py --commit a0dcb7b
Output: results/revision/r1_followup/repro_check_<commit>.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/revision/r1_external_ablation.py"
CONFIG = "configs/external_equivalence.yaml"
TARGETS = {"external_per_source.csv": ROOT / "tables" / "external_per_source.csv",
           "external_tost.csv": ROOT / "tables" / "external_tost.csv",
           "summary.json": ROOT / "results" / "external_v2" / "summary.json"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="a0dcb7b")
    a = ap.parse_args()
    full = _git("rev-parse", a.commit).decode().strip()
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # same relative layout under a temporary root, so ROOT-relative paths inside the old module resolve to the
        # old config; data, fit output, stacks and the push cache are read from the repository (patched below)
        (td / "scripts" / "revision").mkdir(parents=True)
        (td / "configs").mkdir()
        (td / SCRIPT).write_bytes(_git("show", f"{full}:{SCRIPT}"))
        (td / CONFIG).write_bytes(_git("show", f"{full}:{CONFIG}"))
        spec = importlib.util.spec_from_file_location("r1_at_commit", td / SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.CFG_PATH == td / CONFIG
        cfg, arms = mod.load_cfg()                  # the commit's config
        mod.ROOT = ROOT                             # data, push cache, stacks, R3 parity file from the repository
        mod.CFG_PATH = ROOT / CONFIG                # only used for the relative path written into summary.json
        mod.EXT2 = ROOT / "data" / "external" / "features" / "external_features_train.parquet"
        mod.R3_OOF = ROOT / "results" / "runs" / "20261205T105017Z_external_legacy_vs_rebuilt" / "oof_predictions.csv"
        seeds = list(cfg["learner_main"]["seeds"])
        o = td / "out"
        s = mod.analyse(cfg, arms, seeds, ROOT / "results" / "external_v2", o / "tables", o / "figures",
                        require_complete=True, summary_path=o / "summary.json")
        assert s is not None, "analyse returned None (incomplete fit output)"
        made = {"external_per_source.csv": o / "tables" / "external_per_source.csv",
                "external_tost.csv": o / "tables" / "external_tost.csv", "summary.json": o / "summary.json"}
        res = {"commit": full, "script": SCRIPT, "config": CONFIG,
               "config_at_commit_equals_working_tree": _sha(td / CONFIG) == _sha(ROOT / CONFIG), "files": {}}
        for k, p in TARGETS.items():
            res["files"][k] = {"committed": str(p.relative_to(ROOT)), "sha256_committed": _sha(p),
                               "sha256_reproduced": _sha(made[k]), "identical": _sha(p) == _sha(made[k])}
    res["all_identical"] = all(v["identical"] for v in res["files"].values())
    for k, v in res["files"].items():
        print(f"{k:24s} committed {v['sha256_committed'][:16]} reproduced {v['sha256_reproduced'][:16]} "
              f"{'IDENTICAL' if v['identical'] else 'DIFFERENT'}")
    out = ROOT / "results" / "revision" / "r1_followup" / f"repro_check_{a.commit}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("all identical:", res["all_identical"], "->", out.relative_to(ROOT))
    return 0 if res["all_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
