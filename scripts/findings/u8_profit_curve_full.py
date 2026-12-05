"""U8 on full-data OOFs: thin wrapper around u8_profit_curve.py (unchanged logic).

u8_profit_curve.main() without --out writes to a *smoke* pilot dir and its summary.json caveat
says the rows are a smoke sample. For full-data (R1) OOFs this wrapper creates an official run
dir via src.results_log.make_run_dir(sample_frac=1.0, smoke=False), runs the same analysis into
it, then rewrites the sample caveat in summary.json. All other arguments pass through.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings import u8_profit_curve as u8  # noqa: E402
from src.folds import ensure_folds_sha256  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--out" in argv:
        raise SystemExit("--out is set by this wrapper")
    run_dir = make_run_dir("u8_profit_curve_full", sample_frac=1.0, smoke=False,
                           args={"argv": argv}, folds_sha256=ensure_folds_sha256(), seed=u8.SEED)
    out = u8.main(argv + ["--out", str(run_dir)])
    p = Path(out) / "summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["caveats"] = [c for c in s["caveats"] if "smoke sample" not in c] + [
        "inputs are full-data OOF predictions (all application_train rows, 5 outer folds)"]
    s["sample_frac"] = 1.0
    p.write_text(json.dumps(s, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
