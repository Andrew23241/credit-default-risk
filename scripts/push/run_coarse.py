"""Push screen: the U1 LightGBM with coarser feature binning ("rounding the inputs").

LightGBM already rounds every feature into at most 255 histogram bins; fewer bins act as input
rounding / regularisation and may be more robust to the train-to-test shift. Identical to
scripts.push.run_push except max_bin (``--max-bin``, default 63) is passed to every booster.
Usage: python -m scripts.push.run_coarse --max-bin 63 --tag s_y_bin63 --blocks base v2 ll lpd ll2 --folds 1 --lr 0.05
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import run_push as rp  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

MAX_BIN = 63


class CoarseLightGBM(TunedLightGBMClassifier):
    def _booster(self, n_estimators):
        b = super()._booster(n_estimators)
        b.set_params(max_bin=MAX_BIN)
        return b


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--max-bin" in argv:
        i = argv.index("--max-bin")
        MAX_BIN = int(argv[i + 1])
        del argv[i:i + 2]
    rp.TunedLightGBMClassifier = CoarseLightGBM
    sys.argv = [sys.argv[0]] + argv
    import argparse  # noqa: F401  (rp's parser is built in its __main__ block; rebuild it here)
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--blocks", nargs="+", default=["base"])
    p.add_argument("--folds", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--params", default="")
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--exclude", default="")
    p.add_argument("--test", action="store_true")
    p.add_argument("--importance", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    rp.main(p.parse_args(argv))
