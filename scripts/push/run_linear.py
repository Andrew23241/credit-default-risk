"""Push experiments: binned-scorecard logistic member (CPU-cheap, linear inductive bias).

Same CLI / outputs as ``scripts.push.run_member`` (learner name 'lin'); compare.py, stack_multi.py
and make_submission.py work unchanged.

Protocol per outer fold k (fit part only; the outer valid rows are never passed to fit):
  1. column screen on the inner-train rows (``run_dae.select_top_features``: LightGBM lr 0.1,
     300 rounds, seed+fold) -> top 300 columns by gain;
  2. label-free binning fitted on the inner-train rows: per column up to 10 quantile bins
     (deciles, duplicate edges merged) plus one missing bin -> sparse one-hot (classic
     credit-scorecard coarse classing, without WOE so no label enters the encoding);
  3. L2 logistic regression (C = 0.05, lbfgs, max_iter 400) on the one-hot matrix; the
     inner-holdout AUC (U1 holdout rows, ``run_member.inner_split``) is reported;
  4. refit with the same encoding on 100 % of the fit part; predict valid / test.
Settings fixed a priori (no tuning).

Usage: python -m scripts.push.run_linear --tag f5m_lin --blocks base v2 ll lpd --folds 1 2 3 4 5 --test
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push import run_member as rm  # noqa: E402
from scripts.push.run_dae import select_top_features  # noqa: E402

TOP_K, N_BINS, C = 300, 10, 0.05


class Binner:
    def fit(self, X):
        qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
        self.edges_ = []
        for j in range(X.shape[1]):
            v = X[:, j]
            v = v[np.isfinite(v)]
            e = np.unique(np.quantile(v, qs)) if len(v) else np.array([])
            self.edges_.append(e)
        self.offsets_ = np.cumsum([0] + [len(e) + 2 for e in self.edges_])  # bins + missing
        return self

    def transform(self, X):
        from scipy import sparse
        n, d = X.shape
        cols = np.empty((n, d), dtype=np.int32)
        for j, e in enumerate(self.edges_):
            v = X[:, j]
            b = np.searchsorted(e, v, side="right").astype(np.int32)
            b[~np.isfinite(v)] = len(e) + 1
            cols[:, j] = self.offsets_[j] + b
        rows = np.repeat(np.arange(n, dtype=np.int32), d)
        return sparse.csr_matrix((np.ones(n * d, dtype=np.float32), (rows, cols.ravel())),
                                 shape=(n, int(self.offsets_[-1])))


class LinMember(rm._Member):
    name = "lin"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, **_):
        rm.DEFAULT_LR.setdefault("lin", C)
        super().__init__(lr, seed, fold, n_jobs, 1, 1)

    def _lr(self):
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=C, max_iter=400)

    def _scan(self, X, y, fi, ho):
        self.cols_, _ = select_top_features(X[fi], y[fi], k=TOP_K, seed=self.seed, fold=self.fold,
                                            n_jobs=self.n_jobs)
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        self.bin_ = Binner().fit(Xs[fi])
        Z = self.bin_.transform(Xs)
        m = self._lr().fit(Z[fi], y[fi])
        auc = rm._auc(y[ho], m.predict_proba(Z[ho])[:, 1])
        self._Z = Z
        return 1, [auc], 1

    def _refit(self, X, y, n):
        self.model_ = self._lr().fit(self._Z, y)
        del self._Z

    def fit(self, X, y):
        super().fit(X, y)
        self.refit_n_ = 1
        self.fit_info_.update(top_k=TOP_K, n_bins=N_BINS, C=C,
                              n_onehot=int(self.bin_.offsets_[-1]))
        return self

    def predict(self, X):
        Z = self.bin_.transform(np.asarray(X[:, self.cols_], dtype=np.float32))
        return self.model_.predict_proba(Z)[:, 1].astype(np.float64)


rm.LEARNERS["lin"] = LinMember
rm.DEFAULT_LR["lin"] = C
rm.SMOKE_CAPS["lin"] = {}

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--learner" not in argv:
        argv = ["--learner", "lin"] + argv
    rm.main(rm.build_parser().parse_args(argv))
