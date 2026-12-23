"""Push experiments: retrieval-augmented in-context learning member ('ricl', few-shot style).

Idea (few-shot / in-context learning): a tabular foundation model pre-trained on synthetic tasks
(TabICL v2, Qu et al. 2025/26, open checkpoint 'tabicl-classifier-v2-20260212.ckpt', no account)
predicts a query applicant from a small labelled SUPPORT SET given in its context, without any
gradient step on our data. Instead of one random support set we RETRIEVE, for every small cluster
of query applicants, the most similar outer-train applicants, so each prediction is a local
few-shot estimate. This gives the stack a non-parametric, locally-conditioned member.

Same inputs / outputs as ``scripts.push.run_member`` (CLI, block loading, inner split, writing),
so compare.py, stack_multi.py and make_submission.py work unchanged.

Protocol per outer fold k (labels of outer-train rows only; outer valid / test never in a support
set - the support pool is the fit matrix passed to fit()):
  1. column screen on the inner-fit rows: ``run_dae.select_top_features`` (LightGBM lr 0.1,
     300 rounds, seed+fold) -> top ``TOP_K`` = 96 columns by gain.
  2. label-free prep fitted on the inner-fit rows: ``run_tabm.TabMPrep`` (rank-gauss, NaN -> -4,
     up to 16 missing indicators) -> model inputs.
  3. retrieval space: the ``R_K`` = 32 highest-gain screened columns of the prepped matrix, each
     scaled by sqrt(gain share) (so distance follows the screen's importance); NaN cells are already -4.
  4. queries are grouped by MiniBatchKMeans (seed+fold) into clusters of ~``Q_BATCH`` = 256 rows;
     support set of a cluster = the ``N_CTX`` = 2048 pool rows nearest to its centroid
     (Euclidean, brute force); TabICLClassifier(n_estimators=1) is given that support set and
     predicts the cluster's queries.
  5. no training, so no early stopping and no refit: _scan only reports the inner-holdout AUROC
     (support pool = inner-fit rows, 4,000 sampled holdout rows) as a diagnostic; predictions for
     the outer valid / test rows use the full outer-train pool.
Sizes (96 columns, 32 retrieval columns, 2048 support rows, 256 queries per cluster, 1 estimator)
were fixed a priori from one CPU timing pilot (raw application columns, 2,000 queries:
4 ms / query at 2,048 support rows); they were not tuned on AUROC.

Usage:
  python -m scripts.push.run_ricl --tag f5m_ricl --blocks base v2 ll lpd --folds 1 2 3 4 5 --test
  python -m scripts.push.run_ricl --tag ricl --blocks base v2 ll lpd --smoke --test
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push import run_member as rm  # noqa: E402
from scripts.push.run_dae import select_top_features  # noqa: E402
from scripts.push.run_tabm import TabMPrep  # noqa: E402

TOP_K, R_K, N_CTX, Q_BATCH, N_IND = 96, 32, 2048, 256, 16
DIAG_ROWS = 4000
CKPT = "tabicl-classifier-v2-20260212.ckpt"


def _nearest(pool, centres, k, chunk=64):
    """Indices of the k nearest pool rows (Euclidean) for every centre; brute force in chunks."""
    P = pool.astype(np.float64)
    p2 = (P ** 2).sum(1)
    PT = np.ascontiguousarray(P.T)
    out = np.empty((len(centres), min(k, len(pool))), dtype=np.int64)
    for s in range(0, len(centres), chunk):
        c = centres[s:s + chunk].astype(np.float64)
        d = p2[None, :] - 2.0 * c @ PT
        kk = out.shape[1]
        idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        out[s:s + chunk] = idx
    return out


class RICLMember(rm._Member):
    name = "ricl"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_rounds=1, patience=1,
                 top_k=TOP_K, n_ctx=N_CTX, q_batch=Q_BATCH, diag_rows=DIAG_ROWS):
        rm.DEFAULT_LR.setdefault("ricl", 0.0)
        super().__init__(lr, seed, fold, n_jobs, max_rounds, patience)
        self.top_k, self.n_ctx, self.q_batch, self.diag_rows = int(top_k), int(n_ctx), int(q_batch), int(diag_rows)

    # ------------------------------------------------------------------ helpers
    def _threads(self):
        import torch
        torch.set_num_threads(max(1, self.n_jobs if self.n_jobs > 0 else os.cpu_count()))

    def _clf(self):
        from tabicl import TabICLClassifier
        return TabICLClassifier(n_estimators=1, device="cpu", random_state=self.seed + self.fold,
                                n_jobs=max(1, self.n_jobs), checkpoint_version=CKPT)

    def _prep(self, X):
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        return self.prep_.transform(Xs)

    def _space(self, Z):
        return Z[:, self.r_idx_] * self.r_w_[None, :]

    def _predict_from_pool(self, Zp, yp, Sp, Zq, Sq, tag=""):
        """Retrieval ICL: cluster queries, give each cluster its nearest support set."""
        from sklearn.cluster import MiniBatchKMeans
        n_cl = max(1, int(np.ceil(len(Zq) / self.q_batch)))
        if n_cl > 1:
            km = MiniBatchKMeans(n_clusters=n_cl, random_state=self.seed + self.fold, batch_size=4096,
                                 n_init=1, max_iter=50).fit(Sq)
            lab, cen = km.labels_, km.cluster_centers_
        else:
            lab, cen = np.zeros(len(Zq), dtype=np.int64), Sq.mean(0, keepdims=True)
        nn = _nearest(Sp, cen, self.n_ctx)
        out = np.full(len(Zq), np.nan)
        t0, done = time.perf_counter(), 0
        for c in range(len(cen)):
            q = np.flatnonzero(lab == c)
            if not len(q):
                continue
            sup = nn[c]
            ys = yp[sup]
            if ys.min() == ys.max():  # one-class support set: fall back to its empirical rate
                out[q] = float(ys.mean())
                continue
            clf = self._clf()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Zp[sup], ys)
                out[q] = clf.predict_proba(Zq[q])[:, 1]
            done += len(q)
            if c % 50 == 0:
                el = time.perf_counter() - t0
                print(f"  [ricl{tag} f{self.fold}] cluster {c + 1}/{len(cen)} rows {done}/{len(Zq)} "
                      f"{el:.0f}s", flush=True)
        assert np.isfinite(out).all()
        return out

    # ------------------------------------------------------------------ member API
    def _scan(self, X, y, fi, ho):
        self._threads()
        self.cols_, gain = select_top_features(X[fi], y[fi], k=self.top_k, seed=self.seed,
                                               fold=self.fold, n_jobs=self.n_jobs)
        gs = np.asarray(gain, dtype=np.float64)[self.cols_]  # gain of each screened column
        self.prep_ = TabMPrep(seed=self.seed + self.fold, max_indicators=N_IND).fit(
            np.asarray(X[fi][:, self.cols_], dtype=np.float32))
        # prepped column j (< len(keep_)) is screened column keep_[j]; retrieval space = the R_K
        # highest-gain kept columns, scaled by sqrt(gain share)
        keep = np.asarray(self.prep_.keep_)
        gk = np.where(np.isfinite(gs[keep]) & (gs[keep] > 0), gs[keep], 0.0)
        self.r_idx_ = np.sort(np.argsort(-gk, kind="stable")[: min(R_K, len(keep))])
        w = gk[self.r_idx_]
        self.r_w_ = np.sqrt(w / max(w.sum(), 1e-12)).astype(np.float32)
        Z = self._prep(X)
        self.Z_pool_, self.y_pool_ = Z, np.asarray(y, dtype=np.int32)
        self.S_pool_ = self._space(Z)
        # diagnostic only: inner-fit rows as pool, a sample of the inner holdout as queries
        rng = np.random.default_rng(self.seed + self.fold)
        hs = np.sort(rng.choice(ho, size=min(self.diag_rows, len(ho)), replace=False))
        p = self._predict_from_pool(Z[fi], self.y_pool_[fi], self.S_pool_[fi], Z[hs], self.S_pool_[hs],
                                    tag="-diag")
        auc = rm._auc(self.y_pool_[hs], p)
        print(f"  [ricl f{self.fold} s{self.seed}] inner-holdout AUROC (diagnostic, {len(hs)} rows) "
              f"{auc:.5f}", flush=True)
        return 1, [auc], 1

    def _refit(self, X, y, n):  # nothing to refit: the support pool is all outer-train rows
        pass

    def fit(self, X, y):
        super().fit(X, y)
        self.refit_n_ = 1
        self.fit_info_.update(refit_n=1, refit_used=False, top_k=self.top_k, r_k=int(len(self.r_idx_)),
                              n_ctx=self.n_ctx, q_batch=self.q_batch, n_inputs=self.prep_.n_out_,
                              checkpoint=CKPT, n_estimators=1)
        return self

    def predict(self, X):
        Zq = self._prep(X)
        return self._predict_from_pool(self.Z_pool_, self.y_pool_, self.S_pool_, Zq, self._space(Zq))


rm.LEARNERS["ricl"] = RICLMember
rm.DEFAULT_LR["ricl"] = 0.0
rm.SMOKE_CAPS["ricl"] = dict(diag_rows=500)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--learner" not in argv:
        argv = ["--learner", "ricl"] + argv
    rm.main(rm.build_parser().parse_args(argv))
