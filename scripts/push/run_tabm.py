"""Push experiments: TabM member (Gorishniy et al. 2024/25, parameter-efficient MLP ensemble).

Same inputs / outputs as ``scripts.push.run_member`` (it reuses its CLI, smoke mode, block loading,
inner split and output writing; only the learner differs), so compare.py, stack_multi.py and
make_submission.py work unchanged.

Protocol per outer fold k (fit part only; outer valid never passed to fit - asserted by run_member):
  1. column screen (fit-part labels): ``run_dae.select_top_features`` (LightGBM lr 0.1, 300 rounds,
     seed+fold) -> top ``TOP_K`` = 192 columns by gain.
  2. label-free prep on the fit part: ``run_member.TabularPrep`` on those columns (rank-gauss,
     constant columns dropped, missing indicators for > 5 % NaN columns, capped at 64); NaN cells
     are set to -4.0 in the normal score space (below every observed value) so the piecewise-
     linear bins can isolate missingness; indicators are kept as extra numeric inputs.
  3. TabM (``tabm.TabM.make``): k = 16 BatchEnsemble members, 2 blocks of width 384, dropout 0.1,
     ReLU, piecewise-linear numeric embeddings (``rtdl_num_embeddings.PiecewiseLinearEmbeddings``,
     version "B", d_embedding 8, bins = ``compute_bins`` on the inner-train rows, 24 bins).
     Loss = mean over the k heads of BCE-with-logits (each head trained on the same batch, as in
     the TabM paper); prediction = mean of the k head probabilities.
     AdamW lr 2e-3, weight_decay 3e-4, batch 1024, early stopping on the inner-holdout AUC
     (``run_member.inner_split``: stratified 10 %, seed+fold = the U1 holdout rows), patience 4,
     max 30 epochs; the best-epoch model is used (no 100 % refit: one TabM fit costs about as much
     as the whole GBDT fold, so a refit was not affordable on CPU; documented deviation).
  Sizes (k 16, width 384, 192 columns, d_embedding 8) are fixed a priori for a 20-thread CPU budget;
  they were not tuned.

Usage:
  python -m scripts.push.run_tabm --tag f5m_tabm --blocks base v2 ll lpd --folds 1 2 3 4 5 --test
  python -m scripts.push.run_tabm --tag tabm --blocks base v2 ll lpd --smoke --test
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push import run_member as rm  # noqa: E402
from scripts.push.run_dae import select_top_features  # noqa: E402

TOP_K, K_ENS, D_BLOCK, N_BLOCKS, D_EMB, N_BINS = 192, 16, 384, 2, 8, 24
NAN_FILL = -4.0


class TabMPrep(rm.TabularPrep):
    """TabularPrep with NaN -> NAN_FILL (instead of 0) for the transformed columns."""

    def transform(self, X):
        n = X.shape[0]
        out = np.empty((n, self.n_out_), dtype=np.float32)
        k = len(self.keep_)
        for s in range(0, n, self.CHUNK):
            c = self._clean(X[s:s + self.CHUNK])
            if len(self.ind_):
                out[s:s + len(c), k:] = np.isnan(c[:, self.ind_])
            z = self.qt_.transform(c[:, self.keep_])
            out[s:s + len(c), :k] = np.nan_to_num(z, nan=NAN_FILL)
        return out


class TabMMember(rm._Member):
    name = "tabm"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_epochs=30, patience=4,
                 batch=1024, top_k=TOP_K):
        rm.DEFAULT_LR.setdefault("tabm", 2e-3)
        super().__init__(lr, seed, fold, n_jobs, max_epochs, patience)
        self.batch, self.top_k = int(batch), int(top_k)

    def _threads(self):
        import torch
        torch.set_num_threads(max(1, self.n_jobs if self.n_jobs > 0 else os.cpu_count()))

    def _model(self, Z_fit):
        import torch
        import tabm
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
        torch.manual_seed(self.seed + self.fold)
        Xb = torch.from_numpy(Z_fit[np.random.default_rng(self.seed).choice(
            len(Z_fit), size=min(len(Z_fit), 100_000), replace=False)])
        bins = compute_bins(Xb, n_bins=N_BINS)
        emb = PiecewiseLinearEmbeddings(bins, D_EMB, activation=False, version="B")
        return tabm.TabM.make(n_num_features=Z_fit.shape[1], d_out=1, num_embeddings=emb,
                              k=K_ENS, n_blocks=N_BLOCKS, d_block=D_BLOCK, dropout=0.1)

    @staticmethod
    def _predict_net(net, Z, chunk=4096):
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(Z), chunk):
                logits = net(torch.from_numpy(Z[s:s + chunk])).squeeze(-1)  # (b, k)
                out.append(torch.sigmoid(logits).mean(1).numpy())
        return np.concatenate(out).astype(np.float64)

    def _scan(self, X, y, fi, ho):
        import torch
        self._threads()
        self.cols_, _ = select_top_features(X[fi], y[fi], k=self.top_k, seed=self.seed,
                                         fold=self.fold, n_jobs=self.n_jobs)
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        self.prep_ = TabMPrep(seed=self.seed + self.fold, max_indicators=64).fit(Xs[fi])
        Z = self.prep_.transform(Xs)
        del Xs
        net = self._model(Z[fi])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=3e-4)
        lossf = torch.nn.BCEWithLogitsLoss()
        Zt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
        rows = torch.from_numpy(np.asarray(fi, dtype=np.int64))
        g = torch.Generator().manual_seed(self.seed + self.fold)
        curve, best, bad, best_state = [], -np.inf, 0, None
        for ep in range(self.max_rounds):
            net.train()
            perm = rows[torch.randperm(len(rows), generator=g)]
            for s in range(0, len(perm), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                logits = net(Zt[b]).squeeze(-1)  # (b, k)
                loss = lossf(logits, yt[b].unsqueeze(1).expand_as(logits))
                loss.backward()
                opt.step()
            auc = rm._auc(y[ho], self._predict_net(net, Z[ho]))
            curve.append(auc)
            print(f"  [tabm f{self.fold} s{self.seed}] epoch {ep + 1} inner AUC {auc:.5f}", flush=True)
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net
        return int(np.argmax(curve)) + 1, curve, len(curve)

    def _refit(self, X, y, n):  # no refit (see module docstring)
        pass

    def fit(self, X, y):
        super().fit(X, y)
        self.refit_n_ = self.best_
        self.fit_info_.update(refit_n=self.best_, refit_used=False, n_inputs=self.prep_.n_out_,
                              top_k=self.top_k, k=K_ENS, d_block=D_BLOCK, n_blocks=N_BLOCKS,
                              d_embedding=D_EMB, n_bins=N_BINS)
        return self

    def predict(self, X):
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        return self._predict_net(self.net_, self.prep_.transform(Xs))


rm.LEARNERS["tabm"] = TabMMember
rm.DEFAULT_LR["tabm"] = 2e-3
rm.SMOKE_CAPS["tabm"] = dict(max_epochs=3, patience=2)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--learner" not in argv:
        argv = ["--learner", "tabm"] + argv
    rm.main(rm.build_parser().parse_args(argv))
