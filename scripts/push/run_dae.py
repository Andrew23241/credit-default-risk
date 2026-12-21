"""Push experiments: swap-noise denoising autoencoder (DAE) member, Porto-Seguro style.

Same inputs and outputs as ``scripts.push.run_member`` (blocks via ``block_matrices``; outputs
``results/push/runs/<tag>/fold{k}_seed{s}_{valid,test}.npy`` + ``metrics.csv`` + ``info.json``),
so ``compare.py``, ``stack_multi.py`` and ``make_submission.py`` work unchanged. Optionally it
also writes a generic feature block ``results/push/dae/fold{k}_{fit,valid,test}.npy`` +
``fold{k}_names.json`` (16 PCA components of the DAE middle-layer activations) for the GBDT.

Protocol per outer fold k (only the fit part of fold k is ever used for fitting; TARGET is read
only for fit rows; the outer valid rows are never passed to ``fit`` - asserted on global rows):
  1. column screen (uses fit-part labels): LightGBM on the whole fit part, objective binary,
     learning_rate 0.1, 300 rounds (no early stopping), num_leaves 31, feature_fraction 0.3,
     bagging_fraction 0.8 / freq 1, min_data_in_leaf 100, lambda_l2 5, seed seed+fold. Keep the
     top 400 columns by total gain (stable sort, ties by column order; zero-gain columns can
     fill the 400 only if fewer than 400 columns have gain > 0).
  2. rank-gauss (label-free, fit part only): ``run_member.TabularPrep`` on the 400 columns:
     +-inf -> NaN; constant / all-NaN columns dropped; QuantileTransformer(normal, 1000
     quantiles, fitted on a 200k-row seeded subsample of the fit part); NaN -> 0; plus one
     missing indicator per column with > 5 % (and < 100 %) NaN in the fit part, de-duplicated
     by identical missing pattern (cap 400 = no effective cap). Input dim d <= 800.
  3. DAE pretraining (label-free) on ALL fit-part rows (inner holdout included - it is
     label-free): input -> 3 x [Linear 1024 -> ReLU] ("deep stack") -> Linear d. Swap noise
     15 %: each cell independently, with p = 0.15, is replaced by the same column's value of a
     uniformly random fit-part row (sampled from the whole fit part, not the batch). MSE
     reconstruction of the clean row, AdamW lr 1e-3, weight_decay 1e-5, batch 512 (shuffled,
     torch seed seed+fold), fixed 15 epochs (smoke: 1). No early stopping (label-free, fixed).
  4. supervised head on the frozen DAE, clean (noise-free) inputs: features = concatenation of
     the 3 hidden layers' activations (3 x 1024 = 3072) -> BatchNorm1d(3072) -> Linear 512 ->
     ReLU -> Dropout 0.3 -> Linear 128 -> ReLU -> Dropout 0.3 -> Linear 1. BCE-with-logits,
     AdamW lr 1e-3, weight_decay 1e-5, batch 512. Inner holdout = ``run_member.inner_split``
     (stratified 10 %, random_state seed+fold, identical rows to the U1 LightGBM holdout);
     the head trains on the inner 90 %, AUC on the holdout after every epoch, early stopping
     patience 3, max 30 epochs; the best-epoch head is used (no 100 % refit for the head).
     Activations are STREAMED: every head minibatch (and every prediction chunk of 8192 rows)
     recomputes its activations from the DAE under ``no_grad``; the 3072-wide activation
     matrix is never materialised for more than one batch / chunk.
  5. predict outer valid (and test with --test).
  --block: IncrementalPCA(16) fitted on the middle hidden layer (layer 2 of 3, 1024 dims)
     activations of the fit-part rows only (chunks of 8192), applied to fit/valid/test.
     Written for the first seed only (seed-specific). NOTE: the fit-part block rows are
     in-sample for the (label-free) DAE, valid/test rows are not; there is no target leak,
     but a mild representation shift is possible - info.json records the clean reconstruction
     MSE on fit vs valid rows (``dae_recon_mse_fit/valid``) to quantify it.
  torch.set_num_threads(--n-jobs); LightGBM num_threads = --n-jobs.

metrics.csv column ``trees`` = best head epoch. Fixed hyperparameters (a-priori, NOT tuned).

--smoke: fold 1 only, a seeded 3 % of the fit and valid rows (rng 0, same rows as run_member
  --smoke), the first 2000 test rows, n_jobs <= 2, DAE 1 epoch, head max 10 epochs; tag prefixed
  ``smoke_``; block (with --block) written to results/push/smoke_dae/. Matrices memory-mapped.

Usage:
  python -m scripts.push.run_dae --tag f5_dae_v2lllpd --blocks base v2 ll lpd \
      --folds 1 2 3 4 5 --seeds 42 --n-jobs 8 --test --block
  python -m scripts.push.run_dae --tag dae_try --blocks base v2 ll lpd --smoke --test --block
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push import run_member as rm  # noqa: E402  (TabularPrep, inner_split, smoke rows)
from scripts.push import run_push as rp  # noqa: E402  (rp.PUSH / rp.meta / rp.block_matrices)
from src.metrics import calculate_metrics  # noqa: E402

TOP_K = 400
SCREEN_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=31, feature_fraction=0.3,
                     bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=100, lambda_l2=5.0,
                     verbosity=-1)
SCREEN_ROUNDS = 300
SMOKE_CAPS = dict(dae_epochs=1, head_epochs=10)
N_PCA = 16


def select_top_features(X, y, k=TOP_K, seed=42, fold=1, n_jobs=8, rounds=SCREEN_ROUNDS):
    """Top-k column indices (sorted ascending) by LightGBM total gain on (X, y) = fit part."""
    import lightgbm as lgb
    params = dict(SCREEN_PARAMS, seed=int(seed) + int(fold), num_threads=int(n_jobs))
    bst = lgb.train(params, lgb.Dataset(np.asarray(X, dtype=np.float32), np.asarray(y)),
                    num_boost_round=rounds)
    gain = bst.feature_importance("gain").astype(np.float64)
    order = np.argsort(-gain, kind="stable")[: min(k, X.shape[1])]
    return np.sort(order), gain


def swap_noise(xb, Zt, p, g):
    """Replace each cell of batch xb, w.p. p, by the same column of a random row of Zt."""
    import torch
    B, d = xb.shape
    mask = torch.rand((B, d), generator=g) < p
    rows = torch.randint(0, Zt.shape[0], (B, d), generator=g)
    donor = Zt[rows, torch.arange(d).expand(B, d)]
    return torch.where(mask, donor, xb), mask


def _dae_net(d, hidden, n_layers):
    from torch import nn

    class DAE(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [d] + [hidden] * n_layers
            self.enc = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.out = nn.Linear(hidden, d)

        def hidden(self, x):
            acts = []
            for lin in self.enc:
                x = nn.functional.relu(lin(x))
                acts.append(x)
            return acts

        def forward(self, x):
            return self.out(self.hidden(x)[-1])

    return DAE()


class DAEMember:
    """Swap-noise DAE + streamed MLP head. See module docstring for the protocol."""

    name = "dae"

    def __init__(self, seed=42, fold=1, n_jobs=8, top_k=TOP_K, hidden=1024, n_layers=3,
                 swap_p=0.15, dae_epochs=15, dae_lr=1e-3, batch=512, head=(512, 128),
                 dropout=0.3, head_lr=1e-3, head_epochs=30, patience=3, chunk=8192,
                 n_pca=N_PCA, want_block=False, screen_rounds=SCREEN_ROUNDS, verbose=True):
        self.seed, self.fold, self.n_jobs = int(seed), int(fold), int(n_jobs)
        self.top_k, self.hidden, self.n_layers = int(top_k), int(hidden), int(n_layers)
        self.swap_p, self.dae_epochs, self.dae_lr = float(swap_p), int(dae_epochs), float(dae_lr)
        self.batch, self.head, self.dropout = int(batch), tuple(head), float(dropout)
        self.head_lr, self.head_epochs, self.patience = float(head_lr), int(head_epochs), int(patience)
        self.chunk, self.n_pca, self.want_block = int(chunk), int(n_pca), bool(want_block)
        self.screen_rounds, self.verbose = int(screen_rounds), bool(verbose)
        self.max_act_rows_ = 0  # largest number of rows whose activations existed at once

    # ---------------------------------------------------------------- helpers
    def _log(self, msg):
        if self.verbose:
            print(f"  [dae f{self.fold} s{self.seed}] {msg}", flush=True)

    def _threads(self):
        import torch
        torch.set_num_threads(max(1, self.n_jobs if self.n_jobs > 0 else os.cpu_count()))

    def _acts(self, xb, layers="all"):
        """DAE activations of one batch / chunk (no grad). layers: 'all' (concat) or 'mid'."""
        import torch
        self.max_act_rows_ = max(self.max_act_rows_, int(xb.shape[0]))
        with torch.no_grad():
            h = self.dae_.hidden(xb)
        if layers == "mid":
            return h[len(h) // 2]
        return torch.cat(h, dim=1)

    def _prep(self, X):
        return self.prep_.transform(np.asarray(X[:, self.cols_], dtype=np.float32))

    # ---------------------------------------------------------------- fitting
    def _train_dae(self, Zt):
        import torch
        torch.manual_seed(self.seed + self.fold)
        self.dae_ = _dae_net(Zt.shape[1], self.hidden, self.n_layers)
        opt = torch.optim.AdamW(self.dae_.parameters(), lr=self.dae_lr, weight_decay=1e-5)
        lossf = torch.nn.MSELoss()
        g = torch.Generator().manual_seed(self.seed + self.fold)
        n, losses, swapped = Zt.shape[0], [], []
        for ep in range(self.dae_epochs):
            t0 = time.perf_counter()
            self.dae_.train()
            perm = torch.randperm(n, generator=g)
            tot, cnt, sw = 0.0, 0, 0.0
            for s in range(0, n, self.batch):
                xb = Zt[perm[s:s + self.batch]]
                xn, mask = swap_noise(xb, Zt, self.swap_p, g)
                opt.zero_grad()
                loss = lossf(self.dae_(xn), xb)
                loss.backward()
                opt.step()
                tot += float(loss) * len(xb)
                cnt += len(xb)
                sw += float(mask.float().mean()) * len(xb)
            losses.append(tot / cnt)
            swapped.append(sw / cnt)
            self._log(f"DAE epoch {ep + 1}/{self.dae_epochs} mse {losses[-1]:.4f} "
                      f"{time.perf_counter() - t0:.0f}s")
        self.dae_.eval()
        for p in self.dae_.parameters():
            p.requires_grad_(False)
        return losses, swapped

    def _head_net(self, d_in):
        import torch
        from torch import nn
        torch.manual_seed(self.seed + self.fold + 1)
        layers, w = [nn.BatchNorm1d(d_in)], d_in
        for h in self.head:
            layers += [nn.Linear(w, h), nn.ReLU(), nn.Dropout(self.dropout)]
            w = h
        layers.append(nn.Linear(w, 1))
        return nn.Sequential(*layers)

    def _predict_head(self, net, Zt, rows=None):
        import torch
        net.eval()
        idx = torch.arange(Zt.shape[0]) if rows is None else torch.as_tensor(rows)
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), self.chunk):
                a = self._acts(Zt[idx[s:s + self.chunk]])
                out.append(torch.sigmoid(net(a).squeeze(1)).numpy())
                del a
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)

    def _train_head(self, Zt, y, fi, ho):
        import torch
        from sklearn.metrics import roc_auc_score
        d_act = self.hidden * self.n_layers
        net = self._head_net(d_act)
        opt = torch.optim.AdamW(net.parameters(), lr=self.head_lr, weight_decay=1e-5)
        lossf = torch.nn.BCEWithLogitsLoss()
        yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
        fi_t = torch.from_numpy(np.asarray(fi, dtype=np.int64))
        g = torch.Generator().manual_seed(self.seed + self.fold + 1)
        curve, best, best_state, bad = [], -np.inf, None, 0
        for ep in range(self.head_epochs):
            t0 = time.perf_counter()
            net.train()
            perm = fi_t[torch.randperm(len(fi_t), generator=g)]
            for s in range(0, len(perm), self.batch):
                b = perm[s:s + self.batch]
                if len(b) < 2:  # BatchNorm needs >= 2 rows
                    continue
                a = self._acts(Zt[b])  # streamed: activations of this minibatch only
                opt.zero_grad()
                loss = lossf(net(a).squeeze(1), yt[b])
                loss.backward()
                opt.step()
                del a
            auc = float(roc_auc_score(y[ho], self._predict_head(net, Zt, ho)))
            curve.append(auc)
            self._log(f"head epoch {ep + 1}/{self.head_epochs} inner AUC {auc:.5f} "
                      f"{time.perf_counter() - t0:.0f}s")
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net, curve

    def _fit_pca(self, Zt):
        from sklearn.decomposition import IncrementalPCA
        n = Zt.shape[0]
        n_parts = max(1, int(np.ceil(n / self.chunk)))
        while n_parts > 1 and n // n_parts < self.n_pca:
            n_parts -= 1
        pca = IncrementalPCA(n_components=self.n_pca)
        rows_seen = 0
        for part in np.array_split(np.arange(n), n_parts):
            pca.partial_fit(self._acts(Zt[part], "mid").numpy())
            rows_seen += len(part)
        self.pca_rows_ = rows_seen
        return pca

    def fit(self, X, y):
        import torch
        self._threads()
        y = np.asarray(y, dtype=np.int32)
        t0 = time.perf_counter()
        self.cols_, gain = select_top_features(X, y, self.top_k, self.seed, self.fold,
                                               self.n_jobs, self.screen_rounds)
        t1 = time.perf_counter()
        self._log(f"screen: kept {len(self.cols_)} of {X.shape[1]} columns {t1 - t0:.0f}s")
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        self.prep_ = rm.TabularPrep(seed=self.seed + self.fold, max_indicators=self.top_k).fit(Xs)
        Z = self.prep_.transform(Xs)
        del Xs
        Zt = torch.from_numpy(Z)
        t2 = time.perf_counter()
        self._log(f"rank-gauss: d_in {Z.shape[1]} ({len(self.prep_.keep_)} values + "
                  f"{len(self.prep_.ind_)} indicators) {t2 - t1:.0f}s")
        self.dae_losses_, swapped = self._train_dae(Zt)
        t3 = time.perf_counter()
        fi, ho = rm.inner_split(y, self.seed, self.fold)
        self.inner_fit_idx_, self.hold_idx_ = fi, ho
        self.net_, curve = self._train_head(Zt, y, fi, ho)
        t4 = time.perf_counter()
        self.best_ = int(np.argmax(curve)) + 1
        self.refit_n_ = self.best_  # no head refit: best-epoch head on the inner 90 %
        self.pca_ = self._fit_pca(Zt) if self.want_block else None
        t5 = time.perf_counter()
        self.recon_mse_fit_ = self.recon_mse(Z)
        self.fit_info_ = {
            "learner": self.name, "best": self.best_, "refit_n": self.refit_n_,
            "inner_auc_best": float(curve[self.best_ - 1]), "head_curve": curve,
            "dae_losses": self.dae_losses_, "dae_swap_rate": swapped,
            "n_screen_cols": int(X.shape[1]), "n_selected": int(len(self.cols_)),
            "selected_gain_share": float(gain[self.cols_].sum() / max(gain.sum(), 1e-12)),
            "n_inputs": int(Z.shape[1]), "n_kept": int(len(self.prep_.keep_)),
            "n_indicators": int(len(self.prep_.ind_)), "dae_recon_mse_fit": self.recon_mse_fit_,
            "screen_s": t1 - t0, "prep_s": t2 - t1, "dae_s": t3 - t2, "head_s": t4 - t3,
            "pca_s": t5 - t4, "dae_s_per_epoch": (t3 - t2) / max(1, self.dae_epochs),
            "head_s_per_epoch": (t4 - t3) / max(1, len(curve)),
            "inner_split_seed": self.seed + self.fold, "inner_fit_rows": int(len(fi)),
            "inner_holdout_rows": int(len(ho)), "dae_rows": int(Z.shape[0]),
            "pca_rows": getattr(self, "pca_rows_", None),
        }
        del Z, Zt
        return self

    # ---------------------------------------------------------------- inference
    def predict(self, X):
        import torch
        return self._predict_head(self.net_, torch.from_numpy(self._prep(X)))

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])

    def block_features(self, X):
        """16 PCA components of the middle-layer activations, float32 (n, n_pca)."""
        import torch
        Zt = torch.from_numpy(self._prep(X))
        out = np.empty((Zt.shape[0], self.n_pca), dtype=np.float32)
        for s in range(0, Zt.shape[0], self.chunk):
            out[s:s + self.chunk] = self.pca_.transform(self._acts(Zt[s:s + self.chunk], "mid").numpy())
        return out

    def recon_mse(self, Z, max_rows=20_000):
        """Clean-input reconstruction MSE on a seeded subsample of an already-prepped matrix."""
        import torch
        n = Z.shape[0]
        rows = np.sort(np.random.default_rng(0).choice(n, size=min(n, max_rows), replace=False))
        tot = 0.0
        with torch.no_grad():
            for s in range(0, len(rows), self.chunk):
                xb = torch.from_numpy(np.asarray(Z[rows[s:s + self.chunk]]))
                tot += float(((self.dae_(xb) - xb) ** 2).mean()) * len(xb)
        return tot / max(1, len(rows))


def make_dae(seed, fold, n_jobs, smoke=False, want_block=False, **over):
    kw = dict(SMOKE_CAPS) if smoke else {}
    kw.update(over)
    return DAEMember(seed=seed, fold=fold, n_jobs=n_jobs, want_block=want_block, **kw)


def main(a):
    m = rp.meta()
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids, test_ids = np.asarray(m["train_ids"]), np.asarray(m["test_ids"])
    folds, n_jobs, tag = list(a.folds), int(a.n_jobs), a.tag
    if a.smoke:
        folds, tag = [1], "smoke_" + a.tag
        n_jobs = 2 if n_jobs <= 0 else min(n_jobs, 2)
    out = rp.PUSH / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    bdir = rp.PUSH / ("smoke_dae" if a.smoke else "dae")
    if a.block:
        bdir.mkdir(parents=True, exist_ok=True)
    v2 = None
    if "v2" in a.blocks and not a.smoke:
        v2 = pd.read_parquet(rp.PUSH / "features_v2.parquet")
    rows, info = [], {"args": vars(a), "learner": "dae", "n_jobs": n_jobs,
                      "protocol": "LGB top-400 screen + rank-gauss + swap-noise DAE (fit part, "
                                  "label-free) + streamed head, inner 10% stratified seed+fold "
                                  "early stopping, best-epoch head (no refit)",
                      "folds": {}}
    for k in folds:
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        assert not np.intersect1d(tr, va).size, "fit and valid rows overlap"
        t0 = time.perf_counter()
        if a.smoke:
            rng = np.random.default_rng(rm.SMOKE_SEED)
            sel = (rm._smoke_rows(len(tr), a.smoke_frac, rng),
                   rm._smoke_rows(len(va), a.smoke_frac, rng),
                   np.arange(min(rm.SMOKE_TEST, len(test_ids))))
            part_ids = (train_ids[tr][sel[0]], train_ids[va][sel[1]], test_ids[sel[2]])
            mats = [rm._load_rows(b, k, sel, part_ids, a.drop) for b in a.blocks]
            tr_g, va_g = tr[sel[0]], va[sel[1]]
        else:
            part_ids = (train_ids[tr], train_ids[va], test_ids)
            mats = [rp.block_matrices(b, k, part_ids, v2, a.drop) for b in a.blocks]
            tr_g, va_g = tr, va
        X = [np.hstack([mb[i][0] for mb in mats]).astype(np.float32, copy=False) for i in range(3)]
        names = sum((mb[0][1] for mb in mats), [])
        del mats
        load_s = time.perf_counter() - t0
        assert len(X[0]) == len(tr_g) and len(X[1]) == len(va_g)
        for si, seed in enumerate(a.seeds):
            t1 = time.perf_counter()
            want_block = bool(a.block) and si == 0
            model = make_dae(seed, k, n_jobs, smoke=a.smoke, want_block=want_block)
            model.fit(X[0], y[tr_g])
            assert not np.intersect1d(tr_g[model.hold_idx_], va_g).size
            pv = model.predict(X[1])
            np.save(out / f"fold{k}_seed{seed}_valid.npy", pv.astype(np.float64))
            if a.test:
                np.save(out / f"fold{k}_seed{seed}_test.npy", model.predict(X[2]).astype(np.float64))
            model.fit_info_["dae_recon_mse_valid"] = model.recon_mse(model._prep(X[1]))
            model.fit_info_["selected_columns"] = [names[j] for j in model.cols_]
            if want_block:
                for part, Xp in zip(("fit", "valid", "test"), X):
                    np.save(bdir / f"fold{k}_{part}.npy", model.block_features(Xp))
                (bdir / f"fold{k}_names.json").write_text(
                    json.dumps([f"dae_pc{j + 1:02d}" for j in range(model.n_pca)]), encoding="utf-8")
                if a.smoke:
                    for part, ids in zip(("fit", "valid", "test"), part_ids):
                        np.save(bdir / f"fold{k}_{part}_ids.npy", np.asarray(ids))
            fit_s = time.perf_counter() - t1
            auc = calculate_metrics(y[va_g], pv)["AUROC"]
            rows.append({"fold": k, "seed": seed, "AUROC": auc, "n_features": X[0].shape[1],
                         "trees": model.refit_n_, "fit_s": fit_s, "load_s": load_s})
            info["folds"].setdefault(str(k), {"n_features": X[0].shape[1], "n_fit": len(X[0]),
                                              "n_valid": len(X[1]), "n_test": len(X[2])})
            info["folds"][str(k)][f"seed{seed}"] = model.fit_info_
            print(f"[{tag}] dae fold {k} seed {seed}: AUROC {auc:.5f} inputs "
                  f"{model.fit_info_['n_inputs']} best head epoch {model.best_} inner "
                  f"{model.fit_info_['inner_auc_best']:.5f} recon fit/valid "
                  f"{model.fit_info_['dae_recon_mse_fit']:.4f}/"
                  f"{model.fit_info_['dae_recon_mse_valid']:.4f} {fit_s:.0f}s", flush=True)
            del model
        if a.smoke:
            info["folds"][str(k)]["smoke_fit_rows"] = tr_g.tolist()
            info["folds"][str(k)]["smoke_valid_rows"] = va_g.tolist()
        del X
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False, mode="a",
                              header=not (out / "metrics.csv").exists())
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    return rows, info


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--blocks", nargs="+", default=["base"])
    p.add_argument("--folds", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--drop", nargs="*", default=[], help="v2 column prefixes to drop")
    p.add_argument("--test", action="store_true")
    p.add_argument("--block", action="store_true",
                   help="also write the 16-PCA 'dae' feature block (first seed only)")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-frac", type=float, default=rm.SMOKE_FRAC, help=argparse.SUPPRESS)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
