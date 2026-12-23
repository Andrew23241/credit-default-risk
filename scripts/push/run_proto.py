"""Push experiments: episodic multi-prototype network member ('proto', few-shot meta-learning).

Idea: prototypical networks (Snell et al. 2017) with several prototypes per class (infinite /
multi-mode prototypes, Allen et al. 2019) trained EPISODICALLY, as in few-shot learning: each
training step draws a small balanced support set (S_POS defaulters + S_NEG non-defaulters) and a
query batch with the natural default rate from the inner-fit rows; the encoder embeds both, the
support embeddings of each class are summarised by M_PROTO sub-prototypes (a few differentiable
soft k-means steps), and every query is scored by
    logit = b + LSE_m(-|e - p1m|^2 / tau) - LSE_m(-|e - p0m|^2 / tau).
This is the learned-metric, meta-learned counterpart of the project's fixed-metric facility-location
prototypes. At prediction time the logit is averaged over N_EPISODES_PRED support draws from all
outer-train rows (same support size as in training, so train and test conditions match).

Same inputs / outputs as ``scripts.push.run_member`` (CLI, block loading, inner split, writing).

Protocol per outer fold k (outer valid / test never in a support set or a fit):
  1. column screen on the inner-fit rows (``run_dae.select_top_features``) -> top 192 columns;
  2. label-free prep ``run_tabm.TabMPrep`` (rank-gauss, NaN -> -4, <= 64 missing indicators);
  3. encoder MLP d -> 512 -> 256 -> 64 (LayerNorm, ReLU, dropout 0.1); learned tau and b;
  4. episodes: support S_POS = S_NEG = 256 from the inner-fit rows, queries = 2,048 inner-fit rows
     (one pass over the inner-fit rows = one epoch); AdamW 1e-3, weight decay 1e-4;
     early stopping on the inner-holdout AUROC (support from inner-fit rows), patience 3,
     max 25 epochs; the best-epoch weights are kept (no 100 % refit, as for TabM).
Sizes were fixed a priori for a CPU budget (one pilot run for timing only); they were not tuned.

Usage:
  python -m scripts.push.run_proto --tag f5m_proto --blocks base v2 ll lpd --folds 1 2 3 4 5 --test
  python -m scripts.push.run_proto --tag proto --blocks base v2 ll lpd --smoke --test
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
from scripts.push.run_tabm import TabMPrep  # noqa: E402

TOP_K, D_EMB, M_PROTO, S_POS, S_NEG, Q_SIZE = 192, 64, 8, 256, 256, 2048
KMEANS_STEPS, N_EPISODES_PRED = 3, 32


def _net(d_in):
    import torch
    from torch import nn

    class ProtoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(d_in, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, D_EMB))
            self.log_tau = nn.Parameter(torch.tensor(float(np.log(D_EMB))))
            self.bias = nn.Parameter(torch.tensor(-2.4))  # ~ logit of the 8 % default rate

        def prototypes(self, e, gen):
            """M_PROTO sub-prototypes of one class's support embeddings (soft k-means)."""
            n = e.shape[0]
            m = min(M_PROTO, n)
            init = torch.randperm(n, generator=gen)[:m]
            p = e[init]
            tau = self.log_tau.exp()
            for _ in range(KMEANS_STEPS):
                r = torch.softmax(-torch.cdist(e, p) ** 2 / tau, dim=1)  # (n, m)
                p = (r.T @ e) / (r.sum(0, keepdim=True).T + 1e-6)
            return p

        def score(self, eq, p1, p0):
            tau = self.log_tau.exp()
            s1 = torch.logsumexp(-torch.cdist(eq, p1) ** 2 / tau, dim=1)
            s0 = torch.logsumexp(-torch.cdist(eq, p0) ** 2 / tau, dim=1)
            return self.bias + s1 - s0

    return ProtoNet()


class ProtoMember(rm._Member):
    name = "proto"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_rounds=25, patience=3,
                 n_episodes_pred=N_EPISODES_PRED):
        rm.DEFAULT_LR.setdefault("proto", 1e-3)
        super().__init__(lr, seed, fold, n_jobs, max_rounds, patience)
        self.n_episodes_pred = int(n_episodes_pred)

    def _threads(self):
        import torch
        torch.set_num_threads(max(1, self.n_jobs if self.n_jobs > 0 else os.cpu_count()))

    def _support(self, pos, neg, rng):
        return (rng.choice(pos, size=min(S_POS, len(pos)), replace=False),
                rng.choice(neg, size=min(S_NEG, len(neg)), replace=False))

    def _predict_logit(self, net, Zt, pool_pos, pool_neg, Zq, seed, chunk=8192):
        import torch
        net.eval()
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(int(seed))
        acc = np.zeros(len(Zq))
        with torch.no_grad():
            eq = torch.cat([net.enc(torch.from_numpy(Zq[s:s + chunk])) for s in range(0, len(Zq), chunk)])
            for _ in range(self.n_episodes_pred):
                sp, sn = self._support(pool_pos, pool_neg, rng)
                p1 = net.prototypes(net.enc(Zt[torch.from_numpy(sp)]), gen)
                p0 = net.prototypes(net.enc(Zt[torch.from_numpy(sn)]), gen)
                acc += net.score(eq, p1, p0).numpy()
        return acc / self.n_episodes_pred

    def _scan(self, X, y, fi, ho):
        import torch
        self._threads()
        torch.manual_seed(self.seed + self.fold)
        self.cols_, _ = select_top_features(X[fi], y[fi], k=TOP_K, seed=self.seed, fold=self.fold,
                                            n_jobs=self.n_jobs)
        Xs = np.asarray(X[:, self.cols_], dtype=np.float32)
        self.prep_ = TabMPrep(seed=self.seed + self.fold, max_indicators=64).fit(Xs[fi])
        Z = self.prep_.transform(Xs)
        del Xs
        y = np.asarray(y, dtype=np.int32)
        net = _net(Z.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss()
        Zt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
        fi = np.asarray(fi)
        pos, neg = fi[y[fi] == 1], fi[y[fi] == 0]
        rng = np.random.default_rng(self.seed + self.fold)
        gen = torch.Generator().manual_seed(self.seed + self.fold)
        curve, best, bad, best_state = [], -np.inf, 0, None
        for ep in range(self.max_rounds):
            net.train()
            order = rng.permutation(fi)
            for s in range(0, len(order), Q_SIZE):
                q = order[s:s + Q_SIZE]
                sp, sn = self._support(pos, neg, rng)
                # queries never double as their own support rows in the same episode
                sp, sn = np.setdiff1d(sp, q), np.setdiff1d(sn, q)
                opt.zero_grad()
                p1 = net.prototypes(net.enc(Zt[torch.from_numpy(sp)]), gen)
                p0 = net.prototypes(net.enc(Zt[torch.from_numpy(sn)]), gen)
                logit = net.score(net.enc(Zt[torch.from_numpy(q)]), p1, p0)
                loss = lossf(logit, yt[torch.from_numpy(q)])
                loss.backward()
                opt.step()
            pv = self._predict_logit(net, Zt, pos, neg, Z[ho], seed=self.seed + self.fold + 7)
            auc = rm._auc(y[ho], pv)
            curve.append(auc)
            print(f"  [proto f{self.fold} s{self.seed}] epoch {ep + 1} inner AUC {auc:.5f} "
                  f"tau {float(net.log_tau.detach().exp()):.2f}", flush=True)
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_, self.Z_pool_, self.y_pool_ = net, Z, y
        return int(np.argmax(curve)) + 1, curve, len(curve)

    def _refit(self, X, y, n):  # no refit (as TabM): the best-epoch encoder is kept
        pass

    def fit(self, X, y):
        super().fit(X, y)
        self.refit_n_ = self.best_
        self.fit_info_.update(refit_n=self.best_, refit_used=False, top_k=TOP_K, d_emb=D_EMB,
                              m_proto=M_PROTO, s_pos=S_POS, s_neg=S_NEG, q_size=Q_SIZE,
                              n_episodes_pred=self.n_episodes_pred)
        return self

    def predict(self, X):
        import torch
        Zq = self.prep_.transform(np.asarray(X[:, self.cols_], dtype=np.float32))
        allr = np.arange(len(self.y_pool_))
        pos, neg = allr[self.y_pool_ == 1], allr[self.y_pool_ == 0]
        logit = self._predict_logit(self.net_, torch.from_numpy(self.Z_pool_), pos, neg, Zq,
                                    seed=self.seed + self.fold + 11)
        return 1.0 / (1.0 + np.exp(-logit))


rm.LEARNERS["proto"] = ProtoMember
rm.DEFAULT_LR["proto"] = 1e-3
rm.SMOKE_CAPS["proto"] = dict(max_rounds=2, patience=1, n_episodes_pred=4)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--learner" not in argv:
        argv = ["--learner", "proto"] + argv
    rm.main(rm.build_parser().parse_args(argv))
