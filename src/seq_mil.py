"""SEQ-MIL: history-only neural member over packed monthly loan grids (src/seq_pack.py).

Per loan: static MLP (scaled numerics + missing flags + categorical embeddings + recency rank)
and a 2-layer causal Conv1d over the 24-month grid (dilations 1, 2) pooled by masked mean,
last step and time attention; loans without monthly data get a learned token.
Per applicant and table (prev, bur): gated-attention MIL (2 heads) + masked mean + max;
applicants without loans in a table get a learned empty token.
Head (additive, so per-table parts are comparable across networks):
    logit = b + g_prev(P) + g_bur(B) + joint([P, B, log1p counts])
No application / EXT_SOURCE inputs.

Leakage: ``FoldScaler`` (scalers, clips, categorical vocabularies) is fitted on the loans of
the applicants passed in (outer-train only). ``fit_model`` uses only the labels passed in and
early-stops on a stratified 10 % holdout of them. ``crossfit_predict`` gives every outer-train
applicant a prediction from an inner model that did not see its label and gives valid / test
the average of the inner models.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.seq_pack import BINARY_CH, source_obs_index

TABS = ("prev", "bur")
OUT_NAMES = ["nn_logit", "nn_prev", "nn_bur", "nn_prev_attmax", "nn_bur_attmax",
             "nn_prev_attrank", "nn_bur_attrank"]


# ----------------------------------------------------------------------------- data
class Packed:
    """Memory-mapped view of a pack directory."""

    def __init__(self, d):
        d = Path(d)
        self.meta = json.loads((d / "pack_meta.json").read_text(encoding="utf-8"))
        self.T = self.meta["T"]
        self.tabs = {}
        for tab in TABS:
            t = {k: np.load(d / f"{tab}_{k}.npy") for k in ("ids", "start", "count", "seqrow")}
            for k in ("static", "cat", "seq"):
                t[k] = np.load(d / f"{tab}_{k}.npy", mmap_mode="r")
            t.update(self.meta["tables"][tab])
            self.tabs[tab] = t

    def loans(self, tab, app_ids):
        """Loan indices of the applicants, their batch position and per-applicant counts."""
        t = self.tabs[tab]
        app_ids = np.asarray(app_ids, dtype=np.int64)
        pos = np.searchsorted(t["ids"], app_ids)
        pos = np.minimum(pos, max(len(t["ids"]) - 1, 0))
        found = (t["ids"][pos] == app_ids) if len(t["ids"]) else np.zeros(len(app_ids), bool)
        cnt = np.where(found, t["count"][pos] if len(t["ids"]) else 0, 0).astype(np.int64)
        start = np.where(found, t["start"][pos] if len(t["ids"]) else 0, 0).astype(np.int64)
        seg = np.repeat(np.arange(len(app_ids)), cnt)
        offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return np.repeat(start, cnt) + offs, seg, cnt, offs


class FoldScaler:
    """Per-fold scalers and categorical vocabularies fitted on the given applicants' loans."""

    def __init__(self, packed, app_ids, max_rows=200_000, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {}
        for tab in TABS:
            t = packed.tabs[tab]
            li, _, _, _ = packed.loans(tab, app_ids)
            li = np.sort(li)
            samp = np.sort(rng.choice(li, max_rows, replace=False)) if len(li) > max_rows else li
            X = np.asarray(t["static"][samp], dtype=np.float32)
            with np.errstate(all="ignore"):
                mu = np.nan_to_num(np.nanmean(X, 0)) if len(X) else np.zeros(X.shape[1], np.float32)
                sd = np.nan_to_num(np.nanstd(X, 0)) if len(X) else np.ones(X.shape[1], np.float32)
            sd = np.where(sd > 1e-6, sd, 1.0)
            # categorical vocabulary: codes seen among these loans, others -> 0 (unknown)
            Cs = np.asarray(t["cat"][li], dtype=np.int64)
            luts = []
            for j, card in enumerate(t["cards"]):
                lut = np.zeros(card, dtype=np.int64)
                seen = np.unique(Cs[:, j]) if len(Cs) else np.array([], dtype=np.int64)
                lut[seen] = seen
                luts.append(lut)
            # sequence channels: mean / std over observed cells of each channel's source
            chans = t["channels"]
            src = source_obs_index(chans)
            sr = t["seqrow"][li]
            sr = np.sort(sr[sr >= 0])
            if len(sr) > max_rows // 2:
                sr = np.sort(rng.choice(sr, max_rows // 2, replace=False))
            S = np.asarray(t["seq"][sr], dtype=np.float32)
            cmu = np.zeros(len(chans), np.float32)
            csd = np.ones(len(chans), np.float32)
            for c, name in enumerate(chans):
                if name in BINARY_CH or not len(S):
                    continue
                v = S[:, :, c][S[:, :, src[c]] > 0]
                if len(v):
                    cmu[c] = v.mean()
                    csd[c] = v.std() if v.std() > 1e-6 else 1.0
            cont = np.array([n not in BINARY_CH for n in chans])
            self.p[tab] = dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), luts=luts,
                               cmu=cmu, csd=csd, src=src, cont=cont)

    def batch(self, packed, app_ids):
        out = {"n": len(app_ids)}
        for tab in TABS:
            t, s = packed.tabs[tab], self.p[tab]
            li, seg, cnt, rank = packed.loans(tab, app_ids)
            X = np.asarray(t["static"][li], dtype=np.float32)
            miss = np.isnan(X)
            X = np.clip((X - s["mu"]) / s["sd"], -5, 5)
            X[miss] = 0.0
            sr = t["seqrow"][li]
            has = sr >= 0
            Xs = np.hstack([X, miss.astype(np.float32), (rank / 32.0)[:, None].astype(np.float32),
                            has[:, None].astype(np.float32)])
            C = np.asarray(t["cat"][li], dtype=np.int64)
            C = np.stack([lut[np.minimum(C[:, j], len(lut) - 1)]
                          for j, lut in enumerate(s["luts"])], 1) if C.shape[1] else C
            S = np.asarray(t["seq"][sr[has]], dtype=np.float32)  # [n, T, C]
            if len(S):
                obs = S[:, :, s["src"]] > 0
                Z = np.where(s["cont"], (S - s["cmu"]) / s["csd"], S)
                S = np.clip(np.where(obs, Z, 0.0), -5, 5)
                mask = S[:, :, np.unique(s["src"])].max(2) > 0
            else:
                mask = np.zeros((0, S.shape[1]), dtype=bool)
            out[tab] = dict(static=torch.from_numpy(Xs), cat=torch.from_numpy(C),
                            seq=torch.from_numpy(np.ascontiguousarray(S.transpose(0, 2, 1))),
                            mask=torch.from_numpy(mask), seq_pos=torch.from_numpy(np.flatnonzero(has)),
                            seg=torch.from_numpy(seg), cnt=torch.from_numpy(cnt),
                            rank=rank)
        return out

    def dims(self, packed):
        return {tab: dict(n_static=2 * packed.tabs[tab]["static"].shape[1] + 2,
                          cards=list(packed.tabs[tab]["cards"]),
                          n_ch=len(packed.tabs[tab]["channels"])) for tab in TABS}


# ----------------------------------------------------------------------------- model
def _segment_softmax(s, seg, B):
    H = s.shape[1]
    idx = seg[:, None].expand(-1, H)
    mx = torch.full((B, H), -1e30, dtype=s.dtype).scatter_reduce(0, idx, s, "amax",
                                                                 include_self=True)
    e = torch.exp(s - mx[seg])
    den = torch.zeros(B, H, dtype=s.dtype).index_add(0, seg, e)
    return e / den[seg].clamp_min(1e-12)


class LoanEncoder(nn.Module):
    def __init__(self, n_static, cards, n_ch, d=64, ch=32, emb=4):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(c, emb) for c in cards)
        self.static = nn.Sequential(nn.Linear(n_static + emb * len(cards), 64), nn.GELU(),
                                    nn.Linear(64, 32))
        self.conv1 = nn.Conv1d(n_ch, ch, 3, dilation=1)
        self.conv2 = nn.Conv1d(ch, ch, 3, dilation=2)
        self.tatt = nn.Linear(ch, 1)
        self.seq_out = nn.Linear(3 * ch, 32)
        self.noseq = nn.Parameter(torch.zeros(32))
        self.mix = nn.Sequential(nn.Linear(64, d), nn.GELU())

    def forward(self, b):
        n = b["static"].shape[0]
        x = b["static"]
        if self.embs:
            x = torch.cat([x] + [e(b["cat"][:, j]) for j, e in enumerate(self.embs)], 1)
        hs = self.static(x)
        z = self.noseq.expand(n, -1)
        if b["seq"].shape[0]:
            h = F.gelu(self.conv1(F.pad(b["seq"], (2, 0))))
            h = F.gelu(self.conv2(F.pad(h, (4, 0))))           # [m, ch, T], causal
            m = b["mask"].to(h.dtype)                            # [m, T]
            mean = (h * m[:, None]).sum(2) / m.sum(1, keepdim=True).clamp_min(1.0)
            last = h[:, :, -1]
            a = self.tatt(h.transpose(1, 2)).squeeze(2).masked_fill(~b["mask"], -1e9)
            att = (torch.softmax(a, 1)[:, None] * h).sum(2)
            v = self.seq_out(torch.cat([mean, last, att], 1))
            z = z.index_copy(0, b["seq_pos"], v) if n else z
        return self.mix(torch.cat([hs, z], 1))


class SetPool(nn.Module):
    """Gated-attention MIL (Ilse et al. 2018) with ``heads`` heads + masked mean + max."""

    def __init__(self, d=64, att=32, heads=2):
        super().__init__()
        self.V, self.U = nn.Linear(d, att), nn.Linear(d, att)
        self.w = nn.Linear(att, heads)
        self.heads, self.d = heads, d
        self.empty = nn.Parameter(torch.zeros((heads + 2) * d))
        self.out_dim = (heads + 2) * d

    def forward(self, h, seg, cnt, B):
        if h.shape[0] == 0:
            return self.empty.expand(B, -1), h.new_zeros((0,))
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))
        a = _segment_softmax(s, seg, B)                                   # [N, H]
        pooled = torch.zeros(B, self.heads, self.d, dtype=h.dtype).index_add(
            0, seg, a[:, :, None] * h[:, None, :]).reshape(B, -1)
        c = cnt.to(h.dtype).clamp_min(1.0)[:, None]
        mean = torch.zeros(B, self.d, dtype=h.dtype).index_add(0, seg, h) / c
        mx = torch.full((B, self.d), -1e30, dtype=h.dtype).scatter_reduce(
            0, seg[:, None].expand(-1, self.d), h, "amax", include_self=True)
        mx = torch.where(cnt[:, None] > 0, mx, torch.zeros_like(mx))
        out = torch.cat([pooled, mean, mx], 1)
        out = torch.where(cnt[:, None] > 0, out, self.empty.expand(B, -1))
        return out, a[:, 0]


class SeqMIL(nn.Module):
    def __init__(self, dims, d=64, prior=0.08):
        super().__init__()
        self.enc = nn.ModuleDict({t: LoanEncoder(dims[t]["n_static"], dims[t]["cards"],
                                                 dims[t]["n_ch"], d=d) for t in TABS})
        self.pool = nn.ModuleDict({t: SetPool(d) for t in TABS})
        P = self.pool["prev"].out_dim
        self.g = nn.ModuleDict({t: nn.Linear(P, 1) for t in TABS})
        self.joint = nn.Sequential(nn.Linear(2 * P + 2, 32), nn.GELU(), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.tensor([float(np.log(prior / (1 - prior)))]))

    def forward(self, b):
        B = b["n"]
        pooled, parts, att = [], {}, {}
        for t in TABS:
            h = self.enc[t](b[t])
            p, a = self.pool[t](h, b[t]["seg"], b[t]["cnt"], B)
            pooled.append(p)
            parts[t] = self.g[t](p).squeeze(1)
            att[t] = a
        cnts = torch.stack([torch.log1p(b[t]["cnt"].float()) for t in TABS], 1)
        logit = self.bias + parts["prev"] + parts["bur"] + \
            self.joint(torch.cat(pooled + [cnts], 1)).squeeze(1)
        return logit, parts, att


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ----------------------------------------------------------------------------- train / predict
def _att_stats(a, seg, rank, B):
    """Per applicant: max attention weight (head 0) and recency rank of the argmax loan."""
    amax = np.full(B, np.nan, np.float32)
    arank = np.full(B, np.nan, np.float32)
    if len(a):
        order = np.lexsort((-a, seg))
        s_sorted = seg[order]
        first = np.r_[0, np.flatnonzero(np.diff(s_sorted)) + 1]
        amax[s_sorted[first]] = a[order][first]
        arank[s_sorted[first]] = rank[order][first]
    return amax, arank


@torch.no_grad()
def predict(model, packed, scaler, app_ids, batch=4096):
    """Matrix [n, len(OUT_NAMES)] (float32)."""
    model.eval()
    out = np.zeros((len(app_ids), len(OUT_NAMES)), np.float32)
    shift = getattr(model, "part_shift", {t: 0.0 for t in TABS})
    for i in range(0, len(app_ids), batch):
        ids = app_ids[i:i + batch]
        b = scaler.batch(packed, ids)
        logit, parts, att = model(b)
        cols = [logit.numpy(), parts["prev"].numpy() - shift["prev"],
                parts["bur"].numpy() - shift["bur"]]
        st = [_att_stats(att[t].numpy(), b[t]["seg"].numpy(), b[t]["rank"], len(ids))
              for t in TABS]
        cols += [st[0][0], st[1][0], st[0][1], st[1][1]]
        out[i:i + len(ids)] = np.column_stack(cols)
    return out


def fit_model(packed, scaler, app_ids, y, *, seed=42, max_epochs=8, patience=2, batch=1024,
              lr=2e-3, wd=1e-4, holdout=0.1, max_batches=None, log=print):
    """Train on (app_ids, y) with early stopping on a stratified ``holdout`` share of them."""
    torch.manual_seed(seed)
    app_ids, y = np.asarray(app_ids), np.asarray(y, dtype=np.float32)
    tr_i, ho_i = train_test_split(np.arange(len(y)), test_size=holdout, stratify=y,
                                  random_state=seed)
    model = SeqMIL(scaler.dims(packed), prior=float(y[tr_i].mean()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    best, best_state, bad, hist = -np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        model.train()
        perm = rng.permutation(tr_i)
        tot, nb = 0.0, 0
        for j in range(0, len(perm), batch):
            if max_batches is not None and nb >= max_batches:
                break
            idx = np.sort(perm[j:j + batch])
            b = scaler.batch(packed, app_ids[idx])
            logit, _, _ = model(b)
            loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(y[idx]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        ph = predict(model, packed, scaler, app_ids[ho_i])
        auc = roc_auc_score(y[ho_i], ph[:, 0]) if len(np.unique(y[ho_i])) > 1 else float("nan")
        hist.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "holdout_auc": float(auc),
                     "s": time.perf_counter() - t0})
        log(f"    epoch {ep + 1}: loss {tot / max(nb, 1):.4f} holdout AUROC {auc:.4f} "
            f"{time.perf_counter() - t0:.0f}s")
        if auc > best or best_state is None:
            best, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    ph = predict(model, packed, scaler, app_ids[ho_i])
    model.part_shift = {"prev": float(np.mean(ph[:, 1])), "bur": float(np.mean(ph[:, 2]))}
    return model, {"best_holdout_auc": float(best), "epochs": len(hist), "history": hist,
                   "n_params": n_params(model), "n_train": int(len(tr_i)),
                   "n_holdout": int(len(ho_i))}


def inner_groups(app_ids, n_inner, seed):
    """Inner fold per applicant: default_rng(seed).integers over sorted unique ids."""
    uniq = np.unique(app_ids)
    g = np.random.default_rng(seed).integers(0, n_inner, len(uniq))
    return g[np.searchsorted(uniq, app_ids)]


def crossfit_predict(packed, fit_ids, y_fit, other_ids, *, n_inner=3, seed=42, fit_fn=None,
                     predict_fn=None, scaler=None, log=print, **fit_kw):
    """Cross-fitted predictions for ``fit_ids`` and inner-model averages for each array in
    ``other_ids``. Only ``y_fit`` (labels of ``fit_ids``) is used."""
    fit_fn = fit_fn or fit_model
    predict_fn = predict_fn or predict
    if scaler is None:
        scaler = FoldScaler(packed, fit_ids, seed=seed)
    g = inner_groups(fit_ids, n_inner, seed)
    P_fit = np.full((len(fit_ids), len(OUT_NAMES)), np.nan, np.float32)
    P_other = [np.zeros((len(o), len(OUT_NAMES)), np.float64) for o in other_ids]
    # recency ranks are integers on fit rows (one network): valid / test take the median over
    # the inner networks (one of their ranks for odd K) instead of a fractional mean
    rank_cols = [i for i, c in enumerate(OUT_NAMES) if c.endswith("_attrank")]
    R_other = [[] for _ in other_ids]
    infos = []
    for j in range(n_inner):
        t0 = time.perf_counter()
        tr = g != j
        model, info = fit_fn(packed, scaler, fit_ids[tr], y_fit[tr], seed=seed + j, log=log,
                             **fit_kw)
        P_fit[~tr] = predict_fn(model, packed, scaler, fit_ids[~tr])
        for P, R, o in zip(P_other, R_other, other_ids):
            Q = predict_fn(model, packed, scaler, o)
            P += Q / n_inner
            R.append(np.asarray(Q)[:, rank_cols])
        info["inner"] = j
        info["fit_s"] = time.perf_counter() - t0
        infos.append(info)
        log(f"  inner {j}: best holdout AUROC {info.get('best_holdout_auc', float('nan')):.4f} "
            f"epochs {info.get('epochs')} {info['fit_s']:.0f}s")
    for P, R in zip(P_other, R_other):
        if rank_cols and len(P):
            with np.errstate(all="ignore"):
                P[:, rank_cols] = np.median(np.stack(R, 0), 0)  # NaN (no loans) stays NaN
    return P_fit, [P.astype(np.float32) for P in P_other], infos
