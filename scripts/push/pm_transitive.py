"""PILOT: does entity clustering of the person-match pairs (transitive closure, i.e. what
correlation clustering would enforce) add linked rows beyond the direct pairs?

Reads results/push/pm/pairs.parquet (all pairs with posterior w >= 0.01) and the cache meta.
Accepted pairs (w >= 0.5) -> connected components. Reports component sizes, pairs implied by the
components that are not direct accepted pairs (transitive-only), low-posterior pairs that fall
inside a component (conflicts a correlation clustering would have to resolve), and how many rows
would gain an earlier labelled member only through transitivity.
Output: results/push/pm/transitive.json.  Usage: python -m scripts.push.pm_transitive
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUSH = ROOT / "results" / "push"


def main():
    p = pd.read_parquet(PUSH / "pm" / "pairs.parquet")
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    train, test = set(meta["train_ids"]), set(meta["test_ids"])
    acc = p[p.w >= 0.5]
    par = {}

    def find(a):
        par.setdefault(a, a)
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b in zip(acc.id_l, acc.id_r):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    comp = defaultdict(list)
    for a in list(par):
        comp[find(a)].append(a)
    cid = {a: find(a) for a in par}
    sizes = pd.Series([len(v) for v in comp.values()])
    implied = int((sizes * (sizes - 1) // 2).sum())
    low = p[p.w < 0.5]
    low_inside = int(sum(cid.get(a) is not None and cid.get(a) == cid.get(b) for a, b in zip(low.id_l, low.id_r)))

    # relative application time inside each component from lag_signed (> 0: id_r is later)
    adj = defaultdict(list)
    for a, b, lg in zip(acc.id_l, acc.id_r, acc.lag_signed):
        adj[a].append((b, int(lg)))
        adj[b].append((a, -int(lg)))
    t = {}
    for members in comp.values():
        s = members[0]
        t[s] = 0
        st = [s]
        while st:
            u = st.pop()
            for v, d in adj[u]:
                if v not in t:
                    t[v] = t[u] + d
                    st.append(v)
    direct_earlier = defaultdict(set)
    for a, b, lg in zip(acc.id_l, acc.id_r, acc.lag_signed):
        if lg >= 0:
            direct_earlier[b].add(a)
        if lg <= 0:
            direct_earlier[a].add(b)
    have, gain, extra = ({"test": 0, "train": 0} for _ in range(3))
    for members in comp.values():
        for u in members:
            g = "test" if u in test else "train"
            lab_d = {v for v in direct_earlier[u] if v in train}
            lab_c = {v for v in members if v != u and t[v] <= t[u] and v in train}
            have[g] += bool(lab_d)
            gain[g] += bool(lab_c and not lab_d)
            extra[g] += bool(lab_d and (lab_c - lab_d))
    res = {"pilot": True, "n_pairs_file": int(len(p)), "n_accepted": int(len(acc)),
           "n_components": int(len(comp)), "component_sizes": {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
           "pairs_implied_by_components": implied, "transitive_only_pairs": implied - int(len(acc)),
           "low_w_pairs": int(len(low)), "low_w_pairs_inside_components": low_inside,
           "rows_with_direct_earlier_labelled_partner": have,
           "rows_gaining_earlier_labelled_member_only_via_transitivity": gain,
           "rows_with_direct_partner_gaining_extra_labelled_members": extra}
    out = PUSH / "pm" / "transitive.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
