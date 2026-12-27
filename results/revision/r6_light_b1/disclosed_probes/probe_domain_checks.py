"""Scratch checks (read-only on repo; 2% row subsample for the rank statistics)."""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
R = 'C:/Users/andrew/Desktop/credit-default-risk/'
m = json.load(open(R + 'results/push/cache/meta.json'))
tr = np.array(m['train_ids']); n = len(tr)
fold = np.zeros(n, int)
for k, f in enumerate(m['folds']): fold[np.array(f['valid'])] = k + 1
u = pd.read_csv(R + 'results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv').set_index('SK_ID_CURR').loc[tr]
print('U1 fold == meta fold share:', (u['fold'].to_numpy() == fold).mean(), '| U1 y == meta y share:', (u['TARGET'].to_numpy() == np.array(m['y'])).mean())
te = pd.read_csv(R + 'results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_test_predictions.csv', usecols=['SK_ID_CURR', 'u1_bag3'])
print('U1 test order == meta test_ids:', np.array_equal(te.SK_ID_CURR.to_numpy(), np.array(m['test_ids'])))
def oof(tag):
    o = np.full(n, np.nan)
    for k, f in enumerate(m['folds']): o[np.array(f['valid'])] = np.load(R + f'results/push/runs/{tag}/fold{k+1}_seed42_valid.npy')
    return o
cols = {'st7': np.load(R + 'results/push/stack/st7/oof.npy'), 'u1_bag3': u.u1_bag3.to_numpy(), 'f5_v3': oof('f5_v3')}
idx = np.random.default_rng(0).choice(n, int(0.02 * n), replace=False)
for a, b in [('st7', 'u1_bag3'), ('st7', 'f5_v3'), ('u1_bag3', 'f5_v3')]:
    print(f'Spearman (2% rows, n={len(idx)}) {a} vs {b}: {spearmanr(cols[a][idx], cols[b][idx]).statistic:.4f}')
names = json.load(open(R + 'results/push/cache/fold1_names.json'))
i = names.index('AMT_INCOME_TOTAL')
x1 = np.load(R + 'results/push/cache/fold1_test.npy', mmap_mode='r')[:3, i]; x2 = np.load(R + 'results/push/cache/fold2_test.npy', mmap_mode='r')[:3, i]
print('cache AMT_INCOME_TOTAL, same 3 test rows, fold1 vs fold2 (per-fold robust scaling):', np.round(x1, 4), np.round(x2, 4))
