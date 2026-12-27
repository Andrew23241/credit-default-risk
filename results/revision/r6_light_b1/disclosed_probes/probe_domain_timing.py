"""Timing probes only (2% rows, n_jobs<=2). No metric is reported. Read-only on repo."""
import json, sys, time
import numpy as np
R = 'C:/Users/andrew/Desktop/credit-default-risk/'
m = json.load(open(R + 'results/push/cache/meta.json'))
tr = np.array(m['train_ids']); n = len(tr); y = np.array(m['y'])
rng = np.random.default_rng(0)
v1 = np.array(m['folds'][0]['valid'])
loc = np.sort(rng.choice(len(v1), int(0.02 * n), replace=False))   # 6150 rows of fold-1 valid
rows = v1[loc]
names = json.load(open(R + 'results/push/cache/fold1_names.json'))
feat = {'annuity_to_income': 1, 'credit_to_income': 1, 'CREDIT_ANNUITY_RATIO': 0, 'downpayment_gap': 0,
        'annuity_to_net_disposable_income': 1, 'bureau_active_overdue_flag': 1, 'bureau_overdue_count': 1,
        'bureau_balance_dpd': 1, 'bureau_active_debt_to_credit': 1, 'AMT_REQ_CREDIT_BUREAU_YEAR': 1,
        'previous_refused_365d_rate': 1, 'installment_late_days_12m_mean': 1, 'pos_dpd_def_12m_mean': 1,
        'card_utilization_6m_mean': 1, 'ext_source_min': -1, 'ext_source_mean': -1, 'DAYS_BIRTH__years': 0,
        'DAYS_EMPLOYED__years': 0, 'is_unemployed_pensioner': 0, 'previous_application_count': 0}
ci = [names.index(f) for f in feat]
t = time.perf_counter()
X = np.load(R + 'results/push/cache/fold1_valid.npy', mmap_mode='r')[loc][:, ci].astype(np.float64)
print('load cache cols', round(time.perf_counter() - t, 2), 's', X.shape)
st7 = np.load(R + 'results/push/stack/st7/oof.npy')[rows]
init = np.log(st7 / (1 - st7))
mode = sys.argv[1]
if mode == 'lgb':
    import lightgbm as lgb
    p = dict(objective='binary', learning_rate=0.02, num_leaves=4, max_depth=2, min_data_in_leaf=200,
             lambda_l2=10.0, feature_fraction=1.0, monotone_constraints=list(feat.values()),
             monotone_constraints_method='advanced', verbose=-1, num_threads=2, seed=0)
    t = time.perf_counter()
    d = lgb.Dataset(X, y[rows], init_score=init, free_raw_data=False)
    b = lgb.train(p, d, num_boost_round=300)
    s = b.predict(X, raw_score=True) + init
    print('lgb residual 300 rounds on', len(rows), 'rows:', round(time.perf_counter() - t, 2), 's')
elif mode == 'spline':
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    Z = np.column_stack([init + rng.normal(0, .3, len(init)) for _ in range(11)])  # stand-in logits, timing only
    t = time.perf_counter()
    pipe = make_pipeline(SplineTransformer(n_knots=4, degree=3, knots='quantile'), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000))
    pipe.fit(Z, y[rows]); pipe.predict_proba(Z)
    print('spline LR on', Z.shape, round(time.perf_counter() - t, 2), 's')
elif mode == 'ebm':
    from interpret.glassbox import ExplainableBoostingClassifier
    Z = np.column_stack([init + rng.normal(0, .3, len(init)) for _ in range(11)])
    t = time.perf_counter()
    e = ExplainableBoostingClassifier(interactions=0, outer_bags=8, n_jobs=2, random_state=0)
    e.fit(Z, y[rows]); e.predict_proba(Z)
    print('EBM (11 feats, no interactions, 8 bags) on', Z.shape, round(time.perf_counter() - t, 2), 's')
