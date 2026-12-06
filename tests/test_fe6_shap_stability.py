import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import fe6_shap_stability as fe6  # noqa: E402

pytest.importorskip("shap")
lgb = pytest.importorskip("lightgbm")


def test_merge_duplicates_sums_signed_values():
    v = np.array([[1.0, -0.5, 2.0], [0.0, 1.0, -1.0]])
    merged, names, sizes = fe6.merge_duplicates(v, ["a", "b", "a"])
    assert names == ["a", "b"] and sizes == [2, 1]
    np.testing.assert_allclose(merged, [[3.0, -0.5], [-1.0, 1.0]])


def test_jaccard_topk_and_pair_class():
    s = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0, "d": 1.0})
    assert fe6.top_k(s, 3) == ["a", "b", "c"]  # tie c/d broken by name
    assert fe6.jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert fe6.pair_class((1, 42), (1, 1)) == "across_seeds"
    assert fe6.pair_class((1, 42), (2, 42)) == "across_folds"
    assert fe6.pair_class((1, 42), (2, 1)) == "across_both"


def test_pairwise_identical_and_consensus():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.random(30), index=[f"f{i}" for i in range(30)])
    imp = pd.DataFrame({(1, 42): base, (1, 1): base, (2, 42): base[::-1].to_numpy()},
                       index=base.index)
    imp.columns = pd.MultiIndex.from_tuples(imp.columns)
    pairs, summ, cons, topk = fe6.analyse(imp, top=5, core=3)
    same = pairs[pairs.pair_class == "across_seeds"].iloc[0]
    assert same["jaccard_top5"] == 1.0 and same["spearman_all"] == pytest.approx(1.0)
    assert len(pairs) == 3 and len(topk) == 15
    assert set(summ.pair_class) == {"all_pairs", "across_seeds", "across_folds", "across_both"}
    assert cons["n_cells_top3"].max() <= 3


class _Features:
    def __init__(self, cols):
        self.cols = cols
        self.selected_feature_names_ = cols[:-1] + [cols[0]]  # duplicate name on purpose

    def transform(self, X_frame):
        X = X_frame[self.cols[:-1] + [self.cols[0]]].to_numpy(np.float32)
        return X, np.ones_like(X)


class _Model:
    def __init__(self, booster):
        self.model_ = booster


class _Pipe:
    def __init__(self, cols, clf):
        self.features_ = _Features(cols)
        self.model = _Model(clf)

    def _model_input(self, X, mask):
        return np.asarray(X, np.float32)

    def predict_proba_matrix(self, X, mask):
        return self.model.model_.predict_proba(X)


def test_explain_cells_end_to_end():
    rng = np.random.default_rng(1)
    n, cols = 1500, ["x0", "x1", "x2", "x3"]
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=cols).astype(np.float32)
    y = (X["x0"] + 0.5 * X["x1"] + rng.normal(size=n) > 1).astype(int)
    frame = X.copy()
    frame["SK_ID_CURR"] = np.arange(n) + 100000
    frame["fold"] = rng.integers(1, 3, n)
    pipes, oof = {}, pd.DataFrame(index=frame["SK_ID_CURR"])
    for s in (42, 1):
        for k in (1, 2):
            tr = frame["fold"].to_numpy() != k
            Xm = X[cols[:-1] + [cols[0]]].to_numpy(np.float32)
            clf = lgb.LGBMClassifier(n_estimators=30, num_leaves=7, random_state=s,
                                     subsample=0.8, subsample_freq=1, verbosity=-1,
                                     n_jobs=1).fit(Xm[tr], y[tr])
            pipes[(s, k)] = _Pipe(cols, clf)
            col = f"u1_seed{s}"
            if col not in oof:
                oof[col] = np.nan
            oof.loc[frame["SK_ID_CURR"][~tr].to_numpy(), col] = clf.predict_proba(Xm[~tr])[:, 1]
    imp, runs, dup = fe6.explain_cells(lambda s, k: pipes[(s, k)], frame, oof,
                                       folds=(1, 2), seeds=(42, 1), n_rows=200, seed=0,
                                       log=lambda *_: None)
    assert imp.shape == (3, 4)  # x0 merged with its duplicate, x3 not selected
    assert dup["n_merged_groups"] == 1
    assert runs["oof_parity_max_abs_diff"].max() < 1e-9
    assert runs["additivity_max_abs_err"].max() < 1e-6
    assert runs["transform_identical_to_first_seed"].all()
    assert (runs["n_rows"] == 200).all()
    pairs, summ, cons, _ = fe6.analyse(imp, top=2, core=1)
    assert cons.iloc[0]["feature"] == "x0" and bool(cons.iloc[0]["always_top1"])
    h = fe6.headline(summ, cons, top=2, core=1)
    assert h["always_top1"] == ["x0"]
