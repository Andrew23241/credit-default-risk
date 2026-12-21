# Kaggle Postmortem and Roadmap

## Executive Summary

The reported scores are user-provided: LightGBM `0.76905 / 0.76712` (public/private), Dual-Manifold `0.55559 / 0.55194`, and the calibrated hybrid `0.51700 / 0.50912`. The LightGBM result is consistent with the reported CV; the prototype and hybrid results indicate ranking failure, not merely a probability-calibration offset.

The source confirms two test-time distribution mismatches in the previous implementation:

1. `DualManifoldPrototypeClassifier.fit()` trained its stack/calibrator from held-out inner-fold prototype outputs, then `predict_proba()` used separate full-training prototype models. The stacker therefore saw a different score distribution at inference.
2. `HybridPrototypeGBDTClassifier.fit()` trained the stack/isotonic map on inner-fold base-model meta-features, then refit base models on the full outer-training fold and used those refits for validation/test prediction. The calibrator was applied to scores produced by a different model population.

These are concrete implementation defects consistent with the observed leaderboard collapse. The workspace no longer contains the exact uploaded prediction files: the earlier smoke run overwrote the local `sub_*.csv` outputs. Therefore, the reported uploaded scores cannot be reproduced row-for-row here, and the local smoke metrics below must not be presented as the uploaded-file metrics.

## Evidence and Audit

- Train and test application fields match after the shared loader and external feature construction; the inference path now asserts exact ordered feature columns and float32 dtypes.
- The previous Dual-Manifold and hybrid paths mixed OOF-trained calibrators with full-data refits at inference. The current implementations retain and score the cross-fit model population used to produce stack-training features.
- Existing full-train OOF files have severely compressed prototype outputs: Dual-Manifold has standard deviation about `0.0232` and 332 distinct values; the hybrid OOF file has standard deviation about `0.0883` and 876 distinct values. These are local OOF artifacts, not the uploaded Kaggle predictions.
- The raw source data has genuine train/test missingness differences: `EXT_SOURCE_1` missingness is `56.38%` in train and `42.12%` in test; `EXT_SOURCE_2` is `0.21%` vs `0.02%`; `EXT_SOURCE_3` is `19.83%` vs `17.78%`. That shift is not a schema error. It needs monitoring and robust validation, not silent imputation with test statistics.
- Earlier local smoke outputs also showed the hybrid nearly uncorrelated with LightGBM; those files were smoke-trained and were overwritten by the current regeneration, so they are not evidence about the exact uploaded files.

## Fix and Verification Status

- Dual-Manifold and Hybrid now predict from their retained cross-fit base-model populations; the old full-training refit inference path is removed.
- Kaggle inference transforms validation and test rows with the same fold-fitted categorical encoder, OOF imputers, group mappings, winsor limits, imputer, scaler, and selected-feature order.
- `results/kaggle_distribution_diagnostics.csv` records engineered-feature, transformed-feature, and prototype-meta mean/std/missingness comparisons. Full non-smoke inference enforces the three-standard-deviation thresholds; smoke mode records shifts without failing on rare-category sampling noise.
- The final Rank/Ridge + LightGBM anchored blend is checked for `std > 0.03`, finite probabilities, `[0,1]` bounds, and Pearson/Spearman correlation above `0.85` with LightGBM. Per-fold AUROC/Brier and blend diagnostics are written under `results/`.
- The real 5% smoke completed model inference and regenerated four 48,744-row files. The final smoke blend had standard deviation `0.1164` and Pearson correlation `0.9990` with LightGBM. This verifies pipeline integrity only; it is not a leaderboard result or a substitute for full-data validation.
- Full 307,511-row inference status: in progress at the time this report was drafted. Update this section with the completed diagnostic/result status before using the full submission.

## Grandmaster Gap Analysis

### Implemented in this upgrade

- Financial ratios: credit-to-annuity duration, downpayment gap, annuity-to-maximum-installment, employment-to-age, yearly effective interest, and EXT_SOURCE pairwise products/ratios plus row summaries and missing count.
- Time slices: previous application last 1/3/5 and first 2 summaries, refused/approved ratios and most-recent product; installment DPD/DBD/underpayment/payment-ratio windows and last 2/3/5, time-weighted payment ratio; active/closed bureau debt-credit ratios; POS/card 3/6/12-month DPD/utilization summaries and trends.
- Fold-local feature learning: OOF group means/differences, three OOF LightGBM EXT_SOURCE regressors with residual features, and a 500-neighbor target mean computed from training-fold labels only.
- Diverse model blend: LightGBM, XGBoost, CatBoost, Dual-Manifold and hybrid predictions are rank-normalized and combined through calibrated L2 Ridge, with a LightGBM anchor to preserve stable ranking.

### Still worth pursuing

1. **Validate feature value at full scale:** compare each block with paired five-fold AUROC, PR-AUC and Brier; remove features that add instability or no fold-consistent gain. The 0.798+ AUROC target is aspirational, not established by this change.
2. **Table-level OOF submodels:** build application, bureau, previous-application, installment, POS and card submodels, then stack only their OOF outputs. This is a substantial follow-up because every block needs its own fold-safe schema and inference path.
3. **Feature selection:** perform fold-local LightGBM gain/Ridge pruning to a validated 250–350 feature range; select inside training folds, never on the Kaggle test labels or leaderboard feedback.
4. **Robust time aggregation:** add validated first/last windows to bureau balance and exact payment-time weighting only where the source fields support it. Avoid using `DAYS_ENTRY_PAYMENT` as a feature timestamp for payments that occur after the application decision; it can encode post-decision behavior unless the observation window is explicitly bounded.
5. **Additional diverse models:** test a denoising autoencoder/RankGauss MLP and regularized/extra-trees LightGBM only if their OOF ranks add stable, fold-independent value. Do not add a neural model for diversity alone.
6. **Leaderboard protocol:** preserve a frozen CV split, retain exact uploaded submissions and hashes, compare public/private movement, and avoid tuning blend weights against the public leaderboard.

## Full-Data Commands

```powershell
python -m src.eda --sample-frac 1.0
python -m src.reproduce_papers --sample-frac 1.0
python -m src.run_experiments --sample-frac 1.0
python -m src.predict_kaggle --sample-frac 1.0
python -m src.posthoc_analysis
python -m src.visualize
```

The submission command writes `results/submissions/sub_grandmaster_hybrid_ensemble.csv` alongside the baseline, Dual-Manifold and calibrated-hybrid CSVs. Keep the exact generated file and a checksum for any future Kaggle upload so an evaluated artifact can be audited unambiguously.
