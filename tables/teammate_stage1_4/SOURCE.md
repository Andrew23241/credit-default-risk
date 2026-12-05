# Teammate Stage 1–4 experiment results (received 2026-12-05)

`summary_key_columns.csv` contains the key columns of the teammate's `all_experiment_summary.csv`. The file was shared in team chat on 2026-12-05 and transcribed with values rounded to 6 decimals; seconds are rounded to 0.1. All rows are 5-fold means. `oof_roc_auc` is the pooled out-of-fold AUROC.

**Columns not transcribed:** Precision, Sensitivity, Specificity, F1, MCC and Balanced Accuracy. The teammate's table reports them at the default 0.5 threshold, which is not meaningful at an 8% default rate. Use nested-threshold metrics instead once they are available.

## Design notes (from the teammate's readme.txt, summarised)

- **Stage 1, baselines:** LR / DT / RF / LightGBM / XGBoost.
  - LR, DT and RF are capped at 60,000 / 100,000 / 100,000 training rows per fold for resource control. Disclose this in any comparison.
  - LightGBM and XGBoost use the full outer-train fold.
- **Stage 2, literature-inspired imbalance methods** (LightGBM and XGBoost):
  - `class_weight`
  - `rus_1.0`
  - `ros_1.0`
  - `multi_rus`: 5 undersampled models averaged. This is an ensemble, not BMA.
  - `smotenc`: on a stratified 40,000-row subset of each outer-train fold. This is an engineering cap, not from the papers. Report it as "SMOTENC with stratified 40,000-row training subset".
  - `bma_rus`: a BIC-inspired pseudo-model-averaging adaptation, not an exact reproduction of Weng et al.
- **Literature alignment:**
  - SMOTENC is an adaptation of the SMOTE used by Monje et al.
  - ADASYN, Borderline-SMOTE, SMOTE-ENN and SMOTE-Tomek (from Weng et al.) are not implemented.
  - Song et al.'s OC-SVM + NSGA-II ensemble is not reproduced.
- **Stage 3, ablations:**
  - Feature selection: gain > 0 (fitted per outer fold), and a |r| > 0.98 correlation filter.
  - RUS ratios 0.25 / 0.50 / 1.00.
  - Nested threshold selection on an inner 80/20 split.
  - Predeclared 50:50 LGBM+XGB ensembles.
  - Application-only vs multi-table.
- **Stage 4:** gain > 0 combined with class_weight / RUS 0.25 / multi-RUS / BMA-RUS, plus 50:50 ensembles. The LGBM:XGB weights 0.25 / 0.50 / 0.75 were predeclared, not optimised on OOF.

## Open questions for the teammate

- Are the folds the same as `data/processed/folds.csv`? This is needed before any paired comparison with our runs.
- Is the feature engineering (1,801 raw features) fold-safe? In particular, are target encodings fitted inside each fold?
- Please share the OOF predictions (SK_ID_CURR, fold, oof) so we can run DeLong tests and stacking.
