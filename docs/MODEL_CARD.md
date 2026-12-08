# Model Card and Dataset Datasheet

Markdown twin of `report/latex/appendix/model_card.tex`; keep the two in sync. The model card follows Mitchell et al. (2019), *Model Cards for Model Reporting* (FAT* 2019). The datasheet follows Gebru et al. (2021), *Datasheets for Datasets* (Commun. ACM 64(12)).

All numbers are out-of-fold (OOF) results on the full training set unless marked **pilot**. Each number has its source in an HTML comment (`<!-- SRC: file: column/key -->`).

---

## Part 1. Model card

### Model details

- **Name.** U1 tuned LightGBM, 3-seed bag (`u1_bag3`). It is the final model, chosen by the pre-registered rule "highest full OOF AUROC". <!-- SRC: audit/checkpoint_c.md: "Final CV pick (pre-registered rule) = U1 3-seed bag" -->
- **Type.** Gradient-boosted decision trees (LightGBM). The model is a binary classifier that outputs a probability of default (PD). The bag is the mean of the PDs from seeds 42, 1 and 2. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/summary.json: seeds, columns -->
- **Hyperparameters (cfgB).** Learning rate 0.02, 16 leaves, `colsample_bytree` 0.2, `subsample` 0.8, `min_child_samples` 70, `reg_lambda` 5, no class weighting. <!-- SRC: src/traditional_models.py: TunedLightGBMClassifier.__init__ defaults, _booster "No class_weight" -->
  - Tree count: early stopping on AUROC (patience 200, at most 5,000 trees) on a stratified 10% inner holdout of the outer-training rows, then a refit on all outer-training rows with round(best / 0.9) trees. <!-- SRC: src/traditional_models.py: TunedLightGBMClassifier.fit -->
  - Over the 15 fold-seed fits, the refit uses 1,649 to 3,604 trees. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/fit_info.csv: refit_n_estimators min/max -->
- **Input.** 696 engineered features per applicant: application fields, legacy external features, relational and temporal aggregates of the six auxiliary tables, and fold-safe target and frequency encodings. The features are rebuilt inside every outer fold by `FoldFeatures`. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/pipelines/u1_seed42_fold{1..5}.joblib: model.model_.n_features_in_ = 696; results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json: arms.L.n_features 696 -->
- **Software and hardware.** Python 3.14.0, LightGBM 4.7.0, scikit-learn 1.9.1; Intel i7-12700, 39.65 GB RAM, `n_jobs`=4. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/run_meta.json: env, args.n_jobs -->
- **Training cost.** Summed fit time over the five folds was 5,451 s (seed 42), 6,601 s (seed 1) and 6,090 s (seed 2). Per-fold feature building, shared by the three seeds, took another 5,231 s. These are wall-clock times from a run that shared the machine with other overnight lanes; single fold fits range from 342 s to 2,496 s, so the times are only indicative. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/fit_info.csv: sum(fit_seconds) by model; sum(feature_seconds) over unique folds; fit_seconds min 342.16, max 2495.92; audit/checkpoint_c.md: lane A -->
- **Artefacts.** `results/runs/20261205T174713Z_predict_kaggle_u1/` holds the OOF and test predictions, 15 fold pipelines and the submission file.
- **Developers and date.** Team group_B_part_2_team_19, December 2026, course term project. The code was at commit `18e1655` (working tree dirty) during training. <!-- SRC: run_meta.json: env.git_commit, env.git_dirty -->

### Intended use

This model is a research artefact for a university course project. Use it to compare credit-scoring methods on a public benchmark, to study calibration, fairness and dataset shift, and to reproduce the numbers in the report.

### Out-of-scope uses

- **It is not a lending decision system.** Do not use it to approve, reject or price real credit applications. No lender, regulator or domain expert has validated it, and it has had no model-risk review.
- Do not use it on any population other than the Home Credit Kaggle applicants. The data have no country field and no calendar dates.
- Do not use it for individual explanations that an applicant would rely on, such as adverse-action reasons. The recourse analysis is a model-only pilot.
- Do not use it to make decisions based on gender, age or other protected attributes.

### Training data

The model is trained on all 307,511 labelled applications in `application_train` plus six auxiliary tables (see Part 2). Each fold model sees only the other four folds. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/summary.json: n_train -->

### Evaluation data and protocol

- Every model uses one fixed stratified 5-fold split, `data/processed/folds.csv` (SHA-256 starts with `3c08cd83`). <!-- SRC: run_meta.json: folds_sha256 -->
- Metrics are computed on the pooled OOF predictions of all 307,511 rows. AUROC differences are tested with DeLong's test. <!-- SRC: tables/main_metrics_full.csv: n -->
- In the metrics table, no threshold is chosen on the rows it is evaluated on. The F1 threshold of the final and stacked models is cross-fitted (fitted per fold on the other four folds' OOF predictions); the R1 models use the inner-holdout threshold of their training folds. The 80%-approval threshold is a quantile of the other folds' predictions. <!-- SRC: tables/main_metrics_full.csv: f1_threshold_source (crossfit_other_folds / inner_holdout_R1); scripts/make_metrics_table.py docstring -->
- The H7 subgroup audit instead uses one label-free 80%-approval quantile of all pooled OOF scores. <!-- SRC: results/runs/20261205T161414Z_findings_h7_fairness/summary.json: threshold 0.11936691, approval_rate 0.8000007 -->
- The 48,744 test applications were scored only for Kaggle late submissions. Those scores are descriptive and were never used to select a model. <!-- SRC: summary.json: n_test; tables/kaggle_submissions.csv: notes -->

### Metrics (full OOF, 307,511 rows)

| Metric | U1 bag (final) | U1 seed 42 | Stacked L2 | XGBoost | LightGBM | LR |
|---|---|---|---|---|---|---|
| AUROC | 0.7906 | 0.7899 | 0.7856 | 0.7848 | 0.7844 | 0.7767 |
| Gini | 0.5811 | 0.5798 | 0.5712 | 0.5695 | 0.5687 | 0.5534 |
| PR-AUC | 0.2834 | 0.2825 | 0.2757 | 0.2760 | 0.2732 | 0.2619 |
| KS | 0.4384 | 0.4362 | 0.4297 | 0.4277 | 0.4281 | 0.4170 |
| Brier | 0.0657 | 0.0657 | 0.0660 | 0.0661 | 0.1748 | 0.1908 |
| ECE (10 bins) | 0.0020 | 0.0016 | 0.0003 | 0.0020 | 0.2952 | 0.3203 |
| AUROC fold mean (sd) | 0.7906 (0.0042) | 0.7899 (0.0041) | 0.7859 (0.0041) | 0.7848 (0.0041) | 0.7844 (0.0038) | 0.7767 (0.0044) |
| F1 (F1 threshold) | 0.3405 | 0.3398 | 0.3365 | 0.3362 | 0.3342 | 0.3249 |
| Sensitivity (F1 thr.) | 0.4319 | 0.4474 | 0.4578 | 0.4405 | 0.4528 | 0.4396 |
| Specificity (F1 thr.) | 0.9030 | 0.8958 | 0.8890 | 0.8964 | 0.8896 | 0.8888 |
| MCC (F1 thr.) | 0.2767 | 0.2764 | 0.2732 | 0.2721 | 0.2705 | 0.2596 |
| Sensitivity @80% approval | 0.5739 | 0.5733 | 0.5637 | 0.5653 | 0.5629 | 0.5511 |
| Specificity @80% | 0.8328 | 0.8328 | 0.8328 | 0.8321 | 0.8318 | 0.8308 |
| Precision @80% | 0.2316 | 0.2314 | 0.2284 | 0.2282 | 0.2272 | 0.2224 |
| MCC @80% | 0.2770 | 0.2766 | 0.2704 | 0.2706 | 0.2688 | 0.2601 |

<!-- SRC: tables/main_metrics_full.csv: columns AUROC, Gini, PR-AUC, KS, Brier, ECE, AUROC_fold_mean, AUROC_fold_sd, f1_*, approve80_* for the rows "U1 ... 3-seed bag (final)", "U1 ... seed 42", "Stacked L2 (R6)", "XGBoost", "LightGBM (default)", "Logistic regression" -->

- Bag vs its seed-42 member: +0.00069 AUROC, 95% CI [0.00045, 0.00092], p = 1.4e-8. <!-- SRC: results/runs/20261205T174713Z_predict_kaggle_u1/summary.json: delong_bag_vs_first_seed -->
- At 80% approval, the model rejects 57.4% of defaulters (14,246 of 24,825) and 16.7% of non-defaulters. <!-- SRC: tables/main_metrics_full.csv: U1 bag approve80_Sensitivity, approve80_TP, approve80_FN, 1 - approve80_Specificity -->
- Kaggle late submission (descriptive only): 0.79481 public, 0.79078 private. For comparison, the top-10 private scores range from 0.80354 to 0.80570. <!-- SRC: tables/kaggle_submissions.csv: U1 bag public_lb, private_lb; results/findings/u9_cv_vs_kaggle_gap_full/summary.json: top10_private_range -->

### Calibration

- The bag is calibrated without any post-hoc step. Mean PD is 0.0801 against a default rate of 0.0807, with ECE 0.0020, Brier 0.0657 and a reliability term of 7.9e-6. <!-- SRC: results/runs/20261206T014254Z_posthoc_full/calibration_summary.csv: u1_bag3 -->
- For contrast, default LightGBM (class_weight=balanced) has mean PD 0.376 and ECE 0.295. <!-- SRC: results/runs/20261205T164039Z_posthoc_full/calibration_summary.csv: lightgbm -->
- **D3:** calibration holds after reweighting to the test set's auxiliary-table coverage. Mean PD is 0.0845 against a default rate of 0.0846, with ECE 0.0020, slope 1.001 and ESS 114,498. <!-- SRC: results/findings/d3_calibration_shift/20261206T014442Z/summary.json: overall[joint_6tables] -->

### Subgroup and fairness results

H7 ran on the seed-42 member (R1 OOF), not on the bag. D2 repeated the check on the bag and found the same gender approval gap: 10.98 pp, against 10.95 pp in H7. <!-- SRC: results/runs/20261205T161414Z_findings_h7_fairness/summary.json: gaps[CODE_GENDER].approval_rate_gap; results/findings/d2_fair_thresholds/20261206T013914Z/summary.json: policies[CODE_GENDER, single].gap_approval_rate -->

| Attribute | Group | n | Default rate | AUROC [95% CI] | Approval | Rejected non-defaulters (FPR) | Rejected defaulters (TPR) |
|---|---|---|---|---|---|---|---|
| Gender | F | 202,448 | 7.0% | 0.790 [0.786, 0.793] | 83.7% | 13.6% | 52.2% |
| Gender | M | 105,059 | 10.1% | 0.780 [0.776, 0.785] | 72.8% | 23.0% | 64.1% |
| Age | <25 | 12,233 | 12.3% | 0.744 [0.731, 0.757] | 61.6% | 34.1% | 69.5% |
| Age | 25–34 | 72,429 | 10.7% | 0.781 [0.775, 0.786] | 70.0% | 25.5% | 67.3% |
| Age | 35–44 | 84,261 | 8.4% | 0.793 [0.788, 0.799] | 79.5% | 17.1% | 57.7% |
| Age | 45–54 | 70,190 | 7.0% | 0.788 [0.783, 0.794] | 83.6% | 13.7% | 52.6% |
| Age | 55–64 | 60,522 | 5.4% | 0.762 [0.753, 0.770] | 90.1% | 8.2% | 38.3% |
| Age | 65+ | 7,876 | 3.7% | 0.761 [0.732, 0.788] | 96.4% | 3.2% | 14.2% |
| Contract | Cash | 278,232 | 8.3% | 0.789 [0.786, 0.792] | 79.1% | 17.5% | 58.7% |
| Contract | Revolving | 29,279 | 5.5% | 0.781 [0.769, 0.794] | 88.9% | 9.6% | 37.7% |

<!-- SRC: results/runs/20261205T161414Z_findings_h7_fairness/h7_subgroups.csv: n, default_rate, auroc, auroc_ci_low/high, approval_rate, fpr_reject_nondefaulters, tpr_reject_defaulters -->

- **Gender.** The AUROC gap is small (0.010). At one shared threshold, however, men are approved 10.95 pp less often, and a non-defaulting man is rejected 1.70 times as often as a non-defaulting woman. Men also have the higher base rate (10.1% vs 7.0%), so one shared threshold produces unequal error rates (a separation or equalised-odds gap); per-group calibration was not checked in H7. <!-- SRC: h7 summary.json gaps[CODE_GENDER]; h7_subgroups.csv fpr M 0.2304 / F 0.1355 -->
- **Age.** Approval differs by 34.8 pp across age bands: 61.6% for applicants under 25 against 96.4% for 65+. The youngest and oldest groups also have the lowest AUROC (0.744 and 0.761). <!-- SRC: h7 summary.json gaps[age_band].approval_rate_gap -->
- **Education.** The largest AUROC gap (0.089) comes from the "Academic degree" group, which has only n = 164 and 3 defaults, so the estimate is unreliable. <!-- SRC: h7 summary.json gaps[NAME_EDUCATION_TYPE]; h7_subgroups.csv -->
- **Predictive multiplicity (C3, D1).** Four GBMs whose AUROCs lie within 0.011 of each other disagree on 8.5% of applicants (25,993) at 80% approval; adding logistic regression raises this to 11.5%. The ambiguity is not spread evenly. Relative to the overall rate, it is 1.63× for applicants under 25, 1.25× for men, 1.27× for thin-file applicants and 0.37× for 65+. The three seeds of the final model alone disagree on 3.75% of applicants (11,533), and the bag differs from seed 42 on 1.41%. <!-- SRC: results/findings/c3_rashomon_full/20261205T164228Z/summary.json sets[gbm_only], sets[rashomon_eps]; c3_full_subgroups.csv set=gbm_only ambiguity_ratio; results/findings/d1_seed_rashomon_full/20261206T013755Z/summary.json u1_3seeds, bag_vs_seeds -->
- **Recourse (C5, pilot).** This pilot used a 20% sample, fold 1 only, and default LightGBM (validation AUROC 0.764). In it, 58.4% of rejected applicants become approved with a smaller loan, at a median reduction of 50%. Men are rejected 9.3 pp more often than women. This is model recourse, not causal or legal advice. It has not been run on U1 or on the full data. <!-- SRC: results/smoke/20261205T165128Z_pilot_c5_recourse/summary.json -->

### Dataset shift and drift

- **Coverage shift (H5).** 30.0% of training applicants have `bureau_balance` history, against 86.8% of test applicants. Reweighting the training rows to the test coverage lowers U1 (seed 42) AUROC from 0.7899 to 0.7859 (−0.0040). The drop appears in all five folds, and `bureau_balance` alone accounts for −0.0032. <!-- SRC: results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/coverage.csv, summary.json -->
- **PSI (O9).** The bag's score is stable between train (OOF) and test: PSI 0.009. Of 120 raw application columns, 116 are stable, 2 moderate and 2 major; the `bureau_balance` coverage flag has PSI 1.55, the same shift as H5. <!-- SRC: results/findings/o9_psi_drift_full/psi_score.csv: all psi 0.00934; summary.json: n_features 120, band_counts (stable 116, moderate 2, major 2), flag_psi.has_bureau_balance 1.55083 -->
- **Time.** The data have no calendar dates, so drift over time cannot be measured. We did not derive dates from the `DAYS_*` columns.

### Ethical considerations

- **Protected attributes in the input.** Age (`DAYS_BIRTH`) is a direct input. Gender has no column of its own but enters indirectly in two ways. First, through the target and frequency encodings of the gender × education × income-type cohort. Second, through the occupation × organisation × gender × education group key behind the `__group_mean`/`__group_diff` features. The cohort target encoding ranks 4th by mean |SHAP| in the R6 default LightGBM. The U1 pipelines store no feature names, so the U1 ranking is not available. <!-- SRC: src/preprocessing.py cohort_columns (l.207-209), _group_key (l.231); results/runs/20261205T164039Z_posthoc_full/shap_global.csv rank 4, DAYS_BIRTH rank 33 -->
  - **TODO:** decide whether to report a gender-blind U1 variant. It would need a full-data training run.
- **Proxy risk.** Removing these attributes would not remove the information. Occupation, organisation, income type and education are proxies, and so is the `DAYS_EMPLOYED` placeholder, which matches `NAME_INCOME_TYPE` ∈ {Pensioner, Unemployed} on all 55,374 flagged rows. <!-- SRC: results/findings/c6_data_quality_full/summary.json: sentinel_proxies -->
- **Fairness criteria conflict.** When base rates differ, calibration within groups and equal error rates cannot both hold. D2 tests group-specific thresholds, which use the protected attribute at decision time. That may be prohibited, so D2 is analysis only. <!-- SRC: results/findings/d2_fair_thresholds/20261206T013914Z/summary.json: disclaimer -->
- **Label meaning and selection.** `TARGET`=1 means "payment difficulties", not legal default. Only approved loans are labelled. The reject-inference pilot (S1) gave no gain. <!-- SRC: audit/checkpoint_c.md: S1 -->

### Caveats and recommendations

- The model depends heavily on `EXT_SOURCE`: dropping all 52 EXT-derived columns costs 0.0271 AUROC (default LightGBM, full data). Home Credit does not document where these scores come from. <!-- SRC: audit/checkpoint_c.md: F2; results/runs/20261205T125721Z_findings_f2_ext_source_dependence/ -->
- AUROC (U1 seed 42) is lower for rows with the `DAYS_EMPLOYED` placeholder: 0.762, against 0.790 for the rest. <!-- SRC: results/findings/c6_data_quality_full/oof_auroc_by_artefact.csv -->
- The private score is about 0.013–0.015 below the top 10, so the feature set is not competition-grade. <!-- SRC: kaggle_submissions.csv private_lb 0.79078; u9 summary top10_private_range -->
- All results come from one fixed split, and H7, H5 and the C6 AUROC split used the seed-42 member. The confidence intervals do not cover the choice of split.

---

## Part 2. Datasheet: Home Credit Default Risk

### Motivation

Home Credit released the data for the Kaggle competition "Home Credit Default Risk" (2018), aimed at default prediction for applicants with thin or no credit history. We use the data because they are real, public, large and relational, and the competition has a final private leaderboard. Funding and internal purposes beyond the competition are not documented.

### Composition

- `application_train` has 307,511 labelled applications and `application_test` has 48,744 unlabelled ones. One row is one loan application. <!-- SRC: results/eda/eda_summary_stats.csv; predict_kaggle_u1 summary.json n_train/n_test -->
- 24,825 applications (8.07%) have `TARGET`=1. <!-- SRC: audit/01_audit_report.md R3.2-1; results/eda/eda_summary_stats.csv target_default_rate 0.0807288 -->
- There are six auxiliary tables: bureau, bureau_balance, previous_application, POS_CASH_balance, installments_payments and credit_card_balance. Each has 1.7 M to 27.3 M rows and joins on `SK_ID_CURR`. <!-- SRC: results/eda/eda_summary_stats.csv rows -->
- Coverage of the auxiliary tables differs between train and test: `bureau_balance` 30.0% vs 86.8%, credit cards 28.3% vs 34.2%. <!-- SRC: h5 coverage.csv -->
- Sensitive fields include gender, age (in days), family status, children, education, occupation, housing and region ratings. There are no names or addresses, and `SK_ID_CURR` is a pseudonymous key.
- The data have no country, currency or calendar date. All time fields are day offsets.
- **Repeat borrowers.** An exact-key check found 588 likely same-borrower pairs (0.38% of rows), with 96% label agreement. Group-aware CV changes AUROC by +0.0022 (p = 0.15). <!-- SRC: audit/checkpoint_c.md: §1 row F1 -->

### Collection process

The rows come from Home Credit's consumer lending. The sampling scheme, period and country are not disclosed. Only accepted applications have labels.

- **TODO:** state any published consent or anonymisation statement. We found none in the repository.

### Preprocessing and known artefacts (C6)

No row is dropped. Features are rebuilt inside each training fold: aggregation, fold-safe target and frequency encoding, and OOF imputation of `EXT_SOURCE_1`. The test set is transformed with the fitted fold encoders.

- **`DAYS_EMPLOYED`=365243.** This value is a placeholder. It appears in 55,374 train rows (18.0%) and 9,274 test rows (19.0%), the same rows as `ORGANIZATION_TYPE`=XNA. The default rate is 5.4% on these rows and 8.7% on the rest. <!-- SRC: results/findings/c6_data_quality_full/audit_artefacts.csv: days_employed_sentinel, organization_type_xna -->
- **`DAYS_LAST_PHONE_CHANGE`=0.** Found in 12.3% of train rows and 11.9% of test rows. <!-- SRC: audit_artefacts.csv phone_change_zero -->
- **Rare and extreme values.** `CODE_GENDER`=XNA appears in 4 rows and unknown family status in 2. Income reaches 117,000,000, against a median of 147,150 and a p99 of 472,500. <!-- SRC: audit_artefacts.csv; c6 summary.json income_quantiles_train -->
- **Duplicates.** No row is a full duplicate (120 columns compared), and no test row duplicates a train row. <!-- SRC: c6 summary.json duplicates -->
- **Overall.** 27.4% of train rows have at least one of these artefacts. <!-- SRC: audit_artefacts.csv any_artefact -->

### External data (option c)

We tested two sets of external features on full data with default LightGBM. The legacy set uses World Bank CPI, ILOSTAT wages by occupation and OECD average wages. The rebuilt set uses ILOSTAT, BLS OEWS and labelled macro scenarios.

- Neither set adds signal. Rebuilt minus internal is +0.00005 AUROC (p = 0.86), and legacy minus internal is +0.00033 (p = 0.21). <!-- SRC: results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json: pairs R-I, L-I -->
- The final model still carries the legacy features (696 inputs, the same as arm L), but they add nothing measurable. <!-- SRC: summary.json arms.L.n_features; src/predict_kaggle_u1.py external_sources="A,B,C" -->
- The data have no country or date field, so external series cannot be aligned per application. No dates were derived from `DAYS_*`.

### Distribution, licence and terms

- **Home Credit data.** Available on Kaggle after accepting the competition rules (https://www.kaggle.com/competitions/home-credit-default-risk/rules). We do not redistribute the raw files, and `data/raw/` is read-only.
  - **TODO:** copy the exact data-use clause from the Kaggle Rules page.
- **External sources.** The ILO, OECD and BLS terms pages are listed in `reports/external_data_audit.md` §2. They could not be verified by script (HTTP 403). <!-- SRC: reports/external_data_audit.md §2 -->
  - **TODO (open question):** confirm these terms in a browser before redistributing any external file.

### Maintenance

The competition is closed and the data are static. In this project, `data/processed/folds.csv` and every `results/runs/` directory (with its `run_meta.json`) stay unchanged after the report freeze.
