# Q5 - Cash-loan subgroup: calibration and the 80% approval cut-off

Cluster: `qa_cash_subgroup`. Outputs: `results/findings/qa_cash_subgroup/20261214T000000Z/`.
Scripts: `scripts/qa/qa_cash_subgroup.py` (analysis, no training, about 30-50 s) and `scripts/qa/qa_cash_subgroup_fig.py` (figure).

## 1. Question (verbatim)

> Q5: 第 37 頁顯示，Kaggle 測試集的現金貸款占 99.1%，訓練集只有 90.5%，你們估計 AUROC 會因此降低約 0.004。80% 核准門檻和機率校準都是在訓練集的組成上決定的。如果只看現金貸款申請人，ECE 是否仍接近整體的 0.002？用同一個門檻，核准率是否仍接近 80%？

## 2. Short answer (slide bullets)

- **Premise correction:** the -0.004 on slide 37 is **not** caused by the contract mix. It comes from reweighting U1 (seed 42) OOF rows to the test **relational-table coverage** (bureau_balance covers 30.0% of train and 86.8% of test applicants): 0.7899 -> 0.7859. Reweighting to the test **contract** mix (99.1% Cash) changes AUROC by only **-0.0004**, and the sign varies across folds (-0.0012 to +0.0005). The Kaggle private score did not drop: 0.79078 vs CV 0.79056.
- **Calibration, Cash loans only (train OOF, 278,232 rows):** ECE **0.0018** (approx. 95% CI 0.0013-0.003), similar to the overall 0.0020. Because Cash loans are 90.5% of the training rows, this similarity is partly built in. Two numbers say more. (a) Reweighting the train OOF to the test contract mix (99.1% Cash) gives ECE **0.0018**. This is an estimate that assumes P(y | x) is unchanged. (b) Revolving loans have twice the ECE (0.0040, 29,279 rows), and the test set has almost none of them. Cash mean PD is 0.0826 vs an observed default rate of 0.0835; calibration slope 1.01.
- **Same 80% cut-off (PD < 0.119), train OOF:** approves **79.1%** of Cash applicants (78.9-79.4% per fold), 88.8% of Revolving, 80.0% overall. Cash loans default more (8.3% vs 5.5%), so slightly fewer of them pass.
- **Kaggle test (no labels):** the same cut-off approves **81.4%** of test Cash applicants (81.5% of all test rows). Test PDs are lower than train: Cash mean PD 0.0738 on test vs 0.0826 in train OOF.
- **What we cannot say:** test ECE cannot be computed (no test labels). A shift in contract mix alone would give 79.2% approval and a coverage shift alone 78.0%, so the lower test PDs are a within-group shift that the reweighting does not explain. We cannot tell from the data whether test applicants are really lower-risk or whether the model under-predicts on test.

![Q5 figure](figs/qa_cash_subgroup.png)

## 3. 口頭回答稿 (about 110 seconds)

謝謝老師的問題。先澄清一個前提：第 37 頁的 -0.004 並不是現金貸款比例造成的。那兩個 bullet 是分開的兩件事。-0.004 是把訓練集的 OOF 預測，依照各關聯表（bureau、bureau_balance 等）是否有資料的覆蓋率，重新加權成測試集的樣子，主要影響來自 bureau_balance：訓練集只有 30% 的申請人有這張表，測試集有 87%。如果改成只依照合約類型重新加權，也就是現金貸款 99.1%，AUROC 只變動 -0.0004，而且五個 fold 裡正負都有。Kaggle private 分數是 0.79078，和 CV 的 0.79056 幾乎一樣，沒有下降。

第二，在訓練集的 OOF 預測上只看現金貸款，ECE 是 0.0018，和整體的 0.0020 相近；平均預測違約機率 8.26%，實際違約率 8.35%。不過現金貸款本來就占訓練集的 90.5%，所以兩者接近有一部分是必然的。更直接的檢查是：把訓練集 OOF 依照測試集的合約組成，也就是 99.1% 現金貸款，重新加權，ECE 仍然是 0.0018。所以在訓練集的 OOF 預測上，現金貸款的校準仍然成立；但測試集沒有標籤，無法直接驗證。

第三，同一個門檻，也就是預測違約機率小於 0.119，在訓練集現金貸款的核准率是 79.1%，略低於 80%，因為現金貸款本身違約率比較高，8.3% 對 5.5%。在 Kaggle 測試集，同一個門檻核准 81.4% 的現金貸款申請人，因為測試集的預測機率整體比較低。

要誠實說明：測試集沒有標籤，所以我們無法計算測試集的 ECE，也無法判斷這些較低的機率是因為測試集的申請人真的風險較低，還是模型在測試集上低估了風險。如果實務上要維持 80% 核准率，可以直接用新申請人的分數分位數重新設定門檻，這不需要標籤；若要確認校準，則需要等到實際的還款結果。

## 4. Evidence

| Claim | Number | Source |
|---|---|---|
| Contract mix, train vs test | Cash 90.48% vs 99.10%; Revolving 9.52% vs 0.90% | `results/smoke/20261205T055509Z_eda_shift/eda_shift_summary.json:contract_shares` |
| Train default rate by contract | Cash 0.08346, Revolving 0.05478 | same file `:contract_shares.*.train_default_rate`; `results/findings/qa_cash_subgroup/20261214T000000Z/group_metrics.csv:default_rate` |
| Slide 37's -0.004 = coverage reweighting, U1 seed 42 | 0.78988 -> 0.78592, gap -0.003955, ESS 114,498 | `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/summary.json:overall_auroc, joint_reweighted_auroc, joint_gap_vs_overall, joint_effective_sample_size` |
| bureau_balance alone | -0.003188 | same `:single_table_reweighting.bureau_balance.gap_vs_overall` |
| bureau_balance coverage | train 0.29993, test 0.86802 | `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/coverage.csv` |
| Report text: "driven mainly by bureau_balance coverage, not by contract type" | Do NOT cite the pilot's "0.960 with and without contract columns": that drop was a no-op (the encoded pilot matrix has no CONTRACT_TYPE column; see `docs/qa/qa_shift_adversarial.md` caveats). Cite the full-data adversarial AUROC instead: 0.890 with NAME_CONTRACT_TYPE, 0.888 without | `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json: partA_adversarial.variants.V1_app_raw.auroc, V2_no_contract.auroc`; report sentence at `report/latex/sections/07_conclusion.tex` l.184 still needs this fix |
| Reweighting to test contract mix (AUROC change) | bag 0.790563 -> 0.790115 (-0.000448); seed 42 -0.000438 | `results/findings/qa_cash_subgroup/20261214T000000Z/reweighting.csv:weighting=contract_mix, auroc_minus_unweighted` |
| Contract-mix reweighting per fold (bag) | -0.0012 to +0.0005 | `.../reweighting_by_fold.csv` (min/max over folds) |
| Coverage-only and coverage x contract (bag) | -0.004151 and -0.003701 (seed 42: -0.003955, -0.003505) | `.../reweighting.csv:auroc_minus_unweighted` |
| Kaggle private vs CV (descriptive only) | 0.79078 vs 0.79056 | `tables/kaggle_submissions.csv` row "LightGBM tuned U1, 3-seed bag" |
| Overall ECE, bag | 0.001971 [approx. 0.0014, 0.003] (percentile bootstrap, 200 reps; bounds approximate, ECE bootstrap is biased upward) | `.../group_metrics.csv:group=ALL, ece10, ece10_boot_ci_*`; matches `tables/main_metrics_full.csv:ECE` |
| Cash share of training rows | 90.48% (so Cash ECE close to overall ECE is partly mechanical) | `.../group_metrics.csv:group=Cash loans, share_train` |
| Cash ECE | 0.001763 [approx. 0.0013, 0.003] (same bootstrap caveat); fold range 0.0019-0.0035 | `.../group_metrics.csv:group=Cash loans, ece10, ece10_boot_ci_*, ece10_fold_min/max`; matches `results/findings/i8_prior_shift_full/20261206T015334Z/contract_type_calibration.csv:ece_uniform10` |
| Revolving ECE | 0.003951 [approx. 0.002, 0.006]; fold range 0.0030-0.0106 | `.../group_metrics.csv:group=Revolving loans` |
| Cash mean PD vs observed | 0.08261 vs 0.08346 (-0.00085); slope 1.009, intercept 0.030 | `.../group_metrics.csv:mean_pd, default_rate, pd_minus_dr, calib_slope, calib_intercept` |
| Revolving mean PD vs observed | 0.05614 vs 0.05478 (+0.00135); slope 1.075 | same |
| AUROC (DeLong 95% CI) | Cash 0.7901 [0.7871, 0.7930]; Revolving 0.7821 [0.7712, 0.7930]; All 0.7906 [0.7877, 0.7934] | `.../group_metrics.csv:auroc, auroc_ci_low, auroc_ci_high` |
| Brier | Cash 0.06753; Revolving 0.04821; All 0.06569 | `.../group_metrics.csv:brier` |
| Cross-fitted 80% cut-offs | 0.11903-0.11948 (5 folds); global OOF q80 0.11920 | `.../summary.json:thresholds` |
| Train OOF approval at cross-fitted cut-off | All 79.999%, Cash 79.07%, Revolving 88.83% | `.../approval.csv:split=train_oof, rule=crossfit_per_fold` (All matches `tables/main_metrics_full.csv:approve80_FlagRate` 0.20001) |
| Train approval at the global cut-off | Cash 79.07%, Revolving 88.84% | `.../approval.csv:rule=global_oof_q80` |
| Cash approval per fold | 78.86%-79.37% | `.../approval_by_fold.csv` |
| Bad rate among approved / defaulters rejected | Cash 4.36% / 58.7%; All 4.30% / 57.4%; Revolving 3.82% / 38.1% | `.../approval.csv:bad_rate_approved, defaulters_rejected_share` |
| Test approval at the global cut-off | Cash 81.42% (n 48,305); All 81.54% (n 48,744); Revolving 94.3% (n 439) | `.../approval.csv:split=test, rule=global_oof_q80` |
| Test approval over the 5 fold cut-offs | Cash 81.40%-81.51%; All 81.51%-81.62% | `.../approval.csv:rule=min/max_crossfit_fold_threshold` |
| Mean PD, Cash, test vs train OOF | 0.07378 vs 0.08261 (-0.00884); medians 0.0433 vs 0.0478 | `.../train_vs_test_pd.csv:test_mean_pd, train_oof_mean_pd, *_median_pd` |
| Mean PD, all rows, test vs train OOF | 0.07348 vs 0.08009 | same file, group=ALL |
| Approval expected if only the mix shifted (reweighted train OOF) | contract mix 79.16%; coverage 77.99%; coverage x contract 77.92% | `.../reweighting.csv:approval_rate_crossfit` (score u1_bag3) |
| ECE after reweighting train OOF to the test contract mix (estimate, assumes P(y given x) unchanged) | 0.00178 (unweighted 0.00197) | `.../reweighting.csv:score=u1_bag3, weighting=contract_mix, ece10` |
| Test approval of each fold model alone (Cash, at its own cross-fitted cut-off) | 81.28 / 81.86 / 81.17 / 81.56 / 81.39% (vs 81.42% for the 5-model average); per-model test Cash mean PD 0.0729-0.0744 | `.../fold_model_test_approval.csv:rule=crossfit_fold_threshold, group=Cash loans` (from `results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_test_predictions_by_fold.npz:u1_bag3`; fold mean reproduces the csv, max abs diff 1e-16, `.../summary.json:fold_model_mean_vs_csv_max_abs_diff`) |
| D3: coverage reweighting keeps calibration | ECE 0.0020 (unweighted 0.0020; diff CI -0.0007..+0.0017); expected test mean PD 0.0845 vs actual 0.0735 | `results/findings/d3_calibration_shift/20261206T014442Z/d3_overall.csv`, `summary.json:test_check`; `report/latex/sections/results/r_imbalance_calibration.tex` l.94-99 |
| I8: prior shift (simulated by reweighting train OOF to default rates 2, 4, 12, 16%; not an observed shift) | raw ECE 0.035-0.071; after intercept correction 0.0004-0.0045 (base rate 8.07%: 0.0020) | `results/findings/i8_prior_shift_full/20261206T015334Z/prior_shift_calibration.csv:ece_uniform10` |
| Cut-off that approves exactly 80% of test (label-free) | all 0.1120; Cash 0.1125 | `.../alt_thresholds.json:test_q80_all, test_q80_cash` |
| Cash-only cut-off (cross-fitted on train Cash rows) | 0.1236-0.1240; train Cash approval 80.0%, bad rate approved 4.45%; test Cash approval 82.3% | `.../alt_thresholds.json` |

(`...` = `results/findings/qa_cash_subgroup/20261214T000000Z`.)

## 5. Method

- **Model / predictions:** U1 final model (tuned LightGBM, 3-seed bag, column `u1_bag3`), pooled out-of-fold predictions on all 307,511 training rows from the fixed 5-fold split (`data/processed/folds.csv`, sha256 `3c08cd83...b96f14`; fold column checked against it). Seed-42 column used only to reproduce the H5 number. No model was trained or refitted.
- **Contract type:** `NAME_CONTRACT_TYPE` joined by `SK_ID_CURR` from `application_train.csv` / `application_test.csv`.
- **ECE:** `src.metrics.expected_calibration_error`, 10 equal-width bins on [0, 1], weighted by bin share (the report's definition). 95% CI: 200 percentile-bootstrap resamples of rows within each group (seed 20261214). These bounds are approximate: a separate 100-rep run with seed 0 (not saved; an ad-hoc check) gave ALL [0.00128, 0.00283] and Cash [0.00128, 0.00299], so the upper bound moves by about 0.0003 between runs, and an ECE bootstrap is biased upward (resampling noise adds calibration error), so the point estimate sits near the lower end of the interval. Per-fold ECE is also reported; it is larger for small groups because ECE is biased upward when bins hold few rows.
- **AUROC CI:** DeLong standard error (`src.metrics._delong_components`).
- **80% cut-off:** exactly as `scripts/make_metrics_table.py` (`crossfit_approval_thresholds`): for fold k, the 0.80 quantile of the other four folds' OOF PDs; an applicant is approved if PD < cut-off. Also the single global OOF 0.80 quantile (0.11920). The overall approval rate and sensitivity reproduce `tables/main_metrics_full.csv`.
- **Test set:** 48,744 rows, U1 bag test predictions (`kaggle_test_predictions.csv:u1_bag3`), no labels. Only approval rates and PD summaries; cut-off = the global OOF q80 (and the mean/min/max of the five fold cut-offs as a sensitivity check).
- **Reweighting:** importance weights P_test(cell) / P_train(cell) on train OOF rows, with cells = contract type (2 cells), 6 coverage flags (as in H5/D3; `scripts/findings/h5_shift_coverage.py`, imported read-only), and contract x 6 coverage flags. Weighted AUROC (sklearn `sample_weight`), weighted ECE and weighted approval rate.
- **Fold-model check:** each of the five fold models of the bag (`kaggle_test_predictions_by_fold.npz:u1_bag3`, 3 seeds averaged within fold) scored the test set alone. Approval is taken at that fold's cross-fitted cut-off, at the 80% quantile of its own OOF fold, and at the global cut-off. This checks whether averaging 5 models on test (which shrinks the upper tail) causes the 81.4%.
- **Figure:** 10 quantile bins per contract type for the reliability plot (equal-width bins would put most rows in two bins); 95% Wilson intervals.

## 6. Caveats / what we did not test

- **No test ECE.** Kaggle test labels are not available, so test calibration cannot be measured. Every "under shift" number above is either label-free (approval rate, mean PD) or an importance-weighted estimate that assumes P(y | x) is the same in train and test within each cell.
- **The test PD shift is not explained by the mix.** Test mean PD is lower than both mix-only reweightings predict (D3: 0.0735 vs 0.0845 expected), so the test applicants differ from train within contract type and coverage pattern as well. If the test default rate is close to the train rate, the model would be under-predicting on test; if test applicants are really lower risk, it is calibrated. We cannot distinguish these.
- **Kaggle AUROC only checks ranking.** 0.79078 says the ranking transfers; it says nothing about calibration or the approval rate. Used descriptively only, not for model selection.
- **Revolving loans are a small group on test** (439 rows), so the 94.3% approval there is a count, not a stable estimate.
- **The cut-off is a quota, not a risk rule.** The 80% cut-off was defined as a share of the training population. On a riskier or safer population, the same PD cut-off gives a different approval share by design. We did not test a profit-based cut-off by contract type beyond I8's illustrative break-even rule.
- **No time-based validation.** There are no usable dates (DAYS_* columns are relative), so we cannot check calibration drift over time.

## 7. If asked a follow-up

- **"Should you set a separate cut-off for cash loans?"** On train, a Cash-only cross-fitted cut-off (0.124) approves 80.0% of Cash applicants with a bad rate of 4.45% among the approved (vs 4.36% with the shared cut-off). This is a business choice between an approval quota and a risk limit, not a model fix.
- **"How would you keep 80% approval on the test population?"** Recompute the quantile on the new applicants' scores; it needs no labels. The 80% quantile of the test PDs is 0.1120 overall and 0.1125 for Cash, vs 0.1192 from training.
- **"Is the 81.4% test approval caused by averaging the 5 fold models on test?"** No. Each fold model alone approves 81.2-81.9% of test Cash applicants at its own cut-off, vs 81.4% for the average. Its test Cash mean PD is 0.0729-0.0744, also below the train OOF 0.0826 (`fold_model_test_approval.csv`).
- **"How would you correct calibration if the portfolio default rate changes?"** Use a prior-shift (intercept) correction. In I8 we simulated default rates of 2-16% by reweighting the train OOF; this is a simulation, not an observed shift. Raw ECE was 0.035-0.071 and fell to 0.0004-0.0045 after the correction. It needs an estimate of the new default rate, which only observed repayments can give.
