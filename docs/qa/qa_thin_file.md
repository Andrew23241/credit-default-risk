# Q&A cluster qa_thin_file: thin-file / no-history applicants (Q1, Q3, Q9)

All numbers below come from `results/findings/qa_thin_file/20261214T000000Z/` (script `scripts/qa/thin_file.py`, figure `scripts/qa/thin_file_figure.py`). No model was trained for this answer. Everything uses saved out-of-fold (OOF) predictions on the fixed 5 folds.

## 1. Questions (verbatim)

- **Q1**: 你們一開始提到這項研究的動機之一，是希望幫助缺乏完整信用紀錄的人進行信用風險評估，但最後的實驗結果顯示，六張歷史資料表是提升模型表現最重要的因素。想請問，如果針對本身就缺少歷史借貸或還款紀錄的申請者進行評估，你們的方法是否仍然能維持良好的預測表現？有沒有針對這類申請者做過額外的分析？
- **Q3**: 加入六張歷史資料表帶來最大的提升，但你們想服務的對象也包括信用紀錄很少的人。你們會怎麼驗證確定這個提升在歷史紀錄很少的申請人身上也成立?
- **Q9**: 研究動機提到希望解決缺乏信用紀錄（Unbanked）族群的信用風險評估問題，但模型最大的效能提升來自六張歷史關聯表。想請問對於完全缺乏過往信用、貸款及交易紀錄的申請人，模型是否仍具備足夠的違約風險辨識能力?

(Slide references: motivation "Traditional scoring fails for unbanked applicants with thin records" is page 5; the six-table gain "+0.0160" is on pages 8, 12, 15, 34, 38, 39.)

## 2. Short answer (slide bullets)

- **New subgroup analysis (out-of-fold, full training data), U1 AUROC vs 0.791 overall.** It is about the same for thin files, slightly lower without a bureau file, and not worse (wide CI) with no history at all:
  - Thin file (1 to 2 bureau + previous records, n = 30,179): **0.790 (0.781 to 0.798)**.
  - No Credit Bureau file (n = 44,020, 14% of train): **0.783 (0.776 to 0.789)**. This is slightly worse, and the CI lies entirely below 0.791.
  - No record in any of the six tables (2,200 train = 0.72%; 160 test = 0.33%): **0.828 (0.799 to 0.858; 157 defaults)**.
- **Q3: the six-table gain holds for applicants with few records.** For 1 to 2 records it is **+0.0127 (paired DeLong p = 3e-12)**, against +0.0160 for all applicants. It tends to grow with the amount of history (+0.013 at 1 to 2 records up to +0.021 at 21+; the middle bins overlap). With zero records it is +0.0028 (CI -0.0065 to +0.0121, p = 0.56). That is expected, since every table feature is empty for them. The no-bureau group gains the most (+0.0256), because previous Home Credit applications partly replace the missing bureau file.
- **No-history applicants are ranked using the application form plus the external scores.** EXT_SOURCE_2 is present for 99.2% of them, and on its own it gives AUROC 0.725. The mean of the available EXT scores gives 0.751. U1's AUROC is **0.078 higher than that EXT average alone (paired DeLong p = 2e-9)**. EXT_SOURCE_3 is missing for 93.9% of them (19.8% overall).
- **At the report's 80%-approval cut-off:**
  - No history: 86.7% are approved, with a 4.5% default rate among approved (4.3% overall). Only 45% of their defaulters are rejected, against 57% overall.
  - Thin-file and no-bureau applicants: approved at 75.1% and 73.0%. Their base default rate is higher (9.4% and 10.1% vs 8.1%), and their default rate among approved is still higher (4.6% and 5.1%). So the model is not over-penalising them.
  - Calibration, no history: 138 expected vs 157 observed defaults (z = 1.73, p of about 0.08, not significant).
- **Limits.** "No history" here means no history in Home Credit's data, not truly unbanked: 99% still have an external score. Only 16 training applicants have no history and no EXT score at all, with 0 defaults, so we cannot evaluate that group.

## 3. 口頭回答稿 (about 90 seconds)

謝謝老師的問題。我們補做了子群分析，依申請人在六張歷史表中的紀錄筆數分組，用最終模型的 out-of-fold 預測來評估。

先回答準不準。整體 AUROC 是 0.79。紀錄只有一到兩筆的人一樣是 0.79。沒有聯徵紀錄的人有四萬多位，是 0.78，略低一點。完全沒有任何歷史紀錄的人是 0.83，但他們只有 2,200 人，信賴區間很寬，所以我們只能說「不比整體差」。

再回答六張表的提升是否成立。紀錄一到兩筆的人提升 0.013，而且顯著，所以對紀錄很少的人仍然成立。完全沒紀錄的人只有 0.003，不顯著。這是預期的，因為他們的表格特徵全部是空的。這群人主要靠申請表和外部信用分數來判斷。

限制有三點。第一，資料裡的「沒有歷史」不等於真正的 unbanked，99% 的人仍然有外部分數。第二，完全沒有任何資訊的只有 16 人，無法評估。第三，資料只包含被核貸的人。

## 4. Evidence

Directory abbreviation: `QA = results/findings/qa_thin_file/20261214T000000Z`.

| Claim | Number | Source |
|---|---|---|
| No-history applicants, train | n = 2,200 (0.72%), 157 defaults, default rate 7.14% | `QA/groups.csv` group=no_history: n_train, share_train, n_default, default_rate |
| No-history applicants, test | n = 160 (0.33% of 48,744) | `QA/groups.csv` no_history: n_test, share_test |
| U1 AUROC, no history | 0.828 (DeLong 95% CI 0.799 to 0.858); fold mean 0.832, fold SD 0.028 | `QA/groups.csv` no_history: u1_auroc, u1_auroc_ci_low/high, u1_auroc_fold_mean/sd; per fold in `QA/u1_perfold.csv` |
| U1 AUROC, all applicants | 0.7906 (0.7877 to 0.7934) | `QA/groups.csv` all: u1_auroc; matches `tables/main_metrics_full.csv` AUROC 0.790563 |
| U1 AUROC, thin file (1 to 2 records) | 0.790 (0.781 to 0.798), n = 30,179 (9.8% train, 7.9% test), default rate 9.43% | `QA/groups.csv` thin_1_2 |
| U1 AUROC, no Credit Bureau record | 0.783 (0.776 to 0.789), n = 44,020 (14.3% train, 13.2% test), default rate 10.1% | `QA/groups.csv` no_bureau |
| U1 AUROC, no previous Home Credit application | 0.801 (0.788 to 0.815), n = 16,454 (5.4% train, 1.9% test), default rate 5.96% | `QA/groups.csv` no_previous |
| U1 AUROC, full history | 0.790 (0.786 to 0.793), n = 241,783 (78.6% train, 83.1% test) | `QA/groups.csv` full_history |
| PR-AUC, no history | 0.308, which is 4.3 times the base rate | `QA/groups.csv` no_history: u1_pr_auc, u1_pr_auc_over_base_rate |
| ECE, no history vs all | 0.0158 vs 0.0020 | `QA/groups.csv` u1_ece |
| Mean predicted PD vs observed, no history | 0.0628 vs 0.0714; expected 138.1 vs observed 157 defaults, z = 1.73 | `QA/groups.csv` no_history: u1_mean_pd, default_rate, u1_expected_defaults, u1_calib_large_z |
| 80%-approval point, no history | approved 86.7%, default rate among approved 4.51%, 45.2% of defaulters rejected | `QA/groups.csv` no_history: u1_approval_rate_at80, u1_default_rate_among_approved, u1_share_defaulters_rejected |
| 80%-approval point, thin file / no bureau | approved 75.1% / 73.0%; default rate among approved 4.63% / 5.05%; base default rate 9.43% / 10.12%; 63.2% / 63.5% of defaulters rejected | `QA/groups.csv` thin_1_2, no_bureau: u1_approval_rate_at80, u1_default_rate_among_approved, default_rate, u1_share_defaulters_rejected |
| 80%-approval point, all | approved 80.0%, default rate among approved 4.30%, 57.4% of defaulters rejected; cut-off about 0.119 per fold | `QA/groups.csv` all; `QA/summary.json` approve80_thresholds_by_fold |
| Six-table gain, all (reproduces slides) | E1 minus E0 = +0.0160 (CI 0.0146 to 0.0173) | `QA/deltas.csv` group=all, comparison=E1_minus_E0_six_tables; `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` E1 delta_AUROC |
| Six-table gain, no history | +0.0028 (CI -0.0065 to +0.0121), p = 0.56 | `QA/deltas.csv` no_history, E1_minus_E0_six_tables |
| Six-table gain, no bureau and no previous application (n = 2,470) | -0.0005, p = 0.92 | `QA/deltas.csv` no_bureau_no_prev |
| Tables + temporal + missing indicators, no history | E3 minus E0 = +0.0003, p = 0.95 | `QA/deltas.csv` no_history, E3_minus_E0_tables_temporal_missing |
| Six-table gain by number of records (bins 1-2 / 3-5 / 6-10 / 11-20 / 21+) | +0.0127 / +0.0156 / +0.0156 / +0.0173 / +0.0213 (all p < 1e-11). CIs: 1-2 is 0.0091 to 0.0162, 21+ is 0.0162 to 0.0264 (they just touch); all the other CIs overlap. No trend test was run. | `QA/deltas.csv` bin_*, E1_minus_E0_six_tables |
| Six-table gain, thin file / no bureau / no previous application | +0.0127 (p = 2.9e-12) / +0.0256 (p = 2.9e-39) / +0.0095 (p = 1.2e-4) | `QA/deltas.csv` |
| U1 vs default LightGBM (R6), no history | +0.0066 (CI 0.00005 to 0.0131), p = 0.048 | `QA/deltas.csv` no_history, U1bag_minus_defaultLGBM_R6 |
| U1 vs E0 (no tables), no history | +0.0087, p = 0.11 | `QA/deltas.csv` no_history, U1bag_minus_E0 |
| EXT_SOURCE_2 alone, no history | coverage 99.2%, AUROC 0.725 (0.686 to 0.764) | `QA/univariate.csv` group=no_history, feature=EXT_SOURCE_2 |
| EXT_SOURCE_1 alone, no history | coverage 40.2% (885 rows), AUROC 0.830 (0.769 to 0.892) | `QA/univariate.csv` no_history, EXT_SOURCE_1 |
| Mean of available EXT scores, no history | AUROC 0.751; U1 on the same 2,184 rows 0.829; difference +0.078 (CI 0.052 to 0.104), p = 2.3e-9 | `QA/univariate.csv` EXT_mean_available; `QA/deltas.csv` U1bag_minus_EXTmean_only |
| Age alone, no history | AUROC 0.579 (0.532 to 0.625) | `QA/univariate.csv` AGE (=-DAYS_BIRTH) |
| EXT_SOURCE_3 missing | 93.9% no history, 96.9% no bureau, 19.8% all | `QA/groups.csv` miss_EXT_SOURCE_3_train |
| All three EXT missing, no history | 16 rows, 0 defaults | `QA/groups.csv` n_all_EXT_missing_train, n_default_all_EXT_missing_train |
| Test predicted PD, no history | mean 0.084; 26.9% above the OOF 80% cut-off (all test: 0.074, 18.5%) | `QA/groups.csv` test_mean_pd_u1, test_share_above_oof80_cutoff |
| Fixed folds used | sha256 3c08cd83...b96f14 | `QA/summary.json` folds_sha256 |

## 5. Method

- **Groups.** Defined from SK_ID_CURR presence and counts only (no labels), for train (307,511) and test (48,744):
  - no_bureau: no row in bureau.csv.
  - no_previous: no row in previous_application.csv.
  - no_history: no row in any of bureau, bureau_balance (linked through bureau.SK_ID_BUREAU), previous_application, POS_CASH_balance, installments_payments or credit_card_balance.
  - thin_1_2: 1 to 2 rows in total across bureau and previous_application.
  - full_history: at least one bureau row and at least one previous application, and at least 3 rows in total.
  - Mutually exclusive bins of that total: 0 / 1-2 / 3-5 / 6-10 / 11-20 / 21+.
  - Note on overlap: 2,470 applicants have no bureau row and no previous application, but 270 of them still have POS, installment or card rows, so no_history has 2,200 (`QA/summary.json` group_overlaps_train).
- **Model scored.** U1 = tuned LightGBM, 3-seed bag. We used the pooled OOF column `u1_bag3` from `results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv`, and checked that its fold labels equal `data/processed/folds.csv`.
- **Metrics inside each group.**
  - AUROC with a 95% CI from the DeLong variance (`src.metrics._delong_components`, normal approximation; no bootstrap).
  - Per-fold AUROC mean and SD.
  - PR-AUC (average precision) and ECE (10 equal-width bins, `src.metrics.expected_calibration_error`, the same definition as the report).
  - Mean PD, expected vs observed defaults, with z = (observed - sum p) / sqrt(sum p(1-p)).
- **Operating point.** The same definition as `scripts/make_metrics_table.py`: for fold k, the cut-off is the 80% quantile of the other four folds' OOF scores over ALL applicants, and an applicant is rejected if p >= cut-off. We then read approval rate and default rate among approved inside each group. This reproduces approve80_FlagRate 0.200009 in `tables/main_metrics_full.csv`.
- **Q3 test.** We used the full-data ablation OOF (`results/runs/20261205T065127Z_ablation_e0_e9/oof/ablation_e0.csv`, `ablation_e1.csv`, `ablation_e3.csv`), with the default 300-tree LightGBM learner and the same folds. We ran a paired DeLong test (`src.metrics.delong_test`) of E1 vs E0 on the identical rows of each group.
  - E0 = application + external features.
  - E1 = E0 + six-table aggregates.
  - E3 additionally has temporal windows and missing indicators.
  - We also compared U1 vs the default LightGBM (`results/runs/20261205T065127Z_predict_kaggle/kaggle_oof_predictions.csv:lightgbm`) and U1 vs E0.
- **What predicts default without history.** Univariate AUROC of EXT_SOURCE_1/2/3, of the mean of the available EXT scores, and of age (DAYS_BIRTH used only as a rank, not as a date). The sign was fixed in advance: a higher score or older age means lower risk. We also ran a paired DeLong test of U1 vs the EXT mean on the rows where the EXT mean exists.
- **Test set.** Group sizes, EXT missingness and U1 test PD only. There are no labels, and the Kaggle leaderboard was not used.
- **Runtime.** 140.6 s (`QA/summary.json` seconds).

## 6. Caveats / what we did not test

- **"No history in Home Credit's data" is not the same as unbanked.** 99.2% of no-history applicants still have EXT_SOURCE_2, an external score of undisclosed origin. Truly zero-information applicants (no history and no EXT score) number 16 in train, with 0 defaults, so we cannot evaluate them.
- **Selection.** TARGET exists only for loans that were granted. Applicants Home Credit rejected, which may include many thin-file people, are not in the data. We did not do reject inference for this question.
- **Small group, wide CI.** No history has 157 defaults, and its CI is about ±0.03. Its fold SD is 0.028, against 0.004 overall. We claim "not worse than overall", not "better than overall".
- **Within-group AUROC is not directly comparable with the overall AUROC.** It measures ranking inside the group only, and its value depends on the group's case mix.
- **Calibration.** In the no-history group, 19 more defaults were observed than predicted (z = 1.73, two-sided p of about 0.08). That is not significant, but the direction is under-prediction. The binned ECE (0.016 vs 0.002 overall) is not a fair comparison: on 2,200 rows in 10 bins it is inflated by sampling noise, so the calibration-in-the-large test is the statistic to quote.
- **Bin trend.** The six-table gain by number of records was not tested for trend. Even the extreme bins only just touch: the upper CI bound for 1-2 records and the lower bound for 21+ are both 0.0162. The bins also differ in base rate and case mix, so "tends to grow" is as far as we can go.
- **Multiple comparisons.** We ran many groups and comparisons with no multiplicity correction. The U1 vs default LightGBM result in the no-history group (p = 0.048) should be treated as borderline.
- **Not tested.** We did not build a separate model for thin-file applicants, did not reweight training toward them, and did not measure which application fields (beyond EXT and age) matter most for them, for example with permutation importance inside the group.

## 7. If asked a follow-up

- **"Why is AUROC higher for no-history applicants?"** It is a small group (157 defaults) with a wide CI (0.799 to 0.858). Within it, EXT_SOURCE_1 alone already reaches 0.83 on the 40% who have it. We only claim the model is not worse for them.
- **"Would a separate thin-file model help?"** We did not test that. With 2,200 rows and 157 defaults a separate model would have very little data. The global model already uses the same application and EXT features, and U1 beats the no-table E0 model by only +0.0087 (p = 0.11) in this group.
- **"Are thin-file applicants treated unfairly at the threshold?"** The approval rate is lower for thin-file and no-bureau applicants (75.1% and 73.0% vs 80.0%). Their base default rate is higher (9.4% and 10.1% vs 8.1%), and even after the cut-off their default rate among approved is still higher (4.6% and 5.1% vs 4.3%), so the model is not over-penalising them. No-history applicants are approved more (86.7%), but the model catches fewer of their defaulters (45% vs 57%) and under-predicts their PD slightly (0.063 vs 0.071, not significant).
- **"Why are applicants without a bureau file ranked worse?"** Their AUROC is 0.783 (CI 0.776 to 0.789), and EXT_SOURCE_3 is missing for 97% of them. They also gain the most from the six tables (+0.0256), because previous Home Credit applications partly replace the bureau file.
- **"How common are they in the test set?"** Only 0.33% (160 applicants), against 0.72% in train. Test applicants have more previous-application coverage (98.1% vs 94.6%, `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/coverage.csv`).

## 8. Figure

![AUROC by history group and six-table gain](figs/qa_thin_file_auroc.png)

`docs/qa/figs/qa_thin_file_auroc.png`:
- **Left:** U1 AUROC with DeLong 95% CI per history group, annotated with n and the number of defaults.
- **Right:** paired E1 minus E0 AUROC gain per group. Zero is inside the CI only for the no-history group.
- **Title:** "Thin files are ranked about as well as average, no-bureau applicants slightly worse, no-history not worse (wide CI); the six-table gain needs at least one record".
