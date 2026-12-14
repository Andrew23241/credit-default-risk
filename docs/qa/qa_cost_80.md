# Q7 - Defaulters caught at 80% approval, and asymmetric costs

## 1. Question (verbatim)

> Q7：第 5 頁說風險排序進步一點就能避免可觀的違約損失。以 80% 核准率來看，最終模型比預設 LightGBM 多抓到多少違約？有沒有考慮核准錯人和拒絕錯人的成本不同？

Slide 5 wording (deck.txt, page 5, "High financial risk"): "Even a small gain in risk ranking avoids substantial default losses." That line is motivation; it cites no number. The numbers below are the evidence behind it, and they show the effect is real but moderate: about 1.9% more defaulters caught in relative terms (271 / 13,975), i.e. sensitivity 56.3% -> 57.4% (+1.1 percentage points). Suggested slide 5 rewording: "At 80% approval, +0.006 AUROC = 271 more defaulters rejected (~88 per 100k applicants; 95% CI 62-114)."

## 2. Short answer (slide bullets)

- At 80% approval (the report's definition: each fold's cut-off is the 80th percentile of the other four folds' predicted scores, no labels used), the final U1 bag rejects 14,246 of 24,825 defaulters; default LightGBM rejects 13,975. The difference is **+271 defaulters (95% CI +191 to +350), i.e. +88 per 100,000 applicants (CI 62-114)**, or 1.9% more in relative terms (sensitivity 56.3% -> 57.4%, +1.1 percentage points). U1 is ahead in all 5 folds (+36 to +70 per fold).
- Defaulters that slip through: 10,579 vs 10,850 (-2.5%). Default rate among approved applicants: 4.30% vs 4.41%. Credit **exposure** of approved defaulters falls by 218 M AMT_CREDIT units (CI 166-272 M), about 71 M per 100k applicants. Exposure is not loss: with U8's assumed LGD of 0.45 or 0.75, the illustrative loss saved is 98 M or 164 M.
- For comparison: U1 seed 42 alone gives +256 (CI 173-335), so the 3-seed bag adds about 15. XGBoost gives +59 (CI -23 to +139), which is not significant.
- Asymmetric costs were already in the report (U8, `r_all_metrics.tex`): approving a defaulter loses LGD x AMT_CREDIT, rejecting a good applicant forgoes only margin x AMT_CREDIT. In all four assumed cells (margin 0.05/0.15 x LGD 0.45/0.75), U1 seed 42 earns **+46.9 M to +93.2 M** more cross-fitted profit than default LightGBM, and every bootstrap CI excludes 0 (lowest CI bound +6.9 M). (U8 used U1 seed 42; the bag was not part of U8.)
- Added for this Q&A (computed 2026-12-14, not in the report): let c = cost(approving a defaulter) / cost(rejecting a good applicant). For each of the five values c = 1, 3, 5, 10, 20, U1 has the lower expected cost, both at 80% approval and at the cost-optimal cut-off. All 10 bootstrap CIs exclude 0. Example: c = 10 at the optimum gives -989 cost units per 100k applicants (CI -1,249 to -743).
- What c changes is **the threshold, not the model ranking**. The cost-optimal approval rate falls from 99% (c=1) to 94%, 86%, 73% and 52% (c=3, 5, 10, 20) for U1. At a fixed approval rate, cost = (c+1) x missed defaulters + a constant, so the ranking is the same for every c. On a 1% grid with in-sample pooled cut-offs, U1 misses fewer defaulters at 95 of 100 approval rates; it misses more at 1-3% and 6%, and the two are equal at 100% by construction.
- Because U1 is calibrated (ECE 0.002), the Bayes rule "approve if PD < 1/(1+c)" works directly on its scores: at c=10 it approves 72.7% at cost 0.4827, against an in-sample optimum of 0.4826. On the class-weighted default LightGBM (ECE 0.295), the same rule approves only 5.8% at cost 0.866. That model needs recalibration first; after Platt scaling it approves 71.0% at cost 0.492, so the fair gap at c = 10 is -913 per 100k (calibrated vs calibrated). The raw-score gap (-0.383 per applicant) is an uncalibrated straw man and should not be used as a headline.

## 3. 口頭回答稿（約 120 秒）

謝謝老師的問題。我們用全部 307,511 筆訓練資料的 out-of-fold 預測來算，兩個模型都各自設定 80% 核准率的門檻：門檻是其他四個 fold 預測分數的第 80 百分位，不用任何標籤，也不看被評分的那一折。

在這個條件下，24,825 位違約者中，最終模型拒絕了 14,246 位，預設 LightGBM 拒絕了 13,975 位，所以**多抓到 271 位違約者**，bootstrap 95% 信賴區間是 191 到 350 位。換算成每十萬位申請人，大約多抓 **88 位**，而且五個 fold 每一折都是最終模型比較多。被核准的人裡面，違約率從 4.41% 降到 4.30%，被核准違約者的貸款曝險金額少了大約 2.2 億 AMT_CREDIT 單位。不過要強調，這是曝險，不是實際損失；如果假設違約損失率 LGD 是 0.45 到 0.75，損失大約少 1 億到 1.6 億。所以第 5 頁的說法方向是對的，但量級是相對多抓約 1.9% 的違約者，也就是抓到率從 56.3% 提高到 57.4%，多 1.1 個百分點，不是很戲劇性的改善。

第二個問題，有考慮。報告裡的 U8 利潤分析本身就是不對稱成本：核准一位違約者會損失 LGD 乘以貸款額，拒絕一位好客戶只是少賺 margin 乘以貸款額。在四組假設下，最終模型（U1 seed 42）的交叉驗證利潤都比預設 LightGBM 高 0.47 億到 0.93 億，信賴區間都不含 0。為了這次 Q&A，我們另外用成本比 c 補做了一次分析：把核准一位違約者的成本設成拒絕一位好客戶的 c 倍，c 取 1、3、5、10、20 五個值，每一個值下最終模型的期望成本都比較低，信賴區間都不包含 0。成本比例改變的是**最佳門檻**：c 越大，最佳核准率就越低，從 99% 一路降到約 52%。但它不改變模型的排名，因為在固定核准率下，成本只取決於漏掉多少違約者。另外，最終模型的機率有校準過，所以可以直接用「PD 小於 1/(1+c) 就核准」這個規則；預設 LightGBM 因為用了 class weight，必須先重新校準才能這樣用。

## 4. Evidence

All rows: pooled OOF, n = 307,511, 24,825 defaulters, fixed 5 folds (folds_sha256 3c08cd83...6f14). Output dir R = `results/findings/qa_cost_80/20261214T000000Z/`.

| Claim | Number | Source |
|---|---|---|
| U1 bag: defaulters rejected / approved at crossfit 80% | 14,246 / 10,579 | R/approve80_counts.csv: rule=crossfit80, u1_bag3 (caught_defaulters_rejected, missed_defaulters_approved); matches tables/main_metrics_full.csv: approve80_TP, approve80_FN |
| Default LightGBM: rejected / approved | 13,975 / 10,850 | R/approve80_counts.csv: crossfit80, lgb_default; tables/main_metrics_full.csv: LightGBM (default) approve80_TP/FN |
| U1 seed 42; XGBoost rejected | 14,231; 14,034 | R/approve80_counts.csv: crossfit80, u1_seed42 / xgb |
| Sensitivity at 80% (U1 bag vs default) | 0.574 vs 0.563 | R/approve80_counts.csv: sensitivity; tables/main_metrics_full.csv: approve80_Sensitivity |
| Extra defaulters caught, U1 bag - default | +271 [191, 350] | R/diffs_vs_default_lgbm_bootstrap.csv: crossfit80, u1_bag3, caught_defaulters (point, ci_low, ci_high) |
| Per 100k applicants | +88.1 [62.1, 113.8] | same file: caught_per_100k_applicants |
| Global top-20% version | +274 [195, 344]; +89.1 per 100k [63.4, 111.9] | same file: rule=global80 |
| U1 seed 42 - default | +256 [173, 335] | same file: crossfit80, u1_seed42, caught_defaulters |
| XGBoost - default | +59 [-23, 139] | same file: crossfit80, xgb, caught_defaulters |
| Per-fold difference (U1 bag - default) | +70, +36, +57, +58, +50 | R/approve80_counts_by_fold.csv: caught_minus_default_lgbm |
| Default rate among approved | 4.30% vs 4.41% | R/approve80_counts.csv: default_rate_among_approved (0.043003, 0.044106) |
| Exposure of approved defaulters | 6.408e9 vs 6.626e9 AMT_CREDIT | R/approve80_counts.csv: exposure_approved_defaulters |
| Exposure difference | -218.3 M [-271.6 M, -165.5 M] | R/diffs...csv: crossfit80, u1_bag3, exposure_approved_defaulters |
| Illustrative loss diff, LGD 0.45 / 0.75 (assumed) | -98.2 M / -163.7 M | R/diffs...csv: illustrative_loss_lgd0.45 / 0.75 |
| Illustrative net profit diff (margin, LGD assumed) | +82.6 M (0.05, 0.45) to +148.1 M (0.05, 0.75); all CIs > 0 | R/diffs...csv: net_profit_margin*_lgd* |
| Cost at 80%, c = 1/3/5/10/20, U1 - default per 100k | -180 / -356 / -532 / -973 / -1,854; all CIs < 0 | R/diffs...csv: rule=crossfit80, cost_per_applicant_c* (x 1e5) |
| Cost at cross-fitted optimum, U1 - default per 100k | -42 / -184 / -444 / -989 / -1,320; all CIs < 0 | R/diffs...csv: rule=crossfit_opt_c*, cost_per_applicant_c* |
| Cost-optimal approval rate, U1 (cross-fitted, realised) | 99.0 / 94.2 / 86.2 / 73.0 / 52.4% | R/asymmetric_cost.csv: rule=crossfit_opt, u1_bag3, approval_rate |
| Same, default LightGBM | 99.0 / 94.0 / 86.0 / 71.2 / 49.0% | R/asymmetric_cost.csv: rule=crossfit_opt, lgb_default |
| U1 misses fewer defaulters at fixed approval rate (in-sample pooled cut-offs, 1% grid) | 95 of 100 grid rates (worse at 1, 2, 3, 6%; equal at 100%) | R/summary.json: grid_comparison_u1bag_vs_default_lgbm_missed_defaulters (rates_u1_fewer_missed, rates_equal, rates_u1_more_missed_list) |
| Bayes rule PD < 1/(1+c), c=10, raw scores | U1: 72.7% approved, cost 0.4827; default: 5.8%, cost 0.8658 | R/asymmetric_cost.csv: rule=bayes_raw, c=10 |
| Same after cross-fitted Platt (default LightGBM) | 71.0%, cost 0.4920 | R/asymmetric_cost.csv: rule=bayes_platt, c=10, lgb_default |
| Bayes-rule cost gap at c=10, U1 - default: Platt-calibrated (fair) vs raw (uncalibrated, straw man) | -913 per 100k [-1,168, -670] vs -38,306 per 100k | R/diffs...csv: rule=bayes_platt_c10 / bayes_raw_c10, cost_per_applicant_c10 (x 1e5) |
| Default LightGBM ECE / U1 bag ECE | 0.295 / 0.002 | tables/main_metrics_full.csv: ECE |
| R6 `lightgbm` column = R1 default LightGBM OOF | max abs diff 0.0 | R/summary.json: checks |
| **Report U8 headline** (asymmetric by construction; U1 seed 42 vs default LightGBM, cross-fitted profit-optimal cut-off) | boot_mean_diff +46.9 M [21.5, 72.3] (m 0.05, LGD 0.45); +47.6 M [6.9, 86.7] (0.05, 0.75); +50.0 M [26.4, 72.9] (0.15, 0.45); +93.2 M [50.2, 139.9] (0.15, 0.75); all CIs > 0 | results/runs/20261205T161458Z_u8_profit_curve_full/profit_diffs_bootstrap.csv: model=lightgbm_tuned_u1_all_features, metric=crossfit_profit; cited in report/latex/sections/results/r_all_metrics.tex (U8 paragraph) |
| U8 secondary: profit at 80% approval (same models) | +46.6 M to +144.5 M, CIs > 0 | same file: metric=profit_at_80 |

## 5. Method

- Script: `scripts/qa/qa_cost_80.py` (analysis only, no training). Run: `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m scripts.qa.qa_cost_80 --n-boot 2000` (370 s).
- Inputs:
  - U1 bag `u1_bag3` and `u1_seed42` from `results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv`.
  - Default LightGBM = `lightgbm` column of `results/runs/20261205T065127Z_predict_kaggle/kaggle_oof_predictions.csv`, which is identical to R1 `oof/lightgbm_all_features.csv`, the "LightGBM (default)" row of the metric table.
  - XGBoost = R1 `oof/xgboost_all_features.csv`, the table's XGBoost row.
  - AMT_CREDIT from `data/raw/application_train.csv` (usecols, read-only).
  - The fold column was checked equal to `data/processed/folds.csv` for all inputs.
- **80% approval (main):** `crossfit_approval_thresholds` was imported from `scripts/make_metrics_table.py`. For fold k, the cut-off is the 0.80 quantile of the other four folds' OOF scores (scores only, no labels), and a row is rejected if score >= cut-off. This reproduces the table's approve80 TP/FN exactly. The **global** version instead rejects the round(0.2 n) = 61,502 highest pooled scores.
- **Exposure** is the sum of AMT_CREDIT over approved defaulters; it is not a loss. Illustrative loss and profit use the U8 assumptions in `scripts/findings/u8_profit_curve.py` (margin 0.05 or 0.15 of AMT_CREDIT for approved good applicants; LGD 0.45 or 0.75 for approved defaulters). These are assumptions, not facts about Home Credit.
- **Asymmetric cost:** cost per applicant = (c x approved defaulters + rejected good applicants) / n, in units of one wrongly rejected good applicant, for c in {1, 3, 5, 10, 20}. It is evaluated under four rules:
  1. At the crossfit 80% cut-off.
  2. At a cross-fitted cost-optimal cut-off: for fold k, choose the approval rate on the grid 0.01..1.00 that minimises cost on the other 4 folds, then apply that quantile of their scores to fold k (same as U8 `crossfit_profit`).
  3. At the in-sample oracle minimum (optimistic; descriptive only).
  4. With the Bayes rule PD < 1/(1+c), on raw scores and after cross-fitted Platt scaling (`u8_profit_curve.platt_crossfit`).
- **Uncertainty:** paired row bootstrap, 2,000 reps, seed 42. For rules with cross-fitted thresholds, decisions are held fixed (as in U8/D2). For the global top-20% rule, the cut is recomputed inside each resample.
- Test set and Kaggle leaderboard: not used.

## 6. Caveats / what we did not test

- These are OOF results on the training population, not a deployed portfolio. Kaggle test labels are unavailable, so we cannot count defaulters caught on the test set.
- TARGET means "payment difficulties", not necessarily default with loss. Exposure (AMT_CREDIT) overstates the loss, which depends on LGD, recoveries, timing and funding cost; we have none of these. The LGD and margin values are U8 assumptions.
- The c-ratio analysis was computed for this Q&A (2026-12-14) and is not in the report; the report's asymmetric-cost evidence is U8, which compares U1 seed 42 (not the bag) with default LightGBM.
- c is a free parameter. We did not estimate the true cost ratio. Mapping it to U8 economics gives c ≈ LGD / margin ≈ 3 to 15, but U8 also weights each applicant by loan size, and this analysis counts every applicant equally.
- Bootstrap CIs with fixed decisions ignore threshold-estimation noise. The recomputed global-80% version gives nearly the same CI (+274 [195, 344]).
- Selection effect: in Kaggle data, rejected applicants were never observed, so our "caught" counts only cover the bank's historical approved population.
- We did not train a cost-sensitive model, for example one with sample weights equal to c. In H2, class weights changed AUROC only slightly (`results/findings/h2_full_pooled`). Changing the threshold is the standard way to handle asymmetric costs.

## 7. If asked a follow-up

- **"Is 271 defaulters a lot?"** It is 1.9% more defaulters rejected in relative terms (14,246 vs 13,975; sensitivity +1.1 percentage points), or 88 per 100k applicants, at no extra rejections of good applicants: good applicants rejected fall from 47,540 to 47,259. It is moderate, and it is consistent: all 5 folds and every c point the same way.
- **"Was the asymmetric-cost analysis in your report?"** Yes, as U8 (profit with LGD for approved defaulters vs margin for rejected good applicants; +46.9 M to +93.2 M cross-fitted, all CIs > 0). The c-ratio table was added for this Q&A as a unit-free version of the same idea.
- **"Then why not use c = 10 and approve 73%?"** That choice depends on the business. The cost-optimal rate depends on c, and we report it for each c. 80% was a fixed, reportable operating point, not a profit-optimal one.
- **"Does the default model's class weighting matter here?"** Not for ranking-based cut-offs: at the same approval rate, only the ranking matters. It does matter for probability rules like PD < 1/(1+c). On raw scores, the default model approves only 5.8% at c=10, so it must be recalibrated first.

## 8. Figure

`docs/qa/figs/qa_cost_80_cost_curves.png` shows expected cost per applicant against approval rate for U1 bag (blue) and default LightGBM (orange), at c = 5 and c = 10 (in-sample pooled cut-offs on a 1% grid; the hollow blue ring and the orange dot mark each model's in-sample minimum, labelled with its approval rate; at c = 5 both optima are at 86%; the dashed line is 80%). The bottom panels show the difference (U1 - default) per 100k applicants: below zero at every rate from 7% to 99%, slightly above zero at 1-3% and 6%, and zero at 100% by construction. The difference curve is jagged because it is in-sample on a 1% grid; the cross-fitted numbers in the Evidence table are the ones to quote. Figure regenerated from the saved CSVs (cost_curves_insample.csv) with `make_figure`; numbers unchanged.
