# Q6 - Why does SMOTE lose AUROC but keep ECE low? (cluster qa_smote)

## 1. Question (verbatim)

> 你們在第 35 頁發現，Class Weighting、Undersampling 和 Oversampling 都會讓 Calibration 明顯變差，但 AUROC 幾乎沒有改變。不過 SMOTE 的結果剛好相反，ECE 沒有明顯惡化，但 AUROC 卻下降了約 0.0155。想請問你們是否有進一步分析造成這種差異的原因？例如，這是否與 SMOTE 產生合成樣本的方式，或是它的訓練資料設定不同(有 40k-row cap)有關？

## 2. Short answer (slide bullets)

- **The -0.0155 is the 40k-row cap, not SMOTE.** New control on full data (5 folds, same pipeline): no resampling on the *same* 40k rows already loses **-0.0182** AUROC vs the full fold (fixed-effect DeLong, 95% CI [-0.0196, -0.0169]). SMOTE on those 40k rows is **+0.0028** vs no SMOTE ([+0.0016, +0.0040]; positive in 5/5 folds but significant in only 1/5, and gone at 120k), so read it as "SMOTE does not hurt", not "SMOTE helps".
- **Breakdown:** using 40k instead of 246k rows costs -0.0169; median imputation costs -0.0013 more (significant in only 1 of 5 folds); SMOTE then gives back +0.0028. Net -0.0154 (the components add up); the direct re-run (SMOTE 40k vs none on the full fold) reproduces H2's -0.0155 exactly.
- **At 120k rows SMOTE changes nothing:** -0.0002 vs no resampling (p = 0.73). AUROC rises with the number of real rows (0.766 → 0.778 → 0.784; the 40k/120k points are median-imputed, the 246k point is NaN-native, and imputation costs only ~0.001), and the SMOTE points lie on the no-resampling curve (figure).
- **Why ECE stays low (0.0046):** the model isolates the synthetic rows. A tree classifier separates synthetic positives from real positives with AUROC 1.000. One obvious signal: every synthetic row has values that never occur in real data (a median of 69 two-valued flag/one-hot columns per synthetic row take an in-between value, and every row has a non-integer count). We did not test which signal the trees actually use. In-sample, synthetic rows get PD 0.996 and real rows 0.084 (observed 0.081). So most of the 1:1 prior is absorbed by the synthetic rows: real applicants' mean validation PD moves only from 0.074 (no resampling, same 40k) to 0.081, versus 0.29 for class weights on the same 40k rows and 0.37 for class weights / ROS on the full fold (H2).
- **Class weights on the same 40k rows** behave the way they did in H2: ECE 0.209, mean PD 0.290, AUROC -0.0030. So the slide-35 SMOTE row has two separate causes: the AUROC loss comes from the 40k cap (fewer real rows), and the low ECE comes from the trees isolating synthetic rows. Neither is SMOTE improving calibration.

## 3. 口頭回答稿 (約 90 秒)

謝謝老師的問題，這正是我們在 final 前補做的實驗。H2 裡 SMOTE 跟其他方法有兩個差別：一是只用 4 萬筆訓練資料，二是缺失值先用中位數補齊，所以 -0.0155 有可能不是 SMOTE 本身造成的。我們用完全相同的 4 萬筆、相同的中位數補值、相同的 LightGBM 設定，在全資料五折上做了對照組。結果是：不做任何 resampling，只把訓練資料縮到 4 萬筆，AUROC 就已經下降 0.0182；其中縮小資料量的影響是 0.0169，中位數補值大約 0.0013。在同樣的 4 萬筆上加入 SMOTE，AUROC 反而高了 0.0028，不過五折中只有一折顯著，12 萬筆時就消失了：SMOTE 跟不做 resampling 只差 -0.0002，p 值 0.73。所以我們的結論是 SMOTE 本身「不傷害」，而不是「有幫助」；這 0.0155 的損失是資料量造成的，不是 SMOTE 本身。

那為什麼 SMOTE 的 ECE 沒有變差？SMOTE 在兩個違約樣本之間做線性內插，產生的合成樣本可以被樹模型完全分辨出來：區分真假樣本的分類器 AUROC 是 1.0。一個明顯的線索是合成樣本會出現真實資料不可能有的值，例如我們有數百個只有兩種取值的旗標欄位，每筆合成樣本的中位數是 69 個欄位變成介於兩者之間的值，計數欄位也出現小數；不過模型實際用的是哪個訊號，我們沒有測試。訓練時合成樣本的預測 PD 是 0.996，真實樣本只有 0.084，跟實際違約率 0.081 很接近。也就是說，1:1 的平衡大多被模型「隔離」在假樣本上：真實申請人的平均預測機率只從 0.074（同樣 4 萬筆、不做 resampling）小幅升到 0.081，而 class weight 是 0.29，所以 calibration 看起來沒有變差。這並不代表 SMOTE 有校準效果。總結來說，第 35 頁 SMOTE 這一列有兩個不同的原因：AUROC 下降來自 4 萬筆的上限，ECE 低則來自合成樣本被模型隔離。

## 4. Evidence

All new numbers come from `results/findings/qa_smote_control/20261214T000000Z/` (abbreviated **QA/** below). Deltas are AUROC(arm A) - AUROC(arm B), combined across the 5 folds with an approximate inverse-variance fixed-effect method (same method as H2).

| Claim | Number | Source path (:column/key) |
|---|---|---|
| H2 SMOTE vs none (original) | -0.01549 [-0.01679, -0.01418], significant in 5/5 folds | results/findings/h2_full_pooled/h2_pooled_delong.csv: smote approx_fixed_effect_delta / _ci_low / _ci_high |
| Control reproduces H2 exactly | fold-mean AUROC smote_cap40k 0.768703, none_full 0.784204 (H2: 0.768703, 0.784204); fold-1 delta -0.014464 in both | QA/pooled_arms.csv: auroc_mean; h2_pooled_arms.csv: auroc_mean; QA/per_fold_delong.csv fold 1 h2_smote40k_vs_none_full; h2_per_fold_long.csv fold 1 smote delong_delta_vs_none |
| Same 40k rows, imputed, no resampling, vs full fold | -0.01821 [-0.01955, -0.01686], p = 1.5e-154, significant in 5/5 folds | QA/pooled_delong.csv: size_plus_imputation_40k_vs_full approx_fixed_effect_* , n_folds_sig_neg |
| Size only (40k vs 246k, both NaN-native) | -0.01686 [-0.01819, -0.01553] | QA/pooled_delong.csv: size_only_nan_40k_vs_full |
| Imputation only (at 40k) | -0.00133 [-0.00238, -0.00027], p = 0.014, significant in 1/5 folds | QA/pooled_delong.csv: imputation_only_at_40k |
| SMOTE itself at 40k | +0.00280 [+0.00157, +0.00404], p = 9.0e-6; positive in 5/5 folds, significant in 1/5 (fold 3, +0.0067) | QA/pooled_delong.csv: smote_itself_at_40k; QA/per_fold_delong.csv |
| SMOTE itself at 120k | -0.00016 [-0.00110, +0.00077], p = 0.73; positive in 1/5 folds (fold 3, +0.0029, p = 0.007), negative in 4/5 | QA/pooled_delong.csv: smote_itself_at_120k |
| AUROC vs real training rows (no resampling) | 0.7659 (40k), 0.7782 (120k), 0.7842 (246k) | QA/pooled_arms.csv: auroc_mean none_cap40k / none_cap120k / none_full |
| AUROC with SMOTE | 0.7687 (40k), 0.7780 (120k) | QA/pooled_arms.csv: auroc_mean smote_cap40k / smote_cap120k |
| Independent check: learning curve (default class-weighted LightGBM) | pooled AUROC 0.7520 at 24,601 rows, 0.7693 at 61,502, 0.7844 at 246,009 | results/runs/20261206T121253Z_b_learning_curve/pooled_metrics.csv: AUROC, model lgbm |
| ECE / mean PD (observed rate 0.0807) | none_full 0.0025 / 0.0803; none_cap40k 0.0106 / 0.0738; smote_cap40k 0.0046 / 0.0813; smote_cap120k 0.0036 / 0.0834 | QA/pooled_arms.csv: ece10_mean, mean_pred_mean |
| Brier | none_full 0.0661; none_cap40k 0.0676; smote_cap40k 0.0674 | QA/pooled_arms.csv: brier_mean |
| Class weight on the same 40k rows | ECE 0.2091, mean PD 0.2899, AUROC -0.00303 [-0.00430, -0.00175] vs none_cap40k | QA/pooled_arms.csv: class_weight_cap40k; QA/pooled_delong.csv: class_weight_at_40k |
| SMOTE training set (per fold) | 40,000 real rows (3,229 positives) + 33,542 synthetic positives = 73,542 rows | QA/summary.json: smote_diagnostics_fold_mean.smote_cap40k n_real, n_real_pos, n_synthetic; train_rows_per_arm_fold1 |
| Model separates synthetic from real rows | in-sample mean PD: synthetic 0.9956, real rows 0.0845 (real observed 0.0807), real positives 0.333, real negatives 0.063 | QA/summary.json: smote_diagnostics_fold_mean.smote_cap40k insample_mean_pd_* |
| Synthetic vs real positives are perfectly separable | adversarial 3-fold AUROC 0.9999997 (fold-mean) | QA/summary.json: ...adversarial_auroc_synthetic_vs_real_pos_3fold |
| Synthetic rows fall off the data grid (co-occurs with separability; causal role not tested) | 377 columns with at most 2 distinct values among the 40k real rows (flags / one-hot; includes columns constant in the subsample); 99.996% of synthetic rows have at least one such column with a value not seen in real rows; median (not mean) 69 such columns per row; 100% have a non-integer value in an integer-valued column | QA/summary.json: ...n_binary_columns (definition: scripts/qa/qa_smote_control.py, `nun <= 2`), share_synthetic_rows_offgrid_binary, median_offgrid_binary_cols_per_synthetic_row, share_synthetic_rows_offgrid_integer |
| Real-applicant mean PD, class weight / ROS on the full fold (H2) | class_weight 0.3747, ros 0.3729 | results/findings/h2_full_pooled/h2_pooled_arms.csv: mean_pred_mean |
| SMOTE neighbour search is dominated by a few columns (no scaling) | largest-variance column carries 65% of squared Euclidean distance, top 5 carry 90% (fold 1 top: bureau_debt, AMT_CREDIT, ...) | QA/summary.json: ...share_sq_distance_top1_column, share_sq_distance_top5_columns, top5_variance_columns_fold1 |
| Missingness of the E2 matrix (training folds) | 696 columns; 40.0% have any NaN; 13.4% are ≥50% NaN; 7.9% are ≥60% NaN; 13.0% of cells NaN | QA/summary.json: missing_structure_train_fold_mean |

Figure: `docs/qa/figs/qa_smote_auroc_vs_size.png` (from QA/pooled_arms.csv).

## 5. Method

- **Script:** `scripts/qa/qa_smote_control.py`. It imports `impute_median`, `resample`, `metrics` and `ece` (through `metrics`) from `scripts/findings/h2_imbalance_calibration.py`, `pool_delong` from `scripts/findings/h2_pool_folds.py`, `baseline_lgbm` and `encoded_fold` from `scripts/pilots/common.py`, and `delong_test` from `src/metrics.py`. None of these files was edited.
- **Data:** full `application_train` (307,511 rows), the fixed 5 folds in `data/processed/folds.csv` (sha256 `3c08cd83...b96f14`, the same as H2), and the cached E2 encoder matrices used by H2 (696 columns; the encoder was fitted on outer-training rows only). Only `SK_ID_CURR` and `TARGET` were read from the raw CSV, to rebuild `y` and the splits in the same row order.
- **Learner:** default LightGBM (300 trees, learning rate 0.05, 31 leaves, subsample/colsample 0.8), seed 42, `n_jobs` = 4. `class_weight` is None except in the class-weight arm.
- **Arms (each fold):**
  - `none_full`: full training fold, native NaN handling (= H2 "none").
  - `none_cap40k_nan`: the same 40,000-row stratified subsample H2's SMOTE used (`train_test_split(..., train_size=40000, stratify=y, random_state=42)`), native NaN handling.
  - `none_cap40k`: the same subsample, median-imputed with the full training fold's medians (as in H2).
  - `class_weight_cap40k`: as `none_cap40k`, with balanced class weights.
  - `smote_cap40k`: H2's SMOTE arm re-run (impute → 40k subsample → SMOTE 1:1, k = 5).
  - `none_cap120k` and `smote_cap120k`: the same two arms with a 120,000-row subsample.
- **Validation fold:** untouched. Medians, subsamples, SMOTE neighbours and models used training rows only.
- **Metrics:** per fold, on that fold's validation rows: AUROC, PR-AUC, Brier, ECE (10 equal-width bins), mean PD, and PD quantiles.
- **Comparisons:** paired DeLong tests per fold, combined with H2's fixed-effect method (standard error from each fold's 95% CI). Pooled-OOF DeLong is also stored (`pooled_oof_delta` column); it agrees to within 0.0001.
- **SMOTE diagnostics (training fold only):**
  - In-sample PD on real vs synthetic rows. imblearn returns the original rows first; the script checks that they are identical to the input.
  - 3-fold CV LightGBM classifier of real positives vs synthetic rows.
  - Off-grid values: synthetic values that never occur among the real rows in binary columns, or non-integer values in integer-valued columns.
  - Variance share of the largest columns, as a proxy for which columns drive SMOTE's unscaled Euclidean kNN.
- **Sample size:** n = 307,511 validation rows (5 × ~61.5k). Training rows per fold: 246,008-246,009.
- **Runtime:** 1,758 s for all 5 folds (QA/summary.json: seconds_total_folds).
- **Command:** `.venv/Scripts/python.exe -m scripts.qa.qa_smote_control --folds 1 2 3 4 5 --n-jobs 4`, then `--pool-only`. Logs are run_fold1.log, run_fold2_5.log and run_pool.log in QA/.

## 6. Caveats / what we did not test

- **One subsample per fold (seed 42) for each cap.** We did not measure how much results vary from one subsample to another. The SMOTE +0.0028 at 40k is positive in all 5 folds but significant in only one, and it disappears at 120k. Treat it as "SMOTE does not hurt" rather than "SMOTE helps".
- **Default LightGBM, not the tuned U1 model.** We did not rerun SMOTE on U1.
- **Only plain SMOTE (k = 5, unscaled features, median-imputed) was tested.** We did not test SMOTENC (the team member's Stage-2 run, reported in the H2 pilot directory and not re-run by us, shows −0.0283 vs their plain LightGBM, also with a 40k cap; `results/smoke/20261205T115542Z_pilot_h2_imbalance_calibration/h2_teammate_stage2_deltas.csv` row 12), Borderline-SMOTE, ADASYN, SMOTE on standardised features, or rounding binary/integer columns after SMOTE. Because no rounded-SMOTE arm was run, we do not know which signal makes synthetic rows separable (off-grid flags, non-integer counts, or off-manifold continuous values); we only show they co-occur. The shortcut is likely specific to this feature space (377 of 696 columns have at most two distinct values in the 40k subsample).
- **SMOTE on the full 246k rows was not run.** The 120k arm already shows no effect, and the full run would exceed the per-job budget.
- **The question's premise is half right.** SMOTE's ECE (0.0046) is about twice the full-data none arm (0.0025), but it is *better* than no resampling on the same 40k rows (0.0106, which under-predicts: mean PD 0.074). The low ECE is not evidence that SMOTE calibrates. It is a side effect of the model isolating the synthetic rows.
- **Correction to an earlier internal note:** it is not true that ~60% of columns are missing-heavy. Only 13.4% of the 696 E2 columns are ≥50% NaN (40% have any NaN). Median imputation matters little here (−0.0013).
- **H2 report text** (`report/latex/sections/06_results.tex` line 629: "we did not investigate the cause") can now cite this control.

## 7. If asked a follow-up

- **"So should you use SMOTE?"** No. At equal real data it gives no reliable gain (+0.0028 at 40k, −0.0002 at 120k). It also nearly doubles the training rows (73,542 vs 40,000). Our final U1 model uses no resampling and is calibrated without post-processing (learning-curve run: U1 pooled ECE 0.0016 at full size, `results/runs/20261206T121253Z_b_learning_curve/pooled_metrics.csv`: ECE, model u1, fraction 1.0).
- **"Why did SMOTE not inflate the mean PD like ROS did?"** ROS copies real positives, so the model cannot tell copies from originals: the training prior becomes 1:1 and the validation mean PD rises to 0.373 (H2 ROS) against an observed 0.081. SMOTE positives are separable from real rows (adversarial AUROC 1.000). The trees give them PD 0.996, and real applicants stay close to the real base rate (in-sample 0.0845 vs observed 0.0807; validation mean PD 0.081).
- **"Is the cap the team's fault or a necessity?"** It was an engineering cap to keep SMOTE's kNN cheap. The control shows the cap alone explains the full loss, so the slide-35 SMOTE row should be read as "SMOTE at 40k rows", not compared directly with the 246k-row arms.

## 8. Figure

![SMOTE AUROC vs training size](figs/qa_smote_auroc_vs_size.png)

`docs/qa/figs/qa_smote_auroc_vs_size.png` shows fold-mean AUROC ± SD against real training rows, for no resampling and for SMOTE 1:1 (script `scripts/qa/qa_smote_figure.py`). The x-axis is log-scaled. The 40k/120k points are median-imputed and the 246k point is NaN-native; the hollow marker (none_cap40k_nan, AUROC 0.7672) shows that the 40k point barely moves without imputation.
