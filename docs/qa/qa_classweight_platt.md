# Q&A cluster: qa_classweight_platt (Questions 4 and 8)

## 1. Questions (verbatim)

**Q4.** 你們將「Class weight 雖維持相近 AUROC，但會嚴重破壞校準度（ECE 從 0.0025 變成0.2939）」列為核心貢獻，並據此在最終模型 U1 中捨棄類別權重。但觀察 35 頁表格的 ECE after Platt：使用 Class weight 搭配 Platt scaling 後，不僅保留了比 None 高一點點的 AUROC，ECE 更直接修復至 0.0022，甚至優於完全不做權重處理的 None。請問你們有進一步測試「調參後的 U1 + Class weight + Platt scaling」的組合，而不是直接捨棄 Class weight 嗎？

**Q8.** 實驗顯示，加入 Class Weight 後，AUROC 略有提升，但 ECE 明顯惡化。然而，經過 Platt Scaling 後，ECE 又能降至 0.0022。為什麼最終選擇不使用 Class Weight？

## 2. Short answer (slide bullets)

- **Direct answer to Q4: not before the final model.** U1 was tuned without class weights, and the tuning never searched over weights. For this Q&A we ran the requested combination as a **pilot** (20% sample, 5 folds, seed 42). The full-data run has not been done yet.
- **Slide 35 mixes two models.** The AUROC column (0.7852 class weight vs 0.7842 none) comes from the full refit. "ECE after Platt" comes from a **refit on 80%** of the training fold, with Platt fitted on the other 20%. On that 80% refit the +0.0009 **does not replicate**: 0.7829 vs 0.7830, with class weight higher in only 2 of 5 folds.
- **Class weight + Platt vs no weights (H2, full data, 5 folds).** It does lower ECE in 5/5 folds, but only by 0.0003 in absolute terms (0.0022 vs 0.0025). Brier is a proper score that covers both calibration and sharpness, and it is **worse in 5/5 folds** (0.06627 vs 0.06611, paired p = 0.01). AUROC is lower in 5/5 folds (0.7829 vs 0.7842). Even against no weights + Platt on the same 80% refit, class weight + Platt has the higher Brier in 5/5 folds.
- **Pilot on tuned U1:**
  - U1 + class weight + Platt: pooled OOF AUROC **0.7700**, ECE **0.0028**, Brier **0.06736**.
  - Plain U1: AUROC **0.7708**, ECE **0.0022**, Brier **0.06726**.
  - There is **no consistent gain**. Pooled AUROC is -0.0008 (DeLong p = 0.31), pooled Brier +0.0001 and pooled ECE +0.0006. All of these are within pilot noise, and the fold-level ECE differences change sign.
  - The 95% CI upper bound on the AUROC delta is +0.0007, which is below the +0.0009 seen on the default learner.
- **Why we dropped class weights.** On the default learner the AUROC gain is tiny (+0.0009; approximate fixed-effect p = 0.006, but significant in only 2/5 folds, and paired t over folds p = 0.08). It does not reappear on the 80% refit or on tuned U1 (pilot). Weighting and then recalibrating needs a second fitted model (the calibrator), data held out to fit it, and one more component to monitor, only to undo a distortion we introduced, and it brings no measured benefit.
- **U1 without weights is already calibrated:** pooled OOF ECE 0.0016 (seed 42) and 0.0020 (3-seed bag), Brier 0.0657. The full-data confirmation script is ready (about 4 to 6 h); see Section 5.

## 3. 口頭回答稿 (about 100 seconds)

> 謝謝老師的問題。先直接回答：在定案 U1 之前，我們沒有測過「調參後的 U1 加 class weight 加 Platt」，U1 的調參本來就不含類別權重。收到這題之後，我們補做了一個 pilot 實驗，用 20% 的樣本跑五折；完整資料版本尚未跑完。
>
> 先澄清第 35 頁的表格：表上的 AUROC 是用完整訓練折訓練的模型；而「ECE after Platt」那一欄，是為了不碰驗證折，另外用訓練折的 80% 重新訓練、再用剩下 20% 擬合 Platt 的模型。在這個 80% 的重新訓練上，那 +0.0009 並沒有重現：Class weight 是 0.7829，None 是 0.7830，五折中只有兩折比較高。另外，Class weight 加 Platt 的 ECE 確實五折都比 None 低，但絕對值只有 0.0003，實務上可忽略；而同時衡量校準和鑑別力的 Brier score，反而五折都比較差，就算跟同樣 80% 重訓再加 Platt 的 None 比，也是五折都比較差。
>
> 第二，pilot 的結果：U1 加權重加 Platt 的 AUROC 是 0.7700，原本 U1 是 0.7708，DeLong p = 0.31；ECE 0.0028 對 0.0022、Brier 0.06736 對 0.06726。沒有一致的改善，各折之間的差異方向也不一致。AUROC 差異的 95% 信賴區間上限是 +0.0007，比預設模型上看到的 +0.0009 還小。
>
> 所以我們不用 class weight 的理由是：它沒有帶來穩定、可重現的排序提升，卻需要多訓練一個校準器、多切一塊資料、上線後還要多監控一個元件，只是為了修正我們自己加進去的偏移。U1 不加權重，ECE 本來就只有 0.0016 到 0.0020。

## 4. Evidence

| Claim | Number | Source |
|---|---|---|
| H2 none, raw (full refit) | AUROC 0.7842, ECE 0.0025, Brier 0.06611 (fold mean) | results/findings/h2_full_pooled/h2_pooled_arms.csv: none auroc_mean, ece10_mean, brier_mean |
| H2 class weight, raw | AUROC 0.7852, ECE 0.2939, Brier 0.1741, mean pred 0.375 | h2_pooled_arms.csv: class_weight auroc_mean, ece10_mean, brier_mean, mean_pred_mean |
| Class weight vs none AUROC (raw) | +0.00095, 95% CI [+0.00027, +0.00163], approx p = 0.0064; 5/5 folds positive, 2/5 significant; paired t over folds p = 0.079 | results/findings/h2_full_pooled/h2_pooled_delong.csv: class_weight approx_fixed_effect_*, n_folds_pos, n_folds_sig_pos; results/findings/qa_h2_recheck/20261214T000000Z/summary.json: paired."class_weight:auroc" |
| The H2 Platt arm is an 80% refit (Platt cannot change AUROC within a fold) | auroc_platt == auroc_inner80_raw in all 25 rows | results/findings/h2_full_pooled/h2_per_fold_long.csv; scripts/findings/h2_imbalance_calibration.py (fit_arm on itr, Platt on ical) |
| AUROC after Platt: class weight vs none | 0.78291 vs 0.78305 (diff -0.00014, class weight better in 2/5 folds, paired t p = 0.66) | qa_h2_recheck summary.json: paired."class_weight:auroc_platt" |
| ECE after Platt: class weight vs none + Platt | 0.0022 vs 0.0028 (diff -0.0006, 4/5 folds, p = 0.11) | qa_h2_recheck summary.json: paired."class_weight:ece10_platt" |
| ECE: class weight + Platt vs plain none | 0.00220 vs 0.00255 (diff -0.00035, SD of paired diffs 0.00017, lower in 5/5 folds, paired t p = 0.011) | qa_h2_recheck summary.json: paired.class_weight_ece10_platt_vs_none_ece10: diff_mean, diff_sd, per_fold, paired_t_p |
| Brier: class weight + Platt vs plain none | 0.06627 vs 0.06611 (+0.00016, worse in 5/5 folds, p = 0.0099) | qa_h2_recheck summary.json: paired.class_weight_brier_platt_vs_none_brier |
| Brier: class weight + Platt vs none + Platt (both 80% refit, matched) | 0.06627 vs 0.06619 (+0.00008, worse in 5/5 folds, paired t p = 0.019) | qa_h2_recheck summary.json: paired."class_weight:brier_platt": diff_mean, n_folds_arm_better = 0, paired_t_p |
| AUROC: class weight + Platt model vs plain none | 0.7829 vs 0.7842 (-0.0013, 5/5 folds lower) | qa_h2_recheck summary.json: paired.class_weight_auroc_platt_vs_none_auroc |
| **PILOT** U1 (no weights), pooled OOF, 61,502 rows | AUROC 0.77079, PR-AUC 0.2522, Brier 0.06726, ECE 0.00218 | results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/summary.json: pooled_oof.u1_raw |
| **PILOT** U1 + class weight, raw | AUROC 0.77009, ECE 0.2777, Brier 0.1655, mean pred 0.358 | same: pooled_oof.u1_cw_raw |
| **PILOT** U1 + class weight + Platt | AUROC 0.77003, PR-AUC 0.2496, Brier 0.06736, ECE 0.00280 | same: pooled_oof.u1_cw_platt |
| **PILOT** DeLong U1 + class weight + Platt vs U1 | delta -0.00076, 95% CI [-0.00223, +0.00071], p = 0.31 | same: delong_pooled.u1_cw_platt_vs_u1_raw |
| **PILOT** U1 + Platt (no weights) | AUROC 0.77087, ECE 0.00322 (Platt slightly worsens an already calibrated model) | same: pooled_oof.u1_platt |
| **PILOT** analytic prior correction (no fitted calibrator) | ECE 0.0146, mean pred 0.066 vs observed 0.081 | same: pooled_oof.u1_cw_prior |
| **PILOT** fold-mean ECE, class weight + Platt minus U1 | -0.0003 (SD 0.0022), lower in 2/5 folds (fold-mean ECE 0.0051 vs 0.0054) | same: paired_fold_ece.ece10_u1_cw_platt_minus_u1_raw; fold_mean_sd: ece10_mean |
| **PILOT** fold-mean ECE, class weight + Platt minus U1 + Platt (matched calibrated baseline) | -0.0015 (SD 0.0014), lower in 4/5 folds; pooled 0.0028 vs 0.0032 | same: paired_fold_ece.ece10_u1_cw_platt_minus_u1_platt; pooled_oof.u1_platt.ece10 |
| **PILOT** fold 1 (where class weight did better) | AUROC 0.7749 vs 0.7697; Brier after Platt 0.06760 vs 0.06786 | results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/fold_metrics.csv: fold 1, auroc, brier |
| **PILOT** refit trees, U1 vs U1 + class weight | 413/533/641/688/974 vs 707/854/1092/973/500 | same: trees (refit_n_estimators); fit_info.csv |
| Final U1, full data (no weights) | seed 42: AUROC 0.7899, ECE 0.0016, Brier 0.0657; 3-seed bag: AUROC 0.7906, ECE 0.0020 | tables/main_metrics_full.csv: rows "U1 tuned LightGBM, seed 42" and "... 3-seed bag (final)", columns AUROC, ECE, Brier |
| Default LightGBM (class weights) in the main table | ECE 0.2952, Brier 0.1748 | tables/main_metrics_full.csv: "LightGBM (default)" |

Figure: `docs/qa/figs/qa_classweight_platt_h2.png`, made by `scripts/qa/qa_classweight_platt_fig.py`. It shows H2 full data as paired per-fold differences: class weight + Platt minus (a) no weights, raw and (b) no weights + Platt (same 80% refit), for AUROC, Brier and ECE. Each dot is one fold, the bar is the 5-fold mean, and the sign is set so that above zero means class weight + Platt is better. Reading: ECE is better in 5/5 (vs raw) and 4/5 (vs matched) folds by less than 0.002. Brier is worse in 5/5 folds against both baselines. AUROC is worse in 5/5 folds vs raw and better in 2/5 vs matched.

## 5. Method

**A. H2 re-reading (full data, no new training).** `scripts/qa/qa_h2_recheck.py` reads `results/findings/h2_full_pooled/h2_per_fold_long.csv`. That file holds 5 fixed folds and 307,511 rows on the default LightGBM learner: 300 trees, lr 0.05, 31 leaves, with the `class_weight` arm set to `'balanced'`.

- It first confirms that `auroc_platt == auroc_inner80_raw`. In H2, each arm is refit on a stratified 80% of the outer-train rows, Platt is fitted on the other 20%, and the result is scored on the validation fold.
- It then computes paired per-fold differences (class weight minus none) and a paired t-test over the 5 folds. This is descriptive only, because the folds' training sets overlap.
- Per-row H2 predictions were never saved, so a pooled DeLong on the post-Platt models is not possible.
- Output: `results/findings/qa_h2_recheck/20261214T000000Z/`, folds_sha256 3c08cd83...6f14.

**B. Direct test on tuned U1 (PILOT).** `scripts/qa/qa_u1_classweight_platt.py --sample-frac 0.2 --tag pilot20` ran on a 20% stratified sample (61,502 rows, 4,965 defaults) over all 5 fixed folds from `data/processed/folds.csv`. It used seed 42 and n_jobs 4, and took 2,261 s.

- **Features:** per fold, `FoldFeatures` is fitted on outer-train rows only, as in `src/predict_kaggle_u1.py`.
- **Both arms follow the exact U1 protocol** (subclass of `TunedLightGBMClassifier`; src/ is not edited):
  - lr 0.02, 16 leaves, colsample 0.2, subsample 0.8, min_child_samples 70, L2 5;
  - an inner stratified 10% early-stopping holdout (seed 42 + fold), stopping on AUC only;
  - a refit on 100% of outer-train with round(best/0.9) trees.
- **The only difference between arms** is `class_weight=None` vs `'balanced'`. The early-stopping eval set is unweighted.
- **Platt step:** a logistic regression on logit(p) (C = 1e6, as in H2) is fitted on the early-stopping model's scores for the inner 10% holdout rows. These rows are inside the outer-training fold. The calibrator is then applied to the refit model's validation scores. The validation fold is never used for fitting.
- **Why this choice over H2's 80% refit:**
  - the scored model keeps all of the training data, so the AUROC is not lowered by the calibration step;
  - it costs no extra training.
- **Extra arm:** an analytic prior correction, logit p' = logit p - log(n_neg/n_pos), with no fitted calibrator.
- **Metrics** come from `src.metrics.calculate_metrics` (ECE = 10 equal-width bins). We report pooled OOF and fold mean ± SD. The paired DeLong is pooled over OOF rows against U1 raw.
- **Test set:** not used. No Kaggle submission was made.
- **Unweighted arm:** at 20% we trained it fresh rather than reusing the saved full-data U1 OOF, because the sample differs. With `--sample-frac 1.0` the script also reports parity against the saved `u1_seed42` OOF.

**Full-data confirmation (not run; for the user):**

```
$env:PYTHONIOENCODING="utf-8"; .venv/Scripts/python.exe scripts/qa/qa_u1_classweight_platt.py --sample-frac 1.0 --tag full --n-jobs 4
```

- **Runtime estimate: about 4 to 6 h.** This exceeds the 40-minute agent budget, which is why it was not run here. The estimate comes from `results/runs/20261205T174713Z_predict_kaggle_u1/fit_info.csv`, rows u1_seed42:
  - FoldFeatures, summed over the 5 folds: about 5,230 s (feature_seconds);
  - one unweighted U1 pass: about 5,450 s (fit_seconds);
  - the weighted arm grew about 1.3x as many trees in the pilot, so about 7,100 s;
  - data loading: 10 to 15 min.
  The total is about 18,000 to 19,000 s, roughly 5 h, depending on machine load.
- **Memory:** check that at least 10 GB of RAM is free first.
- **Output:** `results/findings/qa_u1_classweight_platt_full/20261214T000000Z/`. Rerunning overwrites that folder.

## 6. Caveats / what we did not test

- **The U1 test is a pilot, run only for this Q&A.** The combination was not part of the original study: U1 tuning (`scripts/pilots/u1_tuned_lgbm.py`; `src/traditional_models.py` line 203, "No class_weight (U1 protocol)") never searched over weights. The pilot used 20% of the rows, so AUROC sits around 0.770 instead of 0.790. Fold SDs are large: ECE fold SD is about 0.002, as large as the ECE values themselves.
- **What the pilot shows.** It shows no consistent or significant gain. It does not show that there is no gain at all: in fold 1 the weighted model had the higher AUROC and the lower post-Platt Brier, and against U1 + Platt its ECE is lower in 4/5 folds.
- **Seed 42 only.** We did not test a 3-seed bag of weighted models.
- **We only tested the `'balanced'` weight.** Milder weights (e.g. scale_pos_weight 2 to 4) were not tried.
- **The U1 hyperparameters were tuned without weights.** We did not re-tune them for the weighted model. Weighting also changes the early-stopping point: the pilot shows 500 to 1,092 trees with weights vs 413 to 974 without.
- **Our Platt holdout is not a perfect match.** It fits on scores from the early-stopping model (90% of rows, best_iteration trees) and applies the map to the 100% refit, which has more trees. The fitted slopes of 0.85 to 1.15 show some scale mismatch. This mismatch also explains why Platt slightly raised ECE for plain U1 in the pilot (0.0022 to 0.0032). A cross-fitted calibrator (inner K-fold) would be cleaner but costs K more fits.
- **ECE is a noisy, binned measure.** With 10 equal-width bins most predictions fall in the first one or two bins. That is why we also report Brier, a proper scoring rule, which does not favour class weight + Platt in either H2 or the pilot.
- **The H2 significance is approximate.** H2 saved no per-row predictions, so its "+0.0009, p = 0.006" combines per-fold DeLong results as if the folds were independent. A paired t over the 5 fold deltas gives p = 0.079.
- **Correction to our own slide wording.** Slide 8 says class weighting gives "only a small AUROC change (+0.0009)". That is accurate for the default learner. It is not significant in the U1 pilot, and in H2 it does not replicate when both arms are refit on 80% for the Platt step. Both readings are within noise (raw paired t p = 0.079; 80% refit p = 0.66).

## 7. If asked a follow-up

- **"Platt is monotone, so why does AUROC drop after Platt in your table?"** Platt itself does not change AUROC within a fold. In H2 the post-Platt model was a different model, refit on 80% of the rows to free data for the calibrator, and the lost 20% of training data is what costs AUROC (0.7842 to 0.7830 for none). In our U1 test we avoided that by fitting Platt on the existing 10% early-stopping holdout.
- **"Could you just shift the intercept analytically instead of fitting Platt?"** We tested it (pilot). The correction logit p - log(n_neg/n_pos) under-predicts: mean prediction 0.066 vs observed 0.081, ECE 0.0146. Weighting changes the trees, not just the intercept, so a fitted calibrator is still needed, and that brings back the extra-component cost.
- **"Would class weights help for a different metric, e.g. recall at a fixed threshold?"** Ranking metrics (AUROC, PR-AUC) are almost unchanged. Pilot PR-AUC is 0.2515 raw with weights vs 0.2522 without. Recall at an operating point is set by the threshold, which we choose on inner or other-fold scores. Any recall target can therefore be reached with the unweighted, calibrated model by moving the threshold, without distorting the probabilities.
