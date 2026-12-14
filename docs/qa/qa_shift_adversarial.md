# Q2: Train/test shift and adversarial validation

## (1) Question (verbatim)

> Q2: 簡報提到 Train 和 Test 存在嚴重的分佈偏移（例如 Cash/Revolving loans 比例在 Train 是 90.5/9.5，但 Test 變成了 99.1/0.9）。請問團隊是如何確保模型在這種極端偏移下，依然能在 Test 集上有好的泛化能力？有使用對抗驗證（Adversarial Validation）來檢驗嗎？

## (2) Short answer (slide bullets)

- **Yes: a pilot during development, and a full-data re-run for this Q&A.** The development pilot (2026-12-05; 20% train sample, fold 1, encoded 696-feature model matrix) gave adversarial **AUROC 0.960**. The full-data re-run (2026-12-14, after the model was chosen and submitted; 307,511 train + 48,744 test applicants, 120 raw application columns, 5-fold CV) gives **AUROC 0.890**. With six relational-table coverage flags added it reaches **0.934**; `has_bureau_balance` accounts for 43% of that classifier's split-gain importance.
- **Contract type is not the main driver.** Dropping `NAME_CONTRACT_TYPE` changes adversarial AUROC only from 0.890 to **0.888**. Using Cash loans only on both sides still gives **0.884**. Most of the shift is in loan amounts (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`) and credit-bureau request counts. Dropping the top 10 shifted columns brings it down to **0.680**.
- **We did not adapt the model to the test distribution.** We relied on leakage-free CV (fixed 5-fold split; every encoder, imputer and scaler fitted inside the training folds) and a CV-only selection rule (highest pooled OOF AUROC; no test statistics, no leaderboard). Then we checked post hoc whether the shift hurts ranking. Prior-shift correction (I8) is a deployment option and is not part of the submission.
- **Post-hoc check: the shift barely moves the final model's ranking.** U1 bag OOF AUROC is **0.790 on Cash loans** and **0.782 on Revolving loans** (ECE 0.0018 / 0.0040). Reweighting OOF rows to the test contract mix (99.1% Cash) gives **0.7901 vs 0.7906** (Δ −0.0004; row-bootstrap CI about −0.001 to +0.0002, 200 reps, includes 0). Reweighting to test table coverage gives Δ **−0.004**. That is the slide-37 estimator (seed 42: 0.7899 → 0.7859); for the final bag it gives 0.7864 (Δ −0.0042). This is a coverage effect, not a contract-type effect.
- **External check (descriptive only):** every post-fix Kaggle submission's private AUROC is within **0.0067** of its CV. Final U1: **CV 0.7906, private 0.7908**. (Rank agreement: Spearman ρ 0.94 over 6 distinct post-fix models. Four of the 11 plotted points are U1 variants, so the all-points ρ of 0.98 overstates it.)
- **Adaptation tried, not adopted:** in the development pilot (20% sample, fold 1, default LightGBM, effective sample 15%), importance weighting with adversarial weights *lowered* AUROC by **0.024** (p < 0.001). So the final model is unweighted.

Figure: `docs/qa/figs/qa_shift_cv_vs_private.png` (CV vs Kaggle private AUROC per submitted model; the U1 bag and its 3 single-seed variants are labelled as one cluster).

## (3) 口頭回答稿 (about 100 seconds)

謝謝老師的問題。有做對抗驗證，而且偏移是真的存在。開發時先做了 20% 抽樣、單一折的試驗，AUROC 是 0.96；這次為了回答問題又用完整資料重跑一次：把 30 萬筆訓練申請人和 4.9 萬筆測試申請人混在一起，訓練一個 LightGBM 去分辨「這筆是 train 還是 test」，只用申請表欄位、五折交叉驗證的 AUROC 是 0.89；如果再加上六張關聯表有沒有資料的旗標，會升到 0.93，分類器裡分裂增益最大的特徵是「有沒有 bureau_balance 紀錄」，train 只有 30%，test 有 87%。

但重點是：偏移主要不是來自 Cash/Revolving 的比例。把合約類型拿掉，對抗 AUROC 只從 0.890 掉到 0.888；只看 Cash loans 也還有 0.884。真正在漂移的是貸款金額和徵信查詢次數這些欄位。

至於我們怎麼確保泛化，老實說，我們沒有針對 test 分佈去調整模型。我們做的是：固定的五折切分、所有前處理只在訓練折上 fit，避免資料洩漏；選模型只看 OOF，不看 test 或排行榜。然後事後檢查偏移會不會傷到排序能力。最終模型在 Cash loans 上 AUROC 0.790、Revolving 上 0.782，兩邊校準誤差都在 0.004 以下。把 OOF 依照 test 的合約比例重新加權，AUROC 只從 0.7906 變成 0.7901，差異不顯著；依 test 的資料覆蓋率重新加權，估計掉 0.004，這就是第 37 頁那個數字，它是覆蓋率造成的，不是合約類型。

事後看 Kaggle，只當描述參考：每個修正後的提交，private 和 CV 的差距都在 0.007 以內，最終模型 private 0.7908、CV 0.7906。

我們也試過 domain adaptation，但沒有採用：在 20% 抽樣、單一折的小規模試驗裡，用對抗權重做 importance weighting 反而讓 AUROC 掉了 0.024（有效樣本只剩 15%），所以最終模型沒有加權。

## (4) Evidence

| Claim | Number | Source |
|---|---|---|
| Train contract mix | Cash 90.48% (278,232) / Revolving 9.52% (29,279) | `results/smoke/20261205T055509Z_eda_shift/eda_train_test_shares.csv` (contract_type rows: train_share, n_train) |
| Test contract mix | Cash 99.10% (48,305) / Revolving 0.90% (439) | same file (test_share, n_test); also `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json`: partC_contract.n_test_cash / n_test_revolving |
| Train default rate by contract | Cash 8.35%, Revolving 5.48% | same eda file: train_default_rate |
| Full-data adversarial AUROC, application columns (V1) | 0.8903 (fold SD 0.0024) | `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json`: partA_adversarial.variants.V1_app_raw.auroc |
| Without NAME_CONTRACT_TYPE (V2) | 0.8880 | same: V2_no_contract.auroc |
| Without contract type, AMT_ANNUITY, AMT_GOODS_PRICE (V3) | 0.8582 | same: V3_no_contract_proxy.auroc |
| V2 minus top-5 / top-10 gain features | 0.7431 / 0.6796 | same: V4_drop_top5.auroc, V5_drop_top10.auroc |
| Cash-loan rows only, both sides (V7) | 0.8844 (326,537 rows) | same: V7_cash_only.auroc, n_rows |
| Application columns + 6 coverage flags (V6) | 0.9338; has_bureau_balance gain share 0.431, has_bureau 0.129 | same: V6_app_plus_coverage.auroc, top15_gain |
| V1 top-6 gain shares | AMT_CREDIT 0.182, AMT_ANNUITY 0.136, AMT_REQ_CREDIT_BUREAU_QRT 0.128, _MON 0.108, AMT_GOODS_PRICE 0.091, NAME_CONTRACT_TYPE 0.057 | `results/findings/qa_shift_adversarial/20261214T000000Z/adv_gain_V1_app_raw.csv` |
| U2 pilot adversarial AUROC (encoded 696-dim model matrix incl. relational aggregates) | 0.960; bureau_balance_months gain share 0.458 | `results/smoke/20261205T054723Z_pilot_u2_train_test_shift/summary.json`: adversarial.auroc_5fold_cv, top15_by_gain (PILOT: 20% sample, fold 1) |
| U2 pilot importance weighting | AUROC 0.7639 → 0.7395 (Δ −0.0244, CI −0.0353 to −0.0136, p 9.7e-6); ESS 15% | same: weighted_vs_baseline_all_valid, importance_weights.ess_fraction (PILOT) |
| U1 bag OOF by contract: Cash | n 278,232, AUROC 0.7901 (boot CI 0.7871–0.7930), ECE 0.0018 | `results/findings/qa_shift_adversarial/20261214T000000Z/u1_bag3_by_contract_type.csv` |
| U1 bag OOF by contract: Revolving | n 29,279 (1,604 defaults), AUROC 0.7821 (boot CI 0.7709–0.7956), ECE 0.0040 | same file |
| Contract-mix reweighted AUROC (to test 99.1% Cash) | 0.7901 vs 0.7906; Δ −0.00045 (row-bootstrap CI −0.0013 to +0.0002, 200 reps; an independent 200-rep re-bootstrap gave −0.0011 to +0.0002, so quote "about −0.001 to +0.0002"); ECE 0.0018 | `.../qa_shift_adversarial/20261214T000000Z/summary.json`: partC_contract.contract_mix_reweighting |
| Coverage reweighted AUROC (final bag; same estimator as slide 37) | 0.7864 (Δ −0.0042); bureau_balance only 0.7872; coverage × contract 0.7869. Seed-42 recompute 0.7859 (Δ −0.0040), matching H5 | `results/findings/qa_shift_coverage_bag/20261214T000000Z/summary.json`: results.*.u1_bag3_auroc_weighted, results.coverage_6tables.u1_seed42_delta |
| Slide 37 "−0.004" (U1 seed 42, coverage reweighting) | 0.7899 → 0.7859 (Δ −0.0040) | `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/summary.json`: joint_reweighted_auroc, joint_gap_vs_overall |
| bureau_balance coverage | train 30.0%, test 86.8% | same H5 dir: coverage.csv |
| Adversarial-weight reweighted AUROC (V1 weights, clipped) | 0.7947 (ESS 28%); with V6 weights 0.7896 (ESS 20%) | `.../qa_shift_adversarial/20261214T000000Z/summary.json`: partB_adv_weights |
| Feature PSI (120 raw columns) | 116 stable; major AMT_REQ_CREDIT_BUREAU_MON 0.439, _QRT 0.310; moderate NAME_CONTRACT_TYPE 0.210, FLAG_EMAIL 0.124 | `results/findings/o9_psi_drift_full/summary.json`, `top_drift.csv` |
| Score PSI of U1 bag (train OOF vs test) | all 0.0093 (stable), Cash 0.0137, Revolving 0.120 (moderate) | `results/findings/o9_psi_drift_full/psi_score.csv` |
| Calibration under coverage reweighting | ECE 0.0020 → 0.0020; mean PD / default rate 0.9986 | `results/findings/d3_calibration_shift/20261206T014442Z/d3_overall.csv` (joint_6tables) |
| Prior-shift correction | lowers ECE in 5/5 folds at simulated default rates 2%, 4%, 12%, 16% | `results/findings/i8_prior_shift_full/20261206T015334Z/summary.json`: folds_where_correction_lowers_ece |
| Final model CV vs Kaggle | CV 0.79056, public 0.79481, private 0.79078 | `tables/kaggle_submissions.csv` (row "LightGBM tuned U1, 3-seed bag") |
| CV vs private, post-fix gap | max \|private − CV\| 0.0067 (Dual-Manifold; 0.0043 excluding it), mean +0.0002, n 10 | `.../qa_shift_adversarial/20261214T000000Z/summary.json`: partD_cv_vs_private.postfix_max_abs_private_minus_cv, postfix_max_abs_gap_excl_dual; `cv_vs_private.csv` |
| CV vs private, rank agreement | Spearman 0.98 over all 11 points, but 4 are U1 variants; 0.94 over 6 distinct post-fix models; 0.90 over 5 without Dual-Manifold | same: spearman_all, spearman_postfix_distinct_models, spearman_postfix_distinct_no_dual |
| Timing of the adversarial runs | pilot run 2026-12-05 (20% sample, fold 1); full-data run 2026-12-14, after U1 was selected and submitted (2026-12-06) | run-directory timestamps; `tables/kaggle_submissions.csv` (U1 source column) |
| Model input does not include NAME_CONTRACT_TYPE directly | 696 features, none named *CONTRACT_TYPE* (CREDIT_ANNUITY_RATIO and AMT_GOODS_PRICE are present as proxies) | `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_map.csv` |

## (5) Method

New script `scripts/qa/qa_shift_adversarial.py`, full data. Output in `results/findings/qa_shift_adversarial/20261214T000000Z/`, runtime 1,148 s, n_jobs 4. The `folds_sha256` in summary.json (`3c08cd83…6f14`) matches `data/processed/folds.csv.sha256`, and the OOF `fold` column matches folds.csv for all rows.

- **Adversarial validation (Part A).** Rows: all 307,511 `application_train` rows (TARGET dropped) plus all 48,744 `application_test` rows. Label: is_test. Features: the 120 raw application columns (string columns as LightGBM categoricals); V6 adds the six H5 `has_<table>` coverage flags. Model: LGBMClassifier with 300 trees, lr 0.05, 31 leaves, no class weight. Validation: 5-fold StratifiedKFold on is_test (shuffle, seed 42), pooled OOF AUROC and mean gain importance. Seven variants (V1–V7), listed in the Evidence table. In V4 and V5 the top-k features come from V2's own gain ranking, a simple one-shot drop rather than recursive elimination. TARGET and the Kaggle leaderboard are not used. DAYS_* columns are relative offsets only, never converted to dates.
- **Adversarial weights (Part B).** For each train row, w = p/(1−p)·n_train/n_test from the V1 (or V6) OOF adversarial probability. Two versions: unclipped, and clipped to [0.1, 10] then renormalised (the U2 pilot rule). We report weighted AUROC/ECE of the U1 bag OOF and the effective sample size (ESS).
- **By contract type (Part C).** U1 `u1_bag3` OOF from `results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv`, joined to raw NAME_CONTRACT_TYPE. Reported per segment: AUROC with a 200-replicate row bootstrap CI, 10-bin equal-width ECE (`src.metrics.expected_calibration_error`), Brier, mean PD. Contract-mix reweighting uses weights test_share/train_share: Cash 1.095, Revolving 0.0946. We report the weighted AUROC (`sklearn roc_auc_score(sample_weight=w)`) and a paired-bootstrap CI (200 replicates) for the change. Per-fold values are in summary.json.
- **Coverage reweighting of the bag (add-on).** `scripts/qa/qa_shift_coverage_bag.py` applies H5's own estimator (`scripts/findings/h5_shift_coverage.coverage_weights`, imported read-only) to `u1_bag3`. Cells are the 2^6 coverage patterns, alone and crossed with contract type. Output in `results/findings/qa_shift_coverage_bag/20261214T000000Z/`.
- **Figure (Part D).** CV vs private AUROC for every row of `tables/kaggle_submissions.csv` that has both values. That is 11 submissions; the pre-audit prototype uploads are excluded because no full-data OOF exists for them. Descriptive only. The figure was regenerated, and de-duplicated rank statistics (excluding the 3 U1 single-seed rows) were added to partD, by `scripts/qa/qa_shift_figure_refresh.py`. That script does no training.
- **Existing results reused:** the EDA shift run, the U2 pilot, H5, O9, D3, I8 and U9 (paths in the Evidence table).

## (6) Caveats / what we did not test

- **Reweighted AUROCs are estimates, not test scores.** They assume P(y | x) is unchanged within the reweighted cells or features. The estimates run from 0.7864 (coverage) to 0.7947 (adversarial weights), roughly ±0.005 around CV. The actual private score (0.7908) sits inside that range. We cannot tell which estimator is "right".
- **The leaderboard is one test set.** Kaggle splits it into public and private parts and gives no labels. We used it only as a sanity check, never for selection. A CV–leaderboard agreement within 0.007 cannot separate "the shift does not matter" from "shift effects cancel out".
- **Correction to an earlier claim.** The U2 pilot's "AUROC unchanged without contract-type columns (0.960 = 0.960)" was a no-op. The encoded 696-dimension pilot matrix has no column with CONTRACT_TYPE in its name, so nothing was dropped. The report sentences based on it (`report/latex/sections/06_results.tex` line 526, `07_conclusion.tex` line 184) should cite the new full-data result instead (0.890 → 0.888). The conclusion, that contract type is not the main driver, still holds.
- **Adversarial gain importance favours continuous, high-cardinality columns.** AMT_CREDIT ranks high partly for that reason. The drop-column AUROCs (V3–V5) are the more reliable evidence.
- **Revolving loans have only 439 test rows.** Their train-OOF AUROC CI is wide (0.771–0.796), and their score PSI is moderate (0.120). Because they are under 1% of test, they hardly affect overall test AUROC.
- **Not done:** domain adaptation or retraining with adversarial weights on full data (only the 20% pilot, one fold, default-LightGBM learner). Dropping drifting features and retraining. Separate Cash/Revolving models. Time-based validation (there are no usable calendar dates, by design).

## (7) If asked a follow-up

1. **"Why not drop the drifting features or use the adversarial weights?"** In the pilot (20% sample, fold 1), the weighted model lost 0.024 AUROC, because the weights cut the effective sample to 15%. We did not test dropping the drifting features and retraining. The decision followed the pilot result; the leaderboard agreement was observed afterwards and is descriptive only.
2. **"Is the Revolving segment a risk at deployment?"** Its OOF AUROC (0.782) and ECE (0.004) are close to Cash, but its score distribution drifts (PSI 0.12). We would monitor PSI per segment and apply the prior-shift correction (I8) if the portfolio default rate changes.
3. **"How do you know the test default rate is not different?"** We don't; test labels are hidden. The mean predicted PD on test is 0.0735 vs 0.0801 on train OOF (`results/findings/o9_psi_drift_full/psi_score.csv`, train_mean_score / test_mean_score). If that gap is real, the I8 logit-shift correction recalibrates the probabilities without changing AUROC.
4. **"When did you run adversarial validation, before or after choosing the model?"** The 20% pilot ran during development (2026-12-05). The full-data run is a post-hoc check made for this Q&A, after the model was submitted, so it did not influence model choice. It also corrects one pilot conclusion: "no change without contract type" was a no-op in the pilot. The full-data result (0.890 → 0.888) supports the same conclusion.
