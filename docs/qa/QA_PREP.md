# Final Presentation Q&A preparation (Team 19)

- **Q&A session:** Tuesday 2026-12-15, in the final-presentation slot.
- **Prepared:** 2026-12-14, from the six cluster answers in `docs/qa/qa_*.md`.
- **Scope:** TA questions Q1 to Q9, in the TA's order, plus a section on other questions the instructor may ask.

## How to use this document

1. **Before class:** every speaker reads the cheat sheet (Section A) and their own questions (Section C). Each answer has:
   - English slide bullets;
   - a 口頭回答稿 (60 to 120 s);
   - evidence pointers;
   - likely follow-ups.
2. **Full detail per question** is in the cluster files, which hold the complete evidence tables, method notes and caveats:
   - `docs/qa/qa_thin_file.md` (Q1, Q3, Q9)
   - `docs/qa/qa_shift_adversarial.md` (Q2)
   - `docs/qa/qa_classweight_platt.md` (Q4, Q8)
   - `docs/qa/qa_cash_subgroup.md` (Q5)
   - `docs/qa/qa_smote.md` (Q6)
   - `docs/qa/qa_cost_80.md` (Q7)
3. **Rules for answering live:**
   - Quote only numbers that appear here or in the cluster files.
   - Say **"pilot"** whenever a number comes from a sampled run.
   - Say **"descriptive only"** whenever you mention the Kaggle leaderboard. We never used it for model selection.
   - If you do not know, say what we tested and what we did not. Every cluster file has a "Caveats / what we did not test" section.
4. **Q&A slides:** use `docs/qa/gemini_qa_slides_prompt.md` to add them to the deck (one overview slide plus six answer slides).

Abbreviations:
- **U1** = final model: tuned LightGBM, 3-seed bag (seeds 42, 1, 2), no class weights.
- **Default LightGBM** = 300 trees, lr 0.05, 31 leaves, `class_weight="balanced"`.
- **OOF** = pooled out-of-fold predictions on the fixed 5 folds (`data/processed/folds.csv`, sha256 `3c08cd83...b96f14`), 307,511 training applicants.

---

## A. Cheat sheet: the 20 numbers to know

| # | Number | Meaning | Source |
|---|---|---|---|
| 1 | **0.7906 / 0.0020 / 0.0657** | U1 bag OOF AUROC / ECE / Brier | `tables/main_metrics_full.csv`: row "U1 tuned LightGBM, 3-seed bag (final)": AUROC, ECE, Brier |
| 2 | **0.79078 vs CV 0.79056** | U1 Kaggle private vs CV (descriptive only) | `tables/kaggle_submissions.csv`: row "LightGBM tuned U1, 3-seed bag" |
| 3 | **8.07%** | Training default rate (24,825 / 307,511) | slide 7; `results/findings/qa_cash_subgroup/20261214T000000Z/group_metrics.csv`: ALL default_rate |
| 4 | **+0.0160 / +0.0127 / +0.0028** | Six-table gain (E1 - E0) for all applicants / thin file (1-2 records, p = 3e-12) / no history (p = 0.56) | `results/findings/qa_thin_file/20261214T000000Z/deltas.csv`: E1_minus_E0_six_tables |
| 5 | **2,200 (0.72%) train; 160 (0.33%) test** | Applicants with no record in any of the six tables | `qa_thin_file/.../groups.csv`: no_history n_train, n_test |
| 6 | **0.828 [0.799, 0.858]** | U1 AUROC, no-history group (157 defaults) | `qa_thin_file/.../groups.csv`: no_history u1_auroc |
| 7 | **0.790 / 0.783** | U1 AUROC, thin file (n 30,179) / no bureau file (n 44,020; CI 0.776 to 0.789, below overall) | `qa_thin_file/.../groups.csv`: thin_1_2, no_bureau |
| 8 | **0.890 -> 0.888** | Full-data adversarial AUROC (train vs test), with vs without NAME_CONTRACT_TYPE; Cash-only 0.884; + coverage flags 0.934 | `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json`: partA_adversarial.variants V1, V2, V7, V6 |
| 9 | **-0.004 (0.7899 -> 0.7859)** | Slide 37: U1 seed 42 reweighted to test **table coverage**. It is not caused by the contract mix. | `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/summary.json`: joint_gap_vs_overall |
| 10 | **-0.0004** | U1 bag AUROC change when reweighted to the test **contract** mix (99.1% Cash) | `results/findings/qa_cash_subgroup/20261214T000000Z/reweighting.csv`: contract_mix auroc_minus_unweighted |
| 11 | **30.0% vs 86.8%** | bureau_balance coverage, train vs test | `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/coverage.csv` |
| 12 | **0.0018 / 0.0040** | U1 bag ECE, Cash / Revolving (train OOF); overall 0.0020 | `qa_cash_subgroup/.../group_metrics.csv`: ece10 |
| 13 | **79.1% train, 81.4% test** | Cash approval at the same 80% cut-off (test has no labels) | `qa_cash_subgroup/.../approval.csv` |
| 14 | **0.7852 vs 0.7842; ECE 0.2939** | H2 (default LightGBM, full data): class weight vs none. The gain is significant in only 2 of 5 folds. | `results/findings/h2_full_pooled/h2_pooled_arms.csv`, `h2_pooled_delong.csv` |
| 15 | **Brier 0.06627 vs 0.06611 (worse 5/5)** | H2 class weight + Platt vs none. ECE is 0.0022 vs 0.0025, lower by only 0.0003. | `results/findings/qa_h2_recheck/20261214T000000Z/summary.json`: paired.* |
| 16 | **0.7700 vs 0.7708, p = 0.31 (PILOT)** | U1 + class weight + Platt vs plain U1 (20% sample, 5 folds) | `results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/summary.json`: delong_pooled |
| 17 | **-0.0182 / +0.0028** | No resampling on the same 40k rows vs the full fold / SMOTE itself at 40k (significant in 1 of 5 folds; -0.0002 at 120k) | `results/findings/qa_smote_control/20261214T000000Z/pooled_delong.csv` |
| 18 | **AUROC 1.000** | Real vs synthetic SMOTE rows are perfectly separable, so the low SMOTE ECE is an artefact | `qa_smote_control/.../summary.json`: adversarial_auroc_synthetic_vs_real_pos_3fold |
| 19 | **+271 [191, 350]; +88 per 100k** | Extra defaulters rejected by U1 vs default LightGBM at 80% approval; sensitivity 56.3% -> 57.4% | `results/findings/qa_cost_80/20261214T000000Z/diffs_vs_default_lgbm_bootstrap.csv`, `approve80_counts.csv` |
| 20 | **+46.9 M to +93.2 M** | Report U8: U1 seed 42 vs default LightGBM, cross-fitted profit under asymmetric costs; all 4 CIs > 0 | `results/runs/20261205T161458Z_u8_profit_curve_full/profit_diffs_bootstrap.csv`: crossfit_profit |

---

## B. Proposed speaker split (PROPOSED - team to confirm)

| Speaker | Role | Questions |
|---|---|---|
| 李嘉盛 | Motivation and business questions | Q1, Q3, Q9 (thin file / no history), Q7 (80% approval, costs) |
| 黃昱博 | Data, shift and method | Q2 (train/test shift, adversarial validation), Q6 (SMOTE) |
| 簡駿騏 | Experiments and calibration | Q4, Q8 (class weight + Platt), Q5 (Cash-loan subgroup ECE and approval) |

Notes on the split (content-based; no change proposed):
- **Q5 starts with a premise correction that comes from Q2:** the -0.004 is a coverage effect, not a contract effect. 簡駿騏 should open Q5 with one sentence and point back to 黃昱博's Q2 answer rather than re-explain adversarial validation. Q2 and Q5 must use the same numbers (cheat sheet rows 8 to 11).
- **Q1, Q3 and Q9 are one analysis.** 李嘉盛 gives the full answer at Q1 and short, angle-specific answers at Q3 and Q9.
- **Backup:** if the instructor asks a follow-up outside a speaker's area, hand it over: shift/LB goes to 黃昱博, calibration/imbalance to 簡駿騏, business/threshold/fairness to 李嘉盛.

---

## C. Answers, Q1 to Q9

### Q1 - Does the model still work for applicants with little credit history? (李嘉盛) [full answer]

> 你們一開始提到這項研究的動機之一，是希望幫助缺乏完整信用紀錄的人進行信用風險評估，但最後的實驗結果顯示，六張歷史資料表是提升模型表現最重要的因素。想請問，如果針對本身就缺少歷史借貸或還款紀錄的申請者進行評估，你們的方法是否仍然能維持良好的預測表現？有沒有針對這類申請者做過額外的分析？

**Slide bullets**
- **New subgroup analysis** for this Q&A, on U1 OOF predictions for the full training data. U1 AUROC against 0.791 overall:
  - thin file (1-2 bureau + previous records, n = 30,179): **0.790 [0.781, 0.798]**, about the same;
  - no Credit Bureau file (n = 44,020, 14%): **0.783 [0.776, 0.789]**, slightly lower (the CI is entirely below 0.791);
  - no record in any of the six tables (2,200 train = 0.72%; 160 test = 0.33%): **0.828 [0.799, 0.858]**, 157 defaults. Not worse, but the CI is wide.
- **No-history applicants are ranked from the application form plus external scores.**
  - EXT_SOURCE_2 is present for 99.2% of them and gives AUROC 0.725 on its own.
  - The mean of the available EXT scores gives 0.751.
  - U1 is **0.078 higher** than that EXT average (paired DeLong p = 2e-9).
- **At the 80%-approval cut-off:**
  - No-history applicants are approved at 86.7%, with a 4.5% default rate among approved (4.3% overall). Only 45% of their defaulters are rejected (57% overall).
  - Thin-file and no-bureau applicants are approved at 75.1% and 73.0%. Their base default rate is higher (9.4% and 10.1% vs 8.1%), and the default rate among those approved is still higher (4.6% and 5.1%), so the model is not over-penalising them.
- **Calibration, no history:** 138 expected vs 157 observed defaults (z = 1.73, p of about 0.08, not significant).
- **Limit:**
  - "No history" means no history in Home Credit's data, not truly unbanked: 99% still have an external score.
  - Only 16 applicants have neither history nor any EXT score, with 0 defaults, so we cannot evaluate them.
  - Labels exist only for loans that were granted.

**口頭回答稿 (about 90 s)**

謝謝老師的問題。我們補做了子群分析，依申請人在六張歷史表中的紀錄筆數分組，用最終模型的 out-of-fold 預測來評估。

先回答準不準。整體 AUROC 是 0.79。紀錄只有一到兩筆的人一樣是 0.79。沒有聯徵紀錄的人有四萬多位，是 0.78，略低一點。完全沒有任何歷史紀錄的人是 0.83，但他們只有 2,200 人，信賴區間很寬，所以我們只能說「不比整體差」。這群人主要靠申請表和外部信用分數：只用外部分數的平均是 0.75，我們的模型高出 0.078，而且顯著。

在 80% 核准門檻下，紀錄少的人核准率比較低，但他們本身違約率也比較高，被核准者的違約率仍然高於平均，所以模型並沒有過度懲罰他們。

限制有三點。第一，資料裡的「沒有歷史」不等於真正的 unbanked，99% 的人仍然有外部分數。第二，完全沒有任何資訊的只有 16 人，無法評估。第三，資料只包含被核貸的人。

**Evidence:** `results/findings/qa_thin_file/20261214T000000Z/`
- `groups.csv`: u1_auroc, u1_auroc_ci_low/high, u1_approval_rate_at80, u1_default_rate_among_approved, u1_share_defaulters_rejected, u1_expected_defaults, u1_calib_large_z, n_all_EXT_missing_train
- `univariate.csv`: no_history EXT_SOURCE_2, EXT_mean_available
- `deltas.csv`: U1bag_minus_EXTmean_only

Figure: `docs/qa/figs/qa_thin_file_auroc.png`.

**Likely follow-ups**
- **"Why is AUROC higher for no-history applicants?"** It is a small group (157 defaults) with a CI of about +/-0.03. Within it, EXT_SOURCE_1 alone reaches 0.83 on the 40% who have it. We only claim "not worse".
- **"Would a separate thin-file model help?"** Not tested. The group has 2,200 rows and 157 defaults. In that group U1 beats the no-table E0 model by only +0.0087 (p = 0.11), so the global model already uses the same signal.
- **"Why are no-bureau applicants ranked worse?"** EXT_SOURCE_3 is missing for 97% of them (19.8% overall). They also gain the most from the six tables (+0.0256), because previous Home Credit applications partly replace the bureau file.

### Q2 - How did you ensure generalisation under the train/test shift? Adversarial validation? (黃昱博)

> Q2: 簡報提到 Train 和 Test 存在嚴重的分佈偏移（例如 Cash/Revolving loans 比例在 Train 是 90.5/9.5，但 Test 變成了 99.1/0.9）。請問團隊是如何確保模型在這種極端偏移下，依然能在 Test 集上有好的泛化能力？有使用對抗驗證（Adversarial Validation）來檢驗嗎？

**Slide bullets**
- **Yes, in two stages.**
  - **Development pilot** (2026-12-05; 20% sample, fold 1, 696-feature encoded matrix): adversarial AUROC **0.960**.
  - **Full-data re-run for this Q&A** (2026-12-14, after the model was chosen; 307,511 train + 48,744 test, 120 raw application columns, 5-fold CV): **0.890**.
  - Adding six table-coverage flags raises it to **0.934**. `has_bureau_balance` holds 43% of that classifier's split-gain importance.
- **Contract type is not the main driver.**
  - Dropping NAME_CONTRACT_TYPE: 0.890 -> **0.888**.
  - Cash loans only on both sides: **0.884**.
  - The shift is mostly in loan amounts (AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE) and credit-bureau request counts. Dropping the top 10 shifted columns gives **0.680**.
- **We did not adapt the model to the test set.** We relied on:
  - leakage-free CV (fixed folds; every encoder, imputer and scaler fitted inside the training folds);
  - a CV-only selection rule (highest pooled OOF AUROC, no test statistics, no leaderboard);
  - a post-hoc check of whether the shift hurts ranking.
- **The shift barely moves U1's ranking:**
  - AUROC 0.790 on Cash and 0.782 on Revolving (ECE 0.0018 / 0.0040).
  - Reweighted to the test contract mix: **0.7901 vs 0.7906** (delta -0.0004, CI includes 0).
  - Reweighted to test table coverage: **-0.004**. This is the slide-37 number, and it is a coverage effect.
- **External check (descriptive only):**
  - Every post-fix Kaggle submission has private within **0.0067** of its CV.
  - U1: CV 0.7906, private 0.7908.
- **Adaptation was tried, not adopted:**
  - In the pilot (20% sample, fold 1), adversarial importance weights **lowered** AUROC by 0.024.
  - The weights left an effective sample of 15%.

**口頭回答稿 (about 100 s)**

謝謝老師的問題。有做對抗驗證，而且偏移是真的存在。開發時先做了 20% 抽樣、單一折的試驗，AUROC 是 0.96；這次為了回答問題又用完整資料重跑一次：把 30 萬筆訓練申請人和 4.9 萬筆測試申請人混在一起，訓練一個 LightGBM 去分辨「這筆是 train 還是 test」，只用申請表欄位、五折交叉驗證的 AUROC 是 0.89；如果再加上六張關聯表有沒有資料的旗標，會升到 0.93，分類器裡分裂增益最大的特徵是「有沒有 bureau_balance 紀錄」，train 只有 30%，test 有 87%。

但重點是：偏移主要不是來自 Cash/Revolving 的比例。把合約類型拿掉，對抗 AUROC 只從 0.890 掉到 0.888；只看 Cash loans 也還有 0.884。真正在漂移的是貸款金額和徵信查詢次數這些欄位。

至於我們怎麼確保泛化，老實說，我們沒有針對 test 分佈去調整模型。我們做的是：固定的五折切分、所有前處理只在訓練折上 fit，避免資料洩漏；選模型只看 OOF，不看 test 或排行榜。然後事後檢查偏移會不會傷到排序能力。最終模型在 Cash loans 上 AUROC 0.790、Revolving 上 0.782。把 OOF 依照 test 的合約比例重新加權，AUROC 只從 0.7906 變成 0.7901；依 test 的資料覆蓋率重新加權，估計掉 0.004，這就是第 37 頁那個數字，它是覆蓋率造成的，不是合約類型。

事後看 Kaggle，只當描述參考：每個修正後的提交，private 和 CV 的差距都在 0.007 以內，最終模型 private 0.7908、CV 0.7906。我們也試過用對抗權重做 importance weighting，但在 20% 抽樣、單一折的試驗裡 AUROC 反而掉了 0.024，所以最終模型沒有加權。

**Evidence**
- `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json`: partA_adversarial.variants V1 to V7, partC_contract.contract_mix_reweighting, partD_cv_vs_private.
- Per-contract metrics: `.../u1_bag3_by_contract_type.csv`.
- PILOT: `results/smoke/20261205T054723Z_pilot_u2_train_test_shift/summary.json`.
- Slide-37 number: H5 `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/summary.json`: joint_gap_vs_overall.

Figure: `docs/qa/figs/qa_shift_cv_vs_private.png`.

**Likely follow-ups**
- **"When did you run it, before or after choosing the model?"**
  - The 20% pilot ran during development.
  - The full-data run is a post-hoc check made for this Q&A, after submission, so it did not influence model choice.
  - It also corrects one pilot conclusion: the pilot's "AUROC unchanged without contract type" dropped nothing (the encoded matrix has no contract-type column). The full-data 0.890 -> 0.888 supports the same conclusion properly.
- **"Why not drop the drifting features?"** Not tested. We followed the pilot result that weighting hurt, and we did not run feature-drop retraining.
- **"Is the test default rate different?"**
  - Unknown: there are no test labels.
  - Test mean PD is 0.0735 vs 0.0801 on train OOF (`results/findings/o9_psi_drift_full/psi_score.csv`).
  - If needed, an intercept (prior-shift) correction recalibrates without changing AUROC (I8).

### Q3 - How do you verify the six-table gain also holds for applicants with few records? (李嘉盛) [tailored; full analysis in Q1]

> Q3: 加入六張歷史資料表帶來最大的提升，但你們想服務的對象也包括信用紀錄很少的人。你們會怎麼驗證確定這個提升在歷史紀錄很少的申請人身上也成立?

**Slide bullets**
- **How we verified it:**
  - We re-scored the full-data ablation OOF predictions inside groups defined only by record counts (no labels).
  - We ran a paired DeLong test of **E1 (+ six tables) vs E0 (application + external)** on exactly the same applicants in each group.
  - Same folds, default 300-tree LightGBM learner.
- **The gain holds for thin files:** 1-2 records **+0.0127** (CI 0.0091 to 0.0162, p = 3e-12), against **+0.0160** for all applicants.
- **It tends to grow with history:** +0.0127 / +0.0156 / +0.0156 / +0.0173 / +0.0213 for 1-2 / 3-5 / 6-10 / 11-20 / 21+ records.
  - The middle bins overlap, and the 1-2 and 21+ CIs just touch at 0.0162.
  - No trend test was run.
- **With zero records the gain is +0.0028** (CI -0.0065 to +0.0121, p = 0.56). This is expected, because every table feature is empty for them.
- **No-bureau applicants gain the most (+0.0256, p = 3e-39).** Previous Home Credit applications partly replace the missing bureau file.

**口頭回答稿 (about 60 s)**

我們的驗證方法是：用完整資料的消融實驗 out-of-fold 預測，依照每位申請人在 bureau 和 previous application 的紀錄筆數分組，分組只用筆數、不用標籤；然後在同一群人身上，用成對的 DeLong 檢定比較「加六張表」和「不加六張表」的模型。結果是：紀錄只有一到兩筆的人，提升 0.0127，p 值是 3 乘 10 的負 12 次方，整體是 0.0160，所以提升對紀錄很少的人仍然成立，只是稍微小一點。提升大致隨紀錄筆數增加，21 筆以上是 0.0213，但中間幾組的信賴區間有重疊，我們沒有做趨勢檢定。完全沒有紀錄的人提升只有 0.003、不顯著，這是預期的，因為他們的表格特徵全部是空的。沒有聯徵紀錄的人反而提升最多，0.0256，因為 Home Credit 自己過去的申請紀錄補上了一部分資訊。

**Evidence**
- `results/findings/qa_thin_file/20261214T000000Z/deltas.csv`: rows all, thin_1_2, bin_*, no_history, no_bureau, comparison E1_minus_E0_six_tables.
- Inputs: `results/runs/20261205T065127Z_ablation_e0_e9/oof/ablation_e0.csv`, `ablation_e1.csv`.

**Likely follow-ups**
- **"The ablation uses the default learner, not U1. Does it still hold?"**
  - The E0/E1 ablation was only run with the default learner, so we compare AUROC only.
  - For the final model we report its AUROC inside each group (Q1): thin file 0.790.
- **"Is +0.0127 smaller than +0.0160 significantly?"**
  - The 1-2 CI (0.0091 to 0.0162) includes most of the overall CI (0.0146 to 0.0173), so we only say "slightly smaller".
  - We did not test the difference formally.

### Q4 - Did you test tuned U1 + class weight + Platt scaling? (簡駿騏) [full answer]

> 你們將「Class weight 雖維持相近 AUROC，但會嚴重破壞校準度（ECE 從 0.0025 變成0.2939）」列為核心貢獻，並據此在最終模型 U1 中捨棄類別權重。但觀察 35 頁表格的 ECE after Platt：使用 Class weight 搭配 Platt scaling 後，不僅保留了比 None 高一點點的 AUROC，ECE 更直接修復至 0.0022，甚至優於完全不做權重處理的 None。請問你們有進一步測試「調參後的 U1 + Class weight + Platt scaling」的組合，而不是直接捨棄 Class weight 嗎？

**Slide bullets**
- **Not before the final model.**
  - U1 was tuned without class weights, and the tuning never searched over weights.
  - For this Q&A we ran the requested combination as a **PILOT** (20% sample, 5 folds, seed 42). The full-data run has not been done.
- **Slide 35 mixes two models.**
  - The AUROC column (class weight 0.7852 vs none 0.7842) comes from the full refit.
  - "ECE after Platt" comes from an **80% refit**, with Platt fitted on the other 20%.
  - On that refit the +0.0009 does not replicate: **0.7829 vs 0.7830**, and class weight is higher in only 2/5 folds.
- **Class weight + Platt vs no weights (H2, full data):**
  - ECE is lower in 5/5 folds, but only by **0.0003** (0.0022 vs 0.0025).
  - Brier is **worse in 5/5 folds** (0.06627 vs 0.06611, p = 0.01).
  - It is still worse in 5/5 folds against no weights + Platt on the same 80% refit (0.06627 vs 0.06619).
- **PILOT on tuned U1:**
  - Class weight + Platt: AUROC **0.7700**, ECE 0.0028, Brier 0.06736.
  - Plain U1: **0.7708**, 0.0022, 0.06726.
  - AUROC delta -0.0008 (p = 0.31), with 95% CI upper bound +0.0007. There is no consistent gain.
- **U1 without weights is already calibrated:** ECE 0.0016 (seed 42) / 0.0020 (bag), Brier 0.0657.

**口頭回答稿 (about 100 s)**

謝謝老師的問題。先直接回答：在定案 U1 之前，我們沒有測過「調參後的 U1 加 class weight 加 Platt」，U1 的調參本來就不含類別權重。收到這題之後，我們補做了一個 pilot 實驗，用 20% 的樣本跑五折；完整資料版本尚未跑完。

先澄清第 35 頁的表格：表上的 AUROC 是用完整訓練折訓練的模型；而「ECE after Platt」那一欄，是另外用訓練折的 80% 重新訓練、再用剩下 20% 擬合 Platt 的模型。在這個 80% 的重新訓練上，那 +0.0009 並沒有重現：Class weight 是 0.7829，None 是 0.7830。Class weight 加 Platt 的 ECE 確實五折都比 None 低，但只低 0.0003，實務上可忽略；而同時衡量校準和鑑別力的 Brier score，反而五折都比較差。

Pilot 的結果：U1 加權重加 Platt 的 AUROC 是 0.7700，原本 U1 是 0.7708，p = 0.31；ECE 0.0028 對 0.0022，Brier 0.06736 對 0.06726。沒有一致的改善。

所以我們不用 class weight：它沒有帶來穩定、可重現的排序提升，卻需要多訓練一個校準器、多切一塊資料、上線後還要多監控一個元件。U1 不加權重，ECE 本來就只有 0.0016 到 0.0020。

**Evidence**
- H2:
  - `results/findings/h2_full_pooled/h2_pooled_arms.csv`, `h2_pooled_delong.csv`;
  - `results/findings/qa_h2_recheck/20261214T000000Z/summary.json`: paired."class_weight:auroc_platt", paired.class_weight_ece10_platt_vs_none_ece10, paired.class_weight_brier_platt_vs_none_brier, paired."class_weight:brier_platt".
- PILOT: `results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/summary.json`: pooled_oof, delong_pooled.u1_cw_platt_vs_u1_raw.
- U1: `tables/main_metrics_full.csv`.

Figure: `docs/qa/figs/qa_classweight_platt_h2.png`.

**Likely follow-ups**
- **"Platt is monotone, so why does AUROC change after Platt?"**
  - Platt does not change AUROC within a fold.
  - The post-Platt H2 model is a different model, refit on 80% of the rows. The lost 20% of training data costs AUROC (none: 0.7842 -> 0.7830).
- **"Why not just shift the intercept analytically?"**
  - PILOT: logit p - log(n_neg/n_pos) gives ECE 0.0146 and mean PD 0.066 vs observed 0.081.
  - Weighting changes the trees, not just the intercept.
- **"Will you run it on full data?"**
  - The script is ready: `scripts/qa/qa_u1_classweight_platt.py --sample-frac 1.0 --tag full --n-jobs 4`, about 4 to 6 h.
  - It was not run before the Q&A. Say so if asked.

### Q5 - Cash loans only: is ECE still about 0.002, and is approval still about 80%? (簡駿騏)

> Q5: 第 37 頁顯示，Kaggle 測試集的現金貸款占 99.1%，訓練集只有 90.5%，你們估計 AUROC 會因此降低約 0.004。80% 核准門檻和機率校準都是在訓練集的組成上決定的。如果只看現金貸款申請人，ECE 是否仍接近整體的 0.002？用同一個門檻，核准率是否仍接近 80%？

**Slide bullets**
- **Premise correction:** slide 37's -0.004 is **not** a contract-type effect. It is U1 (seed 42) OOF reweighted to the test **table coverage** (0.7899 -> 0.7859).
  - bureau_balance covers 30.0% of train vs 86.8% of test applicants.
  - Reweighting to the test **contract** mix changes AUROC by only **-0.0004**.
- **Cash loans only (train OOF, 278,232 rows): ECE 0.0018** (approx. CI 0.0013 to 0.003), similar to 0.0020 overall.
  - This is partly built in, because Cash is 90.5% of the rows.
  - Reweighted to the test mix, ECE is 0.0018 (an estimate).
  - Revolving ECE is 0.0040.
  - Cash mean PD 0.0826 vs observed 0.0835; slope 1.01.
- **Same 80% cut-off (PD < about 0.119), train OOF:** Cash approval **79.1%** (78.9 to 79.4% per fold), Revolving 88.8%, all 80.0%. Cash loans default more often (8.3% vs 5.5%).
- **Kaggle test (no labels), same cut-off:** Cash approval **81.4%** (all 81.5%). Test Cash mean PD is 0.0738 vs 0.0826 in train OOF.
  - This is not caused by averaging the fold models: each fold model alone approves 81.2 to 81.9%.
- **What we cannot say:**
  - Test ECE needs test labels, which we do not have.
  - A mix shift alone would predict 79.2% (contract) or 78.0% (coverage) approval, so the lower test PDs come from a shift *within* groups.
  - We cannot tell whether test applicants are really lower-risk or whether the model under-predicts.

**口頭回答稿 (about 100 s)**

謝謝老師的問題。先澄清一個前提：第 37 頁的 -0.004 並不是現金貸款比例造成的，這點剛才黃昱博在 Q2 也提到。-0.004 是把訓練集的 OOF 預測，依照各關聯表是否有資料的覆蓋率重新加權成測試集的樣子，主要來自 bureau_balance：訓練集只有 30% 的申請人有這張表，測試集有 87%。如果只依照合約類型重新加權，AUROC 只變動 -0.0004。

第二，在訓練集的 OOF 預測上只看現金貸款，ECE 是 0.0018，和整體的 0.0020 相近；平均預測違約機率 8.26%，實際違約率 8.35%。不過現金貸款本來就占訓練集的 90.5%，所以接近有一部分是必然的；把 OOF 依照測試集 99.1% 現金貸款重新加權，ECE 仍然是 0.0018。

第三，同一個門檻，在訓練集現金貸款的核准率是 79.1%，略低於 80%，因為現金貸款本身違約率比較高。在 Kaggle 測試集，同一個門檻核准 81.4% 的現金貸款申請人，因為測試集的預測機率整體比較低。

要誠實說明：測試集沒有標籤，所以無法計算測試集的 ECE，也無法判斷較低的機率是因為申請人真的風險較低，還是模型低估了。實務上若要維持 80% 核准率，可以直接用新申請人的分數分位數重設門檻，不需要標籤。

**Evidence:** `results/findings/qa_cash_subgroup/20261214T000000Z/`
- `group_metrics.csv`: ece10, mean_pd, default_rate, calib_slope
- `approval.csv`
- `reweighting.csv`: contract_mix, coverage
- `train_vs_test_pd.csv`
- `fold_model_test_approval.csv`

For the slide-37 number: H5 `summary.json`: joint_gap_vs_overall.

Figure: `docs/qa/figs/qa_cash_subgroup.png`.

**Likely follow-ups**
- **"Separate cut-off for Cash loans?"**
  - A Cash-only cross-fitted cut-off (0.124) approves 80.0% of Cash applicants, with a 4.45% bad rate among approved (vs 4.36% with the shared cut-off).
  - This is a business choice, not a model fix.
- **"How to keep 80% approval on test?"** Re-estimate the quantile on new applicants' scores; no labels are needed. The test 80% quantile is 0.1120 overall and 0.1125 for Cash, vs 0.1192 from train.
- **"How to fix calibration if the default rate changes?"**
  - Prior-shift (intercept) correction.
  - I8 simulated default rates of 2 to 16% by reweighting train OOF: ECE fell from 0.035-0.071 to 0.0004-0.0045. This is a simulation, not an observed shift.

### Q6 - Why does SMOTE lose AUROC but keep ECE low? (黃昱博)

> 你們在第 35 頁發現，Class Weighting、Undersampling 和 Oversampling 都會讓 Calibration 明顯變差，但 AUROC 幾乎沒有改變。不過 SMOTE 的結果剛好相反，ECE 沒有明顯惡化，但 AUROC 卻下降了約 0.0155。想請問你們是否有進一步分析造成這種差異的原因？例如，這是否與 SMOTE 產生合成樣本的方式，或是它的訓練資料設定不同(有 40k-row cap)有關？

**Slide bullets**
- **The -0.0155 comes from the 40k-row cap, not from SMOTE.**
  - New control (full data, 5 folds, same pipeline): with **no resampling on the same 40k rows**, AUROC already drops **-0.0182** vs the full fold (CI -0.0196 to -0.0169).
  - SMOTE on those rows is **+0.0028** vs no SMOTE. It is significant in only 1/5 folds and is -0.0002 (p = 0.73) at 120k, so the claim is "SMOTE does not hurt", not "SMOTE helps".
- **Breakdown:** smaller sample -0.0169, median imputation -0.0013, SMOTE +0.0028, which sums to -0.0154.
  - The direct re-run reproduces H2's -0.0155 exactly (0.768703 vs 0.784204).
- **AUROC follows the number of real rows:** 0.7659 (40k), 0.7782 (120k), 0.7842 (246k). The SMOTE points lie on the same curve.
- **Why ECE stays low (0.0046): the trees isolate the synthetic rows.**
  - Real vs synthetic rows are separable with AUROC **1.000**.
  - Synthetic rows get in-sample PD 0.996.
  - Real applicants' validation mean PD moves only from 0.074 to 0.081. For comparison: 0.29 for class weight on the same 40k, and 0.37 for class weight / ROS on the full fold.
- **So the slide-35 SMOTE row has two separate causes:**
  - the AUROC loss comes from the 40k cap;
  - the low ECE comes from synthetic-row isolation.
  - Neither means that SMOTE calibrates.

**口頭回答稿 (about 90 s)**

謝謝老師的問題，這正是我們補做的實驗。H2 裡 SMOTE 跟其他方法有兩個差別：一是只用 4 萬筆訓練資料，二是缺失值先用中位數補齊。我們用完全相同的 4 萬筆、相同的補值、相同的 LightGBM 設定，在全資料五折上做了對照組。結果：不做任何 resampling，只把訓練資料縮到 4 萬筆，AUROC 就已經下降 0.0182；其中資料量的影響是 0.0169，中位數補值大約 0.0013。在同樣的 4 萬筆上加入 SMOTE，AUROC 反而高了 0.0028，不過五折中只有一折顯著，12 萬筆時就消失了。所以 SMOTE 本身是「不傷害」，不是「有幫助」；0.0155 的損失是資料量造成的。

那為什麼 ECE 沒有變差？SMOTE 產生的合成樣本可以被樹模型完全分辨出來，區分真假樣本的 AUROC 是 1.0；合成樣本的預測 PD 是 0.996。也就是說，1:1 的平衡大多被「隔離」在假樣本上，真實申請人的平均預測機率只從 0.074 小幅升到 0.081，而 class weight 是 0.29，所以 calibration 看起來沒有變差。這不代表 SMOTE 有校準效果。總結：AUROC 下降來自 4 萬筆的上限，ECE 低來自合成樣本被模型隔離。

**Evidence:** `results/findings/qa_smote_control/20261214T000000Z/`
- `pooled_delong.csv`: size_plus_imputation_40k_vs_full, size_only_nan_40k_vs_full, imputation_only_at_40k, smote_itself_at_40k, smote_itself_at_120k, h2_smote40k_vs_none_full
- `pooled_arms.csv`: auroc_mean, ece10_mean, mean_pred_mean
- `summary.json`: smote_diagnostics_fold_mean

Original: `results/findings/h2_full_pooled/h2_pooled_delong.csv` (smote).

Figure: `docs/qa/figs/qa_smote_auroc_vs_size.png`.

**Likely follow-ups**
- **"So should you use SMOTE?"** No. At equal real data it gives no reliable gain, and it nearly doubles the training rows (73,542 vs 40,000).
- **"What makes synthetic rows separable?"**
  - One obvious signal is off-grid values. A median of 69 two-valued flag columns per synthetic row take in-between values, and every synthetic row has a non-integer count.
  - We did not test which signal the trees use (no rounded-SMOTE arm).
- **"What about SMOTENC / Borderline-SMOTE / ADASYN?"**
  - Not run by us. Only plain SMOTE (k = 5, unscaled) was tested, on the default learner.
  - A team member's SMOTENC run (also with a 40k cap) showed -0.0283 (`results/smoke/20261205T115542Z_pilot_h2_imbalance_calibration/h2_teammate_stage2_deltas.csv` row 12; not re-run).

### Q7 - At 80% approval, how many more defaulters does U1 catch than default LightGBM? Asymmetric costs? (李嘉盛)

> Q7：第 5 頁說風險排序進步一點就能避免可觀的違約損失。以 80% 核准率來看，最終模型比預設 LightGBM 多抓到多少違約？有沒有考慮核准錯人和拒絕錯人的成本不同？

**Slide bullets**
- **At 80% approval**, the report's cut-off is applied per fold: the 80th percentile of the other four folds' scores, with no labels involved.
  - U1 bag rejects **14,246** of 24,825 defaulters; default LightGBM rejects **13,975**.
  - That is **+271** (bootstrap CI 191 to 350), **+88 per 100k applicants** (CI 62 to 114). U1 is ahead in all 5 folds.
  - In relative terms it is +1.9%: sensitivity 56.3% -> 57.4% (+1.1 pp).
- **Fewer defaulters are approved:** 10,579 vs 10,850, and the default rate among approved falls from 4.41% to 4.30%.
  - Exposure of approved defaulters falls by 218 M AMT_CREDIT (CI 166 to 272 M). This is exposure, not loss.
- **Asymmetric costs are already in the report (U8):**
  - Approving a defaulter costs LGD x credit; rejecting a good applicant costs margin x credit.
  - In all 4 assumed cells, U1 seed 42 earns **+46.9 M to +93.2 M** more cross-fitted profit than default LightGBM, and every CI is above 0.
- **Added for this Q&A:** a cost ratio c = cost(approve a defaulter) / cost(reject a good applicant), at c = 1, 3, 5, 10, 20.
  - U1 has the lower expected cost at every c, both at 80% approval and at the cost-optimal cut-off.
  - Example: c = 10 at the optimum gives -989 per 100k (CI -1,249 to -743).
- **c moves the threshold, not the model ranking.** U1's cost-optimal approval rate is 99 / 94 / 86 / 73 / 52% for c = 1 / 3 / 5 / 10 / 20.

**口頭回答稿 (about 100 s)**

謝謝老師的問題。我們用全部 307,511 筆訓練資料的 out-of-fold 預測，兩個模型各自設定 80% 核准率的門檻，門檻是其他四個 fold 預測分數的第 80 百分位，不用任何標籤。

在 24,825 位違約者中，最終模型拒絕了 14,246 位，預設 LightGBM 拒絕了 13,975 位，所以多抓到 271 位，95% 信賴區間 191 到 350 位，換算每十萬位申請人大約多抓 88 位，五個 fold 每一折都是最終模型比較多。被核准者的違約率從 4.41% 降到 4.30%。所以第 5 頁的方向是對的，但量級是相對多抓約 1.9%，抓到率從 56.3% 提高到 57.4%，不是很戲劇性的改善。

第二個問題，有考慮。報告裡的 U8 利潤分析本身就是不對稱成本：核准一位違約者損失 LGD 乘以貸款額，拒絕一位好客戶只是少賺利差。在四組假設下，最終模型的交叉驗證利潤都比預設 LightGBM 高 0.47 億到 0.93 億，信賴區間都不含 0。我們這次也補做了成本比 c 的分析，c 取 1 到 20，每一個值最終模型的期望成本都比較低。成本比改變的是最佳門檻，c 越大，最佳核准率越低，從 99% 降到約 52%，但不改變模型的排名。

**Evidence**
- `results/findings/qa_cost_80/20261214T000000Z/`:
  - `approve80_counts.csv`;
  - `diffs_vs_default_lgbm_bootstrap.csv`: crossfit80 u1_bag3 caught_defaulters, caught_per_100k_applicants, exposure_approved_defaulters, crossfit_opt_c10;
  - `asymmetric_cost.csv`: crossfit_opt approval_rate.
- U8: `results/runs/20261205T161458Z_u8_profit_curve_full/profit_diffs_bootstrap.csv`: crossfit_profit.

Figure: `docs/qa/figs/qa_cost_80_cost_curves.png`.

**Likely follow-ups**
- **"Is 271 a lot?"**
  - It is moderate but consistent: all 5 folds and every c point the same way.
  - It comes at no extra rejections of good applicants (47,540 -> 47,259 good applicants rejected).
- **"Why not approve 73% (optimal at c = 10)?"** The right approval rate depends on the business's cost ratio. 80% is a fixed, reportable operating point, not a profit-optimal one.
- **"Does class weighting matter for cost rules?"**
  - Not for quota cut-offs, which use only the ranking.
  - It does matter for "approve if PD < 1/(1+c)": the raw class-weighted model approves only 5.8% at c = 10 and must be Platt-recalibrated first (then 71.0%).
  - The fair calibrated-vs-calibrated gap is -913 per 100k.

### Q8 - Why not use class weight, given Platt brings ECE back to 0.0022? (簡駿騏) [tailored; full analysis in Q4]

> Q8. 實驗顯示，加入 Class Weight 後，AUROC 略有提升，但 ECE 明顯惡化。然而，經過 Platt Scaling 後，ECE 又能降至 0.0022。為什麼最終選擇不使用 Class Weight？

**Slide bullets**
- **The AUROC "gain" is small and not robust.**
  - It is +0.0009 on the default learner: approximate p = 0.006, but significant in only 2/5 folds, with paired t over folds p = 0.08.
  - It does not replicate on the 80% refit used for Platt (0.7829 vs 0.7830) or on tuned U1 (PILOT: -0.0008, p = 0.31).
- **After Platt, ECE improves by a negligible 0.0003, and Brier gets worse.**
  - ECE 0.0022 vs 0.0025.
  - Brier 0.06627 vs 0.06611, worse in 5/5 folds. It is also worse than no weights + Platt on the same refit.
- **Class weight + Platt costs more:**
  - a second fitted model (the calibrator);
  - held-out data to fit it;
  - one more component to monitor.
  - All of this only undoes a distortion that we added ourselves.
- **U1 without weights is calibrated as trained:** ECE 0.0016 (seed 42) / 0.0020 (bag). Any recall target can be reached by moving the threshold instead.

**口頭回答稿 (about 60 s)**

不用 class weight 的原因有三個。第一，它帶來的 AUROC 提升很小、也不穩定：在預設模型上只有 +0.0009，五折中只有兩折顯著；在 Platt 需要的 80% 重新訓練上沒有重現，在調參後的 U1 pilot 上也沒有提升。第二，加權再做 Platt，ECE 只比不加權低 0.0003，可以忽略，但 Brier score 五折都變差。第三，它需要多訓練一個校準器、多切一塊資料、上線後多監控一個元件，只是為了修正我們自己加進去的偏移。U1 不加權重，ECE 本來就是 0.0016 到 0.0020；如果業務需要更高的違約抓到率，直接移動門檻就可以，不需要扭曲機率。

**Evidence:** as in Q4. In addition, PILOT PR-AUC is 0.2515 with weights (raw) vs 0.2522 without (`results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/summary.json`: pooled_oof.u1_cw_raw.pr_auc, u1_raw.pr_auc).

**Likely follow-ups:** see Q4. If asked "is it worse or just not better?", answer "not better". The pilot shows no consistent gain; that is not the same as proving there is no gain (in fold 1, class weight had the higher AUROC: 0.7749 vs 0.7697).

### Q9 - Can the model identify risk for applicants with no credit, loan or transaction history at all? (李嘉盛) [tailored; full analysis in Q1]

> Q9: 研究動機提到希望解決缺乏信用紀錄（Unbanked）族群的信用風險評估問題，但模型最大的效能提升來自六張歷史關聯表。想請問對於完全缺乏過往信用、貸款及交易紀錄的申請人，模型是否仍具備足夠的違約風險辨識能力?

**Slide bullets**
- **"Completely no history" in our data** means no row in any of the six tables. That is 2,200 training applicants (0.72%; 157 defaults) and 160 test applicants (0.33%).
- **The model still ranks them: U1 AUROC 0.828 [0.799, 0.858].** We claim "not worse than overall (0.791)", because the CI is wide (fold SD 0.028).
  - PR-AUC is 0.308, 4.3 times their base rate.
- **The signal comes from the application form plus external scores:**
  - EXT_SOURCE_2 is present for 99.2% of them (AUROC 0.725 alone).
  - U1 beats the EXT average by +0.078 (p = 2e-9).
  - The six-table gain for them is +0.0028 (p = 0.56), as expected.
- **Decision quality at 80% approval:**
  - 86.7% approved, with a 4.5% default rate among approved (4.3% overall).
  - Only 45% of their defaulters are rejected (57% overall).
  - They are slightly under-predicted: 138 expected vs 157 observed defaults, z = 1.73, not significant.
- **Truly "unbanked" (no history and no external score): only 16 applicants, 0 defaults. We cannot evaluate them.**
  - Home Credit's data only cover granted loans, so this is a limit of the dataset, not something our model can fix.

**口頭回答稿 (about 70 s)**

我們把「完全沒有紀錄」定義為六張表都沒有任何一筆資料，訓練集有 2,200 人，約 0.7%，測試集 160 人。最終模型在這群人上的 AUROC 是 0.83，信賴區間 0.80 到 0.86，所以模型仍然有辨識能力，至少不比整體的 0.79 差；但樣本小，我們不會說它比較好。他們的預測主要靠申請表和外部信用分數，99% 的人有 EXT_SOURCE_2；我們的模型比只用外部分數平均高 0.078，而且顯著。要誠實說明兩點：第一，在 80% 核准門檻下，他們的違約者只有 45% 被擋下，整體是 57%，而且違約數略被低估，雖然不顯著。第二，這不等於真正的 unbanked：同時沒有歷史紀錄、也沒有任何外部分數的只有 16 人、0 位違約，我們無法評估。真正服務 unbanked 族群，需要替代資料，這是資料集本身的限制。

**Evidence:** `results/findings/qa_thin_file/20261214T000000Z/`
- `groups.csv`: no_history (u1_auroc, u1_pr_auc, u1_pr_auc_over_base_rate, u1_approval_rate_at80, u1_share_defaulters_rejected, u1_expected_defaults, u1_calib_large_z, n_all_EXT_missing_train)
- `univariate.csv`
- `deltas.csv`

**Likely follow-ups**
- **"What alternative data would you add?"**
  - Out of scope for this dataset. Our external-data experiment (slide 36: rebuilt +0.00005, p = 0.86) showed that only coarse OCCUPATION_TYPE joins were possible.
  - Applicant-level alternative data (e.g. utility or telecom payments) would be needed. We did not test this.
- **"Is the model fair to them?"**
  - They are approved more often than average (86.7%), but fewer of their defaulters are caught.
  - It is a trade-off for the lender, not an access barrier for the applicants.

---

## D. General preparation: other questions the instructor may ask

| # | Likely question | One-line answer | Source |
|---|---|---|---|
| 1 | Why did the prototypes not help? | **No significant gain on either learner.** In the full-data ablation, E3 to E7 each change AUROC by less than 0.0004 (p >= 0.24). On tuned U1 the blocks change it by +0.0001 (E4), -0.0004 (E5, Holm p = 0.38) and +0.0000 (G1). The three U1 seeds differ by up to 0.0004, so all of this is within seed noise. **Why:** the geometry diagnostic shows defaulters are shifted, not clustered (LDA AUROC 0.752, Fisher ratio 0.438; 20% sample, fold 1, pilot). | `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv`; `results/runs/20261206T064739Z_ablation_u1/ablation_u1_summary.csv`; `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv` |
| 2 | Adaptive FL-Median opened only about 2 medoids per class. Is the method broken? | **No, but the full-data ablation did not test it well.** With opening cost lambda = 0.30 it opens 1.8 (non-default) and 2.0 (default) medoids on average. E5's 13.8/14.0 count includes the 12 fixed-K medoids. Adding the block changes AUROC by -0.00004 (p = 0.89). Only lambda = 0.30 was used there, and no count-matched comparison was run, so we cannot judge adaptive medoid selection itself. | `report/latex/sections/06_results.tex` (E5 paragraph, line 135); `ablation_e0_e9.csv`: E4/E5 n_prototypes_c0/c1, E5 delta_AUROC, delong_p |
| 3 | Do CV and the leaderboard agree? Did you tune on the LB? | **They agree, and we never used the LB for selection.** Every post-fix submission has private within 0.0067 of its CV. U1: CV 0.79056, private 0.79078. The LB was descriptive only; the selection rule (highest pooled OOF AUROC) was fixed in advance (slide 21). The early prototype uploads (private 0.55 / 0.51) predate the scaling fix; after the fix they score 0.69862 / 0.75709. | `tables/kaggle_submissions.csv`; `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json`: partD_cv_vs_private |
| 4 | Why 0.791 when the top-10 reach 0.804? | **The top entries are an upper reference, not a like-for-like comparison.** Top-10 private range is 0.80354 to 0.80570; they use large ensembles and heavy feature engineering (slide 28). Our goal was a leakage-controlled, paired comparison of methods. Our gap to rank 10 is about 0.013. | `results/findings/u9_cv_vs_kaggle_gap_full/summary.json`: top10_private_range; `tables/kaggle_top10_private_lb.csv` |
| 5 | Is the model fair, e.g. by gender? | **Ranking is similar, approval is not, and fixing one gap opens another.** With one cut-off, AUROC is 0.790 (women) vs 0.780 (men), but approval is 83.7% vs 72.8% (base default rates 7.0% vs 10.1%). Equalising approval removes the 11-point gap but raises the gap in default rate among approved from 1.0 to 2.2 points and costs -59 M profit [-84, -34]. The criteria conflict, so we do not recommend one. | `results/runs/20261205T161414Z_findings_h7_fairness/h7_subgroups.csv`; `results/findings/d2_fair_thresholds/20261206T013914Z/d2_policies.csv`, `d2_diffs_vs_single.csv` |
| 6 | E8 (GBDT average) is significant at p < 1e-17. Why do you call it noise? | **DeLong ignores seed variance.** DeLong conditions on the fitted models and does not include training (seed) variance. Seed SD of AUROC is 0.0014 (default) / 0.0009 (tuned) (pilot: 20% sample, one fold). E8's +0.0011 is below twice the seed SD, as are all ten ablation steps E3 to E9 and G1 to G3. | `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_seed_stats.csv`, `h1_comparison.csv`; `report/latex/sections/06_results.tex` line 604 |
| 7 | Is U1 just a better-tuned baseline? Where is the novelty? | **Yes, U1 is a tuned baseline; our contribution is the evaluation (slide 38).** U1 beats default LightGBM at every training size, but its lead shrinks with data: +0.0235 at 5%, +0.0055 [0.0048, 0.0062] at 100%. The contribution is the leakage-controlled evaluation and the negative results (prototypes, external data, imbalance and calibration). | `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv` |
| 8 | Could duplicate borrowers leak across folds? | **Not measurably.** There are 588 same-borrower pairs (1,176 rows, 0.38%), 457 of them split across folds. Group-aware folds change AUROC by 0.0022 (p = 0.15, 20% sample pilot), so we found no significant leakage effect. | slide 40; report limitation section |

---

## E. Slide-text issues the team should know about before Tuesday

These are places where our own deck could invite a follow-up. Correct them orally if asked, or fix them in the deck.
- **Slide 37.** "Test set is shifted toward Cash loans" and "Reweighting to test coverage lowers AUROC by 0.004" sit next to each other and read as cause and effect. They are separate findings: the contract mix gives -0.0004, coverage gives -0.004 (Q2, Q5).
- **Slide 38 / slide 35.** The SMOTE row ("reducing AUROC by 0.0155") is the 40k-row cap, not SMOTE itself (Q6).
- **Slide 35.** The AUROC column and the "ECE after Platt" column come from different fits: full refit vs 80% refit (Q4).
- **Slide 8.** "+0.0009" for class weighting is correct for the default learner, but it is significant in only 2/5 folds (Q4, Q8).
- **Slide 5.** "Even a small gain in risk ranking avoids substantial default losses" has no number. Our number is +271 defaulters (+88 per 100k) at 80% approval (Q7).
- **Report, not slides:**
  - `report/latex/sections/06_results.tex` around line 526 and `07_conclusion.tex` line 184 cite the pilot's "0.960 unchanged without contract-type columns". That drop was a no-op; cite the full-data 0.890 -> 0.888 instead.
  - `06_results.tex` line 629 ("we did not investigate the cause" of the SMOTE loss) can now cite the Q6 control.
