# Likely live Q&A: evaluation and statistical testing (lens: evaluation_testing)

Prepared 2026-12-14 for the live Q&A on 2026-12-15. Lens: a strict TA asking about how we evaluated and how we tested significance.
This file does **not** repeat the written TA questions already answered in `docs/qa/QA_PREP.md` and `docs/qa/qa_*.md` (thin-file applicants, train/test shift, class weight + Platt, cash-loan subgroup, SMOTE, cost at 80% approval). It picks up from those answers only where a follow-up is likely.

Rules used: every number comes from a repo file named under "Evidence". "Pilot" means a sampled run, and is always labelled. Where we did not test something, the answer says so, gives the reason and says what we would do next.

Slide numbers refer to the deck as uploaded (deck text, page numbers 1-42).

## Speaker summary

| # | Question (short) | Likelihood | Speaker |
|---|---|---|---|
| 1 | What does a DeLong p-value on pooled OOF actually test? | High | 黃昱博 |
| 2 | One fixed split, mostly one seed, no repeated CV: how reliable is a 0.0007 gap? | High | 李嘉盛 |
| 3 | How do you know there is no leakage? | High | 黃昱博 |
| 4 | Why AUROC for selection? What do the other metrics say? | High | 李嘉盛 |
| 5 | Many tests, little multiplicity correction | High | 簡駿騏 |
| 6 | E2 (+0.0012) is inside your own seed-noise band | Medium | 簡駿騏 |
| 7 | Thresholds without validation labels: why two rules, why F1, why 80%? | Medium | 黃昱博 |
| 8 | "No gain" for prototypes: absence of evidence or evidence of absence? | Medium | 黃昱博 |
| 9 | Same-borrower duplicates: could your check have found leakage at all? | Medium | 李嘉盛 |
| 10 | ECE with 10 equal-width bins at an 8% base rate | Medium | 簡駿騏 |
| 11 | Slide 35 uses a "fixed-effect combination of per-fold DeLong tests". Why? | Medium | 簡駿騏 |
| 12 | Does CV-LB agreement show you did not overfit? | Medium | 李嘉盛 |
| 13 | Pooled OOF AUROC vs fold mean; fold SD 0.004 vs gaps of 0.0007 | Low-Medium | 簡駿騏 |
| 14 | Pilots on 20% of one fold decided what ran in full: false negatives, selection bias? | Low-Medium | 黃昱博 |

Count: 黃昱博 5 (Q1, Q3, Q7, Q8, Q14), 簡駿騏 5 (Q5, Q6, Q10, Q11, Q13), 李嘉盛 4 (Q2, Q4, Q9, Q12).

---

## Q1. What does your DeLong p-value on pooled OOF predictions actually test?

**(a) Question**
- 中文：你們把五個 fold 的 OOF 預測合併起來做 DeLong 檢定。這五個 fold 是不同的模型，DeLong 的獨立性假設還成立嗎？它的 p 值到底檢定了什麼？
- English: You pool OOF predictions from five different fold models and run DeLong. Does its independence assumption hold, and what does the p-value actually test?

**(b) Likelihood: High.** Paired DeLong is the significance tool on slides 8, 22, 29, 34 and 36, and slide 34 already shows the tension: "E8: +0.0011 (DeLong p < 1e-17, but within seed noise)".

**(c) Answer**
DeLong treats the fitted score functions as fixed. Its variance only covers which applicants happen to be in the 307,511 OOF rows. It does not cover training randomness (seed, which rows trained each fold model), so its p-values are conditional on the models we fitted. That is why E8 (+0.0011) has p < 1e-17 yet sits below twice the seed SD we measured in a pilot (0.0014 default / 0.0009 tuned, 7 seeds, 20% sample, fold 1). We therefore read a result as robust only if it is both DeLong-significant and clearly larger than the seed spread: E1 (+0.0160) and U1 vs default LightGBM (+0.0055 [0.0048, 0.0062], p = 8e-53) pass, E8 does not.

**(d) 口頭回答（約 50 秒）**
DeLong 檢定把訓練好的模型當成固定的，它的變異只來自「哪些申請人剛好在這 307,511 筆 OOF 裡」，不包含訓練時的隨機性，例如 seed，或某個 fold 是用哪些資料訓練的。所以它的 p 值是「在這組已訓練好的模型下」的結論。這也是為什麼 E8 的 +0.0011，DeLong p 值小於 10 的負 17 次方，但我們在投影片上仍說它落在 seed noise 裡：在一個 pilot（20% 樣本、fold 1、7 個 seed）中，seed 的標準差是 0.0014 和 0.0009，E8 小於兩倍標準差。我們的判讀規則是：DeLong 顯著、而且明顯大於 seed 變異，才算穩健。六張表的 +0.0160，以及 U1 比預設 LightGBM 高 0.0055，都符合這個規則。

**(e) Evidence**
- E8 delta 0.001056, p 3.70e-18; E1 delta 0.015954, p 3.49e-125: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (delta_AUROC, delong_p)
- Seed SD 0.00135 (default) / 0.00090 (U1), 7 seeds: `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_seed_stats.csv` (sd)
- U1 - LightGBM +0.005522 [0.004815, 0.006230], p 8.05e-53: `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv` (fraction 1.0)
- DeLong implementation (fast midrank, paired): `src/metrics.py:162` (`delong_test`)
- Report states the conditional interpretation: `report/latex/sections/06_results.tex:606`

**(f) Risky follow-up and how to handle it**
- *"Then why not a test that includes training variance, like Nadeau-Bengio corrected t-test or repeated CV?"* Say plainly: we did not run one. Repeated 3x5 CV was planned for the top 3 models and not run because of CPU time (Q2). Our substitute is the seed-noise scale check, and the report calls it "a scale check, not a test" (`06_results.tex:608`).
- *"Rows are not independent either (same borrower twice)."* Only 588 pairs (0.38% of rows) match our key (Q9), so the effect on the DeLong variance is small. We did not correct for it.
- Do not claim DeLong "proves" E8 is a real gain.

**(g) Speaker:** 黃昱博 (evaluation design)

---

## Q2. One fixed split, mostly one seed, and no repeated CV: how reliable is a difference like 0.0007?

**(a) Question**
- 中文：你們所有實驗只用一組固定的 5-fold 切分，大部分比較也只有一個 seed，計畫中的 3×5 重複交叉驗證也沒做。這樣 0.0007 這種差距可信嗎？
- English: Everything uses one fixed 5-fold split, most comparisons one seed, and the planned 3x5 repeated CV was not run. How reliable is a 0.0007 difference?

**(b) Likelihood: High.** This is a course common issue: "Result Reliability: 效能差距小或變異明顯時，補充 Multi-seed、Mean ± SD" (Progress Review Common Issues p.6). Slide 40 also lists "most comparisons use one seed" as a limitation.

**(c) Answer**
The fixed split is on purpose. Every model is scored on the same 307,511 rows, so comparisons are paired, and paired differences are far less noisy than the models' AUROCs. For example, U1 beats default LightGBM in all five folds (+0.0036 to +0.0062), even though U1's own fold AUROC moves between 0.7865 and 0.7956. For the final model we do have seed replication: three U1 seeds give 0.78988 / 0.79010 / 0.78966 (range 0.0004), and the bag adds +0.00069 [0.00045, 0.00092] over seed 42. Repeated 3x5 CV was planned for the top 3 models (plan §Phase 2) but not run, because one U1 seed takes 5,451 s of fit time for five folds, plus the feature pipeline, on our single CPU machine. With more time, it is the first thing we would run.

**(d) 口頭回答（約 55 秒）**
固定切分是刻意的設計：所有模型都在同樣的 307,511 筆資料上評估，所以比較是成對的，成對差異的變異比單一模型的 AUROC 小很多。舉例來說，U1 在五個 fold 都贏預設 LightGBM，差距 0.0036 到 0.0062，但 U1 自己每個 fold 的 AUROC 是從 0.7865 到 0.7956。最終模型我們有做多個 seed：三個 seed 分別是 0.78988、0.79010、0.78966，差距只有 0.0004；三個 seed 平均起來比 seed 42 高 0.00069，信賴區間不含 0。3×5 重複交叉驗證原本有規劃，但沒有跑，原因是運算資源：只用一台 CPU，U1 單一 seed 跑五個 fold 光是訓練就要 5,451 秒，還沒算特徵處理。如果有更多時間，這是我們第一個要補的實驗。

**(e) Evidence**
- Per-fold AUROC (U1 vs LightGBM), folds 1-5: `results/runs/20261205T113854Z_run_experiments_baselines/fold_metrics.csv` (AUROC; rows "LightGBM tuned (U1) (All Features)" 0.78651 / 0.79565 / 0.78786 / 0.79289 / 0.78659; "LightGBM (All Features)" 0.78289 / 0.78942 / 0.78211 / 0.78714 / 0.78035). Per-fold differences computed from these rows.
- Seeds 0.789878 / 0.790096 / 0.789662; bag delta 0.000685 [0.000449, 0.000922], p 1.38e-8: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json` (oof_auroc_u1_seed*, delong_bag_vs_first_seed)
- 3x5 planned: `docs/CLAUDE_CODE_FINAL_PLAN.md:192`; still pending: `report/latex/sections/05_experimental_setting.tex:193`; not run: `report/latex/sections/07_conclusion.tex:200`
- Fit time one U1 seed 5,450.78 s, feature pipeline 5,231 s (five folds): `results/findings/o10_cost_pareto_full/cost_pareto.csv` (fit_seconds_total, feature_seconds_total); timings only accurate to a factor of about 2-3 (shared machine), `07_conclusion.tex:202`

**(f) Risky follow-up and how to handle it**
- *"Then all your ablation steps are single-seed."* Yes, R4 is seed 42 only. That is why steps E3-E9 and G1-G3 are reported as "no measurable gain" and not as "worse" (Q6, Q8).
- *"Could another split flip the ranking?"* For U1 vs default LightGBM, not plausibly: the paired gap is positive in 5/5 folds and is about 4 times the larger pilot seed SD (0.0055 / 0.00135). For close pairs such as stacked L2 vs XGBoost (0.7856 vs 0.7848), we do not claim an order (Q12).
- Do not say "repeated CV would give the same result". We did not run it.

**(g) Speaker:** 李嘉盛 (limitation on slide 40)

---

## Q3. How do you know there is no leakage? Your shuffled-label check was only a 5% sample.

**(a) Question**
- 中文：你們說評估流程沒有資料洩漏，有什麼證據？打亂標籤的檢查只用了 5% 樣本，夠嗎？
- English: What is your evidence that the pipeline does not leak? The shuffled-label check used only a 5% sample. Is that enough?

**(b) Likelihood: High.** Leakage is the first item of the course Experimental Setting checklist (Progress Review Common Issues p.3). Slides 16, 18 and 29 claim "Validation labels never fit models or pick thresholds". We have target-derived features (target encoding, a 500-neighbour default rate), which a TA will probe.

**(c) Answer**
We have three kinds of evidence. (1) Design and audit: every fitted step is fitted on outer-training rows only. Target encodings are cross-fitted on an inner 5-fold split, and the neighbour default rate on an inner 3-fold split. An audit of 22 pipeline steps found no target leakage in the main CV path. The in-sample defects it did find were all in second-level or reporting code (ablation E9 stacker, E4-E7 prototype features, Kaggle blend, OC-SVM boundary and prototype calibrators), and they were fixed by cross-fitting before the full runs. (2) Shuffled labels through the real pipeline give pooled AUROC 0.485 / 0.496 / 0.519 (mean 0.500), against 0.733 with true labels. This is a 5% pilot with 15,375 rows, so it only catches large leaks. (3) To size a small leak on full data, FE5 leaked deliberately through the five label-derived encoder columns: fitting them on all rows, validation labels included, inflates AUROC by only +0.0027 [0.0021, 0.0033]. FE5 bounds leaks through those encoders only, not every conceivable leak.

**(d) 口頭回答（約 60 秒）**
我們有三層證據。第一是設計加稽核：所有需要擬合的步驟，例如插補、縮放、target encoding，都只用外層訓練資料；target encoding 用內層 5-fold、鄰居違約率用內層 3-fold 交叉擬合，每一筆資料都看不到自己的標籤。我們稽核了 22 個擬合步驟，主要 CV 流程沒有 target leakage；找到的 in-sample 問題都在第二層或報表程式，例如消融實驗的 stacker、原型特徵、Kaggle blend 和校準器，都在 full-data 實驗前改成交叉擬合。第二是打亂標籤測試：把標籤打亂後跑完整流程，三次 AUROC 是 0.485、0.496、0.519，平均 0.500；真實標籤是 0.733。但要老實說，這是 5% 樣本的 pilot，只能抓到大的洩漏。第三，為了量化小洩漏，我們在全資料上故意洩漏：讓五個用到標籤的 encoder 欄位也用驗證集標籤去擬合，AUROC 只會被灌高 0.0027。所以就算這些 encoder 有漏網之魚，量級也很小；不過這只涵蓋 encoder 這條路徑，不是證明所有地方都沒有洩漏。

**(e) Evidence**
- Audit of 22 steps, no target leakage in main CV path; in-sample defects P0-03-13/14/15/16/18: `audit/01_audit_report.md:23-27` (summary) and `:55-76` (P0-03-1 to P0-03-22); fixes in commits 23ab5e2, 478757c, 2ec38a0 (`audit/STATUS.md:21`)
- FE5 arm definitions (five label-derived columns; arm b = maps fitted on all rows): `report/latex/sections/results/r_features_cost.tex:84-85`
- Target encoding inner 5-fold, smoothing 20: `audit/01_audit_report.md:187` (P0-03-6); neighbour mean inner 3-fold: `:189` (P0-03-8)
- Shuffled labels: perm42/43/44 pooled AUROC 0.48506 / 0.49645 / 0.51873, mean 0.50008, true 0.73277, n_rows 15,375, sample_frac 0.05: `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json`
- FE5: a_fold_safe auroc_pooled 0.785121; b_both pooled_delta_vs_a 0.002706 [0.002065, 0.003346], p 1.29e-16; b_knn 0.002572; b_te 0.000384 (p 0.137): `results/findings/fe5_leaky_te_full/fe5_summary_arms.csv`
- Inference parity (validation via the Kaggle inference path equals the training loop): max abs diff 5.9e-8: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json` (parity_vs_r1)

**(f) Risky follow-up and how to handle it**
- *"perm44 gave 0.519 with p = 0.03. Isn't that a leak?"* Unadjusted p = 0.0298. Times 3 seeds (Bonferroni) gives 0.089, not significant, and the mean over the three runs is 0.500. The run's SE is about 0.0086, so this check has no power against a leak of 0.003. FE5 is the check that measures a leak of that size.
- *"Why not run the shuffled check on full data?"* Checkpoint C put the full shuffled-label run in the "skip" row with the reason "negative or already answered", since the pilot had passed (`audit/checkpoint_c.md:35`, `:16`); the CPU budget went to the approved full-data runs (`:37`). We would add it as a unit test on a fixed sample.
- *"Look-ahead bias?"* The audit found every time column used has max <= 0, i.e. before the application. There is one caveat: 17 bureau rows have DAYS_CREDIT_UPDATE > 0, so a few bureau snapshots may postdate the application (`audit/01_audit_report.md:204`, R3.2-4). Mention it if pressed.

**(g) Speaker:** 黃昱博 (data preparation, leakage-free pipeline)

---

## Q4. Why is AUROC your selection metric? Would PR-AUC, Brier or a business metric pick a different model?

**(a) Question**
- 中文：違約率只有 8%，為什麼用 AUROC 選模型而不是 PR-AUC、Brier 或利潤？換一個指標，最終模型會不會不一樣？
- English: With 8% defaults, why select by AUROC rather than PR-AUC, Brier or profit? Would another metric pick a different final model?

**(b) Likelihood: High.** It is in the Proposal Common Issues ("Evaluation Metrics: Class Imbalance, Accuracy, AUROC, F1, PR-AUC"). Slide 11 lists seven metrics and slide 21 says "Pre-registered rule: highest pooled OOF AUROC".

**(c) Answer**
AUROC measures ranking. It does not depend on the base rate or on a threshold, and it is the competition metric, so it fits a model whose job is to rank applicants and lets us compare with the Kaggle leaderboard. The choice does not drive the result: the U1 bag is best on AUROC (0.7906), Gini, PR-AUC (0.283, 3.5 times the 0.081 no-skill level), KS (0.438), Brier (0.0657), F1 (0.341), MCC (0.277) and sensitivity at 80% approval (0.574). It is not best only on ECE (0.0020 vs 0.0003 for the stacked model), and every ECE below 0.005 is negligible in practice. Under the assumed loan economics, U1 (seed 42 in that run) also has the highest cross-fitted profit in all four margin/LGD cells. Since probabilities matter for pricing, we report Brier and ECE alongside AUROC, and that is how we found that the class-weighted models are mis-calibrated (ECE 0.295) even though their AUROC is close.

**(d) 口頭回答（約 50 秒）**
AUROC 衡量的是排序能力，不受違約率和門檻影響，也是 Kaggle 的官方指標，所以可以和排行榜對照。重要的是，選 AUROC 並不影響結論：最終的 U1 bag 在 AUROC、Gini、PR-AUC、KS、Brier、F1、MCC，以及 80% 核准率下的敏感度，全部都是第一。PR-AUC 是 0.283，大約是隨機水準 0.081 的 3.5 倍。唯一不是第一的是 ECE，0.0020 對 stacking 的 0.0003，但所有 ECE 都小於 0.005，實務上差異可忽略。在假設的放款經濟條件下，四種情境的利潤也都是 U1 最高。另外，我們一定同時報 Brier 和 ECE，因為貸款定價要用機率；也正是這樣，我們才發現有 class weight 的模型 AUROC 差不多，但 ECE 高達 0.295。

**(e) Evidence**
- U1 bag AUROC 0.790563, Gini 0.581126, PR-AUC 0.283412, KS 0.438358, Brier 0.065694, F1 0.340515, MCC 0.276737, Sens@80 0.573857, ECE 0.001971; stacked ECE 0.000337; LightGBM default ECE 0.295240: `tables/main_metrics_full.csv`
- Default rate 0.080729: `results/eda/eda_summary_stats.csv` (target_default_rate). The ratio 0.283 / 0.081 = 3.5 is computed from these.
- Accuracy paradox (all-negative accuracy 0.9193): `results/findings/i7_metric_choice_full/20261206T015043Z/metric_table.csv`
- Profit: U1 highest in all 4 cells, +46.9 M to +93.2 M vs default LightGBM: `results/runs/20261205T161458Z_u8_profit_curve_full/profit_summary.csv`, `profit_diffs_bootstrap.csv` (U8 used U1 seed 42, not the bag)

**(f) Risky follow-up and how to handle it**
- *"Then why pre-register AUROC at all if all metrics agree?"* The rule was fixed before the results so that we could not pick a metric after seeing them. That the metrics agree is something we observed afterwards.
- *"Where do the metrics disagree?"* Default LightGBM and XGBoost differ by 0.0004 in AUROC but have Brier 0.1748 vs 0.0661, and stacked L2 beats XGBoost on AUROC but not on PR-AUC (0.2757 vs 0.2760) (`report/latex/sections/results/r_all_metrics.tex`, "Where rankings differ").
- Do not say "PR-AUC is better for imbalance, so AUROC is wrong". Both are reported.

**(g) Speaker:** 李嘉盛 (problem setting, business)

---

## Q5. You ran dozens of tests. How did you handle multiple comparisons?

**(a) Question**
- 中文：你們做了很多組 DeLong 檢定（消融、外部資料、各種 pilot），只有一個地方用了 Holm 校正。怎麼處理多重比較的問題？
- English: You ran many DeLong tests (ablation, external data, pilots), and Holm correction appears in only one place. How do you handle multiple comparisons?

**(b) Likelihood: High for a statistics-minded TA.** Slide 36 shows "Holm p >= 0.38" for one family, which invites the question about the others.

**(c) Answer**
Holm was applied only to the U1 prototype-block ablation (3 comparisons), and Bonferroni only to the shuffled-label check (3 seeds). The rest of the project has no global correction. We did not pre-specify one family of tests. Our main conclusions survive any reasonable correction anyway. The positive claims have tiny p-values: E1 p = 3.5e-125, U1 vs default LightGBM p = 8e-53, bag vs single seed p = 1.4e-8. E2 (p = 0.0003) still gives 0.0034 after Bonferroni over the 12 comparisons of the ablation table. The negative claims (prototypes, external data) cannot be made "more significant" by a correction. The weakest positive number is the class-weight +0.0009 (fixed-effect p = 0.006), which slide 8 already words as "only a small AUROC change". It is significant in only 2 of 5 folds and the paired t-test gives p = 0.08, so we call it fragile, not a gain.

**(d) 口頭回答（約 55 秒）**
老實說，我們沒有對整個專案做統一的多重比較校正。Holm 只用在 U1 上的原型消融，三個比較；Bonferroni 只用在打亂標籤的三個 seed。但我們的主要結論不受校正影響。正面結論的 p 值都非常小：六張表 p 是 10 的負 125 次方，U1 對預設 LightGBM 是 10 的負 53 次方，3-seed 平均對單一 seed 是 1.4 乘 10 的負 8 次方。時間窗 E2 的 p 是 0.0003，就算對消融表 12 個比較做 Bonferroni，也還是 0.0034。負面結論，例如原型和外部資料沒有幫助，校正只會讓它們更不顯著。最脆弱的是 class weight 的 +0.0009：五個 fold 只有兩個顯著，paired t-test p 是 0.08，所以我們把它當成不穩定的結果，不當成貢獻。

**(e) Evidence**
- Holm on U1 ablation: delong_p_holm E4 1.0, E5 0.376, G1 1.0: `results/runs/20261206T064739Z_ablation_u1/ablation_u1_summary.csv`
- Bonferroni for shuffled labels (0.0298 x 3 = 0.089): `report/latex/sections/06_results.tex:581`
- E1 p 3.49e-125, E2 p 0.000283; 12 compared stages (E1-E9, G1-G3): `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (delong_p). 0.000283 x 12 = 0.0034 is computed.
- U1 vs LightGBM p 8.05e-53: `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv`; bag p 1.38e-8: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json`
- Class weight: approx_fixed_effect_p 0.00637, 2/5 folds significant: `results/findings/h2_full_pooled/h2_pooled_delong.csv`; paired t p 0.0788: `results/findings/qa_h2_recheck/20261214T000000Z/summary.json`
- The thin-file Q&A also notes there was no multiplicity correction: `docs/qa/qa_thin_file.md:108`

**(f) Risky follow-up and how to handle it**
- *"Pilots: you ran ~15 pilots and promoted the significant ones. Isn't that selection on noise?"* Yes, that is a real risk, and we saw it happen: G1 went from +0.0080 (p = 0.019, 5% smoke) to +0.0007 (p = 0.092) on full data. That is why pilots only decide what gets a full run, and only full-data numbers are claims (Q14).
- *"Then is the class-weight sentence on slide 8 a claimed gain?"* No. Slide 8 says "only a small AUROC change (+0.0009)" and the point of that row is the calibration damage (ECE 0.0025 to 0.2939). If pressed, agree it is better read as "no material ranking change".

**(g) Speaker:** 簡駿騏 (results, statistics)

---

## Q6. By your own seed-noise rule, isn't the temporal-window gain (E2, +0.0012) also noise?

**(a) Question**
- 中文：你們用「小於兩倍 seed 標準差就是雜訊」來說 E8 不算數，但 E2 時間窗的 +0.0012 也小於兩倍 seed 標準差，為什麼 E2 就算顯著貢獻？
- English: You dismiss E8 as within twice the seed SD, but E2's +0.0012 is also below twice the seed SD. Why is E2 listed as a contribution?

**(b) Likelihood: Medium.** It takes an attentive reader, but slide 8 puts "+0.0012, p = 0.0003" in the Contributions table and slide 34 calls E8 "within seed noise" one bullet later.

**(c) Answer**
That is a fair catch. E2's +0.0012 is below twice the pilot seed SD (0.0018 tuned, 0.0027 default), and the H1 check only covered the ten steps E3-E9 and G1-G3, not E2. So E2 is DeLong-significant on these models, but not confirmed across seeds, exactly like E8. There are two caveats in both directions. The seed SD comes from a 20%, one-fold pilot with application features only and "may be smaller on full data" (the three full-data U1 seeds span only 0.0004). And E2 is a single-seed result. The robust contribution is E1 (+0.0160, about 6-9 times twice the seed SD). E2 should be presented as "small, significant by DeLong, not seed-replicated".

**(d) 口頭回答（約 45 秒）**
謝謝老師，這個觀察是對的。E2 的 +0.0012 確實小於 pilot 量到的兩倍 seed 標準差，0.0018 和 0.0027；我們當時的 seed noise 檢查只涵蓋 E3 到 E9 和 G1 到 G3，沒有包含 E2。所以 E2 和 E8 一樣：DeLong 顯著，但沒有經過多個 seed 確認。也要說明兩個方向的限制：seed 標準差來自 20% 樣本、單一 fold 的 pilot，全資料可能更小，例如 U1 三個 seed 在全資料上只差 0.0004；但 E2 本身也只跑了一個 seed。真正穩健的貢獻是六張表的 +0.0160，大約是兩倍 seed 標準差的 6 到 9 倍。E2 應該描述成「小幅、DeLong 顯著、未經多 seed 驗證」。

**(e) Evidence**
- E2 delta 0.001151 [0.000529, 0.001772], p 0.000283: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv`
- two_seed_sd 0.0027008 (default) / 0.0018049 (U1); ablation_deltas_total 10: `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_comparison.csv`; item list E3-E9, G1-G3 only: `h1_items.csv`
- Caveat "seed SD may be smaller on full data": `report/latex/sections/06_results.tex:608`
- Full-data U1 seed range 0.789662-0.790096: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json`
- E1 / 2SD ratio: 0.0160 / 0.0027 = 5.9 and 0.0160 / 0.0018 = 8.8 (computed).

**(f) Risky follow-up and how to handle it**
- *"So slide 8 overstates E2?"* Yes, somewhat. Say it plainly. The insight on slide 38 already reads "almost every other step moves AUROC by 0.001 or less", which is consistent.
- Do not argue that E2 is "real because p = 0.0003". That is the same argument we rejected for E8.

**(g) Speaker:** 簡駿騏 (ablation)

---

## Q7. Thresholds "chosen without validation labels": why two different rules, why F1, and why 80% approval?

**(a) Question**
- 中文：門檻不使用驗證集標籤是好的，但 R1 模型用內層 20% holdout，其他模型用另外四個 fold 的 OOF。兩種規則下的 F1 可以直接比嗎？為什麼選 F1 和 80% 核准率？
- English: R1 models use an inner 20% holdout for the threshold, the others use the OOF scores of the other four folds. Are their F1 values comparable? And why F1 and 80% approval?

**(b) Likelihood: Medium.** Slides 18, 22 and 33 state both rules, and slide 33's footnote mixes them in one table.

**(c) Answer**
Both rules keep the scored fold's labels out of the threshold choice. They differ for a practical reason: the R6 models and the U1 bag were not re-run with an inner holdout, so for them fold k's threshold maximises F1 on the OOF predictions of the other four folds. The F1 rows on slide 33 therefore mix two threshold sources (recorded in `f1_threshold_source`), and small F1 gaps across that line should not be read. F1 is only a neutral, label-based reference point. For decisions we prefer the 80% approval point: its cut-off is the 80th percentile of the other folds' scores, uses no labels at all, and gives every model the same flag rate (20.0% for the bag), so Sens@80 compares models at equal workload. 80% is an illustrative policy, not a tuned value. U1 has the lower expected cost for every cost ratio we tried, and on a 1% grid it misses fewer defaulters at 95 of 100 approval rates, so the conclusion does not depend on picking 80%.

**(d) 口頭回答（約 55 秒）**
兩種規則都保證：被評分那個 fold 的標籤不參與選門檻。之所以有兩種，是實務原因：R6 的模型和 U1 bag 沒有重跑內層 holdout，所以第 k 折的門檻改用其他四折 OOF 預測上 F1 最大的切點。也因此第 33 頁的 F1 混了兩種門檻來源，差距很小的 F1 不應該拿來比。F1 只是參考點；決策上我們比較看重 80% 核准率這個操作點：切點是其他四折分數的第 80 百分位，完全不用標籤，而且每個模型的拒絕比例都一樣是 20%，比較 Sens@80 才公平。80% 是示範性的政策，不是調出來的；我們在 Q&A 補充分析中檢查過，在 1% 間隔的核准率網格上，U1 在 100 個核准率中有 95 個漏掉的違約者比較少，所以結論不依賴 80% 這個選擇。

**(e) Evidence**
- Two threshold sources (inner_holdout_R1 / crossfit_other_folds): `tables/main_metrics_full.csv` (f1_threshold_source); rule code `scripts/make_metrics_table.py` (crossfit_f1_thresholds, crossfit_approval_thresholds(approve=0.80)); `src/run_experiments.py` (`_inner_threshold(holdout=0.2)`)
- U1 bag fold F1 thresholds 0.155-0.178: `results/findings/i7_metric_choice_full/20261206T015043Z/summary.json` (u1_f1_thresholds_by_fold)
- Flag rate at 80% 0.200009: `tables/main_metrics_full.csv` (approve80_FlagRate)
- 95 of 100 approval rates (in-sample pooled cut-offs, 1% grid); cost ratios c = 1, 3, 5, 10, 20 all favour U1: `docs/qa/qa_cost_80.md:15`, `:48`, `:52` (from `results/findings/qa_cost_80/20261214T000000Z/`)
- I7 shows that cross-fitted F1 differs slightly from inner-holdout F1 for R1 rows: `report/latex/sections/results/r_all_metrics.tex` (I7 paragraph, last sentence)

**(f) Risky follow-up and how to handle it**
- *"The other four folds' rows were training rows of fold k's model. Isn't that a leak?"* Not directly: fold k's labels never enter the F1 search, and each of those OOF scores comes from a model that did not see that row. Be honest about one indirect path: those four folds' scores come from models whose training sets included fold k, so fold k's labels influence the threshold through the models. We judge it small (a single cut-off chosen on about 246,000 rows; n_train_mean 246,008.8 in `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv`, fraction 1.0), but we did not measure it. The 80%-approval cut-off uses no labels at all, so it has no such path. The inner-holdout rule (R1 rows) avoids it entirely.
- *"Why not optimise the threshold on profit?"* That was done in U8 under assumed economics (`r_all_metrics.tex`, U8). It is illustrative, because the margin and LGD are assumptions, not Home Credit facts.

**(g) Speaker:** 黃昱博 (evaluation design)

---

## Q8. "No gain from prototypes": is that absence of evidence or evidence of absence?

**(a) Question**
- 中文：你們把「原型方法沒有顯著提升」列為貢獻。p 值不顯著不等於沒有效果；你們的檢定有足夠的 power 嗎？
- English: You list "prototypes add no measurable gain" as a contribution. A non-significant p is not proof of no effect. Did your tests have enough power?

**(b) Likelihood: Medium.** The negative result is a headline on slides 8, 34, 36 and 39, and statisticians often ask this.

**(c) Answer**
We did not run a formal equivalence test with a margin chosen in advance, but the 95% CIs on full data are narrow enough to bound the effect. On the tuned U1, adding fixed-K prototypes gives +0.0001 [-0.0004, +0.0005], FL-Median -0.0004 [-0.0008, +0.0001], and the LDA score +0.0000 [-0.0004, +0.0005]. So any gain larger than about 0.0005 AUROC is excluded at 95%, which is smaller than what the 3-seed bag alone adds (+0.0007). The rebuilt external data has the same shape: +0.00005 [-0.0005, +0.0006]. There are two limits. Each is one seed, and the ablation tested FL-Median at a single opening cost (lambda = 0.30) on a 4,000-row-per-class subsample. So the claim is "no gain as implemented", not "prototypes can never help".

**(d) 口頭回答（約 55 秒）**
我們沒有做正式的等價檢定，也沒有事先設定等價範圍；但全資料的 95% 信賴區間夠窄，可以界定效果大小。在調好的 U1 上，加入 fixed-K 原型是 +0.0001，區間負 0.0004 到正 0.0005；FL-Median 是負 0.0004，區間到正 0.0001；LDA 分數是 0，區間到正 0.0005。換句話說，大於大約 0.0005 的提升在 95% 信心下可以排除，這比三個 seed 平均帶來的 0.0007 還小。重建的外部資料也一樣，區間負 0.0005 到正 0.0006。限制有兩個：每個比較都只有一個 seed；FL-Median 在消融裡只用一個 opening cost 0.30，而且每類只用 4,000 筆子樣本。所以我們的結論是「照這樣實作沒有提升」，不是「原型方法永遠沒用」。

**(e) Evidence**
- U1 ablation: E4 delta 9.25e-5 [-0.000362, 0.000547]; E5 -0.000362 [-0.000825, 0.000101]; G1 4.73e-5 [-0.000447, 0.000542]: `results/runs/20261206T064739Z_ablation_u1/ablation_u1_summary.csv` (delta_AUROC, delta_ci_low, delta_ci_high)
- Bag gain 0.000685: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json`
- External rebuilt vs internal 4.63e-5 [-0.000480, 0.000572], p 0.863: `results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json` (pairs.R-I)
- FL-Median lambda 0.30: `config.yaml:66` (ablation.fl_lambda), `report/latex/sections/06_results.tex:795`; 4,000 rows/class, pool 256: `report/latex/sections/07_conclusion.tex:200`, `config.yaml:69` (fl_fit_rows)
- Small-data check (U7, pilot, 1-10% of train): prototype features within +/-0.005, mixed sign: `audit/checkpoint_c.md` (U7 bullet)

**(f) Risky follow-up and how to handle it**
- *"A matched-K comparison was planned. Where is it?"* Not run (`report/latex/sections/06_results.tex:137`, resultpending: "not in the R4 run list"). The R4 E5 vs E4 comparison is cumulative, not count-matched (`06_results.tex:134`). Say it.
- *"Maybe prototypes help a weaker learner?"* In the default-LightGBM ladder they also do nothing (prototype stages E4-E7, p >= 0.39; slide 36 quotes E3-E7, p >= 0.25, which also includes the missing-indicator step E3). As standalone models they are far below the GBDTs (best 0.7381 vs 0.7844).

**(g) Speaker:** 黃昱博 (prototypes, FL-Median)

---

## Q9. Same-borrower duplicates: could your group-aware check have detected leakage at all?

**(a) Question**
- 中文：你們用 20% 樣本比較官方 folds 和 group-aware folds，差 0.0022、p = 0.15。但 20% 樣本裡到底有多少重複的人？這個檢定有能力偵測洩漏嗎？
- English: Your group-aware comparison on a 20% sample gave 0.0022, p = 0.15. How many duplicate borrowers were in that sample? Could the test detect leakage at all?

**(b) Likelihood: Medium.** It is on slide 40, and the course common issue asks that "使用者相依性不會造成資料洩漏" (Progress Review Common Issues p.3). QA_PREP §D row 8 gives only the one-line answer, so the follow-up is the likely part.

**(c) Answer**
Very little power, and we should say so. The 20% sample has only 42 duplicate rows (21 pairs, 14 split across folds). So the +0.0022 between official and group-aware folds mostly reflects two different random partitions, not duplicates. The stronger argument is size: on full data the exact key finds 588 pairs, and only 914 rows (0.30% of 307,511) sit in pairs split across folds, too few to move a pooled AUROC much. On those 42 duplicate rows the group-aware folds actually scored higher (0.853 vs 0.831), the opposite of what a leak would do, though with 10 positives that is anecdotal. Since all models share the same folds, the paired comparisons are also affected in the same way. We kept folds.csv; the cleaner design would be StratifiedGroupKFold on the match key.

**(d) 口頭回答（約 55 秒）**
老實說，這個檢定的偵測能力很低。20% 樣本裡只有 42 筆重複的資料，21 對，其中 14 對被分到不同 fold。所以官方 folds 和 group-aware folds 差 0.0022，主要反映的是兩種不同的隨機切分，而不是重複借款人。比較有說服力的是規模：全資料用精確鍵只找到 588 對，被分到不同 fold 的只有 914 筆，佔 0.30%，太少，不太可能明顯影響整體 AUROC。而且在那 42 筆重複資料上，group-aware 的 AUROC 反而比較高，0.853 對 0.831，和洩漏的方向相反，不過只有 10 個違約者，只能當參考。另外所有模型用同一組 fold，成對比較受到的影響相同。比較乾淨的做法是用 StratifiedGroupKFold，我們之後會改。

**(e) Evidence**
- Sample: sample_dup_rows_main_key 42, sample_dup_groups_main_key 21, sample_groups_split_official 14; dup_rows_only official_auroc 0.83125, group_auroc 0.853125, pos 10; delong_official_minus_group delta 0.002155 [-0.000784, 0.005094], p 0.1506: `results/smoke/20261205T054910Z_pilot_f1_same_borrower/summary.json` (part_b_sample20_cv)
- Full train: main.pairs 588, dup_rows 1,176, groups_split_across_folds 457, rows_in_split_groups 914, pair_label_agreement 0.959, test_rows_with_train_key 1: same file (part_a_full_train.main). 914 / 307,511 = 0.30% is computed.

**(f) Risky follow-up and how to handle it**
- *"Your key (birth day, ID-publish day, registration day, gender) might miss people."* Yes. The report says the key is approximate (`07_conclusion.tex:194`). A looser key (birth day + gender) matches 99.6% of rows, so it cannot be used as an identity.
- *"96% label agreement: aren't these the same loan entered twice?"* The U6 analysis says exact-key pairs look like near-duplicate same-day applications (`audit/checkpoint_c.md`, U6 bullet). If they were, cross-fold splitting is mild optimism, which brings us back to the 0.30% size argument.
- Do not claim "no leakage proven". Say "no measurable effect, low-power check".

**(g) Speaker:** 李嘉盛 (problem setting, data)

---

## Q10. ECE with 10 equal-width bins at an 8% base rate: is that a meaningful calibration measure?

**(a) Question**
- 中文：違約率只有 8%，大部分預測都小於 0.1。用 10 個等寬 bin 的 ECE 是不是大部分資料都擠在第一個 bin，看不出校準問題？
- English: With an 8% base rate most predictions are below 0.1. Doesn't 10-bin equal-width ECE put almost everything in one bin and hide miscalibration?

**(b) Likelihood: Medium.** ECE is the main number on slides 8, 35 and 39 ("0.295 vs 0.002").

**(c) Answer**
The concern is right: for the U1 bag, 231,968 of 307,511 predictions (75%) fall in the first bin [0, 0.1). That is why we did not rely on equal-width ECE alone. With 10 quantile bins (about 30,750 rows each), the Brier reliability term is 7.9e-6. ECE over 20 quantile bins is 0.0026. The logistic calibration slope is 1.014 and the intercept 0.037, all close to perfect calibration. Within the lowest quantile bin, the mean prediction is 0.0093 against an observed 0.0083. For the class-weighted LightGBM, the problem is far too large to be a binning artefact: mean PD 0.376 against a 0.081 default rate, and a reliability term of 0.108.

**(d) 口頭回答（約 45 秒）**
這個疑慮是對的：U1 bag 有 75% 的預測，也就是 231,968 筆，落在第一個 bin，0 到 0.1。所以我們沒有只看等寬 ECE。用 10 個分位數 bin、每個 bin 約三萬筆，Brier 分解的 reliability 只有 7.9 乘 10 的負 6 次方；20 個分位數 bin 的 ECE 是 0.0026；校準斜率 1.014、截距 0.037，都很接近完美校準。最低風險那個分位數 bin，平均預測 0.0093，實際違約率 0.0083。至於有 class weight 的 LightGBM，問題大到不可能是分 bin 造成的：平均預測違約率 0.376，實際只有 0.081，reliability 是 0.108。

**(e) Evidence**
- Bin 0 uniform n 231,968; quantile bin 0 mean_predicted 0.00931, observed_rate 0.00826: `results/runs/20261206T014254Z_posthoc_full/calibration.csv` (model u1_bag3)
- Reliability 7.92e-6 (quantile_10); LightGBM reliability 0.108224, mean_pd 0.375969: `results/runs/20261206T014254Z_posthoc_full/calibration_summary.csv` and `results/runs/20261205T164039Z_posthoc_full/calibration_summary.csv`
- ece_quantile20 0.002562, calib_slope 1.0136, calib_intercept 0.0370 (unweighted row): `results/findings/d3_calibration_shift/20261206T014442Z/d3_overall.csv`
- ECE definition (10 equal-width bins): `src/metrics.py:43`
- Reliability figure: `results/runs/20261206T014254Z_posthoc_full/fig_calibration.png`

**(f) Risky follow-up and how to handle it**
- *"Your ECE numbers on slide 35 are fold means, slide 33 pooled. Same thing?"* Not quite. The R2 table footnote already says the two are "close but not identical definitions" (`06_results.tex:74`). Use pooled numbers when quoting the final model.
- *"Calibrated in aggregate, but per subgroup?"* Cash 0.0018 and Revolving 0.0040 (`docs/qa/qa_shift_adversarial.md:12`). We did not run a full per-subgroup calibration table.

**(g) Speaker:** 簡駿騏 (metrics)

---

## Q11. Slide 35 says "Delta: fixed-effect combination of per-fold paired DeLong tests". Why not pooled DeLong like everywhere else?

**(a) Question**
- 中文：第 35 頁的 Δ 是把五個 fold 的 DeLong 結果做 fixed-effect 合併，和其他地方用 pooled OOF 的做法不同。為什麼？這樣合併有什麼假設？
- English: Slide 35's deltas combine per-fold DeLong tests with a fixed-effect model, unlike the pooled OOF DeLong used elsewhere. Why, and what does that assume?

**(b) Likelihood: Medium.** The footnote is printed on slide 35, which is also the slide of the written Q4/Q6 questions, so follow-ups land there.

**(c) Answer**
The H2 imbalance run did not save per-row predictions, only per-fold metrics and per-fold DeLong results. So we could not pool rows, and we combined the five fold deltas by inverse-variance weighting instead. The combination treats folds as independent, but any two training sets share most of their rows, so the combined CI is approximate and probably too narrow. That is why we also report how many folds are individually significant and a paired t-test over the five fold deltas. For class weight, for example: 2 of 5 folds significant, fixed-effect p = 0.006, paired t p = 0.08. For RUS (4/5 folds) and SMOTE (5/5), all three views agree.

**(d) 口頭回答（約 45 秒）**
因為 H2 不平衡處理的實驗當時沒有存每一筆的預測，只存了每個 fold 的指標和 DeLong 結果，所以沒辦法 pooled，只能把五個 fold 的差異用 inverse-variance 加權合併。這個合併假設 fold 彼此獨立，但任兩個 fold 的訓練集大部分是重疊的，所以合併後的信賴區間是近似的，可能偏窄。因此我們同時報告幾個 fold 個別顯著，以及五個 fold 差異的 paired t-test。像 class weight：只有 2 個 fold 顯著，fixed-effect p 是 0.006，但 paired t-test 是 0.08，所以我們說它不穩定；RUS 有 4 個 fold、SMOTE 五個 fold 都顯著，三種看法一致。

**(e) Evidence**
- per_row_predictions_available false; method: `results/findings/h2_full_pooled/summary.json`
- class_weight approx_fixed_effect_delta 0.000948, p 0.00637, sig_pos 2; rus -0.003155 (sig_neg 4); smote -0.015489 (sig_neg 5): `results/findings/h2_full_pooled/h2_pooled_delong.csv`
- Paired t p 0.0788: `results/findings/qa_h2_recheck/20261214T000000Z/summary.json` (paired."class_weight:auroc".paired_t_p)
- Caveat stated in the report: `report/latex/sections/results/r_imbalance_calibration.tex:40`

**(f) Risky follow-up and how to handle it**
- *"Why not just rerun and save predictions?"* Fair point, and that is the fix. It is a LightGBM-only run, so it is cheap compared with U1 (default LightGBM fit is 193 s for five folds, `07_conclusion.tex:202`). It was not done before the deadline. C7 uses the same approximation (`06_results.tex:770`).

**(g) Speaker:** 簡駿騏 (imbalance results)

---

## Q12. Your CV and Kaggle private score agree. Is that evidence you did not overfit?

**(a) Question**
- 中文：CV 0.79056、Kaggle private 0.79078 幾乎一樣。這能證明沒有過擬合嗎？你們從很多模型中挑最高分的，會不會有 winner's curse？
- English: CV 0.79056 and private 0.79078 are almost identical. Does that prove no overfitting? You picked the maximum over many models. What about the winner's curse?

**(b) Likelihood: Medium.** It is on slides 21, 28 and 37. QA_PREP §D row 3 answers "did you tune on the LB" in one line; the deeper version is likely from a TA focused on testing.

**(c) Answer**
It is the most independent check we have: the private test labels were never seen, and the pick was fixed by OOF AUROC before upload. The rule was written down at Checkpoint C on 2026-12-05 ("chosen by full OOF AUROC only, named here before any upload"). So the bag's 0.79078 is an honest out-of-sample number, and its closeness to CV argues against selection optimism for this model. It is not proof of anything finer. Across the 10 post-fix uploads, |private minus CV| is up to 0.0067 (the Dual-Manifold model; 0.0043 without it). Rank agreement over the 6 distinct models is Spearman 0.94. Close pairs swap order: XGBoost is ahead of stacked L2 on private (0.78567 vs 0.78512) but behind it in CV. The test set is also shifted, and reweighting OOF rows to test coverage predicts a 0.004 lower AUROC. So the agreement is partly two effects cancelling, and we use the leaderboard only descriptively.

**(d) 口頭回答（約 55 秒）**
這是我們最獨立的一個檢查：Kaggle private 的標籤我們從來看不到，而且最終模型是在上傳之前就用 OOF AUROC 決定的，這條規則 12 月 5 日在 Checkpoint C 就寫下來了。所以 0.79078 是一個誠實的樣本外分數，它和 CV 很接近，代表這個模型沒有明顯的選擇偏誤。但它證明不了更細的事情：十個上傳的模型，private 和 CV 最多差 0.0067（是 Dual-Manifold，其他模型最多 0.0043）；六個不同模型的排名相關是 0.94；差距小的模型會互換順序，例如 XGBoost 在 private 上贏 stacking，CV 上卻輸。另外測試集有分布偏移，用測試集的資料覆蓋率重新加權，預估 AUROC 會低 0.004，所以這次的吻合，部分可能是兩個效果互相抵消。因此排行榜我們只當描述性參考，不拿來做決策。

**(e) Evidence**
- U1 bag CV 0.79056, public 0.79481, private 0.79078; XGBoost private 0.78567, stacked 0.78512: `tables/kaggle_submissions.csv`
- Pre-registration: "Final Kaggle submission: chosen by full OOF AUROC only, named here before any upload": `audit/checkpoint_c.md` (§2, last paragraph)
- postfix_max_abs_private_minus_cv 0.00674 (postfix_max_abs_gap_model Dual-Manifold; postfix_max_abs_gap_excl_dual 0.00427); spearman_postfix_distinct_models 0.943 (n 6): `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json` (partD_cv_vs_private)
- Coverage reweighting U1 0.7859 (-0.0040): `results/findings/h5_shift_coverage_full/` (via `audit/checkpoint_c.md`, H5 bullet)
- CV order stacked 0.785597 > XGBoost 0.784760 (R1) / 0.784560 (R6): `tables/main_metrics_full.csv`, `tables/kaggle_submissions.csv` (cv_auroc_oof)

**(f) Risky follow-up and how to handle it**
- *"You submitted 10 files. Isn't that peeking?"* Every upload was recorded, and the CV pick was fixed before the U1 uploads (`05_experimental_setting.tex:198`). No upload changed any decision.
- *"Public LB is 0.795, higher than CV. Why?"* The public split is a smaller subset of the test set; we did not analyse the public/private difference. Don't speculate.
- *"Was U1's configuration itself chosen on data you later evaluated on?"* See Q14.

**(g) Speaker:** 李嘉盛 (conclusion, external check)

---

## Q13. Pooled OOF AUROC vs fold mean: and how can a 0.0007 gap be significant when the fold SD is 0.004?

**(a) Question**
- 中文：你們主要報 pooled OOF AUROC，不是 5 個 fold 的平均。兩者有差嗎？fold 標準差是 0.004，為什麼 0.0007 的差距會顯著？
- English: You report pooled OOF AUROC, not the fold mean. Do they differ? With a fold SD of 0.004, how can a 0.0007 difference be significant?

**(b) Likelihood: Low-Medium.** Slides 22 and 29 say "pooled", and a TA used to "mean ± SD" tables (course common issue "Mean ± SD") may ask.

**(c) Answer**
Pooling can be biased if the fold models put their scores on different scales. Here they agree closely: the U1 bag is 0.79056 pooled against a fold mean of 0.79058 ± 0.00424, and default LightGBM is 0.78436 against 0.78438. The fold SD of 0.004 measures how hard each fold's applicants are. That difficulty is shared by both models in a paired comparison, so it cancels in the difference. U1 minus default LightGBM is +0.0036 to +0.0062 in every fold, while U1's own fold AUROC spans 0.7865 to 0.7956. So the right yardstick for a difference is the paired SE, not the fold SD of one model. The training-variance caveat from Q1 still applies.

**(d) 口頭回答（約 40 秒）**
如果不同 fold 的模型分數尺度不一樣，pooled AUROC 可能有偏差，但我們的情況兩者非常接近：U1 bag pooled 是 0.79056，fold 平均是 0.79058、標準差 0.00424；預設 LightGBM 是 0.78436 對 0.78438。fold 標準差 0.004 反映的是每個 fold 申請人的難易度，這在成對比較中兩個模型是共享的，相減就抵消了。例如 U1 減預設 LightGBM，每個 fold 都是正的，0.0036 到 0.0062，但 U1 自己的 fold AUROC 從 0.7865 到 0.7956。所以判斷差距要看成對差異的標準誤，不是單一模型的 fold 標準差。

**(e) Evidence**
- U1 bag AUROC 0.790563, AUROC_fold_mean 0.790578, AUROC_fold_sd 0.004238; LightGBM 0.784356 / 0.784383: `tables/main_metrics_full.csv`
- Per-fold AUROC: `results/runs/20261205T113854Z_run_experiments_baselines/fold_metrics.csv` (see Q2)
- Report definition of the two aggregations: `report/latex/sections/05_experimental_setting.tex:178-180`

**(f) Risky follow-up and how to handle it**
- *"Then show me the per-fold deltas for the bag vs seed 42."* We have the pooled DeLong (+0.00069, p = 1.4e-8) but did not tabulate per-fold bag deltas. Offer to add them. Don't invent them.

**(g) Speaker:** 簡駿騏 (metrics)

---

## Q14. Pilots on 20% of one fold decided what ran in full. Did you throw away good methods, and did the pilot use validation data?

**(a) Question**
- 中文：你們用 20% 樣本、單一 fold 的 pilot 決定哪些方法跑全資料。很多 pilot 結果在全資料都沒重現。會不會錯殺好方法？U1 被選中，是不是也用了 fold 1 驗證集的資訊？
- English: 20%-sample, one-fold pilots decided what ran on full data, and many pilot results did not replicate. Did you discard good methods? And did U1's promotion use fold-1 validation data?

**(b) Likelihood: Low-Medium.** Pilots are mostly in the report, not on slides. But a TA who reads slide 21 ("Pre-registered rule") and the limitation slide may probe how candidates were chosen.

**(c) Answer**
Pilots were a triage step under a CPU budget of about 17-35 hours sequential for the approved run list. They were never used as results. They are noisy: the U1 pilot CI was [+0.0030, +0.0147] on 12,350 validation rows, and several pilots did not replicate on full data (G1 +0.0080 became +0.0007; the S4 EBM gain and the C7 stability result reversed). So deprioritised methods may be false negatives: U3's CI [-0.0097, +0.0019] cannot rule out a small gain, and we report U3 as "tried, deprioritised", not as "useless". On selection: U1's configuration was chosen on an inner holdout (0.7694 vs 0.7683), but the decision to promote it did look at the pilot's outer fold-1 validation rows. Those are 12,350 of the 307,511 OOF rows (4%). On full data the pooled gain is +0.0055 [0.0048, 0.0062] and it is positive in all five folds (+0.0036 to +0.0062), and U1 beats default LightGBM at every training size, so this choice is unlikely to explain the result.

**(d) 口頭回答（約 55 秒）**
Pilot 是在運算預算下的篩選步驟，全部核准的實驗依序跑估計要 17 到 35 小時，所以先用小樣本篩，pilot 數字從來不當結論。pilot 確實很吵：U1 的 pilot 信賴區間是 0.0030 到 0.0147，好幾個 pilot 在全資料沒有重現，例如 LDA 分數從 +0.0080 掉到 +0.0007，EBM 和穩定性的結論甚至反過來。所以被降級的方法可能是偽陰性，例如 U3 的區間是負 0.0097 到正 0.0019，不能排除小幅提升，我們報告時寫「試過、降低優先」，不寫「沒用」。關於選擇：U1 的參數是在內層 holdout 上選的，但「要不要跑全資料」的決定，有看 fold 1 的驗證結果，那是 307,511 筆中的 12,350 筆，約 4%。全資料上 U1 在五個 fold 都贏 0.0036 以上，在每一種訓練資料量也都贏，所以這個選擇不足以解釋結果。

**(e) Evidence**
- Budget 17-35 h sequential: `audit/checkpoint_c.md:37` ("Totals"). Note: the report quotes the earlier audit estimate "about 15-30 CPU-hours" (`report/latex/sections/07_conclusion.tex:199`); if challenged, say "roughly 15-35 CPU-hours, two estimates".
- U1 pilot delta 0.008861 [0.002997, 0.014726], inner_auc cfgB 0.76939 vs cfgA 0.76832, outer_valid 12,350: `results/smoke/20261205T055643Z_pilot_u1_tuned_lgbm/summary.json`
- G1: 5% smoke +0.008033 (p 0.019) -> full +0.000732 (p 0.092): `results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv`, `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv`
- S4 and C7 did not replicate (reversed): `audit/checkpoint_c.md` (overnight-2 bullets S4, C7); `report/latex/sections/06_results.tex:759-770`
- U3 delta -0.003885 [-0.009682, 0.001911]: `results/smoke/20261205T055823Z_pilot_u3_knn_missing/summary.json`
- Learning curve U1 - LightGBM +0.0235 / +0.0168 / +0.0097 / +0.0076 / +0.0055 at 5/10/25/50/100%: `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv`
- 12,350 / 307,511 = 4.0% is computed.
- Pooled +0.0055 [0.0048, 0.0062]: learning-curve file above (fraction 1.0); per-fold +0.0036 to +0.0062: `results/runs/20261205T113854Z_run_experiments_baselines/fold_metrics.csv` (see Q2)

**(f) Risky follow-up and how to handle it**
- *"The report says 'No choice used the outer validation rows'. Is that accurate?"* (`report/latex/sections/04_methods.tex:602`; the pilot's own `selection_note` says "outer-valid not used for choice".) It holds for the configuration choice. The promote/deprioritise decision did use the pilot's fold-1 validation result. Concede the wording and give the 4% and 5/5-folds argument.
- *"Were U1's hyperparameter ranges themselves informed by Kaggle folklore?"* The repo does not record where the candidate values came from, so we cannot say. Only two configurations were compared, so there was little room to overfit.

**(g) Speaker:** 黃昱博 (experimental design)

---

## Things not to claim in the room (evaluation lens)

- Do not say DeLong "accounts for" seed or training variance. It does not (Q1).
- Do not say repeated CV was run. It was planned and not run (Q2).
- Do not call the class-weight +0.0009 or E2 +0.0012 a robust gain. Both are inside the pilot seed-noise band or fragile across tests (Q5, Q6).
- Do not say the same-borrower check "proves" no leakage. It is low-power (Q9).
- Do not call the CV-LB match "proof of no overfitting". It is one honest out-of-sample number (Q12).
- Do not quote 10-bin ECE without the quantile-bin backup (Q10).
