# Likely live Q&A: the negative prototype result and the value of the method (lens: negative_results)

Prepared 2026-12-14 for the on-site Q&A on 2026-12-15. Lens: a TA who challenges the main negative finding (prototypes, one-class and geometry blocks add nothing to a GBDT at full scale) and asks what the proposed method is worth.

**Scope.** This file does not repeat the written TA questions Q1 to Q9 in `docs/qa/QA_PREP.md`. Where a follow-up touches them, it points there.

**Rules.**
- Every number cites `path:key`.
- "Computed" means simple arithmetic on cited values.
- **Pilot** means a sampled run (5% or 20%) and is labelled as such.
- R4 = full-data ablation `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (300-tree default LightGBM, seed 42, 307,511 rows, 5 fixed folds).
- U1-abl = the prototype-block ablation on the tuned learner, `results/runs/20261206T064739Z_ablation_u1/ablation_u1_summary.csv` (full data, seed 42).
- R2 = standalone prototypes and k-NN, `results/runs/20261205T182126Z_run_experiments_prototypes_knn/results_master_rows.csv` (rows with fold = all).

**Speakers.** 李嘉盛 answers Q1, Q4, Q11 and Q13. 黃昱博 answers Q3, Q7, Q8 and Q10. 簡駿騏 answers Q2, Q5, Q6, Q9 and Q12.

---

## Q1. If prototypes add nothing, what is your contribution?

**(a)** 「既然原型方法在全資料上對 GBDT 沒有任何增益，那你們這個專題的貢獻到底是什麼？方法還算是 proposed method 嗎？」
"If the prototypes add nothing to a GBDT at full scale, what exactly is your contribution? Is it still a proposed method?"

**(b) Likelihood: High.** Slide 8 lists "Negative result" as a contribution and slide 36 is titled "Where We Found No Gain". The course common-issue sheet asks for "Claims vs. Evidence". This is the obvious examiner question.

**(c) Answer.**
- The contribution is a tested answer to aim A3, not a better score.
- Under a leakage-controlled 5-fold protocol with paired DeLong tests, each of the prototype, FL-Median and one-class steps (E4 to E7) changes AUROC by at most 0.00023 in absolute value (p ≥ 0.39). Including E3 (missing indicators), every step E3 to E7 is below 0.0004, with the smallest p 0.247 (slides 8 and 34 round this to 0.25). On the tuned U1 the fixed-K block (E4), the E4 + FL-Median block (E5) and the LDA score (G1) change AUROC by +0.0001, -0.0004 and +0.0000 (Holm p ≥ 0.38).
- The same protocol does detect real signal: the six tables add +0.0160 (p < 1e-100) and the temporal windows add +0.0012 (p = 0.0003).
- We also explain why the blocks add nothing. In a pilot geometry diagnostic (20% sample, fold 1), defaulters are shifted, not clustered (LDA AUROC 0.752, no HDBSCAN defaulter cluster), so a GBDT already captures what the prototypes summarise.
- The useful deliverables are the protocol, the explanation of the negative result, the fixed P0-01 pipeline and the calibrated final model (OOF 0.7906, ECE 0.0020, Kaggle private 0.79078).

**(d) 口頭回答.**
我們的貢獻不是「原型讓分數變高」，而是把 A3 這個研究問題用嚴格的方式回答清楚。我們用固定 5 折、無洩漏的流程加上成對 DeLong 檢定，證明原型、FL-Median 和 one-class 這幾塊（E4 到 E7）在全資料下 AUROC 變化絕對值都不超過 0.00023，p 值都大於 0.39；連 E3 一起算也都小於 0.0004，最小的 p 是 0.247，投影片四捨五入寫成 0.25。換成調好的 U1 也一樣，Holm p 至少 0.38。重點是同一套流程抓得到真的訊號：六張表 +0.0160、時間窗 +0.0012 都顯著。所以這是一個有檢定力、可以相信的負結果，而且我們用幾何診斷解釋了原因：違約者是整體「偏移」，不是一群群的 cluster。最後交付的是校準良好的 U1，OOF 0.7906、ECE 0.002。

**(e) Evidence.**
- R4 `ablation_e0_e9.csv`: E3 to E7 `delta_AUROC` -0.000358 / -0.000190 / -0.0000358 / -0.000227 / -0.000118, `delong_p` 0.2468 / 0.5270 / 0.8910 / 0.3916 / 0.6551; E1 delta 0.015954, p 3.49e-125; E2 delta 0.001151, p 0.000283.
- U1-abl `ablation_u1_summary.csv`: `delta_AUROC` E4 9.25e-5, E5 -3.62e-4, G1 4.73e-5; `delong_p_holm` 1.0 / 0.3765 / 1.0.
- `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv`: `B_lda,auroc_valid` 0.752; `F_hdbscan,defaulters_n_clusters` 0. This is a pilot (20%, fold 1).
- `tables/main_metrics_full.csv`: U1 3-seed bag AUROC 0.790563, ECE 0.001971.
- `tables/kaggle_submissions.csv`: bag private 0.79078.

**(f) Risky follow-up.** "So you spent the project on a method that failed?"
- Do not defend the method's accuracy.
- Say: "We gave it a fair, pre-planned test at full scale on two learners and report what we found. The slide-36 interpretability-cost numbers show where an interpretable model sits."
- Bridge to Q4 and Q6.
- Do not claim the prototypes are "nearly as good". The best standalone prototype is 0.7381 (Q6).

**(g) Speaker:** 李嘉盛 (insight and conclusion).

---

## Q2. Is the negative result trustworthy? (power, CIs, single seed, seed noise)

**(a)** 「『不顯著』不等於『沒效果』。你們的檢定力夠嗎？只跑一個 seed，seed 噪音多大？怎麼知道不是 power 不足？」
"Non-significant is not the same as no effect. Do you have the power? R4 uses one seed. How large is the seed noise, and how do you know this isn't just low power?"

**(b) Likelihood: High.** It is the standard statistical challenge to any null, and the course sheet asks for "Result Reliability: Multi-seed, Mean ± SD". Slide 40 itself admits "most comparisons use one seed".

**(c) Answer.**
- The test has enough power for this question, because the confidence intervals are narrow, not just the p-values large.
- On full data the 95% CIs of E4 to E7 all lie within [-0.0008, +0.0005]. On U1 the upper bounds are +0.00055 (E4), +0.00010 (E5) and +0.00054 (G1). So any gain larger than about 0.0006 AUROC is excluded.
- The same paired DeLong design flags effects of about +0.001: the temporal-window step (+0.0012, CI [0.0005, 0.0018]) and the 3-seed bag over one seed (+0.00069). So the nulls are not caused by wide intervals. (DeLong holds the fitted models fixed, so a DeLong-significant step can still be within seed noise; the report says this about E8.)
- On full data the three U1 seeds have an AUROC SD of 0.00022 (range 0.0004). Every prototype delta is within about two of those SDs (the largest is U1 E5, -0.00036).
- We did not run a formal equivalence test (TOST) or multi-seed ablations. Adding seed variance would widen the intervals around the same near-zero point estimates; we did not test whether a seed-averaged ablation changes them.

**(d) 口頭回答.**
我們看的不只是 p 值，而是信賴區間的寬度。全資料下 E4 到 E7 的 95% CI 都落在 −0.0008 到 +0.0005 之間；換成 U1，上界最多 +0.00055。意思是：如果原型真的有大於約 0.0006 AUROC 的效果，區間應該會排除 0；同一套成對 DeLong 也確實抓到了時間窗 +0.0012、三 seed 平均 +0.00069 這種量級的效果，所以虛無結果不是因為區間太寬。不過 DeLong 把模型當作固定的，不含 seed 變異。U1 三個 seed 在全資料上的 AUROC 標準差是 0.00022，原型的差異都在大約兩個標準差以內。我們承認沒有做正式的等價性檢定，也沒有每一步都跑多 seed。

**(e) Evidence.**
- R4 `ablation_e0_e9.csv`, CIs:
  - E4: -0.000781..0.000400
  - E5: -0.000548..0.000476
  - E6: -0.000746..0.000292
  - E7: -0.000636..0.000400
  - E2: 0.000529..0.001772
- U1-abl `ablation_u1_summary.csv` `delta_ci_high`: E4 0.000547, E5 0.000101, G1 0.000542.
- U1-abl `folds_positive`: E4 3/5, E5 2/5, G1 3/5. `delta_AUROC` E5 -0.000362 (largest absolute prototype delta).
- DeLong ignores seed variance (E8 example): `report/latex/sections/06_results.tex:606`.
- `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json`: `delong_bag_vs_first_seed` delta 0.000685, CI 0.000449..0.000922.
- `results/findings/d1_seed_rashomon_full/20261206T013755Z/summary.json`: `u1_3seeds.auroc_sd` 0.000217, `auroc_range` 0.000434.
- Pilot seed SD 0.0009 to 0.0014: `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_seed_stats.csv` `sd` 0.0009025 / 0.0013504. This is a pilot (20%, fold 1, 7 seeds).

**(f) Risky follow-ups.**
1. **"R4's G1 CI is [-0.0001, +0.0016]. That does not exclude a gain."**
   - Correct for R4 (default learner).
   - On U1 the G1 CI is [-0.0004, +0.0005], so on the final learner it is excluded.
   - Evidence: R4 G1 ci -0.000118..0.001582; U1-abl G1 -0.000447..0.000542.
2. **"Twelve comparisons in R4, no multiplicity correction?"**
   - Correction only makes the nulls more null.
   - The positive E2 (p = 0.000283) survives Bonferroni over 12 comparisons (0.0034; computed).
3. **"E2 +0.0012 is also below twice the pilot seed SD. Is E2 noise too?"**
   - Honest answer: by the pilot SD, yes. That SD came from a 20% sample with application features only, and the report flags it as a scale check (`06_results.tex:608`).
   - The full-data U1 seed SD (0.00022) is about one fifth of E2.
   - Do not claim more.

**(g) Speaker:** 簡駿騏 (results and statistics).

---

## Q3. Did you give the prototypes a fair chance? (hyperparameters, solver, learner)

**(a)** 「原型那邊的超參數有調嗎？λ、K、距離、solver 都是固定的，GBDT 卻有調參。這樣比較公平嗎？」
"Were the prototype hyperparameters tuned? λ, K, the distance and the solver are all fixed, while the GBDT was tuned. Is that a fair comparison?"

**(b) Likelihood: High.** The course sheet asks for "Fair Comparison ... Training Settings". Slide 19 promises adaptive medoids and slide 21 shows a tuned LightGBM, so the asymmetry is visible.

**(c) Answer.** Only partly fair, and we say so.

What we did not tune:
- E4 uses a fixed K = 12 per class.
- E5 uses the light greedy FL-Median solver: a fixed λ = 0.30, at most 4,000 fit rows per class, a 256-row candidate pool, overlap-L2 distance instead of Gower, and no swap step.
- Tuning λ by inner fold and wiring in the full swap solver are still planned.

What protects the conclusion:
1. We re-ran the blocks on the tuned U1 learner, and they were still null (Holm p ≥ 0.38).
2. On the small pilot samples, where a stronger prior should help most, the blocks gave no consistent advantage either (Q13).

So the null holds for our implementation. It does not prove that no prototype design could help.

**(d) 口頭回答.**
這個比較只算部分公平，我們直接承認。E4 是固定 K=12；E5 用的是輕量版 greedy FL-Median，λ 固定 0.30，每類最多抽 4,000 筆來找 medoid，候選池 256 筆，距離用 overlap-L2 而不是 Gower，也沒有 swap。用 inner fold 調 λ、換成完整 solver 都還是 planned。我們做了兩件事來檢查結論穩不穩：第一，把學習器換成調好的 U1 再跑一次，原型還是沒有增益；第二，在 1% 到 10% 的小資料 pilot 上也沒有一致優勢。所以我們的結論是「這個實作沒有增益」，不是「任何原型設計都不可能有用」。

**(e) Evidence.**
- `config.yaml` (ablation block): `fixed_k` 12, `fl_lambda` 0.30, `fl_max_medoids` 12, `fl_fit_rows` 4000, `prototype_fit_rows` 20000.
- `report/latex/sections/04_methods.tex:424-431`: greedy `FLMedianKMedoids`, overlap-L2, candidate pool max(256, 20M), no swap; λ by inner fold is planned.
- `audit/01_audit_report.md` row R3.4-9: the solver differs from the stated objective.
- U1-abl `delong_p_holm` 1.0 / 0.3765 / 1.0.
- `results/smoke/20261205T164700Z_pilot_u7_small_data_curve/u7_delta_by_fraction.csv` (pilot).

**(f) Risky follow-up.** "Then your negative result is about a weak implementation, not about prototypes."
- Agree on the scope.
- The ablation is a test of the blocks as implemented and as described on slides 19 and 34.
- The geometry diagnostic (Q11) is implementation-independent evidence that there is little cluster structure to exploit.
- Name the next step: GLVQ-style joint learning (`07_conclusion.tex:217`).

**(g) Speaker:** 黃昱博 (methods).

---

## Q4. You motivated prototypes by interpretability. Did you evaluate it?

**(a)** 「你們說原型的價值是可解釋性，可是有沒有真的展示 medoid 長什麼樣子、或評估過解釋品質？」
"You justify prototypes by interpretability. Did you actually show medoid profiles or evaluate the explanations?"

**(b) Likelihood: High.** Slide 19 says "keeping feature-level explanations". The report still has `\resultpending` boxes for medoid profiles, which is an obvious claims-vs-evidence gap.

**(c) Answer.**
- No. The medoid profiles and the nearest-medoid error cases were not produced. Run R4 saved only the medoid counts, and those report sections are still marked pending.
- `explain_instance` exists in the code but was not evaluated, and we ran no user study.
- What we did measure is the accuracy cost of interpretable models on full data:
  - monotone LightGBM: -0.0012
  - EBM on top-50 features: 0.7818, against 0.7851 for the free LightGBM
  - 30-variable WoE scorecard: 0.7619
- The best standalone prototype (0.7381) is below all of them. If interpretability is the goal, the EBM and the scorecard are the better-evidenced choices.

**(d) 口頭回答.**
老實說，沒有。我們沒有產出 medoid 的借款人輪廓，也沒有用最近 medoid 去解釋錯誤案例；R4 只存了 medoid 的數量，報告裡這兩節還是 pending。程式裡有 explain_instance，但沒有評估過，也沒有做使用者研究。我們有量的是「可解釋模型要付出多少準確度」：單調限制 LightGBM 只掉 0.0012，EBM 用 50 個特徵 0.7818，30 個變數的 WoE 評分卡 0.7619。最好的原型模型只有 0.7381，比它們都低。所以如果目標是可解釋性，EBM 或評分卡是證據更充分的選擇，原型比較適合當作輔助說明，而不是主要評分模型。

**(e) Evidence.**
- Pending sections:
  - medoid profiles: `report/latex/sections/06_results.tex:470` and `04_methods.tex:433`
  - error cases with nearest medoids: `06_results.tex:459`
- `src/prototype_model.py:480` (`explain_instance`).
- `results/runs/20261205T125722Z_findings_f4_interpretability_cost/metrics.csv`: `monotone_lgbm` delta -0.001248; `woe_oof` AUROC 0.761850.
- `results/findings/s4_full_pooled/pooled_arms.csv`: `ebm_top50` 0.781831, `free_lgbm` 0.785121.
- R2 Top-40 `auroc` 0.738086.

**(f) Risky follow-ups.**
1. **"Is the 0.7381 vs 0.7619 gap significant?"**
   - It is a difference of pooled AUROCs from two full-data runs on the same folds, not a paired test. R2 saved no DeLong (`all_comparisons.csv` has no DeLong columns).
2. **"Any interpretable segmentation at all?"**
   - Yes, post hoc and not from the prototype model: C2 found 19 defaulter archetypes on full data (kNN graph + Louvain).
   - Recall at 80% approval follows the segment default rate (Spearman 0.97).
   - Evidence: `results/findings/c2_defaulter_archetypes_full/summary.json` `n_archetypes` 19; `audit/checkpoint_c.md` C2 line.
3. **"FL-Median opens only about 2 medoids per class. Isn't that easy to show?"**
   - Yes. It is a cheap next step: export the 1.8 / 2.0 medoids per fold (R4 E5 minus E4 counts).

**(g) Speaker:** 李嘉盛 (insight and business value of explanations).

---

## Q5. Your pilot gains vanished at full scale. Why trust pilots, and could pilot-based drops be false negatives?

**(a)** 「G1 在 5% smoke 有 +0.008、p=0.019，全資料只剩 +0.0007。那你們用 pilot 決定丟掉的方法，會不會也是假陰性？」
"G1 looked like +0.008 (p = 0.019) on the 5% smoke run and +0.0007 on full data. Then the methods you dropped on pilot evidence may be false negatives too?"

**(b) Likelihood: High.** It is a testing-design question, and the report itself uses G1 as its example.

**(c) Answer.**
- Pilots only decided what got full-data compute. No pilot result is reported as a result.
- G1 shrank from +0.0080 (5%, 24 trees) to +0.0027 (20%, 300 trees, p = 0.40) to +0.0007 (full data, p = 0.092). Our reading: an under-trained GBDT benefits from a linear score that a bigger GBDT learns by itself.
- Other pilots also failed to replicate: S4 EBM (+0.003 → -0.0033), N2 top-50 (n.s. → -0.0038) and C7 (reversed).
- The main negative result is not pilot-based. The prototype blocks were run on full data on two learners, and standalone in R2.
- For dropped methods (U3 kNN target means, S3 label propagation) a small gain cannot be excluded. For example, the U3a pilot CI reaches +0.0019, so we label them "tried, deprioritised", not "shown useless".

**(d) 口頭回答.**
pilot 在我們的流程裡只用來決定「要不要花全資料的運算」，從來不當結果報。G1 就是最好的例子：5% 樣本、24 棵樹時 +0.008，20% 樣本 300 棵樹變 +0.0027，全資料只剩 +0.0007、不顯著。原因是小模型學不到那個線性方向，大模型自己學得到。EBM、top-50、C7 也都有 pilot 沒重現的情況，我們都寫進報告。重點是，原型的負結果不是靠 pilot 判斷的，它在全資料、兩種學習器上都跑過。至於 pilot 就被放掉的 U3、S3，我們承認可能藏有小於約 0.002 的增益，所以標成「試過、未優先」，不是「證明無效」。

**(e) Evidence.**
- G1:
  - 5% smoke: `results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv` G1 delta 0.008033, p 0.0189 (`run_meta.json` `args.settings.n_estimators` 24)
  - 20% fold 1: `results/smoke/20261205T055615Z_ablation_e0_e9/ablation_e0_e9.csv` G1 delta 0.002722, p 0.4008
  - full: R4 G1 delta 0.000732, p 0.0915
- S4: `results/findings/s4_full_pooled/pooled_delong.csv` `ebm_top50` vs `free_lgbm` -0.003290; pilot +0.003 in `audit/checkpoint_c.md`.
- N2: `results/findings/n2_full_pooled/pooled_delong.csv` `lgbm_top50` -0.003783.
- U3a: `results/smoke/20261205T055823Z_pilot_u3_knn_missing/summary.json` `+knn` CI -0.009682..0.001911.
- S3 -0.0001, p = 0.98: `audit/checkpoint_c.md` (pilot).

**(f) Risky follow-up.** "Some pilots did replicate. Isn't that cherry-picking?"
- List both sides.
- Replicated: U1 (+0.0089 pilot → +0.0055 full), the external-data null, and N1.
- Did not replicate: G1, S4, N2, C7, and the F2 thin-file direction.
- All of them are in `06_results.tex` §pilots.

**(g) Speaker:** 簡駿騏 (experimental setting).

---

## Q6. Why are the standalone prototype (0.738) and k-NN (0.720) models so far below the GBDT?

**(a)** 「單獨的原型模型 0.738、k-NN 0.720，跟 GBDT 差了快 0.05。差距為什麼這麼大？有沒有做顯著性檢定？」
"The standalone prototype model reaches 0.738 and k-NN 0.720, almost 0.05 below the GBDT. Why such a gap, and was it tested?"

**(b) Likelihood: High.** The numbers are on slide 36, and a distance method far below trees invites "is it broken?".

**(c) Answer.**
- On full data, the best prototype model (top-40 features) reaches 0.7381 and the best missing-aware k-NN (k = 51, cosine overlap) 0.7201. The default LightGBM reaches 0.7844 and U1 0.7906.
- No DeLong test was saved for R2. With a gap of 0.046 and fold SDs below 0.008, no test is needed to call it large.
- The pattern fits the geometry:
  - Signal is a weak linear shift spread over many features, not local clusters.
  - A distance method uses one global distance. Even with the fixed per-feature weights (mutual information + LightGBM gain), many weak features dilute the few strong ones, and the distance cannot form the interactions and thresholds a tree learns.
  - Restricting the overlap-L2 prototype to the top 20 to 80 features helps it: 0.734-0.738 against 0.696 on all features. (On all features, the cosine-overlap prototype reaches 0.7347, so the metric matters as well.)
- The prototype models are also poorly calibrated (ECE 0.35-0.39), because they score on a class-balanced scale. The k-NN models are near-calibrated (ECE 0.008-0.035).

**(d) 口頭回答.**
全資料上最好的原型模型，用 top-40 特徵，是 0.7381；最好的 missing-aware k-NN，k=51、cosine，是 0.7201；預設 LightGBM 是 0.7844。R2 沒有存 DeLong，但差距 0.046、每折標準差都小於 0.008，這個差距不需要檢定也看得出來是大的。原因跟我們的幾何診斷一致：違約訊號是很多特徵上微弱的線性偏移，而不是局部 cluster；距離方法只有一個全域距離，就算有 mutual information 加 LightGBM gain 的固定特徵權重，大量弱特徵還是會稀釋少數強特徵，也學不到樹模型的交互作用和切點。所以 overlap-L2 原型用全部特徵只有 0.696，選 top-20 到 80 才回到 0.734 到 0.738。另外原型分數是 class-balanced 的，ECE 0.35 左右，不能直接當機率用。

**(e) Evidence.**
- R2 `results_master_rows.csv` fold = all `auroc`:
  - Top-40 0.738086; Top-20 0.733972; Top-80 0.734966; All Features 0.696355
  - k51 `inverse_distance` `overlap_cosine` 0.720127
  - `balanced_prototype_supervised_overlap_cosine_k30` (all features) 0.734680
- Feature weights passed to the R2 prototypes: `src/run_experiments.py` (`BalancedPrototypeClassifier(... feature_weights=w ...)`, prototype suite); weights from MI + gain per slide 16.
- R2 `all_comparisons.csv`:
  - `AUROC_std` ≤ 0.007631 for the top-k rows
  - `ECE_mean` 0.345691..0.388085 (prototypes) and 0.007811..0.034977 (k-NN)
- `tables/main_metrics_full.csv`: LightGBM (default) 0.784356; U1 bag 0.790563.

**(f) Risky follow-up.** "Then why does slide 14 say defaulters are 'locally enriched' (lift 1.75)?"
- Local enrichment is real but weak: 22.9% of defaulters have no defaulting neighbour among 15 (pilot, 20%, fold 1).
- The GBDT already gets that neighbourhood signal through `neighbors_target_mean_500`. Its family permutation drop on U1 is only 0.0017 (`audit/checkpoint_c.md` FE4 line; `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_importance.csv`).

**(g) Speaker:** 簡駿騏 (results and baselines).

---

## Q7. Did the pre-audit bug (Kaggle 0.51 / 0.55) contaminate your conclusions? Is the null just a still-broken implementation?

**(a)** 「你們之前 prototype 模型在 Kaggle 只有 0.51、0.55。修好之後，怎麼確定原型還沒有壞掉、負結果不是 bug 造成的？」
"Before the audit your prototype models scored 0.51 and 0.55 on Kaggle. How do you know they are not still broken, and that the null is not a bug?"

**(b) Likelihood: Medium.** Slides 16 and 37 show the collapse and the fix. An examiner will connect the bug to the negative result.

**(c) Answer.**
- Every number in the ablation and standalone results comes from runs made after the fixes:
  - c6c1e98: scaling
  - 2c04cfd: stable similarities and scaled stackers
  - 2ec38a0 and 23ab5e2: cross-fitted features and calibrators
- These commits are ancestors of the recorded run commits (34714d3 for R4 and R6, 18e1655 for R2).
- After the fix, the prototype models behave like working models, not like noise:
  - Kaggle private matches CV: Dual 0.69862 vs 0.6919, Hybrid 0.75709 vs 0.7614.
  - The standalone prototype reaches 0.7381.
  - A shuffled-label sanity check of the shared feature pipeline (FoldFeatures + LightGBM, 5% smoke, three permutations) averages AUROC 0.500. One permutation reached 0.519 (p = 0.03), so this is a smoke-level check that the feature pipeline does not leak labels, not a test of the prototype models.
- Pre-audit numbers are quoted only to explain the bug.

**(d) 口頭回答.**
所有消融和單獨原型的數字，都是修正之後才跑的。修正的 commit，包括 scaler 順序、穩定的相似度計算、cross-fitted 的特徵和校準器，都是 R4、R6、R2 執行時所記錄 commit 的祖先，可以用 git 驗證。修好以後原型模型的行為是「正常但較弱的模型」，不是亂猜：Dual-Manifold 在 Kaggle private 0.6986、CV 0.6919，Hybrid 0.7571 對 CV 0.7614，兩邊一致；單獨原型也有 0.738。我們還在 5% 樣本上用打亂的標籤跑過共用的特徵流程，三次平均 AUROC 0.500，其中一次 0.519，這只是 smoke 等級的洩漏檢查，不是針對原型模型的檢定。修正前的 0.51、0.55 只在解釋 bug 時引用，沒有進任何結論。

**(e) Evidence.**
- Recorded run commits:
  - `results/runs/20261205T065127Z_ablation_e0_e9/run_meta.json` `env.git_commit` 34714d3…
  - `results/runs/20261205T182126Z_run_experiments_prototypes_knn/run_meta.json` `env.git_commit` 18e1655…
- Ancestry checked with `git merge-base --is-ancestor`.
- `tables/kaggle_submissions.csv`: post-fix Dual private 0.69862, CV 0.691880; Hybrid 0.75709, CV 0.761360; pre-audit 0.55194 / 0.50912.
- `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` `perm_pooled_auc_mean` 0.50008, `any_perm_significant_gt_0.5` true (`perm44.pooled.auc` 0.5187, p 0.0298), `design` "5-fold real FoldFeatures+baseline LGBM on permuted labels" (5% smoke).

**(f) Risky follow-ups.**
1. **"`run_meta` says `git_dirty: true`."**
   - True. The working tree had uncommitted changes when R4 and R2 ran (`env.git_dirty` True).
   - The fixes are in the recorded commit, but we cannot show the uncommitted diff.
   - Say so plainly.
2. **"Did you rerun the distance probes after the fix?"**
   - No. The post-fix rerun of `scripts/diagnose_prototypes.py` is still pending (`04_methods.tex:665`).
   - Evidence of the fix is end-to-end: CV/LB agreement and AUROC far above 0.5.

**(g) Speaker:** 黃昱博 (data prep and the P0-01 fix).

---

## Q8. The Hybrid contains LightGBM, XGBoost and CatBoost. Why does it score 0.7614, below a plain LightGBM (0.7844)?

**(a)** 「Hybrid 裡面本來就有 LightGBM、XGBoost、CatBoost，怎麼會比單獨 LightGBM 還差 0.02？是架構設計問題嗎？」
"Your Hybrid already contains LightGBM, XGBoost and CatBoost. How can it be 0.02 below a plain LightGBM? Is the architecture the problem?"

**(b) Likelihood: Medium.** Slides 20 and 33 put the Hybrid design next to its score. A careful TA will notice that a superset scores lower.

**(c) Answer.**
- We did not run the ablation that isolates the cause, so this is a hypothesis.
- By design the Hybrid's base GBDTs see much less data. The outer-training rows are split into 2 inner folds, and each base GBDT is then fitted on a "prototype-stratified subset" (all defaulters plus 50% of non-defaulters).
- Our learning curve shows that the default LightGBM loses AUROC when trained on less data: 0.7776 at 50% of the rows and 0.7693 at 25%, against 0.7844 at 100%. This is only indicative: the learning curve drops rows at random, while the Hybrid subset keeps all defaulters.
- Consistent with this, the plain LightGBM + XGBoost + CatBoost average fitted on all outer-training rows (R4 E8) reaches 0.7850, so the same three GBDTs are not weak in themselves.
- The meta-features from the prototypes add no signal (R4), so the stacker cannot make up for the smaller training sets.
- The Hybrid is still well calibrated (ECE 0.0012). Its Kaggle private score (0.75709) matches its CV score.

**(d) 口頭回答.**
這點我們沒有做專門的消融，所以只能給假設。依設計，Hybrid 的 base GBDT 先被 inner 2 折切一半，再只用「全部違約者加 50% 非違約者」的子集來訓練，所以每個 GBDT 看到的資料比單獨的 LightGBM 少很多。我們的學習曲線顯示，預設 LightGBM 只用 50% 資料是 0.7776、25% 是 0.7693，全量是 0.7844，資料量很可能解釋了大部分差距，不過學習曲線是隨機抽樣，Hybrid 的子集保留了全部違約者，所以只能當參考。另外，同樣三個 GBDT 用全部資料平均（消融的 E8）有 0.7850，代表模型本身不弱。而原型的 meta-feature 在消融裡沒有訊號，stacker 補不回來。如果要驗證，下一步是用全量資料訓練 base GBDT、其他不變，再比一次。

**(e) Evidence.**
- `src/traditional_models.py:70` (`HybridPrototypeGBDTClassifier` `n_splits=2`) and `:123` (`retain=0.5`).
- `04_methods.tex` §Hybrid.
- `results/runs/20261206T121253Z_b_learning_curve/pooled_metrics.csv`: `lgbm` AUROC 0.777561 (0.5), 0.769316 (0.25), 0.784356 (1.0).
- `src/traditional_models.py:119,126-127`: the dual-manifold model is fitted on all inner-training rows; the three GBDTs only on the `keep` subset.
- R4 `ablation_e0_e9.csv`: E8 AUROC 0.784999.
- `tables/main_metrics_full.csv`: Hybrid AUROC 0.761360, ECE 0.001230.
- `tables/kaggle_submissions.csv`: Hybrid private 0.75709.

**(f) Risky follow-up.** "The base GBDTs also use balanced class weights. Doesn't that matter?"
- They use the same LightGBM factory as the default model (`04_methods.tex`, "same LightGBM factory ... inside the Hybrid").
- Class weights change AUROC very little (slide 35), so they are unlikely to explain 0.023.
- Not tested in isolation.

**(g) Speaker:** 黃昱博 (architecture).

---

## Q9. Why a cumulative ladder and not leave-one-out? Is the result order-dependent?

**(a)** 「消融是累加式的，原型是在已經有 974 個特徵（包含 missing indicator）之後才加。換個順序或用 leave-one-out，結論會不會不同？」
"The ablation is cumulative: prototypes are added after 974 features, including missing indicators. Would a different order or leave-one-out change the conclusion?"

**(b) Likelihood: Medium.** The course sheet lists "Ablation Design". Slide 34 shows a strictly cumulative ladder.

**(c) Answer.**
- Leave-one-out from the full model was planned but not implemented; the audit records it as row R3.4-5. That is a real gap.
- Two things limit the order problem:
  1. On U1, the stages E4, E5 and G1 are each compared with E3 directly (Holm-corrected), and all are null. Note that U1's E5 still contains the fixed-K block (E3 + E4 + FL-Median, 998.4 features), so this is not a leave-one-out either; G1 is the only single-block test.
  2. E3 itself (mixed preprocessing and missing indicators) is non-significant (-0.0004, p = 0.25). It did not "use up" signal the prototypes could have added.
- What we cannot say: whether the prototypes would help on a much smaller feature set, for example without the six tables. That configuration was not run.
- The E8 gain was also fitted on the E7 matrix, so the ladder does not tell us whether E8 depends on the prototype features.

**(d) 口頭回答.**
leave-one-out 我們有規劃，但沒有實作，審查報告裡記成 R3.4-5，這是真的缺口。不過有兩點降低順序的影響：第一，在 U1 上我們把 E4、E5、G1 各自直接跟 E3 比，結果都不顯著，不過 U1 的 E5 仍然包含固定 K 那一塊，所以也不是 leave-one-out；第二，E3 本身加 missing indicator 也只有 −0.0004、p=0.25，並沒有先把原型可能提供的訊號吃掉。我們不能回答的是：如果特徵很少，例如沒有六張表的時候，原型會不會有用，這個組合沒有跑。下一步就是補 leave-one-out，以及在 E0 上直接加原型。

**(e) Evidence.**
- `audit/01_audit_report.md` row R3.4-5 (no LOO code).
- `06_results.tex:140-141` (LOO pending) and `:125` (E8 fitted on E7).
- U1-abl `compare_to` E3 for E4, E5 and G1; `n_features` E3 974.4, E4 986.4, E5 998.4, G1 975.4 (E5 = E3 + 12 fixed-K + 12 FL-Median columns).
- R4 E3: delta -0.000358, p 0.2468, `n_features` 974.4.

**(f) Risky follow-up.** "E2 → E7 drops from 0.7849 to 0.7839. Do the extra blocks hurt?"
- The individual steps are all non-significant. The cumulative -0.0009 is a difference of pooled AUROCs, not a tested contrast (R4 AUROC E2 0.784873, E7 0.783943).
- More noise features under `colsample` are a plausible reason. Do not claim it as a finding.

**(g) Speaker:** 簡駿騏 (ablation).

---

## Q10. Is "adaptive FL-Median" actually tested against fixed K?

**(a)** 「投影片說 medoid 數量會依幾何自動調整，但 FL-Median 每類只開了兩個左右，而且是加在 12 個固定 K 上面。adaptive 到底有沒有被公平比較？」
"The slide says the number of medoids adapts to the class geometry, but FL-Median opens about two per class, on top of 12 fixed-K medoids. Was 'adaptive' ever compared fairly?"

**(b) Likelihood: Medium.** Slide 19 makes the adaptivity claim. The report's own resultpending box admits that matched-K was not run.

**(c) Answer.**
- Not as a count-matched comparison.
- The stages are cumulative, so E5 tests whether the FL-Median distances add anything on top of the 12 fixed-K medoids. They do not (-0.00004, p = 0.89).
- With λ = 0.30, FL-Median opened on average only 1.8 non-default and 2.0 default medoids per fold.
- The matched-K run (fixed K equal to the FL-Median count) and tuning λ by inner fold are planned, not done. So we make no claim that adaptive selection is better or worse than fixed K.
- On U1, the E5 stage is the only one significantly below the shipped U1 (-0.0005, p = 0.035).

**(d) 口頭回答.**
沒有做數量對齊的比較，我們不宣稱 adaptive 比較好。因為消融是累加的，E5 測的是「在 12 個固定 K medoid 上再加 FL-Median 的距離」有沒有幫助，答案是沒有，−0.00004、p=0.89。λ 固定 0.30 時，FL-Median 平均每折只開 1.8 個非違約、2.0 個違約 medoid。對齊數量的 matched-K 版本，以及用 inner fold 選 λ，都還是 planned。另外要誠實說，在 U1 上，E5 是唯一顯著低於最終 U1 的階段，差 0.0005、p=0.035，所以 FL-Median 這塊至少沒有幫忙。

**(e) Evidence.**
- R4 E5: delta -0.0000358, p 0.8910; `n_prototypes_c0/c1` E4 12.0/12.0, E5 13.8/14.0 (cumulative; FL-Median = 1.8 / 2.0).
- `config.yaml`: `fl_lambda` 0.30.
- `06_results.tex:137` (matched-K pending); `audit/01_audit_report.md` R3.4-4.
- `results/runs/20261206T064739Z_ablation_u1/u1_reference.csv`: E5 `stage_minus_u1` -0.000514, p 0.0348.

**(f) Risky follow-up.** "The E5-below-U1 comparison: is that one p-value out of four, uncorrected?"
- Yes. It is a diagnostic, and the report says so (`r_features_cost.tex:132`).
- Its feature pipeline also differs from U1's (R4 features vs FoldFeatures).
- Do not overclaim "FL-Median hurts".

**(g) Speaker:** 黃昱博 (FL-Median design).

---

## Q11. Your "shift, not cluster" conclusion comes from a 20% fold-1 diagnostic. Is that strong enough?

**(a)** 「『違約是偏移不是 cluster』這個結論，是用 20% 樣本、單一 fold、只取 40 個特徵得到的。這樣夠支撐嗎？是先做診斷再設計原型，還是事後解釋？」
"The 'shift, not cluster' insight is based on a 20% sample, one fold and 40 features. Is that enough? Did you run the diagnostic before designing the prototypes, or is it an explanation after the fact?"

**(b) Likelihood: Medium.** Slides 14 and 38 present the insight while labelling it "Diagnostic run ... not full-data results".

**(c) Answer.**
- It is a diagnostic, and the timing matters. It was run on 2026-12-05, after the prototype methods had been designed in the proposal and before the full-data ablation. So it is partly an explanation after design, but its numbers were computed before R4 ran.
- The views of the diagnostic agree:
  - LDA AUROC 0.752 with a heavy-overlap Fisher ratio of 0.438
  - IsolationForest on non-defaulters: 0.616
  - kNN lift 1.75, but 22.9% of defaulters have no defaulting neighbour
  - the defaulters' mutual-kNN graph has fewer components per 1,000 nodes than a random non-default sample (51.8 vs 58.5)
  - HDBSCAN finds 0 defaulter clusters
- The full-data results are consistent with it: standalone prototypes reach 0.7381, k-NN 0.7201, and the LDA score adds only +0.0007 (n.s.).
- We did not rerun the geometry diagnostic on full data or on other folds.

**(d) 口頭回答.**
這是診斷性的結果，我們在投影片上也標明不是全資料。時間上，它是 12 月 5 日審查時跑的，在原型方法設計之後、全資料消融之前，所以有一部分是事後解釋，但這些數字是在 R4 跑之前就算出來的。幾種觀點的結論一致：LDA AUROC 0.752 但類別重疊很大，Fisher ratio 0.438；只用非違約者訓練的 IsolationForest 0.616；HDBSCAN 找不到任何違約 cluster。全資料的結果也跟它一致：原型 0.738、k-NN 0.720，LDA 分數只加 0.0007 且不顯著。我們沒有在全資料或其他 fold 上重跑這個診斷，這是限制。

**(e) Evidence.**
- `results/smoke/20261205T003541Z_class_geometry/run_meta.json`: `sample_frac` 0.2, `args.fold` 1, `args.top_k` 40; the run timestamp is in the directory name.
- `class_geometry_summary.csv`:
  - `B_lda,auroc_valid` 0.752 and `fisher_ratio_valid` 0.438
  - `D_outlier,auroc_isolation_forest` 0.616
  - `E_knn,lift_defaulter_neighbourhood` 1.747 and `share_defaulters_with_no_default_neighbour` 0.229
  - `F_graph,defaulters_components_per_1000` 51.77 and `null_nondefaulters_components_per_1000_mean` 58.48
  - `F_hdbscan,defaulters_n_clusters` 0
- Timing: geometry `run_meta.json` run id 20261205T003541Z vs R4 run directory `20261205T065127Z` (both UTC start stamps).
- R4 G1 delta 0.000732, p 0.0915.

**(f) Risky follow-up.** "LDA is driven by two collinear interest-rate features (-5.808 / +4.058). Is the LDA direction even meaningful?"
- Agree. It shows collinearity, not an interpretable rule (`06_results.tex:445`).
- The AUROC of the projection is still valid as a ranking measure.
- The S5 collinearity cleanup is a pilot only.

**(g) Speaker:** 李嘉盛 (insights, slide 38).

---

## Q12. One-class: you cite Song et al.'s OC-SVM (P1) as "Re-implemented" on slide 27. Where is its result?

**(a)** 「投影片 27 寫 P1 One-class SVM 是 Re-implemented，可是結果裡沒看到。你們的 one-class 負結果是不是只測了 IsolationForest？」
"Slide 27 marks P1 (one-class SVM) as Re-implemented, but no result is shown. Is your one-class negative result only about IsolationForest?"

**(b) Likelihood: Medium.** It is a visible mismatch between slide 27 and the results slides, and "Baseline Reproduction" is a course common-issue item.

**(c) Answer.**
- "Re-implemented" is the course label for a paper that was not reproduced on its own data and protocol; all five papers P1 to P5 carry it. It does not claim that we evaluated them.
- Our own code for all five papers is in `src/reproduce_papers.py`, but its full-data run (R5) was dropped on 2026-12-05, because the teammate's suite already covers the imbalance methods (it adapts P2 and P3 and covers P4's class-weighted LightGBM).
- That suite does not reproduce Song's OC-SVM + NSGA-II. So P1 is the paper with no number at all: coded, not evaluated.
- Our one-class evidence is:
  - E7 IsolationForest on y = 0 (100 trees, at most 30,000 fit rows): -0.0001, p = 0.66
  - G2: -0.0004, p = 0.15
  - the one-class manifold inside the Dual-Manifold model, which reaches 0.6919 in total
  - in the pilot geometry diagnostic: IsolationForest 0.616, Mahalanobis 0.610, LOF 0.555
- An OC-SVM result is not available. To evaluate one, we would run P1 on the fixed folds and compare it by DeLong.

**(d) 口頭回答.**
這個要說清楚：Re-implemented 是課程規定的標籤，意思是沒有在原論文的資料和流程上重現，五篇都是這個標籤，不代表有評估。五篇的程式我們都寫了，但我們自己的全資料 R5 在 12 月 5 日決定不跑，因為組員的實驗已經涵蓋這些不平衡方法。可是組員的實驗沒有做 Song 的 OC-SVM 加 NSGA-II，所以 P1 是唯一完全沒有數字的：有實作，沒有評估。我們 one-class 的證據是：E7 用只在非違約者上訓練的 IsolationForest，−0.0001、p=0.66；G2 −0.0004、p=0.15；Dual-Manifold 裡的 one-class 流形整體 0.6919；診斷裡 IsolationForest 0.616、LOF 只有 0.555。OC-SVM 的結果我們沒有。

**(e) Evidence.**
- `audit/checkpoint_c.md` "Decision (2026-12-05)": R5 dropped.
- `tables/teammate_stage1_4/SOURCE.md:22` (OC-SVM + NSGA-II not reproduced).
- `05_experimental_setting.tex:105` (R5 dropped, code for all five papers), `:106` (suite adapts P2, P3, covers P4; not P1), `:107-109` (Re-implemented label rule, applied to all five), `:120` (P1 row).
- R4: E7 delta -0.000118, p 0.6551; G2 delta -0.000369, p 0.1540.
- `config.yaml`: `iforest_estimators` 100, `iforest_max_fit_rows` 30000.
- `tables/main_metrics_full.csv`: Dual-manifold 0.691883.
- `class_geometry_summary.csv` `D_outlier` 0.616 / 0.610 / 0.555 (pilot).

**(f) Risky follow-up.** "Then is slide 27 misleading?"
- The label follows the course rule, but we accept that the slide does not show that P1 has no result.
- The report already notes that the suite "does not implement ... the OC-SVM + NSGA-II ensemble of P1" (`05_experimental_setting.tex:106`).
- Offer to relabel P1 "implemented, not evaluated" in the final report.

**(g) Speaker:** 簡駿騏 (baselines).

---

## Q13. When could prototypes help, for example with small data or thin-file applicants, and what would you do next?

**(a)** 「在資料很少，或是信用紀錄很少的申請人身上，原型會不會比較有用？如果要讓原型有價值，下一步要怎麼做？」
"Could prototypes help with small data or thin-file applicants? What would make them useful?"

**(b) Likelihood: Medium-Low.** It is a natural closing question. Slide 40's future work (GLVQ) invites it. It overlaps the thin-file theme of written Q1 and Q3 only in subgroup terms.

**(c) Answer.**
- **Small data:** we tested this in a pilot. On 1% to 10% subsamples of fold 1 (2,460 to 24,601 training rows, 3 repeats), adding prototypes to E3 changed AUROC by -0.0050 to +0.0016 (E4) and -0.0044 to +0.0025 (E5). The signs are mixed and there is no consistent advantage.
- **Thin-file applicants:** we did not test prototype blocks by subgroup.
- **What could make them useful:**
  1. Learn the prototypes, feature weights and decision rule jointly (GLVQ-style), instead of building features unsupervised and passing them to a GBDT.
  2. Use the medoids as an explanation layer next to U1, which needs the medoid profiles to be exported (Q4).
  3. Finish the matched-K and inner-fold λ runs.

**(d) 口頭回答.**
小資料這件事我們有用 pilot 測過：在 fold 1 抽 1% 到 10% 的資料，大約 2,500 到 2.5 萬筆，各重複三次，加入原型後 AUROC 的變化從 −0.005 到 +0.0025 都有，正負不一，看不出在小資料有優勢。信用紀錄很少的子群，我們沒有對原型做分組測試。要讓原型有價值，我們認為方向是：第一，把原型、特徵權重和決策規則一起學，像 GLVQ，而不是先無監督地做特徵再丟給 GBDT；第二，把它定位成 U1 旁邊的解釋工具，先把 medoid 的借款人輪廓匯出來；第三，補完 matched-K 和用 inner fold 選 λ。

**(e) Evidence.**
- `results/smoke/20261205T164700Z_pilot_u7_small_data_curve/u7_delta_by_fraction.csv` (pilot, fold 1, `n_repeats` 3):
  - E4-E3 `delta_mean`: -0.005004 / +0.001636 / -0.002605 / -0.000222 at 1 / 2 / 5 / 10%
  - E5-E3 `delta_mean`: -0.004363 / -0.001740 / -0.003259 / +0.002544
- `u7_auroc_by_fraction.csv` `n_train` 2460..24601.
- `07_conclusion.tex:217` (GLVQ).
- `04_methods.tex:430` (λ by inner fold, planned).

**(f) Risky follow-up.** "Three repeats on one fold. Isn't that too weak to conclude anything?"
- Yes. It is a pilot. Only 2 of the 24 repeat-level comparisons (4 fractions × 2 arms × 3 repeats) have p < 0.05, both for E4-E3: -0.0080 at 1% and +0.0075 at 2%, so they point in opposite directions (`u7_per_repeat.csv` rows 0.01 repeat 1 and 0.02 repeat 0; `u7_delta_by_fraction.csv` `n_p_lt_005`).
- We only claim "no evidence of a small-data advantage".

**(g) Speaker:** 李嘉盛 (conclusion and future work).

---

## One-line fallbacks (if time is short)

- **"Is it noise?"** CIs exclude gains above about 0.0006, and the full-data seed SD is 0.00022 (Q2).
- **"Fair?"** It is fair to our implementation on two learners. λ, K and the solver are not tuned (Q3).
- **"Interpretability?"** Not evaluated. Medoid profiles are pending, and the EBM and WoE scorecard are better-evidenced (Q4).
- **"Bug?"** All results are post-fix, and CV matches the leaderboard (Q7).
