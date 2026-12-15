# Likely live Q&A: method design (lens: `method_design`)

- **Prepared:** 2026-12-14, for the live Q&A on 2026-12-15.
- **Point of view:** the instructor probing the design of the proposed methods: prototypes, FL-Median, distances, dual-manifold, hybrid, stacker and scalability.
- **What this file does not repeat:** the written TA questions Q1 to Q9 in `docs/qa/QA_PREP.md`. Two items in `QA_PREP.md` §D overlap with this lens: D1 ("why did the prototypes not help?") and D2 ("FL-Median opened only about 2 medoids"). The questions below go one level deeper, into the design choices behind those results.
- **Rules:**
  - Every number carries a source.
  - A pilot is labelled as a pilot.
  - "Not tested" is said plainly.

## Source abbreviations (used in the evidence lines)

| Tag | Path |
|---|---|
| [R4] | `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (full data, 5 folds, 300-tree LightGBM) |
| [R4smoke] | `results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv` (5% smoke) |
| [U1abl] | `results/runs/20261206T064739Z_ablation_u1/ablation_u1_summary.csv` (full data, U1 seed 42) |
| [R2] | `results/runs/20261205T182126Z_run_experiments_prototypes_knn/results_master_rows.csv` (rows with fold=all) |
| [R2c] | `results/runs/20261205T182126Z_run_experiments_prototypes_knn/all_comparisons.csv` |
| [MM] | `tables/main_metrics_full.csv` |
| [GEO] | `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv` (pilot: 20% sample, fold 1, top-40 features) |
| [O10] | `results/findings/o10_cost_pareto_full/cost_pareto.csv` (`fit_seconds_total`) |
| [LC] | `results/runs/20261206T121253Z_b_learning_curve/pooled_metrics.csv` |
| [U7] | `results/smoke/20261205T164700Z_pilot_u7_small_data_curve/` (pilot: fold 1, 1-10% of train) |
| [CPC] | `audit/checkpoint_c.md` |
| [AUD] | `audit/01_audit_report.md` |
| [M] | `report/latex/sections/04_methods.tex` |
| [RES] | `report/latex/sections/06_results.tex` |
| [CON] | `report/latex/sections/07_conclusion.tex` |

The speaker split follows the task brief:

- 李嘉盛: motivation, insight, conclusion.
- 黃昱博: methods design.
- 簡駿騏: experimental setting, results and ablation.

The questions are ordered by likelihood.

---

## Q1. Why prototypes/medoids at all for credit risk, when GBDTs are the standard?

- **(a) 中文:** 信用風險本來就是 GBDT 的強項,你們為什麼要做 prototype / medoid?動機是什麼?
  **English:** Why build prototype/medoid models for credit risk at all, when gradient-boosted trees are the standard? What was the motivation?
- **(b) Likelihood: High.**
  - Prototypes are aim A3 (slide 6) and get their own method slides (19, 20).
  - Slide 36 then says they bring no gain, so the instructor will ask why we built them.
- **(c) Answer:**
  - We had three design reasons:
    - a medoid is a real applicant, so a decision can be explained by a comparable case;
    - an equal prototype budget per class keeps the 8.07% minority from being outvoted;
    - observation masks let thin-file applicants be compared without imputed values.
  - Before trusting the idea we checked the class geometry (pilot: 20% sample, fold 1). Among the 15 nearest neighbours, the defaulter share is 0.141 around defaulters and 0.067 around non-defaulters, a lift of 1.75. But an LDA axis already reaches AUROC 0.752 with a Fisher ratio of only 0.438. Risk looks like a shift, not a set of clusters, so we expected prototypes to be at best a complement.
  - The full-data tests confirm it:
    - adding the prototype and one-class blocks to a GBDT gives no gain (E4-E7, p from 0.39 to 0.89; slide 34 quotes "E3-E7, p = 0.25 to 0.89" because E3's p is 0.247);
    - the best standalone prototype model reaches 0.7381, against 0.7844 for default LightGBM and 0.7906 for U1.
- **(d) 口頭回答:**
  > 我們做 prototype 有三個設計理由:第一,medoid 是真實的申請人,可以用「跟你很像的那位借款人」來解釋決策;第二,每個類別分配相同數量的 prototype,8.07% 的違約者不會被多數類淹沒;第三,用缺值遮罩,讓資料很少的申請人不用被補值硬拉到中位數。不過我們先做了幾何診斷,這是 20% 抽樣的 pilot:違約者附近 15 個鄰居裡的違約比例是 0.141,非違約者附近是 0.067,大約 1.75 倍,有局部聚集;但 LDA 一條線性軸就有 0.752 的 AUROC。所以違約比較像整體的「偏移」,不是一群群的 cluster。全資料的結果也證實了:加進 GBDT 沒有顯著增益,單獨的 prototype 模型最好只到 0.738。這是一個誠實的負面結果。
- **(e) Evidence:**
  - Base rate 8.07%: slide 7; [M]:26.
  - 0.141 / 0.067 / 1.75, LDA 0.752, Fisher ratio 0.438: [GEO] rows `E_knn`, `B_lda,auroc_valid`, `B_lda,fisher_ratio_valid` (as cited at [M]:63-69).
  - E4-E7 p 0.5270 / 0.8910 / 0.3916 / 0.6551; E3 p 0.2468: [R4] `delong_p`.
  - Standalone prototype 0.7381: [R2] "Balanced Prototype overlap_l2 Top-40 Features" `auroc` 0.738086.
  - 0.7844 / 0.7906: [MM] `AUROC`.
- **(f) Risky follow-up:** "Then why keep them in the talk?"
  - Answer: A3 is a research question, and "no measurable gain at full scale" answers it. Reporting it stops us overclaiming (slide 8, "Negative result").
  - Do not claim the interpretability benefit was shown; see Q12.
- **(g) Speaker:** 李嘉盛 (motivation); 黃昱博 backs up on the geometry diagnostic.

---

## Q2. The opening cost λ = 0.30 was fixed, not tuned, and FL-Median opened only about 2 medoids per class. What does λ mean, and is "adaptive" meaningful?

- **(a) 中文:** FL-Median 的開設成本 λ 固定在 0.30、沒有調參,結果每類只開了大約 2 個 medoid。λ 的意義是什麼?這樣還算「自適應」嗎?
  **English:** Your opening cost λ = 0.30 was never tuned, and FL-Median opened only about two medoids per class. What does λ mean, and is "adaptive" meaningful here?
- **(b) Likelihood: High.**
  - "Number of medoids adapts to class geometry" is a bullet on slide 19.
  - The roughly 2 count is in the report.
  - QA_PREP D2 already flags this question.
- **(c) Answer:**
  - **Where 0.30 came from.** It came with the original code. The audit found 0.30, 0.08 and 0.18 hard-coded there. We kept it as `ablation.fl_lambda`; choosing λ on inner folds is planned, not done.
  - **What it means.** In E5 each row is weighted 1/n_y, so the weights sum to 1. The greedy solver opens another medoid only if it lowers the class's *mean* squared overlap-L2 distance by more than 0.30.
  - **The count is stable across data sizes.** The FL block adds:
    - 2 per class in the 5% smoke run (E5 6 minus E4 4);
    - 2 per class at 1% of train (U7 pilot, 14 minus 12);
    - 1.8 / 2.0 on full data (13.8 / 14.0 minus 12).
    So λ relative to the distance scale sets the count, not the sample size.
  - **What this does to the features.** With fewer than 5 medoids, the 5-nearest-distance columns are padded with the farthest medoid's distance. The 12-column E5 block therefore carries little more than two distances per class plus a margin and a ratio.
  - **Effect on AUROC.** The FL block adds −0.00004 (p = 0.89) over E4 in the default-LightGBM ladder. On tuned U1, E5 (E4 block + FL block together) vs E3 is −0.0004 (Holm p = 0.38); the U1 ablation has no separate E5-vs-E4 test.
- **(d) 口頭回答:**
  > λ = 0.30 是原始程式就有的值,我們沒有調,用 inner fold 選 λ 是列在 planned。它的意思很具體:每個樣本權重是 1/n_y、加總為 1,所以 greedy 只有在「多開一個 medoid 能讓這一類的平均平方距離下降超過 0.30」時才會開。結果在 5% smoke、1% 的 pilot 和全資料,都只多開大約 2 個,所以數量是由 λ 和距離尺度決定的,不是由樣本數。也因此 E5 這 12 個特徵裡,有好幾欄其實是重複填補的最遠距離,資訊量很少。在預設 LightGBM 的 ablation 裡,FL 區塊相對 E4 的效果是 −0.00004,p = 0.89;在調過的 U1 上,E5(兩個區塊一起)相對 E3 是 −0.0004,也不顯著。所以我們不宣稱「自適應」有幫助,λ 沒調是我們明確承認的限制。
- **(e) Evidence:**
  - 0.30 hard-coded in the original code: [AUD] row R3.4-3 ("the code hard-codes 0.30, 0.08, 0.18").
  - Current config: `config.yaml:66` `fl_lambda: 0.30`; λ tuning planned: [M]:430.
  - Weights 1/n_y: `src/ablation_experiments.py:334` (`sample_weight=np.full(len(rows), 1.0/len(rows))`).
  - Gain rule (gain minus λ, stop if ≤ 0): `src/prototype_model.py:943-950`.
  - Medoid counts:
    - smoke: [R4smoke] E4 4.0, E5 6.0 `n_prototypes_c0/c1`;
    - U7 pilot: [U7] `u7_per_repeat.csv` fraction 0.01, repeat 0: E4 12/12, E5 14/14;
    - full data: [R4] E4 12.0/12.0, E5 13.8/14.0.
  - Padding: `src/ablation_experiments.py:267-281` (`_sorted_nearest` pads with the row max; 5 per class + margin + ratio = 12 columns); [R4] `n_features` E4 986.4 to E5 998.4.
  - AUROC: [R4] E5 (`compare_to` E4) `delta_AUROC` −0.0000358, `delong_p` 0.8910; [U1abl] E5 (`compare_to` E3) −0.000362, `delong_p_holm` 0.3765.
- **(f) Risky follow-up:** "Would a smaller λ open more medoids and help?"
  - **Not tested for E5.** Closest evidence:
    - the class-agnostic E6 levels with λ = 0.08 and 0.18 still opened only 3.0 and 2.0 medoids, and E6 vs E5 was −0.0002 (p = 0.39);
    - E4, with 12 centres per class, also adds nothing over E3 (−0.0002, p = 0.53).
    So "more prototypes" did not help either.
  - If asked why λ cannot simply be copied between settings: λ is not scale-free. The audit reasoned from the pre-fix code (its own words: "reasoning from the code, not a measured count") that on unscaled distances (median about 370) the gains would far exceed 0.30, so FL-Median would almost always open the maximum. The full solver's default is 0.05 on a different (Gower) distance. The fix is to tune λ on inner folds over a grid scaled to the distance range.
  - Evidence:
    - [R4] E6 `n_prototypes_hier` [3.0, 2.0], `delta_AUROC` −0.000227, p 0.3916; E4 p 0.5270;
    - `src/ablation_experiments.py:163-164` (E6 levels = hierarchy_lambdas minus fl_lambda);
    - [AUD] R3.4-4;
    - `config.yaml:22` `opening_cost: 0.05`.
- **(g) Speaker:** 黃昱博.

---

## Q3. Why facility location rather than k-means, k-medoids or a fixed K? And is your E4-vs-E5 comparison fair?

- **(a) 中文:** 為什麼用 facility location,而不是 k-means、k-medoids 或固定 K?E4 和 E5 的比較公平嗎?
  **English:** Why facility location instead of k-means, k-medoids or a fixed K? And is E4 vs E5 a fair comparison?
- **(b) Likelihood: High.**
  - Slide 34 lists E4 "fixed-K" and E5 "adaptive FL-Median" as separate stages.
  - "Ablation design" is a progress-review common issue (`docs/course/DSP_2026_Progress_Review_Common_Issues.pdf`, Expected Methods).
- **(c) Answer:**
  - **Why facility location.** It chooses the number of medoids from the data, through the opening-cost trade-off. Its medoids are real applicants rather than averages. It works with any dissimilarity, so each medoid is a real row with its own observation mask and no centre has to be averaged from partially observed coordinates. (Do not say k-means is impossible under masks: our own E4 computes k-medians centres coordinate-wise over observed values.)
  - **The test is not a clean head-to-head.** The ladder is cumulative: E5 = the E4 block (12 k-medians centres per class) plus the FL block. So E5 vs E4 asks whether FL distances add anything to fixed-K distances. It is not count-matched.
  - **Not run:** the matched-K stage E4b, whose K would equal FL-Median's own count per fold.
  - **What we can say:**
    - neither block adds anything: E4 vs E3 −0.0002 (p = 0.53); FL block (E5 vs E4) −0.00004 (p = 0.89);
    - in a small-data pilot (fold 1, 1-10% of train), E5 − E3 lies between −0.0044 and +0.0025, so there is no small-data advantage either.
- **(d) 口頭回答:**
  > 選 facility location 的設計理由是:它用開設成本自動決定 medoid 數量,而且 medoid 是真實申請人,不是平均出來的點;它也能用任何相似度,中心不必從部分觀測的座標平均出來。但我們要誠實說,目前的比較不是乾淨的一對一:ablation 是累加的,E5 是在 E4 的 12 個中心上「再加」FL 的區塊,而且數量沒有對齊。對齊數量的 E4b 我們規劃了但沒有跑。目前能說的是:固定 K 區塊相對 E3、FL 區塊相對 E4 都沒有顯著增益,在 1% 到 10% 的小資料 pilot 裡也沒有優勢。所以我們不宣稱 adaptive 比 fixed-K 好。
- **(e) Evidence:**
  - Cumulative stages: [RES]:133-136; `src/ablation_experiments.py` STAGES (E4 `proto_fixed`; E5 `proto_fixed`, `proto_fl`).
  - E4 is k-medians, K = 12: `src/ablation_experiments.py:284-297`; `config.yaml:62` `fixed_k: 12`.
  - E4 −0.000190, p 0.5270; E5 −0.0000358, p 0.8910: [R4].
  - E4b not run: [RES]:137 (`\resultpending`); [AUD] R3.4-4.
  - U7 pilot: [U7] `u7_delta_by_fraction.csv` E5-E3 `delta_mean` from −0.00436 (fraction 0.01) to +0.00254 (fraction 0.10).
- **(f) Risky follow-up:** "So you cannot claim adaptive is better than fixed?"
  - Correct, and we don't claim it. Because 12 centres per class add nothing either, our reading is that no prototype count would help a GBDT that already sees the relational features. This reading is an inference, not a tested result.
  - Remedy: run E4b (K = 2 per class) and a standalone FL-Median classifier. R2 had none; [M]:708-709.
- **(g) Speaker:** 簡駿騏 (ablation); 黃昱博 backs up on the algorithm.

---

## Q4. Why a missing-aware overlap distance instead of imputing and using Euclidean distance? Did you compare them?

- **(a) 中文:** 為什麼用只比對「兩人都有觀測值」的 overlap 距離,而不是先補值再算歐氏距離?你們有直接比較嗎?
  **English:** Why an overlap distance on jointly observed features rather than imputation plus Euclidean distance? Did you compare the two?
- **(b) Likelihood: High.**
  - This is the core of C3 (slides 7, 16 and 19).
  - Asking "what is it compared against?" is natural.
- **(c) Answer:**
  - **Missingness here is structural, not random.** OCCUPATION_TYPE is missing for 31.35% of rows, and 55,357 of the 96,391 missing rows are pensioners. EXT_SOURCE_1 is missing for 56.4%. Imputation would treat "not reported" as an average value.
  - **The masks carry signal.** Missing indicators alone reach AUROC 0.6197 on full data.
  - **Not run:** a head-to-head of imputed-Euclidean against overlap distance for the prototype and k-NN models. We have no direct evidence either way.
  - **Do not present P0-01 as that comparison.** P0-01 was a step-order bug: a scaler fitted after median imputation left zero-IQR currency columns unscaled. In that pre-fix code the distance median was about 370, 74-80% of RBF similarities were exactly 0, and the prototype AUROC was about 0.5 (5% diagnostic, pre-fix code). It shows that imputing before scaling can break distances, not that overlap distance beats imputation plus Euclidean.
  - **Inside R2 the distance choice does matter:** k = 51 inverse-distance k-NN reaches 0.7201 with cosine overlap vs 0.7008 with L2 overlap.
- **(d) 口頭回答:**
  > 這份資料的缺值是有結構的,例如職業欄缺 31%,其中大多是退休人士;EXT_SOURCE_1 缺 56%。先補中位數再算歐氏距離,等於把「沒填」當成「平均值」。全資料上只用缺值指標就有 0.62 的 AUROC,表示「缺」本身就是訊號。不過我們要老實說:對 prototype 和 k-NN,我們沒有做「補值+歐氏」對「overlap」的正面對照,所以沒有直接證據說哪個比較好。我們踩過的 P0-01 是另一回事:先補中位數再縮放,讓部分欄位沒被縮放,大部分相似度變成 0,模型掉到 0.5 左右;它說明步驟順序很重要,但不是這兩種距離的比較。另外在 R2 裡距離的選擇確實有影響,cosine overlap 的 k-NN 是 0.720,L2 overlap 是 0.701。
- **(e) Evidence:**
  - 31.35%, 55,357 of 96,391: [M]:37-39 (SRC `reports/external_data_audit.md` §1.2, §1.4).
  - 56.4%: [AUD] §1 item 6.
  - 0.6197: `results/findings/n1_full_pooled/pooled_arms.csv` `miss_ind` `pooled_auroc` 0.61966.
  - P0-01 (pre-fix, 5% diagnostic): [M]:619-626 and table at [M]:640-648 (SRC `audit/00_repo_map.md` §1 item 2, §4(c)): distance median 359-388, zero-similarity share 0.744-0.801, prototype AUROC 0.491-0.527.
  - k-NN 0.720127 / 0.700763: [R2] (k51 inverse_distance, overlap_cosine / overlap_l2).
- **(f) Risky follow-up:** "With overlap normalisation, two applicants who share one observed feature can look identical."
  - True for the overlap-L2 we evaluated: it divides by max(1, number of jointly observed features).
  - The Gower variant adds a penalty γ(1−ρ) and a minimum overlap ratio ρ_min = 0.1. However, it is used only in the full FL solver, which has no full-data run (Q6).
  - For LightGBM itself the imputation choice does not matter (M2 pilot, 20% sample): native NaN 0.7626, median 0.7614, MICE 0.7622, all p >= 0.31.
  - Evidence: [M]:340-359; `config.yaml:20,26`; [CPC] "M2 imputation, 20% sample" bullet.
  - What we would do: add an imputed-Euclidean arm to R2 on the same folds.
- **(g) Speaker:** 黃昱博.

---

## Q5. You tuned LightGBM (U1) but not the prototype models. Is the comparison fair? How were K = 12 / 30 / 10 / 8 and γ chosen?

- **(a) 中文:** LightGBM 有調參(U1),prototype 卻沒有,這樣比較公平嗎?K = 12、30、10、8 和 γ 是怎麼決定的?
  **English:** U1 was tuned but the prototype models were not. Is that a fair comparison, and how were K and γ chosen?
- **(b) Likelihood: High.**
  - "Fair comparison (training settings)" is a progress-review common issue.
  - Slide 21 shows U1's tuned settings next to untuned prototype slides.
- **(c) Answer:**
  - **The tuning is asymmetric, and we say so.**
    - U1 picked between two configurations on an inner holdout (inner AUROC 0.7694 vs 0.7683).
    - The prototype hyperparameters came from the config and were never tuned: E4 K = 12, R2 K = 30, Dual-Manifold K = 10, Hybrid K = 8, γ = 1, λ = 0.30.
  - **Two results bound what tuning could change:**
    - the R2 prototype rows (10 rows, 9 distinct configurations: 6 selection mode × distance, plus top-20/40/80 feature tiers; the "All Features" row is the same model as supervised L2 K30) span 0.6964-0.7381, and the best is still 0.046 below the *untuned* default LightGBM (0.7844);
    - as added features, the prototype blocks give nothing even to the tuned U1 (E4 +0.0001, E5 −0.0004, both vs E3; Holm p >= 0.38).
  - **Caveat on U1's own tuning:** the two-configuration choice was made in a pilot (20% sample, one outer fold); only the chosen configuration was then run on full data.
- **(d) 口頭回答:**
  > 這個問題很公平,我們的調參確實不對稱:U1 在 20% 抽樣的 pilot 裡,用 inner holdout 從兩組設定中挑一組;prototype 的 K、γ、λ 都是設定檔的固定值,沒有調。但有兩個結果限制了調參能改變多少:第一,R2 裡九種不同的 prototype 設定的範圍是 0.696 到 0.738,最好的一組仍比「沒調過」的預設 LightGBM 0.784 低 0.046;第二,把 prototype 特徵加到「調過的」U1 上,變化只有 +0.0001 和 −0.0004,都不顯著。所以我們認為差距不是調參造成的,但嚴格來說,我們沒有做 prototype 的調參實驗。
- **(e) Evidence:**
  - U1 inner choice (pilot; `warning`: "single outer fold, 20% sample"): `results/smoke/20261205T055643Z_pilot_u1_tuned_lgbm/summary.json` `variants.cfgB_nl16_cs0.2.inner_auc` 0.76939, `cfgA_nl32_cs0.3.inner_auc` 0.76832; [RES]:516.
  - 9 distinct R2 configurations: [R2] 10 prototype rows; [RES]:36 ("All Features" = supervised L2, 0.696355 vs 0.696354).
  - K / γ / λ:
    - `config.yaml:62` `fixed_k: 12`, `config.yaml:20` `gamma: 1.0`, `config.yaml:66`;
    - R2 K30 in the model names of [R2];
    - Dual K = 10 and Hybrid K = 8: `src/run_experiments.py:642,645`.
  - R2 range 0.696354-0.738086: [R2].
  - 0.7844: [MM].
  - Gap: 0.784356 − 0.738086 = 0.046270 ([RES]:34).
  - U1 ablation: [U1abl] E4 +0.0000925 (Holm 1.0), E5 −0.000362 (Holm 0.3765).
- **(f) Risky follow-up:** "R2 has no DeLong test, so how do you know the gap is real?"
  - R2 saved no paired tests.
  - The fold SD of the R2 prototype rows is at most 0.0129, so a 0.046 gap is several fold SDs ([R2c] `AUROC_std` max 0.012864).
  - Do not invent a p-value.
- **(g) Speaker:** 簡駿騏.

---

## Q6. Your challenge map puts interpretability under C3. Where are the medoid explanations? Is every challenge actually solved?

- **(a) 中文:** C3 包含可解釋性,但投影片上沒有任何 medoid 解釋的例子。每個 challenge 真的都有被解決嗎?
  **English:** C3 includes interpretable underwriting, yet no medoid explanation is shown. Is every challenge actually solved?
- **(b) Likelihood: Medium-High.**
  - "Challenge mapping" and "claims vs evidence" are both common issues in the course PDFs.
  - The course spec says every listed challenge must be solved by a part of the method (`docs/course/DSP-2026Fall-Term-Project-Final_Presentation (2).pdf`, D.2).
- **(c) Answer:**
  - **C2 is solved and measured:** six tables +0.0160, temporal windows +0.0012.
  - **C1 is handled through calibration rather than resampling.** Class weights barely move AUROC but push ECE from 0.0025 to 0.2939. The final U1 uses no weights and has ECE 0.0020.
  - **C3 is partly solved:**
    - observed-value scaling (with the standardised stacker) fixed the prototype collapse (Dual / Hybrid private LB 0.55 / 0.51 before, 0.69862 / 0.75709 after; the pre-audit "Hybrid" upload was a blend built on the Hybrid, not the plain model);
    - but the prototypes add no ranking signal;
    - the real-borrower medoid profiles were never produced (R4 saved only the medoid counts).
  - **Interpretability was measured another way.** On full data:
    - monotone constraints cost 0.0012;
    - a 30-variable WoE scorecard scores 0.7619;
    - an EBM on the top-50 features scores 0.7818, against 0.7851 for free LightGBM.
- **(d) 口頭回答:**
  > 我們逐一說明:C2 有完整驗證,六張表 +0.016、時間窗 +0.0012。C1 我們的結論是「處理不平衡主要影響校準,不是排序」,class weight 讓 ECE 從 0.0025 變成 0.29,所以最終模型不用 class weight,ECE 0.002。C3 是部分解決:縮放修正讓 prototype 模型從崩潰恢復,但 prototype 沒有帶來排序增益;我們承諾的「真實借款人 medoid 範例」沒有做出來,R4 只存了 medoid 數量,這是我們的缺口。可解釋性我們改用別的方式量化:單調限制只損失 0.0012,EBM 只比完整 LightGBM 低約 0.003。
- **(e) Evidence:**
  - E1 / E2: [R4] `delta_AUROC` 0.015954 / 0.001151.
  - ECE: `results/findings/h2_full_pooled/h2_pooled_arms.csv` `ece10_mean` none 0.002548, class_weight 0.293930; U1 bag ECE 0.001971: [MM].
  - Kaggle: [M]:611 (pre-audit 0.55194 / 0.50912); `tables/kaggle_submissions.csv` (post-fix 0.69862 / 0.75709; pre-audit Hybrid row notes: `sub_calibrated_hybrid_ensemble.csv`; footnote in [RES]:359).
  - Medoid profiles not produced: [M]:433; [RES]:147 (`\resultpending`).
  - F4: `results/runs/20261205T125722Z_findings_f4_interpretability_cost/metrics.csv` (monotone delta −0.001248; woe_oof 0.761850; free_lgbm 0.785121).
  - S4: [CPC] "S4 EBM pooled" bullet (EBM top-50 0.7818, free LightGBM 0.7851).
- **(f) Risky follow-up:** "So C3 is not solved."
  - Say "partly". Missingness is handled without loss: imputation choice is null for LightGBM (M2, pilot), and missing indicators are kept.
  - The medoid explanations exist in code (`explain_instance`, [M]:389-391) but were not evaluated. Name them as future work; do not claim them.
- **(g) Speaker:** 李嘉盛 (challenge to contribution alignment); 簡駿騏 backs up on the numbers.

---

## Q7. Hybrid design: why train the GBDTs on a "prototype-stratified subset", and why does the Hybrid (0.7614) lose to its own base LightGBM (0.7844)?

- **(a) 中文:** Hybrid 為什麼要用「prototype 分層抽樣」的子集訓練 GBDT?為什麼 Hybrid 反而比它自己的 LightGBM 低?
  **English:** Why fit the Hybrid's GBDTs on a prototype-stratified subset, and why does the Hybrid score below plain LightGBM?
- **(b) Likelihood: Medium-High.**
  - The design is on slide 20 ("all defaulters + 50% of non-defaulters").
  - The low score is on slide 33.
- **(c) Answer:**
  - **The design was meant to be structured undersampling for C1.** It keeps all defaulters and samples non-defaulters cluster by cluster, so that every non-default region is represented. A cross-fitted isotonic stacker then restores calibration; the Hybrid's ECE is 0.0012.
  - **But each base model sees much less data.** The code fits the base GBDTs inside a 2-fold inner split, and then only on the subset. Prediction averages the two inner models with no refit, so each GBDT sees about half of the outer-training defaulters and about a quarter of the non-defaulters.
  - **The learning curve shows the cost of that, but not all of the gap.** Default LightGBM scores 0.7693 at 25% and 0.7776 at 50% of the training rows, against 0.7844 at 100%. The Hybrid (0.7614) is below even the 25% LightGBM, so data reduction is a plausible main cause but leaves about 0.008 unexplained (the learning-curve subsets are random, not "all defaulters + 50%", so they are not an exact match). The cause was not isolated by an experiment.
  - We did not inspect the Hybrid's internal stacker weights, so we cannot say how much the prototype meta-features contributed inside it. One level up, the R6 stacker gives the Dual and Hybrid outputs |β| ≤ 0.011.
- **(d) 口頭回答:**
  > Hybrid 的設計是「有結構的欠採樣」:保留全部違約者,非違約者按 prototype 群各抽 50%,讓每一區的正常客戶都有代表,最後用交叉擬合的 isotonic stacker 把機率校準回來,所以它的 ECE 只有 0.0012。但檢查程式後我們發現代價:base GBDT 是在內層 2-fold 的一半資料上、再抽子集訓練,預測時也沒有用全部資料重訓,所以每個 GBDT 大約只看到四分之一的非違約者。我們的學習曲線顯示,預設 LightGBM 用 25% 資料是 0.769、100% 是 0.784。Hybrid 的 0.761 甚至比 25% 資料的 LightGBM 還低,所以資料量被切小應該是主要原因之一,但不能解釋全部,剩下約 0.008 的差距我們沒有用實驗拆解。我們的解讀是資料量是主因,但這是推論,不是測過的結論。
- **(e) Evidence:**
  - Design: [M]:460-468.
  - Code:
    - `src/traditional_models.py:70` (`K=8`, `n_splits=2`);
    - `:111-127` (inner StratifiedKFold; `prototype_stratified_subset(X[train], y[train], retain=0.5)`);
    - `:137` (`final_models_ = None`);
    - `:143-152` (prediction averages the inner-fold models).
  - Hybrid AUROC 0.761360 and ECE 0.001230; LightGBM 0.784356: [MM].
  - Learning curve: [LC] lgbm AUROC 0.769316 (0.25), 0.777561 (0.50), 0.784356 (1.00).
  - Stacker coefficients: `report/latex/sections/05_experimental_setting.tex:90` (SRC `kaggle_submission_diagnostics.csv`: dual −0.006188, hybrid −0.000370, catboost −0.010699).
- **(f) Risky follow-up:** "Then why not refit the base models on all rows?"
  - That is the fix: use the inner split only to produce the stacker's meta-features, then refit the GBDTs on all outer-training rows, as U1 does.
  - **Not tested.**
  - Also expect the cost question. Hybrid fit takes 13,462 s over 5 folds, against 193 s for default LightGBM (machine shared; accurate to a factor of about 2-3) ([O10] R6 hybrid / R6 lightgbm; [CON] L5).
- **(g) Speaker:** 黃昱博.

---

## Q8. Why was the full facility-location solver (Gower distance plus swaps) never used in the full-data runs? Was the method on slide 19 evaluated at all?

- **(a) 中文:** 方法章節描述的是 Gower 距離加 swap 精修的完整 facility-location solver,為什麼全資料實驗沒用它?投影片上的方法到底有沒有被驗證?
  **English:** Your method describes a facility-location solver with Gower distance and swap refinement. Why wasn't it used in any full-data run? Was the method you present actually evaluated?
- **(b) Likelihood: Medium-High.**
  - "Proposed / Implemented / Evaluated modules" is a progress-review common issue.
  - The report itself states this gap ([CON] L5).
- **(c) Answer:**
  - **What happened.** The audit found two FL-Median implementations. The one matching the plan, `FacilityLocationMedoidClassifier` (Gower-style distance, greedy opening plus two swap passes), was not wired into any experiment.
  - **Why we kept it that way.** CPU budget: the report's limitation L5 gives the full-data run list as about 15-30 CPU-hours before the freeze, and checkpoint C estimated 17-35 h sequential with a 12/8 deadline; the report lists "full solver not used in any full-data run" as one of the compromises this forced. So E5 uses the lighter greedy `FLMedianKMedoids`: squared overlap-L2, a pool of 256 candidates drawn from at most 4,000 rows per class, and no swaps. The full solver remains "planned".
  - **Honest summary:** what we evaluated is a simplified FL-Median.
  - **What we can and cannot say about the impact.** One-for-one swaps keep the number of medoids fixed by construction, so swaps alone could change *which* applicants are medoids but not the count. The full solver also differs in distance (Gower with missingness penalty) and default opening cost (0.05), so its medoid count and AUROC are unknown. The only bound we have is indirect: fixed-K with 12 centres per class also gave nothing.
- **(d) 口頭回答:**
  > 這點我們在報告裡也直接寫了:符合原設計的完整 solver,也就是 Gower 距離加 swap 精修,有實作,但沒有接進任何全資料實驗。原因是運算預算:全資料實驗清單估計要 15 到 30 個 CPU 小時(checkpoint 估計循序跑 17 到 35 小時),截止日是 12/8,所以 E5 用的是比較輕量的 greedy 版本,在每類最多 4,000 筆、256 個候選裡選,而且沒有 swap。所以嚴格來說,我們驗證的是簡化版 FL-Median。一對一 swap 本身不會改變 medoid 的數量,只會改變是哪幾個人;但完整 solver 的距離和開設成本也不同,所以它會開幾個、效果如何,我們不知道。唯一間接的參考是:固定 12 個中心的 E4 也一樣沒有增益。
- **(e) Evidence:**
  - Two implementations, full solver not wired in: [AUD] §1 item 4 (line 36).
  - Full solver: [M]:409-424; `src/prototype_model.py:532-541` (default `opening_cost=0.05`), `:564` (uses `weighted_overlap_distance`), `:632` (`range(2)` swap passes).
  - 15-30 CPU-hours and "This forced several compromises": [CON]:198-200 (L5). 17-35 h, deadline 12/8: [CPC]:37 "Totals" and :22.
  - E5 greedy settings: [M]:425-431; `config.yaml:69` `fl_fit_rows: 4000`; `src/prototype_model.py:937` (`candidate_limit`).
  - "Not used in any full-data run": [CON]:200.
  - Status "planned": [M]:697 (module table).
- **(f) Risky follow-up:** "How long would the full solver take?"
  - **We have no timing for it.** The timing pilots cover only Dual and Hybrid (`results/smoke/20261205T063053Z_pilot_timing_proto_full_f20/summary.json`). Say so; do not estimate on the spot.
- **(g) Speaker:** 黃昱博.

---

## Q9. Your distances are not metrics under missingness, yet you cite Jain-Vazirani. Do facility-location guarantees still apply?

- **(a) 中文:** 你們的缺值距離在缺值下不是 metric,卻引用 Jain-Vazirani 的近似演算法。那近似保證還成立嗎?
  **English:** Under missingness your distance is not a metric. Do the facility-location approximation guarantees you cite still hold?
- **(b) Likelihood: Medium-High.**
  - Slide 40 lists this as a limitation, and the Jain-Vazirani reference is on slide 42.
  - Theory-minded instructors pick up on exactly this.
- **(c) Answer:**
  - No. Each pair is compared on its own set of jointly observed coordinates, so the triangle inequality can fail. The greedy solver also works on *squared* overlap-L2, which is not a metric even with complete data.
  - Jain-Vazirani bounds assume a metric, so we claim no guarantee. FL-Median here is a heuristic, judged only by cross-validated AUROC.
  - A metric-axiom auditor exists in code, but it is exploratory and not evaluated. The audit also found that its "dual bound" is not a valid lower bound, so we report no optimality gap.
- **(d) 口頭回答:**
  > 不成立,我們在 limitation 頁也寫了。因為每一對申請人比較的是「各自共同觀測到的特徵」,集合每次不同,三角不等式可能不成立;而且 greedy 用的是平方距離,本來就不是 metric。Jain–Vazirani 的近似保證需要 metric,所以我們不宣稱任何理論保證,FL-Median 在這裡就是一個啟發式方法,只用交叉驗證的結果來評估。程式裡有一個檢查 metric 公理的工具,但還沒有正式評估;我們也發現它算的 dual bound 不是合法的下界,所以不報任何 optimality gap。
- **(e) Evidence:**
  - Limitation: [CON]:162-168; slide 40.
  - Squared distances in the greedy: `src/prototype_model.py:941,945` (`** 2`).
  - Auditor not evaluated, dual bound invalid: [AUD] row R3.4-11; `src/experimental_primal_dual.py:12` (`MetricAxiomAuditor`).
- **(f) Risky follow-up:** "How often is the triangle inequality violated on your data?"
  - **Unknown, because it was not measured** ([CON]:168 `\resultpending`).
  - We would run the auditor on random triples under the real masks. The audit notes that it checks 4,096 random triples ([AUD] R3.4-11).
  - Another option is to use a penalised Gower distance bounded in [0, 1+2γ] and report the violation rate.
- **(g) Speaker:** 黃昱博.

---

## Q10. Why a cross-fitted, isotonic-calibrated logistic stacker? What did it actually learn?

- **(a) 中文:** 為什麼 stacker 要用交叉擬合的 logistic 回歸再加 isotonic 校準?它實際學到什麼?
  **English:** Why a cross-fitted logistic stacker with isotonic calibration, and what did it learn?
- **(b) Likelihood: Medium.**
  - Slide 20 shows the stacker, and E9 is on slide 34.
  - Stacking leakage is a classic examiner topic.
- **(c) Answer:**
  - **Why it was redesigned.** The audit found three defects:
    - in-sample second-level models (the E9 stacker, P0-03-14);
    - Kaggle blend weights chosen from test-prediction statistics (P0-03-16);
    - a degenerate pre-fix stacker, which received unstandardised distance meta-features (SD 2.5×10³ to 1.7×10⁴) and returned coefficients [0, 0].
  - **The fix.** The stacker standardises its inputs, fits a class-balanced L2 logistic regression, and fits isotonic calibration on a held-out third over 3 splits. It is trained only on OOF meta-features, and E9 is cross-fitted over the outer folds.
  - **Results:**
    - E9 adds +0.0001 (p = 0.27);
    - the R6 stacker puts its weight on LightGBM (0.565) and XGBoost (0.585), and Dual / Hybrid / CatBoost get |β| ≤ 0.011;
    - stacked AUROC is 0.7856, below U1 at 0.7906, though it is well calibrated (ECE 0.0003).
- **(d) 口頭回答:**
  > 這個設計是為了修正稽核找到的問題:原本第二層模型是 in-sample 訓練的,Kaggle 的 blend 權重甚至參考了測試集預測;修正前的 stacker 因為距離特徵沒有標準化,係數全部變成 0。現在的做法是:先標準化、用 class-balanced 的 L2 logistic,再用留出的三分之一做 isotonic 校準,而且只用 out-of-fold 的預測來訓練。結果它幾乎只用 LightGBM 和 XGBoost,係數約 0.57 和 0.58,prototype 模型的權重接近 0。E9 只多 0.0001,不顯著。所以 stacker 本身是對的,只是 prototype 輸出沒有帶來新資訊。
- **(e) Evidence:**
  - Audit rows: [AUD] lines 24-27 (P0-03-14/16/18).
  - Pre-fix stacker: [M]:627-630 (SRC `audit/00_repo_map.md` §1 item 2, §4(c)).
  - Design: [M]:469-483; `src/prototype_model.py` `make_calibrated_stacker`.
  - E9: [R4] `delta_AUROC` 0.000149, p 0.2690.
  - R6 coefficients: `report/latex/sections/05_experimental_setting.tex:90`.
  - AUROC / ECE: [MM] Stacked L2 (R6) 0.785597 / 0.000337, U1 bag 0.790563.
- **(f) Risky follow-up:** "A blend of everything must beat U1."
  - It doesn't. A cross-fitted blend of 12 OOF columns scores 0.78990 against 0.78988 for U1 alone (+0.00002, p = 0.61), with weight 0.91 on U1 ([CPC] "U4 blend" bullet; `results/runs/20261205T163217Z_u4_blend_calibrate`).
- **(g) Speaker:** 簡駿騏 (results); 黃昱博 backs up on the architecture.

---

## Q11. Dual-manifold: why combine class prototypes with a one-class manifold? Your ablation's "one-class" stage used IsolationForest, not your manifold. Which did you test?

- **(a) 中文:** Dual-Manifold 為什麼要結合類別 prototype 和 one-class 正常流形?而且 ablation 的 E7 用的是 IsolationForest,不是你們的流形,到底測了哪一個?
  **English:** Why combine class prototypes with a one-class manifold, and why does E7 test IsolationForest rather than your own manifold?
- **(b) Likelihood: Medium.**
  - The design is on slide 19.
  - The Dual-Manifold score of 0.6919 on slide 33 is the lowest in the table.
- **(c) Answer:**
  - **The design comes from the geometry pilot.** An IsolationForest fitted on non-defaulters scores AUROC 0.616, and its top decile has a default rate of 0.154 against 0.0814 (20% sample, fold 1). So "distance from normal behaviour" looked like a second view next to class support.
  - **How it is built.** Dual-Manifold combines:
    - Manifold A: class k-medians centres with log-sum-exp support;
    - Manifold B: centres on y = 0, each with a 90th-percentile radius, scored by the mean of the 5 smallest standardised distances.
    The two are stacked on inner 3-fold OOF scores.
  - **Results.** On full data it reaches 0.6919 (ECE 0.0049). In the ablation, E7 adds an IsolationForest score (−0.0001, p = 0.66), and G2 tests the same score directly (−0.0004, p = 0.15).
  - **Not tested:** the radius-manifold score on its own as a GBDT feature. It was evaluated only inside the Dual-Manifold model.
- **(d) 口頭回答:**
  > 這個設計來自幾何診斷的 pilot:只用非違約者訓練的 IsolationForest,AUROC 有 0.616,最可疑的前 10% 違約率是 15.4%,大約是基準的兩倍,所以「偏離正常行為的程度」看起來是另一個訊號。Dual-Manifold 就是把「離哪一類的中心比較近」和「離正常流形多遠」兩個分數用 stacker 結合。全資料結果是 0.692,明顯低於 GBDT。老實說,ablation 的 E7 和 G2 測的是 IsolationForest 分數,兩者都不顯著;我們自己的半徑式流形分數只在 Dual 模型裡被評估過,沒有單獨當成 GBDT 的特徵測試。
- **(e) Evidence:**
  - IF 0.616, top decile 0.154 vs 0.0814: [GEO] `D_outlier` rows (as cited at [M]:65-67).
  - Design (radius at the 90th percentile, top_m = 5, inner 3-fold): [M]:441-451; `src/prototype_model.py` `_fit_prototype_stage`, `DualManifoldPrototypeClassifier.fit`.
  - 0.691883 / ECE 0.004933: [MM].
  - E7 −0.000118, p 0.6551; G2 −0.000369, p 0.1540: [R4].
  - E7 uses IsolationForest: [M]:570 (table row E7).
- **(f) Risky follow-up:** "Why is Dual even below the standalone prototypes (0.7381)?"
  - Our reading, not a tested cause: Dual runs on all features, and in R2 all-feature prototypes score 0.6964 against 0.7381 on the top-40. Distances over many weighted features seem to lose contrast.
  - Evidence: `src/run_experiments.py:650` (`top_k=None`); for R6, `src/predict_kaggle.py:82,450` (`feature_selection="importance_weighted"`), which keeps all features (`src/preprocessing.py:641-642`); [R2].
- **(g) Speaker:** 黃昱博.

---

## Q12. What do the class-normalised weights 1/n_y actually do if each class is fitted separately?

- **(a) 中文:** 投影片寫 1/n_y 的類別正規化權重可以避免多數類主導,但如果每一類本來就分開擬合,這個權重實際上有什麼作用?
  **English:** Slide 19 says 1/n_y weights avoid majority dominance. If each class is fitted separately, what do they actually change?
- **(b) Likelihood: Medium.**
  - It is an explicit bullet on slide 19.
  - A careful reader will notice that the per-class fits make it redundant.
- **(c) Answer:**
  - **In the objective:** the weights make each class's assignment cost a mean rather than a sum. The opening cost λ_y is then compared with a mean distance, so the number of defaulter medoids does not depend on how few defaulters there are.
  - **In the evaluated E5:**
    - each class is fitted separately on at most 4,000 rows;
    - an outer-training fold holds about 19,860 defaulters (4 × 4,965 per validation fold), so both classes are capped at 4,000;
    - therefore 1/n_y = 1/4,000 for both classes.
  - **So** in E5 the weights only set the units of λ (a per-class mean). The C1 protection there comes from the equal per-class budget and the separate fits.
  - **Where the weights would matter:** an uncapped or joint fit, where non-defaulters outnumber defaulters about 11 to 1 at the 0.0807 base rate.
- **(d) 口頭回答:**
  > 在目標函數裡,1/n_y 讓每一類的成本變成「平均距離」而不是「總和」,所以開設成本是跟平均距離比較,違約者的 medoid 數量不會因為違約者少就被壓低。但老實說,在我們實際評估的 E5 裡,每一類是分開擬合,而且兩類都被抽樣到最多 4,000 筆,所以兩類的權重都是 1/4000,這時它只是讓 λ 的單位變成「每類平均」,沒有改變兩類之間的相對對待。真正處理不平衡的是「每類相同預算、分開擬合」這個設計。1/n_y 要在不抽樣或聯合擬合時才會真正發揮作用。
- **(e) Evidence:**
  - Objective: [M]:399-408.
  - Per-class cap and weights: `src/ablation_experiments.py:326-334`; `config.yaml:69` `fl_fit_rows: 4000`.
  - 4,965 defaulters per validation fold: `results/findings/n1_full_pooled/per_fold_auroc.csv` `n_pos`. 4 × 4,965 = 19,860 is arithmetic.
  - Base rate 0.0807: [M]:26. The 11:1 ratio is arithmetic: 0.9193 / 0.0807 ≈ 11.4.
- **(f) Risky follow-up:** "So the slide overstates the C1 role of the weights?"
  - Yes, for the evaluated version. Say it directly and point to the per-class budget as the real mechanism.
- **(g) Speaker:** 黃昱博.

---

## Q13. How do the distance computations scale to 307k rows × about 1,000 features? Did the k-NN really search all training rows?

- **(a) 中文:** 307,511 筆、約 1,000 個特徵,距離計算怎麼擴展?k-NN 真的對全部訓練資料找鄰居嗎?
  **English:** How do the distance computations scale to 307k rows and about 1,000 features? Did the k-NN search all training rows?
- **(b) Likelihood: Medium.**
  - Slide 30 says "CPU only".
  - Distance methods on 300k rows invite a complexity question.
- **(c) Answer:**
  - **Cost model.** Each distance block costs O(n · m · p): n rows, m prototypes or reference rows, p features. It runs as batched float32 matrix products and never builds an n × n matrix.
  - **Prototypes stay cheap** because m is small. Per-fold feature construction (each including the inner 3-fold cross-fitting) grows from 571 s (E3) to 691 s (E4), 947 s (E5) and 1,274 s (E6).
  - **The FL greedy is the expensive step.** It costs O(M · C · n · p) per class (M ≤ 12 medoids, C = 256 candidates, n ≤ 4,000 rows), which is why it runs on a subsample.
  - **k-NN was not run against the full fold.** It searches a stratified reference set of 10,000 rows from each outer-training fold, which takes about 60 s of inference per fold. The report does not state this cap, so it is a caveat on the R2 k-NN numbers.
- **(d) 口頭回答:**
  > 距離計算是 O(n·m·p),n 是筆數、m 是 prototype 或參考點數、p 是特徵數,用 float32 分批矩陣乘法,從來不建 n×n 的矩陣。prototype 數量少,所以是線性的;全資料每個 fold 的特徵建構從 E3 的 571 秒增加到 E5 的 947 秒。最貴的是 FL 的 greedy,每類是 M 乘 C 乘 n 乘 p,所以我們每類只抽 4,000 筆、256 個候選。k-NN 要特別說明:它不是對全部訓練資料找鄰居,而是每個 fold 抽 10,000 筆分層參考樣本,推論大約每 fold 60 秒;這點報告裡沒寫清楚,R2 的 k-NN 分數可能因此偏低。
- **(e) Evidence:**
  - Batched distances: `src/prototype_model.py:140-180`.
  - Feature seconds (per-fold means): [R4] `feature_seconds` E3 570.6, E4 691.1, E5 946.6, E6 1274.3.
  - FL loop: `src/prototype_model.py:937-953`; `config.yaml:67,69`.
  - k-NN cap: `src/prototype_model.py:742` (`max_reference=10000`), `:756-767` (stratified subsample); `src/run_experiments.py:628-631` (default used).
  - Inference about 59-65 s per fold: [R2c] `Inference_seconds_mean` 59.07-64.68.
  - Feature count about 1,000: [R4] `n_features` E5 998.4.
- **(f) Risky follow-up:** "Then your k-NN result is understated."
  - Possibly. A full reference set is about 25× more queries per row (246,008 / 10,000; arithmetic from [LC] `n_train_mean` at fraction 1.0).
  - Untested. The fix would be an approximate nearest-neighbour index on the full fold.
  - Other costs, for the same discussion (5-fold totals): Dual 16,853 s, Hybrid 13,462 s, one U1 seed 5,451 s ([O10]).
  - R2 prototype fitting on all features took 7,465-21,770 s in total, against 69-165 s on the top-20/40/80 features ([R2] `train_time_s`).
- **(g) Speaker:** 黃昱博; 簡駿騏 backs up on timings.

---

## Q14. Medoids are training rows and the distance weights use labels. Could the prototype features leak?

- **(a) 中文:** medoid 本身就是訓練樣本,距離權重又用到標籤(互資訊、LightGBM gain),prototype 特徵會不會洩漏?
  **English:** Medoids are training rows, and the distance weights are label-based. Could the prototype features leak information?
- **(b) Likelihood: Medium-Low.**
  - The leakage questions on the written list were about folds and encodings. This variant is specific to prototypes.
- **(c) Answer:**
  - **The audit flagged it (P0-03-15).** A medoid's distance to itself is 0, so training rows got in-sample distances that validation rows could not get. That created a train/validation shift in the GBDT features.
  - **The fix.** Every prototype, IsolationForest and LDA block is now cross-fitted with an inner 3-fold split: training rows get their features from generators fitted on the other parts, and validation/test rows use one generator fitted on all outer-training rows.
  - **The feature weights** (mutual information on at most 50,000 rows, plus the gain of a 40-tree LightGBM) are fitted on outer-training rows only.
  - **Pipeline check.** The shuffled-label run gives mean AUROC 0.500 against 0.733 with true labels (5% sample).
- **(d) 口頭回答:**
  > 這是我們稽核時抓到的問題:medoid 本身是訓練樣本,它到自己的距離是 0,訓練列和驗證列的距離特徵分布不同。修正方式是所有 prototype 類的特徵都做 inner 3-fold 交叉擬合:訓練列的特徵來自「沒看過它」的生成器,驗證和測試列用整個外層訓練集擬合的生成器。距離權重也只在外層訓練資料上計算。我們還做了打亂標籤的檢查,整條流程平均 AUROC 是 0.500,真實標籤是 0.733,沒有洩漏跡象。
- **(e) Evidence:**
  - Audit: [AUD] row P0-03-15.
  - Cross-fitting: [M]:543-546; `config.yaml:61` `n_inner: 3`; `src/ablation_experiments.py:181-192`.
  - Weights: [M]:206-209 (SRC `src/preprocessing.py` `LeakFreePreprocessor.fit`).
  - Shuffled labels: `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` `perm_pooled_auc_mean` 0.50008, `runs.true_labels.pooled.auc` 0.73277.
- **(f) Risky follow-up:** "How big would a leak be if there were one?"
  - FE5 measured exactly this on full data. Using validation labels in the k-NN target mean inflates AUROC by +0.0026, while the target encoding alone gives +0.0004 (n.s.).
  - So a leak of this kind would be about the size of the effects we call null. That is why we cross-fit.
  - Evidence: [CPC] "FE5 leaky target encoding" bullet; `results/findings/fe5_leaky_te_full/fe5_summary_arms.csv`.
- **(g) Speaker:** 黃昱博.

---

## Cross-question notes for the team

- **Q2, Q3, Q8 and Q12 are one story.** The evaluated FL-Median is a simplified greedy version: a fixed, untuned λ = 0.30, about 2 medoids per class, and no swaps. It is not count-matched to fixed-K. Answer every variant with that same sentence, then give the numbers.
- **Do not claim** any of the following:
  - "adaptive beats fixed-K";
  - "medoids explain decisions" (no profiles were produced);
  - a theoretical approximation guarantee;
  - that the full Gower/swap solver was evaluated.
- **Numbers that sound alike but differ:**
  - 0.7381 is the pooled OOF AUROC of the top-40 prototype model; 0.7403 is its fold mean (slide 36 shows 0.7381).
  - Hybrid is 0.7614 and Dual-Manifold 0.6919 (full data, R6); the pre-audit Kaggle scores were 0.55 / 0.51.
- **New caveat found while preparing this file:** the R2 k-NN uses a 10,000-row reference sample per fold (`src/prototype_model.py:742`), and the report does not say so (Q13). Mention it if k-NN comes up, and consider adding one sentence to `05_experimental_setting.tex`.
