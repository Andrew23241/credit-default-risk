# Slide-by-slide Q&A prep: slides 9-14 (problem setting, metrics, methods overview, data understanding)

Audience model: the instructor and TAs saw only the recorded talk and the slides. They have not seen code or the report. Every spoken answer below avoids file names and code terms; sources are only in the Evidence lines.

Speakers: slides 9-11 李嘉盛 (problem setting); slides 12-14 黃昱博 (methods / data understanding), with 李嘉盛 as backup on the "insight" questions of slide 14 (he presents slide 38).

Related prep that this file does NOT repeat (point to it if asked):
- Train/test shift and adversarial validation: `docs/qa/qa_shift_adversarial.md` (written Q2); Cash-only calibration: `docs/qa/qa_cash_subgroup.md` (Q5); costs at 80% approval: `docs/qa/qa_cost_80.md` (Q7); class weight + Platt: `docs/qa/qa_classweight_platt.md` (Q8); SMOTE: `docs/qa/qa_smote.md`; thin-file: `docs/qa/qa_thin_file.md`.
- Two threshold rules and why 80%: `docs/qa/likely/evaluation_testing.md` Q7. ECE with 10 bins: same file Q10. Why AUROC as selection metric: Q4.
- Strength of the 20% geometry diagnostic and its timing: `docs/qa/likely/negative_results.md` Q11.
- MCAR/MAR, EXT_SOURCE dependence, sentinel 365243, duplicates: `docs/qa/likely/data_features.md` D5, D7, D9, D13.

## Question overview

| # | Slide | Question (short) | Likelihood |
|---|---|---|---|
| 9.1 | 9 | Why frame it as ranking (AUROC) rather than classification? | Medium |
| 9.2 | 9 | What exactly does Y = 1 ("default") mean? | Medium |
| 10.1 | 10 | What is "fold-local" preprocessing? Are the six-table aggregates per fold? | High |
| 10.2 | 10 | Why a random stratified 5-fold split and not an out-of-time split? | High |
| 10.3 | 10 | How was the 48,744-row test set used? Any test information in training? | Medium |
| 10.4 | 10 | The Process box lists four model families. Which one is the final model? | High |
| 10.5 | 10 | You promise a "probability". Is it calibrated? To which population? | Medium |
| 10.6 | 10 | World Bank/ILOSTAT/OECD are inputs, but slide 8 says almost nothing could be joined. Are they in the final model? | High |
| 10.7 | 10 | "Threshold chosen without validation labels": how can you pick a threshold without labels? | Medium |
| 11.1 | 11 | What are the final model's values for every metric, and what do they mean? | High |
| 11.2 | 11 | Why no accuracy? | Medium |
| 11.3 | 11 | MCC is listed but never shown. What is it for your model? | Medium |
| 11.4 | 11 | Which operating point do F1/sensitivity/specificity refer to? | Medium |
| 11.5 | 11 | KS and AUROC are both ranking measures. Why both? | Low |
| 11.6 | 11 | Why Brier and ECE, if ranking is primary? | Medium |
| 11.7 | 11 | No business/cost metric on this slide? | Medium |
| 12.1 | 12 | Why is it "A4" when the others are C1-C3? | Low |
| 12.2 | 12 | C3 "verified by E3-E7": what was the verdict? | High |
| 12.3 | 12 | C1 "imbalance experiment": what did it find? | Medium |
| 12.4 | 12 | What is "calibration repair", and does the final model use it? | Medium |
| 12.5 | 12 | Legacy external +0.00033 vs rebuilt +0.00005: why does the "invalid" legacy data score higher? | Medium |
| 12.6 | 12 | Where is the final model (tuned LightGBM) in this table? | Medium |
| 13.1 | 13 | How do six tables of up to 27.3M rows become one row per applicant? Do all applicants have history? | Medium |
| 13.2 | 13 | EXT_SOURCE_1 is 56.4% missing in train. Is it the same in test? | Medium |
| 13.3 | 13 | Why highlight OCCUPATION_TYPE (31.35% missing)? | Medium |
| 13.4 | 13 | "Time is stored as relative day offsets": what did that stop you from doing? | Medium |
| 13.5 | 13 | Given the Cash/Revolving shift, how far can we trust CV 0.7906 for the test set? | High |
| 13.6 | 13 | Is the 8.07% the same in every fold? | Low |
| 14.1 | 14 | How were the top-40 features chosen, and can that selection leak? | Medium |
| 14.2 | 14 | What exactly is "1.75x the base default rate among 15 nearest neighbours"? | High |
| 14.3 | 14 | Why does PC1 carry almost no signal (0.561) but PC2 does (0.721)? | Medium |
| 14.4 | 14 | Middle panel: the PC curve passes the "LDA (all features)" line. Is "all features" all 696? | Medium |
| 14.5 | 14 | Right panel: what does "a shift, not a separation" mean in numbers? The histograms look like 50/50 classes. | Medium |
| 14.6 | 14 | How did you establish "no dense default clusters"? | Medium |
| 14.7 | 14 | LDA reaches 0.752 here, the final model 0.7906. Is the LDA number comparable? | Medium |
| 14.8 | 14 | There is a separate group on the right of the PCA plot (PC1 > 5). What is it? | Low |
| 14.9 | 14 | What did you change in the design because of this diagnostic? | High |
| 14.10 | 14 | LDA assumes Gaussian classes with equal covariance. Is it valid here, and what does the LDA axis consist of? | Low |

---

## Slide 9: Problem Setting (section title)

### 9.1
**Q (中文)**：你們為什麼把問題定成「排序」(用 AUROC 當主要指標)，而不是直接做二元分類或預測損失金額？
**Q (EN)**: Why is the problem framed as ranking applicants (AUROC primary) rather than as a yes/no classification or predicting the loss amount?
**Likelihood**: Medium (big-picture opener for the problem-setting section; the instructor often starts here).
**Answer (EN)**: A lender's decision is "approve the lowest-risk applicants up to a capacity", which needs a good ordering plus a probability, not a fixed yes/no label. Ranking quality does not depend on where the cut-off is put, and the cut-off is a business choice; we therefore report ranking (AUROC), probability quality (Brier, ECE) and two operating points separately. Predicting the loss amount would need loss-given-default and recovery data, which the dataset does not contain (it has only the binary payment-difficulty label).
**口頭回答**：放款實務上是「依風險由低到高核准，到額度為止」，所以需要的是好的排序加上可信的機率，而不是單一的是/否標籤。排序品質不受切點影響，切點是業務決策，所以我們把排序（AUROC）、機率品質（Brier、ECE）和兩個操作點分開報告。至於預測損失金額，需要違約損失率和回收資料，這個資料集只有一個「是否發生還款困難」的標籤，所以做不到。
**Evidence**: report/latex/sections/03_problem_setting.tex (Formal Objective: scoring function, decision by threshold; "primary selection criterion is ranking quality"); TARGET is binary: 03_problem_setting.tex (Data, "TARGET is 1 for a client with payment difficulties").
**Follow-up trap**: "Then why did you not optimise expected profit?" Response: we did an illustrative profit/cost analysis with assumed margin and loss rate; the ordering of models did not change (see 11.7). Margins and loss rates are assumptions, not Home Credit facts.
**Speaker**: 李嘉盛

### 9.2
**Q (中文)**：Y = 1 到底是什麼？是法律上的違約嗎？
**Q (EN)**: What exactly is Y = 1? Is it legal default?
**Likelihood**: Medium (slide 10 writes "payment difficulty (Y = 1: default)", mixing two words).
**Answer (EN)**: Y = 1 is the competition's TARGET label, "client with payment difficulties" on the new loan; we say "default" as shorthand, but it is not a legal default. 24,825 of 307,511 training applicants have Y = 1 (8.07%). The label exists only for loans that were granted, so rejected applicants are not in the data; that is a selection-bias limitation we state, not something we corrected.
**口頭回答**：Y = 1 是競賽提供的標籤，意思是「這筆新貸款出現還款困難」。我們簡報上用「違約」是簡稱，並不是法律上的違約。訓練集 307,511 人中有 24,825 人是 1，也就是 8.07%。另外，只有被核准的貸款才有標籤，被拒絕的人不在資料裡，這是一個選樣偏誤的限制，我們有說明，但沒有去修正它。
**Evidence**: 03_problem_setting.tex (Data paragraph: TARGET definition; 24,825 of 307,511, SRC audit/01_audit_report.md R3.2-1); docs/MODEL_CARD.md:116 ("payment difficulties, not legal default. Only approved loans are labelled").
**Follow-up trap**: "Did you try reject inference?" Response: only a 20% pilot (S1), which gave no gain; details are in docs/qa/likely/baselines_alternatives.md B10. Do not claim a full-data run.
**Speaker**: 李嘉盛

---

## Slide 10: Problem Description (IPO)

### 10.1
**Q (中文)**：「Fold-local preprocessing」是什麼意思？六張表的彙總特徵也是每個 fold 各自算的嗎？
**Q (EN)**: What does "fold-local preprocessing and feature engineering" mean? Are the six-table aggregates also computed per fold?
**Likelihood**: High (it is the central leakage claim of the Process column).
**Answer (EN)**: Every step that learns something from data, such as target and frequency encoding of categories, the neighbour default-rate feature, winsorising, scaling, resampling, prototypes, stackers and calibrators, is fitted on the four training folds only and then applied to the held-out fold; features that use labels are cross-fitted inside the training folds so no row sees its own label. The six-table aggregates are different: they are counts, means and extremes of each applicant's own history records and use no labels and no statistics from other applicants, so they are computed once. The fold assignment itself is fixed and shared by every experiment.
**口頭回答**：凡是需要從資料「學」東西的步驟，例如類別變數的目標編碼和頻率編碼、鄰居違約率特徵、截尾、標準化、重抽樣、原型、堆疊和校準，都只在四個訓練 fold 上擬合，再套到驗證 fold；會用到標籤的特徵，在訓練 fold 內部再做交叉擬合，所以沒有任何一筆資料看得到自己的標籤。六張表的彙總不一樣：那是每位申請人自己歷史紀錄的筆數、平均和極值，不用標籤、也不用其他申請人的統計量，所以只算一次。fold 的切分本身是固定的，所有實驗共用。
**Evidence**: report/latex/sections/05_experimental_setting.tex (Leakage control paragraph: list of fitted steps, cross-fitted on inner folds); 04_methods.tex (Relational aggregation: one row per applicant, SK_ID_CURR); 05_experimental_setting.tex (Outer split: folds.csv with SHA-256, shared by every module).
**Follow-up trap**: "How do you know it worked?" Response: an audit checked the main path and found no target leakage; the in-sample stacking/calibration defects it found were fixed before the full-data runs. For the shuffled-label check and its limits see docs/qa/likely/evaluation_testing.md Q3; do not claim more than that.
**Speaker**: 黃昱博 (pipeline) or 李嘉盛

### 10.2
**Q (中文)**：信用風險通常用「時間外」(out-of-time) 驗證。你們為什麼用隨機分層 5 折？
**Q (EN)**: Credit models are usually validated out-of-time. Why a random stratified 5-fold split?
**Likelihood**: High (standard instructor question for credit scoring).
**Answer (EN)**: We could not build an out-of-time split: the data contain no calendar dates, only day offsets relative to each applicant's own application, so applications cannot be put in time order. We therefore used one fixed stratified 5-fold split for every experiment, with each fold's default rate within 0.002 of the overall rate. The only separate hold-out is the Kaggle test set, which gave a private score of 0.79078 against our CV estimate of 0.79056; that is a reassuring check but not an out-of-time test, and we did not do one.
**口頭回答**：我們沒辦法做時間外驗證，因為資料裡沒有日曆日期，只有「距離這次申請幾天」的相對天數，所以無法把申請案依時間排序。因此所有實驗都用同一個固定的分層五折，每一折的違約率都和整體相差在 0.002 以內。唯一獨立的保留集是 Kaggle 測試集，私榜分數 0.79078，和交叉驗證的 0.79056 很接近；這讓我們比較放心，但它不是時間外驗證，這一點我們沒有做到。
**Evidence**: 03_problem_setting.tex (Data: "no calendar dates and no country field"); 05_experimental_setting.tex (Outer split; src/folds.py POSITIVE_RATE_TOLERANCE = 0.002); Kaggle 0.79078 / CV 0.79056: slide 37 and tables/main_metrics_full.csv (U1 bag AUROC 0.790563).
**Follow-up trap**: "Could you have reconstructed dates from the DAYS columns?" Response: no; each offset is relative to an unknown, applicant-specific date, and our protocol explicitly forbids inventing dates (see 13.4).
**Speaker**: 李嘉盛

### 10.3
**Q (中文)**：測試集 48,744 筆是怎麼用的？訓練時有沒有用到測試集的資訊？
**Q (EN)**: How was the 48,744-row test set used? Did any test information enter training?
**Likelihood**: Medium.
**Answer (EN)**: The test set has no labels; we used it only to produce late Kaggle submissions, and never for tuning, feature selection or threshold choice. The leaderboard scores are reported as a descriptive sanity check only. One honest note: before our audit, an early hybrid model chose a blending weight from statistics of the test predictions; that was found and removed, and none of the presented numbers use it.
**口頭回答**：測試集沒有標籤，我們只拿它來產生 Kaggle 的補交預測，從來不用來調參數、選特徵或選門檻，排行榜分數只當作描述性的檢查。誠實補充一點：在我們做全面稽核之前，早期的混合模型曾經用測試集預測的統計量來決定混合權重，這個問題已經找出來並移除，今天簡報上的數字都沒有用到它。
**Evidence**: 05_experimental_setting.tex (Datasets: "used only to produce Kaggle late submissions; never used for tuning, feature selection or threshold choice"; Kaggle late submissions paragraph); 03_problem_setting.tex (Formal objective: pre-audit blend violation, audit item P0-03-16).
**Follow-up trap**: "You uploaded 10 post-fix models. Isn't that leaderboard selection?" Response: the final model was fixed by a pre-registered rule (highest pooled OOF AUROC) before its upload; the other uploads are recorded, not used for choosing.
**Speaker**: 簡駿騏 (Kaggle protocol) or 李嘉盛

### 10.4
**Q (中文)**：流程圖列了 GBDT、原型、混合和堆疊四種模型，最後用的是哪一個？
**Q (EN)**: The Process box lists GBDT, prototypes, hybrid and stacking. Which one is the final model?
**Likelihood**: High (the IPO slide does not name the final model; a viewer has to wait for slide 33).
**Answer (EN)**: The final model is a tuned LightGBM (a GBDT, which we call U1), averaged over three random seeds; its pooled out-of-fold AUROC is 0.7906. It was chosen by a rule fixed in advance: highest pooled out-of-fold AUROC on full data. The prototype, hybrid and stacked models were evaluated under the same protocol but scored lower (Hybrid 0.7614, Dual-Manifold 0.6919, stacked 0.7856), so the IPO box shows what we compared, not what we deploy.
**口頭回答**：最終模型是調過參數的 LightGBM，我們叫它 U1，用三個隨機種子平均，交叉驗證的 AUROC 是 0.7906。選它的規則是事先定好的：全資料上 out-of-fold AUROC 最高者。原型、混合和堆疊模型都在同樣流程下評估過，但分數比較低，混合模型 0.7614、雙流形 0.6919、堆疊 0.7856。所以這張圖畫的是我們比較了什麼，不是最後部署什麼。
**Evidence**: tables/main_metrics_full.csv (U1 bag 0.790563; Hybrid 0.7614; Dual 0.6919; Stacked 0.7856, also slide 33); 05_experimental_setting.tex (Ablation baseline paragraph: pre-registered rule, U1 = lr 0.02, early stopping on inner 10% holdout).
**Follow-up trap**: "So the prototypes were a waste?" Response: they were the research question (aim A3), and the honest answer was negative; see docs/qa/likely/negative_results.md Q1.
**Speaker**: 李嘉盛 (hand over to 簡駿騏 for numbers)

### 10.5
**Q (中文)**：輸出寫的是違約「機率」。它真的是校準過的機率嗎？對哪個母體而言？
**Q (EN)**: The output is called a default "probability". Is it actually calibrated, and for which population?
**Likelihood**: Medium.
**Answer (EN)**: On our out-of-fold predictions it is well calibrated: the final model's mean predicted probability is 0.0801 against an observed default rate of 0.0807, with ECE 0.0020. It is calibrated to the training population's 8.07% rate; for a portfolio with a different default rate we would apply the prior-shift correction on slide 18, which changes the probabilities but not the ranking. We cannot measure calibration on the Kaggle test set because it has no labels.
**口頭回答**：在交叉驗證的預測上，它的校準很好：最終模型的平均預測機率是 0.0801，實際違約率是 0.0807，ECE 是 0.0020。不過它是對訓練母體 8.07% 的違約率校準的；如果用在違約率不同的放款組合，要用第 18 頁的先驗偏移修正，這會改變機率但不改變排序。Kaggle 測試集沒有標籤，所以我們沒辦法在測試集上量校準。
**Evidence**: report/latex/sections/results/r_imbalance_calibration.tex (table: U1 bag ECE 0.0020, mean PD 0.0801; observed 0.0807); slide 18 (prior-shift formula); docs/qa/qa_cash_subgroup.md (test ECE cannot be computed).
**Follow-up trap**: "Your test mean PD looks lower than expected; is calibration off on test?" Response: on test the mean prediction is 0.0735 where reweighting predicted 0.0845; we cannot tell whether test applicants are truly lower-risk (no labels). Source: docs/qa/qa_cash_subgroup.md (D3 row).
**Speaker**: 李嘉盛 (backup 簡駿騏)

### 10.6
**Q (中文)**：輸入列了 World Bank、ILOSTAT、OECD，可是第 8 頁說幾乎無法和申請人連結。那最終模型裡到底有沒有外部資料？
**Q (EN)**: World Bank, ILOSTAT and OECD are listed as inputs, but slide 8 says only a coarse occupation proxy was feasible. Is external data in the final model at all?
**Likelihood**: High (visible inconsistency between slide 10 and slides 8/17).
**Answer (EN)**: Yes, but it carries almost no information. The legacy external columns are part of the 696-feature set (696 with them, 676 without); the World Bank CPI and the OECD wage benchmark are constants across all applicants, because the data have no country or calendar date to join on, and the wage data can only be joined through the 18 occupation categories. On full data the legacy block changes AUROC by +0.00033 (p = 0.21) and the rebuilt block by +0.00005 (p = 0.86). We kept the legacy columns because external data is a course requirement and we wanted to report the null result honestly, not hide it.
**口頭回答**：有，但幾乎不帶資訊。舊版外部欄位包含在 696 個特徵裡，拿掉後是 676 個。因為資料沒有國家和日曆日期，World Bank 的通膨和 OECD 的薪資基準對每位申請人都是同一個常數；薪資資料只能透過 18 種職業類別去對應。全資料結果，舊版外部特徵讓 AUROC 變化 +0.00033，p = 0.21；重建版 +0.00005，p = 0.86。我們保留它，是因為課程要求外部資料，而且我們想誠實報告這個沒有效果的結果，而不是把它藏起來。
**Evidence**: report/latex/sections/06_results.tex (tab:res-ext-r3: internal 676 features 0.78479, legacy 696 features 0.78512, +0.00033 p = 0.21; rebuilt 690 features +0.00005 p = 0.86; tab:res-ext-validity: ext_cpi_mean, ext_cpi_volatility, ext_macro_stress_index, ext_oecd_annual_wage_benchmark constant, AUROC 0.500); 04_methods.tex (Rebuilt integration: occupation 18 categories plus missing); slide 15 (696 features).
**Follow-up trap**: "Then why not remove them?" Response: a constant column cannot change a tree model's ranking by itself; the 0.0003 difference is the same size as the change caused by random column subsampling (0.0004), so removing them would not matter either. Deeper discussion: docs/qa/likely/data_features.md D1.
**Speaker**: 黃昱博 (external data is slide 17)

### 10.7
**Q (中文)**：「門檻在不使用驗證標籤下選定」——不用標籤要怎麼選門檻？
**Q (EN)**: "Threshold chosen without validation labels": how do you pick a threshold without labels?
**Likelihood**: Medium (wording on slide 10 is easy to misread as "no labels at all").
**Answer (EN)**: It means without the labels of the fold being scored, not without any labels. Two rules: the F1-maximising threshold is learned on training-side data (an inner 20% holdout, or the other four folds' out-of-fold scores), and the 80%-approval threshold is just the 80th percentile of the other four folds' scores, which uses no labels at all. For the final model the per-fold F1 thresholds were between 0.155 and 0.178.
**口頭回答**：意思是「不用被評分那一折的標籤」，不是完全不用標籤。我們有兩種規則：F1 最大的門檻，是在訓練端的資料上決定，也就是內層 20% 的保留集，或是其他四折的 out-of-fold 分數；80% 核准率的門檻，就是其他四折分數的第 80 百分位，完全不用標籤。最終模型每一折的 F1 門檻落在 0.155 到 0.178 之間。
**Evidence**: 05_experimental_setting.tex (Metrics paragraph: two operating points); results/findings/i7_metric_choice_full/20261206T015043Z/summary.json (u1_f1_thresholds_by_fold, as cited in docs/qa/likely/evaluation_testing.md Q7).
**Follow-up trap**: "Why two rules?" Answer and detail are in docs/qa/likely/evaluation_testing.md Q7; do not improvise beyond that.
**Speaker**: 李嘉盛 (backup 黃昱博)

---

## Slide 11: Evaluation Metrics

### 11.1
**Q (中文)**：表上這些指標，最終模型各是多少？要怎麼解讀，跟什麼比？
**Q (EN)**: What are the final model's values for each metric on this slide, and what should we compare them with?
**Likelihood**: High (the metrics slide shows definitions only; a TA will want the numbers and baselines).
**Answer (EN)**: Final model, pooled over all 307,511 out-of-fold predictions: AUROC 0.7906 (Gini 0.581), PR-AUC 0.283, KS 0.438, Brier 0.0657, ECE 0.0020. Reference points: a random ranking has AUROC 0.5 and PR-AUC equal to the default rate, 0.081, so our PR-AUC is about 3.5 times the no-skill level; always predicting the base rate would give a Brier score of about 0.074 (0.0807 x 0.9193), so ours is about 11% lower. The Kaggle top-10 private scores are 0.8035 to 0.8057 AUROC.
**口頭回答**：最終模型在全部 307,511 筆 out-of-fold 預測上：AUROC 0.7906，換成 Gini 是 0.581；PR-AUC 0.283；KS 0.438；Brier 0.0657；ECE 0.0020。比較基準是：隨機排序的 AUROC 是 0.5，PR-AUC 等於違約率 0.081，所以我們大約是沒有技巧水準的 3.5 倍；如果每個人都預測平均違約率，Brier 大約是 0.074，我們低了大約 11%。Kaggle 前十名的私榜 AUROC 是 0.8035 到 0.8057。
**Evidence**: tables/main_metrics_full.csv (U1 bag: AUROC 0.790563, Gini 0.581126, PR-AUC 0.283412, Brier 0.065694, KS 0.438358, ECE 0.001971); 03_problem_setting.tex (PR-AUC no-skill equals default rate); base-rate Brier 0.0807 x 0.9193 = 0.0742 computed from results/eda/eda_summary_stats.csv target_default_rate (not a model run); tables/kaggle_top10_private_lb.csv (0.80354-0.80570).
**Follow-up trap**: "Is 0.79 good?" Response: it is about 0.013 below the Kaggle top 10, which used large ensembles and months of feature engineering; see docs/qa/likely/baselines_alternatives.md B6.
**Speaker**: 李嘉盛 (backup 簡駿騏)

### 11.2
**Q (中文)**：為什麼不報準確率 (accuracy)？
**Q (EN)**: Why is accuracy not reported?
**Likelihood**: Medium (classic TA question for imbalanced data).
**Answer (EN)**: With 8.07% defaulters, a model that approves everyone is 91.9% accurate and catches no defaulter. Our final model at its F1 operating point would be about 86.5% accurate, lower than that trivial rule, while catching 43% of defaulters; accuracy would rank the useless model higher. That is why we report ranking, probability and operating-point metrics instead.
**口頭回答**：因為違約者只有 8.07%，一個「全部核准」的模型準確率就有 91.9%，但一個違約者都抓不到。我們的最終模型在 F1 操作點，準確率大約 86.5%，反而比這個沒用的規則低，可是它抓到了 43% 的違約者。準確率會把沒用的模型排在前面，所以我們改用排序、機率和操作點的指標。
**Evidence**: audit/01_audit_report.md R3.3-1 (91.93% / 8.07%, as cited in 03_problem_setting.tex); 86.5% computed from pooled confusion counts in tables/main_metrics_full.csv U1 bag (TP 10,723 + TN 255,253) / 307,511 = 0.8649; sensitivity 0.432 (f1_Sensitivity).
**Follow-up trap**: "Balanced accuracy?" Response: 0.667 at the F1 point and 0.703 at 80% approval (tables/main_metrics_full.csv f1_BalancedAcc, approve80_BalancedAcc).
**Speaker**: 李嘉盛

### 11.3
**Q (中文)**：指標表列了 MCC，但結果頁沒看到。你們的 MCC 是多少？
**Q (EN)**: MCC is listed here but never appears on a results slide. What is it for your model?
**Likelihood**: Medium (an attentive TA cross-checks slide 11 with slide 33).
**Answer (EN)**: MCC was computed for every model; we dropped it from slide 33 only for space. For the final model it is 0.277 at the F1 threshold and 0.277 at 80% approval. MCC uses all four cells of the confusion matrix, so unlike F1 it is not inflated by ignoring true negatives; a value around 0.28 means a moderate association, which is typical when only 8% are positive and the classes overlap heavily.
**口頭回答**：每個模型的 MCC 我們都有算，只是第 33 頁版面放不下所以拿掉了。最終模型在 F1 門檻下 MCC 是 0.277，在 80% 核准率下也是 0.277。MCC 用到混淆矩陣的四個格子，不像 F1 忽略真陰性；0.28 左右代表中等程度的相關，在只有 8% 正類、兩類重疊很大的情況下算是常見的水準。
**Evidence**: tables/main_metrics_full.csv (U1 bag f1_MCC 0.276737, approve80_MCC 0.276962); report/latex/sections/results/r_all_metrics.tex (MCC reported in the all-metrics table).
**Follow-up trap**: "Which model has the lowest MCC?" Response: the Dual-Manifold prototype, 0.154 at its F1 threshold (r_all_metrics.tex).
**Speaker**: 李嘉盛 (backup 簡駿騏)

### 11.4
**Q (中文)**：F1、敏感度、特異度是在哪一個操作點算的？數字是多少？
**Q (EN)**: Which operating point do F1, sensitivity and specificity refer to, and what are the values?
**Likelihood**: Medium.
**Answer (EN)**: Two points. At the F1-maximising threshold the final model flags 12.4% of applicants: sensitivity 0.432, specificity 0.903, F1 0.341, precision 0.281. At 80% approval it flags 20.0%: sensitivity 0.574, specificity 0.833, precision 0.232. We prefer the 80% point for comparing models, because every model then rejects the same share of applicants.
**口頭回答**：有兩個點。在 F1 最大的門檻，最終模型標記 12.4% 的申請人為高風險：敏感度 0.432、特異度 0.903、F1 0.341、精確度 0.281。在 80% 核准率，標記 20.0%：敏感度 0.574、特異度 0.833、精確度 0.232。比較模型時我們比較看重 80% 這個點，因為每個模型拒絕的比例都一樣，才公平。
**Evidence**: tables/main_metrics_full.csv (U1 bag: f1_FlagRate 0.1241, f1_Sensitivity 0.4319, f1_Specificity 0.9030, f1_F1 0.3405, f1_Precision 0.2810; approve80_FlagRate 0.2000, approve80_Sensitivity 0.5739, approve80_Specificity 0.8328, approve80_Precision 0.2316).
**Follow-up trap**: "Precision 0.23 means 3 of 4 rejected people are good customers. Acceptable?" Response: yes at an 8% base rate that is about 2.9 times the base rate (0.232 / 0.0807); whether it is acceptable depends on the cost ratio, see docs/qa/qa_cost_80.md.
**Speaker**: 李嘉盛 (backup 簡駿騏)

### 11.5
**Q (中文)**：KS 和 AUROC 都是看排序，為什麼兩個都報？
**Q (EN)**: KS and AUROC both measure ranking. Why report both?
**Likelihood**: Low.
**Answer (EN)**: KS is the credit-industry convention: the largest gap between the cumulative score distributions of defaulters and non-defaulters at a single cut-off, while AUROC averages over all cut-offs. We report KS for comparability with credit practice; for us both give the same model order. The final model's KS is 0.438, computed exactly over every distinct score.
**口頭回答**：KS 是信用評分業界慣用的指標，看的是在單一切點上，違約者和非違約者累積分布的最大差距；AUROC 則是對所有切點平均。我們報 KS 是為了和業界習慣對照，在我們的結果裡兩者給出的模型順序是一樣的。最終模型的 KS 是 0.438，是在所有不同分數上精確計算的。
**Evidence**: 03_problem_setting.tex (KS exact definition; "maximum class separation"); tables/main_metrics_full.csv (KS 0.438358); slide 33 KS column (ordering 0.438, 0.436, 0.430, 0.428, ... matches AUROC order).
**Follow-up trap**: "Same order for all nine models?" Check slide 33 before answering: XGBoost and default LightGBM tie at 0.428 KS while AUROC differs (0.7848 vs 0.7844). Say "essentially the same order".
**Speaker**: 李嘉盛

### 11.6
**Q (中文)**：既然主要看排序，為什麼還要 Brier 和 ECE？兩個有什麼不同？
**Q (EN)**: If ranking is primary, why Brier and ECE, and how do they differ?
**Likelihood**: Medium.
**Answer (EN)**: Because a model can rank well and still output wrong probabilities: the default LightGBM with balanced class weights has AUROC 0.7844, close to the final model, but its mean predicted probability is 0.376 against an observed 0.081, and its ECE is 0.295 versus 0.0016 for the untuned-weight U1 seed. ECE measures only calibration (gap between predicted and observed rate in 10 bins); Brier combines calibration and sharpness. A lender uses the probability for pricing and provisioning, so both matter.
**口頭回答**：因為模型可以排序很好，但機率是錯的。用平衡類別權重的預設 LightGBM，AUROC 0.7844，跟最終模型差不多，但它平均預測違約機率是 0.376，實際只有 0.081，ECE 是 0.295；U1 只有 0.0016。ECE 只看校準，也就是十個區間裡預測和實際的差距；Brier 則同時包含校準和鑑別力。放款機構要用機率來定價和提列準備，所以兩個都需要。
**Evidence**: report/latex/sections/results/r_imbalance_calibration.tex ("AUROC hides miscalibration": LightGBM 0.7844, mean PD 0.376, ECE 0.295; U1 seed 42 ECE 0.0016).
**Follow-up trap**: "Is ECE with 10 equal-width bins meaningful at 8%?" See docs/qa/likely/evaluation_testing.md Q10.
**Speaker**: 李嘉盛 (backup 簡駿騏)

### 11.7
**Q (中文)**：指標裡沒有成本或利潤。對銀行來說，最重要的不是損失嗎？
**Q (EN)**: There is no cost or profit metric. Isn't loss what matters to a bank?
**Likelihood**: Medium (already a written question; may come back live).
**Answer (EN)**: We evaluated it separately because it needs assumed economics. At 80% approval the final model rejects 271 more defaulters than the default LightGBM (95% CI 191 to 350). For every cost ratio we tried (missing a defaulter 1 to 20 times as costly as rejecting a good applicant), the final model has the lower expected cost; the cost ratio moves the best threshold, not the model ranking.
**口頭回答**：我們有另外評估，因為那需要假設利率和損失率。在 80% 核准率下，最終模型比預設 LightGBM 多擋下 271 位違約者，95% 信賴區間是 191 到 350。在我們試過的所有成本比例下，也就是漏掉一位違約者的成本是錯拒一位好客戶的 1 到 20 倍，最終模型的期望成本都比較低。成本比例改變的是最佳門檻，不是模型的排名。
**Evidence**: docs/qa/qa_cost_80.md §2 (+271, CI +191 to +350; c = 1, 3, 5, 10, 20 all favour U1), from results/findings/qa_cost_80/20261214T000000Z/.
**Follow-up trap**: "Where do the margin and loss rate come from?" Response: they are assumptions (margin 0.05/0.15, loss rate 0.45/0.75), not Home Credit figures.
**Speaker**: 李嘉盛 (backup 簡駿騏)

---

## Slide 12: Proposed Methods overview table

### 12.1
**Q (中文)**：表中前三列是 C1-C3，為什麼外部資料是 A4？
**Q (EN)**: The first three rows are C1-C3. Why is external data "A4"?
**Likelihood**: Low.
**Answer (EN)**: C1-C3 are the three data challenges from slide 7 (imbalance, relational/temporal structure, missingness and scales). External data is not a property of the dataset; it is our fourth project aim from slide 6 ("evaluate the added value of external economic data"), so it keeps its aim label A4. We should have explained that on the slide.
**口頭回答**：C1 到 C3 是第 7 頁的三個資料挑戰：類別不平衡、關聯和時間結構、缺值和尺度。外部資料不是資料集本身的特性，而是第 6 頁的第四個專案目標，也就是「評估外部經濟資料的附加價值」，所以沿用目標的編號 A4。這點我們應該在投影片上說清楚。
**Evidence**: slides 6, 7 and 12 (deck text).
**Follow-up trap**: none expected.
**Speaker**: 黃昱博

### 12.2
**Q (中文)**：C3 寫「由消融 E3-E7 驗證」，結果到底是什麼？
**Q (EN)**: C3 says "verified by ablation E3-E7". What was the verdict?
**Likelihood**: High (the table says "verified by" but not whether the method worked).
**Answer (EN)**: The verdict is negative: none of these stages improved AUROC on full data. Each stage is compared with the previous one: E3, mixed preprocessing with missing indicators, -0.0004 (p = 0.247); E4, fixed-K prototypes, -0.0002 (p = 0.53); E5, adaptive FL-Median, -0.00004 (p = 0.89); E6, hierarchical FL-Median, -0.0002 (p = 0.39); E7, one-class manifold, -0.0001 (p = 0.66). Standalone, the best prototype model reaches 0.738, below the GBDTs. Note that E3 is the missing-indicator step, not a prototype step, and its p of 0.247 was rounded to 0.25 on slides 8 and 36.
**口頭回答**：結論是負面的：在全資料上，這幾個步驟都沒有提升 AUROC。每一步都和前一步比較：E3 是混合前處理加缺值指標，-0.0004，p = 0.247；E4 固定 K 的原型，-0.0002，p = 0.53；E5 自適應 FL-Median，-0.00004，p = 0.89；E6 階層式 FL-Median，-0.0002，p = 0.39；E7 單類別流形，-0.0001，p = 0.66。單獨使用時，最好的原型模型是 0.738，低於 GBDT。補充一點：E3 是缺值指標，不是原型；它的 p 值 0.247，在第 8 和 36 頁四捨五入寫成 0.25。
**Evidence**: report/latex/sections/06_results.tex (ablation table, SRC results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv: E3 delta -0.000358 p 0.2468; E4 -0.000190 p 0.5270; E5 -0.0000358 p 0.8910; E6 -0.000227 p 0.3916; E7 -0.000118 p 0.6551); standalone 0.7381: 06_results.tex line 32 (R2).
**Follow-up trap**: "Absence of evidence or evidence of absence?" See docs/qa/likely/evaluation_testing.md Q8 and negative_results.md Q2. Do not say "proved useless"; say "no measurable gain; the 95% intervals exclude gains larger than about 0.0006".
**Speaker**: 黃昱博 (backup 簡駿騏)

### 12.3
**Q (中文)**：C1 寫「不平衡實驗」，結果是什麼？
**Q (EN)**: C1 is "verified by the imbalance experiment". What did it find?
**Likelihood**: Medium.
**Answer (EN)**: On full data, against no treatment: class weights +0.0009 AUROC but ECE jumps from 0.0025 to 0.2939; random undersampling -0.0032; random oversampling no significant change (p = 0.16); SMOTE -0.0155. A later control showed the SMOTE loss comes from SMOTE being trained on a 40,000-row capped subset, not from SMOTE itself. So no reweighting or resampling gives a material ranking gain, and rebalancing breaks calibration; the final model uses none of them.
**口頭回答**：全資料上和不處理相比：類別權重讓 AUROC 加 0.0009，但 ECE 從 0.0025 跳到 0.2939；隨機欠採樣 -0.0032；隨機過採樣沒有顯著差異，p = 0.16；SMOTE -0.0155。後來的對照實驗發現，SMOTE 的損失來自它只用 4 萬筆的子集訓練，不是 SMOTE 本身。所以重新加權或重抽樣都沒有帶來實質的排序提升，而且會破壞校準，最終模型都沒有使用。
**Evidence**: report/latex/sections/results/r_imbalance_calibration.tex (H2 full data: class weight +0.0009 ECE 0.2939 vs none 0.0025; RUS -0.0032; ROS p = 0.16; SMOTE -0.0155; 40,000-row cap; control); docs/qa/qa_smote.md.
**Follow-up trap**: "Then why does slide 8 present class weighting as a finding?" Because the calibration damage is the finding; ranking barely moves. For class weights plus Platt see docs/qa/qa_classweight_platt.md.
**Speaker**: 黃昱博 (backup 簡駿騏)

### 12.4
**Q (中文)**：C1 的「calibration repair」是什麼？最終模型有用嗎？
**Q (EN)**: What is the "calibration repair" in C1, and does the final model use it?
**Likelihood**: Medium.
**Answer (EN)**: Two tools: Platt scaling fitted on an inner 20% split of the training folds, which maps scores back to probabilities after class weighting or resampling (it brings every treatment back to a fold-mean ECE of at most 0.003); and a prior-shift correction that adjusts probabilities to a portfolio with a different default rate. The final model is trained without class weights and is already calibrated (ECE 0.0020), so it needs neither; the repair is there for the rebalanced models and for deployment on a different portfolio.
**口頭回答**：有兩個工具。第一是 Platt scaling，在訓練 fold 內部切 20% 來擬合，把類別加權或重抽樣後的分數拉回機率，所有處理方式都能回到 ECE 0.003 以下。第二是先驗偏移修正，把機率調整到違約率不同的放款組合。最終模型沒有用類別權重，本身就已經校準，ECE 0.0020，所以兩者都不需要；這些修正是給重新平衡過的模型，以及未來用在不同放款組合時用的。
**Evidence**: slide 18 (Platt on inner 20%; prior-shift formula); r_imbalance_calibration.tex (Platt brings every arm to fold-mean ECE <= 0.003; U1 bag ECE 0.0020; "U1 is trained without class weights").
**Follow-up trap**: "Platt after class weighting gives ECE 0.0022, so why not use class weights?" That is written Q8: docs/qa/qa_classweight_platt.md.
**Speaker**: 黃昱博

### 12.5
**Q (中文)**：舊版外部特徵 +0.00033，重建版只有 +0.00005。你們說舊版無效，為什麼它分數反而比較高？
**Q (EN)**: Legacy external features give +0.00033 and the rebuilt ones only +0.00005. If the legacy join is invalid, why does it score higher?
**Likelihood**: Medium (both numbers sit side by side on slide 12).
**Answer (EN)**: Neither number is distinguishable from zero, and they are not distinguishable from each other: rebuilt minus legacy is -0.00029 with p = 0.28. Several legacy columns are constants, which cannot change a tree's ranking; differences of this size also appear just from random column subsampling changing with the number of columns (about 0.0004). So the right reading is "no external block helps", not "legacy is better".
**口頭回答**：這兩個數字都和 0 沒有顯著差異，彼此之間也沒有：重建版減舊版是 -0.00029，p = 0.28。舊版裡好幾個欄位是常數，常數不可能改變樹模型的排序；而這種大小的差異，光是欄位數改變、隨機抽欄位的方式跟著改變，就會出現，大約 0.0004。所以正確的解讀是「兩種外部資料都沒有幫助」，而不是「舊版比較好」。
**Evidence**: 06_results.tex (R3 table; "Rebuilt minus legacy is -0.00029 [-0.00080, 0.00023], p = 0.28"; "R3 uses a single seed with colsample_bytree = 0.8 ... column-subsampling spread (0.0004)").
**Follow-up trap**: "Then which external data would help?" Response: one with a real join key, for example applicant region or application date; Home Credit has neither. See docs/qa/likely/baselines_alternatives.md B13.
**Speaker**: 黃昱博

### 12.6
**Q (中文)**：這張表沒有出現最終的調參 LightGBM。它屬於哪個挑戰？怎麼調的？
**Q (EN)**: The final tuned LightGBM does not appear in this table. Which challenge does it address, and how was it tuned?
**Likelihood**: Medium.
**Answer (EN)**: It is the learner, not a challenge-specific method: the table maps each data challenge to what we added on top of a GBDT. U1 is LightGBM with learning rate 0.02 and early stopping on AUROC using an inner 10% holdout of the training folds, then refit; no class weights. It was added at our last checkpoint as an upgrade to the 300-tree baseline used in the ablation, which explains why it is not in the challenge map.
**口頭回答**：它是學習器本身，不是針對某個挑戰的方法；這張表是說明在 GBDT 之上，我們針對每個資料挑戰加了什麼。U1 是 LightGBM，學習率 0.02，在訓練 fold 裡切 10% 做 AUROC 的提前停止，再用全部訓練資料重新擬合，而且不用類別權重。它是在最後一個檢查點加入的，用來升級消融實驗裡那個固定 300 棵樹的基準模型，所以沒有出現在這張挑戰對照表上。
**Evidence**: 05_experimental_setting.tex (Ablation baseline: 300 trees; U1 lr 0.02, early stopping on AUROC, inner 10% holdout, refit; no class weights in Baselines paragraph).
**Follow-up trap**: "Was that a proper hyperparameter search?" See docs/qa/likely/baselines_alternatives.md B2; do not claim a grid search unless that file says so.
**Speaker**: 黃昱博

---

## Slide 13: Dataset and Observations

### 13.1
**Q (中文)**：六張表最大有 2,730 萬列，怎麼變成每人一列？每位申請人都有歷史資料嗎？
**Q (EN)**: How do six tables of up to 27.3M rows become one row per applicant, and does every applicant have history in every table?
**Likelihood**: Medium.
**Answer (EN)**: Each table is summarised per applicant (counts, means, ratios, extremes, recent windows) and joined to the application table; bureau_balance, the 27.3M-row table, holds monthly statuses of bureau credits and reaches the applicant through the bureau credit ID. Coverage is far from complete and differs between train and test: bureau_balance covers 30.0% of training applicants but 86.8% of test applicants. Applicants without records get missing values, which LightGBM handles natively. Adding the six tables raised AUROC by 0.0160 (p < 1e-100).
**口頭回答**：每張表都先按申請人彙總，算筆數、平均、比例、極值和近期視窗，再接回申請表。2,730 萬列的 bureau_balance 是信用局帳戶的每月狀態，要先透過信用局帳戶編號才能連到申請人。覆蓋率並不完整，而且訓練和測試不同：訓練集只有 30.0% 的申請人有 bureau_balance 紀錄，測試集卻有 86.8%。沒有紀錄的人就是缺值，LightGBM 可以直接處理。加入六張表讓 AUROC 提升 0.0160，p 小於 10 的負 100 次方。
**Evidence**: 03_problem_setting.tex (tab:problem-tables: bureau_balance 27,299,925 rows, via SK_ID_BUREAU); 04_methods.tex (Relational aggregation); docs/qa/qa_cash_subgroup.md (bureau_balance coverage train 0.29993, test 0.86802, from results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/coverage.csv); ablation E1 +0.015954, p 3.49e-125.
**Follow-up trap**: "Doesn't that coverage gap hurt test performance?" Response: reweighting our out-of-fold predictions to the test coverage lowers the estimated AUROC by about 0.004 (that is slide 37's -0.004, which is about coverage, not contract type); Kaggle private was still 0.79078.
**Speaker**: 黃昱博 (backup 簡駿騏)

### 13.2
**Q (中文)**：EXT_SOURCE_1 在訓練集缺 56.4%。測試集也一樣嗎？會有什麼影響？
**Q (EN)**: EXT_SOURCE_1 is 56.4% missing in train. Is it the same in test, and does it matter?
**Likelihood**: Medium.
**Answer (EN)**: No: it is 42.1% missing in test, a 14.3-point drop, the largest missing-rate shift of any column (the next is 2.0 points). Missingness carries risk information (in training, applicants without EXT_SOURCE_1 default 1.0 point more often), so a model that uses "missing" as a signal sees a different mix on test. We measured this shift but did not correct for it in the model.
**口頭回答**：不一樣。測試集缺 42.1%，少了 14.3 個百分點，是所有欄位中缺值率變化最大的，第二大只有 2.0 個百分點。缺不缺本身帶有風險資訊：在訓練集，沒有 EXT_SOURCE_1 的人違約率高 1.0 個百分點。所以模型如果把「缺值」當訊號，在測試集會看到不同的組成。這個偏移我們有量測，但沒有在模型裡修正。
**Evidence**: report/latex/sections/results/r_missing.tex (EXT_SOURCE_1 missing 0.563811 train, 0.421221 test, diff -0.142590; next largest EXT_SOURCE_3 -0.020; dr_diff +0.010240).
**Follow-up trap**: "What are EXT_SOURCE scores?" They are anonymised external scores whose provider and meaning are not documented; see docs/qa/likely/data_features.md D5.
**Speaker**: 黃昱博

### 13.3
**Q (中文)**：為什麼特別列出 OCCUPATION_TYPE 缺 31.35%？
**Q (EN)**: Why single out OCCUPATION_TYPE being 31.35% missing?
**Likelihood**: Medium.
**Answer (EN)**: Two reasons. It is the only key we could use to join external wage data, so its missingness limits external data directly. And it is an example of informative missingness in the "wrong" direction: 55,357 of the 96,391 rows without an occupation are pensioners, and this group defaults less (6.51% vs 8.79%), whereas for 56 other columns a missing value means higher risk.
**口頭回答**：兩個原因。第一，它是我們唯一能拿來接外部薪資資料的欄位，所以它的缺值直接限制了外部資料的效果。第二，它是「缺值帶有資訊」的例子，而且方向相反：沒有職業的 96,391 人中，有 55,357 人是退休人士，這群人的違約率反而比較低，6.51% 對 8.79%；而其他 56 個欄位都是缺值代表風險比較高。
**Evidence**: 04_methods.tex (Structural missingness: 31.35%, 55,357 of 96,391 pensioners); r_missing.tex (OCCUPATION_TYPE default_rate_missing 0.065131 vs observed 0.087851; 56 columns with dr_diff > 0).
**Follow-up trap**: "So why not impute it?" Imputing would erase a real signal; we keep "missing" as its own category. See data_features.md D4.
**Speaker**: 黃昱博

### 13.4
**Q (中文)**：「時間以相對天數儲存」——這對你們造成什麼限制？有沒有想過還原日期？
**Q (EN)**: "Time is stored as relative day offsets": what did that prevent, and did you try to reconstruct dates?
**Likelihood**: Medium.
**Answer (EN)**: It prevented three things: an out-of-time validation split, a date join to macro data such as inflation, and a check of how the model behaves across economic periods. All our time features are windows relative to the application (for example the last 60, 90, 180 and 365 days), which need no calendar date. We deliberately did not reconstruct dates: each offset is relative to an unknown application date, so any reconstruction would be invented, and our external-data rule forbade it.
**口頭回答**：它讓我們做不到三件事：時間外驗證、用日期去接通膨之類的總經資料、以及看模型在不同經濟時期的表現。我們所有的時間特徵都是相對於申請日的視窗，例如最近 60、90、180、365 天，不需要日曆日期。我們刻意不去還原日期，因為每個天數都是相對於一個未知的申請日，還原出來的日期等於是捏造的，我們的外部資料規則也明確禁止。
**Evidence**: 04_methods.tex (Rebuilt integration: "No calendar dates ... We do not derive calendar dates"; Relational aggregation: windows on relative offsets, "no calendar date is ever constructed"); 05_experimental_setting.tex (sources A and C cannot be aligned).
**Follow-up trap**: "Then the temporal windows are not 'temporal'?" They are recency relative to the application, which is what a lender sees at decision time; they gave +0.0012 AUROC (p = 0.0003). Whether that is meaningful: evaluation_testing.md Q6.
**Speaker**: 黃昱博

### 13.5
**Q (中文)**：既然 Cash/Revolving 在訓練和測試差這麼多，交叉驗證的 0.7906 對測試集還可信嗎？
**Q (EN)**: Given the Cash/Revolving shift, how far can we trust the CV estimate of 0.7906 for the test set?
**Likelihood**: High (the shift is bold on slide 13; a short version of written Q2).
**Answer (EN)**: Fairly well, for three reasons. The model ranks Cash loans almost as well as all loans (OOF AUROC 0.790 on Cash, 0.782 on Revolving); reweighting our out-of-fold predictions to the test's 99.1% Cash mix changes AUROC by only -0.0004; and the Kaggle private score, 0.79078, matches the CV estimate of 0.79056. The bigger shift is in history coverage, which lowers the reweighted estimate by about 0.004.
**口頭回答**：相當可信，有三個理由。第一，模型對現金貸款的排序和整體差不多，現金貸款 0.790、循環貸款 0.782。第二，把 out-of-fold 預測依照測試集 99.1% 現金貸款的比例重新加權，AUROC 只變化 -0.0004。第三，Kaggle 私榜 0.79078，和交叉驗證的 0.79056 幾乎一樣。真正比較大的偏移是歷史資料的覆蓋率，重新加權後大約降低 0.004。
**Evidence**: docs/qa/qa_shift_adversarial.md (Cash 0.790 / Revolving 0.782; contract reweighting 0.7901 vs 0.7906, -0.0004); docs/qa/qa_cash_subgroup.md (coverage reweighting -0.004); slide 37 (0.79078, CV 0.79056).
**Follow-up trap**: "Did you do adversarial validation?" Yes, answered in full in docs/qa/qa_shift_adversarial.md; quote it, do not improvise numbers.
**Speaker**: 黃昱博 (backup 簡駿騏)

### 13.6
**Q (中文)**：8.07% 的違約率在每一折都一樣嗎？
**Q (EN)**: Is the 8.07% default rate the same in every fold?
**Likelihood**: Low.
**Answer (EN)**: Yes, by construction: the split is stratified, and when the folds were created the code checked that every fold's default rate is within 0.002 of the overall rate. The same saved fold assignment is used by every experiment, so all paired comparisons are on identical rows.
**口頭回答**：是的，這是設計上保證的：切分是分層抽樣，建立 fold 時程式會檢查每一折的違約率和整體相差不超過 0.002。之後所有實驗都用同一份存下來的 fold 分配，所以所有成對比較都是在完全相同的資料列上。
**Evidence**: 05_experimental_setting.tex (Outer split: StratifiedKFold(5, shuffle, 42); within 0.002, src/folds.py POSITIVE_RATE_TOLERANCE).
**Follow-up trap**: none expected.
**Speaker**: 黃昱博

---

## Slide 14: Data Understanding, class geometry (diagnostic)

General framing for every slide-14 answer: these are diagnostic numbers from a 20% stratified sample, outer fold 1, 40 features (49,152 training and 12,350 validation rows). They guided design; they are not reported model results.

### 14.1
**Q (中文)**：前 40 個特徵是怎麼選的？用整份資料選的話會不會洩漏？
**Q (EN)**: How were the top-40 features chosen, and could that selection leak?
**Likelihood**: Medium.
**Answer (EN)**: They were chosen inside fold 1's training rows only, by mutual information and LightGBM gain, after the fold's own preprocessing; all scores (PCA, LDA, k-NN, outlier detectors) were then measured on that fold's 12,350 validation rows. So the validation rows did not influence which features were kept. We used 40 features because distance and density methods become unreliable in hundreds of dimensions, and this was a diagnostic, not a model.
**口頭回答**：這 40 個特徵只在第 1 折的訓練資料裡挑，依據是互資訊和 LightGBM 的增益，而且是在該折自己的前處理之後；之後 PCA、LDA、k-NN 和異常偵測的分數，都在該折 12,350 筆驗證資料上量。所以驗證資料不影響選了哪些特徵。只取 40 個，是因為距離和密度方法在幾百維時不可靠，而且這是診斷，不是模型。
**Evidence**: scripts/class_geometry.py lines 72-84 (encoder and LeakFreePreprocessor(feature_selection="top_k") fitted on training rows; StandardScaler fitted on training rows); 06_results.tex (sec:res-geometry: 49,152 / 12,350 rows; "top-40 features by mutual information and LightGBM gain").
**Follow-up trap**: "Is one fold and 20% enough?" See docs/qa/likely/negative_results.md Q11; we did not rerun it on full data or other folds.
**Speaker**: 黃昱博

### 14.2
**Q (中文)**：「15 個最近鄰中違約比例是基準的 1.75 倍」到底怎麼算？
**Q (EN)**: What exactly is "defaulters are locally enriched: 1.75x the base default rate among 15 nearest neighbours"?
**Likelihood**: High (the most quoted number on the slide, and the wording is compact).
**Answer (EN)**: For each validation defaulter we look at its 15 nearest training rows and take the share that defaulted; averaged over defaulters, it is 0.141, against a training base rate of 0.0806, so 1.75 times. Around non-defaulters the share is 0.067. The enrichment is real but weak: 22.9% of defaulters have no defaulting neighbour at all, and a 15-nearest-neighbour vote alone reaches only AUROC 0.682 in this diagnostic.
**口頭回答**：對每一位驗證集的違約者，找它在訓練集中最近的 15 個鄰居，看其中違約的比例；對所有違約者平均是 0.141，而訓練集的基準違約率是 0.0806，所以是 1.75 倍。非違約者周圍的比例是 0.067。這種聚集是真的，但很弱：有 22.9% 的違約者，15 個鄰居裡一個違約者都沒有；單靠 15 個鄰居投票，在這個診斷裡 AUROC 只有 0.682。
**Evidence**: results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv (E_knn: mean_default_share_around_defaulters 0.14076, around_nondefaulters 0.06722, lift_defaulter_neighbourhood 1.7472, share_defaulters_with_no_default_neighbour 0.2289, knn15_auroc 0.6818; data default_rate_train 0.08057). 0.14076 / 0.08057 = 1.747.
**Follow-up trap**: "Then why does the full-data k-NN reach 0.720?" Different setting: full data, other k (51), weighting and distance choices; it is still far below the GBDT (0.79). Source: 05_experimental_setting.tex (best k-NN 0.7202).
**Speaker**: 黃昱博 (backup 李嘉盛)

### 14.3
**Q (中文)**：左圖 PC1 解釋最多變異，但它幾乎沒有區分力 (0.561)，PC2 反而有 0.721。為什麼？
**Q (EN)**: PC1 explains the most variance but separates the classes poorly (AUROC 0.561), while PC2 reaches 0.721. Why?
**Likelihood**: Medium (visible in the PCA scatter: red points spread along the vertical axis).
**Answer (EN)**: PCA is unsupervised: it finds the directions of largest spread, which need not be the directions related to default. PC1 explains 25.3% of the variance and PC2 15.3%; the default signal happens to lie mostly along PC2. That is also why we judge separability with LDA, which uses the labels, rather than with the PCA plot.
**口頭回答**：PCA 是非監督的，它找的是資料分散最大的方向，不一定是和違約有關的方向。PC1 解釋 25.3% 的變異，PC2 是 15.3%，而違約的訊號剛好主要落在 PC2 上。這也是為什麼我們判斷可分性時用 LDA，因為 LDA 有用到標籤，而不是只看 PCA 的圖。
**Evidence**: class_geometry_summary.csv (A_pca: cum_explained_var_1 0.2532, cum_explained_var_2 0.4060; auroc_max_PC1 0.5614, auroc_max_PC2 0.7211); fig_geometry_pca_lda.png axis labels (25.3%, 15.3%).
**Follow-up trap**: "What is PC2 made of?" We did not report PC loadings; say so.
**Speaker**: 黃昱博

### 14.4
**Q (中文)**：中間圖的虛線寫「LDA (all features)」，但主成分曲線超過了它。這裡的「全部特徵」是 696 個嗎？
**Q (EN)**: In the middle panel the PC curve rises above the dashed "LDA (all features)" line. Does "all features" mean all 696?
**Likelihood**: Medium (label inconsistency with the footnote "top-40 features").
**Answer (EN)**: No; "all features" means all 40 diagnostic features, not the 696 model features. A logistic regression on the first 2 PCs already reaches 0.726, on 20 PCs 0.754 and on all 40 PCs 0.755, slightly above LDA's 0.752; with 40 PCs it sees the same information as LDA, so the small gap is only the difference between the two linear fitting methods. The point of the panel is that two components already capture most of the linear signal.
**口頭回答**：不是。這裡的「全部特徵」是指診斷用的 40 個特徵，不是模型的 696 個。用前 2 個主成分做邏輯斯迴歸就有 0.726，20 個是 0.754，全部 40 個是 0.755，比 LDA 的 0.752 稍高；40 個主成分和 LDA 看到的是同樣的資訊，差距只是兩種線性擬合方法的不同。這張圖要說的是：兩個主成分就已經抓到大部分的線性訊號。
**Evidence**: class_geometry_summary.csv (A_pca lr_auroc_first_2_PCs 0.7255, first_20 0.7536, first_40 0.7546; B_lda auroc_valid 0.7519; data n_features 40); fig_geometry_pca_lda.png legend "LDA (all features)".
**Follow-up trap**: "Then why does the full logistic regression reach 0.7767?" That is the full-data model on all 696 features with all five folds (slide 33), a different setting.
**Speaker**: 黃昱博

### 14.5
**Q (中文)**：右圖說「是偏移，不是分離」，數字上是什麼意思？而且兩個直方圖看起來一樣大，好像不是 8% 對 92%？
**Q (EN)**: Right panel, "a shift, not a separation": what does that mean in numbers? And the two histograms look equally large, not 8% vs 92%.
**Likelihood**: Medium.
**Answer (EN)**: Each class histogram is normalised to its own area, so the plot compares shapes, not counts; in counts defaulters are about 8%. On the LDA axis the defaulter distribution is moved to the right but overlaps heavily: the Fisher ratio (squared mean gap over the sum of variances) is only 0.438, and 15.5% of defaulters fall below the non-defaulters' median. So defaulters are a shifted version of the same population, not a separate group.
**口頭回答**：兩個直方圖各自正規化成面積為 1，所以比的是形狀不是人數；實際人數違約者只有大約 8%。在 LDA 軸上，違約者的分布整體往右移，但重疊很大：Fisher 比，也就是平均差的平方除以兩類變異數相加，只有 0.438；而且有 15.5% 的違約者落在非違約者的中位數以下。所以違約者是同一群人往右偏移，不是分開的另一群人。
**Evidence**: class_geometry_summary.csv (B_lda fisher_ratio_valid 0.4382 "(mu1-mu0)^2/(var0+var1)"; overlap_share_defaulters_below_median0 0.1552); fig_geometry_pca_lda.png (both class histograms with y-axis density up to about 0.5).
**Follow-up trap**: "Why is that bad for prototypes?" Prototypes summarise a class by a few representative points; when the classes overlap this much, representatives of the two classes sit close together and add little beyond a good ranking direction.
**Speaker**: 黃昱博 (backup 李嘉盛)

### 14.6
**Q (中文)**：「沒有明顯密集的違約群集」是怎麼驗證的？
**Q (EN)**: How did you establish "no clearly separated dense default clusters"?
**Likelihood**: Medium.
**Answer (EN)**: Two checks on fold 1's training rows. A graph linking each defaulter to its mutual 10 nearest defaulters has 51.8 connected pieces per 1,000 nodes, compared with 58.5 for random non-defaulter samples of the same size, so defaulters are not more fragmented into islands than random points. And the density clustering method HDBSCAN finds no defaulter cluster at all. One caveat: HDBSCAN also labels 98.8% of a non-default sample as noise, so the data have little cluster structure anywhere; that check is weak on its own.
**口頭回答**：在第 1 折的訓練資料上做了兩個檢查。第一，把每位違約者和互為前 10 近鄰的違約者連成圖，每 1,000 個點有 51.8 個連通塊；同樣大小的隨機非違約樣本是 58.5，所以違約者並沒有比隨機點更分裂成一個個小島。第二，密度分群方法 HDBSCAN 完全找不到違約者群集。要誠實說明的是，HDBSCAN 對非違約樣本也把 98.8% 標成雜訊，表示整份資料本來就沒什麼群集結構，所以這個檢查單獨看比較弱。
**Evidence**: class_geometry_summary.csv (F_graph defaulters_components_per_1000 51.77; null_nondefaulters_components_per_1000_mean 58.48, sd 1.5452, 5 subsamples; F_hdbscan defaulters_n_clusters 0, noise_share 1.0; nondefault_sample_n_clusters 2, noise_share 0.9876).
**Follow-up trap**: "HDBSCAN depends on its parameters." Yes, one setting only (min cluster size max(15, n/200), min samples 10; scripts/class_geometry.py line 195); we did not tune it. The graph check is the stronger one.
**Speaker**: 黃昱博

### 14.7
**Q (中文)**：這裡 LDA 是 0.752，最終模型 0.7906。這兩個數字可以直接比嗎？
**Q (EN)**: LDA reaches 0.752 here and the final model 0.7906. Can the two be compared?
**Likelihood**: Medium.
**Answer (EN)**: Not directly. The 0.752 is a linear projection on 40 features, trained on a 20% sample and evaluated on one fold; the 0.7906 is a tuned nonlinear model on 696 features, all data and all five folds. The comparable full-data linear model is logistic regression at 0.7767. What the diagnostic shows is that a single linear direction already gets most of the way, and nonlinear trees add a few points on top.
**口頭回答**：不能直接比。0.752 是 40 個特徵上的線性投影，用 20% 樣本訓練、只在一折上評估；0.7906 是調過參數的非線性模型，用 696 個特徵、全部資料、五折。全資料上可比較的線性模型是邏輯斯迴歸，0.7767。這個診斷要說的是：單一條線性方向就已經走了大部分的路，樹模型的非線性再往上加幾個百分點。
**Evidence**: class_geometry_summary.csv (B_lda auroc_valid 0.7519); tables/main_metrics_full.csv (U1 bag 0.790563); slide 33 (Logistic regression 0.7767).
**Follow-up trap**: "Is the logistic regression class-weighted?" Yes (balanced), which hurts its calibration (ECE 0.3203 on slide 33) but not its ranking much.
**Speaker**: 黃昱博

### 14.8
**Q (中文)**：PCA 圖右邊 (PC1 大於 5) 有一群分開的點，那是什麼人？
**Q (EN)**: There is a separate group on the right of the PCA scatter (PC1 above about 5). Who are they?
**Likelihood**: Low (visible in the figure; a curious TA may point at it).
**Answer (EN)**: We did not identify that group; we did not inspect which features drive PC1 in this diagnostic, so we cannot say who they are. What the plot does show is that the group contains both classes in similar proportions, so it is a subpopulation, not a default cluster. Checking its profile would be a quick follow-up.
**口頭回答**：老實說，那一群我們沒有去辨識；這個診斷裡我們沒有分析 PC1 由哪些特徵組成，所以不能說他們是誰。圖上看得出來的是，那一群裡兩類都有，比例和其他地方差不多，所以它是一個子族群，不是違約群集。去看它的特徵輪廓會是一個很快可以做的後續工作。
**Evidence**: fig_geometry_pca_lda.png (left panel; points at PC1 between about 5 and 10 include both colours); no loadings in class_geometry_summary.csv.
**Follow-up trap**: "Could it be pensioners?" Do not guess on stage; say it is a plausible hypothesis we have not checked.
**Speaker**: 黃昱博

### 14.9
**Q (中文)**：這個診斷之後，你們的設計改了什麼？
**Q (EN)**: What did you change in the design because of this diagnostic?
**Likelihood**: High (the slide states an insight; the examiner wants to know its consequence).
**Answer (EN)**: Two things. We added direct tests of its two findings to the full-data ablation: the LDA direction as a feature added +0.0007 AUROC (p = 0.09, not significant), an anomaly score from a detector fitted on non-defaulters changed it by -0.0004 (p = 0.15), and both together by +0.0002 (p = 0.57). And it set our expectations: if risk is a shift rather than clusters, prototypes should add little to a GBDT, which is what the ablation found. The diagnostic came after the prototype design, so it partly explains the result rather than having predicted it.
**口頭回答**：改了兩件事。第一，我們把它的兩個發現直接放進全資料消融實驗測試：把 LDA 方向當特徵，AUROC 加 0.0007，p = 0.09，不顯著；用只在非違約者上訓練的異常偵測分數，變化 -0.0004，p = 0.15；兩個一起是 +0.0002，p = 0.57。第二，它讓我們預期：如果風險是偏移而不是群集，原型對 GBDT 的幫助應該很小，消融結果也是如此。要誠實說，這個診斷是在原型設計之後才做的，所以它比較是解釋結果，而不是事前預測。
**Evidence**: 06_results.tex ablation table (G1 +0.000732 p 0.0915; G2 -0.000369 p 0.1540; G3 +0.000244 p 0.5709; SRC ablation_e0_e9.csv); 04_methods.tex (Class geometry: "why the geometry add-ons G1-G3 test LDA and IsolationForest scores directly"); timing: docs/qa/likely/negative_results.md Q11.
**Follow-up trap**: "Then why keep the prototypes in the talk?" Because the question "do prototypes add value" was our aim A3 and a clean negative answer is a result; see negative_results.md Q1.
**Speaker**: 黃昱博 (backup 李嘉盛)

### 14.10
**Q (中文)**：LDA 假設兩類是常態、共變異數相同，這裡成立嗎？LDA 軸是由哪些特徵組成的？
**Q (EN)**: LDA assumes Gaussian classes with equal covariance. Does that hold here, and what is the LDA axis made of?
**Likelihood**: Low.
**Answer (EN)**: The assumptions do not hold well, but we use LDA only as a projection to measure linear separability, and AUROC on that projection is a pure ranking measure that stays valid without them. Its coefficients should not be read as a rule: the largest are opposite-signed weights on correlated implicit-interest-rate features (-5.808 and +4.058), a sign of collinearity. So the axis tells us how much linear signal exists, not which feature drives it.
**口頭回答**：這些假設並不太成立，但我們只把 LDA 當成一個投影，用來衡量線性可分的程度；在投影上算 AUROC 是純粹的排序指標，不需要那些假設也成立。它的係數不能當成規則來解讀：最大的兩個是對高度相關的隱含利率特徵，一正一負，-5.808 和 +4.058，這是共線性的跡象。所以這條軸告訴我們有多少線性訊號，而不是哪個特徵在驅動。
**Evidence**: class_geometry_summary.csv (B_lda top_coefficients: implicit_interest_rate_18m -5.808, implicit_interest_rate_30m +4.058); 06_results.tex (Reading: "a sign of collinearity rather than of an interpretable rule").
**Follow-up trap**: "Did you remove the collinearity?" Only as a pilot (S5); not on full data.
**Speaker**: 黃昱博
