# Likely live questions: data understanding, preprocessing and feature engineering (lens `data_features`)

- **For:** the final-presentation Q&A on 2026-12-15.
- **Prepared:** 2026-12-14. Read-only: no training runs, and no repo file other than this one was changed.
- **Does not repeat:** the written TA questions Q1 to Q9 in `docs/qa/QA_PREP.md` (thin-file applicants, train/test shift, class weight + Platt, Cash subgroup, SMOTE, 80% costs). Where a follow-up leads there, this file points to that answer.
- **Rules:** every number has a source (path:key or path:line). Pilot (sampled) numbers are labelled **PILOT**. "Not tested" is said plainly, with the reason.
- **Speakers:** 李嘉盛 (motivation, insights, business), 黃昱博 (data prep and methods design), 簡駿騏 (results, ablation, metrics).

## Read this first: three weak points in our data pipeline, found while preparing this file

These are not on the slides. They are the places where a sharp TA can catch us, so every speaker should know them.

1. **Some categorical columns never reach the model (D10).** The encoder keeps only numeric columns, three target-encoded categoricals, one gender × education × income-type cohort and one ordinal column (`src/preprocessing.py:209-215, 289-345`). The other application string columns are not among the 696 U1 columns (`results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_map.csv`, 696 rows). They include `NAME_CONTRACT_TYPE`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `NAME_TYPE_SUITE`, `WEEKDAY_APPR_PROCESS_START` and the `*_MODE` building strings. We never measured the effect. If asked, say so; do not claim "all features were encoded".
2. **The E1/E2 split is by column name, so E2's +0.0012 is not "all temporal windows" (D2).** `TEMPORAL_TERMS` lists only `_60d`, `_90d`, `_180d`, `_365d`, `recent_minus` and `last_` (`src/ablation_experiments.py:89`). The 3/6/12-month, `historical`, 1000-day and `first_2` slices therefore count as E1. E1 also contains the implicit-interest features (`src/ablation_experiments.py:29-30, 430-434`).
3. **E2 is inside the seed-noise band, just like E8.** E2's +0.00115 is below twice the PILOT seed SD (0.0014 for default LightGBM, 0.0009 for tuned). Slide 34 calls E8 (+0.0011) "within seed noise" but calls E2 "significant". Be consistent if asked (D2).

## Question overview (ordered by likelihood)

| # | Question (short) | Likelihood | Speaker |
|---|---|---|---|
| D1 | External data: why did the legacy merge fail, and why no dates or regions? | High | 李嘉盛 (backup 黃昱博) |
| D2 | Temporal windows: why 60/90/180/365, and is +0.0012 worth 178 columns? | High | 簡駿騏 |
| D3 | Six-table aggregation: what exactly, which table matters, why not more? | High | 黃昱博 |
| D4 | How does the final model handle missing values? Why no imputation such as MICE? | High | 黃昱博 |
| D5 | Is the model just EXT_SOURCE? What are these scores? | High | 簡駿騏 |
| D6 | Target / neighbour encoding: how do you know it does not leak? | Medium-High | 黃昱博 |
| D7 | Is the missingness MCAR, MAR or MNAR? Is it informative? | Medium | 李嘉盛 |
| D8 | Look-ahead bias: are all history records from before the application? | Medium | 黃昱博 |
| D9 | DAYS_EMPLOYED = 365243 and other data-quality artefacts | Medium | 李嘉盛 |
| D10 | How did you encode categorical variables? | Medium | 黃昱博 |
| D11 | 696 features with ~25k defaults: overfitting? Feature selection? | Medium | 簡駿騏 |
| D12 | Why train on the natural 8.1% distribution, with no resampling? | Medium (overlaps QA_PREP Q4/Q6/Q8) | 李嘉盛 |
| D13 | Duplicate / same-borrower rows: is the group check convincing? | Low-Medium | 簡駿騏 |
| D14 | Implicit interest-rate features: what are they, and did they help? | Low | 黃昱博 |

---

## D1. External data: why did the legacy merge fail, and why not join on dates or regions?

**(a) Question**
- 中文：課程規定要加入外部資料。你們第 17 頁說舊的外部資料整合失敗，為什麼？為什麼不能用 DAYS_* 換算日期，或用地區欄位去接總體經濟資料？重建後的外部資料又貢獻了什麼？
- EN: External data is a course requirement. Why did your first integration fail, why not convert DAYS_* to dates or join on region, and what did the rebuilt external data add?

**(b) Likelihood: High.** It is requirement 4 of the course brief (`docs/course/Term Project 2026 Fall (3).pdf`, "incorporate external data as augmentation") and an "External Data Evaluation" item in the progress-review common issues. Slides 17 and 36 report a null result.

**(c) Answer (EN)**
- The legacy merge only relabelled internal data, and lost information doing it. 4 of its 10 columns are constant (AUROC 0.500). The two ILOSTAT columns take 3 values fixed by `OCCUPATION_TYPE` and score AUROC_max 0.519, below 0.575 for occupation itself. `net_disposable_income_after_col` is a monotone transform of income − annuity (Spearman 1.000). The merge also zero-filled 11 internal `ext_source_*` columns, up to 197,769 rows each; that is fixed.
- Home Credit has no country field and no calendar date. Every `DAYS_*` column is an offset before an unknown application date, and `REGION_POPULATION_RELATIVE` is 81 anonymised values. A date or region join would therefore be fabricated, so the only genuine key is `OCCUPATION_TYPE` (18 levels + missing).
- We rebuilt the features on that key (ISCO-08 / SOC mapping; Czech and U.S. relative wages). On full data, internal only scores 0.78479, legacy 0.78512 (+0.00033, p = 0.21) and rebuilt 0.78484 (+0.00005, p = 0.86). External data adds no detectable signal, and we report that as a documented negative result.

**(d) 口頭回答（約 50 秒）**
> 我們第一版的外部資料其實只是把內部欄位換個標籤，而且還損失資訊。10 個外部欄位裡有 4 個是常數，AUROC 剛好 0.5；ILOSTAT 薪資只有 3 個值，完全由職業決定，AUROC 0.519，比職業欄位本身的 0.575 還低。合併程式還把 11 個內部 EXT_SOURCE 欄位的缺失值補成 0，這個 bug 已經修掉。根本原因是 Home Credit 沒有國家，也沒有日曆日期，DAYS 只是相對申請日的天數，地區欄位也是匿名的 81 個值。硬換成日期或地區去接資料等於是捏造 join key，所以我們刻意不做。唯一真正的 key 是職業，我們用 ISCO-08 對應重建。全資料五折的結果是：重建版比只用內部特徵多 0.00005，p 值 0.86；舊版多 0.00033，p 值 0.21，都不顯著。我們把它當作有完整紀錄的負面結果來報告。

**(e) Evidence**
- 4 constant columns, AUROC 0.500; ILOSTAT 0.519 vs 0.575; Spearman 1.000; zero-fill 11 columns, max 197,769 rows: `results/external_validity.csv` (flag=CONSTANT rows; ext_occ_wage_index auroc_max / base_auroc_max; net_disposable_income_after_col spearman_with_base; ext_source_1_3_product zero_filled_rows); `audit/external_data_validity.md` §1, §4, §4.1.
- Zero-fill fix: commit b9f1e10; `src/external_data.py:148-156` (comment "previously every ext_* column was zero-filled; audit P0-02-F").
- No date: every relative-time column is ≤ 0 (`reports/external_data_audit.md` §1.4 "Time"). 81 region values: `reports/external_data_audit.md` §1.4 "Region". Occupation 18 + missing: same file, §1.4 "Occupation".
- R3 full data: `audit/checkpoint_c.md:57`; `results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json` (arms, pairs).
- FE4: permuting all 10 external columns costs 0.0003: `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_importance.csv` (external drop_mean 0.000327).

**(f) Risky follow-ups**
- *"Why Czech wages? Are the applicants Czech?"* We do not know; the data has no country. Our own audit states that the population is "understood to be mainly CIS/Kazakhstan, which is an assumption, not in the data" (`audit/external_data_validity.md` §3, row A). The repo does not record why Czechia was chosen. Answer: the Czech table serves as a single-currency **relative** wage ranking of occupations, with U.S. BLS as a cross-check. Being honest about it is the point. The Czech table has only 13 distinct values for 18 occupations (`reports/external_data_audit.md:463`). Do not claim Home Credit's data is Czech.
- *"Then what is the value of the external data?"* It is a validity audit and a measured null, not a gain. Its legitimate use is a post-scoring stress scenario, not a feature (`audit/external_data_validity.md` §7 A).
- *"Why not estimate the application year from the data?"* We decided not to derive dates from `DAYS_*` (`docs/CLAUDE_CODE_FINAL_PLAN.md:157`). Any anchor date would be an assumption presented as data.

**(g) Speaker:** 李嘉盛 (A4 aim; course requirement), with backup 黃昱博 for the zero-fill bug and the join details.

---

## D2. Temporal windows: why 60/90/180/365 days, and is +0.0012 worth 178 extra columns?

**(a) Question**
- 中文：你們的時間窗是 60/90/180/365 天，為什麼選這些？有沒有試過其他窗口？E2 只多 0.0012，卻多了將近 180 個特徵，這值得嗎？這是不是 seed 雜訊？
- EN: Why these windows? Did you tune them? E2 adds only 0.0012 AUROC for about 180 columns. Is that real, or seed noise?

**(b) Likelihood: High.** It is on slides 15 and 34, it is the second "significant" headline on slide 8, and it is the smallest of the significant effects.

**(c) Answer (EN)**
- The windows are fixed recency slices chosen a priori (60/90/180/365 days, last-k records, and recent-minus-historical trends). They are defined only on the relative `DAYS_*` / `MONTHS_BALANCE` offsets. **We did not tune or compare window sets.** With one CPU machine, the full-data budget went to the ablation, the baselines and U1.
- In the full-data ablation, E2 adds +0.00115 [0.00053, 0.00177] (DeLong p = 0.0003) and goes from 518 to 696 features.
- DeLong conditions on the fitted model. In the PILOT seed study (20%, fold 1), the seed SD is 0.0014 for default LightGBM and 0.0009 for tuned LightGBM. E2 is below twice either value, the same as E8. Read it as "a consistent small gain, not separable from seed noise", not as a strong effect.

**(d) 口頭回答（約 45 秒）**
> 時間窗是事先固定的：60、90、180、365 天，加上最近幾筆和「近期減長期」的趨勢，全部只用相對天數，沒有換算日期。我們沒有調整或比較不同的窗口組合，因為只有一台 CPU，全資料的預算優先給了 ablation 和最終模型。全資料結果是 E2 多 0.0012，DeLong p 值 0.0003。不過要老實說，DeLong 沒有包含訓練 seed 的變異。我們 pilot 量到的 seed 標準差是 0.0014，E2 小於兩倍標準差，跟 E8 一樣。所以比較公平的說法是：這是一個小而一致的增益，但和 seed 雜訊分不開。真正大的訊號在 E1 的六張表聚合，+0.016。

**(e) Evidence**
- Window definitions: `src/data_loader.py:68-75` (`_windowed_means` 6m/12m/historical), `:207` (previous 60/90/180/365 d), `:245` (installments 60/90/180/365/1000 d), `:281, :287, :316, :323` (POS / card 3/6/12 m and 60-365 d).
- E2 delta 0.0011505, CI 0.000529..0.001772, p 0.000283; n_features 518 → 696: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (E1, E2 rows).
- Seed SD 0.00135 / 0.00090 (PILOT, 7 seeds): `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_seed_stats.csv` (sd). Report wording: `report/latex/sections/06_results.tex:605-606`.
- Single CPU: slide 40 ("Single CPU machine; most comparisons use one seed").

**(f) Risky follow-ups**
- *"Is E2 really 'the temporal windows'?"* Only partly. The ablation splits columns by name (`src/ablation_experiments.py:89, 435-436`). The 3/6/12-month, `historical`, 1000-day and `previous_first_2_*` slices do not match the name list, so they are already in E1. E2's +0.0012 is the gain from the remaining slices, given that some windowed features are already present. Answer: "E2 is a lower bound on the value of recency."
- *"Slide 34 says E8 is noise but E2 is significant. Why the double standard?"* Agree. By the same seed-SD check, both are within noise. The seed SD comes from a 20% single-fold sample, so it is a scale check, not a test (`06_results.tex:607`). To settle it we would rerun E1 vs E2 with 3 or more seeds on the fixed folds.
- *"Why does bureau_balance have no windows?"* By design it only has lifetime counts (months, closed, DPD; `src/data_loader.py:149-154`). We did not test windowed bureau_balance features.

**(g) Speaker:** 簡駿騏 (ablation, statistics); 黃昱博 if the window design itself is asked.

---

## D3. Six-table aggregation: what exactly did you aggregate, which table matters most, and why not aggregate more?

**(a) Question**
- 中文：六張歷史表你們是怎麼聚合成一筆申請人特徵的？哪一張表最重要？Kaggle 前幾名用了大量自動聚合特徵，你們為什麼沒有？
- EN: How did you aggregate the six history tables, which table carries the signal, and why not the exhaustive aggregation used by top Kaggle teams?

**(b) Likelihood: High.** It is the headline result (+0.0160 on slides 8, 15, 34, 38 and 39), and slide 28 shows the gap to the top 10.

**(c) Answer (EN)**
- `data_loader.py` reduces each child table to one row per `SK_ID_CURR` and left-joins it with a one-to-one check. The features are counts, means, ratios and extremes over a selected set of raw columns. `bureau_balance` goes through `SK_ID_BUREAU`, and installments through `SK_ID_PREV`. On full data this lifts AUROC from 0.7678 to 0.7837: +0.0160 [0.0146, 0.0173], p = 3.5e-125.
- By table, joint permutation on the U1 models costs:

  | Table | AUROC drop |
  |---|---|
  | previous applications | 0.0118 |
  | installments | 0.0114 |
  | bureau | 0.0058 |
  | credit card | 0.0052 |
  | POS cash | 0.0013 |

  A PILOT table leave-one-out (20%, fold 1) agrees: dropping installments costs 0.0121 (p = 0.0003), and dropping POS or card is not significant.
- We did not test exhaustive, featuretools-style aggregation. We chose a compact, interpretable set and used the compute budget for paired, leakage-controlled comparisons. The top-10 private range is 0.80354–0.80570 vs our 0.79078, so more feature engineering is the obvious next step.

**(d) 口頭回答（約 50 秒）**
> 我們把六張子表各自用 SK_ID_CURR 聚合成一筆，包含筆數、平均、比例、極值，bureau_balance 先經過 SK_ID_BUREAU，分期付款經過 SK_ID_PREV，再 left join 回申請表，而且有檢查一對一。全資料 ablation 中，這一步讓 AUROC 從 0.7678 升到 0.7837，多 0.016，是整條 ablation 最大的一步。哪張表最重要？我們對最終模型做整個特徵家族的 permutation：前次申請掉 0.0118、分期付款掉 0.0114、bureau 0.0058，POS 只有 0.0013。20% 的 pilot leave-one-table-out 結果方向一致。我們沒有做 Kaggle 前幾名那種大量自動聚合，是刻意選擇精簡、可解釋的特徵，把運算資源留給有配對檢定的比較。前十名是 0.8035 到 0.8057，我們是 0.7908，這是最明顯的改進方向。

**(e) Evidence**
- Aggregation code: `src/data_loader.py:89-146` (bureau), `:149-154` (bureau_balance), `:157-213` (previous), `:216-265` (installments), `:268-296` (POS), `:299-334` (card); `usecols` lists at `:392, 410, 436, 457, 472, 498`; `validate="one_to_one"` merges.
- E0 0.767768 → E1 0.783722; delta 0.015954, CI 0.014640..0.017268, p 3.49e-125: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (E1 row).
- Family drops: `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_importance.csv` (previous 0.011817, installment 0.011384, bureau 0.005799, credit_card 0.005175, pos 0.001255).
- PILOT table LOO (20%, fold 1; not in the report): `results/smoke/20261205T174713Z_pilot_s2_table_loo/arms.csv`:

  | Arm | Drop | p |
  |---|---|---|
  | drop_installments | 0.012079 | 0.00029 |
  | drop_previous_application | 0.006249 | 0.042 |
  | drop_bureau | 0.005611 | 0.041 |
  | drop_credit_card | 0.003577 | 0.18 |
  | drop_pos_cash | 0.002582 | 0.32 |
  | app_only | 0.024643 | 4.8e-8 |

- Top-10 range and ours: slide 28; `results/findings/u9_cv_vs_kaggle_gap_full/summary.json` (top10_private_range); `tables/kaggle_submissions.csv`.

**(f) Risky follow-ups**
- *"Is +0.0160 purely the six tables?"* No. E1 also adds the 22 implicit-interest columns (`src/ablation_experiments.py:29-30, 430-434`; 22 `implicit_interest_*` columns in `fe4_family_map.csv`). One installments-derived ratio, `annuity_to_max_installment`, is already in E0 because the name filter misses it (`src/data_loader.py:533-535`; prefix rule `src/ablation_experiments.py:88, 433`). Say: "E1 = relational aggregates plus implicit interest; FE4 and the S2 pilot isolate the tables."
- *"Table LOO on full data?"* Only a PILOT exists. It is not in the report (`report/latex/sections/02_introduction.tex:266`).
- *"Card coverage is low; is its weak effect just coverage?"* Plausibly. Only 27.9% of the pilot validation rows have card records (`results/smoke/20261205T174713Z_pilot_s2_table_loo/summary.json`: valid_row_coverage.credit_card). We did not separate coverage from signal.

**(g) Speaker:** 黃昱博 (design); 簡駿騏 backs up the numbers.

---

## D4. How does the final model handle missing values? Why not impute (e.g. MICE)?

**(a) Question**
- 中文：EXT_SOURCE_1 缺 56%。最終的 LightGBM 是怎麼處理缺失值的？你們有比較過不同的補值方法嗎，例如 MICE？補值會不會造成資料洩漏？
- EN: How does U1 handle missing values? Did you compare imputation methods such as MICE? Could imputation leak?

**(b) Likelihood: High.** C3 is one of the three challenges (slides 7, 13 and 16), and "imputation" is on the common-issue leakage list (progress-review common issues, Experimental Setting).

**(c) Answer (EN)**
- Every statistic is fitted per outer fold on the training rows only:
  - winsorise at the 1st/99th percentiles;
  - robust-scale using observed values only;
  - set missing entries to 0, which is the fold median after scaling (the raw EXT_SOURCE scores keep their scale and get the median);
  - add an `is_missing_*` indicator per numeric column, 337 indicator columns among the 696.

  The GBDTs get this matrix. Only the prototype and kNN models get NaN plus a mask for missing-aware distances.
- We compared four strategies in a PILOT (20% sample, all 5 folds, 61,502 rows). With LightGBM, native NaN scores 0.7626. Against it, median is −0.0012 (p = 0.31), median + indicators +0.0001 (p = 0.93) and MICE −0.0004 (p = 0.77). The logistic-regression arms all lie at 0.7586–0.7588. On this data the choice of imputation does not change AUROC.
- The real lesson was the **order**. Fitting the scaler after median imputation left zero-IQR columns unscaled, which broke the prototype models. They scored 0.55 / 0.51 on Kaggle, and 0.70 / 0.76 after we fixed the order (slide 16).

**(d) 口頭回答（約 50 秒）**
> 所有前處理都只在每一折的訓練資料上 fit：先在 1% 和 99% 做 winsorize，再只用「有觀測到的值」算中位數和 IQR 做 robust scaling，缺失值放在中位數的位置，同時每個數值欄位加一個 is_missing 指標，總共 337 個。樹模型吃這個矩陣；原型和 kNN 模型則保留缺失，用只看共同觀測欄位的距離。補值方法我們在 20% 樣本、五折上做過 pilot：LightGBM 原生缺失處理是 0.7626，中位數、中位數加指標、MICE 跟它的差距都在 0.0012 以內，p 值都大於 0.3，所以補值方法對 AUROC 沒有影響。真正造成問題的是順序：以前先補值再 fit scaler，IQR 變成 0，原型模型在 Kaggle 只有 0.55，修正後回到 0.70。

**(e) Evidence**
- Pipeline: `src/preprocessing.py:673` (NaN → 0 after scaling), `:674-677` (preserved EXT_SOURCE scale, NaN → center), `:333` (`is_missing_` per numeric column); `src/predict_kaggle.py:222` (`missing_aware` only for prototype kinds); `config.yaml` preprocessing.winsor_limits.
- 337 indicator columns: `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_sizes.csv` (is_missing 337).
- M2 PILOT: `results/smoke/20261206T135631Z_pilot_findings_m2_imputation/pooled_metrics.csv` (lgbm_native 0.762584; lr_* 0.758576..0.758825); `pooled_delong_pairs.csv` (lgbm_median −0.001193 p 0.3138; lgbm_median_ind +0.000102 p 0.9325; lgbm_mice −0.000405 p 0.7704); `summary.json` (sample_frac 0.2, folds 1..5, n_rows_scored 61502).
- Leak-free fit: `audit/01_audit_report.md` §2 (P0-03-1 median imputation, P0-03-2 winsorisation: outer-train only).
- Order bug and Kaggle 0.55 / 0.51 → 0.70 / 0.76: slide 16; `tables/kaggle_submissions.csv` (pre-audit Dual 0.55194, Hybrid 0.50912; post-fix 0.69862, 0.75709).

**(f) Risky follow-ups**
- *"Your ablation E0–E2 uses native NaN, but U1 uses median + indicators. Inconsistent?"* Yes, it is a protocol difference. E3 switches to the mixed preprocessing and changes AUROC by −0.0004 (p = 0.25), and M2 shows the two are equivalent. So it does not change any conclusion (`ablation_e0_e9.csv` E3; `src/ablation_experiments.py:27`).
- *"M2 on full data?"* Not run. It is a 20% PILOT only. The effects are an order of magnitude below the SEs that matter, so it was low priority.
- *"Do the indicators help?"* Missing flags alone reach AUROC 0.620 on full data (D7). Jointly they cost U1 only 0.0044 when permuted (`fe4_family_importance.csv` is_missing 0.004448), because the observed values already carry most of the signal.

**(g) Speaker:** 黃昱博.

---

## D5. Is your model just EXT_SOURCE? What are these scores, and can you trust them?

**(a) Question**
- 中文：EXT_SOURCE 是外部的信用分數，你們的模型是不是其實只是在用別人的分數？拿掉它會怎樣？你們怎麼知道 EXT_SOURCE 本身沒有洩漏？
- EN: EXT_SOURCE are external scores. Is your model mostly re-using someone else's score? What happens without them, and could they leak?

**(b) Likelihood: High.** EXT_SOURCE dominates every importance view, and slide 7 cites 56.4% missing. It is an obvious "where does the signal come from" question.

**(c) Answer (EN)**
- The model depends on them heavily. Refitting without all 52 EXT_SOURCE-derived columns lowers full-data AUROC from 0.7851 to 0.7580 (−0.0271 [0.0252, 0.0291]). Permuting the 29-column EXT_SOURCE family on the fixed U1 models costs 0.0711, more than three times the next family.
- Per-column importance hides this. Permuted one at a time, the 29 columns sum to only 0.0088, 12% of the joint drop. Three of the five features that are in the SHAP top-10 in all 15 U1 models are EXT_SOURCE-based.
- **We cannot audit how Home Credit built these scores.** The data does not document them, so we treat them as given inputs available at application time. What we can do is measure our dependence on them (F2, FE4). Even without them the model keeps most of its ranking (0.758 vs 0.785).

**(d) 口頭回答（約 45 秒）**
> 我們確實很依賴 EXT_SOURCE。全資料重新訓練、拿掉 52 個 EXT_SOURCE 衍生欄位，AUROC 從 0.7851 掉到 0.7580，少 0.027。如果在最終模型上把整個 EXT_SOURCE 家族一起打亂，會掉 0.071，是第二名的三倍以上。但如果一個欄位一個欄位打亂，加總只有 0.0088，因為這些欄位彼此高度相關，單欄位重要性會嚴重低估。至於分數本身怎麼做出來的，資料沒有說明，我們沒辦法稽核，只能當成申請時就有的輸入，並且量化我們有多依賴它。拿掉之後還有 0.758，表示模型不是只靠它。

**(e) Evidence**
- F2: `results/runs/20261205T125721Z_findings_f2_ext_source_dependence/metrics.csv` (baseline 0.785121, no_ext 0.757991, delta 0.027130, CI 0.025195..0.029066); `summary.json` (696 vs 644 features).
- FE4 joint 0.071057 vs sum 0.008775 (ratio 0.1235): `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_joint_vs_sum.csv`; next family app_derived 0.020872: `fe4_family_importance.csv`.
- SHAP top-10 in all 15 cells (5 names, 3 EXT-based): `results/findings/fe6_shap_stability_full/20261206T015106Z/summary.json` (headline.always_top10).

**(f) Risky follow-ups**
- *"Why is FE4's 0.0711 bigger than F2's 0.0271?"* F2 refits, so the model recovers part of the signal from correlated proxies. FE4 keeps the fitted model and feeds it off-manifold permuted values. F2 also used the baseline configuration, not U1 (`report/latex/sections/results/r_features_cost.tex:33`).
- *"EXT_SOURCE_1 is 56.4% missing in train but 42.1% in test. Is that a problem?"* It is the largest missing-rate shift (−14.3 pp; `results/findings/m1_missing_mechanism_full/missing_mechanism.csv` EXT_SOURCE_1 missing_rate_diff −0.142590). The full shift answer is QA_PREP Q2; do not re-derive it here.
- *"Thin-file applicants?"* Point to QA_PREP Q1. In one line: thin-file applicants lose less without EXT_SOURCE (0.0144) than the others do (0.0291) (`.../f2.../subgroups.csv`).

**(g) Speaker:** 簡駿騏 (results); 黃昱博 if the encoder features (OOF imputed / residual) come up.

---

## D6. Target and neighbour encoding: how do you know they do not leak?

**(a) Question**
- 中文：你們用了 target encoding 和「500 個最近鄰的違約率」，這兩個都用到標籤。怎麼證明沒有洩漏？如果真的洩漏了，CV 會高估多少？平滑參數 20 和 k = 500 怎麼選的？
- EN: Two feature groups use the label. How do you show they do not leak, how much would a leak inflate CV, and how were smoothing 20 and k = 500 chosen?

**(b) Likelihood: Medium-High.** Leakage through encoding is a named common issue (proposal and progress-review common issues), and slide 16 claims "nothing is fitted on validation rows".

**(c) Answer (EN)**
- Training rows get every label-derived value out of fold: an inner 5-fold split for target encodings, and an inner 3-fold split for the neighbour mean, so a row is never its own neighbour. Validation and test rows use maps fitted on outer-training rows only. A shuffled-label run through the real pipeline gives mean AUROC 0.500 (PILOT, 5%, 3 seeds).
- FE5 measured how much a leak would matter on full data. The fold-safe arm scores 0.7851. Leaking validation labels into the maps inflates it by:
  - +0.0004 for category means (p = 0.14);
  - +0.0026 for the neighbour rate;
  - +0.0027 for both [0.0021, 0.0033].
- A split check shows the leak directly: the leaked half of a fold scores 0.0059 above the clean half, against 0.0022 for the same split without the leak. So the fold-safe design matters, but even a leaky version would not have changed the model ranking much.
- **α = 20 and k = 500 were not tuned.** They are fixed defaults in `FoldCategoricalEncoder`.

**(d) 口頭回答（約 45 秒）**
> 用到標籤的特徵有兩種：類別的平滑 target encoding，和 500 個最近鄰的違約率。訓練資料的值都是 out-of-fold 算的：target encoding 用內層五折，最近鄰用內層三折，所以自己不會是自己的鄰居；驗證和測試資料只用外層訓練資料的對照表。我們還做了 FE5，故意製造洩漏來量化影響：把驗證標籤放進對照表，類別編碼只高 0.0004，不顯著，最近鄰高 0.0026，兩個一起 0.0027。另外把標籤打亂跑整條 pipeline，AUROC 是 0.500。所以防洩漏設計是必要的，但就算洩漏，也不會改變模型排名。平滑參數 20 和 k = 500 是固定的預設值，我們沒有調整。

**(e) Evidence**
- Design: `src/preprocessing.py:209-215` (smoothing 20, n_splits 5), `:19, :367-368` (FoldAdvancedFeatureEngineer n_splits 3, neighbor_count 500); `audit/01_audit_report.md` §2 (P0-03-6, P0-03-8: outer-train only).
- FE5 full: `results/findings/fe5_leaky_te_full/fe5_summary_arms.csv` (a_fold_safe 0.785121; b_te +0.000384 p 0.1371; b_knn +0.002572; b_both +0.002706, CI 0.002065..0.003346; b_split seen_minus_unseen_mean 0.005875 vs a 0.002183); `summary.json` (sample_frac 1.0).
- Shuffled labels PILOT: `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` (0.485 / 0.496 / 0.519, mean 0.500); `report/latex/sections/06_results.tex:580-581`.

**(f) Risky follow-ups**
- *"In-sample encoding (fit and apply on the same training rows) is the classic leak. What happened there?"* It **lowers** validation AUROC: −0.0019 for both columns (`fe5_summary_arms.csv` c_both −0.001852). The model learns to trust encodings that are cleaner on training rows than on new rows. That is why OOF fitting on training rows matters.
- *"Is the neighbour feature computed the same way for train and validation?"* Not exactly. Training rows query an index built on two thirds of the fold, while validation rows query the whole fold, so neighbour density differs slightly. This is a known caveat (`audit/03_qa_prep.md` Q1, "If pressed").

**(g) Speaker:** 黃昱博 (evaluation design).

---

## D7. Is the missingness MCAR, MAR or MNAR? Is it informative?

**(a) Question**
- 中文：你們說缺失本身有資訊。缺失機制是 MCAR、MAR 還是 MNAR？哪些欄位缺失代表風險比較高？
- EN: You say missingness is informative. What is the mechanism, and which kinds of missingness signal risk?

**(b) Likelihood: Medium.** "Missingness" is an EDA-completeness item in the progress-review common issues, and slide 7 makes the claim.

**(c) Answer (EN)**
- M1, full data: for each of the 57 application columns with 1–99% missing, a LightGBM predicts the missing flag from 53 fully observed columns. None is MCAR-like: 30 are MAR (AUROC ≥ 0.75) and 27 are weak MAR. The lowest is 0.644 (EXT_SOURCE_3). Some missingness is structural: `OWN_CAR_AGE` is missing exactly when `FLAG_OWN_CAR` = N (AUROC 1.000).
- Missingness is informative in all 57 columns (p ≤ 2.1e-25). In 56 columns a missing value means +1.02 to +2.62 pp default rate. `OCCUPATION_TYPE` goes the other way: 6.51% vs 8.79%, because missing occupation mostly marks pensioners.
- The 47 building columns are missing together for 47.4% of applicants, with default rate 9.26% vs 6.96%. The odds ratio is 1.355 crude and 1.337 after Mantel–Haenszel adjustment for housing × contract type.
- Indicators alone reach AUROC 0.620 on full data, 42% of the baseline's lift over random.

**(d) 口頭回答（約 50 秒）**
> 我們做了全資料的缺失機制分析：對 57 個有缺失的欄位，各用一個 LightGBM 從 53 個完整欄位去預測「是否缺失」。沒有任何欄位像 MCAR，30 個是 MAR、27 個是弱 MAR，最低的 EXT_SOURCE_3 也有 0.644。有些是結構性的，例如沒有車就沒有車齡，AUROC 是 1.0。缺失也有資訊：57 個欄位缺不缺，違約率都顯著不同；56 個是缺失比較危險，多 1 到 2.6 個百分點；只有職業相反，沒填職業的違約率反而比較低，6.5% 對 8.8%，因為大多是退休人士。只用缺失指標就能做到 AUROC 0.620。要注意，觀測資料無法區分 MAR 和 MNAR，所以這裡的 MAR 只代表「可以由其他欄位預測」。

**(e) Evidence**
- `results/findings/m1_missing_mechanism_full/summary.json` (counts_by_mechanism MAR 30 / weak MAR 27; n_informative 57; n_observed_predictors 53; thresholds); `missing_mechanism.csv` (min missing_auroc_cv 0.644034 EXT_SOURCE_3; OWN_CAR_AGE 0.999988; OCCUPATION_TYPE 0.065131 vs 0.087851; dr_diff range 0.010240..0.026180; max dr_diff_p 2.093e-25).
- M3: `results/findings/m3_missing_patterns_full/summary.json` (status full 0.473983; default rates 0.092607 / 0.069648; OR crude 1.355400, MH 1.336643).
- N1 full: `results/findings/n1_full_pooled/pooled_arms.csv` (miss_ind 0.619661, baseline 0.785121); share 0.4197 computed in `report/latex/sections/results/r_missing.tex` (SRC comment of the full-data N1 paragraph).

**(f) Risky follow-ups**
- *"So is it MNAR?"* We cannot tell. Observed data cannot separate MAR from MNAR (`r_missing.tex`, Mechanism paragraph). Do not claim MAR in the strict sense.
- *"The building block may just be a proxy for housing type."* We stratified only by housing × contract type (OR 1.337 stays). Other confounders were not tested; the report says "associations only".

**(g) Speaker:** 李嘉盛 (insight); 黃昱博 if the M1 classifier design is probed.

---

## D8. Look-ahead bias: are all history records from before the application?

**(a) Question**
- 中文：你們把六張歷史表聚合成特徵，這些紀錄都是在申請日之前發生的嗎？有沒有可能用到申請之後才知道的資訊（look-ahead bias）？
- EN: Are all aggregated records from before the application date? Could a feature use information only known after the decision?

**(b) Likelihood: Medium.** "Feature availability / look-ahead bias" is an explicit item in the progress-review common issues (Experimental Setting).

**(c) Answer (EN)**
- All time fields are offsets relative to the current application, and our windows are defined only on those offsets. The external-data audit checked the application offsets (`DAYS_ID_PUBLISH`, `DAYS_LAST_PHONE_CHANGE`) and bureau `DAYS_CREDIT` (1,716,428 rows) on full data. None has a positive value; all lie at or before the application day.
- **We did not run the same check on the other history offsets:** installments, POS, card and previous application `DAYS_*` / `MONTHS_BALANCE`. Our windows use `offset ≥ −d` with no upper bound (`src/data_loader.py:72-74, 207, 245`), so a positive offset, if one exists, would enter the recent window. The fix is cheap: assert max offset ≤ 0 per table, then drop or count violating rows and rerun.
- Two things are consistent with no gross leak, though neither proves its absence: shuffled labels give AUROC 0.500, and CV agrees with the Kaggle private score (0.79056 vs 0.79078). The Kaggle test is built the same way, so look-ahead present in both would not show there.

**(d) 口頭回答（約 45 秒）**
> 資料裡所有時間都是「相對於這次申請日」的天數或月數，我們的時間窗也只用這些相對值。外部資料稽核時，我們在全資料上檢查過申請表的 DAYS 欄位和 bureau 的 DAYS_CREDIT，一百七十多萬筆裡沒有任何正值，都在申請日或之前。但老實說，分期付款、POS、信用卡和前次申請的時間欄位，我們沒有做同樣的檢查；我們的時間窗只設下界，如果有正值會被算進「最近」。補救很簡單：每張表 assert 最大值小於等於 0，再重跑。另外，打亂標籤後 AUROC 是 0.5，CV 和 Kaggle private 也很接近，但這兩個都不能完全排除 look-ahead，因為測試集也是同樣方式建出來的。

**(e) Evidence**
- No positive values (DAYS_ID_PUBLISH, DAYS_LAST_PHONE_CHANGE, bureau DAYS_CREDIT; 1,716,428 bureau rows): `reports/external_data_audit.md` §1.2 "Relative-time columns" table and the note after it ("no column has positive values").
- Window lower bounds only: `src/data_loader.py:72-74` (`ge(-180)`, `ge(-365)`), `:207` (`DAYS_DECISION.ge(-days)`), `:245-247` (`DAYS_INSTALMENT.ge(-days)`).
- Shuffled labels: `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` (mean 0.500, PILOT 5%).
- CV 0.79056 vs private 0.79078: `tables/kaggle_submissions.csv` (U1 3-seed bag).

**(f) Risky follow-ups**
- *"What about EXT_SOURCE? When were those scores computed?"* Unknown; the data does not document it (see D5). We treat them as available at application time, as the competition does.
- *"`DAYS_LAST_PHONE_CHANGE` = 0 for 12% of rows. Is that a post-application artefact?"* Possibly a placeholder. It affects 12.3% of rows and carries a higher default rate (9.67% vs 7.85%) (`results/findings/c6_data_quality_full/audit_artefacts.csv` phone_change_zero). We report it and do not remove it.

**(g) Speaker:** 黃昱博.

---

## D9. DAYS_EMPLOYED = 365243 and other data-quality artefacts

**(a) Question**
- 中文：DAYS_EMPLOYED 有 365243 這種異常值，你們怎麼處理？處理方式有沒有影響結果？還有其他資料品質問題嗎？有刪除資料嗎？
- EN: How did you handle the 365243 placeholder, did the handling matter, what other data-quality issues exist, and did you drop rows?

**(b) Likelihood: Medium.** It is a well-known artefact of this dataset and a standard "data cleaning" check.

**(c) Answer (EN)**
- 365243 is a placeholder, not a duration. It appears in 55,374 training rows (18.0%) and 9,274 test rows (19.0%). It marks exactly the `ORGANIZATION_TYPE` = XNA rows and almost exactly pensioners and unemployed applicants, who default less (5.40% vs 8.66%).
- The loader turns it into NaN plus an `is_unemployed_pensioner` flag. The model therefore sees "no employment duration" as missing with its own indicator, not as 1,000 years of employment.
- We dropped no rows (slide 25). The other artefacts are rare: 4 gender = XNA, 2 unknown family status, 3 extreme incomes, 10 with ≥ 10 children, and no duplicate rows. Winsorising at the fold's 1st/99th percentiles bounds extreme values.
- This subgroup is genuinely harder: U1's AUROC is 0.762 inside it vs 0.790 outside.

**(d) 口頭回答（約 45 秒）**
> 365243 不是天數，是佔位值：訓練集 55,374 筆，18%，測試集 19%。它跟 ORGANIZATION_TYPE 等於 XNA 完全重疊，幾乎就是退休和失業的申請人，違約率比較低，5.4% 對 8.7%。我們把它改成缺失值，另外加一個 is_unemployed_pensioner 旗標，讓模型知道「沒有工作年資」是一個獨立狀態。其他異常都很少，例如性別 XNA 只有 4 筆，也沒有重複列；我們沒有刪除任何資料，極端值用每折的 1% 和 99% winsorize 處理。值得注意的是，最終模型在這群人身上比較弱，AUROC 0.762，其他人是 0.790。

**(e) Evidence**
- `results/findings/c6_data_quality_full/audit_artefacts.csv` (days_employed_sentinel train_n 55374, share 0.180072, test_n 9274, share 0.190259; default 0.053996 vs 0.086600; code_gender_xna 4, family_status_unknown 2, income_extreme 3, children_ge_10 10); `summary.json` (XNA row_agreement 1.0; Pensioner/Unemployed n_proxy_not_sentinel 10; duplicates 0).
- Handling: `src/data_loader.py:373-375`.
- Subgroup AUROC: `results/findings/c6_data_quality_full/oof_auroc_by_artefact.csv` (0.761649 [0.752699, 0.770600] vs 0.790413).
- No rows dropped: slide 25.

**(f) Risky follow-ups**
- *"Did the NaN + flag recoding improve AUROC compared with leaving 365243 in?"* **Not tested.** A tree can isolate an extreme value just as well as a flag, so for the GBDT we expect little difference. The recoding matters for logistic regression and the distance models, where 365243 would dominate the scale. We would test it with a one-column paired DeLong on the fixed folds.
- *"Why is the model weaker on pensioners?"* We only have descriptive evidence. In the C2 archetype analysis, missed defaulter archetypes are low-base-rate segments, including pensioners with this placeholder (`audit/checkpoint_c.md`, C2 bullet in the "Findings batch results" section).

**(g) Speaker:** 李嘉盛 (data understanding / business segment); 黃昱博 for the code.

---

## D10. How did you encode categorical variables?

**(a) Question**
- 中文：類別變數你們怎麼編碼？為什麼用 target encoding 而不是 one-hot 或 LightGBM 內建的 categorical？低基數的類別欄位，例如貸款類型、婚姻狀態，怎麼處理？
- EN: How are categoricals encoded, why target encoding instead of one-hot or native categoricals, and what happens to low-cardinality columns such as contract type or family status?

**(b) Likelihood: Medium.** It is a standard preprocessing question. Slide 16 shows "smoothed target encoding / frequency encoding", which invites it.

**(c) Answer (EN)**
- High-cardinality categoricals get smoothed, inner-OOF target encoding plus a frequency encoding. That covers `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`, the most recent previous product combination and a gender × education × income-type cohort. Education is encoded as an ordinal.
- Permuting the 4 target encodings jointly costs 0.0055 AUROC; the 4 frequency/ordinal columns cost 0.0004.
- **Honest gap:** the encoder keeps numeric columns plus that list. Other string columns are not among U1's 696 inputs: `NAME_CONTRACT_TYPE`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `NAME_TYPE_SUITE`, `WEEKDAY_APPR_PROCESS_START` and the `*_MODE` building strings. Some of their information enters indirectly: car ownership through the `OWN_CAR_AGE` missing flag, and gender and income type through the cohort encoding and the pensioner flag. **We did not measure what adding them would change.** We would add them as one-hot or native categoricals and run a paired DeLong on the fixed folds.

**(d) 口頭回答（約 50 秒）**
> 高基數的類別，例如 ORGANIZATION_TYPE、職業、前次申請的產品組合，還有性別乘教育乘收入類型的組合，我們用平滑的 target encoding，訓練資料用內層 out-of-fold，再加上 frequency encoding；教育程度用順序編碼。在最終模型上，4 個 target encoding 一起打亂會掉 0.0055。不過我們要老實說一個缺口：encoder 只保留數值欄位和這幾個指定的類別，所以像貸款類型、有沒有車或房、婚姻狀態、住房類型這些低基數類別，沒有直接進入模型。部分資訊有間接進來，例如車齡的缺失旗標幾乎等於沒有車。加入它們會有多少影響，我們沒有量；要做的話，就是 one-hot 或 LightGBM 原生類別，在固定五折上做配對 DeLong。

**(e) Evidence**
- Encoder lists: `src/preprocessing.py:209-215` (categorical_features: ORGANIZATION_TYPE, OCCUPATION_TYPE, previous_most_recent_product_combination; cohort CODE_GENDER, NAME_EDUCATION_TYPE, NAME_INCOME_TYPE); `:289-292` (`select_dtypes(include=[np.number])`); `:334-345` (ordinal maps: NAME_EDUCATION_TYPE, NAME_YIELD_GROUP).
- Column list of the U1 models (696 columns; no NAME_CONTRACT_TYPE, FLAG_OWN_CAR, FLAG_OWN_REALTY, NAME_FAMILY_STATUS, NAME_HOUSING_TYPE, NAME_TYPE_SUITE, WEEKDAY_APPR_PROCESS_START, *_MODE strings): `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_map.csv`. Raw string column names: header of `data/raw/application_train.csv`.
- Family drops: `fe4_family_importance.csv` (target_encoding 0.005486, categorical_freq_ordinal 0.000428).
- OWN_CAR_AGE missing ≡ FLAG_OWN_CAR = N: `results/findings/m1_missing_mechanism_full/missing_mechanism.csv` (OWN_CAR_AGE 0.999988, top1 FLAG_OWN_CAR).

**(f) Risky follow-ups**
- *"Contract type is not even a feature, yet Q2 discusses the contract shift?"* Correct, and it is consistent: U1 sees contract type only through correlated columns (amounts, annuity ratios). Reweighting to the test contract mix changes AUROC by only −0.0004 (QA_PREP cheat sheet row 10). Do not speculate further.
- *"Why not native categoricals?"* There is no recorded design reason in the repo. The target-encoding pipeline was shared with the distance models, which need numeric inputs. Say that, and do not invent an experiment.

**(g) Speaker:** 黃昱博.

---

## D11. 696 features and about 25,000 defaults: overfitting? Did you do feature selection?

**(a) Question**
- 中文：你們有 696 個特徵，但違約樣本只有大約兩萬五千筆，會不會 overfit？有沒有做特徵選擇？很多欄位高度相關，為什麼不刪掉？
- EN: With 696 features and about 25k positives, how do you control overfitting? Why no feature selection or collinearity cleanup?

**(b) Likelihood: Medium.** Slide 15 shows the feature counts 338 → 518 → 696, and feature selection is on the common-issue leakage list.

**(c) Answer (EN)**
- We tested selection on full data, and every reduced set was worse than all 696 features (0.7851). Top-200 loses 0.0005 (p = 0.042), top-100 0.0015, top-50 0.0038 [0.0030, 0.0046] and top-20 0.0157. Choosing k on an inner split loses 0.0027. Keeping one feature per correlation cluster (τ = 0.8) loses 0.0013. A PILOT collinearity cleanup that dropped 273 columns changed AUROC by −0.0043 (p = 0.07, not significant).
- Overfitting is controlled in the learner: learning rate 0.02, 16 leaves, column subsample 0.2, min_child_samples 70, L2 = 5, and early stopping on an inner 10% holdout, never on the validation fold.
- CV and the hidden test agree (0.79056 vs Kaggle private 0.79078). Any selection is fitted inside the outer-training rows only.

**(d) 口頭回答（約 45 秒）**
> 特徵選擇我們在全資料上測過：留前 200 個特徵少 0.0005，前 50 個少 0.0038，前 20 個少 0.016；在內層切分自動選 k 也少 0.0027；每個相關群只留一個代表少 0.0013。所以在全資料下，完整的 696 個特徵還是最好，只是差距不大。控制 overfitting 主要靠模型本身：學習率 0.02、16 片葉子、每棵樹只抽 20% 欄位、最小葉子樣本 70、L2 正則化，加上在內層 10% holdout 上 early stopping，從不使用驗證折。結果 CV 是 0.7906，Kaggle private 是 0.7908，非常接近，沒有 overfit 的跡象。所有的選擇步驟都只在外層訓練資料上 fit。

**(e) Evidence**
- N2 full: `results/findings/n2_full_pooled/pooled_delong.csv` (top200 −0.000546 p 0.0423; top100 −0.001523; top50 −0.003783 CI −0.004551..−0.003015; top20 −0.015731; k_star_inner −0.002678); `pooled_arms.csv` (lgbm_top696 0.785121).
- C1 full: `results/findings/c1_full_pooled/pooled_delong.csv` (pivot τ 0.8 −0.001321).
- S5 PILOT: `results/smoke/20261205T164312Z_pilot_s5_collinearity/summary.json` (n_removed 273, delta −0.004320, p 0.0716; 20%, fold 1); `report/latex/sections/07_conclusion.tex:227`.
- U1 hyperparameters: slide 21. Positives 24,825: `docs/qa/QA_PREP.md` cheat sheet row 3.
- CV vs private: `tables/kaggle_submissions.csv`.

**(f) Risky follow-ups**
- *"You have duplicated missing flags."* Yes. Some `is_missing_*` columns appear twice, and 13 constant `is_missing_is_missing_*` columns exist (`fe4_family_map.csv`). Rerunning U1 with the duplicates removed gives +0.0001 (p = 0.64), well inside seed spread (`results/runs/20261207T232544Z_predict_kaggle_u1_dedupe/summary.json` parity_vs_r1). Constant columns are never split on by trees.
- *"The pilot said top-50 equals all features."* It did not replicate on full data. Smaller samples have wider CIs, which is why we confirm on full data before claiming anything (`audit/checkpoint_c.md`, N2 bullet).

**(g) Speaker:** 簡駿騏.

---

## D12. Why train on the natural 8.1% distribution, with no oversampling or SMOTE in the final model?

**(a) Question**
- 中文：違約只有 8.1%，你們最終模型為什麼不做任何 resampling 或 SMOTE？從資料的角度，SMOTE 為什麼不適合這份資料？
- EN: With 8.1% defaults, why does the final model use no resampling at all? From a data perspective, why is SMOTE a poor fit here?

**(b) Likelihood: Medium.** C1 is the first challenge (slide 7), and slide 18 says "U1 uses no class weights". The written Q4, Q6 and Q8 already cover the modelling side, so keep this short and point there.

**(c) Answer (EN)**
- Resampling buys almost no ranking and costs calibration. On full data, with default LightGBM, class weighting gives +0.0009 (significant in only 2 of 5 folds) and ROS gives +0.0005 (p = 0.16), but both push ECE to about 0.29. U1 is trained on the natural distribution with stratified folds and keeps ECE 0.0020. The business use (80% approval, profit) needs probabilities that mean what they say.
- Data reasons against SMOTE:
  - SMOTE needs a complete numeric matrix, so missing values must be imputed first.
  - It interpolates between defaulters in a matrix full of binary flags, producing values that never occur in real data. Synthetic rows are perfectly separable from real ones (AUROC 1.000).
  - At 120k training rows SMOTE changes AUROC by −0.0002 (p = 0.73). Full details: QA_PREP Q6.

**(d) 口頭回答（約 40 秒）**
> 重抽樣對排序幾乎沒有幫助，卻會破壞機率校準：全資料上 class weight 只多 0.0009，而且五折裡只有兩折顯著，ROS 多 0.0005、不顯著，但兩者的 ECE 都變成大約 0.29。最終模型用原始 8.1% 的分布、分層五折訓練，ECE 是 0.002，這對 80% 核准率和利潤分析很重要。從資料角度看，SMOTE 需要先補值，而且我們有幾百個 0/1 旗標欄位，內插會產生真實資料不存在的值，合成樣本可以被百分之百分辨出來。在 12 萬筆資料上，SMOTE 對 AUROC 的影響是 −0.0002，不顯著。細節請看 Q6。

**(e) Evidence**
- H2 full: `results/findings/h2_full_pooled/h2_pooled_delong.csv` (class_weight +0.000948, n_folds_sig_pos 2; ros +0.000507, p 0.159); `h2_pooled_arms.csv` (ece10_mean class_weight 0.2939, ros 0.2922, none 0.00255).
- U1 ECE 0.0020: `tables/main_metrics_full.csv` (U1 3-seed bag).
- SMOTE: `results/findings/qa_smote_control/20261214T000000Z/pooled_delong.csv` (smote_itself_at_120k −0.00016, p 0.73); `summary.json` (adversarial_auroc_synthetic_vs_real_pos_3fold 1.000); `docs/qa/qa_smote.md` §2 and §4.

**(f) Risky follow-up**
- *"Then why did the literature papers use SMOTE?"* They used different datasets, so they are methodological references only (slide 27). Our controlled test on this data shows no gain. Hand over to the Q6 speaker (黃昱博) if the questioning goes deeper.

**(g) Speaker:** 李嘉盛 (business framing); hand over to 黃昱博 / 簡駿騏 for Q6 / Q4 detail.

---

## D13. Duplicate and same-borrower rows: is your group check convincing?

**(a) Question**
- 中文：第 40 頁說同一借款人有 588 對，group-aware 折數只差 0.0022、p = 0.15。這個檢定的樣本夠大嗎？你們怎麼找出同一個人的？
- EN: Slide 40: 588 same-borrower pairs, and group-aware folds change AUROC by 0.0022 (p = 0.15). How were the pairs found, and is that test powered?

**(b) Likelihood: Low-Medium.** It is on slide 40, and QA_PREP section D row 8 has a one-liner. This entry prepares the deeper follow-up.

**(c) Answer (EN)**
- There is no customer ID. We matched rows on equal `DAYS_BIRTH`, `DAYS_ID_PUBLISH`, `DAYS_REGISTRATION` and `CODE_GENDER`: an identity match only, with no date derivation. That gives 588 pairs (1,176 rows, 0.38%). Their labels agree 95.9% of the time vs 83.6% expected by chance, so they are likely the same person. 457 pairs are split across our folds, and 1 test row matches a training key. There are no exact duplicate rows.
- **The group-aware check is underpowered.** The 20% PILOT sample contains only 21 duplicate pairs (42 rows), 14 of them split. The 0.0022 difference therefore mostly reflects re-drawing the folds, not the duplicates. The honest statement: the duplicates are too few (0.38% of rows) to matter, and the pilot found no significant effect. We did not run group-aware folds on full data.

**(d) 口頭回答（約 45 秒）**
> 資料沒有客戶 ID，所以我們用出生日、證件發行日、戶籍登記日和性別完全相同來配對，只做相等比對，沒有換算日期。找到 588 對，共 1,176 筆，佔 0.38%；這些配對的標籤一致率是 95.9%，偶然只會有 83.6%，所以很可能是同一個人。其中 457 對被分到不同折。老實說，0.0022、p 值 0.15 那個 group-aware 檢定是 20% 的 pilot，樣本裡只有 21 對重複，所以檢定力不足，這個差距主要是重新切折造成的。比較正確的結論是：重複的比例只有 0.38%，太少，不太可能影響結果。我們沒有在全資料上跑 group-aware 交叉驗證。

**(e) Evidence**
- `results/smoke/20261205T054910Z_pilot_f1_same_borrower/summary.json`:
  - part_a_full_train.main: dup_groups 588, dup_rows 1176, dup_row_share 0.00382, pair_label_agreement 0.9592, chance_agreement_dup_rate 0.8360, groups_split_across_folds 457, test_rows_with_train_key 1;
  - part_b_sample20_cv.info: sample_dup_groups_main_key 21, sample_dup_rows_main_key 42, sample_groups_split_official 14;
  - delong_official_minus_group: delta 0.002155, p 0.1506.
- No duplicate rows: `results/findings/c6_data_quality_full/summary.json` (duplicates 0).

**(f) Risky follow-up**
- *"A looser key finds more pairs."* The loose key matches 4.0% of rows, but label agreement is close to chance (0.887 vs 0.875), so most of those are not the same person (`summary.json` part_a_full_train.loose).

**(g) Speaker:** 簡駿騏.

---

## D14. Implicit interest-rate features: what are they, and did they help?

**(a) Question**
- 中文：你們的「隱含利率」特徵是怎麼算的？申請表沒有貸款期數，這樣算合理嗎？它單獨有貢獻嗎？
- EN: How is the implicit interest rate computed without a loan term, is it meaningful, and does it add anything by itself?

**(b) Likelihood: Low.** It appears only in the report and in the methods text; a TA reading the report may pick it.

**(c) Answer (EN)**
- The current application has no term, so we compute an annualised growth proxy, r_n = (n · annuity / credit)^(12/n) − 1, for n = 6, 12, …, 60 months, plus its min and max over n. For previous applications, where the term `CNT_PAYMENT` exists, we compute an effective rate directly. Both are descriptive proxies, not contractual APRs.
- **Not tested in isolation.** The 22 columns entered together with the six-table aggregates in E1. They sit in the "application ratios and transforms" family, which costs 0.0209 when permuted jointly, but that family has 53 columns. A related ratio, `downpayment_gap`, is in the SHAP top-10 of all 15 U1 models.
- The 22 columns are highly collinear. We handled that with shrinkage in the LDA stage, and in a PILOT dropped collinear columns without a significant loss.

**(d) 口頭回答（約 40 秒）**
> 這次申請的資料沒有期數，所以我們假設期數 n 從 6 到 60 個月，算 (n × 年金 ÷ 貸款額) 的 12/n 次方減 1，當作年化的隱含利率，再取各期數的最小和最大值；前次申請有期數，就直接算有效利率。這是描述性的代理變數，不是實際合約利率。老實說，我們沒有單獨測它的貢獻：它跟六張表的聚合一起放在 E1，而它所屬的「申請比率」家族整體打亂會掉 0.021，但那個家族有 53 個欄位。同家族的頭期款缺口 downpayment_gap 在 15 個模型裡都排進 SHAP 前十。要單獨評估，就是在固定五折上做單一家族的 ablation。

**(e) Evidence**
- Formula and range: `src/data_loader.py:516-528`; previous effective rate `:161-163`; `report/latex/sections/04_methods.tex:126-136`.
- `CNT_PAYMENT` read only from previous_application: `src/data_loader.py:436-438`.
- Bundled in E1: `src/ablation_experiments.py:29-30, 430-434`.
- 22 columns in app_derived (53 columns): `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_map.csv`, `fe4_family_sizes.csv`; drop 0.020872: `fe4_family_importance.csv`.
- downpayment_gap always in top-10: `results/findings/fe6_shap_stability_full/20261206T015106Z/summary.json` (headline.always_top10).
- Collinearity: `src/ablation_experiments.py:413` (shrinkage note); `report/latex/sections/06_results.tex:593` (S5 mentions the implicit-interest pair); S5 PILOT as in D11.

**(f) Risky follow-up**
- *"(n · annuity / credit)^(12/n) − 1 is not an amortisation rate."* Agree. It is a bound-style proxy for total repayment growth, labelled descriptive in the code comment (`src/data_loader.py:517-518`). Solving the annuity equation per row would need the unknown term.

**(g) Speaker:** 黃昱博.

---

## Lines to avoid in the room (data lens)

- Do not say "all features were encoded" (D10), "E2 is clearly significant" (D2), "the applicants are Czech" (D1) or "we checked every table for look-ahead" (D8).
- Say **PILOT** for M2, N1-pilot, S2, S5, the shuffled-label sanity check, the H1 seed SD and the F1 group-aware check.
