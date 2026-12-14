# CLAIMS_EVIDENCE — every claim in the LaTeX draft mapped to its source

How this was built (2026-12-05, commit `9e3336b`):
- **Claims extracted:** every numeric claim, status tag, commit claim and factual claim in `report/latex/sections/*.tex` and `appendix/progress_log.tex`, taken from the text and its `% SRC` comments.
- **Checked against:**
  - the primary file: `results/*.csv`/`.json`, `results/smoke/.../*.csv`, `tables/*.csv`, `git show`, `src/` code;
  - the cited audit document, where that is the only source;
  - the raw CSV header, for the column counts.
- **Location** is `file:line` in `report/latex/`. The `\resultpending` placeholders are not claims and are listed only in REPORT_FRAMEWORK.md.

Verified legend:
- **Y**: the value matches the cited source and, where one exists, the primary file.
- **Y\***: it matches the cited source, but that source is secondary or user-reported. The note says which.
- **N-stale**: true when written, contradicted by a later commit. Rewrite.
- **N-wrong**: does not match the primary file. Rewrite or remove.
- **N-unchecked**: not verified in this pass. Treat as unverified: rewrite as "expected" or verify before submission.

Pre-audit and diagnostic numbers are verified as values. They may only appear with their "pre-audit" / "diagnostic" label, and every row below keeps that label.

---

## Action list (unverified or stale claims)

| ID | Location | Problem | Required fix |
|---|---|---|---|
| C1-12 | 01_feedback.tex:125-128 | R6 is tagged `\planned{}` and says "cross-fitting code exists uncommitted" | Committed: 2ec38a0, 478757c, 23ab5e2. Change the tag to `\implemented{}` and fill before/after from those commit messages. |
| C3-08 | 03_problem_setting.tex:64-68 | IPO stacker box "Phase 2, in progress" (dashed) | Code committed (478757c, 23ab5e2) but not evaluated. Relabel the box "implemented, not yet evaluated". |
| C5-14 | 05_experimental_setting.tex:161 | "in-sample stacking and calibration defects … are being fixed in Phase 2" | Fixes committed (2ec38a0, 478757c, 23ab5e2). |
| C6-02 | 06_results.tex:43 | "ablation runner … is being corrected in Phase 2" | **Resolved 2026-12-05:** the sentence was removed and the subsection now reports the official full-data run R4 (`results/runs/20261205T065127Z_ablation_e0_e9/`). See CR-01…CR-07. |
| C6-30 | 06_results.tex:207 | "full cross-fitting of the stackers is part of the Phase 2 work still in progress" | Committed in 478757c / 23ab5e2. |
| C7-04 | 07_conclusion.tex:38, 66 | Table row "In progress (uncommitted)"; D3 "not yet reviewed or committed" | Committed in 2ec38a0, 478757c, 23ab5e2. Add the hashes. |
| C7-05 | 07_conclusion.tex:57 | "11 internal … columns, between 172 and 197,769 rows per column" | `results/external_validity.csv`: `ext_source_nan_count` has `zero_filled_rows = 0` (flag OK). The rule touched 11 columns by name, but only 10 had NaN values replaced, 172–197,769 rows each. The cited `reports/external_data_audit.md` §1.4 line 250 has the same inaccuracy. |
| C7-06 | 07_conclusion.tex:58 | "it lowered the best univariate AUROC from 0.7230 to 0.5444" | Values Y, but the causal wording contradicts 06_results.tex:133 ("different populations … distortion rather than a measured loss"). Use the 06 wording. |
| CA-05 | progress_log.tex:57-58, 63, 113-116, 127, 148 | "uncommitted", "G0–G3", `build_kaggle_tables.py` "(uncommitted)" | Committed: 2ec38a0, 478757c, 23ab5e2. `scripts/build_kaggle_tables.py` is tracked (added in 478757c). Stages are G1–G3. Commits 203e2b1, 4ebe4e0, 86358b0 and 9e3336b are missing from the log. |
| CA-03 | progress_log.tex:46-53 | Checkpoint B decisions "not yet in a repo file" | `audit/STATUS.md` now records the option (c) decision (P0-02 line). P0 approval is implied by the ticks, but STATUS still says Phase 1 "awaiting approval". The `\todo` remains valid. |
| C4-45 | 04_methods.tex:536-537 | Kaggle scores cite `docs/CLAUDE_CODE_FINAL_PLAN.md` §1.2 | Values match plan line 67, but the canonical source is `tables/kaggle_submissions.csv`. Change the SRC. |
| C2-03 / C3-05 | 02:32, 03:145 | test count 48,744 cites `reports/external_data_audit.md` | Y\*. Also asserted by `src/data_loader.py:369` (`expected_rows = … 48_744`). Optionally cite that. |
| C6-23 | 06_results.tex:282 | `\todo` "Confirm the PCA panel description" | Checked against `report/latex/figures/fig_geometry_pca_lda.png` on 2026-12-05: the panels are PCA scatter, LR AUROC vs leading PCs with the LDA dashed line, and the LDA histogram. The caption is correct and the todo can be closed. |
| C6-34 | 06_results.tex:350 (Insight 1) | "external macro data can serve at most as a scenario overlay" | An interpretation, not a measured result. Fine as wording, but it depends on Track A. Keep it hedged. |
| dup | 03 `tab:problem-tables` vs 05 `tab:datasets`; 04 `tab:methods-legacy-external` vs 06 `tab:res-ext-validity`; three uses of `fig_geometry_knn_components.png`, two of `fig_geometry_pca_lda.png` | Duplicated evidence | Keep one copy and cross-reference the others. |

No claim was found that contradicts a primary results file in its **value**. C7-05 is a count or range wording error, and C7-06 is causal wording.

---

## Section 1 — `01_feedback.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C1-01 | 85 | Dual-Manifold pre-audit private LB 0.55194 | tables/kaggle_submissions.csv | same file, row Dual-Manifold, pre-audit | Y\* | user-reported; files not retained (csv `source`) |
| C1-02 | 86 | Hybrid-based "calibrated hybrid ensemble" private LB 0.50912; rank/Ridge blend, not the plain Hybrid | same | same file + `notes` | Y\* | the blend identity is an inference, "NOT confirmed by the user" (csv notes) |
| C1-03 | 87 | LightGBM pre-audit private 0.76712 | same | same | Y\* | user-reported |
| C1-04 | 88 | Blend weight chosen on test-prediction statistics (P0-03-16, R3.2-5) | audit | audit/01_audit_report.md P0-03-16 row; audit/00_repo_map.md §4(a) | Y | pre-audit code |
| C1-05 | 89-90 | Before: RobustScaler after imputation. After: ObservedRobustScaler (observed median/IQR, std fallback, clip) | audit §1; src/preprocessing.py | `git show c6c1e98` message; src/preprocessing.py:525-526, 651-652 | Y | |
| C1-06 | 94-97 | R2: log-sum-exp similarity; StandardScaler + balanced LR in isotonic CalibratedClassifierCV | — | `git show 2c04cfd`; src/prototype_model.py:37 | Y | |
| C1-07 | 102 | Zero-fill hit 11 internal `ext_source_*` columns, up to 197,769 missing rows each | audit §1 finding 2 | results/external_validity.csv (11 `collateral` rows; max zero_filled_rows 197,769) | Y | "up to" is correct; see C7-05 for nan_count = 0 |
| C1-08 | 105 | Regression test fails on old, passes on new | — | `git show b9f1e10` ("5 failed", passes now); tests/test_external_zero_fill.py tracked | Y | |
| C1-09 | 109-113 | One stratified 5-fold split, shuffle, seed 42, SHA-256, folds.csv | src/folds.py | src/folds.py:23-25,47; commit 9ea4277 contains src/folds.py | Y | commit message is "update"; content checked with `git show --stat` |
| C1-10 | 120-121 | Threshold from inner stratified 20% holdout; Gini, AUROC, PR-AUC, Brier, KS, ECE reported | src/run_experiments.py | run_experiments.py:125,145 (`holdout=0.2`); `git show 058a546` | Y | |
| C1-11 | 126 | Audit found no target leakage in the main CV path; defects in E9 stacker, Kaggle ridge/blend, calibrators, OC-SVM | audit §1 finding 3 | audit/01_audit_report.md §1.3, §2 | Y | |
| C1-12 | 125-128 | R6 `\planned{}`, "uncommitted" | — | `git log`: 2ec38a0, 478757c, 23ab5e2 | **N-stale** | see action list |

## Section 2 — `02_introduction.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C2-01 | 26 | 307,511 labelled applicants | eda_summary_stats.csv | results/eda/eda_summary_stats.csv `application_train,rows` | Y | raw-file count; pre-audit file, but a raw statistic |
| C2-02 | 27 | 8.07% defaulted | same | `target_default_rate` 0.080729 | Y | |
| C2-03 | 31 | bureau_balance 27,299,925 rows | same | same | Y | |
| C2-04 | 32 | test 48,744 applicants | reports/external_data_audit.md §1.2 | line 44 of that file; src/data_loader.py:369 | Y\* | |
| C2-05 | 53-55 | Pre-audit LB 0.76712 / 0.55194 / 0.50912 | tables/kaggle_submissions.csv | same | Y\* | user-reported, labelled pre-audit |
| C2-06 | 57-59 | Collapse traced to a scaling defect, not mismatch or leakage | — | audit/00_repo_map.md §1, §4 | Y | |
| C2-07 | 66 | All three World Bank features constant, AUROC 0.500 | results/external_validity.csv | flag CONSTANT, auroc_max 0.5 (3 rows) | Y | |
| C2-08 | 68 | ILOSTAT index AUROC 0.519 vs 0.575 | audit/external_data_validity.md §4 | external_validity.csv `auroc_max` 0.519038, `base_auroc_max` 0.574678 | Y | |
| C2-09 | 81, 101 | 91.93% / 8.07% | audit R3.3-1 | audit row R3.3-1; eda rate 0.080729 | Y | |
| C2-10 | 102 | 24,825 defaulters among 307,511 | audit R3.2-1 | audit row R3.2-1 ("307,511 rows, 24,825 positive") | Y\* | auditor's pandas computation; consistent with 0.080729 × 307,511 |
| C2-11 | 104 | Predicting "no default" for all gives 91.93% accuracy | audit R3.3-1 | arithmetic from C2-09 | Y | |
| C2-12 | 107-108 | Diagnostic: 20% sample, fold 1, 40 features, 15 neighbours | class_geometry_meta.json | args `sample_frac=0.2, fold=1, top_k=40, knn=15` | Y | diagnostic |
| C2-13 | 109 | Defaulter share around validation defaulters 0.141 | class_geometry_summary.csv | `E_knn,mean_default_share_around_defaulters` 0.14076 | Y | diagnostic |
| C2-14 | 110 | Training base rate 0.081 | same | `data,default_rate_train` 0.08057 | Y | diagnostic |
| C2-15 | 112 | HDBSCAN: no defaulter cluster, noise 1.0 | same | `F_hdbscan` 0 / 1.0 | Y | |
| C2-16 | 113 | Non-default sample noise 0.988 | same | 0.98763 | Y | |
| C2-17 | 121-122 | previous_application 1,670,214; bureau_balance 27,299,925 | eda_summary_stats.csv | same | Y | |
| C2-18 | 126-127 | Cash 90.48% train, 99.10% test | audit §1 item 6 | audit §1 item 6, row R3.3-6 | Y\* | auditor computation; to be reproduced by the U2 / shift-EDA script |
| C2-19 | 132-133 | EXT_SOURCE_1 missing 56.4%; thin-file 12.0% | audit R3.3-6 | row R3.3-6 | Y\* | as above |
| C2-20 | 134 | OCCUPATION_TYPE missing 31.35% | external_data_audit.md §1.2 | line 48 ("train 31.35%"); external_validity_env.json `occupation_missing_share` 0.31346 | Y | |
| C2-21 | 136 | EMERGENCYSTATE_MODE missing 54.4% (y=1) vs 46.8% (y=0) | eda_missingness_gaps.csv | row: missing_y1 0.54373, missing_y0 0.46786 | Y | pre-audit EDA file, raw-data statistic, labelled |
| C2-22 | 149-150 | Figure: 20% sample, fold 1, 40 features, k = 15 | meta json | same | Y | |
| C2-23 | 153 | Mutual 10-NN graph on training defaulters | summary.csv note | note "mutual 10-NN graph on 3960 train defaulters" | Y | |
| C2-24 | 155-156 | 51.8 components per 1,000 vs null 58.5 (sd 1.5) | summary.csv | 51.768 / 58.485, sd 1.5452 | Y | |
| C2-25 | 171-185 | Challenge map status tags (`\implemented{}` / `\planned{}`) | — | `git log`, audit/STATUS.md | Y | behavioural clustering and shift handling planned; correct on 2026-12-05 (U2 pilot running, not evaluated) |
| C2-26 | 205-209 | 5% fold; 58 of 696 features p99 \|x\| > 10; 74–80% similarities exactly 0 | audit/00_repo_map.md §1 item 2 | same | Y | diagnostic, pre-fix |
| C2-27 | 211-213 | Prototype models were near random inside CV, so the LB matched validation | 00_repo_map §1 item 1 | Dual 0.503 / Hybrid 0.560 (current code), §6: 0.504 / 0.562 | Y | |
| C2-28 | 214-215 | Fixes committed (scaling; similarities and stackers) | — | c6c1e98, 2c04cfd | Y | |
| C2-29 | 219 | None of 10 legacy features adds univariate signal | external_data_validity.md §1 | line 9 | Y | |
| C2-30 | 222 | net_disposable Spearman 1.000 with income − annuity | external_validity.csv | 0.9999999999999999 | Y | |
| C2-31 | 223 | Zero-fill overwrote up to 197,769 values | same | `ext_source_1_3_product` zero_filled_rows 197769 | Y | |
| C2-32 | 225 | V2 tagged `\evaluated{}` | — | full-data validity audit exists | Y | |
| C2-33 | 229-234 | Leakage audit: fold-fitted steps outer-train only; nt_mean_500 inner OOF self-excluding; defects in 2nd-level models | audit §2 | P0-03-1…22 | Y | |
| C2-34 | 234 | "cross-fitting these steps is part of the ongoing Phase 2 fixes" | — | committed 2ec38a0, 478757c, 23ab5e2 | **N-stale** | reword as "committed, not yet run on full data" |
| C2-35 | 238-242 | Protocol: folds.csv, Gini, exact KS, inner-holdout threshold metrics | — | src/folds.py, src/metrics.py:34,71 (`ks_exact`), run_experiments.py:125 | Y | |
| C2-36 | 262 | Five literature baselines | reproduce_papers.py docstring | line 1 "five papers"; 9 method entries (lines 69-79) | Y | |
| C2-37 | 265 | Top-10 range 0.80354–0.80570 | tables/kaggle_top10_private_lb.csv | rank 10 / rank 1 | Y\* | user-confirmed 2026-12-03 |

## Section 3 — `03_problem_setting.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C3-01 | 54 | stratified 5-fold | config.yaml n_splits | config.yaml:2; src/folds.py:23 | Y | |
| C3-02 | 116, 218 | 8.07% default rate | eda_summary_stats.csv | 0.080729 | Y | |
| C3-03 | 129-131 | TARGET definition; DAYS_* offsets, no calendar date or country field | Kaggle | reports/external_data_audit.md §1.4 | Y | |
| C3-04 | 144, 146-151 | Row counts for application_train and the 6 relational tables | eda_summary_stats.csv | all 7 rows match | Y | |
| C3-05 | 145 | application_test 48,744 | external_data_audit.md | line 44; data_loader.py:369 | Y\* | |
| C3-06 | 156-157 | 24,825 of 307,511; 91.93 / 8.07 | audit | R3.2-1, R3.3-1 | Y\* | |
| C3-07 | 158 | 122 columns (train), 121 (test) | plan §0 | **raw CSV headers read on 2026-12-05: 122 / 121** | Y | primary check done; cite data/raw |
| C3-08 | 64-68 | Stacker box dashed, "Phase 2, in progress" | audit/STATUS.md | 478757c, 23ab5e2 | **N-stale** | |
| C3-09 | 166, 264 | n = 307,511 | eda | same | Y | |
| C3-10 | 210-212 | Post-fix protocol never uses test for fit, selection or threshold; pre-audit blend violated this | P0-03-16 | `git show 478757c` ("Removed the blend weight chosen from test predictions") | Y | |
| C3-11 | 237-247 | Metric definitions implemented in src/metrics.py | — | metrics.py: ks_exact:34, ECE:43, delong:162 | Y | AUROC tie handling not separately checked |
| C3-12 | 255 | Inner 20% holdout | run_experiments.py | :125, :145 | Y | |
| C3-13 | 257 | Youden rule available | — | metrics.py:80,94 | Y | |
| C3-14 | 267-268 | Legacy grid KS 101 points; ECE 10 bins | metrics.py | :24, :43 | Y | |
| C3-15 | 275 | DeLong reports Δ, 95% CI, two-sided p | metrics.py delong_test(alpha=0.05) | :162 signature | Y | return fields not inspected line by line |
| C3-16 | 281 | Top-10 0.80354–0.80570 | kaggle_top10 csv | same | Y\* | |
| C3-17 | 282-283 | LB never used for selection | — | user decision; 478757c | Y | process claim |

## Section 4 — `04_methods.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C4-01 | 26 | 307,511 applicants, default rate 0.0807 | external_data_audit.md §1.2 | line 44; eda csv | Y | |
| C4-02 | 27 | ~91.9% / 8.1% | plan §0 | plan line 14; eda | Y | |
| C4-03 | 28 | 48,744 test | external_data_audit.md | line 44 | Y\* | |
| C4-04 | 37-39 | OCCUPATION missing 31.35%; 55,357 of 96,391 are pensioners; missing default rate 0.0651 | external_data_audit.md §1.4 | lines 52, 95, 255, 260; env json 0.06513 | Y | |
| C4-05 | 40-41 | DAYS_EMPLOYED sentinel in 55,374 rows; loader turns it into a flag + NaN | external_data_audit.md; data_loader.py | line 95; src/data_loader.py:373-375 | Y | |
| C4-06 | 42 | EXT_SOURCE_1 missing 56.4% train vs 42.1% test | audit §1 item 6 | same | Y\* | |
| C4-07 | 49-51 | Cash/Revolving 90.48/9.52 vs 99.10/0.90; credit-to-income KS 0.131 | audit §1 item 6 | same; R3.3-6 | Y\* | |
| C4-08 | 52 | U2 `\planned{}` | — | pilot dir exists, no result | Y | becomes stale when the U2 pilot reports |
| C4-09 | 57-58 | 20% sample, fold 1, top 40; 49,152 train / 12,350 valid | meta json; summary.csv | n_train 49152, n_valid 12350 | Y | diagnostic |
| C4-10 | 62 | LDA AUROC 0.752, Fisher ratio 0.438 | summary.csv | 0.75191, 0.43819 | Y | |
| C4-11 | 64-65 | IsolationForest AUROC 0.616; top decile 0.154 vs base 0.0814 | summary.csv | 0.61605; 0.15385; note "base 0.0814" | Y | |
| C4-12 | 66-67 | kNN share 0.141 / 0.067, lift 1.75 | summary.csv | 0.14076 / 0.06722 / 1.7472 | Y | |
| C4-13 | 68-69 | 51.8 vs 58.5 components per 1,000 | summary.csv | same | Y | |
| C4-14 | 83, 96-97 | Figure captions (20%, fold 1, 40 features, 15 neighbours, mutual 10-NN) | meta / summary | same; images viewed | Y | |
| C4-15 | 111-122 | Recency windows (bureau 6/12 months; previous last 1/3/5 and 60/90/180/365 days; installments 60–1000 days, last 2/3/5, exponential one-year decay; POS/card windows) | src/data_loader.py line refs | **N-unchecked** | N-unchecked | line references cited but not re-read in this pass |
| C4-16 | 128-130 | Implicit interest rate formula, n ∈ {6,…,60} | data_loader.py:515-528 | data_loader.py:516-529 (re-read 2026-12-05): growth=N·annuity/credit, rate=growth^(12/N)−1, N in range(6,61,6) i.e. {6,12,…,60} step 6; plus min/max over N | Y (check report wording says step 6, not every integer) | the feature names `implicit_interest_rate_{12,18,24,30}m`, `_max_60m` in class_geometry_meta.json are consistent |
| C4-17 | 140 | StratifiedKFold(5, shuffle, 42) | src/folds.py | :23-24, :47 | Y | |
| C4-18 | 141-143 | folds.csv with SHA-256; sampled runs join on SK_ID_CURR | src/folds.py | folds_sha256 in run_meta.json; folds.py docstring per 05:157 | Y | |
| C4-19 | 157, 161 | TE smoothing α = 20; inner 5-fold | preprocessing.py | :201 (`n_splits=5, smoothing=20.0`), :340-341 | Y | |
| C4-20 | 164-167 | neighbors_target_mean_500: 500 neighbours, inner 3-fold | preprocessing.py | :19, :348 | Y | |
| C4-21 | 169-174 | OOF EXT_SOURCE LightGBM regressors, inner OOF | audit P0-03-9 | audit row P0-03-9 | Y\* | |
| C4-22 | 176-177 | Leakage audit: no target leakage (P0-03-6, -8, -9) | audit | §2 | Y | |
| C4-23 | 184 | Winsorisation at 1st / 99th percentiles | config.yaml | :31 `[0.01, 0.99]` | Y | |
| C4-24 | 188-194 | clip ±10; IQR > 1e-12, else σ > 1e-12, else 1 | preprocessing.py | :525-526, :540, :651-652 | Y | |
| C4-25 | 200-202 | NaN → 0 after scaling; mask returned; EXT_SOURCE keep native scale | — | `git show c6c1e98` | Y | |
| C4-26 | 205-206 | MI on ≤ 50,000 rows; 40-tree LightGBM ranker | preprocessing.py | :588-589, :600 | Y | "class-balanced" not checked |
| C4-27 | 210-211 | Weights mean 1, capped at 5, renormalised | preprocessing.py | :540 (`weight_cap=5.0`), :634-644 | Y | |
| C4-28 | 236 | 4 of 10 external columns row-constant | external_validity.csv | 4 CONSTANT flags | Y | |
| C4-29 | 237-238 | CPI mean 4.744, std 12.400, pooled 2010–2018 | external_validity.csv | mean 4.7444 / 12.4005; time_alignment "2010-2018" | Y | |
| C4-30 | 239-240 | ILOSTAT 3 values; AUROC_max 0.519 vs 0.575 | csv | n_unique 3; 0.519038 / 0.574678 | Y | |
| C4-31 | 241 | Wage medians pool 10 countries in 9 currencies | external_data_validity.md §3 | lines 37, 112 | Y\* | audit doc only; not recomputed |
| C4-32 | 242-243 | net_disposable monotone in income − annuity, Spearman 1.000 | csv | flag MONOTONE_TRANSFORM_OF_INTERNAL; 0.99999… | Y | |
| C4-33 | 245-247 | 11 internal columns; up to 197,769 rows; fixed in b9f1e10 | csv; md §4.1 | csv; git | Y | |
| C4-34 | 249-251 | Pre-audit external configurations differ by ≤ 0.0004, attributed to colsample | external_data_validity.md §6 | md lines 15, 97-104; env json AUROCs 0.772654–0.773007 | Y | pre-audit, labelled |
| C4-35 | 252-253 | Constant columns still present in all stages | — | **N-unchecked** | N-unchecked | verify in src/ablation_experiments.py / external_data.py |
| C4-36 | 266-275 | Table `tab:methods-legacy-external`: all 10 rows (unique, flag, AUROC_max, Δ) | csv | all values match (Δ −0.056, −0.001, 0.000, −0.046, −0.004; unique 3,406 / 59,861 / 305,187 / 122,141) | Y | `ext_source_mean_x_occ_wage_ratio` flag "--", but csv flag is NAN_FILLED_WITH_0(172). Minor. |
| C4-37 | 287-289 | REGION_POPULATION_RELATIVE has 81 values, no code; REGION_RATING_CLIENT has 3 levels | external_data_audit.md | lines 266-267 | Y | |
| C4-38 | 290-291 | Occupation: 18 categories + missing, at most 19 values | md §1.4 | lines 254, 262 | Y | |
| C4-39 | 296-299 | ISCO-08 / SOC draft mapping tables exist | — | `data/external/occupation_mapping/mappings/home_credit_to_{isco08,soc}.csv` (commit 9ea4277) | Y | |
| C4-40 | 299-304 | Czech ILOSTAT / BLS OEWS joins, income-plausibility ratio `\planned{}` | — | Track A running | Y | update after Track A |
| C4-41 | 308-313 | Czech macro 2014–2018 downloaded from FRED, ECB MIR, CZSO, World Bank into data/external/macro_cze/raw/; manifest not on disk | md §1.4; directory | `ls data/external/macro_cze/raw` (6 fred_, 5 ecb_MIR_, czso_010022_*, 2 worldbank_CZE_ files); `macro_cze/metadata/` empty | Y | the 2014–2018 window is per md only (N-unchecked against file contents) |
| C4-42 | 348 | γ = 1, ρ_min = 0.1 | config.yaml | :20, :26 | Y | |
| C4-43 | 358 | 8.1% minority | plan §0 | same | Y | |
| C4-44 | 372-376 | Calibrator cross-fitted, inner 3-fold; commit 2ec38a0; not run on full data | prototype_model.py | :117 (`calibration_cv=3`); `git show 2ec38a0` | Y | |
| C4-45 | 536-537 | Pre-audit LB 0.55194 / 0.50912 / 0.76712 | plan §1.2 | plan line 67; tables/kaggle_submissions.csv | Y\* | switch SRC to tables/kaggle_submissions.csv |
| C4-46 | 400 | Candidate pool default 128 | config.yaml | :25 `max_candidates: 128` | Y | |
| C4-47 | 405 | Up to two swap passes | prototype_model.py | :632 `range(2)` | Y | |
| C4-48 | 409 | Top-3 mean distance | prototype_model.py | :692 `min(3, …)` | Y | |
| C4-49 | 413-419 | E5 uses greedy FLMedianKMedoids: squared overlap-L2, random first medoid, pool max(256, 20M), no swap; M = 12, λ = 0.30 | prototype_model.py; config | prototype_model.py:937-955; config.yaml:66-67 | Y | |
| C4-50 | 432-433 | Radius = 90th percentile; top_m = 5 | prototype_model.py | :333, :832/846 | Y | |
| C4-51 | 436 | Stacker on inner 3-fold OOF | prototype_model.py | :815 `min(3, …)` | Y | |
| C4-52 | 447, 450 | Hybrid inner folds 2; retain 50% of non-defaulters | traditional_models.py | :70 `n_splits=2`; :123 `retain=0.5` | Y | |
| C4-53 | 458-459 | Calibrated stacker: StandardScaler + LR in isotonic CalibratedClassifierCV, StratifiedKFold(3) | prototype_model.py | :37; `git show 2c04cfd` | Y | |
| C4-54 | 473-477 | Parity test: 1e-6 for LightGBM, atol 1e-4 for the prototype route; not run on full data | tests/test_inference_parity.py | :78-79, :106 | Y | |
| C4-55 | 486 | Inner 3-fold cross-fitting for derived blocks | config.yaml ablation.n_inner | :61 | Y | |
| C4-56 | 491-492 | Rewritten runner committed in 23ab5e2, not run on full data | — | git; only a smoke run dir exists | Y | |
| C4-57 | 524 | IsolationForest 100 trees, ≤ 30,000 rows | config.yaml | :76, :78 | Y | |
| C4-58 | 544-555 | P0-01 chain (IQR 0, scale 1; p99 9.9e5; 58/696; weights to 78; distance median ~370 / max 6.7e4; underflow; coefficients [0,0], AUROC 0.500; hybrid std 2.5e3–1.7e4, raw AUROC 0.569) | 00_repo_map.md §1 item 2, §4(c) | same | Y | diagnostic, pre-fix |
| C4-59 | 565-572 | `tab:methods-p001`: all 18 cells | 00_repo_map.md §4(c) | table matches exactly | Y | |
| C4-60 | 578-581 | Fixes c6c1e98 and 2c04cfd `\implemented{}` | git | same | Y | |
| C4-61 | 600-620 | Module status table | git, STATUS | consistent on 2026-12-05 | Y | re-check at the freeze |
| C4-62 | 624-625 | No module is `\evaluated{}` for predictive performance yet | — | no official results_master.csv | Y | |

## Section 5 — `05_experimental_setting.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C5-01 | 19 | Completed 2018 Kaggle competition | bib | plan §0 | Y\* | |
| C5-02 | 22 | Default rate 0.0807; 91.9 / 8.1 | eda; plan | same | Y | |
| C5-03 | 35-42 | Row counts of the 7 tables | eda; plan | same | Y | |
| C5-04 | 50-52 | Legacy sources A (FP.CPI.TOTL.ZG), B ILOSTAT, C OECD | — | external_validity.csv `source`; env json `external_files` | Y | |
| C5-05 | 73 | 307,511 kept, no row dropped | eda; audit R3.1-2 | eda count; data_loader.py:368-371 asserts the full count | Y | |
| C5-06 | 74 | Interpretable features, no PCA-only block | audit R3.1-2 | same | Y\* | |
| C5-07 | 87 | LR (Top-20/40/80), LGBM, XGB, Cat, kNN implemented | — | audit R2-9 (tiers [None,20,40,80]) | Y\* | |
| C5-08 | 92 | 9 model configurations | reproduce_papers.py | :69-79 (9 entries) | Y | |
| C5-09 | 95 | README: "method-level approximations …" (R3.5-2) | audit | row R3.5-2 | Y\* | README is being changed by the Engineering track; re-check the quote |
| C5-10 | 108 | RU-BMA 3 seeds | reproduce_papers.py | :120 `(seed, seed+17, seed+37)` | Y | |
| C5-11 | 109 | kNN k = 51, distance-weighted | reproduce_papers.py | :138 | Y | |
| C5-12 | 128-144 | Top-10 values, confirmed by the team on 2026-12-03 | kaggle_top10 csv | all 10 match; `source` field | Y\* | |
| C5-13 | 156-157 | Fold default-rate tolerance 0.002; sampled runs join on SK_ID_CURR | src/folds.py | :25 | Y | |
| C5-14 | 161 | "defects … are being fixed in Phase 2" | — | 2ec38a0, 478757c, 23ab5e2 | **N-stale** | |
| C5-15 | 165 | Inner 20% holdout, F1 rule | run_experiments.py | :125 | Y | |
| C5-16 | 169 | DeLong via src/metrics.py:delong_test | metrics.py | :162 | Y | |
| C5-17 | 179 | Seeds fixed to 42; every run writes run_meta.json | — | run_meta.json `seed: 42`; 438a860 | Y | "every run" is per the commit message, not audited per script |
| C5-18 | 191-198 | `tab:env`: CPU, 12/20 cores, 39.65 GB, Windows 11 10.0.26300, Python 3.14.0, numpy 2.5.5 / pandas 2.3.3 / scipy 1.18.1, sklearn 1.9.1, LGBM 4.7.0 / XGB 3.4.1 / Cat 1.2.10, seed 42 | run_meta.json | all match | Y | |

## Section 6 — `06_results.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C6-01 | 14-17 | Three pre-audit defects invalidate the numbers; two analyses have valid evidence | — | audit §1 | Y | |
| C6-02 | 43 | Ablation runner "being corrected in Phase 2" | — | 23ab5e2 | **N-stale** | |
| C6-03 | 90, 95 | Validity audit on 307,511 rows; MI on a 100,000-row stratified subsample | external_validity_env.json | `n_rows` 307511; `mi_method` | Y | |
| C6-04 | 103-112 | `tab:res-ext-validity`: 10 rows (distinct, flag, AUROC_max, base) | csv | all values match (e.g. 0.518 / 0.519, 0.520 / 0.520, 0.598 / 0.644, 0.515 / 0.519) | Y | |
| C6-05 | 119 | Scalars: CPI mean 4.7444, volatility 12.4005, stress 17.1449, OECD 55,834.83; MI 0, AUROC 0.500 | env json | `scalar_values`; csv mi_target 0.0 | Y | |
| C6-06 | 121 | B: 3 values, 0.519 vs 0.575 | csv | same | Y | |
| C6-07 | 122 | Bucket default rates: medium 10.31%, low 8.22%, high 6.12% | env json | 0.10311 / 0.08220 / 0.06118 | Y | |
| C6-08 | 123 | Missing occupation 31.3%, default 6.51% | env json | 0.31346 / 0.06513 | Y | |
| C6-09 | 124 | Spearman 1.000 | csv | same | Y | |
| C6-10 | 125 | Negative for 7.6% of rows | env json | 0.07623 | Y | |
| C6-11 | 126 | Interaction AUROC 0.598 vs 0.644; 0.515 vs 0.519 | csv | Δ −0.04617, −0.004353 | Y | |
| C6-12 | 130 | 11 internal columns, every configuration | csv; md §4.1 | 11 collateral rows | Y | |
| C6-13 | 131 | ext_source_1_3_product: 197,769 zero-filled | csv | same | Y | |
| C6-14 | 132-133 | AUROC_max 0.544 after fill vs 0.723 on non-missing rows; different populations | csv | 0.544406 / 0.722982 | Y | correct framing (contrast C7-06) |
| C6-15 | 134 | Fill restricted (b9f1e10) | git | same | Y | |
| C6-16 | 137 | Pre-audit ablation spread ≤ 0.0004 (0.77265–0.77301); colsample; Internal Only overwritten | md §6 | md lines 97-104; env json (internal_only rows 15,375, full_data false) | Y | pre-audit |
| C6-17 | 175 | "user-reported; exact uploaded files were not retained" | kaggle_submissions.csv | `source` field | Y | |
| C6-18 | 183 | LightGBM pre-audit CV OOF 0.7727, LB 0.76905 / 0.76712 | csv | cv_auroc_oof 0.772715 | Y\* | the CV OOF comes from results_backup_pre_p0 (csv notes); LB user-reported |
| C6-19 | 184-185 | Dual 0.55559 / 0.55194; Hybrid blend 0.51700 / 0.50912; CV n/a | csv | same | Y\* | |
| C6-20 | 192 | Top-10 range | csv | same | Y\* | |
| C6-21 | 197 | Footnote: blend identity by inference, not confirmed | csv notes | same | Y | |
| C6-22 | 202 | Diagnostic 5% CV: Dual 0.504, Hybrid 0.562, LightGBM 0.747 | 00_repo_map §6 | same | Y | diagnostic, pre-fix |
| C6-23 | 205 | 58/696; median ~370, max 6.7e4; 74–80% underflow | 00_repo_map | same | Y | |
| C6-24 | 206 | Dual coefficients [0,0]; Hybrid coefficients ≈ 0 | 00_repo_map | same | Y | |
| C6-25 | 216 | Six views; t-SNE for inspection only; shrinkage covariance for the Mahalanobis score | — | scripts/class_geometry.py imports; LDA is unregularised (`LinearDiscriminantAnalysis()` at :136) | Y | Mahalanobis shrinkage N-unchecked |
| C6-26 | 217-219 | 20% sample, fold 1, top-40; 49,152 train (rate 0.0806) / 12,350 valid; AUROC on validation, graph/HDBSCAN on training | summary.csv | same | Y | |
| C6-27 | 224, 232-249 | `tab:res-geometry`: all values (PCA 0.253/0.406/0.757; PC1/PC2 0.561/0.721; LR 0.726/0.745/0.755; LDA 0.752, 0.438, 0.155; outlier 0.616/0.610/0.555, decile 0.154/0.157/0.111; kNN 0.682, 0.141/0.067, 1.75, 0.229; graph 51.8/58.5 (1.55), 0.937/0.933, 0.043/0.051; 0.143 vs 0.0806; HDBSCAN 0/1.000, 2/0.988; base 0.0814) | summary.csv | every cell checked | Y | diagnostic |
| C6-28 | 257, 264, 271 | Figure captions; t-SNE 3,000 / up to 1,000 per legend | images; meta | images viewed 2026-12-05 | Y | |
| C6-29 | 277-281 | Reading paragraph values (0.752, 0.755, 0.726, 0.438, 0.616, 0.154 vs 0.0814, 1.75, 22.9%, 51.8 vs 58.5, LDA coefficients −5.808 / +4.058) | summary.csv | same; `B_lda,top_coefficients` | Y | |
| C6-30 | 207 | "full cross-fitting … still in progress" | — | 478757c, 23ab5e2 | **N-stale** | |
| C6-31 | 294 | Pre-audit subgroup_fairness_audit.csv superseded | 00_repo_map §5 | same | Y | |
| C6-32 | 306-307 | Approved 2026-12-05; piloted on 20%, single fold; all `\planned{}` | STATUS.md | same | Y | pilots have since started (results/smoke/*pilot_*); keep `\planned{}` until results exist |
| C6-33 | 314-315 | U2 shift numbers (90.48/9.52, 99.10/0.90, Cash 8.35% vs Revolving 5.48%, 56.4 vs 42.1, KS 0.131) | audit R3.3-6 | same | Y\* | to be reproduced by the shift-EDA script |
| C6-34 | 350 | Insight 1 (external cannot add signal; macro at most a scenario overlay) | `tab:res-ext-validity` | csv | Y (legacy) | the second sentence is interpretation; revisit after Track A |
| C6-35 | 351 | Insight 2 | geometry | summary.csv | Y | diagnostic |
| C6-36 | 352 | Insight 3: AUROC 0.555–0.616; decile 0.154 vs 0.0814 | summary.csv | same | Y | |
| C6-37 | 353 | Insight 4: near-random in CV gives near-random on LB | 00_repo_map | §1, §6 | Y | |

## Section 7 — `07_conclusion.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| C7-01 | 24 | 110 rows: 20 / 40 / 49 / 1 | audit tally | line 7 | Y | |
| C7-02 | 36-40 | Difficulty table rows 1, 2, 4, 5: causes, fixes, commits c6c1e98, 2c04cfd, b9f1e10, 9ea4277, 438a860 | git | messages and stat | Y | |
| C7-03 | 37 | Zero-fill hit 11 internal columns (b9f1e10 message) | git | same | Y | |
| C7-04 | 38, 66 | Row 3 "In progress (uncommitted)"; D3 "not yet reviewed or committed" | — | 2ec38a0, 478757c, 23ab5e2 | **N-stale** | |
| C7-05 | 57 | "between 172 and 197,769 rows per column" for 11 columns | external_data_audit.md §1.4 | external_validity.csv: ext_source_nan_count zero_filled_rows 0 | **N-wrong** | "10 of the 11 columns had 172–197,769 rows filled" |
| C7-06 | 58 | Zero-fill "lowered" AUROC 0.7230 → 0.5444 | csv | values match | **N-wrong (wording)** | numbers Y; causal claim contradicts 06:133 |
| C7-07 | 46 | Pre-audit LB 0.76712 / 0.55194 / 0.50912 | csv | same | Y\* | |
| C7-08 | 48 | LightGBM OOF 0.772715 close to the private score | csv | cv_auroc_oof | Y\* | |
| C7-09 | 50 | K = 3 diagnostic: median 388, max 6.7e4, Dual AUROC 0.500 | 00_repo_map §4(c) | same | Y | |
| C7-10 | 51 | After c6c1e98: 1.15 / 2.53, Dual 0.668 | git show c6c1e98 | message | Y | diagnostic, commit message only (no results file); label kept |
| C7-11 | 52 | After 2c04cfd: Dual 0.667 | git show 2c04cfd | message | Y | as above |
| C7-12 | 69-70 | Six modules rebuilt the split; 307,511 vs 15,375 rows in the same directory | audit R3.2-1/2 | rows | Y | |
| C7-13 | 75 | Smoke run overwrote outputs and uploaded files | 00_repo_map §1 item 3 | same | Y | |
| C7-14 | 76-77 | Run dirs, results_master, smoke CSV (438a860); results backed up before Phase 2 | git; progress log | 438a860 message; `tables/kaggle_submissions.csv` notes reference results_backup_pre_p0/ | Y | |
| C7-15 | 94-95 | Legacy external summary (4 constant, 2 three-valued, Spearman 1.000) | md; csv | same | Y | |
| C7-16 | 97-101 | Geometry summary (0.752, 1.75, 0 clusters / 1.0, 22.9%) | summary.csv | same | Y | "single unregularised LDA" confirmed (class_geometry.py:136) |
| C7-17 | 111 | Top-10 range | csv | same | Y\* | |
| C7-18 | 128 | REGION_POPULATION_RELATIVE has 81 values, no NUTS/TL code | md §1.4 | line 266 | Y | |
| C7-19 | 131 | Occupation has at most 19 values | md §1.4 | line 262 | Y | |
| C7-20 | 136-138 | Shift numbers | audit R3.3-6 | same | Y\* | |
| C7-21 | 148 | i7-12700, 20 logical CPUs, 39.6 GB | 00_repo_map §6 | same; run_meta 39.65 | Y | |
| C7-22 | 149 | 5% smoke run took 2,191 s | 00_repo_map §6 | same | Y | |
| C7-23 | 150 | 15–30 CPU-hours estimate | audit §3 | same | Y | estimate, labelled as one |
| C7-24 | 151 | FL-Median pool ≤ 128 candidates per class | prototype_model.py:542,614; config | config.yaml:25 | Y | line refs not re-read |
| C7-25 | 163 | 8.1% minority | plan §0 | same | Y | |
| C7-26 | 170-172 | Stretch S1–S5; P2 items after 12/12 | STATUS.md | same | Y | |

## Section 9 — `09_work_distribution.tex`
No claims; only `\todo`s.

## Appendix — `appendix/progress_log.tex`

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| CA-01 | 26 | Eight pre-audit commits, 3f0e71b to eac11bb, dated 12-01 and 12-02 | git log | `git log --date=short` | Y | |
| CA-02 | 31, 44 | 2,191 s; 110 rows 20/40/49/1; P0 39 / P1 61 / P2 10 | audit | same | Y | |
| CA-03 | 46-53 | Checkpoint B decisions not yet in a repo file | — | STATUS.md now records option (c) | partly N-stale | |
| CA-04 | 89-110 | Commit table hashes, dates, labels (3f0e71b … 203e2b1) | git log | all match | Y | 9ea4277 content per `git show --stat` |
| CA-05 | 57-58, 63, 112-116, 127, 148 | "uncommitted" rows; G0–G3; build_kaggle_tables.py uncommitted | — | 2ec38a0, 478757c, 23ab5e2 (2026-12-05); build_kaggle_tables.py tracked | **N-stale** | resolved 2026-12-05: rows replaced by commit hashes (see CP-15) |
| CA-06 | 67 | Freeze 2026-12-08 23:59 | plan §0.1 | same | Y | |

---

## Additions 2026-12-05 — pilot studies and Checkpoint C (`06_results.tex` §"Pilot studies and deprioritised methods", `04_methods.tex` §"Pilot protocol", `appendix/progress_log.tex`)

All numbers below are **pilot** numbers (20% stratified sample, outer fold 1, 12,350 validation rows, unless stated; or 5% smoke). They must keep the "pilot / noisy" label and are superseded by the full-data runs for promoted items. Each was re-read from the cited file on 2026-12-05. Run dirs are the latest per pilot (U1: `20261205T055643Z`, U3: `20261205T055823Z`, external: `20261205T063145Z`); the earlier U1/U3/external dirs are superseded and not cited.

| ID | Line | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| CP-01 | 06:310-316 | Pilot setting: 49,152 train / 12,350 valid rows, 1,005 defaults; baseline LightGBM AUROC 0.7639 | `results/smoke/20261205T055643Z_pilot_u1_tuned_lgbm/summary.json` rows, baseline.valid_metrics; U3 summary rows.valid_pos | same | Y | pilot |
| CP-02 | 06:326, 345-350 | U1 cfgB refit +0.0089 [0.0030, 0.0147], p=0.003; AUROC 0.7728 vs 0.7639; inner AUROC 0.7694 vs 0.7683 (selection on inner holdout only); Brier 0.138 → 0.068 | U1 summary.json: variants.cfgB_nl16_cs0.2.refit_valid, inner_auc, selection_note | same | Y | pilot; Brier not comparable (baseline class_weight balanced, F4 summary notes[1]) |
| CP-03 | 06:327, 352-358 | U2 weighting −0.0244 [−0.0353, −0.0136], p<1e-4; Cash only −0.0225 [−0.0338, −0.0112]; ESS 14.9%; adversarial AUROC 0.960 with and without contract-type columns; bureau_balance_months 45.8% of gain; baseline Cash 0.7615 (n=11,202) vs Revolving 0.7833 (n=1,148, 68 defaults) | `20261205T054723Z_pilot_u2_train_test_shift/summary.json` | same | Y | pilot; also stated in the table row (adversarial AUROC, bureau_balance_months gain share). The "30% of train vs 87% of test have bureau_balance" figure in `audit/checkpoint_c.md` is NOT in any saved artefact and was deliberately not used in the report |
| CP-04 | 06:353 | Cash/Revolving 90.48%/9.52% train vs 99.10%/0.90% test | audit/01_audit_report.md R3.3-6 | same (as in the earlier stub) | Y\* | auditor-computed |
| CP-05 | 06:328-330, 360-363 | U3: kNN −0.0039 (p=0.19), missing −0.0002 (p=0.94), both −0.0052 (p=0.09); kNN alone up to 0.732; Pearson vs nb500 up to 0.95; gain ranks 1,2,3,5; missing count alone 0.535; 47 building columns | `20261205T055823Z_pilot_u3_knn_missing/summary.json` | same | Y | pilot; tried, deprioritised |
| CP-06 | 06:331, 365-369 | F1: 588 pairs, 1,176 rows (0.38%), agreement 95.9% vs chance 85.2%, 457 split pairs / 914 rows, 1 test row with train key; pooled OOF 0.7571 vs 0.7550, +0.0022 [−0.0008, 0.0051], p=0.15 | `20261205T054910Z_pilot_f1_same_borrower/summary.json` part_a_full_train.main, part_b_sample20_cv | same; key columns `scripts/pilots/f1_same_borrower.py` KEYS["main"] | Y | part (a) full train; part (b) 20% sample, 5 folds |
| CP-07 | 06:332, 371-374 | F2: 52 columns (696 → 644); 0.7639 → 0.7351; +0.0288 [0.0174, 0.0403]; thin-file n=1,529, 0.0344 [0.0033, 0.0655], p=0.03 | `20261205T055018Z_pilot_f2_ext_source_dependence/summary.json` | same | Y | pilot |
| CP-08 | 06:333, 376-388 | F3 at α=0.10: 49.1% singleton (36.6% approve, 12.4% reject), default rate approved 2.1% vs base 8.1%, 74% of auto-rejected non-defaulters; coverage 0.899 / 0.903; 20 splits; AUROC unchanged | `20261205T055333Z_pilot_f3_conformal_reject/summary_by_alpha.csv`, summary.json; base rate from F2 summary subgroups[all] | same; split count from `scripts/pilots/f3_conformal_reject.py` N_SPLITS | Y | pilot; figure `figures/fig_pilot_f3_conformal_vs_alpha.png` copied from the same run |
| CP-09 | 06:334-335, 391-394 | F4: monotone −0.0012 [−0.0059, 0.0035], p=0.62, 22 constrained features; WoE OOF −0.0115 [−0.0200, −0.0031], p=0.007, AUROC 0.7524; LightGBM top-30 0.7536 | `20261205T055536Z_pilot_f4_interpretability_cost/summary.json` metrics | same | Y | pilot; the WoE-vs-top30 p=0.74 in checkpoint_c.md is not in summary.json and is not cited |
| CP-10 | 06:336, 396-398 | Shuffled labels: pooled 0.485 / 0.496 / 0.519, mean 0.500, true labels 0.733; max unadjusted p=0.03, ×3 = 0.09 | `20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` | same | Y | 5% sample, 5 folds |
| CP-11 | 06:337-339, 400-403 | G1 +0.0080 [0.0013, 0.0147] p=0.019; G2 +0.0011 p=0.62; G3 +0.0085 [0.0019, 0.0152] p=0.012 (5%, 5 folds, 24 trees); 20% fold 1, 300 trees: G1 +0.0027 p=0.40, G2 +0.0007 p=0.77 | `20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv`; `20261205T055615Z_ablation_e0_e9/ablation_e0_e9.csv` + run_meta | same | Y | smoke / pilot |
| CP-12 | 06:340, 405-407 | External (20%, 5 folds, 61,502 rows): rebuilt −0.0001 p=0.94; rebuilt w/o scenario +0.0016 p=0.15; legacy +0.0006 p=0.58 | `20261205T063145Z_external_legacy_vs_rebuilt/summary.json` pairs | same | Y | pilot; 2% dir `060610Z` not cited |
| CP-13 | 06:426 | Insight: weighting −0.024; no-EXT −0.029 | U2, F2 summaries | same | Y | pilot |
| CP-14 | 04:531-540 | Pilot protocol: pipeline-level checks (shuffled-label check and G1–G3, 5 folds; one timing run, fold 1) on a 5% smoke sample; method pilots U1–U3, F2–F4 on a 20% stratified sample, fixed outer fold 1; F1 and external comparison on 20%, 5 folds; full-data runners smoke-checked at 5% before launch; selection on inner holdout only; promoted vs deprioritised at Checkpoint C; 17–35 h sequential estimate | `run_meta.json` sample_frac 0.05 in `20261205T055503Z_pilot_sanity_shuffled_labels`, `20261205T010136Z_ablation_e0_e9` (max_folds 5), `20261205T061638Z_pilot_timing_proto_full_f5` (summary.json fold 1); sample_frac 0.2 in every `*pilot_{u1,u2,u3,f1,f2,f3,f4}*` dir; 5% pre-launch smokes `20261205T065638Z_run_experiments_baselines`, `20261205T070243Z_run_experiments_knn_external`, `20261205T105203Z_findings_f2_ext_source_dependence`, `20261205T105203Z_findings_f4_interpretability_cost`; audit/checkpoint_c.md §2 (line 22 "extrapolated from 5%/20% timings", Totals); U1 summary selection_note | same | Y\* | corrected 2026-12-05: earlier text said every method was first run at 5% then 20%; no 5% artefact exists for the method pilots. Approval given by the user in session 2026-12-05, not yet recorded in audit/STATUS.md (still says "Checkpoint C next") |
| CP-15 | PL:55-60, 131-144 | Commit rows 2ec38a0 … 34714d3, dates, labels | `git log --format='%h %ad %s' --date=short`, `git show --stat` | same | Y | resolves CA-05 (uncommitted rows replaced) |
| CP-16 | PL:67-86 | Pilots and Checkpoint C decision list (promoted R1–R6, F2/F3/F4, U1; deprioritised U2 weighting, U3; no rerun F1, full shuffled-label; stretch later) | audit/checkpoint_c.md §1–2 | same | Y\* | approval: user, in session, 2026-12-05; not yet recorded in audit/STATUS.md — change to Y once it is |
| CP-17 | PL:149-178 | Checkpoint C table statuses (promoted / deprioritised / evaluated) | audit/checkpoint_c.md §1 | same | Y | |

---

## Additions 2026-12-05 (2) — official full-data ablation R4 and the team member's Stage 1–4 suite

**R4 rows** are official full-data numbers: 307,511 rows, the five fixed folds, seed 42, 300-tree LightGBM baseline configuration. Source: `results/runs/20261205T065127Z_ablation_e0_e9/` (`run_meta.json`: `sample_frac 1.0`, `official true`, `max_folds 5`, `settings.n_estimators 300`; `git_dirty true` at commit 34714d3).
- AUROC and PR-AUC are pooled OOF (`src/ablation_experiments.py:_summary_row`).
- Δ, CI and p come from a paired DeLong test against the previous stage, or against E3 for the G stages.
- `fit_seconds` and `n_features` are per-fold means.

**TM rows** are the team member's results, transcribed in `tables/teammate_stage1_4/summary_key_columns.csv` with caveats in `SOURCE.md`. We did not rerun them.
- Fold identity with `folds.csv` and fold-safety of the 1,801-feature engineering are **unconfirmed**.
- No paired tests exist between those rows and ours.
- They must always appear with this caveat.

Our literature run R5 was dropped by the user on 2026-12-05. The decision was made in session and is not yet recorded in `audit/STATUS.md`.

Every value below was re-read from the cited file on 2026-12-05.

| ID | Location | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| CR-01 | 06:46-53 | R4 setting: 307,511 rows, 5 folds, seed 42, 300 trees (also XGB/Cat in E8); AUROC pooled OOF; fold SD 0.0036–0.0045; 13,824 s total fold time | run_meta.json; ablation_timings.json (`n_train_rows`, sum of `folds[*].fold_seconds` = 13,824.4); ablation_e0_e9.csv `AUROC_fold_std` (min E1 0.003585, max E0 0.004485) | same; `src/ablation_experiments.py:_base_models` (n_estimators / iterations = settings value) | Y | full data |
| CR-02 | 06:65-78 (`tab:res-ablation`) | All 13 rows: AUROC, PR-AUC, features, Δ [CI], p, vs., fit s | ablation_e0_e9.csv per stage (see per-row SRC) | same file, `.json` twin | Y | Rounding: 4 dp for AUROC/PR-AUC/Δ, `<10^{-100}` for E1 (3.49e-125), `<10^{-17}` for E8 (3.70e-18), E5 Δ shown as −0.00004 (−3.58e-5) |
| CR-03 | 06:84-89; 07:104-107; 02:181, 186, 245-262 | Relational tables are the largest gain (+0.0160 [0.0146, 0.0173]); temporal +0.0012 (p=0.0003) and E8 +0.0011 (p<1e-17) significant; E3–E7 each \|Δ\|<0.0004, p≥0.24; E2 0.7849 → E7 0.7839; E9 +0.0001 p=0.27; G1–G3 n.s. (p ≥ 0.092) | ablation_e0_e9.csv | same | Y | "less than 0.0004": max \|Δ\| among E3–E7 is E3 0.000358; smallest p among E3–E7 is E3 0.2468. Intro V6 says p≥0.39 for E4–E7 (min E6 0.3916), which is correct |
| CR-04 | 06:91-96; 06:491; 06:514; 07:108 | G1: +0.0080 (p=0.019, 5% smoke, 24 trees) → +0.0027 (p=0.40, 20% fold 1, 300 trees) → +0.0007 [−0.0001, 0.0016] (p=0.092, full data) | `results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv`; `results/smoke/20261205T055615Z_ablation_e0_e9/ablation_e0_e9.csv`; R4 csv | same; run_meta of both smoke dirs | Y | Mixes pilot and full-data numbers on purpose, as an example; each number is labelled with its setting |
| CR-05 | 06 "Fixed-K and adaptive prototypes"; 06 insights; 02 contributions; 04 FL-Median | E4 fixed K = 12 per class; E5 = E4 + FL-Median block, FL-Median opens 1.8 / 2.0 per class (fold mean); E5 vs E4 −0.00004, p=0.89 | R4 csv `n_prototypes_c0/c1` (13.8 / 14.0, summed over the stage's blocks per `src/ablation_experiments.py`), E5 `delta_AUROC`, `delong_p` | same | Y | CORRECTED 2026-12-12: the earlier text read 13.8 / 14.0 as the FL-Median count and called the counts "similar"; they are cumulative (12 fixed-K + FL-Median). E5 vs E4 tests an added block, not a matched comparison; a standalone count-matched run remains `\resultpending` |
| CR-06 | 06:89 (interpretation) | "Once relational and temporal features are present, prototype / one-class / LDA summaries add no measurable ranking signal to a 300-tree LightGBM at full scale" | CR-03 | — | Y (interpretation of CR-03) | Scoped to the 300-tree baseline. Untested with the tuned U1 (02 E1 item pending) |
| CR-07 | 06:510 (Insight 3) | One-class score adds nothing on full data: E7 −0.0001 (p=0.66), G2 −0.0004 (p=0.15) | R4 csv | same | Y | Replaces the earlier `\resultpending` |
| CR-08 | 05:91-92 | Ablation uses 300-tree baseline LightGBM; U1 tuned (lr 0.02, AUC early stopping, refit) evaluated in R1 | R4 run_meta; U1 pilot summary.json params | same | Y | R1 result pending |
| CR-09 | 06:172-177; 05:96-101 | R5 dropped 2026-12-05; team member's suite design (Stages 1–4; methods; predeclared weights 0.25/0.50/0.75; RUS 0.25/0.50/1.00); row caps 60k/100k/100k; SMOTENC 40k subset; BMA-RUS adaptation; not-implemented methods; 47 rows | `tables/teammate_stage1_4/SOURCE.md`; summary_key_columns.csv (47 data rows) | same | Y\* | Secondary source: the team member's readme as summarised in SOURCE.md. R5 drop: user decision in session |
| CR-10 | 06:188-223 (`tab:res-lit`) | 32 selected rows: OOF AUROC, fold SD, AP (fold mean), mean model features | summary_key_columns.csv rows 1-5, 8-22, 24-25, 6-7, 33, 35, 37, 39, 28, 47, 29, 42 (row number in each SRC) | same; values generated from the CSV by script, rounded to 4 dp | Y\* | Transcribed by us from the team member's table (SOURCE.md). Omitted: rows 23, 26, 27, 30-32, 34, 36, 38, 40, 41, 43-46. Row 46 duplicates row 28 |
| CR-11 | 06:242-246; 02:279-281; 07:110 | Best TM row 0.7911 (LGBM multi-RUS + gain>0) is 0.0014 above plain LGBM 0.7897; 50:50 ensemble 0.7903; RUS 1:1 0.7856 and BMA-RUS 0.7853 (≈0.004–0.005 below); RUS 0.25 0.7892; gain>0 keeps 742 of 1,941 features at 0.7893; application-only 0.7602; fold SD ≈ 0.005 | summary_key_columns.csv rows 4, 6, 9, 13, 20, 24, 28, 35 | same | Y\* | "No method shown better" is a statement about missing paired tests, not a claim of equality |
| CR-12 | 06:250-251 | TM LightGBM (1,801 raw / 1,941 model features) 0.7897 > our E2 0.7849 / E8 0.7850 / E9 0.7851 | SOURCE.md (1,801); TM row 4; R4 csv | same | Y\* | **Observation only.** Folds, fold-safety and configuration differ or are unconfirmed. Do not turn this into a conclusion before the team member's answers and the OOF files arrive |
| CR-13 | 06:13-18 status; 06/05/07/02 header comments | R4 complete; R6/R3/R1 running; R5 dropped | run dir exists with `official true`; task context | — | Y\* | Update again when R6/R3/R1 finish |
| CR-14 | 02:174-176 (`tab:intro-challenge-map`, C1) | Literature-inspired SMOTENC / undersampling / class weights tagged `\evaluated{}` (team member's suite) | SOURCE.md | — | Y\* | Evaluated by the team member, not by our code |

**Resolved by this update:**
- **C6-02:** the "ablation runner … being corrected in Phase 2" sentence was removed, and the subsection now reports R4.
- **C2-36:** the intro "Five literature baselines re-implemented" item was rewritten as the team member's suite, and `src/reproduce_papers.py` is now described only in 05 as code whose run was dropped.
- **C2-37:** the top-10 range is unchanged.

**Open:**
- Fold identity and fold-safety: ask the team member, then run paired DeLong tests on the shared OOF files.
- Fill the team member's name in `09_work_distribution.tex`. The `\todo{name}` is placed in 05 and 06.

---

## Additions 2026-12-05 (3) — R3 full external comparison and pilot findings H1/H2/H3/H5/H7 (`06_results.tex` §External data, §"Additional findings (pilot)"; `07_conclusion.tex` Summary)

| ID | Location | Claim | Cited source | Checked against | Verified | Note |
|---|---|---|---|---|---|---|
| CS-01 | 06 `tab:res-ext-r3`; 06 §R3 paragraph; 07 Summary | R3 full data (307,511 rows, 5 folds, seed 42): AUROC I 0.78479, L 0.78512, R 0.78484, Ro 0.78483; Δ L−I +0.00033 [−0.00019, 0.00085] p=0.21; R−I +0.00005 [−0.00048, 0.00057] p=0.86; Ro−I +0.00004 [−0.00049, 0.00056] p=0.89; R−L −0.00029 p=0.28; features 676/696/690/688 | results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json (arms, pairs); run_meta.json | audit/checkpoint_c.md last bullet | Y | full data, official |
| CS-02 | 06 §H1, `tab:res-h1`; 07 | 7-seed SD 0.0014 (default) / 0.0009 (tuned); means 0.7638 / 0.7727; 10/10 ablation deltas and 9/9 teammate top-10 gaps below 2×SD; mean gap 0.0089 | results/smoke/20261205T114426Z_pilot_h1_seed_noise/{h1_seed_stats.csv,h1_comparison.csv,h1_items.csv} | h1_summary.md | Y | pilot, 20% fold 1 |
| CS-03 | 06 §H2, `tab:res-h2`; 07 | AUROC/Brier/ECE/mean pred per arm; all DeLong p≥0.49; mean pred 0.30–0.40 vs observed 0.081; Platt ECE ≤0.006; teammate LGBM deltas −0.0008/−0.0041/−0.0010/+0.0012/−0.0283 | results/smoke/20261205T115542Z_pilot_h2_imbalance_calibration/{h2_arms.csv,h2_teammate_stage2_deltas.csv,summary.json} | same | Y | pilot, 20% fold 1; SMOTE on 40k capped, median-imputed rows resampled 1:1; its near-observed mean pred (0.081, unlike other 1:1 arms) treated as anomaly, cause not investigated |
| CS-04 | 06 §H3, `tab:res-h3`, `fig:res-h3-gain-vs-n`; 07 | Δ (p) of E3/E4/E8/G1/G2/G3 at 5% / 20% f1 / full; G1 +0.0080 (0.019) → +0.0027 (0.40) → +0.0007 (0.092); E1 +0.0125 → +0.0160 and E2 −0.0001 (0.98) → +0.0012 (0.0003) grow | results/smoke/20261205T114456Z_pilot_h3_gain_shrinkage/h3_gain_shrinkage.csv | R4 ablation_e0_e9.csv | Y | 5% runs 24 trees (capacity confound) |
| CS-05 | 06 §H5, `tab:res-h5`; 07 | Coverage train/test per table (bureau_balance 0.300 / 0.868); OOF n 15,375, AUROC 0.740, reweighted 0.731 (−0.009), ESS 5,665, bureau_balance-only −0.005, per-fold gaps −0.053..+0.015 | results/smoke/20261205T114440Z_pilot_findings_h5_shift_coverage/{coverage.csv,summary.json} | same | Y | coverage label-free full data; AUROC 5% smoke OOF, unstable |
| CS-06 | 06 §H7, `tab:res-h7`; 07 | n 15,375, AUROC 0.733, 80% approval; gender AUROC 0.730/0.725, approval 82.8%/74.5%, default 6.9%/10.4%; age approval 68.1%–98.2%, AUROC 0.602–0.750; 65+ 13 defaults CI [0.43, 0.75]; gap table; no-gender Δ 0.0018 [−0.0032, 0.0067] p=0.49 | results/smoke/20261205T114447Z_pilot_h7_fairness/{summary.json,h7_subgroups.csv,h7_gaps.csv} | same | Y | 5% smoke OOF; 65+ AUROC not interpretable (13 defaults); no-gender pilot 20% fold 1, n_features 696 in both arms so removal unconfirmed |

## Counts

About 150 claim rows were checked, counting grouped table cells as one row each.
- **N-stale:** 8 (C1-12, C2-34, C3-08, C5-14, C6-30, C7-04, CA-03 partly, CA-05). C6-02 was resolved on 2026-12-05 by the R4 update.
- **Additions (2):** 14 rows CR-01…CR-14 (R4 full-data ablation and the team member's suite). All are Y or Y\*. CR-12 is an observation only.
- **N-wrong:** 2 (C7-05 count/range, C7-06 causal wording).
- **N-unchecked:** 3 (C4-15, C4-16, C4-35).
- **Remaining:** Y or Y\*.

No numeric value in the draft was found that is absent from, or different from, its cited source file. Every \*-marked number is user-reported (Kaggle LB) or computed only by the auditor (shift statistics), and is labelled accordingly.
