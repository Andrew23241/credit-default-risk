# Phase R0: read-only inventory (2026-12-24)

Plan: `docs/CLAUDE_CODE_REVISION_PLAN.md`, Phase R0. No existing code, data or report file was edited.

New files:
- this inventory;
- `scripts/revision/r0_timing.py` (timing only);
- `results/revision/r0_integrity.json` (SHA-256 check of the legacy external files);
- `results/push/queue_r0.sh` (runs the timing alone).

Every number below names its source file.

## 1. External data (FB1)

### 1.1 Code

| Item | Content | State |
|---|---|---|
| `src/external_data.py` (168 lines) | Legacy sources A/B/C via `add_external_features(sources=...)`. Columns per source, from the code: **A** World Bank CPI → `ext_cpi_mean`, `ext_cpi_volatility`, `ext_macro_stress_index` (one scalar broadcast to every row). **B** ILOSTAT legacy → `ext_occ_wage_index`, `ext_occ_wage_volatility` (3 regex skill buckets of `OCCUPATION_TYPE`), `applicant_income_to_ext_occ_ratio`, plus `ext_source_mean_x_occ_wage_ratio`. **C** OECD → `ext_oecd_annual_wage_benchmark` (scalar), `net_disposable_income_after_col` (= income − annuity − that scalar), `annuity_to_net_disposable_income` | Implemented, evaluated (R3) |
| `ext2_` pipeline, commit 945aee3 (2026-12-05, 18 files, +2,603 lines) | `scripts/download_external_data.py`; `scripts/external/{sources,download_utils,macro_sources,xlsx_min}.py`; `scripts/process_{occupational_wages,macroeconomic_data,regional_economics}.py`; `scripts/build_external_features.py`; `scripts/external/compare_legacy_vs_rebuilt.py`; `tests/test_external_features.py`; manifests under `data/external/*/metadata/` | Implemented, evaluated (R3) |
| Feature output | `data/external/features/external_features_{train,test}.parquet` (7 `ext2_` columns), `scenario_parameters.csv` | Built 2026-12-05 |
| `scripts/audit_external_validity.py` | Writes `results/external_validity.csv` (legacy columns; generated 2026-12-03) | Implemented |

### 1.2 Documents

- `reports/external_data_audit.md` (47 KB). Sections:
  1. initial audit, including Home Credit join columns;
  2. sources and licences;
  3. downloads and failures;
  4. processed tables;
  5. ISCO-08 / SOC occupation mapping with confidence;
  6. scenario and proxy parameters;
  7. feature validation;
  8. legacy-vs-rebuilt plan.

  **§8 is stale.** It still says the full comparison is "PENDING", but it ran on 2026-12-05 (§1.4 below).
- `reports/external_feature_validation.csv`: validation of 19 `ext2_` columns. 7 are in the feature file; the 12 `ext2_scn_*` scenario constants are deliberately kept out (`in_feature_file = False`, 1 distinct value each).
- `results/external_validity.csv`: 21 rows (10 legacy external columns and 11 internal `ext_source_*` columns).

### 1.3 Validity facts that shape R1

**Legacy columns** (`results/external_validity.csv`, column `flag`):

| Column | Source | Distinct values | Flag |
|---|---|---|---|
| `ext_cpi_mean`, `ext_cpi_volatility`, `ext_macro_stress_index` | A | 1 each | CONSTANT |
| `ext_occ_wage_index`, `ext_occ_wage_volatility` | B | 3 each | LOW_CARDINALITY(3), DETERMINISTIC_FUNCTION_OF_SINGLE_INTERNAL(OCCUPATION_TYPE) |
| `applicant_income_to_ext_occ_ratio` | B | 3,406 | OK |
| `ext_oecd_annual_wage_benchmark` | C | 1 | CONSTANT |
| `net_disposable_income_after_col` | C | 59,861 | MONOTONE_TRANSFORM_OF_INTERNAL |
| `ext_source_mean_x_occ_wage_ratio` | B × internal | 305,187 | NAN_FILLED_WITH_0(172) at audit time |
| `annuity_to_net_disposable_income` | C × internal | 122,141 | NAN_FILLED_WITH_0(12) at audit time |

**Rebuilt columns** (`reports/external_feature_validation.csv`):

| Column | Type | Distinct (train) | Missing (train) |
|---|---|---|---|
| `ext2_occ_wage_rel_cze` | genuine | 13 | 31.3455 % |
| `ext2_occ_wage_rel_logchange_cze` | genuine | 13 | 31.3455 % |
| `ext2_occ_emp_share_cze` | genuine | 18 | 31.3455 % |
| `ext2_occ_wage_rel_us` | genuine | 18 | 31.3455 % |
| `ext2_occ_missing_kind` | derived | 3 | 0 % |
| `ext2_log_income_minus_log_occ_wage_rel_cze` | derived | 4,153 | 31.3455 % |
| `ext2_scn_region_disp_income_rel` | scenario | 3 | 0 % |

**Implications for the R1.1 arm list** (to confirm at Checkpoint R1):
- **Legacy A drops out.** With row-constant columns removed (as the plan requires), A keeps no column, so arm `I+A` is identical to `I`.
- **Legacy C carries no external content.** Its two varying columns are internal income/annuity columns shifted by a scalar, so `I+C_legacy` tests feature engineering, not external content. The rebuilt counterpart of C is the 3-valued regional proxy `ext2_scn_region_disp_income_rel`.
- **External content sits in B only.** It is in B_legacy (3 skill buckets), B_rebuilt (13–18 occupation levels; CZE and US), and the rebuilt regional proxy. All of it is a function of `OCCUPATION_TYPE` (or region), so the R2.4 placebo tests are the decisive check.
- **The rebuilt regional proxy adds nothing for a tree model.** `ext2_scn_region_disp_income_rel` is an exact one-to-one decreasing relabelling of `REGION_RATING_CLIENT` (rating 1/2/3 ↔ 0.965/0.936/0.905; Spearman −1.0; `results/revision/r0_external_keys.json`).
- **`ext2_occ_missing_kind` is internal only.** It codes 0 = occupation present, 1 = occupation missing and pensioner (55,357 train rows), 2 = occupation missing and not pensioner (41,034) (same file).
- **Decision (user, 2026-12-24):** drop `I+A`, split C into legacy and rebuilt, and run the revision runs before refit Phase 2 and the cf screen.
- **Arms:**
  - `I`
  - `I+B_legacy`
  - `I+B_rebuilt`
  - `I+C_legacy`
  - `I+C_rebuilt`
  - `I+All_legacy` (= L without constants)
  - `I+All_rebuilt` (= R)

### 1.4 R3 run outputs

Run directory: `results/runs/20261205T105017Z_external_legacy_vs_rebuilt/` (`summary.json`, `oof_predictions.csv`, `run_meta.json`).

Setup: default LightGBM (300 trees, LR 0.05, `colsample_bytree` 0.8, class-balanced), seed 42, E2 `FoldCategoricalEncoder` per outer fold, `n_jobs` 6, `.venv` Python 3.14.0, LightGBM 4.7.0, commit 34714d3 (dirty).

| Arm | Encoded columns | Pooled OOF AUROC | Wall s (encoder + fit, 5 folds) |
|---|---|---|---|
| I (internal) | 676 | 0.78479 | 1,389.7 |
| L (+ legacy A,B,C) | 696 | 0.78512 | 1,422.1 |
| R (+ all 7 `ext2_`) | 690 | 0.78484 | 2,308.1 |
| Ro (+ 6 `ext2_`, no scenario column) | 688 | 0.78483 | 2,042.0 |

Paired DeLong (`summary.json` → `pairs`):

| Comparison | Δ AUROC | 95% CI | p |
|---|---|---|---|
| R − I | +0.00005 | [−0.00048, +0.00057] | 0.863 |
| Ro − I | +0.00004 | [−0.00049, +0.00056] | 0.894 |
| L − I | +0.00033 | [−0.00019, +0.00085] | 0.212 |
| R − L | −0.00029 | [−0.00080, +0.00023] | 0.279 |

Arm L includes the 4 constant columns, which shift `colsample_bytree` sampling. This is the confound the plan's §6.3 note refers to.

### 1.5 `data/external/`

**Legacy** (top level, dated 12-01; read-only):
- `world_bank_macro_cpi.csv` (259,701 B)
- `ilostat_occupational_wages.csv` (5,670,407 B)
- `oecd_regional_annual_wages.csv` (694,119 B)
- 2 World Bank metadata CSVs

**Integrity:** all 22 files listed in `data/external/integrity/preexisting_files_sha256.json` (recorded 2026-12-05T05:52:26Z) still match (`results/revision/r0_integrity.json`).

**Rebuilt:**

| Directory | Files |
|---|---|
| `ilostat_cze/` | 8 raw (EAR_EMTA / EAR_EMTM earnings, EMP_TEMP employment, dictionaries); 3 processed |
| `bls_oews/` | `oesm23nat.zip`; `bls_oews_2023_selected.csv` |
| `oecd_cze/` | 2 raw (REG_ECO B6N, WISE IDD); 5 processed |
| `occupation_mapping/mappings/` | `home_credit_to_isco08.csv`, `home_credit_to_soc.csv` |
| `occupation_wages/processed/` | `home_credit_occupation_wages.csv`, `mapping_applied.csv` |
| `macro_cze_processed/processed/` | annual and monthly tidy tables; `macro_cze_scenario_2014_2018.csv` |
| `features/` | 2 parquet files + `scenario_parameters.csv` |

**`macro_cze/raw/`** (15 files):
- CZSO CPI, plus schema;
- ECB MIR household lending rates (5 series);
- FRED CPI (4) and interbank rates (2);
- World Bank CZE CPI inflation (`FP.CPI.TOTL.ZG`) and lending rate (`FR.INR.LEND`).

**Missing for R3 and R2.4(b):**
- bank NPL ratio `FS.AST.NPER.ZS`;
- unemployment;
- any second or third country.

Occupation benchmarks exist for CZE (ILOSTAT) and the US (BLS) only. The World Bank API is public (no account).

## 2. Literature baselines (FB3)

### 2.1 `src/reproduce_papers.py` (246 lines)

**Run status (corrected 2026-12-24).** A full run exists, but it is pre-audit and therefore UNVERIFIED under the hard rules.
- Outputs: `results/paper_oof_predictions/` (18 OOF CSVs, written 2026-12-02 21:00 "without external" and 2026-12-03 00:10 "with external"), `results/paper_reproduction_comparison.csv` and `results/paper_thin_file_audit.csv`. All are byte-identical to the copies in `results_backup_pre_p0/`.
- That run predates the OC-SVM held-out boundary fix (commit 2ec38a0, 2026-12-05, P0-03).
- It used an inline `StratifiedKFold(5, shuffle, seed 42)`. `src/folds.py` / `folds.csv` arrived later (commit 9ea4277, 2026-12-03 14:19), so fold identity is unconfirmed.
- Pre-audit AUROC without external data (`paper_reproduction_comparison.csv`, fold mean ± SD): P1 OC-SVM 0.554…; P2 RU-BMA-LGB 0.7732; P3 XGBoost + SMOTE 0.7745 ± 0.0042; P4 class-weighted LightGBM 0.7727 ± 0.0045; P4 SMOTE GB 0.7446; P5 SMOTE RF 0.7391; P5 SMOTE DT 0.5444; P5 SMOTE XGBoost 0.7650.
- The post-fix rerun (R5) was dropped on 2026-12-05 and is reopened by FB3. No run directory exists under `results/runs/` or `results/smoke/`.

**9 configurations:**
- P1 Song 2023: OC-SVM + adaptive boundary
- P2 Weng 2025: RU-BMA-LGB
- P3 Monje 2026: XGBoost + SMOTE; k-NN
- P4 Zhang 2025: class-weighted LightGBM; SMOTE + gradient boosting
- P5 Kang 2025: SMOTE + random forest / decision tree / XGBoost

**Protocol in the code:**
- Fixed folds (`get_folds`).
- Application table only, with the legacy A/B/C external toggle, so every method runs twice (without / with external).
- Per outer fold: `FoldCategoricalEncoder` + `LeakFreePreprocessor` (robust scaling, importance-weighted **top-80** selection).
- SMOTE fold-local on the **full** outer-train fold. The 40k cap is the teammate's SMOTENC, not this code.
- OC-SVM on ≤ 12,000 class-0 rows, with a logistic boundary fitted on held-out detector scores.
- RU-BMA: 3 undersampled (0.5) LightGBM models weighted by inner Brier loss.
- k-NN: k = 51, distance-weighted, reference set ≤ 20,000 rows.
- GB / RF: 150 trees.
- Writes per-method OOF CSVs (`SK_ID_CURR, TARGET, PREDICTION`), so results can be paired with U1 and st7.

**Gaps against R5.3:**
- (a) The U1 696-column matrix is not an input option yet. It would need a loader for the fold-safe cached matrices `results/push/cache/fold{k}_*`.
- (b) The application-only arm exists, but with top-80 selection.
- P1 has no NSGA-II.

### 2.2 Teammate suite: `tables/teammate_stage1_4/{SOURCE.md, summary_key_columns.csv}`

5-fold means transcribed from team chat on 2026-12-05. Examples (pooled OOF AUROC):

| Configuration | OOF AUROC |
|---|---|
| LightGBM baseline (1,941 model features from 1,801 raw) | 0.789722 |
| multi-RUS LightGBM | 0.790935 |
| SMOTENC with the 40k-row cap | 0.761430 |
| application-only LightGBM | 0.760210 |

**Still open** (`SOURCE.md`):
- Are the folds the same as ours?
- Are the target encodings fold-safe?
- No OOF predictions, fold file or code are in the repo, so no paired test is possible yet.

### 2.3 Papers

- No P1–P5 PDF is in the repo, and there are no bibliography entries for them.
- Table 12 (`report/latex/sections/05_experimental_setting.tex:121-125`) carries `\todo{full IEEE reference}`, `\todo{from paper}` and `\todo{from paper, with page}` for every row.
- Only the journals are known: P1 *Inf. Sci.* 2023, P2 *Res. Int. Bus. Financ.* 2025, P3 *Comput. Econ.* 2026, P4 *Systems* 2025, P5 *JIWE* 2025.
- R5.1 and R5.2 need the PDFs.

## 3. Timings (R0 item 3)

### 3.1 Earlier measurements on this machine

Hardware per `run_meta.json`: i7-12700, 12 cores / 20 threads, 39.65 GB RAM.

| What | `n_jobs` | Per fold | 5 folds | Source | Caveat |
|---|---|---|---|---|---|
| Default LightGBM (300 trees), E2, 696 cols, fit only | 6 | 82.3 s (mean) | 411.4 s | `results/runs/20261205T113854Z_run_experiments_baselines/fold_metrics.csv` (`Fit_seconds`) | ran beside 2 other jobs (Checkpoint C, 3 in parallel) |
| U1 (tuned LightGBM, LR 0.02, early stopping + refit), 696 cols, fit only | 6 | 1,238.7 s (mean) | 6,193.5 s | same file | same |
| R3 arm, encoder + fit | 6 | – | 1,389.7–2,308.1 s per arm | R3 `summary.json` | same |
| U1-protocol LightGBM, cached push matrix, 1,531 cols, LR 0.05 | 16 | 187.6 s (fold 1) | – | `results/push/runs/s_y_ll2r/metrics.csv` | – |
| Same, 1,541 cols, LR 0.02 | 16 | 319–510 s | – | `results/push_queue13.log` (ko_f5_pm) | – |

### 3.2 Fresh timing, run alone (done 2026-12-24)

`scripts/revision/r0_timing.py` measures two things:
- **(A)** R3 arm I over 5 folds, with encoder, fit and predict timed separately per fold, plus a parity check against R3 arm I's OOF.
- **(B)** One fold of U1 on the cached U1 matrix, plus a parity check against the U1 seed-42 OOF.

It is queued as `results/push/queue_r0.sh` to run alone right after refit Phase 1. The user decided that revision runs go first, so the refit Phase 2 and cf-screen waiters (queue15, queue16) were stopped (`results/push_queue15.log`, `results/push_queue16.log`). They will be re-chained after R1.

Output:
- `results/runs/<stamp>_r0_timing/` (`timing.json`, `run_meta.json`);
- `results/revision_r0_timing.log`.

Run `results/runs/20261224T083440Z_r0_timing/` (`timing.json`): n_jobs 16, 16:34–17:13 on 2026-12-24. No other job of ours was running; the user's app was. Wall time 2,345.5 s.

| Step | Per fold | Total |
|---|---|---|
| Load + features (once) | – | 605.9 s |
| (A) Encoder (FoldCategoricalEncoder + preprocessing), 676 cols | 262.9–276.8 s (mean 270.9) | 1,354.5 s |
| (A) Default LightGBM fit (300 trees) | 39.2–47.6 s | 208.1 s |
| (A) Predict | 0.6–0.7 s | 3.1 s |
| (B) U1 fold 1 fit (696 cols, early stopping + refit, 1,989 trees) | 168.2 s | – |
| (B) U1 fold 1 predict | 3.1 s | – |

Parity (both exact up to float rounding):
- (A) pooled AUROC 0.7847898 = R3 arm I; max |OOF diff| 1.1e-16.
- (B) fold-1 AUROC 0.786512 = U1 seed 42; max |OOF diff| 1.0e-16.

Consequences:
- **Risk 4 is settled.** Five default fits take 3.5 min (208.1 s) once the encoded matrices exist. One arm with its own encoding takes about 26 min (1,565.7 s). R1 therefore encodes each arm once per fold and reuses the encoding for the 10 seeds.
- **Gate.** `scripts/revision/r1_gate.py` projected R1 at 9.37 h against the 13 h ceiling and started it at 17:14 (`results/revision/r1_projection.json`, `results/revision_r1_gate.log`).
- **Observed pace.** Loading ended at 17:25 (`results/external_v2/ids.npy`). Folds 1 and 2 finished at 18:58 and 20:36 (`results/external_v2/fold{1,2}_preds.npz`), so each fold took 1 h 33 min and 1 h 38 min. The projection allows 1 h 41 min per fold: encodings, default fits, R1.4 E2/U1/logistic and WoE add up to 30,413.8 s, divided by 5 folds. R1 is on track.

## 4. Existing assets for later phases

These paths exist; their content was not re-checked in R0.

| Phase | Path |
|---|---|
| R2.1 learning curve | `results/runs/20261206T121253Z_b_learning_curve/` (U1 vs LightGBM at 5–100 %); `scripts/push/learning_curve.py` |
| R2.2 subgroups, N1 | `results/runs/20261205T161652Z_findings_h7_fairness/`; `results/runs/20261206T014254Z_posthoc_full/`; `results/runs/20261205T125721Z_findings_f2_ext_source_dependence/` (thin-file) |
| R3 (LGD cells, profit curve) | `results/runs/20261206T014317Z_u8_profit_curve_full/` (U1-based) |
| st7 (final model) | `results/push/stack/st7/` (summary, submission); member OOF under `results/push/runs/<tag>/` |

## 5. Open risks

1. **`src/features_v2.py` (line 53) uses test applicants' rows.** It picks the category-share levels by frequency over the relational rows of train **and** test applicants. This is label-free, but test rows influence which columns exist, while the docstring says "no cross-applicant statistics". It touches every st7 member that uses v2. **Checked 2026-12-24** (`scripts/revision/r0_features_v2_levels.py` → `results/revision/r0_features_v2_levels.json`):
   - All 19 categorical columns have at most 28 levels, so the top-30 cut never changes.
   - 18 of 19 columns have identical level sets under train-only selection.
   - The one difference is `previous_application.NAME_GOODS_CATEGORY = 'House Construction'`, which occurs in 1 row, belonging to a non-train applicant. It creates the dummy `p2_NAME_GOODS_CATEGORY_House_Construction`, which is 0 for all 307,511 training applicants and non-zero for 1 test applicant (`results/push/features_v2.parquet`).
   - A column that is constant on the training rows cannot be used by any fitted split, so no test information enters any model. The only effect is one extra column, which can shift column sampling (seed-like noise).
   - Report wording: "test rows were never used for fitting; one all-zero dummy column exists because category levels were listed over train and test rows".
2. **Two Python environments.** The `src/` pipeline and R3 used `.venv` (3.14.0, scikit-learn 1.9.1, numpy 2.5.5); the push pipeline and st7 used system Python (3.11.7, scikit-learn 1.9.0, numpy 2.3.5). Both have LightGBM 4.7.0. Runs log their environment through `make_run_dir`.
3. **`reports/external_data_audit.md` §8 is stale** (the comparison ran on 2026-12-05).
4. **The plan's estimate of "3–4 min per default-LightGBM 5-fold run"** holds only if the encoded matrices are cached per arm and fold. The R3 history with the encoder included was 23–38 min per arm. *Settled (§3.2):* 3.5 min of fitting, or about 26 min with the arm's own encoding.
5. **CPU is booked.** Refit Phase 2 (~5 h, only if Phase 1 passes) and the cf screen (~40 min) are queued after the timing, so revision runs would start after them unless re-prioritised. *Resolved:* the user put the revision runs first. Refit Phase 1 then decided that Phase 2 does not run: C − A on TL2 was +0.00022 [−0.00022, +0.00065], p 0.325 (`results/push/analysis/refit_proxy.json`). queue15 will exit at its check, and the cf screen (queue16) runs after R1.
6. **R5 was dropped on 2026-12-05** (the teammate's suite was used instead). FB3 reopens it. The pre-audit paper outputs in `results/` must not be cited as results; R5.3 reruns them.
7. **Disk: C: has 7.3 GB free (97 % used).** `results/` is 11 GB, of which `results/push/cache` is 4.7 GB. R1 therefore keeps encoded matrices in memory one fold at a time rather than caching them. Refit Phase 2 and the cf screen also write fold matrices. Any cleanup needs the user's approval.
8. **The deployed models already contain the legacy external columns.** `src/predict_kaggle.py:376-377` calls `add_external_features` with its default sources (A, B, C; the run log records `external_sources="A,B,C"`). The push cache that every st7 LightGBM member starts from (`results/push/cache/fold1_names.json`, 696 columns) holds all 10 legacy columns and their `is_missing_` flags. So U1, f5_v3 and st7 are "I + All_legacy" models, not internal-only. The report's external-data wording must say this. Also, R1.4's st7 re-stack (f5_v3 inputs + All_rebuilt block) measures rebuilt data *on top of* legacy data.
9. **The encoder's EXT_SOURCE imputers read every numeric column** (`src/preprocessing.py`, `_regression_predictors`). Adding external columns therefore also changes `EXT_SOURCE_{1,2,3}_oof_imputed` and `_oof_residual`: 6 of 676 internal columns in the 2 % smoke, `results/smoke/external_v2_smoke/verify_fold1.json`. External data has an indirect channel. R1 now encodes every arm in full (config amendment 1). On full-data fold 1 (`results/external_v2/encoding_diff_fold1.json`), 4 of 676 internal columns differ in every arm except C_rebuilt (676/676 identical): `EXT_SOURCE_{1,2}_oof_imputed` and `_oof_residual`. The largest max |diff| is 0.090 (B_rebuilt / All_rebuilt) and the smallest is 0.003 (C_legacy).

## 6. Decisions needed at Checkpoint R0

1. **R1 arm list:** drop `I+A` (identical to `I` once constants are removed) and split C into legacy and rebuilt? *Decided:* yes ("yes revision runs first, drop I+A and split C"). The arms are I, B_legacy, B_rebuilt, C_legacy, C_rebuilt, All_legacy, All_rebuilt.
2. **Priority:** revision runs before or after refit Phase 2 and the cf screen? *Decided:* revision runs first. At Checkpoint R1: "yes start R1 after the timing, keep U1".
3. **P1–P5 PDFs:** provide them, or approve looking up the references online. Paywalled full texts may not be reachable. *Open.*
4. **Teammate:** request their OOF predictions (`SK_ID_CURR, fold, oof`) and their fold assignment. *Open.*
