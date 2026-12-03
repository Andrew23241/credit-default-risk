# P0-02 External Data Validity Audit

Date: 2026-12-03. Status: complete. All numbers below come from `results/external_validity.csv` and `results/external_validity_env.json`, written by `scripts/audit_external_validity.py` (one full-data run, 575 s), unless a line names another source.

Environment: Python 3.14.0, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, seed 42.

## 1. Bottom line

None of the 10 external-derived features adds univariate signal beyond the internal feature it is built from.

- **A (World Bank CPI):** all three columns are constant (one unique value; mutual information 0; AUROC 0.500).
- **C (OECD wages):** the benchmark column is constant. `net_disposable_income_after_col` is an exact monotone transform of `AMT_INCOME_TOTAL − AMT_ANNUITY` (Spearman = 1.000). The C × internal ratio is weaker than the plain internal ratio.
- **B (ILOSTAT wages):** two columns take only 3 values that are fully determined by `OCCUPATION_TYPE`. They score **lower** than `OCCUPATION_TYPE` itself (AUROC 0.519 vs 0.575). The ratio features are no better than their internal base.

The existing LightGBM external ablation runs differ by at most 0.0004 AUROC. That spread comes from random column sampling, not from the external data (§6).

There is one side effect that is not about external data at all. Because `add_external_features` zero-fills every column whose name starts with `ext_`, it also overwrites missing values in **11 internal `EXT_SOURCE`-derived columns**: 172 to 197,769 NaN values per column become 0. This happens in every configuration, including "Internal Only".

## 2. Method

| Step | Detail |
|---|---|
| Data | `src.data_loader.load_application(sample_frac=1.0)`: 307,511 rows, default rate 0.0807. Then `src.external_data.add_external_features(..., sources=("A","B","C"))`. The script asserts the row count and `SK_ID_CURR` order are unchanged. |
| Features audited | The 10 columns that `external_data.py` creates (lines 106–141). It also audits the 11 internal `ext_source_*` columns (built in `data_loader.py:540-550`) that the zero-fill rule at `external_data.py:148-156` touches. |
| Coverage | 100 × (non-null rows − rows whose 0 is a NaN→0 fill) / n. To find the filled zeros, the script recomputes each formula in float64 with NaN preserved. The recomputed values match the module output (max relative error ≤ 1.2e-7). |
| Flags | `CONSTANT`: n_unique ≤ 1. `NEAR_CONSTANT`: top-value share > 0.99. `MONOTONE_TRANSFORM_OF_INTERNAL`: \|Spearman\| > 0.99 with the numeric base feature. `DETERMINISTIC_FUNCTION_OF_SINGLE_INTERNAL`: exactly one value per category of the base feature (used for a categorical base). |
| Mutual information (MI) | `mutual_info_classif` on a **100,000-row stratified subsample** (`train_test_split(stratify=TARGET, random_state=42)`). Features with ≤ 20 unique values are treated as discrete. Otherwise the kNN estimator is used (n_neighbors = 3, NaN → median). |
| AUROC | `roc_auc_score` on all 307,511 rows. `auroc_max = max(auc, 1 − auc)`. The categorical base `OCCUPATION_TYPE` is scored with 5-fold out-of-fold (OOF) target-rate encoding (seed 42), so it gets a comparable univariate AUROC. |
| Incremental value | `delta_auroc_max_vs_base` = external feature AUROC_max − internal base AUROC_max. |
| Spearman with base | Computed against the internal feature each column is derived from. For `OCCUPATION_TYPE` it uses alphabetical category codes. That code is target-free but arbitrary, so ρ = 0.43 there carries no meaning. The functional-dependency flag is the meaningful test. |

## 3. Provenance: source, join key and time alignment

| Source | Raw file (data/external) | What the code extracts | Join key | Time alignment | Honest limitation |
|---|---|---|---|---|---|
| A. World Bank WDI `FP.CPI.TOTL.ZG` | `world_bank_macro_cpi.csv` (266 countries/aggregates, 1960–2025) | Mean and std of inflation pooled over **all countries and aggregates × 2010–2018**. Stress index = mean + std (`external_data.py:10-27`). | **None.** One scalar is broadcast to every row (`:106-109`). | Fixed window 2010–2018. No row-level alignment. | Home Credit has no country field and no calendar date, only relative `DAYS_*`. The pooled global CPI includes hyperinflation economies, so the std (12.4) is larger than the mean (4.74). The applicant population (understood to be mainly CIS/Kazakhstan, which is an assumption, not in the data) is not targeted. |
| B. ILOSTAT average hourly earnings by occupation skill level | `ilostat_occupational_wages.csv` (10 countries: Bolivia, Colombia, Dominican Rep., Ecuador, Mauritius, Mexico, Peru, Philippines, USA, Uruguay; 2001M07–2026M09) | Median and std of `obs_value` by skill level (high = ISCO 3–4, medium = 2, low = 1), **pooled over 10 local currencies** (BOB, COP, DOP, USD, MUR, MXN, PEN, PHP, UYU) and all periods (`:30-61`). | `OCCUPATION_TYPE` → 3 regex buckets (`:113-117`). Missing occupation (31.3% of rows) → "nan" string → **low** bucket. | None. All periods are pooled. | The median of wages in 10 different currencies has no economic unit. Kazakhstan and Russia are not in the file. The regex buckets are coarse; for example, "Core staff", "Accountants" and "Managers" all map to high. |
| C. OECD average annual wages | `oecd_regional_annual_wages.csv` (42 areas, 2000–2025; despite the file name these are **national**, not regional) | One median of `OBS_VALUE` over **all rows, mixing units** (USD_PPP, EUR, AUD, CAD, CHF, JPY, KRW, ...) and price bases (constant and current) (`:64-75`). Result: 55,834.83. | **None.** One scalar is broadcast (`:126-128`). | None. All years are pooled. | The number is a median over mixed currencies, so it is not a PPP benchmark. It is also not a cost-of-living measure, despite the "+Cost-of-Living" label. Subtracting it from Home Credit income, which is in an unknown local currency, gives a negative value for 7.6% of rows. |

## 4. Full results table (`results/external_validity.csv`)

| feature | group | coverage % | n_unique | variance | top share | flag | MI | AUROC raw | AUROC max | internal base | Spearman w/ base | base AUROC max | Δ vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ext_cpi_mean | A | 100 | 1 | 0 | 1.000 | CONSTANT | 0 | 0.500 | 0.500 | none | — | — | — |
| ext_cpi_volatility | A | 100 | 1 | 0 | 1.000 | CONSTANT | 0 | 0.500 | 0.500 | none | — | — | — |
| ext_macro_stress_index | A | 100 | 1 | 0 | 1.000 | CONSTANT | 0 | 0.500 | 0.500 | none | — | — | — |
| ext_occ_wage_index | B | 100 | 3 | 2.75e3 | 0.557 | LOW_CARD(3), DETERMINISTIC_FN(OCCUPATION_TYPE) | 0.00133 | 0.481 | 0.519 | OCCUPATION_TYPE (OOF target-rate) | 0.43 (arbitrary code) | 0.575 | **−0.056** |
| ext_occ_wage_volatility | B | 100 | 3 | 1.25e6 | 0.557 | LOW_CARD(3), DETERMINISTIC_FN(OCCUPATION_TYPE) | 0.00133 | 0.481 | 0.519 | OCCUPATION_TYPE | 0.43 (arbitrary code) | 0.575 | **−0.056** |
| applicant_income_to_ext_occ_ratio | B | 100 | 3,406 | 2.18e7 | 0.066 | OK (but within each bucket \|ρ\| with income = 1.000) | 0.00083 | 0.518 | 0.518 | AMT_INCOME_TOTAL | 0.60 | 0.519 | −0.001 |
| ext_oecd_annual_wage_benchmark | C | 100 | 1 | 0 | 1.000 | CONSTANT | 0 | 0.500 | 0.500 | none | — | — | — |
| net_disposable_income_after_col | C | 100 | 59,861 | 5.51e10 | 0.003 | MONOTONE_TRANSFORM_OF_INTERNAL | 0.00394 | 0.480 | 0.520 | AMT_INCOME_TOTAL − AMT_ANNUITY | **1.000** | 0.520 | 0.000 |
| ext_source_mean_x_occ_wage_ratio | B × int. | 99.94 | 305,187 | 2.40e6 | 0.0006 | NAN_FILLED_WITH_0(172) | 0.00683 | 0.402 | 0.598 | ext_source_mean × AMT_INCOME_TOTAL | 0.69 | 0.644 | −0.046 (−0.118 vs ext_source_mean alone, 0.7165) |
| annuity_to_net_disposable_income | C × int. | 99.996 | 122,141 | 5.20e3 | 0.003 | NAN_FILLED_WITH_0(12) | 0.00558 | 0.515 | 0.515 | AMT_ANNUITY / (INCOME − ANNUITY) | 0.57 | 0.519 | −0.004 |

**Bucket values** (from `external_validity_env.json`):

| Bucket | Wage index | Volatility | Share of rows | Default rate |
|---|---|---|---|---|
| high | 172.39 | 4,358.0 | 25.6% | 6.12% |
| medium | 62.89 | 2,106.4 | 18.7% | **10.31%** |
| low | 49.31 | 1,717.0 | 55.7% | 8.22% (includes the 31.3% with missing occupation, whose default rate is 6.51%) |

Default risk is therefore not monotone in the wage index. The medium bucket has the highest default rate, and sending missing occupations to "low" mixes a low-risk group into it.

**Scalar values:** `ext_cpi_mean` = 4.7444, `ext_cpi_volatility` = 12.4005, `ext_macro_stress_index` = 17.1449, `ext_oecd_annual_wage_benchmark` = 55,834.83.

### 4.1 Side effect: internal columns zero-filled because of the `ext_` prefix

`external_data.py:148-156` collects every column that starts with `ext_` and replaces NaN with 0. That also catches 11 internal columns from `data_loader.py:540-550`. The rule runs for **every** `sources` setting, including `()`, which is "Internal Only".

| Internal column | NaN → 0 rows | Coverage % |
|---|---|---|
| ext_source_mean / min / max | 172 | 99.94 |
| ext_source_std | 36,909 | 88.00 |
| ext_source_1_2_product / ratio | 173,589 | 43.55 |
| ext_source_1_3_product / ratio | 197,769 | 35.69 |
| ext_source_2_3_product / ratio | 61,395 | 80.03 |

After the fill, a 0 product means "missing" but is ordered as "worst score". On the full dataset, the AUROC of `ext_source_1_3_product` is 0.544. Restricted to the 35.7% of rows where it is non-null, its AUROC is 0.723. The two figures cover different populations, so read them as a sign of distortion, not as a measured loss.

Tree models can still isolate the 0. The distance and prototype models and logistic regression see it as a real value, because the fold median imputer never sees a NaN. This is a P1 data-quality item in the preprocessing path. It is not an external-data validity issue.

## 5. Flagged features

- **CONSTANT (drop):** `ext_cpi_mean`, `ext_cpi_volatility`, `ext_macro_stress_index`, `ext_oecd_annual_wage_benchmark`.
- **Deterministic coarsening of one internal feature (drop or replace):** `ext_occ_wage_index` and `ext_occ_wage_volatility` (3 values, one per bucket; one is an affine relabelling of the other).
- **Monotone transform of internal features:** `net_disposable_income_after_col` (Spearman 1.000 with `INCOME − ANNUITY`). `applicant_income_to_ext_occ_ratio` is income rescaled by one of 3 constants (\|ρ\| = 1.000 within each bucket).
- **Interactions with no gain over their internal base:** `ext_source_mean_x_occ_wage_ratio` and `annuity_to_net_disposable_income`. The latter also flips sign and explodes when net income ≤ 0 (7.6% of rows; range −6,203 to 13,839).

## 6. Existing LightGBM external ablation (OOF files)

AUROC computed in this audit from `results/oof_predictions/*.csv` with `roc_auc_score`. The figures were reproduced in a separate inline check and match.

| OOF file | rows | AUROC | md5 | note |
|---|---|---|---|---|
| lightgbm_internal_only.csv | **15,375** | 0.7393 | 4bc74c8a… | Overwritten by the 5% smoke run (Phase 0), so it is **not comparable** |
| lightgbm_+macro.csv | 307,511 | 0.77265 | b95dfe3f… | Adds only 3 constant columns |
| lightgbm_+occupation.csv | 307,511 | 0.77283 | 835a7722… | |
| lightgbm_+cost-of-living.csv | 307,511 | 0.77301 | 31ef89c7… | |
| lightgbm_+all_3_external_sources.csv | 307,511 | 0.77271 | 901b9241… | **Byte-identical** to `lightgbm_all_features.csv` |
| lightgbm_all_features.csv | 307,511 | 0.77271 | 901b9241… | |

- **No delta against Internal Only can be computed from these files.** The full-data internal-only OOF no longer exists.
- **The 4 full-data configurations span 0.77265–0.77301 (0.0004).** "+Macro" adds only constant columns, which a tree cannot split on, yet its predictions differ from the others by up to 0.27 per row. The cause is `colsample_bytree=0.8` (`traditional_models.py:32`): a different column count changes the random column subsets. So the spread measures random-number noise from column sampling, not any value from the external data.
- **The byte-identity is expected.** Both runs call `add_external_features` with A, B and C on the same folds, parameters and seed. It means the "+All 3" row is a duplicate run, not an independent check.

## 7. Fit to the problem (相符性 / 合理性), per source

**A. World Bank CPI.** Inflation is a plausible macro driver of credit default, because it erodes the real burden of repayments. Applying it would need a country and a time for each loan, and Home Credit provides neither: no country field, and only relative `DAYS_*` offsets with no anchor date. The implementation therefore collapses CPI to a single global constant over 2010–2018, which pools unrelated economies. A constant cannot change any model fit: MI = 0 and AUROC = 0.5. As implemented, the source is therefore unfit (不相符). It is mandatory only as a demonstration. The honest framing is a documented negative result. Its only defensible use is a scenario or stress-test overlay applied to predicted PD after scoring, not a model feature.

**B. ILOSTAT occupational wages.** This source is the closest conceptual fit, because occupation-level earnings are a reasonable proxy for income stability and expected income. In practice it fails on three counts:
1. **Units.** The medians pool 10 Latin-American, African, Asian and US labour markets in 9 currencies, so the numbers are not comparable across buckets in any economic unit.
2. **Join.** The join is a coarse 3-bucket regex on `OCCUPATION_TYPE` that sends the 31% of rows with missing occupation to "low".
3. **Signal.** The result is a 3-level relabelling of an internal column that loses information: AUROC 0.519 vs 0.575 for `OCCUPATION_TYPE`, and the risk ordering is not monotone (medium 10.3% > low 8.2% > high 6.1%).

It is reasonable (合理) in concept but invalid as built. To keep it, replace it with an ISCO-mapped, single-country (or PPP-converted) wage table joined on all 18 `OCCUPATION_TYPE` levels with explicit missing handling. Then evaluate `AMT_INCOME_TOTAL / occupation benchmark wage` as an income-plausibility ratio.

**C. OECD average annual wages.** The intended idea, disposable income after cost of living, fits underwriting affordability (DTI / residual income). This file does not deliver it:
- It contains national average wages, not cost-of-living data.
- The code takes one median over rows in mixed currencies and price bases.
- No country key exists to align it.

The resulting benchmark is a constant, and `net_disposable_income_after_col` is exactly `INCOME − ANNUITY` shifted by that constant (Spearman 1.000, Δ AUROC 0.000). The derived ratio is unstable when net income is ≤ 0. Verdict: not fit as implemented, and the "+Cost-of-Living" label is misleading. Replace it with a real living-cost or minimum-subsistence benchmark for the plausible market, or rename it and report it as a residual-income feature that is internal in substance.

## 8. Recommendations

| Source / feature | Recommendation |
|---|---|
| A: `ext_cpi_*`, `ext_macro_stress_index` | **Drop from models.** Report as a documented negative result (constant: no country or date key). Optionally reframe as a post-hoc PD stress scenario. |
| B: `ext_occ_wage_index`, `ext_occ_wage_volatility` | **Replace**: single-currency or PPP ILOSTAT table, ISCO mapping of all 18 occupations, separate "missing" level. Otherwise drop, because they lose information compared with `OCCUPATION_TYPE`. |
| B: `applicant_income_to_ext_occ_ratio`, `ext_source_mean_x_occ_wage_ratio` | Keep only after the B fix. Re-test against the internal base. As built, they add nothing (Δ −0.001 and −0.046 to −0.118). |
| C: `ext_oecd_annual_wage_benchmark` | **Drop** (constant, currency-mixed median). |
| C: `net_disposable_income_after_col`, `annuity_to_net_disposable_income` | **Reframe as internal** residual-income features, or replace C with a genuine cost-of-living benchmark. Guard net income ≤ 0. Stop labelling them "Cost-of-Living". |
| Zero-fill rule (`external_data.py:148-156`) | Restrict it to columns created by `add_external_features`. Today it zero-fills 11 internal `ext_source_*` columns. |
| Ablation | Re-run Internal Only, +A, +B, +C and +All with saved `folds.csv`, at least 3 seeds (or `colsample_bytree=1.0`), and DeLong / paired bootstrap on OOF predictions. Log to `results_master.csv`. Expect a null result for A and C, and report it honestly. Drop the duplicate "+All 3" equals "all_features" run, or label it as the same run. |
| Course requirement (external data is mandatory) | The current sources meet the letter of the requirement, not its substance. Present A and C as a rigorously documented null result with the reasons (no join key), and fix B as the one external source with a real join key. |
