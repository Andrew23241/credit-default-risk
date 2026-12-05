# External Data Audit and Rebuild (Track A)

Status: section 1 (the step A0 initial audit) was written 2026-12-03. Sections 2-8 were added 2026-12-05 and cover sources, downloads, processing, mapping, scenario parameters, feature validation and the comparison plan.

| Part | Tag |
|---|---|
| Downloads, processing, `ext2_` feature build and descriptive validation | **Implemented / Evaluated** (descriptive only) |
| Legacy-vs-rebuilt LightGBM comparison | **Planned**: the script exists and passed a smoke run; the full run is pending until the pilots finish (section 8) |
| `src/` training pipeline | **Not modified** |

## 1. Initial data audit

**Status: Evaluated.** This was a read-only inspection. Nothing under `data/raw/` was modified, and neither were the legacy files in `data/external/`.

Reproduce with:

```
.venv/Scripts/python.exe scripts/external/inspect_home_credit_columns.py [--json <path>]
```

The script reads `data/raw/application_train.csv`, `application_test.csv` and `bureau.csv` with `usecols` and reads the five legacy files in `data/external/`. It also re-tabulates `results/external_validity.csv` (the Phase 1 validity audit). Every table in 1.1-1.3 below is pasted verbatim from its stdout. Section 1.4 sets out what follows from them.

How `src/external_data.py` builds the legacy features:

- **Source A (lines 10-26, 106-110):** takes the pooled mean and std of annual CPI inflation over *all* World Bank countries and aggregates for 2010-2018, and broadcasts three scalars to every row.
- **Source B (lines 29-60, 112-124):** maps `OCCUPATION_TYPE` with regexes to three skill buckets (high / medium / everything else, including missing). It attaches the median and std of ILOSTAT hourly earnings pooled over all countries, currencies and periods.
- **Source C (lines 63-73, 126-133):** broadcasts one scalar, the median OECD average annual wage over all countries, years and units, and subtracts it from income.
- **Lines 148-156:** fill NaN with 0 in every column whose name starts with `ext_`. This also hits 11 internal `ext_source_*` columns.

No download or processing script for these files exists in the repo. The only related script is `scripts/audit_external_validity.py`, which audits them.

### 1.1 Legacy files in `data/external/` (read-only; must stay byte-identical)

| file | bytes | rows | cols | columns |
|---|---|---|---|---|
| ilostat_occupational_wages.csv | 5670407 | 16564 | 10 | ref_area.label, source.label, indicator.label, sex.label, classif1.label, time, obs_value, obs_status.label, note_indicator.label, note_source.label |
| Metadata_Country_API_FP.CPI.TOTL.ZG_DS2_en_csv_v2_64135.csv | 65232 | 265 | 6 | Country Code, Region, IncomeGroup, SpecialNotes, TableName, Unnamed: 5 |
| Metadata_Indicator_API_FP.CPI.TOTL.ZG_DS2_en_csv_v2_64135.csv | 454 | 1 | 5 | INDICATOR_CODE, INDICATOR_NAME, SOURCE_NOTE, SOURCE_ORGANIZATION, Unnamed: 4 |
| oecd_regional_annual_wages.csv | 694119 | 3103 | 30 | STRUCTURE, STRUCTURE_ID, STRUCTURE_NAME, ACTION, REF_AREA, Reference area, MEASURE, Measure, UNIT_MEASURE, Unit of measure, PAY_PERIOD, Pay period, PRICE_BASE, Price base, AGGREGATION_OPERATION, Aggregation operation, SEX, Sex, TIME_PERIOD, Time period, OBS_VALUE, Observation value, BASE_PER, Base p |
| world_bank_macro_cpi.csv | 259701 | 266 | 71 | Country Name, Country Code, Indicator Name, Indicator Code, 1960, 1961, 1962, 1963, 1964, 1965, 1966, 1967, 1968, 1969, 1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977, 1978, 1979, 1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999,  |

Key facts (computed):

- **ILOSTAT** (`ilostat_occupational_wages.csv`): 16564 rows; indicator 'Average hourly earnings of employees by sex and occupation (local currency)'; 10 countries (Bolivia, Plurinational State of; Colombia; Dominican Republic; Ecuador; Mauritius; Mexico; Peru; Philippines; United States of America; Uruguay); classification = 5 *skill-level* groups (no ISCO-08 codes); 10 distinct currencies in notes; time 2001M07..2026M09 (303 distinct periods). Czech Republic present: False.
- **OECD** (`oecd_regional_annual_wages.csv`): 3103 rows; dataflow ['OECD.ELS.SAE:DSD_EARNINGS@AV_AN_WAGE(1.0)']; 42 REF_AREA codes (aggregates: ['OECD']), sub-national (TL2/TL3) codes present: False; 25 units of measure; years 2000-2025. It is the *national* average-annual-wage dataset, not a regional dataset despite the file name.
- **World Bank** (`world_bank_macro_cpi.csv`): 266 country/aggregate rows; indicator ['FP.CPI.TOTL.ZG']; annual, 1960-2025. CZE annual inflation % 2014-2018: {'2014': 0.343989, '2015': 0.309365, '2016': 0.683504, '2017': 2.450534, '2018': 2.149495}. Two companion metadata CSVs (country, indicator) are also present.

### 1.2 Home Credit columns relevant to external joins

application_train: 307511 rows, default rate 0.0807; application_test: 48744 rows. Read with `usecols` only.

#### OCCUPATION_TYPE (18 categories + missing)

Missing: train 31.35%, test 32.01%.

| OCCUPATION_TYPE | train_n | train_% | default_rate | test_n | test_% |
|---|---|---|---|---|---|
| (missing) | 96391 | 31.3455 | 0.0651 | 15605 | 32.0142 |
| Laborers | 55186 | 17.9460 | 0.1058 | 8655 | 17.7560 |
| Sales staff | 32102 | 10.4393 | 0.0963 | 5072 | 10.4054 |
| Core staff | 27570 | 8.9655 | 0.0630 | 4361 | 8.9467 |
| Managers | 21371 | 6.9497 | 0.0621 | 3574 | 7.3322 |
| Drivers | 18603 | 6.0495 | 0.1133 | 2773 | 5.6889 |
| High skill tech staff | 11380 | 3.7007 | 0.0616 | 1854 | 3.8035 |
| Accountants | 9813 | 3.1911 | 0.0483 | 1628 | 3.3399 |
| Medicine staff | 8537 | 2.7762 | 0.0670 | 1316 | 2.6998 |
| Security staff | 6721 | 2.1856 | 0.1074 | 915 | 1.8772 |
| Cooking staff | 5946 | 1.9336 | 0.1044 | 894 | 1.8341 |
| Cleaning staff | 4653 | 1.5131 | 0.0961 | 656 | 1.3458 |
| Private service staff | 2652 | 0.8624 | 0.0660 | 455 | 0.9334 |
| Low-skill Laborers | 2093 | 0.6806 | 0.1715 | 272 | 0.5580 |
| Waiters/barmen staff | 1348 | 0.4384 | 0.1128 | 178 | 0.3652 |
| Secretaries | 1305 | 0.4244 | 0.0705 | 213 | 0.4370 |
| Realty agents | 751 | 0.2442 | 0.0786 | 138 | 0.2831 |
| HR staff | 563 | 0.1831 | 0.0639 | 104 | 0.2134 |
| IT staff | 526 | 0.1711 | 0.0646 | 81 | 0.1662 |

#### Missing OCCUPATION_TYPE by NAME_INCOME_TYPE (train)

| NAME_INCOME_TYPE | train_n | occ_missing_n | occ_missing_% | share_of_all_missing_% | default_rate_occ_missing | default_rate_occ_present |
|---|---|---|---|---|---|---|
| Working | 158774 | 24920 | 15.6953 | 25.8530 | 0.0906 | 0.0969 |
| Commercial associate | 71617 | 12297 | 17.1705 | 12.7574 | 0.0669 | 0.0765 |
| Pensioner | 55362 | 55357 | 99.9910 | 57.4296 | 0.0539 | 0.0000 |
| State servant | 21703 | 3787 | 17.4492 | 3.9288 | 0.0547 | 0.0582 |
| Unemployed | 22 | 22 | 100.0000 | 0.0228 | 0.3636 |  |
| Student | 18 | 5 | 27.7778 | 0.0052 | 0.0000 | 0.0000 |
| Businessman | 10 | 2 | 20.0000 | 0.0021 | 0.0000 | 0.0000 |
| Maternity leave | 5 | 1 | 20.0000 | 0.0010 | 0.0000 | 0.5000 |

#### Missing OCCUPATION_TYPE by NAME_EDUCATION_TYPE (train)

| NAME_EDUCATION_TYPE | train_n | occ_missing_n | occ_missing_% | share_of_all_missing_% | default_rate_occ_missing | default_rate_occ_present |
|---|---|---|---|---|---|---|
| Secondary / secondary special | 218391 | 71335 | 32.6639 | 74.0059 | 0.0692 | 0.0992 |
| Higher education | 74863 | 20726 | 27.6852 | 21.5020 | 0.0488 | 0.0554 |
| Incomplete higher | 10277 | 2366 | 23.0223 | 2.4546 | 0.0765 | 0.0873 |
| Lower secondary | 3816 | 1907 | 49.9738 | 1.9784 | 0.0766 | 0.1420 |
| Academic degree | 164 | 57 | 34.7561 | 0.0591 | 0.0175 | 0.0187 |

Pensioners: 55362 (occupation missing for 55357). DAYS_EMPLOYED == 365243 sentinel: 55374 rows (occupation missing for 55372). Of 96391 missing occupations, 41034 are NOT pensioners.

#### OCCUPATION_TYPE x NAME_EDUCATION_TYPE (train counts)

| OCCUPATION_TYPE | Academic degree | Higher education | Incomplete higher | Lower secondary | Secondary / secondary special |
|---|---|---|---|---|---|
| (missing) | 57 | 20726 | 2366 | 1907 | 71335 |
| Laborers | 9 | 6578 | 1587 | 730 | 46282 |
| Sales staff | 9 | 5562 | 1468 | 228 | 24835 |
| Core staff | 25 | 13313 | 1466 | 123 | 12643 |
| Managers | 37 | 11499 | 931 | 57 | 8847 |
| Drivers | 5 | 2050 | 491 | 249 | 15808 |
| High skill tech staff | 3 | 4655 | 585 | 31 | 6106 |
| Accountants | 8 | 5798 | 445 | 18 | 3544 |
| Medicine staff | 0 | 999 | 146 | 77 | 7315 |
| Security staff | 4 | 821 | 156 | 97 | 5643 |
| Cooking staff | 1 | 427 | 118 | 64 | 5336 |
| Cleaning staff | 2 | 250 | 49 | 108 | 4244 |
| Private service staff | 2 | 519 | 114 | 11 | 2006 |
| Low-skill Laborers | 1 | 81 | 30 | 92 | 1889 |
| Waiters/barmen staff | 0 | 179 | 94 | 17 | 1058 |
| Secretaries | 0 | 481 | 96 | 4 | 724 |
| Realty agents | 1 | 227 | 47 | 2 | 474 |
| HR staff | 0 | 357 | 36 | 0 | 170 |
| IT staff | 0 | 341 | 52 | 1 | 132 |

#### OCCUPATION_TYPE x NAME_INCOME_TYPE (train counts)

| OCCUPATION_TYPE | Businessman | Commercial associate | Maternity leave | Pensioner | State servant | Student | Unemployed | Working |
|---|---|---|---|---|---|---|---|---|
| (missing) | 2 | 12297 | 1 | 55357 | 3787 | 5 | 22 | 24920 |
| Laborers | 0 | 12763 | 1 | 1 | 1868 | 5 | 0 | 40548 |
| Sales staff | 0 | 11104 | 0 | 1 | 186 | 0 | 0 | 20811 |
| Core staff | 1 | 6528 | 2 | 0 | 6956 | 3 | 0 | 14080 |
| Managers | 7 | 8916 | 0 | 0 | 2142 | 0 | 0 | 10306 |
| Drivers | 0 | 4916 | 0 | 0 | 815 | 1 | 0 | 12871 |
| High skill tech staff | 0 | 3495 | 0 | 0 | 1033 | 0 | 0 | 6852 |
| Accountants | 0 | 3970 | 1 | 0 | 729 | 1 | 0 | 5112 |
| Medicine staff | 0 | 1036 | 0 | 1 | 2585 | 0 | 0 | 4915 |
| Security staff | 0 | 1559 | 0 | 0 | 380 | 0 | 0 | 4782 |
| Cooking staff | 0 | 1305 | 0 | 0 | 453 | 0 | 0 | 4188 |
| Cleaning staff | 0 | 892 | 0 | 2 | 261 | 0 | 0 | 3498 |
| Private service staff | 0 | 989 | 0 | 0 | 38 | 0 | 0 | 1625 |
| Low-skill Laborers | 0 | 370 | 0 | 0 | 25 | 2 | 0 | 1696 |
| Waiters/barmen staff | 0 | 386 | 0 | 0 | 53 | 1 | 0 | 908 |
| Secretaries | 0 | 343 | 0 | 0 | 264 | 0 | 0 | 698 |
| Realty agents | 0 | 324 | 0 | 0 | 9 | 0 | 0 | 418 |
| HR staff | 0 | 220 | 0 | 0 | 64 | 0 | 0 | 279 |
| IT staff | 0 | 204 | 0 | 0 | 55 | 0 | 0 | 267 |

#### REGION_POPULATION_RELATIVE

| index | n | missing | missing_pct | n_unique | min | max | median | n_zero | n_positive |
|---|---|---|---|---|---|---|---|---|---|
| train | 307511.000000 | 0.000000 | 0.000000 | 81.000000 | 0.000290 | 0.072508 | 0.018850 | 0.000000 | 307511.000000 |
| test | 48744.000000 | 0.000000 | 0.000000 | 81.000000 | 0.000253 | 0.072508 | 0.018850 | 0.000000 | 48744.000000 |

Distinct values: train 81, test 81; shared 80, test-only 1. Top 15 values cover 48.41% of train. The column is an anonymised, normalised population figure of the client's region; it identifies *a* region bucket but carries no country/NUTS/TL code, so it cannot be joined to OECD region IDs.

| REGION_POPULATION_RELATIVE | train_n | train_% | default_rate | test_n |
|---|---|---|---|---|
| 0.035792 | 16408 | 5.3357 | 0.0701 | 2582 |
| 0.046220 | 13442 | 4.3712 | 0.0493 | 2497 |
| 0.030755 | 12163 | 3.9553 | 0.0781 | 1991 |
| 0.025164 | 11950 | 3.8860 | 0.0877 | 1599 |
| 0.026392 | 11601 | 3.7725 | 0.0622 | 1805 |
| 0.031329 | 11321 | 3.6815 | 0.0814 | 1595 |
| 0.028663 | 11157 | 3.6282 | 0.0840 | 1740 |
| 0.019101 | 8694 | 2.8272 | 0.0744 | 1466 |
| 0.072508 | 8412 | 2.7355 | 0.0397 | 1565 |
| 0.020713 | 8066 | 2.6230 | 0.1050 | 1327 |
| 0.018850 | 7668 | 2.4936 | 0.0657 | 1288 |
| 0.020246 | 7178 | 2.3342 | 0.1187 | 1146 |
| 0.018634 | 7038 | 2.2887 | 0.0898 | 1116 |
| 0.022625 | 6943 | 2.2578 | 0.0781 | 1060 |
| 0.015221 | 6824 | 2.2191 | 0.0878 | 1085 |

#### REGION_RATING_CLIENT

| REGION_RATING_CLIENT | train_n | train_% | default_rate | test_n | test_% |
|---|---|---|---|---|---|
| 1 | 32197 | 10.4702 | 0.0482 | 5764 | 11.8250 |
| 2 | 226984 | 73.8133 | 0.0789 | 35356 | 72.5341 |
| 3 | 48330 | 15.7165 | 0.1110 | 7624 | 15.6409 |

#### REGION_RATING_CLIENT_W_CITY

| REGION_RATING_CLIENT_W_CITY | train_n | train_% | default_rate | test_n | test_% |
|---|---|---|---|---|---|
| -1 | 0 |  |  | 1 | 0.0021 |
| 1 | 34167 | 11.1108 | 0.0484 | 6175 | 12.6682 |
| 2 | 229484 | 74.6263 | 0.0792 | 35776 | 73.3957 |
| 3 | 43860 | 14.2629 | 0.1140 | 6792 | 13.9340 |

Agreement REGION_RATING_CLIENT == _W_CITY: 98.14% of train rows.

| REGION_RATING_CLIENT | 1 | 2 | 3 |
|---|---|---|---|
| 1 | 32197 | 0 | 0 |
| 2 | 1248 | 225736 | 0 |
| 3 | 722 | 3748 | 43860 |

#### Relative-time columns (days before application; no absolute date exists)

| index | n | missing | missing_pct | n_unique | min | max | median | n_zero | n_positive |
|---|---|---|---|---|---|---|---|---|---|
| train.DAYS_ID_PUBLISH | 307511.00 | 0.00 | 0.00 | 6168.00 | -7197.00 | 0.00 | -3254.00 | 16.00 | 0.00 |
| test.DAYS_ID_PUBLISH | 48744.00 | 0.00 | 0.00 | 5880.00 | -6348.00 | 0.00 | -3234.00 | 5.00 | 0.00 |
| train.DAYS_LAST_PHONE_CHANGE | 307511.00 | 1.00 | 0.00 | 3773.00 | -4292.00 | 0.00 | -757.00 | 37672.00 | 0.00 |
| test.DAYS_LAST_PHONE_CHANGE | 48744.00 | 0.00 | 0.00 | 3579.00 | -4361.00 | 0.00 | -863.00 | 5801.00 | 0.00 |
| bureau.DAYS_CREDIT | 1716428.00 | 0.00 | 0.00 | 2923.00 | -2922.00 | 0.00 | -987.00 | 25.00 | 0.00 |

bureau.csv: 1716428 rows for 305811 applicants; train applicants with any bureau record 85.69%, test 86.82%. `n_zero` counts rows where the event happened on the application day (possible placeholder/sentinel); no column has positive values.

### 1.3 Legacy external features: constant / low-cardinality / duplicated / poorly matched

Source: `results/external_validity.csv` (written by `scripts/audit_external_validity.py`, full data). Rows with source_group `collateral` are internal EXT_SOURCE features zero-filled by the legacy `ext_` rule.

| feature | source_group | n_unique | coverage_pct | zero_filled_rows | flag | auroc_max | base_feature | base_auroc_max | delta_auroc_max_vs_base | spearman_with_base |
|---|---|---|---|---|---|---|---|---|---|---|
| ext_cpi_mean | A | 1 | 100.0000 | 0 | CONSTANT | 0.5000 | none (no internal counterpart; scalar) |  |  |  |
| ext_cpi_volatility | A | 1 | 100.0000 | 0 | CONSTANT | 0.5000 | none (no internal counterpart; scalar) |  |  |  |
| ext_macro_stress_index | A | 1 | 100.0000 | 0 | CONSTANT | 0.5000 | none (no internal counterpart; scalar) |  |  |  |
| ext_occ_wage_index | B | 3 | 100.0000 | 0 | LOW_CARDINALITY(3)\|DETERMINISTIC_FUNCTION_OF_SINGLE_INTERNAL(OCCUPATION_TYPE) | 0.5190 | OCCUPATION_TYPE (alphabetical cat code, target-free; NaN=-1) | 0.5747 | -0.0556 | 0.4321 |
| ext_occ_wage_volatility | B | 3 | 100.0000 | 0 | LOW_CARDINALITY(3)\|DETERMINISTIC_FUNCTION_OF_SINGLE_INTERNAL(OCCUPATION_TYPE) | 0.5190 | OCCUPATION_TYPE (alphabetical cat code, target-free; NaN=-1) | 0.5747 | -0.0556 | 0.4321 |
| applicant_income_to_ext_occ_ratio | B | 3406 | 100.0000 | 0 | OK | 0.5178 | AMT_INCOME_TOTAL | 0.5191 | -0.0013 | 0.6015 |
| ext_oecd_annual_wage_benchmark | C | 1 | 100.0000 | 0 | CONSTANT | 0.5000 | none (no internal counterpart; scalar) |  |  |  |
| net_disposable_income_after_col | C | 59861 | 100.0000 | 0 | MONOTONE_TRANSFORM_OF_INTERNAL | 0.5200 | AMT_INCOME_TOTAL - AMT_ANNUITY | 0.5200 | 0.0000 | 1.0000 |
| ext_source_mean_x_occ_wage_ratio | B x internal | 305187 | 99.9441 | 172 | NAN_FILLED_WITH_0(172) | 0.5980 | ext_source_mean * AMT_INCOME_TOTAL | 0.6442 | -0.0462 | 0.6941 |
| annuity_to_net_disposable_income | C x internal | 122141 | 99.9961 | 12 | NAN_FILLED_WITH_0(12) | 0.5151 | AMT_ANNUITY / (AMT_INCOME_TOTAL - AMT_ANNUITY) | 0.5194 | -0.0044 | 0.5680 |
| ext_source_mean | collateral | 296027 | 99.9441 | 172 | NAN_FILLED_WITH_0(172) | 0.7163 | ext_source_mean before add_external_features (NaN kept; AUROC on non-null rows) | 0.7165 | -0.0002 | 1.0000 |
| ext_source_std | collateral | 267942 | 87.9975 | 36909 | NAN_FILLED_WITH_0(36909) | 0.5216 | ext_source_std before add_external_features (NaN kept; AUROC on non-null rows) | 0.5486 | -0.0269 | 1.0000 |
| ext_source_min | collateral | 138985 | 99.9441 | 172 | NAN_FILLED_WITH_0(172) | 0.6908 | ext_source_min before add_external_features (NaN kept; AUROC on non-null rows) | 0.6910 | -0.0002 | 1.0000 |
| ext_source_max | collateral | 120806 | 99.9441 | 172 | NAN_FILLED_WITH_0(172) | 0.6860 | ext_source_max before add_external_features (NaN kept; AUROC on non-null rows) | 0.6862 | -0.0002 | 1.0000 |
| ext_source_nan_count | collateral | 4 | 100.0000 | 0 | OK | 0.5259 | ext_source_nan_count before add_external_features (NaN kept; AUROC on non-null rows) | 0.5259 | 0.0000 | 1.0000 |
| ext_source_1_2_product | collateral | 133592 | 43.5503 | 173589 | NAN_FILLED_WITH_0(173589) | 0.5521 | ext_source_1_2_product before add_external_features (NaN kept; AUROC on non-null rows) | 0.6982 | -0.1461 | 1.0000 |
| ext_source_1_2_ratio | collateral | 133518 | 43.5503 | 173589 | NAN_FILLED_WITH_0(173589) | 0.5214 | ext_source_1_2_ratio before add_external_features (NaN kept; AUROC on non-null rows) | 0.5246 | -0.0032 | 1.0000 |
| ext_source_1_3_product | collateral | 109349 | 35.6872 | 197769 | NAN_FILLED_WITH_0(197769) | 0.5444 | ext_source_1_3_product before add_external_features (NaN kept; AUROC on non-null rows) | 0.7230 | -0.1786 | 1.0000 |
| ext_source_1_3_ratio | collateral | 109298 | 35.6872 | 197769 | NAN_FILLED_WITH_0(197769) | 0.5174 | ext_source_1_3_ratio before add_external_features (NaN kept; AUROC on non-null rows) | 0.5098 | 0.0076 | 1.0000 |
| ext_source_2_3_product | collateral | 243197 | 80.0349 | 61395 | NAN_FILLED_WITH_0(61395) | 0.6505 | ext_source_2_3_product before add_external_features (NaN kept; AUROC on non-null rows) | 0.7166 | -0.0661 | 1.0000 |
| ext_source_2_3_ratio | collateral | 243032 | 80.0349 | 61395 | NAN_FILLED_WITH_0(61395) | 0.5031 | ext_source_2_3_ratio before add_external_features (NaN kept; AUROC on non-null rows) | 0.5218 | -0.0187 | 1.0000 |


### 1.4 Findings and implications for the rebuild

**Legacy external files**

- **The ILOSTAT file cannot support the planned Czech occupation join.** It holds 10 countries (Latin America, Mauritius, the Philippines, USA) and no Czech Republic. It uses 10 local currencies and 5 *skill-level* groups, not ISCO-08 codes. The rebuild must download `EAR_4MTH_SEX_OCU_CUR_NB` for `CZE` with ISCO-08 detail.
- **The "OECD regional" file is not regional.** Its dataflow is `DSD_EARNINGS@AV_AN_WAGE`, which holds national average annual wages. It covers 41 countries plus the `OECD` aggregate and has no TL2/TL3 code. It mixes 25 units: USD PPP and national currencies, at constant and at current prices. The legacy code takes one median over all of them. Regional disposable income, housing cost burden and regional inequality need new OECD regional downloads.
- **The World Bank CPI file is annual only.** CZE annual inflation (%) for 2014-2018 is 0.343989, 0.309365, 0.683504, 2.450534 and 2.149495. Monthly CPI and lending rates need another source (CNB, ECB MIR, FRED or Eurostat HICP).
- **Legacy features (from `results/external_validity.csv`):**
  - 4 features are row-constant, with AUROC 0.500: `ext_cpi_mean`, `ext_cpi_volatility`, `ext_macro_stress_index` and `ext_oecd_annual_wage_benchmark`.
  - `ext_occ_wage_index` and `ext_occ_wage_volatility` take only 3 values and are a deterministic function of `OCCUPATION_TYPE`. Their AUROC_max is 0.5190, against 0.5747 for OOF-encoded `OCCUPATION_TYPE`.
  - `net_disposable_income_after_col` is a monotone transform of `AMT_INCOME_TOTAL - AMT_ANNUITY` (Spearman 1.0000).
  - The interaction ratios are weaker than their internal bases (delta AUROC_max -0.0013, -0.0462 and -0.0044).
  - The zero-fill rule changes 172 to 197,769 rows in each of 11 internal `ext_source_*` columns. For `ext_source_1_3_product` it lowers AUROC_max from 0.7230 to 0.5444.

**Occupation (the only genuine categorical join key)**

- `OCCUPATION_TYPE` has 18 categories plus missing, in both train and test. It is missing for 31.35% of train (96,391 rows) and 32.01% of test.
- 55,357 of the 96,391 missing rows (57.43%) are pensioners:
  - 99.99% of pensioners have no occupation.
  - Of the 55,374 rows with the `DAYS_EMPLOYED == 365243` sentinel, 55,372 have no occupation.
  - The other 41,034 missing rows (13.34% of train) are mostly `Working` (24,920), `Commercial associate` (12,297) and `State servant` (3,787).

  So missing mixes "not in the labour force" with "occupation not reported". The rebuild should keep these as **two explicit levels** (pensioner/no occupation, and unreported) rather than imputing a wage. The default rate for missing occupation is 0.0651, below the train base rate of 0.0807.
- The default rate by category runs from 0.0483 (Accountants) to 0.1715 (Low-skill Laborers). The categories are coarse job families such as `Core staff`, `High skill tech staff` and `Private service staff`. Any ISCO/SOC mapping is therefore many-to-one or one-to-many and needs confidence levels. Education also varies strongly within categories (`Core staff`: 13,313 with higher education, 12,643 with secondary), so a single wage benchmark per occupation will be coarse.
- Some categories are small (IT staff 526, HR staff 563, Realty agents 751 train rows), so their per-category statistics are unstable. A wage feature joined on occupation has at most 19 distinct values (18 plus missing). It **cannot add cardinality** beyond `OCCUPATION_TYPE` unless it is combined with row-level income.

**Region (no geographic key)**

- `REGION_POPULATION_RELATIVE` has no missing values. It has 81 distinct values in train and 81 in test (80 shared, 1 test-only), with a train range of 0.000290 to 0.072508. The top 15 values cover 48.41% of train. It behaves like an anonymised region identifier but has no country, NUTS or TL code, so **no genuine join to OECD TL2/TL3 regions is possible**. Any regional feature must be labelled proxy/scenario (for example, assigned by rank of population share) and kept apart from genuine joins.
- `REGION_RATING_CLIENT` and `REGION_RATING_CLIENT_W_CITY` take the values 1, 2 and 3. `_W_CITY` also has one `-1` in test, an anomaly with no train counterpart.
  - Default rates rise monotonically across the levels: 0.0482 / 0.0789 / 0.1110 for `REGION_RATING_CLIENT` and 0.0484 / 0.0792 / 0.1140 for `_W_CITY`.
  - The two agree on 98.14% of train rows. `_W_CITY` is never higher than `REGION_RATING_CLIENT` (the crosstab is lower-triangular).

  Treat both as **ordinal categories** with only 3 levels. They are internal ratings, not external regional data, and must not be used as a fabricated region key.

**Time (no absolute date)**

- Every relative-time column is `<= 0`, counted in days before the unknown application date:

  | Column | Range (days) | Notes |
  |---|---|---|
  | `DAYS_ID_PUBLISH` | -7197 to 0 | 16 zeros in train |
  | `DAYS_LAST_PHONE_CHANGE` | -4292 to 0 | 1 missing; 37,672 zeros (12.25% of train, 11.90% of test), likely a placeholder |
  | bureau `DAYS_CREDIT` | -2922 to 0 | 1,716,428 rows for 305,811 applicants; 85.69% of train applicants have a bureau record |

  The bureau window stops at -2922 days. That marks the length of the look-back, not a calendar anchor.
- None of these columns identifies a calendar date, so **no calendar-time join to monthly or quarterly Czech macro series is valid**. Under the plan's date rule, macro data will be built as separate, clearly labelled *scenario* features, for example the 2014-2018 distribution of CPI or lending rates used as a stress scenario. These will not be per-applicant joins, and no dates will be derived from `DAYS_*`.

**Usable keys for the rebuild**

| Join | Home Credit key | Verdict |
|---|---|---|
| Occupation wages (ILOSTAT CZE, BLS OEWS) | `OCCUPATION_TYPE` (18 + missing) | Genuine categorical join through a manually reviewable mapping with confidence levels. At most 19 distinct values. Missing is split into pensioner and unreported. |
| OECD regional indicators | none: `REGION_POPULATION_RELATIVE` is anonymised and `REGION_RATING_*` is an internal ordinal rating | Proxy/scenario features only, labelled and kept separate |
| Czech macro 2014-2018 | none: there is no absolute date | Scenario features only, labelled, with no calendar join |

## 2. Sources and licences

**Status: Implemented.** Every download goes through `scripts/download_external_data.py`, which is idempotent and checks sha256. Sources are defined in `scripts/external/sources.py`.

Each new source gets a **new** subfolder: `data/external/<source>/{raw,processed,metadata}`. Each manifest (`data/external/<source>/metadata/manifest.json`) records URL, query, access time (UTC), HTTP status, licence, sha256 and size for every attempt.

Requests send only the client name `credit-default-risk-research-script/1.0` as the User-Agent. No personal details are sent, no browser is impersonated and no mirrors are used.

> Note: the A3 macro downloads (2026-12-03) used `Mozilla/5.0 (compatible; academic-research-script)`. `scripts/external/macro_sources.py` now uses the honest client name and can no longer overwrite a pre-existing file.

| Source folder | Provider / dataset | Scope fetched | Licence (as stated by provider) |
|---|---|---|---|
| `ilostat_cze/` | ILOSTAT rplumber API: `EAR_EMTA_SEX_OCU_CUR_NB_A` (mean monthly earnings), `EAR_EMTM_SEX_OCU_CUR_NB_A` (median), `EMP_TEMP_SEX_OC2_NB_A` (employment, ISCO level 2), plus 5 code dictionaries | `ref_area=CZE`, all years | ILO terms of use, https://ilostat.ilo.org/about/terms-of-use/ |
| `bls_oews/` | BLS OEWS May 2023 national, `oesm23nat.zip` | national, cross-industry | BLS copyright information, https://www.bls.gov/opub/copyright-information.htm |
| `oecd_cze/` | OECD SDMX `OECD.CFE.EDS,DSD_REG_ECO@DF_INC` (B6N household disposable income, net) | CZE + 8 TL2 + 14 TL3, all units/prices/years | OECD terms and conditions, https://www.oecd.org/en/about/terms-conditions.html |
| `oecd_cze/` | OECD SDMX `OECD.WISE.INE,DSD_WISE_IDD@DF_IDD` (Income Distribution Database) | CZE national | same |
| `macro_cze/raw/` (pre-existing, A3) | FRED (6 series), World Bank WDI (2), ECB MIR (5), CZSO 010022 CPI (+ schema) | Czechia | per `scripts/external/macro_sources.py` (`license_note` / `terms_url` per series) |
| `macro_cze_processed/` | provenance manifest and tidy tables for the A3 files | n/a | n/a |

**Licences not verified by script.** All three terms pages (ILO, OECD, BLS) returned HTTP 403 to a scripted request with the honest User-Agent on 2026-12-05. The licence column therefore quotes each provider's stated terms page. **The team should confirm the terms in a browser before redistributing the data** (for example in the dataset zip).

## 3. What was downloaded, and what failed

Reproduce with: `.venv/Scripts/python.exe scripts/download_external_data.py [--source all|ilostat_cze|bls_oews|oecd_cze|macro_cze] [--force]`. A second run skips every file whose sha256 matches its manifest; this was checked on `oecd_cze` and `bls_oews`.

| Entry | Status | HTTP | Access (UTC) | sha256 (first 16) | Note |
|---|---|---|---|---|---|
| ilostat_cze / `EAR_4MTH_SEX_OCU_CUR_NB` (id named in the plan) | **failed** | 400 | 2026-12-05T05:59:44Z | - | API reply: `deprecated or invalid dataset id`. The ILOSTAT table of contents lists `EAR_EMTA_SEX_OCU_CUR_NB_A` ("Average monthly earnings of employees by sex, occupation and currency") as the current dataset, and that is what was used. |
| ilostat_cze / `EAR_EMTA_SEX_OCU_CUR_NB_A` | ok | 200 | 2026-12-05T05:59:45Z | 2b7ccf37dd6859ff | 361,098 bytes |
| ilostat_cze / `EAR_EMTM_SEX_OCU_CUR_NB_A` | ok | 200 | 2026-12-05T05:59:47Z | a9676038d5a47a1b | 360,970 bytes |
| ilostat_cze / `EMP_TEMP_SEX_OC2_NB_A` | ok | 200 | 2026-12-05T05:59:48Z | 5d77465edf317ff4 | 269,262 bytes |
| ilostat_cze / dictionaries (classif1, note_indicator, note_source, obs_status, source) | ok | 200 | 2026-12-05T05:59:50Z to 05:59:55Z | see manifest | code labels |
| bls_oews / `oesm23nat.zip` | ok | 200 | 2026-12-05T05:59:57Z | 8ce5e8277c3ba68a | 271,583 bytes; contains `oesm23nat/national_M2023_dl.xlsx`. See the BLS note below the table. |
| oecd_cze / regional B6N disposable income | ok | 200 | 2026-12-05T05:59:58Z | 6306c0b62ddf06fc | 6,351 tidy rows |
| oecd_cze / regional `HOUSE_COST` (housing cost) | **failed** | 404 | 2026-12-05T06:04:58Z | - | `NoRecordsFound`. A full 2010+ pull of the flow has `HOUSE_COST` for 28 countries, none of them Czech. |
| oecd_cze / regional `S80S20_INC_DISP` + `PR_INC_DISP_PL_50` (inequality) | **failed** | 404 | 2026-12-05T06:04:58Z | - | `NoRecordsFound` for **every** country, although the flow's content constraint lists both measures. The national OECD IDD is used instead. |
| oecd_cze / IDD Czechia | ok | 200 | 2026-12-05T06:00:00Z | b95b401405a9e51a | 3,451 rows |
| macro_cze (15 pre-existing files) | verified | - | file mtime 2026-12-03 | match | sha256 equals `data/external/integrity/preexisting_files_sha256.json`. The A3 manifest is not on disk, so the access date is the file mtime (labelled as such). |
| macro_cze / CNB ARAD API | not downloaded | - | - | - | needs a registered API key (A3 finding) |

**BLS, an inconsistent refusal.** A preliminary `curl` probe with the same honest User-Agent got **HTTP 403 Access Denied**. The dispatcher's Python `requests` download a few minutes later got HTTP 200 and a valid zip. No other User-Agent and no mirror was tried.

If a later re-download is refused, `manifest.json` records the failure with manual instructions:

1. Download `oesm23nat.zip` in a browser from https://www.bls.gov/oes/tables.htm.
2. Save it unchanged as `data/external/bls_oews/raw/oesm23nat.zip`.
3. Re-run the dispatcher, which registers the file as `status=manual` with its sha256.

The ILOSTAT bulk-download URL given in the plan (`www.ilo.org/ilostat-files/WEB_bulk_download/...`) answered with a 301 redirect to `webapps.ilo.org`. It was not needed: the rplumber API serves the same dataset filtered to CZE.

**Integrity of legacy files.** Before anything was written, the sha256 of all 22 pre-existing files under `data/external/` was recorded in `data/external/integrity/preexisting_files_sha256.json` (UTC timestamp inside). `tests/test_external_features.py::test_preexisting_external_files_unchanged` re-hashes them, and every writer calls `assert_not_preexisting()` before writing.

## 4. Processed tables

**Status: Implemented.**

### Occupational wages

Script: `scripts/process_occupational_wages.py`.

| Output | Content |
|---|---|
| `ilostat_cze/processed/ilostat_cze_observations.csv` | All 8,895 original ILOSTAT observations, with codes and decoded labels |
| `ilostat_cze/processed/isco08_1digit_earnings_cze.csv` | Mean and median monthly earnings in EUR, PPP and USD, by ISCO-08 major group (0-9 plus TOTAL), sex and year (2011-2025) |
| `ilostat_cze/processed/isco08_2digit_cze.csv` | Employment (thousands) and employment share for 43 ISCO-08 2-digit groups, 2011-2024 |
| `bls_oews/processed/bls_oews_2023_selected.csv` | The 25 mapped SOC codes plus `00-0000` |
| `occupation_wages/processed/home_credit_occupation_wages.csv` | 18 occupations plus `(missing)` |
| `occupation_wages/processed/mapping_applied.csv` | Every mapping row with the values it pulled |

Facts from the downloaded data:

- **Currency.** The ILOSTAT "local currency" column for CZE is **EUR**. Note `T30:387` decodes (ILOSTAT note dictionary) to "Currency: CZE - Euro (EUR)". For example, the 2018 total mean is 1,477.487 (EUR), 1,744.912 (USD) and 2,707.334 (PPP).
- **Source and resolution.**
  - Earnings source: `BB:301` = "HIES - EU Statistics on Income and Living Conditions", repository "ILO-STATISTICS - Micro data processing". Minimum age: 16.
  - **ILOSTAT publishes no 2-digit earnings for Czechia.** It has only ISCO-08 major groups (1-digit). The 2-digit table therefore holds 2-digit **employment** (source `BA:149` "LFS - Labour Force Sample Survey") together with the parent 1-digit earnings, flagged `wage_resolution = isco08_1digit_parent`.
  - The 2018 2-digit employment shares sum to 0.99987.
  - 4 of the 199 2-digit observations in 2014-2018 carry flag `U` (unreliable). All four are group 95, "Street and related sales and service workers": 2014 = 0.543 and 2015 = 0.419 thousand, while 2016 and 2018 have no value. No Home Credit occupation maps to group 95.
- **ISCO-08 by major group, Czechia 2018, both sexes** (`isco08_1digit_earnings_cze.csv`):

  | ISCO-08 | Mean monthly EUR | Median monthly EUR |
  |---|---|---|
  | 1 Managers | 2,649.6 | 2,297.4 |
  | 2 Professionals | 1,894.9 | 1,653.1 |
  | 3 Technicians | 1,670.2 | 1,580.1 |
  | 4 Clerical | 1,323.5 | 1,251.0 |
  | 5 Service/sales | 1,071.2 | 940.2 |
  | 6 Agriculture | 1,113.7 | 1,075.2 |
  | 7 Crafts | 1,342.7 | 1,261.3 |
  | 8 Operators | 1,262.7 | 1,213.2 |
  | 9 Elementary | 901.6 | 844.6 |
  | 0 Armed forces | 2,074.9 | 1,908.7 |
  | Total | 1,477.5 | 1,312.6 |

### Macroeconomic series

Script: `scripts/process_macroeconomic_data.py`. Outputs are in `macro_cze_processed/processed/`:

| Output | Content |
|---|---|
| `macro_cze_monthly_tidy.csv` | 4,209 rows: 6 FRED series, 5 ECB MIR series and 3 CZSO all-items CPI comparison bases |
| `macro_cze_annual_tidy.csv` | 67 rows, World Bank |
| `macro_cze_scenario_2014_2018.csv` | 16 series: n, mean, std, min, p10, median, p90, max over 2014-01 to 2018-12 |

- Consumer-loan rates: the APRC series (`A2B.A.C`) covers all 60 months of 2014-2018. The AAR series (`A2B.A.R`) starts in 2017-08 (17 months).
- The base years of the FRED index series were not recorded at download time, so none is asserted.

### Regional economics and inequality

Script: `scripts/process_regional_economics.py`. Outputs are in `oecd_cze/processed/`:

| Output | Content |
|---|---|
| `oecd_regional_cze_tidy.csv` | Columns: country, region, region_name, tl_level, year, indicator, unit, prices, value |
| `oecd_idd_cze_tidy.csv` | National IDD series |
| `regional_income_tl3_2014_2018.csv` | B6N per person, current prices, relative to CZE, mean over 2014-2018. Prague 1.3280 is the highest and Ústí 0.8494 the lowest of the 14 TL3 regions |
| `regional_scenario_parameters.csv` | Quantiles used by the regional scenario feature (section 6) |
| `inequality_scenario_2014_2018.csv` | National inequality, CZE, total population, income definition since 2012, 2014-2018 |

National inequality values (mean, with min to max):

| Measure | Mean | Range |
|---|---|---|
| Gini (disposable income) | 0.2532 | 0.2485-0.2579 |
| S80/S20 | 3.5770 | 3.5072-3.6584 |
| P90/P10 | 3.0469 | |
| Poverty rate, 50% line | 5.9188 % | |
| Poverty rate, 60% line | 11.6175 % | |

**No join to Home Credit regions.** No Home Credit column holds a geographic code (section 1.4).

## 5. Occupation mapping with confidence

The mappings are the manually reviewable files `data/external/occupation_mapping/mappings/home_credit_to_{isco08,soc}.csv`, which are read-only. Each Home Credit occupation maps to one or more codes. Weights sum to 1 per occupation (tested). Confidence is high, medium or low; the table shows the **minimum** over an occupation's rows.

The relative wage is the occupation's mean wage divided by the all-occupation mean:

- **CZ:** ILOSTAT mean monthly earnings, mapped through each 2-digit code's 1-digit parent, averaged over 2014-2018.
- **US:** BLS `A_MEAN` May 2023 divided by `00-0000`.

Source: `occupation_wages/processed/home_credit_occupation_wages.csv`.

| Home Credit occupation | ISCO-08 codes (weight) | ISCO conf. | CZ rel. wage 2014-18 | CZ log-change 2014→18 | CZ employment share | SOC codes (weight) | SOC conf. | US rel. wage 2023 |
|---|---|---|---|---|---|---|---|---|
| Accountants | 24(0.6)+33(0.4) | medium | 1.2513 | -0.0431 | 0.0441 | 13-2011(0.6)+43-3031(0.4) | medium | 1.1349 |
| Cleaning staff | 91(1) | high | 0.5752 | 0.0852 | 0.0187 | 37-2011(0.6)+37-2012(0.4) | high | 0.5439 |
| Cooking staff | 51(0.7)+94(0.3) | medium | 0.6784 | 0.0182 | 0.0358 | 35-2014(0.7)+35-2021(0.3) | medium | 0.5366 |
| Core staff | 3(0.5)+4(0.5) | low | 1.0164 | 0.0033 | 0.1349 | 43-0000(1) | low | 0.7322 |
| Drivers | 83(1) | high | 0.8534 | 0.0015 | 0.0669 | 53-3000(1) | high | 0.7611 |
| HR staff | 24(0.7)+33(0.3) | medium | 1.2713 | -0.0502 | 0.0391 | 13-1071(1) | high | 1.1618 |
| High skill tech staff | 21(0.5)+31(0.5) | medium | 1.2313 | -0.0357 | 0.0419 | 17-0000(1) | medium | 1.5135 |
| IT staff | 25(0.7)+35(0.3) | high | 1.2713 | -0.0502 | 0.0138 | 15-1200(1) | high | 1.7301 |
| Laborers | 93(0.5)+71(0.25)+72(0.25) | low | 0.7313 | 0.0539 | 0.0410 | 47-2061(0.4)+53-7062(0.3)+51-0000(0.3) | low | 0.7015 |
| Low-skill Laborers | 93(0.5)+96(0.5) | medium | 0.5752 | 0.0852 | 0.0153 | 53-7062(0.5)+37-3011(0.5) | low | 0.6075 |
| Managers | 1(1) | high | 1.8200 | -0.0413 | 0.0510 | 11-0000(1) | high | 2.1040 |
| Medicine staff | 22(0.4)+32(0.6) | medium | 1.2112 | -0.0280 | 0.0210 | 29-0000(0.6)+31-0000(0.4) | medium | 1.1688 |
| Private service staff | 51(0.6)+53(0.4) | low | 0.7226 | -0.0049 | 0.0382 | 39-0000(1) | low | 0.5870 |
| Realty agents | 33(1) | high | 1.1310 | 0.0054 | 0.0741 | 41-9022(1) | high | 1.0632 |
| Sales staff | 52(1) | high | 0.7226 | -0.0049 | 0.0614 | 41-2000(1) | high | 0.5273 |
| Secretaries | 41(1) | high | 0.9018 | 0.0006 | 0.0242 | 43-6014(1) | high | 0.6948 |
| Security staff | 54(1) | high | 0.7226 | -0.0049 | 0.0205 | 33-9032(1) | high | 0.6177 |
| Waiters/barmen staff | 51(1) | high | 0.7226 | -0.0049 | 0.0499 | 35-3031(0.7)+35-3011(0.3) | high | 0.5605 |
| (missing) | not mapped | n/a | NaN | NaN | NaN | not mapped | n/a | NaN |

**The Czech wage feature has only 13 distinct values for 18 occupations.** Because Czech earnings exist only at the 1-digit level, several occupations share a value:

- Sales, Security, Waiters/barmen and Private service staff: 0.7226 (all major group 5)
- Cleaning staff and Low-skill Laborers: 0.5752 (group 9)
- HR staff and IT staff: 0.7/0.3 mixes of groups 2 and 3, giving 1.2713

The values are kept as they are. No 2-digit wage was invented to separate them.

**Missing occupation (31.35% of train) is not mapped and not imputed.** The feature `ext2_occ_missing_kind` describes it instead:

| `ext2_occ_missing_kind` | Meaning | Train rows | Test rows | Train default rate |
|---|---|---|---|---|
| 0 | occupation reported | 211,120 | 33,139 | 0.0879 |
| 1 | missing, `NAME_INCOME_TYPE == Pensioner` | 55,357 | 9,273 | 0.0539 |
| 2 | missing, other (unreported) | 41,034 | 6,332 | 0.0803 |

## 6. Scenario and proxy parameters (never a per-applicant date or region join)

**Status: Implemented.** All values come from `data/external/features/scenario_parameters.csv` or `oecd_cze/processed/regional_scenario_parameters.csv`.

### Regional proxy

`ext2_scn_region_disp_income_rel` is a **SCENARIO assumption, not a geographic join.**

- **What it encodes.** The value is a quantile of TL3 disposable income per person relative to Czechia (2014-2018 mean) across the 14 TL3 regions.
- **Assignment rule.** `REGION_RATING_CLIENT` 1/2/3 maps to P75/P50/P25, giving 0.9649 / 0.9357 / 0.9050. Rating 1 is read as "best" because its train default rate is the lowest (0.0482 against 0.1110 for rating 3, section 1.2).
- **Sensitivity variant.** P90/P50/P10 gives 1.0322 / 0.9357 / 0.8837. It is kept in the parameters file only: it has the same ordering, so tree models would see the same splits.
- **Limitation.** By construction the feature is **information-equivalent to `REGION_RATING_CLIENT`**. It is a monotone function of 3 levels and cannot add discriminative information to a tree model. It exists to make the scenario explicit and auditable.

### Macro and inequality scenario constants

These are national constants for Czechia, 2014-2018. They are not written to the feature parquet, because a constant column carries no per-applicant information. Instead they are listed in `scenario_parameters.csv` and in the validation table with `in_feature_file = False`.

| Parameter | Baseline (mean) | Benign (min) | Stress (max) | Source |
|---|---|---|---|---|
| CPI y/y % | 1.1876 | 0.0000 | 2.8770 | FRED `CPALTT01CZM659N`, n=60 |
| Consumer-loan APRC % | 11.7027 | 8.7600 | 15.3400 | ECB MIR `A2B.A.C`, n=60 |
| PRIBOR 3M % | 0.5266 | 0.2800 | 2.0147 | FRED `IR3TIB01CZM156N`, n=60 |
| Gini (disposable income) | 0.2532 | | | OECD IDD |
| S80/S20 | 3.5770 | | | OECD IDD |
| Poverty rate (50% line) % | 5.9188 | | | OECD IDD |

## 7. Feature validation summary

**Status: Evaluated (descriptive only).**

`scripts/build_external_features.py` writes:

- `data/external/features/external_features_{train,test}.parquet`: train (307,511 × 8) and test (48,744 × 8). Columns are `SK_ID_CURR` plus 7 `ext2_` columns, in the row order of `data/raw/application_{train,test}.csv` (tested).
- `reports/external_feature_validation.csv`.

No train statistic is used to build any feature, so the features are fold-independent (tested). `TARGET` is read only for the descriptive columns below. `auroc_max` = max(AUROC, 1-AUROC) on train rows where the feature is not null.

| Feature | Type | n_unique train/test | Missing % train/test | Min / median / max | Pearson r with TARGET | Spearman | AUROC_max (non-null) |
|---|---|---|---|---|---|---|---|
| `ext2_occ_wage_rel_cze` | genuine | 13 / 13 | 31.3455 / 32.0142 | 0.5752 / 0.7313 / 1.8200 | -0.0598 | -0.0603 | 0.5606 |
| `ext2_occ_wage_rel_logchange_cze` | genuine | 13 / 13 | 31.3455 / 32.0142 | -0.0502 / 0.0015 / 0.0852 | 0.0580 | 0.0519 | 0.5522 |
| `ext2_occ_emp_share_cze` | genuine | 18 / 18 | 31.3455 / 32.0142 | 0.0138 / 0.0441 / 0.1349 | -0.0294 | -0.0242 | 0.5244 |
| `ext2_occ_wage_rel_us` | genuine (foreign benchmark) | 18 / 18 | 31.3455 / 32.0142 | 0.5273 / 0.7015 / 2.1040 | -0.0486 | -0.0487 | 0.5490 |
| `ext2_occ_missing_kind` | derived (internal) | 3 / 3 | 0 / 0 | 0 / 0 / 2 | -0.0253 | -0.0331 | 0.5287 |
| `ext2_log_income_minus_log_occ_wage_rel_cze` | derived | 4,153 / 1,361 | 31.3455 / 32.0142 | 9.6047 / 12.0819 / 18.8906 | 0.0090 | 0.0102 | 0.5104 |
| `ext2_scn_region_disp_income_rel` | scenario | 3 / 3 | 0 / 0 | 0.9050 / 0.9357 / 0.9649 | -0.0589 | -0.0589 | 0.5481 |

**Leakage.** No `ext2_` feature uses `TARGET`, a train-set statistic, the test set or any `DAYS_*` column. The 12 scenario constants use no applicant data. Per-feature notes are in the `leakage_assessment` column.

**Redundancy, stated plainly:**

- **Occupation lookups.** All four `ext2_occ_*` lookups are deterministic functions of `OCCUPATION_TYPE`, with at most 18 non-missing values (tested). They add no new partition of applicants. What they can add is an ordering and similarity structure across occupations (for example, pooling small categories such as IT staff, 526 train rows, with similarly paid groups).
- **Regional scenario feature.** It is equivalent to `REGION_RATING_CLIENT`.
- **Income feature.** The only feature with row-level cardinality is the derived income-relative-to-occupation-pay feature. Its cardinality comes from `AMT_INCOME_TOTAL`, not from any artificial noise.

**Comparison with the legacy features.** The univariate AUROC_max of `ext2_occ_wage_rel_cze` (0.5606, non-null rows) is above the legacy `ext_occ_wage_index` (0.5190, section 1.3). The two numbers are **not directly comparable**: the legacy figure is over all rows, with missing occupations merged into the "everything else" bucket. Univariate AUROC says nothing about marginal value over the internal features. Only the controlled comparison in section 8 can answer that.

## 8. Legacy-vs-rebuilt comparison: plan (results pending)

**Status: Planned.** The script `scripts/external/compare_legacy_vs_rebuilt.py` is implemented and passed a smoke run. The full run will be started by the orchestrator after the Checkpoint C pilots finish. `src/` is not modified.

### Design

The external feature block is the only factor that changes between arms.

| Arm | Features |
|---|---|
| I | Internal only: `add_external_features(sources=())`. Keeps the internal `ext_source_*` columns, not zero-filled. |
| L | Internal + legacy A, B, C: `add_external_features(sources=("A","B","C"))` |
| R | Internal + all 7 `ext2_` columns, merged one-to-one on `SK_ID_CURR` (row order verified) |
| Ro | R without the scenario column `ext2_scn_*`, so genuine and derived columns only |

The protocol is shared by all arms:

- Fixed outer folds from `data/processed/folds.csv`.
- `FoldCategoricalEncoder` fitted on outer-train rows only (the E2-style matrices the pilots use).
- The project LightGBM (`src.traditional_models.lightgbm`, seed 42).
- Pooled out-of-fold predictions scored with `src.metrics.calculate_metrics`.
- Paired DeLong tests R-I, Ro-I, L-I and R-L on the same rows.
- No Kaggle LB, no test-set statistic, no threshold tuning.

### Commands

```
# smoke (done): results/smoke/
.venv/Scripts/python.exe scripts/external/compare_legacy_vs_rebuilt.py --sample-frac 0.02 --folds 1 --n-jobs 2 --smoke
# full (PENDING, orchestrator, after the pilots): results/runs/
.venv/Scripts/python.exe scripts/external/compare_legacy_vs_rebuilt.py --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 8
```

Outputs: `summary.json` (metrics per arm, feature counts, list of `ext2_` / legacy `ext_` columns seen by the model, DeLong per pair) and `oof_predictions.csv`.

### Smoke run (pipeline check only, NOT a result)

Run directory: `results/smoke/20261205T060610Z_external_legacy_vs_rebuilt`. Settings: 2% sample, fold 1, 1,212 evaluated rows.

- All four arms trained.
- The encoder passed all 7 `ext2_` columns (R) and the 6 legacy `ext_` columns (L) through to LightGBM.
- Feature counts: I 676, L 696, R 690, Ro 688. These counts include encoder-engineered companion columns.
- Every DeLong 95% CI spanned zero, with p ≥ 0.49. At this sample size the run cannot separate the arms, and **no conclusion may be drawn from it**.

### Reporting rule for the full run

Report AUROC per arm with fold SD, and ΔAUROC with its DeLong CI and p for each pair.

- **If R and Ro do not beat I:** state that the rebuilt external data, like the legacy data, adds no measurable signal. That is the honest negative result agreed under option (c).
- **If they do:** fallback (a) is not needed. Report only the CV gain; any Kaggle submission is a sanity check, not a selection criterion.

**Pending:** every full-run number in this section.

### Limitations

- **Time.** There is no calendar anchor, so the 2014-2018 window is a reference period, not an application date.
- **Occupation resolution.** Czech earnings exist only at ISCO 1-digit level.
- **Mapping confidence.** The mapping is a judgement call: 3 occupations are `low` confidence for ISCO (Core staff, Laborers, Private service staff), and the same three plus Low-skill Laborers for SOC.
- **US benchmark.** BLS is a different labour market, used only as a relative index.
- **Unavailable OECD series.** Regional housing cost and regional inequality are not available for Czech regions through the OECD API, so inequality is national only.

### Reproduce sections 2-8

```
.venv/Scripts/python.exe scripts/download_external_data.py
.venv/Scripts/python.exe scripts/process_occupational_wages.py
.venv/Scripts/python.exe scripts/process_macroeconomic_data.py
.venv/Scripts/python.exe scripts/process_regional_economics.py
.venv/Scripts/python.exe scripts/build_external_features.py
.venv/Scripts/python.exe -m pytest tests/test_external_features.py -q
```
