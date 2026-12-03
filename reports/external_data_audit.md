# External Data Audit and Rebuild (Track A)

Status: section 1 (the step A0 initial audit) written 2026-12-03. Later sections (downloads, processing, mappings, features, validation, legacy-vs-rebuilt comparison) are **Planned**. Later Track A steps will append them.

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
