# Home Credit Default Risk

This repository builds and evaluates applicant-level default-risk models for the Home Credit Default Risk dataset. It focuses on four engineering challenges: a severe default-class imbalance, a wide application table with informative missingness, historical records spread across six relational tables, and external macroeconomic, occupational-earnings, and wage context.

The pipeline keeps transformations and model selection fold-local, compares standard GBDTs and literature-inspired baselines with missing-aware prototype models, and exports out-of-fold predictions for calibration, subgroup, business-impact, and case-based audits.

## Architecture

![Pipeline architecture](docs/diagrams/pipeline_architecture.png)

```mermaid
flowchart LR
    A[application_train.csv] --> B[Applicant-level relational aggregates]
    R[bureau, bureau_balance, previous_application, POS_CASH, installments, credit_card] --> B
    E[World Bank CPI, ILOSTAT wages, OECD annual wages] --> B
    B --> C[Stratified CV folds]
    C --> D[Train-only winsorization, imputation, scaling, feature ranking]
    D --> M[Dual-Manifold prototypes and GBDT models]
    M --> S[OOF stacking and calibration]
    S --> O[Risk scores, explanations, audit outputs, Streamlit demo]
```

![Dual-Manifold prototype architecture](docs/diagrams/prototype_model_architecture.png)

```mermaid
flowchart TB
    X[Borrower values and observed-feature mask] --> D[Missing-aware overlap L1, L2, or cosine distance]
    D --> B[Balanced class-center model: K centers per class]
    D --> N[Normal-manifold model: K centers fit only on y=0]
    P[Risk-officer persona prototypes in C0 or C1] --> B
    P --> N
    B --> Z[Prototype distances and class-proximity score]
    N --> Z2[Spread-standardized outlier score]
    Z --> H[OOF stack with LightGBM, XGBoost, CatBoost]
    Z2 --> H
    H --> C[Fold-local isotonic calibration]
    C --> R[Calibrated default-risk probability]
```

## Data Engineering

`src/data_loader.py` reads the [Kaggle Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) `application_train.csv` and aggregates `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `installments_payments`, and `credit_card_balance` to one row per `SK_ID_CURR`. Numeric columns are downcast, and intermediate tables are released after aggregation. Derived features include repayment, delinquency, utilization, income ratios, and binary missingness indicators for high-gap application fields.

Legacy external sources (coarse merge, kept as a documented negative result; see `audit/external_data_validity.md`):

| Clean file | Source | Applicant mapping |
| --- | --- | --- |
| `world_bank_macro_cpi.csv` | [World Bank CPI](https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG) | Pooled 2010-2018 CPI summary broadcast to applicants; no applicant country key is available |
| `ilostat_occupational_wages.csv` | [ILOSTAT](https://ilostat.ilo.org/data/) | Total-sex earnings summarized by the source's high/medium/low occupation-skill classes and mapped to `OCCUPATION_TYPE` keywords |
| `oecd_regional_annual_wages.csv` | [OECD Data Explorer](https://data-explorer.oecd.org/) | Pooled annual-wage benchmark broadcast to applicants; no applicant country key is available |

These downloaded external datasets do not share a country identifier with Home Credit applicants. World Bank and OECD values are therefore pooled benchmarks, not regional joins. ILOSTAT occupation-skill estimates are mapped by occupation keywords, and its local-currency country observations are pooled. The source filenames as downloaded are retained in `config.yaml` and logged in `data/processed/README_dataset.txt`. `FAO_CP.csv` was not present when this workspace was audited.

Optional food-price reference: [FAOSTAT Consumer Price Indices](https://www.fao.org/faostat/en/#data/CP).

## Modeling

`LeakFreePreprocessor` fits percentile clipping, median imputation, RobustScaler or QuantileTransformer, and a combined Mutual Information/LightGBM-gain ranking only on each training fold. It carries a separate observed-feature mask so an imputed value is not mistaken for an observed value by prototype distances. Feature tiers support Top-20, Top-40, Top-80, and all numeric columns.

High-cardinality occupation and organization categories are converted to smoothed target encodings using inner-fold out-of-fold values for training rows and outer-training-only mappings for validation/test rows. Frequency encodings use the outer training fold only. Encoded matrices remain float32.

The proposed prototype components are:

- **Balanced Class-Center:** learns up to K centers for each class with supervised K-Means/K-Medians or soft EM refinement.
- **One-Class Normal Outlier:** learns centers only from non-defaults and scores standardized distance from each center's learned spread.
- **Dual-Manifold:** combines the class-proximity and normal-outlier probabilities using inner out-of-fold stacking and isotonic calibration.
- **Persona injection:** lets a risk officer add labeled and weighted prototypes; distances can also be exported as GBDT meta-features.
- **Hybrid Prototype-GBDT:** cross-fits Dual-Manifold, LightGBM, XGBoost, and CatBoost probabilities, then stacks and calibrates using fold-local data.

`app/demo_app.py` is an illustrative interaction and stress-testing demo; it does not load a serialized model from the benchmark run and is not a production decision service.

External interaction features include `ext_source_mean_x_occ_wage_ratio` and `annuity_to_net_disposable_income`. The Stage 1 diagnostics also export defaulter/control missingness gaps and external indicator correlation/Mutual Information rankings under `results/eda/`.

The EDA run also writes the annotated Pearson/Spearman and mutual-information figure `fig_eda4_correlation_heatmap.png`, the volume/default-rate cohort figure `fig_eda5_iconic_features_default_rates.png`, and descriptive depth-3 risk segments in `results/eda/eda_iconic_tree_rules.txt`.

The missing-aware distance implementation supports overlap L1, L2, and cosine metrics. Its full-CV k-NN benchmark uses a class-stratified 10,000-row reference subset per fold to bound runtime; the literature Euclidean k-NN baseline uses 20,000 training references. Both use bounded batches. Literature comparisons include Song et al. (One-Class SVM), Weng et al. (random-undersampling LightGBM averaging), Monje et al. (SMOTE XGBoost and k-NN), Zhang et al. (weighted LightGBM and SMOTE gradient boosting), and Kang et al. (SMOTE Random Forest, Decision Tree, and XGBoost). These are method-level approximations on Home Credit, not claims of reproducing each paper's original data or full experimental protocol.

## Evaluation

All supervised comparisons use stratified five-fold CV and report fold mean and standard deviation for AUROC, PR-AUC, Brier score, KS statistic, calibration error, fit time, and inference time. The post-hoc suite writes paired significance tests, thin-file and demographic subgroup metrics, approval-rate expected-loss curves, and selected nearest-case records. Out-of-fold predictions are saved under `results/oof_predictions/`.

OOF files are validation predictions for rows in `application_train.csv`; they are not Kaggle submissions. The experiment runner also fits fold-specific train-only preprocessing/model pipelines, averages predictions over five folds on `application_test.csv`, and writes validated files to `results/submissions/`. The submission validator checks the official row count, exact column order and applicant IDs, finite probabilities, and the `[0, 1]` range.

Stage 1 full-data diagnostics found the largest target-conditioned missingness gaps in building and entrance fields (about 7.5 percentage points); `OCCUPATION_TYPE` is less often missing among defaults. `EXT_SOURCE` features have stronger association with the target than the pooled macro and earnings proxies. In the pre-fix paper-baseline run (superseded; not re-run: R5 was dropped because the teammate's Stage 1–4 run in `tables/teammate_stage1_4/` covers these methods), OC-SVM and k-NN had weak AUROC (about 0.56 and 0.60); RU-BMA-LGB and class-weighted LightGBM had Brier scores around 0.19 versus an 8.1% default prevalence. Those probability outputs should not be used as calibrated risk estimates without a calibration layer. Paper-level OOF files and their thin-file audit are written to `results/paper_oof_predictions/` and `results/paper_thin_file_audit.csv`.

## Project State (2026-12-06, branch `final-upgrade`)

Source of truth: `audit/checkpoint_c.md` (every full-data result with its run directory), `audit/STATUS.md`, `audit/01_audit_report.md`, `docs/CLAUDE_CODE_FINAL_PLAN.md`.

- **Phase 0 (reconnaissance)**: repository map in `audit/00_repo_map.md`.
- **Phase 1 (audit)**: `audit/01_audit_report.md` and `audit/external_data_validity.md`. Root cause of the degenerate prototype/Kaggle scores (P0-01): scaling after imputation blew up distances. The external data adds no signal as implemented (P0-02). The main CV path has no target leakage, but several in-sample fits were found (P0-03).
- **Phase 2 (fixes)**: P0 code is done. That covers observed-value scaling, the prototype similarity and stacker, a shared `FoldPipeline` for validation and Kaggle inference, cross-fitted stackers, ablation features and calibrators, and a zero-fill scope fix. It also adds fixed folds, extended metrics (Gini, exact KS, F1/sensitivity/specificity at an inner-OOF threshold, DeLong) and run-isolated logging.
- **Full-data runs (Checkpoint C)**: R1, R3, R4, R6, F2, F4 and the U1 Kaggle refit are done on all 307,511 rows; R2 (prototype and kNN suites) is still running. **Final CV pick (pre-registered rule: highest full OOF AUROC) = U1 tuned LightGBM, 3-seed bag, pooled OOF AUROC 0.79056** (`results/runs/20261205T174713Z_predict_kaggle_u1/summary.json`, `oof_auroc_u1_bag3`).
- **External data**: decision option (c), with fallback (a). The full-data rebuild (R3) adds no detectable signal: rebuilt − internal-only +0.00005 AUROC (DeLong p=0.86), legacy − internal-only +0.00033 (p=0.21) (`results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json`). It is reported as a negative result. Macro and regional series enter only as labelled scenario/proxy features. There is no regional join and no calendar date derived from `DAYS_*` columns. *(2026-12-25: these single-seed R3 numbers are superseded by the R1 equivalence test below.)*
- Kaggle leaderboard scores are reported for reference only and are never used for model selection.

### Post-Q&A revision (started 2026-12-24)

Plan: `docs/CLAUDE_CODE_REVISION_PLAN.md` (phases R0–R7; checkpoints R0, R1, R5). Running checklist: `audit/STATUS.md`. Instructor/TA feedback items: `report/FEEDBACK_LOG.md` (FB1–FB3).

- **Current final model.** After 2026-12-06 the push track (`docs/plan_beyond_u1.md`) produced **st7**, a cross-fitted logistic stack of 11 members. Its pooled OOF AUROC is 0.80500 (`results/push/stack/st7/summary.json`). Kaggle: 0.80330 public / 0.80217 private, descriptive only (`tables/kaggle_submissions.csv`).
- **R0 read-only inventory: done** (`audit/R0_inventory.md`). Three findings change the report's wording:
  - U1, f5_v3 and st7 already contain the 10 legacy external columns, because `src/predict_kaggle.py` uses the default sources A, B and C. They are "internal + legacy external" models.
  - The encoder's EXT_SOURCE imputers read every numeric column. External columns therefore also change internal columns: on full-data fold 1, 4 of 676 (`EXT_SOURCE_{1,2}_oof_imputed` / `_oof_residual`) in every arm except C_rebuilt (`results/external_v2/encoding_diff_fold1.json`). This is why pre-registration amendment 1 encodes every arm in full.
  - `src/features_v2.py` lists category levels over train and test rows. The only effect is one extra column that is all-zero on training rows (`results/revision/r0_features_v2_levels.json`).
- **Fresh timing.** One default-LightGBM 5-fold arm takes 26 min with its own encoding and 3.5 min without it (`results/runs/20261224T083440Z_r0_timing/timing.json`).
- **R1 external-data ablation: done 2026-12-25.** It fits 7 arms × 10 seeds of default LightGBM and tests TOST equivalence at δ = 0.001 AUROC. It also checks learner dependence: logistic regression, WoE scorecard, U1, and st7 re-stacks.
  - **Result:** adding any external source is **equivalent** to internal-only. Δ ranges from −0.000031 to +0.000077. Every 90 % CI lies inside [−0.000167, +0.000242], and TOST p ≤ 2.52e-20 (`tables/external_tost.csv`).
  - Logistic regression, U1, WoE scorecard (a) (variables selected by gain) and both st7 re-stack contrasts are also equivalent (`tables/external_per_source.csv`).
  - The one "helps" row is WoE scorecard (b), with the six external columns forced into its 30-variable list: +0.000918, Holm p 5.1e-9. An exploratory proxy (not a refit) points to the region column, a relabelling of REGION_RATING_CLIENT: alone it adds +0.000489, the same as REGION_RATING_CLIENT itself (`results/revision/r1_followup/checks.json`). The exact refit control ran in R2 (below): the gain comes from internal information forced into the list, not from external content.
  - Pre-registration: `configs/external_equivalence.yaml`. Amendments 1–2 were made before any real fit. Amendment 3 (analysis and presentation only) was committed after the analyse stage that used it; this is disclosed in its `post_run_note`. The committed code reproduces the tables byte for byte (`results/revision/r1_followup/repro_check_a0dcb7b.json`).
  - Outputs: `tables/external_per_source.csv`, `tables/external_tost.csv`, `figures/external_forest_plot.pdf`.
  - Checks: an independent recompute agrees on all 476 table fields (`results/revision/r1_followup/independent/`); the review record is `audit/R1_code_review.md`.
- **R2 where/why external data could matter: done 2026-12-27.** Pre-registration `configs/external_r2.yaml` (ac8140a; amendment 1 a0a9e2c adds exact WoE (b) controls). Nothing shows external data helping (`results/revision/r2/summary.json`):
  - learning curve (0.5–50 % of rows): 0 of 24 contrasts significant (`tables/external_learning_curve.csv`);
  - subgroups: 0 of 21 primary contrasts significant (`tables/external_subgroups.csv`);
  - external target-encoding prior, T − I: −0.0000740, p_TOST 2.31e-41 → equivalent (`tables/external_te_prior.csv`);
  - placebo (wrong-country / permuted mapping): permutation p 0.810 (`tables/external_placebo.csv`);
  - WoE (b) controls: H1 equivalent, H2 +0.000624 (helps, < δ); the pre-registered reading "The WoE (b) gain comes from internal information forced into the list, not from external content" is met (`tables/external_woe_controls.csv`).
  - Review record: `audit/R2_review.md` (three review rounds; the one wrong number fixed after the run was a p_TOST underflow).
- **R6 N1 st7 post-hoc analyses: done 2026-12-27.** Pre-specification `configs/st7_posthoc.yaml` (c447f03); no model refitted. st7 is better calibrated than U1 (ECE 0.000742 vs 0.001971; Brier 0.064573 vs 0.065694) and, at 80 % approval, has a lower default rate among approved applicants (0.0407 vs 0.0430). Mondrian conformal at α 0.10 sends 41.6 % of applicants to review (U1 45.2 %). Outputs: `results/revision/r6_n1/summary.json`, `tables/st7_posthoc_*.csv`, `figures/st7_reliability*.pdf`, `figures/st7_f3_conformal.pdf`.
- **R6 N2 distillation: done 2026-12-27** (`configs/st7_distill.yaml`). st7 distilled into a LightGBM student and an EBM student. The soft-label OOF gains lie within the estimated leak; leak-adjusted, the LightGBM student is below st7 on TL2 (−0.00330) and the EBM student is not shown equivalent to U1 (`results/revision/r6_n2/summary.json`, `tables/st7_distill.csv`). Kaggle (descriptive): 0.80178 / 0.80010 and 0.78352 / 0.78239.
- **R6 light-mods batch 1: done 2026-12-27** (`configs/light_mods_b1.yaml`). Four pre-registered modifications of st7's combiner (pairwise weights, additive splines, policy rules, U1 as an input) are all equivalent to st7 at δ 0.001 on TL2 and none is adopted; st7 stays final (`tables/light_mods_b1.csv`, `results/revision/r6_light_b1/decision.json`).
- **Revision R3 macro scenario overlay: done 2026-12-26.** This is the revision phase R3, not the FINAL_PLAN run "R3" above. Macro data enter only as an IFRS 9-style scenario overlay. It is not a model feature, it is not validated on labels, and it has no staging, lifetime PD, discounting or prepayment.
  - A World Bank satellite (logit of the bank NPL ratio on unemployment) is fitted per country: CZE primary, plus USA, RUS, KAZ, SVK and POL as sensitivity. It maps unemployment scenarios (2014–2018 mean + 0 / 1 / 2 SD) to a scenario default rate π′. st7's OOF PDs are then prior-shifted to π′.
  - **CZE result:** slope +0.2637 (HAC SE 0.0423), R² 0.684. π′ 0.0807 / 0.1293 / 0.2007. ECL 3.357 / 5.056 / 7.365 % of EAD at LGD 0.45. Approval at the baseline 80 % cut-off 0.800 / 0.679 / 0.531 (`results/revision/r3_macro/run.log`, `tables/macro_scenarios.csv`, `figures/macro_scenario_ecl.pdf`).
  - **Caveats:** RUS and KAZ fits are weak (flagged). Residuals are autocorrelated (DW 0.29–1.02). Severe extrapolates for CZE, SVK and POL. TARGET means payment difficulties, not NPL.
  - Pre-specification: `configs/macro_overlay.yaml` (4994130). Amendment 1 (NPL indicator code) came after a first run and is disclosed. The review record, with the full results-seen account, is `audit/R3_review.md`.
- **Revision R4 IPO diagrams: done 2026-12-26.** `figures/src/ipo.py` draws `figures/ipo_overview.{pdf,png}` (slides and report) and `figures/ipo_final_model.{pdf,png}` (report §3.1) from one source. It checks every number and status against the result files before drawing (sources in `figures/src/ipo_facts.json`). Run: `.venv/Scripts/python.exe figures/src/ipo.py`.
- **Full-data refit of st7: not done.** The pre-registered proxy test failed its rule: C − A on TL2 was +0.00022, p 0.325 (`results/push/analysis/refit_proxy.json`). st7's test prediction stays the average of the 5 outer-fold models.

### Method status

| Component | Status |
| --- | --- |
| Fold-local preprocessing (`LeakFreePreprocessor`, `FoldCategoricalEncoder`) with inner-OOF target encodings | Implemented |
| Fixed folds `data/processed/folds.csv` (StratifiedKFold 5, shuffle, seed 42) shared by all modules | Implemented |
| Metrics: AUROC, Gini, PR-AUC, Brier, exact KS, F1/Sens/Spec at inner-OOF threshold, DeLong | Implemented |
| Run isolation + `results_master.csv` provenance | Implemented |
| Automated leakage tests (`tests/test_leakage.py`); shuffled-label sanity check (pooled AUROC 0.5001, 5% pilot) | Implemented; passed |
| Shared `FoldPipeline` inference for Kaggle submissions, cross-fitted L2 stacker | Done, full data (R6, `results/runs/20261205T065127Z_predict_kaggle/`) |
| GBDT and LR baselines, all features and top-20/40/80 tiers | Done, full data (R1, `results/runs/20261205T113854Z_run_experiments_baselines/`) |
| **U1 tuned LightGBM** (lr 0.02, inner-holdout AUC early stopping, refit) | Done, full data; best config at every feature tier (R1). 3-seed bag through the Kaggle path is the **final CV pick** (`results/runs/20261205T174713Z_predict_kaggle_u1/`) |
| U4 cross-fitted OOF blend + recalibration | Done, full data; deprioritised: 0.78990 vs U1 alone 0.78988, p=0.61 (`results/runs/20261205T163217Z_u4_blend_calibrate/`) |
| Dual-Manifold / Hybrid prototype models | Done, full data (R6); below plain GBDTs (pooled OOF AUROC 0.69188 / 0.76136) |
| Prototype family standalone + kNN suites (R2) | Running (`results/runs/20261205T182126Z_run_experiments_prototypes_knn/`, partial) |
| Ablation ladder E0–E9 and geometry stages G1–G3 (R4) | Done, full data (`results/runs/20261205T065127Z_ablation_e0_e9/`) |
| Rebuilt fine-grained external integration (R3) | Done, full data; negative result (no detectable gain, see above) |
| Per-source external ablation with TOST equivalence (revision R1; 7 arms × 10 seeds + learner dependence) | Evaluated, full data: all six arms equivalent to internal-only at δ = 0.001; WoE (b) with external columns forced in labelled helps (+0.000918); the R2 exact control attributes it to internal information (`tables/external_per_source.csv`, `tables/external_woe_controls.csv`) |
| Where external data could matter: learning curve, subgroups, external TE prior, placebo, WoE (b) controls (revision R2) | Evaluated, full data: no contrast shows external data helping (`results/revision/r2/summary.json`, `audit/R2_review.md`) |
| st7 post-hoc: calibration, 80 % approval, conformal review band, prior shift (revision R6 N1) | Evaluated on OOF, no refit (`results/revision/r6_n1/summary.json`) |
| Macro scenario overlay, World Bank satellite → π′ → prior-shifted st7 PDs → ECL (revision R3) | Evaluated as a scenario only: not a model feature, not validated on labels (`tables/macro_scenarios.csv`, `audit/R3_review.md`) |
| IPO diagrams, overview and final model, one checked source (revision R4) | Implemented (`figures/src/ipo.py`; report §3.1) |
| Literature baselines (Song, Weng, Monje, Zhang, Kang approximations) | Not re-run after P0 (R5 dropped); the teammate's Stage 1–4 results in `tables/teammate_stage1_4/` are used instead |
| F1 same-borrower check | Done (finding; group-aware CV changes AUROC by +0.0022, p=0.15) |
| F2 EXT_SOURCE dependence | Done, full data: removing all 52 EXT-derived columns costs 0.0271 [0.0252, 0.0291] (`results/runs/20261205T125721Z_findings_f2_ext_source_dependence/`) |
| F3 conformal reject option | Pilot only (20%, fold 1); the full-OOF post-hoc run is still to do |
| F4 interpretability cost | Done, full data: monotone LightGBM −0.0012 (p=4e-6); OOF-WoE scorecard −0.0233 vs free LightGBM (`results/runs/20261205T125722Z_findings_f4_interpretability_cost/`) |
| U2 importance weighting for train/test shift | Deprioritised (negative: −0.024 AUROC in the pilot, p<1e-4). The coverage-shift finding is kept (H5) |
| U3 multi-scale kNN target mean + building-missing count | Deprioritised (negative/null in the pilot: −0.0052, p=0.09) |
| H2 imbalance tricks (full data, folds 1–5) | Done: SMOTE −0.0155 AUROC and RUS −0.0032 vs no reweighting (negative in 5/5 folds); class weights +0.0009 but ECE 0.294 vs 0.0025 (`results/findings/h2_full_pooled/`) |
| H5 / H7 / U8 / C2–C4 / C6 full-data analyses of saved OOF files | Done; numbers and paths in `audit/checkpoint_c.md` |
| N1–N3, S1–S5, U7, C1, C5, C7 | Pilots (20%, fold 1; N3 is full-data OOF analysis). S1, S3, U7 negative or null; S5 within seed noise |
| C8 TabPFN | Not run (model weights need a Prior Labs account and `TABPFN_TOKEN`) |
| Primal–dual audit, hierarchical prototypes, demo on saved pipeline | Planned (P2) |

## Quickstart

The pinned environment is Python 3.14.0 (see the header of `requirements.txt`). Install dependencies from the repository root:

```bash
python -m venv .venv
source .venv/Scripts/activate  # Git Bash on Windows; use .venv/bin/activate on Linux/macOS
python -m pip install -r requirements.txt
```

`requirements.txt` pins exact versions only for packages that the code imports. To execute the notebook you also need Jupyter, which is not pinned.

Place the Kaggle tables under `data/raw/` and the external source CSVs under `data/external/`.

### Fixed folds

`src/folds.py` writes `data/processed/folds.csv` (`SK_ID_CURR,fold`, folds 1..5) once from the full training table, together with its `folds.csv.sha256`. Every module calls `get_folds(frame)`, so sampled runs keep each row's fixed fold. Every OOF file and every `results_master.csv` row records the folds hash and the row count.

### Run isolation

All writers go through `src/results_log.py`:

- Full runs (`--sample-frac 1.0` without `--smoke`) write to `results/runs/<UTC stamp>_<exp>/`. Only these runs publish copies to the legacy locations (`results/*.csv`, `results/oof_predictions/`, `results/submissions/`, `data/processed/`) and append to `results/results_master.csv`.
- Smoke or sampled runs write only to `results/smoke/<UTC stamp>_<exp>/` and `results/smoke/results_master_smoke.csv`, so they can never overwrite full-run artifacts.

Each run directory contains `run_meta.json`, which records the arguments, environment, package versions, git commit and folds hash.

### Smoke commands

```bash
export PYTHONIOENCODING=utf-8
python -m src.run_experiments --sample-frac 0.05 --smoke --suites baselines
python -m src.ablation_experiments --sample-frac 0.05 --smoke --stages E0,E3,G1 --max-folds 1
python -m src.predict_kaggle --sample-frac 0.05 --smoke --models lightgbm,dual
python -m src.eda --sample-frac 0.05 --smoke
python -m src.eda_shift --smoke          # raw columns only; runs in seconds on full data
```

`--stages` overrides `ablation.stages` in `config.yaml`; valid stages are E0–E9 and G0–G3. `--max-folds N` with N < 5 is for debugging only and is never official. `--models` takes a comma list from `lightgbm,xgboost,catboost,dual,hybrid`.

### Full runs

```bash
python -m src.eda --sample-frac 1.0
python -m src.reproduce_papers --sample-frac 1.0
python -m src.run_experiments --sample-frac 1.0 --suites baselines,prototypes,knn,proposed,external,kaggle
python -m src.ablation_experiments --sample-frac 1.0
python -m src.predict_kaggle --sample-frac 1.0
python -m src.predict_kaggle_u1 --sample-frac 1.0 --seeds 42 1 2 --n-jobs 4 --r1-oof results/runs/<R1 stamp>_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv
python -m src.posthoc_analysis
python -m src.visualize
python -m src.generate_diagrams
streamlit run app/demo_app.py
```

**Always pass `--suites` to `run_experiments`.** Valid suites are `baselines`, `prototypes`, `knn`, `proposed`, `external`, `export` and `kaggle` (comma list). Without the flag it defaults to `all`, which includes `export`, and a full `export` run overwrites `data/processed/`. Run `export` only on purpose. A run with a subset of suites writes to its own `results/runs/<stamp>_run_experiments_<suites>/` directory, so parallel runs with different suites do not overwrite each other.

Real sampled application runs still aggregate the six real relational tables. Synthetic smoke data is used only when `data/raw/` has no CSV inputs.

### Checkpoint C upgrades and findings

The results, run directories and review notes for everything below are in `audit/checkpoint_c.md`. Findings scripts are pilots by default (20% stratified sample, fixed outer fold 1, written to `results/smoke/`) unless their docstring says they are analysis-only on saved full-data OOF files. Kaggle leaderboard scores are descriptive only and never select a model, weight or threshold.

Main modules:

- `src/predict_kaggle_u1.py`: refits U1 tuned LightGBM through the shared `FoldPipeline` Kaggle path on the fixed folds, optionally seed-bagged (`--seeds 42 1 2`). It writes `sub_lightgbm_tuned_u1_*.csv`. With `--r1-oof`, it also checks OOF parity against R1's U1 run.
- `src/posthoc_full.py`: full post-hoc analysis of saved OOF files (`--oof`). It covers class-wise metrics at a threshold not tuned on the evaluated fold, calibration with a Brier decomposition, subgroup metrics with CIs, and error cases. With `--pipelines-dir`, it adds TreeSHAP global and waterfall plots and medoid borrower profiles.
- `scripts/findings_full.py`: multi-fold runner for F2 and F4 (`--findings f2 f4 --folds ...`).

`scripts/findings/`, one line each:

- **H (hypotheses)**
  - `h1_seed_noise.py`: method gains compared with seed-to-seed noise.
  - `h2_imbalance_calibration.py`: imbalance tricks vs ranking and calibration (`--fold k` runs one outer fold).
  - `h3_gain_shrinkage.py`: whether ablation gains shrink as training data grows (analysis of saved ablation runs only).
  - `h5_shift_coverage.py`: relational-table coverage shift between train and Kaggle test, and coverage-reweighted AUROC.
  - `h7_fairness.py`: subgroup fairness on OOF predictions, with an optional pilot that drops `CODE_GENDER`.
- **U (upgrades)**
  - `u4_blend_calibrate.py`: cross-fitted OOF blend plus cross-fitted recalibration.
  - `u5_seed_bag.py`: seed-bagged U1 tuned LightGBM.
  - `u6_noise_ceiling.py`: rough AUROC ceiling from label noise among same-borrower pairs (assumption-laden estimate).
  - `u7_small_data_curve.py`: small-data learning curve, plain LightGBM vs prototype features.
  - `u8_profit_curve.py`: expected profit vs approval rate on saved OOF files, under stated loan-economics assumptions.
  - `u8_profit_curve_full.py`: wrapper that runs U8 on full-data OOF files into an official run directory.
  - `u9_cv_vs_kaggle_gap.py`: descriptive CV-vs-Kaggle gap table, read from `tables/kaggle_submissions.csv`.
- **N (new questions)**
  - `n1_missingness_only.py`: how much risk is predicted only by which fields are empty.
  - `n2_topk_curve.py`: AUROC against the number of top-k encoded features.
  - `n3_hard_defaults.py`: profile of defaults the model ranks as low risk (analysis of saved OOF files only).
- **S (stretch ideas)**
  - `s1_reject_inference.py`: reject inference from refused previous applications.
  - `s2_table_loo.py`: leave-one-table-out and grouped permutation importance per relational table family.
  - `s3_label_propagation.py`: cross-fitted kNN-graph label propagation as a LightGBM feature.
  - `s4_ebm.py`: Explainable Boosting Machine on the top-K features (needs `interpret-core`).
  - `s5_collinearity.py`: dropping redundant and near-duplicate columns.
- **C (out-of-box batch)**
  - `c1_feature_corrclust.py`: correlation clustering of features.
  - `c2_defaulter_archetypes.py`: graph clustering of defaulters and per-archetype model coverage. `--method auto` uses `networkx` when it is installed; the reported runs used the built-in Louvain, so reproduce them with `--method builtin`.
  - `c3_rashomon.py`: model multiplicity in approve/reject decisions.
  - `c4_confident_learning.py`: likely label errors by confident learning (cross-checked with `cleanlab` only if it is installed).
  - `c5_recourse.py`: how much smaller a rejected applicant's loan would have to be for approval.
  - `c6_data_quality.py`: data-quality audit of application train/test and how much the model relies on each artefact.
  - `c7_perturbation_stability.py`: decision flips under small changes to declared inputs.
- **F (findings F1–F4)**: pilots are in `scripts/pilots/` (`f1_same_borrower.py`, `f2_ext_source_dependence.py`, `f3_conformal_reject.py`, `f4_interpretability_cost.py`). Full-data F2 and F4 run through `scripts/findings_full.py`.

C8 (TabPFN) has no script yet. Its model weights need a Prior Labs account and a `TABPFN_TOKEN`.

### Overnight runs

`scripts/overnight.ps1` starts three independent background lanes:

- Lane A runs U1 Kaggle predictions with a 3-seed bag.
- Lane B runs the R2 prototype and kNN suites.
- Lane C runs S2, N3, and H2 one fold at a time.

Each lane logs to `logs/overnight_<lane>.log`. Start it from the repo root with `powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1`. Add `-DryRun` to write only the `.bat` files. `audit/OVERNIGHT_RUNS.md` has the lane table, how to check progress, and the morning follow-up steps. The launcher always passes `--suites` to `run_experiments` and never uploads to Kaggle.

### Tests

```bash
python -m pytest tests -q
```

`tests/test_leakage.py` checks two things. Re-labelling the outer-validation rows leaves the validation and test features of `FoldFeatures` byte-identical, with a positive control on train labels. A training row's OOF target and neighbour encodings do not depend on its own label. `tests/test_ablation_crossfit.py` covers the ablation cross-fitting. `tests/test_inference_parity.py` reads a 2% sample of the real data and is the slowest test.

## Train vs Kaggle Test Shift

`python -m src.eda_shift --smoke` reads only raw application columns. It writes `eda_train_test_shift.csv`, `eda_train_test_shares.csv`, `eda_shift_summary.json` and `fig_eda_train_test_shift.png`. The figures below come from the full-data run `results/smoke/20261205T055509Z_eda_shift/` (307,511 train rows, 48,744 test rows):

| Quantity | Train | Kaggle test |
| --- | ---: | ---: |
| Cash loans share | 90.48% | 99.10% |
| Revolving loans share | 9.52% | 0.90% |
| Credit-to-income median (KS 0.131, the largest shift) | 3.27 | 2.67 |
| Annuity-to-income median (KS 0.019) | 0.163 | 0.166 |
| Age median, years (KS 0.008) | 43.1 | 43.2 |
| `DAYS_EMPLOYED = 365243` share | 18.0% | 19.0% |
| `EXT_SOURCE_1` missing | 56.4% | 42.1% |
| `EXT_SOURCE_3` missing | 19.8% | 17.8% |
| Thin file (2 or more `EXT_SOURCE` missing) | 12.0% | 8.3% |

The train default rate is 8.35% for Cash loans and 5.48% for Revolving loans. The credit-to-income shift persists within Cash loans (KS 0.169), so the contract mix does not explain it.

## Report

The final report is XeLaTeX source in `report/latex/` (`main.tex` plus `sections/`); see `report/latex/README.md`. It compiles on Overleaf with the XeLaTeX compiler. Figures are vendored into `report/latex/figures/`.

## Repository Layout

```text
app/                 Streamlit risk and macro-stress demo (illustrative; does not load a benchmark model)
audit/               Repo map, audit report, external-data validity, STATUS checklist
data/raw/            Kaggle application and relational CSV inputs (read-only)
data/external/       Downloaded World Bank, ILOSTAT, and OECD source CSVs
data/processed/      folds.csv (+ sha256), portable CSV/Parquet export, dataset README
docs/                Plan, diagrams, course material
notebooks/           Executable analysis and results notebook
report/latex/        XeLaTeX final report source
scripts/             Audit, geometry, external-data, pilot (pilots/) and findings (findings/) scripts; overnight.ps1
src/                 Loaders, preprocessing, models, evaluation, EDA, plotting
tests/               pytest suite (leakage, parity, folds, metrics, scaling, logging)
results/             Full-run artifacts; results/runs/ (official) and results/smoke/ (sampled)
```

## Full-Data Results

All rows are post-fix full-data runs on 307,511 training rows with the fixed folds. AUROC is the pooled out-of-fold AUROC; PR-AUC, Brier, KS and ECE are fold means; Fit s and Inference s are mean model-fit and validation-inference seconds per fold. Pre-fix numbers in `results/all_comparisons.csv` are superseded.

| Model | AUROC (pooled OOF) | PR-AUC | Brier | KS | ECE | Fit s | Inference s | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **U1 tuned LightGBM, 3-seed bag (final CV pick)** | **0.79056** | 0.2838 | 0.0657 | 0.4400 | 0.0027 | 3,628 (3 seeds) | — | U1 Kaggle run, `u1_bag3` |
| U1 tuned LightGBM, seed 42 | 0.78988 | 0.2829 | 0.0657 | 0.4381 | 0.0025 | 1,239 | 9.82 | R1 |
| XGBoost | 0.78476 | 0.2763 | 0.0661 | 0.4288 | 0.0028 | 121 | 0.20 | R1 |
| LightGBM (default, `class_weight=balanced`) | 0.78436 | 0.2735 | 0.1748 | 0.4300 | 0.2952 | 82 | 0.50 | R1 |
| CatBoost | 0.77929 | 0.2711 | 0.0664 | 0.4227 | 0.0042 | 41 | 0.11 | R1 |
| Logistic Regression | 0.77672 | 0.2622 | 0.1908 | 0.4185 | 0.3203 | 60 | 0.03 | R1 |
| Stacked L2 logit (LightGBM, XGBoost, CatBoost, Dual, Hybrid) | 0.78560 | 0.2746 | 0.0660 | 0.4305 | 0.0021 | — | — | R6 |
| Hybrid prototype-GBDT | 0.76136 | 0.2364 | 0.0679 | 0.3935 | 0.0020 | 2,692 | 99.10 | R6 |
| Dual-Manifold prototype | 0.69188 | 0.1567 | 0.0717 | 0.2943 | 0.0051 | 3,371 | 6.67 | R6 |

Sources: U1 Kaggle run = `results/runs/20261205T174713Z_predict_kaggle_u1/` (`summary.json`, `kaggle_fold_metrics.csv`, `fit_info.csv` `fit_seconds` summed over the three seeds; inference time not recorded). R1 = `results/runs/20261205T113854Z_run_experiments_baselines/` (`oof/*_all_features.csv`, `fold_metrics.csv` "All Features" rows, `Fit_seconds`, `Inference_seconds`). R6 = `results/runs/20261205T065127Z_predict_kaggle/` (`kaggle_oof_predictions.csv`, `kaggle_fold_metrics.csv`, `kaggle_fold_timings.csv` `model_fit_s`, `valid_inference_s`; the stacker has no timing row). R1 and R6 fit the same LightGBM/XGBoost/CatBoost configurations; R6's pooled AUROCs for those three are 0.78436, 0.78456 and 0.77929.

The 3-seed bag beats U1 seed 42 by +0.00069 [0.00045, 0.00092] (DeLong p=1.4e-8, `summary.json` `delong_bag_vs_first_seed`). U1 seed 42 beats default LightGBM by +0.0055 [0.0048, 0.0062] (p=8e-53, `audit/checkpoint_c.md`). The U1 refit through the Kaggle path reproduces R1's OOF predictions (max |diff| 5.9e-8, `summary.json` `parity_vs_r1`).

Kaggle late-submission private leaderboard scores (descriptive only, never used for selection; `tables/kaggle_submissions.csv`): U1 3-seed bag 0.79078, U1 seed 42 0.79071, XGBoost 0.78567, stacked 0.78512, LightGBM 0.78314, CatBoost 0.77683, Hybrid 0.75709, Dual-Manifold 0.69862. Pre-audit scores (public/private): LightGBM 0.76905/0.76712, Dual-Manifold 0.55559/0.55194, Hybrid 0.51700/0.50912; the degenerate prototype scores are explained by P0-01.
