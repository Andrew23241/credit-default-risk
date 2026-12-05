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

Stage 1 full-data diagnostics found the largest target-conditioned missingness gaps in building and entrance fields (about 7.5 percentage points); `OCCUPATION_TYPE` is less often missing among defaults. `EXT_SOURCE` features have stronger association with the target than the pooled macro and earnings proxies. In the pre-fix paper-baseline run (superseded; re-run pending), OC-SVM and k-NN had weak AUROC (about 0.56 and 0.60); RU-BMA-LGB and class-weighted LightGBM had Brier scores around 0.19 versus an 8.1% default prevalence. Those probability outputs should not be used as calibrated risk estimates without a calibration layer. Paper-level OOF files and their thin-file audit are written to `results/paper_oof_predictions/` and `results/paper_thin_file_audit.csv`.

## Project State (2026-12-05, branch `final-upgrade`)

Source of truth: `audit/STATUS.md`, `audit/01_audit_report.md`, `docs/CLAUDE_CODE_FINAL_PLAN.md`.

- **Phase 0 (reconnaissance)**: repository map in `audit/00_repo_map.md`.
- **Phase 1 (audit)**: `audit/01_audit_report.md` and `audit/external_data_validity.md`. Root cause of the degenerate prototype/Kaggle scores (P0-01): scaling after imputation blew up distances. The external data adds no signal as implemented (P0-02). The main CV path has no target leakage, but several in-sample fits were found (P0-03).
- **Phase 2 (fixes; in progress)**: P0 code is done. That covers observed-value scaling, the prototype similarity and stacker, a shared `FoldPipeline` for validation and Kaggle inference, cross-fitted stackers, ablation features and calibrators, and a zero-fill scope fix. It also adds fixed folds, extended metrics (Gini, exact KS, F1/sensitivity/specificity at an inner-OOF threshold, DeLong) and run-isolated logging. Pilots for the approved upgrades (U1–U3, F1–F4, G1–G3) run on 20% samples before any full-data run.
- **External data**: decision option (c), with fallback (a). The legacy coarse merge is reported as a negative result, and a fine-grained rebuild with a before/after ablation is under way. Macro and regional series enter only as labelled scenario/proxy features. There is no regional join and no calendar date derived from `DAYS_*` columns.
- The full-data results table below is still pending. Kaggle leaderboard scores are reported for reference only and are never used for model selection.

### Method status

| Component | Status |
| --- | --- |
| Fold-local preprocessing (`LeakFreePreprocessor`, `FoldCategoricalEncoder`) with inner-OOF target encodings | Implemented |
| Fixed folds `data/processed/folds.csv` (StratifiedKFold 5, shuffle, seed 42) shared by all modules | Implemented |
| Metrics: AUROC, Gini, PR-AUC, Brier, exact KS, F1/Sens/Spec at inner-OOF threshold, DeLong | Implemented |
| Run isolation + `results_master.csv` provenance | Implemented |
| Shared `FoldPipeline` inference for Kaggle submissions, cross-fitted L2 stacker | Implemented (smoke-tested; full run pending) |
| GBDT baselines (LightGBM / XGBoost / CatBoost) | Evaluated on the pre-fix pipeline; must be re-run after P0 fixes |
| Dual-Manifold / Hybrid prototype models | Implemented (P0-01 fixed); full-data evaluation pending |
| Ablation ladder E0–E9 and geometry stages G0–G3 | Implemented (5% smoke run of all 14 stages); full run pending |
| Literature baselines (Song, Weng, Monje, Zhang, Kang approximations) | Evaluated on the pre-fix pipeline; re-run pending |
| Train vs Kaggle-test shift EDA (`src/eda_shift.py`) | Implemented (see below) |
| Automated leakage tests (`tests/test_leakage.py`) | Implemented |
| U1 tuned LightGBM, U2 shift weights, U3 kNN/missing-count features, F1–F4, S1–S5 | Planned (pilots in `scripts/pilots/`) |
| Rebuilt fine-grained external integration | Planned (in progress) |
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
python -m src.run_experiments --sample-frac 0.05 --smoke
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
python -m src.run_experiments --sample-frac 1.0
python -m src.ablation_experiments --sample-frac 1.0
python -m src.predict_kaggle --sample-frac 1.0
python -m src.posthoc_analysis
python -m src.visualize
python -m src.generate_diagrams
streamlit run app/demo_app.py
```

Real sampled application runs still aggregate the six real relational tables. Synthetic smoke data is used only when `data/raw/` has no CSV inputs.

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
scripts/             Audit, geometry, external-data and pilot scripts
src/                 Loaders, preprocessing, models, evaluation, EDA, plotting
tests/               pytest suite (leakage, parity, folds, metrics, scaling, logging)
results/             Full-run artifacts; results/runs/ (official) and results/smoke/ (sampled)
```

## Full-Data Results

This table will be filled from `results/results_master.csv` after the post-fix full-data run. Pre-fix numbers in `results/all_comparisons.csv` are superseded. Pre-audit Kaggle leaderboard scores (public/private), for reference only: LightGBM 0.76905/0.76712, Dual-Manifold 0.55559/0.55194, Hybrid 0.51700/0.50912. The degenerate prototype scores are explained by P0-01.

| Model | AUROC | PR-AUC | Brier | KS | Fit s | Inference s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full run pending | — | — | — | — | — | — |
