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

External sources are required for the default all-source run:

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

Stage 1 full-data diagnostics found the largest target-conditioned missingness gaps in building and entrance fields (about 7.5 percentage points); `OCCUPATION_TYPE` is less often missing among defaults. `EXT_SOURCE` features have stronger association with the target than the pooled macro and earnings proxies. In the paper-baseline run, OC-SVM and k-NN had weak AUROC (about 0.56 and 0.60); RU-BMA-LGB and class-weighted LightGBM had Brier scores around 0.19 versus an 8.1% default prevalence. Those probability outputs should not be used as calibrated risk estimates without a calibration layer. Paper-level OOF files and their thin-file audit are written to `results/paper_oof_predictions/` and `results/paper_thin_file_audit.csv`.

## Quickstart

Use Python 3.11 or newer. Install dependencies from the repository root:

```bash
python -m venv .venv
source .venv/Scripts/activate  # Git Bash on Windows; use .venv/bin/activate on Linux/macOS
python -m pip install -r requirements.txt
```

Place the Kaggle training tables under `data/raw/` and the three renamed external source CSVs under `data/external/`. Then run:

```bash
python -m src.eda --sample-frac 1.0
python -m src.reproduce_papers --sample-frac 1.0
python -m src.run_experiments --sample-frac 1.0
python -m src.predict_kaggle --sample-frac 1.0  # optional standalone regeneration
python -m src.posthoc_analysis
python -m src.visualize
python -m src.generate_diagrams
jupyter nbconvert --to notebook --execute --inplace notebooks/full_analysis_and_report.ipynb
streamlit run app/demo_app.py
```

For a quick pipeline check, run `python -m src.eda --sample-frac 0.05` and `python -m src.run_experiments --sample-frac 0.05 --smoke`. Real sampled application runs still aggregate the six real relational tables; synthetic smoke data is used only when the raw directory has no CSV inputs. The smoke runner exercises representative CV models and all three submission validators. The full-data export is written to `data/processed/home_credit_preprocessed_with_external.csv` and `.parquet`. Intermediate and final benchmark artifacts live in `results/`.

## Repository Layout

```text
app/                 Streamlit risk and macro-stress demo
data/raw/            Kaggle application and relational CSV inputs
data/external/       Renamed World Bank, ILOSTAT, and OECD source CSVs
data/processed/      Portable CSV/Parquet export and dataset README
docs/diagrams/       High-resolution architecture PNGs
notebooks/           Executable analysis and results notebook
src/                 Loaders, preprocessing, models, evaluation, and plotting
results/              Generated metrics, OOF predictions, audits, and figures
```

## Full-Data Results

The table below is populated from the latest completed 307,511-row run of `results/all_comparisons.csv`. The values are fold mean ± standard deviation; runtime is mean seconds per fold.

| Model | AUROC | PR-AUC | Brier | KS | Fit s | Inference s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full run pending | — | — | — | — | — | — |