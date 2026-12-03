# 00 — Repository Map & Phase 0 Reconnaissance

Date: 2026-12-03 · Branch: `final-upgrade` (created from `main` @ `eac11bb`; uncommitted working-tree changes carried over, not yet committed)
Scope: read-only reconnaissance. **No source file was modified.** The smoke run was executed in an isolated sandbox copy, so nothing under `results/` or `data/processed/` was touched by this phase.

---

## 1. TL;DR

1. **The Kaggle collapse is not a train/test inference bug, and it is not caused by leakage.** The Dual-Manifold and Hybrid models are already near random **inside 5-fold CV**:
   - current code: Dual 0.503 and Hybrid 0.560 AUROC;
   - old full-data Hybrid OOF: about 0.51.

   Their Kaggle scores (0.552 and 0.509) therefore *match* their own validation. These models were never strong. Only the GBDT numbers (LightGBM CV 0.7727 → Kaggle 0.767) were ever being reproduced.
2. **Root cause, measured on one 5 % fold.** `LeakFreePreprocessor` fits `RobustScaler` **after** median imputation ([preprocessing.py:538-542](../src/preprocessing.py#L538-L542)), which causes a chain of failures:
   - In sparse windowed features the imputed median fills most of the column, so the inter-quartile range (IQR) is 0. sklearn then sets the scale to 1, and raw currency values pass through unscaled. Example: `previous_credit_90d_mean`, where p99 |x| = 9.9e5. In total, 58 of 696 features have p99 |x| > 10.
   - `feature_selection=importance_weighted` keeps all 696 columns, with weights up to 78.
   - The resulting prototype distances have a median of about 370 and a maximum of 6.7e4.
   - In the balanced submodel, the RBF support `exp(-γ·D²)` underflows. 74–80 % of similarities are exactly 0, and 50–72 % of rows have **all** similarities equal to 0, so their support score is constant.
   - **Dual-Manifold:** the stacker coefficients are `[0, 0]` and the output is a single value, so AUROC is 0.500.
   - **Hybrid:** the `LogisticRegression` stacker receives unscaled distance meta-features (std 2.5e3–1.7e4) next to the GBDT probabilities. It ends with every coefficient ≈ 0. Its raw AUROC is 0.569, although its LightGBM/XGB/CatBoost input columns alone score 0.63–0.65 (in the K=3, 24-tree smoke setting).
   - Even an oracle "nearest-class-centre margin" only reaches 0.53–0.57 AUROC, so the distance geometry itself is broken, not just the probability mapping.
3. **Data-loss incident before this audit.** A `--sample-frac 0.05 --smoke` run at 11:07–11:44 (before Phase 0) overwrote these files with 15,375-row outputs:
   - `results/all_comparisons.csv`, `fold_metrics.csv`, `run_summary.json`;
   - 7 full-data OOF files;
   - `data/processed/*`;
   - all `results/submissions/*`.

   `results/` and `data/processed/` are gitignored, so they cannot be recovered. **The files that were uploaded to Kaggle no longer exist.** Every output path ignores `--smoke` and `--sample-frac`.
4. **Nothing under `results/` is VERIFIED.** Every writer in `src/` was edited after the last full-data run (12-03 02:39).

---

## 2. Pipeline diagram (as actually implemented)

```mermaid
flowchart TD
  RAW["data/raw: application_train/test + 6 relational CSVs"] --> DL["data_loader.load_application<br/>stratified sample_frac (seed 42)<br/>DAYS_EMPLOYED 365243 → NaN + flag<br/>6-table lifetime + 60/90/180/365d aggregates"]
  EXT["data/external: World Bank CPI · ILOSTAT · OECD"] --> EF["external_data.add_external_features<br/>A, C = row-constant broadcast<br/>B = 3 skill buckets via OCCUPATION_TYPE"]
  DL --> EF --> NF["run_experiments.numeric_features"]
  NF --> CV["StratifiedKFold(5, shuffle, 42)<br/>⚠ indices NOT saved; rebuilt in 6 modules"]
  CV --> ENC["FoldCategoricalEncoder (outer-train only)<br/>inner-OOF target enc · freq enc · group means<br/>neighbors_target_mean_500 · EXT_SOURCE OOF imputers"]
  ENC --> LFP["LeakFreePreprocessor (outer-train only)<br/>winsor 1/99 → median impute → RobustScaler ⚠<br/>MI + LGBM-gain weights / Top-K"]
  LFP --> M1["GBDT / LR / k-NN"]
  LFP --> M2["Balanced & One-Class prototypes<br/>⚠ exp(-γD²) underflow"]
  M2 --> DM["Dual-Manifold stack + isotonic ⚠ constant"]
  DM --> HY["Hybrid: Dual meta + LGBM/XGB/Cat → LR stack ⚠ unscaled"]
  M1 --> HY
  M1 & DM & HY --> MET["metrics.calculate_metrics<br/>AUROC · PR-AUC · Brier · KS · ECE"]
  MET --> R1["results/all_comparisons.csv · fold_metrics.csv"]
  MET --> R2["results/oof_predictions/*.csv"]
  EF --> PROC["data/processed/*.parquet/csv ⚠ overwritten by smoke"]
  EF -->|train_frame| PK["predict_kaggle.run: same folds; lgbm, xgb, cat, dual, hybrid<br/>rank → Ridge → LGBM-anchored blend"]
  RAW -->|application_test| PK
  PK --> SUB["results/submissions/sub_*.csv ×4 (2 identical)"]
  EF --> AB["ablation_experiments E0–E9 (untracked, never run)"] --> ABR["results/ablation_e0_e9.*"]
  EF --> RP["reproduce_papers: 9 methods × ±external"] --> RPO["results/paper_*"]
  EF --> EDA["eda"] --> EDAO["results/eda/*"]
  R2 --> PH["posthoc_analysis ⚠ overwrites fold_metrics.csv"] --> PHO["significance · subgroup · business · cases"]
```

---

## 3. File → role table

| File | Git | Role | Status | Writes |
|---|---|---|---|---|
| [src/data_loader.py](../src/data_loader.py) | tracked, modified | Raw load, 6-table aggregation, sentinel handling | Implemented | — |
| [src/external_data.py](../src/external_data.py) | tracked | World Bank / ILOSTAT / OECD features | Implemented (validity: see Phase 1 P0-02) | — |
| [src/preprocessing.py](../src/preprocessing.py) | tracked, modified | `FoldAdvancedFeatureEngineer`, `FoldCategoricalEncoder`, `LeakFreePreprocessor` | Implemented; **scaling defect** | — |
| [src/run_experiments.py](../src/run_experiments.py) | tracked, modified | Main 5-fold benchmark, then calls predict_kaggle | Implemented | all_comparisons, fold_metrics, oof_predictions/, run_summary, data/processed/*, + all predict_kaggle outputs |
| [src/traditional_models.py](../src/traditional_models.py) | tracked, modified | LR/LGBM/XGB/Cat factories; `HybridPrototypeGBDTClassifier` | Implemented; **stacker defect** | — |
| [src/prototype_model.py](../src/prototype_model.py) | tracked, modified | Balanced / One-Class / Dual-Manifold prototypes, k-NN, FacilityLocation, FL-Median | Implemented; **degenerate** | — |
| [src/metrics.py](../src/metrics.py) | tracked | AUROC, PR-AUC, Brier, KS, ECE | Implemented (no Gini/F1/Sens/Spec) | — |
| [src/predict_kaggle.py](../src/predict_kaggle.py) | tracked, modified | 5-fold test inference + rank/Ridge blend | Implemented | submissions/*, kaggle_*.csv |
| [src/reproduce_papers.py](../src/reproduce_papers.py) | tracked, modified | 9 literature methods × ±external | Implemented, Evaluated (pre-audit) | paper_* |
| [src/ablation_experiments.py](../src/ablation_experiments.py) | **untracked** | E0–E9 ladder | Implemented, never run; E9 scored in-sample | ablation_e0_e9.*, sub_fl_medoid_hybrid_e9.csv |
| [src/distances.py](../src/distances.py) | **untracked** | Gower / weighted-overlap distances | Implemented (unit-tested only) | — |
| [src/relational_clustering.py](../src/relational_clustering.py) | **untracked** | Static vs behavioural split, behavioural clusterer | Implemented, not evaluated | — |
| [src/experimental_primal_dual.py](../src/experimental_primal_dual.py) | **untracked** | Metric-axiom auditor, primal-dual FL (P2) | Implemented, not evaluated | — |
| [src/posthoc_analysis.py](../src/posthoc_analysis.py) | tracked | Significance, subgroup, business impact, case studies | Implemented; name-match bug | overwrites fold_metrics.csv + 6 files |
| [src/eda.py](../src/eda.py) | tracked | EDA tables/figures | Implemented, Evaluated (12-02) | results/eda/*, figures/eda/* |
| [src/visualize.py](../src/visualize.py) | tracked | fig1–fig3 | Implemented | results/figures/* |
| [src/generate_diagrams.py](../src/generate_diagrams.py) | tracked | Static architecture PNGs | Implemented | docs/diagrams/* |
| [src/generate_architecture_report.py](../src/generate_architecture_report.py) | **untracked** | Markdown report built from the ablation output | Implemented, input missing | results/architecture_upgrade_report.md |
| [app/demo_app.py](../app/demo_app.py) | tracked | Streamlit demo | **Hand-written formula, loads no model** | — |
| [tests/test_prototype_upgrade.py](../tests/test_prototype_upgrade.py) | **untracked** | 6 unit tests (distances, FL, config) | Implemented | — |
| notebooks/full_analysis_and_report.ipynb | tracked, modified | Narrative notebook | — | — |

---

## 4. P0-01 diagnosis: both hypotheses

### (a) Train/test inference mismatch: **rejected as the cause**
- The test set goes through the same `load_application` and `add_external_features` as train ([data_loader.py:568-573](../src/data_loader.py#L568-L573)). Schema and float32 dtypes are asserted ([predict_kaggle.py:163-175](../src/predict_kaggle.py#L163-L175)).
- The encoder, winsorizer, imputer, scaler and missing mask are all fitted on the outer-train fold only. Validation and test both go through the same `transform` path ([predict_kaggle.py:195-239](../src/predict_kaggle.py#L195-L239)).
- Real but secondary defects:
  - In the **committed** code (HEAD, which most likely produced the uploaded files), Dual and Hybrid fitted the stacker and isotonic map on inner-OOF models but predicted with full-data refits. The current working tree already fixed this.
  - The isotonic map is fitted on `cross_val_predict` output but applied to a stacker fitted on all rows, which produces heavy ties.
  - These defects hit validation and test equally, so they cannot explain a CV-vs-LB gap. There is no such gap.
- Test-set-adjacent issues in the current `predict_kaggle.py`, to fix in P0-01:
  - The blend weight is chosen from statistics of the test predictions ([predict_kaggle.py:291-301](../src/predict_kaggle.py#L291-L301)).
  - `hybrid_oof_*` is scored in-sample ([:336-341](../src/predict_kaggle.py#L336-L341)).
  - `sub_grandmaster` is byte-identical to `sub_calibrated`.
  - The shift guard is disabled on sample runs.

### (b) CV inflation from leakage: **rejected**
- `neighbors_target_mean_500` uses inner 3-fold OOF for outer-train rows, so a row is never its own neighbour ([preprocessing.py:116-128](../src/preprocessing.py#L116-L128)). Validation and test rows query an outer-train-only index ([:166-183](../src/preprocessing.py#L166-L183)).
- OOF target encoding, frequency encoding, group means, winsorization, imputation, scaling, MI+gain weights, SMOTE, prototypes and calibrators are all fitted on outer-train rows only.
- No OOF file scores suspiciously high relative to its Kaggle result. LightGBM full OOF is 0.7727 and its Kaggle private score is 0.767.
- The full P0-03 table will be in Phase 1 (`audit/01_audit_report.md`).

### (c) Actual cause: model defect, visible in CV
Measured on 5 % sample, fold 1, current code. Script: `scratchpad/smoke/diag_proto.py`, run in the sandbox. These are diagnostic numbers, not reportable results.

| Probe | K=3 | K=10 | K=30 |
|---|---|---|---|
| Distance median / max | 388 / 6.7e4 | 359 / 6.7e4 | 370 / 6.8e4 |
| Share of RBF similarities = 0 | 0.744 | 0.775 | 0.801 |
| Rows with all similarities = 0 | 0.715 | 0.579 | 0.503 |
| Balanced prototype AUROC | 0.527 | 0.491 | 0.495 |
| Oracle class-margin AUROC | 0.563 | 0.534 | 0.567 |
| One-class outlier AUROC | 0.524 | 0.530 | 0.537 |

Downstream effects:
- Dual-Manifold (K=3) gives AUROC 0.500 with 1 unique output; its stacker coefficients are `[0, 0]`.
- Hybrid gives AUROC 0.569 before isotonic; every stacker coefficient rounds to 0.000.
- Supporting full-data OOF (pre-audit):
  - `balanced_prototype_em_overlap_l1_k30` predicts **0.5000 for all 307,511 rows**.
  - With fewer and better-scaled features the model works: Top-20 tier gives 0.718, Top-80 0.596, all features 0.533.

**Fix direction for P0-01 (applies to Phase 2):**
1. Fit the scale on observed values only, or use a fallback scale when IQR = 0 (e.g. std or MAD on non-missing values), and clip the scaled range.
2. Normalise feature weights to sum to 1 and cap them.
3. Compute similarities with a log-sum-exp / softmax over −D/τ with τ set from a training distance quantile.
4. Standardise meta-features before the stacker, or use a GBDT stacker.
5. Add the parity test and the hard/soft submission assertions from the plan.
6. Route every output path through a run directory that depends on `--smoke` and `--sample-frac`.

---

## 5. Results inventory (summary; full table in Phase 1)

| Group | Rows | Status |
|---|---|---|
| 30 full-data OOF files (LR/LGBM/XGB/Cat tiers, prototype tiers, k-NN, LGBM external ablation), 12-03 00:15–02:15 | 307,511 | **UNVERIFIED**: reproducible by current code once re-run. `lightgbm_+all_3_external_sources` is byte-identical to `lightgbm_all_features`. |
| 7 smoke OOF files (lgbm top-40, bp top-40, bp sup l2 K30, kNN k15 inv l2, dual, hybrid, lgbm internal-only) | 15,375 | **UNVERIFIED**: smoke output; the full versions were lost. |
| all_comparisons.csv, fold_metrics.csv, run_summary.json | smoke | **UNVERIFIED**: the full comparison table no longer exists. |
| paper_reproduction_comparison.csv + 18 paper OOFs | 307,511 | **UNVERIFIED**: pre-audit. Source of the 0.7745/0.2629/0.0668 P3 XGB+SMOTE numbers. |
| statistical_significance, subgroup_fairness_audit, business_impact_curve, case_studies, fig1/6/7 | full | **UNVERIFIED**: built from Hybrid/Dual OOFs that have since been overwritten. |
| fig2_external_data_ablation.png | — | **UNVERIFIED / orphaned**: its source table is gone. |
| kaggle_*.csv, submissions/* | smoke-trained | **UNVERIFIED**: these are not the uploaded files. |
| kaggle_postmortem_and_roadmap.md | — | **Orphaned** (no writer). Its hypothesis that the stacker/refit mismatch caused the collapse is superseded by §4 (c). |
| eda/*, figures/eda/* (12-02) | full | **UNVERIFIED**: closest to verifiable (eda.py unchanged), but data_loader changed since. |
| Required by plan but missing: results_master.csv, folds.csv, kaggle_submissions.csv, ablation_e0_e9.csv | — | Planned |

---

## 6. Timing: `--sample-frac 0.05 --smoke` (15,375 rows)

Environment:
- Windows 11 Pro 10.0.26200, 20 logical CPUs.
- Python 3.14.0 (`.venv`).
- CPU: Intel Core i7-12700 (12th gen), 39.6 GB RAM.
- Libraries: numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10.

| Step | Wall-clock (5 %) | Naive ×20 extrapolation to 307,511 rows* |
|---|---|---|
| load_application (read 2.5 GB raw + 6-table aggregation) | 31 s | ~3–5 min (I/O bound, sub-linear) |
| prepare_fold_preprocessors, Top-40 tier (5 folds: encoder incl. 500-NN + EXT regressors, preprocessor) | 123 s | ~40–60 min (the 500-NN query is super-linear) |
| prepare_fold_preprocessors, second tier | 149 s | ~50–70 min |
| LightGBM Top-40 (5 folds, 24 trees) | 9 s | ~5 min at 300 trees |
| Balanced Prototype sup l2 K30 | 129 s | ~45 min+ |
| Balanced Prototype Top-40 | 8 s | ~3 min |
| Missing-aware k-NN k15 | 34 s | bounded by the 10k reference subset, ~10 min |
| Dual-Manifold K=3 | 91 s | ~30 min+ at K=10 |
| Hybrid K=3, fast_mode | 127 s | ~1.5–2 h at K=8 with 300 trees |
| LightGBM Internal Only (incl. its own encoder refit) | 240 s | ~60–80 min |
| predict_kaggle (5 models × 5 folds, each fold re-fits encoder + preprocessor, + 48,744 test rows). External ablation is skipped in smoke mode | **1,206 s (20.1 min)** | ~3–5 h (dominated by the hybrid + 500-NN encoder) |
| **Total `run_experiments --sample-frac 0.05 --smoke`** | **2,191 s (36.5 min)** | far above 30 min, so Checkpoint C applies |

Sandbox validation AUROC from `predict_kaggle` (5-fold mean, 5 %): lightgbm 0.747, xgboost 0.751, catboost 0.736, **dual 0.504, hybrid 0.562**. These are identical to the earlier on-disk smoke results, which confirms the run is deterministic.

\*The extrapolations are rough. The neighbour-target encoder and the prototype EM scale worse than linearly. Phase 1 will replace them with measurements at 5 % and 20 % to fit the exponent. **Any full run is likely to exceed 30 min**, so the plan requires approval (Checkpoint C).

---

## 7. Other issues found (input to Phase 1)

| # | Issue | Evidence |
|---|---|---|
| K1 | Smoke runs overwrite full-data outputs | run_experiments.py:126-129, 327-329, 455-475; predict_kaggle.py:321-362 |
| K2 | Fold indices not saved; StratifiedKFold rebuilt in 6 places, some with hardcoded 42 | run_experiments:252, predict_kaggle:177, reproduce_papers:149, ablation:146, posthoc:61, eda:331 |
| K3 | No environment or provenance logging; no global seed | grep finds nothing |
| K4 | Ablation E9 stacker fitted and scored on the same OOF rows | ablation_experiments.py:221-234 |
| K5 | Ablation inference timer measures no work; prototype counts and medoid profiles never filled | ablation_experiments.py:150-163, 202-211 |
| K6 | posthoc overwrites fold_metrics.csv with another schema; 2 of 3 comparisons silently skipped (name mismatch) | posthoc_analysis.py:72-84 |
| K7 | run_experiments ignores the config's `preprocessing` and `weighting` blocks (values happen to equal the defaults) | run_experiments.py:65-104 |
| K8 | External sources A and C are a single scalar broadcast to every row | external_data.py:105-131 |
| K9 | `LeakFreePreprocessor` default `winsor_limits=(0.01, 99.0)` mixes two conventions | preprocessing.py:512 |
| K10 | `config.yaml` lists `world_bank_food_cpi`; the file is absent and no code reads it | config.yaml, external_data.py |
| K11 | Demo app computes risk with a hand-written formula | app/demo_app.py:23-32 |
| K12 | `metrics.py` lacks Gini, F1, Sensitivity, Specificity and inner-OOF threshold selection | metrics.py |
| K13 | `run_full.log~` is a stray Jupyter traceback in the repo root | — |
