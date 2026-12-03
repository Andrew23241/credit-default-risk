# DSP 2026 Fall Term Project — Final-Phase Code Audit, Upgrade & Report Framework


## 0. Project Facts & Timeline

| Field | Value |
| :--- | :--- |
| **Group / Part / Team index** | `group_B_part_2_team_19` (Group B, Part 2, Team 19) |
| **Team Members** | 李嘉盛、黃昱博、簡駿騏 |
| **Topic (one line)** | Missing-Aware Adaptive Facility-Location Prototype & Hybrid GBDT Modeling for Imbalanced Credit Default Risk |
| **Domain category** | Finance (Consumer Credit Underwriting & Default Risk Scoring) |
| **Main dataset + source/citation** | Home Credit Default Risk (Ana Lina Morelia, inversion, KirillOdintsov, and Martin Kotek, 2018, Kaggle; 7 relational tables: `application_train` 307,511 rows $\times$ 122 cols, `application_test` 48,744 rows $\times$ 121 cols, plus `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`) |
| **External dataset(s)** | 1. World Bank Macro CPI / Inflation Indicators (`data/external/`)<br>2. ILOSTAT Occupational Earnings Benchmarks (`data/external/`)<br>3. OECD Cost-of-Living & Average Annual Wage Indices (`data/external/`) |
| **Task type** | Binary classification (`TARGET` $\in \{0, 1\}$, severe class imbalance: `91.9%` non-default vs. `8.1%` default) |
| **Final-presentation upload deadline** | `2026/12/12 (Sat) 11:59 a.m.` (B-Part 2: slides `.pptx` + video `.mp4`, video **≤ 20 min** or the team gets 50%) |
| **On-site Q&A** | **`2026/12/15 (Tue)`** (video played, ~5 min Q&A; every member must answer) |
| **Final report + dataset zip deadline** | `2026/12/22 (Tue) 23:59` (`group_B_part_2_team_19_final_report.pdf`, `group_B_part_2_team_19_dataset.zip`) |
| **Report language** | English (with bilingual section titles matching the official NYCU template) |
| **Compute available** | Local CPU (Windows, `float32` memory-efficient tabular pipeline; keep full-dataset runs modular and avoid $O(n^2)$ dense matrices) |
| **Slides status** | **Ignore old progress-update slides.** Generate fresh final-presentation slide outlines, diagrams, and verified tables directly from the upgraded code and `results/` outputs. |

### 0.1 Freeze Schedule (hard milestones)

| Date | Milestone | Scope |
| :--- | :--- | :--- |
| **12/3–12/4** | Phase 0–1 done | Repo map, P0-01 diagnosis, P0-02 external-data validity audit, full audit report |
| **12/5–12/7** | Phase 2 P0 + P1 code done | Inference fix, leakage fixes, distances, FL-Median, ablation runner; timing on 5% sample |
| **12/8 23:59** | **Experiment freeze** | All full-data runs needed for the presentation finished; `results/results_master.csv` frozen for slides |
| **12/9** | Figures, tables, slide blueprint, Q&A prep | Phase 3 outputs |
| **12/10** | Build slides | From blueprint only |
| **12/11** | **Record video** | Each member speaks; per-section time budget; total ≤ 20 min, no speed-up |
| **12/12 11:59 a.m.** | Upload | Correct assignment division (B / Part 2) — wrong division = 0 |
| **12/13–12/14** | Q&A rehearsal | Using `audit/03_qa_prep.md` |
| **12/15** | Q&A | Log every comment verbatim into `report/FEEDBACK_LOG.md` the same day |
| **12/16–12/22** | Report + post-Q&A fixes, dataset zip, demo, P2 items | Phase 4 completion, Phase 5–6 |

Nothing in Phase 5–6 or P2 may delay a milestone before 12/12.

---

## 1. Current Methods Inventory (What We Already Built vs. What We Are Upgrading)

Claude Code must inspect and build upon our existing architecture in `src/` rather than discarding working modules:

### 1.1 Traditional & Literature Benchmark Methods (`Implemented & Evaluated`)
- **Classical Tabular Models (`src/traditional_models.py`):**
  - Regularized `LogisticRegression` (`max_iter=1500`) across Top-20 / Top-40 / Top-80 feature tiers.
  - Gradient Boosted Decision Trees: `LightGBM`, `XGBoost` (best current 5-fold CV: `0.7747` AUROC / `0.2629` PR-AUC / `0.0668` Brier — **to be re-verified** after the leakage audit), and `CatBoost` across All-Features and Top-K tiers.
  - Missing-Aware `k-NN` benchmarks (`k=15, 51`, `uniform` vs. `inverse_distance`, `overlap_l2` vs. `overlap_cosine`).
- **5 Literature Baselines (`src/reproduce_papers.py`):**
  - **P1 (Song et al., *Inf. Sci.* 2023):** One-Class SVM on `y=0` training cases + train-only logistic boundary adjustment.
  - **P2 (Weng et al., *Res. Int. Bus. Financ.* 2025):** `RU-BMA-LGB` (3-seed random-undersampling LightGBM ensemble weighted by inner-validation Brier loss).
  - **P3 (Monje et al., *Comput. Econ.* 2026):** `XGBoost + SMOTE` (fitted strictly inside CV folds) and distance-weighted `k-NN`.
  - **P4 (Zhang et al., *Systems* 2025):** `Class-Weighted LightGBM` and `SMOTE + Gradient Boosting`.
  - **P5 (Kang et al., *JIWE* 2025):** `SMOTE + Random Forest`, `SMOTE + Decision Tree`, and `SMOTE + XGBoost`.
  - **Labelling rule (Common Issues):** call a paper **"Reproduced"** only if the original paper evaluated on Home Credit with a comparable protocol **and** our result is close to the reported number. Otherwise call it a **"Re-implemented baseline"**. Maintain `tables/literature_baselines.csv`: `paper | method | original dataset | original split/protocol | original reported metric | our Home Credit 5-fold result | label (Reproduced / Re-implemented) | notes`.

### 1.2 Our Custom Proposed Methods (`Implemented — To Be Diagnosed & Upgraded`)
- **Multi-Source Relational + External Macroeconomic Feature Pipeline (`src/data_loader.py`, `src/preprocessing.py`):**
  - Aggregates all 6 relational tables (`bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`) with lifetime + temporal recency/trend slices (`last 6m/12m` vs. all-time) and merges 3 external sources (World Bank CPI, ILOSTAT wages, OECD cost-of-living) to derive macro-adjusted disposable income and wage stress ratios.
  - Leak-free fold-local `FoldCategoricalEncoder` (inner-fold smoothed OOF target encoding + outer-train frequency encoding) and `Winsorizer` + `RobustScaler`.
- **Missing-Aware Dual-Manifold Prototype Classifier (`src/prototype_model.py`):**
  - Computes pairwise distances (`overlap_l1`, `overlap_l2`, `overlap_cosine`) strictly over jointly observed coordinates $I(x, c) = m_x \odot m_c$ so thin-file borrowers with missing values are not distorted by zero-imputation.
  - **Manifold A (Balanced Class-Centers):** Allocates equal prototype budgets $K$ to `y=0` and `y=1` with EM center refinement and cluster variance tracking so minority defaulters (`8.1%`) are not drowned out by majority non-defaulters (`91.9%`).
  - **Manifold B (One-Class Normal Manifold):** Models normal repayment clusters (`y=0`) and measures radial abnormality scores.
  - **Prototype Geometry Meta-Features + Hybrid GBDT:** Exports minimum class distances, temperature-scaled soft-attention pooling ($\tau \in \{0.5, 2.0\}$), normalized class-separation margin, and variance-normalized Z-distances into a calibrated GBDT stack.
- **Known Bug to Fix Immediately (`P0-01`):** On Kaggle Late Submission (`48,744` test rows), `sub_lightgbm_baseline.csv` scored **`0.76905` Public / `0.76712` Private** (matching CV), whereas `sub_dual_manifold_prototype.csv` (`0.55559` / `0.55194`) and `sub_calibrated_hybrid_ensemble.csv` (`0.51700` / `0.50912`) collapsed. Suspected causes: test-time preprocessing/alignment mismatch in `src/predict_kaggle.py`, **or** CV-inflating leakage in the prototype / neighbour features (see P0-03). Both must be ruled in or out.
- **Core Research Upgrade (`P1-01` to `P1-03`):** Upgrade fixed-$K$ clustering to **Adaptive Facility-Location K-Medoids (`FL-Median`)** ($\min_{C_y} \sum_{i: y_i=y} w_i \min_{c \in C_y} d(x_i, c) + \lambda_y |C_y|$) over actual representative borrowers, paired with overlap-normalized mixed-data distances (`Gower-style` & `Weighted Overlap + Missingness Penalty`), relational behavioral clustering, and a systematic ablation suite (`E0–E9` cumulative + leave-one-out).

---

## 2. Role and Ground Rules for Claude Code

You are acting as a senior data-science reviewer + research engineer for **NYCU 數據科學專題 (Fall 2026)**. Follow the freeze schedule in §0.1.

### Hard Rules
- **Never invent numbers.** Every metric written into any doc must come from a file under `results/` produced by code in this repo. Numbers from before the leakage audit are `UNVERIFIED` until re-run.
- **Ignore previous progress slides.** Do not compare against or preserve numbers from the old progress-update deck; build all final slide blueprints, tables, and figures strictly from current verified runs.
- **Do not modify raw data.** Raw data (`data/raw/`, `data/external/`) is read-only; derived data goes to `data/processed/`.
- **Work on a new git branch (`final-upgrade`).** Commit in small, labelled steps (`fix(P0-01): ...`, `feat(P1-01): ...`).
- **Continuous Git & `README.md` Maintenance:** Keep `.gitignore` updated so raw/processed datasets, `.zip` archives, and large checkpoints are never tracked by Git, and update root `README.md` at the end of **every phase** with current repository structure, architecture overview, CLI commands, and verified reproduction instructions.
- **Ask before any change that:** (a) alters the 5-fold CV split, (b) triggers CPU runs longer than ~30 min, or (c) deletes files.
- **Mark every method/module as `Implemented` / `Evaluated` / `Planned`.** Never present `Planned` as done.
- **Fix random seeds (`42`) and log the environment** (Python, library versions, CPU/RAM hardware) for every run.
- **Prefer small, reviewable diffs over rewrites.** Preserve working components and existing interfaces.
- **Kaggle leaderboard discipline:** the final model is selected by **5-fold CV only**. Late submissions are an external sanity check, capped at **1 submission per finalist model** (log each in `results/kaggle_submissions.csv` with date, file, CV score, Public, Private). Never tune, select features, or pick thresholds based on LB scores.
- **Report honestly:** if a module or the external data gives no measurable gain, report that as a finding with an explanation — do not overclaim.

---

## 3. Requirements Checklist (Condensed from Course Docs — Audit Against ALL of These)

### 3.1 Project-Level (Term Project Spec)
- [ ] Main task is binary classification (`TARGET` default prediction); prototype clustering serves as an interpretable representation & hybrid classification module.
- [ ] Dataset is real, public, $\ge 5,000$ rows after preprocessing (`307,511` rows), interpretable domain features (no PCA-only features), source = Home Credit Default Risk (Kaggle, 2018, completed competition with final leaderboard).
- [ ] External data is mandatory and genuinely separate (World Bank CPI, ILOSTAT occupational wages, OECD cost-of-living/wages), with documented join keys, time alignment, coverage, **and a validity audit (P0-02)**.
- [ ] Evaluation interpreted with credit-underwriting domain knowledge and supporting literature (5 literature baselines + Kaggle top-10 benchmark).
- [ ] Dataset submission: processed dataset files + `README.txt` packaged in `group_B_part_2_team_19_dataset.zip`.

### 3.2 Experimental Correctness (Progress Review Common Issues)
- [ ] Split strategy is explicit: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` preserving the `91.9%` vs. `8.1%` class ratio; the same fold indices are saved to `data/processed/folds.csv` and reused by every experiment.
- [ ] Zero leakage: imputation, `Log1p`/Winsorization/`RobustScaler`, OOF target/frequency encoding, `SMOTE`/undersampling, medoid selection, prototype statistics, probability calibration, and **`neighbors_target_mean_500`** are fitted strictly inside each training fold. Target-derived neighbour features must use **training-fold rows only and exclude the row itself** (inner OOF for training rows).
- [ ] No look-ahead bias: every input feature is available at loan application time (`DAYS_* <= 0`; handle the `DAYS_EMPLOYED = 365243` sentinel explicitly).
- [ ] Kaggle test set (`application_test.csv`, `48,744` rows) is never used for tuning, feature selection, or threshold choice.
- [ ] Identical 5-fold splits, features, and evaluation protocol across all compared models (ablations, traditional baselines, and 5 literature baselines).
- [ ] Metrics fit severe class imbalance: **AUROC**, **Gini (`2*AUROC - 1`)**, **PR-AUC**, **Brier Score**, **KS Statistic**, plus **F1 / Sensitivity / Specificity** at a threshold chosen **on the training fold's inner OOF predictions** (never on the outer validation fold being reported).

### 3.3 Data / EDA
- [ ] Target class distribution (`91.9%` vs. `8.1%`), missingness profile across raw and aggregated tables, and key feature distributions.
- [ ] Distribution comparison across splits and cohorts (age, employment tenure, debt burden, `EXT_SOURCE` tiers, and `Cash loans` vs. `Revolving loans` `90/10` train vs. `99/1` test shift).
- [ ] EDA of the 3 external datasets themselves and their statistical relationship to `TARGET` and borrower income/burden (from the P0-02 validity audit).

### 3.4 Methods
- [ ] IPO / workflow diagram matches actual code (`Input -> Preprocessing -> Modules -> Output`).
- [ ] Each module maps directly to a named Challenge (`C1`: Severe 91.9% vs. 8.1% Imbalance; `C2`: Multi-Table Relational & Temporal Complexity; `C3`: Structural Missingness, Mixed Feature Scales & Underwriting Interpretability).
- [ ] Controlled ablations isolating every module (see P1-03): cumulative ladder `E0–E9` **and** leave-one-out from the full model.

### 3.5 Results
- [ ] Simple baselines (`Logistic Regression`) + strong GBDTs (`LightGBM`, `XGBoost`, `CatBoost`) + 5 literature baselines under the exact same 5-fold protocol.
- [ ] Original paper reported metrics vs. our Home Credit metrics clearly separated, with the Reproduced / Re-implemented label (§1.1).
- [ ] Kaggle top-10 leaderboard benchmark (`0.80354` – `0.80570` Private LB — **verify against the leaderboard and cite it**) summarised alongside our Kaggle Late Submission Public/Private LB scores.
- [ ] 5-fold CV $\text{mean} \pm \text{SD}$; significance via **DeLong test on out-of-fold predictions** and/or **repeated stratified CV (3×5)** with $\Delta$ and 95% CI. Do not rely on a 5-fold paired t-test alone.
- [ ] Class-wise performance, confusion matrix, calibration/reliability curve, SHAP / medoid interpretability, error cases (false positives / false negatives), and subgroup analysis (e.g. `CODE_GENDER`, age bands, contract type).
- [ ] Controlled external-data ablation (`Internal Only` vs. `+Macro`, `+Occupation`, `+Cost-of-Living`, `+All 3 External Sources`), same folds and hyperparameters.

### 3.6 Alignment & Consistency
- [ ] Project Aims $\leftrightarrow$ Challenges (`C1–C3`) $\leftrightarrow$ Methods $\leftrightarrow$ Experiments $\leftrightarrow$ Contributions line up one-to-one.
- [ ] Expected contributions vs. verified results clearly distinguished.
- [ ] Architecture, feature list, split, metrics, and numbers identical across final slide blueprint, report framework, `README.md`, and code.

### 3.7 Final Report Extras (New, from TA Announcements) — template section numbers
- [ ] **Section 1 `講評回覆與修正說明`** — covers changes **after the Final Presentation** (12/12 upload / 12/15 Q&A), not since the Progress Update:
  - 1.1 itemised table from `report/FEEDBACK_LOG.md`: `source (instructor/TA/student) | original comment (verbatim) | response | concrete change | report section/page/figure`. Unresolved items: reason + current limitation + future direction. No bare "已修正 / 已補充".
  - 1.2 additions & revisions since the Final Presentation (including self-initiated ones), each with reason, before vs. after, impact (numbers), and report location — sourced from git commits after the upload tag `final-presentation-v1`.
- [ ] Bonus: **Domain Expert Validation** in **Section 6** — structured validation of representative borrower medoids, feature importance, and risk rules against credit-underwriting literature/domain criteria.
- [ ] Bonus: **Final Thoughts** in **Section 7** — 1–2 concrete lessons learned grounded in verified results.
- [ ] Bonus: Interactive Demo (`app/demo_app.py`) loading the saved fitted pipeline.

---

## 4. Phased Execution

### Phase 0 — Reconnaissance (Read-Only, No Edits) — target 12/3–12/4
1. Map the repository (`src/`, `notebooks/`, `app/`, `results/`).
2. Trace the pipeline end-to-end: `load -> external merge -> clean -> 5-fold split -> fold preprocessing -> train -> evaluate -> predict_kaggle -> save`. Diagnose the root cause of the test-time score collapse (`sub_calibrated_hybrid_ensemble.csv` `0.50912` vs. `sub_lightgbm_baseline.csv` `0.76712`). Check **both** hypotheses:
   - (a) train/test inference mismatch (column order, dtypes, encoders/scalers refit on test, missing masks, prototype transforms, stacker/calibrator inputs, fold-model averaging);
   - (b) CV inflation from leakage (target-derived neighbour features, prototypes or calibrators fit on rows that are later scored as validation).
3. Inventory all existing CSVs under `results/` (`all_comparisons.csv`, `reproduced_papers.csv`, `eda/`, `submissions/`); mark each `VERIFIED` (reproducible by current code) or `UNVERIFIED`.
4. Run a fast `--sample-frac 0.05 --smoke` check to verify current execution, and record per-step wall-clock time.
- **Output:** `audit/00_repo_map.md` (Mermaid pipeline diagram + file $\rightarrow$ role table + `predict_kaggle.py` diagnosis + timing table).
- **Checkpoint A:** Stop and show me the pipeline diagram, the root-cause diagnosis, and any issues found.

### Phase 1 — Audit — target 12/4
Audit every requirement in Section 3 against the current codebase and `results/`.
- **Output:** `audit/01_audit_report.md` with table:
  `| ID | Requirement | Status (✅ / ⚠️ / ❌ / N/A) | Evidence (file:line or result file) | Risk if unfixed | Fix proposal | Effort (S/M/L) | Priority (P0/P1/P2) |`
- **Mandatory audit item `P0-02` — External data validity audit** → `results/external_validity.csv` + `audit/external_data_validity.md`. For every external feature: source, join key, time alignment method (and its honest limitation — Home Credit has no country or calendar date, only relative `DAYS_*`), coverage %, number of unique values, variance, mutual information with `TARGET`, univariate AUROC, and Spearman correlation with the internal feature it was derived from. Flag any feature that is constant, near-constant, or a monotone transform of a single internal feature. Write a one-paragraph justification of why each source fits the problem (相符性 / 合理性) — or state plainly where it does not.
- **Mandatory audit item `P0-03` — Leakage audit of target-derived and fold-fitted features** (`neighbors_target_mean_500`, OOF target encoding, prototype stats, calibrators, SMOTE). Produce a table: feature/step → where it is fitted → on which rows → verdict.
- **Priority definitions:**
  - **P0:** Must fix before the experiment freeze (P0-01 inference bug, P0-02 external validity audit, P0-03 leakage, unified `results/results_master.csv` logging, fixed `folds.csv`).
  - **P1:** Core upgrades & deliverables (`src/distances.py` missing-aware mixed distances, adaptive `FL-Median`, relational behavioral clustering, ablation suite, class-wise/calibration/error tables, figures, slide blueprint, Q&A prep, report framework, `README.md`, dataset zip).
  - **P2:** Exploratory / bonus (multi-level hierarchical prototypes, primal-dual / dual-fitting solver with metric-axiom audit, domain expert validation doc, Streamlit demo). P2 starts only after 12/12 unless all P0/P1 presentation items are done.
- **Checkpoint B:** Show me the P0 and P1 list with estimated CPU runtimes (measured on the 5% sample and extrapolated). Wait for approval.

### Phase 2 — Fixes and Upgrades (In Priority Order) — target 12/5–12/8
Execute approved changes incrementally on branch `final-upgrade`, updating `README.md` and committing after each module:

1. **`fix(P0-01):` Repair `src/predict_kaggle.py` Test-Time Inference Parity:**
   - Ensure identical column ordering, `float32` casting, fold-local encoding/imputation/Winsorization/`RobustScaler`, prototype geometry transforms, and meta-stacker/calibrator inputs between `X_val` and `X_test` — ideally by persisting one fitted pipeline object per fold and calling the same `transform` path for validation and test.
   - **Hard assertions:** `shape == (48744, 2)`, `SK_ID_CURR` matches `application_test`, probabilities finite and in `[0, 1]`, `std(y_pred_test) > 0.03`.
   - **Soft check (warning, not assertion):** if Spearman $\rho$ with `sub_lightgbm_baseline.csv` < 0.7, print a warning and require a manual review of the feature distributions (val vs. test) before submitting. A genuinely better model may rank borrowers differently.
   - Add a parity test: transform the validation fold via the inference path and confirm its AUROC equals the training-loop AUROC (to 1e-6).
2. **`fix(P0-03):` Leakage fixes** from the Phase 1 audit (e.g. fold-local, self-excluding `neighbors_target_mean_500`), then re-run baselines and mark old numbers superseded.
3. **`feat(P0-04):` Unified experiment runner + logging:** `src/run_experiment.py --config configs/<exp>.yaml --seed 42` appending one row per fold and one summary row per experiment to `results/results_master.csv`: `exp_id, model, feature_set, external_sources, ablation_tag, fold, seed, auroc, gini, pr_auc, brier, ks, f1, sensitivity, specificity, threshold, n_features, n_prototypes, train_time_s, git_commit, timestamp`. Save out-of-fold predictions to `results/oof/<exp_id>.parquet` (needed for DeLong tests and error analysis).
4. **`feat(P1-01):` Type-Aware Preprocessing & Missing-Aware Mixed Distances (`src/preprocessing.py`, `src/distances.py`):**
   - Fold-local `Log1p` + Winsorization + `RobustScaler` for skewed financial variables; preserve `EXT_SOURCE` scales, ordinal mappings (`NAME_EDUCATION_TYPE`, `NAME_YIELD_GROUP`), and binary missingness masks $m_x$.
   - Implement Gower-style mixed distance and overlap-normalized weighted mixed distance with explicit minimum-overlap safeguard (`min_overlap_ratio`) and missingness penalty $\gamma P_{\text{missing}}(x, c)$.
5. **`feat(P1-02):` Adaptive Facility-Location K-Medoids (`FL-Median`) (`src/prototype_model.py`):**
   - Replace fixed-$K$ clustering with class-conditional facility location over candidate medoids:
     $$\min_{C_y \subseteq X_{\text{cand}, y}} \sum_{i: y_i=y} w_i \min_{c \in C_y} d(x_i, c) + \lambda_y |C_y|$$
     using class-normalized weights ($w_i = 1 / n_y$), separate opening costs $(\lambda_0, \lambda_1)$, and a greedy opening + swap local-search solver.
   - **CPU scalability:** draw a stratified **candidate pool** (e.g. 2,000–5,000 per class) and fit medoids on a class-stratified **fitting subsample** from the training fold only; then assign all rows to the chosen medoids in chunks (never a full $n \times n$ matrix). Make pool/subsample sizes config parameters and report their sensitivity on the 5% sample.
   - Choose $\lambda_y$ by inner-fold validation only.
   - Expose `n_selected_prototypes`, `opening_cost`, `assignment_cost`, `mean_within_cluster_distance`, `cluster_sizes`, and interpretable real-borrower medoid profiles.
6. **`feat(P1-03):` Relational Behavioral Clustering & Ablation Suite (`src/ablation_experiments.py`, `configs/ablation.yaml`):**
   - Separate static application features vs. relational behavioral history features (time-sliced `60/180/365d` and `last 1/3/5` payment/bureau/POS trajectories, plus implicit interest-rate bounds and fold-local `neighbors_target_mean_500`, while guarding `credit_card_balance` against the 90/10 train vs. 99/1 test shift).
   - **Cumulative ladder** (state explicitly in the config whether external features are included; default: E0–E9 use **internal + all external**, and the external ablation below is run separately on the E9 configuration):
     `E0` (App + LGBM) → `E1` (+Relational) → `E2` (+Temporal) → `E3` (+Mixed Preprocessing) → `E4` (+Fixed-$K$ K-Medoids) → `E5` (+Adaptive `FL-Median`) → `E6` (+Hierarchical & Behavioral Prototypes) → `E7` (+One-Class Normal Manifold) → `E8` (+Hybrid GBDT) → `E9` (+L2 Stacking).
   - **Fair fixed-$K$ vs. adaptive comparison:** run `E4` twice — with our original $K$ **and** with $K$ equal to the number of prototypes `FL-Median` actually selects (per class, per fold) — so "adaptive beats fixed" is not just "more prototypes beats fewer".
   - **Leave-one-out ablations from the full model:** `Full − External`, `Full − Temporal`, `Full − Prototype features`, `Full − One-Class manifold`, `Full − Stacking`.
   - **External-data ablation:** `Internal Only` vs. `+Macro`, `+Occupation`, `+Cost-of-Living`, `+All 3`, same folds and hyperparameters.
   - **Significance:** for each key comparison report $\Delta$AUROC with 95% CI and DeLong p-value on OOF predictions; for the top 3 models also run repeated stratified CV (3×5) for mean ± SD, if the runtime fits before 12/8 (otherwise mark as post-presentation P1).
7. **`feat(P1-04):` Publication Figures & Tables (`src/make_figures.py`):**
   - Generate high-DPI (`300 dpi` PNG + PDF) numbered figures into `figures/` and clean CSV/Markdown tables into `tables/` strictly from `results/results_master.csv`, `results/oof/`, and verified `results/` files.
8. **`feat(P2-01):` Exploratory Primal-Dual / Dual-Fitting Audit (`src/experimental_primal_dual.py`)** — **after 12/12 only**:
   - Greedy/Jain-Vazirani dual-bound calculator (`dual_lower_bound`, `empirical_optimality_gap`) alongside a **Metric Axiom Auditor** checking symmetry and triangle-inequality violation rates under missingness masks $m_x$. State clearly that the approximation guarantees assume a metric; where violations occur, report the empirical gap only and make no theoretical claim.

- **Checkpoint C:** Before running any full `307,511`-row experiment estimated to take $> 30\text{ min}$ on CPU, present the run list with estimated runtime and get approval. Prioritise the runs needed for the slides so everything finishes by **12/8 23:59**.

### Phase 3 — Final Slide Blueprint & Q&A Prep — target 12/9 (slides 12/10, video 12/11)
Generate a complete, code-verified slide blueprint and Q&A guide from scratch:
- **Output:** `audit/02_final_slide_blueprint.md`, following the official Final Presentation outline **in order**: Cover (team 19, members, topic) → Outline → Introduction (Background, Motivation, Project Aims, Challenges C1–C3, Contributions — verified vs. expected) → Problem Setting (IPO figure, one-sentence problem statement, metrics) → Proposed Methods (Data Understanding / Preparation incl. external data / Modeling / Evaluation, each tagged with the challenge it solves) → Experimental Setting (datasets + **dataset checklist + citation on the dataset slide**, baselines incl. literature table with Reproduced/Re-implemented labels and Kaggle top-10, evaluation strategy, environment) → Experimental Results + Insights → Conclusion & Limitation → Work Distribution → References. For each slide provide: title, key bullets, the exact figure/table file, speaker (李嘉盛 / 黃昱博 / 簡駿騏 — all three must speak), and **target seconds**. Total budget **≤ 19 min** to leave margin under the 20-minute limit. Include Mermaid IPO/architecture diagrams and `Implemented` / `Evaluated` / `Planned` tags. Every slide needs a page number.
- **Output:** `audit/03_qa_prep.md` — 12–15 likely instructor/TA questions with a 30–60 s answer each, the exact supporting file/table, and an assigned member. Must cover: leakage prevention (incl. `neighbors_target_mean_500`), **external data fit and actual contribution (from P0-02 — the most likely question)**, metric choice for an 8.1% default rate, fixed-$K$ vs. `FL-Median` fairness, metric axioms under missingness, why the Kaggle submission collapsed and how it was fixed, `Cash` vs. `Revolving` train/test shift, Reproduced vs. Re-implemented baselines, and the gap to the Kaggle top-10.
- **Output:** `audit/CHANGELOG_since_progress.md` — what changed since the Progress Update (for the presentation narrative; **not** for report Section 1).
- At upload time, tag the commit `final-presentation-v1`.

### Phase 4 — Report Framework — skeleton by 12/11, completed 12/16–12/22
Create `report/` with:
- `report/REPORT_FRAMEWORK.md` — section-by-section blueprint using the **official template numbering**:
  - `1. 講評回覆與修正說明 (Response to Feedback and Summary of Revisions)` — 1.1 and 1.2 as defined in §3.7; left as a template until after the 12/15 Q&A.
  - `2. 簡介 Introduction` (Background, Motivation, Project Aims, Challenges `C1–C3`, Contributions — verified vs. expected, each linked to the result that supports it)
  - `3. 問題設定 Problem Setting` (IPO diagram, one-sentence problem statement, formal classification objective, imbalance-aware metrics)
  - `4. 方法設計 Proposed Methods` (Data Understanding → Data Preparation incl. 3 external data integrations with join keys/alignment/limitations → Data Modeling: mixed-data distances, adaptive `FL-Median` dual-manifold prototypes, hybrid GBDT & stacking — each mapped to `C1–C3`; Deployment optional → demo)
  - `5. 實驗設定 Experimental Setting` (7 Home Credit tables + 3 external sources, Dataset Checklist + citations, literature baselines with Reproduced/Re-implemented labels, Kaggle top-10 benchmark, 5-fold stratified CV & threshold protocol, CPU environment with versions)
  - `6. 實驗結果 Experimental Results` (main comparison, cumulative + leave-one-out ablations, external-data ablation and validity analysis, literature table, Kaggle late submission results, calibration / confusion matrix / class-wise / error cases / subgroup analysis, representative borrower medoids, numbered Insights each backed by a figure/table, **Domain Expert Validation (Optional, Bonus)**)
  - `7. 總結與限制 Conclusion and Limitation` (difficulties and how they were solved, summary of results/insights/contributions, mathematical & computational limitations incl. non-metric distances and external-data alignment, future work such as joint discriminative-prototype optimisation, **Final Thoughts (Optional)**)
  - `8. 參考文獻 References` (IEEE format: 5 papers, Kaggle dataset, Kaggle leaderboard, World Bank / ILOSTAT / OECD sources)
  - `9. 組員分工 Work Distribution Chart` (`李嘉盛、黃昱博、簡駿騏`: tasks + modules/files owned)
  - For each subsection: *purpose* (what graders look for, from §3), *key points* (project-specific facts from the code; gaps marked `TODO`), *evidence* (figure/table IDs + source files), *status* (ready / needs-result / needs-writing).
- `report/FEEDBACK_LOG.md` — columns: `ID | Source (instructor/TA/student) | Comment (verbatim) | Our response | Action taken | Status (done/partial/not adopted) | Reason if not adopted + limitation + future direction | Report location`. Pre-seed only with self-audit items marked `pre-emptive`; fill with the **12/15** Q&A comments the same day.
- `report/FIGURES_TABLES.md` — registry `Fig/Table ID | caption | generating script | data source | report section | slide #` + NYCU formatting checklist (`標楷體` / `Times New Roman`, 12 pt, 2-char first-line indent, table captions above, figure captions below, centred).
- `report/CLAIMS_EVIDENCE.md` — every claim mapped to its exact `results/` CSV/figure and `Verified (Y/N)` flag; unverified claims are rewritten as "expected" or removed.

### Phase 5 — Deliverable Packaging & Git Sync — 12/16–12/21
- `scripts/build_dataset_zip.py` $\rightarrow$ `group_B_part_2_team_19_dataset.zip` containing processed datasets (`data/processed/`, **compressed — e.g. Parquet or gzip CSV**) + comprehensive `README.txt` (sources with links/citations, join keys, field dictionary, row counts, preprocessing steps, reproduction commands). Report the final zip size and check it against the E3 upload limit; if too large, ask me before dropping anything.
- Finalize root `README.md` and pinned `requirements.txt`, ensuring `.gitignore` excludes raw/processed data and `.zip` archives before pushing `final-upgrade`.

### Phase 6 — Bonus Items — after 12/12
1. Verify/update `app/demo_app.py` so it loads the saved fitted pipeline directly (zero duplicated preprocessing); show prediction, probability, top SHAP contributors, and the nearest medoid profile.
2. Complete `report/domain_validation.md`: what is validated (medoid archetypes, feature importance, underwriting rules), by whom/what (expert, student from a related department, or AI-assisted — each claim checked against a cited credit-risk source), exact questions, answers, and impact on our interpretation. Never present AI output as expert opinion.
3. Draft `Final Thoughts` (1–2 points) grounded in verified findings — e.g. adaptive prototype complexity vs. fixed-$K$, the external-data result, or the `Cash` vs. `Revolving` shift.

---

## 5. What to Report Back at the End of Each Phase
Provide a concise summary: files changed, git commits on `final-upgrade`, `README.md` updates, verified metric updates (old → new, with reason), open risks, schedule status vs. §0.1, and the next decision needed from me. Keep `audit/STATUS.md` updated as a running checklist with `P0`/`P1`/`P2` items ticked off.