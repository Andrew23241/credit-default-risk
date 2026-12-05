# 02 — Final Presentation Slide Blueprint (Phase 3 draft)

Draft: 2026-12-05, branch `final-upgrade`. **Status: DRAFT. Phase 2 is still running, so most result slides carry `[PENDING: <run>]` placeholders.**
Team: `group_B_part_2_team_19` (Group B, Part 2, Team 19). Upload: `group_B_part_2_team_19_final.pptx` + `.mp4` by **2026/12/12 (Sat) 11:59 a.m.**, to the **Group B / Part 2** division on E3. A wrong division scores 0.
Sources of requirements: `docs/course/DSP-2026Fall-Term-Project-Final_Presentation (1).pdf` (file (2) is byte-identical, same md5), `docs/course/DSP_2026_Progress_Review_Common_Issues.pdf`, `docs/course/DSP_2026_Proposal_Common_Issues.pdf`, plan `docs/CLAUDE_CODE_FINAL_PLAN.md` Phase 3.

## 0. Rules for building the deck from this blueprint

1. **Official outline, in order** (Final Presentation spec, "MUST, ALL REQUIRED"): A Cover → Outline → B Introduction (Background, Motivation, Project Aims, Challenges, Contributions) → C Problem Setting (IPO figure, problem statement, metrics) → D Proposed Methods (Data Understanding, Data Preparation, Data Modeling, Evaluation; each method shows the challenge it solves) → E Experimental Setting (Datasets with checklist, Baselines, Evaluation strategy, Environment) → F Experimental Results + Insights → G Conclusion and Limitation → H Work distribution (分工表). The plan adds References at the end.
2. **Page number on every slide** (bottom right), and an outline/agenda slide (Proposal Common Issues p.8).
3. **Citation on the slide where a dataset appears**, not only at the end (IEEE style), Proposal Common Issues p.4 and p.8.
4. **Status tags on every method:** `Implemented` / `Evaluated` / `Planned` (Progress Review Common Issues p.5). Never show `Planned` as done. Pre-audit numbers carry the label **pre-audit** and are never presented as results.
5. **Numbers:** only from the files named in each slide's "Source" line. `[PENDING: <run>]` marks a value that the named run will produce. Run IDs: R1–R7 = Checkpoint C full-data runs (`audit/01_audit_report.md` §3), U1–U3 / F1–F4 / G1–G3 / S1–S5 = approved additions (`audit/STATUS.md`). 5% smoke numbers may appear only in the backup slides and only with the label "5% smoke, not a result".
6. **Video:** ≤ 20 min or the team gets 50%. No speed-up in post-production. All three members must speak. Target total in this blueprint: **1,095 s = 18 min 15 s** (≤ 19 min budget, 45 s margin to 19 min).
7. **Speakers are a balanced placeholder split: proposed — team to confirm.** 李嘉盛 = Introduction, Problem Setting, Insights, Conclusion. 黃昱博 = Proposed Methods. 簡駿騏 = Experimental Setting and Results, Work distribution, References.
8. **Consistency check before upload** (Progress Review Common Issues p.9): architecture, feature list, split, metrics and numbers must match `README.md`, the report draft (`report/latex/`), and `results/results_master.csv` at the experiment freeze (12/8 23:59).
9. At upload, tag the commit `final-presentation-v1`.

## 1. Timing summary (proposed — team to confirm)

| # | Section | Slide | Speaker | Target s |
|---|---|---|---|---|
| 1 | A Cover | Cover | 李嘉盛 | 10 |
| 2 | Outline | Outline | 李嘉盛 | 15 |
| 3 | B Introduction | Background | 李嘉盛 | 35 |
| 4 | B Introduction | Motivation | 李嘉盛 | 40 |
| 5 | B Introduction | Project Aims | 李嘉盛 | 30 |
| 6 | B Introduction | Challenges C1–C3 | 李嘉盛 | 45 |
| 7 | B Introduction | Contributions (verified vs expected) | 李嘉盛 | 45 |
| 8 | C Problem Setting | IPO figure | 李嘉盛 | 40 |
| 9 | C Problem Setting | Problem statement + evaluation metrics | 李嘉盛 | 40 |
| 10 | D Proposed Methods | Architecture overview + challenge map | 黃昱博 | 30 |
| 11 | D1 Data Understanding | Imbalance, missingness, train/test shift | 黃昱博 | 40 |
| 12 | D2 Data Preparation | Relational and temporal aggregation (C2) | 黃昱博 | 40 |
| 13 | D2 Data Preparation | Fixed folds, fold-local fitting, leakage control | 黃昱博 | 45 |
| 14 | D2 Data Preparation | External data I: legacy merge, a negative result | 黃昱博 | 45 |
| 15 | D2 Data Preparation | External data II: rebuilt integration | 黃昱博 | 40 |
| 16 | D3 Data Modeling | Missing-aware distances + adaptive FL-Median (C1, C3) | 黃昱博 | 50 |
| 17 | D3 Data Modeling | Dual-Manifold, Hybrid prototype–GBDT, cross-fitted stacker | 黃昱博 | 40 |
| 18 | D4 Evaluation | Ablation design + significance testing | 黃昱博 | 35 |
| 19 | E Experimental Setting | Datasets + dataset checklist + citation | 簡駿騏 | 30 |
| 20 | E Experimental Setting | Baselines: traditional + 5 literature (Reproduced / Re-implemented) | 簡駿騏 | 40 |
| 21 | E Experimental Setting | Kaggle top-10 benchmark | 簡駿騏 | 15 |
| 22 | E Experimental Setting | Evaluation strategy + environment | 簡駿騏 | 30 |
| 23 | F Results | Main comparison | 簡駿騏 | 35 |
| 24 | F Results | Ablation E0–E9, matched-K, leave-one-out | 簡駿騏 | 35 |
| 25 | F Results | External data: legacy vs rebuilt ablation | 簡駿騏 | 30 |
| 26 | F Results | Kaggle collapse → fix → late submissions | 簡駿騏 | 35 |
| 27 | F Results | Class geometry + G1–G3 | 簡駿騏 | 25 |
| 28 | F Results | Robustness checks: F1 same-borrower, F2 EXT_SOURCE, U2 shift | 簡駿騏 | 30 |
| 29 | F Results | Decision support: F3 conformal, F4 interpretability cost, calibration / error / subgroup | 簡駿騏 | 30 |
| 30 | F Insights | Insights | 李嘉盛 | 30 |
| 31 | G Conclusion | Conclusion and Limitation | 李嘉盛 | 40 |
| 32 | H Work distribution | 分工表 | 簡駿騏 | 15 |
| 33 | References | References | 簡駿騏 | 10 |

| Speaker (proposed — team to confirm) | Slides | Seconds | mm:ss |
|---|---|---|---|
| 李嘉盛 | 1–9, 30–31 | 370 | 6:10 |
| 黃昱博 | 10–18 | 365 | 6:05 |
| 簡駿騏 | 19–29, 32–33 | 360 | 6:00 |
| **Total** | 33 | **1,095** | **18:15** |

Rehearsal rule: if a dry run exceeds 19:00, cut first from slides 27 and 29 (merge into one), then from 12.

---

## 2. Slide-by-slide blueprint

### Slide 1 — Cover · 李嘉盛 · 10 s
- Title: **Missing-Aware Adaptive Facility-Location Prototype & Hybrid GBDT Modeling for Imbalanced Credit Default Risk**
- Team index `group_B_part_2_team_19`; members 李嘉盛、黃昱博、簡駿騏; course Data Science Project, Fall 2026, NYCU.
- Figure/table: none.
- Source: plan §0.

### Slide 2 — Outline · 李嘉盛 · 15 s
- Introduction → Problem Setting → Proposed Methods → Experimental Setting → Results & Insights → Conclusion & Limitation → Work Distribution → References.
- Figure/table: none (agenda list with page numbers).

### Slide 3 — Background · 李嘉盛 · 35 s
- Consumer lenders decide at application time whether a borrower will repay. Scorecards / logistic regression, then tree ensembles, are the standard tools.
- Thin-file applicants (little credit history) are hardest: the features a scorecard needs are the ones that are missing.
- Home Credit Default Risk: 307,511 labelled applicants, 8.07% default; 6 linked relational tables; largest table `bureau_balance` 27,299,925 rows. Citation on slide: Home Credit / Kaggle (2018).
- Figure/table: none (one icon row: application → bureau → previous loans → installments).
- Source: `results/eda/eda_summary_stats.csv` (rows; `target_default_rate` 0.0807288; bureau_balance rows).

### Slide 4 — Motivation · 李嘉盛 · 40 s
- GBDT is strong but hard to explain to a loan officer. Can **prototypes** (distances to real representative borrowers) add an interpretable view without losing ranking quality?
- Our earlier prototype models had failed on Kaggle. **Pre-audit** late submissions (public / private): LightGBM 0.76905 / 0.76712; Dual-Manifold 0.55559 / 0.55194; Hybrid 0.51700 / 0.50912. These are the symptom that triggered the audit, not results.
- External data is required by the course. It must earn its place through a controlled test, not just add columns.
- Figure/table: small 3-row table of the pre-audit scores, labelled "pre-audit (symptom)".
- Source: `tables/kaggle_submissions.csv` (rows with `submission_stage = pre-audit`).

### Slide 5 — Project Aims · 李嘉盛 · 30 s
- **A1** Leak-free, imbalance-aware evaluation on one fixed split (C1).
- **A2** Relational and temporal features from 6 tables, computable at application time (C2).
- **A3** Missing-aware, interpretable prototypes: distances over jointly observed features to class-specific medoids chosen by adaptive facility location (FL-Median), fed to a GBDT (C1, C3).
- **A4** Honest external-data assessment: validity audit + before/after ablation (C2, C3).
- Wording rule: "Project Aims", not "Research Aims" (Proposal Common Issues p.2).
- Figure/table: none.
- Source: `report/latex/sections/02_introduction.tex` §Project Aims.

### Slide 6 — Challenges C1–C3 · 李嘉盛 · 45 s
- **C1 Severe imbalance:** 91.93% / 8.07%; predicting "no default" for everyone is 91.93% accurate. In a class-geometry diagnostic, defaulters are locally enriched (15-NN default share around defaulters 0.141 vs training base rate 0.081) but form no dense cluster (HDBSCAN: 0 clusters, noise share 1.0). **Label: diagnostic, 20% sample, fold 1.**
- **C2 Multi-table relational and temporal complexity:** 6 one-to-many tables from 1,670,214 to 27,299,925 rows; only relative `DAYS_*`, no calendar dates; train/test loan-mix shift (Cash loans 90.48% train vs 99.10% test).
- **C3 Structural missingness, mixed scales, interpretability:** `EXT_SOURCE_1` missing for 56.4% of train; 12.0% of train have ≥ 2 of 3 EXT_SOURCE scores missing; `OCCUPATION_TYPE` missing 31.35%. Zero-imputation + Euclidean distance treats "unknown" as "average".
- Figure: `report/latex/figures/fig_geometry_knn_components.png` (copy of `results/smoke/20261205T003541Z_class_geometry/fig_geometry_knn_components.png`). Caption must say "diagnostic, 20% stratified sample, outer fold 1, top-40 features, k = 15".
- Sources: `audit/01_audit_report.md` rows R3.3-1 (91.93/8.07) and R3.3-6 (shift, EXT_SOURCE_1, thin-file); `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv` (`E_knn,mean_default_share_around_defaulters` 0.14076; `data,default_rate_train` 0.08057; `F_hdbscan,*`); `results/eda/eda_summary_stats.csv` (table rows); `reports/external_data_audit.md` §1.2 (31.35%).

### Slide 7 — Contributions: verified vs expected · 李嘉盛 · 45 s
Two columns. Left = **Verified (evidence exists)**, right = **Expected (pending results)**. Never move an item left without its result file.
- V1 Root-cause diagnosis of the prototype collapse (scaling defect, not inference mismatch or leakage); fixes committed (c6c1e98, 2c04cfd, 478757c). `Implemented`; post-fix full-data scores `[PENDING: R2, R6]`.
- V2 External-data validity audit, a documented negative result: 0 of 10 legacy external features adds univariate signal over its internal base; found and fixed a zero-fill bug touching up to 197,769 rows per column in 11 internal columns. `Evaluated`.
- V3 Leakage audit of every fold-fitted step (22-row table, no target leakage in the main CV path; second-level defects fixed by cross-fitting). `Implemented`; leakage + shuffled-label tests `[PENDING: leakage tests, engineering track]`.
- V4 Reproducible imbalance-aware protocol: saved `folds.csv`, Gini, exact KS, F1/Sens/Spec at an inner-holdout threshold, DeLong. `Implemented`.
- E1 Prototype geometry as a complement to GBDT `[PENDING: R4]`. E2 Adaptive vs fixed-K at matched K `[PENDING: R4 (E4b matched-K, Planned)]`. E3 Relational + temporal gain `[PENDING: R4, S2]`. E4 Rebuilt external data gain `[PENDING: Track A rebuild + R3]`. E5 Robustness and deployment checks `[PENDING: F1–F4]`.
- Figure/table: two-column table.
- Sources: `report/latex/sections/02_introduction.tex` §Contributions; `audit/external_data_validity.md` §1; `results/external_validity.csv`; `audit/01_audit_report.md` §2; `git log`.

### Slide 8 — Problem Setting: Input–Process–Output · 李嘉盛 · 40 s
- Input: `application_train` (labelled) / `application_test` (unlabelled, Kaggle), 6 relational tables, external sources (legacy + rebuilt).
- Process: fixed stratified 5-fold split → fold-local preprocessing → GBDT and prototype branches → hybrid / cross-fitted stacker.
- Output: default probability p̂(x), decision at threshold t* chosen on an inner holdout of the training fold, explanation by nearest real-borrower medoids (Planned), evaluation metrics.
- Figure: Mermaid IPO below (export to PNG for the slide; keep dashed = Planned). Each module carries its challenge tag (Progress Review Common Issues p.5: "Challenge Mapping").

```mermaid
flowchart LR
  subgraph IN["Input"]
    A1["application_train 307,511 rows (labelled)<br/>application_test 48,744 rows (Kaggle, unlabelled)"]
    A2["6 relational tables<br/>bureau · bureau_balance · previous_application<br/>POS_CASH · installments · credit_card"]
    A3["External, legacy: World Bank CPI · ILOSTAT · OECD wages<br/>(Evaluated: negative result)"]
    A4["External, rebuilt: occupation wage benchmarks (ISCO-08 / SOC)<br/>macro + regional as scenario/proxy only (Planned)"]
  end
  subgraph PR["Process (every fitted step: outer-train fold only)"]
    P0["Fixed split: data/processed/folds.csv<br/>StratifiedKFold(5, shuffle, 42)"]
    P1["C2 Relational + recency-window aggregates<br/>(Implemented)"]
    P2["C1 C3 Fold-local encoders, neighbors_target_mean_500 (inner OOF)<br/>winsorise, observed-value robust scaling, missing masks (Implemented)"]
    P3["GBDT: LightGBM / XGBoost / CatBoost (Implemented)"]
    P4["C1 C3 Missing-aware distances + FL-Median medoids<br/>(Implemented; distances.py wiring Planned)"]
    P5["Hybrid meta-features + cross-fitted calibrated L2 stacker<br/>(Implemented)"]
  end
  subgraph OUT["Output"]
    O1["Default probability p̂(x)"]
    O2["Decision: p̂ ≥ t*, t* from inner 20% holdout"]
    O3["Explanation: nearest medoids, attributions (Planned)"]
    O4["AUROC · Gini · PR-AUC · Brier · KS · F1 / Sens / Spec"]
  end
  A1 --> P0
  A2 --> P1
  A3 -.-> P2
  A4 -.-> P2
  P0 --> P1 --> P2
  P2 --> P3 --> P5
  P2 --> P4 --> P5
  P5 --> O1 --> O2
  P4 -.-> O3
  O1 --> O4
```
- Sources: `report/latex/sections/03_problem_setting.tex` (IPO figure, kept consistent); `audit/STATUS.md` (status of distances.py wiring, FL-Median unification); row counts from `results/eda/eda_summary_stats.csv` and `reports/external_data_audit.md` §1.2.

### Slide 9 — Problem statement + evaluation metrics · 李嘉盛 · 40 s
- One sentence: *Given only information available at application time (application form, relational credit history, external economic context), estimate each applicant's probability of payment difficulty, rank applicants by this risk despite an 8.07% default rate, and support each decision with representative real borrowers.*
- Task type: binary classification (`TARGET`), prediction at application time, not detection after the fact.
- Metrics: **AUROC** (primary ranking; also the Kaggle metric) · **Gini** = 2·AUROC − 1 (credit convention) · **PR-AUC** (minority focus; no-skill level = 0.0807) · **Brier** (probability quality) · **exact KS** · **F1 / Sensitivity / Specificity** at t* chosen on an inner 20% holdout of the outer-training fold. Accuracy is not reported.
- Figure/table: metric table (definition | role), as `report/latex/sections/03_problem_setting.tex` Table "Evaluation metrics".
- Sources: `report/latex/sections/03_problem_setting.tex`; `src/metrics.py`; `src/run_experiments.py` (`_inner_threshold(holdout=0.2)`); `results/eda/eda_summary_stats.csv`.

### Slide 10 — Proposed Methods: architecture + challenge map · 黃昱博 · 30 s
- CRISP-style steps: Data Understanding → Data Preparation → Data Modeling → Evaluation (Deployment optional: demo `Planned`, P2).
- Every block shows its challenge tag and status.
- Figure: Mermaid architecture below.

```mermaid
flowchart TB
  DU["D1 Data Understanding<br/>imbalance, missingness, train/test shift<br/>(Evaluated: EDA + audit)"]
  DP1["D2 Relational + temporal aggregates · C2 (Implemented)"]
  DP2["D2 Fold-local encoding / scaling / masks · C1 C3 (Implemented)"]
  DP3["D2 External data: legacy = negative result (Evaluated)<br/>rebuilt occupation benchmarks (Planned)"]
  DM1["D3 Missing-aware mixed distances · C3 (Implemented, unit-tested)"]
  DM2["D3 Class-balanced FL-Median medoids · C1 C3 (Implemented)"]
  DM3["D3 Dual-Manifold + Hybrid GBDT + cross-fitted stacker · C1 C3 (Implemented)"]
  EV["D4 Evaluation: E0–E9 ladder, G1–G3, LOO, external ablation,<br/>DeLong Δ + 95% CI (Implemented; full runs PENDING R1–R5)"]
  DU --> DP1 --> DP2 --> DM1 --> DM2 --> DM3 --> EV
  DP3 --> DP2
```
- Sources: `audit/STATUS.md`; `report/latex/sections/04_methods.tex` §Module-to-Challenge Map.

### Slide 11 — D1 Data Understanding · 黃昱博 · 40 s
- Target: 8.07% default (24,825 of 307,511).
- Missingness is informative: `EMERGENCYSTATE_MODE` missing 54.4% for defaulters vs 46.8% for non-defaulters (EDA output from before the audit, raw-data statistic). 55,357 of 96,391 missing occupations are pensioners.
- Train vs Kaggle test shift: Cash/Revolving 90.48/9.52 vs 99.10/0.90; Cash default 8.35% vs Revolving 5.48%; credit-to-income KS 0.131 (largest numeric shift); thin-file (≥ 2 EXT_SOURCE missing) 12.0% vs 8.3%.
- Shift figure and table `[PENDING: U2 / src/eda_shift.py output]`.
- Figure/table: small shift table (train | test | KS). Figure file `[PENDING: U2]`.
- Sources: `results/eda/eda_summary_stats.csv`; `results/eda/eda_missingness_gaps.csv` (EMERGENCYSTATE_MODE, pre-audit EDA run); `audit/01_audit_report.md` rows R3.2-1, R3.3-6; `reports/external_data_audit.md` §1.2.

### Slide 12 — D2 Data Preparation I: relational and temporal aggregation (C2) · 黃昱博 · 40 s
- 6 tables aggregated to one row per `SK_ID_CURR`: lifetime aggregates plus recency windows (60/90/180/365 days) and last-N trajectories; implicit interest-rate features from previous applications.
- Look-ahead rule: only `DAYS_* ≤ 0`; the `DAYS_EMPLOYED = 365243` sentinel becomes NaN plus a flag.
- Revolving loans are 9.52% of train but 0.90% of test, so `credit_card_balance` features are a shift risk. Today the code only documents this (comment in `src/data_loader.py`); an explicit guard / Cash-only check is `Planned` (U2).
- Status: aggregates `Implemented`; behavioural clustering `Planned`; contribution `[PENDING: R4 E0→E1→E2, S2 table-level LOO]`.
- Figure/table: one schematic (tables → windows → features). No numeric figure.
- Sources: `src/data_loader.py`; `audit/00_repo_map.md` §2; `audit/01_audit_report.md` R3.3-6.

### Slide 13 — D2 Data Preparation II: fixed folds, fold-local fitting, leakage control · 黃昱博 · 45 s
- One split for every experiment: `data/processed/folds.csv` (StratifiedKFold 5, shuffle, seed 42) with SHA-256 checksum; each fold's default rate within 0.002 of the overall rate.
- Fitted on outer-train only: imputation, winsorisation, observed-value robust scaling, OOF target / frequency encoding, MI + gain weights, SMOTE / undersampling, prototypes, stackers, calibrators.
- `neighbors_target_mean_500`: outer-train rows get inner 3-fold OOF values (the row is never its own neighbour); validation and test rows query an index built on outer-train only.
- Second-level models (E9 stacker, Kaggle stacker, prototype calibrators, OC-SVM boundary) are now cross-fitted.
- Status: `Implemented`. Leakage tests and shuffled-label sanity check `[PENDING: leakage tests, engineering track]`.
- Figure/table: compact 5-row leakage table (step | fitted on | verdict) from the 22-row audit table; full table goes to backup slide B1.
- Sources: `audit/01_audit_report.md` §2 (P0-03-1 … P0-03-22); `src/folds.py`; commits 2ec38a0, 478757c, 23ab5e2.

### Slide 14 — D2 External data I: the legacy merge is a negative result · 黃昱博 · 45 s
- Three sources (World Bank CPI, ILOSTAT occupational earnings, OECD average annual wages). Home Credit has no country field and no calendar date, so:
  - World Bank CPI → 3 columns, each a single constant (MI 0, AUROC 0.500).
  - ILOSTAT → 3 values fully determined by `OCCUPATION_TYPE`, medians pooled over 10 countries in different local currencies; AUROC 0.519 vs 0.575 for `OCCUPATION_TYPE` itself.
  - OECD → constant benchmark; "net disposable income" is a monotone transform of `INCOME − ANNUITY` (Spearman 1.000).
- Side bug found and fixed (b9f1e10): the `ext_` zero-fill overwrote NaN in 11 internal `ext_source_*` columns.
- Status: `Evaluated` (full data, `scripts/audit_external_validity.py`).
- Table: 10-row validity table (feature | n_unique | flag | AUROC max | Δ vs internal base).
- Sources: `results/external_validity.csv`; `audit/external_data_validity.md` §1, §4.

### Slide 15 — D2 External data II: rebuilt integration · 黃昱博 · 40 s
- Start from what can genuinely be joined: **occupation is the only real categorical key** (18 categories + missing); at most 19 distinct values, so it can add information only combined with row-level income (income-plausibility ratio = income / benchmark wage).
- Mapping Home Credit occupations → ISCO-08 / SOC with a confidence level per row (draft tables `Implemented`); missing split into "pensioner / not in labour force" and "not reported".
- Macro (CPI, lending rates) and OECD regional data enter **only as labelled scenario / proxy features**: no calendar dates are derived from `DAYS_*`, and no region join is fabricated (`REGION_POPULATION_RELATIVE` is anonymised; `REGION_RATING_CLIENT` is an internal 3-level rating).
- Validity table for rebuilt features `[PENDING: Track A rebuild validation]`.
- Figure/table: key-availability table (join | Home Credit key | verdict).
- Sources: `reports/external_data_audit.md` §1.4 "Usable keys for the rebuild"; mapping files from commit 9ea4277 (`.../mappings/home_credit_to_isco08.csv`, `home_credit_to_soc.csv`).

### Slide 16 — D3 Data Modeling I: missing-aware distances + adaptive FL-Median (C1, C3) · 黃昱博 · 50 s
- Distance over jointly observed coordinates only, normalised by overlap (Gower-style), with a minimum-overlap safeguard and an optional missingness penalty (`src/distances.py`, `Implemented`, unit-tested; wiring into the prototype path `Planned`).
- FL-Median per class y: min over medoid set C_y of Σ_i w_i · min_{c∈C_y} d(x_i, c) + λ_y |C_y|, with w_i = 1/n_y (class-balanced) and separate opening costs λ_0, λ_1. Greedy opening + swap; candidate pool and fitting subsample; chunked assignment (no n × n matrix).
- Medoids are real borrowers, so each prototype is an interpretable profile.
- Status: FL-Median `Implemented`; inner-fold choice of λ_y `Planned` (currently λ = 0.30 fixed in `src/ablation_experiments.py`); medoid profiles `Planned`.
- Figure: formula + a sketch of medoids per class. Medoid profile table `[PENDING: R2]`.
- Sources: plan §4 Phase 2 item 5; `src/prototype_model.py`; `src/ablation_experiments.py` (defaults `fl_lambda 0.30`, `fl_max_medoids 12`); `audit/STATUS.md` P1.

### Slide 17 — D3 Data Modeling II: Dual-Manifold, Hybrid, stacker · 黃昱博 · 40 s
- Manifold A: balanced class centres, equal budget per class (C1). Manifold B: one-class normal manifold on y = 0, radial abnormality.
- Geometry meta-features: min class distances, soft-attention pooling (log-sum-exp stabilised), class-separation margin.
- Hybrid: geometry meta-features + LightGBM / XGBoost / CatBoost → standardised, class-balanced logistic stacker, isotonic-calibrated, **cross-fitted** over the outer folds.
- Status: `Implemented`; full-data evaluation `[PENDING: R2]`.
- Figure: Mermaid model diagram (exported PNG).

```mermaid
flowchart LR
  X["Fold-local features"] --> MA["Manifold A: balanced class prototypes"]
  X --> MB["Manifold B: one-class normal manifold (y=0)"]
  X --> G["LightGBM / XGBoost / CatBoost"]
  MA --> MF["Geometry meta-features"]
  MB --> MF
  MF --> S["Cross-fitted calibrated L2 stacker"]
  G --> S
  S --> P["p̂(default)"]
```
- Sources: `report/latex/sections/04_methods.tex` §Dual-manifold, §Hybrid; commits 2c04cfd, 2ec38a0, 478757c.

### Slide 18 — D4 Evaluation design: ablations and significance · 黃昱博 · 35 s
- Cumulative ladder: E0 App + LGBM → E1 +Relational → E2 +Temporal → E3 +Mixed preprocessing → E4 +Fixed-K medoids → E5 +FL-Median → E6 +Hierarchical → E7 +One-class manifold → E8 +Hybrid GBDT → E9 +Cross-fitted L2 stacking.
- Geometry add-ons on E3: G1 shrinkage-LDA score, G2 IsolationForest-on-y=0 score, G3 both.
- Fairness: E4b fixed-K with K = number FL-Median selects per class and fold (`Planned`), so "adaptive beats fixed" is not "more prototypes beats fewer".
- Leave-one-out from the full model (−External, −Temporal, −Prototype, −One-class, −Stacking) `Planned`.
- Significance: paired DeLong on OOF, ΔAUROC with 95% CI; 3×5 repeated CV for the top 3 `[PENDING: R7, optional]`.
- Figure: ladder diagram (Mermaid or arrow strip).
- Sources: `src/ablation_experiments.py`; `src/metrics.py` (`delong_test`); plan Phase 2 item 6; `audit/STATUS.md`.

### Slide 19 — E Datasets + dataset checklist + citation · 簡駿騏 · 30 s
- Home Credit Default Risk (Kaggle, 2018): 7 tables; `application_train` 307,511 × 122, `application_test` 48,744 × 121; tabular, mixed numeric/categorical, relative time only.
- Checklist: real ✔ · public ✔ · ≥ 5,000 rows after preprocessing ✔ (307,511, no row dropped) · interpretable named features ✔ · completed competition with final leaderboard ✔ · licence `TODO: copy from Kaggle Rules page` · external data ✔ (legacy 3 sources + rebuilt, with validity audit).
- **Citation on this slide** (IEEE): Home Credit Default Risk, Kaggle, 2018; World Bank WDI `FP.CPI.TOTL.ZG`; ILOSTAT; OECD; plus rebuilt sources `[PENDING: Track A source list]`.
- Table: checklist table.
- Sources: plan §0; `report/latex/sections/05_experimental_setting.tex` Table "Dataset checklist"; `results/eda/eda_summary_stats.csv`.

### Slide 20 — E Baselines: traditional + literature · 簡駿騏 · 40 s
- Traditional: logistic regression (Top-20/40/80), LightGBM, XGBoost, CatBoost, missing-aware k-NN. `Implemented`.
- Literature (5 papers, 9 configurations), all on Home Credit with our folds and preprocessing: P1 Song et al. 2023 (OC-SVM + boundary), P2 Weng et al. 2025 (RU-BMA-LGB), P3 Monje et al. 2026 (XGBoost + SMOTE; distance-weighted k-NN), P4 Zhang et al. 2025 (class-weighted LGBM; SMOTE + GB), P5 Kang et al. 2025 (SMOTE + RF / DT / XGB).
- **Label: all five "Re-implemented baseline"** (none shown to have evaluated on Home Credit with a comparable protocol). Original reported metrics in a separate column, not compared directly.
- Table: `tables/literature_baselines.csv` `[PENDING: R5; file not yet created; original-paper metrics TODO from the PDFs]`.
- Sources: plan §1.1; `audit/01_audit_report.md` rows R3.5-2, R3.6-9; `report/latex/sections/05_experimental_setting.tex` Table "Literature baselines".

### Slide 21 — E Kaggle top-10 benchmark · 簡駿騏 · 15 s
- Private LB AUROC, ranks 1–10: 0.80570, 0.80561, 0.80511, 0.80474, 0.80449, 0.80419, 0.80396, 0.80376, 0.80374, 0.80354. Citation: Kaggle Home Credit Default Risk leaderboard.
- An upper reference from large multi-month ensembles, not a like-for-like baseline. LB is never used for selection.
- Table: `tables/kaggle_top10_private_lb.csv`.

### Slide 22 — E Evaluation strategy + environment · 簡駿騏 · 30 s
- Stratified 5-fold CV, one saved split reused by every module; metrics as OOF fold mean ± SD plus pooled OOF; threshold on inner 20% holdout of each outer-train fold; DeLong on OOF; Kaggle late submission at most once per finalist, logged only.
- Pilots (U/F/G) run on a 20% stratified sample, outer fold 1, before any full-data run; full runs need Checkpoint C approval.
- Environment: Windows 11 (10.0.26300), Intel Core i7-12700 (12 physical / 20 logical cores), 39.65 GB RAM, Python 3.14.0, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10, seed 42; every run logs env + git commit in `run_meta.json`.
- Table: environment table.
- Sources: `results/smoke/20261205T003541Z_class_geometry/run_meta.json` (`env`); `src/folds.py`; `audit/STATUS.md`.

### Slide 23 — F Results: main comparison · 簡駿騏 · 35 s
- Table: model | AUROC ± SD | Gini | PR-AUC | Brier | KS | F1 | Sens | Spec, for LR, LightGBM (default + tuned U1), XGBoost, CatBoost, k-NN, Dual-Manifold, Hybrid, E9 stacker, best literature baseline.
- All values `[PENDING: R1 baselines, R2 prototype family, U1 tuned LightGBM]` from `results/results_master.csv`.
- Key-comparison DeLong ΔAUROC + 95% CI `[PENDING: R1/R2]`.
- Figure file `[PENDING: src/make_figures.py output (Planned)]`.

### Slide 24 — F Results: ablation E0–E9, matched-K, leave-one-out · 簡駿騏 · 35 s
- Ladder table with ΔAUROC vs previous stage, 95% CI, DeLong p, number of prototypes per class `[PENDING: R4]`.
- E4 (original K) vs E4b (matched K) vs E5 (FL-Median) `[PENDING: R4; E4b Planned]`.
- Leave-one-out rows `[PENDING: R4]`.
- Figure: Δ bar chart `[PENDING: R4]`.

### Slide 25 — F Results: external data, legacy vs rebuilt · 簡駿騏 · 30 s
- Internal only vs +each source vs +all, legacy vs rebuilt, same folds and hyperparameters, on the E9 configuration `[PENDING: R3 + Track A rebuild]`.
- Context (pre-audit, not a result): the old LightGBM "external ablation" runs spanned 0.77265–0.77301 AUROC (0.0004); "+Macro" added only constant columns, so the spread is column-sampling noise (`colsample_bytree = 0.8`), not external signal. This is why R3 uses fixed folds, deterministic column sampling or ≥ 3 seeds, and DeLong.
- Sources: `audit/external_data_validity.md` §6 (pre-audit OOF files, UNVERIFIED).

### Slide 26 — F Results: Kaggle collapse → fix → late submissions · 簡駿騏 · 35 s
- Pre-audit (public / private): LightGBM 0.76905 / 0.76712 (CV OOF 0.772715) vs Dual 0.55559 / 0.55194 and Hybrid 0.51700 / 0.50912.
- Root cause (P0-01): RobustScaler fitted after median imputation → zero IQR on sparse columns → raw currency values (~10⁶) reach the distances → 74–80% of RBF similarities underflow to 0 → constant Dual output, Hybrid stacker coefficients ≈ 0. The prototype models were already near random **inside CV**, so Kaggle matched CV; not a train/test mismatch, not leakage.
- Fix: observed-value robust scaling with zero-IQR fallback and clipping; log-sum-exp similarities; standardised, cross-fitted stackers; one `FoldPipeline` scores validation and test; parity test; hard submission asserts.
- Post-fix late submissions (≤ 1 per finalist) `[PENDING: R6]`; post-fix CV `[PENDING: R2]`.
- Table: `tables/kaggle_submissions.csv` (pre-audit rows filled; post-fix rows empty until R6).
- Sources: `tables/kaggle_submissions.csv`; `audit/00_repo_map.md` §1, §4; commits c6c1e98, 2c04cfd, 478757c.

### Slide 27 — F Results: class geometry + G1–G3 · 簡駿騏 · 25 s
- Diagnostic (20% sample, fold 1, top-40 features): first 2 principal components already give LR AUROC 0.726 (40 PCs: 0.755); LDA axis AUROC 0.752; IsolationForest-on-y=0 AUROC 0.616, top-decile default rate 0.154 vs base 0.081; HDBSCAN finds no defaulter cluster.
- Reading: defaulters are partly "anomalous" and locally enriched, but not one cluster → per-class prototype budgets, and an LDA / anomaly score as candidate features (G1–G3).
- G1–G3 full-data result `[PENDING: R4 G-stages]`.
- Figure: `report/latex/figures/fig_geometry_pca_lda.png` or `fig_geometry_tsne_outlier.png` (copies of the files in `results/smoke/20261205T003541Z_class_geometry/`), caption "diagnostic, 20% sample, fold 1".
- Source: `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv` (`A_pca,lr_auroc_first_2_PCs`, `A_pca,lr_auroc_first_40_PCs`, `B_lda,auroc_valid`, `D_outlier,*`, `F_hdbscan,*`).

### Slide 28 — F Results: robustness checks · 簡駿騏 · 30 s
- **F1 same-borrower:** applicants matched on equal `DAYS_BIRTH` / `DAYS_ID_PUBLISH` / `DAYS_REGISTRATION` / `CODE_GENDER` (identity match only, no calendar dates); number of cross-fold duplicate groups and CV with group-aware folds vs `folds.csv` `[PENDING: F1]`. `folds.csv` stays the official split.
- **F2 bureau-score dependence:** retrain without `EXT_SOURCE_1–3`; AUROC overall and for thin-file applicants (≥ 2 EXT_SOURCE missing; 12.0% of train) `[PENDING: F2]`.
- **U2 train/test shift:** label-free adversarial-validation weights and/or Cash-loan-only CV `[PENDING: U2]`.
- Table: one row per check (question | result | consequence).
- Sources: `audit/STATUS.md` (definitions); `audit/01_audit_report.md` R3.3-6 (12.0%).

### Slide 29 — F Results: decision support · 簡駿騏 · 30 s
- **F3 conformal reject option** on OOF predictions: share of applicants decided automatically at a fixed error level; the rest goes to manual review `[PENDING: F3]`.
- **F4 interpretability cost:** WoE scorecard LR and monotone-constrained LightGBM vs unconstrained LightGBM on the same folds (S4 EBM if time allows) `[PENDING: F4, S4]`.
- Calibration curve, confusion matrix at t*, class-wise metrics, FP/FN error cases, subgroups (gender, age band, contract type, thin-file) `[PENDING: R1/R2 + posthoc on full OOF]`.
- Figure files `[PENDING: src/make_figures.py (Planned)]`.

### Slide 30 — F Insights · 李嘉盛 · 30 s
Draft insights. Keep only those whose evidence exists at the freeze; each cites its slide.
- I1 (verified) The prototype failure was a scaling and numerical-stability defect visible inside CV, so CV-vs-LB agreement is a diagnostic, not a guarantee (slide 26).
- I2 (verified) External data without a join key cannot help a model: constant columns have AUROC 0.500. The defensible use is a genuine occupation join or a labelled scenario overlay (slides 14–15).
- I3 (diagnostic) Defaulters are locally enriched but do not form dense clusters, which argues for class-balanced, multi-medoid prototypes rather than one centre per class (slide 27).
- I4–I6 `[PENDING: R4 (does geometry add to GBDT?), R3 (rebuilt external), F1–F4 (robustness / interpretability cost)]`.

### Slide 31 — G Conclusion and Limitation · 李嘉盛 · 40 s
- Conclusion: summary of verified contributions V1–V4; expected contributions E1–E5 stated as results only once R1–R6 / F* exist.
- Difficulties solved: prototype collapse (P0-01); zero-fill of internal columns (P0-02-F); in-sample stackers and calibrators (P0-03); a pre-audit smoke run that overwrote the full-data outputs and the uploaded submission files (now run-isolated outputs, P0-04).
- Limitations: no country or calendar key, so macro/regional data are scenario/proxy only; overlap-normalised distances under missingness need not satisfy the triangle inequality, so no approximation guarantee is claimed for FL-Median (metric-axiom audit is `Planned`, P2); train/test loan-mix shift; gap to Kaggle top-10 `[PENDING: R6]`.
- Future work: matched-K and inner-fold λ_y; joint discriminative prototype learning; reject inference (S1).
- Sources: `report/latex/sections/07_conclusion.tex`; `audit/01_audit_report.md` R3.4-11; `audit/00_repo_map.md` §1 item 3.

### Slide 32 — H Work distribution (分工表) · 簡駿騏 · 15 s
- Table: member | modules / files owned | slides presented | Q&A topics. **Content `TODO: team to fill`; do not infer ownership from git authorship.**
- Presented slides (proposed — team to confirm): 李嘉盛 1–9, 30–31; 黃昱博 10–18; 簡駿騏 19–29, 32–33.

### Slide 33 — References · 簡駿騏 · 10 s
- IEEE format: Home Credit dataset (Kaggle 2018) and leaderboard; P1–P5 (full references `TODO` from the PDFs, see `report/latex/sections/05_experimental_setting.tex`); LightGBM; XGBoost; CatBoost; DeLong 1988 and Sun & Xu 2014; Gower 1971; Saito & Rehmsmeier 2015; World Bank WDI, ILOSTAT, OECD, and the rebuilt sources `[PENDING: Track A]`.
- Source: `report/latex/bib/*.bib` (keep one bibliography for slides and report).

---

## 3. Backup slides (not in the video; for the 12/15 Q&A)

| ID | Content | Source |
|---|---|---|
| B1 | Full P0-03 leakage table (22 rows) | `audit/01_audit_report.md` §2 |
| B2 | Full external validity table + bucket table | `results/external_validity.csv`, `audit/external_data_validity.md` §4 |
| B3 | What changed since the progress update | `audit/CHANGELOG_since_progress.md` |
| B4 | **5% smoke previews, not results** (see below) | `results/smoke/...` |
| B5 | Audit tally: 110 rows, ✅ 20 · ⚠️ 40 · ❌ 49 · N/A 1 | `audit/01_audit_report.md` header |
| B6 | Occupation × income-type table (why missing occupation = pensioners) | `reports/external_data_audit.md` §1.2 |

**B4 content (each value labelled "5% smoke, 15,375 rows, code at 203e2b1 plus uncommitted changes that were committed later in 2ec38a0 / 478757c / 23ab5e2; not a result"):**
- Kaggle pipeline pooled OOF AUROC: LightGBM 0.7401, Dual 0.6671, Hybrid 0.7399, cross-fitted stacked L2 0.7432 (`results/smoke/20261205T005826Z_predict_kaggle`, rows `fold = all` in `results/smoke/results_master_smoke.csv`). Shows that the prototype models no longer output a constant; full-data values `[PENDING: R2, R6]`.
- Ablation smoke: E0 0.7311 → E1 0.7435 (Δ +0.0125, 95% CI [0.0061, 0.0188]); G1 vs E3 Δ +0.0080 (CI [0.0013, 0.0147], p = 0.019); G3 vs E3 Δ +0.0085 (CI [0.0019, 0.0152], p = 0.012); E4 used 4 prototypes per class, E5 6 (`results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv`). Full-data values `[PENDING: R4]`.

## 4. Pre-upload checklist (from the course common-issues PDFs)

- [ ] Every slide has a page number; outline slide present.
- [ ] Dataset citation on slides 3, 19 (and 14/15 for external sources).
- [ ] Each method slide names the challenge(s) it solves (C1–C3) and its status tag.
- [ ] IPO and architecture diagrams match the code at the freeze commit (dashed = Planned).
- [ ] Every number traceable to a file in `results/` or `tables/`; no pre-audit number shown as a result; no `[PENDING]` left on slides (drop or reword unfinished items as Planned).
- [ ] Literature table separates original-paper metrics from our Home Credit metrics; labels Reproduced / Re-implemented.
- [ ] Kaggle top-10 table present and cited; LB never used for selection.
- [ ] Mean ± SD and DeLong / CI where differences are small.
- [ ] Class-wise, error cases, failure modes shown (slide 29).
- [ ] Expected vs verified contributions separated (slide 7).
- [ ] All three members speak; video ≤ 20 min, no speed-up; file names `group_B_part_2_team_19_final.pptx` / `.mp4`; upload to Group B Part 2.
