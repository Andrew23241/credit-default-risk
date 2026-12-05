# Changelog since the Progress Update (for the final-presentation narrative)

Draft: 2026-12-05. Purpose: the "what changed" story for the final presentation (backup slide B3 in `audit/02_final_slide_blueprint.md`). **This is not report Section 1.** Report Section 1.2 covers changes after the final presentation, sourced from commits after the tag `final-presentation-v1` (plan §3.7).

Source: `git log --format='%h %ad %s' --date=short` on branch `final-upgrade`, plus commit bodies (`git log --format=%b`) and `git show --stat` for unlabelled commits, run 2026-12-05.

## 0. Where the "progress update" boundary is: unclear

No file in the repository records the date or commit of our Progress Update / Progress Review presentation:
- The plan says only "ignore old progress-update slides" (`docs/CLAUDE_CODE_FINAL_PLAN.md` §0 and §2).
- The course PDFs in `docs/course/` give no Group B progress-review date.
- `report/latex/appendix/progress_log.tex` starts at the first commit.

Therefore **this file lists all commits on `final-upgrade`** and marks the one boundary that *is* documented: the branch point `eac11bb` (2026-12-02), where the final-phase audit began (`audit/00_repo_map.md` header: "created from `main` @ `eac11bb`"). Commits up to and including `eac11bb` are pre-audit development. Their results are marked pre-audit / UNVERIFIED and are not presented as results.

**TODO (team):** confirm the progress-update date. Then drop any pre-audit commits from §1 that predate it. If the progress update came after 2026-12-02, move the boundary into §2.

## 1. Pre-audit development (on `main` and `final-upgrade`, up to the branch point)

| Commit | Date | Message | Note |
|---|---|---|---|
| 3f0e71b | 2026-12-01 | Initial commit | |
| 801aea0 | 2026-12-01 | initialize | |
| 824a64c | 2026-12-01 | initial _2 | |
| 9328509 | 2026-12-01 | audit | |
| 93b1b68 | 2026-12-01 | Update pipeline, models, and architecture diagrams | |
| 7114aee | 2026-12-01 | update | |
| d017ae0 | 2026-12-02 | pipeline_v1 | |
| eac11bb | 2026-12-02 | pipeline_init | Loader, EDA, preprocessing, prototype model, Kaggle inference, paper baselines (`git show --stat eac11bb`: 10 files, +968 / −96). **Branch point of `final-upgrade`.** |

The pre-audit Kaggle late submissions came from this code: LightGBM 0.76905 / 0.76712, Dual-Manifold 0.55559 / 0.55194, Hybrid 0.51700 / 0.50912 (public / private; `tables/kaggle_submissions.csv`, user-reported). The uploaded files themselves were not retained.

## 2. Final-phase commits on `final-upgrade` (after the branch point), oldest first

| Commit | Date | Message | What changed, for the narrative |
|---|---|---|---|
| 7647001 | 2026-12-03 | chore: snapshot pre-fix baseline before phase 2 | Uncommitted pre-audit working tree committed as a baseline, so every fix is a reviewable diff. Includes previously untracked modules: ablation, distances, relational clustering, primal–dual, tests. |
| 6e4dcef | 2026-12-03 | docs(audit): phase 0 repo map and phase 1 audit report | P0-01 root-cause diagnosis; 110-row requirement audit (✅ 20 · ⚠️ 40 · ❌ 49 · N/A 1); P0-03 leakage table; P0-02 external validity audit (`results/external_validity.csv`). |
| d2310a4 | 2026-12-03 | chore: ignore rebuilt external raw/processed data | `.gitignore` only. |
| 438a860 | 2026-12-03 | feat(P0-04): run-isolated outputs, results_master logging and env provenance | Smoke and sample runs can no longer overwrite full-data results (this had destroyed the pre-audit outputs). Adds `results_master.csv` logging, environment and git provenance per run. |
| 9ea4277 | 2026-12-03 | update | Commit message has no body. Per `git show --stat`: `src/folds.py` (saved `folds.csv`), `src/metrics.py` (+142 lines: exact KS, threshold metrics, DeLong), tests, external-rebuild scripts, ISCO-08 / SOC occupation mappings, `reports/external_data_audit.md`. |
| 058a546 | 2026-12-05 | feat(P0-06): wire inner-holdout threshold metrics into evaluate() | F1 / Sensitivity / Specificity at a threshold chosen on an inner 20% holdout of the outer-training fold; Gini and threshold metrics aggregated. |
| b9f1e10 | 2026-12-05 | fix(P0-02): stop zero-filling internal ext_source_* columns in external merge | NaN kept in 11 internal `ext_source_*` columns (up to 197,769 rows each). Changes features in every model, so all earlier numbers are superseded. |
| c6c1e98 | 2026-12-05 | fix(P0-01): observed-value robust scaling with zero-IQR fallback | Root-cause fix for the prototype collapse. Commit message reports a 5% sample, outer fold 1 **diagnostic**: Dual-Manifold AUROC 0.500 → 0.668, Hybrid 0.569 → 0.726. |
| 2c04cfd | 2026-12-05 | fix(P0-01): numerically stable prototype similarities and scaled stackers | Log-sum-exp similarities; standardised, isotonic-calibrated stackers. |
| 203e2b1 | 2026-12-05 | feat(analysis): class-geometry diagnostics (PCA/LDA/t-SNE/outlier/kNN/connected components) | Diagnostic only. Output `results/smoke/20261205T003541Z_class_geometry/` (20% sample, fold 1). |
| 2ec38a0 | 2026-12-05 | fix(P0-03): cross-fitted prototype calibrators and held-out OC-SVM boundary | In-sample calibrators replaced by inner-OOF fits. |
| 478757c | 2026-12-05 | fix(P0-01): shared FoldPipeline inference, cross-fitted stacker, no test-statistic selection | One pipeline scores validation and test; blend weight no longer chosen from test predictions; hard submission asserts; parity tests; Kaggle tables. |
| 23ab5e2 | 2026-12-05 | fix(P0-03): rebuild E0-E9 ablation with cross-fitted features; feat: G1-G3 LDA/IsolationForest stages | Ablation ladder runnable and cross-fitted; prototype counts logged; new G1–G3 geometry stages. |
| 4ebe4e0 | 2026-12-05 | chore: STATUS P0 ticks; shared pilot protocol helper (20% sample, fold 1, cached encoder) | Pilot infrastructure for U/F items. |
| 86358b0 | 2026-12-05 | docs(report): XeLaTeX report draft (sections 1-9, progress-log appendix), source-verified numbers | Report draft; post-fix results are placeholders. |
| 9e3336b | 2026-12-05 | docs(report): vendor geometry figures into report/latex/figures for Overleaf | Figures copied for Overleaf. |

## 3. Uncommitted at the time of writing (`git status --short`, 2026-12-05)

These are not changes yet. They appear here so the narrative does not miss them, and must be re-listed with hashes once committed:
- `scripts/pilots/f1_same_borrower.py`, `f2_ext_source_dependence.py`, `f3_conformal_reject.py`, `sanity_shuffled_labels.py`, `u1_tuned_lgbm.py`, `u2_train_test_shift.py`, `u3_knn_missing_features.py`: pilot scripts (U1–U3, F1–F3, shuffled-label sanity check).
- `src/eda_shift.py`: train/test shift EDA.
- `tests/test_leakage.py`: leakage tests.
- `data/external/integrity/`: new folder (Track A).
- This file, `audit/02_final_slide_blueprint.md`, `audit/03_qa_prep.md`.

## 4. Narrative summary: before vs after (for slide B3 / the Motivation slide)

| Topic | Before (pre-audit, ≤ eac11bb) | After (final phase) | Evidence | Status |
|---|---|---|---|---|
| Prototype models | Collapsed. Pre-audit Kaggle private 0.55194 (Dual) / 0.50912 (Hybrid); near random already in CV | Scaling, similarity and stacker fixed; 5% diagnostic fold: Dual 0.500 → 0.668 | `tables/kaggle_submissions.csv`; `audit/00_repo_map.md` §4; `git show c6c1e98` | Implemented; full data `[PENDING: R2, R6]` |
| External data | 3 sources merged; presented as features | Audited: 0 of 10 features add signal (constants or 3-level relabelling); zero-fill bug fixed; rebuild on the occupation key, macro/regional as scenario only | `results/external_validity.csv`; `audit/external_data_validity.md`; `reports/external_data_audit.md` | Legacy Evaluated; rebuild `[PENDING: Track A + R3]` |
| Split | `StratifiedKFold` rebuilt independently in 6 modules | One saved `folds.csv` + SHA-256, reused everywhere | `src/folds.py`; audit K2 | Implemented |
| Metrics | AUROC, PR-AUC, Brier, 101-point grid KS, ECE | + Gini, exact KS, F1 / Sens / Spec at inner-holdout threshold, DeLong | `src/metrics.py`; 058a546 | Implemented |
| Leakage | Not audited; in-sample E9 stacker, Kaggle blend chosen from test predictions, in-sample calibrators | 22-step audit; second-level models cross-fitted | `audit/01_audit_report.md` §2; 2ec38a0, 478757c, 23ab5e2 | Implemented; tests `[PENDING: leakage tests]` |
| Kaggle inference | Separate code path; duplicate submission file | One `FoldPipeline` for validation and test; parity test; hard asserts | 478757c | Implemented |
| Result safety | Smoke runs overwrote full-data outputs and the uploaded submissions | Run-isolated output directories, append-only `results_master.csv` | 438a860; `audit/00_repo_map.md` §1 item 3 | Implemented |
| Ablation | Could not run (import error); E9 scored in-sample | E0–E9 + G1–G3 runnable, cross-fitted; matched-K E4b and LOO still Planned | 23ab5e2; `audit/STATUS.md` | Implemented; results `[PENDING: R4]` |
| New analyses | — | Class-geometry diagnostic (20% sample); approved pilots U1–U3, F1–F4, S1–S5 | 203e2b1; `audit/STATUS.md` | Diagnostic done; pilots `[PENDING]` |
