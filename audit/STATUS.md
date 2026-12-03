# STATUS — running checklist

Last update: 2026-12-03 · Branch `final-upgrade` · Schedule: ahead of plan (Phase 0 and Phase 1 both done on 12/3)

## Phases
- [x] Phase 0: Reconnaissance → [00_repo_map.md](00_repo_map.md) (Checkpoint A presented)
- [x] Phase 1: Audit → [01_audit_report.md](01_audit_report.md), [external_data_validity.md](external_data_validity.md) (Checkpoint B presented, **awaiting approval**)
- [ ] Phase 2: Fixes and upgrades
- [ ] Phase 3: Slide blueprint and Q&A prep
- [ ] Phase 4: Report framework
- [ ] Phase 5: Packaging
- [ ] Phase 6: Bonus

## P0
- [x] P0-01 diagnosis: root cause = scaler-after-imputation → distance blow-up → degenerate prototype and stacker (not an inference mismatch, not leakage)
- [ ] P0-01 fix: scaling, prototype similarity, stacker standardisation and cross-fit, predict_kaggle parity test and assertions
- [x] P0-02 external validity audit → `results/external_validity.csv`
- [ ] P0-02 decision on external redesign (a / b / c) — **user**
- [ ] P0-02-F zero-fill bug on internal `ext_source_*` columns
- [x] P0-03 leakage audit table (no target leakage in the main CV path)
- [ ] P0-03 fixes: E9 stacker, Kaggle ridge/blend, OC-SVM boundary, in-sample calibrators
- [ ] P0-04 `results_master.csv` + run-isolated output dirs + env logging
- [ ] `data/processed/folds.csv`, reused by all modules
- [ ] Metrics: Gini, exact KS, F1/Sensitivity/Specificity at inner-OOF threshold, DeLong
- [ ] Ablation runner unblocked (IsolationForest import, psutil, E3/E8 definitions)

## P1
- [ ] distances.py wired in · [ ] unified FL-Median · [ ] behavioural clustering · [ ] E0–E9 + matched-K + LOO + external ablation
- [ ] class-wise/calibration/error/subgroup/SHAP · [ ] literature table · [ ] Kaggle top-10 + kaggle_submissions.csv
- [ ] EDA shift/external additions · [ ] run_experiment.py + configs · [ ] make_figures.py · [ ] dataset zip · [ ] README + pinned requirements

## P2 (after 12/12)
- [ ] primal-dual / metric-axiom audit · [ ] hierarchical prototypes · [ ] domain validation · [ ] demo app on saved pipeline

## Open risks
- The full-data run budget (≈15–30 CPU-h) is tight before 12/8; it needs P0 code done by about 12/5.
- The uploaded Kaggle submission files no longer exist (overwritten by a smoke run before this audit).
- External data adds no signal as implemented, and this is the most likely Q&A question.
