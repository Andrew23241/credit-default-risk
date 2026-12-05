# STATUS — running checklist

Last update: 2026-12-05 · Branch `final-upgrade` · Schedule: ahead of plan (Phase 0 and Phase 1 both done on 12/3)

## Phases
- [x] Phase 0: Reconnaissance → [00_repo_map.md](00_repo_map.md) (Checkpoint A presented)
- [x] Phase 1: Audit → [01_audit_report.md](01_audit_report.md), [external_data_validity.md](external_data_validity.md) (Checkpoint B presented, **awaiting approval**)
- [ ] Phase 2: Fixes and upgrades (P0 code done 2026-12-05; pilots running; Checkpoint C next)
- [ ] Phase 3: Slide blueprint and Q&A prep
- [ ] Phase 4: Report framework
- [ ] Phase 5: Packaging
- [ ] Phase 6: Bonus

## P0
- [x] P0-01 diagnosis: root cause = scaler-after-imputation → distance blow-up → degenerate prototype and stacker (not an inference mismatch, not leakage)
- [x] P0-01 fix: scaling (c6c1e98), prototype similarity + stacker (2c04cfd), predict_kaggle FoldPipeline/parity/asserts (478757c)
- [x] P0-02 external validity audit → `results/external_validity.csv`
- [x] P0-02 decision: option (c), fallback (a) (user, 2026-12-03); rebuild in progress (Track A)
- [x] P0-02-F zero-fill bug on internal `ext_source_*` columns (b9f1e10)
- [x] P0-03 leakage audit table (no target leakage in the main CV path)
- [x] P0-03 fixes: E9 stacker + cross-fitted ablation features (23ab5e2), Kaggle blend (478757c), OC-SVM boundary + calibrators (2ec38a0)
- [x] P0-04 `results_master.csv` + run-isolated output dirs + env logging (438a860)
- [x] `data/processed/folds.csv`, reused by all modules (9ea4277)
- [x] Metrics: Gini, exact KS, F1/Sensitivity/Specificity at inner-OOF threshold, DeLong (058a546)
- [x] Ablation runner unblocked (23ab5e2); 5% smoke all 14 stages OK in 944 s

## P1
- [ ] distances.py wired in · [ ] unified FL-Median · [ ] behavioural clustering · [ ] E0–E9 + matched-K + LOO + external ablation
- [ ] class-wise/calibration/error/subgroup/SHAP · [ ] literature table · [ ] Kaggle top-10 + kaggle_submissions.csv
- [ ] EDA shift/external additions · [ ] run_experiment.py + configs · [ ] make_figures.py · [ ] dataset zip · [ ] README + pinned requirements

## Performance upgrades approved for the Checkpoint C run list (user, 2026-12-05)
Each is piloted on a 20% sample, single fold (under 30 min) before any full-data run.
- [ ] U1 Tuned LightGBM: lr≈0.02, inner-holdout early stopping (never the outer validation fold), colsample≈0.3, num_leaves≈32, min_child_samples≈70, L2
- [ ] U2 Train/test shift: adversarial-validation importance weights (label-free) and/or Cash-loan-only CV report
- [ ] U3 Multi-scale OOF kNN target-mean features + building-info missing-count feature
- [ ] F1 Same-borrower check: match applicants on equal DAYS_BIRTH / DAYS_ID_PUBLISH / DAYS_REGISTRATION / CODE_GENDER (identity match only, no calendar-date derivation); count cross-fold duplicate groups; compare CV with group-aware folds vs folds.csv (folds.csv stays the official split)
- [ ] F2 Bureau-score dependence: retrain without EXT_SOURCE_1–3; report AUROC overall and for thin-file applicants (≥2 EXT_SOURCE missing)
- [ ] F3 Conformal reject option on OOF predictions: share of applicants decided automatically at a fixed error level; remainder goes to manual review
- [ ] F4 Interpretability cost: WoE scorecard LR and monotone-constrained LightGBM vs unconstrained LightGBM on the same folds
- Stretch tier (after U1–U3 and F1–F4; approved 2026-12-05):
  - [ ] S1 Reject inference using refused applications in previous_application (risk-weighted pseudo-outcomes), with an effect-on-CV ablation
  - [ ] S2 Table-level leave-one-out (bureau / previous / installments / POS / card) and grouped permutation importance
  - [ ] S3 Label propagation on the kNN graph (personalized PageRank), cross-fitted, as a GBDT feature
  - [ ] S4 Explainable Boosting Machine (`interpret`) in the F4 interpretability ladder
  - [ ] S5 Collinearity cleanup (AVG/MODE/MEDI triplets, implicit_interest pair) with an AUROC-unchanged check
- [ ] G1–G3 ablation stages: cross-fitted shrinkage-LDA score / IsolationForest-on-y=0 score / both (in progress, workflow wf_4b76b027-bd3)

## P2 (after 12/12)
- [ ] primal-dual / metric-axiom audit · [ ] hierarchical prototypes · [ ] domain validation · [ ] demo app on saved pipeline

## Open risks
- The full-data run budget (≈15–30 CPU-h) is tight before 12/8; it needs P0 code done by about 12/5.
- The uploaded Kaggle submission files no longer exist (overwritten by a smoke run before this audit).
- External data adds no signal as implemented, and this is the most likely Q&A question.
