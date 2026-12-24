# STATUS — running checklist

Last update: 2026-12-24 21:40 (post-Q&A revision plan R0–R7; R0 done; R1 running since 17:14) · Branch `final-upgrade`

## Post-Q&A revision (docs/CLAUDE_CODE_REVISION_PLAN.md, started 2026-12-24)
- [x] **R0 read-only inventory** → [R0_inventory.md](R0_inventory.md). Checkpoint R0 presented. User decisions (2026-12-24): drop `I+A`, split C into legacy and rebuilt, revision runs before refit Phase 2 and the cf screen.
  - Fresh timing done (§3.2, `results/runs/20261224T083440Z_r0_timing/timing.json`): encoder 270.9 s per fold, default fit 41.6 s per fold, U1 fold 1 168.2 s. Both parity checks are exact to 1e-16.
  - features_v2 level check done (risk 1, 5e32ccc).
  - Refit Phase 1 decided that Phase 2 does not run (C − A on TL2 +0.00022, p 0.325, `results/push/analysis/refit_proxy.json`; recorded in `docs/plan_beyond_u1.md`).
- [ ] **R1 external ablation + TOST** (FB1). Pre-registration `configs/external_equivalence.yaml` (δ = 0.001 AUROC). Amendments 1–2 were made before any real run (7ba1c60). Code: `scripts/revision/r1_external_ablation.py`, `r1_build_ext2_block.py`, `r1_gate.py`. Checkpoint R1 approved by the user (start after the timing, keep U1, 13 h ceiling): `results/push/queue_r1.sh` armed (a84db54). Running since 17:14: folds 1–2 done at 18:58 and 20:36. Outputs pending: `tables/external_per_source.csv`, `tables/external_tost.csv`, `figures/external_forest_plot.pdf`.
- [ ] R2 where/why external data could matter (learning curve, subgroups, external TE prior, placebo tests, validity table) — not started
- [ ] R3 macro scenario overlay (IFRS 9 style) — not started; needs the NPL and unemployment series
- [ ] R4 IPO diagram (FB2) — not started
- [ ] R5 paper baselines (FB3) — needs P1–P5 PDFs (or approval to look them up online) and the teammate's OOF + folds; checkpoint before runs
- [ ] R6 new methods N1–N7 — not started
- [ ] R7 report clean-up — not started
- Open risks: [R0_inventory.md](R0_inventory.md) §5. In particular, U1/f5_v3/st7 already contain the 10 legacy external columns (risk 8), and `features_v2` picks levels using test applicants' rows (risk 1).

## Phases (FINAL_PLAN; this list was last updated 2026-12-05, kept as history)
- [x] Phase 0: Reconnaissance → [00_repo_map.md](00_repo_map.md) (Checkpoint A presented)
- [x] Phase 1: Audit → [01_audit_report.md](01_audit_report.md), [external_data_validity.md](external_data_validity.md) (Checkpoint B presented, **awaiting approval**)
- [ ] Phase 2: Fixes and upgrades (P0 code done 2026-12-05; pilots done; Checkpoint C **approved by the user 2026-12-05** → [checkpoint_c.md](checkpoint_c.md); full-data runs in progress, see below)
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
- [ ] distances.py wired in · [ ] unified FL-Median · [ ] behavioural clustering · [x] E0–E9 + G1–G3 full-data ablation (R4) · [ ] matched-K + LOO + external ablation
- [ ] class-wise/calibration/error/subgroup/SHAP · [x] literature table (teammate Stage 1–4 results, `tables/teammate_stage1_4/`; our R5 dropped) · [ ] Kaggle top-10 + kaggle_submissions.csv
- [ ] EDA shift/external additions · [ ] run_experiment.py + configs · [ ] make_figures.py (started: `scripts/make_report_figures.py`, CSV-only report figures) · [ ] dataset zip · [ ] README + pinned requirements

## Performance upgrades approved for the Checkpoint C run list (user, 2026-12-05)
Each is piloted on a 20% sample, single fold (under 30 min) before any full-data run. Pilots done; numbers (pilot, 20% sample, fold 1) are in [checkpoint_c.md](checkpoint_c.md) §1. Methods that did not help in the pilot are reported as "tried, deprioritised", not silently dropped.
- [x] U1 Tuned LightGBM: lr≈0.02, inner-holdout early stopping (never the outer validation fold), colsample≈0.3, num_leaves≈32, min_child_samples≈70, L2 — pilot positive → **promoted**, runs in full inside R1
- [x] U2 Train/test shift: adversarial-validation importance weights (label-free) and/or Cash-loan-only CV report — weighting hurt in the pilot → **deprioritised**; keep the free Cash/Revolving subgroup AUROC and the coverage finding
- [x] U3 Multi-scale OOF kNN target-mean features + building-info missing-count feature — no gain in the pilot → **deprioritised** (negative result)
- [x] F1 Same-borrower check: match applicants on equal DAYS_BIRTH / DAYS_ID_PUBLISH / DAYS_REGISTRATION / CODE_GENDER (identity match only, no calendar-date derivation); count cross-fold duplicate groups; compare CV with group-aware folds vs folds.csv (folds.csv stays the official split) — **done** on full train (finding; no rerun)
- [x] F2 Bureau-score dependence: retrain without EXT_SOURCE_1–3; report AUROC overall and for thin-file applicants (≥2 EXT_SOURCE missing) — pilot done → **promoted** to full 5-fold run (queued)
- [x] F3 Conformal reject option on OOF predictions: share of applicants decided automatically at a fixed error level; remainder goes to manual review — pilot done → **promoted**, post-hoc on full OOF (queued after R1/R6)
- [x] F4 Interpretability cost: WoE scorecard LR and monotone-constrained LightGBM vs unconstrained LightGBM on the same folds — pilot done → **promoted** to full 5-fold run (queued)
- [x] Sanity: shuffled labels through the real pipeline (5%, 5 folds, 3 seeds) — **pass** (no full run)

## Checkpoint C and full-data runs
- [x] Checkpoint C approved by the user on 2026-12-05, with up to 3 full-data jobs in parallel ([checkpoint_c.md](checkpoint_c.md), "Decision" section)
- [x] R5 (our literature baselines P1–P5) **dropped** by the user on 2026-12-05: the teammate's Stage 1–4 run covers the literature-inspired imbalance methods; the report uses `tables/teammate_stage1_4/`
- [x] Dev work before launch: U1 config in run_experiments (1199641), F2/F4 5-fold full-data runner (5a803fd), Cash/Revolving subgroup AUROC (1199641)
- [x] R4 ablation E0–E9 + G0–G3 — **done**: `results/runs/20261205T065127Z_ablation_e0_e9/` (figure `report/latex/figures/fig_ablation_full.png`)
- [ ] R6 predict_kaggle — running
- [ ] R3 external comparison (internal / legacy / rebuilt / rebuilt-without-scenario) — running
- [ ] R1 baselines + U1 tuned LightGBM — running
- [ ] Queue after these: F2 + F4 full runs → R2 prototype family → F3 conformal on full OOF
- Stretch tier (after U1–U3 and F1–F4; approved 2026-12-05):
  - [ ] S1 Reject inference using refused applications in previous_application (risk-weighted pseudo-outcomes), with an effect-on-CV ablation
  - [ ] S2 Table-level leave-one-out (bureau / previous / installments / POS / card) and grouped permutation importance
  - [ ] S3 Label propagation on the kNN graph (personalized PageRank), cross-fitted, as a GBDT feature
  - [ ] S4 Explainable Boosting Machine (`interpret`) in the F4 interpretability ladder
  - [ ] S5 Collinearity cleanup (AVG/MODE/MEDI triplets, implicit_interest pair) with an AUROC-unchanged check
- [x] G1–G3 ablation stages: cross-fitted shrinkage-LDA score / IsolationForest-on-y=0 score / both (implemented; full-data results in R4)

## Upgrade batch 2 (user, 2026-12-05) — scripts in scripts/findings/
- [x] H1 seed noise · H2 imbalance vs calibration · H3 gain shrinkage · H5 coverage shift · H7 fairness — pilots done (71d967c); full H5/H7 on R1/R6 OOF pending
- [ ] U4 cross-fitted blend (U1/XGB/Cat/Hybrid) + cross-fitted Platt/isotonic → final-submission candidate (needs R1/R6 OOF)
- [ ] U5 U1 seed bagging (5 seeds), pilot then full if CPU allows
- [ ] U6 label-noise AUROC ceiling from same-borrower pairs (analysis)
- [ ] U7 small-data learning curve: prototype features vs plain LightGBM at 1–10% (+ R4 as 100%)
- [ ] U8 profit curves under stated loan-economics assumptions; calibrated vs cut-off thresholds
- [ ] U9 CV vs Kaggle gap explained by coverage shift (descriptive only)
- [ ] U10 teammate: confirm folds/fold-safety, get OOF → paired DeLong + stacking; U1 on teammate features (blocked on teammate)

## Out-of-box batch (user, 2026-12-06) — scripts/findings/c*.py
- [ ] C1 correlation clustering of features (pivot/KwikCluster vs hierarchical): grouped importance + one-per-cluster model
- [ ] C2 defaulter archetypes (kNN-graph community detection + correlation clustering); per-archetype recall/AUROC on U1 OOF
- [ ] C3 Rashomon / model multiplicity: decision flips across equally good models and seeds, by subgroup
- [ ] C4 confident learning: likely label errors (train rows only), drop/relabel/downweight effect
- [ ] C5 recourse: minimal credit reduction to approval, recourse gap by group (model recourse, not causal)
- [ ] C6 data-quality artefacts (DAYS_EMPLOYED sentinel, XNA, income outliers) and model reliance
- [ ] C7 perturbation stability of decisions (income/credit/employment ±)
- [ ] C8 TabPFN on small samples — last, only if installable without workarounds

## P2 (after 12/12)
- [ ] Fix duplicate is_missing_* columns at source (data_loader.py:559 flags vs preprocessing.py:313 flags for the same raw columns) — after the final full runs, since it changes the feature set; posthoc_full already merges duplicate SHAP columns
- [ ] primal-dual / metric-axiom audit · [ ] hierarchical prototypes · [ ] domain validation · [ ] demo app on saved pipeline

## Open risks
- The full-data run budget (≈15–30 CPU-h) is tight before 12/8; it needs P0 code done by about 12/5.
- The uploaded Kaggle submission files no longer exist (overwritten by a smoke run before this audit).
- External data adds no signal as implemented, and this is the most likely Q&A question.
