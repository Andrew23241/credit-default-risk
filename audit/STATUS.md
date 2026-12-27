# STATUS — running checklist

Last update: 2026-12-27 20:25 (post-Q&A revision plan R0–R7; R0–R4, R6 N1, R6 N2 and light-mods batch 1 done; light-mods batch 1 pre-registered (029b6c5); R7 report integration running) · Branch `final-upgrade`

## Post-Q&A revision (docs/CLAUDE_CODE_REVISION_PLAN.md, started 2026-12-24)
- [x] **R0 read-only inventory** → [R0_inventory.md](R0_inventory.md). Checkpoint R0 presented. User decisions (2026-12-24): drop `I+A`, split C into legacy and rebuilt, revision runs before refit Phase 2 and the cf screen.
  - Fresh timing done (§3.2, `results/runs/20261224T083440Z_r0_timing/timing.json`): encoder 270.9 s per fold, default fit 41.6 s per fold, U1 fold 1 168.2 s. Both parity checks are exact to 1e-16.
  - features_v2 level check done (risk 1, 5e32ccc).
  - Refit Phase 1 decided that Phase 2 does not run (C − A on TL2 +0.00022, p 0.325, `results/push/analysis/refit_proxy.json`; recorded in `docs/plan_beyond_u1.md`).
- [x] **R1 external ablation + TOST** (FB1). **Done** 2026-12-25: the queue ran 2026-12-24 17:14 → 2026-12-25 02:25 with no retry (`results/push_queue_r1.log`). Pre-registration `configs/external_equivalence.yaml` (δ = 0.001 AUROC). Amendments 1–2 were made before any real run (7ba1c60). Amendment 3 (analysis and presentation only) was committed after the analyse stage that used it; see the disclosures below. Code: `scripts/revision/r1_external_ablation.py`, `r1_build_ext2_block.py`, `r1_gate.py`. Outputs (3cb06f5): `tables/external_per_source.csv`, `tables/external_tost.csv`, `figures/external_forest_plot.{pdf,png}`, `results/external_v2/summary.json`.
  - **Arms** (default LightGBM, 10 seeds, DeLong on the seed-averaged OOF): all six are **equivalent**. Δ ranges from −0.000031 (C_rebuilt) to +0.000077 (All_legacy). Every 90 % CI lies inside [−0.000167, +0.000242]. TOST p ≤ 2.52e-20 and Holm p = 1 for all six. All six seed checks are ok.
  - **R1.4 learners** (single runs, I + All_rebuilt vs I, same learner):
    - WoE scorecard (a), top-30 by gain: +0.000225 (p 0.30), equivalent. No external column is selected in any fold.
    - WoE scorecard (b), arm-I top-30 + 6 external columns forced in: +0.000918, 95 % CI [+0.00062, +0.00121], Holm p 5.1e-9. Labelled **helps**, not within δ (TOST p 0.29).
    - Logistic regression: −0.000042 (p 0.49), equivalent.
    - U1: +0.000298 (p 0.16, Holm 0.78), equivalent.
  - **Stacks** (direct channel only):
    - st7x2rep vs st7: +0.000013 (p 0.79), equivalent.
    - st7x2add vs the same-size control st7ctl: −0.000005 (p 0.88), equivalent.
    - Descriptive: st7x2add vs st7 is +0.000072 (p 0.016), no larger than st7ctl vs st7 (+0.000077, p 0.015).
  - **Verification** ([R1_code_review.md](R1_code_review.md), "Post-run verification"):
    - An independent recompute matches all 476 table fields (`results/revision/r1_followup/independent/`).
    - The a0dcb7b code reproduces the committed tables byte for byte (`results/revision/r1_followup/repro_check_a0dcb7b.json`).
    - Exploratory follow-ups are in `results/revision/r1_followup/checks.json`. Per a second-stage proxy (not a refit), the WoE (b) gain most likely comes from forcing in a REGION_RATING_CLIENT relabelling: the region column alone gives +0.000489, the same as REGION_RATING_CLIENT itself. The exact refit control is still to run.
    - Null-swap control stack st7hazswap vs st7: +0.000012 (p 0.81).
  - **Disclosures:**
    - Amendment 3 was committed at 02:27 (a0dcb7b), after the analyse stage that used it (02:14–02:16).
    - Its `results_seen` text left out the code review's folds 1–2 comparisons. A dated `post_run_note` now records this.
    - Commit-message times are off: 16298e1 says "~02:40" (files: 02:31); a0dcb7b says st7ctl "about 22:27" (file: 22:28).
    - R1.4 learners are single runs (amendment 2), while plan §R1.4 asked for 3 seeds.
  - **Kaggle** (descriptive only; `tables/kaggle_submissions.csv`), public / private:
    - f5_v3x2 0.80209 / 0.80017
    - st7ctl 0.80336 / 0.80214
    - st7x2add 0.80332 / 0.80210
    - st7x2rep 0.80339 / 0.80214
    - st7hazswap 0.80346 / 0.80220
  - **Superseded claim:** the R3 single-seed "rebuilt − internal +0.00005, p 0.86" is replaced by the R1 equivalence result (README updated).
  - **After R1 (push track, not FB1 evidence):** queue16 ran the cf screen, which failed its fold-1 rule (`docs/plan_beyond_u1.md`, "Result 2026-12-25: cf screen"; baa3426). Its 610 MB of cf matrices are local and uncommitted; deleting them needs the user's OK.
- [x] **R2 where/why external data could matter** — done 2026-12-27. Pre-registration `configs/external_r2.yaml` (ac8140a); amendment 1 (a0a9e2c) adds the exact WoE (b) controls. Runs: R2.5 validity 2026-12-24 (4551c07); full stage 2026-12-26 16:24–18:59 at a0a9e2c (clean); learning curve 18:59–22:34 at 100385a (clean; gate fold1 2472.9 s, projected 3.43 h, ceiling 6 h); analyse 22:34–22:41. Review record: [R2_review.md](R2_review.md) (three review rounds plus verifiers; every must-fix and should-fix finding fixed or disclosed).
  - **Headline:** nothing shows external data helping (`results/revision/r2/summary.json`).
    - R2.1 learning curve: 0 of 24 contrasts significant (`tables/external_learning_curve.csv`); minimum Holm p 0.913 (R − I at 5 %). Pattern statement not met.
    - R2.2 subgroups: 0 of 21 primary contrasts significant (`tables/external_subgroups.csv`); the 56 other rows are descriptive.
    - R2.3 external TE prior, T − I: Δ −0.0000740 (SE 0.0000690, p 0.284), 90 % CI [−0.000188, +0.0000395], p_TOST 2.31e-41 → **equivalent**, seed check ok (`tables/external_te_prior.csv`).
    - R2.4 placebo: real Δ +0.000109; 16 of 20 permutations ≥ it, p 17/21 = 0.810 (`tables/external_placebo.csv`).
    - WoE (b) controls: H1 W_int4_ext6 − W_int4 −0.0000478, p_TOST 8.89e-120 → equivalent; H2 W_rrc − W0 +0.000624, Holm p 4.15e-07 → helps, < δ; permutation p 0.714. The pre-registered reading "The WoE (b) gain comes from internal information forced into the list, not from external content" is met, with reading notes (a) binning and (b) per-fold forcing (`tables/external_woe_controls.csv`).
    - Parity: I|42 vs R1 and W0 vs R1 woe|I both 0.0; TE check max 0.0.
  - **Post-run changes** (analyse stage only, 19 entries in `summary.json` `post_run_changes`): the one wrong number fixed is p_TOST (6.33e-55 from a 1 − Φ underflow → 2.31e-41 via `norm.sf`); the rest are added rows/columns/keys and text. No model was refitted.
  - **Open:** the owner's decision on the empty `data/external/ilostat_multi/processed/` and on the superseded `results/revision_r2_validity_sc8.log`.
- [x] **R3 macro scenario overlay (IFRS 9 style)** — done 2026-12-26. Pre-specification `configs/macro_overlay.yaml` (4994130; amendment 1 in 6819431: NPL code FB.AST.NPER.ZS, after a first run, disclosed). Code: `src/macro_overlay.py`, `scripts/revision/r3_fetch_worldbank.py`. Outputs: `tables/macro_scenarios.csv`, `figures/macro_scenario_ecl.{pdf,png}`, `results/revision/r3_macro/summary.json`. Review record: [R3_review.md](R3_review.md).
  - **Scope:** scenario overlay only. It is not a model feature and is not validated on labels. No IFRS 9 staging, no lifetime PD, no discounting, no prepayment. Home Credit has no dates, so baseline = training default rate by construction.
  - **CZE primary satellite** (logit NPL on unemployment, World Bank WDI, n 18, 2008–2025): slope +0.2637 (HAC SE 0.0423), R² 0.684, DW 0.29 (`results/revision/r3_macro/run.log`).
  - **Scenario default rate π′** (baseline / adverse / severe): 0.0807 / 0.1293 / 0.2007; probability-weighted 0.1073.
  - **st7 ECL, % of EAD:** 3.357 / 5.056 / 7.365 at LGD 0.45 (weighted 4.267); 5.595 / 8.426 / 12.276 at LGD 0.75 (weighted 7.112).
  - **Approval at the baseline 80 % cut-off:** 0.800 → 0.679 → 0.531 (`tables/macro_scenarios.csv`).
  - **Weak fits (descriptive flag):** RUS primary (R² 0.117), KAZ primary (0.173), RUS secondary (OLS test only). Residuals are autocorrelated in every primary fit (DW 0.29–1.02). Severe lies outside the fit range for CZE, SVK and POL.
  - **Review:** four rounds. Every should-fix item is fixed or recorded, and no estimate changed. The current source reproduces the outputs byte for byte (2026-12-26 16:38 +0800).
  - **Disclosures** (full account in [R3_review.md](R3_review.md)). Amendment 1's `results_seen` is incomplete:
    - Four scratch module runs (2026-12-24T20:02:15Z–20:08:29Z = 04:02:15–04:08:29 +0800) came before repository run 1 (20:08:47Z = 04:08:47 +0800).
    - The build agent checked its numbers at about 04:05 +0800.
    - A parallel R4 review agent quoted the headline numbers (files 04:08–04:11 +0800).
    - The recompute reviewer's R3-C1-02 gave the numbers under the alternative implementation choices before amendment 1 recorded the first run's choices. The first run's choices were kept.
    - Four World Bank probe requests are not in the manifest (`results/revision/r3_macro/api_probes/`).
    - The household lending rate was left out at pre-specification, with no reason recorded.
    - The 4994130 commit body overstates "before any World Bank series was downloaded".
    - Run-1 and run-2 outputs are kept in `results/revision/r3_macro/run{1_before,2_after}_amendment/`; their module source was not kept.
  - **Open:** the "LGD values are illustrative U8 cells" caption clause (R7). The empty `data/external/macro_r3/processed/` was removed with the owner's OK (2026-12-26).
- [x] **R4 IPO diagram (FB2)** — done 2026-12-26 (6f81ccd). One source, `figures/src/ipo.py`, draws `figures/ipo_overview.{pdf,png}` (slide-ready 16:9) and `figures/ipo_final_model.{pdf,png}` (report).
  - `verify_against_repo()` checks every number and status against the result files (89 checks). `check_layout()` checks overlaps, clipping, ≥ 7 pt at 6.27 in, the word budget and A4 page fit. Sources: `figures/src/ipo_facts.json`.
  - Three review rounds; every issue applied (15, then 11, then 6 minor). The figures were viewed after the last render.
  - Report §3.1 now includes both PDFs, with distinct labels `fig:ipo` and `fig:ipo-final`, in place of the two TikZ drawings that clashed. The stale `\todo` was removed. Copies and sources are in `report/latex/figures/` and `SOURCES.txt`.
  - **Open:**
    - The R2.3 box update (R2 result, p_TOST 2.31e-41) is in the working tree with the R7 report changes.
    - The overview caption uses phase names (R1, R2.3, R3). Swap them for section references when R7 restructures the external-data section.
    - The slides still need the overview figure (FB2).
- [ ] R5 paper baselines (FB3) — needs P1–P5 PDFs (or approval to look them up online) and the teammate's OOF + folds; checkpoint before runs
- [ ] R6 new methods. In scope (owner, 2026-12-27): N1 st7 post-hoc, N2 distillation, light-mods batch 1. N3–N7 not run.
  - [x] **N1 st7 post-hoc analyses** — done 2026-12-27. Pre-specification `configs/st7_posthoc.yaml` (c447f03). Code `scripts/revision/r6_n1_st7_posthoc.py`; outputs `results/revision/r6_n1/summary.json`, 17 `tables/st7_posthoc_*.csv`, `figures/st7_reliability{,_tl2}.*`, `figures/st7_f3_conformal.*`. No model refitted (OOF of st7 vs U1 u1_bag3). Four review rounds plus verifiers; final run 2026-12-27 14:40–14:52, exit 0; parity 253 comparisons, 0 FAIL.
    - Calibration (raw, pooled OOF): ECE (10 uniform bins) st7 0.000742 vs U1 0.001971; Brier 0.064573 vs 0.065694; bootstrap st7 − U1 Brier −0.00112 [−0.00123, −0.00101].
    - Calibration intercept/slope: quote at 2 decimals only (summary.json `diagnostics` decimal_stability; lbfgs vs exact MLE).
    - 80 % approval (cross-fit cut-off): default rate among approved 0.0407 vs 0.0430; sensitivity 0.596 vs 0.574 (Holm p 9.3e-27), specificity 0.835 vs 0.833 (Holm p 1.96e-5).
    - F3 Mondrian conformal, α 0.10: review share 0.416 (st7) vs 0.452 (U1) at class coverage 0.900; auto-reject not recommended (descriptive).
    - I8 prior-shift correction lowers ECE in 5 of 5 folds at every non-base prior, for both models.
    - Disclosed additions after the results were seen: the exact-MLE recalibration diagnostic and the decimal-stability check (summary.json `deviations_or_interpretations`).
    - Open: a stale `scripts/revision/__pycache__/r6_n1_st7_posthoc.cpython-314.pyc` (gitignored, never loaded for a script run); deleting it needs the owner's OK.
  - [x] **N2 distillation of st7** — done 2026-12-27 16:00. Pre-registration `configs/st7_distill.yaml` (100385a); runner `scripts/revision/r6_n2_distill.py` and queue (3c3f2e8). Outputs: `results/revision/r6_n2/summary.json`, `tables/st7_distill.csv`, `results/revision/r6_n2/figures/ebm_student_shapes.*`.
    - **Gate stop and resume (disclosed).** Fold 1 passed parity (L_hard AUROC 0.8023891 vs 0.8023891). The fold-1 gate projected 295.7 min against the 120-min limit and stopped the queue at 13:38 (exit 3; checks ok). The owner chose "Resume N2, then light mods"; the run resumed at 14:25 with `--accept-gate` (logged in `results/push_queue_n2.log`; `gate.json` records `accept_gate_flag` true, `time_ok` false). Folds 2–5 ran 14:25–15:58.
    - **Readings** (`summary.json` `reading`; raw soft-label numbers are never written as gains):
      - H1: L_soft − L_hard on TL2 +0.01060 (Holm p 1.64e-91), but within the proxy leak estimate (fold-1 TL2 D − L −0.00397).
      - H2: L_soft − st7 on TL2 +0.00902 raw; leak-adjusted −0.00330 (95 % CI −0.00564 to −0.00096; TOST p 0.973). The LightGBM student does not match st7 once the leak is removed.
      - H3: E_soft − E_hard on TL2 +0.00295 (Holm p 8.44e-12), within the proxy leak estimate.
      - H4: E_soft − U1 on TL2 −0.00175 (not significant; TOST p 0.715); leak-adjusted −0.00419 (TOST p 0.967). The EBM student is not shown equivalent to U1.
    - **Kaggle** (descriptive only; `tables/kaggle_submissions.csv`), public / private: n2_lgbm_student 0.80178 / 0.80010; n2_ebm_student 0.78352 / 0.78239 (st7 0.80330 / 0.80217).
    - Local only (never commit): `models/` (180 MB), `parts/`, `leak_c/`, `teacher_e1.npz`, the oof/test npy files.
  - [x] **Light-mods batch 1** — done 2026-12-27. Pre-registration `configs/light_mods_b1.yaml` (029b6c5); amendment 1 (9e0fc22, before the run: the descriptive Wald test fitted to the MLE). Runner `scripts/revision/light_mods_b1.py` (1655df1; two review rounds). Run 20:07–20:14 (422 s, ceiling 90 min); parity P0–P2 pass (rebuilt st7 OOF AUROC 0.8050036). Outputs: `tables/light_mods_b1.csv`, `tables/light_mods_b1_rules.csv`, `results/revision/r6_light_b1/<name>/summary.json` (d773e7f).
    - **Nothing adopted; st7 stays final** (`results/revision/r6_light_b1/decision.json`). Confirmatory family (Holm m = 4, TL2): pairwise_logistic +0.0000095, spline_additive −0.0001037, rules_joint −0.0000792, u1_as_input −0.0000249; all not significant (Holm p ≥ 0.994) and equivalent to st7 at δ 0.001. Exploratory arms (seedsd_interaction, fwls_ext13): no gain. Descriptive hard_decline rule: TL2 −0.0161. Pipeline-suspect flag false; no arm failed.
    - **Kaggle** (descriptive, after the results commit per the config; `tables/kaggle_submissions.csv`), public / private: b1_pair 0.80315 / 0.80216, b1_gam 0.80249 / 0.80209, b1_seedsd 0.80333 / 0.80210, b1_rules 0.80305 / 0.80217, b1_u1enc 0.80330 / 0.80207, b1_fwls 0.80313 / 0.80237.
    - Local only: `oof.npy`, `oof_arms.npz`. 5 % smoke runs were code-path checks only (outcomes not displayed).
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
