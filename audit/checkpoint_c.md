# Checkpoint C: full-data run proposal (2026-12-05)

Nothing in this document has been run on full data. Every gain below is a **pilot** number: a 20% stratified sample, fixed fold 1 (12,350 validation rows) unless stated, LightGBM baseline AUROC 0.76394 on the same rows. The pilots are noisy. All scripts are in `scripts/pilots/`; outputs are in `results/smoke/*pilot_*`.

## 1. Pilot results

| ID | Pilot | Result (vs baseline, DeLong) | Decision proposed |
|---|---|---|---|
| U1 | Tuned LightGBM (lr 0.02, AUC early stopping on an inner 10% holdout, refit) | cfgB (16 leaves, colsample 0.2), chosen on the inner holdout: **+0.0089 [0.0030, 0.0147], p=0.003**. Brier 0.138 → 0.068 | **Run in full** (new main GBDT config) |
| U2 | Train/test shift | Adversarial AUROC 0.96, driven by bureau_balance coverage (30% of train vs 87% of test applicants have it), not by contract type. Importance weighting **−0.024, p<1e-4** | **Drop the weighting.** Report Cash / Revolving subgroup AUROC (free) and the coverage finding |
| U3 | Multi-scale kNN target mean + building-missing count | kNN −0.0039 (p=0.19); missing count −0.0002 (p=0.94); both −0.0052 (p=0.09) | **Drop** (negative result) |
| F1 | Same-borrower check (full train, exact key) | 588 pairs (0.38% of rows), 96% label agreement; 914 rows split across folds; group-aware CV changes AUROC by +0.0022 (p=0.15); 1 train/test overlap | **Done** (no rerun needed; report as a finding) |
| F2 | Dependence on EXT_SOURCE | Removing all 52 EXT-derived columns costs **0.029 [0.017, 0.040]**; thin-file applicants lose 0.034 | **Run in full** (robustness row) |
| F3 | Conformal reject option | At α=0.10: 49% decided automatically, default rate among auto-approved 2.1% vs 8.1% base; per-class coverage holds | **Post-hoc on full OOF** (minutes) |
| F4 | Interpretability cost | Monotone LightGBM −0.0012 (p=0.62); WoE scorecard −0.0115 (p=0.007), but equal to LightGBM on the same 30 features (p=0.74) | **Run in full** (monotone + OOF-WoE rows) |
| Sanity | Shuffled labels through the real pipeline (5%, 5 folds, 3 seeds) | Mean pooled AUROC 0.5001 (0.485 / 0.497 / 0.519; none significant after Bonferroni) | **Pass** (no full run) |
| G1–G3 | LDA / IsolationForest ablation stages (5% smoke, 24 trees) | G1 +0.0080 (p=0.019), G2 +0.0011 (p=0.62), G3 +0.0085 (p=0.012) vs E3 | **In R4** |
| Ext | Legacy vs rebuilt external (20%, all 5 folds, 61,502 rows) | Rebuilt vs internal-only −0.0001 (p=0.94); rebuilt without the regional scenario +0.0016 (p=0.15); legacy +0.0006 (p=0.58) | **R3 full** (expected: honest negative result) |

## 2. Proposed full-data run list (307,511 rows, folds.csv)

Estimated wall-clock is sequential at n_jobs=4, extrapolated from 5%/20% timings (`scripts/pilots/timing_full_runs.py`). Running 3–4 jobs in parallel is expected to need 10–16 GB RAM per job. Deadline: 12/8 23:59.

| Priority | Run | What | Est. wall-clock | Needed for |
|---|---|---|---|---|
| 1 | R6 | predict_kaggle: LightGBM + Dual + Hybrid + cross-fitted stack, saved pipelines, submissions (no upload) | 2.6–4.0 h | Kaggle table, main comparison |
| 1 | R4 | Ablation E0–E9 + G1–G3 (cross-fitted features) | 3.5–8 h | ablation slide |
| 1 | R1 | Baselines LR / LGBM / XGB / Cat on all features and top-k tiers, plus **U1 tuned LGBM** | 4–8 h | main comparison |
| 2 | R3 | External: internal / legacy / rebuilt / rebuilt-without-scenario (compare_legacy_vs_rebuilt.py) | 1–1.5 h | external Q&A |
| 2 | F2 + F4 | No-EXT ablation; monotone LGBM; OOF-WoE scorecard | 1.5–3 h | findings |
| 2 | R5 | Literature baselines P1–P5 | 2–4 h | literature table |
| 3 | R2 | Prototype family standalone (Balanced, One-Class, FL-Median) beyond R6 | 1.7–3.5 h | prototype narrative |
| 3 | F3 | Conformal on the R1/R6 OOF predictions | < 10 min | finding |
| later | S1–S5 | Stretch tier, only if time remains after the runs above | — | — |
| skip | U2 weighting, U3, full shuffled-label, F1 rerun | negative or already answered | — | — |

Totals: about 17–35 h sequential, or about 8–14 h wall-clock with 3 jobs in parallel.

**Dev work before launch (about 1–2 h):**
- Add the U1 config as a model in run_experiments.
- Make F2/F4 5-fold runnable on full data (the pilots are fold-1 only).
- Add Cash/Revolving subgroup AUROC to the reports.

**Final Kaggle submission:** chosen by full OOF AUROC only, named here before any upload, and uploaded only with the user's OK.

## Decision (2026-12-05)

- **Approved** by the user on 2026-12-05, with up to 3 full-data jobs running in parallel.
- **R5 dropped** (user, 2026-12-05): the teammate's Stage 1–4 run already covers the literature-inspired imbalance methods (`tables/teammate_stage1_4/`, see `SOURCE.md`). The report uses those results; we do not rerun them.
- Pilot outcomes stand as in §1: U1, F2, F3, F4 promoted; U2 weighting and U3 deprioritised (reported as "tried, deprioritised"); F1 done as a finding; shuffled-label sanity check passed.
- Dev work before launch done: U1 in run_experiments and Cash/Revolving subgroup AUROC (1199641); F2/F4 5-fold full-data runner (5a803fd).
- **R4 done** (official, full data): `results/runs/20261205T065127Z_ablation_e0_e9/`.
  - Wall-clock: `run_meta.json` `created_utc` 2026-12-05T06:51:27Z (14:51:27 local) to output files written 18:49:33 local (file mtimes of `ablation_e0_e9.csv` / `ablation_timings.json`) = **3 h 58 min** (14,285 s).
  - Cross-check from `ablation_timings.json`: `load_seconds` 423 s + sum of the five `fold_seconds` 13,824 s = 14,247 s (3.96 h). Fold 1 took 6,175 s; folds 2–5 took 1,596–2,224 s each.
  - Estimate was 3.5–8 h, so the actual time is at the low end of the range. Peak process memory (`process_peak_mb`) was 13,321 MB, inside the 10–16 GB per-job assumption.
- Run order now: R6, R3, R1 running in parallel → then F2 + F4 → R2 → F3 (post-hoc on full OOF).
- **R3 done** (official, full data, 5 folds, 307,511 rows): `results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json`. AUROC internal-only 0.78479, legacy external 0.78512, rebuilt 0.78484, rebuilt without regional scenario 0.78483. DeLong: rebuilt−internal +0.00005 (p=0.86), rebuilt-no-scenario−internal +0.00004 (p=0.89), legacy−internal +0.00033 (p=0.21). External data adds no detectable signal (honest negative result, as the pilot predicted).
- **R1 (all-features part) done** (official, full data): `results/runs/20261205T113854Z_run_experiments_baselines/` (`oof/*.csv`, `fold_metrics.csv`). Pooled OOF AUROC: U1 tuned LightGBM **0.78988**, XGBoost 0.78476, LightGBM (default) 0.78436, CatBoost 0.77929, LR 0.77672. DeLong U1 − LightGBM **+0.0055 [0.0048, 0.0062], p=8e-53**; U1 − XGBoost +0.0051 [0.0044, 0.0058], p=2e-49. U1 ECE 0.0025 vs default LightGBM 0.2952 (fold means). Top-k tiers still running at time of writing.
- **F2 done** (full, 5 folds): `results/runs/20261205T125721Z_findings_f2_ext_source_dependence/`. Removing all EXT-derived columns (52) costs **0.0271 [0.0252, 0.0291]** (0.7851 → 0.7580). Thin-file (≥2 EXT missing) loses **0.0144**, *less* than non-thin 0.0291 — the pilot direction (thin lose more, 0.034) did **not** replicate on full data.
- **F4 done** (full, 5 folds): `results/runs/20261205T125722Z_findings_f4_interpretability_cost/`. Monotone LightGBM −0.0012 [−0.0018, −0.0007], p=4e-6 (small but significant on full data; n.s. in pilot). OOF-WoE scorecard (30 vars) 0.7619, −0.0233 vs free LightGBM; LightGBM on the same 30 features 0.7788 (−0.0064), so WoE costs ≈0.017 vs LightGBM on equal features — the pilot "equal on same 30 features" did **not** replicate.
- **R6 done** (official, full data): `results/runs/20261205T065127Z_predict_kaggle/` (OOF, test predictions, 6 validated submission files, saved pipelines; nothing uploaded). Pooled OOF AUROC: stacked 0.78560, XGBoost 0.78456, LightGBM 0.78436, CatBoost 0.77929, Hybrid prototype-GBDT 0.76136, Dual-manifold prototype 0.69188. Hybrid fold-5 fit 4,197 s. The prototype models are below plain GBDTs on full data. U1 (R1, 0.78988) has no test predictions yet.

## Findings batch results (2026-12-06; all reviewed adversarially, numbers from the cited files)

**Kaggle late submissions (user-approved "submit all and record", descriptive only; never used for selection)** — `tables/kaggle_submissions.csv`: private LB XGBoost 0.78567, stacked 0.78512, LightGBM 0.78314, CatBoost 0.77683, Hybrid 0.75709, Dual 0.69862 (pre-audit: LightGBM 0.76712, Dual 0.55194, Hybrid 0.50912).

**Full data (official OOF)**
- U4 blend (`results/runs/20261205T163217Z_u4_blend_calibrate`): cross-fitted blend of 12 OOF columns 0.78990 vs U1 alone 0.78988 (+0.00002, p=0.61); weight 0.91 on U1. Blending adds nothing; U1 alone is the CV pick.
- Post-hoc (`results/runs/20261205T164039Z_posthoc_full` + R1 run): U1 ECE 0.0016, Brier 0.0657; default LightGBM ECE 0.295 (mean PD 0.376, 4.7x the default rate; class_weight=balanced).
- H5 (`results/findings/h5_shift_coverage_full/`): test-coverage-reweighted AUROC U1 0.7859 (−0.0040), LightGBM 0.7791 (−0.0053); ~80% from bureau_balance coverage (30% train vs 87% test); negative in all 5 folds.
- H7 (`results/findings/h7_*`, U1): AUROC F 0.790 vs M 0.780; at 80% approval: approval F 83.7% vs M 72.8%, FPR ratio M/F 1.70; <25 AUROC 0.744, approval 61.6%.
- U8 profit (`results/runs/20261205T161458Z_u8_profit_curve_full`): U1 highest cross-fitted profit in all 4 assumption cells; U1 − LightGBM +47 to +93 M (CIs exclude 0). Uncalibrated LightGBM with a break-even PD rule approves only 2–37%.
- U6 noise ceiling: exact-key pairs give ~0.99 (near-duplicate same-day applications, not a label-noise cap); loose key 0.7996 [0.749, 0.835] — U1 0.7899 is not distinguishable from it. Assumption-laden; report as such.
- C2 defaulter archetypes (`results/findings/c2_*`): 19 Louvain archetypes; recall at 80% approval tracks the segment default rate (Spearman 0.97); missed archetypes are low-base-rate segments (pensioners with the DAYS_EMPLOYED placeholder, revolving, higher-educated).
- C3 Rashomon (`results/findings/c3_rashomon_full/20261205T164228Z`): 4 GBMs within 0.011 AUROC disagree on 8.5% of applicants at 80% approval (11.5% incl. LR); ambiguity ratio <25 1.63x, 65+ 0.37x, M 1.25x. Pilot, 10 seeds: LightGBM ambiguity 15.2%, U1 9.2%.
- C4 confident learning (full, U1 OOF): 9.5% of rows flagged (24.9% of defaults); flagged defaults profile like non-defaulters → model-unpredictable, not obviously mislabeled. Pilot drop/relabel/downweight: no significant AUROC change.
- C6 data quality (`results/findings/c6_data_quality_full`): DAYS_EMPLOYED=365243 in 18.0% train / 19.0% test, = pensioners/unemployed, fully duplicated by ORGANIZATION_TYPE=XNA; U1 AUROC inside 0.762 vs outside 0.790.

**Pilots (20% sample, fold 1 unless stated)**
- N1 missingness only: AUROC 0.603 (0.591 without EXT missingness); missing count alone 0.523.
- N2 top-k: top-50 of 696 ≈ all (−0.0010, p=0.78); top-30 −0.0078; top-20 −0.019.
- N3 hard defaults: defaulters scored safest have much higher EXT_SOURCE (SMD +2.8), are older, more often higher-educated.
- S1 reject inference: fuzzy/parcel augmentation no significant gain; hard-bad labelling of refusals −0.13. Negative result.
- S3 label propagation: +lp −0.0001 (p=0.98); redundant with neighbors_target_mean (Spearman 0.76). Negative.
- S4 EBM top-50: 0.767 vs free LightGBM 0.764 (+0.003, n.s.), calibrated (ECE 0.005); beats the WoE scorecard.
- S5 collinearity: dropping 273/696 columns −0.0019 mean over 4 seeds, within seed noise.
- U7 small-data curve (1–10% of train): prototype features E4/E5 vs E3 within ±0.005, mixed sign → no small-data advantage (null).
- C1 feature correlation clustering: 272 clusters from 696 at tau 0.8 (seed ARI 0.94); one-per-cluster model keeps AUROC (n.s.); EXT_SOURCE cluster joint permutation drop 0.067 vs 0.023 for its best single member (per-feature importance understates groups).
- C5 recourse: 58% of rejected can reach approval by cutting the loan (median −50%); M rejected 9.3 pp more often than F.
- C7 perturbation: ±5% loan changes flip 1.1% (LightGBM) vs 0.5% (U1) of decisions; U1 is more stable on every perturbation with a significant difference.
- C8 TabPFN: NOT_AVAILABLE. Package installs (tabpfn 10.3.0 + torch CPU in .venv), but the weight download requires a Prior Labs account, licence acceptance and a TABPFN_TOKEN API key. Not circumvented; runnable later if the user sets TABPFN_TOKEN.
- S2 table LOO: fixed rerun died; queued in `scripts/overnight.ps1` lane C.
- **R1 fully done** (all tiers; `results/runs/20261205T113854Z_run_experiments_baselines/fold_metrics.csv`, fold-mean AUROC): U1 all 0.7899 > XGB all 0.7848 > LGBM all 0.7844 > U1 top-80 0.7823 > Cat all 0.7793 > U1 top-40 0.7792 > … > LR top-20 0.7577. U1 is the best config at every feature tier (top-20/40/80/all). Dropping from all features to top-80 costs U1 0.0076; top-20 costs 0.0214.
- **U1 Kaggle run done** (lane A, `results/runs/20261205T174713Z_predict_kaggle_u1/`): parity with R1 exact (seed 42 AUROC 0.789878 vs 0.789878, max |diff| 6e-8). Pooled OOF AUROC seed42 0.78988, seed1 0.79010, seed2 0.78966, **3-seed bag 0.79056** (+0.00069 [0.00045, 0.00092] vs seed 42, p<1e-7). **Final CV pick (pre-registered rule) = U1 3-seed bag.** Late-submission private LB (descriptive): bag 0.79078, seed42 0.79071, seed1 0.79066, seed2 0.79049.
- **Lane C done**: S2 rerun (20%), N3 full, H2 full folds 1–5 — results to be summarised.

## 2026-12-08: overnight-2 results (all full data unless stated)

- **R2 prototypes + Missing-Aware kNN** (`results/runs/20261205T182126Z_run_experiments_prototypes_knn`, finished 2026-12-08; `results_master_rows.csv` fold=all): best prototype = top-40 features, pooled OOF AUROC 0.7381; best kNN = k51 inverse-distance cosine 0.7201; worst kNN k15 uniform L2 0.6506. vs default LightGBM 0.7844 and U1 bag 0.7906 (`tables/main_metrics_full.csv`). Prototypes badly calibrated (fold-mean ECE 0.346–0.388), kNN near-calibrated (0.008–0.035). No DeLong saved in `all_comparisons.csv`. "All Features" row = supervised L2 K30 (identical metrics).
- **U1 prototype-block ablation** (`results/runs/20261206T064739Z_ablation_u1`, `ablation_u1_summary.csv`): E3 0.78973; E4 (+fixed-K prototypes) vs E3 +0.00009 [−0.00036, 0.00055], p 0.69; E5 (+FL-Median) −0.00036 [−0.00083, 0.00010], p 0.13; G1 (+LDA score) +0.00005 [−0.00045, 0.00054], p 0.85. Null: prototype/LDA blocks add nothing on top of U1.
- **Learning curve** (`results/runs/20261206T121253Z_b_learning_curve`, `delong_u1_vs_lgbm.csv`): U1 − default LightGBM at 5/10/25/50/100% of train: +0.0235 / +0.0168 / +0.0097 / +0.0076 / +0.0055. Fraction 1.0: delta 0.005522 [0.004815, 0.006230], p 8.05e-53 (this file is now the source for the R1 DeLong number). Power-law extrapolation (`power_law.csv`, labelled EXTRAPOLATION): U1 at 2x data 0.7951 [0.7920, 0.7978].
- **Dedupe-flag U1 rerun** (`results/runs/20261207T232544Z_predict_kaggle_u1_dedupe`, `summary.json`): seed-42 OOF AUROC 0.78997 vs R1 0.78988, delta +0.00010, p 0.64. Null.
- **S4 EBM pooled** (`results/findings/s4_full_pooled`): EBM top-50 0.7818, LightGBM top-50 0.7817, GAM 0.7811, free LightGBM 0.7851. EBM − free LGBM −0.0033 [−0.0043, −0.0023], p 2.1e-10 (0/5 folds positive); EBM − LGBM top-50 +0.0001, p 0.83. **Pilot (+0.003 vs free LGBM) did not replicate.**
- **C7 decision stability pooled** (`results/findings/c7_full_pooled`): at 80% approval U1 flips MORE than default LightGBM on all 12 perturbations (fixed-effect CIs exclude 0). Loan +5%: U1 1.19% vs 1.07%; credit +5%: 3.13% vs 2.66%; income +5%: 0.32% vs 0.15%. **Pilot (U1 more stable) did not replicate; reversed.**
- **N1 missingness-only pooled** (`results/findings/n1_full_pooled`): missing indicators only 0.6197 (0.6171 without EXT_SOURCE missingness); missing count 0.5220 (LightGBM on count 0.5329); baseline 0.7851. Pilot (0.603 / 0.523) replicated in direction.
- **N2 top-k pooled** (`results/findings/n2_full_pooled`): vs all 696 features (0.7851): top-200 −0.0005 (p 0.04), top-100 −0.0015, top-50 −0.0038 [−0.0046, −0.0030], top-30 −0.0082, top-20 −0.0157, top-10 −0.0321, top-5 −0.0420; inner-selected k* −0.0027. Pilot "top-50 ≈ all (n.s.)" did not replicate: top-50 costs a significant 0.004 at full scale.
- **C1 correlation-cluster representatives pooled** (`results/findings/c1_full_pooled`): all 9 representative sets below the full E2 LightGBM (0.7851), from −0.0005 (hier. complete tau 0.9, p 0.08, n.s.) to −0.0022 (pivot tau 0.7, p 1.5e-10); the other 8 are significant (p ≤ 0.016). Pilot "one-per-cluster keeps AUROC (n.s.)" replicated only for hier. complete tau 0.9; otherwise a small but significant cost of 0.0007–0.0022.
- **FE5 leaky target encoding** (`results/findings/fe5_leaky_te_full`, `fe5_summary_arms.csv`, pooled OOF vs fold-safe a 0.7851): naive leaky (validation labels used) b_knn +0.0026 [0.0019, 0.0032], b_both +0.0027 [0.0021, 0.0033], b_te +0.0004 (p 0.14, n.s.); b_split seen-minus-unseen gap 0.0059 vs 0.0022 for fold-safe. In-sample, non-OOF train encodings (c_*) lower AUROC: c_te −0.0003 (n.s.), c_knn −0.0017, c_both −0.0019. Leakage inflates CV AUROC by up to ~0.003, almost all through the kNN target-mean column.
- **M2 imputation, 20% sample** (`results/smoke/20261206T135631Z_pilot_findings_m2_imputation`, pilot, not full data): LightGBM native NaN 0.7626, median 0.7614, median+indicators 0.7627, MICE 0.7622; all vs native n.s. (p ≥ 0.31). LR variants 0.7586–0.7588, n.s. Null: imputation choice does not matter.
- **FE4 feature-family permutation importance** (`results/findings/fe4_family_permutation_full/20261208T062511Z`, `summary.json`, `fe4_family_importance.csv`, `fe4_joint_vs_sum.csv`; rerun finished 2026-12-08, ~70 min; the first attempt `20261206T015424Z` died without results, its `run.log` is that attempt's): inference only on the saved U1 **seed-42** pipelines of `results/runs/20261205T174713Z_predict_kaggle_u1` (not the bag, no refit); each family permuted jointly on the outer-validation rows, 3 repeats x 5 folds = 15 cells; parity with saved OOF exact (max |AUROC diff| 0, `fe4_parity.csv`). 13 families partition the 696 columns. Mean AUROC drop: EXT_SOURCE family (29 cols) 0.0711 (SD 0.0028), application ratios 0.0209, previous 0.0118, installment 0.0114, application raw 0.0077, bureau 0.0058, target encodings 0.0055, credit card 0.0052, is_missing (337 cols) 0.0044, neighbour mean 0.0017, POS 0.0013, categorical freq/ordinal 0.0004, external (10 cols) 0.0003; every family > 0 in all 15 cells. Joint vs sum of single-column drops: EXT_SOURCE 0.0711 vs 0.0088 (sum = 12% of joint; best single column 0.0018 as the mean over 15 cells, `fe4_single_column_summary.csv`; 0.0019 as the mean of per-fold maxima, `fe4_joint_vs_sum.csv` max_single_drop_mean), target encodings 0.0055 vs 0.0032, external 0.0003 vs 0.0002 (gap within fold noise). Four external columns (row-constant) have single-column drop exactly 0. Not comparable 1:1 with F2 (retrain without 52 EXT-derived columns, baseline LightGBM, −0.0271): F2's 52 = FE4's 29 + 21 EXT missing flags + neighbour mean + EXT x wage interaction. Caveats: off-manifold permuted rows (drops can overstate); a family's drop understates its information when an unpermuted family duplicates it (DAYS_BIRTH in app_raw vs DAYS_BIRTH__years in app_derived; EXT_SOURCE inside the neighbour mean), so the raw-vs-derived split is not "raw data matter less". FE4 drop is a mean of per-fold drops, F2's is a pooled OOF difference. Report: `sections/results/r_features_cost.tex` tab/fig `res-features_cost-fe4`; figure `report/latex/figures/fig_family_importance.png`.
