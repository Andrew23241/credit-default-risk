# 03 — Q&A Preparation (final presentation, on-site Q&A 2026/12/15)

Draft: 2026-12-05, branch `final-upgrade`. **Status: DRAFT. Phase 2 is still running.** `[PENDING: <run>]` marks a number that the named run will produce (R1–R7 = Checkpoint C full-data runs in `audit/01_audit_report.md` §3; U*, F*, G*, S* = approved additions in `audit/STATUS.md`). Replace every placeholder at the experiment freeze (12/8 23:59), or reword the answer as "planned".

Format of the Q&A (Final Presentation spec p.3–4): the video is played, then about 5 minutes of instructor/TA comments, and **every member must answer**. Scores can differ per member. Log every comment verbatim in `report/FEEDBACK_LOG.md` the same day.

Assignment: **proposed — team to confirm.** 5 questions each. The assigned member answers first; the backup member adds at most one sentence.

| # | Question (short) | Assigned | Backup | Main evidence |
|---|---|---|---|---|
| Q1 | Leakage prevention, incl. `neighbors_target_mean_500` | 黃昱博 | 簡駿騏 | `audit/01_audit_report.md` §2 |
| Q2 | Does the external data fit, and what does it contribute? | 黃昱博 | 李嘉盛 | `results/external_validity.csv` |
| Q3 | Why these metrics for an 8.1% default rate? | 李嘉盛 | 簡駿騏 | `src/metrics.py` |
| Q4 | Is fixed-K vs FL-Median a fair comparison? | 黃昱博 | 李嘉盛 | `src/ablation_experiments.py`, audit R3.4-4 |
| Q5 | Are your distances metrics under missingness? | 李嘉盛 | 黃昱博 | `src/distances.py`, audit R3.4-11 |
| Q6 | Why did the Kaggle submission collapse, and how was it fixed? | 簡駿騏 | 黃昱博 | `audit/00_repo_map.md` §4, `tables/kaggle_submissions.csv` |
| Q7 | Cash vs Revolving train/test shift | 簡駿騏 | 黃昱博 | audit R3.3-6 |
| Q8 | Are the literature baselines reproduced? | 簡駿騏 | 李嘉盛 | audit R3.5-2 |
| Q9 | Why is your score far from the Kaggle top 10? | 簡駿騏 | 李嘉盛 | `tables/kaggle_top10_private_lb.csv` |
| Q10 | Can the same borrower appear in several folds? (F1) | 李嘉盛 | 簡駿騏 | `audit/STATUS.md` F1 |
| Q11 | How much do you depend on the EXT_SOURCE bureau scores? (F2) | 李嘉盛 | 黃昱博 | audit R3.3-6, F2 |
| Q12 | How would a lender use this? Conformal reject option (F3) | 簡駿騏 | 李嘉盛 | `audit/STATUS.md` F3 |
| Q13 | What does interpretability cost? (F4) | 李嘉盛 | 黃昱博 | `audit/STATUS.md` F4 |
| Q14 | Are your improvements significant or noise? | 黃昱博 | 簡駿騏 | `src/metrics.py`, `audit/external_data_validity.md` §6 |
| Q15 | Why prototypes at all? Are defaulters clusters or outliers? | 黃昱博 | 李嘉盛 | class-geometry run |

Count: 李嘉盛 5 (Q3, Q5, Q10, Q11, Q13), 黃昱博 5 (Q1, Q2, Q4, Q14, Q15), 簡駿騏 5 (Q6, Q7, Q8, Q9, Q12).

Answers are written in English at roughly 2–2.5 words per second, so 75–140 words ≈ 30–60 s. The team may deliver them in Mandarin; keep the numbers and file names unchanged.

---

## Q1. How do you prevent data leakage, especially in `neighbors_target_mean_500`?
**Assigned: 黃昱博** (backup 簡駿騏) · target 50 s

**Answer.** Every experiment uses one saved split, `data/processed/folds.csv`: stratified 5-fold, seed 42. Everything that is fitted, including imputation, scaling, target and frequency encoding, SMOTE, prototypes, stackers and calibrators, is fitted on the outer-training fold only. `neighbors_target_mean_500` is the mean default rate of an applicant's 500 nearest neighbours. Training rows get it out-of-fold from an inner 3-fold split, so a row is never its own neighbour, and validation and test rows query an index built on outer-training rows only. Our audit checked 22 fitted steps. It found no target leakage in the main CV path. The in-sample defects were in second-level models: the ablation stacker, the Kaggle blend and two calibrators. These are now cross-fitted. Automated leakage and shuffled-label tests: `[PENDING: leakage tests, engineering track]`.

**If pressed.** One caveat is a density shift rather than leakage: training rows see neighbours from 2/3 of the fold, validation rows from all of it.

**Evidence:** `audit/01_audit_report.md` §2 (rows P0-03-1 to P0-03-22; P0-03-8 for the neighbour feature, including the density-shift caveat in §5); `src/preprocessing.py` (`neighbor_count=500`, `n_splits=3`); commits 2ec38a0, 478757c, 23ab5e2; tests `tests/test_ablation_crossfit.py`, `tests/test_inference_parity.py`, `tests/test_calibrator_crossfit.py`.

## Q2. Does your external data fit the problem, and what does it actually contribute?
**Assigned: 黃昱博** (backup 李嘉盛) · target 60 s · **most likely question**

**Answer.** Honestly, our first integration contributed nothing, and we report that as a finding. Home Credit has no country field and no calendar date. So World Bank CPI and the OECD wage benchmark became single constants for every applicant: mutual information 0, AUROC 0.500. The ILOSTAT wage index took only 3 values determined by occupation. It scored AUROC 0.519, below the 0.575 of the occupation field it came from, and its medians mixed currencies. The audit also found a bug: the merge zero-filled missing values in 11 internal EXT_SOURCE columns, up to 197,769 rows each. That bug is fixed. We are rebuilding on the one genuine key, occupation: occupation codes mapped to ISCO-08 and SOC wage benchmarks, plus an income-plausibility ratio. Macro and regional data enter only as labelled scenario features. Rebuilt result: `[PENDING: Track A rebuild + R3 external ablation]`.

**If pressed on "why not derive dates from DAYS_*?":** the `DAYS_*` columns are offsets from an unknown application date. Turning them into calendar dates would be a fabricated join, so we do not do it.

**Evidence:** `results/external_validity.csv`; `audit/external_data_validity.md` §1, §4, §7; `reports/external_data_audit.md` §1.4 ("Usable keys for the rebuild"); commit b9f1e10 (zero-fill fix).

## Q3. Why these metrics, with only 8.1% defaults?
**Assigned: 李嘉盛** (backup 簡駿騏) · target 45 s

**Answer.** With 8.07% defaults, a model that approves everyone is 91.93% accurate and useless, so we do not report accuracy. AUROC is our primary ranking metric. It is also the Kaggle metric, and Gini, 2·AUROC − 1, is the credit-industry form of it. PR-AUC focuses on the defaulters; its no-skill level is the default rate, 0.0807. The Brier score checks probability quality, because a lender prices with the probability, not only the rank. KS is the standard scorecard separation measure, and we compute it exactly over all thresholds. F1, sensitivity and specificity need a threshold. We choose it on an inner 20% holdout of each training fold, never on the fold we report.

**Evidence:** `src/metrics.py`; `src/run_experiments.py` (`_inner_threshold(holdout=0.2)`); `results/eda/eda_summary_stats.csv` (`target_default_rate` 0.0807288); `audit/01_audit_report.md` row R3.3-1 (91.93 / 8.07); commits 058a546, 9ea4277.

## Q4. Is your fixed-K vs FL-Median comparison fair?
**Assigned: 黃昱博** (backup 李嘉盛) · target 50 s

**Answer.** Not automatically, and our own audit flagged it. If FL-Median opens more medoids than fixed-K uses, "adaptive wins" could just mean "more prototypes win". In the old code, the opening cost was tiny compared with the unscaled distances, so FL-Median almost always opened the maximum and was effectively fixed-K. To separate the two effects we add a matched-K stage, E4b. It runs fixed-K with K equal to the number of medoids FL-Median selects, per class and per fold. Selected counts are now logged per fold. The E4b stage and inner-fold choice of the opening cost are planned. Result: `[PENDING: R4 (E4, E4b, E5 rows)]`.

**If pressed on numbers:** in the 5% smoke run, E4 used 4 prototypes per class and E5 used 6. That is exactly the confound E4b removes (smoke only, not a result).

**Evidence:** `audit/01_audit_report.md` row R3.4-4; `src/ablation_experiments.py` (defaults `fl_lambda 0.30`, `fl_max_medoids 12`, smoke 4); `results/smoke/20261205T010136Z_ablation_e0_e9/ablation_e0_e9.csv` (`n_prototypes_c0/c1`: E4 4.0, E5 6.0; 5% smoke).

## Q5. Your distances use only jointly observed features. Are they still metrics, and do facility-location guarantees apply?
**Assigned: 李嘉盛** (backup 黃昱博) · target 50 s

**Answer.** Not in general. When each pair of applicants is compared on a different subset of observed features and normalised by the overlap, symmetry holds, but the triangle inequality can fail. The path x→z→y may use different coordinates from x→y. Squared distances are not metrics even with complete data. Approximation guarantees for greedy facility location assume a metric, so we claim none. We report empirical assignment and opening costs and judge FL-Median only by cross-validated performance. A metric-axiom auditor that measures symmetry and triangle-violation rates exists in code. It is exploratory and not evaluated yet (P2, after 12/12). The audit also found that its "dual bound" is not a valid lower bound, so we will not cite it as an optimality gap.

**Evidence:** `src/distances.py` (overlap normalisation, `min_overlap_ratio`, `missing_penalty`); `src/experimental_primal_dual.py` (`MetricAxiomAuditor`); `audit/01_audit_report.md` row R3.4-11; plan Phase 2 item 8.

## Q6. Why did the Kaggle submission collapse, and how did you fix it?
**Assigned: 簡駿騏** (backup 黃昱博) · target 60 s

**Answer.** Before the audit, LightGBM scored 0.76712 private, close to its CV of 0.7727. The Dual-Manifold model scored 0.55194 and the Hybrid 0.50912. We tested two hypotheses, a train/test inference mismatch and CV leakage, and rejected both. The prototype models were already near random inside cross-validation, so Kaggle simply matched CV. The root cause, P0-01: the robust scaler was fitted after median imputation. Sparse columns then had an interquartile range of zero, raw currency values near 10⁶ reached the distance function, and 74 to 80% of similarities underflowed to exactly zero. The Dual model output a constant, and the Hybrid stacker set every coefficient to about zero. The fix scales on observed values with a fallback, stabilises similarities with log-sum-exp, and standardises and cross-fits the stackers. One shared pipeline now scores validation and test, with a parity test. On a 5% diagnostic fold, Dual went from 0.500 to 0.668. Full-data CV and the new late submissions: `[PENDING: R2, R6]`.

**Evidence:** `tables/kaggle_submissions.csv` (pre-audit rows; `cv_auroc_oof` 0.772715); `audit/00_repo_map.md` §1 and §4 (a)–(c); commit messages `git show c6c1e98` (5% sample, outer fold 1, diagnostic: Dual AUROC 0.500 → 0.668), 2c04cfd, 478757c.

## Q7. Train is about 90/10 Cash vs Revolving but the Kaggle test is 99/1. Does that bias your results?
**Assigned: 簡駿騏** (backup 黃昱博) · target 45 s

**Answer.** It is a real shift. Cash loans are 90.48% of train and 99.10% of test. Revolving loans default less in train, 5.48% versus 8.35% for Cash. Credit-to-income also shifts the most of any numeric feature, KS 0.131, and EXT_SOURCE_1 is missing for 56.4% of train but 42.1% of test. CV mixes both products, so CV can differ from the leaderboard, and revolving-credit features may matter less on test. Today the credit-card features are kept, and the shift is documented, not corrected. The U2 pilot measures the shift's effect with label-free adversarial-validation weights and a Cash-only CV report. Result: `[PENDING: U2]`. We never use the leaderboard to tune for the shift.

**Evidence:** `audit/01_audit_report.md` §1 item 6 and row R3.3-6 (raw-data computation in the audit); `scripts/pilots/u2_train_test_shift.py`; shift table `[PENDING: src/eda_shift.py output]`.

## Q8. Did you reproduce the five literature baselines?
**Assigned: 簡駿騏** (backup 李嘉盛) · target 40 s

**Answer.** We call them "re-implemented baselines", not "reproduced". The course rule says reproduced means the paper evaluated on Home Credit with a comparable protocol and our number is close to theirs. We found no evidence that any of the five meets the first condition. So we implemented each method from its paper and ran it on Home Credit with our exact folds, features and preprocessing, which makes the comparison fair to our own models. The table shows each paper's originally reported metric in a separate column, so nobody compares numbers from different datasets. Our Home Credit results: `[PENDING: R5 → tables/literature_baselines.csv]`.

**Evidence:** `audit/01_audit_report.md` rows R3.5-2, R3.6-9; plan §1.1 (labelling rule); `src/reproduce_papers.py`; `report/latex/sections/05_experimental_setting.tex` (Table "Literature baselines", all labelled Re-implemented).

## Q9. Why is your score so far from the Kaggle top 10?
**Assigned: 簡駿騏** (backup 李嘉盛) · target 45 s

**Answer.** The top 10 private scores range from 0.80354 to 0.80570. Our pre-audit LightGBM scored 0.76712 private, a gap of 0.036 to rank 10 and 0.039 to rank 1. The top teams built large blended ensembles over a full competition period, and we have not yet tuned our models (U1 is the tuning pilot). We select models by 5-fold CV only and make at most one late submission per finalist. Our aim is not to win the leaderboard. It is to test whether interpretable, missing-aware prototypes can match a strong GBDT, and to report it honestly. Post-fix and tuned scores: `[PENDING: U1 tuned LightGBM, R6 late submissions]`.

**Evidence:** `tables/kaggle_top10_private_lb.csv`; `tables/kaggle_submissions.csv`. Gaps computed from the two files: 0.80354 − 0.76712 = 0.03642; 0.80570 − 0.76712 = 0.03858.

## Q10. Can the same borrower appear in more than one fold?
**Assigned: 李嘉盛** (backup 簡駿騏) · target 40 s

**Answer.** Each row is one loan application (`SK_ID_CURR`). The data has no separate customer identifier, so if one person applied twice, the two rows could fall in different folds. Pilot F1 checks this. It matches applicants with identical birth day, ID-publish day, registration day and gender, and counts duplicate groups that cross folds. It then compares CV on group-aware folds with our official folds. This is an identity match only, and we derive no calendar dates. `folds.csv` remains the official split; F1 only tells us whether CV is optimistic. Result: `[PENDING: F1]`.

**Evidence:** `audit/STATUS.md` (F1 definition); `scripts/pilots/f1_same_borrower.py`; Progress Review Common Issues p.3 ("使用者…相依性不會造成資料洩漏").

## Q11. How much does your model depend on the EXT_SOURCE bureau scores, and what about thin-file applicants?
**Assigned: 李嘉盛** (backup 黃昱博) · target 45 s

**Answer.** EXT_SOURCE_1 to 3 are external credit scores and among the strongest features, but they are often missing. EXT_SOURCE_1 is missing for 56.4% of train, and 12.0% of applicants miss at least two of the three. Those thin-file applicants are the people our missing-aware distances are meant for. Pilot F2 retrains without all three scores and reports AUROC overall and on the thin-file group, which shows how much we depend on someone else's score. We also fixed a bug that had replaced missing EXT_SOURCE products with zero, which looks like "worst score". Result: `[PENDING: F2]`.

**Evidence:** `audit/01_audit_report.md` row R3.3-6 (56.4%, 12.0%); `audit/external_data_validity.md` §4.1 (zero-fill side effect); `scripts/pilots/f2_ext_source_dependence.py`.

## Q12. How would a lender actually use this model?
**Assigned: 簡駿騏** (backup 李嘉盛) · target 45 s

**Answer.** A lender decides, so we report decisions as well as scores. First, the decision threshold is chosen on training data only, and we report sensitivity and specificity at that threshold. Second, pilot F3 adds a conformal reject option. At a fixed error level the model decides only the applicants it is confident about and sends the rest to manual review. We report what share can be decided automatically. Third, each decision can be explained with the nearest real-borrower medoids. Results: `[PENDING: F3]`; medoid profiles `[PENDING: R2]` (planned).

**Evidence:** `audit/STATUS.md` (F3 definition); `scripts/pilots/f3_conformal_reject.py`; `src/run_experiments.py` (`_inner_threshold`).

## Q13. What does interpretability cost you in accuracy?
**Assigned: 李嘉盛** (backup 黃昱博) · target 40 s

**Answer.** We measure it rather than assume it. Pilot F4 compares, on the same folds, a weight-of-evidence scorecard logistic regression, a LightGBM with monotone constraints and an unconstrained LightGBM. An Explainable Boosting Machine is a stretch item, S4. The AUROC difference between the scorecard and the unconstrained model is the price of full transparency, and the prototype models sit in between. Result: `[PENDING: F4; S4 if time allows]`.

**Evidence:** `audit/STATUS.md` (F4, S4 definitions).

## Q14. Are your improvements significant, or noise?
**Assigned: 黃昱博** (backup 簡駿騏) · target 45 s

**Answer.** We learned this the hard way. In the old pipeline, four LightGBM "external" variants differed by only 0.0004 AUROC. One of them added only constant columns, which a tree cannot use, so that spread was random column-sampling noise. Now every comparison uses the same saved folds and the same out-of-fold rows, and we report a paired DeLong test with the AUROC difference, its 95% confidence interval and the p-value. For the top three models we add 3 × 5 repeated CV if time allows. A difference whose interval covers zero is reported as "no evidence of a difference". Results: `[PENDING: R1–R4 DeLong tables; R7 optional]`.

**Evidence:** `audit/external_data_validity.md` §6 (pre-audit OOF files, 0.77265–0.77301, `colsample_bytree=0.8`); `src/metrics.py` (`delong_test`, alpha 0.05); commit 9ea4277.

## Q15. Why prototypes at all? Are defaulters a cluster, or outliers?
**Assigned: 黃昱博** (backup 李嘉盛) · target 50 s

**Answer.** We checked the geometry before building on it, in a diagnostic on a 20% sample, fold 1. Defaulters are neither one cluster nor pure outliers. They are locally enriched: around a defaulter, 14.1% of the 15 nearest neighbours are defaulters, against an 8.1% base rate. But a density clustering finds no defaulter cluster at all. An isolation forest trained only on non-defaulters ranks defaulters as more anomalous, with AUROC 0.616, and its top decile has a 15.4% default rate. That argues for several medoids per class with a balanced budget, plus an anomaly score, rather than one centre per class. Whether this adds to LightGBM is tested in stages G1 to G3 and E4 to E9: `[PENDING: R4]`.

**Evidence:** `results/smoke/20261205T003541Z_class_geometry/class_geometry_summary.csv` (`E_knn,mean_default_share_around_defaulters` 0.1408; `data,default_rate_train` 0.0806; `F_hdbscan,defaulters_n_clusters` 0; `D_outlier,auroc_isolation_forest` 0.6161; `D_outlier,default_rate_top_decile_isolation_forest` 0.1538); `run_meta.json` in the same folder (sample_frac 0.2, fold 1, git 2c04cfd, clean).

---

## Rehearsal checklist (12/13–12/14)

- [ ] Replace every `[PENDING]` with the frozen number from `results/results_master.csv`, or reword the answer as planned.
- [ ] Each member rehearses their 5 answers aloud within 30–60 s.
- [ ] Each member can open the evidence file named under their answers (slides are available on site).
- [ ] Have backup slides B1–B6 (see `audit/02_final_slide_blueprint.md` §3) at the end of the deck.
- [ ] After the Q&A, log every comment verbatim in `report/FEEDBACK_LOG.md` the same day.
