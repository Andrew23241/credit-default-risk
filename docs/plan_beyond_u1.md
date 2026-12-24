# Beyond U1: plan toward AUROC 0.81 (2026-12-20)

Status: **in progress** (push experiments started 2026-12-20). Results are added below as
they arrive; nothing here is a result until it has a run directory.

## Where we stand

| Reference | AUROC | Source |
|---|---|---|
| U1 3-seed bag, pooled OOF (full data) | 0.7906 | `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json` |
| U1 3-seed bag, Kaggle private | 0.79078 | `tables/kaggle_submissions.csv` |
| Team member, plain LightGBM on 1,941 features (unpaired) | 0.7897 | `tables/teammate_stage1_4/summary_key_columns.csv` row 4 |
| Kaggle top-10 private range | 0.80354–0.80570 | `tables/kaggle_top10_private_lb.csv` |

0.81 is **above the competition winner's private score** (0.80570). It may not be reachable.
The realistic aim is to close as much of the ~0.015 gap to the top-10 range as possible.

## What our findings say about where gains can come from

| Finding | Evidence | Implication |
|---|---|---|
| The relational tables carry the signal | Six-table aggregates +0.0160 (E1), windows +0.0012 (E2) | More and better relational information is the main lever |
| Learner variety on the same features adds little | 3-GBDT average +0.0011 (E8); stacking +0.0001 (E9); blend −0.00007 (U4) | Ensemble members must differ in *inputs*, not only in learner |
| Re-describing the same features adds nothing | Prototype, one-class, geometry blocks n.s. (E4–E7, G1–G3); P2 clustering below its own LightGBM, +0.000 when combined | Skip prototype / clustering variants |
| Imbalance treatments add nothing | Team member's suite: at most +0.0014, within fold SD; H2 | Skip resampling and class weights |
| Tuning matters, more data helps | U1 +0.0055 over default; U1 0.7851 → 0.7899 from 50 % to 100 % of rows | Keep U1's protocol; low LR plus seed bagging |
| A broad feature set looks stronger | Team member's 1,941-feature LightGBM 0.7897 vs our default 0.7844 (unpaired) | Broad aggregation is worth testing |

## Methods being tried (in order)

1. **Broad label-free aggregates** (`src/features_v2.py`, 790 columns): all numeric columns
   of every table (min/max/mean/sum), category shares, active/closed and approved/refused
   splits, bureau-balance status history, obligations of still-running previous loans,
   per-loan instalment behaviour, application ratios and EXT_SOURCE combinations.
2. **Loan-level target propagation** (`src/loan_level.py`): a LightGBM on individual
   previous-application and bureau loans (each with that loan's instalment / POS / card /
   bureau-balance behaviour), labelled with the applicant's TARGET, cross-fitted inside each
   outer fold (inner 5 folds grouped by applicant). The per-applicant mean / max / min / std /
   most-recent loan scores enter the applicant model.
3. **Learner and bagging**: U1 protocol at LR 0.02 with more seeds; LightGBM variants
   (DART, more leaves); XGBoost / CatBoost on the new features for an input-diverse blend
   whose weights are chosen on OOF only.
4. **Not tried, for stated reasons**: prototypes / clustering (P2), resampling, adversarial
   weighting (U2: −0.024), external macro data (no applicant-level key), pseudo-labelling of
   the Kaggle test set (would use test rows in training).

## Protocol

- Fixed folds (`folds.csv`, SHA checked); every fitted step on outer-train rows only.
- Screening on full data, fold 1, LR 0.05; anything kept is rerun on all 5 folds.
- **Selection by pooled OOF AUROC only** (paired DeLong against U1 on the same rows).
  Kaggle submissions (user-approved 2026-12-20, "submit to kaggle, it's free") are recorded
  in `tables/kaggle_submissions.csv` as descriptive only.

## New methods (user request 2026-12-20: "new methods or new combinations, not fine-tuning")

A design workflow (5 lens designers, 3 judges, 1 synthesis) ranked six new methods; each has a
pre-registered fold-1 keep/kill rule (keep if delta >= +0.0008 and p < 0.05; kill if < +0.0003):
1. **LPD** lender-policy distillation: models of term / yield group / refusal trained on past
   contracts (no TARGET), scoring the current application; arm **aff** (debt service).
2. **RPL** point-in-time replay: past loans get their own early-instalment outcome as label with
   features frozen at their decision; transfer score + surprise residuals.
3. **LINK** repeat-applicant linkage (shift-invariant person key).
4. **SEQ-MIL** history-only neural member (monthly sequences per loan, attention over loans) with
   a segment-gated level-2 stacker.
5. **SELL** seller / product graph node risk (cross-fitted, shrunk).
6. **HAZ** discrete-time roll-rate hazard projected forward from the application.

## Results

### LINK stage A (label-free, `scripts/push/link_stageA.py`, `results/push/link/stageA.json`)

- Key (gender, DAYS_BIRTH-DAYS_ID_PUBLISH, DAYS_BIRTH-DAYS_REGISTRATION): 12,315 groups
  (25,394 rows) vs a permutation null of 2,315 / 2,370 / 2,319 groups.
- Verification through previous_application (same AMT_CREDIT, decided lag +- 3 days earlier):
  70% at lag 1-30 d, 90% at 30-180 d, 87% at 180-365 d, **0% beyond 365 d** -> real repeats lie
  within one year; longer-lag matches are coincidences.
- Pre-registered go rule (coverage >= 1% at lag >= 365 d) is **not met** (2,805 train rows, 0.9%,
  and those pairs are unverified). The rule assumed multi-year lags; we report this and still
  screen the 0-365 d link because its precision is verified.
- Fold-1 outer-train label diagnostic: P(default | earlier partner defaulted) = 0.317 (n = 287)
  vs 0.078 when the partner repaid.
- **Audit finding**: 79.6% of linked train pairs sit in different CV folds, so the same person
  can be in the training and validation part of a fold.
- Direct contract-to-row matching (`link_direct.py`): ~2,000 real links (shift-0 excess over
  +-1/2-day controls), lower recall than the key; not used.
- Blocks (`src/linkage.py`, `scripts/push/build_link.py`, max lag 365 d): `link` (label-free:
  partner count, lag, verification flag, within-person deltas of EXT_SOURCE / income / credit /
  annuity, same-day duplicates; 10,679 rows covered) and `linky` (partner TARGET from the fold's
  outer-train rows only; covers ~4.4k fit / ~1.1k valid / ~3.0k test rows). `linky` uses a
  partner outcome that can postdate the application, so it is a Kaggle-setting result, not a
  deployable feature.

### Fold-1 screens (LR 0.05, seed 42)

| run | blocks | fold-1 AUROC |
|---|---|---|
| s_base_lr05 | base | 0.78449 |
| s_v2_lr05 | base + v2 (790 label-free aggregates) | 0.79561 (+0.01112 [+0.00871, +0.01353], p = 1.4e-19 vs base; +0.00807, p = 1.9e-12 vs the U1 3-seed bag on the same rows, 0.78754) |
| s_link_lr05 | base + link (label-free linkage) | 0.78554 (+0.00105 [-0.00020, +0.00230], p = 0.099 vs base): between the kill (+0.0003) and keep (+0.0008, p<0.05) rules, inconclusive |
| s_linky_lr05 | base + link + linky (partner labels, Kaggle setting) | 0.78743 (+0.00294 [+0.00144, +0.00444], p = 1.2e-4 vs base): keep rule met |
| s_v2ll_lr05 | base + v2 + ll (loan-level target propagation) | 0.79729 (+0.00169 [-0.00010, +0.00347], p = 0.064 vs base + v2) |


Screens of the new blocks below use REF = base + v2 + ll (s_v2ll_lr05). A first attempt at
base + v2 + ll + link + linky crashed (Windows access violation under low free commit memory)
and is rerun in the screen queue.

### Implementation of the five other new methods

All five were implemented by a workflow (implement, then adversarial leakage review); 10 agents.
Reviewer fixes before any full build: LPD refusal head restricted to priced contracts (unpriced
refusals were an outcome stand-in; smoke holdout AUROC 0.849 -> 0.810); RPL term imputer
cross-fitted by applicant, label window closed only once known, decision-arm outcome proxies
(AMT_CREDIT = 0, PRODUCT_COMBINATION) dropped; SEQ-MIL valid/test rank outputs no longer averaged.
Smoke (about 4% of applicants, fold 1) label-free sanity: LPD term top-1 accuracy 0.970 vs majority
0.282; RPL past-loan outcome AUROC 0.637 (below the design's 0.72 sanity bar); SELL step-0
overdispersion GO (product / channel nodes); HAZ 6-month back-test AUROC 0.934 (POS), 0.892 (cards),
0.567 (bureau, loans current at start); SEQ-MIL 1-epoch valid AUROC 0.643.

### Five-fold, LR 0.02 (U1 protocol), seed 42: base + v2 + ll (`f5_v2ll_lr02`)

Fold AUROC 0.79851 / 0.80551 / 0.79573 / 0.80171 / 0.79574; **pooled OOF 0.79941** vs U1 bag 0.79056
(+0.00884 [+0.00777, +0.00992], DeLong p = 1.5e-58). Kaggle (descriptive, ref 60197659):
public 0.80191, private 0.79912 (U1: 0.79409 / 0.79078).

### Fold-1 screens of the new blocks (LR 0.05, seed 42; REF = base + v2 + ll, 0.79729)

Pre-registered rule: keep if delta >= +0.0008 and p < 0.05; kill if delta < +0.0003.

| block | delta vs REF [95% CI] | p | decision |
|---|---|---|---|
| link (label-free linkage) | +0.00002 [-0.00131, +0.00135] | 0.975 | kill |
| link + linky (partner labels) | +0.00125 [-0.00028, +0.00278] | 0.109 | inconclusive |
| **lpd** (lender-policy distillation) | **+0.00360 [+0.00188, +0.00531]** | **3.9e-5** | **keep** |
| aff (affordability, alone) | +0.00132 [-0.00005, +0.00269] | 0.059 | see next row |
| aff on top of lpd (s_x_lpdaff vs s_x_lpd) | +0.00097 [-0.00030, +0.00224] | 0.134 | pre-registered arm rule (>= +0.0005) met on the point estimate but not significant; carried to the joint screen |
| sell (seller / product graph) | -0.00063 [-0.00200, +0.00073] | 0.365 | kill |
| rp (point-in-time replay) | +0.00045 [-0.00089, +0.00179] | 0.513 | inconclusive |
| dec (decision-imitation arm) | -0.00045 [-0.00172, +0.00082] | 0.487 | kill |
| nn (SEQ-MIL history-only network, cross-fitted; standalone valid AUROC 0.7346) | +0.00100 [-0.00046, +0.00247] | 0.179 | inconclusive as a GBDT feature; used as a level-2 member |
| haz (roll-rate hazard) | +0.00053 [-0.00080, +0.00186] | 0.435 | inconclusive; build stopped after fold 1 (about 1.5 h per fold) to free CPU |

Full-data label-free sanity: LPD term top-1 accuracy 0.985 vs majority 0.280, yield log-loss
0.088 vs prior 1.288, refusal AUROC 0.848 (fold 5); RPL past-loan outcome AUROC 0.698 (inner OOF;
design sanity bar 0.72 not met), d=0 transfer score vs TARGET 0.621 (outer-train diagnostic);
SELL application-only pair model holdout 0.749.

RPL build stopped after fold 3 (12:30) to free CPU: rp was inconclusive (+0.00045, p = 0.51) and dec
was killed on fold 1; folds 4-5 can be rebuilt if the joint screen needs rp.

### Next mechanism: diverse-learner stacking (2026-12-21)

User request: aim for 0.81 on Kaggle with a new mechanism / model / pipeline. Level-1 members on the
same fold-safe matrix (base + v2 + ll + lpd) with different inductive biases: XGBoost (depth-wise),
CatBoost (symmetric trees), DART LightGBM, a rank-Gauss MLP, plus the history-only SEQ-MIL network;
level 2 = cross-fitted logistic / rank / non-negative / segment-gated combiners, chosen by a rule
fixed in advance (best cross-fitted combiner only if it beats the best single member at p < 0.05).
All hyperparameters are fixed defaults, no grids.

### Deep learning and learned search (user request 2026-12-21: "try NN, simple RL, deep learning, think outside the box")

- **TabM** (BatchEnsemble MLP, k = 16, piecewise-linear numeric embeddings; packages `tabm` 0.0.3 and
  `rtdl_num_embeddings` 0.0.12 installed with --no-deps) on the fold-safe top-256 columns.
- **Swap-noise denoising autoencoder** pretrained label-free on each fold's fit rows; supervised
  head on the concatenated hidden activations; optional 16-component block `dae` for the GBDT.
- **LLM-evolutionary feature search with a UCB1 bandit (simple reinforcement learning)**: five
  search lenses (repayment dynamics, bureau dynamics, loan economics, revolving credit,
  cross-table anomalies) are bandit arms; each round the bandit picks three lenses, Claude agents
  write label-free per-applicant feature programs, an automatic evaluator scores each on a fixed
  inner split of fold-1 outer-train rows (LightGBM, fixed 400 rounds, paired DeLong vs REF), and
  the best gain is the arm's reward. Survivors (fixed rule: delta >= +0.0005, p < 0.10) form block
  `evo`; the outer fold-1 valid screen is the clean confirmation (the inner split was used to select).

### Five-fold, LR 0.02, seed 42: base + v2 + ll + lpd (`f5_v2lllpd_lr02`)

Fold AUROC 0.80148 / 0.81043 / 0.79774 / 0.80586 / 0.79959; **pooled OOF 0.80298** vs U1 0.79056
(+0.01242 [+0.01129, +0.01356], p = 3.5e-102); vs v2 + ll five-fold (0.79941) +0.0036.
Kaggle (descriptive, ref 60208061): public 0.80090, private 0.79992 (v2 + ll: 0.80191 / 0.79912).
The OOF gain of lpd (+0.0036) carries over only partly to the private leaderboard (+0.0008) and
public falls (-0.0010); the lpd review had flagged a train/test shift of the term head
(test E[term] 27.8 vs valid 36.5 months).

### Level-2 stacker check and test-like lens (`results/push/stack/try_v2ll_lpd`)

Stacking the two five-fold runs (v2 + ll, v2 + ll + lpd; Spearman 0.979): best combiner c_lr
0.80301 vs best single 0.80298 (p = 0.61) -> rule keeps the single model. Test-like lens
(adversarial train-vs-test AUROC 0.876; top-quintile most test-like train rows, 61,503 rows):
v2 + ll 0.80780, v2 + ll + lpd 0.81090, so lpd's weaker private-LB transfer is not visible on the
most test-like training rows.

Member smoke (3% rows, fold 1; plumbing only): XGBoost 0.757, CatBoost 0.764, DART 0.756, MLP 0.685.

### Evolutionary feature search (UCB1 bandit over 5 lenses; `results/push/evo/leaderboard.jsonl`)

3 rounds x 3 proposers (Claude agents), 18 candidate programs evaluated on the fixed inner split
(REF inner AUROC 0.79587). Bandit pulls: repay 2, bureau 2, card 2, cross 2, econ 1 (econ dropped
after round 1). Best deltas: r2_cross_b +0.00304 (p = 0.034; event-window co-movement of
repayment, new credit and card use), r2_card_b +0.00206 (p = 0.157), r3_bureau_b +0.00191
(p = 0.167); 15 of 18 positive point estimates, one survivor under the fixed rule
(delta >= +0.0005, p < 0.10). With 18 tries the survivor's p is not significant after
multiple-testing correction, and a superset candidate (r3_cross_a) scored -0.00015, so the clean
outer fold-1 screen decides (block `evo_block`, 29 columns).

SEQ-MIL network, all 5 folds: valid AUROC (history only) 0.7346 / - / 0.7291 / 0.7373 / 0.7359.

**Outer fold-1 confirmation of the evolved block**: base + v2 + ll + lpd + evo_block vs base + v2 + ll
+ lpd (LR 0.05, seed 42): -0.00113 [-0.00242, +0.00017], p = 0.088 -> not confirmed (kill). The
inner-split gain (+0.0030) was selection noise, as the multiple-testing caveat anticipated.

XGBoost member: folds 1-3 finished (0.79992 / 0.80748 / 0.79748); fold 4 failed at 17:45 with an
out-of-memory error during the disk-full episode (page file could not grow); folds 4-5 rerun.

### Stack st1 (LightGBM + XGBoost + SEQ-MIL; `results/push/stack/st1_lgb_xgb_nn`)

XGBoost five-fold (seed 42, same matrix): 0.79992 / 0.80748 / 0.79748 / 0.80375 / 0.79685.
Member Spearman: LightGBM-XGBoost 0.980, LightGBM-nn 0.717. Cross-fitted c_lr 0.80340 vs best
single 0.80298 (+0.00042, p = 7.7e-6) -> chosen by the fixed rule; rank averaging hurts (-0.0069)
because the weak history-only member gets equal weight. Kaggle (ref 60223051): public 0.80264,
private 0.80086 (best private so far).

Scheduling note (2026-12-21 22:30): the user keeps another application running (about 23 GB of
committed memory), so the remaining members run strictly one at a time; CPU-cheap additions
(binned scorecard logistic, GBDT "views" on history-only and no-EXT_SOURCE inputs) go first.

### All five-fold members and stacks (seed 42; Kaggle descriptive, auto-submitted by `scripts/push/kaggle_watch.py`)

Sources: results/push/runs/<tag>/oof_summary.json, results/push/stack/<name>/summary.json,
results/push/kaggle_submitted.json, tables/kaggle_submissions.csv.

| member / stack | inputs | OOF AUROC | Kaggle public | Kaggle private |
|---|---|---|---|---|
| LightGBM U1 protocol LR 0.02 (f5_v2lllpd_lr02) | base + v2 + ll + lpd (1,519) | 0.80298 | 0.80090 | 0.79992 |
| XGBoost (f5m_xgb) | same | 0.80103 | 0.80241 | 0.80014 |
| CatBoost (f5m_cat) | same | 0.80059 | 0.80035 | 0.80019 |
| TabM, k = 16, PLE embeddings (f5m_tabm) | top-192 + indicators | 0.79797 | 0.79925 | 0.79956 |
| binned-scorecard logistic (f5m_lin) | top-300, deciles + missing bin | 0.78906 | 0.79197 | 0.78732 |
| swap-noise DAE + head (f5m_dae) | top-400 rank-gauss | 0.78375 | 0.79683 | 0.79455 |
| no-EXT LightGBM view (f5v_noext, LR 0.05) | 1,461 (EXT_SOURCE / neighbour target removed) | 0.78242 | 0.79082 | 0.79116 |
| rank-Gauss MLP (f5m_mlp) | all, rank-gauss + indicators | 0.78220 | 0.79486 | 0.79145 |
| history-only LightGBM view (f5v_hist, LR 0.05) | v2 history + ll (785) | 0.74359 | 0.75428 | 0.74988 |
| SEQ-MIL network (nn) | raw monthly sequences only | 0.73528 | 0.75207 | 0.74375 |
| stack st1 (LGB + XGB + nn), c_lr | | 0.80340 | 0.80264 | 0.80086 |
| stack st2 (+ CatBoost), d_nonneg | | 0.80358 | 0.80275 | 0.80125 |
| stack st3 (+ scorecard + history view), c_lr | | 0.80372 | 0.80313 | 0.80110 |
| **stack st4 (all 10 members), c_lr** | | **0.80411** | **0.80369** | **0.80233** |

st4: +0.00112 vs best single member (DeLong p = 2.2e-8), +0.01354 vs U1 (p = 9.8e-127); test-like top
quintile 0.81275. c_lr coefficients (raw logit scale): LightGBM 0.338, TabM 0.205, XGBoost 0.156,
CatBoost 0.135, nn 0.116, no-EXT view 0.093, MLP 0.075, scorecard 0.028, DAE 0.021, history view
-0.138. Lowest Spearman with LightGBM: nn 0.717, history view 0.765. Rank averaging is worse than the
best single member (0.80013), segment-gated LR 0.80374 does not beat plain LR.
Under the pre-registered selection rule (highest pooled OOF AUROC) the final model becomes st4.
3-seed bags (seeds 42, 1, 2) of LightGBM, XGBoost, CatBoost and TabM are running (st5, st6).

### Seed bags, v3 blocks, st5 / st5v3 (2026-12-22)

Sources: results/push/stack/{st5,st5v3}/summary.json, results/push_cmp_s_y_*.txt,
results/push/runs/f5_v3/oof_summary.json, tables/kaggle_submissions.csv.

- 3-seed bags (42, 1, 2): LightGBM and XGBoost (in st5), CatBoost (OOF 0.80195, Kaggle 0.80101 /
  0.80029); TabM seeds 1-2 running.
- v3 fold-1 screens vs REF + lpd (s_x_lpd), pre-registered rule (keep: delta >= +0.0008, p < 0.05):
  lpd2 +0.00018 (p = 0.781, kill), knn2 +0.00029 (p = 0.682, kill), **ll2 +0.00138 (p = 0.0468, keep)**.
- f5_v3 (base + v2 + ll + lpd + ll2, LR 0.02, seed 42): OOF 0.80365 (vs U1 +0.01308, p = 4.3e-107);
  Kaggle 0.80166 / 0.80030. Same-seed comparison with f5_v2lllpd_lr02 (seed 42): 0.80365 vs 0.80298.

| stack | members | OOF (c_lr) | vs best single | Kaggle public | Kaggle private |
|---|---|---|---|---|---|
| st5 | st4 members, LightGBM / XGBoost 3-seed | 0.80442 | +0.00074, p = 1.8e-5 | 0.80374 | 0.80226 |
| **st5v3** | st5 + f5_v3 | **0.80468** | +0.00100, p = 7.4e-9 | 0.80376 | 0.80233 |

Under the pre-registered rule st5v3 is the current CV pick. OOF rises (st4 0.80411 -> st5v3 0.80468)
while Kaggle private stays at ~0.8023.

### Shift-aware stacking, tried and deprioritised (`scripts/push/stack_shift.py`, `results/push/stack/sh1`)

Hypothesis: the OOF-vs-Kaggle plateau is covariate shift (adversarial train-vs-test AUROC 0.876).
The st5v3 level-2 logistic regression was refit with importance weights w = p/(1-p) of the
cross-fitted adversarial test-likeness score (clipped to the 1st-99th percentile, mean 1; effective
sample share 0.32), same 5-fold outer cross-fit. Pre-registered rule (before Kaggle): prefer the
weighted stacker only if its importance-weighted AUROC wins in >= 95 % of 500 paired bootstraps.

| combiner | pooled OOF | importance-weighted AUROC | test-like top quintile |
|---|---|---|---|
| c_lr unweighted (st5v3 members; refit here, st5v3 itself 0.80468) | 0.80469 | 0.81081 | 0.81350 |
| c_lr weighted | 0.80471 | 0.81079 | 0.81345 |

Weighted minus unweighted, importance-weighted AUROC: -0.00002 [-0.00022, +0.00018], wins 39.6 %;
pooled DeLong p = 0.73 -> rule keeps the unweighted stacker. The weighted variant's submission
(descriptive only) scored 0.80437 / 0.80273, +0.0004 private over st5v3; this is within the
submission-to-submission spread seen so far and is not used for selection.

### Next: loan-level propagation v3 on bureau contracts (`ll3`, `src/loan_level3.py`)

ll2 (Home Credit contract sequences) was the only v3 block that passed. ll3 is its bureau analogue:
one row per SK_ID_BUREAU with bureau terms and relative durations, bureau_balance status-sequence
shapes (DPD / closed / unknown shares, worst status overall and in the last 6 / 12 months, streaks,
onsets, months since the latest DPD), the contract's position in the applicant's bureau file
(openings within 90 / 365 days, contracts still open at its opening, debt share) and capacity ratios
against the current application; same cross-fit and aggregation as ll2. Pilot (smoke, ~4 % of
applicants, fold 1): 61 contract features, outer-train inner-OOF applicant AUROC (mean logit) 0.6265.
Queued after TabM / st6 (results/push/queue6.sh): fold-1 screen vs s_y_ll2 with the same rule;
survivor -> five-fold f5_v4 -> stacks st7 (all members incl. f5_v3) and sh2.

### Final round (2026-12-22): 3-seed members, ll3 screen, st6 / st7, sh2

Sources: results/push/runs/<tag>/oof_summary.json, results/push/stack/{st6,st7,sh2}/,
results/push_cmp_s_z_ll3.txt, results/push_build_ll3.log, tables/kaggle_submissions.csv.

3-seed bags (seeds 42, 1, 2), pooled OOF / Kaggle public / private (seed-42 value in brackets):

| member | OOF 3-seed | Kaggle 3-seed | OOF seed 42 | Kaggle seed 42 |
|---|---|---|---|---|
| LightGBM f5_v2lllpd_lr02 | 0.80368 | 0.80138 / 0.80008 | 0.80298 | 0.80090 / 0.79992 |
| XGBoost f5m_xgb | 0.80308 | 0.80218 / 0.80066 | 0.80103 | 0.80241 / 0.80014 |
| CatBoost f5m_cat | 0.80195 | 0.80101 / 0.80029 | 0.80059 | 0.80035 / 0.80019 |
| TabM f5m_tabm | 0.80199 | 0.79894 / 0.79898 | 0.79797 | 0.79925 / 0.79956 |

ll3 (bureau contracts) fold-1 screen vs s_y_ll2: -0.00040 [-0.00170, +0.00090], p = 0.548 -> kill
(contract model alone: outer-train inner-OOF applicant AUROC 0.6819 (mean logit), 1,170,959 fit
contracts; the bureau signal is already carried by ll).

| stack | members | OOF c_lr | vs best single (3-seed LightGBM 0.80368) | vs U1 | test-like top quintile | Kaggle public / private |
|---|---|---|---|---|---|---|
| st6 | st5 with CatBoost and TabM also 3-seed | 0.80476 | +0.00108, p = 1.9e-9 | +0.01420 | 0.81346 | 0.80328 / 0.80212 |
| **st7** | st6 + f5_v3 (11 members) | **0.80500** | +0.00132, p = 3.3e-13 | +0.01444, p = 4.6e-144 | 0.81380 | 0.80330 / 0.80217 |
| sh2 | st7, importance-weighted c_lr | 0.80495 | rule keeps unweighted (wins 21.2 %, IW delta -0.00007 [-0.00025, +0.00011]; DeLong p = 0.36) | | 0.81374 | 0.80383 / 0.80256 |

**Final model under the pre-registered rule: st7 (c_lr), OOF 0.80500.** c_lr coefficients (raw logit
scale): TabM 0.319, f5_v3 0.258, XGBoost 0.166, LightGBM (v2+ll+lpd) 0.126, SEQ-MIL 0.113, no-EXT view
0.080, CatBoost 0.077, MLP 0.044, scorecard -0.005, DAE -0.005, history view -0.138.

Observation (descriptive): from st4 to st7 the OOF AUROC rose by +0.00090 (0.804107 -> 0.805004) while Kaggle private moved
0.80233 -> 0.80217; the 3-seed bags raised member OOF (TabM +0.00402) without a matching Kaggle gain.
Both importance-weighted variants scored higher on Kaggle than their unweighted twins (sh1 vs st5v3
+0.00040, sh2 vs st7 +0.00039 private) although the in-sample criteria cannot separate them; with two
pairs this is suggestive only, and the leaderboard is not used for selection.

### Few-shot round (user request 2026-12-23: "try something we do on few-shots") - pre-registered

Two few-shot-style members, written and unit-tested before any real-data result:
- `ricl` (scripts/push/run_ricl.py): retrieval-augmented in-context learning with the open TabICL v2
  checkpoint (no account; pip `tabicl` 2.2.1, adds only `einops`). Per query cluster (~256 rows) the
  2,048 nearest outer-train rows (gain-weighted top-32 space) are the support set; no gradient step
  on our data. CPU timing pilot (raw application columns, 2,000 queries, not a selection result):
  ~4 ms / query at 2,048 support rows; random-support AUROC 0.73-0.75 on 100 raw columns.
- `proto` (scripts/push/run_proto.py): episodic multi-prototype network (8 soft-k-means prototypes
  per class from a 256 + 256 support set per episode), learned metric; logit averaged over 32
  support draws at prediction.
Both: inputs base + v2 + ll + lpd, seed 42, five folds, U1-analogue inner split; outputs in
results/push/runs/f5m_{ricl,proto}.

Decision rule (fixed now): the new members enter the final model only through a stack st8 =
st7 members + the new member(s), same stack_multi protocol; st8 replaces st7 only if its pooled OOF
AUROC beats st7's with paired DeLong p < 0.05 (stricter than "highest OOF", because OOF gains since
st4 did not carry to Kaggle). Kaggle stays descriptive.

### Understanding the OOF-vs-Kaggle gap (2026-12-23; `scripts/push/analyze_gap.py`, `results/push/analysis/`)

Label-free population comparison (gap_population.json and raw tables): Kaggle test is 99.1 % cash
loans (train 90.5 %); 86.8 % of test applicants have bureau_balance history (train 30.0 %; 99.9 % vs
35.7 % of bureau loans); cash-loan credit / annuity median 16.2 (train 20.7; 19.5 for train cash loans
with bureau_balance, 22.0 without); EXT_SOURCE_1 missing 42 % (train 56 %).
Per-subset OOF (gap_members.csv): every member and stack scores lower on applicants WITH
bureau_balance (st7 0.80043) than without (0.80691); the lpd gain is +0.0042 on rows without and
+0.0020 on rows with bureau_balance (Kaggle private +0.0008). History-only and no-EXT views are
relatively stronger on bureau_balance rows and score above their OOF on Kaggle. Unstable members
(test fold-model logit correlation 0.90-0.91: MLP, DAE) gain about +0.01 on Kaggle, where
predictions are 5-fold averages while OOF is one model; this also explains why seed bags raised
OOF (TabM +0.0040) but not Kaggle. Descriptive Spearman across 23 submissions between Kaggle private
and a lens: pooled 0.908, bureau_balance subset 0.922 (strong models only: 0.823 vs 0.856).

Conclusion: model selection and stacking have optimised mostly for training rows without
bureau_balance, which are 13 % of the test population.

Pre-registered (before running): from now on the primary lens is OOF AUROC on the "test-like-2"
rows = cash loans with bureau_balance history (91,850 train rows); pooled OOF stays reported.
Experiment T1 (level 2, `scripts/push/stack_target.py`, st7 members): combiners c_all (= st7 c_lr),
c_gate (LR on [Z, bb, Z x bb], one coherent model), c_cw (LR with the 20-cell density-ratio weights
of analyze_gap). A targeted combiner replaces c_all only if its test-like-2 AUROC beats c_all's with
paired DeLong p < 0.05.

T1 result (results/push/stack/tg1/summary.json): null. c_gate test-like-2 -0.00002 (p = 0.82), c_cw
+0.00002 (p = 0.83) vs c_all; member weights barely differ between populations (largest x_bb
coefficient 0.053). The combiner is not the bottleneck; member ranking on test-like rows is.

Re-scoring the past fold-1 block screens on the test-like-2 rows (results/push/analysis/
rescreen_tl2.csv; 18,374 rows, 1,511 defaults): ll +0.0017 pooled but -0.0001 on TL2 (its gain is on
non-test-like rows); lpd +0.0037 on TL2 (p = 0.014); aff +0.0031 (p = 0.028; pooled +0.0013, not kept
at the time); haz +0.0026 (p = 0.041; pooled +0.0005, killed); ll2 +0.0019 (p = 0.16); ll3 -0.0023
(p = 0.086). 17 comparisons on one fold: hypothesis generation only.

Pre-registered confirmation (fold 1 was used to generate the hypothesis, so folds 2-5 decide):
- C1 (aff): five-fold LightGBM f5_v3aff = f5_v3 blocks + aff (LR 0.02, seed 42). Keep aff if its
  test-like-2 AUROC on folds 2-5 beats f5_v3's (same seed) with paired DeLong p < 0.05.
- C2 (haz, 2.5 h per fold to build): only after C1, overnight, same rule.
- st8 rule amended BEFORE any few-shot result exists: st8 (st7 members + surviving new members)
  replaces st7 only if its test-like-2 AUROC beats st7's with paired DeLong p < 0.05 (pooled reported).

### Obstacles on the path to 0.81 and the method for each (2026-12-23)

Sources: results/push/analysis/{gap_population.json, gap_members.csv, rescreen_tl2.csv,
hardness.json, embedding_residual.csv}, results/push/stack/tg1/summary.json.

| # | obstacle (evidence) | known method | status |
|---|---|---|---|
| O1 | Population shift: test 99 % cash, 87 % with bureau_balance, shorter terms; train 90 % / 30 %. Selection optimised off-population rows (st7 0.8005 on TL2 vs 0.8069 rest; ll gain only off-population) | target-population validation; re-screen on TL2; importance weighting / domain-targeted training at level 1; domain fine-tuning (pretrain on all rows, adapt on target-like rows = transfer / few-shot adaptation of the GBDT) | TL2 lens adopted; level-2 retargeting null (tg1); C1 (aff) queued; domain fine-tuning to build |
| O2 | Weaker application signal in the test-like population (EXT_SOURCE_2 single-feature AUROC 0.636 vs 0.665; EXT_SOURCE_1 0.655 vs 0.671) while default rates match (8.2 % vs 8.0 %); its extra information is credit history, the data least represented in train | behavioural roll-rate / hazard scoring on monthly statuses (industry behaviour scores); history-specific models | haz +0.0026 on fold-1 TL2 (p = 0.041): C2 confirmation (10 h) |
| O3 | Hidden defaulters: 3,030 defaulters (12 %) in the safer half look like safe applicants on every feature; 80 % of discordant pairs are between score deciles; within-decile AUROC 0.51-0.56 | confidence routing / cascades / mixture of experts only help if the second stage has new information | tested: score-band gating -0.00015, disagreement gating -0.00005, GBDT meta-learner -0.00046 (p < 0.001): level 2 saturated |
| O4 | Representation ("embedding"): no member's residual (part not used by st7) separates hidden from safe applicants (residual AUROC 0.47-0.53; best TabM 0.529, SEQ-MIL 0.494) | pretrained / self-supervised history encoders; learned retrieval metric (TabR-style) for the few-shot member | untested; expected small given 11 representations agree |
| O5 | Linked-applicant labels: strong only for gaps < 180 days (default rate 0.283 vs 0.071 given the earlier label; 0.58 % of test), not deployable; weak beyond (180-365 d: 0.127 vs 0.112) | entity resolution + label propagation (linky exists) | Kaggle-only; needs a user decision |
| O6 | OOF = single model, Kaggle test = 5-fold average: unstable members under-rated in OOF (MLP/DAE +0.01 on Kaggle), seed-bag OOF gains mostly do not transfer, stacker weights attenuated for noisy members | equal-bag comparisons; regression calibration / SIMEX for errors-in-variables in the stacker; more seeds for unstable members | to build (cheap) |
| O7 | Measurement: private LB ~39k rows cannot resolve < ~0.001; many screens (forking paths) | pre-registered TL2 lens with DeLong; generate-on-fold-1 / confirm-on-folds-2-5 | in place |
| O8 | Ceiling: 0.81 is +0.0043 above the 2018 winner (0.80570); our test-like OOF is ~0.800 | only new information moves it (O2, O5, O1 adaptation) | realistic target: top-10 (>= 0.80354) |

### Next round, pre-registered (2026-12-23, user: "do the kaggle-only linkage track, build domain fine-tuning")

- Rounding the predictions cannot raise AUROC (ranks only; ties lose): st7 OOF 0.80500 unrounded,
  0.80498 at 3 decimals, 0.80437 at 2 decimals, 0.80344 in 20 rank bins (TL2 0.80053 / 0.80051 /
  0.79976 / 0.79900). Rounding the INPUTS is tested as coarser LightGBM binning: fold-1 screen
  s_y_bin63 (max_bin 63, else as s_y_ll2) vs s_y_ll2 on TL2 (hypothesis generation: five-fold only if
  delta >= +0.0008 and p < 0.05).
- D1 domain fine-tuning (scripts/push/run_domain_ft.py, tag f5_dft, inputs as f5_v3): keep if its
  TL2 AUROC over all five folds beats f5_v3's (same seed) with paired DeLong p < 0.05.
- Kaggle-only linkage track (prefix ko_, never the deployable final model): ko_f5_link = f5_v3 inputs +
  linky (partner labels from outer-train rows only); stack ko_st_link = final deployable stack members +
  ko_f5_link. Reported with pooled, TL2 and linked-row AUROC; Kaggle descriptive; the deployable final
  model stays st7 / st8.
- st8 candidates: f5_v3aff (if C1 keeps aff), f5_dft (if D1 keeps it), f5m_ricl, f5m_proto; st8 vs st7
  on TL2, p < 0.05 (rule above). C2 (haz) builds overnight after everything else.

### External data and feature-engineering probe (2026-12-23, user: "any direction of finding external data? or feature engineering?")

`scripts/push/probe_residual.py` -> `results/push/analysis/probe_residual.json` (diagnostic, hypothesis
generation). Each family enters a level-2 logistic regression next to logit(st7 OOF), cross-fitted over
the five outer folds, vs the same LR on logit(st7) alone (paired DeLong; reference AUROC pooled 0.80493,
TL2 0.80045; TL2 = 91,849 rows, 7,497 defaults).

| family | pooled delta [95% CI], p | TL2 delta [95% CI], p |
|---|---|---|
| ext_te: nested OOF residual target encoding (y - p_st7) of occupation, organisation, region id (REGION_POPULATION_RELATIVE), region rating and 3 crosses | -0.00013 [-0.00022, -0.00005], 0.0027 | -0.00020 [-0.00036, -0.00004], 0.016 |
| ext_ty: same keys, plain target encoding | -0.00005 [-0.00010, -0.00000], 0.035 | -0.00006 [-0.00015, +0.00003], 0.20 |
| peer: label-free peer-relative income / credit / annuity / term / EXT_SOURCE_2-3 (6 peer groups, medians from outer-train rows) | -0.00003 [-0.00017, +0.00011], 0.66 | +0.00013 [-0.00013, +0.00039], 0.32 |
| round: amount roundness (cents, trailing zeros, multiples of 4,500 / 22,500, credit above goods price) | -0.00005 [-0.00014, +0.00003], 0.23 | +0.00001 [-0.00013, +0.00014], 0.93 |
| all four | -0.00020 [-0.00040, +0.00000], 0.053 | -0.00008 [-0.00046, +0.00029], 0.65 |

Reading: the data are anonymised, so an external table can only be joined on keys that are already model
inputs and is therefore a function f(key). The per-key mean residual of st7 is the best such f for
correcting st7, and it adds nothing (slightly negative: noise). Together with the earlier external
ablation (rebuilt minus internal +0.00005, p = 0.86), external data keyed on these columns is closed.
Peer-relative and roundness features carry no main-effect information st7 lacks. Limit: a linear level-2
probe cannot see interactions a GBDT might build from these columns; not screened at level 1 because
the probe is null and the queue is busy (a fold-1 screen would be the next step if wanted).

Pre-registered (2026-12-23, user: "yes queue the screen"; written before the run): block `fe`
(`scripts/push/build_fe.py`, 54 label-free columns = the probe's peer and round families; peer medians
from each fold's fit rows; missing values kept as NaN) is screened at level 1 on fold 1:
s_y_fe = s_y_ll2 inputs + fe (LR 0.05, seed 42) vs a same-day rerun of the reference, s_y_ll2r (same
cache as s_y_fe; it also checks that the rebuilt cache reproduces s_y_ll2, which the bin63 screen
assumes). Continue to five-fold only if the fold-1 TL2 delta is >= +0.0008 with p < 0.05; then
f5_v3fe = f5_v3 inputs + fe (LR 0.02) is kept only if its TL2 AUROC on folds 2-5 beats f5_v3 with
p < 0.05. Queue10 starts after queue9 ends (after C2).

C1 result (results/push/analysis/C1_aff_folds2-5.json, results/push_cmp_C1_aff.txt): aff NOT kept.
f5_v3aff - f5_v3 on folds 2-5: TL2 +0.00013 [-0.00072, +0.00098], p = 0.761; pooled +0.00033, p = 0.135.
All five folds: TL2 +0.00015 (p = 0.694), pooled +0.00031 (p = 0.114); f5_v3aff pooled OOF 0.80396.
The fold-1 TL2 signal (+0.00305, p = 0.028) did not replicate on the confirmation folds.

Queue9 results so far (2026-12-23 evening):
- D1 domain fine-tuning NOT kept (results/push/analysis/D1_dft.json): f5_dft - f5_v3 over five folds,
  TL2 +0.00011 [-0.00001, +0.00023], p = 0.0615; pooled +0.00003, p = 0.051; non-TL2 rows unchanged by
  construction. Stage B (continued boosting on cash & bureau_balance rows) added 0 / 2 / 131 / 149 / 0
  trees in folds 1-5: stage A already sits at its inner-holdout optimum on the target rows.
- Kaggle-only linkage member ko_f5_link (results/push/analysis/KO_link.json): pooled +0.00098 [+0.00053,
  +0.00143], p = 1.8e-5, but TL2 +0.00006 (p = 0.87); the gain is on non-TL2 rows (+0.00137, p = 6.9e-7).
  Not deployable (partner labels can postdate the application).
- Input rounding (bin63, results/push/analysis/bin63_fold1.json): s_y_bin63 - s_y_ll2 fold 1, TL2
  -0.00150 [-0.00394, +0.00094], p = 0.23; pooled -0.00059: not continued (rule: >= +0.0008, p < 0.05).
- ricl (TabICL retrieval member): fold 1 AUROC 0.76450 (inner diagnostic 0.75152), about 80 min per fold.
- Kaggle (descriptive; tables/kaggle_submissions.csv): f5_dft 0.80178 / 0.80051, f5_v3aff 0.80185 / 0.80036,
  ko_f5_link 0.80358 / 0.80282 (Kaggle-only), tg1 0.80320 / 0.80224 (public / private; f5_v3 0.80166 /
  0.80030). kaggle_watch fix: the CLI's "outdated version" warning on stdout broke the CSV header, so
  scored submissions looked unscored and were re-uploaded on the next pass (identical duplicates: f5_dft
  60326215, f5_v3aff 60326689, tg1 60327583; earliest refs recorded). The watcher now skips lines before
  the header and adopts an already-scored submission with the same file name and description.

### O6: errors-in-variables (EIV) correction of the stacker, pre-registered (2026-12-23, before any run)

Problem: st7's c_lr is fitted on OOF member logits that each come from ONE fold model, but applied to
Kaggle test logits averaged over 5 fold models (less noise). Weights fitted on noisy inputs are
attenuated for the noisiest members (MLP, DAE, TabM), so they are not optimal for averaged inputs.
Method (regression calibration, Rosner et al. 1989; `scripts/push/stack_eiv.py`): with Sigma_Z the
covariance of the fitting inputs and Sigma the covariance of their model noise, weights for inputs whose
noise is r * Sigma are beta_r = (Sigma_Z - (1 - r) Sigma)^-1 Sigma_Z beta_fit (intercept re-centred).
- Proxy test on OOF (decides whether the correction is validated): for the four 3-seed members use seed
  42 alone as the fitting inputs and the 3-seed means as the application inputs (r = 1/3 for their seed
  noise, Sigma from the per-row seed spread, label-free); other members unchanged. Cross-fitted over
  the 5 outer folds: EIV-corrected vs uncorrected weights, both fitted on single-seed inputs and
  scored on the 3-seed inputs. Validated if EIV beats uncorrected on pooled AUROC with paired DeLong
  p < 0.05 (TL2 reported); the weights fitted directly on 3-seed inputs (st7) are the ceiling.
- Test-time variant eiv1 (Kaggle, descriptive): st7 members and inputs; Sigma = fold-model noise
  covariance estimated from the spread of the 5 fold models' predictions on the Kaggle test rows
  (label-free, as the test-likeness weights of sh1 / sh2), r = 1/5. Submitted as a descriptive Kaggle
  entry; st7 stays the deployable final model (OOF cannot score test-time noise levels).

O6 EIV result (results/push/stack/eiv1/summary.json): NOT validated.
- Proxy (single-seed fit -> 3-seed application, r = 1/3; seed-noise SD of the logits: LightGBM 0.108,
  XGBoost 0.199, CatBoost 0.144, TabM 0.367): uncorrected 0.80490, EIV 0.80485, ceiling (fit on 3-seed
  inputs) 0.80500. EIV - uncorrected -0.00005 [-0.00018, +0.00008], p = 0.44 (TL2 +0.00001, p = 0.96);
  ceiling - uncorrected only +0.00010 (p = 0.076). Less noisy inputs already help with the
  uncorrected weights (0.80457 on single-seed inputs -> 0.80490 on 3-seed inputs); reweighting adds
  nothing. Sanity: on the single-seed inputs it was fitted for, EIV is worse (-0.00075, p = 1.8e-14),
  as it should be.
- Test-time variant eiv1 (fold-model noise SD on test rows: DAE 0.664, MLP 0.523, linear 0.306, others
  0.16-0.22): the correction is ill-conditioned for these highly correlated members (min eigenvalue
  0.0023): weights swing and change sign (LightGBM-lpd +0.126 -> -0.174, CatBoost +0.077 -> -0.100;
  f5_v3 +0.258 -> +0.522; MLP +0.044 -> +0.110). Test-prediction Spearman vs c_lr 0.9991. OOF of the
  submitted weights on single-model inputs 0.80354 (vs c_lr 0.80500; expected to be lower on noisier
  inputs). Kaggle (descriptive): public 0.80304, private 0.80221 (st7 0.80330 / 0.80217).
Conclusion for O6: the OOF / test noise mismatch is real but small at level 2 (<= +0.0001 in the proxy).

### Error-driven feature discovery (EDFD), pre-registered (2026-12-23, user: "we keep trying the same tools; anything new?")

Different in kind from every block so far: candidates are not proposed from domain ideas; they are found
from the final model's errors. Matched case-control design (epidemiology): cases = hidden defaulters
(y = 1 with st7 OOF score below the median) in folds 2-5; 2 controls each = non-defaulters of the same
fold, contract type and bureau_balance flag with the nearest st7 logit (caliper 0.05, without
replacement). Under the null "statistic s adds nothing to st7", matched cases and controls have the same
distribution of s. Tested: Pool A = the 1,531 existing s_y_ll2 inputs (design check) and Pool B = a
grammar of new raw-table statistics (installment lateness / partial payment / early payment, POS and
card DPD, utilisation, ATM share, bureau_balance status, bureau and previous-application activity, each
over recency windows, plus recent-minus-older trends and missingness). Test per statistic: rank-normal
scores, paired difference case - mean(controls), OLS intercept adjusted for the residual st7-logit
imbalance; Benjamini-Hochberg q < 0.05 within each pool. Novel = max |Spearman| with any Pool A input
< 0.9 on the matched sample.
Decision: if novel Pool B hits exist, they form block `edfd` (label-free, all applicants) screened on
fold 1 (labels unused by the discovery): s_y_edfd = s_y_ll2 inputs + edfd vs s_y_ll2r, five-fold only if
TL2 delta >= +0.0008 with p < 0.05, then folds 2-5 confirmation vs f5_v3 (p < 0.05). If there are no
novel hits, that is reported as evidence for the information ceiling.
Caveat: st7's OOF scores of folds 2-5 come from models that saw fold-1 labels (second-order dependence).

EDFD result, pre-registered case definition (results/push/analysis/edfd_discovery.{json,csv},
`scripts/push/edfd.py`): 2,417 hidden defaulters in folds 2-5, 2,411 matched with 2 controls each (mean
|st7 logit difference| 0.0001; 652 cases on TL2 rows). Pool A (1,531 existing inputs, 2,348 tests incl.
missingness): 0 at q < 0.05 (smallest p 0.00086, q 0.71). Pool B (467 new raw statistics, 928 tests):
0 at q < 0.05 (smallest p 0.0046, q 0.91), so no block `edfd` is built and there is no fold-1 screen.
Share of p < 0.05: 2.8 % (A), 1.7 % (B), below the 5 % expected under the null. Added after the
single-statistic tests (not pre-registered, reported as a check): multivariate case-vs-control
discrimination with folds grouped by matched set: LightGBM on pool A 0.4958, pool B 0.4899, A + B
0.4943; logistic regression on pool B 0.4954 (AUROC; 0.5 = chance). With 2,411 matched sets the design
detects single-statistic shifts of about 0.1 SD. Hidden defaulters are indistinguishable from
score-matched non-defaulters on every existing and new statistic, one at a time and combined.

Queue reorder (2026-12-23 22:20): queue9 (after its running f5m_ricl five-fold) and queue10 were
replaced by `results/push/queue11.sh`, with the same steps and rules, reordered so the learning-curve
ceiling test (`scripts/push/learning_curve.py`) and the fe screen run before the ~10 h C2 build.
Extension (not pre-registered, more power; results/push/analysis/edfd_discovery_all.{json,csv}): cases =
all 19,860 defaulters of folds 2-5, 18,397 matched with 2 controls (mean |logit difference| 0.0012; 5,604
on TL2 rows). Pool A 0/2,348 and pool B 0/932 tests at q < 0.05 (smallest pool-B p 0.001, q 0.94); share
of p < 0.05: 2.9 % (A), 2.0 % (B). Multivariate case-vs-control AUROC: LightGBM pool A 0.4955, pool B
0.5047, A + B 0.4977; logistic pool B 0.5000. Detectable single-statistic shift about 0.035 SD. Anywhere
on the score range, at equal st7 score, defaulters and non-defaulters do not differ on any existing or
new statistic: the deployable signal in these tables is exhausted at st7's level.

### Person-matching model, Kaggle-only track (pre-registered 2026-12-24 00:30, before the full build; user: "yes build the person-matching model for kaggle")

Pilots (labelled pilot, scratchpad only; all-application previous_application contracts matched to
application rows by gender, AMT_CREDIT and age in days at the decision): real direct links appear only at
shift 0 (about 9,400 above the shift-null rate); the old exact key (age at ID issue, age at registration)
recovers 8,591 of about 9,480 of them (91 %): 639 agree on the ID duration only, 226 on the registration
duration only. Shared previous applications (same amounts, weekday, hour, at the same age in days) link
about 10,100 same-person pairs vs a shifted null (29,445 at >= 1 shared vs about 19,350; 8,359 at >= 2 vs
about 115), about 1,100 of them without exact key agreement; shared bureau credits add a few hundred.
Reverse direction left out: earlier rows with a later application default at 2.6 % (8.1 % overall), but
only 53 test rows are such earlier rows, so later-partner features would raise OOF with no Kaggle
counterpart; the repayment of the earlier loan seen in the later row's installments is weak (AUROC
0.55-0.58 for the earlier row's TARGET).

Method (`src/person_match.py`, `scripts/push/build_pm.py`; tests `tests/test_person_match.py`):
Fellegi-Sunter record linkage over four channels (key, direct contract, shared previous applications,
shared bureau credits) plus comparison-only fields (age at employment start and at last phone change,
lag bucket, education, family status, children, occupation, region, EXT_SOURCE_1, income). Candidate
blocking: key groups (gender + one duration) of at most 60 rows, larger groups need a second duration to
agree; any shared history fingerprint; any direct contract match. Non-match side: decoy copies with every
person-anchored duration moved by 2 and 3 days (same blocking, chance agreements only); match side by EM
(conditional independence); match share fixed by the decoy count. Target-decoy FDR by threshold reported.
Block `pm` (10 columns): weighted partner count, max posterior, lag to the nearest earlier partner,
same-day duplicates, and the posterior-weighted TARGET of earlier / same-day partners (overall, nearest,
lag <= 180 d, > 180 d). Partner labels for fit / valid rows from the fold's outer-train rows only; for
test rows from all train rows (differs from linky, which used the fold's pool for test too; this affects
Kaggle predictions only, not OOF).

Rule (fixed now): ko_f5_pm = f5_v3 inputs (base v2 ll lpd ll2) + pm, LR 0.02, seed 42, five folds.
It replaces ko_f5_link as the Kaggle-only member if its five-fold pooled OOF AUROC beats ko_f5_link
with paired DeLong p < 0.05. Also reported: TL2, rest, AUROC on rows with a labelled earlier partner under
either matcher, and ko_f5_pm vs f5_v3. Kaggle-only stack ko_st_pm = final deployable members + ko_f5_pm.
Kaggle scores are descriptive. Never part of the deployable model (partner labels can postdate the
application).

Person-matching build result (results/push/pm/report.json, results/push/pm/diagnostic.json from
`scripts/push/pm_diagnostic.py`, results/push_build_pm.log; 2026-12-24 09:23):
4,751,138 real candidate pairs, 19,110,009 ordered decoy pairs (deltas 2 and 3 days; scaled 4,777,502).
The decoy COUNT cannot fix the match share (it over-counts chance agreements by about 0.6 %, more than
the ~0.2 % of candidates that are matches), so the match share is estimated by EM (pi = 0.002125;
converged: 4 and 400 iterations give the same accepted set, max posterior difference 2e-7). Accepted
(posterior >= 0.5): 10,096 pairs, target-decoy expected false matches 0.8 (FDR about 0.01 %); 9,199 agree on
the old exact key, 640 on the ID duration only, 230 on the registration duration only, 27 on neither; accepted
lags 0-332 days. Of the old exact-key pairs with lag <= 365 d (10,368), 1,169 are rejected: the decoy expects
824 chance pairs with exact key agreement and lag <= 365 d, and in fold-1 outer-train the rejected pairs show
no label link (default rate 0.107 if the partner defaulted vs 0.105 if not, lag 1-180 d), while accepted
old-key pairs do (0.877 vs 0.058, lag 1-180 d; 0.778 vs 0.023 same day). All 3,916 old-key pairs beyond 365 d
are rejected (0.126 vs 0.079: mostly chance). Match profile (m): exact ID duration 0.974, exact registration
duration 0.934, >= 2 shared previous applications 0.816, strong direct contract 0.932. Coverage: 4,074 test
rows have an earlier partner (4,066 labelled; linky ~3.0k with its fold pools); fit / valid rows with a
labelled partner ~4,100-4,200 / ~990-1,080 per fold (linky ~4.4k / ~1.1k, which included the chance pairs);
only 9 test rows have a later partner (not used). Fixed during the build (before any model run): a raw-hour
comparison bug in the direct channel (application hours were factor codes); rebuild changed the accepted
set by one pair. queue12 skipped ko_f5_pm (block not ready within its 4 h wait); queue13 runs it after C2.

queue12 results (2026-12-24 night; results/push_queue12.log):
- f5m_ricl (TabICL retrieval member) five-fold OOF 0.76445 (f5_v3 - 0.03920, p ~ 0; TL2 -0.04144); f5m_proto
  0.79060 (-0.01305; TL2 -0.01096). st8 = st7 members + both: OOF 0.80500; st8 - st7 TL2 -0.00007
  [-0.00023, +0.00009], p = 0.384, pooled -0.00001 (p = 0.847): **st7 stays the deployable final model**.
- Kaggle (descriptive): f5m_proto 0.79599 / 0.79318, f5m_ricl 0.76780 / 0.77142, st8 0.80361 / 0.80225,
  Kaggle-only stack ko_st_link (st7 members + ko_f5_link; OOF 0.80582) **0.80463 / 0.80421** (public / private).
- Determinism: s_y_ll2r reproduces s_y_ll2 exactly (max |diff| 0), so the bin63 comparison stands.
- fe screen (peer + roundness block, fold 1): s_y_fe - s_y_ll2r TL2 -0.00072 [-0.00319, +0.00175], p = 0.568;
  pooled -0.00029 (p = 0.668): rule not met, not continued.
- Ceiling test (results/push/analysis/learning_curve.json; fold 1, s_y_ll2 inputs, LR 0.05): AUROC at 1/16,
  1/8, 1/4, 1/2, 3/4, all fit rows = 0.77860, 0.78398, 0.79094, 0.79751, 0.79930, 0.80227 (TL2 0.77096,
  0.77529, 0.78269, 0.79061, 0.79164, 0.79611). The curve has not flattened (half -> all rows: +0.00476
  pooled, +0.00550 TL2); the power-law asymptote is not identified (a = 0.926, se 0.208; TL2 se 0.917).
  Extrapolations (unreliable beyond the data): 2x rows 0.80759 pooled / 0.80130 TL2. Together with the
  EDFD null, the binding constraint is the number of labelled applicants, not missing features.
- C2 haz build folds 2-5 running (about 1 h 45 min per fold).

### Full-data refit of st7, pre-registered 2026-12-24 (user: "yes pre-register the full-data refit for st7"; written before any run)

Motivation (results/push/analysis/learning_curve.json): fold-1 AUROC still rises with training rows (half ->
all fit rows +0.00476 pooled, +0.00550 TL2). Today every member's Kaggle prediction is the average of the 5
outer-fold models, each trained on 80 % of the labelled rows; refitting on all rows uses the other 20 %.
Model definition (inputs, learners, hyperparameters, U1 protocol, stacker weights) does not change, only
the rows used to fit the members for the test prediction.

Phase 1, proxy test (decides; `scripts/push/refit_proxy.py`): the Kaggle-time choice is simulated inside
each outer fold k = 1..5 on f5_v3 inputs (base v2 ll lpd ll2, cached fold-k matrices, LR 0.02, U1
protocol), scored on fold k's outer-valid rows:
- A (current practice): mean probability of 5 models, each fitted on 4/5 of fold k's fit rows (stratified
  inner 5-fold split, random_state 0), seed 42.
- B: one model on all fit rows, seed 42 (= the existing f5_v3 fold model).
- C: mean of 3 models on all fit rows, seeds 42, 1, 2.
Primary: C - A on TL2 rows pooled over folds 1-5, paired DeLong. Rule: Phase 2 runs only if C - A > 0 with
p < 0.05. Reported: C - A pooled, B - A (TL2, pooled), C - B. Caveat: A reproduces the training-row diversity
of the 5-fold average, not the per-fold feature preprocessing diversity.

Phase 2 (only if the rule is met): full-data blocks (base FoldFeatures, ll, lpd, ll2 fitted with all
train labels, cross-fitted for train rows exactly as within a fold; v2 is label-free) and full-data refits,
seeds 42, 1, 2, of the tree and linear members of st7 (f5_v3, f5_v2lllpd_lr02, f5m_xgb, f5m_cat, f5m_lin,
f5v_hist, f5v_noext). The neural members (f5m_dae, f5m_tabm, f5m_mlp, nn) keep their 5-fold-average test
inputs (fold-noise on test is largest for them, O6 analysis). Test input of a refitted member = logit of
the mean probability of its 3 full-data seeds; st7's c_lr weights unchanged. Submission st7f is then the
deployable final test-time procedure; its Kaggle score is descriptive only. The Kaggle-only stack gets the
same treatment afterwards (descriptive).
Implementation (written before the Phase 1 result; code-path smoke checks only, no evidence):
`scripts/push/refit_proxy.py` (Phase 1); Phase 2 = `scripts/push/build_full.py` (pseudo-fold 6: all
labelled rows as the fit part, same library calls and cross-fitting as each per-fold builder, seed 48;
written as fold6_* next to the per-fold files, which every consumer ignores since they iterate folds
1-5; rows aligned by saved SK_ID_CURR arrays), `scripts/push/run_full.py` (each member's own five-fold
configuration read from its info.json; feature counts in smoke equal the five-fold runs: 1531 / 1519 /
1519 / 1519 / 1519 / 1461 / 785), `scripts/push/stack_full.py` (st7's c_lr refitted exactly as
stack_multi; reproduces submission_st7.csv to max |diff| 1.7e-16 before any replacement). Queues:
queue14 runs Phase 1 after queue13; queue15 runs Phase 2 after queue14 only if refit_proxy.json says
"Phase 2 runs".

### Hierarchical / correlation clustering: what was tried (2026-12-24, user question)

Already done at Checkpoint C (E2 encoder-only matrix, 696 columns, baseline LightGBM; audit/checkpoint_c.md):
- C1 feature correlation clustering (KwikCluster pivot vs agglomerative complete / average linkage on
  1 - |Spearman|, tau 0.7 / 0.8 / 0.9): 272 clusters at tau 0.8 (seed ARI 0.94). One-representative-per-
  cluster models all below the full model (0.78512), from -0.00049 (hier. complete tau 0.9, p 0.083) to
  -0.00225 (pivot tau 0.7, p 1.5e-10); the other 8 sets significant (results/findings/c1_full_pooled/
  pooled_delong.csv). Grouped permutation: the EXT_SOURCE cluster drop is several times its best member's.
- C2 defaulter archetypes: kNN-graph Louvain (19 archetypes) plus correlation clustering of defaulters at
  tau 0.5 (134 clusters, ARI vs Louvain 0.21; results/findings/c2_defaulter_archetypes_full/summary.json).
  Descriptive only (where recall is lost), no model change.

New pilots today (both labelled pilot; neither changes st7):
- Person-level entity clustering (`scripts/push/pm_transitive.py` -> results/push/pm/transitive.json): the
  10,096 accepted person-match pairs form 9,783 components (9,630 pairs, 152 triples, 1 of size 5) and the
  components imply exactly 10,096 pairs, i.e. the match graph is already transitively closed. 0 transitive-
  only pairs, 0 low-posterior pairs inside a component, 0 test and 0 train rows gain an earlier labelled
  member through clustering. Correlation clustering of persons would add nothing to the pm block.
- Stack-level hierarchical clustering of st7's 11 members (`scripts/push/stack_hier.py` ->
  results/push/analysis/stack_hier.json; cross-fitted over the 5 outer folds exactly like stack_multi;
  rule stated in the script: replace c_lr only if TL2 delta > 0, p < 0.05, pooled delta >= 0). c_lr
  reproduces st7 (0.80500 pooled, 0.80053 TL2). Cluster-mean-then-LR at dendrogram cuts 0.02 / 0.05 /
  0.10 / 0.20: TL2 -0.00008 (p 0.12) / -0.00016 (p 0.096) / -0.00040 (p 0.025) / -0.00093 (p 0.0009);
  Hierarchical Risk Parity weights on member errors -0.00338 (p 6e-11); minimum-variance weights -0.00002
  (p 0.75); equal-weight -0.00203. No arm passes; the flat c_lr is not hurt by member collinearity (the
  four GBDT members merge below distance 0.02, 300k rows for 11 coefficients).
Not tried: adding cluster-aggregate features (per-cluster mean / first PC of correlated f5_v3 columns) to
the GBDT. Prior is low (C1: the extra correlated columns are worth a little, not noise; EDFD found no
signal for hidden defaulters in existing raw statistics), so it is not queued unless asked.

### Pre-registration: correlation-cluster feature screen, block cf (2026-12-24, before any cf result)

User asked to queue it. Block `cf` (`scripts/push/build_cf.py`, label-free, fit rows only): f5_v3 inputs
(base v2 ll lpd ll2, 1531 columns) -> Spearman on 40,000 seeded fit rows -> average-linkage dendrogram on
1 - |rho| cut at tau 0.7 -> for every cluster of >= 2 columns (capped at 40 members nearest the medoid):
mean and SD of the sign-aligned fit-row ECDF ranks of its members. These are ADDED to all original
columns (C1 tested pruning, which cost AUROC). One arm only (mean + SD, tau 0.7), no tuning.
Smoke (5,000 rows, code path only): 212 clusters -> 424 columns; groups are e.g. the EXT_SOURCE_k
variants, missing-indicator families, credit-card balance sums.
Screen (queue16, after queue15): s_y_cf = blocks base v2 ll lpd ll2 cf, fold 1, LR 0.05, seed 42, vs the
existing reference s_y_ll2r (same blocks without cf, same settings; reproduces s_y_ll2 exactly).
Rule (same as the fe screen): continue only if fold-1 TL2 delta >= +0.0008 with p < 0.05; then build folds
2-5, five-fold f5_v3cf (LR 0.02, seed 42, test) and keep cf only if f5_v3cf - f5_v3 on folds 2-5 TL2 > 0
with p < 0.05. A kept cf would enter a stack comparison vs st7 under the st8 rule; Kaggle descriptive only.
Also reported: cf share of fold-1 LightGBM gain and top cf columns (results/push_cf_importance.txt).

### Results 2026-12-24 afternoon: C2 (haz) and the person-matching member

C2 haz (results/push_queue12.log, lens_compare f5_v3haz vs f5_v3, folds 2-5, seed 42): TL2 -0.00078
[-0.00165, +0.00008], p 0.0745 (0.79894 vs 0.79973); pooled -0.00001, p 0.96; rest +0.00032, p 0.21.
Rule (TL2 > 0, p < 0.05): haz NOT kept. Kaggle f5_v3haz (descriptive): 0.80226 public / 0.80038 private.

Person matching (results/push_queue13.log): ko_f5_pm OOF 0.80482 vs ko_f5_link 0.80463, pooled +0.00019
[-0.00018, +0.00056], p 0.316; TL2 +0.00048, p 0.195. Rule (pooled p < 0.05): ko_f5_link stays the
Kaggle-only member. On linked rows the new matcher is better: rows linked by either matcher (n 5,740)
+0.00403 [+0.00087, +0.00718], p 0.012; rows linked only by pm (n 369) +0.02082, p 0.023; unlinked rows
+0.00009, p 0.62. Linked rows are 1.9 % of OOF rows but 8.6 % of Kaggle test rows (pm 8.35 %, linky 6.22 %),
so the pooled OOF test has little power for the part that matters on Kaggle. ko_f5_pm vs f5_v3: pooled
+0.00117, p 5.6e-07. Stack ko_st_pm (st7 members + ko_f5_pm) c_lr OOF 0.80598 (ko_st_link 0.80582; not
tested). Kaggle (descriptive): ko_f5_pm 0.80220 / 0.80249, ko_st_pm 0.80387 / 0.80411; ko_f5_link 0.80358 /
0.80282 and ko_st_link 0.80463 / 0.80421 remain the best Kaggle-only scores.

### Result 2026-12-24: full-data refit Phase 1 (proxy test)

Source: results/push_refit_proxy.log, results/push/analysis/refit_proxy.json. Paired DeLong over folds 1-5 on
f5_v3 inputs, 307,511 OOF rows, 91,849 of them TL2.

| Comparison | TL2 | Pooled |
|---|---|---|
| C - A (primary) | +0.00022 [-0.00022, +0.00065], p 0.325 (0.79962 vs 0.79940) | +0.00037 [+0.00014, +0.00059], p 0.0014 |
| B - A | -0.00045 [-0.00105, +0.00015], p 0.144 | -0.00042 [-0.00073, -0.00011], p 0.0071 |
| C - B | +0.00066 [+0.00023, +0.00110], p 0.0030 | +0.00079 [+0.00056, +0.00101], p 5.4e-12 |

Rule (C - A on TL2 > 0 with p < 0.05) not met: **Phase 2 does not run.** st7's test-time procedure stays the
average of the 5 outer-fold models.

What the three numbers say:
- One full-data model (B) scores below the 5-model average (A), significantly on pooled rows.
- Three full-data seeds (C) beat one seed (B) on both lenses.
- So averaging matters more than the extra 20 % of rows: one full-data model loses to the 5-model average,
  and three full-data seeds only match it on TL2. Only the pooled C - A gain is significant; it is
  reported, not used.

queue15 (Phase 2) exits at its rule check when it is re-chained after R1 (`results/push/queue_r1.sh`).

### Result 2026-12-25: cf screen (hierarchical correlation clusters)

Source: results/push_queue16.log, results/push_cf_importance.txt, results/push/runs/s_y_cf/info.json,
results/push/cf/fold1_clusters.json. Fold 1: 1,531 inputs (1,388 non-constant) grouped into 214 clusters of
two or more columns (1,146 members; size median 3, max 40), giving 428 cf columns (a mean and an SD per
cluster). s_y_cf (blocks base v2 ll lpd ll2 cf, fold 1, LR 0.05, seed 42) vs the reference s_y_ll2r:

| Lens | Δ [95 % CI], p | AUROC |
|---|---|---|
| Pooled | -0.00104 [-0.00236, +0.00028], p 0.124 | 0.80123 vs 0.80227 |
| TL2 | -0.00259 [-0.00519, +0.00001], p 0.0512 | 0.79352 vs 0.79611 |
| Rest | -0.00038 [-0.00190, +0.00115], p 0.628 | 0.80451 vs 0.80488 |

Rule (fold-1 TL2 >= +0.0008 with p < 0.05) not met: **cf is not kept**; folds 2-5 and f5_v3cf were not built.
The cf columns took 23.8 % of the fold-1 gain (21 of the top 100 columns) without improving AUROC on any lens.
