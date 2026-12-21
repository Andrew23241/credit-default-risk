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
