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

## Results

(added as runs finish)
