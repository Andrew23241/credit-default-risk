# H1: method gains vs seed noise (pilot, 20% sample, fold 1, 7 seeds)

## Seed statistics

| model | n_seeds | mean | sd | min | max |
|---|---|---|---|---|---|
| baseline_lgbm | 7 | 0.763797 | 0.00135038 | 0.761746 | 0.765072 |
| u1_tuned_lgbm | 7 | 0.772653 | 0.000902468 | 0.77085 | 0.773709 |

## Comparison

| seed_model | seed_sd | two_seed_sd | ablation_fold_sd_median | ablation_fold_sd_min | ablation_fold_sd_max | ablation_deltas_below_2sd | ablation_deltas_total | teammate_top10_gaps_below_2sd | teammate_top10_gaps_total |
|---|---|---|---|---|---|---|---|---|---|
| baseline_lgbm | 0.00135038 | 0.00270076 | 0.00410364 | 0.00358461 | 0.00448495 | 10 | 10 | 9 | 9 |
| u1_tuned_lgbm | 0.000902468 | 0.00180494 | 0.00410364 | 0.00358461 | 0.00448495 | 10 | 10 | 9 | 9 |

## Items

| item | compare_to | value | source | below_2sd_baseline_lgbm | below_2sd_u1_tuned_lgbm |
|---|---|---|---|---|---|
| E3 | E2 | -0.000358291 | ablation_delta | True | True |
| E4 | E3 | -0.000190471 | ablation_delta | True | True |
| E5 | E4 | -3.58249e-05 | ablation_delta | True | True |
| E6 | E5 | -0.000226865 | ablation_delta | True | True |
| E7 | E6 | -0.00011809 | ablation_delta | True | True |
| E8 | E7 | 0.00105626 | ablation_delta | True | True |
| E9 | E8 | 0.000149022 | ablation_delta | True | True |
| G1 | E3 | 0.000731786 | ablation_delta | True | True |
| G2 | E3 | -0.000368923 | ablation_delta | True | True |
| G3 | E3 | 0.000244298 | ablation_delta | True | True |
| LightGBM multi_rus | nan | 0.000137 | teammate_gap_to_best | True | True |
| Baseline ensemble LGBM weight 0.75 | nan | 0.000696 | teammate_gap_to_best | True | True |
| 50:50 gain>0 + multi_rus LGBM+XGB | nan | 0.000774 | teammate_gap_to_best | True | True |
| 50:50 LGBM+XGB (baseline) | nan | 0.000776 | teammate_gap_to_best | True | True |
| Baseline ensemble LGBM weight 0.50 | nan | 0.000776 | teammate_gap_to_best | True | True |
| 50:50 LGBM+XGB (gain0) | nan | 0.00087 | teammate_gap_to_best | True | True |
| 50:50 LGBM+XGB (multi_rus) | nan | 0.000877 | teammate_gap_to_best | True | True |
| 50:50 LGBM+XGB (class_weight) | nan | 0.001175 | teammate_gap_to_best | True | True |
| 50:50 gain>0 + class_weight LGBM+XGB | nan | 0.001263 | teammate_gap_to_best | True | True |

All 10 ablation deltas (E3..E9,G1..G3) and all 9 teammate top-10 gaps to best are smaller than 2x seed SD for both models.

Caveat: seed SD measured on a 20% sample, app+external features only, one fold; deltas and fold SDs come from full-data 5-fold runs. Summary regenerated from CSVs after tabulate ImportError.