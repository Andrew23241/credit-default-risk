# H3: gains vs training size

All numbers copied from the files in column `path`. Hollow/flagged rows have different trees/folds from the full-data run, so their deltas mix sample size with model capacity.

## Ablation delta_AUROC by training rows

| method | 12300 | 49202 | 246009 |
|---|---|---|---|
| E1 | 0.01246 | nan | 0.01595 |
| E2 | -5.331e-05 | nan | 0.001151 |
| E3 | -0.002809 | -0.00151 | -0.0003583 |
| E4 | -0.00131 | -0.0004864 | -0.0001905 |
| E5 | -0.001376 | nan | -3.582e-05 |
| E6 | -0.001101 | nan | -0.0002269 |
| E7 | 0.003294 | nan | -0.0001181 |
| E8 | 0.006959 | nan | 0.001056 |
| E9 | -0.001352 | nan | 0.000149 |
| G1 | 0.008033 | 0.002722 | 0.0007318 |
| G2 | 0.001076 | 0.0007122 | -0.0003689 |
| G3 | 0.008545 | nan | 0.0002443 |

## Ablation run configs

| run_id | sample_frac | n_folds | n_estimators | prototype_fit_rows | train_rows | config_flag |
|---|---|---|---|---|---|---|
| 20261205T010136Z_ablation_e0_e9 | 0.05 | 5 | 24 | 2000 | 12300 | trees=24.0 vs [300.0] |
| 20261205T055615Z_ablation_e0_e9 | 0.2 | 1 | 300 | 2e+04 | 49202 | folds=1 vs [5] |
| 20261205T065127Z_ablation_e0_e9 | 1 | 5 | 300 | 2e+04 | 246009 |  |

## Pilot delta blocks (single fold, own baselines)

| method | run_id | description | train_rows | delta_AUROC | ci_low | ci_high | p |
|---|---|---|---|---|---|---|---|
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.es_model_valid.vs_baseline | 49152 | 0.005097 | -0.00112 | 0.01131 | 0.1081 |
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.refit_valid.vs_baseline | 49152 | 0.006381 | 0.0003003 | 0.01246 | 0.03971 |
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.refit_valid.vs_es_model | 49152 | 0.001283 | -0.001369 | 0.003936 | 0.343 |
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.es_model_valid.vs_baseline | 49152 | 0.007843 | 0.001822 | 0.01386 | 0.01067 |
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.refit_valid.vs_baseline | 49152 | 0.008909 | 0.003048 | 0.01477 | 0.00289 |
| U1 | 20261205T054649Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.refit_valid.vs_es_model | 49152 | 0.001067 | -0.001889 | 0.004022 | 0.4794 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.es_model_valid.vs_baseline | 49152 | 0.006105 | -8.356e-05 | 0.01229 | 0.05317 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.refit_valid.vs_baseline | 49152 | 0.007783 | 0.001785 | 0.01378 | 0.01099 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgA_nl32_cs0.3.refit_valid.vs_es_model | 49152 | 0.001677 | -0.001502 | 0.004857 | 0.3011 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.es_model_valid.vs_baseline | 49152 | 0.007848 | 0.001833 | 0.01386 | 0.01055 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.refit_valid.vs_baseline | 49152 | 0.008861 | 0.002997 | 0.01473 | 0.003062 |
| U1 | 20261205T055643Z_pilot_u1_tuned_lgbm | variants.cfgB_nl16_cs0.2.refit_valid.vs_es_model | 49152 | 0.001014 | -0.001955 | 0.003982 | 0.5033 |
| U3 | 20261205T054914Z_pilot_u3_knn_missing | results.+knn.delong_vs_baseline | 49152 | -0.003885 | -0.009682 | 0.001911 | 0.1889 |
| U3 | 20261205T054914Z_pilot_u3_knn_missing | results.+missing.delong_vs_baseline | 49152 | -0.0001907 | -0.004789 | 0.004408 | 0.9352 |
| U3 | 20261205T054914Z_pilot_u3_knn_missing | results.+both.delong_vs_baseline | 49152 | -0.005218 | -0.01127 | 0.0008349 | 0.0911 |
| U3 | 20261205T054914Z_pilot_u3_knn_missing | results.+both_vs_+knn | 49152 | -0.001333 | -0.005801 | 0.003135 | 0.5588 |
| U3 | 20261205T055823Z_pilot_u3_knn_missing | results.+knn.delong_vs_baseline | 49152 | -0.003885 | -0.009682 | 0.001911 | 0.1889 |
| U3 | 20261205T055823Z_pilot_u3_knn_missing | results.+missing.delong_vs_baseline | 49152 | -0.0001907 | -0.004789 | 0.004408 | 0.9352 |
| U3 | 20261205T055823Z_pilot_u3_knn_missing | results.+both.delong_vs_baseline | 49152 | -0.005218 | -0.01127 | 0.0008349 | 0.0911 |
| U3 | 20261205T055823Z_pilot_u3_knn_missing | results.+both_vs_+knn | 49152 | -0.001333 | -0.005801 | 0.003135 | 0.5588 |
| external | 20261205T060610Z_external_legacy_vs_rebuilt | pairs.R-I | 4920 | 0.000392 | -0.01746 | 0.01824 | 0.9657 |
| external | 20261205T060610Z_external_legacy_vs_rebuilt | pairs.Ro-I | 4920 | 0.006795 | -0.01276 | 0.02635 | 0.4958 |
| external | 20261205T060610Z_external_legacy_vs_rebuilt | pairs.L-I | 4920 | 0.001307 | -0.0203 | 0.02291 | 0.9056 |
| external | 20261205T060610Z_external_legacy_vs_rebuilt | pairs.R-L | 4920 | -0.0009147 | -0.01882 | 0.01699 | 0.9202 |
| external | 20261205T063145Z_external_legacy_vs_rebuilt | pairs.R-I | 49202 | -7.807e-05 | -0.002286 | 0.00213 | 0.9448 |
| external | 20261205T063145Z_external_legacy_vs_rebuilt | pairs.Ro-I | 49202 | 0.001585 | -0.0005978 | 0.003769 | 0.1547 |
| external | 20261205T063145Z_external_legacy_vs_rebuilt | pairs.L-I | 49202 | 0.0006376 | -0.001599 | 0.002874 | 0.5763 |
| external | 20261205T063145Z_external_legacy_vs_rebuilt | pairs.R-L | 49202 | -0.0007157 | -0.002908 | 0.001477 | 0.5223 |
