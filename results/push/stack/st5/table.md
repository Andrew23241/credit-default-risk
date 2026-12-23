# stack_multi `st5`

members: f5_v2lllpd_lr02, f5m_xgb, f5m_cat, f5m_lin, f5v_hist, f5v_noext, f5m_dae, f5m_tabm, f5m_mlp, nn; common folds [1, 2, 3, 4, 5]; rows 307511 (pos 24825); best single member **f5_v2lllpd_lr02**

| combiner | pooled AUROC (cross-fit) | Δ vs best member | p | Δ vs U1 | p | AUROC top-quintile test-like |
|---|---|---|---|---|---|---|
| a_best_single | 0.80368 | +0.00000 | 1 | +0.01312 | 6.1e-116 | 0.81220 |
| b_rank_avg | 0.80017 | -0.00351 | 3.83e-25 | +0.00961 | 5.84e-45 | 0.81052 |
| c_lr (chosen) | 0.80442 | +0.00074 | 1.77e-05 | +0.01386 | 7.09e-134 | 0.81315 |
| d_nonneg | 0.80418 | +0.00050 | 0.00148 | +0.01362 | 3.65e-124 | 0.81299 |
| e_seg_lr | 0.80402 | +0.00034 | 0.105 | +0.01345 | 9.45e-121 | 0.81241 |

best member pooled AUROC 0.80368; U1 same rows 0.790563166677329

chosen: **c_lr** (c_lr beats best single member: delta +0.00074, p 1.77e-05)

member Spearman (OOF logits):

| | f5_v2lllpd_lr02 | f5m_xgb | f5m_cat | f5m_lin | f5v_hist | f5v_noext | f5m_dae | f5m_tabm | f5m_mlp | nn |
|---|---|---|---|---|---|---|---|---|---|---|
| f5_v2lllpd_lr02 | 1.0000 | 0.9916 | 0.9814 | 0.9269 | 0.7672 | 0.9019 | 0.8960 | 0.9528 | 0.8895 | 0.7180 |
| f5m_xgb | 0.9916 | 1.0000 | 0.9748 | 0.9206 | 0.7622 | 0.8967 | 0.8929 | 0.9495 | 0.8860 | 0.7131 |
| f5m_cat | 0.9814 | 0.9748 | 1.0000 | 0.9209 | 0.7525 | 0.8898 | 0.8838 | 0.9455 | 0.8798 | 0.7102 |
| f5m_lin | 0.9269 | 0.9206 | 0.9209 | 1.0000 | 0.7192 | 0.8444 | 0.8430 | 0.9033 | 0.8372 | 0.6747 |
| f5v_hist | 0.7672 | 0.7622 | 0.7525 | 0.7192 | 1.0000 | 0.8326 | 0.7109 | 0.7207 | 0.7096 | 0.8932 |
| f5v_noext | 0.9019 | 0.8967 | 0.8898 | 0.8444 | 0.8326 | 1.0000 | 0.8168 | 0.8657 | 0.8103 | 0.7703 |
| f5m_dae | 0.8960 | 0.8929 | 0.8838 | 0.8430 | 0.7109 | 0.8168 | 1.0000 | 0.8806 | 0.8505 | 0.6710 |
| f5m_tabm | 0.9528 | 0.9495 | 0.9455 | 0.9033 | 0.7207 | 0.8657 | 0.8806 | 1.0000 | 0.8514 | 0.6810 |
| f5m_mlp | 0.8895 | 0.8860 | 0.8798 | 0.8372 | 0.7096 | 0.8103 | 0.8505 | 0.8514 | 1.0000 | 0.6822 |
| nn | 0.7180 | 0.7131 | 0.7102 | 0.6747 | 0.8932 | 0.7703 | 0.6710 | 0.6810 | 0.6822 | 1.0000 |

c_lr coefficients (raw logit scale): f5_v2lllpd_lr02 +0.3100, f5m_xgb +0.2972, f5m_cat +0.0877, f5m_lin +0.0151, f5v_hist -0.1471, f5v_noext +0.0784, f5m_dae +0.0140, f5m_tabm +0.1819, f5m_mlp +0.0644, nn +0.1245
d_nonneg weights (raw logit scale): f5_v2lllpd_lr02 0.3337, f5m_xgb 0.2619, f5m_cat 0.0903, f5m_lin 0.0181, f5v_hist 0.0000, f5v_noext 0.0338, f5m_dae 0.0137, f5m_tabm 0.1847, f5m_mlp 0.0645, nn 0.0326

test-like lens: adversarial AUROC 0.8760 (frac 1.0), top-quintile rows 61503 (pos 4781); member AUROC top: f5_v2lllpd_lr02 0.81220, f5m_xgb 0.81108, f5m_cat 0.80967, f5m_lin 0.79801, f5v_hist 0.75778, f5v_noext 0.79567, f5m_dae 0.79334, f5m_tabm 0.80592, f5m_mlp 0.79203, nn 0.75052
