# stack_multi `st6`

members: f5_v2lllpd_lr02, f5m_xgb, f5m_cat, f5m_lin, f5v_hist, f5v_noext, f5m_dae, f5m_tabm, f5m_mlp, nn; common folds [1, 2, 3, 4, 5]; rows 307511 (pos 24825); best single member **f5_v2lllpd_lr02**

| combiner | pooled AUROC (cross-fit) | Δ vs best member | p | Δ vs U1 | p | AUROC top-quintile test-like |
|---|---|---|---|---|---|---|
| a_best_single | 0.80368 | +0.00000 | 1 | +0.01312 | 6.1e-116 | 0.81220 |
| b_rank_avg | 0.80018 | -0.00350 | 7.4e-25 | +0.00962 | 6.85e-45 | 0.81048 |
| c_lr (chosen) | 0.80476 | +0.00108 | 1.94e-09 | +0.01420 | 8.09e-140 | 0.81346 |
| d_nonneg | 0.80456 | +0.00088 | 1.37e-07 | +0.01399 | 2.08e-130 | 0.81333 |
| e_seg_lr | 0.80425 | +0.00057 | 0.00846 | +0.01369 | 1.24e-123 | 0.81269 |

best member pooled AUROC 0.80368; U1 same rows 0.790563166677329

chosen: **c_lr** (c_lr beats best single member: delta +0.00108, p 1.94e-09)

member Spearman (OOF logits):

| | f5_v2lllpd_lr02 | f5m_xgb | f5m_cat | f5m_lin | f5v_hist | f5v_noext | f5m_dae | f5m_tabm | f5m_mlp | nn |
|---|---|---|---|---|---|---|---|---|---|---|
| f5_v2lllpd_lr02 | 1.0000 | 0.9916 | 0.9856 | 0.9269 | 0.7672 | 0.9019 | 0.8960 | 0.9720 | 0.8895 | 0.7180 |
| f5m_xgb | 0.9916 | 1.0000 | 0.9790 | 0.9206 | 0.7622 | 0.8967 | 0.8929 | 0.9684 | 0.8860 | 0.7131 |
| f5m_cat | 0.9856 | 0.9790 | 1.0000 | 0.9248 | 0.7569 | 0.8937 | 0.8892 | 0.9684 | 0.8848 | 0.7142 |
| f5m_lin | 0.9269 | 0.9206 | 0.9248 | 1.0000 | 0.7192 | 0.8444 | 0.8430 | 0.9211 | 0.8372 | 0.6747 |
| f5v_hist | 0.7672 | 0.7622 | 0.7569 | 0.7192 | 1.0000 | 0.8326 | 0.7109 | 0.7439 | 0.7096 | 0.8932 |
| f5v_noext | 0.9019 | 0.8967 | 0.8937 | 0.8444 | 0.8326 | 1.0000 | 0.8168 | 0.8847 | 0.8103 | 0.7703 |
| f5m_dae | 0.8960 | 0.8929 | 0.8892 | 0.8430 | 0.7109 | 0.8168 | 1.0000 | 0.9028 | 0.8505 | 0.6710 |
| f5m_tabm | 0.9720 | 0.9684 | 0.9684 | 0.9211 | 0.7439 | 0.8847 | 0.9028 | 1.0000 | 0.8851 | 0.7022 |
| f5m_mlp | 0.8895 | 0.8860 | 0.8848 | 0.8372 | 0.7096 | 0.8103 | 0.8505 | 0.8851 | 1.0000 | 0.6822 |
| nn | 0.7180 | 0.7131 | 0.7142 | 0.6747 | 0.8932 | 0.7703 | 0.6710 | 0.7022 | 0.6822 | 1.0000 |

c_lr coefficients (raw logit scale): f5_v2lllpd_lr02 +0.2438, f5m_xgb +0.2432, f5m_cat +0.1298, f5m_lin +0.0027, f5v_hist -0.1388, f5v_noext +0.0821, f5m_dae -0.0039, f5m_tabm +0.3171, f5m_mlp +0.0445, nn +0.1149
d_nonneg weights (raw logit scale): f5_v2lllpd_lr02 0.2489, f5m_xgb 0.2450, f5m_cat 0.1124, f5m_lin 0.0044, f5v_hist 0.0000, f5v_noext 0.0357, f5m_dae 0.0000, f5m_tabm 0.3225, f5m_mlp 0.0449, nn 0.0295

test-like lens: adversarial AUROC 0.8760 (frac 1.0), top-quintile rows 61503 (pos 4781); member AUROC top: f5_v2lllpd_lr02 0.81220, f5m_xgb 0.81108, f5m_cat 0.81083, f5m_lin 0.79801, f5v_hist 0.75778, f5v_noext 0.79567, f5m_dae 0.79334, f5m_tabm 0.81072, f5m_mlp 0.79203, nn 0.75052
