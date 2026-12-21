# stack_multi `try_v2ll_lpd`

members: f5_v2ll_lr02, f5_v2lllpd_lr02; common folds [1, 2, 3, 4, 5]; rows 307511 (pos 24825); best single member **f5_v2lllpd_lr02**

| combiner | pooled AUROC (cross-fit) | Δ vs best member | p | Δ vs U1 | p | AUROC top-quintile test-like |
|---|---|---|---|---|---|---|
| a_best_single (chosen) | 0.80298 | +0.00000 | 1 | +0.01242 | 3.49e-102 | 0.81090 |
| b_rank_avg | 0.80234 | -0.00065 | 9.08e-05 | +0.01177 | 2.08e-105 | 0.81051 |
| c_lr | 0.80301 | +0.00003 | 0.609 | +0.01245 | 1.91e-108 | 0.81100 |
| d_nonneg | 0.80301 | +0.00003 | 0.616 | +0.01245 | 1.67e-108 | 0.81100 |
| e_seg_lr | 0.80289 | -0.00010 | 0.186 | +0.01232 | 1.33e-105 | 0.81096 |

best member pooled AUROC 0.80298; U1 same rows 0.790563166677329

chosen: **a_best_single** (top combiner c_lr does not beat best single member at p<0.05 (delta +0.00003, p 0.609))

member Spearman (OOF logits):

| | f5_v2ll_lr02 | f5_v2lllpd_lr02 |
|---|---|---|
| f5_v2ll_lr02 | 1.0000 | 0.9791 |
| f5_v2lllpd_lr02 | 0.9791 | 1.0000 |

c_lr coefficients (raw logit scale): f5_v2ll_lr02 +0.1630, f5_v2lllpd_lr02 +0.8516
d_nonneg weights (raw logit scale): f5_v2ll_lr02 0.1652, f5_v2lllpd_lr02 0.8489

test-like lens: adversarial AUROC 0.8760 (frac 1.0), top-quintile rows 61503 (pos 4781); member AUROC top: f5_v2ll_lr02 0.80780, f5_v2lllpd_lr02 0.81090
