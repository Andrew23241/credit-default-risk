# stack_multi `smoke_v2ll_vs_lpd`

members: f5_v2ll_lr02, f5_v2lllpd_lr02; common folds [1, 2]; rows 3690 (pos 268); best single member **f5_v2lllpd_lr02**

notes: member f5_v2lllpd_lr02 lacks folds [3, 4, 5]; restricted to common complete folds [1, 2]; smoke: 3690 random rows (3 %) of the common rows

| combiner | pooled AUROC (cross-fit) | Δ vs best member | p | Δ vs U1 | p | AUROC top-quintile test-like |
|---|---|---|---|---|---|---|
| a_best_single (chosen) | 0.80187 | +0.00000 | 1 | +0.01353 | 0.0114 | 0.94298 |
| b_rank_avg | 0.79971 | -0.00216 | 0.27 | +0.01138 | 0.0212 | 0.94737 |
| c_lr | 0.80016 | -0.00171 | 0.131 | +0.01183 | 0.0233 | 0.94298 |
| d_nonneg | 0.80024 | -0.00163 | 0.101 | +0.01190 | 0.0248 | 0.94298 |
| e_seg_lr | 0.78252 | -0.01935 | 0.000316 | -0.00582 | 0.404 | 0.92982 |

best member pooled AUROC 0.80187; U1 same rows 0.7883373169221107

chosen: **a_best_single** (a_best_single has the highest cross-fitted pooled AUROC)

member Spearman (OOF logits):

| | f5_v2ll_lr02 | f5_v2lllpd_lr02 |
|---|---|---|
| f5_v2ll_lr02 | 1.0000 | 0.9777 |
| f5_v2lllpd_lr02 | 0.9777 | 1.0000 |

c_lr coefficients (raw logit scale): f5_v2ll_lr02 +0.1130, f5_v2lllpd_lr02 +0.9098
d_nonneg weights (raw logit scale): f5_v2ll_lr02 0.0265, f5_v2lllpd_lr02 0.9982

test-like lens: adversarial AUROC 0.8437 (frac 0.1), top-quintile rows 79 (pos 3); member AUROC top: f5_v2ll_lr02 0.95175, f5_v2lllpd_lr02 0.94298
