# Overnight full-data runs (prepared 2026-12-06)

## Start (from the repo root, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1
```

This starts three independent lanes in the background. Each lane is a hidden `cmd` process, so closing VS Code or the terminal does not stop them. Add `-DryRun` to only write `logs\overnight_{A,B,C}.bat` without starting anything.

| Lane | Steps (in order) | Est. time | Output |
|---|---|---|---|
| A | `src.predict_kaggle_u1 --seeds 42 1 2 --n-jobs 4` (U1 test predictions, 3-seed bag = U5, parity vs R1) | 5–6 h | `results/runs/*_predict_kaggle_u1/` incl. `submissions/sub_lightgbm_tuned_u1_{seed42,seed1,seed2,bag3}.csv` |
| B | `run_experiments --suites prototypes,knn` (R2) | 2–4 h | `results/runs/*_run_experiments_prototypes_knn/` |
| C | S2 table LOO rerun (20%) → N3 full → H2 full, folds 1–5 | 4–5 h | `results/smoke/*_pilot_s2_table_loo`, `results/*n3*`, `results/runs/*h2*` |

Check progress:

```powershell
Get-Content logs\overnight_A.log -Tail 5    # also _B, _C
Get-Process python                          # running jobs
```

Each step writes `=== START step N` / `=== END step N ... exit=0` lines to its lane log. A non-zero exit on one step does not stop the later steps in that lane.

## Morning (Claude does these; fast, analysis only)

1. Check the parity line in `logs\overnight_A.log`. Seed-42 U1 should match R1's U1 OOF (AUROC 0.78988) closely. If it doesn't, investigate before uploading anything.
2. Run the U4 blend with U1 test predictions; the R6 and U1 runs are combined by `SK_ID_CURR`.
3. Run post-hoc / U8 / U9 with the U1 bag OOF added.
4. Upload `sub_lightgbm_tuned_u1_*.csv` (user approved "submit all and record"). Record the scores in `tables/kaggle_submissions.csv` as descriptive only. The CV pick stays whichever has the highest full OOF AUROC, chosen before the scores are read.
5. Fill R2, S2, N3, H2 and U1/U5 into `audit/checkpoint_c.md` and the report.

## Overnight run 2 (prepared 2026-12-06 afternoon; runs alongside R2)

R2 (`run_experiments --suites prototypes,knn`) is left running on purpose. At 15:00 on 12-06 it had finished 1 of its 3 prototype-metric configs after about 12 h (tqdm: 43,051 s per config), and the kNN suite comes after that.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\overnight2.ps1
```

| Lane | Steps (in order) | Est. time | Threads / peak RAM |
|---|---|---|---|
| H (heavy) | A `src.ablation_u1 --stages E3,E4,E5,G1 --seeds 42` → B learning curve (`--reuse-full`) → FE5 leaky vs honest target encoding → M2 imputation 20% | ~8.5 + 3 + 2–2.5 + 0.75 h ≈ 15 h | 6, then 4 / ~13 GB |
| L (light) | 5-fold confirmations S4 → C7 → N1 → N2 → C1, each pooled with `pool_folds.py` | ~8–12 h | 2 / ~5 GB |

With R2 that adds up to 12 of 20 threads. Free RAM was 12.9 GB with R2 at 7.8 GB (peak 10.3 GB), so the script warns when fewer than 20 GB are free. Closing other large python programs gives more headroom.

**After R2 finishes:** run `powershell -ExecutionPolicy Bypass -File scripts\after_r2.ps1`. It applies `patches\dedupe_missing_flags.patch` (an opt-in flag, OFF by default; it passed 8 tests in a throwaway worktree), tests it, and runs U1 seed 42 with `--dedupe-missing` (~3–4 h). It is deferred because the patch edits `src/preprocessing.py`, which R2's loky workers re-import. The script refuses to run while R2 is alive.

Estimates come from the 20% pilot `total_seconds` and from the U1 `fit_info.csv`. They are not measured at full scale. A failed step does not block the next one in its lane.

## Not included on purpose

- `run_experiments` without `--suites`: the `export` suite would overwrite `data/processed`.
- C8 TabPFN: needs a Prior Labs account and `TABPFN_TOKEN`. If you set one up: `$env:TABPFN_TOKEN = "..."`, then ask Claude to run `scripts/findings/c8_tabpfn.py` (still to be written).
