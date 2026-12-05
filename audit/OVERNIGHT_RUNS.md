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

## Not included on purpose

- `run_experiments` without `--suites`: the `export` suite would overwrite `data/processed`.
- C8 TabPFN: needs a Prior Labs account and `TABPFN_TOKEN`. If you set one up: `$env:TABPFN_TOKEN = "..."`, then ask Claude to run `scripts/findings/c8_tabpfn.py` (still to be written).
