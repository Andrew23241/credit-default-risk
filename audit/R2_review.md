# R2 where/why external data could matter: review record (2026-12-24 to 2026-12-27)

Scope:
- Code: `scripts/revision/r2_external_where.py` (stages subsets / lc / full / analyse), `scripts/revision/r2_validity.py`
  (R2.5), `scripts/revision/r2_fetch_ilostat.py`, and the queue `results/push/queue_r2.sh`.
- Pre-registration: `configs/external_r2.yaml` (ac8140a), plus amendment 1 (a0a9e2c).
- Outputs:
  - tables: `tables/external_learning_curve.csv`, `external_subgroups.csv`, `external_placebo.csv`,
    `external_woe_controls.csv`, `external_te_prior.csv` (post-run addition) and `external_validity_merged.csv`;
  - figures: `figures/external_learning_curve.{pdf,png}`, `figures/external_placebo.{pdf,png}`;
  - results: `results/revision/r2/` (summary.json, fits.jsonl, per-fold predictions) and the R2 logs.

There were three review rounds. The reviewers' raw output is in the session workflow journals (wf_522370ac-a1e,
wf_9c95825b-b6f); this file is the record.
1. **Round 1 (2026-12-26 evening, after the run).** Three reviewers (specification compliance SCx, independent
   recompute R2-RC-x, provenance Px), then a verifier that re-checked every finding and set its severity.
2. **Round 2 (2026-12-27 morning).** A fix round (analyse-stage code and `r2_validity.py` only), then three reviews of
   the fix (report RPT-x, recompute RC1-x, diff Dx). No verifier ran in this round. Each round-2 finding was
   checked again while writing this record.
3. **Round 3 (2026-12-27).** A second fix round started at about 11:47. Its analyse re-run was killed at 12:05,
   and the round-2 reviews and the audit, which started at about 12:05, were stopped by a usage limit (details under
   "Run chain"). This round (2026-12-27 afternoon) finished that work and wrote this record.

Outcome:
- **Numbers.** No model was refitted after the run. The post-run re-runs of the analyse stage changed no estimate
  that was right before them. The one wrong number fixed is the R2.3 p_TOST: 6.33e-55 (a 1 − Φ underflow) became
  2.31e-41. The rest are additions (rows, columns, keys, the W_perm per-fold deltas), the Holm p values blanked and
  the label set to 'descriptive' on the 56 non-primary subgroup rows, and text. This round's re-run
  changed **no number in any table**. The one changed table cell is the text `note` of `tables/external_te_prior.csv`.
- **Headline.** Nothing in R2 shows external data helping:
  - learning curve: 0 of 24 contrasts significant;
  - subgroups: 0 of 21 primary contrasts significant;
  - R2.3 external TE prior: equivalent to arm I;
  - placebo: permutation p 0.810;
  - WoE (b) controls: the pre-registered reading "The WoE (b) gain comes from internal information forced into the
    list, not from external content" is met.
- **Fixes.** Every must-fix and should-fix finding is fixed or disclosed here (table below). What is still open is
  listed at the end.

## Run chain

All times are +0800 (Asia/Taipei) unless marked Z.

| when | what | code |
|---|---|---|
| 2026-12-24 21:41:47–21:41:51 (13:41:47–51Z) | ILOSTAT EAR_EMTA files downloaded for all four candidates, RUS, KAZ, SVK and POL (`data/external/ilostat_multi/metadata/manifest.json` access dates). See Disclosures 3. | `r2_fetch_ilostat.py` |
| 2026-12-24 21:42:51 and 21:45:59 | Two smoke runs (`results/smoke/20261224T134251Z_r2_external_all`, `…134559Z…`); 2 % of rows, fold 1, code path only. The ac8140a message says "Smoke". | pre-commit |
| 2026-12-24 22:00:26 | **Pre-registration** committed (ac8140a). | |
| 2026-12-24 22:00:38 → 22:00:48 | R2.5 validity run (`results/revision_r2_validity.log`), committed in 4551c07. Read before amendment 1. R2.5 fits nothing. | ac8140a |
| 2026-12-26 09:28:12 (01:28:12Z) | Smoke run of the amended code, stage full, on the **pre-review** code (`results/smoke/20261226T012812Z_r2_external_full`; git 6819431, dirty). Output in the session scratch folder `…/scratchpad/r2_smoke_woe`. | working tree |
| 2026-12-26 09:47:09 | Script and config edited (file mtimes): the code-review fixes. | |
| 2026-12-26 09:47:37 (01:47:37Z) | Smoke run, stage all, on the **final** code (`results/smoke/20261226T014737Z_r2_external_all`; 6819431, dirty). Output in `…/scratchpad/r2_smoke_woe2`. | working tree |
| 2026-12-26 16:24:00 | **Amendment 1** committed (a0a9e2c): exact WoE scorecard (b) controls. | |
| 2026-12-26 16:24:22 | Stage subsets (`results/revision_r2_subsets.log`, `subsets.parquet`). | a0a9e2c |
| 2026-12-26 16:24:24 → 18:59:17 | **Full stage** (`results/runs/20261226T082424Z_r2_external_full/run_meta.json`): git_commit a0a9e2c, git_dirty false; n_jobs 16. Covers R2.3 T × 10 seeds, R2.4 placebo and the WoE controls. | a0a9e2c clean |
| 2026-12-26 18:59:31 → 22:34:18 | **Learning curve** (`results/runs/20261226T105931Z_r2_external_lc/run_meta.json`): git_commit 100385a, git_dirty false, `--ceiling-h 6`. See the gate note below the table. | 100385a clean |
| 2026-12-26 22:34 → 22:41 | **Analyse** (queue log `results/push_queue_r2.log`; summary.json 22:41:34). | HEAD 100385a |
| 2026-12-27 about 11:27 | Round-1 fix: `r2_validity.py` re-run. The table was rewritten at 11:27:26 and the log went only to scratch (`…/r2_fix/work/r2_validity_rerun.log`). | working tree |
| 2026-12-27 11:29:14 → 11:32:24 | Round-1 fix: analyse re-run (output mtimes 11:31:31–11:32:24). A round-2 reviewer re-ran the same code into scratch and got byte-identical tables, summary.json and PNGs. | HEAD 100385a + modified R2 scripts |
| 2026-12-27 11:53:30 (03:53:30Z) | Interrupted round 2: `r2_validity.py` re-run into `results/revision_r2_validity_sc8.log`. The table content did not change. | HEAD 029b6c5 + modified R2 scripts |
| 2026-12-27 11:55:38 | Interrupted round 2: analyse re-run started. The usage limit killed it. It had truncated `results/revision_r2_analyse.log` to 0 bytes and written no table, figure or summary (their mtimes stayed 11:31–11:32). | same |
| 2026-12-27 14:31:17 (06:31:17Z) → 14:31:30 | This round: `r2_validity.py` re-run into the new log `results/revision_r2_validity_rerun_20261227.log`. The table is byte-identical to before. | HEAD 029b6c5 + modified R2 scripts |
| 2026-12-27 14:31:34 → 14:37:55 | This round: analyse re-run (`results/revision_r2_analyse.log`, 600 lines, exit 0, no error, warning, skip or "left out" line). | same |

Learning-curve gate (100385a run):
- The ceiling, 6.0 h, is printed in `results/revision_r2_lc.log` (line 3) after "data loaded in 612s" and before the
  first fit.
- `lc_gate.json`: fold1_s 2472.9, projected_h 3.43, ceiling_h 6.0, decision continue.
- Actual learning-curve time: 3.41 h (19:09:43.7 → 22:34:18.3, round-1 provenance review). All 5 folds ran, so
  there are no "partial" labels.

The 12-26 smoke runs (both): 2 % of rows, fold 1, 1,212 validation rows.
- WoE H1 +0.000233 and H2 +0.000383 (SE about 0.0036), both inconclusive.
- T − I p 0.417 (p_TOST 0.761).
- The second run's 8 learning-curve rows are all "not significant".
- Amendment 1's `results_seen` mentions only one of these runs and calls its output "not kept". The output is not
  in the repository, but both outputs still exist in the session scratch folder (finding P2). They have no bearing
  on any estimate.

Code identity across the stages:
- **Full stage vs learning curve.** They ran at different commits (a0a9e2c, then 100385a). Checked for this record:
  `git diff a0a9e2c 100385a` (40 files) and `git diff 100385a 029b6c5` (25 files) touch none of R2's dependencies.
  The dependencies are the static import closure of the two R2 scripts:
  - `r1_external_ablation.py`, `audit_external_validity.py`, `make_metrics_table.py`, `findings_full.py` (imported
    at module level by `pilots/f4_interpretability_cost.py`), `pilots/__init__.py`, `pilots/common.py`,
    `pilots/f2_ext_source_dependence.py` (imported by `findings_full.py`), `pilots/f4_interpretability_cost.py`,
    `push/analyze_gap.py`, `qa/__init__.py` and `qa/thin_file.py`;
  - `src/{__init__,data_loader,external_data,folds,metrics,predict_kaggle,preprocessing,results_log,traditional_models}.py`;
  - `configs/external_r2.yaml`, `configs/external_equivalence.yaml`, `data/processed/folds.csv` and
    `results/push/queue_r2.sh`.

  The only `src/` change in that range is the new `src/macro_overlay.py`, which only R3 code imports.
- **Working tree.** Apart from the two R2 scripts, none of these files has a working-tree change.
- **Analyse-stage scope.** Every changed or added definition in `r2_external_where.py` versus HEAD is in the analyse
  stage (AST comparison):
  - changed: `analyse_lc`, `analyse_subgroups`, `analyse_full`, `analyse_woe`, `plot_lc`, `plot_placebo`, `analyse`;
  - new: `PLACEBO_KINDS`, `_variant_order`, `cfg_alpha`, `analyse_checks`, `lc_statements`, `_fig_style`, `_years`,
    `POST_RUN_CHANGES`;
  - the first diff hunk starts after `pooled()` (line 556).

## Results (current outputs)

### R2.1 learning curve (`tables/external_learning_curve.csv`, `figures/external_learning_curve.*`)

- 24 pre-registered rows: 6 fractions × {R − I, T − I, R_app − I, R − R_app}. All 24 are "not significant".
- R − I, Holm over the 6 fractions: 1, 1, 1, 0.9127, 1, 1. The minimum is at 5 %, Δ −0.000636, 95 % CI
  [−0.001636, +0.000364]. Every other comparison has Holm p 1 at every fraction.
- Reference rows at 100 % (R1, R vs I, LightGBM default):
  - seed 42: Δ +0.000059 [−0.000470, +0.000587], p 0.828;
  - 10-seed average: Δ +0.000010 [−0.000189, +0.000209], p 0.921. This row equals R1's
    `tables/external_per_source.csv` All_rebuilt row.
- `summary.json` `pattern_statement`: met = false (R − I at 0.5/1/2 %: Holm p 1, 1, 1; R1's label 'equivalent').
  `conditional_small_n`: triggered = false (0 of 6 'helps' for R − I and for R_app − I).
- The columns `subsample_t_ci_low/high` are the subsample-only interval (df 4). Decisions use `ci_low/ci_high`
  (combined SE) and Holm.

### R2.2 subgroups (`tables/external_subgroups.csv`)

- The 7 subsets have exactly the pre-registered counts: 9,238; 3,972; 55,357; 41,034; 2,200; 30,179; 36,909.
- 77 rows = 11 comparisons × 7 subsets. The 21 primary rows (All_rebuilt − I, B_rebuilt − I, T − I) are all
  "not significant". The smallest primary Holm p values:
  - T − I on occ_missing_unreported: 0.156 (Δ −0.000414, raw p 0.022);
  - B_rebuilt − I on no_history: 0.205 (Δ −0.002332, raw p 0.029).
- The 56 non-primary rows are labelled "descriptive" with an empty `p_holm`.

### R2.3 external TE prior, full data (`summary.json` `full.te_prior`, `tables/external_te_prior.csv`)

T − I: LightGBM default, 10 seeds; arm I is R1's fits with the same seeds (seed-paired).
- AUROC 0.786235 vs 0.786309; Δ −7.3997e-05, SE 6.9003e-05, p 0.2835.
- 95 % CI [−2.0924e-04, +6.1245e-05]. The 90 % CI (Δ ± 1.645 SE) is [−1.8751e-04, +3.9512e-05].
- **p_TOST 2.3140729772760355e-41.** It was 6.33e-55 in the run's analysis (1 − Φ underflow; fixed with `norm.sf`).
- Seed-paired: mean −6.8809e-05, SD 3.2236e-04, 90 % t-CI (df 9) [−2.5567e-04, +1.1805e-04], 95 % t-CI
  [−2.9941e-04, +1.6179e-04].
- Holm (family of 1) p = 0.2835. **Label 'equivalent', seed_check 'ok'.**
- 1.645 is R1's pre-registered factor. R1's code used norm.ppf(0.95), which would move each 90 % bound by about
  1e-8. The table's note says this.

### R2.4 placebo (`tables/external_placebo.csv`, `figures/external_placebo.*`)

- Real B_app vs I|42: Δ +0.000109 (SE 0.000261, DeLong p 0.677).
- **Permutation test** (pre-registered, one-sided): 16 of the 20 permuted Δ are ≥ the real Δ, so
  p = 17/21 = **0.810**. Permuted Δ: mean 0.000240, SD 0.000144.
- Descriptive only (each Δ with its DeLong CI):
  - country benchmarks: CZE +0.000179, KAZ +0.000429, RUS +0.000055, USA −0.000068;
  - random mappings: −0.000225 to +0.000027;
  - noise: −0.000155 to +0.000117.
- Country years: CZE 2014–2018, KAZ 2015–2017, RUS 2015 and 2017; USA is the BLS OEWS 2023 column.
  country_CZE equals the as-built CZE wage (see Disclosures 4).
- Protocol check (B_app|42 vs R1 B_rebuilt|42): Δ +0.000072, SE 0.000264, p 0.785.

### WoE scorecard (b) controls, amendment 1 (`tables/external_woe_controls.csv`, `summary.json` `woe_b_controls`)

- **H1** W_int4_ext6 − W_int4: Δ −0.0000478 (SE 0.0000410), 90 % CI [−0.000115, +0.000020], p 0.243, Holm (m = 2)
  0.243, p_TOST 8.89e-120. Label **equivalent**.
- **H2** W_rrc − W0: Δ +0.000624 (SE 0.000120), 90 % CI [+0.000426, +0.000822], p 2.07e-07, Holm 4.15e-07, p_TOST
  8.76e-04. Label **helps, < delta**.
- **Permutation test:** W_ext6 − W0 = +0.000863. 14 of 20 permuted Δ are ≥ it, so p = 15/21 = **0.714**.
- **W_reg = W_rrc exactly:** prediction max |diff| 0.0, so W_reg − W0 = W_rrc − W0 = +0.000624. The region column is
  a one-to-one relabelling of REGION_RATING_CLIENT.
- Descriptive rows:
  - W_int4 − W0 +0.000892;
  - W_ext6 − W_int4 −0.000029 (p_TOST 6.4e-88);
  - W_int4_ext6 − W0 +0.000844.

  W_reg − W0 and W_int4_ext6 − W0 are not in the pre-registered list of descriptive contrasts
  (`configs/external_r2.yaml` lines 235–238 list W_reg − W_rrc, W_ext6 − W0, W_int4 − W0 and W_ext6 − W_int4). The
  table marks them 'descriptive (additional)'. They go beyond the pre-registration and carry no decision (finding
  SC7).
- R1's woe_b − woe|I is +0.000918 (SE 0.000150). The indirect channel, (R1 woe_b − woe|I) − (W_ext6 − W0), is
  +0.0000546 (SE 0.0000507, 95 % CI [−0.0000448, +0.000154], p 0.281). That row is descriptive, not a test.
  `interpretable_basis`: W0 vs R1 woe|I max |diff| 0 ≤ parity_tolerance 1e-12.
- **Reading rule.** H1 is 'equivalent' and H2 'helps, < delta', so the pre-registered sentence holds, verbatim: "The
  WoE (b) gain comes from internal information forced into the list, not from external content". It must be read
  with the two `reading_notes`:
  - **(a) Binning caveat** (pre-registered with H1). The scorecard bins OCCUPATION_TYPE into the top 9 + other +
    missing. That is coarser than the external occupation columns: over the 18 mapped occupations they take 13, 13,
    18 and 18 distinct values.
  - **(b) Where OCCUPATION_TYPE was forced, per fold.** It was not forced in folds 1, 2 and 4, because
    OCCUPATION_TYPE__target_mean is already in arm I's top-30 there. It was forced in folds 3 and 5 (W_int4,
    W_int4_ext6). W_int4 and W_int4_ext6 therefore hold it in the same binned form in every fold.
    - OCCUPATION_TYPE sits on one side only in folds 3 and 5 for W_int4 − W0, W_ext6 − W_int4 and W_int4_ext6 − W0
      (all descriptive).
    - It is on both sides or on neither in every fold for H1, H2, W_reg − W_rrc, W_ext6 − W0, W_reg − W0, the
      permutation test and the indirect channel.

### Parity and checks (`summary.json` `parity_I42_vs_r1`, `te_check`, `woe_b_controls.parity_W0_vs_r1_woe_I`)

- **I|42 parity** (re-encoded R2 I|42 vs R1 I|42): max |diff| 0.0 in each of folds 1–5 (fits.jsonl), and 0.0 pooled
  over 307,511 rows (recomputed).
- **W0 vs R1 woe|I:** 0.0 against tolerance 1e-12, pass.
- **TE check:** 200 fits.jsonl records (150 learning-curve, 50 full), 155 distinct encodings, max |diff| 0.0 against
  the 1e-6 threshold, pass. The check raises on failure, so a failure would have stopped the run.
- **Record count:** `fits.jsonl` has 960 records (600 learning-curve, 360 full) and no duplicate
  (stage, fold, key).
- **Independent recomputes.** The round-1 and round-2 recompute reviewers recomputed every pre-registered and
  decision number: all 24 learning-curve rows, the 21 primary subgroup rows, R2.3, all 37 placebo rows and every WoE
  row. The 56 descriptive subgroup rows and the R2.5 validity table (beyond the SC8 coverage cells) were not
  recomputed. Each reviewer used their own DeLong, checked against an O(mn) brute-force DeLong, and imported no repo code. The largest
  difference was 4e-13.

## Post-run changes

The changes are listed in `summary.json` `post_run_changes`: 19 entries, each with id, date (2026-12-27), change and
reason.

Round 1 (11:29 re-run):
- p_TOST via `norm.sf`;
- R1 label, seed fields and the new `tables/external_te_prior.csv`;
- the 10-seed learning-curve reference row;
- the `subsample_t_ci` rename;
- 'descriptive' on the non-primary subgroup rows;
- permutation-test and protocol-check rows in the placebo table;
- WoE permutation, R1-reference and indirect-channel rows, and the W_perm per-fold deltas;
- the exact reading sentence with `reading_notes`;
- `pattern_statement`, `conditional_small_n`, `te_check` and `parity_I42_vs_r1`;
- redrawn figures, the country notes and `analyse_script_sha256`;
- R2.5 legacy test coverage.

This round (14:31 re-run):
- RPT-1: `reading_notes` (b) lists every contrast affected, computed from the top-30 lists and fits.jsonl. New key
  `occupation_one_side_folds`. The interrupted round 2 wrote this code; it was checked and kept here.
- RPT-3: tie wording, "Holm p 1 at every fraction".
- RPT-7: `interpretable_basis`, and the note on the indirect channel's CI and p.
- RPT-8 / D1: the new validity log.
- RC1-N1: the te_prior table note.
- RPT-11: dates.

Cell-level diff of this round:
- Before: the 11:32 outputs, kept in the session scratch folder `…/r2_fix/before2/`. The interrupted round 2 made
  that copy at 11:48, and it is byte-identical to the repository outputs before this round, except the analyse log
  that round truncated.
- After: the repository now. The diff script and its output are `…/r2_fix/finalize/diff_outputs.{py,out}`.
- Tables:
  - learning curve, subgroups, placebo, WoE controls and validity: 0 changed cells, same shapes;
  - te_prior: 1 changed cell, the text `note`.
- **No number changed.**
- summary.json:
  - 0 leaves removed and 45 added (non-empty leaves; 52 if the 7 empty lists in `occupation_one_side_folds` are counted);
  - 4 changed, all text: `woe_b_controls.reading_notes[1]`, `conditional_small_n.reason`, `analyse_script_sha256`,
    and `post_run_changes[6].change`.
- Figures: both PNGs are byte-identical; the PDFs differ only in CreationDate.

Current hashes:
- SHA-256 of the working-tree (CRLF) files. These are the values the scripts print and store.

  | file | SHA-256 |
  |---|---|
  | `scripts/revision/r2_external_where.py` (equals `summary.json` `analyse_script_sha256`) | 69203dd9caba0b7d3fbcf8f0ec4e01a7b7f10ad73467f6460fe619e0396b5276 |
  | `scripts/revision/r2_validity.py` (printed in the new validity log) | 4635a9f07bd94baa8c24cb066f7b93d4c744dc09c581333577dbdd2fe89c2489 |

- The same two scripts as git will store them (LF):

  | file | LF SHA-256 | git blob |
  |---|---|---|
  | `r2_external_where.py` | 0acd5f56aa85a05328cd61e1ff6bf12ef00f13fb21a07f3f06161fe2a0d7e0b4 | b9e3f034a2cb9462ba3e3f89e27ea5800701b8c0 |
  | `r2_validity.py` | 2326f9431567d610b9c34d513d29fec34a65b6dcb06218f1b06924730555daa7 | e98b94601adc8ed5dd0e04ee707f59af6ca980b7 |

- Outputs:

  | file | SHA-256 |
  |---|---|
  | `results/revision/r2/summary.json` | 079360b6ae5d3c0ede3afab43b21589385784a2b0b2af177144d6364b56d0e4b |
  | `tables/external_te_prior.csv` | 3cde91283c5e67ca07fa58fc0e1a0929eb7472ee1f5d16797f32726348192b05 |
  | `tables/external_learning_curve.csv` | 3b2b4f13… (unchanged since round 1) |
  | `tables/external_subgroups.csv` | fe4952f4… (unchanged since round 1) |
  | `tables/external_placebo.csv` | 7e425ca3… (unchanged since round 1) |
  | `tables/external_woe_controls.csv` | 70445874… (unchanged since round 1) |
  | `tables/external_validity_merged.csv` | 3a471036… (unchanged since round 1) |

## Findings and what was done

The severities are the round-1 verifier's. Round 2 had no verifier, so its severities are the reviewers' own, and
each round-2 finding was checked again for this record.

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| SC2, R2-RC-1 | must fix | R2.3 p_TOST used 1 − Φ, which underflowed: 6.33e-55 was reported instead of 2.31e-41. | Fixed in the round-1 re-run: `norm.sf`, so p_TOST is 2.3140729772760355e-41. The label is unchanged. |
| SC1, R2-RC-2 | should fix (SC1 was must fix before verification) | R2.3 lacked R1's label, seed SD, seed-paired 90 % CI and seed_check, and had no table row. | Fixed (round 1): 'equivalent' and 'ok', and `tables/external_te_prior.csv`. That table is an addition to the outputs list, disclosed in `post_run_changes`. |
| SC5, R2-RC-3, P5 | should fix | The 100 % learning-curve reference had seed 42 only; the 10-seed average was pre-registered as well. | Fixed (round 1): 10-seed row (Δ +0.000010, p 0.921), n_folds 5 on both reference rows, both markers in the figure. |
| SC3 | should fix | The placebo permutation p and the protocol check were only in summary.json. | Fixed (round 1): rows `permutation_test` and `protocol_check`, plus a `p_method` column. |
| SC4 | should fix | The WoE table lacked the permutation p, R1's woe_b − woe\|I and the indirect channel. | Fixed (round 1): three rows and the W_perm per-fold deltas (SC14c). |
| SC6 | note (should fix before verification) | The reading was a paraphrase, the binning caveat was missing, and the per-fold OCCUPATION_TYPE forcing was not explained. | Fixed (round 1): exact sentence and `reading_notes`. Completed by RPT-1 (this round). The write-up must quote the notes next to H1 (RPT-9). |
| SC7 | should fix | Post-run deviations were not disclosed, and STATUS and FEEDBACK_LOG are stale. | Disclosure: `post_run_changes` and this record, including the two WoE rows beyond the pre-registration (W_reg − W0, W_int4_ext6 − W0; see the WoE results). **Open**: `audit/STATUS.md` still says "R2 running". FEEDBACK_LOG FB1 now carries the R2 results in the working tree, but that edit is uncommitted and was made outside this round. |
| SC8 | should fix | The R2.5 legacy rows had no test coverage (and the rebuilt rows no `flag`). | Test coverage fixed (round 1). The 10 cells went NaN → value: 100.0 × 8, 99.9856, 99.9508. The script stops unless it reproduces all 10 audit train coverages. `flag`: not changed. The pre-registered dependency flag is `function_of_base`, filled for every rebuilt row (and 2 of the 10 legacy rows); `flag` is a legacy-audit column that the config does not list. |
| R2-RC-4 | note | The R2.3 90 % CI uses the literal 1.645, while R1's code used norm.ppf(0.95). | Not changed: 1.645 is R1's pre-registered formula. Stated in the te_prior note (RC1-N1). |
| R2-RC-5 | note | The t_ci columns could contradict the label (the R − I 5 % t-CI excludes 0). | Fixed: renamed `subsample_t_ci_*`. |
| R2-RC-6, SC14a | note | Descriptive subgroup rows carried Holm p values and test labels. | Fixed: 'descriptive', with an empty `p_holm`. |
| SC9 | note | `pattern_statement` and `conditional_small_n` had no code path and no record. | Fixed: summary keys (met false, triggered false). |
| SC10 | note | Empty `data/external/ilostat_multi/processed/`. | Not changed. It is gitignored, and removing it needs the owner's OK (Disclosures 6). |
| SC11 | note | country_CZE equals the as-built CZE wage, and the country years were not shown. | Fixed: `country_note`, `country_years`, and the figure labels (Disclosures 4). |
| SC12 | note | Latent: the country selection takes `[:2]` before the completeness check. | Not changed: stage code is frozen. Not triggered (Disclosures 5). |
| SC13, P4 | note (P4 should fix before verification) | The TE check and I\|42 parity were only in fits.jsonl and the logs. | Fixed: `te_check` and `parity_I42_vs_r1` in summary.json. |
| SC14b, c | note | Placebo rows were sorted lexicographically, and the W_perm rows had no per-fold deltas. | Fixed (round 1). |
| SC14d, P12 | note | R2 tables and figures untracked; results/ gitignored. | See "Committed vs local". Nothing was committed in these rounds. |
| P1 | note (should fix before verification) | Amendment 1's `results_seen` omits R2.5, which existed and had been read. | Disclosed here. R2.5 (4551c07, 2026-12-24 22:00:48) existed and had been read before amendment 1, and it fits nothing. The region relabelling it shows (Spearman −1.0) was already known from R0 (`results/revision/r0_external_keys.json`) and from the R1 follow-up checks. Amendment 1 is not edited. |
| P2 | note (should fix before verification) | Two smoke runs of the amended code ran; the amendment mentions one, and says their output was "not kept". | Disclosed here (Run chain). |
| P3 | note (should fix before verification) | The code version per stage is only in gitignored run_meta.json; subsets and analyse record none. | Disclosed here (Run chain). `analyse_script_sha256` was added (it hashes CRLF bytes; see D3). |
| P6 | note (should fix before verification) | SVK and POL were downloaded before the prereg commit. | Disclosed here (Disclosures 3). |
| P7 | should fix | IPO R2.3 box said "no result yet", and its suggested fix quoted the wrong p_TOST. | Done in the working tree, outside this round: `figures/src/ipo.py` shows "Δ −0.000074: equivalent", and `ipo_facts.json` holds p_tost 2.3140729772760355e-41. Uncommitted. |
| P8 | note | All warnings were suppressed (`-W ignore`), and WoE convergence is not recorded. | Disclosed here (Disclosures 1). |
| P9 | note | No committed record of the user approving the 6 h value. | Disclosed here (Disclosures 2). |
| P10 | note | Figure readability and the display rule. | Fixed (round 1): 6.27 in wide, ≥ 7 pt text, Δ_real line, DeLong CIs for every placebo variant, both reference markers. |
| P11 | note | tqdm residue in the logs. | Not changed: the logs are kept as written. |
| RPT-1 | should fix | Note (b) named only W_int4 − W0 as affected; W_ext6 − W_int4 and W_int4_ext6 − W0 are affected too. | Fixed (this round). Verified: folds 3 and 5 for those three, and no fold for the others. |
| RPT-2 | note | The learning-curve figure note says "0 of 24 comparisons significant", but only 18 are plotted (R − R_app is not). | Not changed (figure text). Verified: `plot_lc` counts all 24 table rows. The count is right for the table; the write-up should say that R − R_app is in the table only. |
| RPT-3 | note | "minimum Holm p 1 at 0.005" for a 6-way tie. | Fixed (this round): "at every fraction". |
| RPT-4, D2 | note | A `p_method` column was used instead of renaming the kind/variant values. | No change needed: the pre-registered names are kept, and `p_method` carries the distinction. |
| RPT-5 | note | The protocol_check row reuses `auroc_I` for R1 B_rebuilt\|42's AUROC. | Not changed: the `reference` column says so. The report's table note should repeat it. |
| RPT-6 | note | `n_perm` is written as 20.0. | Not changed (cosmetic). Verified in the CSV. |
| RPT-7 | note | Indirect channel: no basis for `interpretable`, and the CI and p were not disclosed. | Fixed (this round): `interpretable_basis` and a note; the SC4 entry now names the SE, CI and p. |
| RPT-8, D1 | note, should fix | The R2.5 re-run had no log in the repository; the tracked log is the 12-24 run. | Fixed (this round): the new log `results/revision_r2_validity_rerun_20261227.log` (header with time, HEAD and command; SC8 record; script SHA-256; `# exit 0`). The tracked `results/revision_r2_validity.log` is unchanged. |
| RPT-9 | note | The H1 caveat and note (b) are only in summary.json. | **Open for the write-up (R7):** quote `reading_notes` (a) and (b) next to H1. |
| RPT-10 | note | Placebo figure: country labels sit far from their bars, and the footnote mentions p-values that are not drawn. | Not changed (optional readability). |
| RPT-11 | note | `post_run_changes` entries had no date. | Fixed (this round): `date` 2026-12-27 on all 19 entries. |
| RC1-N1 | note | The te_prior `delong_ci90` uses 1.645, while R1's code used norm.ppf(0.95). | Fixed (this round): the table note states it, with the computed effect (1e-08 per bound). |
| D3 | note | `analyse_script_sha256` hashes the CRLF working-tree bytes, not the committed LF blob. | Disclosed here: both hashes and the git blob id are given above. |
| D4 | note | Additions beyond the fix list: indirect-channel SE/CI/p, te_prior extra keys, the `arm_I_source` column, the placebo `reference` column, learning_curve_rows 25 → 26, and the label 'p > 0.05' on the WoE `permutation_test` row (the config defines no label for it; the fixer chose it). | Disclosed here. All are analyse-only, and no pre-registered number is affected. Keep the indirect-channel p out of test language. |
| D5 | note | `r2_validity.legacy_coverage` relies on the default relative `data/external`, so it must run from the repo root. | Not changed: run elsewhere, it fails loudly (FileNotFoundError), and the output does not depend on it. |

Journal wf_9c95825b-b6f also holds the N2 entries (n2:fix3, n2:verify3); they are not part of R2.

## Disclosures

1. **Warnings suppressed.** Every R2 stage ran with `python -W ignore`: the queue (`results/push/queue_r2.sh`) and all
   post-run re-runs, this round's included. R1 did the same (`queue_r1.sh`). The logs therefore cannot show
   ConvergenceWarnings from the WoE scorecards (LogisticRegression lbfgs, max_iter 2000) or numpy RuntimeWarnings.
   W0's exact parity with R1's woe|I supports W0 only. The other 25 WoE controls per fold have no convergence record.
2. **The 6 h ceiling.** The value is recorded only in `results/push/queue_r2.sh` ("ceiling 6 h", `--ceiling-h 6`) and
   in `results/revision_r2_lc.log` before the first fit. That meets the config's "written in the run's log before
   the start". The user approved R2 on 2026-12-26 ("yes start R2 with the WoE control") with an estimate of "about 8
   h in total" (queue header, `audit/STATUS.md`). No committed file shows the user approving 6 h as the
   learning-curve ceiling. This had no effect: projected 3.43 h, actual 3.41 h.
3. **SVK and POL downloaded before the pre-registration, by design.** `r2_fetch_ilostat.py` fetches all four
   candidates before applying the rule "the first two of RUS, KAZ, SVK, POL for which ILOSTAT has major-group
   earnings", because the rule needs their availability.
   - The files were fetched at 21:41 on 2026-12-24, 19 minutes before ac8140a, and tabulated in
     `results/revision/r2_country_benchmarks.csv` and `r2_country_availability.json`.
   - Both were committed in ac8140a, whose message says "all four candidates available; pre-registered order picks
     RUS and KAZ".
   - SVK and POL were not used in any fit. No label information is involved.
4. **country_CZE equals the as-built CZE wage.** The major-group rebuild matches `isco_wage_rel_mean_2014_2018` for 18
   of 18 occupations (max |diff| 4.44e-16). So country_CZE's 2-column block is columns 1 and 5 of B_app, not an
   independent benchmark (`summary.json` `full.placebo.country_note`).
5. **Latent country-selection order (SC12).** `variant_blocks` takes the first two available candidates before it
   checks that they cover all 18 occupations. An incomplete RUS would then be skipped instead of replaced by SVK.
   Not triggered: RUS and KAZ are complete and were used. Not changed, because it is in the frozen fit-stage code.
6. **Empty local directory `data/external/ilostat_multi/processed/`.** `scripts/external/download_utils.py` creates
   it, and it is gitignored (`data/external/**/processed/`). The processed benchmark lives in
   `results/revision/r2_country_benchmarks.csv`. Removing the directory needs the owner's OK, as R3's similar
   directory did (7f84847).
7. **Interrupted round 2 and a leftover log.** The interrupted round's analyse run left `results/revision_r2_analyse.log`
   empty from 11:55:38 until this round's run rewrote it at 14:37:55; the 11:32 log survives in scratch
   (`…/r2_fix/after/`, `…/before2/`). That round also wrote `results/revision_r2_validity_sc8.log` (6,641 bytes,
   gitignored). Its output is identical to the new rerun log except for the header line and the script SHA-256 line (the
   comment lines of `r2_validity.py` changed since); both logs end `# exit 0`. It is superseded and should not be
   committed; deleting it is the owner's call.

## Committed vs local

Nothing from these review rounds is committed yet.

Tracked:
- `configs/external_r2.yaml`, `results/push/queue_r2.sh`;
- `results/revision_r2_validity.log` (4,572 bytes, 12-24);
- `results/revision/r2_country_benchmarks.csv` and `r2_country_availability.json`;
- `data/external/ilostat_multi/metadata/manifest.json`;
- `results/smoke/r2_smoke/{fits.jsonl,summary.json}` and `results/smoke/r2_smoke.log` (the 12-24 smoke).

Modified, uncommitted:
- `scripts/revision/r2_external_where.py` (92,859 bytes), `scripts/revision/r2_validity.py` (10,266 bytes);
- `tables/external_validity_merged.csv` (3,693 bytes).

To commit:
- This record, `audit/R2_review.md`.
- Untracked, not ignored:
  - tables: `external_learning_curve.csv` 7,668, `external_subgroups.csv` 16,513, `external_placebo.csv` 10,102,
    `external_woe_controls.csv` 8,058, `external_te_prior.csv` 1,200;
  - figures: `external_learning_curve.pdf` 29,401 / `.png` 121,648, `external_placebo.pdf` 41,570 / `.png` 102,526.
- Gitignored (`results/`), so `git add -f`, as R1 did for `results/external_v2/{fits.jsonl,runs.jsonl,summary.json}`:
  - `results/revision/r2/`: `summary.json` 24,490, `fits.jsonl` 203,911, `runs.jsonl` 311, `lc_gate.json` 93;
  - logs: `revision_r2_subsets.log` 170, `revision_r2_full.log` 103,938, `revision_r2_lc.log` 923,062 (tqdm residue
    kept), `revision_r2_analyse.log` 27,675, `push_queue_r2.log` 13,391 and `revision_r2_validity_rerun_20261227.log`
    6,650;
  - the two `run_meta.json` files (1,231 and 1,224), which hold the stage commits.

Keep local (back up; never commit; `results/revision/r2/` is 483,113,542 bytes in all):
- `full_fold1-5.npz`: 179,677,904 bytes (about 35.9 MB each);
- `lc_fold1-5.npz`: 297,818,408 bytes (about 59.6 MB each);
- `ids.npy` 2,460,216 and `y.npy` 1,230,172 (identical to R1's `results/external_v2` copies);
- `subsets.parquet` 1,698,037 (holds SK_ID_CURR; `--stage subsets` rebuilds it in seconds);
- the ILOSTAT raw CSVs in `data/external/ilostat_multi/raw/` (RUS 86,397, KAZ 81,983, SVK 312,669, POL 346,854
  bytes; gitignored; SHA-256 in the tracked manifest);
- `results/revision_r2_validity_sc8.log` (superseded; see Disclosures 7).

Scratch evidence in the session folder `C:/Users/andrew/AppData/Local/Temp/claude/…/scratchpad/` (a cleanup can wipe
it):
- the 12-26 smoke outputs `r2_smoke_woe/` and `r2_smoke_woe2/`;
- in `r2_fix/`: `before/` (12-26 outputs), `after/` (round 1), `before2/` (11:32 outputs) and `finalize/` (this
  round: diff, after copies, scripts at start).

## Open after R2

- `audit/STATUS.md` still says "R2 running". `report/FEEDBACK_LOG.md` FB1 has R2 results in the working tree,
  uncommitted (edited outside this round). Its numbers must match this record, including p_TOST 2.31e-41.
- Commit the files listed above, with `git add -f` for the `results/` files.
- The R2 write-up (R7), which must:
  - quote the verbatim reading sentence with `reading_notes` (a) and (b) next to H1 (RPT-9);
  - say that the indirect-channel row and the country / random-mapping / noise rows are descriptive;
  - cite p_TOST 2.31e-41;
  - say that R − R_app is in the learning-curve table but not in the figure (RPT-2);
  - say that the protocol_check row's `auroc_I` is R1 B_rebuilt|42's AUROC (RPT-5).
- The owner's decision on the empty `data/external/ilostat_multi/processed/` and on
  `results/revision_r2_validity_sc8.log`.
