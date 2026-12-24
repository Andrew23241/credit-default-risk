# R1 code review record (2026-12-24) and post-run verification (2026-12-25)

Review of the Phase R1 scripts while the fit stage was running (fold 3 of 5). Scope:
`scripts/revision/r1_external_ablation.py`, `scripts/revision/r1_build_ext2_block.py`,
`results/push/queue_r1.sh` and the pre-registration `configs/external_equivalence.yaml` (amendments 1-2).
Four reviewers worked independently (statistics, protocol, robustness, critic). An adversarial check
re-tested each statistics, protocol and robustness finding; the critic's findings were checked by hand.
Findings were classed CONFIRMED, PLAUSIBLE or REFUTED. The reviewers' full output is kept unedited in
[R1_code_review_raw_20261224.txt](R1_code_review_raw_20261224.txt). It includes partial comparisons on
folds 1-2 (see "Post-run disclosures").

Outcome: no defect in the fit stage, so no restart. Every confirmed analysis-side finding was fixed in
amendment 3 (`configs/external_equivalence.yaml`). The amended code was in the working tree when the analyse
stage ran (2026-12-25 02:14), but it was committed only afterwards (a0dcb7b, 02:27); see "Post-run
disclosures".

## Findings and what was done

| ID | Severity | Verdict | Finding | Disposition |
|---|---|---|---|---|
| stats#0, protocol#2, robust#3 | major / minor | CONFIRMED | The two st7 re-stack rows were labelled "I + All rebuilt vs I". But st7's member f5_v3 is built on the push base matrix, which already holds the 10 legacy external columns (`results/push/cache/fold1_names.json`). | Amendment 3 (2): the rows name their reference stack, and the note column says what the reference contains. |
| critic#0 | major | checked by hand | "st7 + member vs st7" has a built-in gain from adding one more member, which would be credited to the external block. | Amendment 3 (1): tested against the same-size control st7ctl (st7 members + f5_v3haz). The raw contrast and st7ctl vs st7 are descriptive. |
| critic#1 | minor | checked by hand | The stack member receives All_rebuilt appended to the cached encoding, so the EXT_SOURCE imputers are not refitted (direct channel only). The arms include the indirect channel (amendment 1). | Amendment 3 (2): stated in the stack rows' note; a full fix (rebuilding the push base with ext2) did not fit in the run. |
| stats#1, robust#0 | minor | CONFIRMED | analyse() would analyse partial fit output silently and drop missing R1.4 or stack rows without a message. | Amendment 3 (3, 4): coverage guard (exit 2, nothing written); Holm keeps the pre-registered family size, and skipped comparisons are listed. |
| stats#2, protocol#1 | minor | CONFIRMED | The forest plot drew 95 % intervals, while the labels are decided on 90 % intervals (TOST) and Holm p. | Amendment 3 (7): thick 90 % bars, thin 95 % whiskers, dashed ±δ lines. |
| stats#3, protocol#0 | minor | CONFIRMED | The pre-registered secondary metrics (fold-mean AUROC, TL2 AUROC levels) were not produced. | Amendment 3 (5): added. |
| stats#4 | minor | CONFIRMED | p_TOST used 1 − Φ(z), which rounds to 0 for z above about 8.3. | Amendment 3 (6): survival function. |
| protocol#3, critic#2 | minor | CONFIRMED / checked by hand | WoE scorecard (a) takes its 30 variables from one seed-42 gain ranking. With All_rebuilt in the pool, OCCUPATION_TYPE__target_mean drops out of the top-30 and no external column takes its place. | Amendment 3 (7): selection note on the row (`results/external_v2/woe_top30_fold*.json`); seed_check names the single ranking. |
| critic#3 | minor | checked by hand | The plan's "Report Δ by model capacity" was not met: no capacity column, and the rows were not ordered by capacity. | Amendment 3 (7): capacity order and column. |
| robust#1 | minor | CONFIRMED | Fold predictions are saved non-atomically (np.savez over the existing file), and the resume path cannot read a damaged file. | Not changed: the fit code was frozen while running. No save failed; the run needed no retry (no "retry" line in `results/push_queue_r1.log`). |
| robust#2 | minor | PLAUSIBLE | Memory headroom during encoder peaks, and only one retry in the queue. | Operational only; the fit stage finished without a retry. |
| stats#5 | minor | REFUTED | Labels misdescribe what entered the models (hard-coded seed count, constant columns counted). | Seed count made dynamic anyway; amendment 3 adds the WoE (a) selection note. |
| stats#6 | minor | REFUTED | Single-run R1.4 rows are labelled from the DeLong SE alone, while seed noise is larger. | No change. The rows carry seed_check "single run", and the arms' seed noise is reported alongside (auroc_seed_sd). |

## The replica behind amendment 3 (1)

The critic wrote a read-only replica of `scripts/push/stack_multi.py`'s cross-fitted c_lr combiner. It
reproduced `results/push/stack/st7/oof_combiners.npz` c_lr with max |diff| 0. With it:

- st7 + f5_v3haz vs st7: Δ +0.000077 (SE 0.000032, p 0.015);
- f5_v3 swapped for f5_v3haz: Δ +0.000012 (p 0.81).

f5_v3haz is f5_v3's inputs plus the haz block, which its own screen did not keep
(`docs/plan_beyond_u1.md`, "Results 2026-12-24 afternoon"). These replica numbers come from the
reviewer's computation and were not re-run as a committed script. The real stack_multi gives
st7ctl vs st7 Δ +0.000077 (p 0.015) in the R1 analysis (`tables/external_per_source.csv`, descriptive row),
the same value. The swap was built for real after the run as the stack st7hazswap (st7 with f5_v3 replaced
by f5_v3haz; `results/push/stack/st7hazswap/summary.json`). st7hazswap vs st7 gives Δ +0.000012 (SE 0.000050,
p 0.81). That is again the replica's value. st7x2rep vs st7hazswap gives +0.000001 (p 0.99)
(`results/revision/r1_followup/checks.json`, `stacks`).

## Post-run disclosures (2026-12-25)

1. **Amendment 3 was committed after the run that used it.** The analyse stage ran 2026-12-25 02:14-02:16 with
   the amended `analyse()` in the working tree: `results/revision_r1_analyse.log` prints the amended row labels,
   such as "vs st7ctl". The commit came at 02:27:48 (a0dcb7b). This breaks the pre-registration's rule that a
   change is committed before the run that uses it. No file time dates the working-tree edit. The evidence that
   the committed code is the code that ran: the `analyse()` and the config as committed in a0dcb7b, run on the
   same fit output, reproduce `tables/external_per_source.csv`, `tables/external_tost.csv` and
   `results/external_v2/summary.json` byte for byte (`scripts/revision/r1_repro_check.py` →
   `results/revision/r1_followup/repro_check_a0dcb7b.json`).
2. **Amendment 3's `results_seen` is incomplete.** It says that no pooled comparison had been computed. In fact
   this review (2026-12-24, about 22:15) had computed pooled comparisons on folds 1-2 (123,005 rows, 40 %), for
   example WoE (b) +0.00061 (SE 0.00023), WoE (a) −0.00027 (p 0.47), U1 +0.00053 (SE 0.00032), and arm deltas
   between −0.00016 and +0.0001. It also projected some of them to the full data
   ([R1_code_review_raw_20261224.txt](R1_code_review_raw_20261224.txt)). The authors saw these numbers. A
   dated `post_run_note` in amendment 3 records this. None of amendment 3's changes alters the margin, the arms,
   the label rules or the Holm family sizes. Change (1) swaps the tested stack contrast for a same-size control,
   motivated by the replica above on stacks that existed before R1.
3. **Two commit messages have wrong times; history was not rewritten.** 16298e1 says the analyse re-run was at
   "~02:40". The re-rendered files are dated 02:31 (`tables/external_per_source.csv` 02:31:25,
   `figures/external_forest_plot.png` 02:31:28). a0dcb7b says st7ctl was built "about 22:27";
   `results/push/stack/st7ctl/summary.json` is dated 22:28:38.
4. **Departures from the revision plan, all fixed before the run.**
   - R1.4 learners are single runs (amendment 2, for time). The plan (§R1.4) asked for 3 seeds.
   - The stack rows carry only the direct channel of the rebuilt block. The EXT_SOURCE imputers were not
     refitted (amendment 3 (2)).
   - The capacity reading is confounded. The learners differ in more than capacity, and the WoE (b) variable
     list is forced rather than selected.

## Post-run verification (2026-12-25)

Three reviewers checked the R1 outputs after the run.

- **Independent recompute.** It does not import the analysis code or `src.metrics`, and it rebuilds the TL2
  mask from the raw CSVs (`scripts/revision/r1_independent_check.py` → `results/revision/r1_followup/independent/`).
  - All 476 fields of `tables/external_per_source.csv` agree, including labels and Holm values (max abs diff
    3.3e-16; `check.log`, `comparison_all_fields.csv`).
  - The independent TL2 mask (91,849 rows) equals `covariates()` and `results/push/analysis/tl2_mask.npz`
    (`tl2_check.json`).
  - Parity with R3 arm I: max abs diff 1.1e-16 (`extras.json`).
- **Claims check.** 12 claims supported, 4 imprecise. The docs now use the corrected wording:
  - The WoE (b) 95 % CI lower bound is +0.00062 (0.000625).
  - The raw stack gain (st7x2add vs st7 +0.000072) is no larger than the same-size control's gain over st7
    (st7ctl vs st7 +0.000077).
  - Capacity: the only comparison labelled helps is the lowest-capacity learner, the WoE scorecard, in the
    variant with the external columns forced in. When its 30 variables are selected by seed-42 LightGBM gain
    with the external columns in the pool, no external column is selected in any fold
    (`results/external_v2/woe_top30_fold1-5.json`).
  - The arm TOST p-values are ≤ 2.52e-20.
- **Critic.** Caveats for the write-up, and an alternative explanation for WoE (b). The checks it ran are now
  one committed script (`scripts/revision/r1_followup_checks.py` → `results/revision/r1_followup/checks.json`,
  `checks.log`; exploratory and post hoc, saved predictions only). Section numbers below refer to that log.
  - The arm DeLong compares 10-seed bags. Bagging adds about +0.0014 AUROC to every arm [2].
  - The DeLong SE ignores seed variance. Adding the seed SD of the paired deltas keeps every arm's 90 % CI
    within [−0.00024, +0.00032], still inside ±0.001 [3].
  - "Equivalent" does not mean zero. It means |Δ| < 0.001, at the 90 % level.
  - On TL2 alone, U1 (90 % CI [−0.00011, +0.00121]) and WoE (a) ([−0.00029, +0.00102]) would be
    inconclusive; TL2 is descriptive [4].
  - WoE (b) is positive in all 5 folds (+0.00072, +0.00051, +0.00128, +0.00108, +0.00100) [5].
  - The varying rebuilt columns are fixed functions of internal keys. Each occupation column has one value per
    OCCUPATION_TYPE and is missing exactly when OCCUPATION_TYPE is missing. The region column is a one-to-one
    relabelling of REGION_RATING_CLIENT [9]. C_rebuilt therefore works as a built-in placebo arm.
  - **WoE (b), alternative explanation (proxy, not a refit) [9].** A cross-fitted second stage on the saved
    scorecard predictions reproduces 63 % of the +0.000918 gain.
    - The region column alone adds +0.000489 (p 5.4e-5), exactly as much as REGION_RATING_CLIENT itself.
      REGION_RATING_CLIENT is not in arm I's top-30 in any fold (`woe_top30_fold1-5.json`).
    - The five occupation-based columns add +0.000104 (p 0.11).
    - The six external columns on top of four internal analogues add −0.000036 (p 0.26).
    - Permuting the occupation → value lookup 20 times gives +0.000489 to +0.000715; the real columns rank 16th of 21.
    - Reading: the WoE (b) gain most likely comes from forcing a REGION_RATING_CLIENT-equivalent variable into a
      30-variable list that lacked it, not from external information. An exact refit control is pending.
  - Member and stack level [7, 8]:
    - f5_v3x2 vs f5_v3: +0.000078 (p 0.69); TL2 −0.00031 (p 0.42).
    - st7hazswap vs st7: +0.000012 (p 0.81).
  - The deployed models (U1, f5_v3, st7) correspond to I + All_legacy. The cf screen and the refit decision are
    push-pipeline decisions, not FB1 evidence.

Follow-ups that need approval (each above 30 min of CPU):
- Exact WoE (b) controls: refit the scorecard with REGION_RATING_CLIENT, or the region column, forced in. About
  36 min for arm I only, about 65 min with the indirect channel. Could also be added to R2 as a pre-registered
  amendment, since R2 encodes arm I per fold.
- U1 with more seeds (about 2.9 h).
- WoE (a) selection stability (49 min to 2.5 h).
- Channel decomposition (about 2.1 h).
