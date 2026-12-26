# R3 macro scenario overlay: review record (2026-12-24 to 2026-12-26)

Scope: `src/macro_overlay.py`, `scripts/revision/r3_fetch_worldbank.py`, the pre-specification
`configs/macro_overlay.yaml` (4994130; amendment 1 in 6819431) and the outputs `tables/macro_scenarios.csv`,
`figures/macro_scenario_ecl.{pdf,png}`, `results/revision/r3_macro/{summary.json,run.log}`.

There were four review rounds:
1. **Round 1 (2026-12-25 04:11–04:18 +0800).** A recompute reviewer re-derived every number from the raw files
   (R3-C1-xx).
2. **Round 2 (2026-12-26 morning).** A critic (R3-C2-xx) and a provenance auditor (R3-P2-xx) reviewed the outputs
   after amendment 1.
3. **Round 3.** A re-review after the first fix round (R3-R2-01, plus status updates on P2-01..05).
4. **Round 4 (2026-12-26 afternoon).** A final re-review (R3-R3-01, P2-01/02 still open, RV2-N1).

The reviewers' raw output is in the session workflow journals; this file is the record.

Outcome:
- **Numbers.** No estimate changed in any round.
  - Headline (CZE, primary satellite, st7): ECL at LGD 0.45 is 3.357 / 5.056 / 7.365 % of EAD (baseline /
    adverse / severe); probability-weighted 4.267 % (`results/revision/r3_macro/run.log`).
  - The only numeric change after run 1 is a deliberate blank: `scenario_weight_illustrative` on the 14
    `probability_weighted` rows (R3-C1-03, R3-C2-08).
- **Fixes.** Every should-fix finding is fixed or recorded here. The open notes are listed at the end.
- **Reproducibility.** On 2026-12-26 at 16:38:13 +0800 (08:38:13Z) the current source (`src/macro_overlay.py`, SHA-256
  cc4baeb635ff694a5ccdcb63bdc41cf969fb9073cb4cf59df8c6100e35de239b) was re-run into a scratch directory. It
  reproduced `tables/macro_scenarios.csv` (b13a5301..), the PDF (ada99b13..) and the PNG (205d14bd..) byte for
  byte, exit 0, 17.7 s. This closes RV2-N1: that reviewer could not re-run while R2 was running.

## Full account of who saw which R3 results, and when (R3-P2-01)

Amendment 1's `results_seen` (6819431, repeated in `summary.json` `pre_specification.amendments_at_run`) is
correct in what it says, but incomplete. Amendment 1 is not edited. This is the complete account. Every time
carries an explicit offset; +0800 is Asia/Taipei.

| when | who | what |
|---|---|---|
| 2026-12-25 03:33:09 +0800 (2026-12-24T19:33:09Z) | authors | Pre-specification committed (4994130): series npl FS.AST.NPER.ZS, unemployment, inflation; no R3 series downloaded, no fit. |
| 2026-12-24T19:39:03Z–19:39:59Z (03:39–03:40 +0800) | fetch script | First fetch set. FS.AST.NPER.ZS is rejected for all six countries (error 120 "Invalid value"); unemployment and CPI fetched (manifest entries and access times). |
| 2026-12-24T19:41:04Z–19:42:08Z (03:41–03:42 +0800) | build agent | Four World Bank API probe requests outside the fetch script, not in the manifest (R3-P2-03): indicator FS.AST.NPER.ZS → error 120; CZE FS.AST.NPER.ZS with source=2 → error 120; indicator FB.AST.NPER.ZS → one record, "Bank nonperforming loans to total gross loans (%)"; indicator SL.UEM.TOTL.ZS → one record. The responses and the two probe scripts are now in `results/revision/r3_macro/api_probes/`; `summary.json` `npl_code_history` lists them. |
| 2026-12-24T19:44:33Z–19:45:48Z (03:44–03:45 +0800) | fetch script | Second fetch set: FB.AST.NPER.ZS for six countries and three indicator metadata files (manifest last updated 19:46:20Z). |
| 2026-12-24T20:02:15Z, 20:03:55Z, 20:04:40Z, 20:08:29Z (04:02:15–04:08:29 +0800) | build agent | **Four scratch module runs** (test1–test4) with the pre-amendment config (sha256 b23d5ee07749). Each wrote the full outputs (56-row table, figure, summary). These are the first R3 results anyone saw. Compared with repository run 1, all 46 numeric columns are equal except ECL round-off in test1–test3 (max abs 5.7e-6 on values near 1e10); test4's CSV, PDF and PNG are byte-identical to run 1. |
| about 2026-12-25 04:05 +0800 (`indep_check.py` mtime 04:05:26 +0800) | build agent | Independent check of its own numbers. |
| 2026-12-24T20:08:47Z (04:08:47 +0800) | build agent | **Repository run 1** (first repository run; outputs in `results/revision/r3_macro/run1_before_amendment/`). |
| files dated 2026-12-25 04:08:01–04:11:23 +0800 | parallel R4 review agent | Read the R3 outputs and quoted the headline numbers in an IPO review issue: "pi_prime 0.0807 / 0.1293 / 0.2007; ECL at LGD 0.45 = 3.36 / 5.06 / 7.37 % of EAD" and "done in 7.2 s". |
| 2026-12-25 04:11–04:18 +0800 (scripts c1–c4) | recompute reviewer (round 1) | Re-derived every number. R3-C1-02 also gave the headline under the **alternative implementation choices**: CZE π′ adverse 0.127648 with ddof 0 (vs 0.129305), severe 0.196020 (vs 0.200728); CZE HAC SE 0.044893 with the n/(n−k) correction (vs 0.042325); SVK HAC SE 0.013254 with calendar-year lag pairs vs 0.013191 row-adjacent, DW 0.6803 vs 0.6921; 80 % approval 0.8000006504 with ≤ vs 0.7999973985 with strict <. |
| 2026-12-25 08:56:16 +0800 (00:56:16Z) | authors | Amendment 1 committed (6819431). (1) NPL code FB.AST.NPER.ZS. (2) It writes down the choices the first run had used: ddof 1, no small-sample correction, calendar-year pairs, ≤ for the cut-off. The authors had seen the alternatives' numbers (row above) before writing them down. The choices recorded are the ones the first run used, so no alternative was selected on its result. |
| 2026-12-25T00:57:53Z (08:57:53 +0800) | authors | Repository run 2, with the amended config (outputs in `results/revision/r3_macro/run2_after_amendment/`). |
| 2026-12-26T01:39:05Z (09:39:05 +0800), last kept fix-1 run | fix agent (round 2 fixes) | Review-fix run for R3-C2-xx / P2-xx (disclosures, flags, figure redesign). |
| 2026-12-26T01:47:39Z (09:47:39 +0800) | fix agent (round 3 fix) | Review-fix run for R3-R2-01 (notes text only). These are the current outputs. |

Earlier data on disk (R3-P2-09). The body of the 4994130 commit message says "It is written before any World
Bank series was downloaded". That is too broad. The World Bank CZE CPI and lending-rate series were already on
disk from an earlier phase (`data/external/macro_cze/raw/`). NPL and unemployment were not. The commit subject
("before any R3 download or fit") and the config header ("BEFORE any R3 series was downloaded") are accurate.
Commit history is not rewritten.

Household lending rate (R3-P2-05, R3-C2-11). Plan line 90 lists it as a candidate input. The pre-specification
(4994130, before any R3 download) does not use it, and no reason was recorded when that was decided. We do not
add a reason after the fact. Two facts bear on it, both recorded in `summary.json` `revision_plan_inputs_not_used`:
- The plan caps the satellite at 1–2 regressors, and the secondary model already uses two.
- The lending-rate series on disk are for CZE only, so they could not enter the five sensitivity countries'
  satellites.

## Run outputs and their equality (R3-P2-02)

The run chain, with hashes, is in `results/revision/r3_macro/run1_before_amendment/README.md`. All of it was
checked with pandas (exact equality, NaN = NaN) and SHA-256. Hashes are of the files as stored in git (LF line endings). A checkout with `core.autocrlf=true` converts the text files to CRLF, so check the hashes with `git show HEAD:<path> | sha256sum`.

- **Run 1 → run 2.** All 46 numeric columns equal; only the text column `assumptions` differs. PDF and PNG are
  byte-identical: `run1_before_amendment/sha_before.txt` = `run2_after_amendment/sha_after.txt` for PNG
  611642f8.. and PDF 6789eefc...
- **Run 2 → C2 fix run.** 45 of 46 numeric columns equal. `scenario_weight_illustrative` goes from 1.0 to NaN on
  the 14 `probability_weighted` rows. Column `u_scenario_outside_fit_range` is added. `notes` and `assumptions`
  change. The figure was redrawn.
- **C2 fix run → current.** All 46 numeric columns equal; only `notes` differs (12 rows: RUS primary, RUS
  secondary, KAZ primary).
- **Module source.** Neither the run-1 nor the run-2 source was kept. The current source is identified above by
  its SHA-256; the fetch script is `scripts/revision/r3_fetch_worldbank.py`, SHA-256
  652163a7bb6c4334151738a04b675afe64ca01db8a675f5ba56d55a74b2bb67f.

## Findings and what was done

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| R3-C1-01 | should fix | The NPL code was swapped in code (CODE_FIXES) without a committed amendment. | Amendment 1 (6819431) and re-run; `deviations_from_config` is now []. |
| R3-C1-02 | note | Four implementation choices filled gaps in the config (ddof, HAC correction, lag pairs, ≤ vs <); each was reproduced exactly. | Recorded in amendment 1 change (2). The alternatives' numbers were seen first; see the account above. |
| R3-C1-03, R3-C2-08 | note / should fix | `scenario_weight_illustrative` = 1.0 (the sum of the weights) on `probability_weighted` rows. | Blank (NaN) on those rows; the weights stay in the notes and in `portfolio.scenario_weights_illustrative`. |
| R3-C1-04, R3-C2-12 | note | Empty directory `data/external/macro_r3/processed/`. | Open: deleting it needs the owner's OK. It is harmless and git does not track it. |
| R3-C2-01 | should fix | The RUS and KAZ primary satellites are weak, and no output flags this. | Descriptive `weak_slope_flag` (nominal p ≥ 0.05 in the OLS t or HAC normal test; it selects nothing). Notes, a limitation, run.log markers, R² in every panel, "weak fit" lines in the RUS and KAZ panels. Flagged: RUS primary (R² 0.117), KAZ primary (0.173), RUS secondary (OLS test only). |
| R3-C2-02 | should fix | Residual autocorrelation and spurious-regression risk are not disclosed. | Limitation: DW 0.29–1.02 in the primary fits; R² above DW for CZE, SVK and POL; the 1-lag Newey-West SE may understate uncertainty, so no t or p is a significance test. |
| R3-C2-03 | should fix | Scenario design: the SD of the level includes trend, and severe extrapolates. | Column `u_scenario_outside_fit_range` (True on 8 severe rows: CZE, SVK, POL) and a limitation. |
| R3-C2-04 | should fix | The anchor assumption (training rate = rate at 2014–2018 unemployment) is not written down. | Assumption, limitation and caption clause; it cannot be checked, because the data have no dates. |
| R3-C2-05 | should fix | Event definitions: TARGET means payment difficulties, while NPL means 90+ days past due or unlikely to pay, and these are not comparable across countries. | Limitation, assumption and caption clause. |
| R3-C2-06 | should fix | Figure text too small at the report width. | Redrawn at 6.27 in; smallest font 7 pt. |
| R3-C2-07 | should fix | "no staging, lifetime PD, …" was ambiguous. | "no IFRS 9 staging, no lifetime PD, no discounting, no prepayment". |
| R3-C2-09, R3-P2-04 | should fix | Docstrings written before the amendment are stale. | Updated in both scripts; the summary key was renamed to `implementation_choices`. |
| R3-C2-10 | note | A label touched a gridline; the caption did not say that the LGD values are illustrative U8 cells. | The label collision is gone after the redesign (the round-3 and round-4 reviewers viewed the PNG). The "illustrative U8 cells" clause is **open**: it goes into the LaTeX caption in R7. The CSV `assumptions` column already says it. |
| R3-P2-01 | should fix | The `results_seen` account is incomplete. | This record (above) and STATUS. Amendment 1 is not edited; no amendment 2 was made. |
| R3-P2-02 | should fix | The evidence for run 1 and run 2 existed only in scratch. | Copied to `results/revision/r3_macro/run1_before_amendment/` and `run2_after_amendment/`, force-added. |
| R3-P2-03 | should fix | Four API requests are not in the manifest. | Disclosed in `summary.json` `npl_code_history` and in the fetch script. The responses are in `results/revision/r3_macro/api_probes/`. `data/external/` is unchanged. |
| R3-P2-05, R3-C2-11 | should fix / note | The household lending rate was dropped without a record. | Recorded as above; no reason is invented. |
| R3-P2-06 | note | CODE_FIXES is now a no-op, and it would let a run with the old code finish. | Kept, so that the pre-amendment run stays reproducible. A config that names FS.AST.NPER.ZS still makes both scripts report a deviation. |
| R3-P2-07 | note | Summary key label lagged behind the amendment. | Renamed. |
| R3-P2-08 | note | The config status is in the present tense ("no R3 series downloaded…"). | Not changed: changing it needs a config commit and a re-run. This record states the timeline. |
| R3-P2-09 | note | The 4994130 commit body overstates "before any World Bank series was downloaded". | Recorded above. |
| R3-P2-10 | note | `run.command` is hard-coded; there is no module hash; results/ is gitignored. | The current outputs come from the documented command. The module SHA-256 is recorded here. summary.json and run.log are force-added. |
| R3-R2-01 | should fix | The weak-slope note did not say which test raised the flag (RUS secondary is flagged by the OLS test only). | The notes name the test(s) and give both p-values; the limitation says "both tests" or "OLS t test only". Text only; figures byte-identical. |
| R3-R3-01 | should fix | The first draft of the run-1 README had false or uncheckable statements. | Rewritten as the full run chain, with explicit offsets and SHA-256 values. |
| R3-RV2-N1 | note | The round-4 reviewer did not re-run the module. | Re-run in scratch on 2026-12-26: byte-identical (see Outcome). |

## Open after R3

- The empty `data/external/macro_r3/processed/` directory (owner's OK needed to delete).
- The "LGD values are illustrative U8 cells" clause in the report caption (R7).
- The report text for R3 (R7). It must keep the scope labels: scenario only, not a model feature, not validated
  on labels, no IFRS 9 staging or lifetime PD.
