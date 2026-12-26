# R3 first repository run (before amendment 1)

The four data files here (`macro_scenarios.csv`, `summary.json`, `run.log`, `sha_before.txt`) are byte copies of
the outputs of the **first repository run** of the R3 module. They were kept in a scratch directory
(`run1_backup/`) and copied here on 2026-12-26 16:25 +0800 (provenance review findings R3-P2-02 and R3-R3-01).
The full account of who saw which R3 results, and when, is in `audit/R3_review.md`.

## Run chain (every time with an explicit offset)

| step | when | config | outputs kept |
|---|---|---|---|
| Config pre-specified, commit 4994130 | 2026-12-25 03:33:09 +0800 (2026-12-24T19:33:09Z) | - | - |
| Downloads (FS.AST.NPER.ZS rejected; FB.AST.NPER.ZS fetched) | 2026-12-24T19:39:03Z to 19:45:48Z (03:39:03 to 03:45:48 +0800) | 4994130 | `data/external/macro_r3/metadata/manifest.json` |
| Four scratch module runs, test1 to test4 | 2026-12-24T20:02:15Z, 20:03:55Z, 20:04:40Z, 20:08:29Z (04:02:15 to 04:08:29 +0800) | 4994130 (sha256 b23d5ee07749) | scratch only, not in the repository |
| **Repository run 1 (this directory)** | started 2026-12-24T20:08:47Z (04:08:47 +0800) | 4994130 (sha256 b23d5ee07749) | this directory |
| Amendment 1, commit 6819431 | 2026-12-25 08:56:16 +0800 (00:56:16Z) | - | - |
| Repository run 2 | started 2026-12-25T00:57:53Z (08:57:53 +0800) | 6819431 (sha256 008174207a07) | `../run2_after_amendment/` |
| Review-fix run, critic round C2 (last kept fix-1 run) | started 2026-12-26T01:39:05Z (09:39:05 +0800) | 6819431 | scratch only |
| Review-fix run, round R3-R2-01 (current outputs) | started 2026-12-26T01:47:39Z (09:47:39 +0800) | 6819431 | `tables/macro_scenarios.csv`, `figures/macro_scenario_ecl.{pdf,png}`, `../summary.json`, `../run.log` |

The scratch runs test1 to test4 used the pre-amendment config and wrote the full outputs. A reviewer's pandas
comparison against run 1 found all 46 numeric columns equal, except ECL round-off in test1 to test3 (largest
absolute difference 5.7e-6 on values near 1e10); test4's CSV, PDF and PNG are byte-identical to run 1.

## What changed between the kept runs

Checked with pandas (exact equality, NaN = NaN) and SHA-256 on 2026-12-26. Hashes are of the files as stored in git (LF line endings). A checkout with `core.autocrlf=true` converts the text files to CRLF, so check the hashes with `git show HEAD:<path> | sha256sum`.

- **Run 1 to run 2:** all 46 numeric columns equal; the only text column that differs is `assumptions` (run 1
  lists the FS -> FB code substitution as a deviation, because amendment 1 did not exist yet). The PDF and PNG are
  byte-identical: `sha_before.txt` (run 1) and `../run2_after_amendment/sha_after.txt` (run 2) give the same
  hashes, PNG 611642f8.. and PDF 6789eefc...
- **Run 2 to the C2 review-fix run:** 45 of 46 numeric columns equal. `scenario_weight_illustrative` goes from
  1.0 to blank (NaN) on the 14 `probability_weighted` rows. Column `u_scenario_outside_fit_range` is added. The
  text columns `notes` and `assumptions` change. The figure was redrawn.
- **C2 run to the current outputs:** all 46 numeric columns equal; only `notes` changes.
- **Run 1 to the current outputs**, therefore: shapes (56, 57) vs (56, 58); 45 of 46 numeric columns equal,
  `scenario_weight_illustrative` as above; the current figure hashes are PDF ada99b13.. and PNG 205d14bd...

## Source code

Neither the run-1 nor the run-2 module source was kept. The source that produced the current outputs is
`src/macro_overlay.py` with SHA-256 cc4baeb635ff694a5ccdcb63bdc41cf969fb9073cb4cf59df8c6100e35de239b, and the
fetch script is `scripts/revision/r3_fetch_worldbank.py` with SHA-256
652163a7bb6c4334151738a04b675afe64ca01db8a675f5ba56d55a74b2bb67f. Because the run-1 source was not kept, the
full difference cannot be shown. It includes at least the review additions listed in `../summary.json` under
`implementation_choices` (the entry beginning "Added after the R3 review": weak-slope flag,
`u_scenario_outside_fit_range`, blank `scenario_weight_illustrative`, R^2 in the figure panels, notes text).
