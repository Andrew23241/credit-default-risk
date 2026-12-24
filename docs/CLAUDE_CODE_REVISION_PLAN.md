# DSP Team 19 — Post-Q&A Revision Plan (External Data, Paper Reproduction, IPO, New Methods)

> **How to use:** save as `docs/CLAUDE_CODE_REVISION_PLAN.md`, then in Claude Code:
> `Read docs/CLAUDE_CODE_REVISION_PLAN.md and docs/CLAUDE_CODE_FINAL_PLAN.md. Follow the revision plan. Start with Phase R0 and stop at each checkpoint.`
> All hard rules of `CLAUDE_CODE_FINAL_PLAN.md` §2 still apply: no invented numbers, raw data read-only, fixed `folds.csv`, branch per change, labelled commits, ask before runs > 30 min.

---

## 0. Instructor / TA feedback this plan answers

| ID | Feedback (paraphrased) | Where it is answered |
|---|---|---|
| FB1 | External data is the weak point. Its use is not justified, and "helps / does not help" needs more experiments. | Phases R1–R3 |
| FB2 | The presentation and report lack an IPO diagram. | Phase R4 |
| FB3 | The paper-reproduction (論文復現) results must be added as baselines for comparison. | Phase R5 |
| — | Our own gaps found while reviewing the report | Phases R6–R7 |

Every FB row gets its own row in report Section 1.1 (source = Instructor/TA, verbatim comment, concrete change, result, location).

---

## Phase R0 — Read-only inventory (no edits)

1. List what exists for external data: `src/external_data.py`, the `ext2_` pipeline (commit 945aee3), `reports/external_data_audit.md`, `results/external_validity.csv`, run R3 outputs, `data/external/` (legacy and rebuilt), `data/external/macro_cze/raw/`.
2. List what exists for the literature baselines: `src/reproduce_papers.py` (9 configurations, run R5 was dropped), `tables/teammate_stage1_4/`, and whatever the teammate can share (OOF files, fold assignment, encoding code).
3. Time one default-LightGBM 5-fold run (300 trees, R3 configuration) and one fold of U1 on the current machine. All runtime estimates below are based on these two numbers.
- **Output:** `audit/R0_inventory.md`.
- **Checkpoint R0:** show the inventory and timings.

---

## Phase R1 — External data: make the claim statistically sound (FB1, part 1)

Goal: replace "R3 shows +0.00005, p = 0.86" (one seed; column subsampling alone moves AUROC by ~0.0004) with a claim that holds up under seed noise and an explicit equivalence test.

**R1.1 Per-source ablation (never run so far).** Arms on the fixed folds, same learner, same hyperparameters:
`I` (internal only) · `I+A` (macro/CPI) · `I+B_legacy` (ILOSTAT legacy) · `I+B_rebuilt` (ILOSTAT CZE + BLS occupation benchmarks) · `I+C` (OECD wage / cost of living) · `I+All_legacy` · `I+All_rebuilt`.
Drop row-constant columns from every arm before fitting, so they don't shift `colsample_bytree` (the confound noted in §6.3).

**R1.2 Seed replication.** Run each arm with **10 seeds** (default LightGBM, ~3–4 min per 5-fold run means about 7 arms × 10 seeds ≈ 4–5 h; confirm at Checkpoint R1). Report for each arm vs `I`:
- the mean Δ AUROC over seeds, with a 95% CI from the seed-paired differences;
- the DeLong test on the seed-averaged OOF predictions;
- the seed SD of each arm (noise floor).

**R1.3 Equivalence test (TOST).** Pre-register the margin **δ = 0.001 AUROC** (write it into `configs/external_equivalence.yaml` *before* running). Conclude:
- "helps" if the lower 95% bound of Δ > 0;
- "**equivalent to no effect**" if the 90% CI of Δ lies inside [−δ, +δ];
- "inconclusive" otherwise.
This turns "not significant" (absence of evidence) into "smaller than 0.001 AUROC" (evidence of absence), which is the statement the TAs asked for.

**R1.4 Learner dependence.** Repeat `I` vs `I+All_rebuilt` (3 seeds) for: logistic regression, the 30-variable WoE scorecard, U1 (1 seed, if time allows), and the st7 stack (re-stack only: add the external-augmented LightGBM as a member, or rerun the stack with it). Hypothesis: low-capacity models (LR, scorecard) cannot learn occupation-level wage effects from labels as easily, so external benchmarks may help them. Report Δ by model capacity.

- **Outputs:** `results/external_v2/` + `tables/external_per_source.csv`, `tables/external_tost.csv`, `figures/external_forest_plot.pdf` (Δ ± CI per arm and learner, with the ±δ band shaded).
- **Checkpoint R1:** show the run list and total estimated time before launching.

---

## Phase R2 — External data: show *where* and *why* it could matter (FB1, part 2)

Overall AUROC is the wrong place to look for value from external data in a 307k-row dataset: a GBDT learns occupation effects directly from the labels. Test the conditions under which external knowledge *should* help:

**R2.1 Label-scarce regime (most important).** Learning curve with vs. without the external features. Train on 0.5, 1, 2, 5, 10, 25% of each outer-training fold, using 5 random subsamples per fraction, and evaluate on the full outer-validation fold. Hypothesis: external priors substitute for labels when labels are few, as for a new lender or a new market segment. Report Δ(fraction) with CIs. A positive Δ at small n that shrinks to 0 at full n is a genuine, reportable justification.

**R2.2 Rare and missing categories.** Compute Δ on the subsets where the label-based encodings are weakest:
- occupations with < 1% of rows;
- `ORGANIZATION_TYPE` categories with < 500 rows;
- missing occupation, split into pensioner vs. not reported;
- the 2,200 applicants with no relational history (scored only from the application form);
- thin-file applicants.

Use paired DeLong within each subset.

**R2.3 External prior for target encoding (new method).** Use the external occupation wage benchmark as the *prior* of the smoothed target encoding, replacing the global mean $\bar p$ in Eq. (6): $TE(v) = (s_v + \alpha\,\hat p_{\text{ext}}(v)) / (n_v + \alpha)$. Here $\hat p_{\text{ext}}$ is a fold-locally fitted 1-D logistic map from the benchmark (log relative wage) to the default rate. This is a principled way for external data to enter the model, and it matters most for rare categories. Evaluate overall and on the R2.2 subsets.

**R2.4 Placebo and falsification tests.** These answer "is the external content doing anything, or is it just a relabelling of occupation?":
- (a) **Permutation placebo:** randomly reassign benchmark values across occupations (20 permutations). Compare the real Δ with the placebo distribution.
- (b) **Country sensitivity:** rebuild the occupation benchmark from 3–4 candidate countries (CZE, USA via BLS, plus 1–2 others available in ILOSTAT) and from a random mapping. If every version gives the same Δ, the specific external content carries no information.
- (c) **Same-cardinality noise:** a random 19-level feature mapped to occupation. It should match the external feature if the latter only relabels occupation.

**R2.5 Validity table for the rebuilt features** (pending in §4.2.5 and §6.3). Use the format of Table 18: distinct values, MI, univariate AUROC, Spearman with its internal base, coverage, and join confidence from the ISCO mapping. Merge Tables 6 and 18 into one table and cross-reference it (removes the duplication flagged in the report's own TODO).

- **Outputs:** `tables/external_learning_curve.csv`, `tables/external_subgroups.csv`, `tables/external_placebo.csv`, `figures/external_learning_curve.pdf`, `figures/external_placebo.pdf`.

---

## Phase R3 — External data: the use case where it *is* justified (FB1, part 3)

Macro series cannot be joined to applicants (no date, no country key). Their legitimate role in credit risk is **forward-looking PD adjustment**. IFRS 9 expected-credit-loss accounting requires reasonable and supportable forecasts of future economic conditions; the student should verify the exact paragraph (IFRS 9 §5.5.17) and cite it. Build this as a clearly labelled scenario module, not as a model feature:

1. **Satellite model.** From public annual series for the assumed country (World Bank: bank NPL ratio `FS.AST.NPER.ZS`, unemployment, CPI inflation; plus the household lending rate already downloaded), fit a small regression of logit(NPL ratio) on the macro variables. With ~15–25 annual points, keep it to 1–2 regressors and report its fit honestly.
2. **Scenarios.** Baseline / adverse / severe macro paths → scenario portfolio default rate $\pi'$ (anchored so that baseline = 8.07%).
3. **PD overlay.** Apply the existing I8 prior-shift correction (logit p′ = logit p + logit π′ − logit π) to the st7 (or U1) OOF PDs, then compute scenario ECL = Σ PD′ × LGD × EAD (EAD = `AMT_CREDIT`, assumed LGD from the U8 cells), the approval rate at a break-even PD rule, and the shift in the 80%-approval cut-off.
4. **Sensitivity.** Show the result for each candidate country of R2.4(b). Write the limitation plainly: the overlay cannot be validated against Home Credit labels because the data have no dates.

- **Outputs:** `src/macro_overlay.py`, `tables/macro_scenarios.csv`, `figures/macro_scenario_ecl.pdf`.

**Narrative for the report and slides (write it after R1–R3, using whatever the numbers say):** each external source → its join key → what it can add in principle → validity result → per-source effect under TOST → label-scarce and subgroup effect → placebo result → the role it is kept for (feature, prior, scenario overlay, or dropped). Give this its own top-level results subsection placed early (it is currently §6.3 of 21 subsections), and give it 2–3 slides.

---

## Phase R4 — IPO diagram (FB2)

The report has a §3.1 IPO subsection, but (a) both figures there are numbered "Fig. 3.1" (a LaTeX label clash), and (b) the slides have no IPO. Produce:

1. **`figures/ipo_overview.pdf/.png`** — one slide-ready diagram:
   - **Input:** `application_train/test` + 6 relational tables (row counts) + 3 legacy and the rebuilt external sources (each tagged with its join key: none / `OCCUPATION_TYPE` / scenario only).
   - **Process:** fixed 5-fold split → fold-local relational and temporal aggregation (C2) → fold-local encodings, neighbour target mean, observed-value scaling (C1, C3) → feature blocks v2 / ll / lpd / ll2 → 11 level-1 learners → cross-fitted logistic stack st7. Side branch: external validity audit → external features or TE prior (R2.3); macro → scenario overlay (R3). Prototype branch drawn dashed and labelled "evaluated, not in final model".
   - **Output:** PD per applicant → ranking (AUROC / PR-AUC) → approve/reject at the 80%-approval cut-off → calibration report → scenario ECL (R3) → Kaggle submission → explanations (SHAP, medoid profiles).
   - Label each process box with the challenge it addresses (C1/C2/C3), as the Common Issues require.
2. **`figures/ipo_final_model.pdf`** — the narrower st7 view (members, inputs, combiner), for §3.1's second figure. Give it a distinct label.
3. Keep the boxes and labels identical between the report figure and the slide, and generate both from one source (Mermaid or Graphviz in `figures/src/ipo.mmd` / `.dot`).

Draft Mermaid to start from (Claude Code must check every box against the code):
```mermaid
flowchart LR
  subgraph IN[Input]
    A[application_train 307,511 / test 48,744]
    R[6 relational tables<br/>bureau, bureau_balance, previous_application,<br/>POS_CASH, installments, credit_card]
    X[External: occupation wage benchmarks (key: OCCUPATION_TYPE)<br/>macro CPI / NPL / rates (scenario only)]
  end
  subgraph P[Process]
    F[Fixed stratified 5-fold split folds.csv]
    G[Fold-local relational + temporal aggregation  C2]
    E[Fold-local encodings, neighbour mean, scaling  C1 C3]
    B[Feature blocks v2 / ll / lpd / ll2  C2]
    L[11 level-1 learners: GBDTs, TabM, MLP, DAE,<br/>scorecard, no-EXT and history views, SEQ-MIL  C1]
    S[Cross-fitted logistic stack st7]
    V[External validity audit + TOST]
    M[Macro satellite model -> scenario prior pi']
  end
  subgraph OUT[Output]
    O1[PD per applicant + ranking]
    O2[Approve / reject at 80% approval]
    O3[Calibration, subgroup report]
    O4[Scenario ECL]
    O5[Kaggle submission]
  end
  A --> F --> G --> E --> B --> L --> S --> O1 --> O2
  R --> G
  X --> V --> E
  X --> M --> O4
  S --> O3
  S --> O5
```

---

## Phase R5 — Paper reproduction as a paired baseline (FB3)

The current state: our own R5 run was dropped; the teammate's suite uses different features, unconfirmed folds, no paired tests and no P1; Table 12 has every "original data / original metric" cell as TODO. Fix all of it:

**R5.1 Fill Table 12 from the PDFs.** For each paper P1–P5: full IEEE reference, original dataset(s), split/protocol, the reported metric with page/table number. If any paper used Home Credit, note it, because that paper becomes a candidate for the "Reproduced" label.

**R5.2 Two-step reproduction (the proper meaning of 論文復現).**
- *Step 1, fidelity:* where a paper's original dataset is public (e.g. UCI Taiwan default of credit card clients, German credit, Lending Club), rerun our implementation on *that* dataset with the paper's protocol and compare against the reported number. Label: **Reproduced** if within a stated tolerance (e.g. ±0.01 AUROC or the paper's own SD), **Partially reproduced** otherwise, **Not reproducible** if the data are not public.
- *Step 2, transfer:* run the same implementation on Home Credit under **our** protocol.

**R5.3 Run R5 on Home Credit, paired with our models.** Use `src/reproduce_papers.py` on `folds.csv`, all 307,511 rows, and two feature sets: (a) the U1 696-feature matrix (fair comparison of the *method*), (b) application-only (closer to what most papers use). Save OOF predictions. Then fix the known confounds:
- SMOTE: run on the full outer-training fold (numeric SMOTE after fold-local imputation), not the 40k cap; keep the 40k arm as a labelled ablation only.
- P1: implement One-Class SVM on y = 0 (on a subsample with a Nyström / RBF approximation if needed for CPU) + logistic boundary adjustment. Implement NSGA-II only if time allows; otherwise state that it was omitted.
- P2: the BMA-RUS adaptation, documented as an adaptation.

**R5.4 Paired comparison table.** One table: paper | method | label (Reproduced / Partially / Re-implemented) | original metric (own data) | our Home Credit OOF AUROC, PR-AUC, Brier, ECE | Δ vs U1 and Δ vs st7 with DeLong 95% CI and p. Keep the teammate's suite as a second, clearly separated block, paired too if they share OOF predictions with `SK_ID_CURR, fold`.

**R5.5 Slides.** One slide titled "Baselines from related papers (reproduced on Home Credit)" with this table and the st7 / U1 rows on top.

- **Checkpoint R5:** the run list with times (OC-SVM and full-fold SMOTE are the slow ones).

---

## Phase R6 — New methods not yet tried (pick by cost; each needs a fold-1 screen first)

Ranked by value for the report and cost on CPU:

| # | Method | Why | Cost |
|---|---|---|---|
| N1 | **st7 post-hoc analyses**: calibration (ECE, reliability), 80%-approval metrics, subgroup H7, prior-shift I8, conformal reject option F3, all on the st7 OOF | The final model currently has none of these (all done on U1 only), and a grader will notice | Minutes (no training) |
| N2 | **Distil st7 into one model**: a LightGBM student and an EBM / scorecard student trained on st7's cross-fitted OOF logits (soft labels) | One deployable, explainable model; reports how much of the stack's +0.014 survives | 1–2 h |
| N3 | **Matched-K E4 and table-level leave-one-out** (S2) | Both are still "pending" in §6.2. Leave-one-out also tells you which tables st7 needs | 2–4 h with default LightGBM |
| N4 | **Group-aware folds on the repeat-applicant key** (L4) | 79.6% of linked pairs are split across folds; test whether this inflates AUROC (default LightGBM, official vs. group folds) | ~10 min per run |
| N5 | **Medoid profiles** (§6.8, pending) | Your interpretability story needs at least 4–6 real-borrower medoids with cluster default rates | Minutes (from saved fits) or one E5 refit |
| N6 | **Domain expert validation** (bonus §6.21) | Validate 5–8 rules or insights (affordability ratios, the `DAYS_EMPLOYED` placeholder, bureau delinquency, medoids) against credit-risk literature, and ideally one finance-department student. Use the table format already sketched | Writing |
| N7 | **Repeated CV (3×5) for U1 vs. st7** | Confirms the headline gap is not a property of one split | Long (st7 requires re-running every member); do U1 vs. the best LightGBM member only if time is short |

Do **not** use pseudo-labelling or any training on test features: it breaks the "test set never used" rule stated throughout the report.

---

## Phase R7 — Report clean-up found in review

- Section 1.2: rows R1–R6 are pre-presentation fixes. Per the report's own TODO, move them to Section 4/6 or to the appendix, and fill 1.2 with the post-Q&A changes (this plan) and the push experiments (§6.19), which happened after the presentation.
- Remove all `[TODO]` and `[Result pending]` markers: student IDs (cover), work distribution (§9), the teammate's name (§5.2 and §6.4), licence text (Table 11), bibliography entries for P1–P5, and the external-source access dates.
- Duplicate bibliography entries: [3]/[33], [5]/[38], [11]/[22], [13]/[39], [14]/[40], [31]/[44], [32]/[42], and the two Kaggle leaderboard entries [4]/[34]. Merge them so each source has one key.
- Figure label clash in §3.1 (two "Fig. 3.1").
- Length: 160 pages, with the core story spread over 21 results subsections. Keep in the main body: main comparison, ablation, **external data (R1–R3)**, **paper baselines (R5)**, Q&A follow-ups, final stack, insights. Move pilots (§6.9–6.10), the extra beyond-AUROC analyses (§6.13–6.16) and the clustering revisit (§6.18) to an appendix, with a one-paragraph summary each in the main text.
- Update the Insights (§6.20) and the Conclusion with the new external and baseline results, and update the model card for st7 (N1).

---

## Report-back format
After each phase: files and commits, new numbers (each with its result file), whether any earlier claim changed, open risks, and the next decision needed. Update `audit/STATUS.md` and `report/FEEDBACK_LOG.md` (FB1–FB3 rows) as you go.
