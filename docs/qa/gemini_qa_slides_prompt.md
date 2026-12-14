# Prompt for Gemini: add Q&A slides to the Team 19 final deck

Copy everything below the line into Gemini. Attach the current deck and the six PNG figures listed under "Figures to attach".

Figures to attach (all in the repo under `docs/qa/figs/`):
- `qa_thin_file_auroc.png`
- `qa_shift_cv_vs_private.png`
- `qa_classweight_platt_h2.png`
- `qa_cash_subgroup.png`
- `qa_smote_auroc_vs_size.png`
- `qa_cost_80_cost_curves.png`

---

You are editing an existing presentation deck: "Credit Default Risk Prediction", Team 19, NYCU DSP 2026, 42 pages. Add **7 Q&A slides** at the end of the deck.
- **Placement:** after page 41 ("7. Work distribution chart") and before the References slide.
- The new slides become pages 42 to 48, and References moves to page 49.
- Do not change any existing slide.

## Rules (follow exactly)

1. **Numbers.** Copy every number exactly as written below: same digits, same decimals, same units. Do not round, recompute, convert or add numbers.
2. **No new claims.** Use only the bullets given below.
   - You may shorten a bullet by dropping words, but never drop a qualifier such as "PILOT", "descriptive only", "not significant", "(n.s.)", "estimate", "train OOF" or "no labels".
   - Do not add examples, interpretations or conclusions of your own.
3. **Style.** Keep the deck's existing style:
   - same template, fonts, colours, title position and bullet style as the Results slides (pages 32 to 38);
   - the same page-number position (bottom right);
   - English text, with the one-line question summary in Traditional Chinese.
4. **Title format.** `Q&A n: <short topic>`, using the titles given below.
5. **Layout of each answer slide:**
   - the title;
   - one line in a smaller or italic font starting "Q: " with the question summary;
   - 3 to 5 bullets (sub-bullets allowed);
   - the figure, if one is listed. Put it on the right half and keep its aspect ratio. Do not crop, recolour or redraw it.
   - a source footnote at the bottom in small font (about 9 pt), copied as given.
6. **Bold** only the numbers marked with ** below.
7. **Font size.** If text does not fit, reduce font size down to 14 pt for bullets. If it still does not fit, drop sub-bullets marked (optional), and only those.
8. **Pages.** Update page numbers so that the deck stays consecutive.
9. **Output.** Return the full list of new slides with their final page numbers, so we can check them.

## Slide 42 - Q&A overview

Title: `Q&A: Questions from the TAs`

A table with columns: # | Question (one line) | Answered on | Speaker

| # | Question (one line) | Answered on | Speaker |
|---|---|---|---|
| Q1 | 缺乏歷史紀錄的申請人，模型是否仍有良好表現？ | Q&A 1 | 李嘉盛 |
| Q2 | Train/Test 分佈偏移下如何確保泛化？是否做對抗驗證？ | Q&A 2 | 黃昱博 |
| Q3 | 六張表的提升在紀錄很少的人身上是否成立？ | Q&A 1 | 李嘉盛 |
| Q4 | 是否測試過「調參 U1 + Class weight + Platt」？ | Q&A 3 | 簡駿騏 |
| Q5 | 只看現金貸款：ECE 與 80% 核准率是否仍成立？ | Q&A 4 | 簡駿騏 |
| Q6 | SMOTE 為何 AUROC 下降但 ECE 不變差？ | Q&A 5 | 黃昱博 |
| Q7 | 80% 核准率下多抓多少違約？是否考慮不對稱成本？ | Q&A 6 | 李嘉盛 |
| Q8 | Platt 能修復 ECE，為何不用 Class weight？ | Q&A 3 | 簡駿騏 |
| Q9 | 完全沒有信用紀錄的人，模型是否仍能辨識風險？ | Q&A 1 | 李嘉盛 |

Footnote: `All numbers: pooled out-of-fold predictions, 307,511 applicants, fixed 5 folds, unless marked PILOT. Kaggle scores are descriptive only.`

## Slide 43 - Q&A 1: Thin-file and no-history applicants (Q1, Q3, Q9)

Q line: `Q: 缺乏信用紀錄的申請人，模型是否仍準確？六張表的提升是否仍成立？`

Bullets:
- U1 AUROC by history (overall **0.791**):
  - thin file, 1-2 records (n = 30,179): **0.790**;
  - no bureau file (n = 44,020): **0.783** [0.776, 0.789], slightly lower;
  - no record in any of the six tables (2,200 = 0.72% of train): **0.828** [0.799, 0.858], not worse (wide CI).
- Six-table gain (paired DeLong, same applicants): **+0.0127** for 1-2 records (p = 3e-12) vs **+0.0160** for all; with no records it is +0.0028 (n.s.), as expected, since every table feature is empty.
- No-history applicants are ranked from the application form plus external scores: EXT_SOURCE_2 is present for 99.2% of them. U1 is **+0.078** AUROC above the EXT average alone (p = 2e-9).
- At 80% approval, no-history applicants: 86.7% approved, 45% of their defaulters rejected (57% overall); 138 expected vs 157 observed defaults (n.s.).
- Limit: only 16 applicants have neither history nor an external score (0 defaults), so we cannot evaluate them. Labels exist only for granted loans.

Figure: `qa_thin_file_auroc.png`

Footnote: `Source: results/findings/qa_thin_file/20261214T000000Z/ (groups.csv, deltas.csv, univariate.csv); ablation OOF results/runs/20261205T065127Z_ablation_e0_e9/`

## Slide 44 - Q&A 2: Train/test shift and adversarial validation (Q2)

Q line: `Q: Cash/Revolving 90.5/9.5 → 99.1/0.9，如何確保泛化？是否做對抗驗證？`

Bullets:
- Yes. Adversarial validation, train vs test:
  - PILOT (20% sample, 1 fold): AUROC 0.960;
  - full data (5-fold CV, 120 application columns, post-hoc): **0.890**, and **0.934** with six table-coverage flags.
- Contract type is not the driver:
  - without NAME_CONTRACT_TYPE: **0.888**;
  - Cash loans only: **0.884**;
  - (optional) without the top-10 shifted columns (loan amounts, bureau-request counts): 0.680.
- We did not adapt the model to the test set. We used leakage-free fixed-fold CV and a CV-only selection rule, then checked post hoc whether the shift hurts ranking.
- The shift barely moves U1's ranking:
  - Cash **0.790** / Revolving **0.782** AUROC;
  - reweighted to the test contract mix: 0.7901 vs 0.7906;
  - reweighted to the test table coverage: -0.004 (slide 37).
- Kaggle (descriptive only): every post-fix submission has private within 0.0067 of CV; U1 private **0.79078** vs CV **0.79056**. Adversarial importance weights lowered AUROC by 0.024 (PILOT), so they were not adopted.

Figure: `qa_shift_cv_vs_private.png`

Footnote: `Source: results/findings/qa_shift_adversarial/20261214T000000Z/summary.json; pilot results/smoke/20261205T054723Z_pilot_u2_train_test_shift/; tables/kaggle_submissions.csv`

## Slide 45 - Q&A 3: Class weight + Platt scaling (Q4, Q8)

Q line: `Q: Class weight + Platt 的 ECE 可修復至 0.0022，為何不用？是否測過調參 U1 + Class weight + Platt？`

Bullets:
- Not before the final model: U1 was tuned without weights. For this Q&A we ran a PILOT (20% sample, 5 folds). The full-data run is not done.
- Slide 35 mixes two fits: AUROC from the full refit, "ECE after Platt" from an 80% refit. On the 80% refit the +0.0009 does not replicate (0.7829 vs 0.7830).
- H2, full data: class weight + Platt lowers ECE by only **0.0003** (0.0022 vs 0.0025), but Brier is **worse in 5/5 folds** (0.06627 vs 0.06611).
- PILOT, tuned U1: class weight + Platt AUROC **0.7700** vs plain U1 **0.7708** (p = 0.31); ECE 0.0028 vs 0.0022. No consistent gain.
- Why no class weight: there is no reproducible ranking gain, and it needs an extra calibrator, held-out data and monitoring. U1 is already calibrated: ECE **0.0016** (seed 42) / **0.0020** (bag).

Figure: `qa_classweight_platt_h2.png`

Footnote: `Source: results/findings/h2_full_pooled/; results/findings/qa_h2_recheck/20261214T000000Z/summary.json; PILOT results/findings/qa_u1_classweight_platt_pilot20/20261214T000000Z/summary.json; tables/main_metrics_full.csv`

## Slide 46 - Q&A 4: Cash-loan subgroup: calibration and approval (Q5)

Q line: `Q: 只看現金貸款，ECE 是否仍接近 0.002？同一門檻核准率是否仍接近 80%？`

Bullets:
- Premise: slide 37's -0.004 comes from table coverage (bureau_balance 30.0% train vs 86.8% test), not from contract type. Reweighting to the test contract mix gives only **-0.0004**.
- Cash loans, train OOF (278,232 rows): ECE **0.0018** vs 0.0020 overall (Revolving 0.0040); mean PD 0.0826 vs observed 0.0835. This is partly built in, because Cash is 90.5% of train.
- Same 80% cut-off (PD < 0.119): train Cash approval **79.1%**, overall 80.0%. Cash loans default more often (8.3% vs 5.5% Revolving).
- Kaggle test (no labels): the same cut-off approves **81.4%** of Cash applicants. Test Cash mean PD is 0.0738 vs 0.0826 in train OOF.
- Test ECE cannot be computed without test labels. To hold 80% approval, re-estimate the cut-off from new applicants' score quantiles (label-free).

Figure: `qa_cash_subgroup.png`

Footnote: `Source: results/findings/qa_cash_subgroup/20261214T000000Z/ (group_metrics.csv, approval.csv, reweighting.csv, train_vs_test_pd.csv); results/findings/h5_shift_coverage_full/`

## Slide 47 - Q&A 5: Why SMOTE loses AUROC but keeps ECE low (Q6)

Q line: `Q: SMOTE 的 AUROC 下降 0.0155 但 ECE 不變差，是合成方式還是 40k-row cap 造成？`

Bullets:
- The -0.0155 is the 40k-row cap: with no resampling on the same 40k rows, AUROC already drops **-0.0182** vs the full fold.
- SMOTE itself at 40k: **+0.0028** (significant in 1/5 folds); at 120k: -0.0002 (n.s.). So SMOTE does not hurt, but it does not help either.
- AUROC follows the number of real rows: 0.7659 (40k), 0.7782 (120k), 0.7842 (246k).
- Low ECE (0.0046): the trees isolate the synthetic rows. Real vs synthetic AUROC is **1.000**, and synthetic rows get PD 0.996. Real applicants' mean PD moves only from 0.074 to 0.081 (class weight on the same 40k: 0.29).
- Two separate causes: AUROC loss from the cap, low ECE from synthetic-row isolation. Neither means SMOTE calibrates.

Figure: `qa_smote_auroc_vs_size.png`

Footnote: `Source: results/findings/qa_smote_control/20261214T000000Z/ (pooled_delong.csv, pooled_arms.csv, summary.json); results/findings/h2_full_pooled/`

## Slide 48 - Q&A 6: Defaulters caught at 80% approval and asymmetric costs (Q7)

Q line: `Q: 80% 核准率下，最終模型比預設 LightGBM 多抓多少違約？是否考慮不對稱成本？`

Bullets:
- At 80% approval (cut-off from the other folds' scores, no labels): U1 rejects **14,246** of 24,825 defaulters vs **13,975** for default LightGBM, i.e. **+271** [191, 350], or **+88 per 100k** applicants. U1 is ahead in all 5 folds.
- Sensitivity 56.3% → 57.4% (+1.1 pp; 1.9% more defaulters caught). Default rate among approved: 4.41% → 4.30%.
- Asymmetric costs (report U8: LGD x credit for an approved defaulter vs margin x credit for a rejected good applicant): U1 earns **+46.9 M to +93.2 M** more cross-fitted profit in all 4 assumed cells; every CI > 0.
- Cost ratio c = 1, 3, 5, 10, 20 (added for Q&A): U1 has the lower expected cost at every c. c moves the optimal approval rate (99% → 52%), not the model ranking.

Figure: `qa_cost_80_cost_curves.png`

Footnote: `Source: results/findings/qa_cost_80/20261214T000000Z/ (approve80_counts.csv, diffs_vs_default_lgbm_bootstrap.csv, asymmetric_cost.csv); results/runs/20261205T161458Z_u8_profit_curve_full/profit_diffs_bootstrap.csv`

## Final check before returning

- 7 new slides (pages 42 to 48), References on page 49, no other slide changed.
- Every number on the new slides appears in this prompt exactly as written.
- Every "PILOT", "n.s.", "no labels", "descriptive only" and "post-hoc" qualifier from this prompt is still present.
