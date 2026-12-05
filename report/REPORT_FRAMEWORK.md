# REPORT_FRAMEWORK — section-by-section blueprint
- **Deliverable:** group_B_part_2_team_19_final_report.pdf, due 2026/12/22 23:59 (plan §0).
- **Source of truth:** report/latex/ (sections 01–09, appendix/progress_log.tex).
- **Companions:** FEEDBACK_LOG.md (Section 1), FIGURES_TABLES.md (IDs + format checklist), CLAIMS_EVIDENCE.md (claim → source → verified).
- **Built** 2026-12-05 on final-upgrade at 9e3336b. No post-fix full-data run existed; full runs await Checkpoint C and the 20% pilots were running.

Status values: ready / needs-result (waiting on a named run) / needs-writing / stale (contradicted by a later commit).
\resultpending counts (grep, 2026-12-05): 01=6, 02=10, 03=1, 04=9, 05=2, 06=27, 07=10, appendix=1, main.tex=2. Total 71; the target before submission is 0.
Run names: R1–R7 are the Checkpoint C full-data runs (audit/01 §3); U/F/S/G are the approved additions (audit/STATUS.md); Track A is the external-data rebuild.

## 1 講評回覆與修正說明 (01_feedback.tex)
- **1.1 sec:feedback-qa / tab:feedback-response.**
  - Purpose (official format p.2–3): every Instructor/TA/Student comment verbatim; concrete fix and its result; for items not adopted, reason + limitation + future direction; a location; no bare 「已修正」.
  - Key points: only template rows Q1–Q3 so far.
  - Evidence: FEEDBACK_LOG rows Q*.
  - Status: needs-writing (after 12/15).
- **1.2 sec:revisions / tab:revisions.**
  - Purpose: every addition or revision since the presentation, including self-initiated ones, each with reason, before/after, impact with numbers, and location.
  - Key points: pre-seeded rows R1–R6. R6 is stale (\planned{}, "uncommitted"); the fixes are committed in 2ec38a0, 478757c and 23ab5e2. Rebuild from git log final-presentation-v1..HEAD; the tag does not exist yet.
  - Evidence: FEEDBACK_LOG PE-01…PE-13.
  - Status: stale (R6) + needs-result (R1–R6) + needs-writing.

## 2 簡介 Introduction (02_introduction.tex)
- **2.1 Background:** 307,511 applicants, 8.07% default rate, six relational tables, 48,744 test rows. Status: ready.
- **2.2 Motivation:** pre-audit LB 0.76712 / 0.55194 / 0.50912 (user-reported) used as the symptom; external data must earn its place. Status: ready.
- **2.3 Aims A1–A4:** each mapped to C1–C3 and an experiment. Status: ready.
- **2.4 Challenges C1–C3 (official 「挑戰與貢獻」):** fig:intro-geometry (diagnostic), tab:intro-challenge-map. Status: ready; re-check tags at the freeze.
- **2.5 Contributions:** V1–V4 verified; V3's leakage-test result is pending (tests/test_leakage.py is untracked, Engineering track). E1–E6 pending: tab:res-ablation, sec:res-external, tab:res-lit, tab:res-kaggle, sec:res-extra. Status: needs-result.

## 3 問題設定 Problem Setting (03)
- **3.1 IPO, fig:ipo** (required by official p.4): the stacker box is stale ("Phase 2 in progress"). Relabel it "implemented, not evaluated". Status: stale.
- **3.2 One-sentence problem statement:** ready.
- **3.3 Data:** tab:problem-tables; 122/121 columns verified from the raw headers. It duplicates tab:datasets in Section 5. Add planned figure F-P01 (target counts). Status: ready.
- **3.4 Formal objective:** Eqs. pd, objective, decision. Status: ready.
- **3.5 Metrics:** tab:problem-metrics; DeLong numbers pending. Plan gap: plan §3.2 says "inner OOF", the code uses an inner 20% holdout, and the text states this accurately. Status: needs-result.

## 4 方法設計 Proposed Methods (04)
Official p.4–5: Data Understanding → Preparation → Modeling, each method part naming the challenge it solves; Deployment optional.
- **4.1 Data Understanding:**
  - Key points: imbalance, missingness (OCCUPATION 31.35%, sentinel in 55,374 rows), shift, class geometry.
  - Evidence: figures that duplicate Section 6; planned F-P02 (shift EDA).
  - Status: ready (U2 still \planned{}).
- **4.2 Preparation:**
  - Ready: relational/temporal windows (C2), folds (9ea4277), encoder / nt_mean_500 / OOF EXT regressors (C1, C3), scaling and weights (C3, c6c1e98).
  - External data: legacy result is an honest negative (tab:methods-legacy-external, duplicate of tab:res-ext-validity). Rebuild: ISCO-08/SOC draft mappings exist; Czech ILOSTAT and BLS OEWS planned; OECD regional as proxy only; Czech macro 2014–2018 as scenario only; no DAYS_* dates; no fabricated region join.
  - Status: needs-result (Track A validity table, legacy-vs-rebuilt ablation). macro_cze/metadata/download_manifest.json was absent.
- **4.3 Modeling:** distances (ready; metric-axiom audit is P2); balanced prototypes (ready); FL-Median (text accurate, needs-result R4 for medoid counts and profiles; full solver and λ_y-by-inner-fold planned); dual-manifold (ready); hybrid + calibrated stacker (ready, parity test 478757c not yet on full data); ablation design E0–E9 / G1–G3 (ready, 23ab5e2; matched-K and LOO planned). Deployment is optional: add only if app/demo_app.py loads the saved pipeline.
- **4.4 Lessons:** tab:methods-p001; needs-result (post-fix column from scripts/diagnose_prototypes.py). Switch the Kaggle SRC to tables/kaggle_submissions.csv.
- **4.5 Module→challenge map** (official p.5 highlights this): ready; promote to Evaluated after R1–R6.

## 5 實驗設定 Experimental Setting (05)
- **5.1 Datasets + checklist + citation** (official p.5). Status: needs-writing (licence, rebuilt sources, access dates / urldate).
- **5.2 Baselines:** P1–P5 in 9 configurations, all Re-implemented. Status: needs-writing (original metrics and IEEE references from the PDFs; tables/literature_baselines.csv) + needs-result (R1, R5).
- **5.3 Kaggle top-10:** ready.
- **5.4 Evaluation strategy:** folds.csv with 0.002 tolerance, inner 20% holdout, DeLong. Line 161 "being fixed in Phase 2" is stale. Add a cross-reference to the leakage table (T-P02). Repeated 3×5 CV optional. Status: needs-result / needs-writing.
- **5.5 Environment:** run_meta block. Status: needs-result (full-run env, wall-clock times, pinned requirements.txt).

## 6 實驗結果 Experimental Results (06)
Official p.6: figures and tables with interpretation, discussion and insights; Domain Expert Validation is optional (bonus).
- **6.1 Main comparison:** tab:res-main ← results_master.csv (R1–R2). needs-result.
- **6.2 Ablation:** tab:res-ablation (R4), plus matched-K and LOO (not yet in the runner); F-P04/F-P05. needs-result; line 43 is stale. Only a 5% smoke run exists; do not report it.
- **6.3 External:** validity table ready (full data). Rebuilt validity and ablation R3 needs-result; F-P06/F-P07.
- **6.4 Literature:** tab:res-lit (R5). needs-result.
- **6.5 Kaggle:** pre-audit rows (user-reported) are fine; post-fix R6 needs-result; line 207 is stale.
- **6.6 Geometry:** ready (diagnostic). Close the caption to-do.
- **6.7 Calibration / confusion / class-wise / errors / subgroups:** F-P08 to F-P11. needs-result.
- **6.8 Medoids:** F-P12 (E5/E6). needs-result.
- **6.9 U1–U3, F1–F4, S1–S5:** pilot directories exist for U1–U3 and F1–F3 (running). Label any pilot number "(pilot, 20% sample, fold 1)". needs-result.
- **6.10 Insights:** 1–4 verified; 5–7 pending.
- **6.11 Domain Expert Validation (Optional, Bonus):** needs-writing. Never present AI output as expert opinion.

## 7 總結與限制 Conclusion and Limitation (07)
- **7.1 Difficulties D1–D5:** stale (row 3 and D3 say uncommitted) and wrong (D2 count of 11 columns; "lowered" wording). See CLAIMS C7-04/05/06.
- **7.2 Summary:** needs-result; rewrite after the runs.
- **7.3 Limitations L1–L5:** L1 needs the P2 metric-axiom audit, L3 needs U2, L4 needs F1 (pilot directory exists).
- **7.4 Future work:** ready.
- **7.5 Final Thoughts (Optional):** needs-writing after the runs.

## 8 參考文獻 References (\printbibliography)
55 entries across 5 bib files.
- Duplicate keys: kaggle_hcdr_dataset and kaggle_hcdr_leaderboard (frame.bib + intro.bib); meth-ke2017lightgbm, meth-worldbank-cpi, meth-ilostat-earnings, meth-oecd-avwage (intro.bib + methods.bib).
- Same work under different keys: gower, delong, sun, ledoit, liu iforest, ke lightgbm, kaggle dataset and leaderboard, WB/ILOSTAT/OECD.
- No P1–P5 entries yet.
- Status: needs-writing (deduplicate, add P1–P5, add urldate).

## 9 組員分工 Work Distribution Chart
Each member fills in their own row; do not infer ownership from git. The official title is 「組員分工與各自執行細項」. Status: needs-writing.

## Appendix (progress_log.tex)
Stale: replace the uncommitted rows with 2ec38a0, 478757c and 23ab5e2 (all 2026-12-05); build_kaggle_tables.py is tracked; G0–G3 should be G1–G3; add 203e2b1, 4ebe4e0, 86358b0 and 9e3336b; update tab:app-checkpoint-c.

## Critical path
1. Fix the stale text (no runs needed).
2. Fill the 71 \resultpending lines from R1–R6 and the pilots' full runs.
3. Track A: rebuilt external validity table and ablation.
4. Writing: licence, P1–P5 bib entries and metrics, bib dedup, work distribution, student IDs on the cover, Final Thoughts, Section 1 after 12/15 and the tag.
