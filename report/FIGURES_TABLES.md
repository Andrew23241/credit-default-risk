# FIGURES_TABLES — figure and table registry, plus the NYCU formatting checklist

Built on 2026-12-05 from `report/latex/**/*.tex` (every `\label{fig:…}` / `\label{tab:…}`), `report/latex/figures/`, `results/figures/` and `results/smoke/`. Slide numbers are **TBD**: `audit/02_final_slide_blueprint.md` did not exist when this registry was written. Fill the slide column from it.

Status legend:
- **valid**: produced by post-audit code and usable as labelled.
- **diagnostic**: valid, but from a sampled run; must be labelled "(diagnostic, 20% sample, fold 1)".
- **superseded**: pre-audit output of the buggy pipeline. Do not use as a result.
- **pending**: the generating run has not happened yet.
- **planned**: no generating script yet.

## 1. Figures currently in the report

| ID | Caption (short) | Generating script | Data source | Report section | Slide # | Status |
|---|---|---|---|---|---|---|
| `fig:ipo` | IPO view of the pipeline (dashed = planned) | TikZ inline in `sections/03_problem_setting.tex` | code structure (`src/`) | 3 `sec:problem-ipo` | TBD | valid. The dashed stacker box ("Phase 2 in progress") is stale: the cross-fit stacker is committed (478757c, 23ab5e2) but not evaluated. Redraw at the freeze. |
| `fig:intro-geometry` | Class-geometry diagnostic: kNN default share; mutual-10-NN components | `scripts/class_geometry.py` | `results/smoke/20261205T003541Z_class_geometry/fig_geometry_knn_components.png` (copy in `report/latex/figures/`) | 2 `sec:intro-challenges` | TBD | diagnostic. **Duplicate:** the same PNG is also used in `fig:methods-geometry-knn` and `fig:geom-knn`. Keep one. |
| `fig:methods-geometry-pca-lda` | PCA scatter, LR AUROC vs #PCs, LDA projection | `scripts/class_geometry.py` | `…/fig_geometry_pca_lda.png` | 4 `sec:methods-understanding` | TBD | diagnostic. **Duplicate** of `fig:geom-pca-lda`. |
| `fig:methods-geometry-knn` | Neighbourhood structure | `scripts/class_geometry.py` | `…/fig_geometry_knn_components.png` | 4 `sec:methods-understanding` | TBD | diagnostic; duplicate (see above) |
| `fig:geom-pca-lda` | PCA and LDA views of validation rows | `scripts/class_geometry.py` | `…/fig_geometry_pca_lda.png` | 6 `sec:res-geometry` | TBD | diagnostic. Panel layout checked against the image on 2026-12-05: PCA scatter, LR AUROC vs leading PCs with the LDA dashed line, LDA histogram with Fisher ratio 0.438. The caption matches, so the `\todo` in 06_results.tex can be closed. |
| `fig:geom-tsne` | t-SNE (3,000 non-default, up to 1,000 default) + anomaly-percentile density | `scripts/class_geometry.py` | `…/fig_geometry_tsne_outlier.png` | 6 `sec:res-geometry` | TBD | diagnostic. The legend was read from the image and matches the caption. |
| `fig:geom-knn` | kNN default share; mutual-10-NN components vs null | `scripts/class_geometry.py` | `…/fig_geometry_knn_components.png` | 6 `sec:res-geometry` | TBD | diagnostic; duplicate (see above) |

## 2. Tables currently in the report

Tables are numbered in source order. "Data source" is the file the cells come from, per the `% SRC` comments.

| ID | Caption (short) | Generating script | Data source | Report section | Slide # | Status |
|---|---|---|---|---|---|---|
| `tab:feedback-response` | Response to feedback (Q&A) | manual | `report/FEEDBACK_LOG.md` | 1.1 | — | pending (12/15) |
| `tab:revisions` | Additions/revisions since the presentation | manual | `git log final-presentation-v1..HEAD`, FEEDBACK_LOG pre-emptive rows | 1.2 | — | pending. Row R6 is stale (see CLAIMS_EVIDENCE C1-12). |
| `tab:intro-challenge-map` | Challenges → modules → experiments | manual | `audit/STATUS.md`, code | 2 | TBD | valid; re-check tags at the freeze |
| `tab:problem-tables` | Home Credit tables and row counts | `src/eda.py` (pre-audit run) | `results/eda/eda_summary_stats.csv`; test count from `reports/external_data_audit.md` §1.2 | 3 | TBD | valid. These are raw-file row counts and do not depend on the bug. **Duplicate** of `tab:datasets`. |
| `tab:problem-metrics` | Evaluation metrics | manual | `src/metrics.py` | 3 | TBD | valid |
| `tab:methods-legacy-external` | Legacy external features (validity audit) | `scripts/audit_external_validity.py` | `results/external_validity.csv` | 4 | TBD | valid (full data). **Duplicate** of `tab:res-ext-validity` (TODO in 06_results.tex). |
| `tab:methods-ablation` | Ablation stages E0–E9, G1–G3 | manual | `src/ablation_experiments.py`, `config.yaml` | 4 | TBD | valid (design) |
| `tab:methods-p001` | P0-01 diagnosis probes (pre-fix) | sandbox `diag_proto.py` (not in repo); post-fix rerun via `scripts/diagnose_prototypes.py` | `audit/00_repo_map.md` §4(c) | 4 | TBD | diagnostic, pre-fix by design. The post-fix column is pending (re-run `scripts/diagnose_prototypes.py`). |
| `tab:methods-challenge-map` | Module → challenge → status | manual | `audit/STATUS.md`, `git log` | 4 | TBD | valid. Re-check tags at the freeze. |
| `tab:datasets` | The seven Home Credit tables | `src/eda.py` | `results/eda/eda_summary_stats.csv`; plan §0 | 5 | TBD | valid; duplicate (see above) |
| `tab:dataset-checklist` | Dataset checklist | manual | plan §0, audit R3.1-2 | 5 | TBD | needs-writing (licence TODO) |
| `tab:lit-baselines` | Literature baselines, labels | manual | `src/reproduce_papers.py`; paper PDFs (TODO) | 5 | TBD | needs-writing (original metrics from the PDFs) |
| `tab:kaggle-top10` | Kaggle private LB top-10 | `scripts/build_kaggle_tables.py` | `tables/kaggle_top10_private_lb.csv` | 5 | TBD | valid (user-confirmed 2026-12-03) |
| `tab:env` | Computing environment | `src/results_log.py` (env_info) | `results/smoke/20261205T003541Z_class_geometry/run_meta.json` | 5 | TBD | valid; replace with the full-run env block |
| `tab:res-main` | Main comparison | `src/run_experiments.py` → `results/results_master.csv` | — | 6 | TBD | pending (R1–R2) |
| `tab:res-ablation` | Ablation E0–E9, G1–G3 | `src/ablation_experiments.py` | `ablation_e0_e9.csv` (official run dir) | 6 | TBD | pending (R4). Only a 5% smoke run exists (`results/smoke/20261205T010136Z_ablation_e0_e9/`); do not report it. |
| `tab:res-ext-validity` | External-feature validity (full data) | `scripts/audit_external_validity.py` | `results/external_validity.csv`, `results/external_validity_env.json` | 6 | TBD | valid |
| `tab:res-lit` | Literature baselines on Home Credit | `src/reproduce_papers.py` | — | 6 | TBD | pending (R5). `results/paper_reproduction_comparison.csv` is pre-audit and superseded. |
| `tab:res-kaggle` | Kaggle late submissions | `scripts/build_kaggle_tables.py` | `tables/kaggle_submissions.csv` | 6 | TBD | pre-audit rows valid as user-reported; post-fix rows pending (R6) |
| `tab:res-geometry` | Class-geometry diagnostics | `scripts/class_geometry.py` | `…/class_geometry_summary.csv` | 6 | TBD | diagnostic |
| `tab:conclusion-difficulties` | Difficulties, root causes, fixes | manual | audit files, `git log` | 7 | TBD | valid, but row 3 ("In progress (uncommitted)") is stale: 2ec38a0 / 478757c / 23ab5e2 |
| `tab:work-distribution` | Work distribution | manual (team) | team records | 9 | last slide | needs-writing |
| `tab:app-commit-log` | Commit log | manual | `git log` | Appendix | — | stale. The "uncommitted" rows are now 2ec38a0, 478757c, 23ab5e2. "G0–G3" should read G1–G3. |
| `tab:app-checkpoint-c` | Checkpoint C additions | manual | `audit/STATUS.md` | Appendix | — | stale. G1–G3 are committed (23ab5e2), and pilot directories now exist for U1–U3 and F1–F3. |

## 3. Existing figures outside the report

| File | Generating script | Status | Reason |
|---|---|---|---|
| `results/figures/fig1_calibration_curves.png` | `src/visualize.py` / posthoc (pre-audit) | **superseded** | Built from Hybrid/Dual OOFs that were later overwritten (audit/00_repo_map.md §5). The models were pre-fix. |
| `results/figures/fig2_external_data_ablation.png` | pre-audit | **superseded** | Orphaned: its source table is gone, and the external-ablation spread is a colsample artefact (audit/external_data_validity.md §6). |
| `results/figures/fig6_thin_file_subgroup_comparison.png` | pre-audit posthoc | **superseded** | Pre-fix OOFs (audit/00_repo_map.md §5). |
| `results/figures/fig7_business_loss_curve.png` | pre-audit posthoc | **superseded** | Same as above. |
| `results/figures/fig_reproduction_comparison.png` | pre-audit `reproduce_papers.py` | **superseded** | `paper_reproduction_comparison.csv` is UNVERIFIED and pre-audit (audit/00_repo_map.md §5). |
| `results/figures/eda/fig_eda1_target_and_missingness.png` | `src/eda.py` (12-02) | **superseded until re-run** | Marked UNVERIFIED in audit/00_repo_map.md §5: `data_loader` changed after the run. The filename is misleading: it shows missingness only, with no class counts (audit R3.3-1). |
| `results/figures/eda/fig_eda2_outliers_and_distributions.png` | `src/eda.py` | superseded until re-run | as above |
| `results/figures/eda/fig_eda3_external_data_eda.png` | `src/eda.py` | **superseded** | Shows the legacy external features. Replace with the Track A rebuilt-source EDA. |
| `results/figures/eda/fig_eda4_correlation_heatmap.png` | `src/eda.py` | superseded until re-run | as above |
| `results/figures/eda/fig_eda5_iconic_features_default_rates.png` | `src/eda.py` | superseded until re-run | as above |
| `results/smoke/*pilot_*` (U1–U3, F1–F3) | `scripts/pilots/*.py` | pending | Pilots are running (concurrent workflow) and produce no figures yet. Numbers are 20% / fold-1 pilots, not results. |

## 4. Planned figures and tables

The generating script is TBD unless named.

| ID (proposed) | Caption (proposed) | Generating script | Data source | Report section | Slide # |
|---|---|---|---|---|---|
| F-P01 | Target distribution with counts (282,686 / 24,825 implied by audit R3.3-1) | TBD (`src/eda.py` re-run or `src/make_figures.py`) | `data/raw/application_train.csv` | 3 / 5 | TBD |
| F-P02 | Train vs test shift: contract mix, EXT_SOURCE missingness, credit-to-income KS | train/test shift EDA script (Engineering track; name TBD) | raw train/test | 4 Data Understanding / 6 U2 | TBD |
| F-P03 | Adversarial-validation importance (U2) | `scripts/pilots/u2_train_test_shift.py` → full run TBD | `…pilot_u2_train_test_shift/adversarial_gain_importance.csv` (pilot) | 6 `sec:res-extra` | TBD |
| F-P04 | Ablation ladder ΔAUROC with 95% CI (forest plot) | `src/make_figures.py` (planned, audit R3.6-11) | `ablation_e0_e9.csv`, `results/oof/` | 6 `sec:res-ablation` | TBD |
| F-P05 | Matched-K fixed vs FL-Median | TBD | ablation run | 6 | TBD |
| F-P06 | External ablation: legacy vs rebuilt, Internal / +A / +B / +C / +All | TBD | external-ablation run R3 | 6 `sec:res-external` | TBD |
| F-P07 | Rebuilt external-source EDA (occupation benchmark, income-plausibility ratio) | Track A scripts (`scripts/external/`) | rebuilt `data/external/<new subfolders>` | 4 / 6 | TBD |
| F-P08 | Reliability curve + ECE of the selected model | `src/make_figures.py` | post-fix OOF | 6 `sec:res-diagnostics` | TBD |
| F-P09 | Pooled confusion matrix at the inner-holdout thresholds | `src/make_figures.py` | post-fix OOF + thresholds in `results_master.csv` | 6 | TBD |
| F-P10 | Subgroup AUROC (gender, age band, contract, thin-file) | TBD | post-fix OOF | 6 | TBD |
| F-P11 | SHAP summary of the selected GBDT | TBD (`shap` is in requirements but unused, audit R3.5-8) | full-run model | 6 | TBD |
| F-P12 | Representative medoid profiles (table) | TBD | E5/E6 run | 6 `sec:res-medoids` | TBD |
| F-P13 | F2: AUROC with/without EXT_SOURCE, overall vs thin-file | `scripts/pilots/f2_ext_source_dependence.py` → full TBD | pilot `subgroups.csv` | 6 | TBD |
| F-P14 | F3: automatic-decision share vs target error level | `scripts/pilots/f3_conformal_reject.py` (untracked, in progress) | pilot | 6 | TBD |
| F-P15 | F4: interpretability ladder (WoE LR, monotone LGBM, EBM) | TBD | F4 run | 6 | TBD |
| F-P16 | CV vs Kaggle public/private, with the top-10 band | TBD | `tables/kaggle_submissions.csv`, `tables/kaggle_top10_private_lb.csv` | 6 `sec:res-kaggle` | TBD |
| T-P01 | `tables/literature_baselines.csv` (paper metric vs ours, label) | TBD | paper PDFs + R5 | 5 / 6 | TBD |
| T-P02 | Leakage table (P0-03) as a report table | manual | `audit/01_audit_report.md` §2 | 4 or appendix (TODO in 05) | TBD |

## 5. NYCU formatting checklist

Source: `docs/course/2026Fall-DSP-Term-Project-Report-Format.pdf`, p.2 編輯說明, read on 2026-12-05. "Implemented in" means where `report/latex/main.tex` handles the rule. Every box is still to be ticked on the compiled PDF.

| # | Rule (official wording, p.2) | Implemented in | Check on the final PDF |
|---|---|---|---|
| 1 | 內文字體大小為 12: body 12 pt | `\documentclass[12pt]` | [ ] |
| 2 | 中文請使用標楷體: Chinese in 標楷體 | `\ReportCJKFont{DFKai-SB}`, with BiauKai and AR PL UKai fallbacks | [ ] confirm in the PDF font list. On Overleaf, upload `kaiu.ttf` or it falls back (report/latex/README.md). |
| 3 | 英文及數字請使用 Times New Roman: English and digits in Times New Roman | `\ReportLatinFont`, with TeX Gyre Termes as fallback | [ ] confirm; on Overleaf the fallback is a Times clone |
| 4 | 段落第一行空 2 字元: 2-character first-line indent | `\parindent=2em`, `indentfirst` | [ ] |
| 5 | 表格及圖表須有標題且置中: every table and figure is captioned and centred | `caption` package, `justification=centering` | [ ] no uncaptioned float (TikZ IPO included) |
| 6 | 表格標題在上: table caption above | caption before `tabular` in every table | [ ] |
| 7 | 圖表標題在下: figure caption below | caption after `\includegraphics` | [ ] |
| 8 | 全文不限頁數: no page limit | — | n/a |
| 9 | Optional items marked; all other sections and required items present | Sections 1–9 in official order; Section 1 before the Introduction | [ ] |
| 10 | Section 1 placed before the Introduction, item-by-item replies, no bare 「已修正」/「已補充」 (p.2–3) | `01_feedback.tex` | [ ] |
| 11 | Section titles match the template (e.g. 9 is 「組員分工與各自執行細項 (Work Distribution Chart)」) | `09_work_distribution.tex` uses the short 「組員分工」 | [ ] decide whether to use the full official title |
| 12 | Section 4 follows Data Understanding → Preparation → Modeling, and each method names the challenge it solves (p.5) | `04_methods.tex` | [ ] |
| 13 | Section 5 includes the dataset checklist and a dataset citation or Kaggle link (p.5) | `tab:dataset-checklist` | [ ] licence TODO |
| 14 | Section 3 includes an Input / Process / Output figure and a one-sentence problem statement (p.4) | `fig:ipo`, `sec:problem-statement` | [ ] |
| 15 | Cover page: 115 學年度 第一學期, 數據科學專題, Term Project Final Report, 第＿組, student ID and name per member (p.1) | `main.tex` cover | [ ] fill student IDs |
| 16 | Remove the editing note (「編輯說明，繳交時請刪除本說明」) | not copied into the LaTeX | [ ] |
| 17 | No red or orange text left: `\todo` and `\resultpending` return nothing (report/latex/README.md) | grep | [ ] 71 `resultpending` occurrences on 2026-12-05 |
| 18 | File name `group_B_part_2_team_19_final_report.pdf` (plan §0) | — | [ ] |
