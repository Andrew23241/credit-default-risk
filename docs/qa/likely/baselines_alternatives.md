# Likely live questions: baselines and alternatives ("why did / didn't you try X?")

- **Lens:** `baselines_alternatives`. The instructor asks why we chose U1, how we tuned it, and why we did or did not try other model families, ensembles, seeds and methods.
- **Prepared:** 2026-12-14, for the live Q&A on 2026-12-15.
- **Not repeated here:** the written TA questions Q1–Q9 (`docs/qa/QA_PREP.md`, `docs/qa/qa_*.md`), which cover thin-file applicants, train/test shift and adversarial validation, class weight + Platt, the Cash-loan subgroup, SMOTE and 80%-approval costs. Where a follow-up leads back to them, this file points to them.
- **Rules (same as QA_PREP):**
  - Every number below comes from the cited file.
  - Say **"pilot"** for sampled runs.
  - Say **"descriptive only"** for anything from the Kaggle leaderboard.
  - If we did not test something, say so and give the reason.
- **Slide pages** follow the uploaded deck (42 pages). Examples: slide 21 = U1, 26 = baselines, 27 = literature, 28 = Kaggle top-10, 33 = full metrics, 34 = ablation, 36 = "where we found no gain", 40 = limitations.

## Overview (ordered by likelihood)

| # | Question (short) | Likelihood | Speaker |
|---|---|---|---|
| B1 | Why is tuned LightGBM (U1) the final model? Is the comparison with untuned XGBoost/CatBoost fair? | High | 簡駿騏 |
| B2 | How exactly was U1 tuned? Search space? Why no Optuna/grid search? | High | 黃昱博 |
| B3 | Why no deep learning (MLP, TabNet, FT-Transformer, TabPFN)? | High | 黃昱博 |
| B4 | Why not stacking/blending as the final model? The stacked L2 scores below U1. | High | 黃昱博 |
| B5 | Literature baselines: reproduced? Why was your own R5 run dropped? The teammate's 0.7911 is above your 0.7906. | High | 簡駿騏 |
| B6 | You are 0.013 below the Kaggle top 10. Why, and what would close the gap? | High | 李嘉盛 |
| B7 | Why only 3 seeds, and why are most comparisons single-seed? | Medium-High | 簡駿騏 |
| B8 | Credit is regulated. Why not an interpretable model (EBM, monotone LightGBM, scorecard)? | Medium | 李嘉盛 |
| B9 | 696 features for an 8% minority class: why no feature selection? | Medium | 簡駿騏 |
| B10 | Your training data are granted loans only. Did you try reject inference? | Medium | 李嘉盛 |
| B11 | Why aggregate the history tables instead of using sequence models (RNN/Transformer)? | Medium | 黃昱博 |
| B12 | You found local enrichment of defaulters. Why not graph methods (label propagation, kNN features, GNN)? | Medium-Low | 黃昱博 |
| B13 | External data gave nothing. Why keep it, and why not try other sources? | Medium-Low | 李嘉盛 |
| B14 | Why not focal loss or cost-sensitive training instead of class weights and resampling? | Low | 簡駿騏 |

Count: 黃昱博 5 (B2, B3, B4, B11, B12), 簡駿騏 5 (B1, B5, B7, B9, B14), 李嘉盛 4 (B6, B8, B10, B13).

---

## B1. Why is U1 the final model, and is the comparison fair?

**(a) Question**
- 中文：為什麼最終選 LightGBM（U1）？U1 有調參，但 XGBoost、CatBoost 都是預設參數，這樣的比較公平嗎？
- English: Why is tuned LightGBM your final model? U1 was tuned but XGBoost and CatBoost were not. Is that a fair comparison?

**(b) Likelihood: High.**
- Slide 33 ranks U1 first against defaults.
- "Fair comparison (same training settings)" is on the Progress Review common-issues list (`docs/course/DSP_2026_Progress_Review_Common_Issues.pdf`, p.6).

**(c) Answer**
- U1 was picked by a rule fixed in advance: highest pooled OOF AUROC on full data. U1 seed 42 beats default LightGBM by +0.0055 [0.0048, 0.0062] (p = 8e-53) and XGBoost by +0.0051 [0.0044, 0.0058] (p = 2e-49). The 3-seed bag reaches 0.7906 with ECE 0.0020.
- The gain does **not** come from dropping class weights. On the default learner, "no weights" scores 0.7842 vs 0.7852 with balanced weights, so it is the tuning that helps.
- To be honest about fairness: XGBoost and CatBoost ran 300 trees at lr 0.05 with no early stopping. We did not give them the same tuning protocol, so we claim "U1 is the best model we evaluated", not "LightGBM beats XGBoost as an algorithm".
- One indirect check: a cross-fitted blend of all 12 OOF columns gives U1 weight 0.91 and gains only +0.00002 (p = 0.61). The other models add no ranking information beyond U1.

**(d) 口頭回答（約 45 秒）**
最終模型是用事先定好的規則選的：全資料、五折 OOF AUROC 最高的就是最終模型。U1 單一 seed 比預設 LightGBM 高 0.0055，比 XGBoost 高 0.0051，兩個都非常顯著；三個 seed 平均後 AUROC 0.7906，ECE 只有 0.002。這個提升不是因為拿掉 class weight，因為在預設模型上，拿掉 class weight 反而是 0.7842 對 0.7852，所以提升來自調參。至於公平性，我們要誠實說：XGBoost 和 CatBoost 用的是 300 棵樹、學習率 0.05，沒有用同樣的方式調參，所以我們只說「U1 是我們評估過最好的模型」，不說 LightGBM 這個演算法一定比 XGBoost 好。另外，把 12 個模型的 OOF 做交叉擬合的混合，U1 的權重是 0.91，整體只多 0.00002，不顯著，表示其他模型沒有提供額外的排序資訊。

**(e) Evidence**
- Selection rule: `report/latex/sections/04_methods.tex` (paragraph "Selection rule"); slide 21.
- +0.0055 [0.0048, 0.0062], p 8.05e-53: `results/runs/20261206T121253Z_b_learning_curve/delong_u1_vs_lgbm.csv` (fraction 1.0: delta_u1_minus_lgbm, ci_low, ci_high).
- U1 − XGBoost +0.0051 [0.0044, 0.0058], p = 2e-49: `audit/checkpoint_c.md:58`.
- Bag 0.7906 and ECE 0.0020: `tables/main_metrics_full.csv` (U1 bag: AUROC 0.790563, ECE 0.001971).
- No weights 0.7842 vs class weight 0.7852: `results/findings/h2_full_pooled/h2_pooled_arms.csv` (auroc_mean, rows none / class_weight).
- XGBoost and CatBoost configuration: `src/traditional_models.py:40-64` (n_estimators/iterations 300, learning_rate 0.05, depth 6).
- Blend +0.00002, p = 0.61: `results/runs/20261205T163217Z_u4_blend_calibrate/summary.json` (delong_blend_vs_best: delta 1.8e-5, p 0.612).
- U1 weight 0.91: `results/runs/20261205T163217Z_u4_blend_calibrate/blend_weights.csv` (row all, lightgbm_tuned_u1_all_features 0.9086).

**(f) Risky follow-ups**
- **"So the U1–XGBoost gap is just a tuning artefact?"**
  - It may be partly that. We did not run a tuned XGBoost, mainly because of the CPU budget (`audit/STATUS.md:85`, full-data run budget about 15–30 CPU-h).
  - What we would do: put XGBoost and CatBoost through the same inner-holdout early-stopping protocol on `folds.csv` and compare with a paired DeLong test.
  - One supporting data point, which is not paired with our runs: on the teammate's features, plain LightGBM 0.7897 vs XGBoost 0.7879 (`tables/teammate_stage1_4/summary_key_columns.csv`, rows 4 and 5).
- **"Is U1 better on everything?"**
  - No. Do not overclaim. On full data, U1 flips **more** decisions than default LightGBM under small input perturbations. Example: loan +5% flips 1.19% of decisions for U1 vs 1.07% (`audit/checkpoint_c.md:104`, C7; the pilot had the opposite sign).

**(g) Speaker:** 簡駿騏 (baselines and results).

---

## B2. How exactly was U1 tuned?

**(a) Question**
- 中文：U1 的超參數是怎麼調的？搜尋空間是什麼？為什麼不用 Optuna、grid search 或 random search？選參數的資料會不會洩漏到驗證？
- English: How was U1 tuned: what search space, and why not Optuna/grid/random search? Could choosing the configuration have leaked into validation?

**(b) Likelihood: High.**
- Slide 21 lists the hyperparameters but not how they were found.
- "Model selection procedure" and leakage are on the common-issues list (Progress Review, p.3).

**(c) Answer**
- This was **not** a broad search. Two hand-set configurations were compared in a pilot (20% sample, fold 1). Both used lr 0.02, subsample 0.8, min_child_samples 70 and L2 5:
  - cfgA: 32 leaves, colsample 0.3, inner AUROC 0.7683.
  - cfgB: 16 leaves, colsample 0.2, inner AUROC 0.7694.
- cfgB was chosen on the **inner** 10% holdout only. The outer-validation rows were not used to choose.
- In every full-data fold, U1 then:
  - early-stops on a fresh inner 10% holdout (AUROC only, up to 5,000 trees, patience 200);
  - refits on all outer-training rows with round(best/0.9) trees, which gave 1,649 to 3,604 trees across the 15 seed–fold fits.
- We skipped Optuna because one full-data U1 fit took 342 to 2,496 s per seed and fold on a CPU-only machine. The pilot gain was already +0.0089 [0.0030, 0.0147].

**(d) 口頭回答（約 50 秒）**
老實說，U1 不是大範圍的超參數搜尋。我們在 20% 抽樣、第一折上比較兩組手動設定：學習率都是 0.02、row subsample 0.8、每葉至少 70 筆、L2 是 5；差別是 32 葉配 0.3 的欄位抽樣，或 16 葉配 0.2。選擇只看訓練資料裡切出來的 10% 內部 holdout，16 葉那組是 0.7694 對 0.7683，所以選它，外部驗證折完全沒用到。正式跑的時候，每一折都在訓練資料內再切 10% 做 early stopping，只看 AUROC，最多 5,000 棵、200 輪沒進步就停，然後用全部訓練資料重訓、棵數是最佳輪數除以 0.9，實際上是 1,649 到 3,604 棵。沒有用 Optuna 是因為只有 CPU，一次全資料的 U1 訓練要 342 到 2,496 秒，而且 pilot 已經有 +0.0089 的提升。

**(e) Evidence**
- The two configurations: `scripts/pilots/u1_tuned_lgbm.py:6-9` and `CONFIGS`, `COMMON`.
- Inner AUROC 0.76832 / 0.76939 and the choice: `results/smoke/20261205T055643Z_pilot_u1_tuned_lgbm/summary.json` (variants.cfgA_nl32_cs0.3.inner_auc, variants.cfgB_nl16_cs0.2.inner_auc, inner_selected_config, selection_note).
- Pilot gain +0.0089 [0.0030, 0.0147], p = 0.003: `audit/checkpoint_c.md:9`.
- Inner holdout, 5,000 trees, patience 200, refit rule: `report/latex/sections/04_methods.tex` (paragraph "U1 tuned LightGBM"; SRC `src/traditional_models.py` TunedLightGBMClassifier).
- Refit trees 1,649–3,604 and fit seconds 342–2,496: `results/runs/20261205T174713Z_predict_kaggle_u1/fit_info.csv` (refit_n_estimators, fit_seconds).
- Approximate starting values listed in the Checkpoint C plan (lr ≈ 0.02, colsample ≈ 0.3, num_leaves ≈ 32, min_child_samples ≈ 70, L2), i.e. cfgA; cfgB is the narrower variant: `audit/STATUS.md:34`.
- CPU only: slide 30.

**(f) Risky follow-ups**
- **"The 20% pilot rows of fold 1 are validation rows of folds 2–5 in the full run. Isn't that selection leakage?"**
  - Yes, there is a small dependence, and we should admit it.
  - It is limited: the choice was between only **2** configurations whose inner AUROCs differ by 0.0011, made on a 20% sample.
  - The clean fix is nested selection: repeat the 2-way choice inside every outer fold. We did not do that.
  - The leaderboard agrees with CV, but only as a descriptive check: private 0.79078 vs CV 0.79056 (`tables/kaggle_submissions.csv`).
- **"So U1 is probably not optimal?"**
  - Agreed. It is a regularised, early-stopped configuration, not a tuned optimum.
  - Its lead over default LightGBM shrinks as data grows: +0.0235 at 5% vs +0.0055 at 100% (`delong_u1_vs_lgbm.csv`). Better tuning could add more, but we have no measurement of how much.

**(g) Speaker:** 黃昱博 (method design). Backup: 簡駿騏.

---

## B3. Why no deep learning?

**(a) Question**
- 中文：為什麼沒有試深度學習，例如 MLP、TabNet、FT-Transformer，或最近的 TabPFN？
- English: Why didn't you try deep tabular models (MLP, TabNet, FT-Transformer) or TabPFN?

**(b) Likelihood: High.** It is the obvious gap: no neural model appears anywhere in the deck (slides 26–28, 33).

**(c) Answer**
- **We did not train any neural model.** That is a scope and compute decision, not evidence against neural models.
- All runs were on one CPU-only workstation. The full-data budget for the approved runs was about 15–30 CPU-h.
- The project aims were the evaluation framework, prototypes and external data (slide 6). Our roadmap rule was to add an MLP only if its OOF ranks add stable value, "not for diversity alone".
- **TabPFN:** the package installs, but the model weights need a Prior Labs account, licence acceptance and a `TABPFN_TOKEN` API key. We chose not to work around that, so TabPFN was not run. It was also scoped to small samples only.
- Indirect evidence: adding very different model families (LR, CatBoost, prototype models) to U1 in a cross-fitted blend gains +0.00002 (p = 0.61).

**(d) 口頭回答（約 45 秒）**
我們沒有訓練任何神經網路模型，這是範圍和運算資源的取捨，不代表神經網路一定不好。所有實驗都在一台只有 CPU 的工作站上跑，核准的全資料實驗預算大約只有 15 到 30 個 CPU 小時，而且我們的研究目標是評估框架、prototype 和外部資料。TabPFN 我們有嘗試安裝，套件可以裝，但模型權重需要 Prior Labs 帳號、同意授權並拿 API token，我們沒有去繞過這個限制，所以沒有跑。間接的證據是：把很不一樣的模型，像 logistic regression、CatBoost、prototype 模型，跟 U1 做交叉擬合混合，只多 0.00002，不顯著。如果要做，我們會在同樣的 folds 上跑 RankGauss MLP，用 paired DeLong 和混合增益來判斷。

**(e) Evidence**
- No neural model in `src/`: a repository search for MLP, TabNet, transformer and neural finds nothing in `src/` except sklearn's TransformerMixin.
- Roadmap rule: `results/kaggle_postmortem_and_roadmap.md:46` ("Do not add a neural model for diversity alone").
- Budget 15–30 CPU-h: `audit/STATUS.md:85`.
- CPU-only hardware (i7-12700, 39.65 GB RAM): slide 30.
- TabPFN NOT_AVAILABLE (tabpfn 10.3.0 installs; account, licence and `TABPFN_TOKEN` needed; not circumvented): `audit/checkpoint_c.md:91`; `audit/OVERNIGHT_RUNS.md:56`; `README.md:124`.
- "C8 TabPFN on small samples — last, only if installable without workarounds": `audit/STATUS.md:78`.
- Blend +0.00002, p = 0.61: `results/runs/20261205T163217Z_u4_blend_calibrate/summary.json` (delong_blend_vs_best).

**(f) Risky follow-ups**
- **"Registering for TabPFN is free. Why not just do it?"**
  - It needs a personal account and accepting a licence. That is a team decision we did not make before the experiment freeze.
  - The code path is ready if a token is set (`audit/OVERNIGHT_RUNS.md:56`).
  - Do not claim a TabPFN result.
- **"Then your conclusion 'tuning beats novelty' (slide 38) is only about tree models."**
  - Correct. Accept the narrowing: the claim covers GBDTs, prototypes, stacking and imbalance methods we tested, not neural networks.

**(g) Speaker:** 黃昱博 (methods). Backup: 簡駿騏.

---

## B4. Why not stacking or blending as the final model?

**(a) Question**
- 中文：簡報第 20 頁有 stacking 架構，為什麼最後不用 stacking 或 blending？Kaggle 前幾名不都是 ensemble 嗎？
- English: You built a stacking pipeline (slide 20). Why isn't a stack or blend your final model, when top Kaggle entries are ensembles?

**(b) Likelihood: High.** Slide 20 proposes stacking, slide 33 shows the stacked L2 (0.7856) below U1, and slide 28 says the top entries are ensembles.

**(c) Answer**
- We tested stacking three ways, and none beat U1:
  - The R6 cross-fitted L2 stacker (default LightGBM, XGBoost, CatBoost, Dual, Hybrid) reaches 0.7856, below U1's 0.7899/0.7906.
  - In the ablation, the stacker adds +0.0001 (p = 0.27) over a plain average of three GBDTs.
  - The R6 stacker did not include U1. So we ran a cross-fitted blend of 12 OOF columns that **does** include U1. It reaches 0.78990 vs 0.78988 for U1 alone: +0.00002 [−0.00005, 0.00009], p = 0.61, with weight 0.91 on U1. An equal-weight blend is worse, −0.0061.
- So under our pre-registered rule, the simpler model wins. A stack would add a second fitted level for no measurable gain.

**(d) 口頭回答（約 45 秒）**
Stacking 我們有做，而且做了三種。第一，正式的交叉擬合 L2 stacker，輸入是 LightGBM、XGBoost、CatBoost 和兩個 prototype 模型，AUROC 0.7856，低於 U1。第二，在消融實驗中，stacking 比單純平均三個 GBDT 只多 0.0001，不顯著。第三，因為前面的 stacker 沒有包含 U1，我們另外把包含 U1 在內的 12 個 OOF 預測做交叉擬合混合，結果 0.78990 對 U1 單獨的 0.78988，差 0.00002，p 等於 0.61，而且權重有 0.91 在 U1 上；等權重平均反而低 0.006。所以照事先定的規則，最簡單的 U1 最好，stacking 只會多一層要訓練和監控的模型，沒有可測量的好處。

**(e) Evidence**
- Stacked L2 0.7856: `tables/main_metrics_full.csv`; `README.md:303` (Stacked L2 0.78560, inputs listed); `audit/checkpoint_c.md:61`.
- E9 +0.0001 [−0.0001, 0.0004], p = 0.27: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (E9 delta_AUROC 0.000149, delong_p 0.2690).
- Blend 0.78990 vs 0.78988, CI and p: `results/runs/20261205T163217Z_u4_blend_calibrate/summary.json` (blend_crossfit.auroc_pooled 0.78990; delong_blend_vs_best: delta 1.80e-5, ci −5.1e-5..8.7e-5, p 0.612).
- Equal-weight blend −0.0061: same file (delong_equal_vs_best delta −0.006083).
- Weight 0.91: `blend_weights.csv` (row all).
- Teammate's 50:50 LightGBM + XGBoost 0.7903 vs plain LightGBM 0.7897: `tables/teammate_stage1_4/summary_key_columns.csv` (rows 28 and 4; not paired with our runs).

**(f) Risky follow-ups**
- **"Top teams gain from ensembles. Why not you?"**
  - Ensembles help when the members are diverse and comparably strong. Here U1 dominates: weight 0.91, and the next-best member is about 0.005 lower (B1).
  - We did not try a multi-seed, multi-feature-set ensemble of strong models, for example U1 on the teammate's features. That is blocked until the teammate shares OOF predictions and confirms the folds (`audit/STATUS.md:68`, U10).
- **"Is the blend's Brier score meaningful?"**
  - Not the raw one. It is a rank-space blend, so its raw Brier/ECE are not meaningful; only the Platt/isotonic rows are (`summary.json` notes). After Platt the blend has ECE 0.0063 (`calibration.blend_platt.ece10`).
  - U1 alone is already calibrated without any post-hoc step: raw ECE 0.0016 (`summary.json` calibration.best_single_raw.ece10).

**(g) Speaker:** 黃昱博 (architecture). Backup: 簡駿騏.

---

## B5. Literature baselines: reproduced? Why was R5 dropped? The teammate scores higher.

**(a) Question**
- 中文：第 27 頁五篇文獻都標「Re-implemented」，結果在哪裡？你們自己的文獻重現為什麼沒跑？隊友的 multi-RUS + gain>0 有 0.7911，比你們最終模型 0.7906 還高，為什麼不用？
- English: Slide 27 labels five papers "Re-implemented". Where are the results? Why was your own run dropped? The teammate's multi-RUS + gain>0 gets 0.7911, above your 0.7906. Why isn't that the final model?

**(b) Likelihood: High.**
- "Baseline reproduction" and "Literature comparison" are on the common-issues lists (Progress Review p.7; Proposal p.6).
- Slide 27 shows methods without any numbers.

**(c) Answer**
- None of the five papers is "Reproduced". None evaluated Home Credit under a comparable protocol, so we call them re-implemented.
- Our own implementation (`src/reproduce_papers.py`, 9 configurations) exists, but its full run, R5, was dropped on 2026-12-05. A teammate's Stage 1–4 suite already ran these imbalance methods on Home Credit with 5 folds, so the report uses those 47 rows.
- That suite does not implement ADASYN, Borderline-SMOTE, SMOTE-ENN, SMOTE-Tomek, or Song et al.'s OC-SVM + NSGA-II ensemble. **P1 therefore has no Home Credit result.**
- The teammate's best row, 0.7911, is 0.0005 above our bag. That is about a tenth of its fold SD (0.0049). It cannot be paired with our runs, because fold identity with `folds.csv` and fold-safe target encoding are not yet confirmed.

**(d) 口頭回答（約 55 秒）**
五篇文獻我們都不敢說是「重現」，因為沒有一篇是在 Home Credit、用可比的流程評估的，所以標成 re-implemented。我們自己寫了重現程式，有 9 種設定，但在 12 月 5 日決定不跑完整版，因為隊友已經在 Home Credit 上用五折跑了一整套 Stage 1 到 4 的不平衡方法，一共 47 列結果，報告用的是那一套。要誠實補充：隊友沒有實作 ADASYN、Borderline-SMOTE、SMOTE-ENN、SMOTE-Tomek，也沒有 Song 等人的 OC-SVM 加 NSGA-II，所以第 27 頁的 P1 其實沒有 Home Credit 結果。至於隊友的 0.7911，比我們高 0.0005，只有該列 fold 標準差 0.0049 的十分之一；而且還沒確認他用的 folds 跟我們一樣、target encoding 是否在折內擬合，所以不能做配對檢定，也不能直接說比較好。

**(e) Evidence**
- Labelling rule and "no paper on Home Credit": `audit/03_qa_prep.md` (Q8 answer); `docs/CLAUDE_CODE_FINAL_PLAN.md:56`.
- R5 dropped 2026-12-05: `audit/checkpoint_c.md:49`; `audit/STATUS.md:45`.
- 9 configurations: `report/latex/sections/05_experimental_setting.tex:105`.
- 47 rows, 1,801 raw features, not-implemented list, open questions on folds and encodings: `tables/teammate_stage1_4/SOURCE.md`; `report/latex/sections/06_results.tex:239`.
- 0.7911 and fold SD 0.004876: `tables/teammate_stage1_4/summary_key_columns.csv` (row 35: oof_roc_auc 0.791072, roc_auc_fold_std 0.004876).
- Our bag 0.79056: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json` (oof_auroc_u1_bag3).
- Not paired, three reasons: `report/latex/sections/06_results.tex:313`.

**(f) Risky follow-ups**
- **"Then why not adopt his pipeline?"**
  - The rule applies only to models evaluated on `folds.csv` with verified fold-safe features.
  - The planned next step is to get his OOF predictions, then run paired DeLong tests and U1 on his features (`audit/STATUS.md:68`, U10, blocked on the teammate).
  - His **plain** LightGBM on 1,941 features already reaches 0.7897, above our 300-tree E2 at 0.7849 (`06_results.tex:312`). If anything, that points to his feature set, not to multi-RUS.
- **"Slide 27 says Re-implemented for P1, but nothing was run?"**
  - Correct it on the spot: the code exists, but P1 has no Home Credit result in the final report.
- **"The LR/DT/RF numbers look low."** They were capped at 60k/100k/100k training rows per fold (`SOURCE.md`, Stage 1).

**(g) Speaker:** 簡駿騏 (baselines). Backup: 李嘉盛.

---

## B6. Why 0.013 below the Kaggle top 10, and what would close the gap?

**(a) Question**
- 中文：你們 private 0.79078，前十名是 0.8035 到 0.8057。差距從哪裡來？如果再給你們一個月，會怎麼做？
- English: Your private score is 0.79078 and the top 10 reach 0.8035–0.8057. Where does the gap come from, and what would you do with another month?

**(b) Likelihood: High.**
- Slide 28.
- The proposal common issues ask for a Kaggle top-10 comparison (Proposal common issues, p.6).
- `QA_PREP.md` §D row 4 has only a one-liner; this entry is the follow-up depth.

**(c) Answer**
- The top-10 private range is 0.80354 to 0.80570. Our final model scores 0.79078 (descriptive only), so the gap is 0.0128 to rank 10 and 0.0149 to rank 1.
- For scale: before the audit our LightGBM scored 0.76712, so fixing and tuning closed 0.0237. Our selection never used the leaderboard.
- Our best guess (a hypothesis, not a measurement) is feature engineering. A teammate's baseline LightGBM on 1,941 features reaches OOF 0.7897, against 0.7849 for our 300-tree pipeline on 696 features. This comparison is not paired, the configurations differ, and our own U1 on 696 features (0.7899) already matches that 0.7897, so a richer feature set would have to be combined with U1 to show a gain.
- We did not study the winning write-ups in detail. "Large ensembles and heavy feature engineering" on slide 28 is a general description, not something we measured.

**(d) 口頭回答（約 50 秒）**
前十名 private 是 0.8035 到 0.8057，我們最終模型 0.79078，跟第十名差 0.0128，跟第一名差 0.0149；排行榜只是描述，我們選模型完全沒用到它。從我們自己的歷程看，稽核前的 LightGBM 只有 0.767，修正錯誤加上調參已經補回 0.0237。剩下的差距，我們的推測是特徵工程，但這只是假設：隊友用 1,941 個特徵的基準 LightGBM 有 0.7897，比我們 696 個特徵、300 棵樹的流程 0.7849 高；不過兩者沒有配對檢定、設定也不同，而且我們的 U1 在 696 個特徵上已經是 0.7899，所以要把更多特徵和 U1 結合才看得出有沒有提升。如果再給一個月，第一步是把 U1 套到隊友的特徵上、在同一組 folds 上做配對比較，再考慮多個強模型的 ensemble。要誠實說，我們沒有詳細研究前幾名的解法，簡報上「大型 ensemble、大量特徵工程」是一般性描述，不是我們量測的結果。

**(e) Evidence**
- Top-10 0.80354–0.80570: `tables/kaggle_top10_private_lb.csv` (ranks 10 and 1).
- 0.79078 and CV 0.79056: `tables/kaggle_submissions.csv` (row "LightGBM tuned U1, 3-seed bag").
- Pre-audit 0.76712: `tables/kaggle_submissions.csv` (LightGBM, pre-audit).
- Gaps are arithmetic on these files: 0.80354 − 0.79078 = 0.01276; 0.80570 − 0.79078 = 0.01492; 0.79078 − 0.76712 = 0.02366.
- Teammate 0.7897 on 1,941 features vs our E2 0.7849 (696 features): `tables/teammate_stage1_4/summary_key_columns.csv` (row 4); `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (E2 AUROC 0.784873, n_features 696); `report/latex/sections/06_results.tex:312-313`.
- U10 blocked on the teammate: `audit/STATUS.md:68`.
- Slide-28 wording has no measured source: `report/latex/sections/05_experimental_setting.tex:137` is the only statement, with no cited analysis.

**(f) Risky follow-ups**
- **"Would more data or more trees help?"**
  - A power-law fit to our learning curve predicts U1 at 0.7951 [0.7920, 0.7978] with **2× the data**. This is labelled as an extrapolation, not a measurement (`results/runs/20261206T121253Z_b_learning_curve/power_law.csv`; `audit/checkpoint_c.md:101`).
  - More data is not available. Do not present it as a plan.
- **"Did you tune on the leaderboard to reach 0.79078?"**
  - No. The rule was fixed before upload. CV and private differ by only 0.0002 for U1 (0.79056 vs 0.79078; descriptive only).

**(g) Speaker:** 李嘉盛 (insights and conclusion). Backup: 簡駿騏.

---

## B7. Why only 3 seeds, and why are most comparisons single-seed?

**(a) Question**
- 中文：最終模型為什麼只用 3 個 seed？其他比較大多只有一個 seed，結果可靠嗎？為什麼不報 mean ± SD？
- English: Why only 3 seeds in the bag, and why are most comparisons single-seed? Shouldn't you report mean ± SD over seeds?

**(b) Likelihood: Medium-High.**
- "Result reliability: multi-seed, mean ± SD" is on the Progress Review common-issues list (p.6).
- Slide 40 admits "most comparisons use one seed".

**(c) Answer**
- **The bag.** The plan was 5 seeds "if CPU allows". The full run used 3 (42, 1, 2) because one U1 seed–fold fit took up to 2,496 s, and the 3-seed lane was estimated at 5–6 h.
  - The 3-seed bag gains +0.00069 [0.00045, 0.00092] over seed 42.
  - A 5-seed bag was tried only as a pilot (20%, fold 1): +0.0029 [0.0008, 0.0050].
- **Reliability.** Every comparison is a paired DeLong test on the same pooled OOF rows, and we report fold SDs (about 0.004).
  - A 7-seed pilot measured seed SD at 0.0014 (default) and 0.0009 (U1).
  - We use 2 × seed SD as a "noise" threshold, so E3–E9 steps below it are not called gains.

**(d) 口頭回答（約 50 秒）**
原本計畫是 5 個 seed，但前提是 CPU 跑得完。全資料一個 seed、一折的 U1 最久要 2,496 秒，3 個 seed 就估計要 5 到 6 小時，所以正式只跑 3 個：42、1、2。三個平均比單一 seed 多 0.00069，信賴區間不含 0；5 個 seed 的版本只在 20% 抽樣、第一折上試過，增益 0.0029，那是 pilot。至於其他比較，我們每個比較都是在同一批 OOF 上做配對 DeLong 檢定，也報了各折標準差，大約 0.004。另外我們用 7 個 seed 的 pilot 量了 seed 本身的波動，預設 LightGBM 標準差 0.0014，U1 是 0.0009，所以凡是小於兩倍 seed 標準差的差異，例如消融的 E3 到 E9，我們都不說它是提升。全面的多 seed mean ± SD 我們沒有做，這是運算時間的限制。

**(e) Evidence**
- U5 "5 seeds, pilot then full if CPU allows": `audit/STATUS.md:63`.
- Lane A, 3 seeds, est. 5–6 h: `audit/OVERNIGHT_RUNS.md:13`.
- Fit seconds up to 2,496: `results/runs/20261205T174713Z_predict_kaggle_u1/fit_info.csv` (fit_seconds max, u1_seed1 fold 2).
- Bag +0.00069 [0.00045, 0.00092], p = 1.4e-8: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json` (delong_bag_vs_first_seed).
- 5-seed pilot +0.0029 [0.0008, 0.0050], p = 0.008: `results/smoke/20261205T122549Z_pilot_u5_seed_bag/summary.json` (pooled_oof).
- Seed SD 0.0014 / 0.0009: `results/smoke/20261205T114426Z_pilot_h1_seed_noise/h1_seed_stats.csv`; `report/latex/sections/06_results.tex:605`.
- Bag fold SD 0.0042: `tables/main_metrics_full.csv` (AUROC_fold_sd 0.004238).

**(f) Risky follow-ups**
- **"You call E8's +0.0011 seed noise, but you pick the bag on +0.00069. Isn't that inconsistent?"**
  - Bagging is variance reduction by construction, not a new method we claim as a finding.
  - The bag sits above every single seed: 0.79056 vs 0.78966–0.79010 (`summary.json` oof_auroc_*).
  - It was chosen by the pre-registered rule. We do not claim the +0.00069 as a scientific result.
  - On Kaggle (descriptive only) the bag and seed 42 differ by 0.00007 (0.79078 vs 0.79071).
- **"Is seed SD on full data smaller?"**
  - Possibly. The H1 SD comes from a 20% single-fold sample. The report states that the comparison is a scale check, not a test (`06_results.tex:608`).

**(g) Speaker:** 簡駿騏 (experimental setting). Backup: 黃昱博.

---

## B8. Why not an interpretable model for credit?

**(a) Question**
- 中文：信用評分有法規與可解釋性要求，為什麼不用 EBM、單調限制的 LightGBM 或傳統 scorecard 當最終模型？
- English: Credit scoring is regulated and must be explainable. Why not an EBM, a monotone-constrained LightGBM or a WoE scorecard as the final model?

**(b) Likelihood: Medium.**
- Slide 36 shows the cost of interpretability.
- It is a natural business question for a credit project.

**(c) Answer**
- We measured the cost on full data, against a free LightGBM at 0.7851:
  - **Monotone constraints** cost only 0.0012 [0.0007, 0.0018] (p = 4e-6).
  - **EBM on 50 features** scores 0.7818. That is 0.0033 below the free model (p = 2e-10), and the same as a LightGBM on those 50 features (+0.0001, p = 0.83). So the loss comes from using fewer features, not from the additive form.
  - **WoE scorecard** scores 0.7619. A LightGBM on the same 30 variables scores 0.7788, so the scorecard form itself costs about 0.017 (a difference of pooled AUROCs, not a paired test; slide 36).
- We kept U1 because the course task and our rule rank by AUROC. For a regulated lender, monotone LightGBM is a cheap option at −0.0012. That is a business choice, not a modelling one.

**(d) 口頭回答（約 50 秒）**
我們有實際量可解釋性的代價，全部是全資料五折，跟同設定、沒有限制的 LightGBM 0.7851 比。加單調限制只少 0.0012，雖然顯著但很小。EBM 用前 50 個特徵是 0.7818，比全特徵模型低 0.0033；但跟同樣 50 個特徵的 LightGBM 幾乎一樣，所以損失是來自特徵變少，不是可加模型本身。傳統 WoE scorecard 是 0.7619，同樣 30 個變數的 LightGBM 是 0.7788，所以 scorecard 這個形式本身大約損失 0.017。最終選 U1 是因為我們的規則以 AUROC 排序；如果是受監管的銀行，單調限制的 LightGBM 只損失 0.0012，是很划算的選擇，這屬於業務決策。

**(e) Evidence**
- Monotone −0.0012 [−0.0018, −0.0007], p = 4e-6: `audit/checkpoint_c.md:60` (F4; `results/runs/20261205T125722Z_findings_f4_interpretability_cost/`); slide 36.
- EBM 0.7818, free LightGBM 0.7851, −0.0033 [−0.0043, −0.0023], p = 2.1e-10; vs top-50 LightGBM +0.0001, p = 0.83: `results/findings/s4_full_pooled/pooled_arms.csv`, `pooled_delong.csv`; `report/latex/sections/06_results.tex:761-762`.
- WoE 0.7619 vs 0.7788 on the same 30 variables (about 0.017): `audit/checkpoint_c.md:60`; slide 36.

**(f) Risky follow-ups**
- **"These were compared with default LightGBM, not with U1."**
  - True. The reference is the 300-tree free LightGBM (0.7851). We did not run a monotone U1, so the cost relative to U1 is not measured.
- **"The EBM pilot looked better than LightGBM."**
  - The 20% pilot had +0.003, not significant. On full data it reversed to −0.0033. We report that as a pilot that did not replicate (`06_results.tex:763`).

**(g) Speaker:** 李嘉盛 (business). Backup: 黃昱博.

---

## B9. Why no feature selection?

**(a) Question**
- 中文：696 個特徵、只有 8% 違約，會不會 overfit？為什麼不做特徵選擇？
- English: 696 features with an 8% minority class: isn't that overfitting? Why no feature selection?

**(b) Likelihood: Medium.**
- "Feature selection inside the fold" is on the common-issues leakage list (Progress Review p.3).
- Slide 15 shows the feature count growing to 696.

**(c) Answer**
- We tested selection on full data, five folds, fold-local and on default LightGBM. Every reduction cost AUROC:
  - top-200: −0.0005 (p = 0.04)
  - top-100: −0.0015
  - top-50: −0.0038 [−0.0046, −0.0030]
  - inner-selected k*: −0.0027
- Keeping one feature per correlation cluster cost 0.0005 to 0.0022 (the 0.0005 set is not significant, p = 0.08; the other 8 are). U1 on the top-80 features loses 0.0076 (fold-mean AUROC).
- We see no overfitting: the OOF estimates are honest out-of-sample numbers, and Kaggle private (0.79078) matches CV (0.79056), descriptive only.

**(d) 口頭回答（約 40 秒）**
我們有做特徵選擇的實驗，而且是全資料五折、在每一折的訓練資料內選。結果是每一種刪減都會掉分：留前 200 個掉 0.0005，前 100 個掉 0.0015，前 50 個掉 0.0038，用內部資料自動選 k 也掉 0.0027；依相關性分群、每群留一個，掉 0.0005 到 0.0022。U1 只用前 80 個特徵會少 0.0076。至於 overfit，我們的分數都是沒看過該筆資料的 OOF 預測，而且 Kaggle private 0.79078 跟 CV 0.79056 很接近，所以沒有看到 overfit 的跡象。GBDT 本身會忽略沒用的特徵，所以我們保留全部特徵。

**(e) Evidence**
- N2: `results/findings/n2_full_pooled/pooled_delong.csv` (lgbm_top200 −0.000546, p 0.042; lgbm_top100 −0.001523; lgbm_top50 −0.003783, ci −0.004551..−0.003015; lgbm_k_star_inner −0.002678).
- C1 −0.0005 to −0.0022: `audit/checkpoint_c.md:107`.
- U1 top-80 −0.0076: `audit/checkpoint_c.md:93`.
- Kaggle vs CV: `tables/kaggle_submissions.csv`.

**(f) Risky follow-ups**
- **"Your pilot said top-50 ≈ all."**
  - Yes. The 20% pilot showed −0.0010, not significant. It did not replicate on full data (`audit/checkpoint_c.md:106`). That is an example of why we confirm pilots on full data.
- **"What about collinearity (AVG/MODE/MEDI triplets)?"**
  - S5 pilot (20%, fold 1): dropping 273 of 696 columns gave −0.0043 (p = 0.07) on one seed and −0.0019 averaged over 4 seeds, within seed noise.
  - Not run on full data (`report/latex/sections/07_conclusion.tex:227`; `audit/checkpoint_c.md:86`).

**(g) Speaker:** 簡駿騏 (ablation). Backup: 黃昱博.

---

## B10. Did you try reject inference?

**(a) Question**
- 中文：訓練資料只有被核准的貸款，被拒絕的人沒有標籤，這是選擇偏誤。你們有做 reject inference 嗎？
- English: You only observe outcomes for granted loans, which is a selection bias. Did you try reject inference?

**(b) Likelihood: Medium.** It is a classic credit-scoring question. Slide 40 does not mention it.

**(c) Answer**
- Yes, but only as a pilot (20% sample, fold 1). The rejected applicants of the current decision are not in the data, so we used the **refused previous applications** of training applicants as pseudo-rows: 27,511 refusals.
- Against a baseline of 0.7639:
  - fuzzy augmentation: +0.0026 (p = 0.43)
  - parcel augmentation: −0.0017 (p = 0.64)
  - labelling every refusal as bad: −0.063
- So the result is negative, and we did not run it on full data.

**(d) 口頭回答（約 45 秒）**
有做，但只是 pilot，20% 抽樣、第一折。要先說明：這次申請被拒絕的人不在資料裡，所以我們用的是訓練申請人「過去」被拒絕的申請，一共 27,511 筆，當作偽樣本。結果，fuzzy 方法多 0.0026、p 等於 0.43；parcel 方法少 0.0017、p 等於 0.64，都不顯著；如果把所有被拒絕的都當成違約，AUROC 反而掉 0.063。所以這是負面結果，我們沒有再跑全資料。要誠實說，任何評估都只能在有標籤、也就是被核准的人身上做，所以模型在被拒絕族群上的表現，我們無法驗證，這是資料本身的限制。

**(e) Evidence**
- `results/smoke/20261205T163047Z_pilot_s1_reject_inference/summary.json`:
  - protocol, sample_frac 0.2, fold 1;
  - mapping.n_pseudo_rows 27511;
  - variants: baseline auroc 0.7639; ri_fuzzy delta +0.00257, p 0.435; ri_parcel −0.00172, p 0.644; ri_hard_bad −0.06322.
- Also cited in `report/latex/sections/07_conclusion.tex:139`.
- (`audit/checkpoint_c.md:83` gives −0.13 for hard-bad from an earlier pilot run. Quote the later −0.063 that the report uses.)

**(f) Risky follow-ups**
- **"So your model is biased for the through-the-door population?"**
  - Possibly, and we cannot measure it, because labels exist only for granted loans.
  - Say it is a data limitation, not a solved problem.
- **"Do applicants with past refusals score worse?"**
  - In the same pilot, baseline AUROC is 0.7569 for applicants with a refusal history vs 0.7636 without (`summary.json`: variants.baseline auroc_with_refusal, auroc_without_refusal).
  - These are pilot numbers with no test of the difference.

**(g) Speaker:** 李嘉盛 (problem setting and business). Backup: 簡駿騏.

---

## B11. Why aggregates instead of sequence models?

**(a) Question**
- 中文：歷史資料是月度序列（bureau_balance 有 2,730 萬筆），為什麼只做聚合，不用 RNN、Transformer 直接學序列？
- English: The history tables are monthly sequences (27.3M rows in bureau_balance). Why only aggregates and windows, not an RNN/Transformer over the raw sequences?

**(b) Likelihood: Medium.** Slide 38 says "the signal is in the relational tables", and slides 7 and 15 show the 27.3M-row history and the windowed aggregates, which invites the question.

**(c) Answer**
- **We did not try sequence models.** Same reason as B3: a CPU-only machine and a fixed budget.
- We encoded order through recency windows (60/90/180/365 days) and last-k statistics:
  - six-table aggregates: +0.0160 (E1)
  - adding the windows: +0.0012 (E2, p = 0.0003)
- Permutation importance on U1 (seed 42, no refit): among the history tables, the previous-application and installment families matter most (0.0118 and 0.0114 AUROC drop) and POS least (0.0013). Overall the EXT_SOURCE family (0.0711) and the application ratios (0.0209) rank above every history table, so do not say the history tables are the most important features.
- There is also a data caution: payment-time fields can include post-decision behaviour unless the window is bounded.

**(d) 口頭回答（約 45 秒）**
序列模型我們沒有試，原因跟深度學習一樣：只有 CPU、時間預算有限。我們用的方法是聚合加上時間窗：60、90、180、365 天的近期統計和最後幾筆的統計，來保留順序資訊。六張表的聚合帶來 +0.0160，是最大的提升；再加時間窗多 +0.0012，也顯著。從 U1 的特徵族群重要度來看，在歷史表格裡 previous application 和 installments 最重要，打亂後各掉大約 0.012，POS 只有 0.0013；不過整體最重要的還是 EXT_SOURCE 族群，掉 0.071。另外要小心，還款日期之類的欄位可能包含核貸之後才發生的行為，直接學整段序列有 look-ahead 的風險。如果要做，我們會用 GRU 學每個人的還款序列，在折內產生 OOF 分數再當作 U1 的特徵，用配對 DeLong 判斷有沒有用。

**(e) Evidence**
- 27.3M rows: slide 7; slide 24 (bureau_balance 27,299,925).
- Windows 60/90/180/365: slide 15.
- E1 +0.0160, E2 +0.0012, p = 0.0003: `results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv` (E1 delta 0.015954; E2 delta 0.001151, p 0.000283).
- Family drops (EXT_SOURCE 0.0711, application ratios 0.0209, previous 0.0118, installment 0.0114, bureau 0.0058, credit card 0.0052, POS 0.0013): `audit/checkpoint_c.md:110` (FE4; `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_importance.csv`).
- Look-ahead caution on `DAYS_ENTRY_PAYMENT`: `results/kaggle_postmortem_and_roadmap.md:45`.
- CPU only: slide 30.

**(f) Risky follow-ups**
- **"The small E2 gain proves order doesn't matter?"**
  - No. It shows our window features add little on top of lifetime aggregates. A learned sequence encoder could still find more.
  - We have no measurement either way.
- **"Did you check table-level leave-one-out?"**
  - S2 was run only as a 20% pilot, and the report does not report it (`07_conclusion.tex:227`).
  - Use the FE4 family permutation numbers instead.

**(g) Speaker:** 黃昱博 (data prep and architecture). Backup: 簡駿騏.

---

## B12. Why not graph methods?

**(a) Question**
- 中文：第 14 頁說違約者在鄰居中有 1.75 倍的聚集，為什麼不用圖方法，例如 label propagation、kNN 特徵或 GNN？
- English: Slide 14 shows defaulters are locally enriched (1.75× among neighbours). Why not exploit that with graph methods (label propagation, kNN features, GNN)?

**(b) Likelihood: Medium-Low.** It follows directly from slide 14 and the prototype narrative.

**(c) Answer**
- We tried the cheap graph versions, all as cross-fitted features:
  - multi-scale OOF kNN target means: −0.0039 (p = 0.19)
  - label propagation on the kNN graph: −0.0001 (p = 0.98), Spearman 0.76 with the kNN target mean already in the model
  - standalone missing-aware kNN: at best 0.7201
- All three are pilots except the standalone kNN, which is full data.
- The existing neighbour-mean family is worth only 0.0017 AUROC to U1. A GNN was not tried.
- Cross-fitting matters here: a leaky kNN target mean would inflate CV by +0.0026.

**(d) 口頭回答（約 45 秒）**
比較便宜的圖方法我們都試了，而且都是在折內交叉擬合。多尺度的 kNN 目標平均特徵少 0.0039、不顯著；在 kNN 圖上做 label propagation 是 −0.0001、p 等於 0.98，因為它跟模型裡已有的鄰居違約率相關 0.76，資訊重複。這兩個是 20% 的 pilot。全資料上，單獨用 missing-aware kNN 最好只有 0.7201。U1 裡的鄰居特徵族群重要度只有 0.0017。GNN 我們沒有試。另外一個重點是：鄰居目標平均如果沒有做交叉擬合，CV 會被灌水 0.0026，所以這類特徵一定要小心洩漏。

**(e) Evidence**
- 1.75×: slide 14 (pilot, 20% sample, fold 1).
- U3 kNN −0.0039 [−0.0097, 0.0019], p = 0.19: `report/latex/sections/06_results.tex:497` (`results/smoke/20261205T055823Z_pilot_u3_knn_missing/summary.json`).
- S3 −0.0001, p = 0.98: `results/smoke/20261205T163637Z_pilot_s3_label_propagation/summary.json` (via `07_conclusion.tex:140`).
- Spearman 0.76: `audit/checkpoint_c.md:84`.
- Standalone kNN 0.7201: `audit/checkpoint_c.md:99` (R2).
- Neighbour family 0.0017: `audit/checkpoint_c.md:110` (FE4).
- Leaky +0.0026: `audit/checkpoint_c.md:108` (FE5, b_knn).

**(f) Risky follow-ups**
- **"Locally enriched but useless? That's contradictory."**
  - Not quite. The GBDT already captures that local structure from the raw features. The geometry is "a shift, not a cluster" (slide 14, LDA AUROC 0.752, pilot), so neighbour summaries are redundant.
- **"Is `neighbors_target_mean_500` leaky?"**
  - Point back to the leakage answer in `audit/03_qa_prep.md` Q1: inner 3-fold OOF for training rows, and an index built on outer-training rows only.

**(g) Speaker:** 黃昱博 (prototypes and distances). Backup: 李嘉盛.

---

## B13. External data: why keep it, and why not other sources?

**(a) Question**
- 中文：外部資料沒有幫助，為什麼不乾脆拿掉？為什麼不找其他外部資料，例如申請人層級的替代資料？
- English: External data added nothing. Why keep it, and why not try other sources such as applicant-level alternative data?

**(b) Likelihood: Medium-Low.**
- Slides 17 and 36 already answer "does it help?". The likely follow-up is "why not something else?".
- The basic question is prepared in `audit/03_qa_prep.md` Q2.

**(c) Answer**
- The external comparison was itself an aim (A4), so we report the negative result:
  - rebuilt occupation-wage features: +0.00005 (p = 0.86)
  - legacy features: +0.00033 (p = 0.21)
  - permuting all 10 external columns in U1: drops AUROC by only 0.0003
- Keeping or dropping them makes no measurable difference. U1 kept the fixed 696-column feature set so that the ablation and the final model stay comparable.
- We did not add other sources, because Home Credit has no country, region or calendar-date key. Turning `DAYS_*` offsets into dates would be a fabricated join, so the only valid key was `OCCUPATION_TYPE`.
- Applicant-level alternative data (utility, telecom) does not exist in this dataset.

**(d) 口頭回答（約 40 秒）**
外部資料的評估本身就是我們的研究目標之一，所以我們把負面結果報出來：重建後的職業薪資特徵只多 0.00005、p 等於 0.86；舊版多 0.00033、p 等於 0.21；在 U1 裡把 10 個外部欄位一起打亂，也只掉 0.0003。留著或拿掉都沒有可量測的差別，我們保留是為了讓消融實驗和最終模型用同一套 696 個特徵、可以直接比較。沒有找其他外部資料，是因為 Home Credit 沒有國家、地區或日曆日期可以串接；把 DAYS 欄位推算成日期等於捏造串接鍵，我們不做。唯一合法的鍵是職業類別。申請人層級的替代資料，例如水電或電信繳費，這個資料集沒有。

**(e) Evidence**
- +0.00005 (p = 0.86) and +0.00033 (p = 0.21): `audit/checkpoint_c.md:57` (`results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json`); slides 17 and 36.
- External family permutation drop 0.0003 (10 columns): `audit/checkpoint_c.md:110` (FE4).
- No country or date key; DAYS_* not converted: `audit/03_qa_prep.md` (Q2 "If pressed"); slide 17.

**(f) Risky follow-ups**
- **"Why not use region columns as a key?"**
  - We know of no verified mapping from Home Credit's region fields to real regions. Do not invent one.
  - Macro and regional data entered only as labelled scenario variables (slide 17).
- **"Then why is it listed as a contribution?"**
  - Because a controlled negative result with a validity audit is the contribution. Before the audit, the external-ablation runs differed by at most 0.0004 AUROC, and that spread came from random column sampling, not from the external data (`audit/external_data_validity.md` §1 and §6).

**(g) Speaker:** 李嘉盛 (aims and insights). Backup: 黃昱博.

---

## B14. Why not focal loss or cost-sensitive training?

**(a) Question**
- 中文：處理不平衡為什麼只試 class weight 和重抽樣？為什麼不用 focal loss 或直接把錯誤成本放進損失函數？
- English: For imbalance you tried class weights and resampling. Why not focal loss or cost-sensitive loss functions?

**(b) Likelihood: Low.** It is a natural "why not" after slide 35. The SMOTE variants (ADASYN etc.) are already prepared in `QA_PREP.md` Q6 follow-ups.

**(c) Answer**
- **We did not try focal loss or a custom cost-sensitive loss.** The reweighting we did try barely moved ranking on full data:
  - class weight: +0.0009 (pooled fixed-effect p = 0.006, but significant in only 2 of 5 folds)
  - ROS: +0.0005 (p = 0.16)
  - RUS: −0.0032
- Class weights also broke calibration (ECE 0.294). Focal loss reweights examples in a similar spirit, so we expected little ranking gain. That is an expectation, not a measurement.
- Asymmetric costs are handled at the **decision** stage instead: cost-based thresholds on calibrated probabilities. Under all four profit assumptions, U1 had the highest cross-fitted profit.

**(d) 口頭回答（約 40 秒）**
Focal loss 和自訂成本的損失函數我們沒有試。原因是我們試過的重新加權，對排序幾乎沒有影響：全資料上 class weight 只多 0.0009，而且只有兩折顯著；ROS 多 0.0005、不顯著；RUS 反而少 0.0032；同時 class weight 讓 ECE 變成 0.294。Focal loss 本質上也是重新加權樣本，所以我們預期排序不會有大改變，但這是推測，不是量測。不對稱成本我們放在決策階段處理：用校準好的機率配合成本門檻，在四種成本假設下 U1 的交叉擬合利潤都是最高的。

**(e) Evidence**
- Class weight +0.0009 (2 of 5 folds significant), ROS +0.0005 (p 0.159), RUS −0.0032: `results/findings/h2_full_pooled/h2_pooled_delong.csv` (approx_fixed_effect_delta, n_folds_sig_pos, approx_fixed_effect_p).
- ECE 0.294: `results/findings/h2_full_pooled/h2_pooled_arms.csv` (class_weight ece10_mean 0.29393).
- Profit, U1 highest in all 4 cells: `audit/checkpoint_c.md:72` (U8, `results/runs/20261205T161458Z_u8_profit_curve_full`).
- No focal loss in the code: a repository search for "focal" finds no matches.

**(f) Risky follow-up**
- **"ADASYN / Borderline-SMOTE?"** Use the prepared answer in `docs/qa/QA_PREP.md` Q6 "Likely follow-ups". Not run by us; the teammate did not implement them either (`tables/teammate_stage1_4/SOURCE.md`).

**(g) Speaker:** 簡駿騏 (metrics and results). Backup: 黃昱博.

---

## Things to correct on the spot if they come up

- **Slide 27 "Re-implemented" for P1–P5.** The code exists, but our own R5 run was dropped. The Home Credit numbers are the teammate's suite, and P1 (OC-SVM + NSGA-II) has no Home Credit result (B5).
- **Slide 21 "tuned".** Say "two hand-set configurations, chosen on an inner holdout", not "hyperparameter search" (B2).
- **Slide 38 "Tuning and seed averaging beat novelty".** This holds only among the tree-based and prototype methods we tested. No neural or sequence model was tried (B3, B11).
- **Slide 36: monotone and WoE costs** (and the EBM result, which is not on the slides) are measured against the 300-tree free LightGBM (0.7851), not against U1 (B8).
