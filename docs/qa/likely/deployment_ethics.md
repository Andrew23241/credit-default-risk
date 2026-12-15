# Likely live questions: deployment, fairness, robustness, limitations (lens: deployment_ethics)

Prepared for the live Q&A of 2026-12-15. This file takes the instructor's view on real-world use: fairness, explanations, stability, drift, cost, selection bias, limitations and how we checked our numbers.

**Not repeated here:** the written TA questions Q1 to Q9 in `docs/qa/QA_PREP.md` (thin-file applicants, train/test shift and adversarial validation, class weight + Platt, Cash-loan subgroup, SMOTE, 80% approval and asymmetric costs). Where a follow-up leads back to one of them, the entry points to it.

**Rules used:** every number below comes from a repo file, cited as `path: key`. "Pilot" means a sampled run (usually 20% sample, fold 1), and pilots are labelled. Where we did not test something, the answer says so.

**Slide pages** follow the uploaded deck text (slide 33 = full metric table, 35 = imbalance/calibration, 39 = conclusion, 40 = limitations).

| # | Question (short) | Likelihood | Speaker |
|---|---|---|---|
| 1 | Do you use gender/age? Is the gender approval gap discrimination? | High | 李嘉盛 |
| 2 | Biggest limitation, and what would you do with more time? | High | 李嘉盛 |
| 3 | Labels exist only for approved loans: selection bias / reject inference? | High | 黃昱博 |
| 4 | Can you explain a rejection to an applicant? | Medium-High | 黃昱博 |
| 5 | How do we know your numbers are correct? | Medium-High | 黃昱博 |
| 6 | Why not fix the gap with group thresholds, or drop gender? | Medium-High | 簡駿騏 |
| 7 | After deployment, how would you detect drift? | Medium | 簡駿騏 |
| 8 | Same applicant, different decision across seeds/models? | Medium | 簡駿騏 |
| 9 | The model depends on EXT_SOURCE black-box scores. Is that a risk? | Medium | 李嘉盛 |
| 10 | A lender with a different default rate: are the PDs still valid? | Medium | 李嘉盛 |
| 11 | Is every feature available at decision time (look-ahead)? | Medium | 黃昱博 |
| 12 | Cost and latency: is the 3-seed bag worth it? | Medium-Low | 簡駿騏 |
| 13 | Would you deploy it? Where does a human come in? | Medium-Low | 李嘉盛 |
| 14 | Which defaulters does the model miss, and are labels noisy? | Low | 簡駿騏 |

---

## 1. Do you use gender or age as features? Is the gender approval gap discrimination?

**(a) Question**
- 中文：你們的模型有用到性別、年齡嗎？投影片說男性核准率比女性低很多，這算不算歧視？
- English: Does the model use gender or age? Men are approved much less often than women. Is that discrimination?

**(b) Likelihood: High.** Fairness is the standard ethics question for credit scoring, and our report has a full fairness audit (H7, D2) that is not on the slides, so the instructor may probe whether we looked at it.

**(c) Answer**
- Age (`DAYS_BIRTH`) is a direct input. Gender has no column of its own, but it enters indirectly: through a fold-safe target encoding and a frequency encoding of the gender × education × income-type cohort, and through the occupation × organisation × gender × education group key behind the `__group_mean` / `__group_diff` features. In the default LightGBM (R6) the cohort target encoding is the 4th most important feature by mean |SHAP|. The U1 pipelines store no feature names, so we have no U1 SHAP ranking.
- At one shared cut-off (80% approval; H7 uses the U1 seed-42 OOF, not the bag), ranking quality is similar (AUROC 0.790 women vs 0.780 men), but approval is not: 83.7% vs 72.8%.
- Repaying men are rejected 1.70 times as often as repaying women (23.0% vs 13.6%). The gap follows the base rates (default rate 10.1% vs 7.0%).
- Age gives the largest gap: approval is 61.6% under 25 and 96.4% for 65+.
- We report this as a measured disparity, not a legal judgement. The model card says the model must not be used for decisions on protected attributes.

**(d) 口頭回答**
謝謝老師。年齡 DAYS_BIRTH 是直接的輸入特徵。性別沒有單獨的欄位，但它會間接進入模型：一個是「性別 × 學歷 × 收入類型」組合的 target encoding 和頻率編碼，另一個是包含性別的職業 × 機構分組特徵。那個 target encoding 在預設 LightGBM 的 SHAP 重要度排第 4；U1 的 pipeline 沒有存特徵名稱，所以 U1 沒有對應的排名。我們在報告裡做了完整的公平性檢查，用 U1 seed 42：同一個門檻、核准 80% 的情況下，男女的 AUROC 差不多，0.790 對 0.780，代表排序品質相近；但核准率差很多，女性 83.7%、男性 72.8%，不會違約的男性被拒絕的比例是女性的 1.70 倍。主要原因是兩組的違約率本來就不同，男性 10.1%、女性 7.0%。年齡的差距更大，25 歲以下核准率 61.6%，65 歲以上 96.4%。我們把這當成量測到的差距來報告，不做法律判斷；model card 也寫明這個模型不能用在以受保護屬性做決策的情境。

**(e) Evidence**
- Cohort encoding and group key use gender: `src/preprocessing.py: cohort_columns default ("CODE_GENDER","NAME_EDUCATION_TYPE","NAME_INCOME_TYPE")`, `_group_key`, cited in `report/latex/appendix/model_card.tex:178`.
- SHAP rank 4 (R6 default LightGBM; no U1 ranking): `results/runs/20261205T164039Z_posthoc_full/shap_global.csv: rank 4 _gender_education_income_cohort__target_mean`; `model_card.tex:179`.
- H7 model: `results/runs/20261205T161414Z_findings_h7_fairness/summary.json: oof .../lightgbm_tuned_u1_all_features.csv` (U1 seed 42; `report/latex/sections/results/r_robustness_fairness.tex:14`).
- AUROC, approval, rejection rates and default rates by gender and age: `results/runs/20261205T161414Z_findings_h7_fairness/h7_subgroups.csv: CODE_GENDER F/M auroc 0.78963/0.77996, approval_rate 0.83742/0.72790, fpr_reject_nondefaulters 0.13551/0.23045, default_rate 0.06999/0.10142; age_band <25 approval_rate 0.61571, 65+ 0.96356`.
- Usage restriction: `report/latex/appendix/model_card.tex:67`.

**(f) Risky follow-up: "So remove gender and the problem is solved?"**
- No. Proxies remain. Occupation, organisation type, income type and education are strong age and gender proxies.
- The `DAYS_EMPLOYED` pensioner placeholder matches `NAME_INCOME_TYPE` ∈ {Pensioner, Unemployed} on all 55,374 flagged rows (`results/findings/c6_data_quality_full/summary.json: sentinel_proxies n_both 55374`).
- We did **not** train a gender-blind U1. It needs a full-data training run, and the model card still has a `\todo` for it (`model_card.tex:181`). See Q6.

**(g) Speaker:** 李嘉盛 (business and ethics framing). 簡駿騏 backs up the table numbers.

---

## 2. What is your biggest limitation, and what would you do with more time?

**(a) Question**
- 中文：你們認為這個專案最大的限制是什麼？如果再給你們一個月，會先做什麼？
- English: What is the biggest limitation of the project, and what would you do first with another month?

**(b) Likelihood: High.** Slide 40 is the limitations slide, and "Conclusion and Limitation" is a required section of the presentation (`docs/course/DSP-2026Fall-Term-Project-Final_Presentation (2).pdf`, item G).

**(c) Answer**
- **Generalisation is our biggest limitation.** There is no date or country field, and the Kaggle test set differs from train.
- Reweighting U1 to the test coverage pattern lowers estimated AUROC by 0.0040, and the adversarial classifier separates train from test at AUROC 0.890.
- We cannot test over time at all. There are no calendar dates, and we chose not to derive dates from `DAYS_*`.
- **Second, compute.** Most comparisons use one seed, repeated 3×5 CV was not run, and FL-Median was fitted only on a 4,000-row-per-class subsample.
- **With more time we would do four things, each listed as open in the report:**
  1. A gender-blind U1 and a fresh fairness audit.
  2. Per-group calibration.
  3. The conformal reject option on full data.
  4. The planned GLVQ-style joint prototype learning and the primal-dual audit of FL-Median.

**(d) 口頭回答**
我們認為最大的限制是「外部有效性」。資料沒有日期也沒有國家欄位，所以完全沒辦法做時間上的驗證；我們也刻意不從 DAYS 欄位去推算日期。Kaggle 測試集和訓練集分布不同，用對抗式分類器可以 0.890 的 AUROC 分辨出來，把訓練資料重新加權成測試集的資料覆蓋型態後，U1 的估計 AUROC 會降 0.004。第二個限制是運算資源：我們只有一台 CPU，大部分比較只用一個 seed，沒有跑重複的 3×5 交叉驗證，FL-Median 也只在每類 4,000 筆的子樣本上擬合。如果再給一個月，我們會先做四件報告裡已經列出的事：訓練不含性別資訊的 U1 並重做公平性檢查、檢查各群組的校準、把 conformal 拒絕選項跑在全資料上，以及做 GLVQ 式的原型聯合學習與 FL-Median 的 primal-dual 檢驗。

**(e) Evidence**
- −0.0040: `results/findings/h5_shift_coverage_full/lightgbm_tuned_u1_all_features/summary.json: joint_gap_vs_overall -0.003955`.
- 0.890: `results/findings/qa_shift_adversarial/20261214T000000Z/summary.json: partA_adversarial.variants V1_app_raw.auroc 0.8903`.
- No dates derived, one seed, no 3×5 CV, FL subsample: `report/latex/sections/07_conclusion.tex` (L2, L5; `config.yaml: ablation.fl_fit_rows 4000`).
- Future work list: `07_conclusion.tex` §Future Work (GLVQ, primal-dual, conformal); gender-blind `\todo`: `report/latex/appendix/model_card.tex:181`; per-group calibration not checked: `model_card.tex:154`. Note that the gender-blind U1 and per-group calibration are open items in the model card, not in the §Future Work list.

**(f) Risky follow-up: "Why not use one month of compute on more seeds instead?"**
- Seed noise is already measured. The three U1 seeds differ by at most 0.0004 AUROC (`results/findings/d1_seed_rashomon_full/20261206T013755Z/summary.json: u1_3seeds auroc_range 0.00043`).
- More seeds would tighten the ablation conclusions but would not change the shift and fairness limitations.
- Be ready to admit that the significant E8 result (+0.0011) is within seed noise as measured in the H1 pilot (seed SD 0.0009-0.0014; 20% sample, one fold) (QA_PREP §D row 6).

**(g) Speaker:** 李嘉盛 (conclusion).

---

## 3. You only have labels for loans that were granted. What about selection bias and reject inference?

**(a) Question**
- 中文：訓練資料只有「被核准」的貸款才有違約標籤，被拒絕的人根本不在資料裡。這樣模型是不是有選擇偏誤？你們有做 reject inference 嗎？
- English: Labels exist only for approved loans; rejected applicants are not in the data. Isn't the model biased by the lender's past approval policy? Did you try reject inference?

**(b) Likelihood: High.** It is the classic credit-scoring objection. It is not on any slide, and the deck's motivation (slide 4, "financial inclusion") invites it.

**(c) Answer**
- Yes, the model learns only from previously approved applicants. This is stated in the model card and datasheet.
- We tried reject inference (S1, pilot: 20% sample, fold 1). We used refused **previous** applications of training applicants as pseudo-rows: 27,511 rows from 15,286 applicants.
- Neither fuzzy augmentation (+0.0026 AUROC, p = 0.43) nor parcelling (−0.0017, p = 0.64) gave a significant gain. Labelling every refusal as "bad" cost 0.063.
- The basic limit is that validation can only use labelled, approved applicants. No method can show how well it ranks the "through-the-door" population without outcomes for rejected applicants.

**(d) 口頭回答**
老師說得對，這是信用評分最根本的限制之一。我們的標籤只來自過去被核准的貸款，所以模型學到的是「在舊審核政策下被核准的人」裡面的風險排序，這點我們在 model card 和資料說明裡都有寫。我們有試 reject inference，這是 pilot，20% 樣本、只用第 1 折：把訓練集申請人過去「被拒絕的舊申請」當成虛擬樣本，總共 27,511 筆。fuzzy 擴增 AUROC 加 0.0026、p 值 0.43；parcelling 減 0.0017、p 值 0.64，都不顯著；如果把被拒絕的一律標成違約，AUROC 反而掉 0.063。不過要誠實說，驗證只能用有標籤的核准案件，所以任何 reject inference 方法對「所有申請人」的效果，我們都沒辦法直接驗證。

**(e) Evidence**
- `results/smoke/20261205T163047Z_pilot_s1_reject_inference/summary.json`:
  - `sample_frac 0.2, fold 1`;
  - `mapping.n_pseudo_rows 27511, n_owner_applicants 15286`;
  - `variants ri_fuzzy delta_vs_baseline 0.002571 p 0.435; ri_parcel -0.0017 p 0.644; ri_hard_bad -0.0632`.
- Label statement: `report/latex/appendix/model_card.tex:184, 221`.

**(f) Risky follow-up: "Why only a pilot? Why not full data?"**
- S1 was in the stretch tier, run only if time remained after the promoted runs (`audit/checkpoint_c.md`; `report/latex/appendix/progress_log.tex:80`).
- The pilot showed no gain, so the full run had low priority.
- If asked whether the pilot is stable: the reported run is the last of several iterations of the same pilot. Earlier versions in `results/smoke/` also showed no gain (fuzzy −0.0032 and −0.0361, hard-bad −0.110; `20261205T131009Z_` and `20261205T162308Z_pilot_s1_reject_inference/summary.json: variants delta_vs_baseline`). `audit/checkpoint_c.md:83` records hard-bad as −0.13 from an earlier iteration. Quote the report's run (−0.063) and say every version agrees: no gain.
- If pushed, admit that a refused previous application is not the same as being rejected for this loan, so the pseudo-rows are only a proxy for true rejects.
- What we would do with a lender's cooperation: approve a small random sample of applicants the model would reject, to obtain unbiased outcomes.

**(g) Speaker:** 黃昱博 (data preparation and method design).

---

## 4. If the model rejects someone, can you explain why? Are the explanations stable?

**(a) Question**
- 中文：如果模型拒絕一個申請人，你們能告訴他原因嗎？這些解釋穩定嗎？他要怎麼做才能被核准？
- English: If an applicant is rejected, can you tell them why, and are those explanations stable? What could they change to be approved?

**(b) Likelihood: Medium-High.** Prototypes were motivated by "feature-level explanations" (slide 19), and slide 36 discusses the cost of interpretability, so explainability for one person is a natural follow-up.

**(c) Answer**
- Per-applicant TreeSHAP for U1 is exact: additivity error < 1e-13 (FE6).
- The global ranking is stable (mean Spearman 0.959 over 105 pairs of fold/seed models), but the top of the list moves: top-10 Jaccard averages 0.695 (minimum 0.43). A ranked "top reasons" list would therefore change between seeds.
- For recourse, a pilot (C5: 20% sample, fold 1, default LightGBM, not U1) found that 58.4% of rejected applicants would be approved after reducing the loan (median cut 50%).
- In 30% of those feasible cases the score is not monotone in loan size. Some features, such as cohort and neighbour target means, are not things an applicant can act on.
- So the model card states that the model is **not** for adverse-action reasons.

**(d) 口頭回答**
技術上可以：我們對最終 U1 模型算了 TreeSHAP，加總誤差小於 10 的負 13 次方，所以每個人的解釋是精確的。但我們也測了穩定性，五折乘三個 seed 共 15 個模型，整體特徵重要度排名的 Spearman 平均 0.959，很穩；可是前 10 名的 Jaccard 平均只有 0.695，最低 0.43，代表「前幾大拒絕理由」換一個 seed 就可能不一樣。至於申請人怎麼做才能被核准，我們做了一個 pilot，20% 樣本、第 1 折、用預設 LightGBM 不是 U1：被拒絕的人裡 58.4% 把貸款金額降低後可以被核准，中位數是降一半；但其中約 30% 分數對金額不是單調的。所以我們在 model card 裡明確寫，這個模型不能拿來給申請人正式的拒絕理由。

**(e) Evidence**
- `results/findings/fe6_shap_stability_full/20261206T015106Z/summary.json: max_additivity_abs_err 4.62e-14, n_cells 15`.
- `fe6_pair_summary.csv: all_pairs spearman_all mean 0.958997 (n_pairs 105); jaccard_top10 mean 0.695390, min 0.428571`.
- `results/smoke/20261205T165128Z_pilot_c5_recourse/summary.json`:
  - `sample_frac 0.2, fold 1, valid_auroc 0.76394`;
  - `feasible_share 0.58381, median_reduction_pct 50.0, nonmonotone_share_of_feasible 0.30305`.
- Out-of-scope statement: `report/latex/appendix/model_card.tex:66, 160-161`.

**(f) Risky follow-up: "Then why not use the interpretable scorecard or EBM?"**
- That is a trade-off we measured on full data.
- The EBM on the top 50 features matches LightGBM on the same 50 (+0.0001, p = 0.83) but is 0.0033 below the free LightGBM (p = 2e-10) (`results/findings/s4_full_pooled/pooled_delong.csv`).
- The WoE scorecard reaches 0.7619 (`results/runs/20261205T125722Z_findings_f4_interpretability_cost/metrics.csv: woe_oof`).
- A lender who needs reason codes could accept that cost. That is a business decision; we did not make it for them.

**(g) Speaker:** 黃昱博 (explanations, prototypes and method design).

---

## 5. How do we know your numbers are correct? How did you verify them?

**(a) Question**
- 中文：你們做了這麼多實驗、這麼多數字，怎麼確定沒有算錯、沒有資料外洩？
- English: You report many experiments. How did you make sure the numbers are right and there is no leakage?

**(b) Likelihood: Medium-High.** "Claims vs. Evidence" and "Data leakage" are both on the course common-issues list (`docs/course/DSP_2026_Progress_Review_Common_Issues.pdf`, Experimental Setting and Research Alignment pages). Our deck also had a prototype collapse on Kaggle (slide 16).

**(c) Answer**
- **Code audit.** Before the final runs we audited the code against the course requirements: 110 rows (20 pass, 40 partial, 49 fail, 1 N/A; 39 rated priority P0). We fixed the P0 items (scaling bug, in-sample stackers and calibrators, fold drift, result logging) before the full-data runs. Not every failed row was fixed; some P1 items, such as the matched-K and leave-one-out ablations, were never run.
- **Leakage checks.** Validation labels never fit a model or choose a threshold. A shuffled-label run through the real pipeline gives AUROC 0.500 on average (pilot, 5% sample), against 0.733 with true labels.
- **Inference parity.** The Kaggle inference path reproduces U1's OOF predictions to a maximum difference of 5.9e-8.
- **Numbers.** Every number in the report carries a `% SRC` comment pointing to its result file, and `report/CLAIMS_EVIDENCE.md` checks each claim against the primary file.
- **Selection.** The final model was chosen by a rule fixed in advance (highest pooled OOF AUROC). The Kaggle leaderboard was never used.

**(d) 口頭回答**
我們用了四層檢查。第一，正式實驗前我們對照課程要求做了完整的程式稽核，110 項裡 20 項通過、40 項部分通過、49 項不通過；其中 39 項列為最優先的 P0，像 scaling 錯誤、在同一批資料上訓練又評分的 stacker、各模組 fold 不一致，我們都先修好才跑全資料實驗。誠實說不是每一項都修了，像 matched-K 和 leave-one-out 消融就沒有跑。第二，防外洩：驗證折的標籤從來不用來訓練或選門檻，我們也做了打亂標籤的檢查，用真實流程跑，AUROC 平均 0.500，真實標籤是 0.733，這是 5% 樣本的檢查。第三，推論路徑和訓練路徑一致：Kaggle 推論程式重算 U1 的 out-of-fold 預測，最大差異 5.9 乘 10 的負 8 次方。第四，報告裡每個數字後面都有 SRC 註解指向結果檔，CLAIMS_EVIDENCE 這份文件逐條核對。最後，最終模型是用事先訂好的規則選的，也就是 OOF AUROC 最高的那個，排行榜只當參考，從來沒拿來選模型。

**(e) Evidence**
- Audit tally: `audit/01_audit_report.md: line 7 "Tally: 110 rows. ✅ 20 · ⚠️ 40 · ❌ 49 · N/A 1. Priority: P0 39 · P1 61 · P2 10"`.
- P0 fixes done, P1 partly open: `audit/STATUS.md` §P0 (all checked) and §P1 (`[ ] matched-K + LOO + external ablation`); not scheduled: `07_conclusion.tex` §Pending `\resultpending`.
- Shuffled labels: `results/smoke/20261205T055503Z_pilot_sanity_shuffled_labels/summary.json` (as cited in `report/latex/sections/06_results.tex:580`: 0.485 / 0.496 / 0.519, mean 0.500, true 0.733).
- Parity: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json: parity_vs_r1.max_abs_diff 5.93e-8`.
- Claims ledger: `report/CLAIMS_EVIDENCE.md`.
- Pre-registered rule: `tables/kaggle_submissions.csv: notes "CV pick (pre-registered rule: highest full OOF AUROC)"`.
- Unit tests: 60 `tests/test_*.py` files (count of the directory).

**(f) Risky follow-up: "Your own audit found 49 failures. Doesn't that mean the earlier results were wrong?"**
- Yes, some were. The pre-audit prototype submissions scored 0.55 / 0.51 because of a scaling bug (slide 16).
- That is why every headline result on the final slides comes from post-audit full-data runs. The few sampled diagnostics (for example the class-geometry slide, 20% sample, fold 1) are labelled as such on the slide.
- Say it plainly: the audit is how we found the bug.

**(g) Speaker:** 黃昱博 (evaluation design).

---

## 6. Why not fix the gender gap with group-specific thresholds, or just remove gender?

**(a) Question**
- 中文：既然男女核准率差這麼多，為什麼不用不同門檻讓兩組核准率一樣？或乾脆把性別相關特徵拿掉？
- English: Why not use group-specific thresholds to equalise approval, or simply drop the gender-derived features?

**(b) Likelihood: Medium-High.** This follows directly from Q1. The D2 analysis exists in the report, and the gender-blind variant is an open `\todo`.

**(c) Answer**
- We tested group thresholds as an analysis on the U1 bag (D2, full data). Closing one gap opens another.
- Equal approval by gender removes the 11.0-point approval gap, but the gap in default rate among approved applicants doubles, from 1.03 to 2.24 points. Profit falls by 59 M [−84, −34] (in `AMT_CREDIT` units, illustrative margin 0.05, LGD 0.45).
- By age the effect is larger: that gap rises from 2.70 to 6.12 points.
- Group thresholds also need the protected attribute at decision time, which may itself be prohibited, and the fairness criteria conflict, so we do not recommend one.
- We did not test dropping gender. A gender-blind U1 needs a full-data training run (about 5,451 s fit per seed plus feature building), and proxies would remain (Q1).

**(d) 口頭回答**
我們有用全資料、在最終 U1 模型上做過這個分析，但只當分析，不當建議。結果是「補了一個洞，另一個洞就變大」：如果讓男女核准率一樣，11.0 個百分點的核准率差距消失了，可是「被核准者的違約率」差距從 1.03 變成 2.24 個百分點，多了一倍；在假設的利差 5%、LGD 45% 下，利潤少了大約 5,900 萬，信賴區間不含 0。年齡更明顯，差距從 2.70 變 6.12 個百分點。而且分組門檻在決策時要用到性別本身，這在很多地方是不被允許的。至於把性別拿掉，我們誠實說還沒做，因為要重新訓練全資料的 U1；而且職業、收入類型這些特徵仍然是性別和年齡的代理變數，拿掉性別不等於消除差距。

**(e) Evidence**
- `results/findings/d2_fair_thresholds/20261206T013914Z/d2_policies.csv`:
  - `CODE_GENDER single gap_approval_rate 0.10977, gap_default_rate_among_approved 0.01029; equal_approval 0.00002, 0.02236`;
  - `age_band single 0.02698, equal_approval 0.06117`.
- Profit: `d2_diffs_vs_single.csv: CODE_GENDER equal_approval profit_m0.05_lgd0.45 -59.50M [-83.96M, -33.94M]`.
- Disclaimer: `d2 summary.json: disclaimer`.
- Fit time: `results/findings/o10_cost_pareto_full/cost_pareto.csv: U1 u1_seed42 fit_seconds_total 5450.78, feature_seconds_total 5231.45`.

**(f) Risky follow-up: "Which fairness definition do you think is right?"**
- Do not pick one.
- With different base rates (10.1% vs 7.0%), calibration within groups and equal error rates cannot both hold (`model_card.tex:183`). The choice is a policy and legal decision.
- Admit that per-group calibration was not checked (`model_card.tex:154`). It is the first thing we would add, because it needs no retraining, only the existing OOF file.

**(g) Speaker:** 簡駿騏 (results). 李嘉盛 adds the policy sentence.

---

## 7. After deployment, how would you detect that the model is drifting?

**(a) Question**
- 中文：模型上線之後，你們怎麼知道它開始失準了？有做漂移監控嗎？
- English: Once deployed, how would you know the model is degrading? Did you look at drift monitoring?

**(b) Likelihood: Medium.** "Deployment (Optional)" is part of the required CRISP-DM steps (final-presentation PDF, item D.1), and slide 37 shows the train/test shift.

**(c) Answer**
- **O9 (PSI).** We measured train-to-test drift as a monitoring dry run. The bag's score PSI is 0.009 (stable, below the 0.10 threshold). Within revolving loans it is moderate (0.120), but on only 439 test loans.
- Of 120 raw columns, 116 are stable. The largest shift is not a column but the `bureau_balance` coverage flag (PSI 1.55).
- **D3 (calibration under shift).** Reweighted to test coverage, calibration holds (ECE 0.0020, slope 1.001). But the test mean PD is 0.0735, against 0.0845 expected from the coverage mix alone, so the population also differs within coverage groups.
- **Over time.** We cannot measure drift over time because there are no calendar dates. In production we would track score PSI, feature PSI, coverage flags and, once labels arrive, ECE by month.

**(d) 口頭回答**
我們把訓練集到測試集當成一次「上線前的監控演練」。O9 用 PSI 看分數分布，整體 0.009，屬於穩定，小於 0.10 的門檻；循環貸款裡是 0.120，屬於中度，但測試集只有 439 筆。120 個原始欄位裡 116 個穩定，最大的漂移其實不是某個欄位，而是「有沒有 bureau_balance 紀錄」這個覆蓋旗標，PSI 1.55。D3 檢查校準，重新加權到測試集的覆蓋型態後 ECE 仍是 0.0020、斜率 1.001；但測試集平均預測違約率是 0.0735，比只看覆蓋變化預期的 0.0845 低，代表同一覆蓋群組內的人也不一樣。因為資料沒有日期，我們沒辦法量測隨時間的漂移。真正上線的話，我們會每月追蹤分數 PSI、特徵 PSI、覆蓋旗標，等標籤回來後再看 ECE。

**(e) Evidence**
- `results/findings/o9_psi_drift_full/psi_score.csv: all psi 0.00934; Revolving loans psi 0.12040, n_test 439`.
- `o9 summary.json: n_features 120, band_counts stable 116`.
- `psi_flags.csv: has_bureau_balance psi 1.55083`.
- `results/findings/d3_calibration_shift/20261206T014442Z/summary.json`:
  - `overall[joint_6tables] ece_uniform10 0.002048, calib_slope 1.00145`;
  - `test_check train_mean_pd_reweighted_joint 0.084460, test_mean_pd 0.073477`.
- PSI bands: `scripts/findings/o9_psi_drift.py` docstring.

**(f) Risky follow-up: "PSI 1.55 is huge. Isn't the model invalid on the test set?"**
- PSI 1.55 is on a coverage flag, not on the score; the score PSI is 0.009.
- Its effect on ranking is estimated at −0.0040 AUROC (H5), and the Kaggle private score (0.79078) is close to CV (0.79056).
- Details are in QA_PREP Q2.

**(g) Speaker:** 簡駿騏 (results and metrics).

---

## 8. If you retrain with another seed, does the same applicant get the same decision?

**(a) Question**
- 中文：同一個申請人，換一個隨機種子或換一個差不多好的模型，決定會不會不一樣？小幅改動收入或貸款金額呢？
- English: Would the same applicant get the same decision under a different seed or an equally good model? What about small input changes?

**(b) Likelihood: Medium.** Seeds come up on slide 21 (3-seed bag), and the course common issues ask for multi-seed reliability. The instructor may ask whether "equally accurate" also means "same decisions".

**(c) Answer**
- **Seeds (D1, full data, 80% approval).** U1's three seeds differ by at most 0.0004 AUROC, but 3.8% of applicants get different decisions. The bag disagrees with each of its members on 1.4–1.5%.
- **Models (C3).** Four GBMs within 0.011 AUROC disagree on 8.5% of applicants.
- Ambiguous applicants default more often (12.7% vs 7.6% for the four GBMs), so they sit near the cut-off. They are concentrated among the young (1.63 times the average ambiguity under 25).
- **Input changes (C7, full data).** A 5% higher credit amount flips 3.1% of U1 decisions, against 2.7% for default LightGBM. U1 is not the more stable model, and the 20% pilot had suggested the opposite.

**(d) 口頭回答**
我們在全資料、核准 80% 下量過。只換 seed，三個 U1 的 AUROC 最多差 0.0004，但有 3.8% 的申請人決定會不同；最終的三 seed 平均模型和單一成員不一致的比例是 1.4% 到 1.5%。換成四個 AUROC 只差 0.011 的 GBM，不一致的比例是 8.5%。這些「模稜兩可」的人違約率比較高，12.7% 對 7.6%，代表他們本來就在門檻附近，而且 25 歲以下的人比例特別高，是平均的 1.63 倍。小幅改動輸入的部分，貸款金額加 5%，U1 有 3.1% 的決定會翻轉，預設 LightGBM 是 2.7%，所以 U1 並沒有比較穩；20% 的 pilot 原本顯示相反，全資料沒有重現，我們就照全資料報告。

**(e) Evidence**
- `results/findings/d1_seed_rashomon_full/20261206T013755Z/d1_sets.csv: u1_3seeds auroc_range 0.00043, ambiguity 0.03750`.
- `d1_bag_vs_seeds.csv: disagreement_with_bag 0.01407 / 0.01457 / 0.01469`.
- `results/findings/c3_rashomon_full/20261205T164228Z/summary.json: sets[gbm_only] auroc_range 0.01059, ambiguity 0.08453, default_rate_ambiguous 0.12665, unambiguous 0.07649`.
- `c3_full_subgroups.csv: gbm_only <25 ambiguity_ratio 1.6267`.
- `results/findings/c7_full_pooled/pooled_flip_shares.csv: credit_+5pct tuned_u1 0.031345, default 0.026610`.
- Pilot reversal: `audit/checkpoint_c.md` (C7 pilot line).

**(f) Risky follow-up: "So 3.8% of people get a random decision. Is that acceptable?"**
- It is the price of a hard cut-off on scores that are uncertain near it.
- The remedy we propose is a review band. In the conformal pilot (F3: 20% sample, fold 1, α = 0.10), 49.1% of applicants are decided automatically and 50.9% go to review (`results/smoke/20261205T055333Z_pilot_f3_conformal_reject/summary_by_alpha.csv: conformal_mondrian 0.1 share_singleton_mean 0.4906, share_review_mean 0.5094`).
- The full-data version was not run.

**(g) Speaker:** 簡駿騏 (results).

---

## 9. The model depends heavily on EXT_SOURCE scores whose meaning is unknown. Isn't that a deployment risk?

**(a) Question**
- 中文：你們的模型很依賴 EXT_SOURCE 這三個外部分數，但沒人知道它們怎麼算的。如果實際上拿不到這些分數，模型還能用嗎？
- English: The model leans on three EXT_SOURCE scores of unknown origin. If a lender did not have them, would the model still work?

**(b) Likelihood: Medium.** EXT_SOURCE_1 is on slides 7 and 13. An examiner who knows the dataset will know these are opaque third-party scores.

**(c) Answer**
- Yes, it is a dependency, and we measured it.
- **F2 (refit without the columns, full data, default LightGBM configuration).** Removing all 52 EXT_SOURCE-derived columns costs 0.0271 AUROC [0.0252, 0.0291] (0.7851 → 0.7580).
- **FE4 (fixed U1 model, no refit).** Permuting the 29-column EXT_SOURCE family drops AUROC by 0.0711, more than three times the next family.
- So the model still ranks without them (about 0.758), but clearly worse.
- Their provenance is undocumented by Home Credit, which the model card lists as a caveat.

**(d) 口頭回答**
是的，這是一個依賴，我們有量化。F2 在全資料上重新訓練，把 52 個和 EXT_SOURCE 相關的欄位全部拿掉，AUROC 從 0.7851 掉到 0.7580，損失 0.0271，信賴區間 0.0252 到 0.0291，這是預設 LightGBM 設定。FE4 是在不重新訓練的 U1 上，把 29 個 EXT_SOURCE 欄位一起打亂，AUROC 掉 0.0711，是第二名特徵群的三倍以上。所以沒有這些分數模型還能排序，大約 0.758，但明顯比較差。Home Credit 沒有說明這些分數怎麼來的，我們在 model card 裡把它列為使用限制。

**(e) Evidence**
- `results/runs/20261205T125721Z_findings_f2_ext_source_dependence/metrics.csv: baseline AUROC 0.785121, no_ext 0.757991, delta_vs_reference 0.027130, ci95 0.025195..0.029066`.
- `results/findings/fe4_family_permutation_full/20261208T062511Z/fe4_family_importance.csv: ext_source drop_mean 0.071057 (n_columns 29), app_derived 0.020872`.
- Caveat: `report/latex/appendix/model_card.tex:189-190`.

**(f) Risky follow-up: "Why is FE4 (0.071) so much bigger than F2 (0.027)?"**
- They measure different things.
- F2 refits, so the model recovers signal from correlated proxies. FE4 measures how much the fixed model relies on the family.
- Permutation also feeds the model wrong values, which can cost more than missing values (`report/latex/sections/results/r_features_cost.tex` FE4 paragraph).
- F2 also used the baseline LightGBM, not U1.

**(g) Speaker:** 李嘉盛 (business risk). 黃昱博 backs up the FE4-versus-F2 method point.

---

## 10. A lender whose portfolio has a different default rate: are your probabilities still valid?

**(a) Question**
- 中文：你們的違約機率是在 8% 違約率下校準的。如果另一家銀行的客群違約率是 2% 或 16%，這些機率還能直接用嗎？80% 核准率對銀行到底代表什麼？
- English: Your PDs are calibrated at an 8% default rate. Can a lender with a 2% or 16% portfolio use them directly? And what does an 80% approval rule mean for a lender?

**(b) Likelihood: Medium.** The prior-shift formula is on slide 18. The 80% rule appears on slides 18, 22 and 33, but the written Q7 covered only defaulters caught and asymmetric costs.

**(c) Answer**
- **Without correction (I8, full data).** The bag's mean PD stays at 0.073–0.089 whatever the true rate, and ECE rises to 0.035–0.071.
- **With correction.** The prior-shift correction on slide 18 brings ECE to 0.0004–0.0045, and AUROC is unchanged.
- **Decisions change.** At a 16% default rate with a break-even rule (illustrative margin 0.05, LGD 0.75), raw PDs approve 57.3% for a profit of 794 per applicant. Corrected PDs approve 31.3% for 4,370, close to the in-sample optimum of 4,453.
- **What 80% means.** At 80% approval the bag rejects 57.4% of defaulters and 16.7% of good applicants, and approved applicants default at 4.30%. It is a reporting point, not a recommended policy.

**(d) 口頭回答**
不能直接用，要先做事前機率修正。我們在全資料上模擬違約率 2% 到 16% 的客群：不修正的話，模型平均預測違約率一直停在 0.073 到 0.089，ECE 升到 0.035 到 0.071；用第 18 頁的 prior-shift 公式修正後，ECE 回到 0.0004 到 0.0045，AUROC 完全不變。這會影響決策：違約率 16% 時，用損益兩平規則、假設利差 5%、LGD 75%，沒修正會核准 57.3%、每位申請人獲利約 794；修正後核准 31.3%、獲利 4,370，接近最佳值 4,453。至於 80% 核准率，對銀行的意思是：會拒絕 57.4% 的違約者，但也會拒絕 16.7% 的好客戶，被核准者的違約率是 4.30%。這是我們用來報告的固定操作點，不是建議政策。

**(e) Evidence**
- `results/findings/i8_prior_shift_full/20261206T015334Z/prior_shift_calibration.csv`:
  - `raw mean_pd 0.0731..0.0892, raw ece 0.0354..0.0708 (0.0531 at 2%)`;
  - `prior_corrected ece 0.00038..0.00455, auroc_weighted 0.79056`.
- `prior_shift_thresholds.csv: target 0.16, margin 0.05, lgd 0.75 (breakeven_raw_approval 0.5729, profit_pa 793.66, corrected 0.3128, 4369.84, oracle 4453.48)`.
- `tables/main_metrics_full.csv: U1 bag approve80_Sensitivity 0.57386, approve80_Specificity 0.83282`.
- `results/findings/d2_fair_thresholds/20261206T013914Z/d2_policies.csv: single default_rate_among_approved 0.04300`.

**(f) Risky follow-up: "In practice you don't know the new default rate."**
- Correct, and the report says so. The simulation used the true rate, and we did not run the EM estimator of Saerens et al. (`i8 summary.json: caveats 1-2`; `report/latex/sections/results/r_imbalance_calibration.tex:75`).
- It also assumes pure prior shift, which real portfolios do not satisfy.
- Profit figures are in `AMT_CREDIT` units under assumed economics.

**(g) Speaker:** 李嘉盛 (business).

---

## 11. Are all features available at decision time? Any look-ahead bias?

**(a) Question**
- 中文：你們用的歷史表格特徵，在申請當下真的都拿得到嗎？會不會有「看到未來」的資訊？
- English: Is every feature available at the moment of application, or could some carry information from after the decision?

**(b) Likelihood: Medium.** "Feature Availability / Look-ahead Bias" is an explicit item on the course common-issues list (`docs/course/DSP_2026_Progress_Review_Common_Issues.pdf`, Experimental Setting page).

**(c) Answer**
- **Time columns.** Our audit scanned every time column used. All have maximum ≤ 0 (no event after the application), and the recency windows only look backwards.
- **Not loaded.** `DAYS_CREDIT_ENDDATE` (602,603 rows > 0, contractual) and the previous-application 365243 sentinels are not loaded.
- **One small caveat (left open).** Bureau snapshot fields are "as of last update". 17 bureau rows have `DAYS_CREDIT_UPDATE > 0`, so a few snapshots may postdate the application. The audit rated this low risk, and we did not add the recommended assert or filter.
- **Target-derived features.** Target and neighbour encodings are cross-fitted inside each training fold. A shuffled-label run gives AUROC 0.500 (pilot).

**(d) 口頭回答**
我們的程式稽核有專門檢查這一項。所有用到的時間欄位，最大值都小於等於 0，也就是都在申請日之前；我們的 60 到 365 天視窗也都只往回看。像 DAYS_CREDIT_ENDDATE 這種未來的合約日期，有 60 萬筆是正值，我們根本沒有載入。誠實說還有一個小地方：bureau 的快照欄位是「最後更新時」的值，其中有 17 筆的更新日期在申請日之後，可能帶到一點點申請後的資訊；稽核評為低風險，我們沒有另外加過濾。至於從標籤衍生的特徵，像 target encoding 和鄰居違約率，都是在訓練折內部交叉擬合，打亂標籤的檢查 AUROC 是 0.500，所以沒有看到外洩的跡象。

**(e) Evidence**
- `audit/01_audit_report.md: row R3.2-4`:
  - max ≤ 0 for the used time columns;
  - `DAYS_CREDIT_UPDATE has 17 rows >0 (max 372)`;
  - `DAYS_CREDIT_ENDDATE (602,603 rows >0) ... is not loaded`;
  - severity "Low".
- The recommended asserts are absent in `src/data_loader.py` (no `DAYS_CREDIT_UPDATE` reference found by grep).
- Shuffled labels: see Q5.

**(f) Risky follow-up: "Target encoding and kNN target means in production: where do the labels come from?"**
- From the training set only. The saved fold pipelines carry the fitted encoders, and test rows are only transformed (`model_card.tex:50`; slide 16).
- In production, those encoders would have to be refitted as new outcomes arrive. This is part of the maintenance cost we did not cost out.

**(g) Speaker:** 黃昱博 (data preparation).

---

## 12. What does the model cost to train and to run? Is the 3-seed bag worth it?

**(a) Question**
- 中文：三個 seed 的 bagging 只多了 0.0007 的 AUROC，卻要三倍的時間。實務上值得嗎？預測一個人要多久？
- English: The 3-seed bag adds only 0.0007 AUROC for three times the training time. Is it worth it in practice, and how fast is scoring?

**(b) Likelihood: Medium-Low.** Slides 21 and 33 show the bag. An instructor focused on deployment might ask about cost, but it is less central than fairness.

**(c) Answer**
- **Training cost (O10, full data).** Default LightGBM fits in 193 s over five folds. One U1 seed takes 5,451 s (+0.0055 AUROC), and the bag 18,142 s (+0.0007 more, p < 1e-7). Times are accurate only to a factor of 2–3 because the machine was shared.
- **Scoring is cheap.** On a prebuilt feature matrix, the tuned LightGBM scored all 307,511 OOF rows in 49 s in total. The expensive part is building the six-table features (5,231 s over five folds).
- **Is it worth it?** The gain is small but significant. On decisions, two single seeds disagree on 2.4–2.5% of applicants, and the bag disagrees with each seed on 1.4–1.5%. We did not compare two independently trained bags, so we cannot claim the bag is more stable under retraining. A lender with tight compute could use one seed, or the default LightGBM on the top-80 features (0.7772, 20 s fit time over five folds, feature building excluded).

**(d) 口頭回答**
我們在全資料上量過成本，O10。預設 LightGBM 五折總共訓練 193 秒；一個 U1 seed 是 5,451 秒，AUROC 多 0.0055；三個 seed 是 18,142 秒，再多 0.0007，DeLong p 小於 10 的負 7 次方。這台機器同時跑很多工作，時間只準到兩三倍以內。預測本身很便宜：在已經算好的特徵矩陣上，調參後的 LightGBM 把 30 萬筆全部評分只花 49 秒；真正貴的是從六張歷史表格建特徵，五折總共 5,231 秒。值不值得：增益很小但顯著。決策上，兩個單一 seed 之間有 2.4% 到 2.5% 的人決定不同，bagging 和單一 seed 之間是 1.4% 到 1.5%；但我們沒有比較兩個獨立訓練的 bag，所以不能說 bagging 對重新訓練比較穩。如果銀行運算資源有限，用單一 seed，或只用前 80 個特徵的預設 LightGBM，訓練 20 秒、AUROC 0.7772，也是合理選擇。

**(e) Evidence**
- `results/findings/o10_cost_pareto_full/cost_pareto.csv`:
  - fit seconds: `R6 lightgbm fit_seconds_total 192.73; U1 u1_seed42 5450.78; u1_bag3 18142.09; feature_seconds_total 5231.45`;
  - `LightGBM tuned (U1) (All Features) inference_seconds_total 49.08`;
  - `LightGBM (Top-80 Features) 0.777211, 19.94`.
- `summary.json: timing_noise_checks (ratio max 2.134)`.
- Bag gain: `results/runs/20261205T174713Z_predict_kaggle_u1/summary.json: delong_bag_vs_first_seed delta 0.000685, p 1.38e-8`.
- Bag vs seeds: `results/findings/d1_seed_rashomon_full/20261206T013755Z/d1_bag_vs_seeds.csv: disagreement_with_bag 0.01407..0.01469`; seed pairs: `d1_sets.csv: pair__* ambiguity 0.02450..0.02529`.
- Top-80 fit time: `cost_pareto.csv: LightGBM (Top-80 Features) time_definition "model.fit on prebuilt fold matrix, sum of 5 folds"`.

**(f) Risky follow-up: "What is per-applicant latency in a real system?"**
- We did not measure end-to-end latency for one applicant.
- The 49 s is a batch time over 307,511 rows across five fold models. It also excludes feature building, which in production means querying six history tables per applicant.
- Do not quote a per-request millisecond figure.

**(g) Speaker:** 簡駿騏 (experimental setting and results).

---

## 13. Would you deploy this model? Where would a human be in the loop?

**(a) Question**
- 中文：如果你是銀行，你會直接用這個模型自動核貸嗎？人工審核要放在哪裡？
- English: Would you let this model approve loans automatically? Where should a human reviewer come in?

**(b) Likelihood: Medium-Low.** It is a natural closing question for a credit project, and "Deployment" is the optional CRISP-DM step. Slide 40 lists a "conformal reject option for decision support" as future work.

**(c) Answer**
- **Not as is.** The model card scopes it as a research artefact: "not a lending decision system". It has had no validation by a lender or regulator, uses age and gender-derived inputs, and has no time-based validation.
- **Human in the loop.** The design we would propose is a conformal reject option: decide automatically only where the model is confident, and send the rest to review.
- In the pilot (F3: 20% sample, fold 1, α = 0.10), 49.1% of applicants were decided automatically. Approved applicants among them defaulted at 2.1%, against an 8.1% base rate.
- The full-data run is listed as future work.

**(d) 口頭回答**
不會直接用。我們在 model card 裡把它定位成課程研究用的模型，明確寫「不是放貸決策系統」：它沒有經過銀行或主管機關驗證，輸入裡有年齡和性別衍生的特徵，也沒有辦法做時間上的驗證。如果要上線，我們建議的是人機協作：用 conformal 拒絕選項，只有模型有把握的案件自動決定，其餘轉人工審核。我們做了一個 pilot，20% 樣本、第 1 折、α 等於 0.10，大約 49.1% 的申請人可以自動決定，其中自動核准的人違約率 2.1%，整體是 8.1%。全資料版本還沒跑，列在未來工作。

**(e) Evidence**
- `report/latex/appendix/model_card.tex:64` (out-of-scope uses).
- `results/smoke/20261205T055333Z_pilot_f3_conformal_reject/summary_by_alpha.csv: conformal_mondrian 0.1 share_singleton_mean 0.49060, default_rate_approved_mean 0.02138`.
- Base rate 8.1%: `audit/checkpoint_c.md: F3 row`.
- Future work: `report/latex/sections/07_conclusion.tex` §Future Work ("the full-data version is not yet run").

**(f) Risky follow-up: "Half of applicants going to manual review is too expensive."**
- Agreed. α trades automation against error.
- At α = 0.05 only 28.1% are decided automatically (same file, row α = 0.05). A lender would choose α from review capacity.
- We have not costed manual review.

**(g) Speaker:** 李嘉盛 (business and conclusion).

---

## 14. Which defaulters does the model miss, and could some labels be wrong?

**(a) Question**
- 中文：模型抓不到的違約者是哪些人？會不會有些標籤本身是錯的？
- English: Which defaulters does the model miss, and could some of the labels themselves be wrong?

**(b) Likelihood: Low.** "Error cases / failure modes" is a course common issue (Preliminary Results page), but our slides do not show an error analysis, so it would come only from a careful examiner.

**(c) Answer**
- **C2 (missed defaulters).** Clustering the 24,825 defaulters gives 19 archetypes. Recall at 80% approval ranges from 0.353 to 0.766 and follows each archetype's default rate (Spearman 0.97).
- The low-recall archetypes, such as pensioners with the `DAYS_EMPLOYED` placeholder, revolving loans and higher-educated applicants, have low base rates (5.0–7.1%). Within them, AUROC is 0.750–0.800, so they are ranked well; one threshold just rejects few of their defaulters.
- **C4 (label noise).** Confident learning flags 24.9% of defaulters as suspicious. They look like clean non-defaulters (median EXT_SOURCE_3 0.566 vs 0.564).
- The data cannot tell mislabels from defaults that are unpredictable from these features, so we did not drop or relabel rows.

**(d) 口頭回答**
我們做了兩個分析。第一，C2：把 24,825 位違約者分群，得到 19 種類型，在 80% 核准率下各類型被抓到的比例從 0.353 到 0.766，和該類型的違約率高度相關，Spearman 0.97。抓得少的是退休人士、循環貸款、高學歷這類違約率本來就低的群組，5.0% 到 7.1%；但群組內 AUROC 有 0.750 到 0.800，代表模型排序沒問題，只是單一門檻下拒絕得少。第二，C4：confident learning 標出 24.9% 的違約者「看起來不像違約者」，他們的 EXT_SOURCE_3 中位數 0.566，和正常還款者 0.564 幾乎一樣。資料本身無法分辨是標錯還是真的無法預測的違約，所以我們沒有刪除或改標籤。

**(e) Evidence**
- `results/findings/c2_defaulter_archetypes_full/summary.json: n_defaulters 24825, n_archetypes 19`.
- `archetypes.csv: recall_at_threshold min 0.35291, max 0.76598; missed default_rate_mapped 0.05036..0.07113`.
- Spearman 0.9702 as recomputed in `report/latex/sections/results/r_robustness_fairness.tex` (C2 paragraph); `summary.json: missed_archetypes auroc_mapped 0.75027..0.80048`.
- `results/findings/c4_confident_learning_full/20261205T164115Z/summary.json: share_flagged_within_y1 0.24894`.
- `c4_full_profiles.csv: median EXT_SOURCE_3 flag_y1_lowp 0.566, clean_y0 0.564`.

**(f) Risky follow-up: "Then why not use group thresholds for those segments?"**
- That brings back the D2 trade-off (Q6).
- Lower thresholds for low-base-rate groups would reject more good applicants there.
- Per-segment cut-offs are a business policy, not a model fix.

**(g) Speaker:** 簡駿騏 (results and error analysis).

---

## Things we did NOT test (say so if asked)

| Not tested | Why | What we would do |
|---|---|---|
| Gender-blind U1 | Needs a full-data training run (`model_card.tex:181` todo) | Retrain without the cohort and group-key features, then rerun H7 and D2 |
| Per-group calibration (ECE by gender or age) | Not in H7 (`model_card.tex:154`) | Post-hoc on the existing OOF file; no training needed |
| Drift over time | No calendar dates; we chose not to derive them (`07_conclusion.tex` L2) | Monthly PSI and ECE once deployed |
| Recourse on U1 / full data | C5 is a pilot on default LightGBM (`model_card.tex:161`) | Rerun C5 with the saved U1 pipelines |
| Conformal reject on full data | Not run (`07_conclusion.tex` Future Work) | Post-hoc on the full OOF file |
| Reject inference on full data | S1 stretch tier; the pilot showed no gain | Needs outcomes for rejected applicants to validate at all |
| Per-applicant latency | O10 measured batch fit and inference only | Time one-row feature building and scoring end to end |
| Estimating an unknown new default rate | I8 used the true simulated rate (`i8 summary.json: caveats`) | EM estimator of Saerens et al. |
