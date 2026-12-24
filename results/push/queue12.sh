#!/bin/bash
# Replaces queue11 (2026-12-24 00:35): same steps and pre-registered rules, plus the Kaggle-only
# person-matching member ko_f5_pm and stack ko_st_pm after ko_st_link (pre-registered in
# docs/plan_beyond_u1.md). Waits for the running f5m_ricl five-fold (PID $1) first.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
runp() { python -W ignore -m scripts.push.run_push "$@" || { log "retry $2"; sleep 60; python -W ignore -m scripts.push.run_push "$@" --n-jobs 12; }; }
missing() { local out=""; for k in 1 2 3 4 5; do { [ -f results/push/runs/$1/fold${k}_seed42_valid.npy ] && [ -f results/push/runs/$1/fold${k}_seed42_test.npy ]; } || out="$out $k"; done; echo $out; }
RICL=$1
while kill -0 $RICL 2>/dev/null; do sleep 60; done
log "f5m_ricl process ended"
NEW=""
B="--blocks base v2 ll lpd --seeds 42 --test --n-jobs 16"
M5=$(missing f5m_ricl); [ -n "$M5" ] && { log "retry ricl folds $M5"; python -X faulthandler -W ignore -m scripts.push.run_ricl --tag f5m_ricl $B --folds $M5 >> results/push_f5m_ricl.log 2>&1; }
grep -E "^\[f5m_ricl\]" results/push_f5m_ricl.log | tail -5
if [ -z "$(missing f5m_ricl)" ]; then
  python -m scripts.push.make_submission f5m_ricl --seeds 42 >> results/push_f5m_ricl.log 2>&1 && NEW="$NEW f5m_ricl" \
    && python -W ignore -m scripts.push.lens_compare f5m_ricl f5_v3 --folds 1 2 3 4 5 | tee results/push_cmp_f5m_ricl.txt
else log "ricl incomplete: not an st8 candidate"; fi
log smoke proto
if python -W ignore -m scripts.push.run_proto --tag proto --blocks base v2 ll lpd --smoke --test > results/push_smoke_proto.log 2>&1; then
  grep -E "AUROC" results/push_smoke_proto.log | tail -1
  log five-fold proto
  ok=0; for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.run_proto --tag f5m_proto $B --folds 1 2 3 4 5 >> results/push_f5m_proto.log 2>&1 && { ok=1; break; }; log "retry proto"; sleep 60; done
  grep -E "AUROC" results/push_f5m_proto.log | tail -5
  [ $ok = 1 ] && python -m scripts.push.make_submission f5m_proto --seeds 42 >> results/push_f5m_proto.log 2>&1 && NEW="$NEW f5m_proto" \
    && python -W ignore -m scripts.push.lens_compare f5m_proto f5_v3 --folds 1 2 3 4 5 | tee results/push_cmp_f5m_proto.txt
else log "smoke proto failed"; fi
kag
M="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp"
log "st8 candidates: [$NEW]"
FINAL=st7; FM="$M"
if [ -n "$NEW" ]; then
  log stack st8; python -m scripts.push.stack_multi --name st8 --tags $M$NEW --nn --test-like --n-jobs 4 > results/push_stack_st8.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st8.log | head -3
  python -W ignore - <<'PY' | tee results/push_cmp_st8_st7.txt
import json, numpy as np
from scripts.push.stack_multi import _dl
from scripts.push.analyze_gap import covariates
meta = json.load(open("results/push/cache/meta.json")); y = np.asarray(meta["y"])
cov, _, _ = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
tl = cov["cash"].to_numpy() & cov["bb"].to_numpy()
a, b = np.load("results/push/stack/st8/oof.npy"), np.load("results/push/stack/st7/oof.npy")
for lens, m in (("pooled", np.ones(len(y), bool)), ("tl2", tl)):
    r = _dl(y[m], a[m], b[m]); print(f"st8 - st7 [{lens}]: {r['delta']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] p={r['p']:.3g}")
r = _dl(y[tl], a[tl], b[tl])
print("rule (TL2, p<0.05):", "st8 replaces st7" if r["delta"] > 0 and r["p"] < 0.05 else "st7 stays final")
PY
  grep -q "st8 replaces st7" results/push_cmp_st8_st7.txt && { FINAL=st8; FM="$M$NEW"; }
fi
log "deployable final: $FINAL"
log Kaggle-only stack ko_st_link; python -m scripts.push.stack_multi --name ko_st_link --tags $FM ko_f5_link --nn --test-like --n-jobs 4 > results/push_stack_ko_st_link.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_ko_st_link.log | head -3
kag
log "person-matching member ko_f5_pm (waits for results/push/pm/READY, at most 4 h)"
for i in $(seq 1 240); do [ -f results/push/pm/READY ] && break; sleep 60; done
if [ -f results/push/pm/READY ]; then
  runp --tag ko_f5_pm --blocks base v2 ll lpd ll2 pm --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_ko_f5_pm.log 2>&1
  grep -E "AUROC" results/push_ko_f5_pm.log | tail -5
  if [ -z "$(missing ko_f5_pm)" ]; then
    python -m scripts.push.make_submission ko_f5_pm --seeds 42 >> results/push_ko_f5_pm.log 2>&1
    python -W ignore -m scripts.push.lens_compare ko_f5_pm ko_f5_link --folds 1 2 3 4 5 --out results/push/analysis/KO_pm.json | tee results/push_cmp_KO_pm.txt
    python -W ignore -m scripts.push.lens_compare ko_f5_pm f5_v3 --folds 1 2 3 4 5 --out results/push/analysis/KO_pm_vs_f5v3.json | tee -a results/push_cmp_KO_pm.txt
    python -W ignore -m scripts.push.pm_linked_rows | tee -a results/push_cmp_KO_pm.txt
    KO=$(python -c "import json;d=json.load(open('results/push/analysis/KO_pm.json'))['pooled'];print('ko_f5_pm' if d['delta']>0 and d['p']<0.05 else 'ko_f5_link')")
    log "Kaggle-only member (rule: pooled OOF vs ko_f5_link, p < 0.05): $KO"
    log Kaggle-only stack ko_st_pm; python -m scripts.push.stack_multi --name ko_st_pm --tags $FM ko_f5_pm --nn --test-like --n-jobs 4 > results/push_stack_ko_st_pm.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_ko_st_pm.log | head -3
    kag
  else log "ko_f5_pm incomplete"; fi
else log "pm block not READY: ko_f5_pm skipped"; fi
log "ceiling test: learning curve (fold 1, s_y_ll2 inputs)"
python -W ignore -m scripts.push.learning_curve > results/push_learning_curve.log 2>&1; grep "\[lc\]" results/push_learning_curve.log | tail -3
log "fe screen (was queue10)"
[ -f results/push/fe/fold1_names.json ] || python -W ignore -m scripts.push.build_fe --folds 1
log reference rerun s_y_ll2r
runp --tag s_y_ll2r --blocks base v2 ll lpd ll2 --folds 1 --seeds 42 --lr 0.05 --n-jobs 16 > results/push_scr_s_y_ll2r.log 2>&1
python - <<'PY' | tee results/push_cmp_ll2_rerun.txt
import numpy as np
a = np.load("results/push/runs/s_y_ll2/fold1_seed42_valid.npy"); b = np.load("results/push/runs/s_y_ll2r/fold1_seed42_valid.npy")
print(f"s_y_ll2 vs rerun: max |diff| {np.abs(a - b).max():.3g}, identical={np.array_equal(a, b)}")
PY
log screen s_y_fe
runp --tag s_y_fe --blocks base v2 ll lpd ll2 fe --folds 1 --seeds 42 --lr 0.05 --n-jobs 16 --importance > results/push_scr_s_y_fe.log 2>&1
grep -E "AUROC" results/push_scr_s_y_ll2r.log results/push_scr_s_y_fe.log | tail -2
python -W ignore -m scripts.push.lens_compare s_y_fe s_y_ll2r --folds 1 --out results/push/analysis/fe_fold1.json | tee results/push_cmp_fe.txt
GO=$(python -c "import json;d=json.load(open('results/push/analysis/fe_fold1.json'))['tl2'];print('yes' if d['delta']>=0.0008 and d['p']<0.05 else 'no')")
log "fe fold-1 rule (TL2 >= +0.0008, p < 0.05): $GO"
if [ "$GO" = yes ]; then
  python -W ignore -m scripts.push.build_fe --folds 2 3 4 5
  log five-fold f5_v3fe
  runp --tag f5_v3fe --blocks base v2 ll lpd ll2 fe --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3fe.log 2>&1
  grep -E "AUROC" results/push_f5_v3fe.log | tail -5
  python -m scripts.push.make_submission f5_v3fe --seeds 42 >> results/push_f5_v3fe.log 2>&1
  python -W ignore -m scripts.push.lens_compare f5_v3fe f5_v3 --folds 2 3 4 5 --out results/push/analysis/FE_folds2-5.json | tee -a results/push_cmp_fe.txt
  KEEP=$(python -c "import json;d=json.load(open('results/push/analysis/FE_folds2-5.json'))['tl2'];print('yes' if d['delta']>0 and d['p']<0.05 else 'no')")
  log "fe keep (folds 2-5 TL2, p < 0.05): $KEEP"
  kag
fi
log C2 haz build folds 2-5 '(overnight)'
python -m scripts.push.build_hazard --folds 2 3 4 5 --n-jobs 12 >> results/push_build_haz.log 2>&1
python -m scripts.push.run_push --tag f5_v3haz --blocks base v2 ll lpd ll2 haz --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3haz.log 2>&1
python -m scripts.push.make_submission f5_v3haz --seeds 42 >> results/push_f5_v3haz.log 2>&1
python -W ignore -m scripts.push.lens_compare f5_v3haz f5_v3 --folds 2 3 4 5 --out results/push/analysis/C2_haz_folds2-5.json | tee results/push_cmp_C2_haz.txt
kag
log done
