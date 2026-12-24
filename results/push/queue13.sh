#!/bin/bash
# Kaggle-only person-matching member (pre-registered in docs/plan_beyond_u1.md, 2026-12-24 00:30).
# queue12 skipped it (block not ready in time); runs after queue12 (PID $1, C2 haz) ends.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
runp() { python -W ignore -m scripts.push.run_push "$@" || { log "retry $2"; sleep 60; python -W ignore -m scripts.push.run_push "$@" --n-jobs 12; }; }
missing() { local out=""; for k in 1 2 3 4 5; do { [ -f results/push/runs/$1/fold${k}_seed42_valid.npy ] && [ -f results/push/runs/$1/fold${k}_seed42_test.npy ]; } || out="$out $k"; done; echo $out; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "queue12 ended"
FM="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp"   # st7 (final)
log five-fold ko_f5_pm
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
else log "ko_f5_pm incomplete: folds $(missing ko_f5_pm)"; fi
log done
