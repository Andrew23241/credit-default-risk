#!/bin/bash
# Correlation-cluster feature screen (block cf, pre-registered in docs/plan_beyond_u1.md 2026-12-24).
# Waits for queue15 (PID $1, refit Phase 2 or its early exit). Same screen protocol and rule as fe.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
runp() { python -W ignore -m scripts.push.run_push "$@" || { log "retry $2"; sleep 60; python -W ignore -m scripts.push.run_push "$@" --n-jobs 12; }; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "queue15 ended; cf build fold 1"
python -X faulthandler -W ignore -m scripts.push.build_cf --folds 1 > results/push_build_cf.log 2>&1 || { log "build_cf failed"; tail -5 results/push_build_cf.log; exit 1; }
tail -1 results/push_build_cf.log
log screen s_y_cf
runp --tag s_y_cf --blocks base v2 ll lpd ll2 cf --folds 1 --seeds 42 --lr 0.05 --n-jobs 16 --importance > results/push_scr_s_y_cf.log 2>&1
grep -E "AUROC" results/push_scr_s_y_cf.log | tail -1
python -c "
import pandas as pd
s = pd.read_csv('results/push/runs/s_y_cf/fold1_importance.csv', index_col=0).iloc[:, 0]
cf = s[s.index.str.startswith('cf')]
print(f'cf gain share {cf.sum() / s.sum():.3f}; cf columns in top 100: {int(s.index[:100].str.startswith(\"cf\").sum())}')
print(cf.head(10).to_string())
" | tee results/push_cf_importance.txt
python -W ignore -m scripts.push.lens_compare s_y_cf s_y_ll2r --folds 1 --out results/push/analysis/cf_fold1.json | tee results/push_cmp_cf.txt
GO=$(python -c "import json;d=json.load(open('results/push/analysis/cf_fold1.json'))['tl2'];print('yes' if d['delta']>=0.0008 and d['p']<0.05 else 'no')")
log "cf fold-1 rule (TL2 >= +0.0008, p < 0.05): $GO"
if [ "$GO" = yes ]; then
  python -X faulthandler -W ignore -m scripts.push.build_cf --folds 2 3 4 5 >> results/push_build_cf.log 2>&1
  log five-fold f5_v3cf
  runp --tag f5_v3cf --blocks base v2 ll lpd ll2 cf --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3cf.log 2>&1
  grep -E "AUROC" results/push_f5_v3cf.log | tail -5
  python -m scripts.push.make_submission f5_v3cf --seeds 42 >> results/push_f5_v3cf.log 2>&1
  python -W ignore -m scripts.push.lens_compare f5_v3cf f5_v3 --folds 2 3 4 5 --out results/push/analysis/CF_folds2-5.json | tee -a results/push_cmp_cf.txt
  KEEP=$(python -c "import json;d=json.load(open('results/push/analysis/CF_folds2-5.json'))['tl2'];print('yes' if d['delta']>0 and d['p']<0.05 else 'no')")
  log "cf keep (folds 2-5 TL2, p < 0.05): $KEEP"
  kag
fi
log done
