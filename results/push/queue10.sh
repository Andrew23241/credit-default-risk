#!/bin/bash
# fe screen (peer-relative + amount roundness), after queue9 (incl. overnight C2) has finished
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
runp() { python -W ignore -m scripts.push.run_push "$@" || { log "retry $2"; sleep 60; python -W ignore -m scripts.push.run_push "$@" --n-jobs 12; }; }
Q9=$1
while kill -0 $Q9 2>/dev/null; do sleep 120; done
log queue9 finished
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
log done
