#!/bin/bash
# after queue5 (st6 written): ll3 fold-1 build -> pre-registered screen vs s_y_ll2 (keep: delta>=+0.0008 and p<0.05)
# -> survivors: folds 2-5 + five-fold LightGBM f5_v4 -> final stacks st7 (all members incl. f5_v3 [+ f5_v4]) and sh2 (shift-weighted, descriptive)
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
until [ -f results/push/stack/st6/summary.json ]; do sleep 120; done; sleep 60
log build ll3 fold1; python -m scripts.push.build_ll3 --folds 1 --n-jobs 12 > results/push_build_ll3.log 2>&1 || { sleep 60; python -m scripts.push.build_ll3 --folds 1 --n-jobs 8 >> results/push_build_ll3.log 2>&1; }
log screen ll3
python -m scripts.push.run_push --tag s_z_ll3 --blocks base v2 ll lpd ll2 ll3 --folds 1 --lr 0.05 --n-jobs 16 > results/push_scr_s_z_ll3.log 2>&1
python -m scripts.push.compare s_z_ll3 s_y_ll2 2>&1 | tail -1 | tee results/push_cmp_s_z_ll3.txt
KEEP=$(python - <<'PY'
import re, pathlib
f = pathlib.Path("results/push_cmp_s_z_ll3.txt")
m = re.search(r":\s*([+-][0-9.]+)\s*\[.*\]\s*p=([0-9.e+-]+)", f.read_text()) if f.exists() else None
print("yes" if m and float(m.group(1)) >= 0.0008 and float(m.group(2)) < 0.05 else "no")
PY
)
log "ll3 keep: $KEEP"
M="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp"
if [ "$KEEP" = yes ]; then
  log build ll3 folds 2-5; python -m scripts.push.build_ll3 --folds 2 3 4 5 --n-jobs 12 >> results/push_build_ll3.log 2>&1
  log five-fold f5_v4; python -m scripts.push.run_push --tag f5_v4 --blocks base v2 ll lpd ll2 ll3 --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v4.log 2>&1
  python -m scripts.push.make_submission f5_v4 --seeds 42 >> results/push_f5_v4.log 2>&1
  python -m scripts.push.compare f5_v4 f5_v3 2>&1 | tail -1
  M="f5_v4 $M"
fi
log stack st7; python -m scripts.push.stack_multi --name st7 --tags $M --nn --test-like --n-jobs 4 > results/push_stack_st7.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st7.log | head -3
log stack sh2; python -m scripts.push.stack_shift --name sh2 --tags $M --nn > results/push_stack_sh2.log 2>&1; grep -E '"chosen"|share_positive' results/push_stack_sh2.log
log done
