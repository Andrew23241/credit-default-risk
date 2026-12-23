#!/bin/bash
# few-shot round: wait for the fold cache -> smoke ricl / proto -> five-fold f5m_ricl, f5m_proto (seed 42)
# -> stack st8 = st7 members + new -> pre-registered st8 vs st7 paired DeLong -> one Kaggle watcher pass
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
while tasklist //FI "PID eq 26408" 2>/dev/null | grep -q 26408; do sleep 60; done
for k in 1 2 3 4 5; do for p in fit valid test; do [ -f results/push/cache/fold${k}_${p}.npy ] || { log "cache incomplete: fold$k $p"; exit 1; }; done; done
log cache ready
B="--blocks base v2 ll lpd --folds 1 2 3 4 5 --seeds 42 --test --n-jobs 16"
NEW=""
for m in ricl proto; do
  log smoke $m; python -W ignore -m scripts.push.run_$m --tag $m --blocks base v2 ll lpd --smoke --test > results/push_smoke_$m.log 2>&1 || { log "smoke $m failed"; continue; }
  grep -E "AUROC" results/push_smoke_$m.log | tail -1
  log five-fold $m
  ok=0; for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.run_$m --tag f5m_$m $B >> results/push_f5m_$m.log 2>&1 && { ok=1; break; }; log "retry $m"; sleep 60; done
  grep -E "AUROC" results/push_f5m_$m.log | tail -5
  [ $ok = 1 ] && python -m scripts.push.make_submission f5m_$m --seeds 42 >> results/push_f5m_$m.log 2>&1 && NEW="$NEW f5m_$m"
done
log "new members: [$NEW]"
[ -z "$NEW" ] && exit 0
M="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp$NEW"
log stack st8; python -m scripts.push.stack_multi --name st8 --tags $M --nn --test-like --n-jobs 4 > results/push_stack_st8.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st8.log | head -3
python - <<'PY' | tee results/push_cmp_st8_st7.txt
import json, numpy as np
from scripts.push.stack_multi import _dl
y = np.asarray(json.load(open("results/push/stack/st7/summary.json")).get("y_ref", []) or [])
from scripts.push import stack_multi as sm
meta = json.load(open("results/push/cache/meta.json"))
y = np.asarray(meta["y"])
a, b = np.load("results/push/stack/st8/oof.npy"), np.load("results/push/stack/st7/oof.npy")
r = _dl(y, a, b)
keep = r["delta"] > 0 and r["p"] < 0.05
print(f"st8 - st7: {r['delta']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] p={r['p']:.3g} -> {'st8 replaces st7' if keep else 'st7 stays final'}")
PY
log kaggle; python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -4 results/push_kaggle_watch.log
log done
