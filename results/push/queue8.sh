#!/bin/bash
# test-population round: wait for the fold cache -> C1 (f5_v3aff five-fold, decided on folds 2-5 TL2)
# -> few-shot members ricl, proto -> st8 (st7 members + survivors) decided on TL2 vs st7 -> one Kaggle pass
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
while tasklist //FI "PID eq 26408" 2>/dev/null | grep -q 26408; do sleep 60; done
for k in 1 2 3 4 5; do for p in fit valid test; do [ -f results/push/cache/fold${k}_${p}.npy ] || { log "cache incomplete: fold$k $p"; exit 1; }; done; done
log cache ready
log C1 f5_v3aff
python -m scripts.push.run_push --tag f5_v3aff --blocks base v2 ll lpd ll2 aff --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3aff.log 2>&1 \
  || { sleep 60; python -m scripts.push.run_push --tag f5_v3aff --blocks base v2 ll lpd ll2 aff --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 12 --test >> results/push_f5_v3aff.log 2>&1; }
python -m scripts.push.make_submission f5_v3aff --seeds 42 >> results/push_f5_v3aff.log 2>&1
python -W ignore -m scripts.push.lens_compare f5_v3aff f5_v3 --folds 2 3 4 5 --out results/push/analysis/C1_aff_folds2-5.json | tee results/push_cmp_C1_aff.txt
python -W ignore -m scripts.push.lens_compare f5_v3aff f5_v3 --folds 1 2 3 4 5 | tee -a results/push_cmp_C1_aff.txt
KEEP_AFF=$(python -c "import json;d=json.load(open('results/push/analysis/C1_aff_folds2-5.json'))['tl2'];print('yes' if d['delta']>0 and d['p']<0.05 else 'no')")
log "C1 aff keep: $KEEP_AFF"
B="--blocks base v2 ll lpd --folds 1 2 3 4 5 --seeds 42 --test --n-jobs 16"
NEW=""; [ "$KEEP_AFF" = yes ] && NEW=" f5_v3aff"
for m in ricl proto; do
  log smoke $m; python -W ignore -m scripts.push.run_$m --tag $m --blocks base v2 ll lpd --smoke --test > results/push_smoke_$m.log 2>&1 || { log "smoke $m failed"; continue; }
  grep -E "AUROC" results/push_smoke_$m.log | tail -1
  log five-fold $m
  ok=0; for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.run_$m --tag f5m_$m $B >> results/push_f5m_$m.log 2>&1 && { ok=1; break; }; log "retry $m"; sleep 60; done
  grep -E "AUROC" results/push_f5m_$m.log | tail -5
  [ $ok = 1 ] && python -m scripts.push.make_submission f5m_$m --seeds 42 >> results/push_f5m_$m.log 2>&1 && NEW="$NEW f5m_$m"
done
log "candidates for st8: [$NEW]"
[ -z "$NEW" ] && { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; exit 0; }
M="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp$NEW"
log stack st8; python -m scripts.push.stack_multi --name st8 --tags $M --nn --test-like --n-jobs 4 > results/push_stack_st8.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st8.log | head -3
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
log kaggle; python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -5 results/push_kaggle_watch.log
log done
