#!/bin/bash
# order: finish C1 (f5_v3aff, running) -> D1 domain fine-tuning -> Kaggle-only linkage member -> bin63 screen
# -> few-shot ricl / proto -> st8 (TL2 rule) -> ko_st_link (Kaggle-only) -> Kaggle pass -> C2 haz (overnight)
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
C1PID=$1
while kill -0 $C1PID 2>/dev/null; do sleep 60; done
log C1 run finished; grep -E "AUROC" results/push_f5_v3aff.log | tail -5
python -m scripts.push.make_submission f5_v3aff --seeds 42 >> results/push_f5_v3aff.log 2>&1
python -W ignore -m scripts.push.lens_compare f5_v3aff f5_v3 --folds 2 3 4 5 --out results/push/analysis/C1_aff_folds2-5.json | tee results/push_cmp_C1_aff.txt
python -W ignore -m scripts.push.lens_compare f5_v3aff f5_v3 --folds 1 2 3 4 5 | tee -a results/push_cmp_C1_aff.txt
KEEP_AFF=$(python -c "import json;d=json.load(open('results/push/analysis/C1_aff_folds2-5.json'))['tl2'];print('yes' if d['delta']>0 and d['p']<0.05 else 'no')")
log "C1 aff keep: $KEEP_AFF"
log D1 domain fine-tuning
python -W ignore -m scripts.push.run_domain_ft --tag f5_dft --blocks base v2 ll lpd ll2 --folds 1 2 3 4 5 --test --n-jobs 16 > results/push_f5_dft.log 2>&1 \
  || { sleep 60; python -W ignore -m scripts.push.run_domain_ft --tag f5_dft --blocks base v2 ll lpd ll2 --folds 1 2 3 4 5 --test --n-jobs 12 >> results/push_f5_dft.log 2>&1; }
grep -E "AUROC" results/push_f5_dft.log | tail -5
python -m scripts.push.make_submission f5_dft --seeds 42 >> results/push_f5_dft.log 2>&1
python -W ignore -m scripts.push.lens_compare f5_dft f5_v3 --folds 1 2 3 4 5 --out results/push/analysis/D1_dft.json | tee results/push_cmp_D1_dft.txt
KEEP_DFT=$(python -c "import json;d=json.load(open('results/push/analysis/D1_dft.json'))['tl2'];print('yes' if d['delta']>0 and d['p']<0.05 else 'no')")
log "D1 dft keep: $KEEP_DFT"
kag
log Kaggle-only linkage member
python -m scripts.push.run_push --tag ko_f5_link --blocks base v2 ll lpd ll2 linky --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_ko_f5_link.log 2>&1
python -m scripts.push.make_submission ko_f5_link --seeds 42 >> results/push_ko_f5_link.log 2>&1
python -W ignore -m scripts.push.lens_compare ko_f5_link f5_v3 --folds 1 2 3 4 5 --out results/push/analysis/KO_link.json | tee results/push_cmp_KO_link.txt
kag
log bin63 screen
python -m scripts.push.run_coarse --max-bin 63 --tag s_y_bin63 --blocks base v2 ll lpd ll2 --folds 1 --lr 0.05 --n-jobs 16 > results/push_scr_s_y_bin63.log 2>&1
python -W ignore -m scripts.push.lens_compare s_y_bin63 s_y_ll2 --folds 1 --out results/push/analysis/bin63_fold1.json | tee results/push_cmp_bin63.txt
NEW=""; [ "$KEEP_AFF" = yes ] && NEW="$NEW f5_v3aff"; [ "$KEEP_DFT" = yes ] && NEW="$NEW f5_dft"
B="--blocks base v2 ll lpd --folds 1 2 3 4 5 --seeds 42 --test --n-jobs 16"
for m in ricl proto; do
  log smoke $m; python -W ignore -m scripts.push.run_$m --tag $m --blocks base v2 ll lpd --smoke --test > results/push_smoke_$m.log 2>&1 || { log "smoke $m failed"; continue; }
  grep -E "AUROC" results/push_smoke_$m.log | tail -1
  log five-fold $m
  ok=0; for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.run_$m --tag f5m_$m $B >> results/push_f5m_$m.log 2>&1 && { ok=1; break; }; log "retry $m"; sleep 60; done
  grep -E "AUROC" results/push_f5m_$m.log | tail -5
  [ $ok = 1 ] && python -m scripts.push.make_submission f5m_$m --seeds 42 >> results/push_f5m_$m.log 2>&1 && NEW="$NEW f5m_$m" \
    && python -W ignore -m scripts.push.lens_compare f5m_$m f5_v3 --folds 1 2 3 4 5 | tee results/push_cmp_f5m_$m.txt
done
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
log C2 haz build folds 2-5 '(overnight)'
python -m scripts.push.build_hazard --folds 2 3 4 5 --n-jobs 12 >> results/push_build_haz.log 2>&1
python -m scripts.push.run_push --tag f5_v3haz --blocks base v2 ll lpd ll2 haz --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3haz.log 2>&1
python -m scripts.push.make_submission f5_v3haz --seeds 42 >> results/push_f5_v3haz.log 2>&1
python -W ignore -m scripts.push.lens_compare f5_v3haz f5_v3 --folds 2 3 4 5 --out results/push/analysis/C2_haz_folds2-5.json | tee results/push_cmp_C2_haz.txt
kag
log done
