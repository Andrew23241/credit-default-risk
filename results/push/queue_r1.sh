#!/bin/bash
# Phase R1 (docs/CLAUDE_CODE_REVISION_PLAN.md; pre-registration configs/external_equivalence.yaml with
# amendment 1). Runs alone after queue_r0 (PID $1, R0 timing). Order: main ablation + R1.4 learners on the
# same encodings (.venv), then the st7 re-stack member and its two stacks (system Python, push pipeline),
# then the analysis (tables/external_*.csv, figures/external_forest_plot.*), then Kaggle (descriptive only).
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
echo $$ > results/push/queue_r1.pid
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
while kill -0 $1 2>/dev/null; do sleep 30; done
log "queue_r0 ended; R1 main ablation + R1.4 learners (n_jobs 16)"
for t in 1 2; do
  .venv/Scripts/python.exe -X faulthandler -W ignore scripts/revision/r1_external_ablation.py --stage fit --n-jobs 16 >> results/revision_r1.log 2>&1 && break
  log "retry R1 fit (resumes from the saved folds)"; sleep 60
done
grep -E "^\[fit\] fold [0-9] arm" results/revision_r1.log | tail -7
log "R1.4 st7 re-stack: ext2r block"
python scripts/revision/r1_build_ext2_block.py > results/revision_r1_ext2r.log 2>&1 || { log "ext2r build failed"; tail -5 results/revision_r1_ext2r.log; exit 1; }
log "R1.4 st7 re-stack: member f5_v3x2 (f5_v3 inputs + All_rebuilt block, LR 0.02, seed 42)"
python -W ignore -m scripts.push.run_push --tag f5_v3x2 --blocks base v2 ll lpd ll2 ext2r --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 16 --test > results/push_f5_v3x2.log 2>&1
grep -E "AUROC" results/push_f5_v3x2.log | tail -5
FM="f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp"   # st7
FR="f5_v3x2 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp"
log "stack st7x2add (st7 + member)"
python -W ignore -m scripts.push.stack_multi --name st7x2add --tags $FM f5_v3x2 --nn --test-like --n-jobs 4 > results/push_stack_st7x2add.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st7x2add.log | head -3
log "stack st7x2rep (f5_v3 -> member)"
python -W ignore -m scripts.push.stack_multi --name st7x2rep --tags $FR --nn --test-like --n-jobs 4 > results/push_stack_st7x2rep.log 2>&1; grep -E "chosen|c_lr \(" results/push_stack_st7x2rep.log | head -3
log "R1 analysis"
.venv/Scripts/python.exe -W ignore scripts/revision/r1_external_ablation.py --stage analyse > results/revision_r1_analyse.log 2>&1
tail -16 results/revision_r1_analyse.log
kag
log done
