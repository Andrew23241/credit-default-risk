#!/bin/bash
# Phase R2 (docs/CLAUDE_CODE_REVISION_PLAN.md; pre-registration configs/external_r2.yaml from ac8140a plus
# amendment 1, the exact WoE scorecard (b) controls). Approved by the user on 2026-12-26 ("yes start R2 with the
# WoE control"); estimated about 8 h in total.
# Order: R2.2 subset flags (seconds) -> full stage: R2.3 T x 10 seeds, R2.4 placebo variants and the amendment-1
# WoE controls (about 3 h) -> R2.1 learning curve, whose time gate after fold 1 stops it if the projected
# learning-curve time is above 6 h (exit code 3) -> analyse. Waits for PID $1 if one is given.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
echo $$ > results/push/queue_r2.pid
log() { echo "$(date +%H:%M) $*"; }
disk() { df -m /c | awk 'NR==2 && $4 < 1500 {exit 1}' || { log "free disk below 1.5 GB, R2 stopped"; rm -f results/push/queue_r2.pid; exit 1; }; }
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
PY=.venv/Scripts/python.exe
R2=scripts/revision/r2_external_where.py
log "R2 start (learning-curve ceiling 6 h)"
disk
$PY -W ignore $R2 --stage subsets > results/revision_r2_subsets.log 2>&1 || { log "subsets failed"; tail -5 results/revision_r2_subsets.log; }
log "R2 full stage (T, placebo, WoE controls; n_jobs 16)"
disk
for t in 1 2; do
  $PY -X faulthandler -W ignore $R2 --stage full --n-jobs 16 >> results/revision_r2_full.log 2>&1 && break
  if [ $t -eq 1 ]; then log "full stage failed; retry (resumes from the saved folds)"; disk; sleep 60
  else log "full stage failed twice; see results/revision_r2_full.log"; fi
done
grep -E "I\|42:|woe:W0:" results/revision_r2_full.log | tail -10
log "R2.1 learning curve (gate after fold 1, ceiling 6 h; no automatic retry, so the gate is never skipped)"
disk
$PY -X faulthandler -W ignore $R2 --stage lc --n-jobs 16 --ceiling-h 6 >> results/revision_r2_lc.log 2>&1
RC=$?
log "learning curve exit $RC (0 = complete, 3 = stopped by the gate)"
grep "gate after fold" results/revision_r2_lc.log | tail -1
log "R2 analysis"
$PY -W ignore $R2 --stage analyse > results/revision_r2_analyse.log 2>&1
tail -40 results/revision_r2_analyse.log
rm -f results/push/queue_r2.pid
log done
