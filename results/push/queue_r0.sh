#!/bin/bash
# Phase R0 timing (docs/CLAUDE_CODE_REVISION_PLAN.md item 3). Runs alone after queue14 (PID $1, refit
# Phase 1); queue15 (refit Phase 2) and queue16 (cf screen) were re-chained to wait for this script.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
echo $$ > results/push/queue_r0.pid
log() { echo "$(date +%H:%M) $*"; }
while kill -0 $1 2>/dev/null; do sleep 30; done
log "queue14 ended; R0 timing (n_jobs 16)"
.venv/Scripts/python.exe -W ignore scripts/revision/r0_timing.py --n-jobs 16 > results/revision_r0_timing.log 2>&1
tail -14 results/revision_r0_timing.log
log done
