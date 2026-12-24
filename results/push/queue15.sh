#!/bin/bash
# Full-data refit Phase 2 (pre-registered in docs/plan_beyond_u1.md, 2026-12-24). Waits for queue14
# (PID $1, Phase 1 proxy) and runs ONLY if results/push/analysis/refit_proxy.json says the rule is met.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
kag() { python -m scripts.push.kaggle_watch >> results/push_kaggle_watch.log 2>&1; tail -3 results/push_kaggle_watch.log; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "queue14 ended"
RULE=$(python -c "import json;print(json.load(open('results/push/analysis/refit_proxy.json'))['rule'])" 2>/dev/null)
log "Phase 1 rule: [$RULE]"
if [ "$RULE" != "Phase 2 runs" ]; then log "Phase 2 not run (rule not met or proxy missing)"; log done; exit 0; fi
log "Phase 2: full-data blocks"
python -X faulthandler -W ignore -m scripts.push.build_full --blocks base ll lpd ll2 --n-jobs 12 > results/push_build_full.log 2>&1 || { log "build_full failed"; tail -5 results/push_build_full.log; exit 1; }
grep -E "\[full" results/push_build_full.log | tail -8
log "Phase 2: full-data member refits (7 members x 3 seeds)"
for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.run_full --n-jobs 16 >> results/push_run_full.log 2>&1 && break; log "retry run_full"; sleep 60; done
grep -E "seed [0-9]+:" results/push_run_full.log | tail -21
log "Phase 2: stack st7f"
python -W ignore -m scripts.push.stack_full --base st7 --name st7f > results/push_stack_st7f.log 2>&1; tail -25 results/push_stack_st7f.log
kag
log done
