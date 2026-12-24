#!/bin/bash
# Full-data refit Phase 1 proxy test (pre-registered in docs/plan_beyond_u1.md, 2026-12-24); runs after
# queue13 (PID $1: ko_f5_pm, ko_st_pm) ends. Phase 2 is NOT queued here: it is built only if the rule passes.
export PYTHONIOENCODING=utf-8
cd /c/Users/andrew/Desktop/credit-default-risk
log() { echo "$(date +%H:%M) $*"; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "queue13 ended; refit proxy (folds 1-5)"
ok=0; for t in 1 2; do python -X faulthandler -W ignore -m scripts.push.refit_proxy --folds 1 2 3 4 5 --n-jobs 16 >> results/push_refit_proxy.log 2>&1 && { ok=1; break; }; log "retry refit proxy"; sleep 60; done
grep -E "C-A|B-A|C-B|rule" results/push_refit_proxy.log | tail -7
log done
