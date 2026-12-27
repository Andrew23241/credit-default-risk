#!/bin/bash
# Phase R6 N2 (docs/CLAUDE_CODE_REVISION_PLAN.md:178, "Distil st7 into one model"); pre-specification
# configs/st7_distill.yaml, committed in 100385a before any N2 run. User approval 2026-12-26: "yes queue N2 after
# R2 and submit both". Estimated about 113 min (config cpu.total) plus Kaggle scoring wall time.
#  0. single instance, before any waiting: create results/push/queue_n2.pid atomically (bash noclobber = O_EXCL)
#     holding this queue's PID, trap removes it at exit (only if it still holds this PID); a second queue started at
#     any time while this one lives (also during the R2 wait) is refused; a PID file whose PID is dead is replaced;
#  1. wait until the R2 queue has ended: results/push/queue_r2.pid gone AND its PID not alive (poll 60 s, a log
#     line every 30 min; a PID file whose PID is dead is reported as stale but still waited on);
#  2. disk guard: stop if free space on C: is below 3 GB;
#  3. run scripts/revision/r6_n2_distill.py with OMP/MKL/OPENBLAS thread variables unset (LightGBM n_jobs 16 and
#     EBM n_jobs 8 come from the config), log results/revision_r6_n2.log; the script also holds its own lock
#     (results/revision/r6_n2/run.lock), so a manual run cannot overlap a queued one;
#  4. before each attempt the stamp results/push/queue_n2.attempt is touched. Exit 3 counts as a check failure or
#     fold-1 gate stop only if results/revision/r6_n2/gate.json is newer than the stamp AND holds "decision": "stopped":
#     then stop, "gate: ask the user" (gate.json shown). Exit 3 without such a fresh gate.json (a native abort also
#     exits 3 on Windows, e.g. std::terminate / bad_alloc in LightGBM or interpret) is treated as a crash. Exit 2 =
#     config guard / settings / CLI refusal (a settings-vs-code mismatch, a config version mismatch on resume, or
#     another run holding run.lock): stop. Exit 4 whose run log ends with "KAGGLE FAILED: scoring timed out": stop,
#     no retry (kaggle_watch.submit adopts only a COMPLETE upload, so a retry while Kaggle is still scoring would
#     upload the file again; rerun once Kaggle shows it COMPLETE). Any other non-zero exit (crash, or another
#     4 = Kaggle step failed): ONE retry (the script resumes per fit; kaggle_watch.submit adopts a COMPLETE upload
#     with the same description instead of uploading again);
#  5. the PID file and the stamp are removed at exit (trap).
# Start (never started by the implementing agent):
#   cd /c/Users/andrew/Desktop/credit-default-risk && nohup bash results/push/queue_n2.sh > results/push_queue_n2.log 2>&1 &
# Stop cleanly (in this order): (1) end the queue's bash first, so it cannot restart Python:
#   kill -TERM "$(cat results/push/queue_n2.pid)"      (its trap removes the PID file and the stamp);
# (2) then end the Python process, whose Windows PID is "pid" in results/revision/r6_n2/run.lock:
#   taskkill //PID <pid> //F   (Git Bash; PowerShell: Stop-Process -Id <pid>).
# Killing Python first makes the queue treat the exit as a crash and restart it after $POLL s. If the run is started
# again later, it resumes from the saved fits (the fit that was running is redone; the stale run.lock is replaced).
# Test-only overrides (defaults = the real run): QN2_ROOT, QN2_POLL, QN2_LOG_EVERY, QN2_MIN_FREE_MB, QN2_PY (command
# used instead of .venv/Scripts/python.exe, e.g. "bash stub.sh"), QN2_DRY=1 with QN2_STUB_RCS="rc1 rc2" (no Python is
# started; each attempt returns the next listed code).
export PYTHONIOENCODING=utf-8
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS
ROOT=${QN2_ROOT:-/c/Users/andrew/Desktop/credit-default-risk}
POLL=${QN2_POLL:-60}
LOG_EVERY=${QN2_LOG_EVERY:-1800}
MIN_FREE_MB=${QN2_MIN_FREE_MB:-3072}
cd "$ROOT" || exit 1
R2PIDF=results/push/queue_r2.pid
MYPIDF=results/push/queue_n2.pid
LOGF=results/revision_r6_n2.log
GATE=results/revision/r6_n2/gate.json
STAMP=results/push/queue_n2.attempt
PY=${QN2_PY:-.venv/Scripts/python.exe}
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

# ---- 0. single instance: the PID file is taken atomically before the R2 wait
mkdir -p "$(dirname "$MYPIDF")"
take_pidfile() { ( set -o noclobber; echo $$ > "$MYPIDF" ) 2>/dev/null; }
if ! take_pidfile; then
  OLD=$(tr -dc '0-9' < "$MYPIDF" 2>/dev/null)
  [ -z "$OLD" ] && sleep 2 && OLD=$(tr -dc '0-9' < "$MYPIDF" 2>/dev/null)   # its writer may be mid-write
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then log "another N2 queue is running (PID $OLD); not started"; exit 1; fi
  log "stale $MYPIDF (PID ${OLD:-none} not alive): replaced"
  rm -f "$MYPIDF"
  take_pidfile || { log "could not create $MYPIDF (another N2 queue started at the same moment?); not started"; exit 1; }
fi
trap '[ "$(tr -dc 0-9 < "$MYPIDF" 2>/dev/null)" = "$$" ] && rm -f "$MYPIDF" "$STAMP"' EXIT
log "N2 queue (PID $$): $MYPIDF taken"

# ---- 1. wait for the R2 queue
R2PID=""
[ -f "$R2PIDF" ] && R2PID=$(tr -dc '0-9' < "$R2PIDF")
log "N2 queue (PID $$) waiting for the R2 queue (PID file $R2PIDF: $([ -f "$R2PIDF" ] && echo present || echo absent), PID ${R2PID:-none})"
r2_running() {
  if [ -f "$R2PIDF" ]; then
    local p; p=$(tr -dc '0-9' < "$R2PIDF")
    [ -n "$p" ] && R2PID=$p
    return 0
  fi
  [ -n "$R2PID" ] && kill -0 "$R2PID" 2>/dev/null
}
WAIT0=$(date +%s); LAST=$WAIT0
while r2_running; do
  NOW=$(date +%s)
  if [ $((NOW - LAST)) -ge "$LOG_EVERY" ]; then
    LAST=$NOW
    if [ -f "$R2PIDF" ] && ! kill -0 "$R2PID" 2>/dev/null; then
      log "still waiting ($(( (NOW - WAIT0) / 60 )) min): $R2PIDF present but PID $R2PID is not alive (stale file?); remove it only if R2 is over"
    else
      log "still waiting ($(( (NOW - WAIT0) / 60 )) min): R2 queue PID $R2PID alive, PID file $([ -f "$R2PIDF" ] && echo present || echo gone)"
    fi
  fi
  sleep "$POLL"
done
log "R2 queue ended (PID file gone, PID ${R2PID:-none} not alive) after $(( ($(date +%s) - WAIT0) / 60 )) min"

# ---- 2. disk guard
disk_ok() {
  local free; free=$(df -m /c | awk 'NR==2 {print $4}')
  if [ -z "$free" ] || [ "$free" -lt "$MIN_FREE_MB" ]; then
    log "free disk on C: ${free:-?} MB < $MIN_FREE_MB MB: N2 not started"; return 1
  fi
  log "free disk on C: $free MB (guard $MIN_FREE_MB MB)"
}
disk_ok || exit 1

# ---- 3. run (PID file held since step 0)
run_n2() {
  if [ "${QN2_DRY:-0}" = "1" ]; then
    set -- $QN2_STUB_RCS_LEFT
    local rc=${1:-0}; shift; QN2_STUB_RCS_LEFT="$*"
    log "DRY: would run: $PY -X faulthandler -W ignore scripts/revision/r6_n2_distill.py >> $LOGF 2>&1 (stub exit $rc)"
    return "$rc"
  fi
  $PY -X faulthandler -W ignore scripts/revision/r6_n2_distill.py >> "$LOGF" 2>&1
}
QN2_STUB_RCS_LEFT="${QN2_STUB_RCS:-0}"
fresh_gate_stop() {   # gate.json written by this attempt (newer than the stamp) with decision "stopped"
  [ -f "$GATE" ] && [ "$GATE" -nt "$STAMP" ] && grep -Eq '"decision": *"stopped"' "$GATE"
}
for t in 1 2; do
  touch "$STAMP" || { log "cannot touch $STAMP: N2 not started"; RC=1; break; }
  log "N2 run, attempt $t (LightGBM n_jobs 16, EBM n_jobs 8 per config; threads env unset; log $LOGF)"
  run_n2; RC=$?
  log "N2 exit $RC (0 done, 2 config guard/settings/refusal incl. run.lock and config version, 3 check or fold-1 gate if a fresh gate.json says stopped, 4 Kaggle step failed)"
  if [ $RC -eq 0 ]; then break; fi
  if [ $RC -eq 3 ]; then
    if fresh_gate_stop; then
      log "gate: ask the user ($GATE, written by this attempt)"
      head -c 1500 "$GATE"; echo
      break
    fi
    log "exit 3 without a fresh gate.json saying \"decision\": \"stopped\" (native abort?): treated as a crash"
  fi
  if [ $RC -eq 2 ]; then log "config guard / settings check / refusal (run.lock held, config version mismatch on resume): no retry; see $LOGF"; break; fi
  if [ $RC -eq 4 ] && tail -n 40 "$LOGF" 2>/dev/null | grep -q "KAGGLE FAILED: scoring timed out"; then
    log "Kaggle scoring not finished within kaggle_watch's 30-min poll: no retry (a retry before the upload is COMPLETE would upload it again); rerun once Kaggle shows it COMPLETE (kaggle_watch.submit then adopts it); see $LOGF"
    break
  fi
  if [ $t -eq 1 ]; then
    log "not a check failure: one retry (resumes per fit)"
    tail -5 "$LOGF" 2>/dev/null
    disk_ok || break
    sleep "$POLL"
  else
    log "failed twice; see $LOGF"
  fi
done
grep -E "GATE:|reading H|kaggle n2_|KAGGLE|done; peak" "$LOGF" 2>/dev/null | tail -12
log "done (exit $RC)"
exit $RC
