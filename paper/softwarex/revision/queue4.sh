#!/bin/bash
# After queue3 (Tim, 2026-12-20): varSelRF and VSURF with one tenth of their default trees on body
# site, Madelon and GEMLeR (seeds 0-2, 2 h cap); then every method except varSelRF and VSURF on body
# site and GEMLeR subsampled to 200 and 500 rows and on one public mixed-type table, five seeds.
# Same mechanics as queue.sh, files in results/queue4/.
# The revision's benchmark runs as one queue that does not depend on a terminal or a Claude session.
#
#   bash paper/softwarex/revision/queue4.sh start    launch detached, under caffeinate
#   bash paper/softwarex/revision/queue4.sh status   stage, current runs, what is finished
#   bash paper/softwarex/revision/queue4.sh stop     stop the queue and its current runs
#
# Finished runs are skipped and finished stages have a marker, so `start` after a stop, a crash or
# a reboot continues where it was; only runs that were in progress start again. Files are in
# results/queue4/: queue.log, queue.pid, done/<stage>, finished.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SELF="$ROOT/paper/softwarex/revision/queue4.sh"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue4"
PY="$ROOT/.venv/bin/python"
SMALL="madelon gemler_breast body_site gisette"
COMBINED="rp_combined_phylum rp_combined_order rp_combined_genus"
HALVES="rp_150k_phylum rp_90k_phylum rp_150k_order rp_90k_order rp_150k_genus rp_90k_genus"
mkdir -p "$Q/done"

alive() { [ -f "$Q/queue.pid" ] && ps -o command= -p "$(cat "$Q/queue.pid")" 2>/dev/null | grep -q queue4.sh; }
bench() { "$PY" benchmarks/run_benchmark.py "$@"; }

# The tables of $SMALL on which a method finished seed 0.
finished() {
  local d
  for d in $SMALL; do
    grep -q '"status": "ok"' "results/runs/$d/$1/seed0.json" 2>/dev/null && printf '%s ' "$d"
  done
}

# Wait for a run whose driver is gone, with the cap its driver would have applied.
adopt() {
  [ -f "$Q/adopt" ] || return 0
  local pid deadline out
  read -r pid deadline out < "$Q/adopt"
  while ps -o command= -p "$pid" 2>/dev/null | grep -q "run_benchmark.py --worker"; do
    if [ "$(date +%s)" -ge "$deadline" ]; then
      kill -9 -- "-$pid"
      [ -f "$out" ] || "$PY" - "$out" <<'PYTHON'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from benchmarks.run_benchmark import machine_label
out = Path(sys.argv[1])
record = {"dataset": out.parts[-3], "method": out.parts[-2], "seed": int(out.stem[4:]),
          "scalability": False, "machine": machine_label(), "status": "timeout", "timeout_hours": 2}
out.write_text(json.dumps(record, indent=1))
PYTHON
    fi
    sleep 5
  done
  rm "$Q/adopt"
}

# Wait until queue3 has finished; a stopped queue3 holds this one until it is restarted and done.
wait_queue3() { until [ -f "$ROOT/results/queue3/finished" ]; do sleep 60; done; }
light() { bench --methods varselrf_light vsurf_light --datasets body_site madelon gemler_breast --seeds 0 1 2; }
ALL_FAST="fastforest_mdi fastforest_perm boruta rfecv perm_threshold l1_logistic vita rrf full random"
small_tables() {
  bench --methods $ALL_FAST --datasets body_site_n200 body_site_n500 gemler_breast_n200 gemler_breast_n500
}
# The mixed-type table runs once it is in the config (its download waits for Tim's approval); until
# then this stage fails without a marker, and `start` after adding it runs only this stage.
mixed() {
  grep -q "^  mixed_type:" benchmarks/config.yaml || { echo "mixed_type not in the config yet"; return 1; }
  bench --methods $ALL_FAST --datasets mixed_type
}
summaries() { "$PY" benchmarks/summarize.py; }

STAGES="wait_queue3 light small_tables mixed summaries"

case "${1:-}" in
  start)
    if alive; then echo "already running, pid $(cat "$Q/queue.pid")"; exit 1; fi
    rm -f "$Q/finished"
    # its own session, no terminal, parent launchd: closing the session or the app leaves it alone
    "$PY" - "$SELF" "$Q" <<'PYTHON'
import subprocess, sys
script, q = sys.argv[1:]
with open(f"{q}/queue.log", "a") as log:
    proc = subprocess.Popen(["/bin/bash", script, "run"], stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
open(f"{q}/queue.pid", "w").write(str(proc.pid))
PYTHON
    sleep 1; alive && echo "started, pid $(cat "$Q/queue.pid"); log $Q/queue.log"
    ;;
  run)
    source benchmarks/activate_r.sh
    caffeinate -i -w $$ &
    # Swap grows with the R processes; stop before it fills the disk. `start` resumes.
    ( while sleep 20; do
        free=$(df -m "$ROOT" | awk 'NR==2 {print $4}')
        if [ "$free" -lt 2048 ]; then
          echo "$(date '+%F %T') LOW DISK: ${free} MB free, queue stopped"
          /bin/bash "$SELF" stop
        fi
      done ) &
    guard=$!
    for stage in $STAGES; do
      [ -f "$Q/done/$stage" ] && continue
      echo "$stage" > "$Q/stage"
      echo "$(date '+%F %T') stage $stage"
      if "$stage"; then date '+%F %T' > "$Q/done/$stage"; else echo "$(date '+%F %T') stage $stage FAILED"; fi
    done
    date '+%F %T' > "$Q/finished"; rm -f "$Q/stage" "$Q/queue.pid"; kill "$guard"
    echo "$(date '+%F %T') queue finished"
    ;;
  status)
    if alive; then echo "running, pid $(cat "$Q/queue.pid"), stage $(cat "$Q/stage" 2>/dev/null)"
    elif [ -f "$Q/finished" ]; then echo "finished $(cat "$Q/finished")"; else echo "NOT running and not finished: use start"; fi
    for stage in $STAGES; do [ -f "$Q/done/$stage" ] && echo "  done: $stage ($(cat "$Q/done/$stage"))"; done
    echo "current runs (elapsed):"
    ps -axo etime=,command= | grep -E "ython [^ ]*[r]un_benchmark.py --worker" | sed -E 's#^ *([^ ]+) .*/specs/(.*)\.json#  \1  \2#'
    echo "last log lines:"; grep -E " \| |stage|done in" "$Q/queue.log" | tail -5
    grep -E "\| (error|timeout) |FAILED|Traceback|LOW DISK" "$Q/queue.log" | tail -5 | sed 's/^/  not ok: /'
    df -h "$ROOT" | awk 'NR==2 {print "free disk: " $4}'
    ;;
  stop)
    if alive; then
      kill -TERM -- "-$(cat "$Q/queue.pid")"; rm -f "$Q/queue.pid"
      if [ -f "$Q/adopt" ]; then # the adopted run is in a process group of its own
        read -r pid _ < "$Q/adopt"
        ps -o command= -p "$pid" 2>/dev/null | grep -q "run_benchmark.py --worker" && kill -9 -- "-$pid"
        rm "$Q/adopt"
      fi
      echo "stopped"
    else echo "not running"; fi
    ;;
  *) sed -n '2,12p' "$SELF"; exit 2 ;;
esac
