#!/bin/bash
# Second round of the revision (Tim, 2026-12-20): ten seeds on the three combined APOLLO tables for
# every method except varSelRF and VSURF, and Boruta, varSelRF and VSURF on the training plus
# validation rows of the seven tables. Same mechanics as queue.sh, files in results/queue2/.
# The revision's benchmark runs as one queue that does not depend on a terminal or a Claude session.
#
#   bash paper/softwarex/revision/queue2.sh start    launch detached, under caffeinate
#   bash paper/softwarex/revision/queue2.sh status   stage, current runs, what is finished
#   bash paper/softwarex/revision/queue2.sh stop     stop the queue and its current runs
#
# Finished runs are skipped and finished stages have a marker, so `start` after a stop, a crash or
# a reboot continues where it was; only runs that were in progress start again. Files are in
# results/queue2/: queue.log, queue.pid, done/<stage>, finished.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SELF="$ROOT/paper/softwarex/revision/queue2.sh"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue2"
PY="$ROOT/.venv/bin/python"
SMALL="madelon gemler_breast body_site gisette"
COMBINED="rp_combined_phylum rp_combined_order rp_combined_genus"
HALVES="rp_150k_phylum rp_90k_phylum rp_150k_order rp_90k_order rp_150k_genus rp_90k_genus"
mkdir -p "$Q/done"

alive() { [ -f "$Q/queue.pid" ] && ps -o command= -p "$(cat "$Q/queue.pid")" 2>/dev/null | grep -q queue2.sh; }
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

# Boruta on training + validation rows of the four smaller tables, ten seeds.
tv_boruta_small() { bench --methods boruta_tv --datasets $SMALL; }
# Seeds 5-9 on the combined tables (L1 on genus last). RRF and varSelRF (training + validation rows,
# smaller tables, seeds 0-2) use one core each and run beside it; their times are not used.
combined_seeds() {
  local failed=0
  ( bench --methods rrf --datasets $COMBINED ) & local a=$!
  ( bench --methods varselrf_tv --datasets $SMALL --seeds 0 1 2 ) & local b=$!
  bench --methods fastforest_mdi fastforest_perm boruta rfecv perm_threshold vita full random \
    --datasets $COMBINED || failed=1
  bench --methods l1_logistic --datasets rp_combined_phylum rp_combined_order || failed=1
  wait $a || failed=1; wait $b || failed=1
  return $failed
}
tv_boruta_combined() { bench --methods boruta_tv --datasets $COMBINED; }
# VSURF alone: ten forked forests on 10 cores.
tv_vsurf_small() { bench --methods vsurf_tv --datasets $SMALL --seeds 0 1 2; }
tv_slow_combined() { bench --methods varselrf_tv vsurf_tv --datasets $COMBINED --seeds 0; }
# L1 on genus: about 80 min per seed.
l1_genus() { bench --methods l1_logistic --datasets rp_combined_genus; }
summaries() { "$PY" benchmarks/summarize.py; }

STAGES="tv_boruta_small combined_seeds tv_boruta_combined tv_vsurf_small tv_slow_combined l1_genus summaries"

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
