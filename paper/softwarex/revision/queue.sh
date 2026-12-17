#!/bin/bash
# The revision's benchmark runs as one queue that does not depend on a terminal or a Claude session.
#
#   bash paper/softwarex/revision/queue.sh start    launch detached, under caffeinate
#   bash paper/softwarex/revision/queue.sh status   stage, current runs, what is finished
#   bash paper/softwarex/revision/queue.sh stop     stop the queue and its current runs
#
# Finished runs are skipped and finished stages have a marker, so `start` after a stop, a crash or
# a reboot continues where it was; only runs that were in progress start again. Files are in
# results/queue/: queue.log, queue.pid, done/<stage>, finished.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SELF="$ROOT/paper/softwarex/revision/queue.sh"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue"
PY="$ROOT/.venv/bin/python"
SMALL="madelon gemler_breast body_site gisette"
COMBINED="rp_combined_phylum rp_combined_order rp_combined_genus"
HALVES="rp_150k_phylum rp_90k_phylum rp_150k_order rp_90k_order rp_150k_genus rp_90k_genus"
mkdir -p "$Q/done"

alive() { [ -f "$Q/queue.pid" ] && ps -o command= -p "$(cat "$Q/queue.pid")" 2>/dev/null | grep -q queue.sh; }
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

small_seed0() { adopt; bench --methods vsurf varselrf --datasets gemler_breast gisette body_site --seeds 0; }
variants() {
  "$PY" benchmarks/variants.py run sweep && "$PY" benchmarks/variants.py run sensitivity &&
    "$PY" benchmarks/variants.py summarize
}
vita() { bench --methods vita; }
# RRF and varSelRF use one core each: up to three lanes side by side (about 3 GB each on the APOLLO
# tables). Their times under this load are not used; the timing stage and the seed-0 runs give those.
lanes() {
  local ok failed=0; ok="$(finished varselrf)"
  ( [ -z "$ok" ] || bench --methods varselrf --datasets $ok --seeds 1 2 )  & local a=$!
  bench --methods rrf --datasets $SMALL || failed=1
  wait $a || failed=1
  ( bench --methods rrf --datasets $COMBINED --seeds 0 1 2 3 ) & a=$!
  ( bench --methods rrf --datasets $COMBINED --seeds 4
    bench --methods rrf --datasets rp_150k_genus ) & local b=$!
  ( bench --methods rrf --datasets ${HALVES/rp_150k_genus/} ) & local c=$!
  wait $a || failed=1; wait $b || failed=1; wait $c || failed=1
  return $failed
}
vsurf_seeds() { local ok; ok="$(finished vsurf)"; [ -z "$ok" ] || bench --methods vsurf --datasets $ok --seeds 1 2; }
vsurf_ranger() { bench --methods vsurf_ranger --datasets gemler_breast --seeds 0; }
# VSURF runs with ranger on the combined tables if, on GEMLeR, that was at least three times faster
# than the default engine and its test accuracy within one point.
combined_slow() {
  local engine
  engine="$("$PY" - <<'PYTHON'
import json
a, b = (json.load(open(f"results/runs/gemler_breast/{m}/seed0.json")) for m in ("vsurf", "vsurf_ranger"))
ok = a["status"] == b["status"] == "ok"
fast = ok and a["extra"]["r_seconds"] >= 3 * b["extra"]["r_seconds"]
same = ok and abs(a["metrics_test"]["accuracy"] - b["metrics_test"]["accuracy"]) <= 0.01
print("vsurf_ranger" if fast and same else "vsurf")
PYTHON
)"
  echo "VSURF engine on the combined tables: ${engine:=vsurf}"
  bench --methods varselrf "$engine" --datasets $COMBINED --seeds 0
}
# Accuracy of the stable core: ten repeats on the training and validation rows of a split, evaluated
# on its test rows. Kept in results/core/, outside the method comparison and its tests.
core() {
  mkdir -p results/core
  sed "s#^output_dir: results#output_dir: results/core#" benchmarks/config.yaml > "$Q/core.yaml"
  bench --config "$Q/core.yaml" --methods stable_core --seeds 0 1 2 3 4 --datasets $SMALL $COMBINED
}
# Every method on constructed tables whose relevant features are known; results/known/.
known() { "$PY" benchmarks/known_features.py run && "$PY" benchmarks/known_features.py summarize; }
# FastForest continued to the best validation score, on the tables of the main comparison.
search() { "$PY" benchmarks/variants.py run search && "$PY" benchmarks/variants.py summarize; }
# The bound on accuracy, MCC, macro F1 or accuracy with precision and recall; FastForest only.
criterion() { "$PY" benchmarks/variants.py run criterion && "$PY" benchmarks/variants.py summarize; }
# Selection times at normal priority with nothing else of ours running; results/timings/.
timings() {
  sed "s#^output_dir: results#output_dir: results/timings#" benchmarks/config.yaml > "$Q/timings.yaml"
  bench --config "$Q/timings.yaml" --seeds 0 --datasets $SMALL $COMBINED \
    --methods fastforest_mdi fastforest_perm boruta rfecv perm_threshold l1_logistic vita rrf
}
summaries() { "$PY" benchmarks/summarize.py && "$PY" benchmarks/variants.py summarize &&
  "$PY" benchmarks/known_features.py summarize; }

STAGES="small_seed0 vsurf_ranger variants vita lanes vsurf_seeds search criterion known core combined_slow timings summaries"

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
