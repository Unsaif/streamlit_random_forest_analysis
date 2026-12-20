#!/bin/bash
# Stable core accuracy test on the M4 Pro (accuracy only, NOT FOR TIMING). Same design, seeds and
# configuration as the `core` stage of ../queue.sh; only the thread count differs (6, so that four
# performance cores stay free). Runs a frozen copy of the code, detached, and resumes.
#
#   bash paper/softwarex/revision/summary_m4/run_core.sh start | status | stop
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
SELF="$ROOT/paper/softwarex/revision/summary_m4/run_core.sh"
OUT="$ROOT/results/m4"; CODE="$OUT/code"; PY="$ROOT/.venv/bin/python"
TABLES="madelon gemler_breast body_site gisette rp_combined_phylum rp_combined_order rp_combined_genus"
cd "$ROOT" || exit 1
alive() { [ -f "$OUT/core.pid" ] && ps -o command= -p "$(cat "$OUT/core.pid")" 2>/dev/null | grep -q run_core.sh; }

case "${1:-}" in
  start)
    if alive; then echo "already running, pid $(cat "$OUT/core.pid")"; exit 1; fi
    mkdir -p "$OUT"
    if [ ! -d "$CODE" ]; then
      mkdir -p "$CODE" && git archive HEAD | tar -x -C "$CODE" && git rev-parse HEAD > "$OUT/commit"
    fi
    sed -e "s#^output_dir: results#output_dir: $OUT/core#" -e "s#^n_jobs: -1#n_jobs: 6#" \
        -e "s#^prepared_dir: #prepared_dir: $ROOT/#" "$CODE/benchmarks/config.yaml" > "$OUT/core.yaml"
    rm -f "$OUT/core.finished"
    "$PY" - "$SELF" "$OUT" <<'PYTHON'
import subprocess, sys
script, out = sys.argv[1:]
with open(f"{out}/core.log", "a") as log:
    proc = subprocess.Popen(["/usr/bin/nice", "-n", "10", "/bin/bash", script, "run"], stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
open(f"{out}/core.pid", "w").write(str(proc.pid))
PYTHON
    sleep 1; alive && echo "started, pid $(cat "$OUT/core.pid"); log $OUT/core.log" ;;
  run)
    export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
    caffeinate -i -w $$ &
    echo "$(date '+%F %T') start, code $(cat "$OUT/commit"), M4 Pro, not for timing"
    "$PY" "$CODE/benchmarks/run_benchmark.py" --config "$OUT/core.yaml" --methods stable_core --seeds 0 1 2 3 4 --datasets $TABLES
    # the two references again at seed 0: do they match the M2 Pro's runs?
    "$PY" "$CODE/benchmarks/run_benchmark.py" --config "$OUT/core.yaml" --methods fastforest_mdi full --seeds 0 --datasets $TABLES
    date '+%F %T' > "$OUT/core.finished"; rm -f "$OUT/core.pid"
    echo "$(date '+%F %T') finished" ;;
  status)
    if alive; then echo "running, pid $(cat "$OUT/core.pid")"; elif [ -f "$OUT/core.finished" ]; then echo "finished $(cat "$OUT/core.finished")"; else echo "NOT running and not finished: use start"; fi
    grep -E " \| |done in|Traceback" "$OUT/core.log" | tail -12 ;;
  stop) if alive; then kill -TERM -- "-$(cat "$OUT/core.pid")"; rm -f "$OUT/core.pid"; echo stopped; else echo "not running"; fi ;;
  *) sed -n '2,6p' "$SELF"; exit 2 ;;
esac
