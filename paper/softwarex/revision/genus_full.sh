#!/bin/bash
# FastForest (default settings, seed 0) on the full combined genus table, after the Vita run of
# others_full.sh ends so that Vita's time stays clean. The full table is prepared in a separate
# folder (results/genus_full_prepared) so the prepared comparison tables are left untouched.
# Started detached; results/runs_scalability/rp_combined_genus/ and results/queue/genus_full.log.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue"
O="$(cat "$Q/others_full.pid")"
while ps -o command= -p "$O" 2>/dev/null | grep -q others_full.sh; do sleep 60; done
echo "$(date '+%F %T') Vita job ended, load $(sysctl -n vm.loadavg)"
"$ROOT/.venv/bin/python" - "$Q/genus_full.yaml" <<'PYTHON'
import sys, yaml
cfg = yaml.safe_load(open("benchmarks/config.yaml"))
cfg["prepared_dir"] = "results/genus_full_prepared"
cfg["datasets"]["rp_combined_genus"]["scalability"] = True
yaml.safe_dump(cfg, open(sys.argv[1], "w"), sort_keys=False)
PYTHON
caffeinate -i "$ROOT/.venv/bin/python" benchmarks/run_benchmark.py --config "$Q/genus_full.yaml" \
  --prepare-only --datasets rp_combined_genus &&
  sleep 120 &&
  caffeinate -i "$ROOT/.venv/bin/python" benchmarks/run_benchmark.py --config "$Q/genus_full.yaml" \
    --scalability --datasets rp_combined_genus --seeds 0
echo "$(date '+%F %T') done, exit $?"
