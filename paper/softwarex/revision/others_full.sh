#!/bin/bash
# RFECV and Vita on the full combined phylum table, after the Boruta run of boruta_full.sh ends.
# 10 h cap per run; results/runs_scalability/ and results/queue/others_full.log. Started detached.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue"
B="$(cat "$Q/boruta_full.pid")"
while ps -o command= -p "$B" 2>/dev/null | grep -q boruta_full.sh; do sleep 60; done
echo "$(date '+%F %T') Boruta job ended, load $(sysctl -n vm.loadavg)"
source benchmarks/activate_r.sh >/dev/null 2>&1
sed -e "s#^timeout_hours: .*#timeout_hours: 10#" -e "/^  vita:/s#timeout_hours: 2#timeout_hours: 10#" benchmarks/config.yaml > "$Q/others_full.yaml"
caffeinate -i "$ROOT/.venv/bin/python" benchmarks/run_benchmark.py --config "$Q/others_full.yaml" \
  --scalability --scalability-methods rfecv vita --methods rfecv vita \
  --datasets rp_combined_phylum --seeds 0
echo "$(date '+%F %T') done, exit $?"
