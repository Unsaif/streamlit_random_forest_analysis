#!/bin/bash
# One Boruta run on the full combined phylum table (238,492 rows), as the reference for the
# scalability table. Waits for the revision queue to finish so the clean timings stay clean, then
# runs under caffeinate with a 10 h cap. Started detached; results/runs_scalability/ and
# results/queue/boruta_full.log. Resumable: a finished run is skipped.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue"
until [ -f "$Q/finished" ]; do sleep 60; done
echo "$(date '+%F %T') queue finished, load $(sysctl -n vm.loadavg), free disk $(df -h / | awk 'NR==2{print $4}')"
sed -e "s#^timeout_hours: .*#timeout_hours: 10#" benchmarks/config.yaml > "$Q/boruta_full.yaml"
caffeinate -i "$ROOT/.venv/bin/python" benchmarks/run_benchmark.py --config "$Q/boruta_full.yaml" \
  --scalability --scalability-methods boruta --datasets rp_combined_phylum --seeds 0
echo "$(date '+%F %T') done, exit $?"
