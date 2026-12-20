#!/bin/bash
# Clean seed-0 timing of the search for relevant features on the seven tables, as the timings stage
# of queue.sh: config copy with output_dir results/timings, nothing else of ours running.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
Q="$ROOT/results/queue"
sed "s#^output_dir: results#output_dir: results/timings#" benchmarks/config.yaml > "$Q/timings_best.yaml"
echo "$(date '+%F %T') start, load $(sysctl -n vm.loadavg)"
caffeinate -i "$ROOT/.venv/bin/python" benchmarks/variants.py run search --config "$Q/timings_best.yaml" \
  --datasets madelon gemler_breast body_site gisette rp_combined_phylum rp_combined_order rp_combined_genus --seeds 0
echo "$(date '+%F %T') done, exit $?"
