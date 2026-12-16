# Source this before the R baselines: `source benchmarks/activate_r.sh`.
# Python stays the environment of the original campaign (.venv); only Rscript comes from the
# isolated R environment (paper/softwarex/revision/HANDOVER.md).
export RSCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)/.venv-bench/bin/Rscript"
