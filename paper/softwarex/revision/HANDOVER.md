# Revision benchmark: hand-over to the M2 Pro (2026-12-16)

Branch `claude/project-thread-w9ev7v`, from `bench/evaluation` (db00ed2).

## State

Implemented:
- `varselrf`, `vsurf`, `vita`, `rrf` as benchmark methods (`benchmarks/r_select.R`, `methods.py`),
  with a 2 h cap each (`config.yaml`). Run on data and tested on the M2 Pro on 2026-12-16.
- The runner records the chip (`machine`), samples the memory of R child processes, takes a
  per-method `timeout_hours`, and evaluates VSURF's interpretation set and Vita's p = 0 set too.
- FastForest parameters can be overridden per method entry, including `forest: {...}`; its own
  full/final validation and test metrics are saved in `extra` (new runs only).
- `fetch_openml` falls back to the ARFF parser: pandas 3.1.2 + scikit-learn 1.9.1 fails on Madelon.

Run: `fastforest_mdi` and `full`, seed 0, all 13 tables, on the M4 Pro with the new runner code
(`m4pro_partial/seed0_reproduction_check.csv`). Feature sets and test metrics are identical to the
M2 Pro's; times are indicative only and must not enter the paper's timing table.

Not started: new-baseline results, bound sweep, sensitivity runs, paired tests and macro-F1 tables,
the stable-core feature and its tests, figures, REPORT.md. `summarize.py` and `make_figures.py` do
not know the new methods yet (labels, `r_seconds`). No tests cover the new code; the 92 existing
tests passed before these changes and were not re-run after them.

## Running, checking and stopping the benchmarks (M2 Pro, from 2026-12-16 19:07)

All remaining runs are one queue, detached from any terminal or Claude session. It survives both
closing; after a reboot or logout, `start` continues it. From the repository root:

    bash paper/softwarex/revision/queue.sh status
    bash paper/softwarex/revision/queue.sh stop
    bash paper/softwarex/revision/queue.sh start

Finished runs are never repeated. Log: `results/queue/queue.log`; each run's own output is next to
its result in `results/runs/`. The laptop must stay plugged in with the lid open.
Below 2 GB of free disk the queue stops itself and says so in the log and in `status`; free some
space and `start` it again.

Stages, in order (reduced design, 2026-12-16):

| Stage | Runs |
| --- | --- |
| `small_seed0` | VSURF and varSelRF, seed 0, GEMLeR, Gisette, body site (2 h cap) |
| `vsurf_ranger` | VSURF with the ranger engine, GEMLeR, seed 0 (2 h cap) |
| `variants` | bound sweep and sensitivity runs, FastForest only |
| `vita` | Vita, all tables, the seeds of the existing comparison |
| `lanes` | RRF, all tables and seeds; varSelRF seeds 1 and 2 on the small tables. Up to three at a time, so these times are not reported |
| `vsurf_seeds` | VSURF seeds 1 and 2 on the small tables |
| `core` | accuracy of the stable core: ten repeats without the test rows of a split, evaluated on those rows, seeds 0 to 4, seven main tables, into `results/core/` Skipped on the M2 (2026-12-17): the final results were obtained on the M4 Pro and are in `summary_m4/` on branch `claude/project-thread-nbtnl0`. To skip a stage, put a file with its name in `results/queue/done/`. |
| `search` | FastForest with `search="best"` and without the redundancy step, seven main tables |
| `criterion` | bound on accuracy, MCC, macro F1, or accuracy with precision and recall, at 0.05 and 1 point, FastForest only |
| `known` | every method on 12 constructed tables with known relevant features (`benchmarks/known_features.py`), into `results/known/` |
| `combined_slow` | varSelRF and VSURF, seed 0, the three combined APOLLO tables, 1 h cap. VSURF uses ranger if that was at least 3 times faster than the default engine on GEMLeR with test accuracy within 1 point, else the default engine on 4 cores; the log names the choice |
| `timings` | clean timings, seed 0, seven main tables, into `results/timings/` |
| `summaries` | summary CSVs |

VSURF and varSelRF get seeds 1 and 2 only on tables where their seed 0 finished within the cap.

`summary/` beside this file holds copies of `results/summary/*.csv`. Until REPORT.md exists they are
interim: RRF, varSelRF and VSURF runs are still being added, and times taken in lanes are not final.

On this Mac Python is the original campaign's `.venv`; only R comes from `.venv-bench`
(`benchmarks/activate_r.sh`). Homebrew has no micromamba binary for macOS 14.2: use the official one
from github.com/mamba-org/micromamba-releases.

## Set-up (from the repository root)

    brew install micromamba
    micromamba create -y -p ./.venv-bench -f paper/softwarex/revision/env/environment.yml
    export PATH="$PWD/.venv-bench/bin:$PATH"
    pip install -e ".[app,bench,dev]" "scikit-learn==1.9.1"
    Rscript -e 'install.packages(c("RRF","vita"), repos="https://cloud.r-project.org")'

`bin` must be on PATH before the last line, or the compiler is not found. `vita` is optional (the
benchmark uses ranger). On the M4 Pro the same packages were installed in steps, not from this file:
R 4.5.3, varSelRF 0.7.9, VSURF 1.2.2, ranger 0.18.0, randomForest 4.7.1.2, arrow 25.0.1; Python
versions in `env/python-m4pro.txt`. The earlier campaign used numpy 2.5.4, pandas 3.0.6,
scipy 1.18.1, scikit-learn 1.9.1.

## Launch

Runs resume: finished ones are skipped. Keep the existing `results/` in place.

    NEW="varselrf vsurf vita rrf"
    # smoke test
    python benchmarks/run_benchmark.py --methods $NEW --datasets madelon --seeds 0
    # task 1: seed 0 everywhere, then further seeds only for methods that finished
    python benchmarks/run_benchmark.py --methods $NEW --seeds 0
    python benchmarks/run_benchmark.py --methods $NEW --datasets body_site madelon gisette gemler_breast
    python benchmarks/run_benchmark.py --methods <finished> --datasets rp_combined_phylum rp_combined_order rp_combined_genus

    # task 2: bound sweep
    for b in 0 0.0005 0.001 0.0025 0.005 0.01 0.02 0.05; do
      mkdir -p results/sweep
      sed -e "s#^output_dir: results#output_dir: results/sweep/bound_$b#" \
          -e "s#^  bound: 0.0005#  bound: $b#" benchmarks/config.yaml > results/sweep/bound_$b.yaml
      python benchmarks/run_benchmark.py --config results/sweep/bound_$b.yaml --methods fastforest_mdi \
        --datasets body_site madelon gisette gemler_breast rp_combined_phylum rp_combined_order
    done

Task 4 works the same way: copy the config, change `output_dir`, and edit the `fastforest_mdi`
entry, e.g. `{ importance: mdi, forest: { n_estimators: 500 } }`, `forest: { max_features: sqrt }`
or `cluster_threshold: 0.05` (cut 0.95). The common evaluation forest stays at its defaults; the
overridden forest's own test metrics are in `extra.metrics_final_test`. The library has no switch to
turn the redundancy step off; one is needed for that ablation.

VSURF forks one R process per core; on the 20,000-row tables memory may run out with 16 GB. Set
`n_cores` in its config entry to lower that.

## Choices to state in the paper

- Vita: `ranger::holdoutRF`, 5,000 trees, other ranger defaults, Janitza p < 0.05. Degenhardt et al.
  (PMC6433899, Table 2) used 10,000 trees, mtry 33%, node size 10% and p = 0, so the p = 0 set is
  evaluated as well.
- VSURF: package defaults, calling its three steps separately so a timed-out run shows its progress.
- RRF is an addition: Speiser et al. (PMC7508310) compared it alongside varSelRF, VSURF, Boruta and
  Janitza's method. Their recommendation for tables with many predictors is varSelRF and Boruta.

## Checks done (task 7)

- Tests: 92 passed, 99% line coverage (916 statements, 13 missed), before the code above was added.
  The manuscript says 89 tests.
- https://github.com/ThieleLab/streamlit_random_forest_analysis is public (and marked as a fork).
  https://fastforest.vmh.life returned HTTP 502.
- 238,492 rows: the combined Parquet file holds 246,134 genomes, 238,502 of them have a phylum label,
  and 10 rows fall in classes with fewer than 10 members. The files do not explain the other 958
  genomes between 246,134 and APOLLO's 247,092.
- 108 vs 145 features: 145 is a mean over five seeds (103, 119, 211, 88, 202); 108 is one seed on the
  full rows, inside that range. Seed 0 on the subsample keeps 103.
- The script that derived Madelon's 20 relevant features is not in the repository; only the list
  (`config.yaml`) and the description (`docs/NOTES.md`) are.
- Validation bound: the default FastForest met it in 61 of 61 runs, the permutation variant in 46 of
  61 (final model). The manuscript's "every one of the 484 benchmark runs" is wrong: only 122 of the
  484 are FastForest runs.
- Not checked: whether the "Sample code" listing runs as written.
