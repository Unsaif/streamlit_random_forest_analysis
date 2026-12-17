"""FastForest variants for the paper's revision: the bound sweep and the sensitivity runs.

    python benchmarks/variants.py run sweep                 # 8 bounds, 6 tables, all seeds
    python benchmarks/variants.py run sensitivity           # forest settings and redundancy step
    python benchmarks/variants.py summarize                 # CSV tables from the finished runs

Every variant is the ordinary benchmark (``run_benchmark.py``, same splits and evaluation) with
one setting of ``fastforest_mdi`` changed, written to ``<output_dir>/variants/<group>/<name>/``.
Finished runs are skipped. ``summarize`` writes ``<group>_per_run.csv`` and ``<group>.csv``
(mean and SD over seeds) to ``<output_dir>/summary/``.

Two sets of test metrics are reported: ``test_*`` comes from the evaluation forest shared by
every method of the benchmark, ``own_test_*`` from the variant's own final forest. They differ
when the variant changes the forest. The bound concerns ``own_val_*``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_benchmark  # noqa: E402

BOUNDS = (0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)
GROUPS: dict[str, dict] = {
    "sweep": {
        "datasets": [
            "body_site",
            "madelon",
            "gisette",
            "gemler_breast",
            "rp_combined_phylum",
            "rp_combined_order",
        ],
        "variants": {f"bound_{b:g}": {"bound": b} for b in BOUNDS},
    },
    "sensitivity": {
        "datasets": ["body_site", "madelon", "rp_combined_phylum"],
        "variants": {
            "default": {},
            "max_features_sqrt": {"forest": {"max_features": "sqrt"}},
            "n_estimators_500": {"forest": {"n_estimators": 500}},
            "redundancy_off": {"cluster_threshold": None},
            "redundancy_cut_0.95": {"cluster_threshold": 0.05},
        },
    },
    # the search continued to the best validation score, redundancy step off
    "search": {
        "datasets": [
            "madelon",
            "body_site",
            "gisette",
            "gemler_breast",
            "rp_combined_phylum",
            "rp_combined_order",
            "rp_combined_genus",
        ],
        "variants": {"best": {"search": "best", "cluster_threshold": None}},
    },
    # the metric the bound applies to, at the default bound and at one point
    "criterion": {
        "datasets": ["body_site", "madelon", "rp_combined_phylum", "rp_combined_order"],
        "variants": {
            f"{c}_{b:g}": {"criterion": c, "bound": b}
            for b in (0.0005, 0.01)
            for c in ("accuracy", "mcc", "macro_f1", "all")
        },
    },
}


def variant_config(cfg: dict, group: str, name: str) -> dict:
    """The benchmark configuration of one variant."""
    out = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
    overrides = GROUPS[group]["variants"][name]
    out["output_dir"] = str(Path(cfg["output_dir"]) / "variants" / group / name)
    out["methods"] = {"fastforest_mdi": {**cfg["methods"]["fastforest_mdi"], **overrides}}
    return out


def run(cfg: dict, group: str, datasets: list[str] | None, seeds: list[int] | None) -> None:
    for name in GROUPS[group]["variants"]:
        config = variant_config(cfg, group, name)
        base = run_benchmark.ROOT / config["output_dir"]
        base.mkdir(parents=True, exist_ok=True)
        path = base / "config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        args = ["--config", str(path), "--datasets", *(datasets or GROUPS[group]["datasets"])]
        if seeds is not None:
            args += ["--seeds", *map(str, seeds)]
        run_benchmark.main(args)


def per_run_table(cfg: dict, group: str) -> pd.DataFrame:
    rows = []
    base = run_benchmark.ROOT / cfg["output_dir"] / "variants" / group
    for name, overrides in GROUPS[group]["variants"].items():
        for path in sorted((base / name / "runs").glob("*/fastforest_mdi/seed*.json")):
            r = json.loads(path.read_text())
            row = {"dataset": r["dataset"], "variant": name, "seed": r["seed"]}
            if "bound" in overrides:
                row["bound"] = overrides["bound"]
            row |= {"status": r["status"], "n_features": r.get("n_features")}
            extra = r.get("extra") or {}
            for key in ("n_important", "n_dropped_redundant", "n_reinserted", "q_final"):
                row[key] = extra.get(key)
            row["bound_met"] = extra.get("final_bound_satisfied")
            sources = {
                "test": r.get("metrics_test"),
                "val": r.get("metrics_val"),
                "own_val": extra.get("metrics_final_val"),
                "own_test": extra.get("metrics_final_test"),
                "full_val": extra.get("metrics_full_val"),
                "full_test": extra.get("metrics_full_test"),
            }
            for prefix, metrics in sources.items():
                for metric in ("accuracy", "macro_f1", "mcc"):
                    row[f"{prefix}_{metric}"] = (metrics or {}).get(metric)
            row["select_seconds"] = r.get("select_seconds")
            row["load_1min_start"] = (r.get("load_avg_start") or [None])[0]
            rows.append(row)
    return pd.DataFrame(rows)


def mean_sd_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds, in the order of the variants; failed runs are left out."""
    ok = per_run[per_run["status"] == "ok"]
    keys = ["dataset", "variant"] + (["bound"] if "bound" in ok else [])
    skip = {*keys, "seed", "status", "bound_met"}
    columns = [c for c in ok.columns if c not in skip]
    ok = ok.assign(**{c: pd.to_numeric(ok[c]) for c in columns})
    groups = ok.groupby(keys, sort=False)
    out = groups.size().rename("n_runs").to_frame()
    out["n_bound_met"] = groups["bound_met"].sum().astype(int)
    for column in columns:
        out[f"{column}_mean"] = groups[column].mean()
        out[f"{column}_sd"] = groups[column].std(ddof=1)
    return out.reset_index()


def summarize(cfg: dict) -> None:
    summary_dir = run_benchmark.ROOT / cfg["output_dir"] / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    for group in GROUPS:
        table = per_run_table(cfg, group)
        if table.empty:
            continue
        table.to_csv(summary_dir / f"{group}_per_run.csv", index=False)
        mean_sd_table(table).to_csv(summary_dir / f"{group}.csv", index=False)
        print(f"{group}: {len(table)} runs, {(table['status'] != 'ok').sum()} not ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("group", nargs="?", choices=tuple(GROUPS), help="required for run")
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks" / "config.yaml")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args(argv)
    cfg = run_benchmark.load_config(args.config)
    if args.action == "summarize":
        summarize(cfg)
    elif args.group is None:
        parser.error("run needs a group")
    else:
        run(cfg, args.group, args.datasets, args.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
