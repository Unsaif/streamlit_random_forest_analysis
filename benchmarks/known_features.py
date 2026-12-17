"""Every selection method on constructed tables whose relevant features are known.

    python benchmarks/known_features.py run         # 4 designs x 3 tables, all methods
    python benchmarks/known_features.py summarize   # CSV tables from the finished runs

Madelon is the only table of the main comparison with known relevant features. The designs below
follow its construction (scikit-learn's ``make_classification``) and change one property each. They
were fixed on 2026-12-17, before any selection method was run on them. Every design has three
independently generated tables, each analysed with one split. Runs are ordinary benchmark runs
(``run_benchmark.py``) in ``<output_dir>/known/``; finished runs are skipped.

``summarize`` writes ``known_per_run.csv`` (precision, recall, accuracy and time per run),
``known.csv`` (mean and SD over the three tables) and ``known_ranking.csv`` (relevant features among
the first features of FastForest's importance ranking) to ``<output_dir>/summary/``.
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
from benchmarks.datasets import load_prepared, prepared_paths  # noqa: E402
from benchmarks.summarize import recovery_table  # noqa: E402
from fastforest.reduce import make_forest  # noqa: E402
from fastforest.split import make_splits  # noqa: E402

SHARED = {"n_samples": 2000, "n_classes": 2, "n_clusters_per_class": 4, "flip_y": 0.01}
DESIGNS = {
    "base": {"n_informative": 5, "n_redundant": 15, "n_features": 500},
    "more_relevant": {"n_informative": 20, "n_redundant": 40, "n_features": 500},
    "more_probes": {"n_informative": 5, "n_redundant": 15, "n_features": 2000},
    "no_redundancy": {"n_informative": 20, "n_redundant": 0, "n_features": 500},
}
N_TABLES = 3
LEFT_OUT = ("vsurf_ranger",)
# FastForest looking for the relevant features; rule and patience fixed on 2026-12-17, after a look
# at Madelon and before any run on these tables
BEST = {"importance": "mdi", "search": "best", "cluster_threshold": None}


def known_config(cfg: dict) -> dict:
    """The benchmark configuration of the constructed tables."""
    out = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
    out["output_dir"] = str(Path(cfg["output_dir"]) / "known")
    out["prepared_dir"] = str(Path(cfg["prepared_dir"]) / "known")
    out["methods"] = {m: p for m, p in cfg["methods"].items() if m not in LEFT_OUT}
    out["methods"] = {"fastforest_best": BEST, **out["methods"]}
    out["datasets"] = {}
    for design, shape in DESIGNS.items():
        n_relevant = shape["n_informative"] + shape["n_redundant"]
        for table in range(N_TABLES):
            out["datasets"][f"{design}_{table}"] = {
                "name": f"{design}, table {table}",
                "source": "constructed",
                "kind": "make_classification",
                "target": "class",
                "construction": {**SHARED, **shape, "seed": table},
                "relevant_features": [f"relevant_{i}" for i in range(n_relevant)],
                "seeds": [table],
            }
    return out


def ranking_table(cfg: dict) -> pd.DataFrame:
    """Relevant features among the first k of the full forest's ranking, k = number relevant."""
    rows = []
    for name, dcfg in cfg["datasets"].items():
        path = prepared_paths(run_benchmark.ROOT / cfg["prepared_dir"], name)["comparison"]
        if not path.exists():
            continue
        X, y = load_prepared(path)
        y, seed = pd.factorize(y, sort=True)[0], dcfg["seeds"][0]
        train = make_splits(y, random_state=seed, **cfg["split"]).train
        forest = make_forest(random_state=seed, **cfg["final_model"])
        importance = pd.Series(
            forest.fit(X.iloc[train], y[train]).feature_importances_, X.columns
        ).sort_values(ascending=False, kind="stable")
        relevant = set(dcfg["relevant_features"])
        hits = len(relevant & set(importance.index[: len(relevant)]))
        rows.append({"dataset": name, "n_relevant": len(relevant), "n_relevant_ranked_first": hits})
    return pd.DataFrame(rows)


def summarize(cfg: dict, summary_dir: Path) -> None:
    runs_dir = run_benchmark.ROOT / cfg["output_dir"] / "runs"
    paths = sorted(runs_dir.glob("*/*/seed*.json"))
    runs = [json.loads(p.read_text()) for p in paths if not p.name.endswith(".r.json")]
    if not runs:
        return
    rows = [
        {
            "dataset": r["dataset"],
            "method": r["method"],
            "seed": r["seed"],
            "status": r["status"],
            "test_accuracy": (r.get("metrics_test") or {}).get("accuracy"),
            "select_seconds": r.get("select_seconds"),
        }
        for r in runs
    ]
    per_run = pd.DataFrame(rows).merge(
        recovery_table(runs, cfg), how="left", on=["dataset", "method", "seed"]
    )
    per_run.insert(0, "design", per_run["dataset"].str.rsplit("_", n=1).str[0])
    summary_dir.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(summary_dir / "known_per_run.csv", index=False)
    groups = per_run[per_run["status"] == "ok"].groupby(["design", "method"])
    columns = ["n_selected", "precision", "recall", "test_accuracy", "select_seconds"]
    table = groups[columns].agg(["mean", "std"])
    table.columns = [f"{c}_{'sd' if s == 'std' else s}" for c, s in table.columns]
    table.insert(0, "n_tables", groups.size())
    table.reset_index().to_csv(summary_dir / "known.csv", index=False)
    ranking_table(cfg).to_csv(summary_dir / "known_ranking.csv", index=False)
    print(f"known features: {len(runs)} runs, {(per_run['status'] != 'ok').sum()} not ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks" / "config.yaml")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--methods", nargs="*")
    args = parser.parse_args(argv)
    base = run_benchmark.load_config(args.config)
    cfg = known_config(base)
    if args.action == "summarize":
        summarize(cfg, run_benchmark.ROOT / base["output_dir"] / "summary")
        return 0
    path = run_benchmark.ROOT / cfg["output_dir"] / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = ["--config", str(path)]
    command += ["--datasets", *args.datasets] if args.datasets else []
    command += ["--methods", *args.methods] if args.methods else []
    return run_benchmark.main(command)


if __name__ == "__main__":
    sys.exit(main())
