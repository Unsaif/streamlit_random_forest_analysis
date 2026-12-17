"""Per-table accuracy of the stable core against a normal FastForest run and all features.

    python paper/softwarex/revision/summary_m4/summarize_core.py

M4 Pro, not for timing. Cores: results/m4/core (this Mac). Normal run and all features: the same
splits in results/runs (M2 Pro campaign). Every set is scored once on the held-out 20% with the
shared evaluation forest. Writes core_per_run.csv, core.csv and core_reproduction_check.csv.
"""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / "results"
TABLES = ["madelon", "gemler_breast", "body_site", "gisette"]
TABLES += [f"rp_combined_{level}" for level in ("phylum", "order", "genus")]
METRICS = ("accuracy", "macro_f1")  # the M2 Pro's records have no MCC


def load(base, table, method, seed):
    return json.loads((base / table / method / f"seed{seed}.json").read_text())


rows, checks = [], []
for table in TABLES:
    for seed in range(5):
        path = RESULTS / f"m4/core/runs/{table}/stable_core/seed{seed}.json"
        if not path.exists():
            print("missing", table, seed)
            continue
        core = json.loads(path.read_text())
        if core["status"] != "ok":
            print("not ok", table, seed, core["status"], core.get("error"))
            continue
        normal, full = (load(RESULTS / "runs", table, m, seed) for m in ("fastforest_mdi", "full"))
        assert core["split_sizes"] == normal["split_sizes"] == full["split_sizes"]
        extra = core["extra"]
        row = {"dataset": table, "seed": seed, "note": "M4 Pro, not for timing",
               "n_all": full["n_features"], "n_normal": normal["n_features"],
               "n_core100": core["n_features"], "n_core80": len(extra["core80_set"]),
               "n_union": extra["n_union"], "jaccard_mean": extra["jaccard_mean"]}  # fmt: skip  # noqa: E501
        sources = {"all": full["metrics_test"], "normal": normal["metrics_test"],
                   "core100": core["metrics_test"], "core80": extra.get("core80_set_metrics_test") or {}}  # fmt: skip  # noqa: E501
        for metric in METRICS:
            row |= {f"{name}_{metric}": m.get(metric) for name, m in sources.items()}
        rows.append(row)
    for method in ("fastforest_mdi", "full"):
        path = RESULTS / f"m4/core/runs/{table}/{method}/seed0.json"
        if path.exists():
            new, old = json.loads(path.read_text()), load(RESULTS / "runs", table, method, 0)
            # the M2 Pro's records predate some metrics (MCC): compare those both have
            shared = sorted(set(new["metrics_test"]) & set(old["metrics_test"]))
            gap = max(abs(new["metrics_test"][k] - old["metrics_test"][k]) for k in shared)
            checks.append({"dataset": table, "method": method, "seed": 0,
                           "same_features": new["features"] == old["features"],
                           "metrics_compared": " ".join(shared), "max_abs_difference": gap})  # fmt: skip  # noqa: E501

runs = pd.DataFrame(rows)
runs.to_csv(HERE / "core_per_run.csv", index=False)
groups = runs.drop(columns=["seed", "note"]).groupby("dataset", sort=False)
table = groups.agg(["mean", "std"])
table.columns = [f"{c}_{'sd' if s == 'std' else s}" for c, s in table.columns]
table.insert(0, "n_runs", groups.size())
table.insert(1, "note", "M4 Pro, not for timing")
table.to_csv(HERE / "core.csv")
pd.DataFrame(checks).to_csv(HERE / "core_reproduction_check.csv", index=False)
means = groups.mean()
print(means[[c for c in means if c.startswith("n_")]].round(1).to_string())
print((100 * means[[c for c in means if c.endswith("accuracy")]]).round(2).to_string())
print((100 * means[[c for c in means if c.endswith("macro_f1")]]).round(2).to_string())
print(pd.DataFrame(checks).to_string())
