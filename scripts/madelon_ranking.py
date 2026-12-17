"""Does FastForest rank the 20 relevant Madelon features first, and where does its search stop?

    python scripts/madelon_ranking.py [out.csv]

For every benchmark split, the importance ranking of the full forest is compared with the relevant
features in benchmarks/config.yaml. The threshold search is then continued past its stopping point,
up to 120 features, to the smallest candidate within 0.05 points of the best validation accuracy
(`best_*`). Counts are taken before the redundancy step.
"""

import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.datasets import load_prepared, prepared_paths  # noqa: E402
from fastforest.reduce import make_forest, quantile_levels  # noqa: E402
from fastforest.split import make_splits  # noqa: E402

BOUND, MAX_FEATURES, N_JOBS = 5e-4, 120, 3


def one_split(X: pd.DataFrame, y, relevant: list[str], seed: int) -> dict:
    s = make_splits(y, method="stratified", val_size=0.2, test_size=0.2, random_state=seed)

    def fit(features):
        model = make_forest(random_state=seed, n_jobs=N_JOBS)
        model.fit(X.iloc[s.train][features], y[s.train])
        val, test = (
            accuracy_score(y[rows], model.predict(X.iloc[rows][features]))
            for rows in (s.val, s.test)
        )
        return model, val, test

    full, full_val, _ = fit(list(X.columns))
    importance = pd.Series(full.feature_importances_, X.columns)
    importance = importance.sort_values(ascending=False, kind="stable")
    positive = importance[importance > 0]
    path: list[dict] = []
    for q in quantile_levels():
        features = positive.index[positive > positive.quantile(q)].tolist()
        if not features or (path and len(features) == path[-1]["n"]):
            continue
        _, val, test = fit(features)
        found = len(set(features) & set(relevant))
        path.append({"n": len(features), "relevant": found, "val": val, "test": test})
        if len(features) > MAX_FEATURES:
            break
    highest = max(p["val"] for p in path)
    row = {
        "seed": seed,
        "relevant_in_top_20": len(set(importance.index[:20]) & set(relevant)),
        "full_val": full_val,
        "test_all_relevant": fit(relevant)[2],
    }
    for name, target in (("stop", full_val), ("best", highest)):
        step = next(p for p in path if p["val"] >= target - BOUND)
        row |= {f"{name}_{key}": value for key, value in step.items()}
    return row


def main() -> None:
    cfg = yaml.safe_load((ROOT / "benchmarks/config.yaml").read_text())
    relevant = [str(f) for f in cfg["datasets"]["madelon"]["relevant_features"]]
    X, y = load_prepared(prepared_paths(ROOT / cfg["prepared_dir"], "madelon")["comparison"])
    y = pd.factorize(y, sort=True)[0]
    table = pd.DataFrame([one_split(X, y, relevant, seed) for seed in cfg["seeds"]])
    print(table.round(3).to_string(index=False), table.mean().round(3), sep="\n")
    if len(sys.argv) > 1:
        table.to_csv(sys.argv[1], index=False)


if __name__ == "__main__":
    main()
