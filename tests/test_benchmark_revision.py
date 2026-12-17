"""Paired tests, bound counts, variants and the Madelon derivation of the paper's revision."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

yaml = pytest.importorskip("yaml")
pytest.importorskip("boruta")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import known_features, variants  # noqa: E402
from benchmarks.datasets import constructed_table  # noqa: E402
from benchmarks.methods import METHODS  # noqa: E402
from benchmarks.summarize import (  # noqa: E402
    bound_table,
    collect_runs,
    paired_table,
    per_run_table,
    signed_rank_p,
)
from fastforest import load_sample  # noqa: E402
from fastforest.datasets import sample_path  # noqa: E402
from fastforest.split import make_splits  # noqa: E402
from scripts.derive_madelon_relevant import relevant_by_correlation, singular_values  # noqa: E402


def test_signed_rank_matches_scipy_and_handles_ties_and_zeros():
    rng = np.random.default_rng(0)
    for n in (5, 8, 10):
        d = rng.normal(0.4, 1, n)
        assert signed_rank_p(d) == pytest.approx(wilcoxon(d, method="exact").pvalue)
    assert signed_rank_p([1, 2, 3, 4, 5]) == pytest.approx(0.0625)
    assert signed_rank_p([0, 0, 0]) == 1.0
    assert signed_rank_p([0.1, 0.1, 0.1, -0.1, 0]) == pytest.approx(10 / 16)


def _run(method, seed, accuracy, **extra):
    return {
        "dataset": "toy", "method": method, "seed": seed, "status": "ok", "select_seconds": 9.0,
        "metrics_test": {"accuracy": accuracy, "macro_f1": accuracy}, "extra": extra,
    }  # fmt: skip


def test_paired_and_bound_tables():
    runs = [_run("fastforest_mdi", s, 0.9, bound_satisfied=True, final_bound_satisfied=True)
            for s in range(5)]  # fmt: skip
    runs += [_run("fastforest_perm", s, 0.8, bound_satisfied=s > 1, final_bound_satisfied=s > 0)
             for s in range(5)]  # fmt: skip
    runs += [_run("vsurf", 0, 0.95, r_seconds=4.0), _run("vsurf", 1, 0.9, r_seconds=4.0)]
    runs.append({"dataset": "toy", "method": "vsurf", "seed": 2, "status": "timeout"})
    runs.append(_run("vita", 0, 0.9))  # a single seed: no paired row
    per_run = per_run_table(runs)
    assert per_run.loc[per_run["method"] == "vsurf", "select_seconds"].tolist()[:2] == [4.0, 4.0]
    paired = paired_table(per_run).set_index(["metric", "method"])
    assert set(paired.index.get_level_values("method")) == {"fastforest_perm", "vsurf"}
    row = paired.loc[("test_accuracy", "vsurf")]
    assert row["n"] == 2 and row["diff_mean"] == pytest.approx(-0.025)
    assert (row["n_reference_better"], row["n_equal"], row["n_reference_worse"]) == (0, 1, 1)
    perm = paired.loc[("test_macro_f1", "fastforest_perm")]
    assert perm["p_sign"] == perm["p_wilcoxon"] == pytest.approx(0.0625)
    # two seeds are described, not tested, and do not enter the Holm adjustment
    assert row[["p_wilcoxon", "p_sign", "p_wilcoxon_holm"]].isna().all()
    assert perm["p_wilcoxon_holm"] == pytest.approx(0.0625)
    bound = bound_table(per_run).set_index(["method", "dataset"])
    assert bound.loc[("fastforest_mdi", "all")].tolist() == [5, 5, 5]
    assert bound.loc[("fastforest_perm", "all")].tolist() == [5, 3, 4]


def test_collect_runs_ignores_r_progress_files(tmp_path):
    folder = tmp_path / "runs" / "toy" / "vsurf"
    folder.mkdir(parents=True)
    (folder / "seed0.json").write_text('{"seed": 0}')
    (folder / "seed0.r.json").write_text('{"complete": false}')
    assert collect_runs(tmp_path) == [{"seed": 0}]


def test_variants_run_and_summarize(tmp_path, monkeypatch):
    config = {
        "output_dir": str(tmp_path / "results"), "prepared_dir": str(tmp_path / "prepared"),
        "seeds": [0, 1], "split": {"val_size": 0.2, "test_size": 0.2}, "n_jobs": 2,
        "comparison_max_rows": 300, "min_class_size": 10, "timeout_hours": 1,
        "final_model": {"n_estimators": 5, "max_features": 0.5, "min_samples_leaf": 5},
        "fastforest": {"bound": 0.02, "criterion": "accuracy", "cluster_threshold": 0.01,
                       "enforce_bound": True},
        "methods": {"fastforest_mdi": {"importance": "mdi"}, "full": {}},
        "datasets": {"sample": {"name": "s", "source": "t", "kind": "csv", "target": "Body site",
                                "path": str(sample_path()), "feature_type": "continuous",
                                "method_params": {"fastforest_mdi": {"cluster_threshold": None}}}},
    }  # fmt: skip
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    chosen = {"bound_0": {"bound": 0}, "bound_0.5": {"bound": 0.5}}
    monkeypatch.setitem(variants.GROUPS, "sweep", {"datasets": ["sample"], "variants": chosen})
    assert variants.main(["run", "sweep", "--config", str(path)]) == 0
    assert variants.main(["summarize", "--config", str(path)]) == 0
    table = pd.read_csv(tmp_path / "results" / "summary" / "sweep.csv").set_index("variant")
    assert table["n_runs"].tolist() == [2, 2] and table["bound"].tolist() == [0, 0.5]
    assert table.loc["bound_0.5", "n_features_mean"] <= table.loc["bound_0", "n_features_mean"]
    assert table.loc["bound_0.5", "q_final_mean"] == pytest.approx(0.99)
    per_run = pd.read_csv(tmp_path / "results" / "summary" / "sweep_per_run.csv")
    assert (per_run["n_dropped_redundant"] == 0).all()  # the dataset's own setting was applied
    assert per_run["own_val_accuracy"].notna().all() and not (tmp_path / "results/runs").exists()


def test_madelon_derivation_recovers_a_constructed_set():
    rng = np.random.default_rng(0)
    informative = rng.normal(size=(2000, 3))
    related = np.hstack([informative, informative @ rng.normal(size=(3, 6))])
    X = pd.DataFrame(np.hstack([rng.normal(size=(2000, 40)), related]))
    X.columns = [f"V{i}" for i in range(49)]
    features, lowest, highest = relevant_by_correlation(X)
    assert features == [f"V{i}" for i in range(40, 49)]
    assert lowest > highest
    values = singular_values(X[features])
    assert values[3] < 1e-6 * values[2]  # rank 3


def test_stable_core_of_the_benchmark_never_uses_the_test_rows():
    X, labels = load_sample()
    y = pd.factorize(labels)[0]
    splits = make_splits(y, random_state=0)
    settings = {
        "seed": 0, "params": {"n_repeats": 3}, "n_jobs": 2,
        "context": {"fastforest": {"bound": 0.01}},
        "rf_params": {"n_estimators": 15, "max_features": 0.5, "min_samples_leaf": 5},
    }  # fmt: skip
    core = METHODS["stable_core"](X, y, splits, **settings)
    assert core.features and set(core.features) <= set(core.extra["core80_set"])
    assert len(core.extra["set_sizes"]) == 3
    X_other, y_other = X.copy(), y.copy()
    X_other.iloc[splits.test] = 0
    y_other[splits.test] = 0
    assert METHODS["stable_core"](X_other, y_other, splits, **settings).features == core.features


def test_constructed_table_names_the_relevant_features():
    options = {"n_informative": 4, "n_redundant": 3, "n_features": 30, "seed": 1}
    X, y = constructed_table(**options, n_samples=600, n_classes=2, n_clusters_per_class=2)
    relevant = [c for c in X.columns if c.startswith("relevant_")]
    assert X.shape == (600, 30) and len(relevant) == 7 and set(y) == {"0", "1"}
    assert list(X.columns[:7]) != [f"relevant_{i}" for i in range(7)]  # shuffled
    values = singular_values(X[relevant])
    assert values[4] < 1e-6 * values[3]  # three of the seven are linear combinations
    assert singular_values(X.drop(columns=relevant))[-1] > 1  # the probes are independent


def test_known_features_run_and_summary(tmp_path, monkeypatch):
    shape = {"n_informative": 4, "n_redundant": 2, "n_features": 25}
    monkeypatch.setattr(known_features, "DESIGNS", {"small_one": shape})
    monkeypatch.setattr(known_features, "N_TABLES", 2)
    config = yaml.safe_load((ROOT / "benchmarks" / "config.yaml").read_text())
    config |= {"output_dir": str(tmp_path / "results"), "prepared_dir": str(tmp_path / "data")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    methods = ["--methods", "fastforest_mdi", "full"]
    assert known_features.main(["run", "--config", str(path), *methods]) == 0
    assert known_features.main(["summarize", "--config", str(path)]) == 0
    table = pd.read_csv(tmp_path / "results/summary/known.csv").set_index(["design", "method"])
    assert table.loc[("small_one", "full"), "recall_mean"] == 1
    assert table.loc[("small_one", "full"), "precision_mean"] == pytest.approx(6 / 25)
    assert table.loc[("small_one", "fastforest_mdi"), "n_tables"] == 2
    ranking = pd.read_csv(tmp_path / "results/summary/known_ranking.csv")
    assert (ranking["n_relevant"] == 6).all() and (ranking["n_relevant_ranked_first"] >= 4).all()
