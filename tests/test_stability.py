"""Selection stability over repeated runs (``fastforest.stability``) and ``--repeats``."""

import json

import numpy as np
import pandas as pd
import pytest

from fastforest import FastForest, stable_core
from fastforest import stability as stability_module
from fastforest.cli import main
from fastforest.redundancy import find_redundant
from fastforest.stability import pairwise_jaccard
from tests.conftest import synthetic


def test_pairwise_jaccard():
    values = pairwise_jaccard([["a", "b"], ["b", "c"], ["a", "b"]])
    assert values == pytest.approx([1 / 3, 1.0, 1 / 3])
    assert pairwise_jaccard([[], []]).tolist() == [1.0]


@pytest.fixture
def fake_runs(monkeypatch):
    """Replace ``FastForest.fit`` with fixed selections, one per seed; records the seeds run."""
    selections = {5: ["a", "b", "c"], 6: ["b", "a", "d"], 7: ["b", "a"], 8: ["b", "c"]}
    fitted = []

    class Result:
        q_final = None
        final_bound_satisfied = np.bool_(True)

        def __init__(self, ff):
            self.params = ff.get_params()
            self.features_final = selections[ff.random_state]
            metrics = {"accuracy": 0.9, "macro_f1": 0.8}
            self.metrics = {"final": {"val": metrics, "test": metrics}}

    def fit(self, X, y, **kwargs):
        fitted.append(self.random_state)
        return Result(self)

    monkeypatch.setattr(stability_module.FastForest, "fit", fit)
    return fitted, Result


def test_frequencies_core_and_threshold(fake_runs, tmp_path):
    events = []
    result = stable_core(None, None, n_repeats=4, random_state=5, callback=events.append)
    assert result.seeds == [5, 6, 7, 8] and [e["seed"] for e in events] == result.seeds
    assert result.frequency.to_dict() == {"b": 1.0, "a": 0.75, "c": 0.5, "d": 0.25}
    assert list(result.frequency.index) == ["b", "a", "c", "d"]
    assert result.core == ["b"]
    assert result.jaccard_mean == pytest.approx(np.mean([2 / 4, 2 / 3, 2 / 3, 2 / 3, 1 / 4, 1 / 3]))
    assert stable_core(None, None, n_repeats=4, random_state=5, threshold=0.75).core == ["b", "a"]

    paths = result.save(tmp_path)
    table = pd.read_csv(paths["features"])
    assert table["n_selected"].tolist() == [4, 3, 2, 1]
    assert table["in_core"].tolist() == [True, False, False, False]
    summary = json.loads(paths["summary"].read_text())
    assert summary["core"] == ["b"] and summary["n_union"] == 4
    assert summary["runs"][0]["q_final"] is None and summary["runs"][0]["test_accuracy"] == 0.9
    assert "random_state" not in summary["params"]


def test_completed_runs_are_reused_only_when_the_parameters_match(fake_runs):
    fitted, Result = fake_runs
    ff = FastForest(bound=0.01, random_state=5)
    other = FastForest(bound=0.02, random_state=6)
    result = stable_core(
        None,
        None,
        n_repeats=3,
        random_state=5,
        estimator=ff,
        completed=[Result(ff), Result(other)],
    )
    assert fitted == [6, 7]
    assert result.params["bound"] == 0.01


def test_invalid_arguments():
    with pytest.raises(ValueError, match="n_repeats"):
        stable_core(None, None, n_repeats=1)
    with pytest.raises(ValueError, match="threshold"):
        stable_core(None, None, threshold=0)
    with pytest.raises(ValueError, match="not both"):
        stable_core(None, None, estimator=FastForest(), bound=0.1)


def test_core_on_synthetic_data_is_signal_and_reproducible():
    X, y, groups = synthetic(n_samples=400, n_features=40, n_informative=5, n_redundant=0)
    kwargs = dict(n_repeats=3, n_estimators=20, bound=0.02)
    first, second = stable_core(X, y, **kwargs), stable_core(X, y, **kwargs)
    assert first.feature_sets == second.feature_sets
    assert first.core and set(first.core) <= set(groups["informative"])
    assert all(set(first.core) <= set(s) for s in first.feature_sets)
    single = FastForest(n_estimators=20, bound=0.02, random_state=1).fit(X, y)
    assert first.feature_sets[1] == single.features_final


def test_cli_repeats(tmp_path, capsys):
    X, y, _ = synthetic(n_samples=200, n_features=15, n_informative=3, n_redundant=0)
    table, out = tmp_path / "data.csv", tmp_path / "out"
    X.assign(label=y).to_csv(table, index=False)
    common = ["reduce", str(table), "--target", "label", "--out", str(out), "--no-figures"]
    common += ["--n-estimators", "10", "--quiet"]
    assert main([*common, "--repeats", "3", "--core-threshold", "0.6", "--seed", "4"]) == 0
    summary = json.loads((out / "stability.json").read_text())
    assert summary["seeds"] == [4, 5, 6] and summary["threshold"] == 0.6
    metrics = json.loads((out / "metrics.json").read_text())
    assert summary["runs"][0]["n_features"] == metrics["n_features"]["final"]
    assert (out / "stability.csv").exists()
    assert "Stable core" in capsys.readouterr().out
    assert main([*common, "--repeats", "0"]) == 2
    assert main([*common, "--core-threshold", "1.5"]) == 2


def test_redundancy_step_can_be_switched_off(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "noise": rng.normal(size=200)})
    X["copy"] = X["a"]
    X["b"] = rng.normal(size=200)
    importances = pd.Series({"a": 0.5, "copy": 0.3, "b": 0.15, "noise": 0.05})
    assert find_redundant(X, importances).drop == ["copy"]
    off = find_redundant(X, importances, cluster_threshold=None)
    assert off.skipped and off.drop == [] and off.threshold is None

    y = (X["a"] + X["b"] > 0).astype(int)
    result = FastForest(cluster_threshold=None, bound=0.0, n_estimators=10, random_state=0).fit(
        X, y
    )
    assert result.features_final == result.features_important
    result.save(tmp_path)  # clusters.json accepts the missing cut

    table = tmp_path / "data.csv"
    X.assign(label=y).to_csv(table, index=False)
    args = ["reduce", str(table), "--target", "label", "--out", str(tmp_path / "out")]
    args += ["--n-estimators", "10", "--no-umap", "--no-redundancy", "--quiet"]
    assert main(args) == 0  # the figures cope with the skipped step
