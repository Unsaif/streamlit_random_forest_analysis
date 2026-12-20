"""The R baselines of the benchmark (varSelRF, VSURF, Vita, RRF) and the runner's new options.

The wrapper is tested against a stub in place of Rscript, so these tests run everywhere; the
tests marked ``needs_r`` run the real packages and are skipped where R is not set up.
"""

import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("yaml")
pytest.importorskip("boruta")
pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.methods import METHODS  # noqa: E402
from fastforest.split import make_splits  # noqa: E402

RF = {"n_estimators": 10, "max_features": 0.5, "min_samples_leaf": 5}
FF = {"bound": 0.02, "criterion": "accuracy", "cluster_threshold": 0.01, "enforce_bound": True}


def _table(n=240, p=12, seed=0):
    """Two signal columns with names R would rewrite; the rest is noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"EX_met{i}(e)" for i in range(p)])
    y = (X.iloc[:, 3] + X.iloc[:, 7] > 0).to_numpy().astype(int)
    return X, y, {"EX_met3(e)", "EX_met7(e)"}


def _select(method, params, context=None, seed=0):
    X, y, signal = _table()
    splits = make_splits(y, random_state=0)
    selection = METHODS[method](
        X, y, splits, seed=seed, params=params, rf_params=RF, n_jobs=2, context=context or {}
    )
    return selection, signal, X, y, splits


def _stub(tmp_path, monkeypatch, result):
    """An ``Rscript`` that keeps what it was given and answers with ``result``."""
    stub = tmp_path / "Rscript"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, shutil, sys\n"
        "spec = json.load(open(sys.argv[3]))\n"
        f"shutil.copy(spec['data'], {str(tmp_path / 'seen.parquet')!r})\n"
        f"json.dump(spec, open({str(tmp_path / 'seen.json')!r}, 'w'))\n"
        f"json.dump({result!r}, open(sys.argv[4], 'w'))\n"
    )
    stub.chmod(0o755)
    monkeypatch.setenv("RSCRIPT", str(stub))


def test_wrapper_hands_over_training_rows_only_and_maps_positions(tmp_path, monkeypatch):
    answer = {"selected": [8, 4], "complete": True, "threshold_set": [1, 4, 8],
              "interpretation_set": [4], "r_seconds": 1.5}  # fmt: skip
    _stub(tmp_path, monkeypatch, answer)
    selection, _, X, y, splits = _select("vsurf", {"n_cores": 3})
    assert selection.features == ["EX_met7(e)", "EX_met3(e)"]  # 1-based positions
    assert selection.extra["interpretation_set"] == ["EX_met3(e)"]
    assert selection.extra["n_threshold_set"] == 3 and selection.extra["r_seconds"] == 1.5
    seen = pd.read_parquet(tmp_path / "seen.parquet")
    assert list(seen.columns) == [f"V{i + 1}" for i in range(X.shape[1])] + [".y"]
    np.testing.assert_allclose(seen.drop(columns=".y"), X.iloc[splits.train])
    assert seen[".y"].tolist() == [f"c{v}" for v in y[splits.train]]
    assert json.loads((tmp_path / "seen.json").read_text())["n_jobs"] == 3


def test_wrapper_rejects_incomplete_output_and_missing_r(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, {"selected": [], "complete": False})
    with pytest.raises(RuntimeError, match="stopped before its last step"):
        _select("vsurf", {})
    monkeypatch.delenv("RSCRIPT")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Rscript not found"):
        _select("vita", {})


def test_fastforest_overrides_reach_the_estimator():
    base, *_ = _select("fastforest_mdi", {"importance": "mdi"}, {"fastforest": FF})
    X, y, _ = _table()
    X["copy"] = X.iloc[:, 3]
    splits = make_splits(y, random_state=0)
    run = functools.partial(
        METHODS["fastforest_mdi"], X, y, splits, seed=0, rf_params=RF, n_jobs=2,
        context={"fastforest": FF},
    )  # fmt: skip
    off = run(params={"cluster_threshold": None, "bound": 0.0})
    assert off.extra["n_dropped_redundant"] == 0
    few, many = run(params={"forest": {"n_estimators": 2}}), run(params={})
    assert few.extra["metrics_full_val"] != many.extra["metrics_full_val"]
    assert set(base.extra["metrics_final_test"]) >= {"accuracy", "macro_f1"}


@functools.cache
def _r_packages_available() -> bool:
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        return False
    packages = 'c("varSelRF","VSURF","ranger","RRF","arrow","jsonlite")'
    code = f"quit(status = !all(sapply({packages}, requireNamespace, quietly = TRUE)))"
    return subprocess.run([rscript, "--vanilla", "-e", code], capture_output=True).returncode == 0


@pytest.mark.parametrize("method", ["varselrf", "vsurf", "vsurf_ranger", "vita", "rrf"])
def test_r_methods_find_the_signal_and_are_reproducible(method):
    if not _r_packages_available():
        pytest.skip("the R packages of the benchmark are not installed")
    params = {"vita": {"num_trees": 500}, "vsurf_ranger": {"RFimplem": "ranger"}}.get(method, {})
    first, signal, X, *_ = _select(method, params)
    second, *_ = _select(method, params)
    assert signal <= set(first.features) <= set(X.columns)
    assert first.features == second.features
    assert first.extra["r_seconds"] > 0 and first.extra["package_version"]


@pytest.mark.parametrize("method", ["varselrf_light", "vsurf_light"])
def test_r_methods_with_a_tenth_of_the_trees_run_and_are_reproducible(method):
    if not _r_packages_available():
        pytest.skip("the R packages of the benchmark are not installed")
    first, _, X, *_ = _select(method, {"tree_fraction": 0.1})
    second, *_ = _select(method, {"tree_fraction": 0.1})
    assert first.features and set(first.features) <= set(X.columns)
    assert first.features == second.features
