"""Selection stability over repeated runs, and the stable core of features.

A FastForest run returns a *sufficient* feature set, not a unique one: with another seed, the
split and the forests change, and correlated features replace each other. :func:`stable_core`
repeats the pipeline over several seeds and reports how often each feature was selected, the
features selected in at least a given fraction of the runs (the core) and the mean pairwise
Jaccard index of the selected sets.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fastforest.reduce import FastForest
from fastforest.result import FastForestResult

_TOLERANCE = (
    1e-9  # frequencies are fractions of small integers; avoids 0.7 * 10 = 7.000000000000001
)


def pairwise_jaccard(feature_sets: Sequence[Iterable[str]]) -> np.ndarray:
    """Jaccard index of every pair of feature sets, in ``itertools.combinations`` order.

    Two empty sets count as identical (1.0).
    """
    sets = [set(s) for s in feature_sets]
    return np.array(
        [len(a & b) / len(a | b) if a | b else 1.0 for a, b in itertools.combinations(sets, 2)],
        dtype=float,
    )


@dataclass
class StabilityResult:
    """Outcome of :func:`stable_core`.

    Attributes
    ----------
    seeds : list of int
        ``random_state`` of each run.
    feature_sets : list of list of str
        Final features of each run, in the order of ``seeds``.
    frequency : pandas.Series
        Fraction of runs that selected each feature, most frequent first. Features selected in
        no run are left out.
    threshold : float
        Selection frequency a feature needs to be in the core.
    core : list of str
        Features with ``frequency >= threshold``. May be empty.
    jaccard : numpy.ndarray
        Jaccard index of every pair of runs.
    runs : pandas.DataFrame
        One row per run: seed, number of features, stopping quantile, whether the validation
        bound held, and validation and test metrics of the final model.
    params : dict
        FastForest parameters shared by the runs.
    """

    seeds: list[int]
    feature_sets: list[list[str]]
    frequency: pd.Series
    threshold: float
    core: list[str]
    jaccard: np.ndarray
    runs: pd.DataFrame
    params: dict[str, Any]

    @property
    def jaccard_mean(self) -> float:
        """Mean pairwise Jaccard index of the selected sets."""
        return float(self.jaccard.mean())

    def to_frame(self) -> pd.DataFrame:
        """One row per selected feature: number of runs, frequency and core membership."""
        n_runs = len(self.seeds)
        return pd.DataFrame(
            {
                "feature": self.frequency.index,
                "n_selected": np.rint(self.frequency.to_numpy() * n_runs).astype(int),
                "frequency": self.frequency.to_numpy(),
                "in_core": self.frequency.index.isin(self.core),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "n_repeats": len(self.seeds),
            "seeds": self.seeds,
            "threshold": self.threshold,
            "n_core": len(self.core),
            "core": self.core,
            "n_union": len(self.frequency),
            "jaccard_mean": self.jaccard_mean,
            "jaccard_sd": float(self.jaccard.std(ddof=1)) if len(self.jaccard) > 1 else None,
            "runs": json.loads(self.runs.to_json(orient="records")),
            "params": self.params,
        }

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        """Write ``stability.csv`` (per feature) and ``stability.json``; return their paths."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"features": out / "stability.csv", "summary": out / "stability.json"}
        self.to_frame().to_csv(paths["features"], index=False)
        paths["summary"].write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return paths


def stable_core(
    X,
    y,
    *,
    n_repeats: int = 10,
    threshold: float = 1.0,
    random_state: int = 0,
    estimator: FastForest | None = None,
    completed: Sequence[FastForestResult] = (),
    callback: Callable[[dict[str, Any]], None] | None = None,
    **params: Any,
) -> StabilityResult:
    """Run FastForest over several seeds and return the features that are selected consistently.

    Run ``i`` uses ``random_state + i`` for its split, its forests and its permutations, so the
    runs differ in their rows as well as in their trees.

    Parameters
    ----------
    X, y
        As in :meth:`fastforest.FastForest.fit`; ``y`` may be a column name.
    n_repeats : int, default 10
        Number of runs (at least 2).
    threshold : float, default 1.0
        Fraction of runs, in (0, 1], that must select a feature for it to enter the core.
    random_state : int, default 0
        Seed of the first run.
    estimator : FastForest, optional
        Source of the parameters (its ``random_state`` is ignored). Give either this or
        ``**params``.
    completed : sequence of FastForestResult, optional
        Finished runs on the same data to reuse. One is used in place of a new run when its
        parameters, including the seed, are those of that run.
    callback : callable, optional
        Called after every run with ``stage="repeat"``, ``message``, ``seed`` and ``n_features``.
    **params
        Parameters of :class:`~fastforest.FastForest`.

    Returns
    -------
    StabilityResult

    Notes
    -----
    The test rows of one run are training rows of another, so no row is unseen by the core as a
    whole. The per-run test metrics describe each run's own final set; they are not an estimate
    for the core. Use rows that were kept out of every run to evaluate a model on the core.

    Examples
    --------
    >>> from fastforest import load_sample, stable_core
    >>> X, y = load_sample()
    >>> stability = stable_core(X, y, n_repeats=3, n_estimators=20)
    >>> set(stability.core) <= set(stability.feature_sets[0])
    True
    """
    if n_repeats < 2:
        raise ValueError("n_repeats must be at least 2")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if estimator is not None:
        if params:
            raise ValueError("give either estimator or FastForest parameters, not both")
        params = estimator.get_params()
    if "random_state" in params:
        params = {k: v for k, v in params.items() if k != "random_state"}

    seeds = [random_state + i for i in range(n_repeats)]
    feature_sets, rows = [], []
    for seed in seeds:
        ff = FastForest(**params, random_state=seed)
        result = next((r for r in completed if r.params == ff.get_params()), None)
        if result is None:
            result = ff.fit(X, y)
        feature_sets.append(list(result.features_final))
        row = {
            "seed": seed,
            "n_features": len(result.features_final),
            "q_final": result.q_final,
            "bound_satisfied": bool(result.final_bound_satisfied),
        }
        for split in ("val", "test"):
            row |= {f"{split}_{k}": v for k, v in result.metrics["final"][split].items()}
        rows.append(row)
        if callback is not None:
            callback(
                {
                    "stage": "repeat",
                    "message": f"Run {len(rows)} of {n_repeats} (seed {seed}): "
                    f"{row['n_features']} features",
                    "seed": seed,
                    "n_features": row["n_features"],
                }
            )

    counts: dict[str, int] = {}  # insertion order breaks ties: first run, most important first
    for features in feature_sets:
        for name in features:
            counts[name] = counts.get(name, 0) + 1
    frequency = (pd.Series(counts, dtype=float) / n_repeats).sort_values(
        ascending=False, kind="stable"
    )
    frequency.index.name, frequency.name = "feature", "frequency"
    shared = ff.get_params()
    del shared["random_state"]
    return StabilityResult(
        seeds=seeds,
        feature_sets=feature_sets,
        frequency=frequency,
        threshold=float(threshold),
        core=frequency.index[frequency.to_numpy() >= threshold - _TOLERANCE].tolist(),
        jaccard=pairwise_jaccard(feature_sets),
        runs=pd.DataFrame(rows),
        params=shared,
    )
