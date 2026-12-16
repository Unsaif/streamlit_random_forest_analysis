"""Derive Madelon's 20 relevant features from the data (``relevant_features`` in the benchmark).

The NIPS 2003 challenge never published which Madelon features are real. Its design report does
document the construction: 5 informative features, 15 linear combinations of them and 480 random
probes drawn independently of everything else. A relevant feature is therefore strongly
correlated with another feature, and a probe with none. The script computes each feature's
largest absolute Pearson correlation with another feature, splits the features at the widest gap
in that statistic, and checks that the group above it has 20 members of rank 5.

Usage, from the repository root (reads the table prepared by ``benchmarks/run_benchmark.py``)::

    python scripts/derive_madelon_relevant.py

Exits with status 1 when the result differs from the list in ``benchmarks/config.yaml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def relevant_by_correlation(X: pd.DataFrame) -> tuple[list[str], float, float]:
    """Features above the widest gap in maximum |r|, and the two values that border the gap."""
    corr = np.abs(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))
    np.fill_diagonal(corr, 0.0)
    strongest = pd.Series(corr.max(axis=0), index=X.columns).sort_values(ascending=False)
    n = int(np.argmax(-np.diff(strongest.to_numpy()))) + 1
    chosen = set(strongest.index[:n])
    return (
        [c for c in X.columns if c in chosen],
        float(strongest.iloc[n - 1]),
        float(strongest.iloc[n]),
    )


def singular_values(X: pd.DataFrame) -> np.ndarray:
    """Singular values of the standardised columns; a sharp drop after k means rank k."""
    Z = X.to_numpy(dtype=float)
    return np.linalg.svd((Z - Z.mean(axis=0)) / Z.std(axis=0), compute_uv=False)


def main(argv: list[str] | None = None) -> int:
    from benchmarks.datasets import load_prepared

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--table", type=Path, default=ROOT / "benchmarks/data/prepared/madelon.parquet"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/config.yaml")
    args = parser.parse_args(argv)
    X, _ = load_prepared(args.table)
    features, lowest_relevant, highest_probe = relevant_by_correlation(X)
    values = singular_values(X[features])
    print(f"{len(features)} relevant features: {', '.join(features)}")
    print(f"max |r|: relevant >= {lowest_relevant:.3f}, all others <= {highest_probe:.3f}")
    print("singular values:", " ".join(f"{v:.1f}" for v in values[:7]))
    listed = yaml.safe_load(args.config.read_text())["datasets"]["madelon"]["relevant_features"]
    same = set(features) == set(listed)
    print("matches benchmarks/config.yaml" if same else "DIFFERS from benchmarks/config.yaml")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
