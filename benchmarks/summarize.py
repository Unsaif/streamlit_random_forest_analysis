"""Turn benchmark run files into the tables and figures of the paper (PUBLICATION_PLAN.md §6.4–6.5).

    python benchmarks/summarize.py --config benchmarks/config.yaml

Writes under ``<output_dir>/summary/``: ``per_run.csv`` (one row per dataset x method x seed),
``summary.csv`` (mean ± SD per dataset x method), ``stability.csv`` (mean pairwise Jaccard of the
selected sets across seeds), ``paired.csv`` (FastForest minus every other method, seed by seed),
``bound.csv`` (FastForest runs that met the validation bound), ``recovery_summary.csv``,
``datasets.csv`` (table T1), ``scalability.csv`` (table T3), ``env.json`` and the
figures F3 (reduction vs test accuracy) and F4 (stability).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import binomtest, rankdata

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_benchmark import load_config  # noqa: E402

METHOD_LABELS = {
    "fastforest_mdi": "FastForest (MDI)",
    "fastforest_perm": "FastForest (permutation)",
    "fastforest_best": "FastForest (relevant-feature search)",
    "boruta": "Boruta",
    "boruta_tv": "Boruta (training + validation rows)",
    "boruta_sqrt": "Boruta (square-root features per node)",
    "rfecv": "RFECV",
    "perm_threshold": "Permutation > 0",
    "l1_logistic": "L1 logistic",
    "varselrf": "varSelRF",
    "vsurf": "VSURF",
    "vsurf_ranger": "VSURF (ranger engine)",
    "varselrf_tv": "varSelRF (training + validation rows)",
    "vsurf_tv": "VSURF (training + validation rows)",
    "varselrf_light": "varSelRF (one tenth of the trees)",
    "vsurf_light": "VSURF (one tenth of the trees)",
    "vita": "Vita",
    "rrf": "RRF",
    "full": "No selection",
    "random": "Random subset",
}
METHOD_ORDER = list(METHOD_LABELS)


def environment(cfg: dict) -> dict:
    import scipy
    import sklearn

    import fastforest

    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / 1e9
    except ImportError:  # pragma: no cover
        ram_gb = None
    try:
        import boruta

        boruta_version = getattr(boruta, "__version__", "installed")
    except ImportError:  # pragma: no cover
        boruta_version = None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python " + " ".join(sys.argv),
        "config_path": cfg["_config_path"],
        "config_hash": cfg["_config_hash"],
        "seeds": cfg["seeds"],
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "chip": chip,
            "cpu_count": os.cpu_count(),
            "ram_gb": ram_gb,
        },
        "versions": {
            "python": platform.python_version(),
            "fastforest": fastforest.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "boruta": boruta_version,
        },
    }


def collect_runs(output_dir: Path, *, scalability: bool = False) -> list[dict]:
    sub = "runs_scalability" if scalability else "runs"
    paths = sorted((output_dir / sub).glob("*/*/seed*.json"))
    # seed<k>.r.json is what the R baselines wrote on the way, not a result
    return [json.loads(p.read_text()) for p in paths if not p.name.endswith(".r.json")]


def per_run_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = {
            "dataset": r["dataset"],
            "method": r["method"],
            "seed": r["seed"],
            "status": r.get("status"),
            "machine": r.get("machine"),
            "n_rows": r.get("n_rows"),
            "n_features_total": r.get("n_features_total"),
            "n_classes": r.get("n_classes"),
            "n_features": r.get("n_features"),
            "reduction": r.get("reduction"),
            "select_seconds": r.get("select_seconds"),
            "eval_seconds": r.get("eval_seconds"),
            "peak_rss_mb": r.get("peak_rss_mb"),
        }
        for split in ("test", "val"):
            for k, v in (r.get(f"metrics_{split}") or {}).items():
                row[f"{split}_{k}"] = v
        extra = r.get("extra") or {}
        for key in (
            "q_final",
            "bound_satisfied",
            "n_important",
            "n_tentative",
            "n_convergence_warnings",
            "final_bound_satisfied",
        ):
            if key in extra:
                row[key] = extra[key]
        if "r_seconds" in extra:  # leave out the hand-over of the table to R and package loading
            row["select_seconds"] = extra["r_seconds"]
            row["select_seconds_from"] = "R selection call"
        for key in ("interpretation_set", "p0_set"):  # secondary sets of VSURF and Vita
            if f"{key}_metrics_test" in extra:
                row[f"{key}_n_features"] = len(extra[key])
                row[f"{key}_test_accuracy"] = extra[f"{key}_metrics_test"]["accuracy"]
                row[f"{key}_test_macro_f1"] = extra[f"{key}_metrics_test"]["macro_f1"]
        rows.append(row)
    # perm_threshold reuses the forest and permutation importances computed by fastforest_perm
    # (stages S2 + S3, identical by construction), so its own wall-clock time is ~0 s; charge it
    # the time of that shared computation instead.
    shared = {
        (r["dataset"], r["seed"]): sum(
            (r.get("extra") or {}).get("timings", {}).get(k, 0.0)
            for k in ("full_model", "importance")
        )
        for r in runs
        if r["method"] == "fastforest_perm" and r.get("status") == "ok"
    }
    for row, r in zip(rows, runs, strict=True):
        if r["method"] == "perm_threshold" and (r.get("extra") or {}).get("from_cache"):
            key = (r["dataset"], r["seed"])
            if key in shared:
                row["select_seconds"] = shared[key]
                row["select_seconds_from"] = "fastforest_perm S2+S3"
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["method"] = pd.Categorical(
            frame["method"], METHOD_ORDER + sorted(set(frame["method"]) - set(METHOD_ORDER))
        )
        frame = frame.sort_values(["dataset", "method", "seed"]).reset_index(drop=True)
    return frame


def mean_sd(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    groups = frame.groupby(["dataset", "method"], observed=True)
    out = groups.size().rename("n_runs").to_frame()
    for col in columns:
        if col in frame:
            out[f"{col}_mean"] = groups[col].mean()
            out[f"{col}_sd"] = groups[col].std(ddof=1)
    return out.reset_index()


def signed_rank_p(differences) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value.

    Zero differences are dropped and ties get their average rank; the null distribution is
    enumerated over all sign patterns, so it is exact with ties too. With n non-zero differences
    the smallest attainable value is ``2 / 2**n`` (0.0625 at n = 5).
    """
    d = np.asarray(differences, dtype=float)
    d = np.round(d[~np.isnan(d)], 12)  # equal differences of fractions must tie
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    ranks = rankdata(np.abs(d))
    signs = np.array(list(itertools.product((0, 1), repeat=len(d))))
    null = signs @ ranks
    centre = ranks.sum() / 2
    observed = abs(ranks[d > 0].sum() - centre)
    return float(np.mean(np.abs(null - centre) >= observed - 1e-9))


# Fewer shared seeds than this are described, not tested (VSURF and varSelRF have three).
MIN_SEEDS_TO_TEST = 5


def is_variant(method: str) -> bool:
    """Whether ``method`` is a variant of a compared method (Holm-adjusted as its own family)."""
    return method == "vsurf_ranger" or method.endswith(("_tv", "_sqrt", "_light"))


def paired_table(
    per_run: pd.DataFrame,
    reference: str = "fastforest_mdi",
    metrics: tuple[str, ...] = ("test_accuracy", "test_macro_f1"),
) -> pd.DataFrame:
    """``reference`` minus every other method on the same seeds (same splits), per dataset.

    Positive differences favour the reference. Rows need at least two shared seeds, p-values at
    least ``MIN_SEEDS_TO_TEST``. The splits of different seeds overlap, so the differences are not
    independent and the p-values are descriptive. ``p_wilcoxon_holm`` is adjusted over the tested
    methods of one dataset and metric.
    """
    ok = per_run[per_run["status"] == "ok"]
    rows = []
    for dataset, table in ok.groupby("dataset", observed=True):
        for metric in metrics:
            wide = table.pivot(index="seed", columns="method", values=metric)
            if reference not in wide:
                continue
            block = []
            for method in [m for m in wide.columns if m != reference]:
                diff = (wide[reference] - wide[method]).dropna()
                if len(diff) < 2:
                    continue
                wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
                tested = len(diff) >= MIN_SEEDS_TO_TEST
                sign_p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
                block.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "method": method,
                        "n": len(diff),
                        "diff_mean": diff.mean(),
                        "diff_sd": diff.std(ddof=1),
                        "n_reference_better": wins,
                        "n_equal": len(diff) - wins - losses,
                        "n_reference_worse": losses,
                        "p_wilcoxon": signed_rank_p(diff) if tested else np.nan,
                        "p_sign": sign_p if tested else np.nan,
                        "p_wilcoxon_holm": np.nan,
                    }
                )
            # The variants of the revision (other rows, other trees, other mtry) form a family of
            # their own, so adding them does not change the adjustment of the main comparison.
            for variant in (False, True):
                tests = [
                    i
                    for i, row in enumerate(block)
                    if row["n"] >= MIN_SEEDS_TO_TEST and is_variant(row["method"]) == variant
                ]
                order = sorted(tests, key=lambda i: block[i]["p_wilcoxon"])
                running = 0.0
                for rank, i in enumerate(order):
                    running = max(running, (len(order) - rank) * block[i]["p_wilcoxon"])
                    block[i]["p_wilcoxon_holm"] = min(1.0, running)
            rows.extend(block)
    return pd.DataFrame(rows)


def bound_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """FastForest runs whose search, and whose final model, met the validation bound."""
    if "final_bound_satisfied" not in per_run:
        return pd.DataFrame()
    ff = per_run[
        per_run["method"].isin(["fastforest_mdi", "fastforest_perm"]) & (per_run["status"] == "ok")
    ]
    flags = ff.assign(
        n_runs=1,
        n_search_met=ff["bound_satisfied"].astype(bool).astype(int),
        n_final_met=ff["final_bound_satisfied"].astype(bool).astype(int),
    )
    columns = ["n_runs", "n_search_met", "n_final_met"]
    per_dataset = flags.groupby(["method", "dataset"], observed=True)[columns].sum().reset_index()
    total = flags.groupby("method", observed=True)[columns].sum().reset_index()
    return pd.concat([per_dataset, total.assign(dataset="all")], ignore_index=True)


def stability_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    sets: dict[tuple[str, str], list[set[str]]] = {}
    for r in runs:
        if r.get("status") == "ok" and r.get("features") is not None:
            sets.setdefault((r["dataset"], r["method"]), []).append(set(r["features"]))
    for (dataset, method), selected in sets.items():
        pairs = list(itertools.combinations(selected, 2))
        jaccard = [(len(a & b) / len(a | b)) if (a | b) else 1.0 for a, b in pairs]
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "n_runs": len(selected),
                "jaccard_mean": float(np.mean(jaccard)) if jaccard else np.nan,
                "jaccard_sd": float(np.std(jaccard, ddof=1)) if len(jaccard) > 1 else np.nan,
                "n_features_union": len(set().union(*selected)),
                "n_features_core": len(set.intersection(*selected)),
            }
        )
    return pd.DataFrame(rows)


def recovery_table(runs: list[dict], cfg: dict) -> pd.DataFrame:
    """Relevant-feature recovery per run for datasets whose config lists ``relevant_features``.

    precision = relevant selected / selected; recall = relevant selected / relevant.
    """
    rows = []
    for r in runs:
        dcfg = cfg["datasets"].get(r["dataset"]) or {}
        relevant = {str(f) for f in dcfg.get("relevant_features") or []}
        if not relevant or r.get("status") != "ok" or r.get("features") is None:
            continue
        selected = {str(f) for f in r["features"]}
        hit = len(selected & relevant)
        rows.append(
            {
                "dataset": r["dataset"],
                "method": r["method"],
                "seed": r["seed"],
                "n_selected": len(selected),
                "n_relevant": len(relevant),
                "n_relevant_selected": hit,
                "precision": hit / len(selected) if selected else np.nan,
                "recall": hit / len(relevant),
            }
        )
    return pd.DataFrame(rows)


def figure_recovery(recovery: pd.DataFrame, cfg: dict | None = None) -> Figure:
    """Precision and recall of relevant-feature recovery per method (mean ± SD over seeds)."""
    datasets = _dataset_order(recovery["dataset"], cfg)
    methods = [m for m in METHOD_ORDER if m in set(recovery["method"])]
    fig = Figure(figsize=(1.1 * len(methods) + 2.5, 3.4 * len(datasets)))
    axes = fig.subplots(len(datasets), 1, squeeze=False)[:, 0]
    x = np.arange(len(methods))
    for ax, dataset in zip(axes, datasets, strict=True):
        sub = recovery[recovery["dataset"] == dataset].groupby("method", observed=True)
        for k, (metric, colour) in enumerate((("precision", "#4C72B0"), ("recall", "#DD8452"))):
            mean = sub[metric].mean().reindex(methods)
            sd = sub[metric].std(ddof=1).reindex(methods)
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.38, yerr=sd, capsize=2, label=metric, color=colour)
        n_rel = int(recovery.loc[recovery["dataset"] == dataset, "n_relevant"].iloc[0])
        ax.set_title(f"{_dataset_label(dataset, cfg)}: recovery of the {n_rel} relevant features")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def datasets_table(cfg: dict, prepared_dir: Path) -> pd.DataFrame:
    rows = []
    for name in cfg["datasets"]:
        meta_path = prepared_dir / f"{name}.json"
        if not meta_path.exists():
            continue
        m = json.loads(meta_path.read_text())
        rows.append(
            {
                "dataset": name,
                "name": m["name"],
                "source": m["source"],
                "target": m["target"],
                "rows_full": m["n_rows_full"],
                "rows_comparison": m["n_rows_comparison"],
                "features": m["n_features"],
                "classes_full": m["n_classes_full"],
                "classes_comparison": m["n_classes_comparison"],
                "feature_type": m["feature_type"],
                "subsampled": m["subsampled"],
            }
        )
    return pd.DataFrame(rows)


def scalability_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        extra = r.get("extra") or {}
        rows.append(
            {
                "dataset": r["dataset"],
                "method": r["method"],
                "seed": r["seed"],
                "status": r.get("status"),
                "rows": r.get("n_rows"),
                "features": r.get("n_features_total"),
                "classes": r.get("n_classes"),
                "features_final": r.get("n_features"),
                "reduction": r.get("reduction"),
                "select_seconds": r.get("select_seconds"),
                "peak_rss_mb": r.get("peak_rss_mb"),
                "load_1min_start": (r.get("load_avg_start") or [None])[0],
                "load_1min_end": (r.get("load_avg_end") or [None])[0],
                "test_accuracy": (r.get("metrics_test") or {}).get("accuracy"),
                "test_macro_f1": (r.get("metrics_test") or {}).get("macro_f1"),
                **{f"t_{k}": v for k, v in (extra.get("timings") or {}).items()},
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ figures
def _dataset_order(present, cfg: dict | None) -> list[str]:
    """Datasets in config order (falls back to first appearance)."""
    present = list(dict.fromkeys(present))
    if cfg:
        ordered = [d for d in cfg["datasets"] if d in present]
        # multi-seed tables first (config order within each group), single-seed tables after
        n_seeds = {d: len(cfg["datasets"][d].get("seeds", cfg["seeds"])) for d in ordered}
        ordered.sort(key=lambda d: -n_seeds[d])
        return ordered + [d for d in present if d not in ordered]
    return present


def _dataset_label(name: str, cfg: dict | None) -> str:
    if cfg and name in cfg["datasets"]:
        return cfg["datasets"][name].get("name", name)
    return name


def figure_reduction_vs_accuracy(per_run: pd.DataFrame, cfg: dict | None = None) -> Figure:
    from matplotlib.ticker import LogLocator, NullFormatter

    ok = per_run[per_run["status"] == "ok"]
    datasets = _dataset_order(ok["dataset"], cfg)
    ncols = min(3, max(1, len(datasets)))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig = Figure(figsize=(4.2 * ncols, 3.6 * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    shapes = "o s ^ v D P < p d h > X * 8 1 2 3 4 + x".split()
    markers = dict(zip(METHOD_ORDER, shapes, strict=True))
    for i, dataset in enumerate(datasets):
        ax = axes[i // ncols][i % ncols]
        sub = ok[ok["dataset"] == dataset]
        for method, grp in sub.groupby("method", observed=True):
            acc = 100 * grp["test_accuracy"]
            ax.errorbar(
                grp["n_features"].mean(),
                acc.mean(),
                xerr=grp["n_features"].std(ddof=1) if len(grp) > 1 else None,
                yerr=acc.std(ddof=1) if len(grp) > 1 else None,
                fmt=markers.get(str(method), "o"),
                capsize=2,
                label=METHOD_LABELS.get(str(method), str(method)),
            )
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("features retained (log scale)")
        ax.set_ylabel("test accuracy (%)")
        n_seeds = sub["seed"].nunique()
        ax.set_title(
            f"{_dataset_label(dataset, cfg)}\n({n_seeds} seed{'s' if n_seeds > 1 else ''})",
            fontsize=9,
        )
        ax.grid(alpha=0.3)
    for j in range(len(datasets), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def figure_stability(stability: pd.DataFrame, cfg: dict | None = None) -> Figure:
    stability = stability[stability["n_runs"] > 1]
    datasets = _dataset_order(stability["dataset"], cfg)
    # "no selection" is 1 by definition; leave it out
    methods = [m for m in METHOD_ORDER if m in set(stability["method"]) and m != "full"]
    fig = Figure(figsize=(1.6 * len(datasets) + 4, 3.8))
    ax = fig.add_subplot(111)
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(datasets))
    for k, method in enumerate(methods):
        sub = stability[stability["method"] == method].set_index("dataset").reindex(datasets)
        ax.bar(
            x + (k - len(methods) / 2 + 0.5) * width,
            sub["jaccard_mean"],
            width,
            yerr=sub["jaccard_sd"],
            capsize=2,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [_dataset_label(d, cfg) for d in datasets], rotation=30, ha="right", fontsize=8
    )
    ax.set_ylabel("mean pairwise Jaccard")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks" / "config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    output_dir = ROOT / cfg["output_dir"]
    prepared_dir = ROOT / cfg["prepared_dir"]
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    runs = collect_runs(output_dir)
    per_run = per_run_table(runs)
    per_run.to_csv(summary_dir / "per_run.csv", index=False)
    if not per_run.empty:
        ok = per_run[per_run["status"] == "ok"]
        summary = mean_sd(
            ok,
            [
                "n_features",
                "reduction",
                "test_accuracy",
                "test_macro_f1",
                "test_macro_precision",
                "test_macro_recall",
                "select_seconds",
                "peak_rss_mb",
            ],
        )
        failures = (
            per_run[per_run["status"] != "ok"].groupby(["dataset", "method"], observed=True).size()
        )
        summary["n_failed"] = [
            failures.get((d, m), 0)
            for d, m in zip(summary["dataset"], summary["method"], strict=True)
        ]
        summary.to_csv(summary_dir / "summary.csv", index=False)
        stability = stability_table(runs)
        stability.to_csv(summary_dir / "stability.csv", index=False)
        recovery = recovery_table(runs, cfg)
        if not recovery.empty:
            recovery.to_csv(summary_dir / "recovery.csv", index=False)
            figure_recovery(recovery, cfg).savefig(
                summary_dir / "fig_recovery.png", dpi=200, bbox_inches="tight"
            )
            recovery.groupby(["dataset", "method"], observed=True)[
                ["n_selected", "precision", "recall"]
            ].agg(["count", "mean", "std"]).pipe(
                lambda t: t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1)
            ).reset_index().to_csv(summary_dir / "recovery_summary.csv", index=False)
        paired_table(per_run).to_csv(summary_dir / "paired.csv", index=False)
        bound_table(per_run).to_csv(summary_dir / "bound.csv", index=False)
        fig = figure_reduction_vs_accuracy(ok, cfg)
        fig.savefig(summary_dir / "fig_reduction_vs_accuracy.png", dpi=200, bbox_inches="tight")
        fig.savefig(summary_dir / "fig_reduction_vs_accuracy.pdf", bbox_inches="tight")
        if not stability[stability["n_runs"] > 1].empty:
            figure_stability(stability, cfg).savefig(
                summary_dir / "fig_stability.png", dpi=200, bbox_inches="tight"
            )
    datasets_table(cfg, prepared_dir).to_csv(summary_dir / "datasets.csv", index=False)
    scal = collect_runs(output_dir, scalability=True)
    if scal:
        scalability_table(scal).to_csv(summary_dir / "scalability.csv", index=False)
    (output_dir / "env.json").write_text(json.dumps(environment(cfg), indent=2))
    print(f"{len(runs)} comparison runs, {len(scal)} scalability runs -> {summary_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
