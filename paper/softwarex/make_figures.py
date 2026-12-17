#!/usr/bin/env python3
"""Paper figures for the FastForest SoftwareX manuscript, from ``results/summary/``.

Usage: python paper/softwarex/make_figures.py <results/summary dir> <output dir>

Reads per_run.csv, stability.csv, recovery.csv and, when present, sweep_per_run.csv. Writes fig2,
fig3, fig4, figS1, fig_overview and fig_bound_sweep as PDF and PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter

INK, MUTED = "#0b0b0b", "#52514e"

# Fixed assignment, never cycled. Twelve methods are more than colour can tell apart, so every
# method has its own marker shape; R packages are hollow, controls are grey.
METHODS = [  # key, label, colour, marker, hollow
    ("fastforest_mdi", "FastForest (MDI)", "#2a78d6", "o", False),
    ("fastforest_perm", "FastForest (permutation)", "#eb6834", "s", False),
    ("boruta", "Boruta", "#1baf7a", "^", False),
    ("rfecv", "RFECV", "#eda100", "v", False),
    ("perm_threshold", "Permutation > 0", "#e87ba4", "D", False),
    ("l1_logistic", "L1 logistic", "#008300", "P", False),
    ("varselrf", "varSelRF", "#6250d6", "<", True),
    ("vsurf", "VSURF", "#e34948", "p", True),
    ("vsurf_ranger", "VSURF (ranger engine)", "#e87ba4", "d", True),
    ("vita", "Vita", "#008300", "h", True),
    ("rrf", "RRF", "#2a78d6", ">", True),
    ("full", "No selection", "#52514e", "X", False),
    ("random", "Random subset", "#8a8984", "*", False),
]
LABEL = {m[0]: m[1] for m in METHODS}
CONTROLS = ("full", "random")

MAIN = [
    ("body_site", "Body site (reaction abundance)"),
    ("rp_combined_phylum", "APOLLO combined, phylum"),
    ("rp_combined_order", "APOLLO combined, order"),
    ("rp_combined_genus", "APOLLO combined, genus"),
    ("madelon", "Madelon"),
    ("gisette", "Gisette"),
    ("gemler_breast", "GEMLeR breast vs rest"),
]
HALVES = [
    ("rp_150k_phylum", "Sequenced genomes, phylum"),
    ("rp_150k_order", "Sequenced genomes, order"),
    ("rp_150k_genus", "Sequenced genomes, genus"),
    ("rp_90k_phylum", "Gut MAGs, phylum"),
    ("rp_90k_order", "Gut MAGs, order"),
    ("rp_90k_genus", "Gut MAGs, genus"),
]
SHORT = {
    "body_site": "Body site",
    "rp_combined_phylum": "APOLLO phylum",
    "rp_combined_order": "APOLLO order",
    "rp_combined_genus": "APOLLO genus",
    "madelon": "Madelon",
    "gisette": "Gisette",
    "gemler_breast": "GEMLeR",
}
# Panels whose accuracy axis leaves out methods that would flatten every other one; those are
# drawn at the lower edge with their value.
Y_MIN = {"body_site": 95.4}

STYLE = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
    "grid.linewidth": 0.5, "axes.edgecolor": "#9a9a97", "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 200,
}  # fmt: skip


def marker_style(colour: str, marker: str, hollow: bool) -> dict:
    return {
        "marker": marker, "color": colour, "ms": 9 if marker == "*" else 6, "linestyle": "",
        "mfc": "white" if hollow else colour, "mec": colour if hollow else "white",
        "mew": 1.3 if hollow else 0.6,
    }  # fmt: skip


def legend_handles(present) -> list:
    return [
        plt.Line2D([], [], label=label, **marker_style(colour, marker, hollow))
        for key, label, colour, marker, hollow in METHODS
        if key in present
    ]


def log_axis(ax, lo: float, hi: float) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    if hi / lo < 30:  # narrow range: a few readable ticks instead of 2x10^3-style minor labels
        steps = [m * 10**e for e in range(5) for m in (1, 2, 5)]
        ax.xaxis.set_major_locator(FixedLocator([t for t in steps if lo / 1.5 <= t <= hi * 1.5]))
        formatter = ScalarFormatter()
        formatter.set_scientific(False)
        ax.xaxis.set_major_formatter(formatter)


def never_finished(per: pd.DataFrame, dataset: str) -> list[str]:
    """Methods that were run on a table and produced no result, in method order."""
    d = per[per.dataset == dataset]
    bad = set(d[d.status != "ok"].method) - set(d[d.status == "ok"].method)
    return [m[0] for m in METHODS if m[0] in bad]


def accuracy_panel(ax, per, dataset, title, show_err=True) -> None:
    ok = per[(per.status == "ok") & (per.dataset == dataset)]
    stats = ok.groupby("method").agg(
        n=("seed", "nunique"), feat=("n_features", "mean"), feat_sd=("n_features", "std"),
        acc=("test_accuracy", "mean"), acc_sd=("test_accuracy", "std"),
    )  # fmt: skip
    stats[["acc", "acc_sd"]] *= 100
    y_min, off_scale = Y_MIN.get(dataset), []
    for key, label, colour, marker, hollow in METHODS:
        if key not in stats.index:
            continue
        r = stats.loc[key]
        style = marker_style(colour, marker, hollow)
        if y_min is not None and r.acc < y_min:
            off_scale.append(f"{label} {r.acc:.1f} ± {r.acc_sd:.1f}")
            ax.plot(r.feat, 0.03, transform=ax.get_xaxis_transform(), clip_on=False, zorder=4,
                    **style)  # fmt: skip
            continue
        err = show_err and r.n > 1
        ax.errorbar(r.feat, r.acc, xerr=r.feat_sd if err else None, yerr=r.acc_sd if err else None,
                    elinewidth=0.8, capsize=2, zorder=4 if key == "fastforest_mdi" else 3,
                    **style)  # fmt: skip
    if y_min is not None:
        ax.set_ylim(bottom=y_min)
    notes = [f"off scale: {text}" for text in off_scale]
    unfinished = never_finished(per, dataset)
    if unfinished:
        notes.append("stopped at the time limit: " + ", ".join(LABEL[m] for m in unfinished))
    log_axis(ax, stats.feat.min(), stats.feat.max())
    n = stats.n
    seeds = f"{n.max()} seed{'s' if n.max() > 1 else ''}"
    ax.set_title(f"{title} ({seeds})")
    ax.set_xlabel("features kept (log scale)" + "".join(f"\n{note}" for note in notes))
    ax.set_ylabel("test accuracy (%)")


def accuracy_figure(per, tables, shape, size, show_err=True):
    fig, axes = plt.subplots(*shape, figsize=size)
    present = set(per[per.dataset.isin([d for d, _ in tables]) & (per.status == "ok")].method)
    for ax, (dataset, title) in zip(axes.flat, tables, strict=False):
        accuracy_panel(ax, per, dataset, title, show_err)
    handles = legend_handles(present)
    if axes.size > len(tables):  # the spare panel holds the legend
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles=handles, loc="center", frameon=False, title="Method")
        fig.tight_layout(w_pad=1.2, h_pad=1.6)
    else:  # below the panels, where it covers no data
        fig.tight_layout(w_pad=1.2, h_pad=1.6, rect=(0, 0.1, 1, 1))
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    return fig


def method_rows(ax, methods) -> None:
    ax.set_yticks(range(len(methods)), [LABEL[m] for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="y", length=0)


def dots(ax, row: int, mean: float, sd: float, highlight: bool) -> None:
    colour = "#2a78d6" if highlight else MUTED
    if np.isfinite(sd):  # the interval is cut at the ends of the [0, 1] scale
        ax.plot([max(0, mean - sd), min(1, mean + sd)], [row, row], color=colour, lw=1.2, zorder=2)
    ax.plot(mean, row, "o", color=colour, ms=6, mec="white", mew=0.6, zorder=3)


def stability_figure(st, per):
    st = st[st.n_runs > 1].set_index(["dataset", "method"])
    present = set(st.index.get_level_values("method"))
    methods = [m[0] for m in METHODS if m[0] in present and m[0] not in CONTROLS]
    fig, axes = plt.subplots(1, len(MAIN), figsize=(11, 3.2), sharey=True)
    for ax, (dataset, _) in zip(axes, MAIN, strict=True):
        unfinished = never_finished(per, dataset)
        for row, method in enumerate(methods):
            if (dataset, method) in st.index:
                r = st.loc[(dataset, method)]
                dots(ax, row, r.jaccard_mean, r.jaccard_sd, method.startswith("fastforest"))
            else:
                note = "time limit" if method in unfinished else "1 seed"
                ran = ((per.dataset == dataset) & (per.method == method)).any()
                ax.text(0.5, row, note if ran else "not run", ha="center", va="center",
                        fontsize=6.5, color=MUTED)  # fmt: skip
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_title(SHORT[dataset])
        method_rows(ax, methods)
    fig.supxlabel("mean pairwise Jaccard index of the selected sets across seeds (± SD)", size=8)
    fig.tight_layout(w_pad=0.8)
    return fig


def recovery_figure(rec):
    rec = rec[rec.dataset == "madelon"]
    g = rec.groupby("method")[["precision", "recall", "n_selected"]].agg(["mean", "std"])
    methods = [m[0] for m in METHODS if m[0] in g.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    titles = {
        "precision": "Precision: share of the kept\nfeatures that are relevant",
        "recall": "Recall: share of the 20\nrelevant features kept",
    }
    for ax, metric in zip(axes, titles, strict=True):
        for row, method in enumerate(methods):
            r = g.loc[method]
            dots(ax, row, r[(metric, "mean")], r[(metric, "std")], method.startswith("fastforest"))
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(titles[metric])
        method_rows(ax, methods)
    for row, method in enumerate(methods):
        axes[1].text(1.08, row, f"{g.loc[method, ('n_selected', 'mean')]:.0f}", va="center",
                     fontsize=7.5, color=INK)  # fmt: skip
    axes[1].text(1.08, -0.75, "kept", va="bottom", fontsize=7.5, color=MUTED)
    fig.tight_layout(w_pad=1.5)
    return fig


def sweep_figure(sweep):
    sweep = sweep[sweep.status == "ok"]
    tables = [(d, SHORT[d]) for d, _ in MAIN if d in set(sweep.dataset)]
    bounds = sorted(sweep.bound.unique())
    x = np.arange(len(bounds))
    fig, axes = plt.subplots(2, len(tables), figsize=(1.85 * len(tables), 4.2), sharex=True)
    for column, (dataset, title) in enumerate(tables):
        d = sweep[sweep.dataset == dataset].groupby("bound")
        for ax, metric, scale in zip(
            axes[:, column], ("n_features", "test_accuracy"), (1, 100), strict=True
        ):
            mean = scale * d[metric].mean().reindex(bounds)
            sd = scale * d[metric].std().reindex(bounds)
            low = (mean - sd).clip(lower=1) if metric == "n_features" else mean - sd
            ax.fill_between(x, low, mean + sd, color="#2a78d6", alpha=0.18, lw=0)
            ax.plot(x, mean, color="#2a78d6", lw=1.6, marker="o", ms=4, mec="white", mew=0.5)
            ax.axvline(bounds.index(0.0005), color=MUTED, lw=0.8, ls=":")
        full = 100 * d["full_test_accuracy"].mean().mean()
        axes[1, column].axhline(full, color=MUTED, lw=0.9, ls="--")
        axes[0, column].set_yscale("log")
        axes[0, column].yaxis.set_minor_formatter(NullFormatter())
        axes[0, column].set_title(
            f"{title} ({sweep[sweep.dataset == dataset].seed.nunique()} seeds)"
        )
        axes[1, column].set_xticks(x, [f"{100 * b:g}" for b in bounds], rotation=60)
    axes[0, 0].set_ylabel("features kept (log scale)")
    axes[1, 0].set_ylabel("test accuracy (%)")
    fig.supxlabel(
        "bound, the allowed drop in validation accuracy in percentage points "
        "(dotted line = default, dashed line = all features)", size=8,
    )  # fmt: skip
    fig.tight_layout(w_pad=0.6)
    return fig


def overview_figure(per):
    """Every method against FastForest on the same splits, in size, accuracy and time.

    One dot is the median over the shared seeds of one table. All three axes point the same way,
    right of the centre line is in favour of FastForest.
    """
    methods = ["vsurf", "varselrf", "rrf", "boruta", "vita", "rfecv", "l1_logistic"]
    per = per[per.dataset.isin([d for d, _ in MAIN])]
    ok = per[per.status == "ok"]
    ours = ok[ok.method == "fastforest_mdi"]
    pair = ok.merge(ours, on=["dataset", "seed"], suffixes=("", "_ff"))
    pair["size"] = pair.n_features / pair.n_features_ff
    pair["time"] = pair.select_seconds / pair.select_seconds_ff
    pair["accuracy"] = 100 * (pair.test_accuracy_ff - pair.test_accuracy)
    points = pair.groupby(["method", "dataset"])[["size", "accuracy", "time"]].median()

    panels = [  # column, title, axis limits, ticks, tick labels
        ("size", "Features kept\nrelative to FastForest", (0.08, 1200),
         [0.1, 1, 10, 100, 1000], ["0.1×", "same", "10×", "100×", "1,000×"]),
        ("accuracy", "Test accuracy of FastForest\nminus the method (points)", (-3, 5),
         [-2, 0, 2, 4], ["−2", "same", "+2", "+4"]),
        ("time", "Selection time\nrelative to FastForest", (0.08, 1200),
         [0.1, 1, 10, 100, 1000], ["0.1×", "same", "10×", "100×", "1,000×"]),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.4), sharey=True)
    for ax, (column, title, limits, ticks, labels) in zip(axes, panels, strict=True):
        centre = 0 if column == "accuracy" else 1
        if column != "accuracy":
            ax.set_xscale("log")
        ax.axvspan(centre, limits[1], color="#2a78d6", alpha=0.07, lw=0)
        ax.axvline(centre, color="#2a78d6", lw=1.2)
        for row, method in enumerate(methods):
            values = np.sort(points.loc[method, column].to_numpy())
            for value in values[values <= limits[1]]:
                ax.plot(value, row, "o", color=MUTED, ms=5.5, alpha=0.6, mec="white", mew=0.5)
            for value in values[values > limits[1]]:
                ax.annotate(f"+{value:.0f}", (limits[1], row), xytext=(-2, 0), ha="right",
                            va="center", textcoords="offset points", fontsize=7)  # fmt: skip
            ax.plot([np.median(values)] * 2, [row - 0.3, row + 0.3], color=INK, lw=1.8)
            if column == "time":
                stopped = per[(per.method == method) & (per.status == "timeout")].dataset.unique()
                for dataset in stopped:
                    least = 7200 / ours[ours.dataset == dataset].select_seconds.median()
                    ax.plot(least, row, ">", ms=6, mfc="white", mec=MUTED, mew=1.2, zorder=4)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks, labels)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(title)
        method_rows(ax, methods)
        ax.text(0.99, -0.15, "FastForest better →", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color="#1f5fae")  # fmt: skip
    fig.tight_layout(w_pad=1.0)
    return fig


def main(argv: list[str]) -> int:
    source, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    per = pd.read_csv(source / "per_run.csv")
    figures = {
        "fig2_reduction_vs_accuracy": accuracy_figure(per, MAIN, (2, 4), (11, 6)),
        "fig3_stability": stability_figure(pd.read_csv(source / "stability.csv"), per),
        "fig4_madelon_recovery": recovery_figure(pd.read_csv(source / "recovery.csv")),
        "figS1_half_tables": accuracy_figure(per, HALVES, (2, 3), (9, 6.2), show_err=False),
    }
    if "select_seconds" in per:
        figures["fig_overview"] = overview_figure(per)
    if (source / "sweep_per_run.csv").exists():
        figures["fig_bound_sweep"] = sweep_figure(pd.read_csv(source / "sweep_per_run.csv"))
    for name, fig in figures.items():
        for extension in ("pdf", "png"):
            fig.savefig(out / f"{name}.{extension}", bbox_inches="tight")
        plt.close(fig)
    print(f"{len(figures)} figures written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
