"""Recovery figure: relevant and noise features selected by each method, and the selection time.

Panel a shows Madelon (20 relevant features among 500, mean over ten splits), panel b the 12
constructed tables (360 relevant features in total, summed over tables). FastForest appears twice,
with the search for relevant features (``search="best"``) and with the default search.

Usage: python paper/softwarex/revision/make_fig_recovery.py [output stem]
Reads results/ (git-ignored) and writes <stem>.pdf and <stem>.png.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "paper/softwarex/figures/fig_recovery")
RED, BLUE, NOISE, GREY = "#B5301F", "#3B6EA8", "#C77B2B", "#6B6B6B"
ROWS = [
    ("fastforest_best", "FastForest, relevant-feature search"),
    ("fastforest_mdi", "FastForest, default"),
    ("boruta", "Boruta"),
    ("varselrf", "varSelRF"),
    ("vsurf", "VSURF"),
    ("vita", "Vita"),
    ("rfecv", "RFECV"),
    ("rrf", "RRF"),
    ("l1_logistic", "L1 logistic"),
]
OURS = {"fastforest_best", "fastforest_mdi"}


def madelon() -> pd.DataFrame:
    """Mean relevant and noise features and median time per method on Madelon."""
    cfg = yaml.safe_load((ROOT / "benchmarks/config.yaml").read_text())
    relevant = {str(f) for f in cfg["datasets"]["madelon"]["relevant_features"]}
    files = list((ROOT / "results/runs/madelon").glob("*/seed*.json"))
    files += list((ROOT / "results/variants/search/best/runs/madelon").glob("*/seed*.json"))
    rows = []
    for f in files:
        r = json.loads(f.read_text())
        if r.get("status") != "ok" or r.get("features") is None:
            continue
        method = "fastforest_best" if "variants/search/best" in str(f) else r["method"]
        hit = len(set(map(str, r["features"])) & relevant)
        rows.append((method, hit, len(r["features"]) - hit, r["select_seconds"]))
    d = pd.DataFrame(rows, columns=["method", "real", "noise", "sec"])
    g = d.groupby("method").agg(
        real=("real", "mean"), noise=("noise", "mean"), sec=("sec", "median")
    )
    g["n"] = d.groupby("method").size()
    return g


def constructed() -> pd.DataFrame:
    """Relevant and noise features summed over the 12 constructed tables, median time."""
    p = pd.read_csv(ROOT / "results/summary/known_per_run.csv")
    p = p[p.status == "ok"]
    g = p.groupby("method").agg(
        real=("n_relevant_selected", "sum"),
        sel=("n_selected", "sum"),
        sec=("select_seconds", "median"),
        n=("dataset", "nunique"),
    )
    g["noise"] = g.sel - g.real
    return g


def panel(ax, bx, g, total, cap, xlabel, ticks):
    for i, (m, _name) in enumerate(ROWS):
        for a in (ax, bx):
            if i % 2 == 0:
                a.axhspan(i - 0.5, i + 0.5, color="#F2F2F2", zorder=0, lw=0)
        real, noise, sec = (float(g.loc[m, k]) for k in ("real", "noise", "sec"))
        ax.barh(
            i, real, height=0.6, color=BLUE, zorder=3, alpha=1 if m != "fastforest_mdi" else 0.55
        )
        shown = max(min(noise, cap - real), 0)
        ax.barh(i, shown, left=real, height=0.6, color=NOISE, zorder=3)
        if noise > shown + 0.01:
            ax.text(
                cap + cap * 0.012, i, "»", va="center", fontsize=10, color=NOISE, fontweight="bold"
            )

        def fmt(v):
            return f"{v:.0f}" if abs(v - round(v)) < 0.05 or v >= 100 else f"{v:.1f}"

        ax.text(
            cap * 1.58,
            i,
            f"{fmt(real)} relevant",
            ha="right",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#2A5080",
        )
        ax.text(
            cap * 1.61,
            i,
            "no noise" if noise < 0.05 else f"{fmt(noise)} noise",
            ha="left",
            va="center",
            fontsize=8,
            color=GREY if noise < 0.05 else "#9A5A14",
        )
        bx.barh(
            i,
            sec,
            height=0.6,
            color=RED if m in OURS else GREY,
            zorder=3,
            alpha=1 if m != "fastforest_mdi" else 0.55,
        )
        lab = (
            f"{sec:.1f} s" if sec < 10 else (f"{sec:.0f} s" if sec < 100 else f"{sec / 60:.1f} min")
        )
        bx.text(
            sec * 1.25,
            i,
            lab,
            va="center",
            fontsize=8,
            fontweight="bold" if m in OURS else "normal",
            color=RED if m in OURS else "#444444",
        )
    ax.axvline(total, color="black", lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.text(total, -0.75, f"all {total} relevant features", fontsize=7, ha="center", va="center")
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([n for _, n in ROWS])
    for k in (0, 1):
        ax.get_yticklabels()[k].set_color(RED)
        ax.get_yticklabels()[k].set_fontweight("bold" if k == 0 else "normal")
    ax.set_ylim(len(ROWS) - 0.5, -1.05)
    ax.tick_params(axis="y", length=0)
    bx.tick_params(axis="y", length=0)
    ax.set_xlim(0, cap * 2.05)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    bx.set_xscale("log")
    bx.set_xlim(0.8, 20000)
    bx.set_xticks([1, 10, 100, 1000])
    bx.set_xticklabels(["1 s", "10 s", "100 s", "1,000 s"])
    bx.minorticks_off()
    bx.set_xlabel("Median selection time")


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )
    m, k = madelon(), constructed()
    for name, g in (("Madelon", m), ("constructed", k)):
        missing = [r for r, _ in ROWS if r not in g.index]
        assert not missing, f"{name}: no results for {missing}"
        print(name, g.round(2).to_string(), sep="\n")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 6.6),
        sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.55, "width_ratios": [1.6, 1]},
    )
    panel(
        *axes[0],
        m,
        20,
        40,
        "Features selected from the 500 features of Madelon (mean)",
        [0, 10, 20, 30, 40],
    )
    panel(
        *axes[1],
        k,
        360,
        720,
        "Features selected from the 12 constructed tables (sum)",
        [0, 120, 240, 360, 480, 600, 720],
    )
    for a, t in zip(axes[:, 0], ("a", "b"), strict=False):
        a.text(-0.62, 1.04, t, transform=a.transAxes, fontsize=11, fontweight="bold")
    axes[1, 0].legend(
        handles=[
            Patch(color=BLUE, label="relevant feature"),
            Patch(color=NOISE, label="noise feature (probe)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.2),
        ncol=2,
        frameon=False,
        handlelength=1.2,
    )
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
