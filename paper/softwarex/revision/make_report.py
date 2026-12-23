#!/usr/bin/env python3
"""Tables of REPORT.md, generated from the summary CSVs so that no number is typed by hand.

Usage, from the repository root, after benchmarks/summarize.py and benchmarks/variants.py::

    python paper/softwarex/revision/make_report.py results/summary > TABLES.md

Accuracies and macro F1 are percentages, mean ± SD over seeds (n in the table).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.run_benchmark import load_config  # noqa: E402
from benchmarks.summarize import METHOD_LABELS, METHOD_ORDER  # noqa: E402

CONFIG = load_config(ROOT / "benchmarks" / "config.yaml")
TABLES = [
    "body_site", "rp_combined_phylum", "rp_combined_order", "rp_combined_genus", "madelon",
    "gisette", "gemler_breast", "rp_150k_phylum", "rp_150k_order", "rp_150k_genus",
    "rp_90k_phylum", "rp_90k_order", "rp_90k_genus", "body_site_n200", "body_site_n500",
    "gemler_breast_n200", "gemler_breast_n500", "mixed_type",
]  # fmt: skip


def pm(mean: float, sd: float, scale: float = 1, digits: int = 0) -> str:
    if pd.isna(mean):
        return "–"
    text = f"{scale * mean:,.{digits}f}"
    return text if pd.isna(sd) else f"{text} ± {scale * sd:,.{digits}f}"


def seconds(value: float) -> str:
    return "–" if pd.isna(value) else f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def emit(title: str, header: list[str], rows: list[list], note: str = "") -> None:
    print(f"\n## {title}\n")
    if note:
        print(note + "\n")
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def name(dataset: str) -> str:
    return CONFIG["datasets"][dataset]["name"]


def read(source: Path, stem: str) -> pd.DataFrame | None:
    path = source / f"{stem}.csv"
    return pd.read_csv(path) if path.exists() else None


def results(source: Path) -> None:
    summary = read(source, "summary").set_index(["dataset", "method"])
    per = read(source, "per_run")
    for dataset in TABLES:
        runs = per[per.dataset == dataset]
        rows = []
        for method in METHOD_ORDER:
            mine = runs[runs.method == method]
            if mine.empty:
                continue
            failed = mine[mine.status != "ok"].status.value_counts()
            fails = ", ".join(f"{n} {status}" for status, n in failed.items())
            if (dataset, method) not in summary.index:
                rows.append([METHOD_LABELS[method], 0, *["–"] * 6, fails])
                continue
            r = summary.loc[(dataset, method)]
            rows.append([
                METHOD_LABELS[method], int(r.n_runs),
                pm(r.n_features_mean, r.n_features_sd),
                pm(r.test_accuracy_mean, r.test_accuracy_sd, 100, 2),
                pm(r.test_macro_f1_mean, r.test_macro_f1_sd, 100, 2),
                pm(r.test_macro_precision_mean, r.test_macro_precision_sd, 100, 2),
                pm(r.test_macro_recall_mean, r.test_macro_recall_sd, 100, 2),
                f"{r.peak_rss_mb_mean / 1000:.1f}", fails,
            ])  # fmt: skip
        emit(
            f"Results: {name(dataset)}",
            ["Method", "n", "Features", "Accuracy", "Macro F1", "Macro precision", "Macro recall",
             "Peak memory (GB)", "Unfinished"],
            rows,
        )  # fmt: skip


def secondary(source: Path) -> None:
    per = read(source, "per_run")
    rows = []
    for key, method, label in (
        ("interpretation_set", "vsurf", "VSURF interpretation"),
        ("p0_set", "vita", "Vita p = 0"),
    ):
        if f"{key}_n_features" not in per:
            continue
        for dataset in TABLES:
            d = per[(per.dataset == dataset) & (per.method == method)].dropna(
                subset=[f"{key}_n_features"]
            )
            if len(d):
                acc, f1 = d[f"{key}_test_accuracy"], d[f"{key}_test_macro_f1"]
                count = d[f"{key}_n_features"]
                rows.append([
                    name(dataset), label, len(d), pm(count.mean(), count.std()),
                    pm(acc.mean(), acc.std(), 100, 2), pm(f1.mean(), f1.std(), 100, 2),
                ])  # fmt: skip
    emit("Secondary sets", ["Table", "Set", "n", "Features", "Accuracy", "Macro F1"], rows)


def paired(source: Path) -> None:
    table = read(source, "paired")
    for metric, label in (("test_accuracy", "accuracy"), ("test_macro_f1", "macro F1")):
        rows = [
            [
                name(r.dataset), METHOD_LABELS[r.method], r.n,
                f"{100 * r.diff_mean:+.2f} ± {100 * r.diff_sd:.2f}",
                f"{r.n_reference_better}/{r.n_equal}/{r.n_reference_worse}",
                *("–" if p != p else f"{p:.3f}"
                  for p in (r.p_wilcoxon, r.p_wilcoxon_holm, r.p_sign)),
            ]
            for d in TABLES
            for r in table[(table.dataset == d) & (table.metric == metric)].itertuples()
        ]  # fmt: skip
        emit(
            f"Paired differences in test {label}: FastForest (MDI) minus the method",
            ["Table", "Method", "n", "Difference (points)", "Better/equal/worse", "Wilcoxon p",
             "Holm p", "Sign p"],
            rows,
            "Positive values favour FastForest. The splits of different seeds share rows, so the "
            "p-values are descriptive. At n = 5 the smallest attainable Wilcoxon p is 0.0625. "
            "Methods with fewer than five seeds are described, not tested (–).",
        )  # fmt: skip


def stability(source: Path) -> None:
    st = read(source, "stability")
    st = st[st.n_runs > 1]
    rows = [
        [name(r.dataset), METHOD_LABELS[r.method], r.n_runs, pm(r.jaccard_mean, r.jaccard_sd, 1, 2),
         r.n_features_core, r.n_features_union]
        for d in TABLES
        for m in METHOD_ORDER
        if m != "full"
        for r in st[(st.dataset == d) & (st.method == m)].itertuples()
    ]  # fmt: skip
    emit(
        "Stability",
        ["Table", "Method", "n", "Mean pairwise Jaccard", "In every run", "In any run"],
        rows,
    )
    rec = read(source, "recovery_summary").set_index("method")
    rows = [
        [METHOD_LABELS[m], int(rec.loc[m, "n_selected_count"]),
         *[pm(rec.loc[m, f"{c}_mean"], rec.loc[m, f"{c}_std"], 1, k)
           for c, k in (("n_selected", 1), ("precision", 2), ("recall", 2))]]
        for m in METHOD_ORDER if m in rec.index
    ]  # fmt: skip
    emit(
        "Madelon: recovery of the 20 relevant features",
        ["Method", "n", "Features", "Precision", "Recall"],
        rows,
    )


def bound(source: Path) -> None:
    rows = [
        [METHOD_LABELS[r.method], "all" if r.dataset == "all" else name(r.dataset), r.n_runs,
         r.n_search_met, r.n_final_met]
        for r in read(source, "bound").itertuples()
    ]  # fmt: skip
    emit(
        "Validation bound",
        ["Method", "Table", "Runs", "Met by the search", "Met by the final model"],
        rows,
    )


def variants(source: Path, stem: str, title: str) -> None:
    table = read(source, stem)
    if table is None:
        return
    rows = []
    for r in table.to_dict("records"):

        def cell(column, scale=1, digits=0, r=r):
            return pm(r[f"{column}_mean"], r[f"{column}_sd"], scale, digits)

        rows.append([
            name(r["dataset"]),
            f"{r['bound']:g}" if stem == "sweep" else r["variant"], r["n_runs"],
            cell("n_features"), cell("q_final", 1, 2), cell("own_val_accuracy", 100, 2),
            cell("test_accuracy", 100, 2), cell("test_macro_f1", 100, 2),
            cell("own_test_accuracy", 100, 2), cell("own_test_macro_f1", 100, 2),
            seconds(r["select_seconds_mean"]), f"{r['n_bound_met']}/{r['n_runs']}",
        ])  # fmt: skip
    emit(
        title,
        ["Table", "Bound" if stem == "sweep" else "Variant", "n", "Features", "Stopping quantile",
         "Validation accuracy", "Test accuracy", "Test macro F1", "Test accuracy, own forest",
         "Test macro F1, own forest", "Selection (s)", "Bound met"],
        rows,
        "Test accuracy and macro F1 use the evaluation forest shared by all methods; \"own "
        "forest\" is the variant's final forest. Validation accuracy is that of the own forest.",
    )  # fmt: skip


def timings(source: Path) -> None:
    table = read(source, "timings")
    if table is None:
        return
    rows = [
        [name(r.dataset), METHOD_LABELS[r.method], r.status, seconds(r.select_seconds),
         f"{r.peak_rss_mb / 1000:.1f}" if pd.notna(r.peak_rss_mb) else "–",
         r.load_1min_start, r.load_1min_end]
        for d in TABLES
        for r in table[table.dataset == d].itertuples()
    ]  # fmt: skip
    emit("Timings, seed 0, idle machine", ["Table", "Method", "Status", "Selection (s)",
         "Peak memory (GB)", "Load before", "Load after"], rows)  # fmt: skip


def known(source: Path) -> None:
    table = read(source, "known_per_run")
    if table is None:
        return
    rows = []
    for design in ["all", *dict.fromkeys(table.design)]:
        d = table if design == "all" else table[table.design == design]
        for method in METHOD_ORDER:
            m = d[(d.method == method) & (d.status == "ok")]
            if m.empty or method in ("full", "random"):
                continue
            real, chosen = m.n_relevant_selected.sum(), m.n_selected.sum()
            rows.append([
                design, METHOD_LABELS[method], len(m), f"{real} of {m.n_relevant.sum()}",
                chosen - real, f"{real / chosen:.2f}" if chosen else "–",
                f"{100 * m.test_accuracy.mean():.1f}", seconds(m.select_seconds.median()),
            ])  # fmt: skip
    emit(
        "Constructed tables: recovery of the relevant features",
        ["Design", "Method", "Tables", "Relevant selected", "Probes selected", "Precision",
         "Mean test accuracy", "Median selection (s)"],
        rows,
        "Sums over the tables of each design (three per design, 2,000 rows, seed 0). Designs and "
        "the search rule were fixed before these tables were analysed. Times are not from an idle "
        "machine.",
    )  # fmt: skip


def scalability(source: Path) -> None:
    table = read(source, "scalability")
    if table is None:
        return
    rows = [
        [name(r.dataset), METHOD_LABELS[r.method], r.status, f"{r.rows:,.0f}" if r.rows == r.rows
         else "–", "–" if r.features_final != r.features_final else f"{r.features_final:,.0f}",
         "–" if r.test_accuracy != r.test_accuracy else f"{100 * r.test_accuracy:.2f}",
         "> 10 h" if r.status == "timeout" else f"{r.select_seconds / 60:,.1f} min",
         f"{r.peak_rss_mb / 1000:.1f}" if r.peak_rss_mb == r.peak_rss_mb else "–",
         r.load_1min_start]
        for r in table.sort_values(["dataset", "method"]).itertuples()
    ]  # fmt: skip
    emit(
        "Full tables, seed 0",
        ["Table", "Method", "Status", "Rows", "Features kept", "Test accuracy", "Selection",
         "Peak memory (GB)", "Load before"],
        rows,
    )  # fmt: skip


def core(path: Path) -> None:
    if not path.exists():
        return
    t = pd.read_csv(path)
    rows = [
        [name(r.dataset), r.n_runs, pm(r.n_normal_mean, r.n_normal_sd), pm(r.n_core80_mean,
         r.n_core80_sd), pm(r.n_core100_mean, r.n_core100_sd),
         pm(r.normal_accuracy_mean, r.normal_accuracy_sd, 100, 2),
         pm(r.core80_accuracy_mean, r.core80_accuracy_sd, 100, 2),
         pm(r.core100_accuracy_mean, r.core100_accuracy_sd, 100, 2)]
        for r in t.itertuples()
    ]  # fmt: skip
    emit(
        "Stable core (M4 Pro, five outer splits, ten repeats each)",
        ["Table", "n", "Features, returned set", "Features, in >= 8 of 10", "Features, in 10 of 10",
         "Accuracy, returned set", "Accuracy, >= 8 of 10", "Accuracy, 10 of 10"],
        rows,
    )  # fmt: skip


def idle(source: Path) -> None:
    """varSelRF on the training + validation rows of GEMLeR, repeated with nothing else running."""
    per = read(source, "idle_per_run")
    if per is None:
        return
    rows = [
        [name(r.dataset), METHOD_LABELS[r.method], r.seed, r.status,
         "–" if r.n_features != r.n_features else int(r.n_features),
         "–" if r.status != "ok" else f"{100 * r.test_accuracy:.2f}",
         "–" if r.status != "ok" else seconds(r.select_seconds)]
        for r in per.sort_values(["dataset", "method", "seed"]).itertuples()
    ]  # fmt: skip
    emit(
        "Repeated on an idle machine",
        ["Table", "Method", "Seed", "Status", "Features", "Accuracy", "Time"],
        rows,
        "Performed on 23 December after all other runs (queue5.sh, results/idle). The main runs of "
        "the same splits were performed beside multithreaded runs and timed out for seeds 0 and 1.",
    )


def main(argv: list[str]) -> int:
    source = Path(argv[0])
    print("# Tables for the revision\n\nGenerated by `make_report.py`. Do not edit.")
    results(source)
    secondary(source)
    bound(source)
    paired(source)
    stability(source)
    variants(source, "sweep", "Bound sweep, FastForest (MDI)")
    variants(source, "sensitivity", "Sensitivity, FastForest (MDI)")
    variants(source, "search", "Search for relevant features, FastForest (MDI)")
    variants(source, "criterion", "Bound on accuracy, MCC, or macro F1, FastForest (MDI)")
    known(source)
    timings(source)
    scalability(source)
    idle(source)
    core(ROOT / "paper/softwarex/revision/summary_m4/core.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
