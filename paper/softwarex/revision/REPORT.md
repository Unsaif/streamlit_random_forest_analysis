# Revision benchmark: report (20 December 2026)

This report lists every number of the revision benchmark the manuscript uses, with what was performed, on which machine, and with which software. All tables referred to as "TABLES.md" are generated from the summary files by `make_report.py`, so no number there was typed by hand. The summary files are in `summary/` (M2 Pro) and `summary_m4/` (stable core, M4 Pro).

## What was performed

**Machine.** All results were obtained on an Apple M2 Pro laptop (ten cores, 16 GB, macOS 14.2.1), except the stable core, which was performed on an Apple M4 Pro (see below). Python 3.12.12 with scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, and Boruta 0.4.3. R 4.5.3 with varSelRF 0.7.9, VSURF 1.2.2, ranger 0.18.0, randomForest 4.7.1.2, and RRF 1.9.4.1.

**Tables.** Seven tables were used in the comparison, i.e., the bundled body site table (1,957 rows, 8,306 features), the combined APOLLO reaction presence tables for phylum, order, and genus, each subsampled to 20,000 rows, Madelon, Gisette, and GEMLeR breast versus rest. The six further APOLLO subset tables (sequenced genomes and gut MAGs) were analysed with the same protocol and are shown in TABLES.md.

**Seeds and time limits.** For every table and seed, all methods used the same 60/20/20 split, and a forest of 100 trees was trained on each selection and evaluated once on the test split. The number of seeds per method and table was as follows.

| Method | Body site, Madelon, Gisette, GEMLeR | Combined APOLLO phylum, order, genus | Time limit |
| --- | --- | --- | --- |
| FastForest, Boruta, Vita, RFECV, RRF, L1, permutation > 0, all features, random subset | 10 | 5 (L1 on genus 1) | 2 h (Vita, RRF), 3 h (others) |
| VSURF, varSelRF | 3 (Gisette did not finish) | 1 | 2 h, or 1 h on the combined APOLLO tables |

Comparisons with VSURF and varSelRF are therefore descriptive, and no significance test was performed for these two methods. Settings were the package defaults, i.e., varSelRF with 5,000 trees for the first forest, 2,000 trees per elimination step, a drop fraction of 0.2, and c.sd = 1 (one core), VSURF with 20 forests of 500 trees for thresholding and the randomForest engine on all cores (four on the combined APOLLO tables), RRF with 500 trees and coefReg = 0.8, and Vita with `ranger::holdoutRF` (2 × 5,000 trees) and the Janitza test at p < 0.05. The ranger engine of VSURF was tested once on GEMLeR (69 min compared with 73 min for the default engine) and was not adopted, as it was not at least three times faster. All VSURF results thus used the randomForest engine.

**Timings.** The selection times in the manuscript come from a separate run of seed 0 per table, performed on 18 December with nothing else of ours running (56 runs, all completed, `summary/timings.csv`). The 1-minute load average before each run was 1.1 to 22.3 (median 10.3), which mainly reflects the multithreaded run immediately before. Most of these times were within 10% of the times of the same splits in the main runs (range 0.55 to 1.37 times). The relevant-feature search was timed in the same way on 20 December (seven runs). VSURF and varSelRF were not repeated for timing. Their times come from the main runs, which were performed alongside other benchmark runs, so the ratios to FastForest for these two methods are approximate.

## Main results

**Reduction and accuracy.** FastForest retained 0.1 to 14% of the features. Its mean test accuracy ranged from 0.06 percentage points below to 4.1 percentage points above the accuracy of the forest trained on all features (TABLES.md, Results). The validation bound was met in 61 of 61 analyses with the impurity importance and in 40 of 61 with the permutation importance (46 of 61 for its final model). Random subsets of the size selected by FastForest were 2.2 to 33.9 percentage points less accurate.

**Paired tests (Wilcoxon, Holm-adjusted over methods within each table and metric).** FastForest was significantly less accurate than another method in two cases, both for Boruta. On Madelon, Boruta was 1.75 percentage points more accurate with 21.3 instead of 7.1 features (adjusted p = 0.047, eight of ten splits). On Gisette, Boruta had a 0.29 percentage points higher macro F1 with 229 instead of 89 features (adjusted p = 0.047). FastForest was significantly more accurate than RRF on four tables, than the permutation variant on Gisette, and than the L1 model, the permutation threshold, and all features on Madelon. With n = 5, the smallest attainable Wilcoxon p-value is 0.0625, so no difference on the APOLLO tables could reach significance.

**VSURF and varSelRF (descriptive).** VSURF retained 10 to 15 features on Madelon, GEMLeR, and the body site table (three seeds each), with mean accuracies of 86.15%, 96.22%, and 99.32%, compared with 85.83%, 96.55%, and 99.23% for FastForest on the same splits. VSURF required 60 to 516 times the time of FastForest (up to 106 min per analysis). varSelRF retained 18 (Madelon), 18 to 27 (GEMLeR), and 187 to 293 (body site) features, at 180 to 325 times the time of FastForest. Both methods did not finish Gisette within 2 h, and none of the six analyses of the combined APOLLO tables finished within 1 h.

**Clean timings (seed 0, M2 Pro).** FastForest required 1.5 to 36 s per table. Relative to FastForest, Boruta required 13 to 47 times, RFECV 10 to 21 times, RRF 8 to 68 times, and the permutation variant 8 to 50 times the time. Vita required 0.8 to 21 times the time and was faster than FastForest on the body site table (TABLES.md, Timings). On the three combined APOLLO tables with 20,000 rows, FastForest required 20 to 36 s, and Boruta 14 to 25 min.

**Full tables.** On the full combined phylum table (238,492 rows, 5,129 reactions), FastForest required 9.1 min and 3.8 GB, retained 108 reactions, and reached a test accuracy of 99.84%. RFECV required 2.6 h and 6.2 GB and retained 3,593 reactions (99.88%). Vita required 4.9 h and 8.0 GB and retained 4,143 reactions (99.87%). Boruta did not finish within 10 h. These four runs used seed 0 and were performed one after another on 18 and 19 December. On the full combined genus table (181,628 rows, 173 genera), FastForest required 8.8 min and 7.4 GB, retained 530 reactions, and reached 99.21% (macro F1 95.5%). The full order table and the four full subset tables required 1.7 to 11.0 min (TABLES.md, Full tables).

**Stability.** The median of the mean pairwise Jaccard index over the seven tables was 0.44 for FastForest, 0.69 for Boruta, 0.84 for Vita, 0.44 for RFECV, 0.77 for varSelRF, and 0.31 for VSURF. Boruta retained 2.0 to 4.4 times as many features as FastForest. The relevant-feature search increased the median Jaccard index of FastForest to 0.49.

**Stable core (M4 Pro).** The stable core was performed on an Apple M4 Pro (branch `claude/project-thread-nbtnl0`, commit 80943fe) with five outer splits and ten repeats each. Check runs on the M4 Pro reproduced the M2 Pro's feature sets and scores exactly. Times from the M4 Pro were not used. The features selected in at least eight of ten repeats were less accurate than the returned set on all seven tables, by 0.3 to 0.7 percentage points on six tables and by 7.1 percentage points on Madelon (TABLES.md, Stable core).

**Recovery of known features.** On Madelon, FastForest selected 7.1 of the 20 relevant features without noise features. Of the 20 features ranked highest by its first forest, 19.6 were relevant on average. With the relevant-feature search, FastForest selected 17.9 relevant and 0.6 noise features (18.5 in total) in 3.4 s and reached 86.4%. Boruta selected 19.9 relevant and 1.4 noise features in 21 s and reached 86.2% (paired t-test over ten splits, p = 0.47). For the 12 constructed tables, whose designs and search rule were fixed before analysis, the search recovered 258 of 360 relevant features with 24 probes. Boruta recovered 269 with 20 probes, varSelRF 257 with 14, Vita 348 with 582, RFECV 305 with 745, and the default search 131 with one probe (TABLES.md, Constructed tables).

**Relevant-feature search on the main tables.** The search retained more features than the default on all seven tables, e.g., 323 instead of 145 reactions for phylum, without a gain in accuracy on the APOLLO tables (order 97.17% compared with 97.58%, lower in all five splits). It met the bound in 55 of 55 analyses and required 1.2 to 2.8 times the time of the default.

**Bound sweep and criterion.** At a bound of 0.5 percentage points, the number of features decreased by 22 to 61% for five of six tables, with a decrease in test accuracy of at most 0.3 percentage points. For phylum at 1 percentage point, a bound on the accuracy retained 47 reactions (macro F1 86.7%), on the MCC 53 (89.5%), and on the macro F1 94 (90.5%). At the default bound, the MCC gave the same sets as the accuracy on all four tables tested.

**Sensitivity.** With `max_features = "sqrt"`, the accuracy on Madelon decreased from 84.5% to 75.5%. With 500 trees, the selection required about four times the time without a gain in accuracy. Without the redundancy step, FastForest retained 14 to 41% more features.

## Results unfavourable to FastForest

FastForest was less accurate than Boruta on Madelon with the default search, and had a lower macro F1 on Gisette. Its selected sets were less stable than those of Boruta, Vita, and varSelRF. The stable core lost accuracy on every table. The permutation importance met the bound in only 40 of 61 searches. The relevant-feature search recovered fewer relevant features than Boruta and Vita, and on the APOLLO tables it retained about twice as many reactions without a gain in accuracy. Vita was faster than FastForest on the body site table.

## Not performed or not assessed

Tables with fewer than 1,545 rows were not assessed. VSURF and varSelRF were not performed for more than three seeds, and not on the full tables. Boruta, RFECV, and Vita were performed once on the full phylum table only. Regression was not implemented. Merging the benchmark branch and depositing the prepared tables remain to be done before the repository statement in the manuscript is true.

## Reproduction

The runs were performed with `paper/softwarex/revision/queue.sh` (stages listed in HANDOVER.md), followed by `boruta_full.sh`, `others_full.sh`, `genus_full.sh`, and `timings_best.sh`. Summaries were produced with `benchmarks/summarize.py` and `benchmarks/variants.py summarize`, the constructed tables with `benchmarks/known_features.py`, and TABLES.md with `make_report.py`. The recovery figure was made with `make_fig_recovery.py`. The full test suite (119 tests) passed with the R packages active, and line coverage of the package was 99%.
