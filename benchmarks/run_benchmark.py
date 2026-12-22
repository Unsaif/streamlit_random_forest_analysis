"""Run the FastForest benchmark (PUBLICATION_PLAN.md §6.3).

    python benchmarks/run_benchmark.py --config benchmarks/config.yaml
    python benchmarks/run_benchmark.py --config benchmarks/config.yaml --datasets body_site \
        --seeds 0 1
    python benchmarks/run_benchmark.py --config benchmarks/config.yaml --scalability

Every (dataset, method, seed) run executes in its own subprocess so that its peak resident
memory can be measured and a failure cannot take the whole benchmark down. Results are written
to ``<output_dir>/runs/<dataset>/<method>/seed<k>.json`` and existing results are skipped, so
an interrupted benchmark resumes where it stopped. ``benchmarks/summarize.py`` turns the run
files into the tables and figures.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.datasets import load_prepared, prepare_dataset, prepared_paths  # noqa: E402
from benchmarks.methods import METHODS, make_rf  # noqa: E402

log = logging.getLogger("benchmark")

# scikit-learn >= 1.3 warns on every call of a parallel task that did not receive its settings;
# its wrapper also resets the warning filters on each call, which defeats "print once", so on
# 2026-10-16 one run printed it ~3.5 million times (833 MB). The settings are scikit-learn's
# defaults here, so the warning carries no information; it is silenced in every worker.
SKLEARN_DELAYED_WARNING = "`sklearn.utils.parallel.delayed` should be used"
RUN_LOG_GZIP_BYTES = 20 * 1024 * 1024  # run logs above this size are compressed after the run


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_path"] = str(path)
    cfg["_config_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return cfg


def run_path(output_dir: Path, dataset: str, method: str, seed: int, *, scalability: bool) -> Path:
    sub = "runs_scalability" if scalability else "runs"
    return output_dir / sub / dataset / method / f"seed{seed}.json"


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if platform.system() == "Darwin" else rss / 1e3


def machine_label() -> str:
    """Chip name recorded with every run, so timings from different machines are never mixed."""
    if platform.system() == "Darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


R_METHODS = {
    "varselrf",
    "vsurf",
    "vsurf_ranger",
    "varselrf_tv",
    "vsurf_tv",
    "varselrf_light",
    "vsurf_light",
    "vita",
    "rrf",
}


class _TreeMemory:
    """Peak resident memory of this process and its descendants, sampled every 0.5 s.

    Pages shared between forked R workers are counted once per worker, so the figure is an upper
    bound for methods that fork.
    """

    def __init__(self, interval: float = 0.5):
        import threading

        self._interval, self._peak, self._stop = interval, 0.0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import psutil

        me = psutil.Process()
        while not self._stop.wait(self._interval):
            total = 0
            try:
                for proc in [me, *me.children(recursive=True)]:
                    try:
                        total += proc.memory_info().rss
                    except psutil.Error:
                        continue
            except psutil.Error:
                continue
            self._peak = max(self._peak, total / 1e6)

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        return self._peak


# ------------------------------------------------------------------------------ worker
def integer_codes(X: pd.DataFrame) -> pd.DataFrame:
    """Return ``X`` with its non-numeric columns replaced by integer codes.

    Categories are sorted and missing values get the code -1. A table without such columns is
    returned unchanged (the same object).

    Parameters
    ----------
    X : pandas.DataFrame
        Feature table.

    Returns
    -------
    pandas.DataFrame
        Table with numeric columns only.
    """
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if not categorical:
        return X
    out = X.copy()
    for c in categorical:
        out[c] = pd.Categorical(X[c].astype("string")).codes.astype(np.int64)
    return out


def worker(spec_path: Path) -> int:
    """Run one (dataset, method, seed) and write its result file."""
    from sklearn.preprocessing import LabelEncoder

    from fastforest.metrics import compute_metrics
    from fastforest.split import make_splits

    warnings.filterwarnings("ignore", message=SKLEARN_DELAYED_WARNING, category=UserWarning)
    spec = json.loads(spec_path.read_text())
    out = Path(spec["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    load_avg_start = (
        os.getloadavg()
    )  # recorded so timings can be shown to come from an idle machine
    t_load = time.perf_counter()
    X, y_raw = load_prepared(Path(spec["data"]))
    encoder = LabelEncoder().fit(y_raw)
    y = encoder.transform(y_raw)
    splits = make_splits(
        y,
        method="stratified",
        val_size=spec["split"]["val_size"],
        test_size=spec["split"]["test_size"],
        random_state=spec["seed"],
    )
    load_seconds = time.perf_counter() - t_load

    # Mixed-type tables: FastForest gets the table as it is (its own categorical handling); every
    # other method and the evaluation forest get the categorical columns as integer codes.
    X_raw, X = X, integer_codes(X)
    if spec["method"].startswith("fastforest") or spec["method"] == "stable_core":
        X_select = X_raw
    else:
        X_select = X

    method = METHODS[spec["method"]]
    context = {
        "fastforest": spec["fastforest"],
        "reference_n_features": spec.get("reference_n_features"),
        "cache_dir": spec.get("cache_dir"),
        "r_output": str(out.with_suffix(".r.json")),
    }
    memory = _TreeMemory() if spec["method"] in R_METHODS else None
    t0 = time.perf_counter()
    status = "ok"
    error = None
    try:
        selection = method(
            X_select,
            y,
            splits,
            seed=spec["seed"],
            params=spec["params"],
            rf_params=spec["rf_params"],
            n_jobs=spec["n_jobs"],
            context=context,
        )
    except Exception as exc:
        log.exception("%s failed", spec["method"])
        status, error, selection = "error", f"{type(exc).__name__}: {exc}", None
    select_seconds = time.perf_counter() - t0
    tree_rss_mb = memory.stop() if memory else None

    record = {
        "dataset": spec["dataset"],
        "method": spec["method"],
        "seed": spec["seed"],
        "scalability": spec["scalability"],
        "machine": machine_label(),
        "status": status,
        "error": error,
        "n_rows": int(len(y)),
        "n_features_total": int(X.shape[1]),
        "n_classes": int(len(encoder.classes_)),
        "split_sizes": splits.sizes,
        "load_seconds": load_seconds,
        "select_seconds": select_seconds,
        "params": spec["params"],
    }
    if selection is not None:
        features = [c for c in X.columns if c in set(selection.features)]  # dataset column order
        t1 = time.perf_counter()
        X_train, y_train = X.iloc[splits.train], y[splits.train]
        X_test, y_test = X.iloc[splits.test], y[splits.test]
        X_val, y_val = X.iloc[splits.val], y[splits.val]
        if features:
            model = make_rf(spec["rf_params"], spec["seed"], spec["n_jobs"])
            model.fit(X_train[features], y_train)
            pred_test = model.predict(X_test[features])
            pred_val = model.predict(X_val[features])
        else:  # nothing selected: majority-class predictor
            majority = int(np.bincount(y_train).argmax())
            pred_test = np.full(len(y_test), majority)
            pred_val = np.full(len(y_val), majority)
        record.update(
            {
                "n_features": len(features),
                "reduction": 1.0 - len(features) / X.shape[1],
                "features": features,
                "metrics_test": compute_metrics(y_test, pred_test),
                "metrics_val": compute_metrics(y_val, pred_val),
                "eval_seconds": time.perf_counter() - t1,
                "extra": selection.extra,
            }
        )
        # secondary sets of VSURF, Vita and the stable core
        for key in ("interpretation_set", "p0_set", "core80_set"):
            subset = [c for c in X.columns if c in set(selection.extra.get(key) or [])]
            if subset:
                model = make_rf(spec["rf_params"], spec["seed"], spec["n_jobs"])
                model.fit(X_train[subset], y_train)
                selection.extra[f"{key}_metrics_test"] = compute_metrics(
                    y_test, model.predict(X_test[subset])
                )
    record["peak_rss_mb"] = peak_rss_mb()
    if tree_rss_mb is not None:  # the selection ran in R: worker plus its child processes
        record["peak_rss_mb"] = max(record["peak_rss_mb"], tree_rss_mb)
    record["load_avg_start"] = [round(x, 2) for x in load_avg_start]  # 1, 5, 15 min
    record["load_avg_end"] = [round(x, 2) for x in os.getloadavg()]
    record["wall_seconds_total"] = time.perf_counter() - t_load
    out.write_text(json.dumps(record, indent=1, default=_json_default))
    return 0 if status == "ok" else 1


def _json_default(obj):
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


import numpy as np  # noqa: E402  (used by worker; imported late to keep the CLI start fast)
import pandas as pd  # noqa: E402


# ------------------------------------------------------------------------------ driver
def _kill_group(proc: subprocess.Popen) -> None:
    """Kill a worker and every process it started (its joblib/loky workers share its group)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


def _compress_if_large(run_log: Path) -> None:
    """Gzip a run log that grew beyond RUN_LOG_GZIP_BYTES and say so in the driver log."""
    if run_log.exists() and run_log.stat().st_size > RUN_LOG_GZIP_BYTES:
        size_mb = run_log.stat().st_size / 1e6
        with run_log.open("rb") as src, gzip.open(f"{run_log}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        run_log.unlink()
        log.warning("%s was %.0f MB; compressed to %s.gz", run_log, size_mb, run_log.name)


def launch(spec: dict, spec_path: Path, timeout_hours: float) -> str:
    """Run one worker in its own process group and wait for it, up to ``timeout_hours``.

    Killing only the worker on a timeout or a stop would orphan its joblib workers, which keep
    computing; the whole group is killed instead.
    """
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=1))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(spec_path)]
    run_log = Path(spec["out"]).with_suffix(".log")  # next to the run's result file
    run_log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()  # joblib's worker processes read PYTHONWARNINGS at start-up
    silence = f"ignore:{SKLEARN_DELAYED_WARNING}:UserWarning"
    env["PYTHONWARNINGS"] = ",".join(filter(None, [env.get("PYTHONWARNINGS"), silence]))
    with run_log.open("w") as log_file:
        proc = subprocess.Popen(
            cmd, start_new_session=True, env=env, stdout=log_file, stderr=subprocess.STDOUT
        )
        try:
            returncode = proc.wait(timeout=timeout_hours * 3600)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            _compress_if_large(run_log)
            out = Path(spec["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "dataset": spec["dataset"],
                        "method": spec["method"],
                        "seed": spec["seed"],
                        "scalability": spec["scalability"],
                        "machine": machine_label(),
                        "status": "timeout",
                        "timeout_hours": timeout_hours,
                    },
                    indent=1,
                )
            )
            return "timeout"
        except BaseException:  # driver stopped (SIGTERM, Ctrl-C): take the worker group down too
            _kill_group(proc)
            raise
    _compress_if_large(run_log)
    return "ok" if returncode == 0 else "error"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks" / "config.yaml")
    parser.add_argument("--datasets", nargs="*", help="subset of dataset names")
    parser.add_argument("--methods", nargs="*", help="subset of method names")
    parser.add_argument("--seeds", nargs="*", type=int, help="subset of seeds")
    parser.add_argument("--scalability", action="store_true", help="FastForest on the full rows")
    parser.add_argument(
        "--scalability-methods",
        nargs="+",
        default=["fastforest_mdi"],
        help="methods run on the full rows with --scalability (default: FastForest only)",
    )
    parser.add_argument("--prepare-only", action="store_true", help="prepare datasets and stop")
    parser.add_argument("--force", action="store_true", help="re-run even if a result exists")
    parser.add_argument(
        "--order",
        choices=("datasets", "seeds"),
        default="seeds",
        help="loop seeds inside datasets, or seeds outermost so every dataset gets seed 0 first",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    if args.worker:
        return worker(args.worker)
    signal.signal(signal.SIGTERM, _terminate)  # `pkill -f run_benchmark.py` stops cleanly

    cfg = load_config(args.config)
    output_dir = ROOT / cfg["output_dir"]
    prepared_dir = ROOT / cfg["prepared_dir"]
    datasets = args.datasets or list(cfg["datasets"])
    methods = args.methods or list(cfg["methods"])
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        parser.error(f"unknown methods {unknown}; known: {sorted(METHODS)}")
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    started = time.perf_counter()
    counts = {"ok": 0, "error": 0, "timeout": 0, "skipped": 0}

    jobs: list[tuple[int, str, str, Path]] = []  # (seed, dataset, method, data path)
    for name in datasets:
        dcfg = cfg["datasets"][name]
        meta = prepare_dataset(
            name,
            dcfg,
            root=ROOT,
            prepared_dir=prepared_dir,
            # a dataset can ask for a smaller table (e.g. 200 rows) or keep smaller classes
            comparison_max_rows=dcfg.get("max_rows", cfg["comparison_max_rows"]),
            min_class_size=dcfg.get("min_class_size", cfg["min_class_size"]),
        )
        if args.prepare_only:
            continue
        paths = prepared_paths(prepared_dir, name)
        if args.scalability:
            if not meta.get("scalability"):
                continue
            data_path = paths["full"]
            # T3 times FastForest's default configuration; other methods run on the full rows
            # only when named, e.g. one Boruta run as a reference for the largest table.
            run_methods = [m for m in methods if m in args.scalability_methods]
            run_seeds = seeds[: dcfg.get("scalability_seeds", cfg.get("scalability_seeds", 1))]
            max_seeds: dict[str, int] = {}
        else:
            data_path = paths["comparison"]
            only = {m: (cfg["methods"].get(m) or {}).get("only_datasets") for m in methods}
            run_methods = [
                m
                for m in methods
                if m in dcfg.get("methods", methods) and (only[m] is None or name in only[m])
            ]
            run_seeds = [s for s in seeds if s in dcfg.get("seeds", seeds)]
            max_seeds = dcfg.get("max_seeds", {})  # per-method cap for slow methods
        for seed in run_seeds:
            for method in run_methods:
                cap = max_seeds.get(method)
                if cap is not None and run_seeds.index(seed) >= cap:
                    continue
                jobs.append((seed, name, method, data_path))
    if args.order == "seeds":
        jobs.sort(key=lambda j: (seeds.index(j[0]), datasets.index(j[1]), methods.index(j[2])))
    log.info("%d runs to consider (%s-major order)", len(jobs), args.order)

    for seed, name, method, data_path in jobs:
        out = run_path(output_dir, name, method, seed, scalability=args.scalability)
        if out.exists() and not args.force:
            counts["skipped"] += 1
            continue
        reference = None
        if method == "random":
            ref = run_path(output_dir, name, "fastforest_mdi", seed, scalability=args.scalability)
            if not ref.exists():
                log.warning(
                    "%s seed %d: random control skipped (no fastforest_mdi result)", name, seed
                )
                continue
            reference = json.loads(ref.read_text()).get("n_features")
        spec = {
            "dataset": name,
            "method": method,
            "seed": seed,
            "scalability": args.scalability,
            "data": str(data_path),
            "out": str(out),
            "split": cfg["split"],
            "rf_params": cfg["final_model"],
            "fastforest": cfg["fastforest"],
            # a dataset can override a method's settings (time cap, cores)
            "params": {
                **cfg["methods"].get(method, {}),
                **cfg["datasets"][name].get("method_params", {}).get(method, {}),
            },
            "n_jobs": cfg.get("n_jobs", -1),
            "reference_n_features": reference,
            "cache_dir": str(output_dir / "cache" / name),
        }
        spec_path = output_dir / "specs" / f"{name}__{method}__seed{seed}.json"
        t0 = time.perf_counter()
        timeout = spec["params"].get("timeout_hours", cfg.get("timeout_hours", 12))
        status = launch(spec, spec_path, timeout)
        counts[status] += 1
        log.info(
            "%s | %-16s | seed %d | %-7s | %.1f s",
            name,
            method,
            seed,
            status,
            time.perf_counter() - t0,
        )

    log.info("done in %.1f min: %s", (time.perf_counter() - started) / 60, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
