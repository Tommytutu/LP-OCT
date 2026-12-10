"""Learn a binary classification tree with PB-LP, PB-DP or PB-CG."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def read_config(name):
    return json.loads((ROOT / "config" / f"{name}.json").read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("PB-LP", "PB-DP", "PB-CG"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", help="Name of a dataset in datasets/catalog.json")
    inputs.add_argument(
        "--input", type=Path, help="NPZ file with binary predictors X and integer labels y"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--depth", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--penalty", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument(
        "--backend", choices=("cpu", "gpu"), help="Override the recorded evaluation backend"
    )
    parser.add_argument(
        "--threads", type=int, help="Workers for conditional costs, independent of LP solver threads"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--progress", type=Path, help="Write the latest deep PB-CG iterate to this file"
    )
    a = parser.parse_args()
    if not math.isfinite(a.penalty) or a.penalty < 0 or not math.isfinite(a.seconds) or a.seconds <= 0:
        parser.error("penalty must be nonnegative and the time limit must be positive and finite")
    if a.threads is not None and not 1 <= a.threads <= 64:
        parser.error("threads must be between 1 and 64")
    if a.progress and (a.method != "PB-CG" or a.depth < 4):
        parser.error("--progress applies to PB-CG at depth four or five")
    if a.output.exists() or (
        a.progress and (a.progress.exists() or a.progress.resolve() == a.output.resolve())
    ):
        parser.error("choose new, distinct paths for output and progress")
    return a


def load_input(a):
    import numpy as np

    if a.input is not None:
        path = a.input
    else:
        catalog = json.loads((ROOT / "datasets/catalog.json").read_text(encoding="utf-8"))
        entry = next((r for r in catalog if r["name"] == a.dataset), None)
        if entry is None:
            raise ValueError(f"Unknown benchmark dataset: {a.dataset}")
        path = a.data_dir / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Place {entry['file']} in {a.data_dir} or supply --data-dir.")
    with np.load(path, allow_pickle=False) as data:
        if a.dataset and sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            from input_data import matrix_digest

            if matrix_digest(data) != entry["array_sha256"]:
                raise ValueError(
                    f"{path.name} differs from the benchmark matrix. Use --input for new data."
                )
        x, y = data["X"], data["y"]
    if x.ndim != 2 or min(x.shape) < 1 or not np.isin(x, [0, 1]).all():
        raise ValueError("X must be a nonempty binary matrix")
    if y.shape != (len(x),) or y.dtype.kind not in "ibu":
        raise ValueError("y must contain one integer class label per row")
    if int(y.max()) > np.iinfo(np.int64).max:
        raise ValueError("class labels must fit into signed 64-bit integers")
    return np.ascontiguousarray(x, dtype=np.uint8), np.ascontiguousarray(y, dtype=np.int64)


def config_for(a, name):
    if not a.dataset:
        return None
    return next(
        (
            r
            for r in read_config(name)
            if (r["dataset"], r["depth"], r["penalty"]) == (a.dataset, a.depth, a.penalty)
        ),
        None,
    )


def solve(a):
    shallow = a.depth <= 3 and a.method != "PB-LP"
    engine = "lp" if a.method == "PB-LP" else "shallow" if shallow else "deep"
    config = config_for(a, "shallow" if shallow else a.method)
    backend = {"cpu": "cpp", "gpu": "gpu"}.get(a.backend)
    if backend is None:
        backend = config["backend"] if config else ("gpu" if engine == "deep" else "cpp")
    if engine == "deep" and a.method == "PB-CG" and backend == "cpp":
        config = config_for(a, "PB-CG-cpu")
    options = dict(config.get("options", {})) if config else {}
    threads = a.threads or ((config or {}).get("threads") or options.get("threads", 8))
    for name in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["OMP_NUM_THREADS"] = str(threads if engine == "deep" else 1)
    if engine == "deep":
        os.environ["OMP_THREAD_LIMIT"] = str(threads)
        os.environ["LP_OCT_GPU_SHARED"] = "1"
    sys.path.insert(0, str(ROOT / "engines" / engine))
    import pboct

    if engine == "deep" and a.method == "PB-DP":
        pboct.__path__.insert(0, str(ROOT / "engines/deep/pboct/dynamic_programming"))
    x, y = load_input(a)
    if engine == "lp":
        from pboct.revision_native import NativeData

        start = perf_counter()
        with NativeData(x, y, a.depth, threads=threads) as native:
            result = native.eager(
                "lp_sc_ee",
                penalty=a.penalty,
                backend=backend,
                seconds=max(0.0, a.seconds - (perf_counter() - start)),
                memory=options.get("memory_bytes", 48 * 1024**3),
                cap=options.get("cap", 2_000_000),
                presolve=options.get("presolve", 1),
                lp_method=options.get("lp_method", 0),
                batch=options.get("batch", 16),
                private_depth=options.get("private_depth"),
                lazy=options.get("lazy", False),
            )
    elif shallow:
        from pboct.d3_table3 import D3Options, solve_pb_dp_shallow_cpp, solve_pb_dp_shallow_gpu

        problem = pboct.Problem(x, y, a.depth, a.penalty, no_repeat=True, early_stop=True)
        settings = D3Options(**(config or {}).get("d3", {}))
        start = perf_counter()
        if backend == "gpu":
            result = solve_pb_dp_shallow_gpu(problem, a.seconds, options=settings)
        else:
            result = solve_pb_dp_shallow_cpp(problem, a.seconds, options=settings, threads=threads)
    else:
        from pboct import pb_master
        from pboct.pb_master import ContractOptions, automatic_contract_configuration

        solve_deep = pb_master.solve_pb_dp if a.method == "PB-DP" else pb_master.solve_pb_cg

        if config:
            settings = ContractOptions(**options)
        else:
            base = ContractOptions(
                native_d3=backend == "gpu",
                master_mode="message" if a.method == "PB-DP" else "cg",
                cost_mode="lazy",
                threads=threads,
                shallow_certificate=a.penalty > 0,
            )
            settings = automatic_contract_configuration(
                len(x), x.shape[1], len(set(y)), a.depth, base, backend == "gpu", 0
            )["options"]
        settings = replace(
            settings, threads=threads, native_d3=backend == "gpu", resident_gpu=backend == "gpu"
        )
        finish = None
        if a.method == "PB-CG" and backend == "gpu":
            from pboct.pricing_statistics import install

            finish = install(pb_master)
        progress = None
        if a.progress:
            a.progress.parent.mkdir(parents=True, exist_ok=True)

            def progress(row):
                snapshot = {k: row.get(k) for k in ("status", "LB", "UB", "tree")}
                a.progress.write_text(json.dumps(snapshot), encoding="utf-8")

        start = perf_counter()
        problem = pboct.Problem(x, y, a.depth, a.penalty, no_repeat=True, early_stop=True)
        result = solve_deep(
            problem,
            backend,
            max(0.0, a.seconds - (perf_counter() - start)),
            settings,
            progress=progress,
        )
    elapsed = perf_counter() - start
    if engine == "deep" and finish:
        result["pricing_statistics"] = finish()
    result.update(
        method=a.method,
        depth=a.depth,
        penalty=a.penalty,
        backend=backend,
        threads=threads,
        elapsed=elapsed,
        time_limit=a.seconds,
        dataset=a.dataset,
    )
    if "metrics" in result:
        result["metrics"].pop("prediction", None)
    return result


if __name__ == "__main__":
    args = parse_args()
    result = solve(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: result.get(k) for k in ("method", "status", "LB", "UB", "elapsed")}))
