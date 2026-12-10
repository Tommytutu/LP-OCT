"""Run a selected benchmark grid in fresh Python processes."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    catalog = json.loads((ROOT / "datasets/catalog.json").read_text(encoding="utf-8"))
    names = [d["name"] for d in catalog]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", choices=("PB-LP", "PB-DP", "PB-CG"), default=["PB-LP", "PB-DP", "PB-CG"]
    )
    parser.add_argument("--datasets", nargs="+", choices=names, default=names)
    parser.add_argument("--depths", nargs="+", type=int, choices=(2, 3, 4, 5), default=[2, 3, 4, 5])
    parser.add_argument("--penalties", nargs="+", type=float, choices=(0, 0.01), default=[0, 0.01])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--backend", choices=("cpu", "gpu"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    overrides = []
    if args.backend:
        overrides.extend(["--backend", args.backend])
    if args.threads is not None:
        if not 1 <= args.threads <= 64:
            parser.error("threads must be between 1 and 64")
        overrides.extend(["--threads", str(args.threads)])
    missing = [name for name in args.datasets if not (args.data_dir / f"{name}.npz").is_file()]
    if missing:
        parser.error("Missing benchmark matrices: " + ", ".join(missing))
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "index.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["dataset", "depth", "penalty", "method", "file", "status", "LB", "UB", "elapsed"]
        index = csv.DictWriter(stream, fieldnames=fields)
        index.writeheader()
        for name, depth, penalty in itertools.product(
            dict.fromkeys(args.datasets), dict.fromkeys(args.depths), dict.fromkeys(args.penalties)
        ):
            measurements = {}
            for method in dict.fromkeys(args.methods):
                label = "direct-DP" if method in ("PB-DP", "PB-CG") and depth <= 3 else method
                filename = f"{name}-D{depth}-penalty{penalty:g}-{label}.json"
                if label not in measurements:
                    target = args.output_dir / filename
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "run.py"),
                            "--method",
                            method,
                            "--dataset",
                            name,
                            "--depth",
                            str(depth),
                            "--penalty",
                            str(penalty),
                            "--data-dir",
                            str(args.data_dir),
                            "--output",
                            str(target),
                            *overrides,
                        ],
                        check=True,
                    )
                    measurements[label] = json.loads(target.read_text(encoding="utf-8"))
                result = measurements[label]
                index.writerow(
                    dict(
                        dataset=name,
                        depth=depth,
                        penalty=penalty,
                        method=method,
                        file=filename,
                        **{k: result.get(k) for k in ("status", "LB", "UB", "elapsed")},
                    )
                )
                stream.flush()


if __name__ == "__main__":
    main()
