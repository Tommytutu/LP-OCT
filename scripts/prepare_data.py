"""Recreate a benchmark NPZ from the source tables used in the experiments."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from encoding import load, encode_labels, encode_predictors
from transaction_features import encode_transactions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from input_data import matrix_digest


def main():
    catalog = {
        r["name"]: r for r in json.loads((ROOT / "datasets/catalog.json").read_text(encoding="utf-8"))
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(catalog))
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "transactions":
        x, y, names, labels = encode_transactions(args.source_dir / "transactions.csv")
    else:
        frame, target, _, categorical, special = load(args.dataset, args.source_dir)
        x, specs, _ = encode_predictors(frame, categorical, special)
        names = [s["name"] for s in specs]
        y, mapping = encode_labels(target)
        labels = sorted(mapping, key=mapping.get)
    arrays = dict(
        X=np.asarray(x, dtype=np.uint8),
        y=np.asarray(y, dtype=np.int32),
        feature_names=np.asarray(names, dtype=str),
        label_names=np.asarray(labels, dtype=str),
    )
    if matrix_digest(arrays) != catalog[args.dataset]["array_sha256"]:
        raise ValueError(
            "The encoded rows, columns or labels differ from the paper's input. Check the source version and row order."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / (args.dataset + ".npz")
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(
        f"{target.name}: {x.shape[0]} rows, {x.shape[1]} binary predictors; benchmark contents verified"
    )


if __name__ == "__main__":
    main()
