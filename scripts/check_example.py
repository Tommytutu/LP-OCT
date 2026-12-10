"""Solve one benchmark and verify each returned tree against the observations."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def score(tree, x, y, penalty, depth):
    prediction = np.empty_like(y)
    split_count = 0

    def visit(node, rows, tested):
        nonlocal split_count
        if "label" in node:
            if node["label"] not in classes:
                raise ValueError("Unknown leaf label")
            prediction[rows] = node["label"]
            return
        feature = node["feature"]
        if feature in tested or len(tested) >= depth or not 0 <= feature < x.shape[1]:
            raise ValueError("Invalid split")
        split_count += 1
        left = x[rows, feature] == 0
        visit(node["left"], rows[left], tested | {feature})
        visit(node["right"], rows[~left], tested | {feature})

    classes = set(y)
    visit(tree, np.arange(len(y)), set())
    return np.mean(prediction != y) + penalty * split_count


def main():
    depth, penalty = 4, 0.01
    with np.load(ROOT / "datasets/banknote.npz", allow_pickle=False) as data:
        x, y = data["X"], data["y"]
    with TemporaryDirectory() as folder:
        for method in ("PB-LP", "PB-DP", "PB-CG"):
            output = Path(folder) / f"{method}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--method",
                    method,
                    "--dataset",
                    "banknote",
                    "--depth",
                    str(depth),
                    "--penalty",
                    str(penalty),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            result = json.loads(output.read_text(encoding="utf-8"))
            objective = score(result["tree"], x, y, penalty, depth)
            if (
                result["method"] != method
                or result["status"] != "OPT"
                or max(abs(float(result[k]) - objective) for k in ("LB", "UB")) > 1e-7
            ):
                raise ValueError(f"{method} failed the banknote check")
            print(f"{method}: certified, independently scored objective {objective:.12f}", flush=True)


if __name__ == "__main__":
    main()
