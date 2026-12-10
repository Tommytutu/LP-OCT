# LP-OCT

LP-OCT provides exact optimization methods for bounded-depth classification
trees with binary features. For a tree $T$, the objective is

$$
J(T)=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\{T(x_i)\neq y_i\}
     +\lambda\,|B(T)|,
$$

where $|B(T)|$ is the number of split nodes and $\lambda\geq 0$ is the
split penalty. The supplied configurations use a maximum depth, allow a branch
to terminate before that depth, and prohibit reuse of a feature along a
root-to-leaf path.

## Methods

| Method | Description |
|---|---|
| `PB-LP` | Solves the reduced path-based LP with Gurobi, using one solver thread. |
| `PB-CG` | Uses the direct DP evaluator at depths 2 and 3. At depths 4 and 5 it solves a restricted master LP and generates columns by pricing conditional subtrees. |
| `PB-DP` | Uses the same direct evaluator at depths 2 and 3. At depths 4 and 5 it computes conditional subtree costs on demand and solves a shortest-path problem over boundary states. |

Each method returns a feasible tree when one is available, a lower bound `LB`,
an upper bound `UB`, a termination status, and solver statistics. `OPT` means
that the method has closed the global optimality gap.

## Requirements

- 64-bit Windows and Python 3.12
- Microsoft Visual C++ runtime
- Gurobi 13 and a valid Gurobi license. Set `GUROBI_HOME` to the Gurobi installation directory.
- NVIDIA GPU and compatible driver for GPU configurations

Create an environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For GPU evaluation, install the additional packages and prepare the CUDA
runtime directory:

```powershell
python -m pip install -r requirements-gpu.txt
python setup_gpu_runtime.py
```

The repository includes the native Windows libraries used by the solvers.

## Command-line usage

All three methods use the same entry point:

```powershell
python run.py --method PB-LP --dataset banknote --depth 4 --penalty 0.01 --output output/lp.json
python run.py --method PB-CG --dataset banknote --depth 4 --penalty 0.01 --output output/cg.json
python run.py --method PB-DP --dataset banknote --depth 4 --penalty 0.01 --output output/dp.json
```

The bundled command line uses the recorded configuration for the selected
dataset, depth, penalty, and method.

Use `--input observations.npz` for your own binary predictors and integer class labels.
Use `--backend cpu` or `--backend gpu` to select the evaluation backend explicitly.

| Argument | Values | Default | Meaning |
|---|---|---:|---|
| `--method` | `PB-LP`, `PB-CG`, `PB-DP` | required | Exact solution method. |
| `--dataset` | one of the 11 bundled names | one input required | Select a benchmark matrix. |
| `--input` | NPZ path | one input required | Supply a matrix and class labels in place of `--dataset`. |
| `--data-dir` | directory | `datasets/` | Location of the named benchmark matrices. |
| `--depth` | `2`, `3`, `4`, `5` | required | Maximum tree depth. |
| `--penalty` | nonnegative number | `0` | Penalty per split. The supplied configurations use 0 and 0.01. |
| `--seconds` | positive number | `600` | Solver time limit in seconds. |
| `--backend` | `cpu`, `gpu` | selected configuration | Backend for cost evaluation. |
| `--threads` | 1–64 | selected configuration | Evaluation workers. |
| `--progress` | JSON path | optional | Write the latest iterate of deep PB-CG. |
| `--output` | new JSON path | required | File for the returned tree and solver information. |

Example with a shorter limit:

```powershell
python run.py --method PB-CG --dataset fico --depth 5 --penalty 0.01 --seconds 120 --output output/fico.json
```

## Model parameters

The core `Problem` object accepts the following modeling parameters:

| Parameter | Meaning | Supplied-run value |
|---|---|---:|
| `X` | Nonempty binary feature matrix. | bundled dataset |
| `y` | Nonnegative integer class labels. | bundled dataset |
| `depth` | Maximum depth, with the root at depth 0. | 2--5 |
| `penalty` | Nonnegative split penalty $\lambda$. | 0 or 0.01 |
| `weights` | Positive observation weights, with default weight $1/n$ per observation. | uniform |
| `early_stop` | Allow a node to predict before maximum depth. | `True` |
| `no_repeat` | Prohibit reuse of a feature on one root-to-leaf path. | `True` |
| `min_leaf` | Minimum number of observations in a leaf. | 0 |
| `allowed` | Optional restrictions on features permitted at individual nodes. | unrestricted |
| `split_costs` | Optional node-specific split costs. | none |
| `preparation_workers` | CPU workers used to prepare feature bitsets. | 1 |

To call deep PB-CG directly from Python, start in the repository root:

```python
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path("engines/deep").resolve()))
from pboct import Problem
from pboct.pb_master import ContractOptions, solve_pb_cg

with np.load("datasets/banknote.npz", allow_pickle=False) as data:
    problem = Problem(
        data["X"],
        data["y"].astype(int),
        depth=4,
        penalty=0.01,
        early_stop=True,
        no_repeat=True,
        min_leaf=0,
    )

options = ContractOptions(threads=8, state_screen=True, gpu_fused_join=True)
result = solve_pb_cg(problem, backend="cpp", time_limit=600, options=options)
```

Use the command-line entry to select PB-DP or load the supplied per-instance settings.

## Computational parameters

- `config/PB-LP.json` contains the explicit LP configurations.
- `config/shallow.json` contains the depth-2 and depth-3 settings shared by PB-DP and PB-CG.
- `config/PB-DP.json` and `config/PB-CG.json` contain the deep GPU configurations.
- `config/PB-CG-cpu.json` contains the deep CPU configurations for PB-CG.

The main computational options are:

| Option | Meaning |
|---|---|
| `backend` | `cpp`, `gpu`, or automatic CPU/GPU selection. |
| `threads` | Number of CPU search workers. |
| `memory_bytes`, `memory_limit_bytes` | Memory budget checked before large allocations. |
| `cap`, `max_columns` | Capacity for explicit states or active master columns. |
| `batch`, `oracle_batch` | Number of conditional states evaluated in one batch. |
| `tail_depth` | Depth of each conditional subtree; the deep configurations use 3. |
| `master_mode` | `cg` for PB-CG and `message` for PB-DP. |
| `cost_mode` | `lazy` evaluates conditional costs when needed; `eager` constructs a complete table. |
| `rmp_every_batches` | Number of pricing batches between restricted-master solves. |
| `state_screen` | Excludes states whose valid bound cannot improve the current solution. |
| `class_bound` | Enables the class-count bound for multiclass data. |
| `gpu_fused_join` | Uses the fused GPU reduction and join path. |
| `gpu_compact_rows` | Allows local row-bitset compaction when it is profitable. |
| `gpu_compact_min_batch` | Minimum batch size for row compaction. |
| `gpu_compact_max_ratio` | Maximum local/global word ratio for row compaction. |
| `gpu_pair_tile` | Pair tile size used by the GPU evaluator. |
| `gpu_bucket_min` | Minimum bucket size for grouped GPU dispatch. |
| `gpu_sync_tiles` | Number of GPU tiles submitted before synchronization. |

The command-line entry selects the configuration by method, dataset, depth and penalty. For a new input, it uses default or dimension-based settings.

## Output

The JSON result includes:

| Field | Meaning |
|---|---|
| `status` | `OPT`, `TIME`, `INFEASIBLE`, or an error/capacity status. |
| `LB` | Valid lower bound on the optimal objective. |
| `UB` | Objective of the returned feasible tree. |
| `tree` | Nested split/leaf representation using `feature`, `left`, `right`, and `label`. |
| `elapsed` | Elapsed solve time in seconds. |
| `stats` | Backend, search, pricing, message, and GPU counters. |
| `backend`, `threads` | Selected evaluation backend and worker count. |

For an optimal run, `LB` and `UB` agree within the solver tolerance. A time-limited
run retains the best feasible tree and the valid lower bound obtained before the
limit.

## Datasets

The repository contains the 11 binary matrices used in the experiments:

| Dataset | Observations | Binary features | Classes |
|---|---:|---:|---:|
| avila | 20,867 | 85 | 12 |
| banknote | 1,372 | 36 | 2 |
| compas | 12,381 | 71 | 2 |
| diabetic | 101,766 | 315 | 3 |
| fico | 10,459 | 159 | 2 |
| give | 150,000 | 57 | 2 |
| htru2 | 17,898 | 72 | 2 |
| letter | 20,000 | 99 | 26 |
| skin | 245,057 | 27 | 2 |
| spambase | 4,601 | 152 | 2 |
| transactions | 786,363 | 131 | 2 |

Each `.npz` file contains `X`, `y`, `feature_names`, and `label_names`. The
predictors are already binarized; the solver does not discretize continuous
features. Provider links available for the datasets are recorded in
`datasets/catalog.json`.

## Source and native libraries

```text
run.py                      common command-line entry
config/                     method and evaluation parameters
datasets/                   benchmark matrices
engines/lp/                 explicit LP
engines/shallow/            shared direct DP evaluator
engines/deep/               deep PB-DP and PB-CG
scripts/                    data preparation and batch runs
CMakeLists.txt              native library build
```

Each engine includes Python interfaces under `pboct/`, prebuilt Windows libraries under
`pboct/_native/`, and C++ and CUDA sources under `native/`. To rebuild, install MSVC
C++ Build Tools, CMake and the Gurobi 13 C++ SDK. After the GPU runtime setup above,
run the following commands from the repository root.

```powershell
$cudaRoot = Join-Path $env:USERPROFILE ".cache/pboct/cuda12_runtime"
cmake -S . -B build -A x64 "-DCUDA_ROOT=$cudaRoot"
cmake --build build --config Release --parallel
```
