# gain-threshold-ot

Solvers for entropic optimal transport in which every row and column decides from its own
sum whether it needs an update.

Entropic optimal transport is solved by rescaling the rows and columns of a positive matrix
until its marginals match their targets. Sinkhorn updates all rows and then all columns.
Greenkhorn compares all coordinates before every update and takes the one with the largest
gain in the dual objective. Here a coordinate compares its own gain with one fixed level:

- **Test.** A row or column with target `p` and current sum `rho` is active when
  `rho - p - p*log(rho/p) > t*`.
- **Level.** `t*` is computed once, from the marginals and the tolerance.
- **Stop.** When no coordinate is active, the total marginal error is at most the tolerance.

This is companion code to a paper in preparation. It contains the solvers, bounds on the
number of updates, and all experiments with their stored results.

## Install

```bash
git clone https://github.com/ahkhan03/gain-threshold-ot
cd gain-threshold-ot
pip install -e .                       # solvers only: needs NumPy
pip install -e ".[experiments,tests]"  # experiments, figures and tests
```

## Use

```python
import numpy as np
from gain_threshold_ot import Problem, solve, solve_one_side

rng = np.random.default_rng(0)
x, y = rng.random((50, 2)), rng.random((60, 2))
cost = ((x[:, None] - y[None]) ** 2).sum(-1)
a, b = np.full(50, 1 / 50), np.full(60, 1 / 60)
problem = Problem(a, b, cost, epsilon=0.05)

one = solve(problem, "gain", tau=1e-6, until_quiescent=True)  # one update at a time
print(one.updates_total, one.quiescent, one.error)

side = solve_one_side(problem, tau=1e-6)  # all active rows, then all active columns
plan = np.exp(side.u[:, None] + side.v[None, :] - cost / problem.epsilon)
print(side.updates_total, abs(plan.sum(1) - a).sum() + abs(plan.sum(0) - b).sum())
```

`solve` also runs the other rules for comparison: `"greenkhorn"`, `"uniform"` (one common
threshold on `|log(p/rho)|`) and `"all"` (a random draw from all coordinates).

Update one side at a time in practice. Updates of rows do not disturb each other, but a
simultaneous update of rows and columns can oscillate without end.

## Results

`python experiments/summarize.py` prints the numbers below from the files in `results/`.

| Median over the instances | uniform rule | gain-threshold rule |
|---|---|---|
| updates relative to Greenkhorn, 600 random instances | 2.91 | 2.84 |
| the same, concentrated marginals (`alpha = 0.1`) | 7.65 | 5.21 |
| the same, images with 28 x 28 pixels | 11.5 | 6.2 |
| time relative to Greenkhorn, one update at a time | 2.53 | 2.60 |
| time relative to Greenkhorn, one side at a time | 0.27 | 0.27 |

Sinkhorn sweeps take 0.26 times the time of Greenkhorn in the same C program, about as much
as the local rules with updates of one side. Times are for one core.

A local test can need many more updates than Greenkhorn: on the instances of
`lower_bound_problem` the ratio grows from 4 to 27 between 52 and 388 coordinates.

## Run the experiments

Run them from the main folder. Each script writes CSV files to `results/`; `--quick` runs a
small part, `--out` chooses another folder, `--jobs` sets the number of processes.

| Script | Result | Time on 16 cores |
|---|---|---|
| `experiments/random_instances.py` | `random_instances.csv` | 20 minutes |
| `experiments/single_instances.py` | `update_order.csv`, `trace_updates.csv`, `dual_gap.csv`, `batches.csv` | 1 minute |
| `experiments/lower_bound.py` | `lower_bound.csv` | 1 minute |
| `experiments/start_term.py` | `start_term.csv` | under 1 minute |
| `experiments/images.py --mnist mnist.npz` | `images.csv` | 1 minute |
| `experiments/running_time.py` | `running_time.csv` | 10 minutes, idle machine, needs gcc |
| `experiments/summarize.py` | the numbers above | seconds |
| `experiments/make_figures.py` | plots in `figures/` | seconds |

All random numbers are seeded, so the numbers of updates are reproducible. Greenkhorn breaks
near-ties by rounding; another processor or NumPy version can change its counts slightly.
Running times depend on the machine.

`mnist.npz` is the file of the Keras data sets, with the arrays `x_train` and `y_train`. It
is not included. Without `--mnist` the script runs the 8 x 8 digits of scikit-learn only.

## Layout

```
src/gain_threshold_ot/   thresholds, solvers, test problems, bounds
experiments/             one script per experiment; running_time.c is the timed program
results/                 stored results as CSV
tests/                   pytest -q, a few seconds
```

## License

Apache License 2.0, see [LICENSE](LICENSE). To cite the software, use
[CITATION.cff](CITATION.cff).
