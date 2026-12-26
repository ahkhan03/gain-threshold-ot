"""Two instances in detail: the order of updates, the dual gap, and batches.

``update_order.csv``  coordinate of every update on a transport problem on a line
``dual_gap.csv``      dual gap against the number of updates on one random instance
``trace_updates.csv`` updates until the tolerance on that instance, 20 seeds
``batches.csv``       marginal error per round when active coordinates are updated together
"""

from common import arguments, parallel, write

import numpy as np

from gain_threshold_ot import (line_problem, optimal_potentials, random_problem, solve,
                               solve_one_side)

RULES = ("greenkhorn", "gain", "uniform", "all")
TAU = 1e-6


def instance():
    return random_problem(64, 64, 0.08, 0.1, 3000)


def gap_function(problem):
    """Dual gap of a plan, accurate down to very small gaps."""
    u, v = optimal_potentials(problem)
    log_opt = u[:, None] + v[None, :] + problem.log_kernel
    opt = np.exp(log_opt)

    def gap(log_plan):
        d = log_plan - log_opt
        small = np.abs(d) < 1e-2
        x = np.where(small, d, 0.0)
        series = x * x * (0.5 + x * (1 / 6 + x * (1 / 24 + x * (1 / 120 + x / 720))))
        return float((opt * np.where(small, series, np.expm1(d) - d)).sum())
    return gap


def traced(rule, seed):
    problem = instance()
    r = solve(problem, rule, TAU, [21, seed], observe=gap_function(problem))
    return r.updates, r.trace["observed"]


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()

    line = line_problem()
    rows = []
    for rule in RULES[:3]:
        r = solve(line, rule, 0.05, 0)
        rows += [{"rule": rule, "update": t + 1, "coordinate": int(k)}
                 for t, k in enumerate(r.order)]
    write(rows, args.out / "update_order.csv")

    seeds = 3 if args.quick else 20
    specs = [(r, s) for r in RULES for s in range(1 if r == "greenkhorn" else seeds)]
    runs = parallel(traced, specs, args.jobs)
    write([{"rule": r, "seed": s, "updates": n} for (r, s), (n, _) in zip(specs, runs)],
          args.out / "trace_updates.csv")
    write([{"rule": r, "seed": s, "updates": int(t), "dual_gap": float(gap[t])}
           for (r, s), (n, gap) in zip(specs, runs) if s < 3
           for t in np.unique(np.linspace(0, n, 150).astype(int))],
          args.out / "dual_gap.csv")

    rows, problem = [], instance()
    for name, batch, both in (("one", 1, False), ("eight", 8, False),
                              ("one side", None, False), ("both sides", None, True)):
        r = solve_one_side(problem, batch, TAU, [216, 64 if batch is None else batch],
                           both_sides=both, max_rounds=400 if both else 200_000)
        size = np.append(r.trace["size"], 0)
        keep = np.unique(np.linspace(0, size.size - 1, 300).astype(int))
        done = np.concatenate([[0], np.cumsum(r.trace["size"])])
        rows += [{"schedule": name, "round": int(t), "updates": int(done[t]),
                  "error": float(r.trace["error"][t])} for t in keep]
    write(rows, args.out / "batches.csv")
