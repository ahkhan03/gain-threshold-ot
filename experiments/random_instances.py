"""600 random instances: updates of the local tests relative to Greenkhorn.

Sizes n = m in {64, 128, 256}, epsilon in {0.02, 0.08, 0.16}, concentrations alpha in
{10, 1.5, 0.1} and 20 seeds, together with three rectangular shapes. The local tests run
until no coordinate is active; the number of updates until the tolerance is recorded on
the way. The full run takes about 20 minutes on 16 cores.
"""

from common import arguments, parallel, write

import numpy as np

from gain_threshold_ot import (dual_value, gain_level, linear_bound, marginal_error,
                               optimal_potentials, potential_range, random_problem,
                               second_singular_value, solve, uniform_guaranteed_gain)

TAU = 1e-6


def specs(quick: bool):
    seeds = range(3000, 3002 if quick else 3020)
    sizes = (64,) if quick else (64, 128, 256)
    out = [(n, n, eps, alpha, s) for n in sizes for eps in (0.02, 0.08, 0.16)
           for alpha in (10.0, 1.5, 0.1) for s in seeds]
    if not quick:
        out += [(n, m, 0.08, 1.5, s) for n, m in ((64, 256), (256, 64), (128, 512))
                for s in seeds]
    return out


def run(n, m, epsilon, alpha, seed):
    problem = random_problem(n, m, epsilon, alpha, seed)
    a, b = problem.a, problem.b
    draw = 97 * seed + 11  # seed of the random selection
    greedy = solve(problem, "greenkhorn", TAU)
    gain = solve(problem, "gain", TAU, draw, until_quiescent=True)
    uniform = solve(problem, "uniform", TAU, draw, until_quiescent=True)

    u, v = optimal_potentials(problem)
    zero = np.zeros(n), np.zeros(m)
    level = gain_level(a, b, TAU)
    R0 = potential_range(*zero, u, v)
    gap0 = dual_value(problem, u, v) - dual_value(problem, *zero)
    sigma2 = second_singular_value(problem, u, v)
    return {
        "n": n, "m": m, "epsilon": epsilon, "alpha": alpha, "seed": seed,
        "greenkhorn_updates": greedy.updates,
        "gain_updates": gain.updates, "gain_updates_quiescent": gain.updates_total,
        "gain_error_over_tau": gain.error / TAU,
        "uniform_updates": uniform.updates,
        "uniform_updates_quiescent": uniform.updates_total,
        "uniform_error_over_tau": uniform.error / TAU,
        "all_quiescent": int(gain.quiescent and uniform.quiescent),
        "smallest_target": float(min(a.min(), b.min())),
        "gain_level": level, "uniform_guaranteed_gain": uniform_guaranteed_gain(a, b, TAU),
        "start_range": R0, "start_gap": gap0,
        "start_error": marginal_error(problem, *zero), "sigma2": sigma2,
        "linear_bound": linear_bound(n + m, R0, gap0, level, sigma2)}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    rows = parallel(run, specs(args.quick), args.jobs)
    write(rows, args.out / "random_instances.csv")
