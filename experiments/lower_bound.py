"""The instances of the lower bound: the ratio to Greenkhorn grows with N.

Every run stops at the tolerance. The sums are computed anew from the plan after every
update. Under the draw from all coordinates every draw counts as an update.
"""

from common import arguments, parallel, write

import numpy as np

from gain_threshold_ot import lower_bound_problem, solve

RULES = ("greenkhorn", "uniform", "gain", "all")


def run(width, rule, seed):
    problem = lower_bound_problem(width)
    tau, N = problem.info["tau"], problem.a.size + problem.b.size
    r = solve(problem, rule, tau, [18, RULES.index(rule), width, seed])
    return {"N": N, "width": width, "rule": rule, "seed": seed, "updates": r.updates,
            "updates_in_block": int(np.isin(r.order, problem.info["block"]).sum()),
            "guaranteed_factor": 0.4 * N if rule == "all" else 0.8 * width}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    widths, seeds = ((3, 6), 3) if args.quick else ((3, 6, 12, 24), 20)
    specs = [(w, r, s) for w in widths for r in RULES
             for s in range(1 if r == "greenkhorn" else seeds)]
    write(parallel(run, specs, args.jobs), args.out / "lower_bound.csv")
