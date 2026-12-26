"""The 2 x 2 instances on which every order of updates needs many updates."""

from common import arguments, parallel, write

import numpy as np

from gain_threshold_ot import (second_singular_value, slow_start_problem, solve,
                               start_term_lower_bound)

RULES = ("greenkhorn", "gain", "uniform", "all")


def run(gamma, start_range, seeds):
    problem = slow_start_problem(gamma, start_range)
    sigma2 = second_singular_value(problem, np.zeros(2), np.zeros(2))
    return [{"gamma": gamma, "start_range": start_range, "lambda": 1.0 - sigma2,
             "rule": rule, "seed": s,
             "updates": solve(problem, rule, gamma / 4.0, [215, s]).updates,
             "lower_bound": start_term_lower_bound(start_range, sigma2)}
            for rule in RULES for s in range(1 if rule == "greenkhorn" else seeds)]


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    ranges = (1.0, 4.0, 11.0) if args.quick else (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0, 20.0)
    specs = [(g, R, 3 if args.quick else 20) for g in (1 / 8, 1 / 32, 1 / 128) for R in ranges]
    blocks = parallel(run, specs, args.jobs)
    write([r for b in blocks for r in b], args.out / "start_term.csv")
