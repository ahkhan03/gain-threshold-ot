"""Certified local tests for entropic optimal transport."""

from .bounds import (all_coordinates_bound, chi, dual_value, linear_bound, potential_range,
                     second_singular_value, start_term_lower_bound, sublinear_bound,
                     worst_case_factor)
from .numerics import l1_error, log_gain, psi, psi_inverse
from .problems import (Problem, grid_cost, image_marginal, line_problem, lower_bound_problem,
                       random_problem, slow_start_problem)
from .solvers import (RULES, Result, inactive_interval, marginal_error, optimal_potentials,
                      sinkhorn, solve, solve_explicit, solve_one_side)
from .thresholds import (gain_level, permitted_deviations, uniform_guaranteed_gain,
                         uniform_threshold)

__version__ = "1.0.0"
