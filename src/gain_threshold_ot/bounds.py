"""The constants and the bounds on the number of updates.

Notation: ``R0`` is the range of the potential error at the start, ``gap0`` the dual gap
at the start, ``error0`` the marginal error at the start, ``N = n + m``,
``lam = 1 - sigma_2`` with the second singular value of the scaled optimal plan.
"""

from __future__ import annotations

import math

import numpy as np

from .numerics import excess
from .problems import Problem


def dual_value(problem: Problem, u, v) -> float:
    """``a.u + b.v - sum_ij P_ij(u, v)``: the dual objective divided by epsilon."""
    return float(problem.a @ u + problem.b @ v
                 - np.exp(u[:, None] + v[None, :] + problem.log_kernel).sum())


def potential_range(u, v, u_opt, v_opt) -> float:
    """Maximum minus minimum of the numbers ``u - u_opt`` and ``v_opt - v``."""
    e = np.concatenate([np.asarray(u) - u_opt, np.asarray(v_opt) - v])
    return float(e.max() - e.min())


def second_singular_value(problem: Problem, u_opt, v_opt) -> float:
    """Second singular value of ``diag(a)^(-1/2) P_opt diag(b)^(-1/2)``."""
    scaled = np.exp(u_opt[:, None] + v_opt[None, :] + problem.log_kernel
                    - 0.5 * np.log(problem.a)[:, None] - 0.5 * np.log(problem.b)[None, :])
    s = np.linalg.svd(scaled, compute_uv=False)
    return float(s[1]) if s.size > 1 else 0.0


def chi(r: float, lam: float) -> float:
    """The decreasing factor of the inequality ``sum_k G_k >= lam chi(R) gap``."""
    if r == 0.0:
        return 1.0
    e = -math.expm1(-r)
    return e * e / (2.0 * float(excess(r)) * (1.0 + lam * e))


def sublinear_bound(N: int, R0: float, error0: float, tau: float) -> float:
    """Expected updates until quiescence at the rate ``1/tau``."""
    return N * R0 * (4.0 / tau + 1.0 + max(0.0, math.log(error0 / tau)))


def linear_bound(N: int, R0: float, gap0: float, level: float, sigma2: float) -> float:
    """Expected updates until quiescence at the linear rate, active selection."""
    lam = 1.0 - sigma2
    omega = lam * chi(R0, lam) / N
    if omega * gap0 >= level:
        return (1.0 + math.log(omega * gap0 / level)) / omega
    return gap0 / level


def all_coordinates_bound(N: int, R0: float, level: float, sigma2: float) -> float:
    """Expected updates until quiescence when all coordinates are drawn uniformly."""
    lam = 1.0 - sigma2
    log_term = max(0.0, -math.log(2.0 * math.log1p(level / 2.0)))
    return (1.0 + lam) * N / (2.0 * lam) * (4.0 * R0 + 3.01 * log_term + 4.3)


def start_term_lower_bound(R0: float, sigma2: float) -> float:
    """Updates that every order needs on :func:`~.problems.slow_start_problem`."""
    return 0.6 * (R0 - math.log(2.0)) / (1.0 - sigma2)


def worst_case_factor(N: int) -> float:
    """Worst-case factor over Greenkhorn for certified local tests, ``n = m >= 26``."""
    return (N - 18) / 20.0
