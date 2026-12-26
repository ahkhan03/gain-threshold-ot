"""The certified local tests: which sums a row or column may keep.

A coordinate is a row or a column of the plan; ``p`` holds all target masses, the
rows first. A rule is certified for the tolerance ``tau`` when the largest deviations
that it permits sum to at most ``tau``: if no coordinate is active, the marginal error
is then at most ``tau``.
"""

from __future__ import annotations

import math

import numpy as np

from .numerics import excess, psi_inverse


def _root_in_log(fn, lo: float, hi: float) -> float:
    """Largest ``t`` with ``fn(t) <= 0`` for an increasing ``fn``, by bisection."""
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mid <= lo or mid >= hi:
            break
        lo, hi = (mid, hi) if fn(mid) <= 0.0 else (lo, mid)
    return lo


def gain_level(a, b, tau: float) -> float:
    """The common level ``t*`` of the gain-threshold rule.

    ``t*`` is the root of ``sum_k psi_inverse(p_k, t) = tau``. It is the largest
    guaranteed gain per update among all certified rules with fixed regions.
    """
    p = np.concatenate([a, b]).astype(float)
    root_sum = float(np.sqrt(p).sum())
    upper = tau**2 / (2.0 * root_sum**2)
    lower = tau**2 / (2.0 * root_sum**2 + 4.0 * p.size * tau)

    def closed_form(t):  # psi_inverse(t) <= closed_form(t) <= psi_inverse(2 t)
        return float((t + np.sqrt(t * t + 2.0 * t * p)).sum()) - tau

    start = _root_in_log(closed_form, lower * (1 - 1e-9), upper * (1 + 1e-9))
    return _root_in_log(lambda t: float(psi_inverse(p, t).sum()) - tau,
                        start * (1 - 1e-9), 2.0 * start * (1 + 1e-9))


def permitted_deviations(a, b, tau: float) -> np.ndarray:
    """Largest deviation ``|rho_k - p_k|`` that the gain-threshold rule permits."""
    return psi_inverse(np.concatenate([a, b]), gain_level(a, b, tau))


def uniform_threshold(tau: float) -> float:
    """Largest certified common threshold on ``|log(p / rho)|``."""
    return math.log1p(tau / 2.0)


def uniform_guaranteed_gain(a, b, tau: float) -> float:
    """Guaranteed gain of one update under the uniform rule."""
    return float(min(np.min(a), np.min(b)) * excess(uniform_threshold(tau)))
