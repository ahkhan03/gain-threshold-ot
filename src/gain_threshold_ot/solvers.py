"""Exact coordinate updates under different rules of selection.

Every solver applies the same update: it adds ``log(p_k / rho_k)`` to the potential of
one row or column, whose sum then equals its target. The rules differ in the choice of
the next coordinate:

``greenkhorn``  the coordinate with the largest gain; compares all coordinates
``gain``        a uniform draw from the coordinates whose gain exceeds ``t*``
``uniform``     a uniform draw from the coordinates with ``|log(p/rho)| > log(1+tau/2)``
``all``         a uniform draw from all coordinates, active or not
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .numerics import l1_error, log_gain, logsumexp
from .problems import Problem
from .thresholds import gain_level, uniform_threshold

RULES = ("greenkhorn", "gain", "uniform", "all")


@dataclass
class Result:
    """Outcome of a run.

    ``updates`` counts the updates until the marginal error first is at most ``tau``
    (``None`` if that never happened) and ``updates_total`` all updates of the run.
    ``quiescent`` tells whether the run ended because no coordinate was active.
    """

    u: np.ndarray
    v: np.ndarray
    updates: int | None
    updates_total: int
    error: float
    quiescent: bool
    order: np.ndarray
    trace: dict = field(default_factory=dict)


def marginal_error(problem: Problem, u, v) -> float:
    """Marginal error of the plan of ``(u, v)``, computed from the potentials."""
    log_plan = u[:, None] + v[None, :] + problem.log_kernel
    return (l1_error(logsumexp(log_plan, 1), problem.a)
            + l1_error(logsumexp(log_plan, 0), problem.b))


def activity_test(problem: Problem, rule: str, tau: float):
    """The local test of a rule as a function of the logarithms of the sums."""
    log_p = np.log(np.concatenate([problem.a, problem.b]))
    if rule == "uniform":
        theta = uniform_threshold(tau)
        return lambda log_sum: np.abs(log_p - log_sum) > theta
    level = math.log(gain_level(problem.a, problem.b, tau))
    return lambda log_sum: log_gain(log_sum, log_p) > level


def _largest_gain(direct, log_sum, log_p, tau: float) -> int:
    """The coordinate that Greenkhorn updates, from the gains of the direct formula.

    That formula loses small gains to rounding and can stall below an error of about
    1e-7; for such tolerances the slower :func:`log_gain` takes its place.
    """
    return int(np.argmax(direct if tau >= 1e-7 else log_gain(log_sum, log_p)))


def solve(problem: Problem, rule: str = "gain", tau: float = 1e-6, seed=0, *,
          until_quiescent: bool = False, observe=None,
          max_updates: int = 3_000_000) -> Result:
    """One exact update at a time, in logarithmic form.

    The run stops when the marginal error is at most ``tau``. With
    ``until_quiescent`` a local test runs until no coordinate is active, a stop that
    needs no global error. ``observe(log_plan)`` is called in every state and its
    values are returned in ``trace["observed"]``.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose one of {RULES}")
    a, b = problem.a, problem.b
    n, m = problem.cost.shape
    p = np.concatenate([a, b])
    log_p = np.log(p)
    local = rule in ("gain", "uniform")
    active = activity_test(problem, rule, tau) if local else None
    rng = np.random.default_rng(seed)
    u = np.zeros(n) if problem.u0 is None else problem.u0.copy()
    v = np.zeros(m) if problem.v0 is None else problem.v0.copy()
    log_plan = u[:, None] + v[None, :] + problem.log_kernel
    log_sum = np.concatenate([logsumexp(log_plan, 1), logsumexp(log_plan, 0)])
    order, observed, reached, quiescent = [], [], None, False
    while True:
        if observe is not None:
            observed.append(observe(log_plan))
        if reached is None:
            if l1_error(log_sum[:n], a) + l1_error(log_sum[n:], b) <= tau:
                reached = len(order)
                if not (local and until_quiescent):
                    break
        if local:
            candidates = np.flatnonzero(active(log_sum))
            if candidates.size == 0:
                quiescent = True
                break
        if len(order) >= max_updates:
            break
        if rule == "greenkhorn":
            k = _largest_gain(np.exp(log_sum) - p - p * (log_sum - log_p),
                              log_sum, log_p, tau)
        elif rule == "all":
            k = int(rng.integers(n + m))
        else:
            k = int(candidates[rng.integers(candidates.size)])
        step = float(log_p[k] - log_sum[k])
        if k < n:
            log_plan[k, :] += step
            u[k] += step
            log_sum[n:] = logsumexp(log_plan, 0)
        else:
            log_plan[:, k - n] += step
            v[k - n] += step
            log_sum[:n] = logsumexp(log_plan, 1)
        log_sum[k] += step
        order.append(k)
    return Result(u, v, reached, len(order), marginal_error(problem, u, v), quiescent,
                  np.array(order, dtype=int), {"observed": np.array(observed)})


def solve_one_side(problem: Problem, batch: int | None = None, tau: float = 1e-6, seed=0,
                   *, rule: str = "gain", both_sides: bool = False,
                   until_quiescent: bool = False, max_rounds: int = 200_000) -> Result:
    """Simultaneous updates of active coordinates of one side, alternating sides.

    ``batch`` limits the updates of one round; ``None`` updates all active coordinates
    of the side. ``both_sides`` updates active rows and columns from the same state,
    which does not converge in general. ``trace`` holds the size and error of rounds.
    """
    a, b = problem.a, problem.b
    n, m = problem.cost.shape
    log_p = np.log(np.concatenate([a, b]))
    active = activity_test(problem, rule, tau)
    rng = np.random.default_rng(seed)
    u = np.zeros(n) if problem.u0 is None else problem.u0.copy()
    v = np.zeros(m) if problem.v0 is None else problem.v0.copy()
    errors, sizes, order, reached, quiescent, side = [], [], [], None, False, 0
    while True:
        log_plan = u[:, None] + v[None, :] + problem.log_kernel
        log_sum = np.concatenate([logsumexp(log_plan, 1), logsumexp(log_plan, 0)])
        errors.append(l1_error(log_sum[:n], a) + l1_error(log_sum[n:], b))
        if reached is None and errors[-1] <= tau:
            reached = int(np.sum(sizes))
            if not until_quiescent:
                break
        on = active(log_sum)
        if not on.any():
            quiescent = True
            break
        if len(sizes) >= max_rounds:
            break
        if both_sides:
            chosen = np.flatnonzero(on)
        else:
            sides = (np.flatnonzero(on[:n]), n + np.flatnonzero(on[n:]))
            if sides[side].size == 0:
                side = 1 - side
            chosen = sides[side]
            if batch is not None and chosen.size > batch:
                chosen = rng.choice(chosen, batch, replace=False)
            side = 1 - side
        step = np.zeros(n + m)
        step[chosen] = log_p[chosen] - log_sum[chosen]
        u, v = u + step[:n], v + step[n:]
        sizes.append(chosen.size)
        order.extend(chosen)
    return Result(u, v, reached, int(np.sum(sizes)), errors[-1], quiescent,
                  np.array(order, dtype=int),
                  {"error": np.array(errors), "size": np.array(sizes)})


def solve_explicit(problem: Problem, rule: str = "gain", tau: float = 1e-6, seed=0, *,
                   refresh: int = 64, max_updates: int = 3_000_000):
    """One update at a time on an explicit plan, for large problems.

    One update costs ``O(n + m)`` operations. The sums of the other side are changed by
    differences and computed anew after ``refresh`` updates and before every stop.
    Use :func:`solve` when target masses are extremely small: differences then lose the
    accuracy of the sums. Returns the updates per coordinate, the plan and its error.
    """
    a, b = problem.a, problem.b
    n, m = problem.cost.shape
    p = np.concatenate([a, b])
    plan = np.exp(problem.log_kernel)
    if rule == "greenkhorn":
        low = high = None
    else:
        low, high = inactive_interval(problem, rule, tau)

    def sums():
        return np.concatenate([plan.sum(1), plan.sum(0)])

    s, fresh = sums(), True
    rng = np.random.default_rng(seed)
    count, t = np.zeros(n + m, dtype=np.int64), 0
    while t < max_updates:
        if not fresh and t % refresh == 0:
            s, fresh = sums(), True
        if np.abs(s - p).sum() <= tau:
            if fresh:
                break
            s, fresh = sums(), True
            continue
        if rule == "greenkhorn":
            k = _largest_gain(s - p + p * np.log(p / s), np.log(s), np.log(p), tau)
        else:
            on = np.flatnonzero((s < low) | (s > high))
            if on.size == 0:
                s = sums()
                on = np.flatnonzero((s < low) | (s > high))
                if on.size == 0:
                    break
            k = int(on[rng.integers(on.size)])
        factor = p[k] / s[k]
        if k < n:
            s[n:] += (factor - 1.0) * plan[k]
            plan[k] *= factor
        else:
            s[:n] += (factor - 1.0) * plan[:, k - n]
            plan[:, k - n] *= factor
        s[k] = p[k]
        count[k] += 1
        t += 1
        fresh = False
    error = math.fsum(np.abs(plan.sum(1) - a)) + math.fsum(np.abs(plan.sum(0) - b))
    return count, plan, error


def inactive_interval(problem: Problem, rule: str, tau: float):
    """The interval of sums that a coordinate keeps without an update."""
    p = np.concatenate([problem.a, problem.b])
    if rule == "uniform":
        theta = uniform_threshold(tau)
        return p * math.exp(-theta), p * math.exp(theta)
    level, log_p, ends = math.log(gain_level(problem.a, problem.b, tau)), np.log(p), []
    for sign in (-1.0, 1.0):
        inner, outer = np.zeros_like(p), np.full_like(p, sign * 60.0)
        for _ in range(90):
            mid = 0.5 * (inner + outer)
            out = log_gain(log_p + mid, log_p) > level
            outer, inner = np.where(out, mid, outer), np.where(out, inner, mid)
        ends.append(p * np.exp(inner))
    return ends[0], ends[1]


def sinkhorn(problem: Problem, tau: float = 1e-6, max_sweeps: int = 1_000_000,
             check_every: int = 1, v0=None):
    """Sinkhorn sweeps (all rows, then all columns): ``(u, v, sweeps, error)``."""
    log_a, log_b, log_k = np.log(problem.a), np.log(problem.b), problem.log_kernel
    v = np.zeros(log_b.size) if v0 is None else np.array(v0, dtype=float)
    best, stale = math.inf, 0
    for sweep in range(1, max_sweeps + 1):
        u = log_a - logsumexp(log_k + v[None, :], 1)
        v = log_b - logsumexp(log_k + u[:, None], 0)
        if sweep % check_every == 0 or sweep == 1:
            error = marginal_error(problem, u, v)
            if error <= tau:
                break
            stale = 0 if error < 0.999 * best else stale + 1
            best = min(best, error)
            if stale >= 500:  # the accuracy of double precision is reached
                break
    return u, v, sweep, error


def optimal_potentials(problem: Problem, tau: float = 1e-12):
    """Potentials of the optimal plan to the accuracy of double precision."""
    u, v, _, _ = sinkhorn(problem, tau, check_every=20)
    return u, v
