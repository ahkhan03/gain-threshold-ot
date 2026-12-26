"""The transport problems of the experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Problem:
    """Marginals ``a`` and ``b``, cost ``cost`` and regularization ``epsilon``."""

    a: np.ndarray
    b: np.ndarray
    cost: np.ndarray
    epsilon: float
    u0: np.ndarray | None = None
    v0: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def log_kernel(self) -> np.ndarray:
        return -self.cost / self.epsilon


def random_problem(n: int, m: int, epsilon: float, alpha: float, seed: int) -> Problem:
    """Uniform points in the unit square, squared distance, Dirichlet marginals.

    The cost is divided by its median. A small concentration ``alpha`` gives
    concentrated marginals with very small entries.
    """
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(size=(n, 2)), rng.uniform(size=(m, 2))
    a, b = rng.gamma(alpha, size=n), rng.gamma(alpha, size=m)
    cost = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
    return Problem(a / a.sum(), b / b.sum(), cost / np.median(cost), epsilon)


def line_problem(n: int = 32, epsilon: float = 0.1) -> Problem:
    """Two densities with several modes on a line, started at the product plan."""
    x = (np.arange(n) + 0.5) / n

    def bump(center, width):
        return np.exp(-0.5 * ((x - center) / width) ** 2)

    a = 0.02 + 0.9 * bump(0.25, 0.07) + 0.55 * bump(0.68, 0.10)
    b = 0.02 + 0.5 * bump(0.18, 0.05) + 1.0 * bump(0.55, 0.06) + 0.45 * bump(0.85, 0.05)
    a, b = a / a.sum(), b / b.sum()
    cost = (x[:, None] - x[None, :]) ** 2
    cost /= np.median(cost[cost > 0])
    return Problem(a, b, cost, epsilon, np.log(a), np.log(b))


def slow_start_problem(gamma: float, start_range: float) -> Problem:
    """A 2 x 2 problem on which every order of updates needs many updates.

    The optimal potentials are zero and the start has the potential range
    ``start_range``. Any sequence of exact updates needs at least
    ``0.6 (start_range - log 2) / lambda`` updates for a tolerance below ``gamma / 2``.
    """
    delta = gamma / 4.0 * math.exp(-start_range)
    plan = np.array([[0.5 - gamma, gamma], [delta, 0.5 - delta]])
    return Problem(plan.sum(1), plan.sum(0), -np.log(plan), 1.0,
                   np.array([0.0, start_range]), np.array([0.0, -start_range]))


def lower_bound_problem(width: int, rest: float = 1e-30,
                        log_slowness: float = 3.0 + math.log(100.0)) -> Problem:
    """An instance that separates certified local tests from Greenkhorn.

    Rows 1, 2 and columns 1, 2 form a slowly converging block. Of the other cells,
    ``2 width`` join a row and a column whose targets differ by a small amount, so one
    of the two always violates its target. Greenkhorn works on the block only, while
    a uniform draw from the active coordinates spends most updates on these pairs.
    ``info`` holds the tolerance ``tau`` and the index sets.
    """
    n = 8 * width + 2
    p, tau = 1.0 / n, 0.25 / n
    gamma, delta = tau / (6.0 * 0.99), tau / (6.0 * width)
    slow_entry = gamma * math.exp(-log_slowness)
    a, b = np.full(n, p), np.full(n, p)
    b[0], b[1] = p - gamma, p + gamma
    for t in (a, b):
        t[2 : 2 + 4 * width] += delta
        t[2 + 4 * width :] -= delta
    plan = np.full((n, n), rest)
    plan[0, 0], plan[0, 1], plan[1, 1] = p - gamma, slow_entry, p
    high, low = range(2, 2 + 4 * width), range(2 + 4 * width, n)
    decoys = list(zip(high[:width], low[:width])) + list(zip(low[:width], high[:width]))
    for i, j in decoys:
        plan[i, j] = p + delta
    for i in list(high[width:]) + list(low[width:]):
        plan[i, i] = a[i]
    return Problem(a, b, -np.log(plan), 1.0, info={
        "tau": tau, "width": width, "start_plan": plan,
        "block": [0, 1, n, n + 1],
        "decoys": [i for i, _ in decoys] + [n + j for _, j in decoys]})


def grid_cost(side: int, metric: str = "squared") -> np.ndarray:
    """Distances between the pixels of a square image, divided by their median."""
    x = np.array([[i, j] for i in range(side) for j in range(side)], dtype=float)
    d = x[:, None, :] - x[None, :, :]
    cost = (d**2).sum(axis=2) if metric == "squared" else np.abs(d).sum(axis=2)
    return cost / float(np.median(cost[cost > 0]))


def image_marginal(image: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    """Gray values plus a small floor, normalized."""
    h = image.astype(float).ravel() + floor
    return h / h.sum()
