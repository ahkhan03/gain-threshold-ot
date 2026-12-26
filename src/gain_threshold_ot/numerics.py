"""Scalar functions that keep their relative accuracy for very small masses."""

from __future__ import annotations

import numpy as np

_TAYLOR = 1.0 / np.cumprod(np.arange(1.0, 19.0))  # 1/1!, ..., 1/18!


def logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    """``log(sum(exp(x)))`` along one axis."""
    top = np.max(x, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.sum(np.exp(x - safe), axis=axis, keepdims=True)) + safe
    return np.squeeze(out, axis=axis)


def log_gain(log_sum, log_target):
    """``log G`` of the exact update of a row or column.

    ``G = rho - p - p log(rho / p)`` is the increase of the dual objective when a
    coordinate with the sum ``rho`` and the target ``p`` is updated. With
    ``d = log(rho / p)`` it equals ``p (e^d - 1 - d)``. The function returns ``-inf``
    where ``rho == p``.
    """
    log_target = np.asarray(log_target, dtype=float)
    d = np.asarray(log_sum, dtype=float) - log_target
    small, big = np.abs(d) < 0.5, d > 30.0
    x = np.where(small, d, 0.0)
    tail = np.zeros_like(x)
    for k in range(18, 1, -1):
        tail = tail * x + _TAYLOR[k - 1]
    mid = np.where(small | big, 1.0, d)
    with np.errstate(divide="ignore"):
        log_small = 2.0 * np.log(np.abs(x)) + np.log(tail)
        log_mid = np.log(np.expm1(mid) - mid)
    e = np.where(big, d, 31.0)
    log_big = e + np.log1p(-(1.0 + e) * np.exp(-e))
    return log_target + np.where(small, log_small, np.where(big, log_big, log_mid))


def _psi_unit(y):
    """``y - log(1 + y)`` for ``y >= 0`` without cancellation at small ``y``."""
    y = np.asarray(y, dtype=float)
    w = y / (2.0 + y)
    w2 = w * w
    tail = np.zeros_like(w)
    for k in range(14, 0, -1):
        tail = tail * w2 + 1.0 / (2 * k + 1)
    return np.where(y < 0.5, y * w - 2.0 * w * w2 * tail, y - np.log1p(y))


def psi(p, x):
    """``psi_p(x) = x - p log(1 + x/p)``: the gain at the sum ``p + x``."""
    p = np.asarray(p, dtype=float)
    return p * _psi_unit(np.asarray(x, dtype=float) / p)


def psi_inverse(p, t: float):
    """The deviation ``x`` with ``psi_p(x) = t``, by Newton steps from above."""
    p = np.asarray(p, dtype=float)
    s = float(t) / p
    y = s + np.sqrt(s) * np.sqrt(s + 2.0)
    for _ in range(200):
        step = np.maximum((_psi_unit(y) - s) * (1.0 + 1.0 / y), 0.0)
        y = y - step
        if np.all(step <= 3e-15 * y):
            return p * y
    raise RuntimeError("psi_inverse did not converge")


def excess(theta):
    """``h(theta) = theta - 1 + exp(-theta)`` without cancellation."""
    t = np.asarray(theta, dtype=float)
    series = t * t * (0.5 - t * (1 / 6 - t * (1 / 24 - t * (1 / 120 - t / 720))))
    return np.where(np.abs(t) < 1e-2, series, t + np.expm1(-t))


def l1_error(log_sum, target) -> float:
    """``sum |rho - p|`` from the logarithms of the sums."""
    return float(np.sum(target * np.abs(np.expm1(log_sum - np.log(target)))))
