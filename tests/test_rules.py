"""The thresholds, the gain and the certificate."""

import numpy as np
import pytest

from gain_threshold_ot import (gain_level, l1_error, log_gain, marginal_error,
                               permitted_deviations, psi, psi_inverse, random_problem, solve,
                               uniform_guaranteed_gain, uniform_threshold)

TAU = 1e-4


def gain(rho, p):
    return rho - p - p * np.log(rho / p)


def test_gain_against_deviation():
    p = np.array([0.3, 0.01, 0.5])
    x = np.array([0.1, 0.02, 1e-3])
    assert np.allclose(gain(p + x, p), psi(p, x), rtol=1e-10)
    low = p * 0.4
    assert np.all(gain(p - low, p) > psi(p, low))
    assert np.allclose(np.exp(log_gain(np.log(p + x), np.log(p))), gain(p + x, p), rtol=1e-9)
    assert np.all(psi(p, x) >= x**2 / (2 * (p + x)))
    assert np.all(psi(p, x) <= np.minimum(x**2 / (2 * p), x**2 / (p + x)))


@pytest.mark.parametrize("t", [1e-16, 1e-6, 0.3])
def test_psi_inverse(t):
    p = np.array([1e-12, 1e-3, 0.7])
    assert np.allclose(psi(p, psi_inverse(p, t)), t, rtol=1e-8)


@pytest.mark.parametrize("alpha", [10.0, 0.1])
def test_level(alpha):
    pr = random_problem(30, 40, 0.1, alpha, 1)
    t = gain_level(pr.a, pr.b, TAU)
    p = np.concatenate([pr.a, pr.b])
    assert permitted_deviations(pr.a, pr.b, TAU).sum() == pytest.approx(TAU, rel=1e-9)
    assert TAU**2 / (2 * p.size * (2 + TAU)) <= t <= TAU**2 / (2 * np.sqrt(p).sum() ** 2)
    assert uniform_guaranteed_gain(pr.a, pr.b, TAU) < t


@pytest.mark.parametrize("rule", ["gain", "uniform"])
@pytest.mark.parametrize("alpha", [10.0, 0.1])
def test_certificate(rule, alpha):
    pr = random_problem(20, 25, 0.1, alpha, 2)
    r = solve(pr, rule, TAU, until_quiescent=True)
    assert r.quiescent
    assert marginal_error(pr, r.u, r.v) <= TAU


def test_uniform_certificate_is_sharp():
    a, b = np.array([0.2, 0.8]), np.array([0.5, 0.4, 0.1])
    plan = np.exp(uniform_threshold(TAU)) * np.outer(a, b)
    error = l1_error(np.log(plan.sum(1)), a) + l1_error(np.log(plan.sum(0)), b)
    assert error == pytest.approx(TAU, rel=1e-9)


def test_certificate_is_not_necessary():
    """One row, two columns: a higher common level still guarantees the tolerance."""
    tau = 0.2
    a, b = np.array([1.0]), np.array([0.5, 0.5])
    level = psi(np.array([1.0]), np.array([tau / 2]))[0]
    assert level > gain_level(a, b, tau)
    x = np.linspace(-0.2, 0.2, 801)
    c1, c2 = np.meshgrid(0.5 + x, 0.5 + x)
    sleeping = (gain(c1, 0.5) <= level) & (gain(c2, 0.5) <= level) & (gain(c1 + c2, 1.0) <= level)
    error = abs(c1 - 0.5) + abs(c2 - 0.5) + abs(c1 + c2 - 1.0)
    assert error[sleeping].max() <= tau
