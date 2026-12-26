"""The solvers, the bounds on the number of updates and stored counts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gain_threshold_ot import (all_coordinates_bound, dual_value, gain_level, linear_bound,
                               line_problem, lower_bound_problem, marginal_error,
                               optimal_potentials, potential_range, random_problem,
                               second_singular_value, sinkhorn, slow_start_problem, solve,
                               solve_explicit, solve_one_side, start_term_lower_bound,
                               sublinear_bound, worst_case_factor)

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def test_same_plan_as_sinkhorn():
    pr = random_problem(20, 30, 0.2, 1.5, 3)
    u, v, _, _ = sinkhorn(pr, 1e-10)
    best = np.exp(u[:, None] + v[None, :] + pr.log_kernel)
    for rule in ("greenkhorn", "gain", "uniform"):
        r = solve(pr, rule, 1e-8)
        assert np.abs(np.exp(r.u[:, None] + r.v[None, :] + pr.log_kernel) - best).sum() < 1e-6


def test_greenkhorn_at_a_small_tolerance():
    r = solve(random_problem(20, 20, 0.3, 1.5, 8), "greenkhorn", 1e-10, max_updates=100_000)
    assert r.updates is not None and r.error <= 1.1e-10


def test_explicit_plan_gives_the_same_counts():
    pr = random_problem(20, 20, 0.2, 1.5, 4)
    for rule in ("greenkhorn", "gain", "uniform"):
        count, _, error = solve_explicit(pr, rule, 1e-6, 5)
        assert count.sum() == solve(pr, rule, 1e-6, 5).updates
        assert error <= 1e-6


@pytest.mark.parametrize("alpha", [10.0, 0.1])
def test_upper_bounds(alpha):
    tau = 1e-6
    pr = random_problem(16, 16, 0.2, alpha, 5)
    zero = np.zeros(16), np.zeros(16)
    u, v = optimal_potentials(pr)
    R0, level = potential_range(*zero, u, v), gain_level(pr.a, pr.b, tau)
    gap0 = dual_value(pr, u, v) - dual_value(pr, *zero)
    s2 = second_singular_value(pr, u, v)
    gain = np.mean([solve(pr, "gain", tau, s, until_quiescent=True).updates_total
                    for s in range(3)])
    assert gain <= linear_bound(32, R0, gap0, level, s2)
    assert gain <= sublinear_bound(32, R0, marginal_error(pr, *zero), tau)
    every = np.mean([solve(pr, "all", tau, s).updates for s in range(3)])
    assert every <= all_coordinates_bound(32, R0, level, s2)


def test_slow_start():
    pr = slow_start_problem(1 / 16, 6.0)
    s2 = second_singular_value(pr, np.zeros(2), np.zeros(2))
    assert 1.6 / 16 <= 1 - s2 <= 2.5 / 16
    for rule in ("greenkhorn", "gain", "uniform", "all"):
        assert solve(pr, rule, 1 / 64).updates >= start_term_lower_bound(6.0, s2)


def test_lower_bound_instance():
    pr = lower_bound_problem(3)
    tau, block = pr.info["tau"], pr.info["block"]
    greedy = solve(pr, "greenkhorn", tau)
    assert greedy.updates == 139 and np.isin(greedy.order, block).all()
    local = solve(pr, "gain", tau, 0)
    assert not np.isin(local.order, block).all()
    assert local.updates > worst_case_factor(52) * greedy.updates


def test_updates_of_one_side():
    pr = random_problem(24, 24, 0.1, 1.5, 6)
    r = solve_one_side(pr, None, 1e-6, until_quiescent=True)
    assert r.quiescent and marginal_error(pr, r.u, r.v) <= 1e-6


def test_simultaneous_update_of_both_sides_cycles():
    p = 0.3
    seen = []
    for _ in range(4):
        seen.append(p)
        p = p * (1 / p) * (1 / p)
    assert seen == pytest.approx([0.3, 1 / 0.3, 0.3, 1 / 0.3])


def test_stored_counts():
    pr = line_problem()
    assert [solve(pr, r, 0.05, 0).updates for r in ("greenkhorn", "gain", "uniform")] \
        == [801, 1481, 1707]


def test_compiled_program(tmp_path):
    """The C program and the Python code make the same number of deterministic updates."""
    sys.path.insert(0, str(EXPERIMENTS))
    running_time = pytest.importorskip("running_time")
    try:
        program = running_time.build(tmp_path)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("gcc is not available")
    spec = (32, 48, 0.16, 1.5, 7)
    running_time.write_instance(tmp_path / "p.bin", *spec)
    out = running_time.run_tasks(
        program, [f"{m} 1 1 {tmp_path / 'p.bin'}" for m in running_time.METHODS], tmp_path)
    row = {r["method"]: r for r in out}
    pr = random_problem(*spec)
    assert row["greenkhorn"]["updates"] == solve(pr, "greenkhorn", 1e-6).updates
    assert row["gain_side"]["updates"] == solve_one_side(pr, None, 1e-6).updates
    assert all(r["marginal_error"] <= 1e-6 and r["reached"] for r in out)
