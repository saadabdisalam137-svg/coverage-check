import sys
from pathlib import Path

import pytest

from coverage_check import coverage, monte_carlo_error

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from coin import coin_coverage, fit, fit_wilson  # noqa: E402


def test_interval_matches_hand_calculation():
    assert fit(50, 100) == pytest.approx((0.402, 0.598))


def test_fair_coin_with_many_flips_is_close_to_95_percent():
    assert coin_coverage(0.5, 1000) == pytest.approx(0.95, abs=0.02)


def test_rare_event_with_few_flips_fails():
    assert coin_coverage(0.05, 20) < 0.75


def test_intervals_that_always_or_never_work():
    def simulate(rng):
        return None

    assert coverage(simulate, lambda _: (0, 1), 0.5, n_runs=10) == 1
    assert coverage(simulate, lambda _: (2, 3), 0.5, n_runs=10) == 0


def test_monte_carlo_error():
    assert monte_carlo_error(0.5, 100) == pytest.approx(0.05)


def test_zero_heads_breaks_wald_but_not_wilson():
    assert fit(0, 20) == (0, 0)
    low, high = fit_wilson(0, 20)
    assert low == pytest.approx(0, abs=1e-12)
    assert high == pytest.approx(0.161, abs=0.001)


def test_wilson_fixes_the_rare_event_case():
    assert coin_coverage(0.05, 20, fit=fit_wilson) > 0.90
