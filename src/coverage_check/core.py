"""Check how often a model's intervals contain the true value."""
import numpy as np


def coverage(simulate, fit, true_value, n_runs=2000, seed=0):
    """Return the fraction of simulated runs whose interval contains true_value.

    simulate(rng) -> data
    fit(data)     -> (low, high)
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_runs):
        low, high = fit(simulate(rng))
        hits += low <= true_value <= high
    return hits / n_runs


def monte_carlo_error(cov, n_runs):
    """Standard error of an estimated coverage, from running finitely many simulations."""
    return np.sqrt(cov * (1 - cov) / n_runs)
