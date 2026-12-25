"""Coverage of two 95% intervals for a coin's probability of heads."""
from functools import partial

import numpy as np

from coverage_check import coverage


def simulate(rng, p, n):
    """Flip n coins with probability p of heads. Return the number of heads."""
    return rng.binomial(n, p)


def fit(heads, n):
    """Wald interval, the textbook one: p_hat +/- 1.96 standard errors."""
    p = heads / n
    se = np.sqrt(p * (1 - p) / n)
    return p - 1.96 * se, p + 1.96 * se


def fit_wilson(heads, n, z=1.96):
    """Wilson interval: every p whose own standard error puts p_hat within z of it.

    Wald uses p_hat to compute the standard error, so zero heads gives zero error.
    Wilson uses the candidate p instead, so the interval never collapses.
    """
    p = heads / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def coin_coverage(p, n, n_runs=2000, seed=0, fit=fit):
    return coverage(partial(simulate, p=p, n=n), partial(fit, n=n), p, n_runs, seed)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    flips = [10, 20, 50, 100, 200, 500, 1000]
    for name, method in (("Wald (textbook)", fit), ("Wilson", fit_wilson)):
        plt.plot(flips, [coin_coverage(0.05, n, fit=method) for n in flips], "o-", label=name)
    plt.axhline(0.95, color="grey", ls="--", label="promised")
    plt.xscale("log")
    plt.ylim(0, 1)
    plt.xlabel("number of flips")
    plt.ylabel("how often the interval contains p")
    plt.title("A coin with p = 0.05")
    plt.legend()
    plt.tight_layout()
    plt.savefig("examples/coin.png", dpi=150)
