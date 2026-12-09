"""Numerical validation of the paper's deterministic and pivotal compression.

Run with the same Python environment as experiments.py.  This script tests
mass, budget, ties, reproducibility, empirical unbiasedness, and pairwise
negative dependence; it does not substitute for the mathematical proof.
"""

import time
import numpy as np
from numba import njit
from compression import compress, seed_compression


def check_structure(y, m, randomized):
    ix, val = compress(y, m, randomized)
    expected = min(m, np.count_nonzero(y))
    assert len(ix) == expected
    assert len(np.unique(ix)) == expected
    assert np.all((ix >= 0) & (ix < len(y)))
    assert np.all(val > 0)
    assert np.isclose(val.sum(), y.sum(), rtol=2e-12, atol=2e-14)
    return ix, val


def inclusion_probabilities(y, m):
    positive = np.sort(y[y > 0])[::-1]
    if len(positive) <= m:
        return (y > 0).astype(float), 0.0
    for q in range(m):
        cutoff = positive[q:].sum() / (m - q)
        if positive[q] < cutoff:
            return np.minimum(1.0, y / cutoff), cutoff
    raise AssertionError("reference threshold was not found")


@njit(cache=True)
def monte_carlo(y, m, trials, seed):
    seed_compression(seed)
    means = np.zeros(len(y))
    inclusion = np.zeros(len(y))
    joint = np.zeros((len(y), len(y)))
    for _ in range(trials):
        ix, val = compress(y, m, True)
        for a in range(len(ix)):
            i = ix[a]
            means[i] += val[a]
            inclusion[i] += 1
            for b in range(len(ix)):
                joint[i, ix[b]] += 1
    return means / trials, inclusion / trials, joint / trials


def main():
    seed_compression(123)
    rng = np.random.default_rng(73423)
    cases = [
        np.array([.1, .3, .3, .1, .2]),
        np.array([0., .7, 0., .3, 0.]),
        np.zeros(6),
        np.ones(17) / 17,
        np.geomspace(1., 1e-20, 65536),
        rng.random(65536),
    ]
    for y in cases:
        if y.sum() > 0:
            y = y / y.sum()
        budgets = sorted(set([1, min(3, len(y)), min(2000, len(y)),
                              min(50000, len(y)), min(64000, len(y)), len(y)]))
        for m in budgets:
            for randomized in [False, True]:
                for _ in range(5):
                    check_structure(y, m, randomized)
            # Independent full-sort reference, including deterministic ties.
            ix, val = compress(y, m, False)
            top = np.lexsort((np.arange(len(y)), -y))[:min(m, np.count_nonzero(y))]
            top = np.sort(top)
            assert np.array_equal(ix, top)
            if len(top):
                removed = y.sum() - y[top].sum()
                assert np.allclose(val, y[top] + removed / len(top), rtol=2e-12, atol=2e-14)
    print("PASS: support, mass, nonnegativity, identity, and deterministic cutoff ties")

    y = np.array([.60, .16, .08, .06, .04, .03, .02, .01])
    seed_compression(1827)
    sequence = [compress(y, 4, True) for _ in range(20)]
    seed_compression(1827)
    repeated = [compress(y, 4, True) for _ in range(20)]
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
               for a, b in zip(sequence, repeated))
    print("PASS: independent trajectory seed reproducibility")

    trials = 250000
    for y, m in [(np.ones(8) / 8, 3), (y, 4),
                 (np.array([.02, .08, .30, .25, .35]), 1)]:
        pi, cutoff = inclusion_probabilities(y, m)
        mean, marginal, joint = monte_carlo(y, m, trials, 93571 + m)
        variance = np.where(pi < 1, y * (cutoff - y), 0.)
        assert np.all(np.abs(mean - y) <= 6 * np.sqrt(np.maximum(variance, 0) / trials) + 1e-10)
        assert np.all(np.abs(marginal - pi) <= 6 * np.sqrt(pi * (1 - pi) / trials) + 1e-10)
        target = pi[:, None] * pi[None, :]
        allowance = 6 * np.sqrt(target * (1 - target) / trials) + 1e-10
        off_diagonal = ~np.eye(len(y), dtype=bool)
        assert np.all((joint - target)[off_diagonal] <= allowance[off_diagonal])
        print("PASS: Monte Carlo mean, target marginals, and nonpositive pair covariances; m=", m,
              "max_mean_error=", float(np.abs(mean-y).max()))

    # Warm timings exclude initial compilation and show repeated-call costs.
    y = rng.random(65536)
    y /= y.sum()
    for m in [2000, 50000, 64000]:
        for randomized in [False, True]:
            compress(y, m, randomized)
            start = time.perf_counter()
            for _ in range(200):
                compress(y, m, randomized)
            print("TIMING: m=", m, "randomized=", randomized,
                  "milliseconds/call=", (time.perf_counter()-start)*5)


if __name__ == "__main__":
    main()
