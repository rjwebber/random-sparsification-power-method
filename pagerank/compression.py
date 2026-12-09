"""Mass-preserving sparsification for the paper's numerical experiments.

``compress(y, m, randomized)`` is a Numba dispatcher, so it can be called
directly from a compiled iteration loop.  It returns two one-dimensional
arrays ``(indices, values)`` of length ``min(m, nnz(y))``.  Input ``y`` must
be a finite nonnegative float64 vector and ``1 <= m <= len(y)``.  Its total
mass need not be one; the operator preserves the supplied mass.

The deterministic method breaks exact cutoff ties by the lowest original
coordinate index.  Random sparsification preserves the large coordinates
and uses ordered pivotal sampling, visiting fractional coordinates in
increasing index order.  This gives the inclusion probabilities in the
paper, a fixed output size, and nonpositive pairwise inclusion covariances.
It is not weighted ``choice(..., replace=False)`` or systematic sampling.

Call ``seed_compression(seed)`` once at the start of each trajectory.
Numba's random generator has separate state from Python's NumPy generator.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def seed_compression(seed):
    """Seed the Numba RNG once, outside the iteration loop."""
    np.random.seed(seed)


@njit(cache=True)
def compress(y, m, randomized):
    """Return sparse indices and values after deterministic or pivotal compression."""
    n = y.size
    if m < 1 or m > n:
        raise ValueError("m must lie between one and len(y)")

    nonzeros = 0
    total = 0.0
    for i in range(n):
        value = y[i]
        if value < 0.0 or not np.isfinite(value):
            raise ValueError("y must be finite and nonnegative")
        if value > 0.0:
            nonzeros += 1
            total += value

    if nonzeros <= m:
        indices = np.empty(nonzeros, dtype=np.int64)
        values = np.empty(nonzeros, dtype=np.float64)
        j = 0
        for i in range(n):
            if y[i] > 0.0:
                indices[j] = i
                values[j] = y[i]
                j += 1
        return indices, values

    # One linear-time selection; no full sorting or dense output vector.
    # All exactly preserved entries of random compression belong to this
    # top-m portion, so subsequent threshold refinement scans only m values.
    partitioned = np.partition(y, n - m)
    top_start = n - m

    if not randomized:
        cutoff = partitioned[top_start]
        greater = 0
        for i in range(n):
            if y[i] > cutoff:
                greater += 1
        ties_left = m - greater
        indices = np.empty(m, dtype=np.int64)
        values = np.empty(m, dtype=np.float64)
        removed_mass = 0.0
        count = 0
        for i in range(n):
            value = y[i]
            keep = value > cutoff
            if value == cutoff and ties_left > 0:
                keep = True
                ties_left -= 1
            if keep:
                indices[count] = i
                values[count] = value
                count += 1
            else:
                removed_mass += value
        extra = removed_mass / m
        for j in range(m):
            values[j] += extra
        return indices, values

    # Water filling finds the common sampled weight a.  The preserved set
    # grows monotonically, and only the already selected top m can enter it.
    base_tail_mass = 0.0
    for j in range(top_start):
        base_tail_mass += partitioned[j]
    cutoff = total / m
    preserved = -1
    visited_counts = np.zeros(m, dtype=np.uint8)
    while True:
        new_preserved = 0
        # Sum the small entries directly: total - preserved_mass loses
        # relative accuracy once the preserved head contains nearly all mass.
        tail_mass = base_tail_mass
        for j in range(top_start, n):
            value = partitioned[j]
            if value >= cutoff:
                new_preserved += 1
            else:
                tail_mass += value
        needs_fallback = new_preserved >= m
        new_cutoff = cutoff
        if not needs_fallback:
            new_cutoff = tail_mass / (m - new_preserved)
            if new_preserved == preserved:
                cutoff = new_cutoff
                break
            needs_fallback = visited_counts[new_preserved] != 0
        if needs_fallback:
            # A repeated nonconsecutive count repeats its next threshold:
            # the original floating-point iteration would cycle forever.
            # Keep all successful fast paths and RNG calls unchanged.
            top = np.sort(partitioned[top_start:])
            prefix = np.empty(m + 1)
            prefix[0] = base_tail_mass
            for k in range(m):
                prefix[k+1] = prefix[k] + top[k]
            found = False
            for k in range(m, 0, -1):
                candidate = prefix[k] / k
                # At an endpoint, entries equal to the sampled weight may
                # equivalently be preserved or sampled with probability one.
                # The non-strict lower comparison also accepts a threshold
                # rounded onto that endpoint; insisting on strict inequality
                # can reject every k when a positive tail is below one ulp.
                if top[k-1] <= candidate and (k == m or top[k] >= candidate):
                    cutoff = candidate
                    found = True
                    break
            if not found:
                raise RuntimeError("sorted water filling found no consistent threshold")
            break
        visited_counts[new_preserved] = 1
        preserved = new_preserved
        cutoff = new_cutoff

    indices = np.empty(m, dtype=np.int64)
    values = np.empty(m, dtype=np.float64)
    count = 0
    pivot_index = -1
    pivot_probability = 0.0

    for i in range(n):
        value = y[i]
        if value <= 0.0:
            continue
        if value >= cutoff:
            indices[count] = i
            values[count] = value
            count += 1
            continue

        probability = value / cutoff
        if probability >= 1.0:
            # This can only occur through rounding next to the cutoff.
            indices[count] = i
            values[count] = cutoff
            count += 1
            continue
        if pivot_index < 0:
            pivot_index = i
            pivot_probability = probability
            continue

        pair_sum = pivot_probability + probability
        draw = np.random.random()
        if pair_sum < 1.0:
            if draw >= pivot_probability / pair_sum:
                pivot_index = i
            pivot_probability = pair_sum
        elif pair_sum > 1.0:
            denominator = 2.0 - pair_sum
            if draw < (1.0 - probability) / denominator:
                indices[count] = pivot_index
                values[count] = cutoff
                count += 1
                pivot_index = i
            else:
                indices[count] = i
                values[count] = cutoff
                count += 1
            pivot_probability = pair_sum - 1.0
        else:
            if draw < pivot_probability:
                indices[count] = pivot_index
            else:
                indices[count] = i
            values[count] = cutoff
            count += 1
            pivot_index = -1
            pivot_probability = 0.0

    if pivot_index >= 0:
        # The sum of the target inclusion probabilities is an integer.
        # Floating arithmetic can leave a final probability close to 0 or 1.
        if pivot_probability > 0.5:
            if count >= m:
                raise RuntimeError("pivotal sampling exceeded its output budget")
            indices[count] = pivot_index
            values[count] = cutoff
            count += 1
        if min(pivot_probability, 1.0 - pivot_probability) > 1e-7:
            raise RuntimeError("pivotal probabilities did not sum to an integer")

    if count != m:
        raise RuntimeError("pivotal sampling did not produce exactly m entries")
    return indices, values
