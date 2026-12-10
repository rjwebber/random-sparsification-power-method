"""Original balanced ordinary-power product kernel; numerical loop unchanged."""
from numba import njit

@njit(cache=True)
def advance(indptr, indices, probabilities, x, other, work, steps):
    for iteration in range(steps):
        for row in range(len(x)):
            count = indptr[row+1] - indptr[row]
            for j in range(count):
                edge = indptr[row] + j
                work[j] = probabilities[edge] * x[indices[edge]]
            active = count
            while active > 1:
                pairs = active // 2
                for j in range(pairs):
                    work[j] = work[2*j] + work[2*j+1]
                if active % 2:
                    work[pairs] = work[active-1]
                active = pairs + active % 2
            other[row] = work[0] if count else 0.
        x, other = other, x
    return x, other
