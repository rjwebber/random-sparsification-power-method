"""Deterministic row-parallel sparse/dense multiplication, no fastmath."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def product(ptr, indices, weights, x):
    answer = np.zeros_like(x)
    for i in prange(len(ptr)-1):
        for edge in range(ptr[i], ptr[i+1]):
            j = indices[edge]
            p = weights[edge]
            for c in range(x.shape[1]):
                answer[i,c] += p*x[j,c]
    return answer


if __name__ == '__main__':
    from pathlib import Path
    from scipy import sparse
    from numba import set_num_threads
    import time
    root = Path(__file__).resolve().parents[2]
    q = sparse.load_npz(root/'notre-dame-repaired-scc-preview/model/Q.npz').tocsr()
    c = np.load(Path(__file__).parent/'landmarks.npy')
    x = np.zeros((q.shape[0], len(c)))
    x[c,np.arange(len(c))] = 1.
    set_num_threads(4)
    out = product(q.indptr,q.indices,q.data,x)
    expected = q@x
    assert np.array_equal(out, expected)
    for threads in [2,4,8]:
        set_num_threads(threads)
        z = x.copy()
        start = time.monotonic()
        for _ in range(100):
            z = product(q.indptr,q.indices,q.data,z)
        print(dict(threads=threads,seconds100=time.monotonic()-start),flush=True)
