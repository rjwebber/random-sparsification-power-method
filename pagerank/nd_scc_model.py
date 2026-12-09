"""Frozen Notre Dame largest SCC of the dangling-repaired transition.

IDs here are local and ordered by original global ID. Both theta values use
the identical conditional transition Q, with uniform internal outgoing edges.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from numba import njit
from scipy import sparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'model'
N = 311369
SEED = 26472
SEED_GLOBAL = 26692
MODEL_HASH = '7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'
INDPTR = np.load(DATA / 'indptr.npy', mmap_mode='r')
INDICES = np.load(DATA / 'indices.npy', mmap_mode='r')
PROBS = np.load(DATA / 'probabilities.npy', mmap_mode='r')

@njit(cache=True)
def _sparse_product(ids, values, theta, seed, indptr, indices, probabilities):
    count = 0
    for j in ids:
        count += indptr[j + 1] - indptr[j]
    expanded_ids = np.empty(count + 1, dtype=np.int64)
    expanded = np.empty(count + 1)
    position = 0
    total = 0.
    for k in range(len(ids)):
        vertex = ids[k]
        total += values[k]
        for edge in range(indptr[vertex], indptr[vertex + 1]):
            expanded_ids[position] = indices[edge]
            expanded[position] = theta * values[k] * probabilities[edge]
            position += 1
    expanded_ids[count] = seed
    expanded[count] = (1. - theta) * total
    order = np.argsort(expanded_ids, kind='mergesort')
    result_ids = np.empty(count + 1, dtype=np.int64)
    result = np.empty(count + 1)
    used = 0
    position = 0
    while position < count + 1:
        vertex = expanded_ids[order[position]]
        value = 0.
        while position < count + 1 and expanded_ids[order[position]] == vertex:
            value += expanded[order[position]]
            position += 1
        if value > 0:
            result_ids[used] = vertex
            result[used] = value
            used += 1
    return result_ids[:used], result[:used], count

@njit(cache=False)
def sparse_product(ids, values, theta=.85, seed=SEED):
    return _sparse_product(ids, values, theta, seed, INDPTR, INDICES, PROBS)

@njit(cache=True)
def _columns(ids, indptr, indices, probabilities):
    ptr = np.empty(len(ids) + 1, dtype=np.int64)
    ptr[0] = 0
    for k in range(len(ids)):
        ptr[k + 1] = ptr[k] + indptr[ids[k] + 1] - indptr[ids[k]]
    rows = np.empty(ptr[-1], dtype=np.int64)
    weights = np.empty(ptr[-1])
    for k in range(len(ids)):
        left = indptr[ids[k]]
        right = indptr[ids[k] + 1]
        rows[ptr[k]:ptr[k + 1]] = indices[left:right]
        weights[ptr[k]:ptr[k + 1]] = probabilities[left:right]
    return ptr, rows, weights

class Graph:
    N = N
    n = N
    full_n = N
    seed = SEED
    seed_global = SEED_GLOBAL
    model_hash = MODEL_HASH

    def __init__(self):
        self.metadata = json.loads((DATA / 'metadata.json').read_text())
        if self.metadata['model_hash'] != MODEL_HASH or self.metadata['status'] != 'validated':
            raise RuntimeError('Unvalidated or different SCC model')
        self.indptr, self.indices, self.probs = INDPTR, INDICES, PROBS
        self.global_ids = np.load(DATA / 'global_ids.npy', mmap_mode='r')

    def successors_batch(self, ids):
        a = np.asarray(ids, dtype=np.int64)
        if a.ndim != 1 or np.any(a < 0) or np.any(a >= N):
            raise ValueError('Invalid local vertex IDs')
        return _columns(a, self.indptr, self.indices, self.probs)

    def matrix(self):
        return sparse.load_npz(DATA / 'Q.npz')

def self_test():
    graph = Graph()
    for name, record in graph.metadata['files'].items():
        path = DATA / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('Model checksum mismatch: ' + name)
    Q = graph.matrix()
    assert Q.shape == (N, N) and Q.nnz == 1607876
    assert graph.global_ids[SEED] == SEED_GLOBAL
    assert np.max(np.abs(np.asarray(Q.sum(axis=0)).ravel() - 1.)) < 1e-12
    rng = np.random.default_rng(20261201)
    ids = np.unique(np.r_[SEED, rng.integers(N, size=200)]).astype(np.int64)
    values = rng.random(len(ids)); values /= values.sum()
    errors = []
    for theta in [.85, 1.]:
        ii, vv, _ = sparse_product(ids, values, theta, SEED)
        dense = np.zeros(N); dense[ids] = values
        expected = theta * (Q @ dense); expected[SEED] += (1. - theta) * dense.sum()
        observed = np.zeros(N); observed[ii] = vv
        error = float(np.max(np.abs(observed - expected)))
        assert error < 1e-14 and abs(observed.sum() - 1.) < 2e-14
        errors.append(error)
    @njit
    def two_steps(ii, vv):
        for _ in range(2):
            ii, vv, _ = sparse_product(ii, vv, 1., SEED)
        return ii, vv
    ii, vv = two_steps(np.array([SEED], dtype=np.int64), np.ones(1))
    expected = np.zeros(N); expected[SEED] = 1.
    expected = Q @ (Q @ expected)
    observed = np.zeros(N); observed[ii] = vv
    assert np.max(np.abs(observed - expected)) < 3e-16
    return dict(status='passed', model_hash=MODEL_HASH, theta_values=[.85, 1.],
                sparse_dense_max_errors=errors, compiled_outer_loop=True,
                all_columns_checked=N, seed_local=SEED, seed_global=SEED_GLOBAL)

if __name__ == '__main__':
    report = self_test()
    (DATA / 'smoke-test.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
