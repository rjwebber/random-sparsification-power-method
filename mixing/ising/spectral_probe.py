from pathlib import Path
import json
import time
import numpy as np
from scipy.sparse import coo_matrix, save_npz
from scipy.sparse.linalg import eigsh

root = Path(__file__).parent
start = time.time()
ell = 4
beta = 0.45
field = 0.25
nv = ell * ell
n = 1 << nv
states = np.arange(n, dtype=np.uint32)
spins = (2 * ((states[:, None] >> np.arange(nv)) & 1).astype(np.int16) - 1)
neighbors = []
edges = []
for r in range(ell):
    for c in range(ell):
        i = r * ell + c
        neighbors.append([((r - 1) % ell) * ell + c,
                          ((r + 1) % ell) * ell + c,
                          r * ell + (c - 1) % ell,
                          r * ell + (c + 1) % ell])
        edges += [(i, ((r + 1) % ell) * ell + c),
                  (i, r * ell + (c + 1) % ell)]
energy = -field * spins.sum(axis=1)
energy -= sum(spins[:, i] * spins[:, j] for i, j in edges)
weights = np.exp(-beta * (energy - energy.min()))
pi = weights / weights.sum()
rows = []
cols = []
avalues = []
svalues = []
diagonal = np.ones(n)
for i in range(nv):
    local = field + spins[:, neighbors[i]].sum(axis=1)
    conditional_flip = 1.0 / (1.0 + np.exp(2 * beta * spins[:, i] * local))
    target = states ^ (1 << i)
    flip = conditional_flip / nv
    rows.append(target)
    cols.append(states)
    avalues.append(flip)
    svalues.append(np.sqrt(conditional_flip * (1.0 - conditional_flip)) / nv)
    diagonal -= flip
rows.append(states)
cols.append(states)
avalues.append(diagonal)
svalues.append(diagonal)
row = np.concatenate(rows)
col = np.concatenate(cols)
A = coo_matrix((np.concatenate(avalues), (row, col)), shape=(n, n)).tocsr()
S = coo_matrix((np.concatenate(svalues), (row, col)), shape=(n, n)).tocsr()
save_npz(root / 'A_ising4.npz', A)
save_npz(root / 'S_ising4.npz', S)
np.save(root / 'stationary.npy', pi)
print(json.dumps({'build_seconds': time.time() - start, 'stationary_residual_l1': np.abs(A @ pi - pi).sum(),
                  'pi_min': pi.min(), 'pi_max': pi.max(), 'all_minus_mass': pi[0],
                  'all_plus_mass': pi[-1], 'average_magnetization': float(pi @ (spins.mean(axis=1)))}), flush=True)
values, vectors = eigsh(S, k=24, which='LA', tol=1e-14, maxiter=20000)
order = np.argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]
residual = np.linalg.norm(S @ vectors - vectors * values, axis=0)
np.savez(root / 'eigen_probe.npz', values=values, vectors=vectors, residual=residual)
print(json.dumps({'elapsed_seconds': time.time() - start, 'eigenvalues': values.tolist(),
                  'residual': residual.tolist()}), flush=True)
