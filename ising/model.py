"""Finite Ising heat-bath model in the paper's column-stochastic convention."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.sparse import coo_matrix, save_npz

# This is a reproducibility tolerance, not a mixing-certificate error bound.
# The generated floats involve exp(), a 65,536-term positive normalization,
# and 16 subtractions for a diagonal entry. Accurate libm implementations
# and NumPy reduction kernels can differ by a few ulps across platforms.
# 64 eps is a strict componentwise relative allowance (about 1.42e-14).
MODEL_RTOL = 64 * np.finfo(np.float64).eps


def build_model(ell=4, beta=.45, field=.25):
    """Return (A, Gibbs vector, magnetization), using binary spin indexing.

    Vertex (r,c) is bit r*ell+c; a zero bit is spin -1. Periodic edges
    are distinct undirected edges, so the 2x2 example has degree two.
    For ell=4 the arithmetic and sparse ordering match the original archive.
    """
    if ell < 2:
        raise ValueError("ell must be at least two")
    nv = ell * ell
    if nv > 20:
        raise ValueError("this explicit reference builder supports at most 20 spins")
    n = 1 << nv
    states = np.arange(n, dtype=np.uint32)
    spins = 2 * ((states[:, None] >> np.arange(nv)) & 1).astype(np.int16) - 1
    neighbors, edges, edge_set = [], [], set()
    for r in range(ell):
        for c in range(ell):
            i = r * ell + c
            adjacent = [((r - 1) % ell) * ell + c,
                        ((r + 1) % ell) * ell + c,
                        r * ell + (c - 1) % ell,
                        r * ell + (c + 1) % ell]
            neighbors.append(list(dict.fromkeys(adjacent)))
            for j in [((r + 1) % ell) * ell + c,
                      r * ell + (c + 1) % ell]:
                key = tuple(sorted([i, j]))
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append((i, j))
    energy = -field * spins.sum(axis=1)
    energy -= sum(spins[:, i] * spins[:, j] for i, j in edges)
    weights = np.exp(-beta * (energy - energy.min()))
    target = weights / weights.sum()
    rows, cols, values = [], [], []
    diagonal = np.ones(n)
    for i in range(nv):
        local = field + spins[:, neighbors[i]].sum(axis=1)
        flip = 1. / (1. + np.exp(2 * beta * spins[:, i] * local)) / nv
        rows.append(states ^ (1 << i)); cols.append(states); values.append(flip)
        diagonal -= flip
    rows.append(states); cols.append(states); values.append(diagonal)
    # Match the original coo -> csr -> csc conversion used by the experiments.
    A = coo_matrix((np.concatenate(values),
                   (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr().tocsc()
    observable = np.array([(2 * int(i).bit_count() - nv) / nv for i in range(n)])
    return A, target, observable


def matrix_latex(A):
    """Figure 2 array entries: blank zeros, hundredths, IBM blue shading."""
    if A.shape != (16,16):
        raise ValueError("Figure 2 requires ell=2")
    # The paper labels its four vertices cyclically around the square,
    # whereas the general builder uses row-major vertex labels.
    states = np.arange(16)
    permutation = (states & 3) | ((states & 4) << 1) | ((states & 8) >> 1)
    dense = A.toarray()[np.ix_(permutation,permutation)]
    lines = [r"\begin{array}{*{16}{c}}"]
    for row in dense:
        values = ["" if value == 0 else
                  rf"\shadeentry{{{round(70*round(value,2))}}}{{{value:.2f}}}" for value in row]
        lines.append(" & ".join(values) + r" \\")
    lines.append(r"\end{array}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ell", type=int, default=4)
    parser.add_argument("--beta", type=float, default=.45)
    parser.add_argument("--field", type=float, default=.25)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "generated")
    args = parser.parse_args()
    A, target, observable = build_model(args.ell, args.beta, args.field)
    args.output.mkdir(parents=True, exist_ok=True)
    save_npz(args.output / "A.npz", A)
    np.save(args.output / "stationary.npy", target)
    np.save(args.output / "magnetization.npy", observable)
    if args.ell == 2:
        (args.output / "matrix-entries.tex").write_text(matrix_latex(A))
    metadata = dict(ell=args.ell, beta=args.beta, field=args.field,
                    n=len(target), nnz=A.nnz,
                    stationary_residual_l1=float(np.abs(A @ target - target).sum()),
                    max_column_mass_error=float(np.max(np.abs(A.sum(axis=0) - 1))))
    (args.output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))

if __name__ == "__main__":
    main()
