"""Certify exact PageRank mixing time 5 by disjoint four-step supports."""
from pathlib import Path
from fractions import Fraction
import argparse
import json
import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.csgraph import connected_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    q = load_npz(args.model / 'Q.npz').tocsc()
    assert q.shape == (311369, 311369) and q.nnz == 1607876
    assert connected_components(q, directed=True, connection='strong', return_labels=False) == 1
    ids = np.load(args.model / 'global_ids.npy')
    starts = [int(np.flatnonzero(ids == x)[0]) for x in [26692, 253644]]
    assert starts == [26472, 242428]
    supports = []
    for start in starts:
        current = np.array([start], dtype=np.int64)
        for _ in range(4):
            current = np.unique(np.concatenate([
                q.indices[q.indptr[j]:q.indptr[j + 1]] for j in current]))
        supports.append(current)
    assert np.intersect1d(*supports).size == 0
    theta = Fraction(17, 20)
    assert theta ** 4 > Fraction(1, 2) and theta ** 5 < Fraction(1, 2)
    print(json.dumps({'exact_mixing_time': 5, 'theta': str(theta),
                      'four_step_supports_disjoint': True,
                      'lower_at_4': float(theta ** 4), 'upper_at_5': float(theta ** 5)}, indent=2))


if __name__ == '__main__':
    main()
