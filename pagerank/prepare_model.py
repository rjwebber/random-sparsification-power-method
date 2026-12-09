"""Download pinned SNAP input and reproduce the paper's repaired largest SCC."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent
URL = 'https://snap.stanford.edu/data/web-NotreDame.txt.gz'
N = 325729
SEED = 26692
RAW_SHA256 = 'd4f4916db2b45060d4dde21fca2d6d757f245f4397528f72230eff3bb57e499e'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(source, output):
    if sha(source) != RAW_SHA256:
        raise RuntimeError('SNAP gzip checksum differs from the paper input')
    with gzip.open(source, 'rt') as stream:
        edges = np.loadtxt(stream, dtype=np.int64, comments='#')
    if edges.shape != (1497134, 2) or edges.min() != 0 or edges.max() != N - 1:
        raise RuntimeError('Unexpected original graph dimensions or vertex numbering')
    degree = np.bincount(edges[:, 0], minlength=N)
    dangling = np.flatnonzero(degree == 0)
    sources = np.r_[edges[:, 0], dangling]
    targets = np.r_[edges[:, 1], np.full(len(dangling), SEED)]
    P = sparse.coo_matrix((1. / np.maximum(degree, 1)[sources], (targets, sources)),
                          shape=(N, N)).tocsc()
    P.sort_indices()
    if P.nnz != len(sources):
        raise RuntimeError('Duplicate arcs require a different transition definition')
    _, labels = connected_components(P, directed=True, connection='strong')
    global_ids = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    Q = P[global_ids, :][:, global_ids].tocsc()
    Q.sort_indices()
    internal_degree = np.diff(Q.indptr)
    if np.any(internal_degree == 0):
        raise RuntimeError('The restricted graph contains a dangling column')
    Q.data = np.repeat(1. / internal_degree, internal_degree)
    seed_local = int(np.flatnonzero(global_ids == SEED)[0])
    if Q.shape != (311369, 311369) or Q.nnz != 1607876 or seed_local != 26472:
        raise RuntimeError('Reproduced SCC differs from the paper model')
    output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output / 'Q.npz', Q)
    np.save(output / 'global_ids.npy', global_ids.astype(np.int64))
    np.save(output / 'indptr.npy', Q.indptr.astype(np.int64))
    np.save(output / 'indices.npy', Q.indices.astype(np.int32))
    np.save(output / 'probabilities.npy', Q.data)
    expected = json.loads((ROOT / 'expected-model.json').read_text())
    # NPY arrays pin the scientific operator; the ZIP container of Q.npz can
    # differ between library versions even when its arrays are identical.
    files = {}
    for name in expected['files']:
        path = output / name
        files[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
        if name != 'Q.npz' and files[name] != expected['files'][name]:
            raise RuntimeError('Reproduced array checksum differs: ' + name)
    meta = dict(expected, files=files, source_url=URL,
                preparation='repair dangling columns, largest SCC, internal outgoing renormalization')
    meta['max_column_sum_error'] = float(np.max(np.abs(np.asarray(Q.sum(axis=0)).ravel() - 1)))
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(status='passed', n=Q.shape[0], arcs=Q.nnz, seed_global=SEED,
                seed_local=seed_local, raw_sha256=RAW_SHA256,
                model_hash=expected['model_hash'], original_dangling_vertices=len(dangling),
                all_scientific_array_checksums_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'downloads/web-NotreDame.txt.gz')
    parser.add_argument('--output', type=Path, default=ROOT/'model')
    args = parser.parse_args()
    if not args.source.exists():
        args.source.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.source.with_suffix('.part')
        urllib.request.urlretrieve(URL, temporary)
        if sha(temporary) != RAW_SHA256:
            raise RuntimeError('Downloaded SNAP gzip failed its checksum')
        temporary.replace(args.source)
    print(json.dumps(build(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
