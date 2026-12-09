"""Rebuild stationary references, or independently recheck the saved vectors."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, spilu
import nd_scc_model as model
from balanced_residual import balanced_residual

ROOT = Path(__file__).resolve().parent
HUB_SHA256 = '38656326f341a3ca0a41c4db5980078fee337a042261c543c4b71bb4d5f899ce'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def certificate(Q, x, theta, hub):
    C = Q.tocsr()
    C.sort_indices()
    residual = balanced_residual(C.indptr, C.indices, C.data, x, theta, model.SEED)
    measured = math.fsum(abs(float(z)) for z in residual)
    mass = math.fsum(float(z) for z in x)
    depth = (int(np.diff(C.indptr).max()) - 1).bit_length()
    u = 2.**-53
    operations = depth + 8
    gamma = operations*u/(1-operations*u)
    allowance = gamma*(2*mass+1)+2*u*measured
    allowance += float(C.nnz+8*model.N)*float(np.nextafter(0., 1.))
    upper = float(np.nextafter(measured+allowance, np.inf))
    mass_error = float(np.nextafter(abs(mass-1)+2*u*mass, np.inf))
    factor = 1/(3/20) if theta == .85 else hub['stationary_residual_factor_upper']
    epsilon = float(np.nextafter(factor*upper+(mass_error if theta == 1. else 0), np.inf))
    return dict(method='fresh balanced incoming residual with gamma(depth+8) rounding allowance',
        measured_l1_residual=measured, rounding_allowance=allowance,
        residual_l1_upper=upper, residual_factor_upper=factor,
        mass_error_upper=mass_error, l1_error_upper=epsilon,
        max_indegree=int(np.diff(C.indptr).max()), pairwise_sum_depth=depth,
        proof='||pi-x||1 <= residual_factor_upper * residual_l1_upper + mass_error_upper; the factor is 1/(1-theta) for theta=.85 and k/delta from the hub certificate for theta=1')


def candidate(Q, theta):
    x = np.zeros(model.N)
    x[model.SEED] = 1.
    for _ in range(500):
        x = theta*(Q@x)
        x[model.SEED] += 1-theta
    if theta == 1.:
        keep = np.arange(model.N) != model.SEED
        B = Q[keep, :][:, keep].tocsc()
        A = (sparse.eye(model.N-1, format='csc')-B).tocsc()
        rhs = Q[keep, model.SEED].toarray().ravel()
        ilu = spilu(A, drop_tol=1e-6, fill_factor=12, diag_pivot_thresh=.1, permc_spec='COLAMD')
        occupation, info = gmres(A, rhs, x0=x[keep]/x[model.SEED],
            M=LinearOperator(A.shape, matvec=ilu.solve), restart=100,
            maxiter=100, rtol=2e-13, atol=1e-15, callback_type='pr_norm')
        if info != 0 or not np.isfinite(occupation).all() or occupation.min() < -1e-12:
            raise RuntimeError('Occupation solver did not provide a valid candidate')
        x[model.SEED] = 1.
        x[keep] = np.maximum(occupation, 0.)
        x /= x.sum()
    C = Q.tocsr()
    C.sort_indices()
    best = x.copy()
    best_residual = np.inf
    for _ in range(129):
        residual = balanced_residual(C.indptr, C.indices, C.data, x, theta, model.SEED)
        measured = math.fsum(abs(float(z)) for z in residual)
        if measured < best_residual:
            best = x.copy()
            best_residual = measured
        x += residual
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-saved', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'output/rebuilt-references')
    parser.add_argument('--hub-certificate', type=Path, default=ROOT/'references/hub-certificate.json')
    args = parser.parse_args()
    if sha(args.hub_certificate) != HUB_SHA256:
        raise RuntimeError('The frozen hub minorization certificate changed')
    hub = json.loads(args.hub_certificate.read_text())
    if hub['status'] != 'certified' or hub['model_hash'] != model.MODEL_HASH:
        raise RuntimeError('Uncertified or wrong graph in hub certificate')
    Q = model.Graph().matrix()
    reports = []
    for theta in [.85, 1.]:
        saved = ROOT/'references'/f'theta{round(theta*100):03d}'
        if args.verify_saved:
            meta = json.loads((saved/'manifest.json').read_text())
            if sha(saved/'values.npy') != meta['values']['sha256']:
                raise RuntimeError('Saved reference checksum differs')
            x = np.load(saved/'values.npy')
        else:
            x = candidate(Q, theta)
        if not np.isfinite(x).all() or np.any(x < 0):
            raise RuntimeError('Invalid reference candidate')
        cert = certificate(Q, x, theta, hub)
        if args.verify_saved and cert['l1_error_upper'] > meta['epsilon']*(1+1e-12):
            raise RuntimeError('Fresh residual does not support the saved error bound')
        if not args.verify_saved:
            folder = args.output/f'theta{round(theta*100):03d}'
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder/'values.npy', x)
            meta = dict(status='certified', certified=True, theta=theta, n=model.N,
                model_hash=model.MODEL_HASH, seed=model.SEED, seed_local=model.SEED,
                seed_global=model.SEED_GLOBAL, epsilon=cert['l1_error_upper'],
                certificate=cert, values=dict(path='values.npy', sha256=sha(folder/'values.npy')))
            (folder/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
        reports.append(dict(theta=theta, status='passed', **cert))
    print(json.dumps(dict(status='passed', verify_saved=args.verify_saved, references=reports), indent=2))


if __name__ == '__main__':
    main()
