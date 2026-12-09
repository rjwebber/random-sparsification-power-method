"""Combine the all-column upper certificate with the preceding-step witness.

Q is the exact rational, uniform-column Notre Dame transition, not a
floating-point matrix declared stochastic by normalization.  Approximation
parameters are finite binary numbers, and every approximation defect is
included in the first-hitting bound.  No eigenvalue-accuracy assumption is
used.  Scalar certificate arithmetic is rational or rounded outwards.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import math
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / 'notre-dame-repaired-scc-preview/model'
T = 25758
S = int(sys.argv[1]) if len(sys.argv)>1 else 11000
K = T-S
UNIT = F(1, 2**53)


def gamma(operations):
    x = int(operations)*UNIT
    assert x < 1
    return x/(1-x)


def up(x):
    return math.nextafter(float(x), math.inf)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def power_interval(x, exponent):
    """Outward interval for the exact integer power of a positive binary x."""
    lo = hi = 1.
    a = b = float(x)
    while exponent:
        if exponent & 1:
            lo = math.nextafter(lo*a, -math.inf)
            hi = math.nextafter(hi*b, math.inf)
        exponent //= 2
        if exponent:
            a = math.nextafter(a*a, -math.inf)
            b = math.nextafter(b*b, math.inf)
    return lo, hi


def main():
    assert 0 <= S <= T
    meta = json.loads((MODEL/'metadata.json').read_text())
    model_hash = meta['model_hash']
    q_sha = sha(MODEL/'Q.npz')
    assert q_sha == meta['files']['Q.npz']['sha256']
    assert q_sha == sha(ROOT.parent/'notre-dame-repaired-scc-audit/Q.npz')
    q = sparse.load_npz(MODEL/'Q.npz').tocsc()
    n = q.shape[0]
    degree = np.diff(q.indptr)
    assert np.all(degree > 0)
    assert np.array_equal(q.data, np.repeat(1./degree, degree))
    component_count = connected_components(q,directed=True,connection='strong',return_labels=False)
    assert component_count == 1 and np.any(q.diagonal()>0)
    incoming = q.tocsr()
    maximum_indegree = int(np.diff(incoming.indptr).max())
    computed_landmarks = np.load(ROOT/'landmarks/landmarks.npy')
    killed = json.loads((ROOT/'strategy/landmark-certificate-C32.json').read_text())
    landmarks = np.array(killed['landmarks'], dtype=np.int64)
    assert killed['model_hash'] == model_hash
    assert killed['status'] == 'certified' and killed['files']['Q.npz'] == q_sha
    assert killed['total_steps'] <= K and S+K == T
    # A substochastic killed kernel has nonincreasing power norms, so the
    # certified 12288-step bound also applies when K is larger.
    assert np.all(np.diff(computed_landmarks)>0)
    selection = np.searchsorted(computed_landmarks, landmarks)
    assert np.array_equal(computed_landmarks[selection], landmarks)
    eps = F(killed['total_norm_upper'])

    data = np.load(ROOT/'spectral/lowrank-model.npz')
    u, w, lam, pi = (data[key] for key in ['U', 'W', 'lam', 'pi'])
    spectral = json.loads((ROOT/'spectral/lowrank-model.json').read_text())
    assert spectral['model_hash'] == model_hash
    assert spectral['strict_verification_status'] == 'certified'
    assert spectral['strict_verifier_sha256'] == sha(ROOT/'spectral/certify_lowrank.py')
    assert spectral['exact_hull_certificate_sha256'] == sha(ROOT/'witness/hull-exact-integer-certificate.json')
    assert np.array_equal(lam, spectral['lambda_values'])
    assert np.all((lam >= 0) & (lam <= 1))
    all_state = np.load(ROOT/f'landmarks/columns-{S:06d}.npy')
    assert all_state.shape == (n, len(computed_landmarks))
    state = all_state[:,selection]
    assert state.shape == (n, len(landmarks))
    assert np.all(np.isfinite(state)) and np.all(state >= 0)

    # Positive norms are enclosed with the full sequential-sum allowance.
    sum_allowance = 1-gamma(n+4)
    u_norm = [F(float(np.abs(u[:,i]).sum()))/sum_allowance
              for i in range(len(lam))]
    pi_norm = F(float(np.abs(pi).sum()))/sum_allowance
    w_sup = [F(float(np.abs(w[:,i]).max())) for i in range(len(lam))]
    powers = lam**S
    intervals = [power_interval(x, S) for x in lam]
    powers_upper = [F(hi) for lo,hi in intervals]
    power_errors = [max(abs(F(float(powers[i]))-F(lo)),
                        abs(F(hi)-F(float(powers[i]))))
                    for i,(lo,hi) in enumerate(intervals)]

    approximate = pi[:,None] + (u*powers) @ w[landmarks].T
    measured_delta = float(np.abs(state-approximate).sum(axis=0).max())

    # Certified generic forward-error bound for the positive landmark columns.
    # beta bounds one sparse product's induced l1 error relative to exact Q.
    degrees_unique, representatives = np.unique(degree,return_index=True)
    eta = max(abs(F(float(q.data[q.indptr[j]]))*int(d)-1)
              for d,j in zip(degrees_unique,representatives))
    arithmetic = gamma(2*maximum_indegree+8)
    beta = eta+arithmetic*(1+eta)
    r = S*beta
    assert r < 1
    forward_error = r/(1-r)+F(1,10**280)

    # Evaluation of S_S includes scalar powers, products, summation and pi.
    coefficient_norm = pi_norm + sum(u_norm[i]*F(float(abs(powers[i])))*w_sup[i]
                                     for i in range(len(lam)))
    model_eval_error = gamma(2*len(lam)+12)*coefficient_norm
    model_eval_error += sum(u_norm[i]*w_sup[i]*power_errors[i]
                            for i in range(len(lam)))
    # Include subtraction/absolute-value and norm evaluation rounding.  The
    # intentionally wider allowance also encloses the norms used in it.
    distance_eval_error = gamma(4*n+32)*(2+coefficient_norm+F(measured_delta))
    delta = F(measured_delta)/sum_allowance + forward_error
    delta += model_eval_error+distance_eval_error

    # First-hit bound: all columns, including starts already in C.
    right = [F(x) for x in spectral['right_residual_l1']]
    left = [F(x) for x in spectral['left_residual_sup']]
    f = F(spectral['stationary_residual_l1'])
    f += sum(powers_upper[i]*right[i]*w_sup[i] for i in range(len(lam)))
    g = sum(powers_upper[i]*u_norm[i]*left[i] for i in range(len(lam)))
    mass = 1+pi_norm+sum(powers_upper[i]*u_norm[i]*w_sup[i]
                        for i in range(len(lam)))
    remainder = delta+K*f+mass*eps+K*g
    lowrank_diameter = F(spectral[f'diameter_{T}']['lowrank_global_l1_diameter_upper'])
    full_diameter = lowrank_diameter+2*remainder
    alpha_upper = full_diameter/2

    lower = json.loads((ROOT/'witness/mixing-lower-certificate.json').read_text())
    assert lower['status'] == 'certified' and lower['fixture']['status'] == 'passed'
    assert lower['model_hash'] == model_hash and lower['power'] == T-1
    lower_distance = F(lower['exact_pair_l1_distance_lower'])
    assert lower_distance > 1
    passed = full_diameter <= 1
    report = dict(status='certified' if passed else 'upper_bound_not_yet_met',
                  theta=1., model_hash=model_hash, n=n, steps=T,
                  exact_mixing_time=T if passed else None,
                  mixing_time_lower=T,
                  previous_step_pair_distance_lower=float(lower_distance),
                  previous_step_alpha_lower=math.nextafter(float(lower_distance/2),-math.inf),
                  alpha_at_T_upper=up(alpha_upper),
                  all_column_pair_distance_upper=up(full_diameter),
                  lowrank_global_diameter_upper=float(lowrank_diameter),
                  induced_l1_remainder_upper=up(remainder),
                  landmark_steps=S, killed_steps=K, landmark_count=len(landmarks),
                  forward_columns_computed=len(computed_landmarks),
                  measured_landmark_error=measured_delta,
                  landmark_error_upper=up(delta),
                  forward_rounding_error_upper=up(forward_error),
                  model_evaluation_error_upper=up(model_eval_error),
                  distance_evaluation_error_upper=up(distance_eval_error),
                  forward_invariance_allowance=up(K*f),
                  backward_invariance_allowance=up(K*g),
                  survival_allowance=up(mass*eps),
                  killed_survival_upper=float(eps),
                  maximum_indegree=maximum_indegree,
                  coefficient_error_fraction=str(eta),
                  strongly_connected_components=int(component_count),
                  aperiodicity_witness='Existing self-loop in a strongly connected graph',
                  global_scope='All 311369 initial vertices and every pair of columns',
                  proof='For irreducible Q, alpha1(Q^t) is half its column l1 diameter. A preceding-step pair gives the lower bound. The lowrank hull encloses all columns of S_T. First hitting the 32 landmarks gives ||Q^T-S_T||_1 <= delta+K*f+M*epsilon+K*g, including sparse-product, scalar-power, model, and norm rounding. Every pair incurs at most twice this remainder.',
                  files={})
    paths=['certify_exact.py','spectral/lowrank-model.npz',
           'spectral/lowrank-model.json','spectral/hull-enclosure.npz',
           'spectral/build_lowrank.py','spectral/certify_lowrank.py',
           'witness/hull-exact-integer-certificate.json','witness/verify_hull_exact.py',
           'witness/anchor-diameter-exact-integer-certificate.json',
           'witness/verify_anchor_diameter_exact.py',
           'witness/hitting-lowrank-fixture.json','witness/verify_hitting_lowrank_bound.py',
           'witness/hitting-lowrank-bound-audit.md',
           'strategy/landmarks-32.npy',
           'strategy/landmark-certificate-C32.json','strategy/certify_landmarks.py',
           'strategy/killed-survival-4096-C32.npy',
           f'landmarks/columns-{S:06d}.npy','landmarks/landmarks.npy','landmarks/forward.py',
           'witness/mixing-lower-certificate.json','witness/certify_lower.py']
    report['files']={path:sha(ROOT/path) for path in paths}
    report['files']['production_Q.npz']=sha(MODEL/'Q.npz')
    report['files']['production_metadata.json']=sha(MODEL/'metadata.json')
    out=ROOT/'exact-mixing-certificate.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert passed, 'The upper certificate needs refinement; no exact claim made.'


if __name__ == '__main__':
    main()
