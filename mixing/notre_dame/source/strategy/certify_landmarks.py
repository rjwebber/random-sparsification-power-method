"""Certify a small killed-survival norm by a positive-product error bound."""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import math
import time
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent/'notre-dame-repaired-scc-preview/model'
Q = sparse.load_npz(MODEL/'Q.npz').tocsc()
degree = np.diff(Q.indptr)
assert np.all(degree > 0)
assert np.array_equal(Q.data, np.repeat(1./degree, degree))
meta = json.loads((MODEL/'metadata.json').read_text())
assert meta['model_hash'] == '7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'
C = np.load(ROOT/'strategy/landmarks-32.npy')
assert len(C) == 32 and len(np.unique(C)) == 32
QT = Q.T.tocsr()
alive = np.ones(Q.shape[0]); alive[C] = 0
v = alive.copy()
k = 4096
started = time.monotonic()
for t in range(k):
    v = alive * (QT @ v)

# Products use stored fl(1/d_j).  One input rounding, multiplication,
# and <=d_j sequential additions are covered by gamma_(d_max+4).
# Gradual-underflow absolute error is bounded by d_max*eta per step.
u = Fraction(1, 2**53)
eta = Fraction(1, 2**1074)
D = int(degree.max())
operations = D + 4
gamma = operations*u/(1-operations*u)
assert k*gamma < 1
beta = (Fraction(float(v.max())) + k*D*eta)/(1-k*gamma)
epsilon = beta**3
def up(x):
    return math.nextafter(float(x), math.inf)
np.save(ROOT/'strategy/killed-survival-4096-C32.npy',v)
report = dict(status='certified',model_hash=meta['model_hash'],
    landmarks=C.tolist(),landmark_count=len(C),block_steps=k,blocks=3,
    total_steps=3*k,computed_survival_max=float(v.max()),
    argmax=int(v.argmax()),block_norm_upper=up(beta),
    total_norm_upper=up(epsilon),max_outdegree=D,gamma_operations=operations,
    unit_roundoff=float(u),gamma_upper=up(gamma),
    operator='K = J Q J, J=diag(1 outside C); exact Q has uniform 1/outdegree columns',
    proof='Positive-products with gradual underflow give vhat_k >= (1-gamma)^k (K.T)^k 1 - k*d_max*eta. Bernoulli gives (1-gamma)^k >= 1-k*gamma. Thus ||K^k||_1 <= beta. Submultiplicativity yields ||K^(3k)||_1 <= beta^3.',
    elapsed_seconds=time.monotonic()-started,
    files={'landmarks-32.npy':hashlib.sha256((ROOT/'strategy/landmarks-32.npy').read_bytes()).hexdigest(),
           'Q.npz':hashlib.sha256((MODEL/'Q.npz').read_bytes()).hexdigest()})
(ROOT/'strategy/landmark-certificate-C32.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
