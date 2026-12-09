"""Strictly guarded verification of the saved low-rank power model.

All model arrays are immutable inputs of exact binary floating parameters.
Every operation on a nonnegative error bound is rounded toward +infinity;
all denominators in relative-error allowances are rounded down. The hull
coordinate allowances are independently checked by exact integer arithmetic
in witness/verify_hull_exact.py. Nothing relies on Qhull or ARPACK accuracy.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from scipy import sparse
from numba import njit

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'notre-dame-repaired-scc-audit'
UNIT = 2.**-53
FLOOR = 1.e-280
INF = np.inf

def up(x): return np.nextafter(x,INF)
def add(a,b): return up(np.asarray(a)+np.asarray(b))
def mul(a,b): return up(np.asarray(a)*np.asarray(b))
def div(a,b): return up(np.asarray(a)/np.asarray(b))
def one_minus_lower(x): return np.nextafter(1.-np.asarray(x),-INF)
def gamma(k):
    x=mul(np.asarray(k,dtype=float),UNIT)
    return div(x,one_minus_lower(x))

def sum_upper(x,axis=None):
    x=np.asarray(x)
    assert np.all(x>=0) and np.all(np.isfinite(x))
    length=x.size if axis is None else x.shape[axis]
    return add(div(x.sum(axis=axis),one_minus_lower(gamma(length+2))),FLOOR)

def power_interval(value,exponent):
    lo=hi=1.; a=b=float(value)
    while exponent:
        if exponent&1:
            lo=math.nextafter(lo*a,-math.inf)
            hi=math.nextafter(hi*b,math.inf)
        exponent//=2
        if exponent:
            a=math.nextafter(a*a,-math.inf)
            b=math.nextafter(b*b,math.inf)
    return lo,hi

@njit(cache=True)
def balanced_product(indptr,indices,data,vectors):
    n=len(indptr)-1; r=vectors.shape[1]
    answer=np.zeros((n,r))
    work=np.empty(int(np.max(np.diff(indptr))))
    for i in range(n):
        left,right=indptr[i],indptr[i+1]; size=right-left
        for c in range(r):
            for j in range(size):
                work[j]=data[left+j]*vectors[indices[left+j],c]
            width=size
            while width>1:
                nxt=(width+1)//2
                for j in range(width//2):
                    work[j]=work[2*j]+work[2*j+1]
                if width%2: work[nxt-1]=work[width-1]
                width=nxt
            if size: answer[i,c]=work[0]
    return answer

def residual_bounds(q,a,lam,left=False):
    matrix=q.T.tocsr() if left else q.tocsr()
    prod=balanced_product(matrix.indptr,matrix.indices,matrix.data,a)
    degree=np.diff(matrix.indptr)
    unique_degree,inverse=np.unique(degree,return_inverse=True)
    depth=np.array([(int(d)-1).bit_length() if d else 0 for d in unique_degree])[inverse]
    # An upper bound on the exact positive dot product of the stored binary
    # Q coefficients and |a|. Standard sequential summation is allowed here.
    positive=matrix@abs(a)
    positive=add(div(positive,one_minus_lower(gamma(degree[:,None]+3))),FLOOR)
    # Balanced dot: one multiplication and ceil(log2 degree) additions per
    # term. Encoding the exact rational coefficient adds another rounding.
    product_error=mul(gamma(depth[:,None]+3),positive)
    product_lambda=a*lam[None,:]
    computed_defect=abs(prod-product_lambda)
    # Explicit subtraction and lambda-multiplication error, independently
    # bounded instead of being silently absorbed in a spare gamma factor.
    defect_upper=div(computed_defect,one_minus_lower(UNIT))
    multiply_error=mul(gamma(1),abs(product_lambda))
    bound=add(add(add(defect_upper,product_error),multiply_error),FLOOR)
    return up(bound.max(axis=0)) if left else sum_upper(bound,axis=0)

q=sparse.load_npz(BASE/'Q.npz').tocsc()
degree=np.diff(q.indptr)
assert np.all(degree>0)
assert np.array_equal(q.data,np.repeat(1./degree,degree))
model=np.load(ROOT/'lowrank-model.npz')
u,w,lam,pi=(model[k] for k in ['U','W','lam','pi'])
assert all(np.all(np.isfinite(a)) for a in [u,w,lam,pi])
assert np.all((lam>=0)&(lam<1))
assert np.all(pi>=0)
assert u.shape==w.shape==(q.shape[0],len(lam))
hull=np.load(ROOT/'hull-enclosure.npz')
anchors=hull['anchors']; weights=hull['weights']; vertices=hull['vertices']
hull_error=hull['error']
assert np.all(np.isfinite(weights)) and np.all(weights>=0)
assert np.all(weights.sum(axis=1)>0)
assert np.all(np.isfinite(hull_error)) and np.all(hull_error>=0)
exact_hull=ROOT.parent/'witness/hull-exact-integer-certificate.json'
if not exact_hull.exists(): raise RuntimeError('Independent exact hull certificate missing')
hull_check=json.loads(exact_hull.read_text())
assert hull_check['status']=='certified'
for name,array in [('W',w),('anchors',anchors),('vertices',vertices),('weights',weights)]:
    assert hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()==hull_check['array_sha256'][name]
assert np.array_equal(hull_error,hull_check['coordinate_error_bounds'])

ru=residual_bounds(q,u,lam)
rw=residual_bounds(q,w,lam,left=True)
rp=residual_bounds(q,pi[:,None],np.array([1.]))
unorm=sum_upper(abs(u),axis=0)
wsup=abs(w).max(axis=0)
ids=np.load(BASE/'global_ids.npy')
report=json.loads((ROOT/'lowrank-model.json').read_text())
report.update(right_residual_l1=ru.tolist(),left_residual_sup=rw.tolist(),
              stationary_residual_l1=float(rp[0]),U_l1_upper=unorm.tolist(),
              W_sup=wsup.tolist(),hull_coordinate_error=hull_error.tolist(),
              strict_bound_arithmetic='Every nonnegative bound add/multiply/divide rounded up; denominators rounded down; exact integer hull verification',
              strict_verification_status='certified',
              strict_verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              underflow_allowance=FLOOR,
              exact_hull_certificate_sha256=hashlib.sha256(exact_hull.read_bytes()).hexdigest())
for t in [25757,25758]:
    nominal=lam**t
    interval=np.array([power_interval(v,t) for v in lam])
    # These are single binary subtractions, each explicitly rounded upward.
    power_error=np.maximum(up(abs(nominal-interval[:,0])),up(abs(nominal-interval[:,1])))
    p_upper=interval[:,1]
    pair_upper=0.; worst_nominal=(-1.,None,None)
    for ia,a in enumerate(anchors):
        for b in anchors[ia+1:]:
            difference=w[a]-w[b]
            coefficient=nominal*difference
            vector=u@coefficient
            observed=float(abs(vector).sum())
            if observed>worst_nominal[0]:worst_nominal=(observed,int(a),int(b))
            difference_error=mul(gamma(1),add(abs(w[a]),abs(w[b])))
            coefficient_error=add(mul(power_error,abs(difference)),mul(p_upper,difference_error))
            coefficient_error=add(coefficient_error,mul(gamma(1),abs(coefficient)))
            dot_error=mul(gamma(2*len(lam)+4),sum_upper(mul(unorm,abs(coefficient))))
            observed_upper=sum_upper(abs(vector))
            upper=add(add(observed_upper,dot_error),sum_upper(mul(unorm,coefficient_error)))
            pair_upper=max(pair_upper,float(upper))
    enclosure=mul(2.,sum_upper(mul(mul(p_upper,hull_error),unorm)))
    total=add(pair_upper,enclosure)
    report['diameter_'+str(t)]=dict(hull_anchor_max_l1=worst_nominal[0],
        pair_local=list(worst_nominal[1:]),pair_global=ids[list(worst_nominal[1:])].tolist(),
        hull_anchor_max_l1_upper=pair_upper,hull_enclosure_allowance=float(enclosure),
        lowrank_global_l1_diameter_upper=float(total))
(ROOT/'lowrank-model.json').write_text(json.dumps(report,indent=2)+'\n')
(ROOT/'strict-lowrank-certificate.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['right_residual_l1','left_residual_sup','stationary_residual_l1','diameter_25758','strict_bound_arithmetic']},indent=2))
