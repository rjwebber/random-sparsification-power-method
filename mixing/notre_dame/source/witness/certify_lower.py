"""Reproduce and certify a pairwise lower bound for the exact rational walk.

The target has entries 1/outdegree(j), not the stored double coefficients.
Uses conservative standard multiply/add roundoff bounds; no normalization.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import time
import numpy as np
from scipy.sparse import csc_matrix, load_npz

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parents[1] / 'notre-dame-repaired-scc-audit'
U = F(1, 2**53)
TINY = F(1, 2**1074)

def gamma(k):
    return k*U/(1-k*U)

def upper(x):
    y=float(x)
    return float(np.nextafter(y,np.inf)) if F(y)<x else y

def lower(x):
    y=float(x)
    return float(np.nextafter(y,-np.inf)) if F(y)>x else y

def bound_info(q, steps):
    q=q.tocsc()
    n=q.shape[0]
    degree=np.diff(q.indptr)
    weights=q.data[q.indptr[:-1]]
    assert (degree>0).all()
    assert np.array_equal(q.data,np.repeat(weights,degree))
    eta=max(abs(F(float(w))*int(d)-1) for w,d in zip(weights,degree))
    incoming=int(np.bincount(q.indices,minlength=n).max())
    g=gamma(2*incoming+8)
    beta=eta+g*(1+eta)
    # Covers an absolute 2^-1074 error for each operation in each row.
    underflow=F(2*q.nnz+8*n)*TINY/(1-g)
    r=steps*beta
    assert r<1
    error=steps*(2*beta+underflow)/(1-r)
    return error, {'maximum_indegree':incoming, 'gamma_operations':2*incoming+8,
        'coefficient_l1_error_fraction':str(eta), 'beta_fraction':str(beta),
        'unit_roundoff':'2^-53', 'underflow_operation_allowance':'2^-1074',
        'signed_forward_l1_error_upper':upper(error),
        'proof':'If xhat_(s+1)=fl(Qhat xhat_s), then ||xhat_(s+1)-Q xhat_s||_1 <= beta||xhat_s||_1+underflow. Since ||Q||_1=1 and ||x0||_1=2, the accumulated error is at most T(2 beta+underflow)/(1-T beta). gamma_(2 maxindegree+8) bounds each sparse dot product. The stored-coefficient error eta=max_j |degree(j)*weight(j)-1| is evaluated exactly as a rational.'}

def fixture():
    rows=[[0,1],[1,2,3],[0,2],[0,3]]
    ptr=[0]; ind=[]; data=[]
    for a in rows:
        ind.extend(a);data.extend([1/len(a)]*len(a));ptr.append(len(ind))
    q=csc_matrix((data,ind,ptr),shape=(4,4)); csr=q.tocsr()
    x=np.array([1.,-1.,0.,0.]); exact=[F(1),F(-1),F(0),F(0)]
    for _ in range(20):
        x=csr@x
        out=[F(0) for _ in exact]
        for j,a in enumerate(rows):
            for i in a:out[i]+=exact[j]/len(a)
        exact=out
    error,info=bound_info(q,20)
    actual=sum(abs(F(float(a))-b) for a,b in zip(x,exact))
    assert actual<=error
    norm=F(float(np.abs(x).sum()))
    lo=norm/(1+gamma(4+8))-error
    exactnorm=sum(abs(a) for a in exact)
    assert lo<=exactnorm
    return {'status':'passed','steps':20,'actual_forward_error':float(actual),
        'forward_error_upper':info['signed_forward_l1_error_upper']}

def main():
    t0=time.monotonic();fixture_result=fixture()
    path=MODEL/'Q.npz'; q=load_npz(path).tocsc(); n=q.shape[0]
    assert q.shape==(311369,311369) and q.nnz==1607876
    production=load_npz(ROOT.parents[1]/'notre-dame-repaired-scc-preview/model/Q.npz')
    assert (q!=production).nnz==0
    steps=25757; starts=[26472,242428]
    error,rounding=bound_info(q,steps)
    q=q.tocsr(); x=np.zeros(n);x[starts[0]]=1.;x[starts[1]]=-1.
    for t in range(1,steps+1):
        x=q@x
        if t%5000==0:
            print(json.dumps({'iteration':t,'elapsed_seconds':time.monotonic()-t0}),flush=True)
    previous=np.load(ROOT/'witness-before-crossing.npy')
    assert np.array_equal(x,previous)
    distance=float(np.abs(x).sum())
    exactlower=F(distance)/(1+gamma(n+8))-error
    assert exactlower>1
    np.save(ROOT/'certified-lower-state.npy',x)
    gids=np.load(MODEL/'global_ids.npy')
    certificate={'status':'certified','model_hash':'7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85',
        'n':n,'theta':1.,'power':steps,'starts_local':starts,'starts_global':[int(gids[j]) for j in starts],
        'measured_pair_l1_distance':distance,'exact_pair_l1_distance_lower':lower(exactlower),
        'mixing_time_lower':steps+1,'rounding':rounding,'fixture':fixture_result,
        'proof':'For an irreducible column-stochastic Q, alpha1(Q^t) is half the largest pairwise l1 column distance. This pair has exact distance >1 at t=25757, so alpha1(Q^25757)>1/2 and tau_mix(Q)>=25758.',
        'elapsed_seconds':time.monotonic()-t0,'replayed_original_probe_exactly':True,
        'provenance':{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),ROOT/'probe_crossing.py',ROOT/'certified-lower-state.npy',path]}}
    (ROOT/'mixing-lower-certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    print(json.dumps(certificate),flush=True)

if __name__=='__main__':main()
