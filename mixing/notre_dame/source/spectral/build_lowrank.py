"""Numerical low-rank power model, with auditable residual/enclosure bounds.

Target Q has exact rational entries 1/outdegree(j). All emitted U/W/lambda
floats are treated as exact model parameters; their eigen residuals absorb
the uncertainty of ARPACK. No spectral-convergence theorem is assumed.
"""
from pathlib import Path
import json
import math
import time
import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull, Delaunay
from numba import njit

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'notre-dame-repaired-scc-audit'
REF = ROOT.parents[1] / 'notre-dame-repaired-scc-preview/references/theta100'
UNIT = 2.**-53

def gamma(k):
    return k*UNIT/(1-k*UNIT)

def integer_power_interval(value, exponent):
    lo = hi = 1.
    blo = bhi = float(value)
    while exponent:
        if exponent & 1:
            lo = np.nextafter(lo*blo,-np.inf)
            hi = np.nextafter(hi*bhi,np.inf)
        exponent //= 2
        if exponent:
            blo = np.nextafter(blo*blo,-np.inf)
            bhi = np.nextafter(bhi*bhi,np.inf)
    return lo,hi

@njit(cache=True)
def balanced_product(indptr, indices, data, vectors):
    n = len(indptr)-1
    k = vectors.shape[1]
    answer = np.zeros((n,k))
    work = np.empty(int(np.max(np.diff(indptr))))
    for i in range(n):
        left, right = indptr[i], indptr[i+1]
        size = right-left
        for c in range(k):
            for j in range(size):
                work[j] = data[left+j]*vectors[indices[left+j],c]
            width = size
            while width > 1:
                nxt = (width+1)//2
                for j in range(width//2):
                    work[j] = work[2*j]+work[2*j+1]
                if width%2:
                    work[nxt-1] = work[width-1]
                width = nxt
            if size:
                answer[i,c] = work[0]
    return answer

def residual_bounds(q, a, lam, left=False):
    matrix = q.T.tocsr() if left else q.tocsr()
    prod = balanced_product(matrix.indptr, matrix.indices, matrix.data, a)
    degree = np.diff(matrix.indptr)
    depth = np.ceil(np.log2(np.maximum(degree,1))).astype(int)
    positive = matrix @ np.abs(a)
    # Positive summation used only in allowance; inflate its possible rounding.
    positive /= 1-gamma(int(degree.max())+3)
    allowance = gamma(depth[:,None]+6)*positive
    allowance += gamma(3)*np.abs(a*lam[None,:])
    bound = np.abs(prod-a*lam[None,:])+allowance
    if left:
        return np.nextafter(np.max(bound,axis=0),np.inf)
    return np.nextafter(np.sum(bound,axis=0)/(1-gamma(len(a)+2)),np.inf)

started = time.monotonic()
q = sparse.load_npz(BASE/'Q.npz').tocsc()
degree = np.diff(q.indptr)
q = sparse.csc_matrix((np.repeat(1./degree,degree),q.indices,q.indptr),shape=q.shape)
pi = np.load(REF/'values.npy').copy()
pi /= math.fsum(pi)
right = np.load(ROOT/'slow-eigenpairs.npz')
left = np.load(ROOT/'slow-left-eigenpairs.npz')
ro = np.argsort(right['values'].real)[::-1][1:]
lo = np.argsort(left['values'].real)[::-1][1:]
lam = .5*(right['values'].real[ro]+left['values'].real[lo])
u = right['vectors'][:,ro].real.copy()
for k in range(u.shape[1]):
    u[:,k] -= math.fsum(u[:,k])*pi
    u[:,k] /= math.fsum(abs(u[:,k]))
w0 = left['vectors'][:,lo].real.copy()
w0 -= (pi @ w0)[None,:]
cross = w0.T @ u
w = w0 @ np.linalg.inv(cross).T
np.savez(ROOT/'lowrank-model.npz',U=u,W=w,lam=lam,pi=pi)
print(json.dumps({'phase':'model_saved','rank':len(lam),'cross_condition':float(np.linalg.cond(cross)),'lambda':lam.tolist()}),flush=True)

ru = residual_bounds(q,u,lam,left=False)
rw = residual_bounds(q,w,lam,left=True)
rp = residual_bounds(q,pi[:,None],np.array([1.]),left=False)

# Enclose every W-coordinate vector by a convex combination of hull anchors.
# Qhull/Delaunay supply candidate coefficients only. The saved, clipped weights
# are nonnegative; the a posteriori coordinate residual supplies the proof.
scale = np.max(np.abs(w),axis=0)
x = w/scale
hull = ConvexHull(x)
anchors = hull.vertices
tri = Delaunay(x[anchors])
simplex = tri.find_simplex(x,tol=1.e-7)
bad = np.flatnonzero(simplex<0)
if len(bad):
    raise RuntimeError('Unlocated hull points: '+str(len(bad)))
trans = tri.transform[simplex]
bary0 = np.einsum('nij,nj->ni',trans[:,:len(lam),:],x-trans[:,len(lam),:])
bary = np.column_stack((bary0,1-bary0.sum(axis=1)))
vertices = anchors[tri.simplices[simplex]]
bary = np.maximum(bary,0)
bary /= bary.sum(axis=1)[:,None]
reconstructed = np.einsum('ni,nik->nk',bary,w[vertices])
error = np.abs(w-reconstructed)
positive = np.einsum('ni,nik->nk',bary,np.abs(w[vertices]))
# Include finite summation, normalization of weights, and unit-mass error.
computed_mass = bary.sum(axis=1)
mass_error = np.abs(computed_mass-1)+gamma(len(lam)+3)*computed_mass/(1-gamma(len(lam)+3))
error += gamma(4*len(lam)+12)*(np.abs(w)+positive)
error += mass_error[:,None]*np.max(np.abs(w[anchors]),axis=0)[None,:]
hull_error = np.nextafter(error.max(axis=0),np.inf)
np.savez(ROOT/'hull-enclosure.npz',anchors=anchors,vertices=vertices,weights=bary,error=hull_error)

ids=np.load(BASE/'global_ids.npy')
report = dict(rank=len(lam),n=len(pi),lambda_values=lam.tolist(),
              model_hash='7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85',
              cross_condition=float(np.linalg.cond(cross)),
              biorthogonality_error=float(np.max(np.abs(w.T@u-np.eye(len(lam))))),
              right_residual_l1=ru.tolist(),left_residual_sup=rw.tolist(),
              stationary_residual_l1=float(rp[0]),
              U_l1=np.sum(abs(u),axis=0).tolist(),W_sup=np.max(abs(w),axis=0).tolist(),
              stationary_error_existing=1.951069111191358e-9,
              anchors_local=anchors.tolist(),anchors_global=ids[anchors].tolist(),
              hull_coordinate_error=hull_error.tolist(),
              elapsed_seconds=time.monotonic()-started)
for t in [25757,25758]:
    powers=lam**t
    powers_interval=np.array([integer_power_interval(v,t) for v in lam])
    powers_error=np.maximum(abs(powers-powers_interval[:,0]),abs(powers-powers_interval[:,1]))
    unorm_upper=np.sum(abs(u),axis=0)/(1-gamma(len(pi)+2))
    worst=(-1.,None,None)
    global_pair_upper=0.
    for ai,a in enumerate(anchors):
        for b in anchors[ai+1:]:
            difference=w[a]-w[b]
            coefficient=powers*difference
            v=u@coefficient
            dist=math.fsum(abs(v))
            if dist>worst[0]:worst=(dist,int(a),int(b))
            # Exact U/W/lambda floats, with explicit multiplication/power bounds.
            diff_error=gamma(1)*(abs(w[a])+abs(w[b]))
            coefficient_error=powers_error*abs(difference)+powers_interval[:,1]*diff_error
            coefficient_error+=gamma(1)*abs(coefficient)
            dot_error=gamma(2*len(lam)+4)*np.sum(unorm_upper*abs(coefficient))
            upper=dist/(1-gamma(len(pi)+2))+dot_error+np.sum(unorm_upper*coefficient_error)
            global_pair_upper=max(global_pair_upper,float(np.nextafter(upper,np.inf)))
    remainder=2*float(np.sum(powers_interval[:,1]*hull_error*unorm_upper))/(1-gamma(4*len(lam)+8))
    report['diameter_'+str(t)] = dict(hull_anchor_max_l1=worst[0],
        pair_local=list(worst[1:]),pair_global=ids[list(worst[1:])].tolist(),
        hull_anchor_max_l1_upper=global_pair_upper,
        hull_enclosure_allowance=remainder,
        lowrank_global_l1_diameter_upper=float(np.nextafter(global_pair_upper+remainder,np.inf)))
(ROOT/'lowrank-model.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
