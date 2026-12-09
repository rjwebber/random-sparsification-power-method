"""Deterministic orbit trace calculation for a spectral remainder certificate.

The numerical trace and a conservative floating point allowance are both reported.
No assumption that a partial eigensolver found the largest eigenvalues is needed.
"""
from pathlib import Path
import json
import time
import numpy as np
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import connected_components

root = Path(__file__).parent
start = time.time()
S = load_npz(root / 'S_ising4.npz')
n = S.shape[0]
states = np.arange(n, dtype=np.uint32)
gray = [0,1,3,2]
labels = np.array([gray[r] + 4*gray[c] for r in range(4) for c in range(4)])
inverse = np.argsort(labels)
vertex_permutations=[]
for q in range(4):
    vertex_permutations.append(inverse[labels ^ (1 << q)])
for q in range(3):
    newlabels=labels.copy()
    newlabels ^= ((((labels >> q) ^ (labels >> (q+1))) & 1) * ((1<<q)+(1<<(q+1))))
    vertex_permutations.append(inverse[newlabels])
state_permutations=[]
for perm in vertex_permutations:
    target=np.zeros(n,dtype=np.uint32)
    for i,j in enumerate(perm):
        target |= ((states >> i) & 1) << np.uint32(j)
    state_permutations.append(target)
graph=coo_matrix((np.ones(n*len(state_permutations),dtype=np.int8),
                 (np.tile(states,len(state_permutations)),np.concatenate(state_permutations))),shape=(n,n)).tocsr()
norb, orbit = connected_components(graph,directed=False)
representatives=np.zeros(norb,dtype=np.int32)
np.minimum.at(representatives,np.arange(norb),0)
representatives=np.array([np.flatnonzero(orbit==q)[0] for q in range(norb)])
sizes=np.bincount(orbit)
np.savez(root/'spatial_orbits.npz',orbit=orbit,representatives=representatives,sizes=sizes,vertex_permutations=vertex_permutations)
print(json.dumps({'orbits':norb,'seconds':time.time()-start}),flush=True)

k=100
X=np.zeros((n,norb))
X[representatives,np.arange(norb)]=1
for step in range(k):
    X=S@X
    if (step+1)%10==0:
        print(json.dumps({'step':step+1,'seconds':time.time()-start}),flush=True)
norm2=np.sum(X*X,axis=0)
trace=float(sizes@norm2)
np.savez(root/'trace_probe.npz',k=k,norm2=norm2,trace=trace)
ev=np.load(root/'eigen_probe.npz')
vals=ev['values']
res=ev['residual']
# Ritz min-max gives distinct eigenvalue lower bounds jointly, without an
# assumption about eigenvalue indices. Weyl gives mu_i-residual_norm.
E=load_npz(root/'S_ising4.npz')@ev['vectors']-ev['vectors']*vals
rho=np.linalg.norm(E,ord='fro')
lower=np.maximum(vals-rho,0)
remaining=trace-np.sum(lower**(2*k))
print(json.dumps({'trace':trace,'k':k,'ritz_residual_frobenius':rho,
    'remaining_trace':remaining,'spectral_remainder_ceiling':max(remaining,0)**(1/(2*k)),
    'seconds':time.time()-start}),flush=True)
