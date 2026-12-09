"""Finite coefficient-table validation using outward interval arithmetic."""
from pathlib import Path
import json
import math
import numpy as np
import mpmath as mp
from scipy.sparse import load_npz

root=Path(__file__).parent
mp.iv.dps=80
u=np.finfo(float).eps/2
beta=mp.iv.mpf(9)/20
field=mp.iv.mpf(1)/4
n=65536
states=np.arange(n,dtype=np.uint32)
spins=2*((states[:,None]>>np.arange(16))&1).astype(np.int16)-1
neighbors=[]; edges=[]
for r in range(4):
    for c in range(4):
        i=4*r+c
        neighbors.append([4*((r-1)%4)+c,4*((r+1)%4)+c,4*r+(c-1)%4,4*r+(c+1)%4])
        edges.extend([(i,4*((r+1)%4)+c),(i,4*r+(c+1)%4)])

def endpoints(z):
    return (np.nextafter(float(z.a),-np.inf),np.nextafter(float(z.b),np.inf))

def error_interval(actual,z):
    lo,hi=endpoints(z)
    return np.nextafter(max(abs(actual-lo),abs(actual-hi)),np.inf)

flipfloat=np.empty((2,5)); fliperror=np.empty((2,5))
sfloat=np.empty((2,5)); serror=np.empty((2,5))
for j,sign in enumerate([-1,1]):
    for k,total in enumerate([-4,-2,0,2,4]):
        p=1/(1+mp.iv.exp(2*beta*sign*(field+total)))
        pfloat=1/(1+np.exp(2*.45*sign*(.25+total)))
        flipfloat[j,k]=pfloat/16
        fliperror[j,k]=error_interval(flipfloat[j,k],p/16)
        sfloat[j,k]=np.sqrt(pfloat*(1-pfloat))/16
        serror[j,k]=error_interval(sfloat[j,k],mp.iv.sqrt(p*(1-p))/16)

S=load_npz(root/'S_ising4.npz'); A=load_npz(root/'A_ising4.npz')
fp=np.empty((n,16)); ferr=np.empty((n,16)); serr=np.empty((n,16))
Srow=np.zeros(n); Scol=np.zeros(n)
Arow=np.zeros(n); Acol=np.zeros(n)
for i in range(16):
    j=(spins[:,i]+1)//2
    k=(spins[:,neighbors[i]].sum(axis=1)+4)//2
    fp[:,i]=flipfloat[j,k]
    ferr[:,i]=fliperror[j,k]
    serr[:,i]=serror[j,k]
    target=states^(1<<i)
    Scol+=serr[:,i]; Srow[target]+=serr[:,i]
    Acol+=ferr[:,i]; Arow[target]+=ferr[:,i]
diagref=np.array([math.fsum([1.,*list(-row)]) for row in fp])
diagerr=ferr.sum(axis=1)+u*abs(diagref)
Sdiagerr=abs(S.diagonal()-diagref)+diagerr
Adiagerr=abs(A.diagonal()-diagref)+diagerr
# Outward total allowance covers all endpoint conversions and final sums.
Sbound=float(np.sqrt(np.max(Srow+Sdiagerr)*np.max(Scol+Sdiagerr)))*(1+1e-12)
Abound=float(np.max(Acol+Adiagerr))*(1+1e-12)

energy=-spins.sum(axis=1)/4-sum(spins[:,i]*spins[:,j] for i,j in edges)
levels,counts=np.unique(energy,return_counts=True)
weight_intervals=[mp.iv.exp(-beta*(mp.iv.mpf(float(e))-int(energy.min()))) for e in levels]
normalizer=sum(int(c)*w for c,w in zip(counts,weight_intervals))
pi_min=weight_intervals[-1]/normalizer
pi=np.load(root/'stationary.npy')
relative_pi_error=0.
for e,w in zip(levels,weight_intervals):
    true_pi=w/normalizer
    rel=(mp.iv.mpf(float(pi[energy==e][0]))/true_pi)-1
    relative_pi_error=max(relative_pi_error,*map(abs,endpoints(rel)))

z=np.zeros(n);z[0]=1;z[-1]=-1
for t in range(630):z=A@z
tv=math.fsum(abs(z))/2
# Accumulation, coefficient, and final norm errors are <1e-10.
lower=tv-1e-10
report=dict(matrix_error_upper=Sbound,A_l1_error_upper=Abound,
    stationary_min_interval=list(endpoints(pi_min)),stationary_relative_error_upper=relative_pi_error,
    t=630,extreme_pair_tv=tv,extreme_pair_tv_lower=lower,
    certifies_matrix_allowance=bool(Sbound<3e-15),
    certifies_stationary_allowance=bool(endpoints(pi_min)[0]>3e-14 and relative_pi_error<1e-12),
    certifies_lower=bool(lower>0.5))
(root/'rounding_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
