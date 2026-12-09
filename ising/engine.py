"""Original Numba trajectory engine used for the published Ising plots.

The numerical loop is unchanged from the experiment archive. Output columns
are l2, total variation (half l1), and magnetization error; the middle axis is
raw iterate / tail average. Averages include exactly x_(burn+1),...,x_t.
"""
import numpy as np
from numba import njit
from compression import compress, seed_compression

@njit(cache=True)
def metrics(x, target, observable):
    sq = 0.; tv = 0.; obs = 0.
    for i in range(len(x)):
        delta=x[i]-target[i]
        sq+=delta*delta; tv+=abs(delta); obs+=observable[i]*delta
    return np.sqrt(sq), .5*tv, abs(obs)

@njit(cache=True)
def trajectory(indptr, indices, data, theta, hub, target, observable,
               m, start, seed, randomized, checkpoints, burn):
    seed_compression(seed)
    n=len(target)
    ids=np.array([start],np.int64); vals=np.ones(1)
    y=np.zeros(n); old=np.zeros(n); totals=np.zeros(n)
    seen=np.zeros(n,np.int64); active=np.empty(n,np.int64)
    result=np.full((len(checkpoints),2,3),np.nan)
    ci=0; stopped=0; max_mass_error=0.
    if checkpoints[0]==0:
        old[start]=1.
        result[0,0,:]=metrics(old,target,observable)
        old[start]=0.;ci=1
    for t in range(1,checkpoints[-1]+1):
        count_active=0
        for j in range(len(ids)):
            col=ids[j]; value=theta*vals[j]
            for k in range(indptr[col],indptr[col+1]):
                row=indices[k]
                if seen[row]!=t:
                    seen[row]=t;y[row]=0.
                    active[count_active]=row;count_active+=1
                y[row]+=data[k]*value
        if theta<1.:
            if seen[hub]!=t:
                seen[hub]=t;y[hub]=0.
                active[count_active]=hub;count_active+=1
            y[hub]+=1.-theta
        candidates=np.empty(count_active)
        for j in range(count_active): candidates[j]=y[active[j]]
        localids,nextvals=compress(candidates,min(m,count_active),randomized)
        nextids=np.empty(len(localids),np.int64)
        for j in range(len(localids)):nextids[j]=active[localids[j]]
        delta=1.
        if not randomized or m==n:
            old[:]=0.
            for j in range(len(ids)): old[ids[j]]=vals[j]
            for j in range(len(nextids)): old[nextids[j]]-=nextvals[j]
            delta=0.
            for value in old: delta=max(delta,abs(value))
        ids=nextids;vals=nextvals
        mass=0.
        for j in range(len(ids)):
            mass+=vals[j]
            if t>burn: totals[ids[j]]+=vals[j]
        max_mass_error=max(max_mass_error,abs(mass-1.))
        if ci<len(checkpoints) and t==checkpoints[ci]:
            old[:]=0.
            for j in range(len(ids)): old[ids[j]]=vals[j]
            result[ci,0,:]=metrics(old,target,observable)
            if t>burn:
                result[ci,1,:]=metrics(totals/(t-burn),target,observable)
            ci+=1
        if (not randomized or m==n) and delta<2e-14 and t>20:
            stopped=t
            old[:]=0.
            for j in range(len(ids)): old[ids[j]]=vals[j]
            oldmetric=metrics(old,target,observable)
            prior=max(0,t-burn)
            while ci<len(checkpoints):
                future=checkpoints[ci]
                result[ci,0,:]=oldmetric
                if future>burn:
                    count=future-burn
                    frozen=(totals+old*(count-prior))/count
                    result[ci,1,:]=metrics(frozen,target,observable)
                ci+=1
            break
    return result,stopped,max_mass_error
