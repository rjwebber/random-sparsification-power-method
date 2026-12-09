"""Original balanced incoming-sum residual kernel, unchanged."""
import numpy as np
from numba import njit

@njit(cache=True)
def balanced_residual(indptr,indices,probs,x,theta,seed):
    n=len(x);largest=0
    for i in range(n):largest=max(largest,indptr[i+1]-indptr[i])
    temp=np.empty(max(1,largest));residual=np.empty(n)
    for i in range(n):
        count=indptr[i+1]-indptr[i]
        for j in range(count):
            k=indptr[i]+j;temp[j]=probs[k]*x[indices[k]]
        active=count
        while active>1:
            pairs=active//2
            for j in range(pairs):temp[j]=temp[2*j]+temp[2*j+1]
            if active%2:temp[pairs]=temp[active-1]
            active=pairs+active%2
        dot=temp[0] if count else 0.
        y=theta*dot
        if i==seed:y+=1-theta
        residual[i]=y-x[i]
    return residual

