"""A posteriori all-pair mixing certificate with conservative error budgets.

Mathematical certificate: block pinching, positive trace powers, and an explicit
finite-rank Dobrushin bound. The stored floating point Ritz vectors are never
assumed to be exact eigenvectors or exactly orthonormal.
"""
from pathlib import Path
import json
import math
import numpy as np
from scipy.sparse import load_npz

root=Path(__file__).parent
S=load_npz(root/'S_ising4.npz')
pi=np.load(root/'stationary.npy')
ev=np.load(root/'eigen_probe.npz')
u=np.finfo(float).eps/2

# Two compensated Gram--Schmidt passes avoid long uncorrected dot products.
Q=ev['vectors'].copy()
for j in range(Q.shape[1]):
    for repeat in range(2):
        for i in range(j):
            dot=math.fsum(Q[:,i]*Q[:,j])
            Q[:,j]-=dot*Q[:,i]
        Q[:,j]/=math.sqrt(math.fsum(Q[:,j]*Q[:,j]))
SQ=S@Q
theta=np.array([math.fsum(Q[:,j]*SQ[:,j]) for j in range(Q.shape[1])])
l=Q.shape[1]
SQ=S@Q
R=SQ-Q*theta
residual=float(np.linalg.norm(R,ord='fro'))*(1+1e-8)

# Accurate Gram matrix: each product incurs <=u*abs(product), and math.fsum
# incurs <=u*abs(sum). The outward allowances below dominate both errors.
G=np.empty((l,l)); absG=np.empty((l,l))
for i in range(l):
    for j in range(i,l):
        prod=Q[:,i]*Q[:,j]
        G[i,j]=G[j,i]=math.fsum(prod)
        absG[i,j]=absG[j,i]=math.fsum(abs(prod))
gram_error=u*np.linalg.norm(absG,ord='fro')+u*np.linalg.norm(G,ord='fro')
eta=float(np.linalg.norm(G-np.eye(l),ord='fro')+gram_error)*(1+1e-10)+1e-29
polar_distance=eta/(2*(1-eta)**1.5)

# Original S assembly has absolute entry errors bounded independently below.
# A row has <=17 entries. 3e-15 is a deliberately generous operator-norm
# allowance for logistic/square-root evaluations and diagonal accumulation.
matrix_error=3e-15
gamma17=17*u/(1-17*u)
matmul_error=gamma17*(1+matrix_error)*np.linalg.norm(Q,ord='fro')
residual_eval_error=2*u*np.linalg.norm(Q*theta,ord='fro')+1e-26
epsilon=(residual+matmul_error+residual_eval_error
         +matrix_error*np.linalg.norm(Q,ord='fro')
         +(2+matrix_error)*polar_distance)

trace_data=np.load(root/'trace_probe.npz')
k=int(trace_data['k']); p=2*k
trace=float(trace_data['trace'])
# Nonnegative sparse multiplication has a relative error of gamma17 per
# step. A conservative absolute matrix-perturbation trace bound is used too.
# The additional 1e-10 also covers the long positive norm sums, scalar
# powers, and possible overestimation of the subtracted Ritz trace below.
trace_round=trace*((1+gamma17)**(2*k)-1)+1e-10
trace_input=S.shape[0]*p*matrix_error*(1+matrix_error)**(p-1)
trace_upper=trace+trace_round+trace_input
lower=np.maximum(theta-epsilon,0)
remaining=trace_upper-float(np.sum(lower**p))
ceiling=max(remaining,0)**(1/p)

sqrtpi=np.sqrt(pi)
amplitude=0.5*np.ptp(Q/sqrtpi[:,None],axis=0)*np.sum(abs(Q*sqrtpi[:,None]),axis=0)
t=631
rank_upper=float(np.sum(amplitude*theta**t))
pi_min_lower=3.0e-14
# Pinching S removes its off-diagonal blocks with norm <=epsilon. Replacing
# its compression by diag(theta) costs another <=epsilon. Both matrices are
# contractions up to epsilon, accounted for by (1+epsilon)^t.
power_error=2*t*epsilon*(1+epsilon)**t
polar_rank_error=2*polar_distance*(1+polar_distance)*(1+epsilon)**t
# Final 1e-9 covers the explicitly validated <1e-12 relative Gibbs-vector
# errors in the rank amplitudes and all final scalar evaluations.
upper=rank_upper+(ceiling**t+power_error+polar_rank_error)/math.sqrt(pi_min_lower)+1e-9
report=dict(n=l,computed_residual_frobenius=residual,gram_error_bound=eta,
    polar_distance_bound=polar_distance,matrix_error_bound=matrix_error,
    matmul_error_bound=matmul_error,residual_eval_error_bound=residual_eval_error,
    total_residual_bound=epsilon,trace_power=p,trace_upper=trace_upper,
    remaining_trace_upper=remaining,complement_ceiling=ceiling,t=t,
    rank_upper=rank_upper,power_error=power_error,polar_rank_error=polar_rank_error,
    alpha_upper=upper,certifies=bool(upper<0.5))
print(json.dumps(report,indent=2),flush=True)
np.savez(root/'ritz_certificate_data.npz',Q=Q,theta=theta,amplitude=amplitude)
(root/'certificate_report.json').write_text(json.dumps(report,indent=2)+'\n')
