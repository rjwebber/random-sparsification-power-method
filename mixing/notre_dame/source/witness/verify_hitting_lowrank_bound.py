"""Independent exact-rational checks of the core-hitting low-rank bound.

Uses Fraction matrices throughout; no NumPy/SciPy or spectral solver.
"""
from fractions import Fraction as F
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent

def zeros(n,m):return [[F(0) for _ in range(m)] for _ in range(n)]
def eye(n):return [[F(i==j) for j in range(n)] for i in range(n)]
def add(a,b):return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def sub(a,b):return [[x-y for x,y in zip(r,s)] for r,s in zip(a,b)]
def scale(a,c):return [[x*c for x in r] for r in a]
def mul(a,b):return [[sum(a[i][k]*b[k][j] for k in range(len(b)))
    for j in range(len(b[0]))] for i in range(len(a))]
def trans(a):return [list(x) for x in zip(*a)]
def power(a,k):
    out=eye(len(a))
    while k:
        if k&1:out=mul(out,a)
        k//=2
        if k:a=mul(a,a)
    return out
def norm1(a):return max(sum(abs(a[i][j]) for i in range(len(a))) for j in range(len(a[0])))
def vecnorm(a):return sum(abs(x) for x in a)
def outer(a,b):return [[x*y for y in b] for x in a]

def check(n,perturbed,kill_columns):
    groups=[list(range(2)),list(range(2,n))]
    projection=zeros(n,n)
    for group in groups:
        for j in group:
            for i in group:projection[i][j]=F(1,len(group))
    pi=[F(1,2*len(group)) for group in groups for _ in group]
    u=[F(1,2),F(1,2)]+[-F(1,n-2)]*(n-2)
    w=[F(1,2),F(1,2)]+[-F(1,2)]*(n-2)
    lam=F(3,4);mu=F(1,8)
    q=add(add(outer(pi,[F(1)]*n),scale(outer(u,w),lam)),
        scale(sub(eye(n),projection),mu))
    assert all(x>=0 for row in q for x in row)
    assert all(sum(q[i][j] for i in range(n))==1 for j in range(n))
    if perturbed:
        # Deliberately nonzero stationary, right, and left residuals.
        pi=pi.copy();pi[0]+=F(1,100000);pi[-1]-=F(1,100000)
        u=u.copy();u[0]+=F(1,100000);u[1]-=F(1,100000)
        w=w.copy();w[0]+=F(1,100000)
        lam+=F(1,100000)
    t0=7;k=11;T=t0+k;core=[0,2]
    killed=[row.copy() for row in q]
    for i in core:killed[i]=[F(0)]*n
    jmask=eye(n)
    for i in core:jmask[i][i]=F(0)
    if kill_columns:killed=mul(killed,jmask)
    initial=jmask if kill_columns else eye(n)
    h=sub(mul(q,initial),killed)
    def S(t):return add(outer(pi,[F(1)]*n),scale(outer(u,w),lam**t))
    def colnorm(a,j):return sum(abs(a[i][j]) for i in range(n))
    st0=S(t0); qt0=power(q,t0); qT=power(q,T); kt=power(killed,k)
    delta=max(colnorm(sub(qt0,st0),j) for j in core)
    eps=norm1(kt)
    rp=vecnorm([sum(q[i][j]*pi[j] for j in range(n))-pi[i] for i in range(n)])
    rr=vecnorm([sum(q[i][j]*u[j] for j in range(n))-lam*u[i] for i in range(n)])
    rl=max(abs(sum(q[j][i]*w[j] for j in range(n))-lam*w[i]) for i in range(n))
    right=rp+rr*max(map(abs,w))*lam**t0
    left=vecnorm(u)*rl*lam**t0
    bound=delta+k*right+(1+norm1(st0))*eps+k*left
    actual=norm1(sub(qT,S(T)))
    assert actual<=bound
    # Check the exact first-hit expansion, including its left-defect correction.
    qexpanded=mul(qt0,kt)
    sexpanded=mul(st0,kt)
    hitmass=[F(0)]*n
    for r in range(1,k+1):
        kernel=mul(h,power(killed,r-1))
        qexpanded=add(qexpanded,mul(power(q,T-r),kernel))
        sexpanded=add(sexpanded,mul(S(T-r),kernel))
        for j in range(n):hitmass[j]+=sum(kernel[i][j] for i in range(n))
    assert qexpanded==mul(qT,initial)
    for r in range(k):
        defect=sub(S(T-r),mul(S(T-r-1),q))
        sexpanded=add(sexpanded,mul(mul(defect,initial),power(killed,r)))
    assert sexpanded==mul(S(T),initial)
    for j in range(n):assert hitmass[j]+sum(kt[i][j] for i in range(n))==initial[j][j]
    for r in range(k):
        ft=sub(power(q,t0+r),S(t0+r))
        assert max(colnorm(ft,j) for j in core)<=delta+r*right
    if perturbed:assert rp>0 and rr>0 and rl>0
    if kill_columns:
        assert max(colnorm(sub(qT,S(T)),j) for j in core)<=delta+k*right
    return {'n':n,'perturbed_model':perturbed,'kill_columns':kill_columns,'t0':t0,'k':k,'T':T,
        'delta':str(delta),'epsilon':str(eps),'stationary_defect':str(rp),
        'right_defect':str(rr),'left_defect':str(rl),
        'actual_global_error':float(actual),'claimed_bound':float(bound),
        'exact_fraction_comparison_passed':True,
        'q_first_hit_identity_passed':True,'s_first_hit_identity_passed':True,
        'hitting_mass_identity_passed':True,'core_propagation_passed':True}

results=[check(n,p,c) for n in [4,5] for p in [False,True] for c in [False,True]]
report={'status':'passed','arithmetic':'exact Fraction throughout','fixtures':results}
(ROOT/'hitting-lowrank-fixture.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
