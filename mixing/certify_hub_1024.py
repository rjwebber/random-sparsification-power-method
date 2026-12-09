"""Production-hash one-hub minorization and stationary-residual certificate."""
from pathlib import Path
import argparse,time,json,math,hashlib
from fractions import Fraction as F
import numpy as np
from scipy import sparse
SEED=26472
SEED_GLOBAL=26692
MODEL_HASH='7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def lower_bound(f,k,maxdegree):
 u=2.**-53;ops=maxdegree+3;gamma=ops*u/(1-ops*u)
 factor=max(0.,1-2*k*gamma)
 underflow=float(k*(maxdegree+3))*float(np.nextafter(0.,1.))
 lower=np.maximum(0.,f*factor-underflow)
 lower=np.nextafter(lower,0.)
 return lower,dict(unit_roundoff=u,gamma_operations=ops,gamma=gamma,
  scalar_relative_lower_factor=factor,underflow_allowance=underflow,
  proof='Positive dot products satisfy fhat_(t+1)<=(1+gamma)Q.T fhat_t+degree*eta. Thus exactf_k>=(1+gamma)^(-k)fhat_k-k*degree*eta. The factor1-2k*gamma is a conservative scalar lower bound.')


def fixture():
 # Strongly connected and aperiodic, with exact rational uniform columns.
 columns=[[0,1],[1,2,3],[0,3],[1]];n=len(columns)
 A=np.zeros((n,n));exact=[[F(0) for j in range(n)] for i in range(n)]
 for j,rows in enumerate(columns):
  for i in rows:A[i,j]=1/len(rows);exact[i][j]=F(1,len(rows))
 f=np.array([1.,0,0,0]);truth=[F(1),F(0),F(0),F(0)]
 for k in range(1,21):
  f=A.T@f;truth=[sum((exact[i][j]*truth[i] for i in range(n)),F(0)) for j in range(n)]
  lo,_=lower_bound(f,k,3)
  assert all(F(float(lo[j]))<=truth[j] for j in range(n))
 return dict(status='passed',fixture='exact-rational fourstate uniform-column aperiodic chain',steps=20)


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model',type=Path,required=True)
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args();ROOT=args.output;ROOT.mkdir(parents=True,exist_ok=True)
 assert json.loads((args.model/'metadata.json').read_text())['model_hash']==MODEL_HASH
 start=time.monotonic();test=fixture();Q=sparse.load_npz(args.model/'Q.npz').tocsc();degree=np.diff(Q.indptr)
 assert Q.shape==(311369,311369) and Q.nnz==1607876
 assert np.array_equal(Q.data,np.repeat(1./degree,degree))
 T=Q.T.tocsr();f=np.zeros(Q.shape[0]);f[SEED]=1;k=1024
 for _ in range(k):f=T@f
 lower,rounding=lower_bound(f,k,int(degree.max()));delta=float(lower.min());assert delta>0
 worst=int(np.argmin(lower));globalids=np.load(args.model/'global_ids.npy')
 factor=float(np.nextafter(k/delta,np.inf))
 blocks=int(np.ceil(np.log(.5)/np.log1p(-delta)))
 exact_decay=(F(1)-F(delta))**blocks
 while exact_decay>F(1,2):blocks+=1;exact_decay=(F(1)-F(delta))**blocks
 np.save(ROOT/'backward-hub-1024.npy',f)
 report=dict(status='certified',model_hash=MODEL_HASH,n=Q.shape[0],arcs=Q.nnz,k=k,hub_local=SEED,hub_global=SEED_GLOBAL,
  min_computed=float(f.min()),delta_lower=delta,worst_start_local=worst,worst_start_global=int(globalids[worst]),
  stationary_residual_factor_upper=factor,
  stationary_error_formula='||pi-x||1 <= factor*||Qx-x||1 + |sum(x)-1|',
  normalization_note='Formula holds for any finite real x; add a certified upper bound for mass difference. In particular, exact unitmass needs no extra term.',
  mixing_time_upper=k*blocks,blocks=blocks,block_contraction_upper=float(np.nextafter(1-delta,np.inf)),
  repeated_contraction_upper=float(exact_decay),repeated_contraction_exact_fraction_verified=True,
  rounding=rounding,fixture=test,elapsed_seconds=time.monotonic()-start,
  backward_values=dict(path='backward-hub-1024.npy',sha256=sha(ROOT/'backward-hub-1024.npy')),
  proof='The certified common mass delta at the hub implies alpha1(Q^k)<=1-delta. For e=x-(sumx)pi, zero-mass contractivity and telescoping give delta||e||1<=||(I-Q^k)x||1<=k||(I-Q)x||1. Finally add|sumx-1|.')
 (ROOT/'certificate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
