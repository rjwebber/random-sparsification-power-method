"""Verify every hull enclosure with integer arithmetic on exact binary floats.

The normalized mixture uses b_i/sum(b_i), where b_i are the saved finite
binary weights. Thus no computed floating-point mass is assumed to be one.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
SPECTRAL=ROOT.parent/'spectral'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def exponent(a):
    nonzero=np.abs(a[np.nonzero(a)])
    assert len(nonzero) and np.isfinite(nonzero).all()
    bits=nonzero.view(np.uint64)
    raw=(bits>>np.uint64(52))&np.uint64(2047)
    assert (raw>0).all(), 'Subnormal data not supported by this scaling helper'
    return int(1075-int(raw.min()))
def integerize(a,e):
    # Scaling by a power of two is exact and remains within the normal range.
    scaled=np.ldexp(a,e)
    assert np.isfinite(scaled).all()
    return np.frompyfunc(int,1,1)(scaled)

def main():
    started=time.monotonic()
    modelpath=SPECTRAL/'lowrank-model.npz'; hullpath=SPECTRAL/'hull-enclosure.npz'
    model=np.load(modelpath);hull=np.load(hullpath)
    w=model['W'];anchors=hull['anchors'];vertices=hull['vertices'];bary=hull['weights'];error=hull['error']
    assert np.isfinite(w).all() and np.isfinite(bary).all() and np.isfinite(error).all()
    assert np.all(bary>=0) and np.all(error>=0)
    assert vertices.shape==bary.shape and w.shape[0]==len(bary)
    assert np.isin(vertices,anchors).all()
    ew=exponent(w);eb=exponent(bary)
    wi=integerize(w,ew)
    bounds=[Fraction(float(x)) for x in error]
    anchor_map={int(a):i for i,a in enumerate(anchors)}
    anchorwi=wi[anchors]
    inequalities=0
    for begin in range(0,len(w),4096):
        end=min(begin+4096,len(w));b=integerize(bary[begin:end],eb)
        mass=np.sum(b,axis=1)
        assert all(x>0 for x in mass)
        v=vertices[begin:end]
        for col,bound in enumerate(bounds):
            represented=np.sum(b*wi[v,col],axis=1)
            residual=np.abs(wi[begin:end,col]*mass-represented)
            lhs=residual*bound.denominator
            rhs=mass*(bound.numerator*(1<<ew))
            assert all(lhs<=rhs), ('Failed exact inequality',begin,col)
            inequalities+=len(residual)
        if begin%65536==0:
            print(json.dumps({'rows_done':end,'elapsed_seconds':time.monotonic()-started}),flush=True)
    report={'status':'certified','arithmetic':'Exact Python integers; exact finite-binary-float decoding',
        'rows':len(w),'coordinates':w.shape[1],'mixture_width':bary.shape[1],
        'inequalities_checked':inequalities,'W_binary_scale_exponent':ew,'weight_binary_scale_exponent':eb,
        'coordinate_error_bounds':error.tolist(),'coordinate_error_bound_fractions':[str(x) for x in bounds],
        'proof':'For each row, let B_i=b_i*2^e_b and Z_j=W_j*2^e_w, exactly integral. With M=sum B_i>0, the exact convex-mixture error is |Z_j*M-sum B_i*Z_anchor_i|/(M*2^e_w). All inequalities against the supplied binary-rational coordinate bounds are verified by cross-multiplication of Python integers.',
        'array_sha256':{'W':array_sha(w),'anchors':array_sha(anchors),'vertices':array_sha(vertices),'weights':array_sha(bary)},
        'source_sha256':{'verify_hull_exact.py':sha(Path(__file__))},
        'elapsed_seconds':time.monotonic()-started}
    (ROOT/'hull-exact-integer-certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
