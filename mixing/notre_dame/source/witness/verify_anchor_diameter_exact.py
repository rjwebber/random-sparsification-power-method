"""Independent dyadic-integer anchor diameter enclosure, including powers."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import time
import math
import numpy as np
from verify_hull_exact import exponent,integerize,array_sha

ROOT=Path(__file__).resolve().parent
SPECTRAL=ROOT.parent/'spectral'

def interval(x,t):
    lo=hi=1.;a=b=float(x)
    while t:
        if t&1:lo=math.nextafter(lo*a,-math.inf);hi=math.nextafter(hi*b,math.inf)
        t//=2
        if t:a=math.nextafter(a*a,-math.inf);b=math.nextafter(b*b,math.inf)
    return lo,hi
def up(x):return math.nextafter(float(x),math.inf)

def main():
    started=time.monotonic();t=25758
    model=np.load(SPECTRAL/'lowrank-model.npz');hull=np.load(SPECTRAL/'hull-enclosure.npz')
    u,w,lam=(model[k] for k in ['U','W','lam']);anchors=hull['anchors'];err=hull['error']
    powers=lam**t
    intervals=[interval(x,t) for x in lam]
    errors=[]
    for x,p,(lo,hi) in zip(lam,powers,intervals):
        exact=F(float(x))**t
        assert F(lo)<=exact<=F(hi)
        errors.append(max(abs(F(float(p))-F(lo)),abs(F(hi)-F(float(p)))))
    eu,ew,ep=exponent(u),exponent(w[anchors]),exponent(powers)
    ui=integerize(u,eu);wi=integerize(w[anchors],ew);pi=integerize(powers,ep)
    unorm=[F(int(np.sum(np.abs(ui[:,i]))),1<<eu) for i in range(u.shape[1])]
    denominator=1<<(eu+ew+ep)
    worst=F(0);worstpair=None;records=[]
    for a in range(len(anchors)):
        for b in range(a+1,len(anchors)):
            difference=wi[a]-wi[b];coefficient=pi*difference
            total=0
            for begin in range(0,len(u),4096):
                dot=np.sum(ui[begin:begin+4096]*coefficient[None,:],axis=1)
                total+=int(np.sum(np.abs(dot)))
            center=F(total,denominator)
            allowance=sum(unorm[i]*F(int(abs(difference[i])),1<<ew)*errors[i]
                for i in range(len(lam)))
            upper=center+allowance
            records.append({'first_local':int(anchors[a]),'second_local':int(anchors[b]),
                'center_diameter':float(center),'power_allowance_upper':up(allowance),
                'exact_anchor_diameter_upper':up(upper)})
            if upper>worst:worst=upper;worstpair=[int(anchors[a]),int(anchors[b])]
        print(json.dumps({'anchors_done':a+1,'elapsed_seconds':time.monotonic()-started}),flush=True)
    enclosure=2*sum(unorm[i]*F(float(intervals[i][1]))*F(float(err[i])) for i in range(len(lam)))
    global_upper=worst+enclosure
    spectral=json.loads((SPECTRAL/'lowrank-model.json').read_text())
    published=F(spectral[f'diameter_{t}']['lowrank_global_l1_diameter_upper'])
    assert global_upper<=published
    report={'status':'certified','arithmetic':'Exact dyadic-integer dot products and norms; exact Fraction error arithmetic',
        'steps':t,'anchor_pairs':len(records),'all_anchor_coordinates':len(u),'rank':u.shape[1],
        'lambda_power_intervals_verified_by_exact_Fraction_powers':True,
        'max_anchor_diameter_upper':up(worst),'max_pair_local':worstpair,
        'hull_enclosure_allowance_upper':up(enclosure),'global_lowrank_diameter_upper':up(global_upper),
        'reported_spectral_upper_dominates_this_independent_bound':True,
        'binary_scales':{'U':eu,'W_anchors':ew,'powers':ep},
        'array_sha256':{key:array_sha(model[key]) for key in ['U','W','lam','pi']},
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'elapsed_seconds':time.monotonic()-started,'pairs':records}
    (ROOT/'anchor-diameter-exact-integer-certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='pairs'},indent=2),flush=True)

if __name__=='__main__':main()
