"""Independently rescan all 176 trajectories and render the revised figure."""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import argparse
import os
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'output/ten-seeds')
parser.add_argument('--references',type=Path)
args=parser.parse_args()
if args.references:os.environ['PAGERANK_REFERENCES']=str(args.references.resolve())
saved=json.loads((args.output/'plan.json').read_text())
os.environ.update(PAGERANK_OUTPUT=str(args.output.resolve()),PAGERANK_END=str(saved['end']),
    PAGERANK_BURN=str(saved['burn']),PAGERANK_REPLICATES=str(saved['random_replicates']),
    PAGERANK_GRID=','.join(map(str,saved['mgrid'])),PAGERANK_WORKERS=str(saved['workers']))
import runner as r
import plot_support as p


def averaging_window(end,burn):
    count=end-burn
    if count<=0 or count%2:
        raise RuntimeError('Late-block diagnostic needs two equal nonempty halves')
    return dict(begin=burn+1,end=end,count=count,midpoint=burn+count//2,
                half_count=count//2)


def scan_job(job,folder,target,epsilon,end,burn,record):
    """Scan one real job; test code may use this on older, explicitly labeled data."""
    window=averaging_window(end,burn)
    rows=[];trajectory=[];checks=[];first=None;raw_midpoint=None;replay=None
    result_path=folder/'result.npz'
    if r.digest(result_path)!=record['sha256']:raise RuntimeError('Result checksum failed')
    with np.load(result_path,allow_pickle=False) as data:
        ids=data['final_ids'];raw=data['final_values'];average=data['average_values']
        for estimate,values,dense in [('raw',raw,False),('average',average,True)]:
            mass=p.valid_values(ids,values,len(target),job['m'],dense)
            l1,l2,numerical=p.rescan(ids,values,target,dense)
            l1lo,l1hi=p.bounds(l1,epsilon+numerical)
            l2lo,l2hi=p.bounds(l2,epsilon+numerical)
            rows.append(dict(theta=job['theta'],m=job['m'],method=job['method'],
                replicate=job['replicate'],compression_seed=job['compression_seed'],estimate=estimate,
                l1_error=l1,l1_lower=l1lo,l1_upper=l1hi,l2_error=l2,l2_lower=l2lo,l2_upper=l2hi,
                reference_epsilon=epsilon,metric_rounding_allowance=numerical,end=end,burn=burn))
            checks.append(dict(job=job,estimate=estimate,mass=mass,
                               support=int(np.count_nonzero(values)),l1=l1,l2=l2))
        full=np.array(average,copy=True)
        raw_end=np.zeros(len(target));raw_end[ids]=raw
    for point in record['trace']:
        path=folder/point['snapshot']
        if r.digest(path)!=point['sha256']:raise RuntimeError('Snapshot checksum failed')
        with np.load(path,allow_pickle=False) as data:
            ids=data['final_ids'];raw=data['final_values'];avg=data['average_values']
            count=int(data['average_count'])
            if count!=max(0,point['iteration']-burn):
                raise RuntimeError('Snapshot averaging window differs')
            estimates=[('raw',raw,False)]+([('average',avg,True)] if count else [])
            for estimate,values,dense in estimates:
                p.valid_values(ids,values,len(target),job['m'],dense)
                l1,l2,numerical=p.rescan(ids,values,target,dense)
                l1lo,l1hi=p.bounds(l1,epsilon+numerical)
                l2lo,l2hi=p.bounds(l2,epsilon+numerical)
                trajectory.append(dict(theta=job['theta'],m=job['m'],method=job['method'],
                    replicate=job['replicate'],compression_seed=job['compression_seed'],estimate=estimate,
                    iteration=point['iteration'],average_count=count,l1_error=l1,l1_lower=l1lo,l1_upper=l1hi,
                    l2_error=l2,l2_lower=l2lo,l2_upper=l2hi,metric_rounding_allowance=numerical))
            if point['iteration']==window['midpoint']:
                if count!=window['half_count']:raise RuntimeError('Midpoint average has wrong sample count')
                first=np.array(avg,copy=True)
                raw_midpoint=np.zeros(len(target));raw_midpoint[ids]=raw
    if first is None:raise RuntimeError('First-half averaging snapshot is missing')
    late=2*full-first
    if late.min()<-1e-10:raise RuntimeError('Late-block reconstruction became negative')
    late=np.maximum(late,0.)
    p.valid_values(np.empty(0),late,len(target),dense=True)
    diagnostics=dict(theta=job['theta'],m=job['m'],method=job['method'],replicate=job['replicate'],
        compression_seed=job['compression_seed'],midpoint_iteration=window['midpoint'],end_iteration=end,
        first_half_samples=window['half_count'],last_half_samples=window['half_count'],full_samples=window['count'],
        first_vs_last_l1=float(np.abs(first-late).sum(dtype=np.longdouble)),
        raw_midpoint_vs_raw_end_l1=float(np.abs(raw_midpoint-raw_end).sum(dtype=np.longdouble)))
    for name,values in [('first_half',first),('last_half',late),('full',full)]:
        l1,l2,numerical=p.rescan(np.empty(0),values,target,True)
        diagnostics[name+'_average_l1']=l1;diagnostics[name+'_average_l2']=l2
        diagnostics[name+'_metric_rounding_allowance']=numerical
    return rows,trajectory,checks,diagnostics,replay


def tail_rows(refs,grid):
    answer=[]
    for theta,(meta,values) in refs.items():
        descending=np.sort(values)[::-1].astype(np.longdouble)
        unit=float(np.finfo(np.longdouble).eps/2)
        for m in grid:
            tail=float(descending[m:].sum(dtype=np.longdouble))
            rounding=p.gamma(len(values)+8,unit)*(tail+1)+4*2.**-53
            lo,hi=p.bounds(tail,meta['epsilon']+rounding)
            # L2 optimum: redistribute the retained mass deficit uniformly
            # over the m largest entries. The L1 reference bound also bounds
            # its L2 uncertainty, since distance to a fixed set is Lipschitz.
            deficit=float(1-descending[:m].sum(dtype=np.longdouble))
            if deficit<0:raise RuntimeError('L2 sparse baseline needs a nonnegative retained deficit')
            l2=float(np.sqrt((descending[m:]*descending[m:]).sum(dtype=np.longdouble)+np.longdouble(deficit)**2/m))
            l2lo,l2hi=p.bounds(l2,meta['epsilon']+rounding)
            answer.append(dict(theta=theta,m=m,tail=tail,tail_lower=lo,tail_upper=min(1.,hi),
                best_sparse_l1=2*tail,best_sparse_l1_lower=2*lo,best_sparse_l1_upper=2*min(1.,hi),
                best_sparse_l2=l2,best_sparse_l2_lower=l2lo,best_sparse_l2_upper=l2hi,
                reference_epsilon=meta['epsilon']))
    return answer


def main():
    settings=json.loads((r.ROOT/'plan.json').read_text())
    if settings['model_hash']!=r.model.MODEL_HASH or settings['n']!=r.model.N:
        raise RuntimeError('Postprocessor model mismatch')
    alljobs=r.jobs(settings)
    if not all(r.complete(job,settings) for job in alljobs):
        raise RuntimeError('Requested ensemble incomplete')
    refs={theta:p.reference(theta) for theta in settings['thetas']}
    rows=[];trajectory=[];checks=[];diagnostics=[];replays=[]
    for number,job in enumerate(alljobs,1):
        folder=r.ROOT/'runs'/r.name(job)
        record=json.loads((folder/'result.json').read_text())
        if record.get('average_count')!=r.END-r.BURN:
            raise RuntimeError('Final result uses another averaging count')
        meta,target=refs[job['theta']]
        out=scan_job(job,folder,target,meta['epsilon'],r.END,r.BURN,record)
        rows.extend(out[0]);trajectory.extend(out[1]);checks.extend(out[2]);diagnostics.append(out[3])
        if out[4] is not None:replays.append(out[4])
        print(json.dumps(dict(rescanned=number,total=len(alljobs),job=r.name(job))),flush=True)
    tails=tail_rows(refs,settings['mgrid'])
    for row in rows:
        if row['estimate']=='raw':
            baseline=next(x for x in tails if x['theta']==row['theta'] and x['m']==row['m'])
            for metric in ['l1','l2']:
                if row[metric+'_upper']<baseline['best_sparse_'+metric+'_lower']-1e-8:
                    raise RuntimeError('Sparse-vector approximation lower bound failed')
    groups=[]
    for theta in settings['thetas']:
        for m in settings['mgrid']:
            for method in ['deterministic','random']:
                for estimate in ['raw','average']:
                    group=[x for x in rows if x['theta']==theta and x['m']==m
                           and x['method']==method and x['estimate']==estimate]
                    row=dict(theta=theta,m=m,method=method,estimate=estimate)
                    for metric in ['l1','l2']:
                        row.update({metric+'_'+k:v for k,v in p.aggregate(group,method,settings['random_replicates'],metric).items()})
                    groups.append(row)
    p.csv_write(r.ROOT/'summary/final_errors.csv',rows)
    p.csv_write(r.ROOT/'summary/trajectory_errors.csv',trajectory)
    p.csv_write(r.ROOT/'summary/ensemble_summary.csv',groups)
    p.csv_write(r.ROOT/'summary/tails.csv',tails)
    p.csv_write(r.ROOT/'summary/postburn_diagnostics.csv',diagnostics)
    window=averaging_window(r.END,r.BURN)
    quality=dict(status='passed',trajectories=len(alljobs),error_rows=len(rows),checks=checks,
        model_hash=r.model.MODEL_HASH,seed=r.SEED,seed_global=r.SEED_GLOBAL,end=r.END,burn=r.BURN,
        random_replicates=settings['random_replicates'],reference_errors={str(t):ref[0]['epsilon'] for t,ref in refs.items()},
        references={str(t):dict(manifest=ref[0]['manifest'],sha256=ref[0]['manifest_sha256']) for t,ref in refs.items()},
        theta1_target='Unique stationary vector of the same irreducible, aperiodic repaired-SCC Q',
        averaging_window=window,averaging_definition=f'sum x_t for t{r.BURN+1}..{r.END} divided by{r.END-r.BURN}',
        initial='Fresh x0=e_local26472=e_global26692; same fixed restart for both theta values',
        ordinary_power_plotted=False,
        source_hashes={path.name:r.digest(path) for path in [Path(__file__),r.CODE_ROOT/'plot_support.py',
            r.CODE_ROOT/'runner.py',r.COMPRESSION,p.STYLE_PATH]},paper_changed=False)
    r.atomic_json(r.ROOT/'summary/quality.json',quality)
    artifacts=p.plot(rows,tails,settings,quality,output=r.ROOT/'figures',stem='notre_dame_scc',
        production=settings['end']==200000 and settings['burn'] in [100000,180000])
    r.atomic_json(r.ROOT/'summary/artifacts.json',dict(status='complete',artifacts=artifacts,
        quality=r.digest(r.ROOT/'summary/quality.json')))
    print(json.dumps(dict(status='complete',trajectories=len(alljobs),error_rows=len(rows),artifacts=artifacts)),flush=True)


if __name__=='__main__':main()
