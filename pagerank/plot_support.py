"""Reference validation, independent error scans, and the paper's IBM style."""
from __future__ import annotations
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import support as r

STYLE_PATH=Path(__file__).resolve().parent/'style.py'
spec=importlib.util.spec_from_file_location('notre_dame_ten_seed_style',STYLE_PATH)
style=importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
FIGURE_STEM='notre_dame_scc_ten_seeds'


def reference(theta):
    folder=Path(os.environ.get('PAGERANK_REFERENCES',Path(__file__).resolve().parent/'references'))/f'theta{round(theta*100):03d}'
    path=folder/'manifest.json'
    meta=json.loads(path.read_text())
    local=int(meta.get('seed_local',meta.get('seed',-1)))
    global_id=int(meta.get('seed_global',-1))
    if (meta['model_hash']!=r.model.MODEL_HASH or float(meta['theta'])!=theta
        or int(meta['n'])!=r.model.N or local!=r.SEED or global_id!=r.SEED_GLOBAL):
        raise RuntimeError('Reference model/theta/restart/coordinate mismatch')
    epsilon=meta.get('epsilon',meta.get('l1_error_bound',meta.get('l1_error_upper')))
    if (not(meta.get('certified') or meta.get('status')=='certified')
        or epsilon is None or not math.isfinite(epsilon) or not 0<=epsilon<=1e-6):
        raise RuntimeError('Reference is not certified precisely enough')
    value_path=Path(meta['values']['path'])
    if not value_path.is_absolute():value_path=folder/value_path
    if r.digest(value_path)!=meta['values']['sha256']:
        raise RuntimeError('Reference checksum failed')
    values=np.load(value_path,mmap_mode='r',allow_pickle=False)
    if (values.shape!=(r.model.N,) or values.dtype!=np.float64
        or np.any(values<0) or not np.isfinite(values).all()):
        raise RuntimeError('Invalid reference vector')
    return dict(meta,epsilon=float(epsilon),manifest=str(path.resolve()),
                manifest_sha256=r.digest(path)),values


def csv_write(path,rows):
    if not rows:raise RuntimeError('Refusing an empty numerical table')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def gamma(count,unit=2.**-53):
    x=count*unit
    if not 0<=x<1:raise ValueError('Invalid roundoff bound')
    return math.nextafter(x/(1-x),math.inf)


def bounds(value,error):
    if not math.isfinite(value) or not math.isfinite(error) or error<0:
        raise RuntimeError('Invalid error interval')
    return max(0.,math.nextafter(value-error,-math.inf)),math.nextafter(value+error,math.inf)


def rescan(ids,values,target,dense=False):
    delta=-np.asarray(target,dtype=np.longdouble)
    if dense:delta+=np.asarray(values,dtype=np.longdouble)
    else:delta[ids]+=np.asarray(values,dtype=np.longdouble)
    l1=float(np.abs(delta).sum(dtype=np.longdouble))
    l2=float(np.sqrt((delta*delta).sum(dtype=np.longdouble)))
    numerical=gamma(len(target)+8,float(np.finfo(np.longdouble).eps/2))*(l1+3)
    return l1,l2,numerical


def valid_values(ids,values,n,budget=None,dense=False):
    if dense:
        if values.shape!=(n,):raise RuntimeError('Invalid dense vector shape')
    elif (ids.ndim!=1 or not len(ids) or len(ids)!=len(values)
          or ids.min()<0 or ids.max()>=n or np.any(np.diff(ids)<=0)
          or(budget is not None and len(ids)>budget)):
        raise RuntimeError('Invalid sparse coordinates or sparsity budget')
    mass=float(values.sum(dtype=np.longdouble))
    if np.any(values<0) or not np.isfinite(values).all() or abs(mass-1)>1e-8:
        raise RuntimeError('Invalid vector mass/entries')
    return mass


def aggregate(group,method,replicates,metric='l1'):
    count=replicates if method=='random' else 1
    if len(group)!=count or {x['replicate'] for x in group}!=set(range(count)):
        raise RuntimeError('Incomplete or duplicate ensemble group')
    values=np.array([x[f'{metric}_error'] for x in group])
    if not np.isfinite(values).all():raise RuntimeError('Nonfinite plot values')
    lo=np.array([x[f'{metric}_lower'] for x in group])
    hi=np.array([x[f'{metric}_upper'] for x in group])
    summary=dict(mean=float(values.mean()),mean_lower=float(lo.mean()),mean_upper=float(hi.mean()),
                q20=float(np.quantile(values,.2)),q80=float(np.quantile(values,.8)),
                q20_lower=float(np.quantile(lo,.2)),q80_upper=float(np.quantile(hi,.8)),count=count)
    if metric=='l1':
        summary.update(rms=float(np.sqrt(np.square(values).mean())),
                       rms_lower=float(np.sqrt(np.square(lo).mean())),
                       rms_upper=float(np.sqrt(np.square(hi).mean())))
    return summary


def plot(rows,tails,settings,quality,output=None,stem=FIGURE_STEM,production=True):
    """Render RMS L1 for the paper and the additional mean L2 comparison."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if production:
        expected=len(settings['thetas'])*len(settings['mgrid'])*(settings['random_replicates']+1)
        if (quality.get('status')!='passed' or quality.get('trajectories')!=expected
            or quality.get('error_rows')!=2*expected):
            raise RuntimeError('Figure requires the complete validated ensemble')
    folder=Path(output) if output else r.ROOT/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    for metric in ['l1','l2']:
        statistic='rms' if metric=='l1' else 'mean'
        aggregation='Root mean square' if metric=='l1' else 'Arithmetic mean'
        style.styles()
        fig,axes=plt.subplots(1,2,figsize=(style.WIDTH,2.3),sharey=True)
        fig.subplots_adjust(left=.11,right=.74,bottom=.22,top=.94)
        manifest=dict(dataset='Notre Dame induced largest SCC of dangling-repaired graph',
            n=settings.get('n',r.model.N),theta=settings['thetas'],seed=r.SEED,seed_global=r.SEED_GLOBAL,
            end=settings['end'],burn=settings['burn'],random_replicates=settings['random_replicates'],
            production=production,paper_changed=False,metric=metric,model_hash=settings.get('model_hash'),
            aggregation=f"{aggregation} of individual errors over {settings['random_replicates']} independent sparsification seeds for one fixed restart vertex",
            band='20th percentile of lower error bounds to 80th percentile of upper error bounds' if metric=='l2' else None,
            reference_errors=quality.get('reference_errors'),references=quality.get('references'),
            baseline_meaning='Best m-sparse stochastic vector; averages may exceed m nonzeros',
            colors=style.COLORS,curves={},baseline={},font_TeX_points=10,width_inches=style.WIDTH,
            title_location='center',legend_location='center right, one vertical column',
            smoke_test=not production)
        point_values=[]
        for ax,theta in zip(axes,settings['thetas']):
            grid=settings['mgrid']
            for name in list(style.STYLES)[:-1]:
                method,estimate=name.split('_',1)
                points=[aggregate([x for x in rows if x['theta']==theta and x['m']==m
                                   and x['method']==method and x['estimate']==estimate],method,
                                  settings['random_replicates'],metric) for m in grid]
                color,line,marker,_=style.STYLES[name]
                errors=[x[statistic] for x in points]
                high=[x['q80_upper'] for x in points]
                ax.plot(grid,style.positive(errors),color=color,linestyle=line,marker=marker,
                        markeredgecolor='white',markeredgewidth=.4,zorder=4)
                if metric=='l2' and method=='random':
                    low=[x['q20_lower'] for x in points]
                    ax.fill_between(grid,style.log_band(low),style.log_band(high),
                                    color=color,alpha=.12,linewidth=0,zorder=1)
                manifest['curves'][f'{theta:g}_{name}']=dict(m=grid,points=points)
                point_values.extend(errors+high)
            baseline=[next(x for x in tails if x['theta']==theta and x['m']==m) for m in grid]
            field=f'best_sparse_{metric}'
            ax.plot(grid,style.positive([x[field] for x in baseline]),color=style.COLORS['magenta'],linestyle='--',linewidth=1.5)
            ax.fill_between(grid,style.log_band([x[field+'_lower'] for x in baseline]),
                            style.log_band([x[field+'_upper'] for x in baseline]),
                            color=style.COLORS['magenta'],alpha=.1,linewidth=0)
            manifest['baseline'][str(theta)]=baseline
            style.decorate(ax,'Sparsity budget $m$',rf'$\theta={theta:g}$')
            ax.set_xlim(grid[0]/1.12,grid[-1]*1.12)
        positive=[x for x in point_values if x>0 and math.isfinite(x)]
        if not positive:raise RuntimeError('No positive errors to plot')
        lower=10**math.floor(math.log10(min(positive)/1.5))
        upper=2.1 if metric=='l1' else 1.5
        axes[0].set_ylim(lower,upper)
        axes[0].set_ylabel(r'$\ell^1$ error' if metric=='l1' else r'$\ell^2$ error',labelpad=4)
        anchor=style.panel_layout(fig,axes)
        handles=[Line2D([],[],color=c,linestyle=ls,marker=mk,label=label,markersize=3.5,linewidth=1.35)
                 for c,ls,mk,label in style.STYLES.values()]
        legend=fig.legend(handles=handles,loc='center left',bbox_to_anchor=anchor,ncol=1,
                          frameon=False,handlelength=1.3,handletextpad=.35,labelspacing=.4,
                          borderaxespad=0.,borderpad=0.)
        for text in legend.get_texts():text.set_linespacing(1.)
        manifest['display_limits']=dict(lower=lower,upper=upper,
            baseline_clipping='Values below the log-axis floor remain off-scale; true values and intervals are saved')
        paths=[folder/f'{stem}_{metric}.{ext}' for ext in ['png','pdf']]
        fig.savefig(paths[0],dpi=300);fig.savefig(paths[1])
        r.atomic_json(folder/f'{stem}_{metric}_manifest.json',manifest)
        plt.close(fig)
        artifacts.extend(map(str,paths))
    return artifacts
