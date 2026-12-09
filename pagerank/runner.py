"""Durable ten-seed PageRank rerun on the unchanged Notre Dame SCC.

Every trajectory starts at the same restart vertex.  Only the independent
random-compression seeds vary.  References are never read during iteration.
"""
from __future__ import annotations
import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

CODE_ROOT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PAGERANK_OUTPUT', CODE_ROOT/'output/ten-seeds')).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'numba-cache'))
sys.dont_write_bytecode=True
import numpy as np
import numba
from numba import njit, _helperlib

MODEL_ROOT=CODE_ROOT
COMPRESSION=CODE_ROOT/'compression.py'
import compression
import nd_scc_model as model
PRODUCT=model.sparse_product
compress=compression.compress
seed_compression=compression.seed_compression
SEED=26472;SEED_GLOBAL=26692
END=int(os.environ.get('PAGERANK_END','200000'))
BURN=int(os.environ.get('PAGERANK_BURN','100000'))
REPLICATES=int(os.environ.get('PAGERANK_REPLICATES','10'))
WORKERS=int(os.environ.get('PAGERANK_WORKERS','6'))
GRID=[int(x) for x in os.environ.get('PAGERANK_GRID','8,32,100,320,1000,3200,10000,32000').split(',')]
TRACE=sorted(set([1,10,30,100,300,1000,6000,10000,20000,40000,60000,80000,
                  BURN,120000,140000,150000,160000,180000,190000,195000,END]
                 +[BURN+k for k in [1,2,5,10,20,50,100,200,500,1000,2000,5000,10000]]))
TRACE=sorted(set(t for t in TRACE+[BURN+(END-BURN)//2,END] if 0<=t<=END))
EXPECTED_MODEL_HASH='7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'
ROBUST_SHA='3bb4ecb93e33a8fca9730ae7190f565d34a7782adc5fde3bedb80e8df36e9236'
STOP=False

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def file_record(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.part')
    with temp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(path)

def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.part')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    temp.replace(path)

def capture():
    position,words=_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())
    if len(words)!=624 or not 0<=position<=624:raise RuntimeError('Unsupported RNG state')
    return np.asarray(words,dtype=np.uint32),int(position)

def restore(words,position):
    if words.shape!=(624,) or words.dtype!=np.uint32 or not 0<=int(position)<=624:
        raise RuntimeError('Malformed RNG state')
    _helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),(int(position),[int(x) for x in words]))

def request_stop(signum,frame):
    global STOP
    STOP=True
    (ROOT/'stop.request').touch()

def plan():
    graph=model.Graph()
    if graph.n!=311369 or model.SEED!=SEED or model.SEED_GLOBAL!=SEED_GLOBAL or int(graph.global_ids[SEED])!=SEED_GLOBAL:
        raise RuntimeError('SCC dimension or personalization mismatch')
    if model.MODEL_HASH!=EXPECTED_MODEL_HASH or digest(COMPRESSION)!=ROBUST_SHA:
        raise RuntimeError('Frozen model/compression changed')
    metadata=json.loads((MODEL_ROOT/'model/metadata.json').read_text())
    graph_files={name:file_record(MODEL_ROOT/'model'/name) for name in metadata['files']}
    if any(graph_files[name]['sha256']!=rec['sha256'] or graph_files[name]['bytes']!=rec['bytes']
           for name,rec in metadata['files'].items()):raise RuntimeError('Graph checksums failed')
    return dict(model_hash=EXPECTED_MODEL_HASH,seed=SEED,seed_global=SEED_GLOBAL,n=graph.n,
        thetas=[.85,1.],mgrid=GRID,random_replicates=REPLICATES,end=END,burn=BURN,
        trace_times=TRACE,workers=WORKERS,max_wall_seconds=float(os.environ.get('PAGERANK_MAX_WALL','43200')),checkpoint_iterations=1000,
        base_seed=20261205,numpy_version=np.__version__,numba_version=numba.__version__,
        compression_sha256=digest(COMPRESSION),compression_path=str(COMPRESSION.resolve()),
        graph_module=file_record(MODEL_ROOT/'nd_scc_model.py'),
        graph_metadata=file_record(MODEL_ROOT/'model/metadata.json'),graph_files=graph_files,
        coordinate_map=file_record(MODEL_ROOT/'model/global_ids.npy'),runner_sha256=digest(__file__),
        initial='x0=e_compact26472=e_global26692; all trajectories start fresh',
        average_definition=f'sum x_t for t{BURN+1}..{END} divided by{END-BURN}',
        operator='compress AFTER each mass-preserving PageRank power product',
        ensemble=f'one fixed target/restart per theta; {REPLICATES} independent compression seeds; deterministic once',
        graph_scope='largest SCC after dangling-to-restart repair; uniform retained outgoing transitions',
        reference_independent=True,paper_changed=False)

def jobs(settings):
    return [dict(theta=theta,m=m,method=method,replicate=rep,
                 compression_seed=settings['base_seed']+round(theta*100)*1000003+m*31+rep*100003)
            for m in reversed(settings['mgrid']) for theta in settings['thetas']
            for method in ['deterministic','random']
            for rep in range(settings['random_replicates'] if method=='random' else 1)]

def name(job):return f"theta{round(job['theta']*100):03d}_m{job['m']}_{job['method']}_r{job['replicate']:02d}"

@njit(cache=False)
def advance(ids,values,total,start,stop,m,randomized,theta,burn=BURN):
    max_mass_error=0.;arcs=0
    for iteration in range(start+1,stop+1):
        candidate_ids,candidate_values,expanded=PRODUCT(ids,values,theta,SEED)
        selected,new_values=compress(candidate_values,min(m,len(candidate_values)),randomized)
        new_ids=candidate_ids[selected];order=np.argsort(new_ids)
        ids=new_ids[order];values=new_values[order]
        mass=0.
        for k in range(len(values)):mass+=values[k]
        error=abs(mass-1.);max_mass_error=max(max_mass_error,error)
        if len(values)>m or error>1e-8:raise RuntimeError('Mass or sparse-support invariant failed')
        if iteration>burn:
            for k in range(len(ids)):total[ids[k]]+=values[k]
        arcs+=expanded
    return ids,values,max_mass_error,arcs

def immutable(job,settings):
    return dict(job=job,model_hash=settings['model_hash'],seed=SEED,seed_global=SEED_GLOBAL,
        theta=float(job['theta']),end=END,burn=BURN,compression_sha256=settings['compression_sha256'],
        numpy_version=settings['numpy_version'],numba_version=settings['numba_version'],
        graph_module_sha256=settings['graph_module']['sha256'],
        graph_metadata_sha256=settings['graph_metadata']['sha256'],
        coordinate_map_sha256=settings['coordinate_map']['sha256'],runner_sha256=settings['runner_sha256'])

def validate_state(ids,values,total,t,m):
    if ids.dtype!=np.int64 or ids.ndim!=1 or values.dtype!=np.float64 or values.shape!=ids.shape:
        raise RuntimeError('Invalid sparse state shape/dtype')
    if not len(ids) or len(ids)>m or ids.min()<0 or ids.max()>=model.N or np.any(np.diff(ids)<=0):
        raise RuntimeError('Invalid sparse state indices')
    if not np.all(np.isfinite(values)) or np.any(values<0) or abs(float(values.sum(dtype=np.longdouble))-1)>1e-8:
        raise RuntimeError('Invalid sparse state mass')
    if total.shape!=(model.N,) or total.dtype!=np.float64 or not np.all(np.isfinite(total)) or np.any(total<0):
        raise RuntimeError('Invalid averaging accumulator')
    count=max(0,t-BURN)
    if abs(float(total.sum(dtype=np.longdouble))-count)>max(1e-8,count*1e-8):
        raise RuntimeError('Averaging count/mass mismatch')

def complete(job,settings):
    folder=ROOT/'runs'/name(job);path=folder/'result.json'
    if not path.exists():return False
    meta=json.loads(path.read_text())
    if meta.get('immutable')!=immutable(job,settings) or meta.get('average_count')!=END-BURN:
        raise RuntimeError('Incompatible completed job: '+name(job))
    if meta.get('status')!='complete' or digest(folder/'result.npz')!=meta['sha256']:
        raise RuntimeError('Invalid completed job')
    if not meta.get('trace') or meta['trace'][-1]['iteration']!=END:raise RuntimeError('Missing final trace')
    for point in meta['trace']:
        if digest(folder/point['snapshot'])!=point['sha256']:raise RuntimeError('Snapshot checksum failed')
    return True

class PausedIncomplete(Exception):pass

def run(job,settings,deadline):
    folder=ROOT/'runs'/name(job);folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if complete(job,settings):return dict(job=job,status='reused')
    imm=immutable(job,settings);cpath=folder/'checkpoint.json'
    t=0;ids=np.array([SEED],dtype=np.int64);values=np.ones(1);total=np.zeros(model.N)
    trace=[];max_error=0.;expanded_arcs=0;slot=1;prior_elapsed=0.
    seed_compression(job['compression_seed'])
    if cpath.exists():
        cp=json.loads(cpath.read_text())
        if cp['immutable']!=imm:raise RuntimeError('Checkpoint immutable mismatch')
        path=folder/cp['array']
        if digest(path)!=cp['sha256']:raise RuntimeError('Checkpoint checksum failed')
        with np.load(path,allow_pickle=False) as data:
            ids=data['ids'];values=data['values'];total=data['total']
            restore(data['rng_words'],int(data['rng_position']))
        t=cp['iteration'];trace=cp['trace'];max_error=cp['max_mass_error'];expanded_arcs=cp['expanded_arcs']
        slot=cp['slot'];prior_elapsed=cp['elapsed_seconds']
    if not 0<=t<=END:raise RuntimeError('Invalid checkpoint iteration')
    validate_state(ids,values,total,t,job['m']);started=time.monotonic()

    def snapshot():
        count=max(0,t-BURN);average=total/count if count else np.empty(0)
        words,position=capture()
        path=folder/f'snapshot-{t:06d}.npz'
        atomic_npz(path,final_ids=ids,final_values=values,average_values=average,average_count=np.array(count),
                   total_values=total,rng_words=words,rng_position=np.array(position))
        return dict(iteration=t,average_count=count,snapshot=path.name,sha256=digest(path),
            raw_mass=float(values.sum(dtype=np.longdouble)),raw_support=len(values),
            average_mass=float(average.sum(dtype=np.longdouble)) if count else None)

    def checkpoint():
        nonlocal slot
        words,position=capture();slot=1-slot;array=f'checkpoint-slot{slot}.npz'
        atomic_npz(folder/array,ids=ids,values=values,total=total,rng_words=words,rng_position=np.array(position))
        atomic_json(cpath,dict(immutable=imm,iteration=t,trace=trace,max_mass_error=max_error,
            expanded_arcs=expanded_arcs,elapsed_seconds=prior_elapsed+time.monotonic()-started,
            slot=slot,array=array,sha256=digest(folder/array)))

    if not trace:trace.append(snapshot());checkpoint()
    stops=sorted(set(TRACE+list(range(1000,END+1,1000))))
    for stop in stops:
        if stop<=t:continue
        if time.time()>=deadline or (ROOT/'stop.request').exists():
            checkpoint();atomic_json(folder/'status.json',dict(status='paused_incomplete',iteration=t,pid=os.getpid()))
            raise PausedIncomplete('Bound reached; checkpoint and RNG retained')
        ids,values,error,arcs=advance(ids,values,total,t,stop,job['m'],job['method']=='random',float(job['theta']),BURN)
        t=stop;max_error=max(max_error,error);expanded_arcs+=int(arcs)
        if t in TRACE:trace.append(snapshot())
        if t%1000==0:checkpoint()
        atomic_json(folder/'status.json',dict(status='running',pid=os.getpid(),iteration=t,
            elapsed_seconds=prior_elapsed+time.monotonic()-started,max_mass_error=max_error))
    validate_state(ids,values,total,t,job['m'])
    words,position=capture();average=total/(END-BURN);path=folder/'result.npz'
    atomic_npz(path,final_ids=ids,final_values=values,average_values=average,rng_words=words,rng_position=np.array(position))
    final=dict(status='complete',immutable=imm,average_count=END-BURN,trace=trace,
        max_mass_error=max_error,expanded_arcs=expanded_arcs,elapsed_seconds=prior_elapsed+time.monotonic()-started,
        raw_mass=float(values.sum(dtype=np.longdouble)),average_mass=float(average.sum(dtype=np.longdouble)),
        raw_support=len(values),average_support=int(np.count_nonzero(average)),
        sha256=digest(path),reference_independent=True)
    atomic_json(folder/'result.json',final);atomic_json(folder/'status.json',dict(status='complete',pid=os.getpid(),iteration=END))
    return dict(job=job,status='complete',elapsed_seconds=final['elapsed_seconds'])

def main():
    lock=(ROOT/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,request_stop)
    (ROOT/'stop.request').unlink(missing_ok=True)
    settings=plan();path=ROOT/'plan.json'
    if path.exists() and json.loads(path.read_text())!=settings:raise RuntimeError('Refusing to change the saved scientific plan')
    test=ROOT/'selftest-report.json'
    if not test.exists():raise RuntimeError('Runner selftest report missing')
    tested=json.loads(test.read_text())
    if tested.get('status')!='passed' or tested.get('runner_sha256')!=settings['runner_sha256']:
        raise RuntimeError('Current runner has not passed recovery checks')
    atomic_json(path,settings)
    alljobs=jobs(settings)
    expected=len(settings['thetas'])*len(GRID)*(REPLICATES+1)
    if len(alljobs)!=expected or len({name(j) for j in alljobs})!=expected:raise RuntimeError('Duplicate or incomplete job grid')
    todo={name(j):j for j in alljobs if not complete(j,settings)}
    done=len(alljobs)-len(todo);started=time.monotonic();deadline=time.time()+settings['max_wall_seconds']
    failures=[];paused=[];active={}
    atomic_json(ROOT/'status.json',dict(status='running',pid=os.getpid(),total=len(alljobs),complete=done,active=0,pending=len(todo),failures=[]))
    with cf.ProcessPoolExecutor(max_workers=settings['workers']) as pool:
        while True:
            bounded=STOP or time.time()>=deadline or (ROOT/'stop.request').exists() or bool(failures) or bool(paused)
            if not bounded:
                for key,job in list(todo.items()):
                    if len(active)>=settings['workers']:break
                    active[pool.submit(run,job,settings,deadline)]=job;del todo[key]
            finished,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED) if active else (set(),set())
            for future in finished:
                job=active.pop(future)
                try:outcome=future.result();done+=1;print(json.dumps(outcome),flush=True)
                except PausedIncomplete as error:
                    paused.append(dict(job=job,error=str(error)));todo[name(job)]=job
                except Exception as error:
                    failures.append(dict(job=job,error=repr(error)));print(json.dumps(failures[-1]),flush=True)
                    (ROOT/'stop.request').touch()
            status='paused_incomplete' if bounded and not active else 'running'
            atomic_json(ROOT/'status.json',dict(status=status,pid=os.getpid(),total=len(alljobs),complete=done,
                active=len(active),pending=len(todo),failures=failures,paused=paused,elapsed_seconds=time.monotonic()-started))
            if not active:
                if done==len(alljobs) or bounded:break
    final='complete' if done==len(alljobs) else ('failed' if failures else 'paused_incomplete')
    atomic_json(ROOT/'status.json',dict(status=final,pid=os.getpid(),total=len(alljobs),complete=done,
        pending=len(alljobs)-done,failures=failures,paused=paused,elapsed_seconds=time.monotonic()-started))
    if final!='complete':raise SystemExit(2)

if __name__=='__main__':main()
