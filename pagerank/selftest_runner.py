"""Short, on-disk recovery and averaging-boundary checks; no production jobs."""
from pathlib import Path
import json
import time
import numpy as np
import runner as r

ROOT=r.ROOT


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}


def same(a,b):
    return all(np.array_equal(a[key],b[key])
               for key in ['final_ids','final_values','average_values','rng_words','rng_position'])


def main():
    started=time.monotonic();settings=r.plan();jobs=r.jobs(settings)
    assert len(jobs)==176 and len({r.name(j) for j in jobs})==176
    randoms=[j for j in jobs if j['method']=='random']
    assert len(randoms)==160 and len({j['compression_seed'] for j in randoms})==160
    assert settings['burn']==100000 and settings['end']==200000
    assert settings['random_replicates']==10 and 150000 in settings['trace_times']
    production_hash=r.digest(r.CODE_ROOT/'runner.py')
    checks=ROOT/'checks'/f'selftest-{time.time_ns()}'
    checks.mkdir(parents=True)
    # Miniature times exercise the exact production run/checkpoint paths.
    r.END=45;r.BURN=20;r.TRACE=[1,20,21,23,30,45]
    settings.update(end=r.END,burn=r.BURN,trace_times=r.TRACE)
    outcomes=[]
    cases=[j for j in jobs if j['m'] in [8,1000] and j['replicate']==0]
    assert len(cases)==8
    for job in cases:
        case=checks/r.name(job)
        # The first averaged iterate is x_(burn+1), and x_burn is excluded.
        r.seed_compression(job['compression_seed'])
        ids=np.array([r.SEED],dtype=np.int64);values=np.ones(1);total=np.zeros(r.model.N)
        ids,values,_,_=r.advance(ids,values,total,0,r.BURN,job['m'],job['method']=='random',float(job['theta']),r.BURN)
        assert not np.any(total)
        ids,values,_,_=r.advance(ids,values,total,r.BURN,r.BURN+1,job['m'],job['method']=='random',float(job['theta']),r.BURN)
        expected=np.zeros(r.model.N);expected[ids]=values
        assert np.array_equal(total,expected)

        r.ROOT=case/'uninterrupted'
        r.run(job,settings,time.time()+300)
        baseline=arrays(r.ROOT/'runs'/r.name(job)/'result.npz')
        assert r.complete(job,settings)

        # Manufacture a committed, post-burn checkpoint at t=23 through the
        # same atomic serialization used by production; then resume run().
        r.ROOT=case/'resumed'
        folder=r.ROOT/'runs'/r.name(job);folder.mkdir(parents=True)
        r.seed_compression(job['compression_seed'])
        ids=np.array([r.SEED],dtype=np.int64);values=np.ones(1);total=np.zeros(r.model.N)
        ids,values,error,arcs=r.advance(ids,values,total,0,23,job['m'],job['method']=='random',float(job['theta']),r.BURN)
        words,position=r.capture()
        snapshot=folder/'snapshot-000023.npz'
        r.atomic_npz(snapshot,final_ids=ids,final_values=values,average_values=total/3,
                     average_count=np.array(3),total_values=total,rng_words=words,rng_position=np.array(position))
        trace=[dict(iteration=23,average_count=3,snapshot=snapshot.name,sha256=r.digest(snapshot),
                    raw_mass=float(values.sum()),raw_support=len(values),average_mass=float(total.sum()/3))]
        cp=folder/'checkpoint-slot0.npz'
        r.atomic_npz(cp,ids=ids,values=values,total=total,rng_words=words,rng_position=np.array(position))
        r.atomic_json(folder/'checkpoint.json',dict(immutable=r.immutable(job,settings),iteration=23,
            trace=trace,max_mass_error=error,expanded_arcs=int(arcs),elapsed_seconds=0.,slot=0,
            array=cp.name,sha256=r.digest(cp)))
        r.seed_compression(1337)  # Resume must restore, not accidentally reseed.
        r.run(job,settings,time.time()+300)
        resumed=arrays(folder/'result.npz')
        assert same(baseline,resumed)
        assert r.complete(job,settings)
        meta=json.loads((folder/'result.json').read_text())
        assert meta['average_count']==25 and meta['trace'][-1]['iteration']==45
        final_snapshot=arrays(folder/'snapshot-000045.npz')
        assert np.array_equal(final_snapshot['rng_words'],resumed['rng_words'])
        assert np.array_equal(final_snapshot['total_values']/25,resumed['average_values'])
        outcomes.append(dict(job=job,status='passed',post_burn_checkpoint=23,
                             first_averaged_iterate=21,average_count=25,bitwise_equal=True))
        print(json.dumps(outcomes[-1]),flush=True)

    # A time limit commits an honest paused status and is fully resumable.
    job=cases[0];r.ROOT=checks/'deadline'
    try:r.run(job,settings,time.time()-1)
    except r.PausedIncomplete:pass
    else:raise AssertionError('Expired deadline did not pause')
    folder=r.ROOT/'runs'/r.name(job)
    assert not (folder/'result.json').exists()
    assert json.loads((folder/'status.json').read_text())['status']=='paused_incomplete'
    r.run(job,settings,time.time()+300)
    assert r.complete(job,settings)
    record=json.loads((folder/'result.json').read_text())
    record['immutable']['burn']+=1
    r.atomic_json(folder/'result.json',record)
    try:r.complete(job,settings)
    except RuntimeError:pass
    else:raise AssertionError('Incompatible complete result was accepted')
    report=dict(status='passed',runner_sha256=production_hash,
                selftest_sha256=r.digest(__file__),production_trajectories=176,
                unique_random_seeds=160,miniature_resume_cases=outcomes,
                deadline_pause_resume=True,immutable_mismatch_rejected=True,
                checks_path=str(checks),elapsed_seconds=time.monotonic()-started)
    assert r.digest(r.CODE_ROOT/'runner.py')==production_hash
    r.atomic_json(ROOT/'selftest-report.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
