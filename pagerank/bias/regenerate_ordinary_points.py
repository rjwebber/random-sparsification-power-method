"""Optional expensive regeneration of the ordinary-power point certificates.

Uses the unchanged original balanced product kernel and the original
gamma(depth+8) forward-error argument. No sparsification or Monte Carlo
sampling is involved. Model and certified-reference paths are parameters.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
from scipy import sparse

from balanced_kernel import advance

ROOT = Path(__file__).resolve().parent
EXPECTED_HASH = '7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'
EXPECTED_Q = '546252105f0c470c549b6f94e772e02bf4366b8530d7ab967b678175ce201ee1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def up(value):
    # Keep the original one-ulp outward allowance, including when conversion
    # of an exact rational happens to be rounded upwards already.
    return math.nextafter(float(value), math.inf)


def atomic_json(path, data):
    temp = path.with_name(path.name + '.part')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def atomic_npy(path, data):
    temp = path.with_name(path.name + '.part')
    with temp.open('wb') as stream:
        np.save(stream, data)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT.parent/'model', help='Prepared pagerank/model folder.')
    parser.add_argument('--reference', type=Path, default=ROOT.parent/'references/theta100', help='Certified theta=1 reference folder.')
    parser.add_argument('--output', type=Path, default=ROOT/'output/ordinary', help='Fresh output/checkpoint folder.')
    parser.add_argument('--end', type=int, default=180000, help='Use 1000 for a short check; full default is 180000.')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    assert 1 <= args.end <= 180000
    model = json.loads((args.model/'metadata.json').read_text())
    qpath = args.model/'Q.npz'
    assert model['status'] == 'validated' and model['model_hash'] == EXPECTED_HASH
    assert model['n'] == 311369 and model['seed_global'] == 26692 and model['seed_local'] == 26472
    assert sha(qpath) == EXPECTED_Q
    q = sparse.load_npz(qpath).tocsc()
    degree = np.diff(q.indptr)
    assert np.all(degree > 0)
    assert np.array_equal(q.data, np.repeat(1./degree, degree))
    c = q.tocsr()
    assert c.shape == (311369, 311369)
    reference_path = args.reference/'manifest.json'
    reference = json.loads(reference_path.read_text())
    assert reference['status'] == 'certified' and reference['theta'] == 1.
    assert reference['model_hash'] == EXPECTED_HASH and reference['epsilon'] > 0
    target_path = args.reference/reference['values']['path']
    assert sha(target_path) == reference['values']['sha256']
    target = np.load(target_path)
    assert target.shape == (311369,) and np.all(target >= 0)
    target_mass = math.fsum(map(float, target))
    frozen = json.loads((ROOT/'inputs/ordinary-power-status.json').read_text())
    stops = sorted(set([x['iteration'] for x in frozen['points'] if x['iteration'] <= args.end] + [args.end]))
    maximum = int(np.diff(c.indptr).max())
    depth = (maximum-1).bit_length()
    unit = 2.**-53
    operations = depth + 8
    gamma = up(operations*unit/(1.-operations*unit))
    step_bound = F(up(gamma + 1e-300))
    immutable = dict(model_hash=EXPECTED_HASH, Q_sha256=sha(qpath),
        reference_manifest_sha256=sha(reference_path), reference_values_sha256=sha(target_path),
        driver_sha256=sha(Path(__file__)), kernel_sha256=sha(ROOT/'balanced_kernel.py'),
        end=args.end, stops=stops)
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output/'ordinary-power-status.json'
    started = time.monotonic()
    points = []
    previous = 0
    slot = 0
    elapsed = 0.
    if status_path.exists():
        if not args.resume:
            raise RuntimeError('Output already contains a run; use a fresh directory or --resume.')
        status = json.loads(status_path.read_text())
        assert status['immutable'] == immutable
        state_path = args.output/status['checkpoint']['array']
        assert sha(state_path) == status['checkpoint']['sha256']
        x = np.load(state_path)
        points = status['points']
        previous = points[-1]['iteration']
        slot = status['checkpoint']['slot']
        elapsed = status['elapsed_seconds']
        if status['status'] == 'complete':
            print(json.dumps(dict(status='already complete', points=len(points), output=str(status_path))))
            return
    else:
        x = np.zeros(len(target)); x[model['seed_local']] = 1.
    other = np.empty_like(x)
    work = np.empty(maximum)
    for stop in stops:
        if stop <= previous:
            continue
        x, other = advance(c.indptr, c.indices, c.data, x, other, work, stop-previous)
        previous = stop
        measured = math.fsum(abs(float(a)-float(b)) for a,b in zip(x,target))
        mass = math.fsum(map(float, x))
        metric_error = up(4*unit*(abs(mass)+abs(target_mass)+measured+1.))
        product = stop*step_bound
        assert product < 1
        forward = up(product/(1-product))
        uncertainty = up(reference['epsilon']+forward+metric_error)
        point = dict(iteration=stop, elapsed_seconds=elapsed+time.monotonic()-started,
            l1_to_saved_reference=measured,
            exact_seed_trajectory_l1_lower=max(0.,math.nextafter(measured-uncertainty,-math.inf)),
            exact_seed_trajectory_l1_upper=up(measured+uncertainty),
            forward_l1_error_upper=forward, metric_rounding_allowance=metric_error,mass=mass)
        points.append(point)
        slot = 1-slot
        state_path = args.output/f'checkpoint-slot{slot}.npy'
        atomic_npy(state_path, x)
        status = dict(status='complete' if stop == args.end else 'running', pid=os.getpid(),
            model_hash=EXPECTED_HASH,theta=1.,seed=model['seed_local'],seed_global=model['seed_global'],
            reference_epsilon=reference['epsilon'],points=points,immutable=immutable,
            elapsed_seconds=point['elapsed_seconds'],pairwise_sum_depth=depth,gamma_operations=operations,
            per_step_relative_error_upper=gamma,
            forward_error_method='E_t<=t*beta/(1-t*beta), beta=gamma(depth+8)+underflow allowance; exact stochastic Q is nonexpansive',
            checkpoint=dict(array=state_path.name,sha256=sha(state_path),slot=slot),
            full_point_schedule_recomputed=args.end == 180000)
        atomic_json(status_path,status)
        print(json.dumps(point),flush=True)
    print(json.dumps(dict(status='complete',points=len(points),end=args.end,output=str(status_path))))


if __name__ == '__main__':
    main()
