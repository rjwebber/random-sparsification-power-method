"""Bound the actual ten-seed experiment's deterministic initialization bias.

For unbiased sparsification, E[x_s] = Q^s r exactly in the mathematical
algorithm, irrespective of m. This bounds ||E[average]-v||_1, not the mean
norm error, and not floating-point effects in the sparsified implementation.

Each frozen ordinary-power point already encloses its numerical propagation
and stationary-reference errors. Combine those bounds with the certified
mixing block; no eigensolver accuracy assumption or fitted rate is used.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
MIXING_CERTIFICATE = ROOT.parent.parent / 'mixing/notre_dame/source/exact-mixing-certificate.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def up(value):
    result = float(value)
    return math.nextafter(result, math.inf) if F(result) < value else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ordinary', type=Path, default=ROOT/'inputs/ordinary-power-status.json')
    parser.add_argument('--mixing', type=Path, default=MIXING_CERTIFICATE)
    parser.add_argument('--output', type=Path, default=ROOT/'output/average-bias-certificate.json')
    args = parser.parse_args()
    ordinary = json.loads(args.ordinary.read_text())
    mixing = json.loads(args.mixing.read_text())
    assert ordinary['status'] == 'complete'
    assert mixing['status'] == 'certified'
    assert ordinary['model_hash'] == mixing['model_hash']
    assert ordinary['seed'] == 26472 and ordinary['seed_global'] == 26692
    tau = mixing['exact_mixing_time']
    assert tau == 25758 and mixing['alpha_at_T_upper'] < .5
    begin, end = 100001, 200000
    count = end - begin + 1
    points = [(x['iteration'], F(x['exact_seed_trajectory_l1_upper']))
              for x in ordinary['points'] if x['iteration'] <= end]
    # On [a,b), the set of eligible observations and every block exponent
    # floor((s-j)/tau) is constant. Thus this partitions the exact integer
    # sum without evaluating 100,000 bounds in floating point.
    boundaries = {begin, end + 1}
    for step, error in points:
        first = max(0, (begin-step)//tau)
        last = (end-step)//tau
        for k in range(first, last + 1):
            boundary = step + k*tau
            if begin < boundary <= end:
                boundaries.add(boundary)
    boundaries = sorted(boundaries)
    total = F(0)
    segments = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        candidates = [(error / 2**((a-step)//tau), step)
                      for step,error in points if step <= a]
        bound, witness = min(candidates)
        total += (b-a)*bound
        segments.append(dict(begin=a, end=b-1, count=b-a,
                             bound_upper=up(bound), witness_iteration=witness))
    answer = total / count
    assert answer < F(27, 100000000)
    result = dict(
        status='certified from frozen point and mixing certificates',
        model_hash=ordinary['model_hash'], theta=1.,
        restart_global=ordinary['seed_global'], restart_local=ordinary['seed'],
        begin=begin, end=end, count=count,
        initialization_bias_l1_upper=up(answer),
        exact_fraction=str(answer),
        rounded_paper_bound=2.7e-7,
        method='Triangle inequality, l1 nonexpansiveness, and half-contraction in every 25758-step block; exact rational summation',
        interpretation='||E[average x]-v||_1; same bound for every sparsity budget',
        floating_point_algorithm_bias_included=False,
        ordinary_input_sha256=sha(args.ordinary),
        mixing_input_sha256=sha(args.mixing),
        points_used=len(points), segments=segments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['segments','exact_fraction']},indent=2))


if __name__ == '__main__':
    main()
