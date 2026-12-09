"""Render L1 and L2 comparisons from saved or independently rescanned tables."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import plot_support as p

ROOT = Path(__file__).resolve().parent


def read_table(path):
    integer_fields = {'m', 'replicate', 'compression_seed', 'end', 'burn'}
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if key not in {'method', 'estimate'}:
                row[key] = int(value) if key in integer_fields else float(value)
    return rows


def sparse_baselines(settings):
    result = []
    for theta in settings['thetas']:
        meta, target = p.reference(theta)
        descending = np.sort(target)[::-1].astype(np.longdouble)
        for m in settings['mgrid']:
            tail = float(descending[m:].sum(dtype=np.longdouble))
            rounding = p.gamma(len(target)+8, float(np.finfo(np.longdouble).eps/2))*(tail+1)+4*2.**-53
            lo, hi = p.bounds(tail, meta['epsilon']+rounding)
            deficit = max(0., float(1-descending[:m].sum(dtype=np.longdouble)))
            l2 = float(np.sqrt((descending[m:]*descending[m:]).sum(dtype=np.longdouble)+np.longdouble(deficit)**2/m))
            l2lo, l2hi = p.bounds(l2, meta['epsilon']+rounding)
            result.append(dict(theta=theta, m=m, tail=tail, tail_lower=lo, tail_upper=min(1., hi),
                best_sparse_l1=2*tail, best_sparse_l1_lower=2*lo, best_sparse_l1_upper=2*min(1., hi),
                best_sparse_l2=l2, best_sparse_l2_lower=l2lo, best_sparse_l2_upper=l2hi,
                reference_epsilon=meta['epsilon']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT/'saved/paper-five-seeds')
    parser.add_argument('--output', type=Path, default=ROOT/'output/saved-figures')
    parser.add_argument('--stem', default='notre_dame_scc')
    parser.add_argument('--references',type=Path)
    args = parser.parse_args()
    if args.references:os.environ['PAGERANK_REFERENCES']=str(args.references.resolve())
    settings_path = args.summary/'settings.json'
    settings = json.loads((settings_path if settings_path.exists() else args.summary.parent/'plan.json').read_text())
    quality = json.loads((args.summary/'quality.json').read_text())
    rows = read_table(args.summary/'final_errors.csv')
    tails = sparse_baselines(settings)
    print(json.dumps(dict(status='complete', artifacts=p.plot(rows, tails, settings, quality,
          output=args.output, stem=args.stem)), indent=2))


if __name__ == '__main__':
    main()
