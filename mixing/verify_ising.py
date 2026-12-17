"""Check the saved Ising certificate, or rebuild it completely.

The default rechecks coefficient intervals, the preceding-step witness and
the all-pair arithmetic using frozen Ritz vectors and a saved trace. Use
--rebuild to independently recompute the trace and Ritz candidates as well.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/ising')
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'ising/frozen-inputs.json').read_text())
    for name, meta in manifest.items():
        path = ROOT / 'ising' / name
        assert path.stat().st_size == meta['bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256'], name
    output = args.output.resolve()
    if output == ROOT / 'ising':
        parser.error('Use an output directory different from the frozen inputs.')
    output.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / 'ising').iterdir():
        if src.is_file():
            shutil.copy2(src, output / src.name)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    scripts = ['spectral_probe.py', 'trace_certificate.py'] if args.rebuild else []
    scripts += ['rounding_validation.py', 'certificate_report.py']
    for script in scripts:
        subprocess.run([sys.executable, str(output / script)], check=True, env=env)
    lower = json.loads((output / 'rounding_validation.json').read_text())
    upper = json.loads((output / 'certificate_report.json').read_text())
    assert lower['certifies_matrix_allowance'] and lower['certifies_stationary_allowance']
    assert lower['certifies_lower'] and upper['certifies']
    assert lower['t'] == 630 and upper['t'] == 631
    assert upper['matrix_error_bound'] >= lower['matrix_error_upper']
    report = {'mixing_time': 631, 'lower_at_630': lower['extreme_pair_tv_lower'],
              'upper_at_631': upper['alpha_upper'],
              'trace_recomputed': args.rebuild, 'ritz_candidates_recomputed': args.rebuild,
              'mode': 'complete rebuild' if args.rebuild else 'frozen-trace recheck'}
    (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
