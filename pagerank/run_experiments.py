"""Configure and run the unchanged sparse product/compression kernels."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['ten-seeds', 'paper-five-seeds', 'smoke'], default='ten-seeds')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--max-wall-seconds', type=float, default=43200)
    args = parser.parse_args()
    if args.workers < 1 or args.max_wall_seconds <= 0:
        parser.error('workers and max-wall-seconds must be positive')
    output = (args.output or ROOT/'output'/args.profile).resolve()
    env = dict(os.environ, PAGERANK_OUTPUT=str(output), PAGERANK_WORKERS=str(args.workers),
               PAGERANK_MAX_WALL=str(args.max_wall_seconds), PYTHONDONTWRITEBYTECODE='1')
    if args.profile == 'paper-five-seeds':
        env.update(PAGERANK_REPLICATES='5', PAGERANK_BURN='180000', PAGERANK_END='200000')
    elif args.profile == 'smoke':
        env.update(PAGERANK_REPLICATES='2', PAGERANK_BURN='20', PAGERANK_END='60', PAGERANK_GRID='8,32')
    else:
        env.update(PAGERANK_REPLICATES='10', PAGERANK_BURN='100000', PAGERANK_END='200000')
    # Recovery tests use the default production grid before shrinking only
    # their own test instances. Their report pins the exact runner source.
    test_env = dict(env)
    for name in ['PAGERANK_REPLICATES', 'PAGERANK_BURN', 'PAGERANK_END', 'PAGERANK_GRID']:
        test_env.pop(name, None)
    subprocess.run([sys.executable, str(ROOT/'selftest_runner.py')], env=test_env, check=True)
    subprocess.run([sys.executable, str(ROOT/'runner.py')], env=env, check=True)


if __name__ == '__main__':
    main()
