"""Recreate the five figures in the paper from the saved data and drawings."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCES = (
    'artwork/figure1.pdf',
    'artwork/figure2.pdf',
    'ising/ising_l1.pdf',
    'pagerank/notre_dame_scc_l1.pdf',
    'artwork/figure5.pdf',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'figures')
    output = parser.parse_args().output.resolve()

    with TemporaryDirectory() as scratch:
        build = Path(scratch)
        for script, folder in (
            ('artwork/build.py', 'artwork'),
            ('ising/plot.py', 'ising'),
            ('pagerank/plot.py', 'pagerank'),
        ):
            subprocess.run(
                [sys.executable, str(ROOT / script), '--output', str(build / folder)],
                check=True,
            )

        output.mkdir(parents=True, exist_ok=True)
        for number, source in enumerate(SOURCES, start=1):
            destination = output / f'figure{number}.pdf'
            shutil.copyfile(build / source, destination)
            print(destination)


if __name__ == '__main__':
    main()
