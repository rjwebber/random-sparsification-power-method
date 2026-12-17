"""Build the three LaTeX drawings using the paper's 10-point type size."""
from pathlib import Path
import argparse
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output')
    args = parser.parse_args()
    compiler = shutil.which('pdflatex')
    if not compiler:
        raise SystemExit('Install a TeX distribution with pdflatex, standalone, TikZ, amsmath, bm, and colortbl.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for source in sorted(ROOT.glob('figure*.tex')):
        command = [compiler, '-interaction=nonstopmode', '-halt-on-error',
                   '-output-directory', str(output), str(source)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)
        print(output / source.with_suffix('.pdf').name)


if __name__ == '__main__':
    main()

