"""Small exact-rational tests; does not run the large graph computations."""
from pathlib import Path
from fractions import Fraction
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT / 'notre_dame/source'
    spec = importlib.util.spec_from_file_location('lower_fixture', source / 'witness/certify_lower.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.fixture()
    assert result['status'] == 'passed'
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = tmp / 'verify_hitting_lowrank_bound.py'
        shutil.copy2(source / 'witness/verify_hitting_lowrank_bound.py', path)
        subprocess.run([sys.executable, str(path)], check=True, stdout=subprocess.DEVNULL)
        fixtures = json.loads((tmp / 'hitting-lowrank-fixture.json').read_text())
        assert fixtures['status'] == 'passed' and len(fixtures['fixtures']) == 8
        assert all(x['exact_fraction_comparison_passed'] for x in fixtures['fixtures'])
    # Independent analytic four-cycle: A=(I+P)/2, alpha(A)=1,
    # and every pair of distinct A^2 columns has l1 distance 1.
    n = 4
    a = [[(Fraction(1, 2) if i == j or i == (j + 1) % n else Fraction(0))
          for j in range(n)] for i in range(n)]
    a2 = [[sum(a[i][k] * a[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    diameter = lambda m: max(sum(abs(m[k][i] - m[k][j]) for k in range(n))
                             for i in range(n) for j in range(n)) / 2
    assert diameter(a) == 1 and diameter(a2) == Fraction(1, 2)
    print(json.dumps({'status': 'passed', 'lower_roundoff_fixture': result,
                      'exact_hitting_fixtures': 8, 'four_cycle_exact_mixing_time': 2}, indent=2))


if __name__ == '__main__':
    main()
