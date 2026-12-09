"""Rebuild and verify the integer mixing certificate from scratch."""
from pathlib import Path
import json
import os
import subprocess
import sys

root=Path(__file__).parent
env=os.environ.copy()
env['OPENBLAS_NUM_THREADS']='1'
env['OMP_NUM_THREADS']='1'
for script in ['spectral_probe.py','trace_certificate.py','rounding_validation.py','certificate_report.py']:
    subprocess.run([sys.executable,str(root/script)],env=env,check=True)
lo=json.loads((root/'rounding_validation.json').read_text())
hi=json.loads((root/'certificate_report.json').read_text())
assert lo['certifies_matrix_allowance'] and lo['certifies_stationary_allowance']
assert lo['certifies_lower'] and hi['certifies']
assert lo['t']+1==hi['t']
assert hi['matrix_error_bound']>=lo['matrix_error_upper']
certificate=dict(model='4x4 periodic nearest-neighbor Ising random-scan heat-bath',
    n=65536,edges=32,beta='9/20',field='1/4',
    definition='min t>=1 with max_x,y ||A^t(:,x)-A^t(:,y)||_1/2 <= 1/2',
    integer_mixing_time=hi['t'],lower_time=lo['t'],lower_bound=lo['extreme_pair_tv_lower'],
    upper_time=hi['t'],upper_bound=hi['alpha_upper'],
    matrix_error_bound=hi['matrix_error_bound'],
    trace_power=hi['trace_power'],trace_upper=hi['trace_upper'],
    complement_norm_upper=hi['complement_ceiling'],
    method='positive orbit trace, block pinching, explicit rank-24 all-pair bound, interval input validation',
    assumes_eigensolver_completeness=False,
    full_detail_reports=['rounding_validation.json','certificate_report.json'])
(root/'mixing_certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
print(json.dumps(certificate,indent=2),flush=True)
