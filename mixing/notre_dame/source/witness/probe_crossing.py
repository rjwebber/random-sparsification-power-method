from pathlib import Path
import json
import time
import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parents[1] / 'notre-dame-repaired-scc-audit'
Q = load_npz(MODEL / 'Q.npz').tocsr()
ids = np.load(MODEL / 'global_ids.npy')
starts = [26472, 242428]
x = np.zeros(Q.shape[0]); x[starts[0]] = 1.; x[starts[1]] = -1.
t0 = time.monotonic()
previous = 2.
records = []
last_checkpoint = 0
for t in range(1, 200001):
    x = Q @ x
    distance = float(np.abs(x).sum())
    if t % 1000 == 0 or distance <= 1.:
        record = {'iteration': t, 'distance': distance, 'previous_distance': previous,
                  'signed_mass': float(x.sum()), 'elapsed_seconds': time.monotonic()-t0}
        records.append(record)
        np.save(ROOT / f'witness-{t:06d}.npy', x)
        last_checkpoint = t
        (ROOT / 'status.json').write_text(json.dumps({'status': 'running' if distance > 1. else 'crossed',
            'starts_local': starts, 'starts_global': [int(ids[i]) for i in starts], 'points': records}, indent=2)+'\n')
        print(json.dumps(record), flush=True)
    if distance <= 1.:
        np.save(ROOT / 'witness-before-crossing.npy', before)
        break
    before = x.copy() if distance < 1.001 else x
    previous = distance
else:
    raise RuntimeError('No crossing')
