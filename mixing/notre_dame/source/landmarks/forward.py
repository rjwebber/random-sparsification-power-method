"""Positive landmark-column propagation for the exact mixing certificate.

No transition or reference files are modified.  Every checkpoint includes
the fixed landmark IDs, the exact target step, and model provenance.
"""
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PROJECT = WORK.parent
MODEL = PROJECT / 'notre-dame-repaired-scc-preview/model'
T = 11000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    # Freeze the start set for replay.  The initial exploratory run captured
    # 60 starts; the final certificate uses a 32-start subset of those.
    # Never infer a replay's starts from a later, mutable exploration report.
    if (ROOT/'landmarks.npy').exists():
        C = np.load(ROOT/'landmarks.npy')
    else:
        C = np.load(WORK/'strategy/landmarks-32.npy')
    np.save(ROOT / 'landmarks.npy', C)
    meta = json.loads((MODEL / 'metadata.json').read_text())
    Q = sparse.load_npz(MODEL / 'Q.npz').tocsr()
    state = np.zeros((Q.shape[0], len(C)))
    state[C, np.arange(len(C))] = 1.
    model = WORK / 'spectral/lowrank-model.npz'
    modes = np.load(model)
    U, W, lam, pi = (modes[k] for k in ['U', 'W', 'lam', 'pi'])
    records = []
    for step in range(1, T + 1):
        state = Q @ state
        if step % 1000 == 0 or step == T:
            if step >= 8000:
                approx = pi[:, None] + (U * lam ** step) @ W[C].T
                errors = np.abs(state - approx).sum(axis=0)
            else:
                errors = np.full(len(C), np.nan)
            record = dict(step=step, elapsed=time.monotonic()-started,
                          max_l1_error=float(np.max(errors)),
                          argmax_local=int(C[np.argmax(errors)]),
                          mass_min=float(state.sum(axis=0).min()),
                          mass_max=float(state.sum(axis=0).max()))
            records.append(record)
            checkpoint = ROOT / f'columns-{step:06d}.npy'
            if step >= 8000:
                np.save(checkpoint, state)
            report = dict(status='complete' if step == T else 'running',
                          model_hash=meta['model_hash'], steps=step,
                          target=T, landmarks=C.tolist(),
                          lowrank_model_sha256=sha(model),
                          records=records)
            temp = ROOT / 'status.tmp'
            temp.write_text(json.dumps(report, indent=2, allow_nan=True)+'\n')
            os.replace(temp, ROOT / 'status.json')
            print(json.dumps(record), flush=True)
    print(json.dumps(dict(status='complete', elapsed=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
