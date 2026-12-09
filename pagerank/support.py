"""Small metadata and file helpers, usable before the large graph is prepared."""
from pathlib import Path
import hashlib
import json
import os
from types import SimpleNamespace

ROOT = Path(os.environ.get('PAGERANK_OUTPUT', Path(__file__).resolve().parent/'output/ten-seeds'))
SEED = 26472
SEED_GLOBAL = 26692
model = SimpleNamespace(N=311369, MODEL_HASH='7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
