"""Verify the checksums of the versioned reproduction archive."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'MANIFEST.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Refresh after staging a reviewed change.')
    args = parser.parse_args()
    if args.write:
        raw = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT)
        names = sorted(name for name in raw.decode().split('\0') if name and name != MANIFEST.name)
        if not names:
            raise SystemExit('Stage the archive files before writing the manifest.')
        payload = {'algorithm': 'sha256', 'files': {name: sha(ROOT / name) for name in names}}
        MANIFEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        print(f'Wrote {len(names)} file hashes.')
        return
    payload = json.loads(MANIFEST.read_text())
    failures = [name for name, expected in payload['files'].items()
                if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    if failures:
        raise SystemExit('Missing or changed files:\n' + '\n'.join(failures))
    print(f'Verified {len(payload["files"])} file hashes.')


if __name__ == '__main__':
    main()

