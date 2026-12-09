"""Bundle the frozen Notre Dame certificate arrays for release distribution.

Run once by the archive maintainer. The source must be the directory named
in source-origin.json; no numerical data is modified. Archives below 90 MiB
use one file; larger archives use 32 MiB parts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts')
    args = parser.parse_args()
    origin = json.loads((ROOT / 'notre_dame/source-origin.json').read_text())
    members = {name: meta for name, meta in origin['original_files'].items()
               if Path(name).suffix not in {'.py', '.json', '.md'}}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, meta in members.items():
        assert digest(args.source / name) == meta['sha256'], name
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'notre-dame-certificate.tar.gz'
        with tarfile.open(archive, 'w:gz', compresslevel=6) as tar:
            for name in sorted(members):
                tar.add(args.source / name, arcname=name, recursive=False)
        archive_hash = digest(archive)
        single = archive.stat().st_size <= 90 * 1024 * 1024
        with archive.open('rb') as stream:
            number = 0
            while chunk := stream.read((90 if single else 32) * 1024 * 1024):
                name = ('notre-dame-certificate.tar.gz' if single else
                        f'notre-dame-certificate.tar.gz.part{number:03d}')
                path = args.output / name
                path.write_bytes(chunk)
                parts.append({'file': name, 'bytes': len(chunk), 'sha256': digest(path)})
                number += 1
    old_manifest = args.output / 'manifest.json'
    if old_manifest.exists():
        old = json.loads(old_manifest.read_text())
        retained = {item['file'] for item in parts}
        for item in old.get('parts', []):
            if item['file'] not in retained and Path(item['file']).name == item['file']:
                (args.output / item['file']).unlink(missing_ok=True)
    report = {'format': 'concatenated gzip tar parts', 'archive_sha256': archive_hash,
              'parts': parts, 'members': members,
              'model_hash': '7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85'}
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'parts': len(parts), 'compressed_bytes': sum(x['bytes'] for x in parts),
                      'manifest': str(args.output / 'manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
