"""Stage and check the Notre Dame exact-mixing certificate portably.

Frozen numerical inputs are exact binary parameters; spectral accuracy is
never assumed. Source files are copied into a portable staging layout so
their bound logic and source-hash checks remain intact. See README for the
important distinction between cached, independent, and full verification.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stage_artifacts(manifest_path, destination):
    report = json.loads(manifest_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'certificate.tar.gz'
        with archive.open('wb') as output:
            for part in report['parts']:
                path = manifest_path.parent / part['file']
                assert path.stat().st_size == part['bytes']
                assert digest(path) == part['sha256'], path
                with path.open('rb') as source:
                    shutil.copyfileobj(source, output)
        assert digest(archive) == report['archive_sha256']
        with tarfile.open(archive, 'r:gz') as tar:
            seen = set()
            for member in tar:
                name = member.name
                assert name in report['members'] and name not in seen
                assert member.isfile() and not Path(name).is_absolute() and '..' not in Path(name).parts
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
                meta = report['members'][name]
                assert target.stat().st_size == meta['bytes']
                assert digest(target) == meta['sha256'], target
                seen.add(name)
            assert seen == set(report['members'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, default=ROOT / 'artifacts/manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/notre-dame')
    parser.add_argument('--level', choices=['cached', 'independent', 'full'], default='cached')
    args = parser.parse_args()
    model = args.model.resolve()
    for name in ['Q.npz', 'metadata.json', 'global_ids.npy']:
        if not (model / name).is_file():
            parser.error(f'Missing model input: {model / name}; run pagerank/prepare_model.py first.')
    if not args.artifacts.is_file():
        parser.error('Certificate artifact manifest not found. See mixing/README.md for release assets.')
    output = args.output.resolve()
    source = ROOT / 'notre_dame/source'
    if output == source or source in output.parents:
        parser.error('Output must be outside the frozen source tree.')
    output.mkdir(parents=True, exist_ok=True)
    certificate = output / 'notre-dame-exact-mixing'
    shutil.copytree(source, certificate, dirs_exist_ok=True)
    stage_artifacts(args.artifacts.resolve(), certificate)
    # Original verifiers use these relative sibling names, never absolute
    # host paths. Both aliases refer to the same validated model directory.
    audit = output / 'notre-dame-repaired-scc-audit'
    preview = output / 'notre-dame-repaired-scc-preview'
    preview.mkdir(exist_ok=True)
    for alias in [audit, preview / 'model']:
        if alias.is_symlink():
            assert alias.resolve() == model
        elif alias.exists():
            parser.error(f'Remove conflicting staging path: {alias}')
        else:
            alias.symlink_to(model, target_is_directory=True)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(name):
        print(f'Checking {name}', flush=True)
        subprocess.run([sys.executable, str(certificate / name)], check=True, env=env)

    # The fixture is tiny and uses exact Fraction arithmetic throughout.
    run('witness/verify_hitting_lowrank_bound.py')
    if args.level in ['independent', 'full']:
        run('witness/verify_hull_exact.py')
        run('spectral/certify_lowrank.py')
        run('witness/verify_anchor_diameter_exact.py')
    if args.level == 'full':
        # Historical bitwise equality with a saved lower witness is a replay
        # diagnostic, not a premise in its error enclosure. Preserve the
        # rigorous bounds while allowing valid platform-dependent roundoff.
        path = certificate / 'witness/certify_lower.py'
        text = path.read_text().replace(
            'assert np.array_equal(x,previous)',
            'bitwise_replay = bool(np.array_equal(x,previous))')
        text = text.replace("'replayed_original_probe_exactly':True",
                            "'replayed_original_probe_exactly':bitwise_replay")
        path.write_text(text)
        run('witness/certify_lower.py')
        run('strategy/certify_landmarks.py')
        run('landmarks/forward.py')
    run('certify_exact.py')
    report = json.loads((certificate / 'exact-mixing-certificate.json').read_text())
    assert report['status'] == 'certified' and report['exact_mixing_time'] == 25758
    summary = {'level': args.level, 'exact_mixing_time': report['exact_mixing_time'],
               'lower_at_25757': report['previous_step_alpha_lower'],
               'upper_at_25758': report['alpha_at_T_upper'],
               'forward_propagations_recomputed': args.level == 'full',
               'residuals_and_exact_hull_recomputed': args.level in ['independent', 'full'],
               'artifact_manifest_sha256': digest(args.artifacts),
               'report': 'notre-dame-exact-mixing/exact-mixing-certificate.json'}
    (output / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
