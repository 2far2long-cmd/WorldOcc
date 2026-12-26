"""Check source preparation separately from public-release readiness."""
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from update_manifest import files

# Only these reviewed README images may ship alongside the source files.
README_IMAGES = {
    'docs/images/clip-scene-method.png': '7ccd30f63581b321ecee4a43801993d710e58f92c6384ff6a13f0700e2b725c9',
    'docs/images/counterfactual-overview.png': 'f5479ee294028c6ba36f5168608d32185cbd5b2d5e4251813d63cb8691c05ddd',
    'docs/images/drive-interface.png': '33e9bf46b4903587fc58f4aa26873d1cb66885cdeabc94a5d0347814327bdb42',
    'docs/images/worldocc.png': '6ddc99af4cfa9bc6626f90bd7a84fc5570e9c0e685825bb9de659761bb1fca7b',
}

REQUIRED = ('README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'CITATION.cff',
            'CONTRIBUTING.md', 'pyproject.toml', 'setup.py', 'requirements.txt',
            'docs/INSTALL.md', 'docs/DATA.md', 'docs/MODELS.md', 'docs/EVALUATION.md',
            'docs/RELEASE.md', 'release/status.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--runtime', action='store_true', help='also import the configured GPU runtime')
    parser.add_argument('--for-publication', action='store_true')
    parser.add_argument('--out', help='optional JSON check report')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    errors, paths, machine_paths = [], [], []
    for name in (*REQUIRED, *README_IMAGES):
        if not (root / name).is_file():
            errors.append('Missing required file: ' + name)
    for directory in ('worldocc', 'mmdet3d', 'configs', 'scripts', 'tools', 'examples'):
        for path in (root / directory).rglob('*.py'):
            if '__pycache__' in path.parts:
                continue
            relative = str(path.relative_to(root))
            try:
                source = path.read_text()
                ast.parse(source, filename=relative)
                paths.append(relative)
                for n, line in enumerate(source.splitlines(), 1):
                    if re.search(r'/(?:Users|home|data/fc|mnt/data2)/', line):
                        machine_paths.append(dict(path=relative, line=n))
            except (SyntaxError, UnicodeError) as e:
                errors.append(relative + ': ' + str(e))
    manifest = root / 'release/manifest.json'
    if manifest.is_file():
        records = json.loads(manifest.read_text())['files']
        actual = files(root)
        listed = {rec['path'] for rec in records}
        if actual != listed or len(records) != len(listed):
            errors.append('Inventory differs from source tree: ' + str(sorted(actual ^ listed)))
        for record in records:
            if record['path'] not in actual:
                continue
            p = root / record['path']
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != record['sha256']:
                errors.append('Export manifest mismatch: ' + record['path'])
        for name in sorted(actual):
            p = root / name
            if set(Path(name).parts) & {'data','ckpts','result','results','report','notes','third_party','.env','rebuttal'}:
                errors.append('Excluded research file: ' + name)
            if p.is_symlink() or not p.is_file():
                errors.append('Non-regular file: ' + name)
                continue
            if name in README_IMAGES:
                if hashlib.sha256(p.read_bytes()).hexdigest() != README_IMAGES[name]:
                    errors.append('Unreviewed README image: ' + name)
                continue
            if p.suffix not in {'.py', '.cff', '.txt', '.toml', '.md', '.json'} and name not in {'LICENSE', '.gitignore'}:
                errors.append('Unexpected payload: ' + name)
            try:
                if b'\x00' in p.read_text().encode():
                    errors.append('Binary file: ' + name)
            except UnicodeDecodeError:
                errors.append('Non-text file: ' + name)
    else:
        errors.append('Missing release inventory')
    status_path = root / 'release/status.json'
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    blockers = [k for k, passed in status.get('gates', {}).items() if not passed]
    if not status.get('public_release_authorized'):
        blockers.append('public_visibility_not_confirmed')
    versions = {}
    module_paths = {}
    if args.runtime:
        sys.path.insert(0, str(root))
        for module in ('torch', 'mmcv', 'mmdet', 'mmseg', 'gymnasium', 'stable_baselines3'):
            try:
                loaded = importlib.import_module(module)
                versions[module] = getattr(loaded, '__version__', 'unknown')
            except Exception as e:
                errors.append('Runtime import ' + module + ': ' + str(e))
        for module in ('mmdet3d.datasets', 'worldocc.simulator.world'):
            try:
                loaded = importlib.import_module(module)
                location = Path(loaded.__file__).resolve()
                module_paths[module] = str(location)
                location.relative_to(root)
            except Exception as e:
                errors.append('Runtime import ' + module + ': ' + str(e))
    report = dict(preparation_checks_passed=not errors, source_python_files=len(paths),
                  errors=errors, machine_specific_path_locations=machine_paths,
                  public_release_ready=not errors and not blockers,
                  publication_blockers=blockers, runtime_versions=versions,
                  runtime_module_paths=module_paths,
                  note='Machine-specific paths need entrypoint review; this check does not certify clean installation, licenses or experimental reproducibility.')
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + '\n')
    print('{} Python files parsed; {} preparation errors; {} machine-path locations; {} open publication gates'.format(
        len(paths), len(errors), len(machine_paths), len(blockers)))
    for error in errors:
        print('ERROR:', error)
    if args.for_publication:
        for item in blockers:
            print('PENDING:', item)
    raise SystemExit(bool(errors or (args.for_publication and blockers)))


if __name__ == '__main__':
    main()
