"""Run, resume and aggregate the clip-map Bench matrix."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worldocc.eval.closedloop.runner import PLANNERS, PROTOCOL


def cells(planners, modes, seeds):
    if 'recorded' in modes:
        for p in planners:
            yield p, 'recorded', 'spatial', 1, 1
    for seed in seeds:
        for schedule, counts in [('spatial', [1, 2, 4]), ('temporal', [1, 2, 4, 8, 16])]:
            for k in counts:
                for p in planners:
                    for mode in modes:
                        if mode != 'recorded':
                            yield p, mode, schedule, k, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip-root', type=Path, required=True)
    ap.add_argument('--out-root', type=Path, required=True)
    ap.add_argument('--planners', nargs='+', choices=PLANNERS, default=PLANNERS)
    ap.add_argument('--traffic', nargs='+', choices=['recorded', 'normal', 'adversarial'],
                    default=['recorded', 'normal', 'adversarial'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--n-scenes', type=int, default=150)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.traffic)) != len(args.traffic):
        ap.error('Repeated seeds or modes')
    jobs = list(cells(args.planners, args.traffic, args.seeds))
    print(f'{len(jobs)} cells, {len(jobs)*args.n_scenes} episodes', flush=True)
    if args.dry_run:
        return
    import hashlib
    maps = sorted(args.clip_root.glob('scene-*.wmap'))[:args.n_scenes]
    if len(maps) != args.n_scenes:
        ap.error('Missing scene maps')
    expected = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in maps}
    args.out_root.mkdir(exist_ok=True, parents=True)
    scores, failed = {}, []
    for i, (p, mode, schedule, k, seed) in enumerate(jobs):
        name = p if mode == 'recorded' else f'{p}_{mode}_{schedule}_k{k}_s{seed}'
        dst = args.out_root / (name + '.json')
        if not dst.exists():
            if args.summary_only:
                continue
            cmd = [sys.executable, str(Path(__file__).with_name('eval_closedloop.py')),
                   '--clip-root', str(args.clip_root), '--planner', p,
                   '--traffic', mode, '--schedule', schedule, '--k', str(k),
                   '--seed', str(seed), '--n-scenes', str(args.n_scenes),
                   '--out-json', str(dst)]
            print(f'[{i+1}/{len(jobs)}] {name}', flush=True)
            with dst.with_suffix('.log').open('w') as f:
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                failed.append(name)
                print('Failed', name, flush=True)
                if len(failed) >= 3:
                    raise SystemExit('Three failed cells. Inspect logs before resuming.')
                continue
        data = json.loads(dst.read_text())
        meta = data['protocol']
        if (meta['version'] != PROTOCOL or meta['planner'] != p or meta['traffic'] != mode
                or meta['seed'] != seed or data['n_ep'] != args.n_scenes
                or (mode != 'recorded' and (meta['k'], meta['schedule']) != (k, schedule))
                or {r['scene']: r['sha256'] for r in data['scenes']} != expected):
            raise ValueError(f'Mismatched cell {name}. Select a separate output directory.')
        scores.setdefault((p, mode), []).append(data['worldocc_score'])
    for (p, mode), values in scores.items():
        total = 1 if mode == 'recorded' else 8*len(args.seeds)
        if len(values) == total:
            print(p, mode, sum(values)/total)
        else:
            print(p, mode, len(values), '/', total, 'incomplete')
    if failed:
        raise SystemExit('Failed cells: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
