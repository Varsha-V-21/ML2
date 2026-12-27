#!/usr/bin/env python3
r"""Evaluate baseline + pruned checkpoints on one walking motion, with and without pushes -> results CSV.

  python run_sparsity_sweep.py 3                        # motion index 3, no pushes
  python run_sparsity_sweep.py 3 --push-scales 1 2 3   # also runs with pushes (1 = training strength)

Uses the same command as Bjorn's run_walking_experiment.py (inference_agent.py --full-eval, newton).
--push-scales makes, for each checkpoint, a copy of its folder whose evaluation applies pushes (see
push_variant.py). 1 = the push strength the model was trained with (0.5 m/s), 2 = double, ...
"""
import argparse, csv, re, subprocess, sys
from pathlib import Path
import torch
from push_variant import make_push_variant

ROOT = Path.home() / 'MLII'
REPO = ROOT / 'ProtoMotions'
BASE = REPO / 'data/pretrained_models/motion_tracker/g1-bones-deploy'
SOURCE = ROOT / 'motions' / 'walk_all.pt'
KEEP = ['eval/success_rate', 'eval/max_joint_error/mean', 'eval/gt_error/mean', 'eval/gr_error/mean',
        'eval/anchor_height_error/mean', 'eval/anchor_ori/mean', 'eval/relative_body_pos/mean',
        'eval/action_delta_mean_rad', 'eval/normalized_jerk_mean']


def select_motion(data, index):                     # same logic as run_walking_experiment.py
    starts, counts = data['length_starts'], data['motion_num_frames']
    start, count = int(starts[index]), int(counts[index]); end = start + count
    total = int(data['gts'].shape[0]); out = {}
    per = {'motion_lengths', 'motion_dt', 'motion_num_frames', 'motion_weights'}
    for k, v in data.items():
        if k == 'length_starts': out[k] = starts[index:index + 1].clone() * 0
        elif k == 'motion_files': out[k] = (v[index],)
        elif k in per: out[k] = v[index:index + 1].clone()
        elif isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == total: out[k] = v[start:end].clone()
        else: out[k] = v
    return out


def evaluate(ckpt_dir, motion_path, overrides, log_path, push=False):
    script = str(Path(__file__).with_name('inference_with_push.py')) if push else 'protomotions/inference_agent.py'
    cmd = [sys.executable, script, '--checkpoint', str(ckpt_dir / 'inference_last.ckpt'),
           '--motion-file', str(motion_path), '--simulator', 'newton', '--headless', '--full-eval', '--num-envs', '16']
    if overrides:
        cmd += ['--overrides'] + overrides.split()
    with log_path.open('w') as log:
        r = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    text = log_path.read_text(errors='replace')
    if r.returncode:
        return {'error': f'exit {r.returncode}'}
    found = {}
    for key in KEEP:
        m = re.search(re.escape(key) + r':\s*([-\d.eE+]+)', text)
        if m: found[key] = float(m.group(1))
    return found or {'error': 'no metrics found'}


def nonzero(ckpt_dir):
    obj = torch.load(ckpt_dir / 'inference_last.ckpt', map_location='cpu', weights_only=False)
    tot = nz = 0
    def rec(o, p=''):
        nonlocal tot, nz
        if isinstance(o, torch.Tensor):
            if o.ndim == 2 and p.endswith('weight') and 'actor' in p and not re.search('critic|optim|target', p):
                tot += o.numel(); nz += int((o != 0).sum())
        elif isinstance(o, dict):
            for k, v in o.items(): rec(v, f'{p}.{k}' if p else str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o): rec(v, f'{p}[{i}]')
    rec(obj); return tot, nz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('index', type=int, help='motion index in walk_all.pt')
    ap.add_argument('--pruned-dir', type=Path, default=ROOT / 'pruned')
    ap.add_argument('--prefix', default='s', help="folder prefix: 's' = global pruning, 'u' = layerwise")
    ap.add_argument('--levels', type=int, nargs='+', default=[50, 75, 90])
    ap.add_argument('--push-scales', type=float, nargs='*', default=[], help='push strength multipliers, e.g. 1 2 3 (1 = training strength)')
    ap.add_argument('--out', type=Path, default=ROOT / 'pruning_results')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = torch.load(SOURCE, map_location='cpu', weights_only=False)
    motion_path = args.out / f'motion_{args.index:02d}.pt'
    torch.save(select_motion(data, args.index), motion_path)

    runs = [('baseline', 0, BASE)] + [('pruned' if args.prefix == 's' else 'pruned_layerwise', l, args.pruned_dir / f'{args.prefix}{l}') for l in args.levels]
    rows = []
    for name, level, d in runs:
        tot, nz = nonzero(d)
        conditions = [('no_push', d, '')]
        for sc in args.push_scales:
            vd = make_push_variant(d, sc, args.out / 'push_variants' / f'x{sc:g}' / f'{name}{level}')
            conditions.append((f'push_x{sc:g}', vd, ''))
        for cond, cdir, ov in conditions:
            res = evaluate(cdir, motion_path, ov, args.out / f'{name}{level}_{cond}.log', push=cond.startswith('push'))
            row = dict(method=name, sparsity_pct=level, condition=cond, actor_weights=tot, actor_nonzero=nz, **res)
            rows.append(row); print(row, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('method', 'sparsity_pct', 'condition'), k))
    with (args.out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', args.out / 'results.csv')


if __name__ == '__main__':
    main()
