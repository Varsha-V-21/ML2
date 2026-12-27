#!/usr/bin/env python3
"""Global magnitude pruning of the actor weights in a ProtoMotions checkpoint.

  python prune_ckpt.py --sparsity 0.5 0.75 0.9 --include actor --exclude "critic|optim"

For each sparsity s it writes  ~/MLII/pruned/s50/ ... with the pruned inference_last.ckpt AND copies
every other file from the source folder (inference_agent.py needs resolved_configs_inference.pt next to
the checkpoint). Global = one magnitude threshold over all selected weight matrices.
Biases and 1-D tensors (norms) are never pruned. No fine-tuning here: this is 'prune only' (step 1);
fine-tuning needs the ProtoMotions trainer with the saved masks (masks are written to masks.pt)."""
import argparse, re, shutil
from pathlib import Path
import torch

SRC = Path.home() / 'MLII/ProtoMotions/data/pretrained_models/motion_tracker/g1-bones-deploy'


def walk(o, prefix=''):
    """Yield (path, container, key) for every tensor in nested dicts/lists, so we can edit in place."""
    if isinstance(o, dict):
        for k, v in o.items():
            p = f'{prefix}.{k}' if prefix else str(k)
            if isinstance(v, torch.Tensor):
                yield p, o, k
            else:
                yield from walk(v, p)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            p = f'{prefix}[{i}]'
            if isinstance(v, torch.Tensor):
                yield p, o, i
            else:
                yield from walk(v, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, default=SRC, help='folder with inference_last.ckpt')
    ap.add_argument('--ckpt-name', default='inference_last.ckpt')
    ap.add_argument('--sparsity', type=float, nargs='+', default=[0.5, 0.75, 0.9])
    ap.add_argument('--include', default='actor', help='regex: tensor path must match')
    ap.add_argument('--exclude', default='critic|optim|target', help='regex: tensor path must NOT match')
    ap.add_argument('--out', type=Path, default=Path.home() / 'MLII/pruned')
    ap.add_argument('--mode', choices=['global', 'layerwise'], default='global',
                    help='global: one threshold for all matrices (folders s50..); layerwise: same fraction in every matrix (folders u50..)')
    ap.add_argument('--dry-run', action='store_true', help='only list what would be pruned')
    args = ap.parse_args()

    inc, exc = re.compile(args.include), re.compile(args.exclude)
    for s in args.sparsity:
        obj = torch.load(args.src / args.ckpt_name, map_location='cpu', weights_only=False)
        targets = [(p, c, k) for p, c, k in walk(obj)
                   if p.endswith('weight') and c[k].ndim == 2 and inc.search(p) and not exc.search(p)]
        if not targets:
            raise SystemExit('No weight matrices matched. Run inspect_ckpt.py and adjust --include/--exclude.')
        if args.dry_run:
            print('\n'.join(f'{p} {tuple(c[k].shape)}' for p, c, k in targets)); return
        if args.mode == 'global':
            mags = torch.cat([c[k].abs().flatten().float() for _, c, k in targets])
            kth = int(s * mags.numel())
            thr_global = mags.kthvalue(kth).values if kth > 0 else mags.min() - 1
        masks, kept, total = {}, 0, 0
        for p, c, k in targets:
            if args.mode == 'layerwise':               # same fraction removed in every matrix
                a = c[k].abs().flatten().float(); kk = int(s * a.numel())
                thr = a.kthvalue(kk).values if kk > 0 else a.min() - 1
            else:
                thr = thr_global
            m = (c[k].abs() > thr)
            print(f'   {p}: kept {100 * float(m.float().mean()):.1f}% of {m.numel():,}')
            c[k] = c[k] * m.to(c[k].dtype)
            masks[p] = m
            kept += int(m.sum()); total += m.numel()
        out_dir = args.out / f"{'s' if args.mode == 'global' else 'u'}{int(round(s * 100))}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in args.src.iterdir():                       # copy configs etc. next to the checkpoint
            if f.is_file() and f.name != args.ckpt_name:
                shutil.copy2(f, out_dir / f.name)
        torch.save(obj, out_dir / args.ckpt_name)
        torch.save(masks, out_dir / 'masks.pt')
        print(f'sparsity {s:.2f}: pruned {len(targets)} matrices, kept {kept:,}/{total:,} '
              f'({100 * kept / total:.1f}%) non-zero -> {out_dir}')


if __name__ == '__main__':
    main()
