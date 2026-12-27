#!/usr/bin/env python3
"""Step 0: look inside the pretrained checkpoint so we know which tensors are the actor.
Run on Jupyter:  python inspect_ckpt.py            (uses the default g1-bones-deploy checkpoint)
Send the output (or the 'weight matrices' block) back so the --include regex in prune_ckpt.py can be set."""
import sys
from pathlib import Path
import torch

DEFAULT = Path.home() / 'MLII/ProtoMotions/data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt'
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
obj = torch.load(path, map_location='cpu', weights_only=False)


def walk(o, prefix=''):
    """Yield (path, tensor) for every tensor inside nested dicts/lists."""
    if isinstance(o, torch.Tensor):
        yield prefix, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from walk(v, f'{prefix}[{i}]')


print('file:', path)
print('top-level type:', type(obj).__name__)
if isinstance(obj, dict):
    print('top-level keys:', list(obj.keys()))
tensors = list(walk(obj))
print(f'\n{len(tensors)} tensors, {sum(t.numel() for _, t in tensors):,} values in total\n')
print('weight matrices (2-D tensors):')
for name, t in tensors:
    if t.ndim == 2:
        print(f'  {name:80s} {tuple(t.shape)}  zeros={float((t == 0).float().mean()):.3f}')
