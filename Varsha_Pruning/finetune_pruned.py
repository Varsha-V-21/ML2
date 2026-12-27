#!/usr/bin/env python3
"""Fine-tune a pruned checkpoint with its pruning masks held fixed (PPO, ProtoMotions trainer).

Run from anywhere (it changes into ~/MLII/ProtoMotions itself), with the Newton venv active:

  python finetune_pruned.py --prune-dir ~/MLII/pruned/s50 --name ft_s50 \
      --num-envs 1024 --batch-size 8192 --iterations 300 --out-dir ~/MLII/finetuned/s50

How it works: ProtoMotions' train_agent.py warm-starts from --checkpoint (weights only, no optimizer state).
We patch BaseAgent._step_optimizer so that after every ACTOR optimizer step the actor weights are multiplied
by the masks from prune_ckpt.py (masks.pt next to the pruned checkpoint). Pruned weights therefore stay zero.
When training ends, results/<name>/last.ckpt is copied into --out-dir as inference_last.ckpt, together with the
config files of the pruned folder, so run_sparsity_sweep.py can evaluate it (--pruned-dir <parent of out-dir>).
Training uses the recipe's own settings (incl. its domain randomization); extra train_agent.py arguments
can be appended after a '--'."""
import argparse, os, runpy, shutil, sys
from pathlib import Path
import torch

REPO = Path.home() / 'MLII' / 'ProtoMotions'


def install_mask_hook(masks):
    from protomotions.agents.base_agent.agent import BaseAgent
    orig = BaseAgent._step_optimizer
    state = {'n': 0, 'cache': None}

    def hooked(self, loss, model, optimizer, model_name):
        out = orig(self, loss, model, optimizer, model_name)
        if optimizer is getattr(self, 'actor_optimizer', None):
            if state['cache'] is None:
                params = dict(self.actor.named_parameters())
                cache = []
                for key, m in masks.items():
                    suffix = key.split('._actor.', 1)[1]          # e.g. mu.mlp.0.weight
                    hits = [n for n in params if n == suffix or n.endswith('.' + suffix)]
                    if len(hits) != 1:
                        raise RuntimeError(f'mask {key}: expected one matching parameter, got {hits}')
                    p = params[hits[0]]
                    cache.append((p, m.to(device=p.device, dtype=p.dtype)))
                state['cache'] = cache
                print(f'[mask hook] holding {len(cache)} weight matrices fixed to their pruning masks', flush=True)
            with torch.no_grad():
                for p, m in state['cache']:
                    p.mul_(m)
            state['n'] += 1
            if state['n'] % 200 == 1:
                zeros = sum(int((p == 0).sum()) for p, _ in state['cache'])
                total = sum(p.numel() for p, _ in state['cache'])
                print(f'[mask hook] step {state["n"]}: {100 * zeros / total:.1f}% of masked weights are zero', flush=True)
        return out

    BaseAgent._step_optimizer = hooked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prune-dir', type=Path, required=True, help='folder from prune_ckpt.py (inference_last.ckpt, masks.pt, configs)')
    ap.add_argument('--name', required=True, help='experiment name (results/<name>/ in ProtoMotions)')
    ap.add_argument('--out-dir', type=Path, required=True, help='where the fine-tuned inference folder is written')
    ap.add_argument('--motion-file', default='data/motion_for_trackers/g1_bones_seed_mini.pt')
    ap.add_argument('--simulator', default='newton')
    ap.add_argument('--num-envs', type=int, default=1024)
    ap.add_argument('--batch-size', type=int, default=8192)
    ap.add_argument('--iterations', type=int, default=300, help='--training-max-iterations')
    args, extra = ap.parse_known_args()
    extra = [e for e in extra if e != '--']

    prune_dir = args.prune_dir.expanduser().resolve()
    masks = torch.load(prune_dir / 'masks.pt', map_location='cpu')
    os.chdir(REPO)
    if (REPO / 'results' / args.name).exists():
        raise SystemExit(f'results/{args.name} already exists: the trainer would RESUME from it and ignore the pruned '
                         f'checkpoint. Use a new --name or delete {REPO / "results" / args.name}')
    sys.path.insert(0, str(REPO))
    install_mask_hook(masks)

    sys.argv = ['train_agent.py', '--robot-name', 'g1', '--simulator', args.simulator,
                '--num-envs', str(args.num_envs), '--batch-size', str(args.batch_size),
                '--motion-file', args.motion_file,
                '--experiment-path', str(prune_dir / 'experiment_config.py'),
                '--experiment-name', args.name,
                '--checkpoint', str(prune_dir / 'inference_last.ckpt'),
                '--training-max-iterations', str(args.iterations)] + extra
    print('running:', ' '.join(sys.argv), flush=True)
    runpy.run_path(str(REPO / 'protomotions' / 'train_agent.py'), run_name='__main__')

    last = REPO / 'results' / args.name / 'last.ckpt'
    if not last.is_file():
        raise SystemExit(f'training finished but {last} was not found')
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for f in prune_dir.iterdir():
        if f.is_file() and f.name not in ('inference_last.ckpt',):
            shutil.copy2(f, out / f.name)
    shutil.copy2(last, out / 'inference_last.ckpt')
    print('fine-tuned checkpoint folder:', out, flush=True)


if __name__ == '__main__':
    main()
