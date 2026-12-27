#!/usr/bin/env python3
"""Fine-tune a pruned checkpoint with its pruning masks held fixed (PPO, ProtoMotions trainer).

Run from anywhere (it changes into ~/MLII/ProtoMotions itself), with the Newton venv active:

  python finetune_pruned.py --prune-dir ~/MLII/pruned/s50 --name ft_s50 \
      --num-envs 1024 --batch-size 8192 --iterations 300 --out-dir ~/MLII/finetuned/s50

How it works: ProtoMotions' train_agent.py warm-starts from --checkpoint (weights only, no optimizer state).
We patch BaseAgent._step_optimizer so that after every ACTOR optimizer step the actor weights are multiplied
by the masks from prune_ckpt.py (masks.pt next to the pruned checkpoint). Pruned weights therefore stay zero.
Optional --distill-weight W (>0): also adds W * MSE(student mean action, dense teacher mean action) to the actor loss
through PPOAgent.calculate_extra_actor_loss, using the original dense checkpoint (--teacher) as frozen teacher.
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


def _flat_tensors(o, prefix=''):
    if isinstance(o, dict):
        for k, v in o.items():
            p = f'{prefix}.{k}' if prefix else str(k)
            if isinstance(v, torch.Tensor):
                yield p, v
            else:
                yield from _flat_tensors(v, p)


def install_distill_hook(teacher_ckpt, weight):
    import copy, importlib, inspect
    from tensordict import TensorDict
    mod = importlib.import_module('protomotions.agents.ppo.agent')
    cls = next((c for _, c in inspect.getmembers(mod, inspect.isclass) if 'calculate_extra_actor_loss' in c.__dict__), None)
    if cls is None:
        raise RuntimeError('no class with calculate_extra_actor_loss found')
    orig = cls.calculate_extra_actor_loss
    state = {'teacher': None, 'n': 0}

    def build_teacher(agent):
        obj = torch.load(teacher_ckpt, map_location='cpu', weights_only=False)
        sd = {}
        for path, t in _flat_tensors(obj):
            if '_actor.' in path and not any(x in path for x in ('optim', 'critic', 'target')):
                sd[path.split('_actor.', 1)[1]] = t
        teacher = copy.deepcopy(agent.actor_module)
        missing, unexpected = teacher.load_state_dict(sd, strict=False)
        if any('mu.' in m for m in missing):
            raise RuntimeError(f'teacher is missing actor weights: {missing[:5]}')
        teacher.to(agent.device).eval().requires_grad_(False)
        zeros = sum(int((p == 0).sum()) for n, p in teacher.named_parameters() if p.ndim == 2)
        print(f'[distill hook] teacher loaded ({len(sd)} tensors, {zeros} zero weights in its matrices; should be ~0)', flush=True)
        return teacher

    def hooked(self, batch_td):
        extra, log = orig(self, batch_td)
        if state['teacher'] is None:
            state['teacher'] = build_teacher(self)
        teacher = state['teacher']
        with torch.no_grad():
            td = TensorDict({k: batch_td[k] for k in teacher.deployable_in_keys}, batch_size=batch_td.batch_size)
            target = teacher.forward_deployable(td)['mean_action']
        loss = (batch_td['mean_action'] - target).pow(2).mean()
        log = dict(log)
        log['actor/distill_loss'] = loss.detach()
        state['n'] += 1
        if state['n'] % 200 == 1:
            print(f"[distill hook] call {state['n']}: distill mse {float(loss):.5f} (weight {weight})", flush=True)
        return extra + weight * loss, log

    cls.calculate_extra_actor_loss = hooked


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
    ap.add_argument('--distill-weight', type=float, default=0.0, help='>0 adds a distillation loss to the dense teacher')
    ap.add_argument('--teacher', type=Path, default=REPO / 'data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt')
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
    if args.distill_weight > 0:
        install_distill_hook(args.teacher.expanduser(), args.distill_weight)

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
