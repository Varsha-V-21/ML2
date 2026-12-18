#!/usr/bin/env python3
"""Evaluate and render one ProtoMotions G1 walking motion.

Copy this file into ~/MLII and run, e.g.:
  python run_walking_experiment.py 3
  python run_walking_experiment.py --list
  python run_walking_experiment.py 7

All generated outputs go under ~/MLII/walking_results/<motion_name>/.
Requires the working ProtoMotions checkout, pretrained checkpoint, walk_all.pt,
and render_walk.py from the existing setup.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import torch

ROOT = Path.home() / 'MLII'
REPO = ROOT / 'ProtoMotions'
SOURCE = ROOT / 'motions' / 'walk_all.pt'
RENDER = ROOT / 'render_walk.py'
CHECKPOINT = REPO / 'data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt'
PRED_SOURCE = REPO / 'data/pretrained_models/motion_tracker/g1-bones-deploy/results/predicted_motion_lib_epoch_0.pt'
DEST_ROOT = ROOT / 'walking_results'


def run(command, cwd, log_path=None, env=None):
    print('Running:', ' '.join(map(str, command)), flush=True)
    if log_path:
        with log_path.open('w') as log:
            result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'Command failed (exit {result.returncode}). See {log_path}')
    else:
        subprocess.run(command, cwd=cwd, check=True, env=env)


def select_motion(data, index):
    starts = data['length_starts']
    counts = data['motion_num_frames']
    start, count = int(starts[index]), int(counts[index])
    end = start + count
    total_frames = int(data['gts'].shape[0])
    if not 0 <= start < end <= total_frames:
        raise ValueError('Invalid frame boundaries')
    result = {}
    per_motion = {'motion_lengths', 'motion_dt', 'motion_num_frames', 'motion_weights'}
    for key, value in data.items():
        if key == 'length_starts':
            result[key] = starts[index:index+1].clone() * 0
        elif key == 'motion_files':
            result[key] = (value[index],)
        elif key in per_motion:
            result[key] = value[index:index+1].clone()
        elif isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == total_frames:
            result[key] = value[start:end].clone()
        else:
            result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description='Evaluate and render one G1 walking motion')
    parser.add_argument('index', type=int, nargs='?', help='Motion index (0 to 10)')
    parser.add_argument('--list', action='store_true', help='Show available motion indices')
    parser.add_argument('--force', action='store_true', help='Overwrite an existing experiment folder')
    parser.add_argument('--render-only', action='store_true', help='Render existing predicted_motion.pt without re-evaluating')
    args = parser.parse_args()
    for path in (SOURCE, RENDER, CHECKPOINT, REPO / 'protomotions/inference_agent.py'):
        if not path.exists():
            parser.error(f'Missing required file: {path}')
    data = torch.load(SOURCE, map_location='cpu', weights_only=False)
    names = data['motion_files']
    if args.list:
        for i, name in enumerate(names):
            print(f'{i:2}: {name} ({float(data["motion_lengths"][i]):.2f} s)')
        return
    if args.index is None or not 0 <= args.index < len(names):
        parser.error(f'Choose an index between 0 and {len(names)-1}; use --list to view them')

    index = args.index
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(names[index]).stem).strip('_')
    folder = DEST_ROOT / f'{index:02d}_{slug}'
    if folder.exists() and any(folder.iterdir()) and not (args.force or args.render_only):
        parser.error(f'{folder} already contains files. Use --force to replace this experiment.')
    folder.mkdir(parents=True, exist_ok=True)
    motion_path = folder / 'reference_motion.pt'
    pred_path = folder / 'predicted_motion.pt'
    log_path = folder / 'evaluation.log'
    metrics_path = folder / 'metrics.txt'

    if args.render_only:
        if not pred_path.is_file():
            parser.error(f'Cannot render: predicted motion not found at {pred_path}')
        print(f'Rendering existing evaluation for motion {index}: {names[index]}')
    else:
        torch.save(select_motion(data, index), motion_path)
        print(f'Selected motion {index}: {names[index]}')
        # Prevent an old predicted file being mistaken for the new evaluation output.
        if PRED_SOURCE.exists():
            PRED_SOURCE.unlink()
        run([sys.executable, 'protomotions/inference_agent.py', '--checkpoint', str(CHECKPOINT),
             '--motion-file', str(motion_path), '--simulator', 'newton', '--headless',
             '--full-eval', '--num-envs', '16'], REPO, log_path)
        if not PRED_SOURCE.is_file():
            raise RuntimeError(f'No predicted motion created; inspect {log_path}')
        shutil.copy2(PRED_SOURCE, pred_path)

        text = log_path.read_text(errors='replace')
        match = re.search(r'EVALUATION RESULTS[^\n]*\n[=\-]+\n(.*?)(?=\n[=]{5,}|\Z)', text, re.S)
        if not match:
            raise RuntimeError(f'Evaluation completed but metrics section not found; inspect {log_path}')
        metrics_path.write_text('Motion: ' + names[index] + '\n' +
                                'Checkpoint: ' + str(CHECKPOINT) + '\n' +
                                'Simulator: newton\n\nEVALUATION RESULTS\n' + match.group(1).strip() + '\n')

    # The existing renderer writes a fixed 'walk_arc_pretrained' filename.
    # Patch only a temporary copy; leave the user's original script untouched.
    render_text = RENDER.read_text()
    render_text, count = re.subn(r'(?m)^PRED\s*=.*$',
        'PRED = ' + repr(str(pred_path)), render_text, count=1)
    if count != 1:
        raise RuntimeError('Could not locate PRED = ... in render_walk.py')
    if 'walk_arc_pretrained' not in render_text:
        raise RuntimeError('Renderer output naming differs from expected walk_arc_pretrained; inspect render_walk.py')
    # Use a simple basename because render_walk.py already prepends the working directory.
    render_basename = f'_walking_render_{index:02d}'
    render_text = render_text.replace('walk_arc_pretrained', render_basename)
    # A temporary script under MLII retains the same relative XML path behavior.
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', prefix='_render_selected_',
                                     dir=ROOT, delete=False) as temp:
        temp.write(render_text)
        temporary_renderer = Path(temp.name)
    try:
        env = os.environ.copy()
        env['MUJOCO_GL'] = 'egl'
        run([sys.executable, str(temporary_renderer)], ROOT,
            folder / 'render.log', env=env)
    finally:
        temporary_renderer.unlink(missing_ok=True)

    # Move outputs only after rendering; keep all deliverables together.
    for suffix in ('.gif', '.mp4', '_frame0.png'):
        src = ROOT / (render_basename + suffix)
        if src.exists():
            shutil.move(str(src), str(folder / ('walking_motion' + suffix)))
    gifs = list(folder.glob('*.gif'))
    if not gifs:
        raise RuntimeError(f'No GIF was created. Check {folder / "render.log"}')
    print('\nDONE. All results in:', folder)
    for path in sorted(folder.iterdir()):
        print(' -', path.name)

if __name__ == '__main__':
    main()
