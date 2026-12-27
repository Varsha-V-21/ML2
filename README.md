# Varsha_Pruning: magnitude pruning of the ProtoMotions G1 tracker

Part 2 of the ML2 project "How Small Can a Motion-Imitation Policy be Compressed?".
This folder prunes the pretrained ProtoMotions G1 motion-tracking policy (BeyondMimic tracker `g1-bones-deploy`),
optionally fine-tunes it with the pruning masks held fixed, and evaluates it with and without pushes.
Everything runs on the UT Jupyter GPU node with the Newton simulator (headless).

## What is pruned

The policy actor is an MLP of 7 weight matrices (`model._actor.mu.mlp.{0,2,4,6,8,10,12}.weight`),
5,629,952 weights in total. Pruning zeroes the smallest-magnitude weights of these matrices
(critic, optimizer and normalisation tensors are left alone).

## Scripts

| File | Purpose |
|---|---|
| `inspect_ckpt.py` | Lists the tensors in a checkpoint and the zero fraction of each 2-D weight matrix. |
| `prune_ckpt.py` | Global (`--mode global`) or per-layer (`--mode layerwise`) magnitude pruning at the chosen sparsities. Writes one folder per level (`s50`, `u50`, ...) with the pruned checkpoint, the config files and `masks.pt`. No fine-tuning. |
| `finetune_pruned.py` | Warm-starts ProtoMotions' `train_agent.py` from a pruned checkpoint and re-applies the masks to the actor after every actor optimizer step, so pruned weights stay zero. |
| `push_variant.py` | Builds a copy of a checkpoint folder whose config enables push disturbances (scaled by a factor; 1 = the strength used in training). |
| `inference_with_push.py` | Runs `inference_agent.py` with pushes switched on. The evaluator turns perturbations off by default, which made pushed and unpushed runs identical until this wrapper was added. |
| `run_sparsity_sweep.py` | Evaluates the baseline and the pruned or fine-tuned checkpoints on one walking motion, with and without pushes, and writes `results.csv`. |

## How to run

```bash
source ~/MLII/.venv_newton/bin/activate
cd ~/MLII/ml2/Varsha_Pruning

# 1. prune (global magnitude pruning at 50 / 75 / 90 %)
python prune_ckpt.py --sparsity 0.5 0.75 0.9

# 2. evaluate without fine-tuning, with and without pushes (motion index 3 of walk_all.pt)
python run_sparsity_sweep.py 3 --levels 50 75 90 --push-scales 1 2 3 --out ~/MLII/pruning_results

# 3. fine-tune with fixed masks, then evaluate the result
python finetune_pruned.py --prune-dir ~/MLII/pruned/s50 --name ft_s50 \
    --num-envs 1024 --batch-size 8192 --iterations 500 --out-dir ~/MLII/finetuned/s50
python run_sparsity_sweep.py 3 --pruned-dir ~/MLII/finetuned --levels 50 --push-scales 1 2 3 --out ~/MLII/ft_eval50
```

`walk_all.pt` is made with `Bjorn_ProtoMotions/make_subset.py`.
Use a new `--name` for every fine-tuning run: ProtoMotions resumes from an existing results folder
and would ignore the pruned checkpoint.

## Metrics

`run_sparsity_sweep.py` reports the `inference_agent.py --full-eval` metrics, mainly
`eval/success_rate` and `eval/max_joint_error/mean` (also gt/gr error, anchor errors, action delta, jerk),
plus `actor_weights` and `actor_nonzero` to confirm the sparsity.
Read success rate and tracking error together: when the robot falls early the episode ends and the
averaged error covers only a few frames, so it can look small even though the policy failed.

## Results so far (motion 3, no fine-tuning, no pushes)

The baseline `max_joint_error` is about 0.61 and varies by about 0.02 between runs.

| Sparsity | Success | max_joint_error |
|---|---|---|
| 10 % | 1.0 | about 0.67 |
| 20 % | 1.0 | about 0.66 |
| 30 % | 1.0 | 0.82 (global), 1.15 (layerwise) |
| 40 % | 1.0 | 1.41 |
| 50 % and above | 0.0 | policy falls |

After 100 fine-tuning iterations the 50 % policy keeps exactly half of its weights, stays upright
(success 1.0) and tracks poorly (error about 2.6). Longer fine-tuning runs and the push results are still to be added.

## AI statement
The code was written with the help of Claude (Anthropic). The author verified and ran, tested and debugged it, and takes full responsibility for the code and the results.
