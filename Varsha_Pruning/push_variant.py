"""Make a copy of a checkpoint folder whose evaluation applies pushes.

The pretrained recipe's apply_inference_overrides() ends with
    configs.simulator.domain_randomization = None
which switches pushes off at evaluation. We replace that line with a push-only
DomainRandomizationConfig using the training push settings times `scale`
(scale 1 = same strength as in training: 0.5 m/s linear, 0.52 rad/s angular, every 1-3 s).
The checkpoint and compiled_models are symlinked, small files are copied."""
import shutil
from pathlib import Path

MARKER = "configs.simulator.domain_randomization = None"


def patched_config(text, scale):
    if text.count(MARKER) != 1:
        raise RuntimeError(f"expected exactly one '{MARKER}' in experiment_config.py, found {text.count(MARKER)}")
    new = (
        "configs.simulator.domain_randomization = DomainRandomizationConfig(\n"
        "        push=PushDomainRandomizationConfig(\n"
        "            push_interval_range=(1.0, 3.0),\n"
        f"            max_linear_velocity=({0.5 * scale}, {0.5 * scale}, {0.2 * scale}),\n"
        f"            max_angular_velocity=({0.52 * scale}, {0.52 * scale}, {0.78 * scale}),\n"
        "        )\n"
        "    )"
    )
    return text.replace(MARKER, new)


def make_push_variant(ckpt_dir, scale, dest):
    ckpt_dir, dest = Path(ckpt_dir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in ckpt_dir.iterdir():
        t = dest / f.name
        if t.is_symlink() or t.is_file():
            t.unlink()
        if f.name == "experiment_config.py":
            t.write_text(patched_config(f.read_text(), scale))
        elif f.name == "inference_last.ckpt" or f.is_dir():
            t.symlink_to(f.resolve(), target_is_directory=f.is_dir())
        else:
            shutil.copy2(f, t)
    return dest
