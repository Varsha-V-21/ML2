#!/usr/bin/env python3
"""Run ProtoMotions' inference_agent.py with the push disturbances switched ON.

The evaluator calls env.set_perturbations_enabled(False) so success metrics measure tracking only. That also
turns off the pushes we put in the config (push_variant.py), so pushed evaluations looked identical to
unpushed ones. This wrapper keeps the evaluator's setting for reset noise but turns the simulator's push back on
whenever the config has push randomization. It prints '[push hook] ...' lines so the log shows pushes happened.

Usage (cwd = ProtoMotions checkout, Newton venv active): python inference_with_push.py <inference_agent.py args>
"""
import atexit, importlib, inspect, os, runpy, sys

sys.path.insert(0, os.getcwd())
stats = {'enabled_calls': 0, 'pushes': 0}


def patch_env():
    mod = importlib.import_module('protomotions.envs.base_env.env')
    for _, cls in inspect.getmembers(mod, inspect.isclass):
        if 'set_perturbations_enabled' in cls.__dict__:
            orig = cls.set_perturbations_enabled

            def patched(self, enabled, _orig=orig):
                _orig(self, enabled)
                if self.simulator.has_push_randomization:
                    self.simulator.set_push_enabled(True)
                    stats['enabled_calls'] += 1
            cls.set_perturbations_enabled = patched
            return
    raise RuntimeError('no class with set_perturbations_enabled found')


def patch_sim():
    mod = importlib.import_module('protomotions.simulator.base_simulator.simulator')
    for _, cls in inspect.getmembers(mod, inspect.isclass):
        if '_apply_push_if_due' in cls.__dict__:
            orig = cls._apply_push_if_due

            def counted(self, _orig=orig):
                if self._push_enabled:
                    stats['pushes'] += int((self._simulation_time >= self._push_next_time).sum())
                _orig(self)
            cls._apply_push_if_due = counted
            return
    raise RuntimeError('no class with _apply_push_if_due found')


patch_env()
patch_sim()
atexit.register(lambda: print(f"[push hook] push re-enabled {stats['enabled_calls']}x, env-pushes applied: {stats['pushes']}", flush=True))
sys.argv = ['inference_agent.py'] + sys.argv[1:]
runpy.run_path('protomotions/inference_agent.py', run_name='__main__')
