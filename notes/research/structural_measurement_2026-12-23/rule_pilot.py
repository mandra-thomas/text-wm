"""CPU-only oracle and planted-analysis pilot; no model calls or held-out data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types

REV = "0f208e3f2d1fa0f38b5b365188a8e225dc68aa85"
SOURCE = "wf/research/ds_pa/dep_env.py"


def contrasts(d):
    a, b, c, e = d  # 00, 01, 10, 11
    return [(c + e - a - b) / 2, (b + e - a - c) / 2, e - c - b + a]


def conjunction(values):
    return values[3] - values[2] - values[1] + values[0]


def run(repo):
    if not __debug__:
        raise RuntimeError("Run without Python optimization; validation requires assertions")
    raw = subprocess.check_output(["git", "-C", str(repo), "show", REV + ":" + SOURCE])
    module = types.ModuleType("structural_pilot_environment")
    sys.modules[module.__name__] = module
    exec(compile(raw, SOURCE, "exec"), module.__dict__)
    outcomes, checks = [], 0
    for world in range(48):
        spec = module.make_episode(2026122400 + world, f"pilot-{world}", "development", 2, "explicit")
        recipe = spec.recipes[0]
        assert recipe.inputs[0] != recipe.inputs[1]
        observed = []
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            inv = [recipe.inputs[0]] * a + [recipe.inputs[1]] * b
            state = module.EnvState(spec=spec, inv=list(inv))
            original = list(state.inv)
            child = state.copy()
            works, _ = child.step("craft " + recipe.output)
            arithmetic_oracle = a >= 1 and b >= 1
            assert works == arithmetic_oracle
            assert state.inv == original
            assert (recipe.output in child.inv) == arithmetic_oracle
            assert sorted(child.inv) == sorted([recipe.output] if works else inv)
            observed.append(int(works))
            checks += 1
        assert observed == [0, 0, 0, 1] and conjunction(observed) == 1
        outcomes.append(observed)
    planted = {
        "constant_offset": ([2, 2, 2, 2], [0, 0, 0]),
        "first_prerequisite_change": ([0, 0, 2, 2], [2, 0, 0]),
        "second_prerequisite_change": ([0, 2, 0, 2], [0, 2, 0]),
        "interaction_change": ([0, 0, 0, 2], [1, 1, 2]),
        "two_additive_changes": ([0, 2, 3, 5], [3, 2, 0]),
    }
    for shift, expected in planted.values():
        assert contrasts(shift) == expected
    neutral = [-3, -2, -2, 2]
    shifted = [v + 1 for v in neutral]
    sigmoid = lambda v: 1 / (1 + math.exp(-v))
    probability_change = conjunction(list(map(sigmoid, shifted))) - conjunction(list(map(sigmoid, neutral)))
    assert contrasts([b - a for a, b in zip(neutral, shifted)]) == [0, 0, 0]
    assert abs(probability_change) > .01
    # Opposite world-specific effects cancel in their means: no itemwise claim.
    assert all(a + b == 0 for a, b in zip(contrasts([0, 0, 2, 2]), contrasts([0, 0, -2, -2])))
    # A flat predictor has no modulation but is not a competent conjunction model.
    assert conjunction([.5] * 4) == 0
    return {
        "status": "CPU validation passed; model qualification not run",
        "source_revision": REV, "source_file": SOURCE,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "worlds": 48, "simulator_transitions_checked": checks,
        "planted_scenarios": len(planted) + 3,
        "constant_logit_shift_probability_interaction_change": probability_change,
        "model_calls": 0, "gpu_hours": 0,
        "limits": "Validates cloned-state oracle and contrast algebra, not prompts, model competence, numerical precision, power or runtime.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.repo), indent=2) + "\n")
