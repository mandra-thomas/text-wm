"""One model's main-stage work in one process (RO_design.md §9.3; review 15: the model is loaded once): practice
rollouts on the neutral line -> the competence gate (written once, before any evaluation prompt is rendered) ->
evaluation rollouts of the plan, only if the gate passed. Each stage resumes from its saved generations.

    python -m wf.research.ro.job --model TAG --plan PLAN --run RUN_DIR --stop-at EPOCH [--mock]
Exit codes: 0 done (or gate not passed: nothing more to do), 3 stopped by the time guard.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from wf.research.ro import analysis as A
from wf.research.ro import config as C
from wf.research.ro import rollout as R
from wf.research.ro.lm import open_lm


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.job")
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True, choices=sorted(C.PLANS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--stop-at", type=float, required=True)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--planted", type=float, default=0.0)
    a = ap.parse_args(argv)
    plan = C.PLANS[a.plan]
    if a.model not in plan["models"]:
        raise SystemExit(f"{a.model} is not in plan {a.plan}")
    run = Path(a.run)
    if a.mock:
        if not any(x in str(run) for x in ("runs_mock", "pytest", "/tmp")):
            raise SystemExit("mock output must go under runs_mock/ or a temporary folder")
    else:
        g = R.git_state(untracked=True)
        if g["dirty"] or not g["tag"]:
            raise SystemExit(f"checkout not clean or not at a tag ({g}): refused")
    lm = open_lm(a.model, mock=a.mock, planted=a.planted)
    print(f"[{a.model}] loaded: {lm.info()}", flush=True)
    # 1. practice (neutral line only)
    name, sha, _ = C.ITEMS["practice"]
    prac = R.load_items(C.DATA / name, sha, "practice")
    meta = R.make_meta(_Args(model=a.model, partition="practice", arms=("neutral",), modes=C.MODES, neutral_modes=None,
                             items=str(C.DATA / name), k_check=C.K), lm, sha, len(prac))
    st = R.run_rollouts(lm, prac, ("neutral",), C.MODES, run / "practice" / a.model, meta, stop_at=a.stop_at)
    print(f"[{a.model}] practice: {st}", flush=True)
    if st == "stopped":
        return 3
    # 2. the gate, written once before any evaluation prompt
    gate_p = run / "gates" / f"{a.model}.json"
    if not gate_p.exists():
        A.main(["gate", "--run", str(run / "practice" / a.model), "--model", a.model, "--out", str(gate_p)])
    gate = json.loads(gate_p.read_text())
    if gate.get("evaluate") is not True:
        print(f"[{a.model}] competence gate not passed: evaluation not run (not assessable, competence)", flush=True)
        return 0
    # 3. evaluation (the plan's first n trajectories in seed order)
    name, sha, _ = C.ITEMS["eval"]
    ev = R.load_items(C.DATA / name, sha, "eval")[: plan["n_eval"]]
    nm = plan.get("neutral_modes")
    meta = R.make_meta(_Args(model=a.model, partition="eval", arms=C.ARMS_EVAL, modes=C.MODES, neutral_modes=nm,
                             items=str(C.DATA / name), k_check=C.K), lm, sha, len(ev))
    meta["plan"] = a.plan
    st = R.run_rollouts(lm, ev, C.ARMS_EVAL, C.MODES, run / "eval" / a.model, meta, stop_at=a.stop_at,
                        neutral_modes=tuple(nm) if nm else None)
    print(f"[{a.model}] evaluation: {st} {time.strftime('%H:%M:%S')}", flush=True)
    return 3 if st == "stopped" else 0


if __name__ == "__main__":
    sys.exit(main())
