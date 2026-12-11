"""W9 toy run: an INFRASTRUCTURE TEST of the round loop, not a finding (spec section 7).

CPU only, lookup-table learner, house environment, generator LR1 (the task line carries no information, so any task
dependence is unwarranted). Sizes are arbitrary, the learner is not a language model, and nothing was fixed in advance:
the output is never evidence about iterated learning.

    python scripts/research/W9_toy_demo.py --out runs_mock/W9_toy_v2 [--rounds 6 --episodes 600 --seeds 0]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.iterated import collectors as C  # noqa: E402
from wf.research.iterated import core  # noqa: E402
from wf.research.iterated import evaluate as E  # noqa: E402
from wf.research.iterated import policies as Po  # noqa: E402
from wf.research.iterated import predictors as Pr  # noqa: E402

GEN = "LR1"
LAM = 0.5
ARMS = {  # arm -> plain description
    "coupled": "history-only policy updated every round, real feedback",
    "coupled_once": "history-only policy updated once, then frozen, real feedback",
    "never_updated": "same-information policy in every round, real feedback",
    "model": "history-only policy updated every round; from round 1 the observations come from the previous predictor",
    "model_once": "as model, but every round's observations come from round 0's predictor, under the policy it gives",
    "priv": "policy with a privileged component, updated every round, real feedback",
    "priv_once": "policy with a privileged component, updated once, then frozen",
    "priv_redrawn": "yoked to priv: same policies, histories and actions, take replies redrawn without selection",
    "priv_own_decisions": "priv, learning one decision per episode, at its own round's decision points",
    "priv_ref_decisions": "priv, learning one decision per episode, at round 0's kind of decision points",
}


def parts(arm: str, n: int, out: Path, seed: int):
    real = C.RealCollector(GEN, n)
    priv = Po.PolicyMap(priv_mix=LAM)
    return {
        "coupled": lambda: (Po.PolicyMap(), real),
        "coupled_once": lambda: (Po.PolicyMap(freeze_after=1), real),
        "never_updated": lambda: (Po.PolicyMap(freeze_after=0), real),
        "model": lambda: (Po.PolicyMap(), C.ScheduleCollector({0: real}, C.ModelCollector(GEN, n))),
        "model_once": lambda: (Po.PolicyMap(freeze_after=1),
                               C.ScheduleCollector({0: real}, C.ModelCollector(GEN, n, source_round=0))),
        "priv": lambda: (priv, real),
        "priv_once": lambda: (Po.PolicyMap(priv_mix=LAM, freeze_after=1), real),
        "priv_redrawn": lambda: (Po.YokedMap(out / f"priv_s{seed}", priv), C.RedrawCollector(real)),
        "priv_own_decisions": lambda: (priv, C.DecisionCollector(GEN, n, "own")),
        "priv_ref_decisions": lambda: (priv, C.DecisionCollector(GEN, n, Po.SoftPolicy(None, priv_mix=LAM))),
    }[arm]()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs_mock" / "W9_toy_v2"))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--probes", type=int, default=240)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    probes = E.build_probe_set(GEN, n=a.probes)
    summary = {"synthetic": True, "infrastructure_test": True, "not_a_finding": True, "arms": ARMS,
               "meta": core.run_metadata({"argv": sys.argv[1:]}), "probe_set_sha256": E.probe_set_sha(probes),
               "settings": vars(a) | {"gen": GEN, "learner": "lookup table, task line kept at every level",
                                      "out": "runs_mock"},
               "policy_gain": {g: E.policy_gain(g, Po.SoftPolicy) for g in ("LR1", "LR9")}, "runs": {}}
    t0 = time.time()
    for seed in a.seeds:
        for arm in ARMS:
            pm, coll = parts(arm, a.episodes, out, seed)
            rs = core.RoundLoop(policy_map=pm, collector=coll, trainer=Pr.TabularTrainer("task"),
                                evaluator=E.HouseEvaluator(GEN, probes=probes, n_onpolicy=200, n_ref_probes=120),
                                config={"arm": arm, "synthetic": True}, out_dir=out / f"{arm}_s{seed}",
                                seed=seed).run(a.rounds, log=None)
            summary["runs"][f"{arm}_s{seed}"] = rs
            print(f"{arm} s{seed} done at {time.time() - t0:.0f} s", flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("finished")


if __name__ == "__main__":
    main()
