"""W9 toy demonstration: an INFRASTRUCTURE TEST of the round loop, not a finding (spec section 8, milestone M0).

CPU only, tabular predictors in the house environment. It exercises every component on the arms of the spec's control
structure and checks that the exact references behave as the identities say they must. The tabular learner is not a
language model, the sizes are arbitrary, and nothing here is evidence about language models or about iterated learning
in general.

Arms (all: generator LR9, 6-step episodes, round 0 = B's same-information policy with 20% exploration, real data):
  real_greedy       rounds >= 1: the predictor-greedy policy (history only), real environment feedback
  real_greedy_priv  rounds >= 1: the predictor-greedy policy with a privileged component (lambda 0.5), real feedback
  model_greedy      rounds >= 1: the predictor-greedy policy (history only), observations from the previous predictor
  fixed_policy      every round: the same-information policy, real feedback (no policy change)
  replay_priv       as real_greedy_priv, with each episode's actions replayed on a fresh layout (selection removed)
  prefix_priv       as real_greedy_priv, but acting only at a cut point of round 0's histories (state distribution fixed)

    python scripts/research/W9_toy_demo.py --out runs_mock/W9_toy [--rounds 5 --episodes 1500 --seeds 0 1]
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

GEN = "LR9"
KEYS = ["probe_kl_interventional", "probe_excess_unsettled", "probe_settled_goal_effect", "probe_optimism_neutral",
        "sub_excess_unsettled", "ref_excess_unsettled", "learner_deviation_excess", "ref_settled_goal_effect",
        "ref_fidelity_kl", "predictor_change_kl", "onpolicy_kl_interventional",
        "onpolicy_settled_optimism", "onpolicy_settled_take_share", "real_goal_success_rate",
        "data_take_share", "data_goal_take_share", "data_settled_take_share", "data_impossible_episode_share",
        "predictor_keys"]


def arm_spec(arm: str, n: int):
    real = C.RealCollector(GEN, n)
    s0 = Po.FixedHousePolicy("same", 0.2)

    def greedy(lam):
        return lambda pred, k: s0 if pred is None else Po.PredictorGreedyPolicy(pred, eps=0.2, threshold=0.5,
                                                                                 priv_mix=lam)
    if arm == "real_greedy":
        return greedy(0.0), real, "policies"
    if arm == "real_greedy_priv":
        return greedy(0.5), real, "policies"
    if arm == "model_greedy":
        return greedy(0.0), C.ScheduleCollector({0: real}, C.ModelCollector(GEN, n)), "model"
    if arm == "fixed_policy":
        return (lambda pred, k: s0), real, "policies"
    if arm == "replay_priv":
        return greedy(0.5), C.ScheduleCollector({0: real}, C.ReplayCollector(C.RealCollector(GEN, n))), "interventional"
    if arm == "prefix_priv":
        return greedy(0.5), C.ScheduleCollector({0: real}, C.PrefixCollector(GEN, 0)), None
    raise ValueError(arm)


ARMS = ("real_greedy", "real_greedy_priv", "model_greedy", "fixed_policy", "replay_priv", "prefix_priv")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs_mock" / "W9_toy"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--probes", type=int, default=400)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probes = E.build_probe_set(GEN, n=a.probes)
    psha = E.probe_set_sha(probes)
    summary = {"synthetic": True, "infrastructure_test": True, "not_a_finding": True,
               "what": "W9 toy demonstration (CPU, tabular predictors, house environment): infrastructure test only",
               "meta": core.run_metadata({"argv": sys.argv[1:]}), "probe_set_sha256": psha,
               "settings": {"gen": GEN, "rounds": a.rounds, "episodes_per_round": a.episodes, "seeds": a.seeds,
                            "n_probes": a.probes, "trainer": "tabular aware alpha 1", "mode": "fresh"},
               "runs": {}}
    t0 = time.time()
    for arm in a.arms:
        for seed in a.seeds:
            mk, coll, ref = arm_spec(arm, a.episodes)
            ev = E.HouseEvaluator(GEN, probes=probes, n_onpolicy=300, reference=ref, mode="fresh", n_ref_probes=200)
            cfg = {"arm": arm, "gen": GEN, "episodes": a.episodes, "probe_sha": psha, "reference": ref,
                   "trainer": "tabular_aware_a1", "synthetic": True}
            loop = core.RoundLoop(make_policy=mk, collector=coll, trainer=Pr.TabularTrainer("aware", 1.0),
                                  evaluator=ev, config=cfg, out_dir=out / f"{arm}_s{seed}", seed=seed, mode="fresh")
            rs = loop.run(a.rounds, log=lambda m, arm=arm, seed=seed: print(f"[{arm} s{seed}] {m}", flush=True))
            summary["runs"][f"{arm}_s{seed}"] = [{k: r.get(k) for k in ["round", "policy", "collector", *KEYS]}
                                                 for r in rs]
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"wrote {out / 'summary.json'} in {summary['seconds']} s")


if __name__ == "__main__":
    main()
