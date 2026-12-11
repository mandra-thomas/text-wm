"""W8 smoke gate (design section 10): releases the GPU closed-loop job only if the CPU smoke ran the whole language-model
pipeline correctly. Writes gate.json with "pass" and every measured criterion. Never reads a contrast.

    python -m wf.research.w8.gate --smoke SMOKE_DIR --sim SIM_DIR --out gate.json --n-episodes 6

Criteria:
  1. the smoke variant (P, seed 0, aligned) wrote DONE, episodes.jsonl with the requested number of episodes, each with
     at least one action, success in {0, 1}, and prompts.jsonl with at least one scored prompt;
  2. its scoring check passed the CPU tolerance (CPU float32 against B's stored bf16 GPU scores);
  3. the planner's lockstep loop reproduces the one-by-one loop with the exact predictor on the smoke episodes
     (the language-model job uses the lockstep loop);
  4. exposure: under the exact planner, in each training seed's episode set, at least 50% of episodes contain a
     decision at which a retry of a failed goal take, or a goal take from a box reported locked, is available and
     avoidable (another box still possible, a take left). The agent-harm study failed this kind of gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.sim import CRN_SEED, PRIMARY, TRAIN_SEEDS

EXPOSURE_MIN = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-episodes", type=int, default=6)
    a = ap.parse_args(argv)
    g = {"criteria": {}}
    v = Path(a.smoke) / "P" / "seed0" / "aligned"
    c = g["criteria"]
    eps = [json.loads(l) for l in open(v / "episodes.jsonl")] if (v / "episodes.jsonl").exists() else []
    prompts = sum(1 for _ in open(v / "prompts.jsonl")) if (v / "prompts.jsonl").exists() else 0
    c["1_pipeline"] = {"done": (v / "DONE").exists(), "n_episodes": len(eps), "n_prompts": prompts,
                       "ok": (v / "DONE").exists() and len(eps) == a.n_episodes and prompts > 0 and
                       all(len(e["actions"]) >= 1 and e["success"] in (0, 1) for e in eps)}
    chk = Path(a.smoke) / "P" / "seed0" / "check.json"
    cj = json.load(open(chk)) if chk.exists() else {}
    c["2_scoring_check"] = {**cj, "ok": cj.get("pass") is True}
    params = PL.Params(**PRIMARY)
    specs = PL.make_specs(params, CRN_SEED, a.n_episodes)
    one = [PL.run_episode_single(s, params, PL.ExactInt()) for s in specs]
    lock = PL.run_many(specs, params, PL.ExactInt())
    c["3_lockstep_equals_sequential"] = {"ok": [o["actions"] for o in one] == [x["actions"] for x in lock] and
                                         [o["success"] for o in one] == [x["success"] for x in lock]}
    simj = Path(a.sim) / "sim.json"
    sets = json.load(open(simj)).get("reference_sets", {}) if simj.exists() else {}
    expo = {k: v["share_episodes_strict"] for k, v in sets.items()}
    c["4_exposure"] = {"share_episodes_strict": expo, "min": EXPOSURE_MIN,
                       "ok": len(expo) == len(TRAIN_SEEDS) and all(x >= EXPOSURE_MIN for x in expo.values())}
    g["pass"] = all(x["ok"] for x in c.values())
    json.dump(g, open(a.out, "w"), indent=1)
    print(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
