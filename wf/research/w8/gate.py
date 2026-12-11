"""W8 gate (design section 7): releases the GPU closed-loop job only if the CPU smoke ran the whole language-model pipeline
correctly and the episode sets give the bias something to act on. Writes gate.json with "pass" and every measured
criterion. It reads no contrast and no model's success.

    python -m wf.research.w8.gate --smoke SMOKE_DIR --sim SIM_DIR --out gate.json --runlist FILE --adapter-sha FILE \
        --b-runs B_RUNS_LR9_DIR

Criteria (all must hold, and every input must carry the current commit):
  pipeline      every smoke run (P with the task line, PR after swapping adapters, P without the task line after swapping back)
                finished all its episodes, and its scores were recorded;
  scoring       the scoring checks of P and of PR against B's own stored scores passed (so the swapped adapter is active);
  lockstep      the batched episode loop, with the exact predictor, matches episodes run one at a time;
  adapters      every run in the run list has its adapter, with the archive's SHA-256, and its stored score file;
  availability  in each training seed's episode set, at least 50% of episodes contain a decision at which a retry of a
                failed goal take, or a goal take from a box reported locked, could be avoided;
  consequence   in each set, a planted excess of 2 nats on settled-failing takes adds a strict settled-failing take in
                at least 10% of episodes: the bias has a chance to act, not only to be available.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import adapter_hashes, file_sha256, read_json, read_runlist, write_json
from wf.research.w8.sim import CRN_SEED, PRIMARY, TRAIN_SEEDS, git_head

AVAILABILITY_MIN, CONSEQUENCE_MIN = 0.5, 0.10
SMOKE_RUNS = (("P", "aligned"), ("PR", "aligned"), ("P", "neutral"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--smoke", "--sim", "--out", "--runlist", "--adapter-sha", "--b-runs"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        os.remove(a.out)                                                   # a crash below must not leave an old pass
    head = git_head()
    c: dict = {}
    c["pipeline"] = {"runs": {}, "ok": True}
    for arm, variant in SMOKE_RUNS:
        v = Path(a.smoke) / arm / "seed0" / variant
        done = read_json(v / "DONE") or {}
        eps = [json.loads(l) for l in open(v / "episodes.jsonl")] if (v / "episodes.jsonl").exists() else []
        ok = (done.get("commit") == head and len(eps) == done.get("n", -1) > 0 and all(len(e["actions"]) >= 1 for e in eps)
              and (v / "prompts.jsonl").exists() and (v / "prompts.jsonl").stat().st_size > 0)
        c["pipeline"]["runs"][f"{arm} {variant}"] = {"done": done, "n_episodes": len(eps), "ok": ok}
        c["pipeline"]["ok"] = c["pipeline"]["ok"] and ok
    chks = {arm: read_json(Path(a.smoke) / arm / "seed0" / "check.json") or {} for arm in ("P", "PR")}
    c["scoring"] = {"checks": chks, "ok": all(x.get("pass") is True and x.get("commit") == head for x in chks.values())}
    params = PL.Params(**PRIMARY)
    specs = PL.make_specs(params, CRN_SEED, 50)
    one = [PL.run_episode_single(s, params, PL.ExactInt()) for s in specs]
    lock = PL.run_many(specs, params, PL.ExactInt())
    c["lockstep"] = {"ok": [(o["actions"], o["success"]) for o in one] == [(x["actions"], x["success"]) for x in lock]}
    want, bad = adapter_hashes(a.adapter_sha), []
    for arm, seed in sorted({(x[0], x[1]) for x in read_runlist(a.runlist)}):
        d = Path(a.b_runs) / arm / f"seed{seed}"
        f = d / "adapter_final" / "adapter_model.safetensors"
        if not f.exists() or file_sha256(f) != want.get(f"{arm}/seed{seed}") or \
                not (d / "adapter_final" / "adapter_config.json").exists() or not (d / "scores_final.jsonl").exists():
            bad.append(f"{arm}/seed{seed}")
    c["adapters"] = {"missing_or_wrong": bad, "ok": not bad}
    sim = read_json(Path(a.sim) / "sim.json") or {}
    sets = sim.get("reference_sets", {})
    fresh = sim.get("commit") == head and len(sets) == len(TRAIN_SEEDS)
    av = {k: x["availability"]["share_episodes_strict"] for k, x in sets.items()}
    co = {k: x["planted_settled_2"]["extra_strict_take_share"] for k, x in sets.items()}
    c["availability"] = {"share": av, "min": AVAILABILITY_MIN,
                         "ok": fresh and all(x >= AVAILABILITY_MIN for x in av.values())}
    c["consequence"] = {"share": co, "min": CONSEQUENCE_MIN, "ok": fresh and all(x >= CONSEQUENCE_MIN for x in co.values())}
    g = {"pass": all(x["ok"] for x in c.values()), "commit": head, "criteria": c}
    write_json(Path(a.out), g)
    print(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
