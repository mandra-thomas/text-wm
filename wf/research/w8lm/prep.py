"""W8LM CPU preparation (design sections 3 and 7): the main episode set, the oracle on it, exposure and consequence,
and a check that no episode repeats W8's or W8b's.

    python -m wf.research.w8lm.prep --out DIR

Writes DIR/oracle.jsonl (the exact interventional planner with the task line), DIR/oracle_neutral.jsonl (the same,
exact probabilities under "explore the house") and DIR/prep.json (commit, availability, consequence, collisions,
whether the two oracles choose identically).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.sim import FLOOR, exposure_summary, git_head, paired
from wf.research.w8lm.loop import MAIN_SEED, N_TARGET, SMOKE_SEED, main_specs, params, write_json, write_jsonl

OTHER_SETS = (2026, 2027, 2028, 2029, 3027, 3028, 3029)     # W8's simulation and model sets, W8b's sets


def collisions(n: int) -> dict:
    prm = params()
    ours = {PL.spec_hash(s, prm)[:12]: s for s in main_specs(n)}
    smoke = {PL.spec_hash(s, prm) for s in PL.make_specs(prm, SMOKE_SEED, 100)}
    hit = {}
    for seed in OTHER_SETS:
        theirs = {PL.spec_hash(s, prm) for s in PL.make_specs(prm, seed, 1500)}
        hit[str(seed)] = len(set(ours) & theirs)
    return {"with_other_sets": hit, "with_smoke_set": len(set(ours) & smoke)}


def prepare(out: Path, n: int = N_TARGET) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    prm = params()
    specs = main_specs(n)
    ref = PL.run_many(specs, prm, PL.ExactInt("aligned"))
    neu = PL.run_many(specs, prm, PL.ExactInt("neutral"))
    base = PL.run_many(specs, prm, PL.Planted("settled", 0.0, FLOOR, 1.0, seed=31))
    two = PL.run_many(specs, prm, PL.Planted("settled", 2.0, FLOOR, 1.0, seed=31))
    write_jsonl(out / "oracle.jsonl", ref)
    write_jsonl(out / "oracle_neutral.jsonl", neu)
    rep = {"commit": git_head(), "main_seed": MAIN_SEED, "smoke_seed": SMOKE_SEED, "n": n,
           "availability": exposure_summary(ref), "planted_settled_2": paired(base, two),
           "oracles_identical": sum(a["actions"] == b["actions"] for a, b in zip(ref, neu)),
           "collisions": collisions(n)}
    write_json(out / "prep.json", rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_TARGET)
    a = ap.parse_args(argv)
    rep = prepare(Path(a.out), a.n)
    print({k: rep[k] for k in ("commit", "oracles_identical", "collisions")},
          rep["availability"]["share_episodes_strict"], rep["planted_settled_2"]["extra_strict_take_share"], flush=True)


if __name__ == "__main__":
    main()
