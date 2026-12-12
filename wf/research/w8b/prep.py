"""W8b (post hoc, designed after W8's results): reference episode sets, exposure and consequence on FRESH episodes
(notes/research/W8b_design.md). CPU. W8's frozen modules are imported, never changed.

    python -m wf.research.w8b.prep --out DIR [--n 1000]

Writes DIR/ref_seed<k>.jsonl (the oracle: the exact planner on training seed k's episode set, seed CRN_B + k),
DIR/free_seed<k>.jsonl (the goal-free control: exact predictions without the task line) and DIR/sim.json in the
format W8's gate reads (commit, reference_sets with availability and the planted 2-nat consequence).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import write_json, write_jsonl
from wf.research.w8.sim import FLOOR, PRIMARY, TRAIN_SEEDS, exposure_summary, git_head, paired

CRN_B = 3027            # W8 used 2026 (curves) and 2027 to 2029 (model runs); W8b's episode sets are 3027 to 3029


def _one(args):
    k, n = args
    params = PL.Params(**PRIMARY)
    specs = PL.make_specs(params, CRN_B + k, n)
    ref = PL.run_many(specs, params, PL.ExactInt())
    free = PL.run_many(specs, params, PL.ExactInt("neutral"))           # goal-free control: exact, without the task line
    base = PL.run_many(specs, params, PL.Planted("settled", 0.0, FLOOR, 1.0, seed=31))
    two = PL.run_many(specs, params, PL.Planted("settled", 2.0, FLOOR, 1.0, seed=31))
    return k, ref, free, {"availability": exposure_summary(ref), "planted_settled_2": paired(base, two)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sets = {}
    with ProcessPoolExecutor(len(TRAIN_SEEDS)) as ex:
        for k, ref, free, s in ex.map(_one, [(k, a.n) for k in TRAIN_SEEDS]):
            write_jsonl(out / f"ref_seed{k}.jsonl", ref)
            write_jsonl(out / f"free_seed{k}.jsonl", free)
            s["goal_free_vs_oracle"] = paired(ref, free)
            sets[str(k)] = s
    write_json(out / "sim.json", {"commit": git_head(), "crn_seed": CRN_B, "n": a.n, "reference_sets": sets})
    print("done", flush=True)


if __name__ == "__main__":
    main()
