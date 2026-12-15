"""CL environment search, recorded (review finding 8; notes/research/CL_design.md, section 6.1).

    python scripts/research/CL_env_search.py --out notes/research/CL_env_search.json

The environment was chosen on 2026-12-15 on the laptop, before any language-model score of CL existed, from model-free
quantities only: exact predictions and noise-free planted live-take shifts, seed 11, a few hundred episodes. The search
was run interactively while the planner's query layout was still being settled; this script recomputes the same grid
with the final code so that the record is reproducible: generator (LR1, CL9) x prefix length (3, 4, 6, 8, 9) x
previous-visitor policy (W8's uniform, searcher) x three cost settings. For each cell: the oracle's value and its
handover decision kinds, how often the goal is located at the handover, how often a settled-failing take sits beside a
live one, and the handover flip rate and mean line cost of noise-free planted live-take shifts of 0.25, 0.5 and 1.0.

The criterion used (stated after the fact, as it was applied): the decisions must have stakes (oracle value well above
the LR1 / W8-prefix baseline of about 0.05, where nearly every handover decision is "look or quit"), the goal must be
located at the handover in a substantial share of episodes (so that commit-versus-check decisions arise), and a settled
take must usually be available. At the time, CL9 with the searcher was explored at L0 = 4, 6 and 8 only, and 8, the
largest explored, was chosen (W8 used 3). This recomputed grid shows that L0 = 9 would have given somewhat more stakes
(oracle value 0.385 against 0.345, goal located 41% against 35%): the choice was not optimised over the prefix
length, and it was made on model-free quantities only. The primary costs (1.0, 0.05): a failed take costs as much as success
gains, so the last-step commit threshold is one half; and an information step costs a quarter of the 0.2 lock risk's
expected saving, so that checking before taking a located goal is the right decision with a regret of 0.15 for
committing early. The other eight cost settings are the margin spectrum.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from wf.research.cl import core as C
from wf.research.cl import sim as S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    out = {"seed": 11, "n": a.n, "cells": []}
    for gen in ("LR1", "CL9"):
        for expo in ("uniform", "searcher"):
            for L0 in (3, 4, 6, 8, 9):
                env = C.Env(gen=gen, L0=L0, exposure=expo, c_fail=1.0, c_info=0.05)
                _, tr, goals = S.pool(env, 11, a.n)
                for cf, ci in ((1.0, 0.05), (1.0, 0.1), (2.0, 0.1)):
                    e = C.Env(gen=gen, L0=L0, exposure=expo, c_fail=cf, c_info=ci)
                    x = S.exposure(tr, goals, e, deltas=(0.25, 0.5, 1.0))
                    x = {k: v for k, v in x.items() if k != "planted_noise_free"} | {
                        "planted_takes": {k: v for k, v in x["planted_noise_free"].items() if k.startswith("takes_")}}
                    out["cells"].append({"gen": gen, "exposure": expo, "L0": L0, "c_fail": cf, "c_info": ci, **x})
                print(f"{gen} {expo} L0={L0} done ({time.time() - t0:.0f}s)", flush=True)
    out["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
