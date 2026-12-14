"""W9 v2: write the neural-loop plan files (pace/research/W9v2_plans/*.jsonl; design note, section 8).

    python scripts/research/W9v2_make_plans.py

Families (soft planner unless stated; exploration 0.2 unless stated; generator LR1; fresh data unless "kept"):
  F1 same-information               starts exact and -3 nats, plus a frozen control
  F2 same-information, threshold, exploration 0.05                 starts exact and -3, frozen control
  F3 mixed informed (lambda 0.5)    exact start, frozen control
  F4 mixed anti-informed            exact start, frozen control
  F5 privileged                     exact start, frozen control
  F6 as F2, data kept               start -3, frozen control
  F7 as F4, data kept               exact start, frozen control
The families and starts were chosen from the predictions of section 6.3 (one configuration per predicted regime), not
from the CPU results.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "pace" / "research" / "W9v2_plans"
COL = {"same": (0.0, "informed"), "priv": (1.0, "informed"), "mixinf": (0.5, "informed"), "mixanti": (0.5, "anti")}
FAMILIES = {  # name -> (collector, planner, eps, rho, starts)
    "F1": ("same", "soft", 0.2, 0.0, (0.0, -3.0)),
    "F2": ("same", "threshold", 0.05, 0.0, (0.0, -3.0)),
    "F3": ("mixinf", "soft", 0.2, 0.0, (0.0,)),
    "F4": ("mixanti", "soft", 0.2, 0.0, (0.0,)),
    "F5": ("priv", "soft", 0.2, 0.0, (0.0,)),
    "F6": ("same", "threshold", 0.05, 1.0, (-3.0,)),
    "F7": ("mixanti", "soft", 0.2, 1.0, (0.0,)),
}


def lines(fams, seeds, N, rounds, backend_args, frozen=True):
    """Seed-major order (all families of seed 0, then seed 1, ...), so that a job stopped early still covers every
    family (review finding 11)."""
    out = []
    for seed in seeds:
        for f in fams:
            col, planner, eps, rho, starts = FAMILIES[f]
            lam, kind = COL[col]
            runs = [(s, False) for s in starts] + ([(0.0, True)] if frozen else [])
            for start, frz in runs:
                name = f"{f}_s{seed}_" + ("frozen" if frz else f"start{start:+g}")
                cfg = {"gen": "LR1", "planner": planner, "eps": eps, "priv_mix": lam, "priv_kind": kind, "rho": rho,
                       "N": N, "start": start, "rounds": rounds, "seed": seed, "freeze": frz}
                out.append({"name": name, "cfg": cfg, "backend_args": backend_args})
    return out


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(name, len(rows))


def main():
    tiny = {"config": "ref", "steps": 3000, "bs": 128, "lr": 1e-3}
    lora = {"epochs": 4, "bs": 64, "lr": 1e-3, "lora_r": 32}
    write("smoke_tiny", [{"name": "smoke_fresh", "cfg": {"gen": "LR1", "planner": "soft", "eps": 0.2, "N": 2000,
                                                         "rounds": 2, "seed": 900},
                          "backend_args": {**tiny, "steps": 600}},
                         {"name": "smoke_kept_anti", "cfg": {"gen": "LR1", "planner": "threshold", "eps": 0.05,
                                                             "priv_mix": 0.5, "priv_kind": "anti", "rho": 1.0,
                                                             "N": 2000, "rounds": 2, "seed": 901},
                          "backend_args": {**tiny, "steps": 600}}])
    write("smoke_lora", [{"name": "smoke_fresh", "cfg": {"gen": "LR1", "planner": "soft", "eps": 0.2, "N": 1000,
                                                         "rounds": 2, "seed": 900},
                          "backend_args": {**lora, "epochs": 2}},
                         {"name": "smoke_kept_anti", "cfg": {"gen": "LR1", "planner": "threshold", "eps": 0.05,
                                                             "priv_mix": 0.5, "priv_kind": "anti", "rho": 1.0,
                                                             "N": 1000, "rounds": 2, "seed": 901},
                          "backend_args": {**lora, "epochs": 2}}])
    write("main_tiny", lines(list(FAMILIES), (0, 1, 2), 10000, 8, tiny))
    write("main_lora_minimal", lines(["F1", "F4"], (0, 1), 5000, 6, lora))
    write("main_lora_full", lines(["F1", "F2", "F3", "F4", "F5"], (0, 1, 2), 5000, 6, lora))


if __name__ == "__main__":
    main()
