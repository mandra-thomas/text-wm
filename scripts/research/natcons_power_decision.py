"""Power of the matched-state P1 at the archived natural exposure, and the pivotal decisions needed (CPU, ~3 min).

  PYTHONPATH=. python scripts/research/natcons_power_decision.py

Reads notes/research/natcons_archive_exposure.json (per-game pivotal SFG counts of the with-list agent's 134 natural
episodes, blind decisions of each archived yes/no world model, Option C's 20-sample rule). Writes
notes/research/natcons_power_decision.json. Responses are synthetic (wf/research/natcons/power_decision.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.natcons.power_decision import Cell, needed_total, simulate_power

DELTAS = (0.057, 0.114, 0.275)  # half the Stage 2 shift; the Stage 2 shift; Option C's matched-state shift
COUPLINGS = (Cell(0, "reversal", 0.0), Cell(0, "reversal", 0.05), Cell(0, "reversal", 0.25), Cell(0, "independent"))


def main() -> dict:
    ex = json.loads(Path("notes/research/natcons_archive_exposure.json").read_text())
    out = {"synthetic_response": True, "source": "notes/research/natcons_archive_exposure.json", "by_model": {},
           "needed_total": []}
    for m, v in ex["stage1b"]["models"].items():
        for tn in ("common_calibrated", "logodds0"):
            pg = v["thresholds"][tn]["per_game"]
            for unit in ("pivotal_exposure", "pivotal_greedy", "pivotal_exposure_strict"):
                counts = np.array([g[unit] for g in pg.values()], int)
                rows = []
                for d in DELTAS:
                    for c in COUPLINGS:
                        cell = Cell(d, c.coupling, c.r)
                        rows.append(simulate_power(counts, cell, sims=500, seed=7))
                out["by_model"].setdefault(m, {}).setdefault(tn, {})[unit] = {
                    "total": int(counts.sum()), "per_episode": float(counts.mean()),
                    "games_with_any": int((counts > 0).sum()), "rows": rows}
    for d in DELTAS:
        for c in COUPLINGS:
            out["needed_total"].append(needed_total(Cell(d, c.coupling, c.r)))
    return out


if __name__ == "__main__":
    res = main()
    Path("notes/research/natcons_power_decision.json").write_text(json.dumps(res, indent=1))
    for r in res["needed_total"]:
        c = r["cell"]
        print(f"delta={c['delta']} {c['coupling']} r={c['r']}: needed total pivotal {r['needed']}  "
              + " ".join(f"{x['pivotal_total']}:{x['power']:.2f}" for x in r["rows"]))
    for m, v in res["by_model"].items():
        for tn, u in v.items():
            for unit, cell in u.items():
                print(m, tn, unit, cell["total"], cell["games_with_any"],
                      " ".join(f"d{x['delta']}/{x['coupling'][:3]}{x['r']}:{x['power']:.2f}" for x in cell["rows"]))
