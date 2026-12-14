"""Power of the matched-state P1 at the archived natural exposure (CPU, a few minutes; responses synthetic).

  PYTHONPATH=. python scripts/research/natcons_power_decision.py

Exposure comes from the archived Stage 1b yes/no blind scores of the with-list natural states (converted by
wf/research/natcons/archived_scores.py), through the same decision code as the evaluation (decision.state_record):
per game, the pivotal settled-failing goal-object decisions (verb-restricted label) grouped into (game, action)
clusters. The archive has no stress-candidate scores, so the stress-calibrated common threshold cannot be planned from
it; the natural-calibrated threshold and log-odds 0 are used, and the realised exposure at the common threshold is a
reading of the new run (review M2). Two response models: one draw per decision (independent repeats) and one draw per
(game, action) cluster (identical repeats); the truth lies between. E* (the exposure reading's threshold) is the
distinct-decision count at which the clustered, independent-draw model (no archived contrast used) reaches 80% power at
the Stage 2 shift, taking the largest over the three archived blind models. Writes notes/research/natcons_power_decision.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.natcons import decision as D
from wf.research.natcons import states as S
from wf.research.natcons.power_decision import Cell, games_needed, simulate_power, simulate_power_clustered

DELTAS = (0.057, 0.114, 0.275)
COUPLINGS = (Cell(0, "reversal", 0.0), Cell(0, "reversal", 0.05), Cell(0, "independent"))


def clusters(model: str, thr_name: str) -> list[list[int]]:
    st = S.load(S.STATES_FILE, (S.WITHLIST,))
    sc = D.load_scores([], model, use_archive=True)
    cal = D.common_thresholds(st, sc)
    per: dict[str, list[str]] = {}
    for s in st:
        r = D.state_record(s, sc, D.thresholds_for(s, cal))
        per.setdefault(r["game"], []).extend(r[f"pivotal@{thr_name}"])
    return [[len(v) for v in D._clusters(a)] for a in per.values()]


def main() -> dict:
    out: dict = {"synthetic_response": True, "by_model": {}, "games_needed": {}}
    e_star = 0
    for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3"):
        for tn in ("natcal", "logodds0"):
            g = clusters(m, tn)
            flat = np.array([sum(x) for x in g])
            rows = []
            for d in DELTAS:
                for c in COUPLINGS:
                    cell = Cell(d, c.coupling, c.r)
                    rows.append({**simulate_power(flat, cell, sims=400, seed=7), "clustered": False})
                    rows.append(simulate_power_clustered(g, cell, sims=400, seed=7))
            out["by_model"].setdefault(m, {})[tn] = {
                "pivotal_total": int(flat.sum()), "pivotal_distinct": int(sum(len(x) for x in g)),
                "games_with_any": int((flat > 0).sum()), "rows": rows}
            if tn == "natcal":
                need = games_needed(g, Cell(0.114, "independent"))
                out["games_needed"][m] = need
                if need["needed"] is not None:
                    e_star = max(e_star, int(round(need["needed"]["distinct_expected"])))
                else:
                    e_star = max(e_star, int(round(need["rows"][-1]["distinct_expected"])) + 1)
    out["e_star_distinct"] = e_star
    return out


if __name__ == "__main__":
    res = main()
    Path("notes/research/natcons_power_decision.json").write_text(json.dumps(res, indent=1))
    print("E* distinct", res["e_star_distinct"])
    for m, v in res["by_model"].items():
        for tn, c in v.items():
            print(m, tn, c["pivotal_total"], c["pivotal_distinct"], c["games_with_any"], " ".join(
                f"d{x['delta']}/{x['coupling'][:3]}{x['r']}/{'cl' if x['clustered'] else 'in'}:{x['power']:.2f}" for x in c["rows"]))
    for m, n in res["games_needed"].items():
        print(m, n["needed"], [(x["games"], round(x["distinct_expected"]), x["power"]) for x in n["rows"]])
