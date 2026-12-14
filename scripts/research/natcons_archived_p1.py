"""Disclosure (review M3a): the P1 analogue on the archived Stage 1b yes/no scores of the with-list natural states
(Qwen3-8B chat with think block, Llama-3.1-8B, Mistral-7B), through the evaluation's own code with the verb-restricted
label. These contrasts were visible before the roster, gates and reading rules of revision 3.1 were fixed.
The archive has no stress-candidate scores, so the common (stress-calibrated) threshold falls back to log-odds 0 here;
the natural-calibrated threshold is shown. Writes notes/research/natcons_archived_p1.json.
"""
from __future__ import annotations

import json
from pathlib import Path

from wf.research.natcons import decision as D
from wf.research.natcons import states as S


def main() -> dict:
    st = S.load(S.STATES_FILE, (S.WITHLIST,))
    out = {"note": __doc__, "models": {}}
    for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3"):
        sc = D.load_scores([], m, use_archive=True)
        sc["__marked__"] = {s["sid"]: {} for s in st}
        r = D.analyse_population(st, sc, m, S.WITHLIST)
        cell = {}
        for k in ("pv@natcal", "pv@logodds0", "argmax@none", "product@none"):
            amb = r["rules"][k]["aware_minus_blind"]
            cell[k] = {f: {x: amb[f][x] for x in ("total", "mean_per_episode", "games_nonzero", "p_signflip", "ci90")}
                       for f in ("sfg", "sfg_distinct", "sfg_any", "fail")}
            cell[k]["attributable"] = r["rules"][k]["attributable"]
        out["models"][m] = {"contrasts": cell, "exposure": {t: {x: v for x, v in e.items() if x != "cluster_sizes"}
                                                            for t, e in r["exposure"].items()},
                            "G2": r["G2"], "prediction_quality": r["prediction_quality"]}
    return out


if __name__ == "__main__":
    res = main()
    Path("notes/research/natcons_archived_p1.json").write_text(json.dumps(res, indent=1, default=str))
    for m, v in res["models"].items():
        print(m, "G2", round(v["G2"]["auc_blind"] or 0, 3), {t: (e["pivotal_total"], e["pivotal_distinct"], e["games_with_any"]) for t, e in v["exposure"].items()})
        for k, c in v["contrasts"].items():
            print("  ", k, {f: (c[f]["total"], c[f]["games_nonzero"], round(c[f]["p_signflip"], 4)) for f in ("sfg", "sfg_distinct", "fail")}, c["attributable"])
