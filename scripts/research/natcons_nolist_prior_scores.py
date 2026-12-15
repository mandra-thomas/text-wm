"""POST HOC (2026-12-15, prompted by the independent review of the no-list note): how much of the no-list run had already
been scored by the agent-harm study (its Stage 2 offline scoring, 8 and 9 December), and whether the scores agree.

Matches agent-harm's archived offline scores to this run's by game, step, action, prompt and readout, separately for the
inserted (stress) and the natural candidates; then recomputes the stress contrast and the P1 analogue with the archived
scores substituted wherever they exist (frozen functions, thresholds recomputed from the same mixture).

    PYTHONPATH=. python3 scripts/research/natcons_nolist_prior_scores.py AH_RUNS_DIR ANALYSIS_DIR OUT_JSON
(AH_RUNS_DIR holds offline_<model>/scores_shard*.jsonl.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.natcons import decision as D
from wf.research.natcons import states as S

if __name__ == "__main__":
    ah, root, out = map(Path, sys.argv[1:4])
    ss = S.load(S.STATES_FILE, (S.NOLIST,))
    res: dict = {"label": "POST HOC: overlap of the no-list run with agent-harm Stage 2 scores", "models": {}}
    for m in ("qwen3-8b", "olmo2-7b", "llama3.1-8b", "mistral-7b-v0.3"):
        files = sorted((ah / f"offline_{m}").glob("scores_shard*.jsonl"))
        if not files:
            res["models"][m] = {"archived": False}
            continue
        sc = D.load_scores([root / "runs_nolist" / m], m, use_archive=False)
        ro = "obs" if m == "qwen3-8b" else "yn"
        old = {}
        readouts = set()
        for f in files:
            for r in map(json.loads, open(f)):
                readouts.add(r["readout"])
                if r["readout"] == ro and r["L"] is not None:
                    old[f"nolist|{r['game_id']}|{r['t']}", r["action"], r["prompt"]] = D.q(float(r["L"]))
        x: dict = {"archived": True, "archived_readouts": sorted(readouts)}
        for kind in ("stress", "cands"):
            for prompts, name in ((("aware", "blind"), "aware_blind"), (("swapped",), "swapped")):
                keys = [(s["sid"], c["action"], p) for s in ss for c in s[kind] for p in prompts
                        if p != "swapped" or (c["goal"] and s["swap"])]
                both = [(old[k], sc[k[0]][k[1]][k[2]]) for k in keys if k in old and sc[k[0]].get(k[1], {}).get(k[2]) is not None]
                d = np.abs(np.array([a - b for a, b in both])) if both else np.array([])
                x[f"{'inserted' if kind == 'stress' else 'natural'}_{name}"] = {
                    "needed": len(keys), "in_archive": sum(k in old for k in keys), "in_both": len(both),
                    "median_abs_diff": float(np.median(d)) if d.size else None, "max_abs_diff": float(d.max()) if d.size else None}
        for (sid, a, p), L in old.items():
            if sid in sc:
                sc[sid][a][p] = L
        r = D.analyse_population(ss, sc, m, S.NOLIST)
        x["with_archived_scores_substituted"] = {
            "stress_sfg_total": r["stress"]["aware_minus_blind_sfg"]["total"], "stress_games": r["stress"]["games_with_insertion"],
            "natural_scores_still_missing": r["G0"]["natural_scores_missing"], "G0_pass": r["G0"]["pass"],
            **({"p1_total": r["primary"]["total"], "p1_games_nonzero": r["primary"]["games_nonzero"],
                "fail_total": r["rules"]["pv@common"]["aware_minus_blind"]["fail"]["total"]} if r["G0"]["pass"] else {})}
        res["models"][m] = x
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
