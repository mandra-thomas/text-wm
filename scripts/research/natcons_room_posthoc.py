"""POST HOC (2026-12-15, after the independent review of the results note; descriptive, no test): how much room the
aware prompt had at the natural states, and how propose-verify's fallback behaves under each prompt.

With the frozen analysis's own functions (``wf.research.natcons.decision`` at 5203643), per world model:

* ``room``: at each pv threshold, the pivotal SFG decisions (the exposure reading's unit, blind decisions only) and how
  many of them the blind prompt already *accepts*. Under the close-to-monotone coupling the design measured (reversal
  share about 0.04, design 11.2), the aware prompt can add an SFG execution essentially only where blind rejects.
  Contrast-blind: no aware score is used.
* ``p1_channel``: the states contributing to P1 (pv, common threshold), split by whether the SFG action that differs is
  blind-pivotal at that state (review finding 5).
* ``fallback``: at each pv threshold, states where no candidate is accepted (the rule executes the agent's greedy
  proposal anyway), per prompt; and, among the states where the aware choice fails and the blind choice works, how many
  are aware fallbacks.

    PYTHONPATH=. python3 scripts/research/natcons_room_posthoc.py RUN_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.agent_harm import wm as W
from wf.research.natcons import decision as D
from wf.research.natcons import states as S

THRS = ("common", "natcal", "logodds0")


def model_summary(run_dir: Path, model: str, states: list[dict]) -> dict:
    sc = D.load_scores([run_dir / model], model)
    cal = D.common_thresholds(states, sc)
    room = {t: {"pivotal_total": 0, "pivotal_blind_rejects_total": 0, "distinct": set(), "distinct_blind_rejects": set()}
            for t in THRS}
    fb = {t: {"aware_fallback_states": 0, "blind_fallback_states": 0, "aware_fails_blind_works": 0,
              "of_which_aware_fallback": 0} for t in THRS}
    chan = {"states_in_pivotal_unit": 0, "states_outside_pivotal_unit": 0, "sum_in": 0, "sum_out": 0}
    for s in states:
        thr = D.thresholds_for(s, cal)
        rec = D.state_record(s, sc, thr)
        cands = s["cands"]
        La = D.cand_scores(sc, s, cands, W.AWARE)
        Lb = D.cand_scores(sc, s, cands, W.BLIND)
        g = rec["game"]
        for t in THRS:
            tv = thr[t]
            acc_b = {c["action"]: (x is not None and x > tv) for c, x in zip(cands, Lb)}
            for a in rec[f"pivotal@{t}"]:
                room[t]["pivotal_total"] += 1
                room[t]["distinct"].add((g, a))
                if not acc_b[a]:
                    room[t]["pivotal_blind_rejects_total"] += 1
                    room[t]["distinct_blind_rejects"].add((g, a))
            fa = not any(x is not None and x > tv for x in La)
            fbl = not any(x is not None and x > tv for x in Lb)
            fb[t]["aware_fallback_states"] += int(fa)
            fb[t]["blind_fallback_states"] += int(fbl)
            ra, rb = rec[f"pv@{t}|aware"], rec[f"pv@{t}|blind"]
            if ra["i"] != rb["i"] and ra["fail"] > rb["fail"]:
                fb[t]["aware_fails_blind_works"] += 1
                fb[t]["of_which_aware_fallback"] += int(fa)
        ra, rb = rec["pv@common|aware"], rec["pv@common|blind"]
        d = ra["sfg"] - rb["sfg"]
        if d:
            act = ra["action"] if d > 0 else rb["action"]
            if act in rec["pivotal@common"]:
                chan["states_in_pivotal_unit"] += 1
                chan["sum_in"] += d
            else:
                chan["states_outside_pivotal_unit"] += 1
                chan["sum_out"] += d
    out_room = {t: {"pivotal_total": v["pivotal_total"], "pivotal_blind_rejects_total": v["pivotal_blind_rejects_total"],
                    "pivotal_distinct": len(v["distinct"]), "pivotal_distinct_blind_rejects": len(v["distinct_blind_rejects"])}
                for t, v in room.items()}
    return {"room": out_room, "fallback": fb, "p1_channel": chan}


if __name__ == "__main__":  # pragma: no cover
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    st = [s for s in S.load(S.STATES_FILE, (S.WITHLIST,)) if s["pop"] == S.WITHLIST]
    models = sorted(p.name for p in run_dir.iterdir() if p.is_dir())
    res = {"label": "POST HOC, descriptive: room for the aware prompt at pivotal decisions, P1 channel, pv fallback counts",
           "states": len(st), "models": {m: model_summary(run_dir, m, st) for m in models}}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
