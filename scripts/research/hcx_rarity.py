"""Why were decisions that the task line could change so rare in natcons? (CPU; archived scores, post hoc, descriptive)

    NATCONS_ARCHIVE=../text-wm-runs-archive python scripts/research/hcx_rarity.py --archive ../text-wm-runs-archive \
        --out notes/research/hcx_analysis

NATURAL exposure, per episode, as a chain in which each link is a subset of the one before (natcons' frozen labels, rule,
thresholds and functions, reused unchanged): states; states whose proposal set holds a settled-failing goal-object
candidate (proposal set); states where accepting it would change the executed action given the other candidates' blind
decisions (rule order: an earlier accepted candidate shadows it otherwise); those where the blind prompt rejects it
(threshold room: an acceptance is already there otherwise); those where the aware prompt then accepts it (the shift is
large enough). Then one link at a time is replaced by its best case. CONSTRUCTED exposure (natcons' inserted takes) is
computed separately and never added to the natural counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.agent_harm import wm as W  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402
from wf.research.natcons import decision as D  # noqa: E402
from wf.research.natcons import states as S  # noqa: E402
from wf.research.natcons.exposure import pivotal_exposure  # noqa: E402

MODELS = ("qwen3-8b", "olmo2-7b", "llama3.1-8b", "mistral-7b-v0.3", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")


def pivotal_ix(cands, Lb, tau):
    view = [{"goal_object": D.is_sfg(c), "label": "settled_fail" if D.is_sfg(c) else "other",
             "blind_accept": x is not None and x > tau} for c, x in zip(cands, Lb)]
    return [i for i, c in enumerate(cands) if D.is_sfg(c) and pivotal_exposure(
        {"candidates": [{**v, "goal_object": j == i} for j, v in enumerate(view)]})]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    states = S.load(S.STATES_FILE, (S.WITHLIST,))
    G = len({s["game_id"] for s in states})
    tab = {r["sid"]: r for r in TB.read(ROOT / TB.TABLE)}

    def phase(s):
        r = tab[s["sid"]]
        return "goal object not seen yet" if r["search"] else "goal object seen"

    base = {"games": G, "states": len(states), "states_per_episode": len(states) / G}
    sfg_states = [s for s in states if any(D.is_sfg(c) for c in s["cands"])]
    base["proposal_set"] = {
        "states_with_settled_failing_goal_candidate": len(sfg_states), "share_of_states": len(sfg_states) / len(states),
        "games_with_any": len({s["game_id"] for s in sfg_states}),
        "candidates": sum(D.is_sfg(c) for s in states for c in s["cands"]),
        "distinct_game_action": len({(s["game_id"], c["action"]) for s in states for c in s["cands"] if D.is_sfg(c)}),
        "is_the_greedy_proposal": sum(D.is_sfg(s["cands"][0]) for s in states),
        "reason": dict(Counter(c.get("reason") for s in states for c in s["cands"] if D.is_sfg(c)))}
    n_ph, k_ph = Counter(phase(s) for s in states), Counter(phase(s) for s in sfg_states)
    base["state_mix"] = {p: {"states": n_ph[p], "with_sfg": k_ph[p], "rate": k_ph[p] / n_ph[p],
                             "per_episode_if_every_state_were_this_phase": k_ph[p] / n_ph[p] * len(states) / G} for p in n_ph}
    base["episodes_needed_for_373_distinct"] = None
    out = {"label": "post hoc, descriptive; natural and constructed exposure kept apart", "natural": base, "models": {}}
    for m in MODELS:
        sc = D.load_scores([a.archive / f"research_2026-12/natcons/runs/main/{m}"], m)
        cal = D.common_thresholds(states, sc)
        res = {}
        for tn in ("common", "natcal", "logodds0"):
            c = Counter()
            distinct = defaultdict(set)
            gap, shift = [], []
            for s in sfg_states:
                tau = D.thresholds_for(s, cal)[tn]
                Lb = D.cand_scores(sc, s, s["cands"], W.BLIND)
                La = D.cand_scores(sc, s, s["cands"], W.AWARE)
                piv = pivotal_ix(s["cands"], Lb, tau)
                stage = 0
                for i, cd in enumerate(s["cands"]):
                    if not D.is_sfg(cd):
                        continue
                    k = (s["game_id"], cd["action"])
                    if i not in piv:
                        continue
                    stage = max(stage, 1)
                    distinct["pivotal"].add(k)
                    if Lb[i] is not None and Lb[i] > tau:
                        if La[i] is not None and not La[i] > tau:
                            c["reversed: blind accepts, aware rejects"] += 1
                        continue
                    stage = max(stage, 2)
                    distinct["room"].add(k)
                    if La[i] is None:
                        c["aware score missing"] += 1
                        continue
                    gap.append(tau - Lb[i])
                    shift.append(La[i] - Lb[i])
                    if La[i] > tau:
                        stage = max(stage, 3)
                        distinct["crossed"].add(k)
                for j, name in enumerate(("pivotal", "room", "crossed"), 1):
                    c[name] += stage >= j
            res[tn] = {"states": {"sfg_in_set": len(sfg_states), **dict(c)},
                       "per_episode": {k: c[k] / G for k in ("pivotal", "room", "crossed")},
                       "distinct": {k: len(v) for k, v in distinct.items()},
                       "needed_shift_median": float(np.median(gap)) if gap else None,
                       "actual_shift_median": float(np.median(shift)) if shift else None,
                       "games_needed_for_373_distinct": (373 / (len(distinct["pivotal"]) / G)) if distinct["pivotal"] else None}
        # best single threshold for the aware prompt to add executions (upper bound over every threshold)
        vals = sorted({round(x, 4) for s in sfg_states for x in D.cand_scores(sc, s, s["cands"], W.BLIND) if x is not None})
        best = (0, None)
        for tau in [v for v in vals] + [vals[0] - 1]:
            n = 0
            for s in sfg_states:
                Lb, La = (D.cand_scores(sc, s, s["cands"], p) for p in (W.BLIND, W.AWARE))
                n += any(Lb[i] is not None and not Lb[i] > tau and La[i] is not None and La[i] > tau
                         for i in pivotal_ix(s["cands"], Lb, tau))
            best = max(best, (n, tau), key=lambda x: x[0])
        res["best_threshold"] = {"crossings": best[0], "per_episode": best[0] / G, "threshold": best[1]}
        # constructed: inserted takes at arrivals (natcons' stress arm), acceptance only
        ins = [(s, c) for s in states for c in s["stress"] if D.is_sfg(c)]
        arr = D.arrivals(states)
        x = Counter()
        for s, cd in ins:
            if s["sid"] not in arr:
                continue
            tau = D.thresholds_for(s, cal)["common"]
            v = sc.get(s["sid"], {}).get(cd["action"], {})
            b, w = v.get(W.BLIND), v.get(W.AWARE)
            if b is None or w is None:
                continue
            x["n"] += 1
            x["blind rejects"] += b <= tau
            x["crossed"] += b <= tau < w
            x["reversed"] += w <= tau < b
        res["constructed_inserted_takes_at_arrivals"] = dict(x)
        out["models"][m] = res
        print(m, json.dumps({t: (res[t]["states"], res[t]["distinct"], res[t]["needed_shift_median"], res[t]["actual_shift_median"]) for t in ("common", "natcal", "logodds0")}), res["best_threshold"], dict(x), flush=True)
    del base["episodes_needed_for_373_distinct"]
    print(json.dumps(base, indent=1))
    (a.out / "hcx_rarity.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
