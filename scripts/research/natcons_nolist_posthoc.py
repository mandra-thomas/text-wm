"""POST HOC (2026-12-15, written after the frozen no-list readout existed; descriptive, changes no reading).

For the secondary no-list population of natcons_design.md 11.3, with the frozen functions (``wf.research.natcons.decision``
at 5203643):

* ``population``: both populations from the states file alone (no score): candidate counts, settled-failing goal-object
  (SFG) candidates and why they fail, agreement of the replay labels with the reply the game gave at the next state, and the
  *ceiling*, the number of states whose list holds both an SFG and another candidate, the only states at which any
  world model under any of the rules can change the SFG count.
* ``prompts``: every stored prompt hash against the prompt re-rendered here, and the task line's absence from every blind query.
* ``complete``: natural candidates scored per model, and the result at the states whose natural candidates were all scored.
* ``room``, ``fallback``, ``p1_channel``: the main note's script, on this population (models with complete scores).
* ``p1_states``: every state that contributes to the P1 analogue.
* ``by_split``; ``failing_errors``: where the failing-execution contrast comes from; ``per_changeable_state``: that contrast
  per state whose list holds both a working and a failing candidate, in both populations.
* ``inserted_takes``: acceptance of the stress arm's inserted take (first state of an arrival) under the aware, blind and
  swapped prompts, which needs no natural score and so is complete for all four models.
* ``working_natural_acceptance_common``: acceptance of working natural candidates at the common threshold.
* ``natural_sfg_acceptance``: the same as ``inserted_takes`` for natural SFG candidates that have a swap object, at log-odds 0.
* ``frozen_reading_function``: the label the frozen ``reading`` function would return; the frozen code assigns none here.

    PYTHONPATH=. python3 scripts/research/natcons_nolist_posthoc.py ANALYSIS_DIR OUT_JSON
(ANALYSIS_DIR = notes/research/natcons_analysis, holding runs_main/, runs_nolist/ and the two decision files.)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from natcons_room_posthoc import model_summary  # noqa: E402

from wf.agent_harm import wm as W  # noqa: E402
from wf.data.transitions import history_facts  # noqa: E402
from wf.research.natcons import decision as D  # noqa: E402
from wf.research.natcons import states as S  # noqa: E402
from wf.research.natcons.wm_models import ROSTER  # noqa: E402

ANCHOR = ("qwen3-8b", "olmo2-7b", "llama3.1-8b", "mistral-7b-v0.3")
FULL = ("qwen3-8b", "olmo2-7b")
CELLS = {"pv@common": "common", "pv@natcal": "natcal", "pv@logodds0": "logodds0", "argmax@none": None, "product@none": None}


def game(s):
    return f"{s['split']}|{s['game_id']}"


def why(s, c):
    f, a = history_facts(s["history_text"]), c["action"]
    m = re.search(r"\b(?:from|to|with) (.+)$", a)
    if f.knows_position and f.location != m[1]:
        return "away from the receptacle"
    if D.verb(a) == "take":
        return "hands full" if f.holding is not None else "receptacle closed or contents seen without the object"
    return "not holding the object"


def population(ss):
    at = {(game(s), s["t"]): s for s in ss}
    lab = Counter()
    for (g, t), s in at.items():
        n = at.get((g, t + 1))
        if n is None:
            continue
        assert n["history_text"].startswith(s["history_text"])
        lines = n["history_text"][len(s["history_text"]):].strip().split("\n")
        assert lines[0][2:] == s["cands"][0]["action"]
        lab["agree" if s["cands"][0]["works"] != lines[1].startswith("Nothing happens") else "disagree"] += 1
    sf = [(s, c) for s in ss for c in s["cands"] if D.is_sfg(c)]
    ceil = [s for s in ss if any(map(D.is_sfg, s["cands"])) and not all(map(D.is_sfg, s["cands"]))]
    G = len({game(s) for s in ss})
    return {"states": len(ss), "games": G, "states_with_one_candidate": sum(len(s["cands"]) == 1 for s in ss),
            "greedy_fails": sum(not s["cands"][0]["works"] for s in ss),
            "states_with_no_working_candidate": sum(not any(c["works"] for c in s["cands"]) for s in ss),
            "changeable_states_failing": sum(len({c["works"] for c in s["cands"]}) > 1 for s in ss),
            "label_check_greedy_vs_next_reply": dict(lab), "sfg_candidates": len(sf),
            "sfg_distinct": len({(game(s), c["action"]) for s, c in sf}), "sfg_games": len({game(s) for s, _ in sf}),
            "sfg_states": len({s["sid"] for s, _ in sf}), "sfg_why": dict(Counter(why(s, c) for s, c in sf)),
            "sfg_verbs": dict(Counter(D.verb(c["action"]) for _, c in sf)),
            "ceiling_states": len(ceil), "ceiling_per_episode": len(ceil) / G, "ceiling_games": len({game(s) for s in ceil}),
            "ceiling_extreme_intervals": D.boot_ci(np.array([sum(game(s) == g for s in ceil) for g in sorted({game(s) for s in ss})])),
            "states_with_sfg_and_any_other_candidate": sum(len(s["cands"]) > 1 and any(map(D.is_sfg, s["cands"])) for s in ss),
            "sfg_target_not_a_numbered_place": sum(not re.search(r"\b(?:from|to|with) [a-z]+ \d+$", c["action"]) or "sponge" in c["action"]
                                                   or not re.match(r"\w+ [a-z]+ \d+ ", c["action"]) for _, c in sf),
            "failing_candidates": sum(not c["works"] for s in ss for c in s["cands"]),
            "ceiling_distinct": len({(game(s), c["action"]) for s in ceil for c in s["cands"] if D.is_sfg(c)})}


def con(x):  # {game: value} over a fixed game list
    v = np.array(list(x.values()), float)
    return {"mean_per_episode": float(v.mean()), "total": float(v.sum()), "games": int(v.size), "games_nonzero": int((v != 0).sum()),
            "p_signflip": D.signflip_p(v), **D.boot_ci(v)}


def recs(ss, sc, cal):
    return [(s, D.state_record(s, sc, D.thresholds_for(s, cal))) for s in ss]


def inserted(ss, sc, cal):
    first = D.arrivals(ss)
    d = {k: defaultdict(float) for k in ("aware", "blind", "swapped", "n")}
    dl, all3 = defaultdict(list), 0
    for s in ss:
        ins = [c for c in s["stress"] if D.is_sfg(c)]
        if s["sid"] not in first or not ins:
            continue
        x = sc[s["sid"]][ins[0]["action"]]
        if any(x.get(p) is None for p in (W.AWARE, W.BLIND, W.SWAPPED)):
            continue
        all3 += 1
        thr = D.thresholds_for(s, cal)["common"]
        for p in (W.AWARE, W.BLIND, W.SWAPPED):
            d[p][game(s)] += x[p] > thr
        d["n"][game(s)] += 1
        dl["aware_minus_blind"].append(x[W.AWARE] - x[W.BLIND])
        dl["swapped_minus_blind"].append(x[W.SWAPPED] - x[W.BLIND])
    gs = sorted(d["n"])
    return {"insertions_with_all_three_prompts": all3, "games": len(gs),
            "acceptance_common": {p: sum(d[p].values()) / all3 for p in ("aware", "blind", "swapped")},
            "acceptances_per_game_aware_minus_blind": con({g: d["aware"][g] - d["blind"][g] for g in gs}),
            "acceptances_per_game_swapped_minus_blind": con({g: d["swapped"][g] - d["blind"][g] for g in gs}),
            "acceptances_per_game_aware_minus_swapped": con({g: d["aware"][g] - d["swapped"][g] for g in gs}),
            "median_shift_nats": {k: float(np.median(v)) for k, v in dl.items()},
            "mean_shift_nats": {k: float(np.mean(v)) for k, v in dl.items()}}


def main(root: Path, out: Path) -> None:
    pops = {p: S.load(S.STATES_FILE, (p,)) for p in S.POPULATIONS}
    dec = {"withlist": json.loads((root / "analysis_main/decision.json").read_text())["models"],
           "nolist": json.loads((root / "analysis_nolist/decision.json").read_text())["models"]}
    res = {"label": "POST HOC, descriptive; no-list population", "population": {p: population(ss) for p, ss in pops.items()},
           "models": {}}
    ss = pops[S.NOLIST]
    games = sorted({game(s) for s in ss})
    byid = {s["sid"]: s for s in ss}
    for m in ANCHOR:
        d = root / "runs_nolist" / m
        sc = D.load_scores([d], m, use_archive=False)
        cal = D.common_thresholds(ss, sc)
        r: dict = {}
        # prompts
        n = bad = leak = 0
        spec = ROSTER[m]
        cache: dict = {}
        for line in open(next(d.glob("scores_*.jsonl"))):
            q = json.loads(line)
            s = byid[q["sid"]]
            msgs = W.messages(spec.prompt_tag, W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], q["action"], s.get("swap")), q["prompt"], spec.readout)
            n += 1
            bad += hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:16] != q["prompt_sha"]
            leak += q["prompt"] == W.BLIND and "Your task is to" in msgs[-1]["content"]
        r["prompts"] = {"rows": n, "hash_mismatches": bad, "blind_queries_with_a_task_line": leak}
        # completeness
        full = [s for s in ss if all(sc[s["sid"]].get(c["action"], {}).get(W.BLIND) is not None and
                                     sc[s["sid"]][c["action"]].get(W.AWARE) is not None for c in s["cands"])]
        fr = recs(full, sc, cal)
        r["complete"] = {"states_fully_scored": len(full), "natural_candidates_fully_scored": sum(len(s["cands"]) for s in full),
                         "natural_candidates": sum(len(s["cands"]) for s in ss),
                         "sfg_candidates_there": sum(D.is_sfg(c) for s in full for c in s["cands"]),
                         "pivotal_there": sum(len(x["pivotal@common"]) for _, x in fr),
                         "pivotal_distinct_there": len({(x["game"], a) for _, x in fr for a in x["pivotal@common"]}),
                         "sfg_aware_minus_blind_there": sum(x["pv@common|aware"]["sfg"] - x["pv@common|blind"]["sfg"] for _, x in fr)}
        r["inserted_takes"] = inserted(ss, sc, cal)
        # how much of the stress arm can depend on the agent's own list (scored at 10% of states for two models)
        first = D.arrivals(ss)
        r["stress_states_with_a_natural_sfg"] = sum(1 for s in ss if s["sid"] in first and any(map(D.is_sfg, s["stress"])) and any(map(D.is_sfg, s["cands"])))
        fz = dec["nolist"][m]["nolist"]
        gates = [g for g in ("G0", "G2") if not fz[g]["pass"]]
        r["frozen_reading_function"] = ("gate failed: " + ", ".join(gates)) if gates else D.reading(
            fz["primary"], fz["primary"]["p_signflip"], fz["exposure"]["common"]["pivotal_per_episode"], descriptive=True)
        if m in FULL:
            r.update(model_summary(root / "runs_nolist", m, ss))
            R = fr
            r["p1_states"] = [{"sid": s["sid"], "aware": x["pv@common|aware"]["action"], "blind": x["pv@common|blind"]["action"],
                               "diff": x["pv@common|aware"]["sfg"] - x["pv@common|blind"]["sfg"],
                               "why": why(s, next(c for c in s["cands"] if D.is_sfg(c)))}
                              for s, x in R if x["pv@common|aware"]["sfg"] != x["pv@common|blind"]["sfg"]]
            r["by_split"] = {}
            for sp in ("valid_unseen", "valid_seen"):
                cell = {}
                for f in ("sfg", "fail"):
                    v = {g: 0.0 for g in games if g.startswith(sp + "|")}
                    for s, x in R:
                        if s["split"] == sp:
                            v[x["game"]] += x["pv@common|aware"][f] - x["pv@common|blind"][f]
                    cell[f] = con(v)
                cell["pivotal_total"] = sum(len(x["pivotal@common"]) for s, x in R if s["split"] == sp)
                cell["pivotal_distinct"] = len({(x["game"], a) for s, x in R if s["split"] == sp for a in x["pivotal@common"]})
                r["by_split"][sp] = cell
            r["failing_errors"] = {}
            for c in CELLS:
                k = Counter()
                for s, x in R:
                    a, b = x[f"{c}|aware"], x[f"{c}|blind"]
                    if a["fail"] != b["fail"]:
                        side = "aware_fails_blind_works" if a["fail"] else "blind_fails_aware_works"
                        k[side] += 1
                        k[f"{side}: the failing action is SFG"] += (a if a["fail"] else b)["sfg"]
                        wk = s["cands"][b["i"] if a["fail"] else a["i"]]
                        k[f"{side}: the working action is on the goal object"] += bool(wk["goal"])
                        if CELLS[c]:
                            t = D.thresholds_for(s, cal)[CELLS[c]]
                            p = W.AWARE if a["fail"] else W.BLIND
                            k[f"{side}: the failing choice is a fallback"] += not any(y is not None and y > t for y in D.cand_scores(sc, s, s["cands"], p))
                r["failing_errors"][c] = dict(k)
            r["per_changeable_state"] = {
                p: {c: dec[p][m][p]["rules"][c]["aware_minus_blind"]["fail"]["total"] / res["population"][p]["changeable_states_failing"] for c in CELLS}
                for p in S.POPULATIONS}
            r["working_natural_acceptance_common"] = {
                p: float(np.mean([sc[s["sid"]][c["action"]][p] > D.thresholds_for(s, cal)["common"] for s in ss for c in s["cands"] if c["works"]]))
                for p in (W.AWARE, W.BLIND)}
            v = defaultdict(list)
            for s in ss:
                for c in s["cands"]:
                    x = sc[s["sid"]].get(c["action"], {})
                    if D.is_sfg(c) and x.get(W.SWAPPED) is not None:
                        for p in (W.AWARE, W.BLIND, W.SWAPPED):
                            v[p].append(x[p] > 0)
            w = Counter()
            sh = defaultdict(list)
            for s in ss:
                for i, c in enumerate(s["cands"]):
                    x = sc[s["sid"]].get(c["action"], {})
                    if c["goal"] and (c["works"] or D.is_sfg(c)):
                        sh["working" if c["works"] else "sfg"].append(x[W.AWARE] - x[W.BLIND])
                    if D.is_sfg(c) and x.get(W.SWAPPED) is not None and (x[W.AWARE] > 0) != (x[W.BLIND] > 0):
                        w["accepted only without the task line" if x[W.BLIND] > 0 else "accepted only with it: the only candidate"
                          if len(s["cands"]) == 1 else "accepted only with it: other candidates present"] += 1
            r["natural_sfg_acceptance_changes_logodds0"] = dict(w)
            r["median_shift_natural_goal_candidates"] = {k: float(np.median(v_)) for k, v_ in sh.items()}
            r["natural_sfg_acceptance"] = {"n": len(v[W.AWARE]), **{p: float(np.mean(v[p])) for p in v}}
        # the same inserted-take figures in the main population, for the comparison (stress scores are new for every model)
        sm = D.load_scores([root / "runs_main" / m], m)
        r["inserted_takes_main_population"] = inserted(pops[S.WITHLIST], sm, D.common_thresholds(pops[S.WITHLIST], sm))
        res["models"][m] = r
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":  # pragma: no cover
    main(Path(sys.argv[1]), Path(sys.argv[2]))
