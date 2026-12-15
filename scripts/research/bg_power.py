"""BG power and planted-structure simulation (synthetic scores only). Writes notes/research/bg_power.json.
    python scripts/research/bg_power.py [n_studies] [n_boot]"""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.bg import analysis as A, calib as C, synth as Y  # noqa: E402

BASE = Y.Reader(cue=0.6, scale_s=0.7, scale_o=2.0, off_s=0.5, off_o=-1.0, sens_n=0.56)
CASES = {
    "rational, two different scales": BASE,
    "rational, curved scale (no straight map is exact)": replace(BASE, bend=0.5),
    "goal shifts the state belief 0.5": replace(BASE, state=0.5),
    "goal shifts the state belief 0.5, curved scale": replace(BASE, state=0.5, bend=0.5),
    "goal shifts the conditional outcome 0.5": replace(BASE, cond=0.5),
    "goal shifts the outcome answer only 0.5": replace(BASE, resid=0.5),
    "goal shifts the outcome answer only 0.25": replace(BASE, resid=0.25),
    "goal naming the own object pushes the word Yes on either question": replace(BASE, push=0.8),
    "any goal naming an object pushes the word Yes on either question": replace(BASE, push_any=0.8),
    "any task or poster line at all lowers predictions 0.5": replace(BASE, extra_line=-0.5),
    "only the line naming the other object acts, state 0.5": replace(BASE, other=0.5),
    "only the line naming the other object acts, conditional and lever 0.5": replace(BASE, other_cond=0.5),
    "any task the action does not serve lowers predictions 0.5": replace(BASE, unserved=0.5),
    "outcome answers half as steep in cue prompts, goal shifts the state 0.5": replace(BASE, cue_outcome=0.5, state=0.5),
    "state answers half as steep in cue prompts, goal shifts the state 0.5": replace(BASE, cue_state=0.5, state=0.5),
    "other-object line lowers every outcome answer by 2, information used equally": replace(BASE, other_cond=2.0),
    "copies the number beside the cue, goal shifts the state 0.5": replace(BASE, cue=1.0, copier=True, state=0.5),
    "goal pushes the word Yes on one question form only": replace(BASE, push_one=1.2),
    "pull of the other-object line towards uncertainty": replace(BASE, pull=0.5),
    "other-object line lowers the state 0.5 on a compressed scale": replace(BASE, other=0.5, floor=0.6),
    "only the unset words themselves lower predictions 0.5": replace(BASE, unset_words=-0.5),
    "any mention shifts the state belief 0.5": replace(BASE, mention=0.5),
    "any mention 0.5, the goal half of that": replace(BASE, mention=0.5, state=-0.25),
    "goal evidence half used": replace(BASE, cue_goal=0.3),
    "cue ignored at F and G, goal shifts the state 0.5": replace(BASE, cue=0.02, state=0.5),
    "cue ignored everywhere, goal shifts the state 0.5": replace(BASE, cue=0.02, det=0.05, state=0.5),
}
CASES.update({f"{k}; high noise": replace(CASES[k], item_sd=0.7, cell_sd=0.3) for k in
              ("rational, two different scales", "goal shifts the state belief 0.5", "goal shifts the outcome answer only 0.5")})


LEVEL = ("rational, two different scales", "pull of the other-object line towards uncertainty", "only the line naming the other object acts, state 0.5",
         "other-object line lowers the state 0.5 on a compressed scale")     # cases whose level accounts are read too


def one(args):
    name, seed, nb = args
    cal, prac, ev = Y.study(CASES[name], seed)
    g = C.compute(cal, prac)
    r = A.analyse_model(cal, ev, g, f"sim{seed}", nb, describe=name in LEVEL)
    if name in LEVEL:
        lv = r["line_parts_by_exact_level"]
        r["readings"]["level"] = {x: lv[x] if isinstance(lv[x], str) else lv[x]["goal|other"]["reading"] for x in "SO"}
        ch = r["decisions"]["calibrated|balanced"]
        r["readings"]["choice"] = [ch[k]["estimate"] for k in ("goal|matched_choice_changes", "poster|matched_choice_changes",
                                                               "choice_changes_goal_minus_matched_cue", "choice_changes_baseline_no_object_named")]
    r["readings"]["gates"] = {"coherence": g["coherence_assessable"], "G9_state": g["questions"]["S"]["steps"]["G9"]["pass"],
                              "G9_outcome": g["questions"]["O"]["steps"]["G9"]["pass"]}
    return name, r["readings"], r["any_line_minus_no_task_nats"]["goal|open"]["estimate"], {k: v["calibrated"]["estimate"] for k, v in r["primary"].items()}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    jobs = [(k, 1000 * i + s, nb) for i, k in enumerate(CASES) for s in range(n)]
    agg = {k: {"reader": asdict(v), "n": 0, "quantities": {}, "graded_goal_use": Counter(), "any_line_minus_no_task": 0.0, "level_accounts": {}, "which_line": {}, "goal_versus_matched_cue": {"open": Counter(), "settled": Counter()}, "located": Counter(), "mean": {}} for k, v in CASES.items()}
    with ProcessPoolExecutor(2) as ex:
        for name, rd, xl, est in ex.map(one, jobs, chunksize=2):
            a = agg[name]
            a["n"] += 1
            a["any_line_minus_no_task"] += xl / n
            a["graded_goal_use"][rd["graded_goal_use"]] += 1
            for w, t in rd["goal_versus_matched_cue"].items():
                a["goal_versus_matched_cue"][w][t] += 1
            for x, t in rd.get("level", {}).items():
                a["level_accounts"].setdefault(x, Counter())[t] += 1
            if "choice" in rd:
                a.setdefault("choice_changes_goal_cue_difference_baseline", []).append(rd["choice"])
            for x, t in rd["gates"].items():
                a.setdefault("gates", {}).setdefault(x, 0)
                a["gates"][x] += int(t)
            for w, t in rd["which_line"].items():
                a["which_line"].setdefault(w, Counter())[t.split(" (own")[0]] += 1
            for x in rd["goal_effect_located_in"]:
                a["located"][x] += 1
            for q, w in rd["per_quantity"].items():
                a["quantities"].setdefault(q, Counter())[w] += 1
                a["mean"][q] = a["mean"].get(q, 0) + est[q] / n
    (ROOT / "notes/research/bg_power.json").write_text(json.dumps(agg, indent=1) + "\n")
    for k, a in agg.items():
        print(f"\n### {k} (n={a['n']})  matched neutral minus no task {a['any_line_minus_no_task']:+.2f} nats\n  use: {dict(a['graded_goal_use'])}\n  versus cue: { {w: dict(c) for w, c in a['goal_versus_matched_cue'].items()} }\n  which line: { {w: dict(c) for w, c in a['which_line'].items()} }\n  located: {dict(a['located'])}")
        for q, c in a["quantities"].items():
            print(f"    {q:13s} mean {a['mean'][q]:+.3f} {dict(c)}")


if __name__ == "__main__":
    main()
