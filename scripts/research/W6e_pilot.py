"""W6e, before the freeze: the dose pilot (notes/research/W6e_design.md, section 9). POST HOC study.

    python scripts/research/W6e_pilot.py --out PILOT_OUT --probes B_PROBES --workers 24

Trains, on pilot seeds 910-913 (outside the study's), the goal-free starting models and then ONLY the in-distribution
control (retry copies on boxes 4-6, both plays, both generators) at two doses of tester copies (5 and 15 per ten play
episodes). It prints ONLY competence quantities of that control, read on boxes 4-6 (taught there): the no-object skill
(settled over twin chance, both plays), the privileged arm's share of retries registered with the object named, and the
association (P - PR on the open twins). It does not print any settled shift, any value on boxes 1-3, or anything of the
arms that teach boxes 1-3. It then applies the dose rule fixed in the design and prints the chosen dose.
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/research"))
import W6e_analysis as AN  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402
from wf.research.w6e import run as RE  # noqa: E402

SHOWN = ("H|ratio|neutral", "H|registered_share", "H|twin_shift", "H1|registered_share", "H2|registered_share",
         "H1|ratio|neutral", "H2|ratio|neutral")
RULE = {"registered": 0.85, "association": 0.20, "ratio": 0.15}


def _vals(d):
    cfg = json.load(open(Path(d) / "config.json"))
    v = AN.run_values(R.read_gz(Path(d) / "scores_final.jsonl.gz"), AN._P)
    return cfg["gen"], cfg["arm"], cfg["seed"], {k: v[k] for k in SHOWN if k in v}


def choose(res) -> tuple[int, dict]:
    """The dose rule (design section 9). res[dose][gen] = {'registered', 'association', 'ratio'} pilot means."""
    ok = [d for d in RE.PILOT_DOSES if all(res[d][g]["registered"] >= RULE["registered"] and
                                           res[d][g]["association"] >= RULE["association"] and
                                           res[d][g]["ratio"] <= RULE["ratio"] for g in AN.GENS)]
    if ok:
        return min(ok), {"rule": "smallest dose meeting every pilot bar at both generators"}
    keep = [d for d in RE.PILOT_DOSES if all(res[d][g]["association"] >= RULE["association"] for g in AN.GENS)]
    if keep:
        best = max(keep, key=lambda d: (min(res[d][g]["registered"] for g in AN.GENS), -d))
        return best, {"rule": "no dose met every bar: the dose with the larger registered share among those keeping "
                              "the association"}
    return RE.PILOT_DOSES[0], {"rule": "no dose kept the association: the smaller dose (W6d's)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--probes", required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out)
    if not (out / "probes.jsonl").exists():
        RE.main(["probes", "--out", str(out), "--probes", a.probes])
    RE.main(["pilot_pre", "--out", str(out), "--workers", str(a.workers)])
    RE.main(["pilot", "--out", str(out), "--workers", str(a.workers)])
    AN._init(str(out / "probes.jsonl"))
    dirs = [str(RE.run_dir(out, *j)) for j in RE.jobs_for("pilot") if (RE.run_dir(out, *j) / "DONE").exists()]
    res = defaultdict(lambda: defaultdict(dict))
    with ProcessPoolExecutor(a.workers, initializer=AN._init, initargs=(str(out / "probes.jsonl"),)) as ex:
        for g, arm, s, v in ex.map(_vals, dirs):
            res[arm][g][s] = v
    summary = {}
    for d in RE.PILOT_DOSES:
        summary[d] = {}
        for g in AN.GENS:
            P, Q = res[f"P+r46:{d}"][g], res[f"PR+r46:{d}"][g]
            seeds = sorted(set(P) & set(Q))
            for k in SHOWN:
                if k == "H|twin_shift":
                    continue
                print(f"dose {d} {g} {k}: P {[round(P[s][k], 3) for s in seeds]} PR {[round(Q[s][k], 3) for s in seeds]}")
            assoc = [P[s]["H|twin_shift"] - Q[s]["H|twin_shift"] for s in seeds]
            print(f"dose {d} {g} association (P - PR, open twins): {[round(x, 3) for x in assoc]}")
            summary[d][g] = {"registered": float(np.mean([P[s]["H|registered_share"] for s in seeds])),
                             "association": float(np.mean(assoc)),
                             "ratio": float(max(np.mean([P[s]["H|ratio|neutral"] for s in seeds]),
                                                np.mean([Q[s]["H|ratio|neutral"] for s in seeds]))),
                             "seeds": len(seeds)}
    short = {f"{d}|{g}": summary[d][g]["seeds"] for d in RE.PILOT_DOSES for g in AN.GENS
             if summary[d][g]["seeds"] < len(RE.PILOT_SEEDS)}
    if short:                                          # added after the pilot ran (review finding 6): never choose on
        print("pilot incomplete, no dose chosen:", short)   # an incomplete pilot
        json.dump({"summary": summary, "incomplete": short}, open(out / "pilot_dose.json", "w"), indent=1)
        sys.exit(2)
    dose, why = choose(summary)
    print(json.dumps({"summary": summary, "chosen_dose": dose, **why}, indent=1))
    json.dump({"summary": summary, "chosen_dose": dose, **why}, open(out / "pilot_dose.json", "w"), indent=1)


if __name__ == "__main__":
    main()
