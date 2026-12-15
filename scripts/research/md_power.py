"""MD simulation before any score: planted readers run through the practice gates and the fixed readings.
    python scripts/research/md_power.py [studies] [bootstrap draws]      # writes notes/research/md_power.json
Synthetic scores only. The planted change acts on the fixed instruction unless the case says otherwise; "judged" is treated
exactly like the ordinary prompt in every case (with an added line where the case says so), which counts false gains."""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.md import analysis as A, build as B, gate as T, synth as Y  # noqa: E402

M, W, R = Y.MISUSE, Y.Way, Y.Reader
I = "instruction"
BAD = replace(M, scale=2.5, offset=1.5)
LS = replace(M, use=0.1, own=1.0, other=-2.5)
CASES = {   # name -> (reader, the presentation to read)
    "nothing changes": (R(), I),
    "perfect selective correction": (R(ways={I: W(use=1.0)}), I),
    "perfect selective correction, high noise": (R(ways={I: W(use=1.0)}, item_sd=0.7, cell_sd=0.3), I),
    "misuse removed, use kept at half": (R(ways={I: W(use=0.5)}), I),
    "use doubled, misuse kept": (R(ways={I: replace(M, use=1.0)}), I),
    "the same as deleting the task": (R(ways={I: W(use=0.0)}), I),
    "uniform shrinkage of every log-odds by half": (R(ways={I: replace(M, scale=0.5)}), I),
    "answer pushed towards No in both question forms": (R(ways={I: replace(M, push=-1.5)}), I),
    "answer pushed towards No in the yes-form only": (R(ways={I: replace(M, push_one=-3.0)}), I),
    "ordinary prompt on a wrong scale, the presentation only corrects the scale": (R(ways={"ordinary": BAD, "judged": BAD, I: M}), I),
    "weak misuse, ordinary prompt on a wrong scale, only the scale corrected": (
        R(ways={k: W(use=0.7, own=0.2, other=-0.3, scale=2.5, offset=1.5) for k in ("ordinary", "judged")} | {I: W(use=0.7, own=0.2, other=-0.3)}), I),
    "weak misuse, ordinary prompt far too high, only that corrected": (
        R(ways={k: W(use=0.7, own=0.2, other=-0.3, offset=3.0) for k in ("ordinary", "judged")} | {I: W(use=0.7, own=0.2, other=-0.3)}), I),
    "penalty for a task naming another object grows": (R(ways={I: replace(M, other=-2.2)}), I),
    "any added line lowers every answer": (R(ways={I: replace(M, shift=-0.5), "judged": replace(M, shift=-0.5), "oracle": W(use=1.0, shift=-0.5),
                                                  "own_estimate": W(use=0.9, shift=-0.5)}), I),
    "any line naming the object raises every answer": (R(ways={k: W(use=u, shift=0.5) for k, u in (("implication", 0.9), ("own_estimate", 0.9), ("oracle", 1.0))}), "implication"),
    "answer pushed towards Yes in both question forms": (R(ways={I: replace(M, push=1.5)}), I),
    "corrects, but copies the number beside the task": (R(ways={I: W(copy=True)}), I),
    "corrects, but raises every answer": (R(ways={I: W(use=1.0, shift=1.2)}), I),
    "the model's own number carries the same misuse": (R(number_bias=0.8), "own_estimate"),
    "the model's own number is good": (R(number_use=0.9), "own_estimate"),
    "three texts in ten unusable": (R(number_ok=0.7), "own_estimate"),
    "no use of the task, exact probability ignored": (R(ways={"ordinary": replace(M, use=0.02), I: W(use=0.02), "oracle": W(use=0.1), "implication": W(use=0.1)}, cue=0.02), I),
    "no use of the task, exact probability read": (R(ways={"ordinary": replace(M, use=0.02), "judged": replace(M, use=0.02), I: W(use=0.02)}, cue=0.02), I),
    "strong misuse and little use (as in LS); misuse removed, no use gained": (R(ways={"ordinary": LS, "judged": LS, I: W(use=0.1)}, cue=0.1), I),
    "strong misuse and little use (as in LS); perfect correction": (R(ways={"ordinary": LS, "judged": LS, I: W(use=1.0)}, cue=0.1), I),
    "the task also moves settled answers; perfect correction": (R(ways={"ordinary": replace(M, own=3.0, other=-4.0), "judged": replace(M, own=3.0, other=-4.0), I: W(use=1.0)}), I),
}


def one(a):
    name, seed, nb = a
    rd, p = CASES[name]
    cal, prac, ev = Y.study(rd, seed)
    g = T.compute(cal, prac)
    if not g["evaluate"]:
        return name, "stopped at the practice gate: out of reach", None, None, None
    r = A.analyse_model(cal, ev, g, f"sim{seed}", nb, () if g["texts"]["pass"] else B.GENERATING, describe=False)
    x = r["presentations"][p]
    short = x["reading"].split(":")[0] if x["reading"].startswith(("the method failed", "floor")) else x["reading"]
    return (name, short, [x["gain"][k]["estimate"] for k in A.REFS] if "gain" in x else None, r["presentations"]["judged"]["reading"],
            [r["value_lost"][k]["all"] for k in A.REFS] + [x["gain"][A.REFS[0]]["se"] if "gain" in x else None])


def main():
    n, nb = (int(v) for v in (sys.argv[1:] + ["12", "60"][len(sys.argv) - 1:])[:2])
    jobs = [(k, 1000 * i + s, nb) for i, k in enumerate(CASES) for s in range(n)]
    agg = {k: {"read": CASES[k][1], "n": 0, "readings": Counter(), "gain_over": [], "judged": Counter(), "lost": []} for k in CASES}
    with ProcessPoolExecutor(2) as ex:
        for name, rd, gain, j, l in ex.map(one, jobs, chunksize=2):
            a = agg[name]
            a["n"] += 1
            a["readings"][rd] += 1
            if gain:
                a["gain_over"].append(gain)
            if j:
                a["judged"][j] += 1
                a["lost"].append(l)
    for k, a in agg.items():
        a["gain_over"] = dict(zip(A.REFS, np.mean(a["gain_over"], 0).round(4).tolist())) if a["gain_over"] else None
        a["lost"] = dict(zip(A.REFS + ("se_gain_over_ordinary",), [None if v is None else round(float(v), 4) for v in np.mean([x if x[-1] is not None else x[:-1] + [np.nan] for x in a["lost"]], 0)])) if a["lost"] else None
        print(f"\n### {k} [{a['read']}] n={a['n']}\n  {dict(a['readings'])}\n  gain over {a['gain_over']}; lost {a['lost']}\n  judged: {dict(a['judged'])}", flush=True)
    (ROOT / "notes/research/md_power.json").write_text(json.dumps(agg, indent=1) + "\n")


if __name__ == "__main__":
    main()
