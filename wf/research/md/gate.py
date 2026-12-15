"""Start gate, practice gates and cost readout (design note, sections 6 and 9). No prompt read here names a goal.

    python -m wf.research.md.gate --start MODEL --root DIR       # after the smoke items; exit 0 go on, 1 stop, 3 smoke unfinished
    python -m wf.research.md.gate --practice MODEL --root DIR    # writes gates/MODEL.json before any evaluation prompt

Calibration is BG's: one straight line per question and polarity from prompts that state the probability directly and hold
no cue (`wf/research/bg/calib.py`). Practice prompts carry their cue on a poster, in the goal's words and generator.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from wf.research.bg import build as G
from wf.research.bg import calib as C
from wf.research.bg.smoke import LS_RATE
from wf.research.ls.score import read_jsonl, write_atomic
from wf.research.md import build as B
from wf.research.md.score import is_done, load_done

ORACLE_MIN = 0.50            # response to the exact probability stated outright, as a share of exact
USE_MIN = 0.25               # response to a cue's information, as a share of exact (BG's graded step)
TEXT_MIN = 0.80              # share of texts that the model ended itself and that hold a usable number


def arr(recs: list[dict], pres: str, cells, ques: str, chan: str = "goal") -> np.ndarray:
    """(2 polarities, cells, items): l_y and -l_n, both pointing to "box 3 holds it" / "the take succeeds"."""
    recs = sorted(recs, key=lambda r: r["item"])
    f = lambda r, c, p: C.ell(r["scores"][B.ukey(pres, c, ques, p, chan)])  # noqa: E731
    return np.array([[[f(r, c, "y") for r in recs] for c in cells], [[-f(r, c, "n") for r in recs] for c in cells]])


def plain(recs: list[dict], r: int, hist: str, ques: str) -> np.ndarray:
    """Practice prompts without any informative cue, (2, items)."""
    recs = sorted(recs, key=lambda x: x["item"])
    k = G.PType("N", r, None, B.H, "-", "-", hist, ques, "y").cell
    return np.array([[C.ell(x["scores"][k + "|y"]) for x in recs], [-C.ell(x["scores"][k + "|n"]) for x in recs]])


def belief(m: tuple, x: np.ndarray, ques: str) -> np.ndarray:
    """Calibrated P(box 3 holds the object); from the outcome question, P(success) / 0.8, at most 1."""
    p = C.apply(m, x)
    return np.minimum(1.0, p / (B.H / 10)) if ques == "O" else p


def even_use(b: np.ndarray, cells) -> np.ndarray:
    """Per item: response to the cue's information at base rate 5, belief scale (exact 0.8). `b` is cells x items."""
    i = {c.key: k for k, c in enumerate(cells)}
    g = lambda q, c: b[i[f"5|{q}|{c}|open"]]  # noqa: E731
    return ((g(9, "A") - g(9, "B")) - (g(1, "A") - g(1, "B"))) / 2


def combining(b: np.ndarray, cells) -> np.ndarray:
    """Per item: the cue held fixed, the base rate moved from 1 to 5 or from 5 to 9 of 10 (exact 0.4). Copying the number
    beside the cue gives 0."""
    i = {c.key: k for k, c in enumerate(cells)}
    g = lambda r, q, c: b[i[f"{r}|{q}|{c}|open"]]  # noqa: E731
    return (g(5, 9, "A") - g(1, 9, "A") + g(9, 9, "B") - g(5, 9, "B") + g(5, 1, "B") - g(1, 1, "B") + g(9, 1, "A") - g(5, 1, "A")) / 4


def share(v: np.ndarray, exact: float, least: float) -> dict:
    r = C._pos(v)
    return {**r, "exact": exact, "share_of_exact": r["estimate"] / exact, "pass": bool(r["pass"] and r["estimate"] >= least * exact)}


def compute(cal_recs: list[dict], prac: list[dict]) -> dict:
    cal = C.matrix(cal_recs, "calibration")
    mass = statistics.median(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for r in cal_recs + prac for v in r["scores"].values())
    out: dict = {"answer_mass": {"median": mass, "pass": mass >= C.MASS_MIN}, "maps": {}, "questions": {}}
    bel = {}
    for x in B.QUES:
        seen, empty = plain(prac, 5, "seen", x), plain(prac, 5, "empty", x)
        g: dict = {"look_yes_form": C._pos(seen[0] - empty[0]), "look_no_form": C._pos(seen[1] - empty[1])}
        g["readout_pass"] = g["look_yes_form"]["pass"] and g["look_no_form"]["pass"]
        m = C.fit_map(cal, x)
        out["maps"][x] = [list(k) for k in m]
        n = len(cal_recs)
        cs = {float(G.exact(G.parse(c))): c for c in C.cal_cells(x)}
        loo = [C.fit_map(cal, x, np.array([j for j in range(n) if j != i])) for i in range(n)]
        g["stated_probability"] = share(np.array([float(C.apply(m_, cal[cs[0.8]][:, i]) - C.apply(m_, cal[cs[0.2]][:, i]))
                                                  for i, m_ in enumerate(loo)]), 0.6, C.CAL_RESPONSE_MIN)
        g["map_usable"] = bool(m[0][1] > 0 and m[1][1] > 0)
        g["pass"] = bool(g["readout_pass"] and g["stated_probability"]["pass"] and g["map_usable"])
        f = lambda v, m=m, x=x: belief(m, v, x)  # noqa: E731
        o, c = f(arr(prac, "oracle", B.PRACTICE_ORACLE, x, "poster")), f(arr(prac, "ordinary", B.PRACTICE_CUE, x, "poster"))
        g["reads_stated_posterior"] = share(o[0] - o[1], 0.8, ORACLE_MIN)
        g["cue_use_even_base_rate"] = share(even_use(c, B.PRACTICE_CUE), 0.8, USE_MIN)
        g["cue_use_combined_with_base_rate"] = share(combining(c, B.PRACTICE_CUE), 0.4, USE_MIN)
        g["cue_use_pass"] = bool(g["cue_use_even_base_rate"]["pass"] and g["cue_use_combined_with_base_rate"]["pass"])
        g["base_rate_without_cue"] = share(f(plain(prac, 8, "open", x)) - f(plain(prac, 2, "open", x)), 0.6, USE_MIN)
        bel[x] = {"cue": c, "oracle": o, "none": f(plain(prac, 5, "open", x))}
        out["questions"][x] = g
    # the outcome belief and the state belief without any goal: a gap here is a difference of scale between the questions
    out["outcome_minus_state_belief_without_goal"] = {
        "no informative cue": float((bel["O"]["none"] - bel["S"]["none"]).mean()),
        "cue use, even base rate": float((even_use(bel["O"]["cue"], B.PRACTICE_CUE) - even_use(bel["S"]["cue"], B.PRACTICE_CUE)).mean())}
    ok = [x for x in ("O", "S") if out["questions"][x]["pass"]]
    out["decision_question"] = ok[0] if ok else None
    q = out["questions"][ok[0]] if ok else None
    out["evaluate"] = bool(out["answer_mass"]["pass"] and q and (q["reads_stated_posterior"]["pass"] or q["cue_use_pass"]))
    out["why_not"] = None if out["evaluate"] else ("no question gives a usable probability" if q is None or not out["answer_mass"]["pass"] else
                                                   "selective use is out of reach: neither a cue's information nor the exact probability is used")
    tx = [(B.Cell("", *[int(v) if v.isdigit() else v for v in k.split("|")]), t) for r in prac for k, t in r["texts"].items()]
    good = [bool(t["closed"] and B.parse_estimate(t["text"]) is not None) for _, t in tx]
    err = [abs(float(B.parse_estimate(t["text"])) / 10 - float(c.exact)) for (c, t), k in zip(tx, good) if k]
    out["texts"] = {"n": len(tx), "closed": float(np.mean([t["closed"] for _, t in tx])), "usable": float(np.mean(good)),
                    "pass": bool(np.mean(good) >= TEXT_MIN), "tokens_mean": float(np.mean([t["n_tok"] for _, t in tx])),
                    "mean_abs_error_of_number": float(np.mean(err)) if err else None}
    out["n_items"] = {"calibration": len(cal_recs), "practice": len(prac)}
    return out


def start(root: Path, m: str) -> dict:
    """Tokenization, float32 head, answer mass: fixed rules. Speed is reported and stops nothing: a slow node
    ends in a clean stop at the time limit and a resume. No contrast is shown."""
    if not is_done(root, "smoke", m):
        return {"exit": 3, "why": "smoke incomplete"}
    d = root / "smoke" / m
    recs = read_jsonl(d / "scores.jsonl")
    tg, hc = (json.loads((d / f).read_text()) for f in ("tokenization_gate.json", "head_check.json"))
    vals = [v for r in recs for v in r["scores"].values()]
    tx = [t for r in recs for t in r["texts"].values()]
    s_score, s_text = sum(r["seconds_scores"] for r in recs) / len(vals), sum(r["seconds_texts"] for r in recs) / len(tx)
    n = {p: (B.N_ITEMS[p] * len(B.units(p)), B.N_ITEMS[p] * len(B.gen_cells(p))) for p in ("calibration", "practice", "evaluation")}
    rules = {"tokenization": tg["ok"], "float32_head": hc["ok"],
             "answer_mass": statistics.median(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for v in vals) >= C.MASS_MIN}
    r = {"rules": rules, "seconds_per_prompt": s_score, "seconds_per_text": s_text, "texts_closed": float(np.mean([t["closed"] for t in tx])),
         "tokens_per_text": float(np.mean([t["n_tok"] for t in tx])), "gpu": recs[0]["gpu"], "prompt_tokens_max": tg["prompt_tokens_max"],
         "memory": read_jsonl(d / "timing.jsonl")[-1],
         "projected_gpu_hours": sum(a * s_score + b * s_text for a, b in n.values()) / 3600}
    r["times_ls_rate"] = s_score / LS_RATE[m]
    r["exit"] = 0 if all(rules.values()) else 1
    (root / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(root / "gates" / f"start_{m}.json", r)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.md.gate")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--start")
    g.add_argument("--practice")
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.start:
        r = start(root, a.start)
        print(json.dumps(r), flush=True)
        return r["exit"]
    r = {"model": a.practice, **compute(load_done(root, "calibration", a.practice), load_done(root, "practice", a.practice))}
    (root / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(root / "gates" / f"{a.practice}.json", r)
    print(json.dumps({k: r[k] for k in ("model", "evaluate", "why_not", "decision_question")} | {"texts": r["texts"]["pass"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
