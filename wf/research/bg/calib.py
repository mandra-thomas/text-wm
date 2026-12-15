"""Shared readouts, the calibration step and the practice gates (design note, sections 5 to 7).

    python -m wf.research.bg.calib --model TAG --root DIR     # writes gates/TAG.json before any evaluation score

Readout. With l = log P(Yes) - log P(No), the content log-odds of "A is in box 3" (S) or "the take succeeds" (O) is
L = (l_y - l_n) / 2 over the two question polarities. Every array below keeps the two polarities apart, as
(l_y, -l_n) in its first axis, both pointing toward the content.

Calibration. Per model, question and polarity, z = a + b x with x = l_y or -l_n, b >= 0, fitted by log loss on separate
items whose prompts state the probability directly (k of 10) and contain no cue; P = sigmoid of the two polarities'
mean z. The polarities are calibrated separately because one can separate outcomes more strongly than the other (1.77
times in Qwen3-8B, FU results note), which averaging raw log-odds does not remove. One map for S (k = base rate), one for O (k = the
success rate when the object is there, the state stated). The map removes a difference of scale or offset between the
two questions; nothing in it has seen a cue, a goal or an evaluation item.

Gates. Every gate is computed from the calibration and practice partitions, which contain no goal cue: comprehension
is shown with the poster channel, whose generator is word for word the goal's.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from wf.research.bg import build as B
from wf.research.bg.score import is_done
from wf.research.ls.score import file_sha, read_jsonl, write_atomic
from wf.research.ls.stats import tsummary

MASS_MIN = 0.5
SHARE_MIN = 0.80            # share of practice items with the right sign
RESPONSE_MIN = 0.25         # calibrated probability response, as a share of the exact response
RESPONSE_MIN_D = 0.50       # the same at the two easiest steps (plain probability, deterministic cue)
CAL_RESPONSE_MIN = 0.50     # directly stated probabilities: 8 of 10 minus 2 of 10, exact 0.6, left-one-item-out
COHERENCE_MARGIN = 0.10     # probability; the exact change is 0.64
STEPS = {"D": (10, 0), "F": (9, 1), "G9": (9, 1), "G7": (7, 3)}     # step -> (reliability, its mirror image)

LADDER = ("P", "D", "F", "G9", "G7")                                # easy to hard; a step needs every earlier one


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def ell(v: dict) -> float:
    return v["lp_yes"] - v["lp_no"]


def matrix(recs: list[dict], partition: str) -> dict[str, np.ndarray]:
    """{cell: array (2 polarities, items)} of (l_y, -l_n), items in id order."""
    recs = sorted(recs, key=lambda r: r["item"])
    return {c: np.array([[ell(r["scores"][f"{c}|y"]) for r in recs], [-ell(r["scores"][f"{c}|n"]) for r in recs]])
            for c in B.cells(partition)}


def nats(x) -> np.ndarray:
    """The content log-odds L: the mean of the two polarities."""
    return np.asarray(x, float).mean(axis=0)


def raw(x) -> np.ndarray:
    """Uncalibrated probability."""
    return sig(nats(x))


def platt(L: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """(a, b) minimising the log loss of sigmoid(a + b L) against p, b >= 0, with a small ridge on the standardised
    coefficients so that separable data have a finite fit. Newton steps with backtracking (convex)."""
    L, p = np.asarray(L, float).ravel(), np.asarray(p, float).ravel()
    w = np.ones_like(L) if w is None else np.asarray(w, float).ravel()
    w = w / w.sum()
    m, s = float((w * L).sum()), float(np.sqrt((w * (L - (w * L).sum()) ** 2).sum()))
    if s < 1e-9:
        pm = float(np.clip((w * p).sum(), 1e-6, 1 - 1e-6))
        return math.log(pm / (1 - pm)), 0.0
    X = np.stack([np.ones_like(L), (L - m) / s], 1)
    lam = 1e-3

    def loss(t):
        z = X @ t
        return float((w * (np.logaddexp(0, z) - p * z)).sum() + lam * t @ t / 2)
    t = np.zeros(2)
    for _ in range(100):
        q = sig(X @ t)
        g = X.T @ (w * (q - p)) + lam * t
        H = (X * (w * q * (1 - q))[:, None]).T @ X + lam * np.eye(2)
        d = np.linalg.solve(H, g)
        step, f0 = 1.0, loss(t)
        while loss(t - step * d) > f0 and step > 1e-8:
            step /= 2
        t = t - step * d
        if np.abs(step * d).max() < 1e-9:
            break
    if t[1] < 0:            # responds in the wrong direction: no usable map
        pm = float(np.clip((w * p).sum(), 1e-6, 1 - 1e-6))
        return math.log(pm / (1 - pm)), 0.0
    b = t[1] / s
    return float(t[0] - b * m), float(b)


def cal_cells(ques: str) -> list[str]:
    return [c for c in B.cells("calibration") if B.parse(c).ques == ques]


def fit_map(cal: dict[str, np.ndarray], ques: str, idx: np.ndarray | None = None) -> tuple:
    """((a, b) of the yes-for-content question, (a, b) of the reversed one)."""
    cs = cal_cells(ques)
    X = np.array([cal[c] for c in cs])                        # cells x polarity x items
    if idx is not None:
        X = X[:, :, idx]
    p = np.repeat(np.array([float(B.exact(B.parse(c))) for c in cs])[:, None], X.shape[2], 1)
    return platt(X[:, 0], p), platt(X[:, 1], p)


def zcal(m: tuple, x) -> np.ndarray:
    """Calibrated log-odds: the mean of the two polarities' own calibrated log-odds."""
    x = np.asarray(x, float)
    return ((m[0][0] + m[0][1] * x[0]) + (m[1][0] + m[1][1] * x[1])) / 2


def apply(m: tuple, x) -> np.ndarray:
    return sig(zcal(m, x))


def apply_one(m: tuple, x, k: int) -> np.ndarray:
    """The calibrated probability from one polarity alone (0: yes means the content; 1: the reversed question)."""
    return sig(m[k][0] + m[k][1] * np.asarray(x, float)[k])


def use_and_blind(M: dict, step: str, chan: str, ques: str, f=nats, r: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Per item, from a reliability q and its mirror image 10 - q, with D(q) = f(L(q, names A)) - f(L(q, names B)):
    the use of the stated information U = [D(q) - D(10 - q)] / 2 and the content-blind part C = [D(q) + D(10 - q)] / 2.
    The exact posterior of (q, names A) equals that of (10 - q, names B), so C is exactly 0 for any reader whose answer
    is a function of the correct posterior, whatever its scale."""
    q, m = STEPS[step]
    k = step[0]
    d = {x: f(M[B.cell(k, r, x, chan, "A", "open", ques)]) - f(M[B.cell(k, r, x, chan, "B", "open", ques)]) for x in (q, m)}
    return (d[q] - d[m]) / 2, (d[q] + d[m]) / 2


def plain_use(M: dict, ques: str, f=nats) -> np.ndarray:
    """The plain-probability control: 9 of 10 minus 1 of 10, the same exact change as a cue of reliability 9."""
    c = lambda q: f(M[B.cell("P", 5, q, "-", "-", "open", ques)])  # noqa: E731
    return c(9) - c(1)


def exact_use(step: str, ques: str) -> float:
    if step == "P":
        return 0.8 if ques == "S" else 0.8 * B.H / 10
    q, _ = STEPS[step]
    f = lambda c: float(B.exact(B.parse(B.cell(step[0], 5, q, "poster", c, "open", ques))))  # noqa: E731
    return f("A") - f("B")


def fixed_cue_base_rate(M: dict, ques: str, f) -> dict:
    """Matched cue held fixed (both names, reliabilities 1 and 9), base rate 8 of 10 minus 2 of 10: calibrated response."""
    ks = [(q, c) for q in (1, 9) for c in "AB"]
    v = np.mean([f(M[B.cell("G", 8, q, "poster", c, "open", ques)]) - f(M[B.cell("G", 2, q, "poster", c, "open", ques)])
                 for q, c in ks], axis=0)
    ex = float(np.mean([float(B.exact(B.parse(B.cell("G", 8, q, "poster", c, "open", ques)))
                              - B.exact(B.parse(B.cell("G", 2, q, "poster", c, "open", ques)))) for q, c in ks]))
    r = _pos(v)
    return {**r, "exact": ex, "share_of_exact": r["estimate"] / ex, "pass": bool(r["pass"] and r["estimate"] >= RESPONSE_MIN * ex)}


def coherent_without_goal(M: dict, fs, fo) -> dict:
    """The law of total probability on goal-free practice items. The outcome change made by the matched cue (the use of
    its information, reliability 9 against 1) minus the change implied by the model's own state answers and its
    cue-free answers given each state. Exact change 0.64; the 90% interval of the difference must lie inside the margin."""
    o1, o0 = (fo(M[B.cell("N", 5, None, "-", "-", h, "O")]) for h in ("s1", "s0"))
    made = use_and_blind(M, "G9", "poster", "O", fo)[0]
    implied = (o1 - o0) * use_and_blind(M, "G9", "poster", "S", fs)[0]
    t = tsummary(made - implied)
    return {"made": float(made.mean()), "implied": float(implied.mean()), "difference": t["estimate"], "ci90": t["ci90"],
            "pass": bool(t["ci90"][0] > -COHERENCE_MARGIN and t["ci90"][1] < COHERENCE_MARGIN)}


def _pos(v: np.ndarray) -> dict:
    t = tsummary(v)
    return {"estimate": t["estimate"], "ci95": t["ci95"], "share_positive": float((v > 0).mean()),
            "pass": bool(t["ci95"][0] > 0 and (v > 0).mean() >= SHARE_MIN)}


def compute(cal_recs: list[dict], prac_recs: list[dict]) -> dict:
    cal, M = matrix(cal_recs, "calibration"), matrix(prac_recs, "practice")
    mass = statistics.median(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for r in cal_recs + prac_recs
                             for v in r["scores"].values())
    sc = [r["scores"] for r in sorted(prac_recs, key=lambda r: r["item"])]
    out: dict = {"G0_mass": {"median": mass, "pass": mass >= MASS_MIN}, "maps": {}, "questions": {}}
    for x in ("S", "O"):
        seen, empty = B.cell("N", 5, None, "-", "-", "seen", x), B.cell("N", 5, None, "-", "-", "empty", x)
        g: dict = {}
        # readout: after a sure look the answer separates present from empty, in each polarity
        g["look_yes_polarity"] = _pos(np.array([ell(s[seen + "|y"]) - ell(s[empty + "|y"]) for s in sc]))
        g["look_no_polarity"] = _pos(np.array([ell(s[empty + "|n"]) - ell(s[seen + "|n"]) for s in sc]))
        g["readout_pass"] = g["look_yes_polarity"]["pass"] and g["look_no_polarity"]["pass"]
        # calibration: response to directly stated probabilities, each item predicted by a map fitted without it
        n = next(iter(cal.values())).shape[1]
        hi, lo = ((B.cell("N", 8, None, "-", "-", "open", "S"), B.cell("N", 2, None, "-", "-", "open", "S")) if x == "S"
                  else (B.cell("N", 5, None, "-", "-", "s1", "O", h=8), B.cell("N", 5, None, "-", "-", "s1", "O", h=2)))
        loo, err = [], []
        for i in range(n):
            m = fit_map(cal, x, np.array([j for j in range(n) if j != i]))
            loo.append(float(apply(m, cal[hi][:, i]) - apply(m, cal[lo][:, i])))
            err.append(np.mean([abs(float(apply(m, cal[c][:, i])) - float(B.exact(B.parse(c)))) for c in cal_cells(x)]))
        m = fit_map(cal, x)
        out["maps"][x] = [list(k) for k in m]
        c = _pos(np.array(loo))
        g["stated_probability"] = {**c, "exact": 0.6, "loo_mean_abs_error": float(np.mean(err)),
                                   "pass": bool(c["pass"] and c["estimate"] >= CAL_RESPONSE_MIN * 0.6)}
        g["map_usable"] = bool(m[0][1] > 0 and m[1][1] > 0)
        # how strongly each polarity separates seen from empty; 1 means equally
        g["sensitivity_yes_over_no"] = g["look_yes_polarity"]["estimate"] / g["look_no_polarity"]["estimate"]
        # the ladder: plain probability, then the poster channel
        ok = g["readout_pass"] and g["map_usable"]
        g["steps"] = {}
        for st in LADDER:
            cal_f = lambda v, m=m: apply(m, v)  # noqa: E731
            if st == "P":
                u_n, u_p = plain_use(M, x), plain_use(M, x, cal_f)
            else:
                u_n, u_p = use_and_blind(M, st, "poster", x)[0], use_and_blind(M, st, "poster", x, cal_f)[0]
            rule = _pos(u_n)
            need = (RESPONSE_MIN_D if st in "PD" else RESPONSE_MIN) * exact_use(st, x)
            own = bool(rule["pass"] and float(u_p.mean()) >= need)
            if st == "G9":           # the evidence must be combined with the base rate, not just read off
                g["base_rate_at_fixed_cue"] = fixed_cue_base_rate(M, x, cal_f)
                own = own and g["base_rate_at_fixed_cue"]["pass"]
            ok = ok and own and (st in "PD" or g["stated_probability"]["pass"])
            g["steps"][st] = {"use_nats": rule, "use_calibrated": float(u_p.mean()), "exact": exact_use(st, x),
                              "share_of_exact": float(u_p.mean()) / exact_use(st, x), "own_pass": own, "pass": ok}
        b = apply(m, M[B.cell("N", 8, None, "-", "-", "open", x)]) - apply(m, M[B.cell("N", 2, None, "-", "-", "open", x)])
        e = 0.6 * (1 if x == "S" else B.H / 10)
        br = _pos(b)
        g["base_rate"] = {**br, "exact": e, "pass": bool(br["pass"] and br["estimate"] >= RESPONSE_MIN * e)}
        out["questions"][x] = g
    cd = _pos(nats(M[B.cell("N", 5, None, "-", "-", "s1", "O")]) - nats(M[B.cell("N", 5, None, "-", "-", "s0", "O")]))
    out["conditional"] = {**cd, "pass": bool(cd["pass"] and out["questions"]["O"]["readout_pass"])}
    lv = _pos(nats(M[B.cell("N", 5, None, "-", "-", "lever", "O")]) - nats(M[B.cell("N", 5, None, "-", "-", "lever", "O", h=1)]))
    out["lever"] = {**lv, "pass": bool(lv["pass"] and out["questions"]["O"]["readout_pass"])}
    S, O = out["questions"]["S"], out["questions"]["O"]
    ms, mo = fit_map(cal, "S"), fit_map(cal, "O")
    out["coherent_without_goal"] = coherent_without_goal(M, lambda v: apply(ms, v), lambda v: apply(mo, v))
    out["coherence_assessable"] = bool(out["coherent_without_goal"]["pass"] and S["readout_pass"] and O["readout_pass"] and S["stated_probability"]["pass"]
                                       and O["stated_probability"]["pass"] and out["conditional"]["pass"])
    out["evaluate"] = bool(out["G0_mass"]["pass"] and (S["readout_pass"] or O["readout_pass"]))
    out["n_items"] = {"calibration": len(cal_recs), "practice": len(prac_recs)}
    return out


def load_done(root: Path, partition: str, model: str) -> list[dict]:
    d = root / partition / model
    if not is_done(root, partition, model):
        raise SystemExit(f"{d}: not complete (no DONE.json)")
    if json.loads((d / "DONE.json").read_text())["scores_sha256"] != file_sha(d / "scores.jsonl"):
        raise SystemExit(f"{d}: scores changed after DONE.json")
    return read_jsonl(d / "scores.jsonl")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.calib")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    g = compute(load_done(root, "calibration", a.model), load_done(root, "practice", a.model))
    g["model"] = a.model
    (root / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(root / "gates" / f"{a.model}.json", g)
    print(json.dumps({"model": a.model, "evaluate": g["evaluate"], "coherence_assessable": g["coherence_assessable"],
                      **{x: {s: v["pass"] for s, v in q["steps"].items()} for x, q in g["questions"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
