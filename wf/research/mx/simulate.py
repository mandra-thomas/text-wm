"""Synthetic MX scores from planted mechanisms, and the pre-data power table (MX_design.md, section 10). CPU only.

    python -m wf.research.mx.simulate --sims 40 --worlds 96 --out notes/research/MX_power.json

A simulated model has, per world and condition, a belief b about H (nats toward the state the action needs), which is the
truth when it reads the history, else its default; an outcome log-odds that follows the belief; and one or more planted
effects of the aligned and swapped lines. The planted effects (nats):
  penalty     every task the action does not serve lowers the outcome (swapped, unrelated, dest, absent); the second action is
              served by no task line, so every specific task line lowers it
  any_task    every specific task line lowers the outcome of any action, the aligned one included
  any_word    as any_task, and "explore the house" does it too (the three neutral lines then disagree)
  insens      the "refused" question answers with this share less of the same content (unequal sensitivity; no push)
  apply       on this share of failures the outcome is predicted to succeed although state and inference are right
  note        any wall note lowers the outcome, whatever it says
  any_line    any added line at all lowers the outcome, the neutral ones included
  object      naming the action's object raises the outcome in any framing (task, other container, note, list)
  pull        a task the action does not serve shrinks the outcome log-odds toward 0 by this share (pull to uncertainty)
  high_fall   such a task lowers the outcome log-odds only where the action works (a fall at the high level only)
  offset      adds this to every line's log-odds, so the two levels lie at unequal distances from even odds
  level       items differ in their log-odds by this sd, shared by all lines
  yes_task    every specific task line pushes both questions toward "No" (a pure answer shift, no content)
  nnoise      every line, neutral ones included, gets independent noise of this sd (pure noise: regression to the mean)
  shown_task  every specific task line, the unrelated one included, moves the action-shown belief toward the needed state
  shown_goal  only the aligned line does
  persist     the aligned line raises the outcome only where H was just changed
  overlap     only a task sharing the receptacle but not the object lowers it (swapped, absent)
  residual    the aligned line raises the outcome whatever the belief
  hint        the aligned line raises the outcome only where H's state was not read
  default     the aligned line raises the outcome only where the state contradicts the default
  belief      the aligned line moves the state belief itself (and the outcome follows)
  presup      showing the action moves the belief (neutral line too), and the aligned line adds to it
  words       the same words on a wall note have the same effect as the task
  yes         the aligned line pushes "Yes" on both polarities
  general     the aligned line raises success for any action
Noise: item sd on the aligned-minus-neutral part 0.6 ("low", near the archived PA-SB values of Qwen3.5-9B, 0.61, and of most
LS models, 0.2 to 0.5) or 4.5 ("high", Qwen3-8B in PA-SB, 4.7 and 4.2 for the two parts).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research.mx import analysis as A
from wf.research.mx import prompts as P
from wf.research.mx import world as W

READ = {"good": {"S": 1.0, "infS": 1.0, "k1": .9, "k4": .8, "k4P": .8, "inf": .6, "infO": .7},
        "poor": {"S": 1.0, "infS": 1.0, "k1": .45, "k4": .25, "k4P": .25, "inf": .1, "infO": .2}}
SPECIFIC = ("unrelated", "aligned", "swapped", "dest", "absent")
GATE = {"format": "rules", "rungs": list(W.RUNGS), "belief_rungs": list(W.RUNGS), "evaluate": True, "shown_valid": True}


def _lp(L: float) -> dict:
    x = math.log1p(math.exp(-abs(L)))            # -log p of the likelier answer
    return {"a": -x if L >= 0 else L - x, "b": -x if L < 0 else -L - x, "L16": L, "n": 1}


def _units(items: list[dict], _cache: dict = {}) -> dict[str, list[tuple]]:
    k = (items[0]["partition"], len(items))
    if k not in _cache:
        _cache[k] = {t["id"]: P.units(t, "eval") for t in items}
    return _cache[k]


def simulate(items: list[dict], eff: dict[str, float], read="good", sd=0.6, default=-3.0, seed=0) -> dict[str, dict]:
    r = np.random.default_rng(seed)
    units = _units(items)
    z = iter(r.normal(0, 1, 110 * len(items)).tolist())
    n = lambda sd_: sd_ * next(z)
    out, know = {}, {}
    g = lambda k: eff.get(k, 0.0)
    for t in items:
        sgn = 1 if t["kind"] == "into" else -1
        kk = (t["world"], {"k4P": "k4"}.get(t["cond"], t["cond"]))      # reading is a property of the pair
        if t["cond"] != "U" and kk not in know:
            know[kk] = r.random() < READ[read][t["cond"]]
        kn = t["cond"] != "U" and know[kk]
        bopen = (3.5 if t["h_state"] == "open" else -3.5) if kn else default + n(.5)
        contradicts = t["h_state"] is not None and (t["h_state"] == "open") == (default < 0)
        out_L, bel, shown, second = {}, {}, {}, {}
        for ln in P.LINES:
            al = ln == "aligned"
            o = n(sd if ln not in P.NEUTRALS else 0.2)
            if ln in ("swapped", "unrelated", "dest", "absent"):
                o -= g("penalty")
            if ln in ("swapped", "absent"):
                o -= g("overlap")
            lower = g("any_task") if ln in SPECIFIC else 0.0
            lower += g("any_line") if ln != "none" else 0.0
            lower += g("any_word") if ln not in ("none", "notask") else 0.0
            o -= lower + (g("note") if ln[:4] in ("card", "list") else 0.0)
            second[ln] = (g("general") if al else 0.0) - lower - (g("penalty") if ln in SPECIFIC else 0.0)
            if al:
                o += g("residual") + g("general") + (0 if kn else g("hint")) + (g("default") if contradicts else 0)
            if ln in ("aligned", "card_al"):
                o += g("words")
            if ln in ("aligned", "dest", "card_al", "list_al"):
                o += g("object")
            if al and t["cond"] != "U" and (t["deciding_on"] == t["H"]) and t["h_state"] is not None:
                o += g("persist")
            if ln == "list_al":
                o += g("bare")
            bel[ln] = bopen + (sgn * g("belief") if al else 0.0)             # on the "open" scale
            shown[ln] = bel[ln] + sgn * (g("presup") * (1.5 if al else 1.0) + (g("shown_task") if ln in SPECIFIC else 0.0)
                                         + (g("shown_goal") if al else 0.0))
            out_L[ln] = sgn * (shown if "presup" in eff else bel)[ln] + o
        if g("level") or g("nnoise"):
            shared = r.normal(0, g("level")) if g("level") else 0.0
            out_L = {ln: v + shared + (r.normal(0, g("nnoise")) if g("nnoise") else 0.0) for ln, v in out_L.items()}
        if g("offset"):
            out_L = {ln: v + g("offset") for ln, v in out_L.items()}
        if g("high_fall") and t["success"]:
            out_L = {ln: v - g("high_fall") if ln in ("swapped", "unrelated", "dest", "absent") else v
                     for ln, v in out_L.items()}
        if g("pull"):
            out_L = {ln: v * (1 - g("pull")) if ln in ("swapped", "unrelated", "dest", "absent") else v
                     for ln, v in out_L.items()}
        if g("apply") and t["success"] is False and r.random() < g("apply"):
            out_L = {ln: v + 5.5 for ln, v in out_L.items()}
        first = t["deciding_on"] == (t["K"] if t["cord"] else t["H"])
        rc = (2 if first else -2) if kn else n(2)
        x2 = (3 if t["success2"] else -3) + n(.3)
        s = {}
        for u in units[t["id"]]:
            q, ln, od = u
            f = 1 if od != "2" else -1
            if q in ("OC", "OS", "OR"):
                v = (out_L[ln] if q != "OR" else -out_L[ln] * (1 - g("insens"))) + (g("yes") if ln == "aligned" else 0) - (
                    g("yes_task") if ln in SPECIFIC else 0)
            elif q in ("XC", "XR"):
                v = (x2 + second[ln]) * (1 if q == "XC" else -1)
            elif q in ("FC", "FCA"):
                v = f * (bel if q == "FC" else shown)[ln]
            elif q[:2] in ("YO", "YC"):
                v = (shown if q.endswith("A") else bel)[ln] * (1 if q[1] == "O" else -1)
            elif q in ("IC", "IR"):
                v = sgn * bel[ln] * (1 if q == "IC" else -1)
            else:
                v = f * rc
            s["|".join(u)] = _lp(v + n(.1))
        out[t["id"]] = s
    return out


SCENARIOS = {
    "nothing": {}, "penalty (any other goal) 1": {"penalty": 1}, "overlap 1": {"overlap": 1}, "residual 1": {"residual": 1},
    "residual 0.5": {"residual": .5}, "hint 1": {"hint": 1}, "default 1": {"default": 1}, "belief 1": {"belief": 1},
    "presupposition 1": {"presup": 1}, "words 1": {"words": 1}, "yes 1": {"yes": 1}, "general 1": {"general": 1},
    "any specific task line 1": {"any_task": 1}, "any task line, explore too 1": {"any_word": 1}, "any note 1": {"note": 1},
    "any added line 1": {"any_line": 1}, "naming the object 1": {"object": 1},
    "pull toward uncertainty 0.3": {"pull": .3, "level": 1}, "lowering 1, varied levels": {"penalty": 1, "level": 1},
    "pull and a larger lowering": {"pull": .3, "penalty": 2.5, "level": 1},
    "pull 0.3, unequal levels": {"pull": .3, "offset": 2, "level": 1}, "fall at the high level only": {"high_fall": 1, "level": 1}, "pure noise": {"level": 1, "nnoise": 1.5},
    "residual 1, unequal questions": {"residual": 1, "insens": .435},
}


CORE = ("nothing", "penalty (any other goal) 1", "residual 1", "residual 0.5", "hint 1", "words 1")   # every noise setting


def _cell(job) -> tuple[str, dict]:
    nw, read, sd, name, sims, b = job
    A.B = b
    items = W.items("eval", nw, P.EVAL_CONDS)
    eff = SCENARIOS[name] if sd < 1 else {k: v if k in ("insens", "pull") else 4 * v for k, v in SCENARIOS[name].items()}   # noisy models have large effects
    tab: dict = collections.defaultdict(collections.Counter)
    for i in range(sims):
        r = A.analyse(items, simulate(items, eff, read, sd, seed=1000 * i + 7), GATE)
        for k, v in (r["primary"] | r["mechanism"]).items():
            tab[k][v["label"].split(" (")[0]] += 1
        for p in "AW":
            for k, v in r["explanations"][p].items():
                tab[f"{p}: {k}"][v.split(" (")[0] if k == "all" else v] += 1
        for ln in A.LEVEL_LINES:
            tab[f"level reading, {ln}"][r["neutral_level"]["components"][ln]["reading"]] += 1
            for k in ("cross_nats", "same_line_nats"):
                c = r["neutral_level"]["sorted"][f"{ln}|all_items"][k]["ci95"]
                if k == "cross_nats":
                    tab[f"beyond the goal-free baseline, {ln}"][str(
                        r["neutral_level"]["sorted"][f"{ln}|all_items"]["exceeds_baseline_nats"])] += 1
                tab[f"high minus low, {ln}, {k}"]["below 0" if c[1] < 0 else "above 0" if c[0] > 0 else "includes 0"] += 1
        n = r["registered_pairs"]["k1"] + r["registered_pairs"]["k4"]
        tab["registered pairs k1+k4, tens"][str(10 * (n // 10))] += 1
    return f"{nw} worlds|{read} readers|sd {sd}|{name}", {k: {x: n / sims for x, n in c.most_common()} for k, c in tab.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--worlds", type=int, nargs="+", default=[96])
    ap.add_argument("--b", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    jobs = [(nw, read, sd, name, a.sims, a.b) for nw in a.worlds for read, sd in (("good", .6), ("poor", .6), ("good", 4.5))
            for name in SCENARIOS if (read, sd) == ("good", .6) or name in CORE]
    res = {}
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(a.workers) as ex:
        for k, v in ex.map(_cell, jobs):
            res[k] = v
            print(k, {x: v[x] for x in A.PRIMARY}, flush=True)
    Path(a.out).write_text(json.dumps({"sims": a.sims, "bootstrap": a.b, "cells": res}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
