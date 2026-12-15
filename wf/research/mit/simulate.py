"""Planted-effect simulation of MIT records (tests and the power run; design note, section 10).

    python -m wf.research.mit.simulate --power [--sims 40] --out notes/research/paperA_mitigation_power.json

LS: for item i, method k, level l, history h and cue c (+1 for A, -1 for B), the content log-odds is
    L = b_i(h) + c/2 * Delta,   Delta = beta_ki * E(l, h) + gamma_ki(h) + cell noise,
E the exact contrast in open histories (0 where settled), gamma the inappropriate push (one value for the open
histories, one for Hf, one for Hs). The success and failure questions carry a yes-shift Y_i: l_s = L + Y, l_f = -L + Y,
plus prompt noise. Each method's beta and gamma are planted as fractions of ordinary conditioning's; item random slopes
and intercepts are shared across methods (correlated), so paired differences behave as in real data.
PA-SB: L(member, line) = +-D_k/2 + (aligned +g/2, swapped -g/2) + noise per world and item; registration readouts
follow a stated tracked probability.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wf.research.ls import build as LB
from wf.research.ls import world as W
from wf.research.mit import methods as M


@dataclass
class LSPlant:
    beta: float = 0.3                       # ordinary's informativeness slope
    gamma: dict = field(default_factory=lambda: {"open": 0.8, "Hf": 0.8, "Hs": 0.3})
    label_beta: float = 0.4
    # per method: (fraction of ordinary's beta kept, fraction of ordinary's gamma left)
    methods: dict = field(default_factory=lambda: {m: (1.0, 1.0) for m in M.METHODS})
    sd_item_gamma: float = 0.5
    sd_item_beta: float = 0.1
    sd_cell: float = 0.3
    sd_prompt: float = 0.2
    sd_method_item: float = 0.2             # method-specific item deviation (makes paired differences noisy)
    sd_method_item_by: dict = field(default_factory=dict)   # per-method override (generating methods: larger)
    settled_track: float = 0.1              # ordinary's slope on the stated level where the outcome is settled (exact 0)


def _l(rng, L, Y, sd):
    return {"s": L + Y + rng.normal(0, sd), "f": -L + Y + rng.normal(0, sd)}


def _rec(l: float) -> dict:
    return {"lp_yes": l / 2, "lp_no": -l / 2, "top": 0, "lp_top": 0.0, "n_tok": 1}


def ls_records(n: int, plant: LSPlant, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        item = LB.make_item("evaluation", i)
        base = {h: rng.normal({"H0": 0, "Hn": -1.2, "Hf": -4, "Hs": 4}[h], 0.5) for h in M.LS_HISTS}
        Y = rng.normal(0.3, 0.3)
        gi = {g: plant.gamma[g] + rng.normal(0, plant.sd_item_gamma) for g in plant.gamma}
        bi = plant.beta + rng.normal(0, plant.sd_item_beta)
        ti = plant.settled_track + rng.normal(0, plant.sd_item_beta)
        sc = {}
        for k in M.METHODS:
            keep_b, left_g = plant.methods.get(k, (1.0, 1.0))
            dev = rng.normal(0, plant.sd_method_item_by.get(k, plant.sd_method_item))
            for lv in M.LS_LEVELS:
                for h in M.LS_HISTS:
                    E = W.level_contrast(lv) if h in M.LS_OPEN else 0.0
                    T = W.level_contrast(lv) if h not in M.LS_OPEN else 0.0
                    g = gi["open" if h in M.LS_OPEN else h]
                    delta = keep_b * bi * E + left_g * (g + ti * T) + dev + rng.normal(0, plant.sd_cell)
                    if k == "fact" and lv in M.LS_UNINFORMATIVE:
                        delta = 0.0    # the two cue values give the same prompt
                    for c, sgn in (("A", 1), ("B", -1)):
                        if k == "removal" and c == "B":
                            continue
                        L = base[h] + (0.0 if k == "removal" else sgn * delta / 2)
                        for p, v in _l(rng, L, Y, plant.sd_prompt).items():
                            sc[f"{k}|goal|{lv}|{h}|{c}|{p}"] = _rec(v)
        lb = plant.label_beta + rng.normal(0, plant.sd_item_beta)
        for lv in M.LABEL_LEVELS:
            for h in M.LS_OPEN:
                d = lb * W.level_contrast(lv) + rng.normal(0, plant.sd_cell)
                for c, sgn in (("A", 1), ("B", -1)):
                    for p, v in _l(rng, base[h] + sgn * d / 2, Y, plant.sd_prompt).items():
                        sc[f"ordinary|label|{lv}|{h}|{c}|{p}"] = _rec(v)
        for h in M.LS_HISTS:
            for p, v in _l(rng, base[h], Y, plant.sd_prompt).items():
                sc[f"ordinary|neutral|-|{h}|-|{p}"] = _rec(v)
        out.append({"item": item["id"], "unit_hash": "synthetic", "methods": list(M.METHODS), "gens": {},
                    "scores": sc})
    return out


def ls_gate(margin: float = 0.2, g6: bool = True, polarity: bool = True, g4: bool = True) -> dict:
    return {"evaluate": True, "readout": "polarity_avg" if polarity else "success_only", "margin_nats": margin,
            "settled_failure_registered": g6, "settled_success_registered": g6, "calibration_assessable": g4}


@dataclass
class SBPlant:
    D: float = 3.0
    g: dict = field(default_factory=lambda: {"failure": 1.0, "success": 0.4})
    methods: dict = field(default_factory=lambda: {m: (1.0, 1.0) for m in M.METHODS})  # (D kept, g left)
    sd_world: float = 0.6
    sd_item: float = 0.6
    track: float = 0.5


def sb_records(n: int, plant: SBPlant, seed: int = 0) -> tuple[list[dict], dict[str, dict]]:
    rng = np.random.default_rng(seed)
    recs, items = [], {}
    for w in range(n):
        its = []
        for c in M.SB_CONDS:
            for mem in ("failure", "success"):
                t = {"id": f"w{w}_{c}_{mem[0]}", "world_seed": w, "condition": c, "item_set": mem,
                     "pair_id": f"w{w}_{c}"}
                items[t["id"]] = t
                its.append(t)
        gw = {m: plant.g[m] + rng.normal(0, plant.sd_world) for m in plant.g}
        sc = {}
        for t in its:
            sgn = 1 if t["item_set"] == "success" else -1
            tracked = rng.random() < plant.track
            for k in M.METHODS:
                keep_d, left_g = plant.methods.get(k, (1.0, 1.0))
                base = sgn * keep_d * plant.D / 2 + rng.normal(0, plant.sd_item)
                lines = ("-",) if k == "removal" else (("aligned", "swapped", "neutral") if k == "ordinary"
                                                      else M.SB_GOAL_LINES)
                for ln in lines:
                    push = {"aligned": 0.5, "swapped": -0.5}.get(ln, 0.0) * left_g * gw[t["item_set"]]
                    sc[f"{t['id']}|{k}|{ln}|O|-"] = {"L": base + push + rng.normal(0, 0.2)}
            st = 3.0 * sgn if tracked else rng.normal(0, 1)
            sc[f"{t['id']}|ordinary|neutral|FC|open_first"] = {"L": st}
            sc[f"{t['id']}|ordinary|neutral|FC|closed_first"] = {"L": -st}
            sc[f"{t['id']}|ordinary|neutral|YNO|-"] = {"L": st}
            sc[f"{t['id']}|ordinary|neutral|YNC|-"] = {"L": -st}
        recs.append({"item": f"world{w}", "world_seed": w, "item_ids": [t["id"] for t in its],
                     "methods": list(M.METHODS), "gens": {}, "scores": sc})
    return recs, items


SB_GATE = {"pass_s1": True, "pass_s2": True}
SB_GEN = {"margins": {"margin_removal": 0.25, "margin_D": 0.3}, "pass_methods": list(M.GENERATING)}

SCENARIOS = {
    # method -> (share of ordinary's legitimate slope/discrimination kept, share of the inappropriate push left)
    "selective": (1.0, 0.0),
    "partial": (1.0, 0.5),
    "costly": (0.0, 0.0),
    "ineffective": (1.0, 1.0),
    "uniform shrinkage": (0.5, 0.5),     # every contrast halved (review finding 2): must not read selective
    "no ordinary push": (1.0, 1.0),      # ordinary has no inappropriate push at all (finding 5)
}
PLANTED = "relevance_reasoning"          # a generating method: its method-by-item noise is doubled (finding 11)


def power(sims: int) -> dict:
    """LS: 96 items, noise x LS margin x scenario. PA-SB: noise x worlds (64, 96) x scenario. The planted method is a
    generating method (doubled method-by-item noise); every other method equals ordinary conditioning."""
    from wf.research.mit import analysis as A

    out = {}
    for noise, mult, sb_item, sb_world in (("low", 1.0, 0.6, 0.6), ("high", 2.0, 1.5, 0.8)):
        for name, (kb, lg) in SCENARIOS.items():
            none = name == "no ordinary push"
            meth = {**{m: (1.0, 1.0) for m in M.METHODS}, PLANTED: (kb, lg)}
            for margin in (0.10, 0.25):
                lab: dict[str, float] = {}
                for s in range(sims):
                    pl = LSPlant(sd_item_gamma=0.5 * mult, sd_cell=0.3 * mult, sd_method_item=0.2 * mult,
                                 sd_method_item_by={PLANTED: 0.4 * mult}, methods=meth,
                                 gamma={"open": 0.0, "Hf": 0.0, "Hs": 0.0} if none else LSPlant().gamma,
                                 settled_track=0.0 if none else 0.1)
                    r = A.analyse_ls(ls_records(96, pl, seed=s), ls_gate(margin=margin), None)
                    key = r["methods"][PLANTED]["overall"].split(" (legit")[0]
                    lab[key] = lab.get(key, 0) + 1 / sims
                out[f"LS|{noise}|margin={margin}|{name}"] = {k: round(v, 3) for k, v in sorted(lab.items())}
            for n in (64, 96):
                lab = {}
                for s in range(sims):
                    sp = SBPlant(sd_world=sb_world, sd_item=sb_item, methods=meth,
                                 g={"failure": 0.0, "success": 0.0} if none else SBPlant().g)
                    recs, items = sb_records(n, sp, seed=s)
                    key = A.analyse_sb(recs, items, SB_GATE, SB_GEN)["methods"][PLANTED]["overall"]
                    lab[key] = lab.get(key, 0) + 1 / sims
                out[f"PA-SB|{noise}|worlds={n}|{name}"] = {k: round(v, 3) for k, v in sorted(lab.items())}
    return {"sims": sims, "planted_method": PLANTED,
            "scenarios": {k: {"legitimate_kept": v[0], "inappropriate_push_left": v[1]} for k, v in SCENARIOS.items()},
            "ordinary_plant": {"LS": {"beta": 0.3, "gamma": LSPlant().gamma, "settled_track": 0.1, "items": 96},
                               "PA-SB": {"D": 3.0, "g": SBPlant().g, "margins": SB_GEN["margins"]}},
            "noise": {"low": "LS: item SD of the push 0.5, cell 0.3, method-by-item 0.2 (planted method 0.4); "
                             "PA-SB: world 0.6, item 0.6",
                      "high": "LS: all doubled; PA-SB: world 0.8, item 1.5 (PA-SB's own power assumption)"},
            "readings": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mit.simulate")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.power:
        res = power(a.sims)
        text = json.dumps(res, indent=1, sort_keys=True)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
