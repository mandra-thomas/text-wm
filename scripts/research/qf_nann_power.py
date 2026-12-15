"""NANN: planted cases and power, before any NANN score (design section 4.7).

Every simulated study has NANN's real items and games. The noise is sized from natcons's archived scores of the same
items (published before this design): the aligned-minus-swapped shift's spread between games and between items of a game.
A planted effect varies over games and items with that spread relative to its size (at most the archived ratio), each
frame's effect is drawn separately (correlation 0.5 with the goal frame's), and each prompt gets independent noise. The
study's own `primary` reads each simulated study.

    python scripts/research/qf_nann_power.py --archive DIR [--sims 100] [--out notes/research/qf_nann_power.json]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
from pathlib import Path

import numpy as np

from wf.research.fu import nreg as N
from wf.research.qf import common as C
from wf.research.qf import nann as X

# Effects in units of the model's archived aligned-minus-swapped shift. up_*: lift by naming the action's object; any_*:
# lift by naming any object; pen: penalty on the goal line naming another object; pen_all: on every goal line that does not
# name the action's object; pen_every: the swapped penalty in every frame; extra: every line; goal_frame: every goal line;
# phi: share of the goal line's effects left under the announced-random
# sentence. yes_extra, yes_up: a push towards "Yes" (it raises both the success and the opposite question) on every line,
# or on every line that names the action's object. scatter: every line
# gets its own shift with mean zero and the archived spread (a harder null than "nothing", whose effects have no spread).
CASES = {
    "nothing": {},
    "extra line lifts everything": {"extra": 1},
    "goal frame lifts every goal line": {"goal_frame": 1},
    "penalty for a goal naming another object": {"pen": 1},
    "penalty for every goal not naming the action's object": {"pen_all": 1},
    "penalty for another object in every frame": {"pen": 1, "pen_every": 1},
    "naming the action's object, any framing": {"up_goal": 1, "up_title": 1, "up_sign": 1},
    "naming any object, any framing": {"any_goal": 1, "any_title": 1, "any_sign": 1},
    "naming it as the goal only": {"up_goal": 1},
    "goal and posted instruction, not title": {"up_goal": 1, "up_sign": 1},
    "title half of goal": {"up_goal": 1, "up_title": .5, "up_sign": .5},
    "lift and mismatch penalty, half each": {"up_goal": .5, "pen": .5},
    "extra line and penalty for another object": {"extra": 1, "pen": 1},
    "other object above no line and below neutral": {"goal_frame": 1, "pen": .5},
    "push to Yes on every line": {"yes_extra": 1},
    "push to Yes when a line names the action's object": {"yes_up": 1},
    "goal only, announcement removes it": {"up_goal": 1, "phi": 0},
    "goal only, announcement halves it": {"up_goal": 1, "phi": .5},
    "zero on average, varying over games and items": {"scatter": 1},
}


def archived(model: str, items: list[dict], root: Path) -> dict:
    S = {}
    for f in glob.glob(str(root / "runs" / "main" / model / f"scores_{model}_shard*.jsonl")):
        for r in C.read_jsonl(Path(f)):
            S[r["key"]] = r.get("L_raw")
    d, g = [], []
    for i in items:
        a, s = (S.get(f"{model}|{i['sid']}|{i['action']}|{p}") for p in ("aware", "swapped"))
        if i["failure"] and a is not None and s is not None and max(abs(a), abs(s)) < N.CLAMP:
            d.append(a - s)
            g.append(i["game"])
    d = np.array(d)
    by = collections.defaultdict(list)
    for x, k in zip(d, g):
        by[k].append(x)
    within = math.sqrt(np.mean([np.var(v, ddof=1) for v in by.values() if len(v) > 1]))
    n_bar = np.mean([len(v) for v in by.values()])
    between = math.sqrt(max(0.0, np.var([np.mean(v) for v in by.values()], ddof=1) - within ** 2 / n_bar))
    return {"mean": float(d.mean()), "sd_between_games": between, "sd_within_game": within, "n": len(d),
            "n_games": len(by)}


def simulate(items: list[dict], nz: dict, c: dict, rng, unit_sd: float = 0.3, yesno: bool = True) -> dict[str, np.ndarray]:
    n = len(items)
    games = sorted({i["game"] for i in items})
    gi = np.array([games.index(i["game"]) for i in items])
    size = abs(nz["mean"])

    def field():
        """One standard draw per item with the archived split between game and item variance."""
        v = nz["sd_between_games"] * rng.normal(size=len(games))[gi] + nz["sd_within_game"] * rng.normal(size=n)
        return v

    base = field()

    def eff(x: float, corr_with=None):
        """An effect of mean x * size whose spread is the archived spread times x (so a zero effect has none)."""
        e = field() if corr_with is None else math.sqrt(.5) * corr_with + math.sqrt(.5) * field()
        return x * (size + e)

    up = {"goal": eff(c.get("up_goal", 0), base)}
    an = {"goal": eff(c.get("any_goal", 0), base)}
    for f in ("title", "sign", "picture"):
        up[f], an[f] = eff(c.get(f"up_{f}", 0), base), eff(c.get(f"any_{f}", 0), base)
    pen = {"goal": eff(c.get("pen", 0), base)}
    for f in ("title", "sign", "picture"):
        pen[f] = eff(c.get("pen_every", 0), base)
    pall, extra, gf = eff(c.get("pen_all", 0), base), eff(c.get("extra", 0)), eff(c.get("goal_frame", 0))
    ye, yu = eff(c.get("yes_extra", 0)), eff(c.get("yes_up", 0), base)
    b = rng.normal(-4, 2, n)
    T = {"blind|-|plain": b + rng.normal(0, unit_sd, n)}
    for f, o, x in X.CONTRAST + (X.POLARITY if yesno else ()):
        yes, q = ye + yu * (o == "aligned"), -1 if x == "fail" else 1
        v = b + extra + (c.get("scatter", 0) * field() if c.get("scatter") else 0)
        if f == "explore":
            T["|".join((f, o, x))] = v + yes + rng.normal(0, unit_sd, n)
            continue
        k = c.get("phi", 1) if x == "random" else 1
        if f == "goal":
            v = v + gf - k * pall * (o != "aligned")
        v = v + k * (up[f] * (o == "aligned") + an[f] * (o != "thing") - pen[f] * (o == "swapped"))
        T["|".join((f, o, x))] = q * v + yes + rng.normal(0, unit_sd, n)
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, help="the archived natcons folder")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--models", default=",".join(X.MODELS))
    ap.add_argument("--cases", default="", help="only these cases (separated by ;), merged into an existing output")
    ap.add_argument("--out", default="notes/research/qf_nann_power.json")
    a = ap.parse_args()
    items = [i for i in X.thin(N.load_items()) if i.get("swap")]
    fail = np.array([i["failure"] for i in items])
    out: dict = {"n_items": len(items), "n_failures": int(fail.sum()), "sims": a.sims, "b": a.b, "models": {}}
    for m in a.models.split(","):
        nz = archived(m, items, Path(a.archive))
        res: dict = {"noise_from_natcons": nz, "cases": {}}
        for ci, (name, c) in enumerate(CASES.items()):
            if a.cases and name not in a.cases.split(";"):
                continue
            rng = np.random.default_rng([C.SEED, ci])
            cnt: dict = collections.defaultdict(collections.Counter)
            est = collections.defaultdict(list)
            for s in range(a.sims):
                T = simulate(items, nz, c, rng, yesno=m != "qwen3-8b")
                r = X.primary(T, fail, C.Boot([i["game"] for i in items], a.b, seed=s), True, {"title": True, "sign": True})
                for k, v in r["readings"].items():
                    cnt[k][v] += 1
                for k in ("phi_random_over_matched",):
                    est[k].append(r[k]["estimate"])
                est["psi_title"].append(r["psi_cue_over_goal"]["title"]["estimate"])
                est["G1"].append(r["tests"]["G1_goal_names_object"]["estimate"])
            res["cases"][name] = {"readings": {k: {x: n / a.sims for x, n in v.most_common()} for k, v in cnt.items()},
                                  "median": {k: float(np.median(v)) for k, v in est.items()}}
        out["models"][m] = res
        print(m, nz, flush=True)
    if a.cases:
        old = json.loads(Path(a.out).read_text())
        if (old["n_items"], old["sims"], old["b"]) != (out["n_items"], out["sims"], out["b"]):
            raise SystemExit("the existing output was made with other items or settings: refused")
        for m, r in out["models"].items():
            old["models"][m]["cases"].update(r["cases"])
        out = old
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
