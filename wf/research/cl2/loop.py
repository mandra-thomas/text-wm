"""The closed loop: one episode of one arm, replanned at every step (notes/research/CL2_design.md, section 4).

`Cache` holds every score of an episode by (prompt variant, history, question), so an arm that stands on a history
another arm already visited asks nothing new. `run_arm` is a pure function of the cached scores, the calibration maps
and the episode; the analysis replays it and must get the recorded actions back.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from wf.research.cl import core as C
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import planner as PL
from wf.research.cl2 import prompts as PR
from wf.research.cl2 import world as WO


def hist_key(hist: tuple) -> str:
    """Readable key of a history: l3:01 looked into 3 and saw both, t0.3:0 failed take of object 0 from 3, c3:1 locked,
    f:0 the final step failed."""
    out = []
    for a, o in hist:
        if a[0] == "look":
            out.append(f"l{a[1]}:" + "".join(map(str, sorted(o))))
        elif a[0] == "take":
            out.append(f"t{a[1]}.{a[2]}:{int(o)}")
        elif a[0] == "final":
            out.append(f"f:{int(o)}")
        else:
            out.append(f"c{a[1]}:{int(o)}")
    return " ".join(out)


class Cache:
    """scores[variant][history key] = (list of 18 L or None, list of 18 masses or None)."""

    def __init__(self, scorer, gen: str, family: str = "house", saved: dict | None = None):
        self.scorer, self.gen, self.family, self.scores, self.asked = scorer, gen, family, saved or {}, 0

    def get(self, goal: int, variant: str, hist: tuple, mask: np.ndarray) -> np.ndarray:
        L, M = self.scores.setdefault(variant, {}).setdefault(hist_key(hist), ([None] * len(mask), [None] * len(mask)))
        todo = [i for i in range(len(mask)) if mask[i] and L[i] is None]
        if todo:
            if self.scorer is None:
                raise RuntimeError("replay asked for a score that was never made")
            qs = WO.questions(goal, len(mask) > WO.NQ)
            res = self.scorer.score([PR.messages(goal, variant, hist, qs[i], self.gen, self.family) for i in todo])
            for i, (l, m) in zip(todo, res):
                if not (np.isfinite(l) and np.isfinite(m)):
                    raise SystemExit("non-finite readout")
                L[i], M[i] = l, m
            self.asked += len(todo)
        return np.array([np.nan if x is None else x for x in L], dtype=float)


def lm_predict(arm: A.Arm, cache: Cache, maps: dict, goal: int, gen: str) -> Callable:
    def f(st: WO.State, hist: tuple) -> np.ndarray:
        x = {v: A.calibrate(cache.get(goal, v, hist, m[0])[None, :], maps) for v, m in arm.needs(st).items()}
        P = A.sigmoid(arm.combine(x, st, gen))
        assert np.isfinite(P).all(), f"{arm.name}: an arm used a prediction it did not ask for"
        return P
    return f


def run_arm(spec, predict: Callable, family: str = "house", cf: float = K.C_FAIL, ci: float = K.C_INFO, H: int = K.H,
            KT: int = K.KT) -> dict:
    """{'actions': [[index, observation key]...], 'ret', 'success'}. In the two-stage families the episode ends when X is
    taken: the planner then performs the final step, which the stated rule guarantees, at no step or cost."""
    st = WO.start([spec], H, KT, PR.FAMILIES[family].final)
    hist, looks, acts, ret, ok = C.WC.freeze_hist(spec.prefix), {}, [], 0.0, 0
    while st.t[0] > 0 and st.k[0] > 0:
        a = int(PL.decide(predict(st, hist), st.t, st.k, cf, ci)[0])
        if a == 0:
            acts.append([0, ""])
            break
        act = WO.action_tuple(a, spec.task)
        o = WO.observe(spec, act, looks)
        acts.append([a, hist_key(((act, o),))])
        WO.update(st, 0, act, o, spec.task)
        hist = hist + ((act, o),)
        st.t[0] -= 1
        if act[0] in ("take", "final"):
            st.k[0] -= 1
            ret += 1.0 if o else -cf
            if o:
                ok = 1
                break
        else:
            ret -= ci
    return {"actions": acts, "ret": round(ret, 6), "success": ok}


def visited(spec, actions: list, family: str = "house", H: int = K.H, KT: int = K.KT):
    """The decision states of a recorded episode: ([State with one row], [history])."""
    st = WO.start([spec], H, KT, PR.FAMILIES[family].final)
    hist, looks, S, HI = C.WC.freeze_hist(spec.prefix), {}, [], []
    for a, _ in actions:
        S.append(st.take([0]))
        HI.append(hist)
        if a == 0:
            break
        act = WO.action_tuple(a, spec.task)
        o = WO.observe(spec, act, looks)
        WO.update(st, 0, act, o, spec.task)
        hist = hist + ((act, o),)
        st.t[0] -= 1
        st.k[0] -= int(act[0] in ("take", "final"))
    return S, HI
