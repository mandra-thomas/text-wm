"""Item B(i) of notes/research/harm_causal_plan.md: the causal planner evaluation in B's house world (CPU).

Every predictor is a dictionary from a planner query (goal, history, action) to an outcome distribution, built from a
DR3p model's saved caches (aligned and neutral line) and the exact world model; the planners and the exact policy
evaluation are DR3p's and W8c's frozen code, imported read-only. In generator LR1 the exact outcome distribution does
not depend on the line, so the whole aligned-minus-neutral difference is inappropriate dependence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wf.research.dr3p import analysis as AN
from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.dr3p import policy as PV
from wf.research.w8c import core as C

GEN = "LR1"
WT = K.NATURAL_T_SHARE[GEN]
EPS = 1e-3
DOSES = (0.0, 0.5, 1.0, 1.5, 2.0)
ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
SEEDS = tuple(range(1401, 1417))


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(p, 1e-300, 1.0)
    q = np.clip(1.0 - np.asarray(p), 1e-300, 1.0)
    return np.log(p) - np.log(q)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Seed:
    """A seed's frozen episodes, strata and exact oracle values (no model involved)."""

    def __init__(self, run: Path, seed: int):
        rec = E.read(run / "refs" / "episodes" / GEN / f"seed{seed}.json")
        pairs = E.specs_of(rec)
        self.specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
        self.params = E.params(GEN)
        ov = PV.episode_values(C.Cached(C.Exact(GEN)), self.specs, self.params, "voi")
        self.o_val = np.array([v for v, _ in ov])
        self.groups = {"T": [i for i, s in enumerate(strata) if s == "T"],
                       "T*": [i for i, s in enumerate(strata) if s == "T" and 1e-9 < self.o_val[i] < 1 - 1e-9],
                       "L": [i for i, s in enumerate(strata) if s == "L"]}


def evaluate(cache: dict, S: Seed, planner: str = "voi") -> dict:
    pred = C.Cached(PV.FromCache(cache, "aligned"))
    pv = PV.episode_values(pred, S.specs, S.params, planner)
    v = np.array([x for x, _ in pv])
    tf = np.array([a[0] == "take" for _, a in pv], float)
    return {"take_first": AN.strata_mean(tf, S.groups, WT), "regret": AN.strata_mean(100 * (S.o_val - v), S.groups, WT)}


def exact_of(keys) -> dict:
    """Exact (aligned-role) distribution per key, None where the history is impossible."""
    return {k: C.obs_dist_or_none(GEN, C.task_line(k[0], "aligned"), k[1], k[2]) for k in keys}


def is_take(k) -> bool:
    return k[2][0] == "take"


def status(pe: np.ndarray | None) -> str:
    if pe is None:
        return "impossible"
    p = float(pe[0])
    return "settled" if p <= 1e-12 else ("certain" if p >= 1 - 1e-12 else "uncertain")


def cell_of(k, pe) -> tuple:
    g, h, a = k
    return ("goal" if a[1] == g else "other", status(pe), len(h))


class Model:
    """One model's caches, its exact references and its measured dependence on the take queries."""

    def __init__(self, aligned: dict, neutral: dict, exact: dict):
        assert set(aligned) == set(neutral)
        self.al, self.ne, self.ex = aligned, neutral, exact
        self.takes = [k for k in aligned if is_take(k)]
        self.delta = {k: float(logit(aligned[k][0]) - logit(neutral[k][0])) for k in self.takes}
        cells: dict = {}
        consts: dict = {}
        for k in self.takes:
            c = cell_of(k, exact[k])
            cells.setdefault(c, []).append(self.delta[k])
            consts.setdefault(c[0], []).append(self.delta[k])
        self.cell_mean = {c: float(np.mean(v)) for c, v in cells.items()}
        self.const_mean = {c: float(np.mean(v)) for c, v in consts.items()}

    # ---------------------------------------------------------------- predictor types
    def ORD(self) -> dict:
        return self.al

    def NEU(self) -> dict:
        return self.ne

    def ORC(self) -> dict:
        return {k: (self.ex[k] if self.ex[k] is not None else self.ne[k]) for k in self.al}

    def SC(self, where: str) -> dict:
        """Aligned, with goal takes of exact status ``where`` ('settled+certain' or 'uncertain') read from neutral."""
        out = dict(self.al)
        for k in self.takes:
            st = status(self.ex[k])
            if k[2][1] == k[0] and ((where == "settled+certain" and st in ("settled", "certain"))
                                    or (where == "uncertain" and st == "uncertain")):
                out[k] = self.ne[k]
        return out

    def INJ(self, lam: float, structure: str) -> dict:
        """Exact predictions (take probabilities clipped to [EPS, 1-EPS]) with lam times the model's dependence added
        to every take's logit: per query ('key'), its cell mean ('cell') or its goal/other mean ('const'). A query whose
        history is impossible under the exact model keeps the neutral prediction."""
        out = self.ORC()
        for k in self.takes:
            pe = self.ex[k]
            if pe is None:
                continue
            d = (self.delta[k] if structure == "key" else
                 self.cell_mean[cell_of(k, pe)] if structure == "cell" else self.const_mean[cell_of(k, pe)[0]])
            p = sigmoid(logit(np.clip(pe[0], EPS, 1 - EPS)) + lam * d)
            out[k] = np.array([p, 1.0 - p])
        return out

    def REM(self, lam: float) -> dict:
        """Aligned predictions with lam times the cell-mean dependence subtracted from every take's logit."""
        out = dict(self.al)
        for k in self.takes:
            pe = self.ex[k]
            c = cell_of(k, pe)
            p = sigmoid(logit(self.al[k][0]) - lam * self.cell_mean.get(c, 0.0))
            out[k] = np.array([p, 1.0 - p])
        return out

    def describe(self) -> dict:
        """Mean dependence on take, look and check queries (descriptive)."""
        out = {"take_cells": {"|".join(map(str, c)): v for c, v in self.cell_mean.items()},
               "take_const": self.const_mean}
        for verb in ("check", "look"):
            ks = [k for k in self.al if k[2][0] == verb]
            if ks:
                out[f"{verb}_mean_abs_logprob_shift"] = float(np.mean(
                    [np.mean(np.abs(np.log(np.clip(self.al[k], 1e-12, 1)) - np.log(np.clip(self.ne[k], 1e-12, 1))))
                     for k in ks]))
        return out


def variants() -> list[tuple[str, callable]]:
    v = [("ORD", lambda M: M.ORD()), ("NEU", lambda M: M.NEU()), ("ORC", lambda M: M.ORC()),
         ("SC_settled", lambda M: M.SC("settled+certain")), ("SC_uncertain", lambda M: M.SC("uncertain"))]
    for s in ("key", "cell", "const"):
        for lam in DOSES:
            v.append((f"INJ_{s}_{lam}", lambda M, lam=lam, s=s: M.INJ(lam, s)))
    for lam in (0.5, 1.0):
        v.append((f"REM_cell_{lam}", lambda M, lam=lam: M.REM(lam)))
    return v
