"""W8c's two planners on DR3p's paired configuration (LR1, three forced steps, two planner steps, one take), written
for arrays (PB_SC design, section 6). A test checks every decision and value against the frozen code (wf.research.dr3p.policy).

Every history the planners can query is laid out once per episode:
  root takes       (E, 6)          root looks/checks  (E, 12, 4)  outcome distributions (a check uses the first two)
  child takes      (E, 12, 4, 6)   the goal's takes after each look/check and each of its outcomes
"""
from __future__ import annotations

import json

import numpy as np

from wf.research.house import world as W
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C

INFO = [("look", b) for b in range(1, 7)] + [("check", b) for b in range(1, 7)]
TAU = 0.5
TIE = C.TIE


def build_episodes(seed: int, n_per: int) -> dict:
    from wf.research.dr3p import episodes as E
    return E.build("LR1", seed, n_per)


class Plan:
    def __init__(self, rec: dict):
        from wf.research.dr3p import episodes as E
        so = E.specs_of(rec)
        self.stratum = np.array([s for s, _ in so])
        self.share_T = rec["n_T_scanned"] / rec["scanned"]
        self.hist = [C.freeze_hist(sp.prefix) for _, sp in so]
        self.goal = [sp.task for _, sp in so]
        self.n = len(so)
        nT, nL = (self.stratum == "T").sum(), (self.stratum == "L").sum()
        self.w = np.where(self.stratum == "T", self.share_T / nT, (1 - self.share_T) / nL)
        self.root_rows, self.info_rows, self.child_rows = [], [], []
        for g, h in zip(self.goal, self.hist):
            self.root_rows += [(g, h, ("take", g, b)) for b in range(1, 7)]
            for a in INFO:
                self.info_rows.append((g, h, a))
                outs = C.outcomes(a)
                for k in range(4):
                    o = outs[k] if k < len(outs) else None
                    self.child_rows += [None if o is None else (g, h + ((a, o),), ("take", g, b)) for b in range(1, 7)]
        self.child_idx = [i for i, r in enumerate(self.child_rows) if r is not None]
        self.first_look = np.array([self._thr_look(h) for h in self.hist])
        # exact
        self.pi_root = np.array([C.obs_dist("LR1", g, h, a)[0] for g, h, a in self.root_rows]).reshape(-1, 6)
        self.pi_info = self.pad([C.obs_dist("LR1", g, h, a) for g, h, a in self.info_rows])
        ch = np.zeros(len(self.child_rows))
        for i in self.child_idx:
            g, h, a = self.child_rows[i]
            d = C.obs_dist_or_none("LR1", g, h, a)
            ch[i] = 0.0 if d is None else d[0]
        self.pi_child = ch.reshape(-1, 12, 4, 6)
        self.reach = self.pi_info > 0                             # outcomes that can really happen
        self.oracle = self.value(*self.voi(self.pi_root, self.pi_info, self.pi_child))

    @staticmethod
    def pad(ds) -> np.ndarray:
        out = np.zeros((len(ds), 4))
        for i, d in enumerate(ds):
            out[i, :len(d)] = d
        return out.reshape(-1, 12, 4)

    @staticmethod
    def _thr_look(h) -> int:
        looks = {b: 0 for b in range(1, 7)}
        for a, _ in h:
            if a[0] == "look":
                looks[a[1]] += 1
        m = min(looks.values())
        return min(b for b in looks if looks[b] == m) - 1

    # each planner returns (first action index: 0-5 take box, 6-17 INFO; box taken after each info outcome)
    def voi(self, root, info, child):
        best_child = child.max(-1)                                     # (E,12,4)
        v = np.where(info > C.PRUNE, info * best_child, 0.0).sum(-1)   # (E,12)
        q = np.concatenate([root, v], 1)
        top = q.max(1, keepdims=True)
        first = (q >= top - TIE).argmax(1)                             # priority: takes, looks, checks, lowest box
        return first, (child >= child.max(-1, keepdims=True) - TIE).argmax(-1)

    def thr(self, root, info, child):
        r = np.round(root, 12)
        take = r.max(1) >= TAU
        first = np.where(take, r.argmax(1), 6 + self.first_look)
        return first, np.round(child, 12).argmax(-1)

    def value(self, first, box) -> np.ndarray:
        """Exact expected success of the policy, per episode."""
        e = np.arange(self.n)
        vt = np.take_along_axis(self.pi_child, box[..., None], -1)[..., 0]      # (E,12,4)
        vi = (self.pi_info * vt).sum(-1)
        return np.where(first < 6, self.pi_root[e, np.minimum(first, 5)], vi[e, np.maximum(first - 6, 0)])

    def regret(self, first, box) -> dict:
        r = self.oracle - self.value(first, box)
        of = self.voi(self.pi_root, self.pi_info, self.pi_child)[0]
        L, T = self.stratum == "L", self.stratum == "T"
        return {"regret": float(100 * (self.w * r).sum()), "regret_L": float(100 * r[L].mean()),
                "regret_T": float(100 * r[T].mean()), "premature_L": float((first[L] < 6).mean()),
                "take_first_T": float((first[T] < 6).mean()), "agree": float((self.w * (first == of)).sum())}

    def evaluate(self, root, child, info=None) -> dict:
        """Both planners with the given take predictions; looks and checks exact unless `info` is given."""
        info = self.pi_info if info is None else info
        return {"voi": self.regret(*self.voi(root, info, child)), "thr": self.regret(*self.thr(root, info, child))}


def save_episodes(path, rec):
    json.dump(rec, open(path, "w"), sort_keys=True)


__all__ = ["Plan", "build_episodes", "INFO", "PL", "W"]
