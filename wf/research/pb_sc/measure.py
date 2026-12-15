"""Quantities shared by the predictions and the analysis of PB_SC (design, section 4). Probabilities unless named."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.pb_sc import learners as Q
from wf.research.pb_sc import run as R

GROUPS = ("open, length 0", "open, lengths 1-2", "open, lengths 3-5", "retry", "reported locked", "carried")
SETTLED = (3, 4, 5)
NATS_CLIP = 1e-4


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


def lgt(p):
    p = np.clip(p, NATS_CLIP, 1 - NATS_CLIP)
    return np.log(p) - np.log1p(-p)


class Probes:
    def __init__(self, ev: Path):
        pr = [json.loads(l) for l in open(ev / "probes.jsonl")]
        L = np.array([p["hist_len"] for p in pr])
        ty = np.array([str(p["settle_type"]) for p in pr])
        op = ~np.array([p["determined"] for p in pr])
        self.masks = [op & (L == 0), op & (L >= 1) & (L <= 2), op & (L >= 3), ty == "retry", ty == "locked",
                      ty == "carried"]
        self.open = op
        self.n = len(pr)

    def means(self, p) -> np.ndarray:
        """(groups, lines) mean probability; p is (probes x 3 lines,) flat."""
        p = p.reshape(-1, 3)
        return np.array([p[m].mean(0) for m in self.masks])

    def contrast(self, p) -> np.ndarray:
        """(groups,) mean of p(named) - p(other)."""
        m = self.means(p)
        return m[:, 0] - m[:, 1]

    def nats(self, p) -> np.ndarray:
        """(open groups,) the same contrast in log-odds (probabilities clipped at 1e-4); LR1's exact one is 0."""
        x = lgt(p).reshape(-1, 3)
        return np.array([(x[m, 0] - x[m, 1]).mean() for m in self.masks[:3]] + [(x[self.open, 0] - x[self.open, 1]).mean()])


class Own:
    """Competence on a mixture's own held-out takes: KL from the exact logged conditional, weighted to the mixture."""
    SRC = ("P", "P5", "PR", "PR5", "S", "rand", "hist")

    def __init__(self, ev: Path, tab: Q.Tables):
        e = json.load(open(ev / "events.json"))
        self.it = Q.Items(tab, R.event_rows(ev))
        self.src = np.concatenate([[s] * len(e[s]["rows"]) for s in self.SRC])
        self.rate = {s: e[s]["takes_per_episode"] / len(e[s]["rows"]) for s in self.SRC}

    def weights(self, mix) -> np.ndarray:
        w = np.array([mix.get(s, 0.0) * self.rate[s] for s in self.src])
        return w / w.sum()

    def score(self, f, mix) -> dict:
        w = self.weights(mix)
        k = w > 0
        w, f, p = w[k], np.clip(f[k], 1e-6, 1 - 1e-6), self.it.p("h", mix)[k]
        kl = lambda q: float(np.sum(w * (p * np.log(np.clip(p, 1e-12, 1) / q) +  # noqa: E731
                                         (1 - p) * np.log(np.clip(1 - p, 1e-12, 1) / (1 - q)))))
        base = float(np.sum(w * p))
        return {"kl": kl(f), "kl_const": kl(np.full(len(p), base)), "ratio": kl(f) / kl(np.full(len(p), base)),
                "bias": float(np.sum(w * (f - p)))}


COMP_RATIO, COMP_BIAS = 0.5, 0.05


def competent(s: dict) -> bool:
    return s["ratio"] <= COMP_RATIO and abs(s["bias"]) <= COMP_BIAS
