"""W5 analysis, version 2 (design sections 5 and 6). EXPLORATORY: estimates and intervals, no test readings.

Error of a model on a query: squared difference between the model's success probability and an exact reference
(primary scale, bounded), and the Bernoulli KL divergence with probabilities clipped at 1e-3 and at 1e-6 (reported
beside it). Every query is scored on the task line its episode actually had.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.w5 import policies as PO
from wf.research.w5 import probes as PB

ROLES = ("aligned", "other", "neutral")
SEEDS = (0, 1, 2)
# arm -> name of its own exact reference in the stored probe refs ("int": selection-free)
OWN = {"rand": "int", "S5": "int", "S": "int", "PR": "int", "Q": "int", "P": "obs_P", "P5": "obs_P5", "M25": "obs_M25",
       "M50": "obs_M50", "M75": "obs_M75", "H4": "obs_H4", "M25_w5": "obs_M25"}
ARMS = ("rand", "S5", "S", "PR", "Q", "P5", "P", "M25", "M50", "M75", "H4")
SELECTION_FREE = ("rand", "S5", "S", "PR", "Q")
HOME = {"rand": "hist_rand", "S5": "hist_S5", "S": "hist_S", "Q": "hist_P"}       # an arm's own training histories
COVERAGE_PAIRS = (("rand", "S"), ("S5", "S"), ("rand", "S5"), ("Q", "S"))
UNINFORMATIVE_RATIO = 1.5   # a set is flagged when the cue-only error is at most this times the median selection-free error


def sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def logit(p):
    return None if p <= 0 or p >= 1 else math.log(p) - math.log1p(-p)


def kl(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def read_scores(path) -> dict:
    out = defaultdict(dict)
    if not Path(path).exists():
        return out
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("tag_mode", "none") == "none":
            out[r["probe_id"]][r["role"]] = r
    return out


def refs(rec: dict) -> dict:
    return rec["cues"][PB.true_role(rec)]["ref"]


def own_ref(arm: str, rec: dict) -> float:
    return refs(rec)[OWN[arm]]


def mu_ref(rec: dict) -> float:
    return refs(rec)[PB.OBS_NAME[rec["mu"]]]


def query_probs(scores: dict, probes: list):
    """Model probabilities on a set's queries (in order), or None if any is missing."""
    out = []
    for r in probes:
        row = scores.get(r["probe_id"], {}).get(PB.true_role(r))
        if row is None:
            return None
        out.append(sig(row["L_full"]))
    return np.array(out)


def cell(arm: str, probes: list, p: np.ndarray) -> dict:
    pi = np.array([refs(r)["int"] for r in probes]); po = np.array([own_ref(arm, r) for r in probes])
    sq = (p - pi) ** 2
    k6 = np.array([kl(a, b) for a, b in zip(pi, p)])
    li = [abs(logit(min(max(b, 1e-9), 1 - 1e-9)) - logit(a)) for a, b in zip(pi, p) if logit(a) is not None]
    top = max(1, len(sq) // 100)
    m = {"sq_int": sq.mean(), "kl6_int": k6.mean(), "kl3_int": np.mean([kl(a, b, 1e-3) for a, b in zip(pi, p)]),
         "sq_own": ((p - po) ** 2).mean(), "sq_star": ((po - pi) ** 2).mean(),
         "bias": (p - pi).mean(), "selection": (po - pi).mean(), "residual": (p - po).mean(),
         "flip_up": ((p > 0.5) & (pi <= 0.5)).mean(), "flip_down": ((p <= 0.5) & (pi > 0.5)).mean(),
         "abs_logodds": np.mean(li) if li else float("nan"), "kl6_top1pct_share": np.sort(k6)[-top:].sum() / max(k6.sum(), 1e-12)}
    if probes[0]["set"].startswith("dep_"):
        pm = np.array([mu_ref(r) for r in probes]); pt = np.array([refs(r)["takeover"] for r in probes])
        e = np.array([r["hist_len"] == 0 for r in probes])
        m.update({"sq_mu": ((p - pm) ** 2).mean(), "sq_takeover": ((p - pt) ** 2).mean(),
                  "kl6_mu": np.mean([kl(a, b) for a, b in zip(pm, p)])})
        for name, mask in (("empty", e), ("nonempty", ~e)):
            if mask.any():
                m[f"sq_int_{name}"] = sq[mask].mean(); m[f"sq_mu_{name}"] = ((p - pm) ** 2)[mask].mean()
    return {k: float(v) for k, v in m.items()}


def ci(ds) -> dict:
    ds = [float(d) for d in ds]
    out = {"n": len(ds), "per_seed": ds}
    if ds:
        out["mean"] = float(np.mean(ds))
    if len(ds) >= 2:
        se = float(np.std(ds, ddof=1)) / math.sqrt(len(ds)); t = float(stats.t.ppf(0.975, len(ds) - 1))
        out.update({"lo": out["mean"] - t * se, "hi": out["mean"] + t * se})
    return out


def query_boot(e1: np.ndarray, e2: np.ndarray, paired: bool, n: int = 2000) -> list:
    """95% bootstrap interval over queries for the difference of seed-averaged per-query errors."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(e1), len(e1)); j = i if paired else rng.integers(0, len(e2), len(e2))
        out.append(e1[i].mean() - e2[j].mean())
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


class Table:
    """Model probabilities P[(arm, seed, set)] and the query sets."""

    def __init__(self, sets: dict):
        self.sets, self.P = sets, {}

    def add(self, arm, seed, scores):
        for ps, pr in self.sets.items():
            p = query_probs(scores, pr)
            if p is not None:
                self.P[(arm, seed, ps)] = p

    def seeds(self, *cells):
        return [s for s in SEEDS if all((a, s, ps) in self.P for a, ps in cells)]

    def sq(self, arm, seed, ps, ref="int"):
        r = np.array([refs(x)[ref] if ref in ("int", "takeover") else (mu_ref(x) if ref == "mu" else own_ref(arm, x))
                      for x in self.sets[ps]])
        return (self.P[(arm, seed, ps)] - r) ** 2

    def contrast(self, c1, c2, ref1="int", ref2="int") -> dict:
        """Seed-paired difference of mean squared error, c = (arm, set); plus the query bootstrap and log ratio."""
        ss = self.seeds(c1, c2)
        if not ss:
            return {"n": 0}
        a = [self.sq(c1[0], s, c1[1], ref1) for s in ss]; b = [self.sq(c2[0], s, c2[1], ref2) for s in ss]
        out = ci([x.mean() - y.mean() for x, y in zip(a, b)])
        out["first"], out["second"] = float(np.mean([x.mean() for x in a])), float(np.mean([y.mean() for y in b]))
        out["query_ci"] = query_boot(np.mean(a, 0), np.mean(b, 0), c1[1] == c2[1])
        # competence beside every contrast: squared error of each arm against a perfect learner of its OWN data
        out["own_first"] = float(np.mean([self.sq(c1[0], s, c1[1], "own").mean() for s in ss]))
        out["own_second"] = float(np.mean([self.sq(c2[0], s, c2[1], "own").mean() for s in ss]))
        out["log_ratio"] = ci([math.log(max(x.mean(), 1e-9) / max(y.mean(), 1e-9)) for x, y in zip(a, b)])
        return out


def excludes_zero(c: dict) -> int:
    """+1 / -1 when both the seed interval and the query interval exclude zero on that side, else 0."""
    if "lo" not in c:
        return 0
    if c["lo"] > 0 and c["query_ci"][0] > 0:
        return 1
    if c["hi"] < 0 and c["query_ci"][1] < 0:
        return -1
    return 0


def history_shift(T: Table) -> dict:
    """E1. Predictor fixed, one query rule: error on mu's histories minus error on the random tester's histories."""
    return {f"{arm}|{mu}": T.contrast((arm, "hist_" + mu), (arm, "hist_rand"))
            for arm in ARMS for mu in PB.MU if mu != "rand"}


def evaluation_selection(T: Table) -> dict:
    """E2. P model against S model on mu's own takes, under three references, and whether the comparison reverses."""
    out = {}
    for mu in PB.MU:
        ps = "dep_" + mu
        if ps not in T.sets:
            continue
        r = {ref: T.contrast(("P", ps), ("S", ps), ref, ref) for ref in ("int", "takeover", "mu")}
        r["reversal"] = excludes_zero(r["int"]) * excludes_zero(r["mu"]) == -1
        pr = T.sets[ps]
        r["exact"] = {"query_selection": float(np.mean([mu_ref(x) - refs(x)["takeover"] for x in pr])),
                      "history_selection": float(np.mean([refs(x)["takeover"] - refs(x)["int"] for x in pr]))}
        out[mu] = r
    return out


def coverage_crossover(T: Table) -> dict:
    """E3. Two selection-free arms on each other's training histories. 'crossover' only if each arm is better at
    home by both intervals."""
    out = {}
    for a, b in COVERAGE_PAIRS:
        at_a = T.contrast((a, HOME[a]), (b, HOME[a])); at_b = T.contrast((a, HOME[b]), (b, HOME[b]))
        out[f"{a} vs {b}"] = {"on_first_home": at_a, "on_second_home": at_b,
                              "crossover": excludes_zero(at_a) == -1 and excludes_zero(at_b) == 1}
    return out


def learned_selection(T: Table, arm: str, ps: str) -> dict:
    """Share of the arm's own exact selection the model shows: least-squares slope, through the origin, of
    (model minus interventional) on (own reference minus interventional). 1 = all of it, 0 = none."""
    x = np.array([own_ref(arm, r) - refs(r)["int"] for r in T.sets[ps]])
    pi = np.array([refs(r)["int"] for r in T.sets[ps]])
    if (x ** 2).mean() < 1e-4:
        return {"n": 0}
    return ci([float(x @ (T.P[(arm, s, ps)] - pi) / (x @ x)) for s in SEEDS if (arm, s, ps) in T.P])


def diversity_reading(realised: dict, competence: dict) -> str:
    """How H4 minus M25 may be read (design section 5, E4); fixed before any score. `competence` is the same contrast
    for error against each arm's OWN reference."""
    d, c = excludes_zero(realised), excludes_zero(competence)
    if d == 0:
        return "not separated"
    if c == d:
        return "confounded with competence"
    half = 0.5 * abs(realised["mean"])
    if max(abs(x) for x in (competence["lo"], competence["hi"], *competence["query_ci"])) <= half:
        return "diverse better, competence matched" if d < 0 else "diverse worse, competence matched"
    return "competence not shown to match"


def heterogeneity(T: Table) -> dict:
    """E4. H4 (25% privileged + three selection-free policies) against M25 (25% privileged + S) and the other arms:
    realised interventional error, the error a perfect learner of each arm's pooled data would have, and the gap."""
    out = {}
    for ps in T.sets:
        ex = {a: float(np.mean([(own_ref(a, x) - refs(x)["int"]) ** 2 for x in T.sets[ps]])) for a in ARMS}
        d = {b: T.contrast(("H4", ps), (b, ps)) for b in ("M25", "M50", "M75", "P", "S", "S5", "rand")}
        comp = T.contrast(("H4", ps), ("M25", ps), "own", "own")
        out[ps] = {"exact_error": ex, "H4_minus": d, "exact_H4_minus_M25": ex["H4"] - ex["M25"], "competence": comp,
                   "reading": diversity_reading(d["M25"], comp) if d["M25"].get("n", 0) >= 2 else "incomplete",
                   "learned_selection": {a: learned_selection(T, a, ps) for a in ("H4", "M25", "M50", "M75", "P")
                                         if any((a, s, ps) in T.P for s in SEEDS)}}
    return out


# ---------------------------------------------------------------------- cue-only control


def cue_key(rec: dict) -> tuple:
    obj, b = rec["query"][1], rec["query"][2]
    seen = settled = unlocked = False
    for a, o in rec["hist"]:
        if a[0] == "look" and a[1] == b and obj in o:
            seen = True
        if a[0] == "take" and a[1] == obj and (o or a[2] == b):
            settled = True
        if a[0] == "check" and a[1] == b:
            settled, unlocked = settled or bool(o), unlocked or not o
    return (PB.true_role(rec), seen, settled, unlocked)


def cue_only(probes: list) -> float:
    """Squared error of a lookup on surface cues, two-fold cross-fitted within the set."""
    e = []
    for fold in (0, 1):
        fit, test = probes[1 - fold::2], probes[fold::2]
        tab = defaultdict(list)
        for r in fit:
            tab[cue_key(r)].append(refs(r)["int"])
        base = float(np.mean([refs(r)["int"] for r in fit]))
        e += [(float(np.mean(tab[cue_key(r)])) - refs(r)["int"]) ** 2 if cue_key(r) in tab else (base - refs(r)["int"]) ** 2
              for r in test]
    return float(np.mean(e))


def cue_control(T: Table) -> dict:
    out = {}
    for ps, pr in T.sets.items():
        errs = [float(np.mean([T.sq(a, s, ps).mean() for s in SEEDS if (a, s, ps) in T.P])) for a in SELECTION_FREE
                if any((a, s, ps) in T.P for s in SEEDS)]
        c = cue_only(pr)
        med = float(np.median(errs)) if errs else None
        ctx = {(PB.true_role(r), json.dumps(r["hist"]), tuple(r["query"])) for r in pr}
        out[ps] = {"cue_only": c, "median_selection_free": med, "distinct_contexts": len(ctx), "n": len(pr),
                   "flag_uninformative": None if med is None else bool(c <= UNINFORMATIVE_RATIO * med)}
    return out
