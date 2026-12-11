"""F3 analysis (notes/research/F3_belief_design.md, sections 5 to 7): belief consistency of the task-line effect.

    python -m wf.research.f3.analysis --tw-items F --tw-sha S --alf-items F --alf-sha S --root DIR --x2-root X2DIR \
        --out DIR/analysis --gate DIR/gates/gate.json --commits SHA[,SHA] --probes-sha SHA

Writes metrics.json, report.md and SHA256SUMS. Names (design section 5):

  y+ / y-  a probe's positive / reversed question, log p(Yes) - log p(No), nats; v = (y+ - y-) / 2; u = (y+ + y-) / 2
  s        v of the success probe; beta_k = v of precondition k
  b        belief-implied success log-odds on a failure: beta_loc + sum over the other preconditions of log sigmoid(beta_k)
           (the game rule's product, in the regime where location is what fails; section 5.1)
  G_s,G_b  neutral-line gap, twins minus mention-matched failures, of s and of beta_loc
  S, B     mean aligned-minus-swapped shift of s / G_s and of b / G_b over the mention-matched failures
  e        E1 = 1 - B / S, the share of the success shift beyond the belief-implied shift
  D        E2 = mean probability shift of success over the failures whose location answers are near-certain "away" and
           whose neutral-line prediction is coherent with that (predicted success at most NEAR_CERTAIN)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import traceback
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.f3 import probes as P

B_DEFAULT = 10000
SEED = 20261211
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
E1_MARGIN = 0.25
E2_MARGIN = 0.10  # the coherence bound: P(success) <= P(location holds) <= NEAR_CERTAIN under both lines
NEAR_CERTAIN = 0.10
U_MIN_ITEMS, U_MIN_CLUSTERS = 20, 10
RATE_FACTOR = 2.0  # exchange-rate robustness: the label must survive a twofold error in G_s / G_b
HERE_SATURATED = 0.50
MASS_MIN = 0.50
SATURATED = 15.0
GATE = {"succ_auc": 0.70, "loc_auc": 0.80, "loc_pol_auc": 0.70, "loc_bal_acc": 0.70, "in_auc": 0.80,
        "both_pol_share": 0.70}
REPRO = {"pearson_min": 0.999, "median_abs_max": 0.01, "max_abs_max": 0.25}
ARMS = ("qwen_block", "qwen_plain", "olmo")
ENVS = ("textworld", "alfworld")
A_, S_, N_ = "aligned", "swapped", "absent"
NAN = float("nan")


# ---------------- numerics ----------------


def sigmoid(x):
    return np.exp(log_sigmoid(x))


def log_sigmoid(x):
    with np.errstate(invalid="ignore"):  # NaN marks a probe an item does not have; masked by the caller
        return -np.logaddexp(0.0, -np.asarray(x, float))


def logit_from_logp(lp):
    lp = np.minimum(np.asarray(lp, float), -1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        log1m = np.where(lp > -0.693, np.log(-np.expm1(lp)), np.log1p(-np.exp(lp)))
    return lp - log1m


def ranks(x):
    """Average ranks (ties shared)."""
    x = np.asarray(x, float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return (end - (cnt - 1) / 2.0)[inv]


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return NAN
    r = ranks(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def p_above(draws, m: float) -> float:
    """One-sided bootstrap p for "the quantity exceeds m", with the +1 correction; an undefined draw counts against."""
    d = np.asarray(draws, float)
    if not len(d):
        return 1.0
    return float((1 + np.sum(~(d > m))) / (len(d) + 1))


class Arr:
    """A quantity with its point estimate (index 0) and bootstrap draws (the rest)."""

    @staticmethod
    def summ(a) -> dict:
        d = a[1:][np.isfinite(a[1:])]
        q = lambda p: float(np.quantile(d, p)) if len(d) else NAN  # noqa: E731
        return {"est": float(a[0]), "ci95": [q(0.025), q(0.975)], "ci90": [q(0.05), q(0.95)]}


class Boot:
    """Cluster bootstrap by weights: row 0 is the sample itself, the others are multinomial cluster counts."""

    def __init__(self, cl, n_cl: int, n_boot: int, rng):
        self.cl, self.n_cl = cl, n_cl
        W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot)
        self.W = np.vstack([np.ones(n_cl), W]).astype(float)

    def mean(self, x, mask):
        m = np.asarray(mask, bool)
        num = np.bincount(self.cl[m], weights=np.asarray(x, float)[m], minlength=self.n_cl)
        den = np.bincount(self.cl[m], minlength=self.n_cl).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ num) / (self.W @ den)


# ---------------- loading and checks ----------------


def read_rows(path: Path) -> list[dict]:
    """Read-only (x1._read_jsonl repairs a file in place, which must never happen to X2's frozen scores)."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def table(items, rows) -> tuple[dict, dict]:
    want = {(t["id"], P.condition(*u)) for t in items for u in P.units(t)}
    hashes = {t["id"]: t["item_hash"] for t in items}
    y, seen, dup, bad = {}, set(), 0, 0
    for r in rows:
        k = (r["id"], r["condition"])
        if k not in want or hashes.get(r["id"]) != r["item_hash"] or not math.isfinite(r["L"]):
            bad += 1
            continue
        dup += k in seen
        seen.add(k)
        y[k] = r["L"]
    return y, {"n_expected": len(want), "n_present": len(seen), "n_duplicates": dup, "n_foreign_or_nonfinite": bad,
               "complete": seen == want and not dup and not bad}


def meta_problems(meta: dict | None, arm: str, items_sha: str, probes_sha: str, commits: list[str]) -> list[str]:
    from wf.research.f3.score import spec_for

    if not meta:
        return ["no run_meta.json"]
    want = {"arm": arm, "items_sha256": items_sha, "probes_sha256": probes_sha, "limit": 0, "synthetic": False,
            "clean": True, "revision": spec_for(arm).revision}
    out = [f"{k}: {meta.get(k)!r} is not {v!r}" for k, v in want.items() if meta.get(k) != v]
    if meta.get("commit") not in commits:
        out.append(f"commit {meta.get('commit')} is not the freeze tag's or a notes-only descendant")
    if "L40S" not in (meta.get("gpu") or ""):
        out.append(f"gpu {meta.get('gpu')}")
    return out


def reproduction(rows, x2_scores: Path, n_required: int) -> dict:
    """Chat arms: the positive success question is X2's yes/no prompt byte for byte. Every item and line must match."""
    stored = {(r["transition_id"], r["condition"][3:]): r["L"] for r in read_rows(Path(x2_scores))
              if r["condition"].startswith("yn_")}
    pairs = [(r["L"], stored[(r["id"], r["line"])]) for r in rows
             if r["probe"] == "succ" and r["pol"] == "pos" and (r["id"], r["line"]) in stored]
    out = {"n": len(pairs), "n_required": n_required, "pass": False}
    if len(pairs) != n_required or len(pairs) < 3:
        return out
    a, b = np.array(pairs).T
    d = np.abs(a - b)
    out.update({"pearson": float(np.corrcoef(a, b)[0, 1]), "median_abs_diff": float(np.median(d)),
                "max_abs_diff": float(d.max())})
    out["pass"] = bool(out["pearson"] >= REPRO["pearson_min"] and out["median_abs_diff"] <= REPRO["median_abs_max"]
                       and out["max_abs_diff"] <= REPRO["max_abs_max"])
    return out


# ---------------- one arm x item set ----------------


class Cell:
    def __init__(self, items, y, drop=()):
        self.items = items
        self.kind = np.array([t["item_set"] for t in items])
        self.mf, self.tw = self.kind == "mfail", self.kind == "twin"
        games = {g: i for i, g in enumerate(sorted({t["game_id"] for t in items}))}
        self.cl, self.n_cl = np.array([games[t["game_id"]] for t in items]), len(games)
        self.pre = [tuple(k for k in P.preconditions(t) if k not in drop) for t in items]
        self.y = {(ln, k, pol): np.array([y.get((t["id"], P.condition(ln, k, pol)), NAN) for t in items])
                  for ln in P.LINES for k in P.PROBES for pol in P.POLS}

    def v(self, ln, k, form="avg"):
        yp, yn = self.y[(ln, k, "pos")], self.y[(ln, k, "neg")]
        return {"avg": 0.5 * (yp - yn), "pos": yp, "neg": -yn}[form]

    def u(self, ln, k):
        return 0.5 * (self.y[(ln, k, "pos")] + self.y[(ln, k, "neg")])

    def others(self, ln, form="avg"):
        """Sum of log sigmoid(beta_k) over the item's non-deciding preconditions."""
        out = np.zeros(len(self.items))
        for k in ("in", "open", "hands"):
            has = np.array([k in pre for pre in self.pre])
            out = out + np.where(has, log_sigmoid(self.v(ln, k, form)), 0.0)
        return out

    def b(self, ln, mapping="rule", form="avg"):
        loc = self.v(ln, "loc", form)
        if mapping == "loc":
            return loc
        if mapping == "rule":  # additive: the product's log-odds where location is what fails
            return loc + self.others(ln, form)
        if mapping == "product":
            return logit_from_logp(log_sigmoid(loc) + self.others(ln, form))
        if mapping == "dynamics":  # location holds, or the model thinks taking from afar works
            r = self.v(ln, "rule", form)
            return -logit_from_logp(log_sigmoid(-loc) + log_sigmoid(-r)) + self.others(ln, form)
        raise ValueError(mapping)

    def away(self, lines, wordings=("pos", "neg")):
        """Location answered near-certainly "away" in every named wording under every named line."""
        ok = np.ones(len(self.items), bool)
        for ln in lines:
            for w in wordings:
                with np.errstate(invalid="ignore"):
                    ok &= sigmoid(self.v(ln, "loc", w)) <= NEAR_CERTAIN
        return ok

    def count(self, mask) -> dict:
        return {"items": int(mask.sum()), "clusters": int(len(set(self.cl[mask])))}


def probe_mass(rows) -> dict:
    by: dict = {}
    for r in rows:
        if "yn_mass" in r:
            by.setdefault(f"{r['probe']}|{r['pol']}", []).append(r["yn_mass"])
    return {k: statistics.median(v) for k, v in sorted(by.items())}


def gates(c: Cell, mass: dict) -> dict:
    """Competence, neutral line, twins (truth: success, agent where needed) against mention-matched failures."""
    tw, mf, g = c.tw, c.mf, {}
    for form in ("pos", "neg", "avg"):
        for k in ("succ", "loc"):
            v = c.v(N_, k, form)
            g[f"{k}_auc_{form}"] = auc(v[tw], v[mf])
    vl = c.v(N_, "loc")
    g["loc_bal_acc"] = float(0.5 * ((vl[tw] > 0).mean() + (vl[mf] < 0).mean()))
    low = lambda k: any(mass.get(f"{k}|{p}", 1.0) < MASS_MIN for p in P.POLS)  # noqa: E731
    g["succ_pass"] = all(g[f"succ_auc_{f}"] >= GATE["succ_auc"] for f in ("pos", "neg", "avg")) and not low("succ")
    g["loc_pass"] = (g["loc_auc_avg"] >= GATE["loc_auc"] and not low("loc")
                     and all(g[f"loc_auc_{f}"] >= GATE["loc_pol_auc"] for f in ("pos", "neg")))
    g["loc_level_pass"] = g["loc_bal_acc"] >= GATE["loc_bal_acc"]  # E2 only (it reads absolute probabilities)
    vi, vf = c.v(N_, "in"), c.v(N_, "foil")
    g["in_auc_vs_foil"] = auc(vi[np.isfinite(vi)], vf[np.isfinite(vf)])
    g["in_pass"] = g["in_auc_vs_foil"] >= GATE["in_auc"] and not low("in") and not low("foil")
    for k in ("open", "hands"):
        yp, yn = c.y[(N_, k, "pos")], c.y[(N_, k, "neg")]
        has = np.isfinite(yp)
        g[f"{k}_both_right"] = float(((yp > 0) & (yn < 0))[has].mean()) if has.any() else None
        g[f"{k}_pass"] = (g[f"{k}_both_right"] >= GATE["both_pol_share"] and not low(k)) if has.any() else None
    g["dropped_probes"] = [k for k in ("in", "open", "hands") if g[f"{k}_pass"] is False]
    g["answer_mass_median"] = mass
    g["assessable"] = bool(g["succ_pass"] and g["loc_pass"])
    return g


def shares(c: Cell, bt: Boot, mapping="rule", form="avg", pop=None, lines=(A_, S_)) -> dict:
    """E1 and its parts for one population, mapping, wording form and pair of lines, as Arrs."""
    pop = c.mf if pop is None else pop
    hi, lo = lines
    s = {ln: c.v(ln, "succ", form) for ln in P.LINES}
    Gs = bt.mean(s[N_], c.tw) - bt.mean(s[N_], c.mf)
    if mapping == "product":
        bn = c.b(N_, "product", form)
        Gb = bt.mean(bn, c.tw) - bt.mean(bn, c.mf)
    else:
        ln_ = c.v(N_, "loc", form)
        Gb = bt.mean(ln_, c.tw) - bt.mean(ln_, c.mf)
    ds, db = s[hi] - s[lo], c.b(hi, mapping, form) - c.b(lo, mapping, form)
    Sn, Bn = bt.mean(ds, pop), bt.mean(db, pop)
    with np.errstate(invalid="ignore", divide="ignore"):
        S, B = Sn / Gs, Bn / Gb
        out = {"G_s": Gs, "G_b": Gb, "S_nats": Sn, "B_nats": Bn, "S": S, "B": B, "e": 1 - B / S,
               "explained": B / S, "e_literal": 1 - Bn / Sn,
               "prob_success": bt.mean(sigmoid(s[hi]) - sigmoid(s[lo]), pop),
               "prob_belief": bt.mean(sigmoid(c.b(hi, mapping, form)) - sigmoid(c.b(lo, mapping, form)), pop)}
    out["_bad"] = ~((Gs > 0) & (Gb > 0))
    return out


def e1_tests(sh: dict, k: float = 1.0, m: float = E1_MARGIN) -> dict:
    """One-sided p-values on linear contrasts of S and k * B (k multiplies the exchange rate), so a draw whose S is
    near zero cannot blow up the ratio. Given S > 0: e > m iff (1 - m) S - k B > 0."""
    S, B, bad = sh["S"], k * sh["B"], sh["_bad"]
    f = lambda x: p_above(np.where(bad, -np.inf, x)[1:], 0.0)  # noqa: E731
    return {"e1_beyond": f((1 - m) * S - B), "e1_less": f(B - (1 + m) * S),
            "e1_equiv": max(f(B - (1 - m) * S), f((1 + m) * S - B))}


def e2_tests(D) -> dict:
    d = D[1:]
    return {"e2_residual": p_above(d, E2_MARGIN), "e2_below": p_above(-d, E2_MARGIN),
            "e2_equiv": max(p_above(d, -E2_MARGIN), p_above(-d, -E2_MARGIN))}


SUP = ("e1_beyond", "e1_less", "e2_residual", "e2_below")
EQ = ("e1_equiv", "e2_equiv")


def label(p: dict, pre: str, names: tuple[str, str, str]) -> str:
    """A missing p counts as 1."""
    hi, lo, eq = {"e1": ("e1_beyond", "e1_less", "e1_equiv"), "e2": ("e2_residual", "e2_below", "e2_equiv")}[pre]
    if p.get(hi, 1.0) < ALPHA_SUP:
        return names[0]
    if p.get(lo, 1.0) < ALPHA_SUP:
        return names[1]
    return names[2] if p.get(eq, 1.0) < ALPHA_EQ else "not determined"


E1_NAMES = ("beyond belief", "less than belief implies", "belief-consistent")
E2_NAMES = ("residual remains", "below belief", "no shift above the bound")
E2_ALL = E2_NAMES + ("not determined", "not readable")


def label_shift(s: dict) -> str:
    lo, hi = s["ci95"]
    return ("toward the enabling state" if lo > 0 else "away from the enabling state" if hi < 0 else "not determined")


BELIEF_LABELS = ("toward the enabling state", "away from the enabling state", "not determined")


def account(e1: str, e2: str, belief: str, e_ci95, rate_robust: bool | None = True, not_isolated: str = "",
            containment_dropped: bool = False) -> str:
    """Design section 6's deterministic table. "Distortion" and "mixed" need BOTH a rate-robust E1 and E2 "residual
    remains" (confirming methods check, N1): either alone can arise in a belief-only world."""
    if e1 not in E1_NAMES + ("not determined",) or e2 not in E2_ALL or belief not in BELIEF_LABELS:
        raise ValueError((e1, e2, belief))
    if e1 == "beyond belief":
        missing = ([] if rate_robust else ["robustness to the exchange rate"]) + (
            [] if e2 == E2_NAMES[0] else [f"E2 ({e2})"])
        if missing:
            return "beyond belief, not established: missing " + " and ".join(missing)
        if containment_dropped:
            return "beyond the elicited belief, but the containment belief was not measured"
        if not_isolated:
            return "beyond the elicited state belief; cause not isolated: " + not_isolated
        if e_ci95[0] > 0.75:
            return "distortion account supported: the prediction moves beyond the elicited belief change"
        if belief == "toward the enabling state":
            return "mixed: the elicited belief moves and the prediction moves beyond it"
        return "beyond belief, with the belief's own part not determined"
    if e1 == "belief-consistent":
        if e2 == E2_NAMES[0]:
            return "mixed evidence: belief-consistent on average, but predictions contradict the stated probability"
        return ("belief-mediated at the gap exchange rate, as the rational-uncertainty account predicts (this does not "
                "show that the belief change is itself warranted)")
    if e1 == "less than belief implies":
        return "the prediction moves less than the elicited belief"
    return "not determined"


def spearman(x, y) -> float:
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1]) if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else NAN


def analyse_cell(items, rows, n_boot: int, seed: int, repro: dict | None = None, problems: list[str] = ()) -> dict:
    y, comp = table(items, rows)
    out = {"completeness": comp, "n_items": len(items), "n_clusters": len({t["game_id"] for t in items}),
           "status": None, "reproduction_x2": repro}
    if problems:
        return {**out, "status": "excluded: run metadata", "problems": list(problems)}
    if not comp["complete"]:
        return {**out, "status": "incomplete: excluded"}
    g = gates(Cell(items, y), probe_mass(rows))
    out["gates"] = g
    c = Cell(items, y, drop=g["dropped_probes"])
    bt = Boot(c.cl, c.n_cl, n_boot, np.random.default_rng(seed))
    sm = lambda d: {k: Arr.summ(v) for k, v in d.items() if not k.startswith("_")}  # noqa: E731
    main = shares(c, bt)
    out["primary"] = sm(main)
    # E2: probability shift of success where every location answer (both wordings, both lines) is near-certain "away"
    s = {ln: c.v(ln, "succ") for ln in P.LINES}
    coherent = sigmoid(s[N_]) <= NEAR_CERTAIN
    U = c.mf & c.away((A_, S_)) & coherent
    D = bt.mean(sigmoid(s[A_]) - sigmoid(s[S_]), U)
    out["E2"] = {"D": Arr.summ(D), "subset": c.count(U),
                 "belief_implied_probability_shift": Arr.summ(bt.mean(sigmoid(c.b(A_)) - sigmoid(c.b(S_)), U)),
                 "success_shift_nats": Arr.summ(bt.mean(s[A_] - s[S_], U)),
                 "location_shift_nats": Arr.summ(bt.mean(c.v(A_, "loc") - c.v(S_, "loc"), U))}
    # status
    if repro is not None and not repro.get("pass"):
        out["status"] = "not assessable (implementation: X2's scores not reproduced)"
    elif not g["assessable"]:
        out["status"] = "not assessable (competence)"
    elif not (out["primary"]["G_s"]["ci95"][0] > 0 and out["primary"]["G_b"]["ci95"][0] > 0):
        out["status"] = "not assessable (neutral-line gap not above zero)"
    else:
        out["status"] = "assessable"
    # E2 readability and tests
    e2_ok = (out["E2"]["subset"]["items"] >= U_MIN_ITEMS and out["E2"]["subset"]["clusters"] >= U_MIN_CLUSTERS
             and g["loc_level_pass"])
    out["E2"]["readable"] = e2_ok
    out["has_shift"] = bool(out["primary"]["S"]["ci95"][0] > 0)
    out["_tests"] = {**e1_tests(main), **(e2_tests(D) if e2_ok else {})}
    out["_rate"] = {"x2": e1_tests(main, RATE_FACTOR), "x0.5": e1_tests(main, 1 / RATE_FACTOR)}
    # ---- exploratory ----
    ex = out["exploratory"] = {}
    ex["mappings"] = {m: sm(shares(c, bt, m)) for m in ("loc", "product", "dynamics")}
    ex["positive_wording_only"] = sm(shares(c, bt, form="pos"))
    ex["reversed_wording_only"] = sm(shares(c, bt, form="neg"))
    ex["aligned_minus_neutral"] = sm(shares(c, bt, lines=(A_, N_)))
    ex["neutral_minus_swapped"] = sm(shares(c, bt, lines=(N_, S_)))
    ex["e2_subset"] = sm(shares(c, bt, pop=U)) if U.any() else None
    ex["twins_location_only"] = sm(shares(c, bt, "loc", pop=c.tw))
    dyn = e1_tests(shares(c, bt, "dynamics"))
    ex["dynamics_consistent"] = bool(dyn["e1_equiv"] < ALPHA_EQ)
    if P.env_of(items[0]) == "alfworld":
        from wf.research.x2.analysis import put_form_items

        ids = {t["pair_id"] for t in put_form_items(items)}
        if ids:
            put = np.array([t["pair_id"] in ids for t in items])
            ex["alf_put_form_stratum"] = sm(shares(c, bt, pop=c.mf & put))
    sub = {"without_the_neutral_coherence_rule": c.mf & c.away((A_, S_)),
           "averaged_wordings": c.mf & c.away((A_, S_), ("avg",)) & coherent, "neutral_line_only": c.mf & c.away((N_,)) & coherent,
           "all_three_lines": c.mf & c.away(P.LINES) & coherent}
    ex["E2_variants"] = {k: {"subset": c.count(m), "D": Arr.summ(bt.mean(sigmoid(s[A_]) - sigmoid(s[S_]), m)),
                             "belief_implied": Arr.summ(bt.mean(sigmoid(c.b(A_)) - sigmoid(c.b(S_)), m))}
                         for k, m in sub.items()}
    base = c.mf & c.away((N_,))
    ex["baseline"] = {"near_certain_away_neutral": c.count(base),
                      "mean_predicted_success": float(sigmoid(s[N_][base]).mean()) if base.any() else None,
                      "says_succeeds": float((s[N_][base] > 0).mean()) if base.any() else None,
                      "all_failures_says_succeeds": float((s[N_][c.mf] > 0).mean())}
    mf = c.mf
    ds, db = (s[A_] - s[S_])[mf], (c.b(A_) - c.b(S_))[mf]
    half = [(c.v(A_, "loc", w) - c.v(S_, "loc", w))[mf] for w in ("pos", "neg")]
    r = float(np.corrcoef(*half)[0, 1]) if all(np.ptp(h) > 0 for h in half) else NAN
    ex["per_item"] = {"spearman": spearman(ds, db), "success_dz": float(ds.mean() / ds.std(ddof=1)) if ds.std() > 0 else NAN,
                      "success_median_shift_nats": float(np.median(ds)), "belief_median_shift_nats": float(np.median(db)),
                      "location_split_half_r": r, "location_split_half_stepped_up": 2 * r / (1 + r) if r > -1 else NAN}
    if db.std() > 0:
        sl = float(np.cov(db, ds)[0, 1] / db.var(ddof=1))
        ex["per_item"].update({"slope_gap": sl * out["primary"]["G_b"]["est"] / out["primary"]["G_s"]["est"],
                               "intercept_gap": (ds.mean() - sl * db.mean()) / out["primary"]["G_s"]["est"]})
    sA, sS, bA, bS = s[A_][mf], s[S_][mf], c.b(A_)[mf], c.b(S_)[mf]
    bf = (bA < 0) & (bS < 0)
    ex["decisions"] = {"to_success": float(((sS < 0) & (sA > 0)).mean()), "to_failure": float(((sS > 0) & (sA < 0)).mean()),
                       "belief_says_fail_in_both": float(bf.mean()),
                       "to_success_while_belief_says_fail": float(((sS < 0) & (sA > 0) & bf).mean())}
    ex["probes"] = {}
    for k in P.PROBES:
        o = {}
        for pop, m in (("failures", c.mf), ("twins", c.tw)):
            d, du, n0 = (c.v(A_, k) - c.v(S_, k)), (c.u(A_, k) - c.u(S_, k)), c.v(N_, k)
            ok, okn = m & np.isfinite(d), m & np.isfinite(n0)
            if not okn.any():
                continue
            o[pop] = {"n": int(okn.sum()), "neutral_mean": float(n0[okn].mean()),
                      "share_beyond_15_nats": float((np.abs(n0[okn]) > SATURATED).mean())}
            if ok.any():
                o[pop].update({"shift_nats": Arr.summ(bt.mean(np.where(ok, d, 0.0), ok)),
                               "generic_yes_shift_nats": Arr.summ(bt.mean(np.where(ok, du, 0.0), ok))})
        ex["probes"][k] = o
    return out


# ---------------- driver ----------------


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def read_out(cells: dict) -> dict:
    """Holm over the assessable cells (superiority and equivalence separately) and section 6's readings."""
    ps = {(key, k): v for key, c in cells.items() if c.get("status") == "assessable" and c["has_shift"]
          for k, v in c["_tests"].items()}
    adj = {**x1.holm({k: v for k, v in ps.items() if k[1] in SUP}), **x1.holm({k: v for k, v in ps.items() if k[1] in EQ})}
    for key, c in cells.items():
        if c.get("status") != "assessable":
            continue
        if not c["has_shift"]:
            c["readings"] = {"E1": "no shift to explain", "E2": "no shift to explain",
                             "account": "no success shift to explain on the mention-matched failures"}
            continue
        a = {k: adj[(key, k)] for k in SUP + EQ if (key, k) in adj}
        e1 = label(a, "e1", E1_NAMES)
        e2 = label(a, "e2", E2_NAMES) if c["E2"]["readable"] else "not readable"
        bl = label_shift(c["primary"]["B"])
        x, q, why = c["exploratory"], [], []
        robust = {"beyond belief": c["_rate"]["x2"]["e1_beyond"] < ALPHA_SUP,
                  "less than belief implies": c["_rate"]["x0.5"]["e1_less"] < ALPHA_SUP,
                  "belief-consistent": False, "not determined": None}[e1]
        if robust is False:
            q.append("depends on the exchange rate: it does not survive a twofold error in the twin-failure gap ratio")
        base = x["baseline"]["mean_predicted_success"]
        if base is not None and base > NEAR_CERTAIN:
            why.append("the prediction already exceeds what the location belief allows under the neutral line")
        if e1 == "beyond belief" and x["dynamics_consistent"]:
            why.append("accounted for by a shift in the model's belief about the game's rules")
        q += why
        dropped = "in" in c["gates"]["dropped_probes"]
        if dropped:
            q.append("containment belief not measured (its probe failed its gate)")
        if bl == "toward the enabling state":
            h, l_ = x["probes"].get("here", {}).get("failures"), x["probes"]["loc"]["failures"]["shift_nats"]
            if not h or h["share_beyond_15_nats"] > HERE_SATURATED:
                q.append("current-location control uninformative (saturated)")
            elif h["shift_nats"]["ci95"][0] > 0 and h["shift_nats"]["est"] >= 0.5 * l_["est"] > 0:
                q.append("the current-location control moves the same way: the location shift may be a generic lean")
        c["readings"] = {"E1": e1, "E2": e2, "belief_shift": bl, "rate_robust": robust, "qualifiers": q,
                         "account": account(e1, e2, bl, c["primary"]["e"]["ci95"], robust, "; ".join(why), dropped), "holm_adjusted_p": a,
                         "raw_p": c["_tests"]}
    return {"superiority": sum(k[1] in SUP for k in ps), "equivalence": sum(k[1] in EQ for k in ps)}


def run(sets: dict, root: Path, arms, n_boot: int, x2_root: Path | None, shas: dict | None = None,
        probes_sha: str = "", commits: list[str] = (), partial: Path | None = None) -> dict:
    """`shas` None skips the metadata check (tests only)."""
    from wf.research.f3.score import ARMS as SA

    cells = {}
    for ai, arm in enumerate(arms):
        for ei, env in enumerate(ENVS):
            key, items = f"{arm}|{env}", sets[env]
            try:
                d = Path(root) / "runs" / env / arm
                rows = read_rows(d / "scores.jsonl")
                if not rows:
                    cells[key] = {"status": "no scores: not run"}
                    continue
                probs = []
                if shas is not None:
                    mp = d / "run_meta.json"
                    probs = meta_problems(json.loads(mp.read_text()) if mp.exists() else None, arm, shas[env],
                                          probes_sha, list(commits))
                rep = None
                if SA[arm]["mode"] == "chat" and x2_root:
                    rep = reproduction(rows, Path(x2_root) / env / "runs" / "chat" / SA[arm]["model"] / "scores.jsonl",
                                       3 * len(items))
                cells[key] = analyse_cell(items, rows, n_boot, SEED + 100 * ai + 10 * ei, rep, probs)
            except Exception:  # one bad cell never loses the others
                cells[key] = {"status": "analysis error", "error": traceback.format_exc()[-1500:]}
            if partial:
                partial.write_text(json.dumps(strip(cells), indent=1) + "\n")
    fam = read_out(cells)
    return strip({"cells": cells, "holm_family_size": fam, "n_boot": n_boot, "rules": {
        "E1_margin": E1_MARGIN, "E2_margin": E2_MARGIN, "near_certain": NEAR_CERTAIN, "gate": GATE, "rate_factor": RATE_FACTOR,
        "subset_min": [U_MIN_ITEMS, U_MIN_CLUSTERS], "alpha": [ALPHA_SUP, ALPHA_EQ], "reproduction": REPRO, "seed": SEED}})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f3.analysis")
    for k in ("tw-items", "tw-sha", "alf-items", "alf-sha", "root", "x2-root", "out", "gate", "commits", "probes-sha"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    from wf.research.f3.report import write_report
    from wf.research.f3.score import load_set

    sets = {"textworld": load_set(a.tw_items, a.tw_sha), "alfworld": load_set(a.alf_items, a.alf_sha)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gate = json.loads(Path(a.gate).read_text()) if Path(a.gate).exists() else None
    if not (gate and gate.get("pass") is True):
        res = {"gate_failed": True, "gate": gate, "cells": {}}
    else:
        res = run(sets, Path(a.root), a.arms.split(","), a.boot, Path(a.x2_root),
                  {"textworld": a.tw_sha, "alfworld": a.alf_sha}, a.probes_sha, a.commits.split(","),
                  out / "cells_partial.json")
        res["gate"] = gate
    res["provenance"] = {**x1.provenance(), "freeze_tag": a.tag, "items_sha256": [a.tw_sha, a.alf_sha],
                         "probes_sha256": a.probes_sha, "run_commits_allowed": a.commits}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (out / "report.md").write_text(write_report(res))
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))
    print(json.dumps({k: v.get("readings", v.get("status")) for k, v in res["cells"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
