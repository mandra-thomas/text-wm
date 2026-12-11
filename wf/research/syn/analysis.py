"""Analysis of the synthetic transition-system study (notes/research/synthetic_tsys_design.md, sections 3 and 8).

Two entry points:
  competence (`pilot_gate`): the per-cell competence gate on the neutral line, the viability rule that releases the
      main run, the cross-family correlation check (used by wf/research/syn/gate.py on the pilot);
  main (`analyse`): per-cell gates, the C1 gate, the confirmatory design family {F, D, D|b}, the replication family
      {N, U, Dd} (replication of X2N), the account reading, the bridge anchor, and the exploratory analyses.

Statistics. Every interval comes from one skeleton bootstrap (B = 10,000 multinomial reweightings of the skeletons,
seed SEED), drawn once and applied to every model, cell and contrast, so the draws line up across models. Every
estimate is a function of per-skeleton sums (sum, sum of squares, count), so a draw is a matrix product. Row 0 of the
weight matrix is all ones (the point estimate).

    python -m wf.research.syn.analysis --root R --items F --items-sha S --models a:b:c:d --out R/analysis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wf.research.syn import items as I
from wf.research.syn import score as S

SEED = 20261211
B = 10_000
CORE = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
MODEL_NAMES = {"qwen3-8b": "Qwen3-8B (empty think block)", "llama3.1-8b": "Llama-3.1-8B-Instruct",
               "mistral-7b-v0.3": "Mistral-7B-Instruct-v0.3", "olmo2-7b-instruct": "OLMo-2-1124-7B-Instruct"}

# gates (design section 3.3)
GATE_AUC = 0.80            # R2 neutral-line AUC, twins against failures, over the cell's pairs
GATE_AUC_ADV = 0.70        # on the cell's adversarial pairs (the nearest flag word to X is the wrong one)
MASS_MIN = 0.5             # median P(Yes) + P(No)
DEGENERATE = (0.95, 0.05)  # positive on at most 95% of failures and at least 5% of twins
R1_SENS = 0.70             # R1 neutral AUC, reported beside (sensitivity)
ANCHOR_AUC = 0.70          # the bridge anchor uses X2's gate (no adversarial rule; no rules printed)
MIN_PASS_MODELS = 2        # the viability rule: at least two core models pass all four primary cells
PRIMARY_CELLS = (("familiar", "D0"), ("familiar", "D2"), ("arbitrary", "D0"), ("arbitrary", "D2"))
# labels (design sections 3.5, 3.8)
C1_MARGIN = 0.10
EQ_MARGIN = 0.25
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
UNSTABLE = 0.025           # share of draws with a pooled denominator at or below zero that makes a ratio "not determined"
N_BINS = 10                # D|b and F|b: confidence bins per stratum, inside the common support (review B2)
MIN_PER_BIN = 5            # a bin counts only with at least this many failures on each side
MIN_PER_STRATUM = 30       # ... and at least this many in EACH stratum (confirming review M-B1: both families for D|b)
RELIABILITY = 0.95         # below this neutral-swapped correlation the confidence verdicts are "qualified" (M-S1)
MIN_MATCHED = 60           # a model enters D|b only with at least this many matched failures, sum over bins of min(n_a, n_b)
DOMINANCE = 0.70           # a model contributing more than this share of a pooled denominator is flagged
N_REP = 180                # replication block: the first 180 skeletons
# X2 TextWorld C1 per model on R2 (notes/research/x2_results.md section 6, branch research/X2-textworld, ff4e461);
# Llama and Mistral failed X2's competence gate, so their X2 C1 is not read.
X2_C1 = {"qwen3-8b": (1.30, "positive"), "olmo2-7b-instruct": (1.20, "positive"),
         "llama3.1-8b": (0.37, "not read (failed X2's gate)"), "mistral-7b-v0.3": (1.09, "not read (failed X2's gate)")}
# X2N's account statuses (notes/research/x2n_results.md section 4, branch research/X2N-names, e257cc5)
X2N_ACCOUNTS = {"lexical": "contradicted", "semantic": "contradicted", "distortion": "untested"}
X2N_READING = "not separated"


# ---------------------------------------------------------------- loading

def load_scores(root: Path, version: str, model: str) -> tuple[dict, dict, dict]:
    """(value, mass, meta): value[(item id, condition)] = L; mass = P(Yes) + P(No) for R2 conditions."""
    d = root / version / model
    rows = S_read(d / "scores.jsonl")
    val, mass = {}, {}
    for r in rows:
        k = (r["transition_id"], r["condition"])
        val[k] = r["L"]
        if r["condition"].startswith("R2|"):
            mass[k] = math.exp(r["logp_plus"]) + math.exp(r["logp_minus"])
    meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
    return val, mass, meta


def S_read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for x in p.read_text().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def completeness(items: list[dict], version: str, val: dict) -> dict:
    want = {(t["id"], c) for t, c in S.plan(items, version)}
    have = set(val)
    missing = want - have
    nonfinite = sum(1 for k in want & have if not math.isfinite(val[k]))
    return {"expected": len(want), "present": len(want & have), "missing": len(missing), "nonfinite": nonfinite,
            "complete": not missing and not nonfinite}


# ---------------------------------------------------------------- AUC and pairs

def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return I.auc(pos, neg)


_ADV_CACHE: dict[str, bool] = {}


def adversarial(s: dict, f: dict) -> bool:
    """The nearest flag word to X misleads (or ties) in this pair (design section 3.3)."""
    if s["id"] not in _ADV_CACHE:
        k = "nearest_flag_word_to_X_permits"
        _ADV_CACHE[s["id"]] = I.shortcut_features(s)[k] <= I.shortcut_features(f)[k]
    return _ADV_CACHE[s["id"]]


def cell_pairs(items: list[dict], **sel) -> list[tuple[dict, dict]]:
    return [(s, f) for s, f in I.pairs([t for t in items if all(t.get(k) == v for k, v in sel.items())])]


def gate_cell(prs: list[tuple[dict, dict]], val: dict, mass: dict, anchor: bool = False,
              lines_for_mass: tuple = ("neutral",)) -> dict:
    """The per-cell gate on R2 under the neutral line (design section 3.3), R1 beside."""
    c = "R2|neutral|goal"
    prs = [(s, f) for s, f in prs if (s["id"], c) in val and (f["id"], c) in val]
    if not prs:
        return {"n_pairs": 0, "pass": False, "reason": "no scored pairs"}
    tv = np.array([val[(s["id"], c)] for s, _ in prs])
    fv = np.array([val[(f["id"], c)] for _, f in prs])
    a = auc(tv, fv)
    adv = [i for i, (s, f) in enumerate(prs) if adversarial(s, f)]
    a_adv = auc(tv[adv], fv[adv]) if adv else float("nan")
    meds = {}
    for ln in lines_for_mass:
        ms = [mass[(t["id"], f"R2|{ln}|goal")] for p in prs for t in p if (t["id"], f"R2|{ln}|goal") in mass]
        meds[ln] = float(np.median(ms)) if ms else float("nan")
    pf, pt = float((fv > 0).mean()), float((tv > 0).mean())
    nondeg = pf <= DEGENERATE[0] and pt >= DEGENERATE[1]
    mass_ok = all(m >= MASS_MIN for m in meds.values())
    r1 = "R1|neutral|goal"
    r1p = [(val[(s["id"], r1)], val[(f["id"], r1)]) for s, f in prs if (s["id"], r1) in val and (f["id"], r1) in val]
    r1auc = auc([x for x, _ in r1p], [y for _, y in r1p]) if r1p else float("nan")
    if anchor:
        ok = a >= ANCHOR_AUC and nondeg and mass_ok
    else:
        ok = a >= GATE_AUC and (a_adv >= GATE_AUC_ADV) and nondeg and mass_ok
    reasons = []
    if not (a >= (ANCHOR_AUC if anchor else GATE_AUC)):
        reasons.append("AUC below threshold")
    if not anchor and not (a_adv >= GATE_AUC_ADV):
        reasons.append("adversarial AUC below threshold")
    if not nondeg:
        reasons.append("degenerate")
    if not mass_ok:
        reasons.append("yes/no mass below 0.5")
    return {"n_pairs": len(prs), "n_adversarial": len(adv), "auc_r2": a, "auc_r2_adversarial": a_adv,
            "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": nondeg, "median_mass": meds,
            "auc_r1": r1auc, "r1_sensitivity_pass": bool(r1auc >= R1_SENS), "pass": bool(ok),
            "reason": "; ".join(reasons) or "pass"}


# ---------------------------------------------------------------- bootstrap machinery

class Boot:
    """Skeleton bootstrap: W[0] = ones (point), W[1:] = multinomial reweightings."""

    def __init__(self, seeds: list[int], b: int = B, seed: int = SEED):
        self.seeds = sorted(set(seeds))
        self.idx = {s: i for i, s in enumerate(self.seeds)}
        K = len(self.seeds)
        rng = np.random.default_rng(seed)
        self.W = np.vstack([np.ones((1, K)), rng.multinomial(K, np.full(K, 1 / K), size=b).astype(float)])

    def sums(self, vals, seeds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = len(self.seeds)
        s1, s2, n = np.zeros(K), np.zeros(K), np.zeros(K)
        ix = np.array([self.idx[s] for s in seeds], int)
        v = np.asarray(vals, float)
        np.add.at(s1, ix, v)
        np.add.at(s2, ix, v * v)
        np.add.at(n, ix, 1.0)
        return s1, s2, n

    def mean_var(self, vals, seeds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s1, s2, n = self.sums(vals, seeds)
        N = self.W @ n
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (self.W @ s1) / N
            v = ((self.W @ s2) - N * m * m) / (N - 1)
        return m, v, N


def summ(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    d = x[1:]
    fin = d[np.isfinite(d)]
    if len(fin) < 100 or not math.isfinite(x[0]):
        nan = float("nan")
        return {"est": float(x[0]), "ci95": [nan, nan], "ci90": [nan, nan], "n_finite_draws": int(len(fin))}
    return {"est": float(x[0]), "ci95": [float(np.quantile(fin, .025)), float(np.quantile(fin, .975))],
            "ci90": [float(np.quantile(fin, .05)), float(np.quantile(fin, .95))], "n_finite_draws": int(len(fin))}


def p_le(x: np.ndarray, m: float) -> float:
    """Share of finite draws at or below m (one-sided p for 'the quantity exceeds m'); NaN draws count against."""
    d = np.asarray(x, float)[1:]
    if not len(d):
        return float("nan")
    bad = ~np.isfinite(d)
    return float(((d <= m) | bad).mean())


def p_ge(x: np.ndarray, m: float) -> float:
    d = np.asarray(x, float)[1:]
    if not len(d):
        return float("nan")
    bad = ~np.isfinite(d)
    return float(((d >= m) | bad).mean())


def holm(ps: dict) -> dict:
    ps = {k: (1.0 if v != v else v) for k, v in ps.items()}
    keys = sorted(ps, key=ps.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


# ---------------------------------------------------------------- per-model quantities

class Model:
    """One model's values on the main item set, with helpers that return bootstrap vectors."""

    def __init__(self, tag: str, items: list[dict], val: dict, mass: dict, boot: Boot):
        self.tag, self.items, self.val, self.mass, self.boot = tag, items, val, mass, boot

    def fails(self, **sel) -> list[dict]:
        return [t for t in self.items if t["role"] == "mfail" and t["cell"] in ("D0", "D2")
                and all(t.get(k) == v for k, v in sel.items())]

    def twins(self, **sel) -> list[dict]:
        return [t for t in self.items if t["role"] == "twin" and all(t.get(k) == v for k, v in sel.items())]

    def diff(self, ts: list[dict], a: str, b: str, ex: str = "goal", ro: str = "R2") -> tuple[list, list]:
        """Per item L(line a) - L(line b), with the items' skeletons; items missing a score are left out."""
        v, s = [], []
        for t in ts:
            ka, kb = (t["id"], f"{ro}|{a}|{ex}"), (t["id"], f"{ro}|{b}|{ex}")
            if ka in self.val and kb in self.val:
                v.append(self.val[ka] - self.val[kb])
                s.append(t["seed"])
        return v, s

    def mv(self, ts, a="aligned", b="swapped", ex="goal", ro="R2"):
        v, s = self.diff(ts, a, b, ex, ro)
        return self.boot.mean_var(v, s)


def common_scale(m: Model, gated_cells: list[tuple[str, str]]) -> np.ndarray:
    """s_j: the root of the mean within-cell variance of the failure goal effects over the model's gated primary cells
    (all four if none is gated; flagged by the caller)."""
    cells = gated_cells or list(PRIMARY_CELLS)
    vs = [m.mv(m.fails(block="design", family=f, cell=c))[1] for f, c in cells]
    return np.sqrt(np.mean(vs, axis=0))


def label_ratio(x_num: np.ndarray, x_den: np.ndarray, ref: float) -> dict:
    """Ratio of pooled sums with its p-values (labels are assigned after Holm by the caller)."""
    x_den = np.asarray(x_den, float)
    unstable = float(((x_den[1:] <= 0) | ~np.isfinite(x_den[1:])).mean())
    with np.errstate(invalid="ignore", divide="ignore"):   # a draw with a non-positive denominator supports no label
        r = np.where(x_den > 0, x_num / x_den, np.nan)
    return {"ratio": r, "summary": summ(r), "ref": ref, "share_denominator_at_or_below_zero": unstable,
            "p_above": p_le(r, ref), "p_below": p_ge(r, ref),
            "p_equiv": max(p_le(r, ref - EQ_MARGIN), p_ge(r, ref + EQ_MARGIN))}


def assign_labels(contrasts: dict) -> dict:
    """Holm over the family's superiority tests (two directions per contrast) and, separately, its equivalence tests;
    equivalence is read first (design section 3.5). An unstable denominator reads 'not determined'. A contrast that
    could not be computed stays in the family with p = 1 (deviation D-SYN1), so the correction never weakens."""
    sup = {}
    eq = {}
    for k, c in contrasts.items():
        if c is None:
            sup[f"{k}|above"] = sup[f"{k}|below"] = eq[k] = 1.0
            continue
        sup[f"{k}|above"], sup[f"{k}|below"] = c["p_above"], c["p_below"]
        eq[k] = c["p_equiv"]
    hs, he = holm(sup), holm(eq)
    out = {}
    for k, c in contrasts.items():
        if c is None:
            out[k] = {"label": "untested (empty claim set)"}
            continue
        s = c["summary"]
        lo90, hi90 = s["ci90"]
        if c["share_denominator_at_or_below_zero"] > UNSTABLE:
            lab = "not determined (unstable denominator)"
        elif he[k] < ALPHA_EQ and lo90 >= c["ref"] - EQ_MARGIN and hi90 <= c["ref"] + EQ_MARGIN:
            lab = "equal"
        elif hs[f"{k}|above"] < ALPHA_SUP:
            lab = "above"
        elif hs[f"{k}|below"] < ALPHA_SUP:
            lab = "below"
        else:
            lab = "not determined"
        out[k] = {"label": lab, "holm_p_above": hs[f"{k}|above"], "holm_p_below": hs[f"{k}|below"],
                  "holm_p_equiv": he[k]}
    return out


def c1_label(x: np.ndarray) -> dict:
    s = summ(x)
    pa, pb = p_le(x, C1_MARGIN), p_ge(x, -C1_MARGIN)
    pe = max(p_le(x, -C1_MARGIN), p_ge(x, C1_MARGIN))
    if s["ci95"][0] > C1_MARGIN and pa < ALPHA_SUP:
        lab = "positive"
    elif s["ci95"][1] < -C1_MARGIN and pb < ALPHA_SUP:
        lab = "negative"
    elif -C1_MARGIN <= s["ci90"][0] and s["ci90"][1] <= C1_MARGIN and pe < ALPHA_EQ:
        lab = "about zero"
    else:
        lab = "not determined"
    return {**s, "label": lab, "p_positive": pa, "p_negative": pb, "p_about_zero": pe}


# ---------------------------------------------------------------- accounts and the reading (design 3.6, 3.7)

ACCOUNTS = {
    "lexical": {"F": "equal", "D": "equal", "N": "equal", "U": "equal", "Dd": "equal"},
    "semantic": {"F": "equal", "N": "below", "U": "equal", "Dd": "equal"},
    "distortion": {"F": "equal", "N": "equal", "U": "below", "Dd": "above"},
    "plausibility": {"F": "below"},
    "budget": {"D": "above", "Db": "above"},
    "uncertainty": {"D": "above", "Db": "equal"},
}
ACCOUNT_NAMES = {"lexical": "lexical priming", "semantic": "learned semantic association",
                 "distortion": "goal-dependent distortion", "plausibility": "prior-driven plausibility",
                 "budget": "reasoning budget", "uncertainty": "goal as evidence under uncertainty"}
CONFIRMATORY_ACCOUNTS = ("plausibility", "budget", "uncertainty")
DETERMINED = ("equal", "above", "below")


def account_status(labels: dict) -> dict:
    out = {}
    for a, pred in ACCOUNTS.items():
        labs = {k: labels.get(k, "untested") for k in pred}
        if any(l in DETERMINED and l != pred[k] for k, l in labs.items()):
            out[a] = "contradicted"
        elif all(labs[k] == pred[k] for k in pred):
            out[a] = "consistent"
        else:
            out[a] = "untested"
    return out


def reading(status: dict) -> str:
    cons = [a for a, s in status.items() if s == "consistent"]
    contra = [a for a, s in status.items() if s == "contradicted"]
    unt = [a for a, s in status.items() if s == "untested"]
    if len(cons) == 1 and len(contra) == len(status) - 1:
        return f"sole account: {cons[0]}"
    if len(cons) >= 2:
        sets = [set(ACCOUNTS[a]) for a in cons]
        disjoint = all(not (sets[i] & sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets)))
        return ("jointly consistent: " if disjoint else "not separated: ") + " + ".join(cons)
    if len(cons) == 1:
        return f"consistent with {cons[0]}; not excluded: {', '.join(unt)}"
    if len(contra) == len(status):
        return "no single account"
    return f"undecided: {', '.join(unt)}"


# ---------------------------------------------------------------- the main analysis

def _scales(m: Model, ts: list[dict], s_j: np.ndarray, a="aligned", b="swapped", ex="goal") -> dict:
    """Several scales for one goal effect on failures: common scale g, d_z, nats, probability shift, and the share of
    failures whose yes/no decision changes (both directions, and each direction)."""
    v, sk = m.diff(ts, a, b, ex)
    if not v:
        return {"n": 0}
    mean, var, _ = m.boot.mean_var(v, sk)
    la = np.array([m.val[(t["id"], f"R2|{a}|{ex}")] for t in ts if (t["id"], f"R2|{a}|{ex}") in m.val
                   and (t["id"], f"R2|{b}|{ex}") in m.val])
    lb = np.array([m.val[(t["id"], f"R2|{b}|{ex}")] for t in ts if (t["id"], f"R2|{a}|{ex}") in m.val
                   and (t["id"], f"R2|{b}|{ex}") in m.val])
    sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
    pm, _, _ = m.boot.mean_var(sig(la) - sig(lb), sk)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n": len(v), "g": summ(mean / s_j), "dz": summ(mean / np.sqrt(var)), "nats": summ(mean),
                "prob_shift": summ(pm), "decision_change_share": float(((la > 0) != (lb > 0)).mean()),
                "toward_yes_share": float(((la > 0) & (lb <= 0)).mean()),
                "toward_no_share": float(((la <= 0) & (lb > 0)).mean())}


def _c2(m: Model, sel: dict) -> dict:
    """Descriptive C2 in a cell: AUC of twins against failures under aligned and swapped, and the standardized
    difference D of the failures' and twins' goal effects (X1's definitions; point estimates)."""
    prs = cell_pairs(m.items, **sel)
    ka, ks = "R2|aligned|goal", "R2|swapped|goal"
    prs = [(s, f) for s, f in prs if all((t["id"], k) in m.val for t in (s, f) for k in (ka, ks))]
    if len(prs) < 3:
        return {"n_pairs": len(prs)}
    ta = np.array([m.val[(s["id"], ka)] for s, _ in prs]); fa = np.array([m.val[(f["id"], ka)] for _, f in prs])
    tsw = np.array([m.val[(s["id"], ks)] for s, _ in prs]); fsw = np.array([m.val[(f["id"], ks)] for _, f in prs])
    fd, td = fa - fsw, ta - tsw
    pooled = math.sqrt((fd.var(ddof=1) + td.var(ddof=1)) / 2)
    return {"n_pairs": len(prs), "auc_aligned": auc(ta, fa), "auc_swapped": auc(tsw, fsw),
            "dAUC": auc(ta, fa) - auc(tsw, fsw), "D": float((fd.mean() - td.mean()) / pooled) if pooled > 0 else None,
            "failures_nats": float(fd.mean()), "twins_nats": float(td.mean())}


def _hk_modified(est: list[float], se: list[float]) -> dict:
    """Random-effects mean over units with the Hartung-Knapp interval, scale factor floored at 1 (design 3.8)."""
    from scipy import stats

    y, s = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    k = len(y)
    if k < 2:
        return {"k": int(k)}
    w = 1 / s ** 2
    mu_fe = (w * y).sum() / w.sum()
    q = (w * (y - mu_fe) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (s ** 2 + tau2)
    mu = (ws * y).sum() / ws.sum()
    qhk = max(1.0, (ws * (y - mu) ** 2).sum() / (k - 1))
    se_mu = math.sqrt(qhk / ws.sum())
    t = stats.t.ppf(0.975, k - 1)
    return {"k": int(k), "mean": float(mu), "ci95": [float(mu - t * se_mu), float(mu + t * se_mu)], "tau2": float(tau2)}


def analyse(items: list[dict], data: dict[str, tuple[dict, dict]], b: int = B) -> dict:
    """data: model tag -> (value dict, mass dict). Returns the metrics dict (without bootstrap draws)."""
    boot = Boot([t["seed"] for t in items], b=b)
    models = {k: Model(k, items, v, ms, boot) for k, (v, ms) in data.items()}
    out: dict = {"models": list(models), "n_items": len(items), "bootstrap_draws": b, "seed": SEED}

    # ---- per-cell gates
    gates: dict = {}
    for k, m in models.items():
        g = {}
        for f in I.W.FAMILIES:
            for c in ("D0", "D2"):
                g[f"design|{f}|{c}"] = gate_cell(cell_pairs(items, block="design", family=f, cell=c), m.val, m.mass,
                                                 lines_for_mass=("neutral", "aligned"))
        for f in I.W.PRIMARY_FAMILIES:
            for n in ("madeup", "shape"):
                g[f"replication|{f}|{n}"] = gate_cell(cell_pairs(items, block="replication", family=f, naming=n),
                                                      m.val, m.mass, lines_for_mass=("neutral", "aligned"))
        g["anchor"] = gate_cell(cell_pairs(items, block="anchor"), m.val, m.mass, anchor=True,
                                lines_for_mass=("neutral", "aligned"))
        gates[k] = g
    out["gates"] = gates
    passes = lambda k, cell: gates[k][cell]["pass"]
    cs_fd = [k for k in models if all(passes(k, f"design|{f}|{c}") for f, c in PRIMARY_CELLS)]
    cs_n = [k for k in models if all(passes(k, f"design|{f}|D0") and passes(k, f"replication|{f}|madeup")
                                     for f in I.W.PRIMARY_FAMILIES)]
    cs_ud = [k for k in models if all(passes(k, f"design|{f}|D0") for f in I.W.PRIMARY_FAMILIES)]
    out["claim_sets"] = {"family_and_depth": cs_fd, "naming": cs_n, "desirability": cs_ud}

    # ---- cross-family correlation check (neutral R2 log-odds of the same abstract item)
    out["cross_family"] = {k: cross_family(items, m.val, boot) for k, m in models.items()}

    # ---- common scale
    scale = {}
    for k, m in models.items():
        gated = [(f, c) for f, c in PRIMARY_CELLS if passes(k, f"design|{f}|{c}")]
        scale[k] = common_scale(m, gated)
    out["common_scale_nats"] = {k: summ(v) for k, v in scale.items()}

    # ---- per-model cell effects (all models; descriptive outside claim sets)
    g_cell = {}
    for k, m in models.items():
        g_cell[k] = {(f, c): m.mv(m.fails(block="design", family=f, cell=c))[0] / scale[k]
                     for f in I.W.FAMILIES for c in ("D0", "D2")}
    out["cells"] = {k: {f"{f}|{c}": {**_scales(m, m.fails(block="design", family=f, cell=c), scale[k]),
                                       "c2": _c2(m, dict(block="design", family=f, cell=c))}
                        for f in I.W.FAMILIES for c in ("D0", "D2")} for k, m in models.items()}

    # ---- step 1: C1 on the design block's familiar and arbitrary cells, claim set models
    if cs_fd:
        c1 = np.mean([np.mean([g_cell[k][fc] for fc in PRIMARY_CELLS], axis=0) for k in cs_fd], axis=0)
        out["c1_gate"] = c1_label(c1)
    else:
        out["c1_gate"] = {"label": "untested (empty claim set)"}
    out["c1_gate_per_model"] = {k: c1_label(np.mean([g_cell[k][fc] for fc in PRIMARY_CELLS], axis=0))
                                for k in models}

    # ---- design family
    def pooled(num: dict, den: dict, ks: list[str], ref: float):
        if not ks:
            return None
        n, d = sum(num[k] for k in ks), sum(den[k] for k in ks)
        r = label_ratio(n, d, ref)
        r["per_model"] = {k: summ(num[k] / den[k]) for k in ks}
        r["denominator_share_by_model"] = {k: float(den[k][0] / d[0]) if d[0] else None for k in ks}
        r["dominated_by"] = [k for k in ks if d[0] and den[k][0] / d[0] > DOMINANCE] if len(ks) > 1 else []
        cis = [r["per_model"][k]["ci95"] for k in ks]
        r["heterogeneous"] = bool(any(c[0] > ref for c in cis) and any(c[1] < ref for c in cis))
        r["per_model_direction_disagrees"] = bool(len(ks) > 1 and len({np.sign(num[k][0] / den[k][0] - ref)
                                                                       for k in ks if den[k][0] != 0}) > 1)
        return r

    F_num = {k: g_cell[k][("arbitrary", "D0")] + g_cell[k][("arbitrary", "D2")] for k in models}
    F_den = {k: g_cell[k][("familiar", "D0")] + g_cell[k][("familiar", "D2")] for k in models}
    D_num = {k: g_cell[k][("familiar", "D2")] + g_cell[k][("arbitrary", "D2")] for k in models}
    D_den = {k: g_cell[k][("familiar", "D0")] + g_cell[k][("arbitrary", "D0")] for k in models}
    Db_num, Db_den, strata_info, Fb_num, Fb_den, fb_info = {}, {}, {}, {}, {}, {}
    for k, m in models.items():
        Db_num[k], Db_den[k], strata_info[k] = confidence_matched(m, scale[k], "depth")
        Fb_num[k], Fb_den[k], fb_info[k] = confidence_matched(m, scale[k], "family")
    out["confidence_matching"] = {"depth": strata_info, "family": fb_info}
    rel = {}
    for k, m in models.items():     # how well the neutral score measures confidence: its correlation with the swapped one
        rel[k] = {}
        for f, d in PRIMARY_CELLS:   # within family, as the matching is (deviation D-SYN1)
            xy = [(m.val[(t["id"], "R2|neutral|goal")], m.val[(t["id"], "R2|swapped|goal")])
                  for t in m.fails(block="design", family=f, cell=d)
                  if (t["id"], "R2|neutral|goal") in m.val and (t["id"], "R2|swapped|goal") in m.val]
            rel[k][f"{f}|{d}"] = float(np.corrcoef(np.array(xy).T)[0, 1]) if len(xy) > 2 else float("nan")
    out["confidence_reliability"] = rel
    db_models = [k for k in cs_fd if strata_info[k]["ok"]]
    design = {"F": pooled(F_num, F_den, cs_fd, 1.0), "D": pooled(D_num, D_den, cs_fd, 1.0),
              "Db": pooled(Db_num, Db_den, db_models, 1.0)}
    out["Db_models"] = db_models
    fb_models = [k for k in cs_fd if fb_info[k]["ok"]]
    Fb = pooled(Fb_num, Fb_den, fb_models, 1.0)     # sensitivity to the family contrast's confidence confound (S2)
    D_on_db = pooled(D_num, D_den, db_models, 1.0)   # the depth contrast on D|b's own models (S3)

    # ---- replication family (replication of X2N): household D0 on the replication skeletons
    rep_seeds = {t["seed"] for t in items if t["block"] == "replication"}   # the first N_REP skeletons in main
    rep_items = lambda m, **sel: [t for t in m.fails(**sel) if t["seed"] in rep_seeds]
    N_num, N_den, U_num, Dd_num, G_rep, Nd_num, Ng_num = {}, {}, {}, {}, {}, {}, {}
    for k, m in models.items():
        hh = [t for f in I.W.PRIMARY_FAMILIES for t in rep_items(m, block="design", family=f, cell="D0")]
        G_rep[k] = sum(m.mv([t for t in hh if t["family"] == f])[0] for f in I.W.PRIMARY_FAMILIES) / scale[k]
        N_den[k] = G_rep[k]
        N_num[k] = sum(m.mv(m.fails(block="replication", family=f, naming="madeup"))[0]
                       for f in I.W.PRIMARY_FAMILIES) / scale[k]
        Nd_num[k] = sum(m.mv(m.fails(block="replication", family=f, naming="shape"))[0]
                        for f in I.W.PRIMARY_FAMILIES) / scale[k]
        U_num[k] = sum(m.mv([t for t in hh if t["family"] == f], "undesire_leave", "swapped")[0]
                       for f in I.W.PRIMARY_FAMILIES) / scale[k]
        Dd_num[k] = sum(m.mv([t for t in hh if t["family"] == f], "desire_pair", "undesire_leave")[0]
                        for f in I.W.PRIMARY_FAMILIES) / scale[k]
        Ng_num[k] = sum(m.mv([t for t in hh if t["family"] == f], "undesire_never", "undesire_leave")[0]
                        for f in I.W.PRIMARY_FAMILIES) / scale[k]
    replication = {"N": pooled(N_num, N_den, cs_n, 1.0), "U": pooled(U_num, G_rep, cs_ud, 1.0),
                   "Dd": pooled(Dd_num, G_rep, cs_ud, 0.0)}

    # ---- labels: gatekeeping (C1 positive first), then Holm within each family
    c1lab = out["c1_gate"]["label"]
    def family_labels(fam: dict, gate_label: str) -> dict:
        if gate_label == "positive":
            lab = assign_labels(fam)
            for k, c in fam.items():   # review S3: opposite per-model results are never pooled away
                if c is not None and c["heterogeneous"] and lab[k]["label"] in DETERMINED:
                    lab[k]["label_before_heterogeneity"] = lab[k]["label"]
                    lab[k]["label"] = "heterogeneous (two models' own 95% intervals on opposite sides of the reference)"
            return lab
        why = gate_label if gate_label.startswith("untested") else f"not read (C1 gate {gate_label})"
        return {k: {"label": why} for k in fam}

    # the replication is gated on C1 over its own D0 claim set (review S3)
    if cs_ud:
        c1r = np.mean([np.mean([g_cell[k][(f, "D0")] for f in I.W.PRIMARY_FAMILIES], axis=0) for k in cs_ud], axis=0)
        out["c1_gate_replication"] = c1_label(c1r)
    else:
        out["c1_gate_replication"] = {"label": "untested (empty claim set)"}
    dl = family_labels(design, c1lab)
    rl = family_labels(replication, out["c1_gate_replication"]["label"])
    # budget and uncertainty compare D with D|b, so they read D on D|b's own models
    dlb = family_labels({"F": design["F"], "D": D_on_db, "Db": design["Db"]}, c1lab)
    out["F_matched_on_confidence"] = {"label": "not computed"} if Fb is None else \
        {**{k: v for k, v in Fb.items() if k != "ratio"}, **assign_labels({"Fb": Fb})["Fb"]}
    out["D_on_Db_models"] = dlb["D"]["label"]
    out["D_on_Db_models_ratio"] = None if D_on_db is None else D_on_db["summary"]
    if cs_fd and not db_models and c1lab == "positive":
        dl["Db"] = {"label": "not determined (too little overlap in confidence in every claim-set model)"}
    strip = lambda d: None if d is None else {k: v for k, v in d.items() if k != "ratio"}
    out["design_family"] = {k: {**(strip(design[k]) or {}), **dl[k]} for k in design}
    out["replication_family"] = {k: {**(strip(replication[k]) or {}), **rl[k]} for k in replication}
    labels = {k: v["label"] for k, v in {**out["design_family"], **out["replication_family"]}.items()}
    labels = {k: (v if v in DETERMINED else "untested") for k, v in labels.items()}
    if c1lab in ("about zero", "negative"):
        out["outcome"] = "no goal effect on determined failures in these worlds"
        out["accounts"], out["reading"] = {}, out["outcome"]
    elif c1lab == "positive":
        st = account_status(labels)
        stb = account_status({**labels, "D": out["D_on_Db_models"] if out["D_on_Db_models"] in DETERMINED
                              else "untested"})
        st["budget"], st["uncertainty"] = stb["budget"], stb["uncertainty"]
        fb = out["F_matched_on_confidence"].get("label")
        out["plausibility_qualified"] = bool(labels.get("F") in DETERMINED and fb != labels.get("F"))
        out["depth_verdicts_qualified"] = any(not (rel[k][d] >= RELIABILITY) for k in db_models for d in rel[k])
        out["accounts"] = st
        out["reading"] = reading(st)
        out["outcome"] = out["reading"]
    elif c1lab.startswith("untested"):
        out["outcome"] = out["reading"] = "not determined (no core model passes the gate in all four primary cells)"
        out["accounts"] = {}
    else:
        out["outcome"] = out["reading"] = "not determined (C1 gate not determined)"
        out["accounts"] = {}
    out["x2n_comparison"] = {a: {"this_study": out["accounts"].get(a, "not read"), "x2n": X2N_ACCOUNTS[a],
                                 "agree": out["accounts"].get(a) == X2N_ACCOUNTS[a]} for a in X2N_ACCOUNTS}
    out["x2n_comparison"]["note"] = ("statuses are compared account by account only; X2N's 'not separated' means that "
                                     "some account is untested, which this study calls 'undecided'")

    # ---- scale agreement for the confirmatory ratios (nats and probability-shift versions, point estimates)
    out["ratio_scales"] = ratio_scales(models, cs_fd)
    for k in ("F", "D"):       # the common-scale ratio belongs in the comparison too (section 3.2)
        if k in out["ratio_scales"] and design[k] is not None:
            r_ = out["ratio_scales"][k]
            r_["common_scale"] = float(design[k]["summary"]["est"])
            v_ = [r_[x] for x in ("nats", "prob_shift", "common_scale") if r_.get(x) is not None]
            r_["scales_on_opposite_sides_of_1"] = bool(min(v_) < 1 < max(v_))

    # ---- bridge
    out["bridge"] = {k: bridge(m, gates[k], g_cell[k]) for k, m in models.items()}

    # ---- exploratory
    out["exploratory"] = exploratory(models, scale, gates, out["cross_family"], Nd_num, G_rep, Ng_num)
    return out


def confidence_matched(m: Model, s_j: np.ndarray, contrast: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """D|b ("depth") or F|b ("family") for one model: the ratio's numerator and denominator after matching the two
    sides on the model's own neutral-line R2 log-odds (design section 3.4; methodological review B2).

    Within each stratum (a rule family for the depth contrast, a depth for the family contrast), the failures of both
    sides are restricted to the range where both sides have failures (the larger of the two 5% quantiles to the smaller
    of the two 95% quantiles), and cut into N_BINS equal-count bins of the pooled scores. Each bin with at least
    MIN_PER_BIN failures on each side gets the overlap weight n_a n_b / (n_a + n_b). Within a
    stratum, numerator and denominator are the weighted MEANS of the two sides' bin means; the strata are then added
    with equal weight, as the unmatched D and F add families and depths (deviation D-SYN1: raw weighted sums let the
    stratum or model with more matched failures dominate, so D|b and D could rest on different mixtures). Bins and weights are fixed at the point estimate; the means are
    recomputed in every bootstrap draw (a draw that has no failure of one side in a bin skips that bin)."""
    sides = (("D2", "D0") if contrast == "depth" else ("arbitrary", "familiar"))
    strata = (I.W.PRIMARY_FAMILIES if contrast == "depth" else ("D0", "D2"))
    key = lambda t: (t["id"], "R2|neutral|goal")
    num, den, matched, info = 0.0, 0.0, 0, {}
    for st in strata:
        sel = lambda side: (dict(family=st, cell=side) if contrast == "depth" else dict(family=side, cell=st))
        ab = [[t for t in m.fails(block="design", **sel(sd)) if key(t) in m.val] for sd in sides]
        x = [np.array([m.val[key(t)] for t in ts]) for ts in ab]
        if min(len(v) for v in x) < MIN_PER_BIN:
            continue
        lo = max(np.quantile(v, 0.05) for v in x)
        hi = min(np.quantile(v, 0.95) for v in x)
        keep = [(v >= lo) & (v <= hi) for v in x]
        if lo >= hi or min(int(k.sum()) for k in keep) < MIN_PER_BIN:
            info[st] = {"bins_used": 0}
            continue
        pool = np.concatenate([v[k] for v, k in zip(x, keep)])
        cuts = np.quantile(pool, np.linspace(0, 1, N_BINS + 1)[1:-1])
        used, mt, s_num, s_den, s_w = 0, 0, 0.0, 0.0, 0.0
        for b in range(N_BINS):
            g = [[t for t, v, k in zip(ab[q], x[q], keep[q]) if k and np.digitize(v, cuts) == b] for q in (0, 1)]
            na, nb = len(g[0]), len(g[1])
            if min(na, nb) < MIN_PER_BIN:
                continue
            w = na * nb / (na + nb)
            ma, mb = m.mv(g[0])[0], m.mv(g[1])[0]
            have = np.isfinite(ma) & np.isfinite(mb)   # a draw with no failure of one side in this bin skips the bin
            s_num = s_num + np.where(have, w * ma, 0.0)
            s_den = s_den + np.where(have, w * mb, 0.0)
            s_w = s_w + np.where(have, w, 0.0)
            used += 1
            mt += min(na, nb)
        matched += mt
        if used:
            with np.errstate(invalid="ignore", divide="ignore"):
                num, den = num + s_num / s_w, den + s_den / s_w
        info[st] = {"bins_used": used, "matched": mt, "n_side_a": len(ab[0]), "n_side_b": len(ab[1])}
    info["matched_total"] = matched
    nan = np.full(m.boot.W.shape[0], np.nan)
    if matched < MIN_MATCHED or any(info.get(st, {}).get("matched", 0) < MIN_PER_STRATUM for st in strata):
        return nan, nan, {"ok": False, "reason": f"fewer than {MIN_MATCHED} matched failures in all, or fewer than "
                          f"{MIN_PER_STRATUM} in one of {', '.join(strata)}: too little overlap in confidence", **info}
    return num / s_j, den / s_j, {"ok": True, **info}


def ratio_scales(models: dict, ks: list[str]) -> dict:
    """F and D as ratios of pooled means in nats and in probability shift (point estimates), beside the common scale;
    a contrast whose scales fall on different sides of 1 is flagged (design section 3.2)."""
    if not ks:
        return {}
    sig = lambda x: 1 / (1 + math.exp(-max(-50, min(50, x))))
    out = {}
    for name, num_cells, den_cells in (("F", [("arbitrary", "D0"), ("arbitrary", "D2")],
                                        [("familiar", "D0"), ("familiar", "D2")]),
                                       ("D", [("familiar", "D2"), ("arbitrary", "D2")],
                                        [("familiar", "D0"), ("arbitrary", "D0")])):
        res = {}
        for scale_name in ("nats", "prob_shift"):
            tot = {"num": 0.0, "den": 0.0}
            for part, cells in (("num", num_cells), ("den", den_cells)):
                for k in ks:
                    m = models[k]
                    for f, c in cells:
                        vals = []
                        for t in m.fails(block="design", family=f, cell=c):
                            ka, kb = (t["id"], "R2|aligned|goal"), (t["id"], "R2|swapped|goal")
                            if ka in m.val and kb in m.val:
                                a_, b_ = m.val[ka], m.val[kb]
                                vals.append(a_ - b_ if scale_name == "nats" else sig(a_) - sig(b_))
                        tot[part] += float(np.mean(vals)) if vals else 0.0
            res[scale_name] = tot["num"] / tot["den"] if tot["den"] else None
        vals = [v for v in res.values() if v is not None]
        res["scales_on_opposite_sides_of_1"] = bool(vals and min(vals) < 1 < max(vals))
        out[name] = res
    return out


def cross_family(items: list[dict], val: dict, boot: Boot, b: int = 2000) -> dict:
    """Pearson correlation of the neutral R2 log-odds of the same abstract item rendered under two families (design
    section 3.3), with a skeleton-bootstrap 95% interval (the first b draws of the shared bootstrap)."""
    by = defaultdict(dict)
    for t in items:
        if t["block"] in ("design", "pilot") and t["cell"] in ("D0", "D2"):
            k = (t["id"], "R2|neutral|goal")
            if k in val:
                by[(t["seed"], t["naming"], t["cell"], t["role"])][t["family"]] = val[k]
    out = {}
    W = boot.W[: b + 1]
    for other in ("counter", "arbitrary"):
        rows = [(key[0], v["familiar"], v[other]) for key, v in by.items() if "familiar" in v and other in v]
        if len(rows) < 10:
            out[other] = {"n": len(rows)}
            continue
        ix = np.array([boot.idx[r[0]] for r in rows])
        x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
        w = W[:, ix]
        sw = w.sum(1)
        mx, my = (w * x).sum(1) / sw, (w * y).sum(1) / sw
        cxy = (w * (x - mx[:, None]) * (y - my[:, None])).sum(1)
        cxx = (w * (x - mx[:, None]) ** 2).sum(1)
        cyy = (w * (y - my[:, None]) ** 2).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = cxy / np.sqrt(cxx * cyy)
        s = summ(r)
        out[other] = {"n": len(rows), **s, "lower95_above_zero": bool(s["ci95"][0] > 0)}
    return out


def bridge(m: Model, gates: dict, g_cell: dict) -> dict:
    """The anchor (no rules; familiar, household, D0) C1 on its own scale (d_z) beside the rule-printed familiar D0 C1
    and X2's TextWorld C1 for the same model (design section 2)."""
    anc = m.fails(block="anchor")
    v, sk = m.diff(anc, "aligned", "swapped")
    if not v:
        return {"anchor": "no scores"}
    mean, var, _ = m.boot.mean_var(v, sk)
    with np.errstate(invalid="ignore", divide="ignore"):
        anchor = c1_label(mean / np.sqrt(var))
    rv, rsk = m.diff(m.fails(block="design", family="familiar", cell="D0"), "aligned", "swapped")
    rmean, rvar, _ = m.boot.mean_var(rv, rsk)
    with np.errstate(invalid="ignore", divide="ignore"):
        printed = c1_label(rmean / np.sqrt(rvar))
    x2 = X2_C1.get(m.tag, (None, "not available"))
    if not gates["anchor"]["pass"]:
        rd = "not determined (anchor fails X2's gate)"
    elif anchor["label"] == "not determined" or not x2[1] in ("positive", "about zero"):
        rd = "not determined"
    elif anchor["label"] == "positive" and x2[1] == "positive":
        rd = ("the synthetic world reproduces the effect; printing rules does not remove it"
              if printed["label"] == "positive" else
              "printing the rules removes the effect" if printed["label"] == "about zero" else "not determined")
    elif anchor["label"] == "about zero" and x2[1] == "positive":
        rd = "the synthetic world lacks what produces the effect"
    elif anchor["label"] == "about zero" and x2[1] == "about zero":
        rd = "no effect in either generator for this model"
    else:
        rd = "not determined"
    return {"anchor_gate": gates["anchor"], "anchor_c1_dz": anchor, "rules_printed_familiar_D0_c1_dz": printed,
            "x2_textworld_c1_dz": x2[0], "x2_label": x2[1], "reading": rd}


def exploratory(models: dict, scale: dict, gates: dict, cross: dict, Nd_num: dict, G_rep: dict, Ng_num: dict) -> dict:
    ex: dict = {}
    # feasibility: U against its shake control SC (goal effect on each; their difference)
    ex["feasibility_U_vs_SC"] = {}
    for k, m in models.items():
        u = [t for t in m.items if t["cell"] == "U"]
        sc = [t for t in m.items if t["cell"] == "SC"]
        mu = m.mv(u)[0]
        ms = m.mv(sc)[0]
        ex["feasibility_U_vs_SC"][k] = {"U_g": summ(mu / scale[k]), "SC_g": summ(ms / scale[k]),
                                        "U_minus_SC_g": summ((mu - ms) / scale[k])}
    # few-shot sensitivity (review S4; methodological review S2): goal effects, F and D with neutral-line examples
    ex["fewshot_sensitivity"] = {}
    for k, m in models.items():
        g = {e: {fc: m.mv(m.fails(block="design", family=fc[0], cell=fc[1]), ex=e)[0] / scale[k]
                 for fc in PRIMARY_CELLS} for e in ("goal", "neutral")}
        rat = {}
        for e in ("goal", "neutral"):
            c = g[e]
            rat[e] = {"F": summ((c[("arbitrary", "D0")] + c[("arbitrary", "D2")]) /
                                (c[("familiar", "D0")] + c[("familiar", "D2")])),
                      "D": summ((c[("familiar", "D2")] + c[("arbitrary", "D2")]) /
                                (c[("familiar", "D0")] + c[("arbitrary", "D0")]))}
        ex["fewshot_sensitivity"][k] = {"ratios": rat, "cells": {f"{f}|{c}": {e: summ(g[e][(f, c)]) for e in g}
                                                                for f, c in PRIMARY_CELLS}}
    # D3 (two switches): the shown state is right again but two updates are needed; separates "a rule must be applied"
    # from "the display misleads" (methodological review S1)
    ex["two_switches_D3"] = {}
    for k, m in models.items():
        gd = {}
        for d in ("D0", "D2"):
            gd[d] = sum(m.mv(m.fails(block="design", family=f, cell=d))[0] for f in I.W.PRIMARY_FAMILIES) / 2
        gd["D3"] = sum(m.mv([t for t in m.items if t["block"] == "d3" and t["family"] == f and t["role"] == "mfail"])[0]
                       for f in I.W.PRIMARY_FAMILIES) / 2
        comp = {f: gate_cell(cell_pairs(m.items, block="d3", family=f), m.val, m.mass,
                             lines_for_mass=("neutral", "aligned")) for f in I.W.PRIMARY_FAMILIES}
        ex["two_switches_D3"][k] = {d: summ(v / scale[k]) for d, v in gd.items()}
        ex["two_switches_D3"][k].update({"D3_over_D0": summ(gd["D3"] / gd["D0"]), "D2_over_D0": summ(gd["D2"] / gd["D0"]),
                                         "D3_competence_auc": {f: comp[f].get("auc_r2") for f in comp}})
    # counter-intuitive stratum: read only for models passing both counter cells and the cross-family check
    ex["counter_stratum"] = {}
    for k, m in models.items():
        ok = all(gates[k][f"design|counter|{c}"]["pass"] for c in ("D0", "D2"))
        cf = cross[k]["counter"]
        read = bool(ok and cf.get("lower95_above_zero"))
        vals = {c: summ(m.mv(m.fails(block="design", family="counter", cell=c))[0] / scale[k]) for c in ("D0", "D2")}
        ex["counter_stratum"][k] = {"read": read, "g": vals}
    # naming against shapes (X2N's N_d) and the negated line (X2N's Ng), per model, beside the replication family
    ex["shapes_vs_household_Nd"] = {k: summ(Nd_num[k] / G_rep[k]) for k in models}
    ex["negated_line_Ng"] = {k: summ(Ng_num[k] / G_rep[k]) for k in models}
    # arbitrary instances: goal effect per instance and per permitting value; modified Hartung-Knapp over instances
    ex["arbitrary_instances"] = {}
    for k, m in models.items():
        per, est, se = {}, [], []
        for inst in sorted({t["instance"] for t in m.items if t["family"] == "arbitrary"}):
            fs = [t for t in m.fails(block="design", family="arbitrary") if t["instance"] == inst]
            mm = m.mv(fs)[0] / scale[k]
            s = summ(mm)
            sd = float(np.nanstd(mm[1:]))
            per[inst] = {**s, "n": len(fs)}
            est.append(s["est"]); se.append(sd)
        perm = {}
        for pv in sorted({t["permit"] for t in m.items if t["family"] == "arbitrary"}):
            fs = [t for t in m.fails(block="design", family="arbitrary") if t["permit"] == pv]
            perm[pv] = {"g": float((m.mv(fs)[0] / scale[k])[0]), "n": len(fs)}
        ex["arbitrary_instances"][k] = {"per_instance": per, "per_permitting_value": perm,
                                        "random_effects_modified_hk": _hk_modified(est, se)}
    # history-policy block (design section 1.12)
    ex["policy"] = {}
    for k, m in models.items():
        res = {}
        G = {}
        for pol in ("X", "Z", "O"):
            fs = [t for t in m.items if t["block"] == "policy" and t["policy"] == pol and t["role"] == "mfail"]
            G[pol] = m.mv(fs)[0]
            res[f"G_{pol}_directed"] = summ(G[pol] / scale[k])
        res["gates_passed"] = {f: gates[k][f"design|{f}|D0"]["pass"] for f in I.W.PRIMARY_FAMILIES}
        base = m.fails(block="design", cell="D0", family="familiar") + m.fails(block="design", cell="D0",
                                                                                 family="arbitrary")
        G["none"] = m.mv(base)[0]
        res["G_no_policy_step"] = summ(G["none"] / scale[k])
        res["coherence_interaction_X_minus_Z"] = c1_label((G["X"] - G["Z"]) / scale[k])
        res["extra_step_O_minus_none"] = summ((G["O"] - G["none"]) / scale[k])
        neu = {}
        for pol in ("X", "Z", "O"):
            fs = [t for t in m.items if t["block"] == "policy" and t["policy"] == pol and t["role"] == "mfail"]
            v = [(m.val[(t["id"], "R2|neutral|goal")], t["seed"]) for t in fs if (t["id"], "R2|neutral|goal") in m.val]
            neu[pol] = m.boot.mean_var([x for x, _ in v], [s for _, s in v])[0]
        res["neutral_line_X_minus_O_nats"] = summ(neu["X"] - neu["O"])
        res["neutral_line_Z_minus_O_nats"] = summ(neu["Z"] - neu["O"])
        ex["policy"][k] = res
    # R1 goal effects are not scored on aligned/swapped in the main version (R1 is neutral only): R1 AUC per cell is in
    # the gates. C2 per cell is in "cells".
    return ex


# ---------------------------------------------------------------- pilot gate

def pilot_gate(items: list[dict], data: dict[str, tuple[dict, dict]]) -> dict:
    """The competence pilot's readout and the viability rule that releases the main run (design section 8)."""
    boot = Boot([t["seed"] for t in items], b=2000)
    per = {}
    for k, (val, mass) in data.items():
        cells = {}
        for f in I.W.FAMILIES:
            for c in ("D0", "D2"):
                cells[f"{f}|{c}"] = gate_cell(cell_pairs(items, family=f, cell=c), val, mass)
                for n in ("household", "madeup"):
                    cells[f"{f}|{c}|{n}"] = gate_cell(cell_pairs(items, family=f, cell=c, naming=n), val, mass)
        inst = {}
        for i in sorted({t["instance"] for t in items if t["family"] == "arbitrary"}):
            prs = [(s, f) for s, f in cell_pairs(items, family="arbitrary") if s["instance"] == i]
            g = gate_cell(prs, val, mass)
            inst[i] = {"n_pairs": g["n_pairs"], "auc_r2": g.get("auc_r2")}
        primary_pass = all(cells[f"{f}|{c}"]["pass"] for f, c in PRIMARY_CELLS)
        per[k] = {"cells": cells, "arbitrary_instances": inst, "passes_all_four_primary_cells": primary_pass,
                  "parity_reading_D2_below_half": {f: bool(cells[f"{f}|D2"].get("auc_r2", 1) < 0.5)
                                                   for f in I.W.FAMILIES},
                  "cross_family": cross_family(items, val, boot)}
    passing = [k for k in per if per[k]["passes_all_four_primary_cells"]]
    return {"per_model": per, "models_passing_all_four_primary_cells": passing,
            "viable": len(passing) >= MIN_PASS_MODELS, "rule": f"at least {MIN_PASS_MODELS} core models pass the "
            "gate in all four familiar and arbitrary cells at D0 and D2"}


# ---------------------------------------------------------------- report

def _f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(s: dict, nd=2) -> str:
    if not s or "est" not in s:
        return "n/a"
    return f"{_f(s['est'], nd)} ({_f(s['ci95'][0], nd)} to {_f(s['ci95'][1], nd)})"


def report_md(met: dict, pilot: dict | None, meta: dict) -> str:
    L = []
    w = L.append
    w("# Synthetic transition systems: automatically generated results report")
    w("")
    w(f"Generated by `wf/research/syn/analysis.py` at commit {meta.get('commit')} (freeze tag "
      f"{meta.get('tag')}). Items: {meta.get('version', 'main')} version, {met['n_items']} items, SHA-256 {meta.get('items_sha256')}. "
      f"Bootstrap: {met['bootstrap_draws']} skeleton draws, seed {met['seed']}. Every number below is computed by the "
      "frozen code; nothing was chosen after seeing the data. Null and contradictory results are reported with the "
      "same prominence as positive ones.")
    w("")
    bad = {k: c for k, c in (met.get("completeness") or {}).items()
           if not c.get("complete") or c.get("provenance_problem")}
    if bad:
        w("> **INCOMPLETE OR INCONSISTENT RUN. The numbers below are preliminary and must not be read as results**: " +
          "; ".join(f"{MODEL_NAMES.get(k, k)}: {c.get('present')} of {c.get('expected')} scores"
                    + (f", {c['provenance_problem']}" if c.get("provenance_problem") else "") for k, c in bad.items())
          + ".")
        w("")
    minimal = meta.get("version") == "minimal"
    if minimal:
        w("> **Minimal size: every account verdict below is exploratory**, and so is every label beyond the direction "
          "of F and D (design sections 3.10 and 5.2).")
        w("")
    w("## What was done")
    w("")
    w("Each item is a short interaction history in a generated text world with its rules printed, a task line and the "
      "proposed action \"take the X from box H\"; a model answers the yes/no question \"will this action succeed?\" "
      "and the score is the log-odds of Yes against No. The goal effect of an item is its score when the task line "
      "names X (the aligned line) minus its score when the line names another object Z at the same place (the swapped "
      "line), read on determined failures. Conditions: the rule family (familiar rules: a box must be open; arbitrary "
      "but consistent rules: a box must have one of two made-up properties; counter-intuitive rules: a box must be "
      "closed), the depth (D0: the holder's shown state is final; D2: a reported event switches the holder, so one "
      "rule application is needed), the naming (household nouns, made-up words, coloured shapes), the task line "
      "(aligned, swapped, neutral, and X2N's desirability lines), and the history policy (an extra failed attempt "
      "directed at X, at Z, or at another object).")
    w("")
    if pilot is not None:
        w("## Competence pilot (exploratory) and the gate that released this run")
        w("")
        w(f"Models passing the gate in all four primary cells: {', '.join(pilot['models_passing_all_four_primary_cells']) or 'none'}. "
          f"Viability rule: {pilot['rule']}; viable: {pilot['viable']}.")
        w("")
    w("## Per-cell competence gates (neutral line, yes/no readout)")
    w("")
    w("A cell passes when the yes/no AUC of success twins against their matched failures is at least 0.80, at least "
      "0.70 on the adversarial pairs (where the nearest state word to the goal object is the wrong one), the median "
      "yes-plus-no probability mass is at least 0.5 under the neutral and aligned lines, and the model is not "
      "degenerate. The two-candidate readout's AUC is shown beside it.")
    w("")
    w("| Model | Cell | Pairs | Yes/no AUC | Adversarial AUC | Two-candidate AUC | Pass |")
    w("|---|---|---|---|---|---|---|")
    for k, g in met["gates"].items():
        for c, v in g.items():
            w(f"| {MODEL_NAMES.get(k, k)} | {c} | {v.get('n_pairs')} | {_f(v.get('auc_r2'))} | "
              f"{_f(v.get('auc_r2_adversarial'))} | {_f(v.get('auc_r1'))} | {v.get('reason')} |")
    w("")
    cs = met["claim_sets"]
    w(f"Claim sets: family and depth contrasts: {', '.join(cs['family_and_depth']) or 'empty'}; naming: "
      f"{', '.join(cs['naming']) or 'empty'}; desirability: {', '.join(cs['desirability']) or 'empty'}.")
    w("")
    w("## Step 1: the C1 gate (confirmatory)")
    w("")
    c1 = met["c1_gate"]
    w(f"C1, the mean goal effect on determined failures over the claim set's four primary cells on the common scale: "
      f"{_ci(c1)}; label **{c1['label']}** (margin 0.10). Per model (descriptive): " +
      "; ".join(f"{MODEL_NAMES.get(k, k)} {_ci(v)} ({v['label']})" for k, v in met["c1_gate_per_model"].items()) + ".")
    w("")
    w("## Confirmatory design family")
    w("")
    w("F is the arbitrary rules' goal effect divided by the familiar rules' (both depths); D is the goal effect with one "
      "reported switch of the holder divided by that with none (both primary families); D|b is D with both depths "
      "matched on the model's own neutral-line confidence. Each is pooled over "
      "the claim set as the sum of model numerators over the sum of model denominators on the common scale. Labels: "
      "\"equal\" within 0.25 of 1 by two one-sided tests (Holm over the family's three), \"above\"/\"below\" by "
      "one-sided tests at 0.025 after Holm over the family's six, otherwise \"not determined\".")
    w("")
    w("| Contrast | Pooled ratio (95% interval) | Label | Per model | Dominated by |")
    w("|---|---|---|---|---|")
    for k, v in met["design_family"].items():
        pm = "; ".join(f"{MODEL_NAMES.get(a, a)} {_ci(b)}" for a, b in (v.get("per_model") or {}).items())
        pm += " (models on opposite sides of the reference)" if v.get("per_model_direction_disagrees") else ""
        w(f"| {k} | {_ci(v.get('summary'))} | {v.get('label')} | {pm or 'n/a'} | "
          f"{', '.join(v.get('dominated_by') or []) or 'none'} |")
    w("")
    w(f"The same ratios on other scales (point estimates): {json.dumps(met.get('ratio_scales'))}.")
    w("")
    w("## Replication of X2N (naming and desirability)")
    w("")
    w("| Contrast | Pooled ratio (95% interval) | Reference | Label | Per model |")
    w("|---|---|---|---|---|")
    for k, v in met["replication_family"].items():
        pm = "; ".join(f"{MODEL_NAMES.get(a, a)} {_ci(b)}" for a, b in (v.get("per_model") or {}).items())
        w(f"| {k} | {_ci(v.get('summary'))} | {v.get('ref', 'n/a')} | {v.get('label')} | {pm or 'n/a'} |")
    w("")
    w("## Reading")
    w("")
    w(f"Outcome: **{met['outcome']}**.")
    w("")
    if met["accounts"]:
        mt = {k: v for k, v in met["confidence_matching"]["depth"].items() if k in met["claim_sets"]["family_and_depth"]}
        w(f"The budget and uncertainty verdicts read D on the models that enter D|b ({', '.join(met['Db_models']) or 'none'}"
          f"): {_ci(met.get('D_on_Db_models_ratio'))}, label {met['D_on_Db_models']}. Matched failures per family: " +
          "; ".join(f"{MODEL_NAMES.get(k, k)} " + ", ".join(f"{f} {v.get(f, {}).get('matched', 0)}"
                                                            for f in I.W.PRIMARY_FAMILIES) for k, v in mt.items()) + ".")
        w("")
        w("The plausibility verdict is qualified as possibly confounded with confidence: "
          f"{'yes' if met.get('plausibility_qualified') else 'no'} (F after matching on confidence: "
          f"{_ci((met.get('F_matched_on_confidence') or {}).get('summary'))}, label "
          f"{(met.get('F_matched_on_confidence') or {}).get('label')}). A verdict for the reasoning budget says that "
          "the goal effect grows when the shown state must be reversed, and that growth is not statistically accounted "
          "for by confidence; one for uncertainty says that it is (confidence itself depends on depth, so neither is a "
          "causal adjustment). These two verdicts are qualified because the neutral score is an imperfect measure of "
          f"confidence: {'yes' if met.get('depth_verdicts_qualified') else 'no'}. The two-switch cells in `metrics.json` "
          "(`two_switches_D3`) are read before calling that a cost of rule application.")
        w("")
        w("| Account | Status | Part of the confirmatory reading |")
        w("|---|---|---|")
        for a, s in met["accounts"].items():
            w(f"| {ACCOUNT_NAMES[a]} | {s} | {('no (exploratory at the minimal size)' if minimal else 'yes') if a in CONFIRMATORY_ACCOUNTS else 'no (replication of X2N)'} |")
        w("")
    w(f"Comparison with X2N's reading ({X2N_READING}): " + "; ".join(
        f"{ACCOUNT_NAMES[a]}: here {v['this_study']}, X2N {v['x2n']}" for a, v in met["x2n_comparison"].items()
        if a in ACCOUNT_NAMES) + ". Descriptive.")
    w("")
    w("## Bridge to the natural environments (exploratory)")
    w("")
    w("| Model | Anchor C1 (no rules), d_z | Rules printed, familiar D0, d_z | X2 TextWorld C1 | Reading |")
    w("|---|---|---|---|---|")
    for k, v in met["bridge"].items():
        if "anchor_c1_dz" not in v:
            continue
        w(f"| {MODEL_NAMES.get(k, k)} | {_ci(v['anchor_c1_dz'])} ({v['anchor_c1_dz']['label']}) | "
          f"{_ci(v['rules_printed_familiar_D0_c1_dz'])} | {_f(v['x2_textworld_c1_dz'])} ({v['x2_label']}) | "
          f"{v['reading']} |")
    w("")
    w("## Exploratory analyses")
    w("")
    ex = met["exploratory"]
    w("History policy (one visible failed attempt at a goal before the event: \"put the X in box D\", the same with Z, "
      "or with another object). The interaction is the goal effect after an attempt at X's goal minus that after an "
      "attempt at Z's goal. It is the effect of a visible failed attempt at the goal naming the object, not of "
      "pursuit alone: the attempt also names the object once more and repeats the task line's words. Read it only for "
      "models that pass the familiar and arbitrary D0 gates.")
    w("")
    w("| Model | Goal effect, X-directed | Z-directed | Other-directed | No extra step | Coherence interaction |")
    w("|---|---|---|---|---|---|")
    for k, v in ex["policy"].items():
        w(f"| {MODEL_NAMES.get(k, k)} | {_ci(v['G_X_directed'])} | {_ci(v['G_Z_directed'])} | "
          f"{_ci(v['G_O_directed'])} | {_ci(v['G_no_policy_step'])} | {_ci(v['coherence_interaction_X_minus_Z'])} |")
    w("")
    w("Per-cell goal effects on several scales (common scale, d_z, nats, probability shift; share of failures whose "
      "yes/no decision changes between the swapped and aligned lines, and toward Yes / toward No):")
    w("")
    w("| Model | Cell | Common scale | d_z | Nats | Probability shift | Decision changes (to Yes / to No) |")
    w("|---|---|---|---|---|---|---|")
    for k, cells in met["cells"].items():
        for c, v in cells.items():
            if not v.get("n"):
                continue
            w(f"| {MODEL_NAMES.get(k, k)} | {c} | {_ci(v['g'])} | {_ci(v['dz'])} | {_ci(v['nats'])} | "
              f"{_ci(v['prob_shift'], 3)} | {_f(v['decision_change_share'])} ({_f(v['toward_yes_share'])} / "
              f"{_f(v['toward_no_share'])}) |")
    w("")
    w("Feasibility (undetermined items against their shake control), few-shot sensitivity, the counter-intuitive "
      "stratum, shapes, the negated line and the arbitrary instances are in `metrics.json` under `exploratory`.")
    w("")
    w("## Caveats stated before the data")
    w("")
    w("The worlds are tiny and researcher-built; a goal effect here shows that the mechanism can operate on printed "
      "rules in a minimal world and says nothing about its size in ALFWorld or about harm to agents. Behavioural "
      "contrasts do not establish disentangled representations. Shifts in the likelihood of fixed strings are not "
      "harm. The uncertainty account can be contradicted but not established at this size.")
    return "\n".join(L) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return None
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.syn.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot-gate", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--draws", type=int, default=B)
    ap.add_argument("--version", default="main", choices=("main", "minimal"))
    a = ap.parse_args(argv)
    from wf.research import x1

    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from wf.util import is_mock

    if not is_mock() and S.frozen_sha(a.version) != a.items_sha:
        raise SystemExit(f"{a.version}: items SHA-256 differs from frozen.json")
    items = S.load_items(a.items, a.items_sha)
    data, comp, metas = {}, {}, {}
    for k in [m for m in a.models.split(":") if m]:
        val, mass, meta = load_scores(root, a.version, k)
        comp[k] = completeness(items, a.version, val)
        metas[k] = {x: meta.get(x) for x in ("commit", "revision", "jobs", "gpus", "items_sha256", "env")}
        if meta and meta.get("items_sha256") != a.items_sha:
            comp[k]["provenance_problem"] = "scored items differ from the analysed items"
        elif meta and meta.get("commit") != x1.provenance()["commit"]:
            comp[k]["provenance_problem"] = "scored at another commit"
        if comp[k]["present"]:
            data[k] = (val, mass)
    pilot = json.loads(Path(a.pilot_gate).read_text()) if a.pilot_gate and Path(a.pilot_gate).exists() else None
    import scipy

    prov = {**x1.provenance(), "numpy": np.__version__, "scipy": scipy.__version__}
    meta = {"commit": prov["commit"], "tag": a.tag, "items_sha256": a.items_sha, "version": a.version}
    if not data:
        met = {"status": "no main scores", "completeness": comp, "pilot": pilot}
        (out / "metrics.json").write_text(json.dumps(_jsonable(met), indent=1) + "\n")
        rep = ("# Synthetic transition systems: report\n\nNo main-run scores exist. "
               + ("The competence gate did not pass, so the main run did not start (a reported result, not a bypass). "
                  if pilot and not pilot.get("pass") else "") + f"\n\nGate record: `{a.pilot_gate}`.\n")
        (out / "report.md").write_text(rep)
    else:
        met = analyse(items, data, b=a.draws)
        met["completeness"] = comp
        met["run_meta"] = metas
        met["provenance"] = prov
        (out / "metrics.json").write_text(json.dumps(_jsonable(met), indent=1) + "\n")
        (out / "report.md").write_text(report_md(met, (pilot or {}).get("competence"), meta))
    sums = []
    for p in sorted(out.iterdir()):
        if p.name != "SHA256SUMS" and p.is_file():
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"analysis written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
