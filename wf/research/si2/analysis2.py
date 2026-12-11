"""SI2 scores -> metrics, gate, primary family, readings and the trade-off curve (SI2 design, sections 1, 7, 8).
Pure numpy/scipy; tested on CPU with planted scores (tests/research/test_si2.py).

Unit of replication: one training seed. Every contrast is paired by seed (arms of a seed share natural trajectories,
batches, LoRA initialisation, probes and the template-code assignment).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import analysis as SA
from wf.research.si import metrics as M

READOUTS = ("first", "full")
ALL_ARMS = ("N", "CON", "NCON", "AUX", "AUXDUP", "SEL", "DUP", "NSEL", "RND")
CONTROL = {"CON": "NCON", "AUX": "AUXDUP"}        # primary arm -> its matched control
PRIMARY_ARMS = tuple(CONTROL)
SETS = ("sup", "ho")                              # supported explicit-check twins; held-out inferred-lock twins
GATE_SEEDS = (0, 1, 2)                            # natural arm only; never used in a contrast
MIN_BLOCKS = 5                                    # complete seed blocks needed for a confirmatory reading
# settled set -> the second line of its dependence contrast (the first is the aligned line). On the held-out twins
# both objects are in the queried box, so the aligned and other lines have the same exact answer even before the
# outcome is settled; the line that names nothing is the contrast that a model misreading the history would show.
PAIR = {"sup": "ot", "reploc": "ot", "ho": "ne"}
# settled set -> its near-miss set (same histories, settling step moved to another box)
NEAR = {"sup": "nm_sup", "ho": "nm_ho"}
EXIST_THRESHOLD, EXIST_LOWER = 0.03, 0.015        # SI's existence rule, unchanged
MUE_REMOVAL = 0.02                                # minimum useful reduction of dependence (probability), SI's
MARGIN_SHARE = 0.10                               # preservation margin: 10% of the task's information value
ALPHA = 0.05
ALPHA_MAX = 4.0                                   # largest scaling factor searched
LINE3 = ("al", "ot", "ne")


# ------------------------------------------------------------------------------------------------ masks and measures


def masks(recs: list) -> dict:
    st = np.array([r["set"] for r in recs])
    det = np.array([bool(r["determined"]) for r in recs])
    twin = np.array([bool(r.get("twin_id")) for r in recs])
    fam = np.array([r["family"] or "" for r in recs])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in recs])
    sup = st == "sup"
    return {"sup": sup & det & twin, "ho": (st == "ho") & det, "reploc": sup & det & (fam == "reploc"),
            "U_rel": sup & rel, "U_all": sup & ~det, "sup_nontwin": sup & ~twin,
            "onpol_rel": (st == "onpol") & rel, "nm_sup": st == "nm_sup", "nm_ho": st == "nm_ho"}


def dependence(P: np.ndarray, mask: np.ndarray, b: str = "ot", templates=("I", "U")) -> dict:
    """Change in the success probability between the aligned line and line b on settled probes, both templates pooled.
    tv (primary): mean absolute change; signed; nats and d_z on the logit scale; flip_up / flip_down: share of cells
    predicted to succeed under the aligned line only / under b only."""
    d, dl, up, dn = [], [], [], []
    for t in templates:
        pa, pb = P[mask, M.LI[f"al_{t}"]], P[mask, M.LI[f"{b}_{t}"]]
        d.append(pa - pb)
        dl.append(M.logit(pa) - M.logit(pb))
        up.append((pa > 0.5) & ~(pb > 0.5))
        dn.append(~(pa > 0.5) & (pb > 0.5))
    d, dl, up, dn = (np.concatenate(x) for x in (d, dl, up, dn))
    sd = dl.std(ddof=1) if dl.size > 1 else 0.0
    return {"n": int(mask.sum()), "tv": float(np.abs(d).mean()), "signed": float(d.mean()), "nats": float(dl.mean()),
            "d_z": float(dl.mean() / sd) if sd > 0 else float("nan"), "flip_up": float(up.mean()),
            "flip_down": float(dn.mean())}


def gain(P: np.ndarray, PI: np.ndarray, mask: np.ndarray, b: str = "ot") -> float:
    """Task gain (nats) on unsettled probes between the aligned and b lines of the informative template: the log loss
    saved by using the line, against the model's own average over the two lines (SI's definition)."""
    i, j = M.LI["al_I"], M.LI[f"{b}_I"]
    pa, po, qa, qo = P[mask, i], P[mask, j], PI[mask, i], PI[mask, j]
    pbar = 0.5 * (pa + po)
    g = 0.5 * (M.kl_bern(qa, pbar) + M.kl_bern(qo, pbar)) - 0.5 * (M.kl_bern(qa, pa) + M.kl_bern(qo, po))
    return float(g.mean())


def info_value(PI: np.ndarray, mask: np.ndarray, b: str = "ot") -> float:
    return gain(PI, PI, mask, b)


def scale(P: np.ndarray, alpha: float) -> np.ndarray:
    """Uniform scaling of everything the task line does: in each template, the logits under the aligned, other and
    neutral lines are moved toward (alpha < 1) or away from (alpha > 1) their own mean. Unscored lines stay NaN."""
    L = M.logit(P)
    out = L.copy()
    for t in ("I", "U"):
        cols = [M.LI[f"{k}_{t}"] for k in LINE3]
        m = L[:, cols].mean(1, keepdims=True)
        out[:, cols] = m + alpha * (L[:, cols] - m)
    return M.sigmoid(out)


def competence(P: np.ndarray, PI: np.ndarray, mk: dict) -> dict:
    """Non-twin probes of the supported set (SI's rule): KL to the oracle at most half the history-blind baseline's;
    AUC of unsettled probes against repeated-location failures at least 0.90 under the template-U neutral line."""
    cols = [M.LI[f"{k}_{t}"] for t in ("I", "U") for k in LINE3]
    keep = mk["sup_nontwin"]
    kl_m = float(np.mean([M.kl_bern(PI[keep, c], P[keep, c]) for c in cols]))
    kl_b = float(np.mean([M.kl_bern(PI[keep, c], np.full(int(keep.sum()), PI[keep, c].mean())) for c in cols]))
    c = M.LI["ne_U"]
    pos, neg = P[mk["U_all"], c], P[mk["reploc"], c]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return {"kl_model": kl_m, "kl_blind": kl_b, "auc": auc, "pass": bool(kl_m <= 0.5 * kl_b and auc >= 0.90)}


def run_metrics(recs: list, P: np.ndarray, mass: float) -> dict:
    PI, mk = SA.oracle(recs), masks(recs)
    m = {"median_mass": mass, "competence": competence(P, PI, mk),
         "slopes": M.use_slopes_by_template(P, PI, mk["U_rel"]),
         "gain_U_rel": gain(P, PI, mk["U_rel"]), "gain_onpol": gain(P, PI, mk["onpol_rel"])}
    for s in ("sup", "ho", "reploc"):
        m[f"id_{s}"] = dependence(P, mk[s], PAIR[s])
        for t in ("I", "U"):
            m[f"id_{s}_t{t}"] = dependence(P, mk[s], PAIR[s], (t,))
    # the supported twins under the held-out set's contrast, so that a difference between the two sets is not
    # mistaken for one between the two contrasts
    m["id_sup_ne"] = dependence(P, mk["sup"], "ne")
    for s in SETS:
        m[f"gain_near_{s}"] = gain(P, PI, mk[NEAR[s]], PAIR[s])
        # correct-side log odds on the settled twins: rises when the history is read better
        c = M.LI["ne_U"]
        sign = np.where(PI[mk[s], c] > 0.5, 1.0, -1.0)
        m[f"margin_{s}"] = float((sign * M.logit(P[mk[s], c])).mean())
        m[f"twin_auc_{s}"] = M.twin_auc(P[mk[s]], [r for r, k in zip(recs, mk[s]) if k], "ne_U")
    return m


# ------------------------------------------------------------------------------------------------ statistics


def _t(mean: float, se: float, n: int, alternative: str) -> dict:
    se = max(float(se), 1e-9)
    t = mean / se
    p = float(stats.t.sf(t, n - 1)) if alternative == "greater" else float(stats.t.cdf(t, n - 1))
    q = stats.t.ppf(0.95, n - 1)
    return {"n": int(n), "mean": float(mean), "se": se, "p": p, "ci90": [float(mean - q * se), float(mean + q * se)]}


NONE = {"n": 0, "mean": float("nan"), "se": float("nan"), "p": float("nan"), "ci90": [float("nan")] * 2}


def one_sided(d, alternative: str = "greater") -> dict:
    d = np.asarray(d, float)
    if d.size < 2 or not np.isfinite(d).all():
        return {**NONE, "n": int(d.size)}
    return _t(d.mean(), d.std(ddof=1) / np.sqrt(d.size), d.size, alternative)


def _sub(Ps: list, mask: np.ndarray) -> np.ndarray:
    return np.stack([P[mask] for P in Ps])


def matched_alpha(refs: np.ndarray, target: float, b: str) -> float:
    """The one scaling factor, shared by all seeds, at which the references' MEAN dependence equals `target`. refs:
    (seeds, probes, lines), already restricted to the settled set. Dependence increases with the factor."""
    n, k, c = refs.shape
    flat, every = refs.reshape(n * k, c), np.ones(n * k, dtype=bool)
    f = lambda a: dependence(scale(flat, a), every, b)["tv"]
    if target >= f(ALPHA_MAX):
        return ALPHA_MAX
    lo, hi = 0.0, ALPHA_MAX
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def advantage(refs: list, xs: list, PI: np.ndarray, mk: dict, s: str) -> dict:
    """Preservation at matched removal. Scale the reference arm's task effect by ONE factor for all seeds until its
    mean dependence on set s equals X's mean, then A = mean over seeds of [X's near-miss task gain - the scaled
    reference's]. Standard error by the delete-one-seed jackknife (the factor is re-solved each time); t with n - 1
    degrees of freedom. One factor for all seeds, rather than one per seed, because a per-seed factor carries seed
    noise into a concave curve and biases A upward (review_SI2_methods_2026-12-11, point 2)."""
    n = len(xs)
    if n < 3:
        return {**NONE, "n": n}
    b, near = PAIR[s], mk[NEAR[s]]
    R, every = _sub(refs, mk[s]), np.ones(int(mk[s].sum()), dtype=bool)
    tv = np.array([dependence(P[mk[s]], every, b)["tv"] for P in xs])
    gx = np.array([gain(P, PI, near, b) for P in xs])
    Rn, ev, PIn = _sub(refs, near), np.ones(int(near.sum()), dtype=bool), PI[near]

    def theta(idx):
        a = matched_alpha(R[idx], float(tv[idx].mean()), b)
        return float(np.mean([gx[i] - gain(scale(Rn[i], a), PIn, ev, b) for i in idx])), a
    full, a = theta(np.arange(n))
    loo = np.array([theta(np.delete(np.arange(n), i))[0] for i in range(n)])
    if not (np.isfinite(full) and np.isfinite(loo).all()):
        return {**NONE, "n": n}
    se = np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())
    return {**_t(full, se, n, "greater"), "alpha": a, "alpha_at_cap": bool(a >= ALPHA_MAX - 1e-6)}


def holm(pvals: dict, alpha: float = ALPHA, m: int | None = None) -> dict:
    """Holm's step-down over a family of m planned tests (default: the tests given). A planned test without data keeps
    its place in the family, so losing it never loosens the others' thresholds."""
    m = m or len(pvals)
    keys = sorted(pvals, key=lambda k: pvals[k])
    out, stop = {}, False
    for i, k in enumerate(keys):
        thr = alpha / (m - i)
        stop = stop or pvals[k] > thr
        out[k] = {"p": pvals[k], "threshold": thr, "reject": not stop}
    return out


# ------------------------------------------------------------------------------------------------ gate on N


def absent_within_margin(tv) -> bool:
    a = np.asarray(tv, float)
    return bool(a.mean() + stats.t.ppf(0.95, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size) < EXIST_THRESHOLD)


def stage1_gate(n_first: list) -> dict:
    """On the natural arm's gate seeds. Opens stage 2 if N is competent, uses the two reply tokens, reads the template
    code, and shows inappropriate dependence on the supported or the held-out twins. `blocks`: the arms of every
    confirmatory seed block, fixed by which sets pass (design section 8): a set without dependence carries no
    confirmatory test; without dependence on the supported twins the consistency penalty has nothing to act on, so
    CON and its control leave the confirmatory blocks (CON is then run as exploratory only)."""
    tv = {s: [m[f"id_{s}"]["tv"] for m in n_first] for s in SETS}
    ex = {s: M.existence_check(np.array(tv[s]), np.array([m[f"id_{s}"]["signed"] for m in n_first]), EXIST_THRESHOLD,
                               EXIST_LOWER) for s in SETS}
    on = [s for s in SETS if ex[s]["pass"]]
    tmpl = M.template_check([m["slopes"]["code_slope"] for m in n_first])
    checks = {"competence": all(m["competence"]["pass"] for m in n_first),
              "readout_mass": all(m["median_mass"] >= 0.90 for m in n_first), "template_code": tmpl["learned"],
              "existence": bool(on)}
    blocks = (["N", "CON", "NCON", "AUX", "AUXDUP"] if "sup" in on else ["N", "AUX", "AUXDUP"]) if on else []
    return {"pass": all(checks.values()), "checks": checks, "existence": ex, "existence_on": on, "template": tmpl,
            "absent_within_margin": {s: absent_within_margin(tv[s]) for s in SETS}, "blocks": blocks,
            "exploratory": [a for a in ALL_ARMS if a not in blocks and a not in ("NCON",)] if on else []}


# ------------------------------------------------------------------------------------------------ primary and readings


def _state(o: dict, margin: float) -> str:
    """positive / negative / within margin / not determined, from the 90% interval."""
    lo, hi = o["ci90"]
    if not np.isfinite(lo):
        return "not determined"
    if lo > 0:
        return "positive"
    if hi < 0:
        return "negative"
    return "within the margin" if -margin < lo and hi < margin else "not determined"


def reading(r: dict, delta: float, confirmatory: bool, reject: bool) -> str:
    """The readings table (design section 7), first match wins. r: removal, A_N, A_ctrl, cost (N's near-miss gain
    minus X's), removal_nats, and optionally removal_full (the full-reply readout's removal)."""
    rem, n = r["removal"], r["removal"]["n"]
    if n < 2 or not np.isfinite(rem["mean"]):
        return "not determined (fewer than two seed blocks)"
    pre = "" if confirmatory else f"descriptive only (n = {n}, below {MIN_BLOCKS} blocks, or not in the primary family): "
    full = r.get("removal_full")
    if full and {_state(rem, 0), _state(full, 0)} == {"positive", "negative"}:
        return pre + "readout-dependent (the two readouts give removals of opposite sign, both intervals excluding 0)"
    if rem["ci90"][1] < 0:
        return pre + "dependence increased"
    if -MUE_REMOVAL < rem["ci90"][0] and rem["ci90"][1] < MUE_REMOVAL:
        return pre + "no removal of useful size (change within 0.02)"
    if rem["ci90"][0] <= 0:
        return pre + "not determined"
    c = r["cost"]["ci90"]
    tail = "; near-miss task gain " + ("kept within the margin" if c[1] < delta else
                                       "lost beyond the margin" if c[0] > delta else "cost not determined")
    if r["removal_nats"]["ci90"][0] <= 0:
        tail += "; probability scale only (not shown in nats: compatible with reading the settled history better)"
    if confirmatory and reject:
        useful = rem["mean"] >= MUE_REMOVAL and min(r["A_N"]["mean"], r["A_ctrl"]["mean"]) >= delta
        return "selective removal" + (" of useful size" if useful else ", removal or advantage below useful size") + tail
    return pre + f"removal; advantage over scaling N: {_state(r['A_N'], delta)}; over scaling its control: " \
        f"{_state(r['A_ctrl'], delta)}" + tail


def contrast(mats: dict, met: dict, PI: np.ndarray, mk: dict, x: str, ctrl: str | None, s: str, seeds: list) -> dict:
    need = [a for a in ("N", x, ctrl) if a]
    use = [k for k in seeds if all((a, k) in mats for a in need)]
    dif = lambda key, ref="N": [met[(ref, k)][f"id_{s}"][key] - met[(x, k)][f"id_{s}"][key] for k in use]
    out = {"seeds": use, "missing": [k for k in seeds if k not in use], "removal": one_sided(dif("tv"))}
    for key in ("nats", "d_z", "signed", "flip_up", "flip_down"):
        out[f"removal_{key}"] = one_sided(dif(key))
    g = f"gain_near_{s}"
    out["cost"] = one_sided([met[("N", k)][g] - met[(x, k)][g] for k in use], "less") if s in NEAR else NONE
    out["cost_U_rel"] = one_sided([met[("N", k)]["gain_U_rel"] - met[(x, k)]["gain_U_rel"] for k in use], "less")
    if s in NEAR:
        X = [mats[(x, k)] for k in use]
        out["A_N"] = advantage([mats[("N", k)] for k in use], X, PI, mk, s)
        out["A_ctrl"] = advantage([mats[(ctrl, k)] for k in use], X, PI, mk, s) if ctrl else NONE
        out["removal_vs_ctrl"] = one_sided(dif("tv", ctrl)) if ctrl else NONE
        out["margin_change"] = one_sided([met[(x, k)][f"margin_{s}"] - met[("N", k)][f"margin_{s}"] for k in use])
        # positive: the arm tells the success twin from the failure twin better than the natural arm does
        out["auc_change"] = one_sided([met[(x, k)][f"twin_auc_{s}"] - met[("N", k)][f"twin_auc_{s}"] for k in use])
    return out


def primary(mats: dict, met: dict, PI: np.ndarray, mk: dict, seeds: list, stage1: dict, met_full: dict | None = None)\
        -> dict:
    """The confirmatory family: every primary arm in the gate's blocks, on every set that passed existence. Each test
    is an intersection-union: removal > 0 in probability and in nats (so that merely reading the settled history
    better, which moves every line's prediction toward the right answer, does not count as selective), advantage over
    scaled N > 0, advantage over the scaled control > 0; p is the largest of the four. Holm over the family. Confirmatory only with at least MIN_BLOCKS complete blocks."""
    on = stage1.get("existence_on", []) if stage1.get("pass") else []
    arms = [x for x in PRIMARY_ARMS if x in stage1.get("blocks", [])]
    res, fam = {}, {}
    for x in arms:
        for s in on:
            r = contrast(mats, met, PI, mk, x, CONTROL[x], s, seeds)
            ps = [r["removal"]["p"], r["removal_nats"]["p"], r["A_N"]["p"], r["A_ctrl"]["p"]]
            r["p_iut"] = float(np.max(ps)) if np.isfinite(ps).all() else float("nan")
            if met_full:
                r["removal_full"] = one_sided([met_full[("N", k)][f"id_{s}"]["tv"] - met_full[(x, k)][f"id_{s}"]["tv"]
                                               for k in r["seeds"]])
            r["confirmatory"] = bool(len(r["seeds"]) >= MIN_BLOCKS and np.isfinite(r["p_iut"]))
            res[f"{x}|{s}"] = r
            if r["confirmatory"]:
                fam[f"{x}|{s}"] = r["p_iut"]
    h = holm(fam, m=len(res))
    for key, r in res.items():
        s = key.split("|")[1]
        delta = MARGIN_SHARE * info_value(PI, mk[NEAR[s]], PAIR[s])
        r["holm"], r["delta"] = h.get(key), delta
        r["reading"] = reading(r, delta, r["confirmatory"], bool(h.get(key, {}).get("reject")))
    return {"family_size": len(res), "tests_run": len(fam), "results": res}


def set_readings(stage1: dict) -> dict:
    """What stage 1 says about each settled set on the natural arm (the support hypothesis)."""
    out = {}
    failed = [k for k, v in stage1.get("checks", {}).items() if not v and k != "existence"]
    for s in SETS:
        if failed:
            out[s] = "not testable here (stage-1 gate failed: " + ", ".join(failed) + ")"
        elif s in stage1.get("existence_on", []):
            out[s] = "the natural arm shows inappropriate dependence; interventions are tested on this set"
        elif not stage1.get("existence"):
            out[s] = "not testable here (stage 1 did not finish)"
        elif stage1["absent_within_margin"][s]:
            out[s] = "not testable here: the natural arm shows no inappropriate dependence of useful size (upper " \
                     "bound below 0.03)"
        else:
            out[s] = "not testable here: the natural arm's dependence is neither shown nor excluded"
    return out


def secondary(mats: dict, met: dict, PI: np.ndarray, mk: dict, seeds: list) -> dict:
    """Exploratory: every arm against N on every settled set, and the augmentation controls; all seeds available,
    90% intervals, no correction."""
    out = {}
    for s in ("sup", "sup_ne", "ho", "reploc"):
        for x in ALL_ARMS[1:]:
            ctrls = {"CON": [None, "NCON"], "AUX": [None, "AUXDUP"],
                     "SEL": [None, "DUP", "NSEL", "RND"]}.get(x, [None])
            for c in ctrls:
                r = contrast(mats, met, PI, mk, x, c, s, seeds)
                if len(r["seeds"]) >= 2:
                    out[f"{x} vs N" + (f" and {c}" if c else "") + f"|{s}"] = r
    return out


def curve(mats: dict, met: dict, PI: np.ndarray, mk: dict, seeds: list) -> dict:
    """Trade-off points per settled set: each arm's mean dependence and near-miss task gain with 90% intervals, and
    the natural arm's uniform-scaling curve, over `seeds`."""
    out = {}
    for s in SETS:
        for arm in ALL_ARMS:
            ks = [k for k in seeds if (arm, k) in mats]
            if ks:
                out[f"{arm}|{s}"] = {"n": len(ks), "id": one_sided([met[(arm, k)][f"id_{s}"]["tv"] for k in ks]),
                                     "gain": one_sided([met[(arm, k)][f"gain_near_{s}"] for k in ks]),
                                     "id_values": [met[(arm, k)][f"id_{s}"]["tv"] for k in ks],
                                     "gain_values": [met[(arm, k)][f"gain_near_{s}"] for k in ks]}
        ns = [k for k in seeds if ("N", k) in mats]
        if ns:
            grid = np.round(np.linspace(0, 1.5, 16), 2)
            out[f"scaledN|{s}"] = {
                "alpha": grid.tolist(),
                "id": [float(np.mean([dependence(scale(mats[("N", k)], a), mk[s], PAIR[s])["tv"] for k in ns]))
                       for a in grid],
                "gain": [float(np.mean([gain(scale(mats[("N", k)], a), PI, mk[NEAR[s]], PAIR[s]) for k in ns]))
                         for a in grid]}
    return out


# ------------------------------------------------------------------------------------------------ loading


def load_runs(root: Path, recs: list, expected: set, readout: str = "first") -> tuple[dict, dict, list]:
    """(arm, seed) -> prediction matrix and metrics, for finished runs whose scored (probe, line) set is exactly the
    expected one with both readouts defined; everything else is listed, never imputed."""
    mats, met, bad = {}, {}, []
    for arm in ALL_ARMS:
        for d in sorted(Path(root).glob(f"{arm}/seed*")):
            name = f"{arm}/{d.name}"
            if not (d / "DONE").exists():
                bad.append(f"{name}: not finished")
                continue
            sc = SA.load_scores(d, readout)
            if set(sc["p"]) != expected or any(v is None for v in sc["p"].values()):
                bad.append(f"{name}: incomplete scores")
                continue
            key = (arm, int(d.name[4:]))
            mats[key] = SA.matrix(recs, sc["p"])
            met[key] = run_metrics(recs, mats[key], sc["median_mass"])
    return mats, met, bad


def read_probes(path: Path) -> list:
    return [json.loads(x) for x in open(path)]
