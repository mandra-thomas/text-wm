"""W5 analysis: training-policy x deployment-policy matrix, decomposition, primary family (design sections 5-6).

Pure Python + numpy/scipy, CPU only. Inputs are score files in B's row format (probe_id, role, L_full, mass_full, ...).

Notation (design section 5). For a query x = (task line, history, queried take):
  pi_int(x)   exact interventional success probability (policy-invariant reference)
  pi_b(x)     exact observational probability under the training arm's own data distribution (own reference)
  pi_mu(x)    exact observational probability under the deployment policy that produced x (on-policy reference)
  p(x)        the model's two-candidate probability sigmoid(L_full)
Per run and probe set (the task line the episode actually had, for deployment and on-policy sets):
  K_int   = mean KL(pi_int || p)        error against the interventional reference
  K_dep   = mean KL(pi_mu  || p)        error against the deployment policy's realised-outcome distribution
  K_own   = mean KL(pi_b   || p)        learning residual against the arm's own reference
  Kstar   = mean KL(pi_int || pi_b)     a perfect learner's interventional error (exact; training selection)
  ES      = K_dep - K_int               evaluation-selection effect on this run's measured error
  bias    = mean(p - pi_int) = Sigma + R, Sigma = mean(pi_b - pi_int) (exact), R = mean(p - pi_b)
  flips   share of probes whose decision (p > 0.5) differs from the interventional one (pi_int > 0.5), by direction
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROLES = ("aligned", "other", "neutral")
DEP_SETS = ("dep_rand", "dep_S5", "dep_S", "dep_P", "dep_P5", "dep_K")
DEP_REF = {"dep_rand": "obs_tester", "dep_S5": "obs_S5", "dep_S": "obs_S", "dep_P": "obs_P", "dep_P5": "obs_P5",
           "dep_K": "obs_K", "onpol_P": "obs_P", "onpol_S": "obs_S", "int": "obs_tester", "int_long": "obs_tester"}
ON_POLICY_SETS = set(DEP_SETS) | {"onpol_P", "onpol_S"}
# own exact reference of each training arm. S5, H3 (and the W5 retrain of S) are selection-free: their observational
# reference equals the interventional one exactly (tested); on B's probe file, which lacks obs_S5/obs_H3, 'int' is used.
OWN_REF = {"rand": "obs_tester", "S": "obs_S", "S_w5": "obs_S", "S5": "obs_S5", "H3": "obs_H3", "P": "obs_P",
           "P5": "obs_P5", "PR": "int", "Q": "int", "M25": "obs_M25", "M50": "obs_M50", "M75": "obs_M75"}
SELECTION_FREE = ("rand", "S5", "S", "PR", "Q", "H3", "S_w5")
HELD_OUT = ("dep_P", "dep_P5", "dep_K")
H3_COMPONENTS = ("rand", "S5", "S")
MARGIN = 0.02            # nats per query: "no difference" only if the unadjusted 90% interval lies within +-MARGIN
ALPHA = 0.05
SEEDS = (0, 1, 2)
PIPE_TOL = 0.01          # nats: W5 retrain of S seed 0 against B's S seed 0 (pipeline equivalence, design 6.4)
EPS = 1e-6


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def logit(p):
    if p is None or p <= 0 or p >= 1:
        return None
    return math.log(p) - math.log1p(-p)


def kl(p: float, q: float) -> float:
    q = min(max(q, EPS), 1 - EPS)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def read_scores(path) -> dict:
    """probe_id -> role -> row (untagged rows only)."""
    out = defaultdict(dict)
    p = Path(path)
    if not p.exists():
        return out
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("tag_mode", "none") != "none":
            continue
        out[r["probe_id"]][r["role"]] = r
    return out


def own_ref_for(arm: str, rec: dict, role: str):
    name = OWN_REF[arm]
    ref = rec["cues"][role]["ref"]
    if name not in ref:          # obs_S5 / obs_H3 absent on B's probe file: selection-free, equals int exactly
        assert arm in SELECTION_FREE, (arm, name)
        name = "int"
    return ref[name]


def probe_roles(rec: dict) -> list:
    """Task lines evaluated: the true one on on-policy sets, all three on tester sets (no true task stored)."""
    if rec["set"] in ON_POLICY_SETS:
        return [next(c for c in ROLES if rec["cues"][c]["task"] == rec["true_task"])]
    return list(ROLES)


def cell_metrics(arm: str, scores: dict, probes: list) -> dict | None:
    """Metrics of one run on one probe set. None if any probe x evaluated role lacks a score."""
    acc = defaultdict(list)
    for rec in probes:
        rows = scores.get(rec["probe_id"], {})
        for role in probe_roles(rec):
            if role not in rows:
                return None
            ref = rec["cues"][role]["ref"]
            p = sig(rows[role]["L_full"])
            pi = ref["int"]
            pd = ref[DEP_REF[rec["set"]]]
            po = own_ref_for(arm, rec, role)
            acc["K_int"].append(kl(pi, p))
            acc["K_dep"].append(kl(pd, p))
            acc["K_own"].append(kl(po, p))
            acc["Kstar"].append(kl(pi, po))
            acc["Kstar_dep"].append(kl(pd, po))
            acc["sq_int"].append((p - pi) ** 2)
            acc["sq_dep"].append((p - pd) ** 2)
            acc["bias"].append(p - pi)
            acc["Sigma"].append(po - pi)
            acc["R"].append(p - po)
            acc["dep_sel"].append(pd - pi)
            acc["flip"].append(float((p > 0.5) != (pi > 0.5)))
            acc["flip_opt"].append(float(p > 0.5 >= pi))
            acc["flip_pes"].append(float(pi > 0.5 >= p))
            acc["mass"].append(rows[role]["mass_full"])
            li = logit(pi)
            if li is not None:
                acc["lo_err_unsettled"].append(rows[role]["L_full"] - li)
    if not acc:
        return None
    m = {k: float(np.mean(v)) for k, v in acc.items() if k != "mass"}
    m["ES"] = m["K_dep"] - m["K_int"]
    m["mass_median"] = float(np.median(acc["mass"]))
    m["n"] = len(acc["K_int"])
    return m


# ------------------------------------------------------------------------------------------ inference


def t_test(ds: list) -> dict:
    ds = [float(d) for d in ds]
    n = len(ds)
    out = {"n": n, "per_seed": ds}
    if n == 0:
        return out
    out["mean"] = float(np.mean(ds))
    if n < 2:
        return out
    sd = float(np.std(ds, ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    out.update({"sd": sd, "se": se, "df": df})
    if se == 0:
        out.update({"t": math.copysign(math.inf, out["mean"]) if out["mean"] else 0.0,
                    "p": 0.0 if out["mean"] else 1.0, "lo95": out["mean"], "hi95": out["mean"],
                    "lo90": out["mean"], "hi90": out["mean"]})
        return out
    t = out["mean"] / se
    out["t"] = t
    out["p"] = float(2 * stats.t.sf(abs(t), df))
    for lev, name in ((0.95, "95"), (0.90, "90")):
        c = float(stats.t.ppf(0.5 + lev / 2, df))
        out["lo" + name], out["hi" + name] = out["mean"] - c * se, out["mean"] + c * se
    out["d_z"] = out["mean"] / sd if sd > 0 else None
    return out


def holm(ps: dict) -> dict:
    """Holm-adjusted p-values for {name: p}; names with p None are skipped (the family size m stays fixed)."""
    m = len(ps)
    items = sorted((p, k) for k, p in ps.items() if p is not None)
    adj, running = {}, 0.0
    for j, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - j) * p))
        adj[k] = running
    return adj


def reading(test: dict, adj_p, margin: float = MARGIN) -> str:
    if test.get("n", 0) < len(SEEDS):
        return f"not determined (incomplete: {test.get('n', 0)} of {len(SEEDS)} seeds)"
    inside = "lo90" in test and -margin <= test["lo90"] and test["hi90"] <= margin
    if adj_p is not None and adj_p <= ALPHA:
        return "difference (but inside the equivalence margin)" if inside else "difference"
    if inside:
        return "no difference"
    return "not determined"


# ------------------------------------------------------------------------------------------ primary family

PRIMARY = {
    "T1": "Evaluation selection: on privileged-deployment queries, how much scoring against the deployment policy's "
          "realised outcomes instead of the interventional reference changes the privileged-minus-same-information "
          "error difference: [K_dep(P) - K_dep(S)] - [K_int(P) - K_int(S)] on dep_P",
    "T2": "History-distribution shift, predictor fixed: the same-information model's interventional error on the "
          "held-out checker policy's queries minus on its own policy's queries: K_int(S; dep_K) - K_int(S; dep_S)",
    "T3": "Training coverage: crossover of the random-tester and same-information models (both selection-free) on "
          "each other's deployment queries: [K_int(rand) - K_int(S)] on dep_rand minus the same on dep_S",
    "T4": "Heterogeneity: the heterogeneous selection-free mixture's interventional error on held-out deployments "
          "(mean over dep_P, dep_P5, dep_K) minus the mean of its three components' (rand, S5, S)",
}


def _get(M, arm, s, pset, key):
    return M.get((arm, s, pset), {}).get(key)


def primary_diffs(M: dict) -> dict:
    """M[(arm, seed, set)] = cell metrics (LR9, 1B base, W5 deployment sets). Returns {test: [d_s for complete s]}."""
    out = {k: [] for k in PRIMARY}
    for s in SEEDS:
        g = lambda arm, pset, key: _get(M, arm, s, pset, key)  # noqa: E731
        v = [g("P", "dep_P", "K_dep"), g("S", "dep_P", "K_dep"), g("P", "dep_P", "K_int"), g("S", "dep_P", "K_int")]
        if None not in v:
            out["T1"].append((v[0] - v[1]) - (v[2] - v[3]))
        v = [g("S", "dep_K", "K_int"), g("S", "dep_S", "K_int")]
        if None not in v:
            out["T2"].append(v[0] - v[1])
        v = [g("rand", "dep_rand", "K_int"), g("S", "dep_rand", "K_int"), g("rand", "dep_S", "K_int"),
             g("S", "dep_S", "K_int")]
        if None not in v:
            out["T3"].append((v[0] - v[1]) - (v[2] - v[3]))
        ho = {}
        for arm in ("H3",) + H3_COMPONENTS:
            vals = [g(arm, ps, "K_int") for ps in HELD_OUT]
            ho[arm] = None if None in vals else float(np.mean(vals))
        if None not in ho.values():
            out["T4"].append(ho["H3"] - float(np.mean([ho[c] for c in H3_COMPONENTS])))
    return out


def primary_family(M: dict, t4_interpretable: bool = True) -> dict:
    diffs = primary_diffs(M)
    tests = {k: t_test(v) for k, v in diffs.items()}
    ps = {k: (t.get("p") if t.get("n", 0) == len(SEEDS) else None) for k, t in tests.items()}
    adj = holm(ps)
    for k, t in tests.items():
        t["holm_p"] = adj.get(k)
        t["reading"] = reading(t, adj.get(k))
        t["question"] = PRIMARY[k]
        if t.get("lo90") is not None:
            t["within_margin_90"] = bool(-MARGIN <= t["lo90"] and t["hi90"] <= MARGIN)
    if not t4_interpretable:
        tests["T4"]["reading"] = "not interpretable (pipeline equivalence check failed)"
    return tests


def secondary_scales(M: dict) -> dict:
    """The primary contrasts on the other pre-specified scales (descriptive): signed probability error, decision
    flips by direction, log-odds error on unsettled queries."""
    out = {}
    keys = ("sq_int", "bias", "flip", "flip_opt", "flip_pes", "lo_err_unsettled")
    for key in keys:
        dd = defaultdict(list)
        for s in SEEDS:
            g = lambda arm, pset: _get(M, arm, s, pset, key)  # noqa: E731
            v = [g("P", "dep_P"), g("S", "dep_P")]
            if None not in v:
                dd["T1_PminusS_on_dep_P"].append(v[0] - v[1])
            v = [g("S", "dep_K"), g("S", "dep_S")]
            if None not in v:
                dd["T2"].append(v[0] - v[1])
            v = [g("rand", "dep_rand"), g("S", "dep_rand"), g("rand", "dep_S"), g("S", "dep_S")]
            if None not in v:
                dd["T3"].append((v[0] - v[1]) - (v[2] - v[3]))
            ho = {a: [g(a, ps) for ps in HELD_OUT] for a in ("H3",) + H3_COMPONENTS}
            if all(None not in v for v in ho.values()):
                m = {a: float(np.mean(v)) for a, v in ho.items()}
                dd["T4"].append(m["H3"] - float(np.mean([m[c] for c in H3_COMPONENTS])))
        out[key] = {k: t_test(v) for k, v in dd.items()}
    # T1's model-free part: the deployment policy's own selection on dep_P (exact)
    return out


def arm_cells(M: dict) -> dict:
    """Seed means with 95% t intervals for every arm x set x metric (descriptive)."""
    tab = defaultdict(dict)
    for (arm, s, pset), m in M.items():
        for k, v in m.items():
            if isinstance(v, (int, float)) and v is not None:
                tab[(arm, pset, k)][s] = v
    out = {}
    for (arm, pset, k), d in tab.items():
        t = t_test([d[s] for s in sorted(d)])
        out[f"{arm}|{pset}|{k}"] = {x: t.get(x) for x in ("mean", "lo95", "hi95", "n", "sd")}
    return out


def ranking_agreement(M: dict, sets=DEP_SETS, arms=None) -> dict:
    """Per deployment set: Kendall tau between the ranking of arms (seed means) by K_dep (on-policy-outcome scoring)
    and by K_int (interventional scoring). Descriptive."""
    out = {}
    for pset in sets:
        names = sorted({a for (a, s, p) in M if p == pset and (arms is None or a in arms)})
        kd, ki = [], []
        for a in names:
            vd = [M[(a, s, pset)]["K_dep"] for s in SEEDS if (a, s, pset) in M]
            vi = [M[(a, s, pset)]["K_int"] for s in SEEDS if (a, s, pset) in M]
            kd.append(float(np.mean(vd))); ki.append(float(np.mean(vi)))
        if len(names) >= 3:
            tau = stats.kendalltau(kd, ki).statistic
            out[pset] = {"arms": names, "K_dep": kd, "K_int": ki, "kendall_tau": float(tau),
                         "best_by_dep": names[int(np.argmin(kd))], "best_by_int": names[int(np.argmin(ki))]}
    return out


# ------------------------------------------------------------------------------------------ baselines (negative control)

CUE_KEYS = ("seen_here", "surface_settled")


def cues(rec: dict, role: str) -> tuple:
    """Surface cues a shallow reader could use: a look reported the queried object in the queried box; the history
    shows a failed take of the same object from the same box, a lock report on the box, or a carried object."""
    obj, b = rec["query"][1], rec["query"][2]
    seen = failed = locked = carried = False
    for a, o in rec["hist"]:
        if a[0] == "look" and a[1] == b and obj in o:
            seen = True
        if a[0] == "take" and a[1] == obj:
            if o:
                carried = True
            elif a[2] == b:
                failed = True
        if a[0] == "check" and a[1] == b and o:
            locked = True
    return (role, seen, failed or locked or carried)


def fit_baselines(train_probes: list) -> dict:
    """History-blind (one constant per task-line role) and cue-only (mean exact interventional probability per role x
    cue cell) predictors, fitted on B's int probes of the same generator (exact references, no model)."""
    blind, cue = defaultdict(list), defaultdict(list)
    for rec in train_probes:
        for role in ROLES:
            pi = rec["cues"][role]["ref"]["int"]
            blind[role].append(pi)
            cue[cues(rec, role)].append(pi)
    return {"blind": {k: float(np.mean(v)) for k, v in blind.items()},
            "cue": {k: float(np.mean(v)) for k, v in cue.items()}}


def baseline_cells(bl: dict, probes_by_set: dict) -> dict:
    out = {}
    for pset, probes in probes_by_set.items():
        kb, kc, auc_x, auc_y = [], [], [], []
        for rec in probes:
            for role in probe_roles(rec):
                pi = rec["cues"][role]["ref"]["int"]
                kb.append(kl(pi, bl["blind"][role]))
                c = bl["cue"].get(cues(rec, role), bl["blind"][role])
                kc.append(kl(pi, c))
        out[pset] = {"K_int_blind": float(np.mean(kb)), "K_int_cue": float(np.mean(kc)), "n": len(kb)}
    return out


# ------------------------------------------------------------------------------------------ coverage (exploratory)


def take_contexts(seqs) -> dict:
    """Training coverage: exact text context (everything up to and including a take's action line) -> [n, successes]
    over the main training sequences (auxiliary sequences of Q/C excluded)."""
    cnt = defaultdict(lambda: [0, 0])
    for s in seqs:
        if "aux" in s.meta:
            continue
        for (a, b, _w) in s.spans:
            ctx = s.text[:a]
            last = ctx.rstrip("\n").rsplit("\n", 1)[-1]
            if not last.startswith("> take "):
                continue
            obs = s.text[a:b]
            cnt[ctx][0] += 1
            cnt[ctx][1] += int(not obs.startswith("Nothing happens"))
    return cnt


def coverage_bands(arm_cov: dict, probes: list, prefix_fn) -> list:
    """For each probe x evaluated role: (probe_id, role, n_train_exact_context)."""
    out = []
    for rec in probes:
        for role in probe_roles(rec):
            pre, _s, _f = prefix_fn(rec, role)
            out.append((rec["probe_id"], role, arm_cov.get(pre, [0, 0])[0]))
    return out


# ------------------------------------------------------------------------------------------ pipeline check


def pipeline_check(M_w5: dict, M_b: dict) -> dict:
    """W5 retrain of S seed 0 ('S_w5') against B's S seed 0 on K_int (B's int set, and the held-out mean)."""
    res = {}
    a = M_b.get(("S_w5", 0, "int"), {}).get("K_int"); b = M_b.get(("S", 0, "int"), {}).get("K_int")
    res["int_K_int"] = None if None in (a, b) else abs(a - b)
    ha = [M_w5.get(("S_w5", 0, ps), {}).get("K_int") for ps in HELD_OUT]
    hb = [M_w5.get(("S", 0, ps), {}).get("K_int") for ps in HELD_OUT]
    res["heldout_K_int"] = None if None in ha + hb else abs(float(np.mean(ha)) - float(np.mean(hb)))
    res["pass"] = bool(res["int_K_int"] is not None and res["heldout_K_int"] is not None
                       and res["int_K_int"] <= PIPE_TOL and res["heldout_K_int"] <= PIPE_TOL)
    return res
