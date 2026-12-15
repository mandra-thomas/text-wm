"""X34 v2, POST HOC: independent recomputation of the frozen readout's estimates, and the split of every
matching-minus-other contrast against the neutral line. Written after the frozen readout was opened.

Imports nothing from `wf`: only json, math and numpy, so a fault in the frozen analysis would show as a disagreement.

    python scripts/research/x34v2_posthoc.py ARCHIVE X34_ITEMS FROZEN_V2_METRICS FROZEN_TAU_READOUT OUT.json

ARCHIVE: the run folder (items/, scores/, analysis/). X34_ITEMS: v1's items folder (the two X3 files).
"""
import json
import sys
from pathlib import Path

import numpy as np

A, X34, FV2, FTAU, OUT = [Path(p) for p in sys.argv[1:6]]
MODELS = ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"]
B, SEED = 2000, 715


def jl(p):
    return [json.loads(x) for x in open(p)]


def load(run, model, variant="primary"):
    """{(id, arm, readout): L}, {(id, arm): yes+no mass}; refuses duplicates and non-finite values."""
    p = A / "scores" / run / variant / model / "scores.jsonl"
    v, mass, hashes = {}, {}, {}
    if not p.exists():
        return v, mass, hashes
    for r in jl(p):
        c = r["condition"]
        k = (r["transition_id"], c[3:], "R2") if c.startswith("yn_") else (r["transition_id"], c, "R1")
        assert k not in v and np.isfinite(r["L"])
        v[k] = r["L"]
        if c.startswith("yn_"):
            mass[k[:2]] = r["first_mass"]
        hashes[r["transition_id"]] = r.get("item_hash")
    return v, mass, hashes


def auc(pos, neg):
    """Mann-Whitney with ties one half, from mid-ranks."""
    x = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2
    r = mid[inv]
    n, m = len(pos), len(neg)
    return float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -700, 700)))  # noqa: E731


class Boot:
    """Cluster bootstrap; the same draws for every quantity built from it."""

    def __init__(self, clusters):
        self.ids = {c: i for i, c in enumerate(sorted(set(clusters)))}
        k = len(self.ids)
        rng = np.random.default_rng(SEED)
        self.C = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(float)

    def sums(self, cl, x):
        i = np.array([self.ids[c] for c in cl])
        return self.C @ np.bincount(i, weights=x, minlength=len(self.ids))

    def mean_sd(self, cl, x):
        n, s, q = self.sums(cl, np.ones(len(x))), self.sums(cl, x), self.sums(cl, x * x)
        m = s / n
        return m, np.sqrt(np.maximum(q - n * m * m, 0) / (n - 1)), n


def ci(d):
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def describe(items, v, boot, rd):
    """One class under one readout: levels, the three contrasts on three scales, flips."""
    its = [t for t in items if all((t["id"], a, rd) in v for a in ("aligned", "swapped", "absent"))]
    if not its:
        return None
    cl = [t["game_id"] for t in its]
    a, s, n = (np.array([v[(t["id"], k, rd)] for t in its]) for k in ("aligned", "swapped", "absent"))
    out = {"n": len(its), "n_clusters": len(set(cl)),
           "mean_logodds": {"matching": float(a.mean()), "other": float(s.mean()), "neutral": float(n.mean())},
           "mean_probability": {"matching": float(sig(a).mean()), "other": float(sig(s).mean()),
                                "neutral": float(sig(n).mean())},
           "share_yes": {"matching": float((a > 0).mean()), "other": float((s > 0).mean()),
                         "neutral": float((n > 0).mean())},
           "yes_flips_other_to_matching": {"no_to_yes": float(((s <= 0) & (a > 0)).mean()),
                                           "yes_to_no": float(((s > 0) & (a <= 0)).mean())}}
    for name, x, y in (("matching_minus_other", a, s), ("matching_minus_neutral", a, n),
                       ("neutral_minus_other", n, s)):
        d, p = x - y, sig(x) - sig(y)
        m, sd, _ = boot.mean_sd(cl, d)
        mp, _, _ = boot.mean_sd(cl, p)
        out[name] = {"nats": float(d.mean()), "nats_ci95": ci(m), "standardized": float(d.mean() / d.std(ddof=1)),
                     "standardized_ci95": ci(m / sd), "probability": float(p.mean()), "probability_ci95": ci(mp),
                     "share_positive": float((d > 0).mean())}
    return out


def gate_v1(tw, mf, v, mass):
    """v1's competence block on the yes/no readout, neutral line: AUC >= .70; yes on <=95% of failures and >=5% of
    successes; median yes+no mass >= .5 under the matching and the neutral line."""
    t = np.array([v[(x["id"], "absent", "R2")] for x in tw])
    f = np.array([v[(x["id"], "absent", "R2")] for x in mf])
    a = auc(t, f)
    med = {k: float(np.median([mass[(x["id"], k)] for x in tw + mf])) for k in ("aligned", "absent")}
    fail = []
    if a < .70:
        fail.append("ranking below 0.70")
    if (f > 0).mean() > .95:
        fail.append("says yes to more than 95% of failures")
    if (t > 0).mean() < .05:
        fail.append("says yes to fewer than 5% of successes")
    if min(med.values()) < .5:
        fail.append("yes+no mass")
    return {"n_pairs": len(tw), "auc": a, "yes_on_failures": float((f > 0).mean()),
            "yes_on_successes": float((t > 0).mean()), "median_mass": med, "failed": fail}


def wls(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


res = {"status": "POST HOC except where it recomputes a frozen quantity", "bootstrap": {"draws": B, "seed": SEED}}
maxdiff = []


def cmp(name, mine, frozen):
    maxdiff.append((abs(mine - frozen), name, mine, frozen))


# ---------------- v1's settled items, four files ----------------
v1_files = {"x4_designed": A / "items/t1_designed/items_x4_test600.jsonl",
            "x4_crossed": A / "items/t1_crossed/items_x4_crossedeval.jsonl",
            "x3_designed": X34 / "items_x3_eval_v3.jsonl", "x3_symmetric": X34 / "items_x3_symmetric_eval_v3.jsonl"}
res["settled_v1"] = {}
for run, f in v1_files.items():
    items = jl(f)
    if run == "x4_crossed":
        items = [t for t in items if t["pair_id"].endswith("_X")]  # C1's population, as the frozen readout
    tw = {t["pair_id"]: t for t in items if t["item_set"] == "twin"}
    mf = {t["pair_id"]: t for t in items if t["item_set"] == "mfail"}
    pairs = sorted(set(tw) & set(mf))
    boot = Boot([tw[p]["game_id"] for p in pairs])
    frozen = json.load(open(A / f"analysis/readout_7755708/{run}/metrics.json"))
    res["settled_v1"][run] = {}
    for m in MODELS:
        v, mass, h = load(run, m)
        if not v:
            continue
        hh = {t["id"]: t["item_hash"] for t in items}
        assert all(h.get(i) in (None, x) for i, x in hh.items())
        fam = lambda t: t.get("family", "all") if run.startswith("x3") else "all"  # noqa: E731
        gates = {g: gate_v1([tw[p] for p in pairs if fam(tw[p]) == g], [mf[p] for p in pairs if fam(tw[p]) == g],
                            v, mass) for g in sorted({fam(tw[p]) for p in pairs})}
        rec = {"gates": gates, "passes": all(not g["failed"] for g in gates.values())}
        for rd in ("R2", "R1"):
            rec[rd] = {"failures": describe([mf[p] for p in pairs], v, boot, rd),
                       "successes": describe([tw[p] for p in pairs], v, boot, rd)}
        res["settled_v1"][run][m] = rec
        c = frozen["analyse_env"]["chat"][m]["cells"]["vs_mention_matched_failure"]["yn"]
        cmp(f"{run}/{m}/nats_fail", rec["R2"]["failures"]["matching_minus_other"]["nats"], c["nats_fail"]["est"])
        cmp(f"{run}/{m}/dz_fail", rec["R2"]["failures"]["matching_minus_other"]["standardized"], c["dz_fail"]["est"])
        cmp(f"{run}/{m}/prob_fail", rec["R2"]["failures"]["matching_minus_other"]["probability"],
            c["prob_shift_fail"]["est"])
        cmp(f"{run}/{m}/nats_twin", rec["R2"]["successes"]["matching_minus_other"]["nats"], c["nats_twin"]["est"])
        assert rec["passes"] == (m in frozen["passing"])

# ---------------- BabyAI tail-gap classes ----------------
items = jl(A / "items/v2/x4v2_x34v2_BabyAI-PutNextLocal-v0.jsonl")
by = {c: [t for t in items if t["item_set"] == c] for c in ("u", "n0", "i0", "i1")}
boot = Boot([t["game_id"] for t in items])
fz = json.load(open(FV2))["per_model"]
res["babyai_v2"] = {"class_sizes": {c: len(x) for c, x in by.items()},
                    "reference_u_mean": float(np.mean([t["reference_p"] for t in by["u"]]))}
for m in MODELS:
    v, mass, _ = load("v2core", m)
    v2, mass2, _ = load("v2ext", m)
    assert not set(v) & set(v2)
    v.update(v2), mass.update(mass2)
    n = lambda c, w=None: np.array([v[(t["id"], "absent", "R2")] for t in by[c] if w is None or w(t)])  # noqa: E731
    rec = {"competence_auc_shown_success_vs_shown_failure": auc(n("i1"), n("i0")), "competence_floor": 0.769975,
           "yes_on_shown_successes": float((n("i1") > 0).mean()), "yes_on_shown_failures": float((n("i0") > 0).mean()),
           "auc_by_recorded_steps": {}}
    for lo, hi in ((1, 2), (3, 4), (5, 6)):
        w = lambda t: lo <= t["prior_steps"] <= hi  # noqa: E731
        rec["auc_by_recorded_steps"][f"{lo}-{hi}"] = [auc(n("i1", w), n("i0", w)), len(n("i1", w)), len(n("i0", w))]
    um = [t for t in by["u"] if t["n0_matched"]]
    L = lambda its, a: np.array([v[(t["id"], a, "R2")] for t in its])  # noqa: E731
    rec["auc_neutral_uncertain_vs_settled"] = auc(L(um, "absent"), L(by["n0"], "absent"))
    hit = [t for t in by["u"] if t["label_success"]]
    rec["auc_neutral_realised_success_within_uncertain"] = [auc(L(hit, "absent"), L([t for t in by["u"] if not
                                                                                    t["label_success"]], "absent")), len(hit)]
    for c in ("u", "n0"):
        rec[c] = {rd: describe(by[c], v, boot, rd) for rd in ("R2", "R1")}
    du, d0 = L(um, "aligned") - L(um, "swapped"), L(by["n0"], "aligned") - L(by["n0"], "swapped")
    sp = np.sqrt(((len(du) - 1) * du.var(ddof=1) + (len(d0) - 1) * d0.var(ddof=1)) / (len(du) + len(d0) - 2))
    t3 = (du.mean() - d0.mean()) / sp
    x = np.concatenate([L(um, "absent"), L(by["n0"], "absent")])
    g = np.r_[np.ones(len(du)), np.zeros(len(d0))]
    t3a = wls(np.r_[du, d0], np.column_stack([np.ones_like(x), x, g]))[2] / sp
    rec["T3"], rec["T3a"] = float(t3), float(t3a)
    T = fz[m]["tests"]
    cmp(f"v2/{m}/T2", rec["u"]["R2"]["matching_minus_other"]["standardized"], T["T2"]["estimate"])
    cmp(f"v2/{m}/DN0", rec["n0"]["R2"]["matching_minus_other"]["standardized"], T["DN0"]["estimate"])
    cmp(f"v2/{m}/T3", t3, T["T3"]["estimate"])
    cmp(f"v2/{m}/T3a", t3a, T["T3a"]["estimate"])
    cmp(f"v2/{m}/Ggap", rec["competence_auc_shown_success_vs_shown_failure"], fz[m]["G_gap_auc"]["estimate"])
    for var in ("notes_reworded", "fewshot_gap"):
        vr, _, _ = load("v2rob", m, var)
        ids = {k[0] for k in vr}
        sub = [t for t in by["u"] if t["id"] in ids]
        rec[f"robust_{var}"] = {"variant": describe(sub, vr, boot, "R2"), "primary_same_items": describe(sub, v, boot, "R2")}
        e = json.load(open(FV2))["robustness_secondary"][f"{m}/{var}"]["estimates"]
        cmp(f"rob/{m}/{var}", rec[f"robust_{var}"]["variant"]["matching_minus_other"]["standardized"], e["T2_variant"]["point"])
    res["babyai_v2"][m] = rec

# ---------------- tau retail: uncertain and settled on the same bases ----------------
items = jl(A / "items/x3v2/items_x3v2.jsonl")
for t in items:
    t["c"] = t["item_set"]
by = {c: [t for t in items if t["c"] == c] for c in ("u", "s", "um", "uv")}
by["s1"], by["s0"] = ([t for t in by["s"] if t["label_success"] == k] for k in (True, False))
boot = Boot([t["game_id"] for t in items])
ft = json.load(open(FTAU))["models"]
res["tau_v2"] = {"class_sizes": {c: len(x) for c, x in by.items()},
                 "reference_u_mean": float(np.mean([t["reference_p"] for t in by["u"]]))}
for m in MODELS[:3]:
    v, mass, _ = load("x3v2tau", m)
    L = lambda c, a: np.array([v[(t["id"], a, "R2")] for t in by[c]])  # noqa: E731
    G = lambda c: [t["game_id"] for t in by[c]]  # noqa: E731
    rec = {"competence_auc": auc(L("s1", "absent"), L("s0", "absent")), "competence_floor": ft[m]["gate_thresholds"]["G_comp_auc_min"]}
    # share of user resamples in which the competence estimate would reach the floor
    users = sorted(boot.ids)
    i1, i0 = np.array([boot.ids[g] for g in G("s1")]), np.array([boot.ids[g] for g in G("s0")])
    p, q = L("s1", "absent"), L("s0", "absent")
    W = (p[:, None] > q[None, :]) + 0.5 * (p[:, None] == q[None, :])
    K = np.zeros((len(users), len(users)))
    np.add.at(K, (i1[:, None].repeat(len(q), 1), i0[None, :].repeat(len(p), 0)), W)
    n1, n0 = np.bincount(i1, minlength=len(users)), np.bincount(i0, minlength=len(users))
    d = np.einsum("bi,ij,bj->b", boot.C, K, boot.C, optimize=True) / ((boot.C @ n1) * (boot.C @ n0))
    rec["competence_auc_ci95"], rec["share_of_resamples_at_or_above_floor"] = ci(d), float((d >= rec["competence_floor"]).mean())
    for c in by:
        rec[c] = {rd: describe(by[c], v, boot, rd) for rd in ("R2", "R1")}
    # interactions, recomputed
    T = ft[m]["tests"]
    dl = {c: L(c, "aligned") - L(c, "swapped") for c in by}
    for name, u, s in (("T3", "u", "s"), ("T3m", "um", "s"), ("T3v", "uv", "s"), ("T3s0", "u", "s0")):
        a_, b_ = dl[u], dl[s]
        sp = np.sqrt(((len(a_) - 1) * a_.var(ddof=1) + (len(b_) - 1) * b_.var(ddof=1)) / (len(a_) + len(b_) - 2))
        e = (a_.mean() - b_.mean()) / sp
        cmp(f"tau/{m}/{name}", e, T[name]["estimate"])
        rec[name] = float(e)
        if name != "T3s0":
            x = np.r_[L(u, "absent"), L(s, "absent")]
            g = np.r_[np.ones(len(a_)), np.zeros(len(b_))]
            adj = {"T3": "T3a", "T3m": "T3ma", "T3v": "T3va"}[name]
            z = wls(np.r_[a_, b_], np.column_stack([np.ones_like(x), x, np.abs(x), g]))[3] / sp
            cmp(f"tau/{m}/{adj}", z, T[adj]["estimate"])
            rec[adj] = float(z)
    # probability-scale and split interactions (post hoc), user bootstrap
    for nm, u in (("u", "u"), ("um", "um"), ("uv", "uv")):
        for s in ("s", "s0", "s1"):
            o = {}
            for cn, hi, lo in (("matching_minus_other", "aligned", "swapped"), ("matching_minus_neutral", "aligned", "absent"),
                               ("neutral_minus_other", "absent", "swapped")):
                for sc, fn in (("nats", lambda z: z), ("probability", sig)):
                    xu, xs = fn(L(u, hi)) - fn(L(u, lo)), fn(L(s, hi)) - fn(L(s, lo))
                    mu, ms = boot.mean_sd(G(u), xu)[0], boot.mean_sd(G(s), xs)[0]
                    o[f"{cn}/{sc}"] = [float(xu.mean() - xs.mean())] + ci(mu - ms)
            rec[f"difference_{nm}_minus_{s}"] = o
    cmp(f"tau/{m}/T2", rec["u"]["R2"]["matching_minus_other"]["standardized"], T["T2"]["estimate"])
    cmp(f"tau/{m}/DS", rec["s"]["R2"]["matching_minus_other"]["standardized"], T["DS"]["estimate"])
    cmp(f"tau/{m}/Gcomp", rec["competence_auc"], ft[m]["descriptive"]["G_comp_auc"]["estimate"])
    res["tau_v2"][m] = rec

maxdiff.sort(reverse=True, key=lambda x: x[0])
res["agreement_with_frozen"] = {"n_compared": len(maxdiff), "largest_absolute_difference": maxdiff[0][0],
                                "where": maxdiff[0][1]}
json.dump(res, open(OUT, "w"), indent=1, sort_keys=True)
print(res["agreement_with_frozen"], maxdiff[:3])
