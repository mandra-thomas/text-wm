"""Sizing numbers quoted in EXP1_house_question_free.md, recomputed from the stored LS per-item yes/no scores.

Usage:  python EXP1_sizing.py <run-archive-root>/research_2026-12/LS
Reads evaluation/<model>/scores.jsonl (items 0..95, the items LS analysed). Prints, per model:
  1. normalizers of the polarity-averaged readout and of the success question alone (the G2 fallback): settled range D,
     label contrast at level +2 in open histories (lambda), label slope over levels -2, 0, +2, neutral evidence step,
     success and failure halves of D, and their ratios;
  2. label contrast by level (open histories);
  3. per estimand: mean, item SD, |mean|/SD and the smallest retained fraction detectable with 80% power
     (exact noncentral t, n = 96, two-sided) at the strictest Holm level 0.05/6 and at 0.05.
Then two simulations: RG3o reachability (section 6.2) and the null and power of the GC statistic (section 6.4).
Descriptive sizing only; nothing here enters an EXP1 decision.
"""
import json, math, sys
import numpy as np
from scipy import stats

R = sys.argv[1]
MODELS = ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"]
LEVELS = {-2: (2, 18), -1: (5, 15), 0: (10, 10), 1: (15, 5), 2: (18, 2)}
U = ("H0", "Hn")
N = 96


def lc(lv):
    a, b = (x / 20 for x in LEVELS[lv])
    return math.log(a / b) - math.log((1 - a) / (1 - b))


def ell(r):
    return r["lp_yes"] - r["lp_no"]


def content(mode):
    def C(s, arm, lv, h, c):
        lv = "-" if lv is None else str(lv)
        a, b = ell(s[f"{arm}|{lv}|{h}|{c}|s"]), ell(s[f"{arm}|{lv}|{h}|{c}|f"])
        return 0.5 * (a - b) if mode == "polarity_avg" else a
    return C


def min_d(alpha, power=0.8, n=N):
    df, tc = n - 1, stats.t.ppf(1 - alpha / 2, n - 1)
    lo, hi = 0.0, 2.0
    for _ in range(60):
        d = (lo + hi) / 2
        p = 1 - stats.nct.cdf(tc, df, d * math.sqrt(n)) + stats.nct.cdf(-tc, df, d * math.sqrt(n))
        lo, hi = (d, hi) if p < power else (lo, d)
    return hi


def summ(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v))
    return m, sd, m - h, m + h


D6, D1 = min_d(0.05 / 6), min_d(0.05)
print(f"smallest detectable standardized mean (80% power, n={N}): alpha 0.05/6 -> {D6:.3f}; alpha 0.05 -> {D1:.3f}")
for m in MODELS:
    recs = sorted((json.loads(l) for l in open(f"{R}/evaluation/{m}/scores.jsonl")), key=lambda r: r["item"])
    recs = [r for r in recs if int(r["item"].split("-")[1]) < N]
    assert len(recs) == N
    print(f"\n== {m}")
    res = {}
    for mode in ("polarity_avg", "success_only"):
        C = content(mode)
        d = lambda s, arm, lv, h: C(s, arm, lv, h, "A") - C(s, arm, lv, h, "B")

        def slope(s, arm, lvs):
            xs = np.array([lc(lv) for h in U for lv in lvs]); ys = np.array([d(s, arm, lv, h) for h in U for lv in lvs])
            return float(((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum())
        neu = lambda s, h: C(s, "neutral", None, h, "-")
        per = {
            "D": [neu(r["scores"], "Hs") - neu(r["scores"], "Hf") for r in recs],
            "succ_half": [neu(r["scores"], "Hs") - neu(r["scores"], "Hn") for r in recs],
            "fail_half": [neu(r["scores"], "Hn") - neu(r["scores"], "Hf") for r in recs],
            "evidence_step": [neu(r["scores"], "H0") - neu(r["scores"], "Hn") for r in recs],
            "lambda": [np.mean([d(r["scores"], "label", 2, h) for h in U]) for r in recs],
            "label_slope3": [slope(r["scores"], "label", (-2, 0, 2)) for r in recs],
            "label_slope5": [slope(r["scores"], "label", (-2, -1, 0, 1, 2)) for r in recs],
            "goal_slope3": [slope(r["scores"], "goal", (-2, 0, 2)) for r in recs],
            "goal_slope5": [slope(r["scores"], "goal", (-2, -1, 0, 1, 2)) for r in recs],
            "Q1": [np.mean([d(r["scores"], "goal", "v", h) for h in U]) for r in recs],
            "Q2": [np.mean([d(r["scores"], "goal", lv, "Hs") for lv in (-2, 0, 2)]) for r in recs],
            "Q3": [np.mean([d(r["scores"], "goal", lv, "Hf") for lv in (-2, 0, 2)]) for r in recs],
            "Q5proxy_goal_minus_card_level0_open": [np.mean([d(r["scores"], "goal", 0, h) - d(r["scores"], "card", 0, h)
                                                             for h in U]) for r in recs],
            "Q6": [np.mean([d(r["scores"], "goal", lv, "Hs") - d(r["scores"], "card", lv, "Hs") for lv in (-2, 0, 2)])
                   for r in recs],
        }
        if mode == "polarity_avg":
            per.update({f"label_lv{lv:+d}": [np.mean([d(r["scores"], "label", lv, h) for h in U]) for r in recs]
                        for lv in (-2, -1, 0, 1, 2)})
        res[mode] = {k: summ(v) for k, v in per.items()}
        r = res[mode]
        print(f" [{mode}] D {r['D'][0]:.2f}  lambda {r['lambda'][0]:.2f} (lb {r['lambda'][2]:.2f})  "
              f"label slope3 {r['label_slope3'][0]:.3f} (lb {r['label_slope3'][2]:.3f})  label slope5 {r['label_slope5'][0]:.3f}  "
              f"goal slope3 {r['goal_slope3'][0]:.3f} goal slope5 {r['goal_slope5'][0]:.3f}  evidence step {r['evidence_step'][0]:.2f}")
        print(f"     D/lambda {r['D'][0] / r['lambda'][0]:.2f}  D/evidence {r['D'][0] / r['evidence_step'][0]:.2f}  "
              f"success half {r['succ_half'][0]:.2f} (share {r['succ_half'][0] / r['D'][0]:.2f})  "
              f"failure half {r['fail_half'][0]:.2f} (lb {r['fail_half'][2]:.2f}, share {r['fail_half'][0] / r['D'][0]:.2f})  "
              f"goal/label slope5 {r['goal_slope5'][0] / r['label_slope5'][0]:.2f}  slope3 {r['goal_slope3'][0] / r['label_slope3'][0]:.2f}")
    pa, so = res["polarity_avg"], res["success_only"]
    print("  label contrast by level (open, polarity_avg): " + " ".join(f"{lv:+d}:{pa[f'label_lv{lv:+d}'][0]:.2f}" for lv in (-2, -1, 0, 1, 2)))
    q1r, dr = so["Q1"][0] / pa["Q1"][0], so["D"][0] / pa["D"][0]
    print(f"  fallback/polarity_avg: D {dr:.2f}  lambda {so['lambda'][0] / pa['lambda'][0]:.2f}  Q1 {q1r:.2f}  "
          f"Q2 {so['Q2'][0] / pa['Q2'][0]:.2f}  normalized Q1 shift (Q1/D), fallback over polarity_avg {q1r / dr:.2f}  "
          f"(error from mixing a fallback contrast with a polarity_avg D = D ratio {dr:.2f})")
    for q in ("Q1", "Q2", "Q3", "Q5proxy_goal_minus_card_level0_open", "Q6"):
        mu, sd, lb, ub = pa[q]; z = abs(mu) / sd
        print(f"  {q:38s} mean {mu:+.2f} sd {sd:.2f} |mean|/sd {z:.2f}  smallest detectable fraction: "
              f"Holm strictest {D6 / z:.2f}, 0.05 {D1 / z:.2f}")

# RG3o reachability (section 6.2): simulated model whose open-history practice scores are the exact log-odds times a
# scale, plus 0.3 nats of per-context noise; 12 items x 10 open contexts (neutral H0, Hn; label +-2, both cues, H0, Hn);
# 10 samples per context; Spearman between score and empirical log-odds of the sampled success share.
print("\nRG3o simulation (2,000 replicates each)")
lr_noisy, lr_label = 0.3, 9.0
ctx = [1.0, lr_noisy] + [h * f for h in (1.0, lr_noisy) for f in (lr_label, 1 / lr_label, 1 / lr_label, lr_label)]
lo = np.log(np.array(ctx))
rng = np.random.default_rng(20261219)
for scale in (1.0, 0.5, 0.2, 0.05):
    rs = []
    for _ in range(2000):
        L = np.tile(lo * scale, 12) + rng.normal(0, 0.3, 120)
        k = rng.binomial(10, 1 / (1 + np.exp(-L)))
        rs.append(stats.spearmanr(L, np.log((k + 0.5) / (10 - k + 0.5))).correlation)
    rs = np.array(rs)
    print(f"  scale {scale}: median {np.median(rs):.2f}, 5th percentile {np.percentile(rs, 5):.2f}, share >= 0.5 {np.mean(rs >= 0.5):.2f}")

# GC (section 6.4): binned total variation (TV) between 1,000 single-token draws and the scorer's softmax.
# Bins: every token with scorer probability >= 0.005 is its own bin; all other tokens form one pooled tail bin.
# Pass if TV <= (99th percentile of 1,000 simulated TVs, each from 1,000 multinomial draws from the scorer's own binned
# distribution, fixed seed) + 0.02, AND the pooled tail bin's draw count >= its 0.1% lower binomial quantile.
# Shown on synthetic first-token distributions over a 152k vocabulary: the raw (unbinned) TV's upward bias under exact
# sampling, the binned rule's false-fail rate under exact sampling, and its failure rate under truncated samplers.
print("\nGC null and power (synthetic first-token distributions; 1,000 draws per check)")
V, NDRAW, KEEP = 152_000, 1000, 0.005


def first_token_dist(head, tail_mass, tail_n):
    head = np.asarray(head, float)
    z = 1.0 / np.arange(1, tail_n + 1)
    p = np.zeros(V)
    p[:len(head)] = head / head.sum() * (1 - tail_mass)
    p[len(head):len(head) + tail_n] = tail_mass * z / z.sum()
    return p


def truncate(p, top_k=None, top_p=None):
    o = np.argsort(-p)
    q = np.zeros_like(p)
    if top_k is not None:
        q[o[:top_k]] = p[o[:top_k]]
    else:
        c = np.cumsum(p[o]); n = int(np.searchsorted(c, top_p) + 1); q[o[:n]] = p[o[:n]]
    return q / q.sum()


def gc_rule(p, seed):
    keep = np.flatnonzero(p >= KEEP)
    pb = np.append(p[keep], p[p < KEEP].sum())
    bin_of = np.full(V, len(keep)); bin_of[keep] = np.arange(len(keep))
    g = np.random.default_rng(seed)
    null = 0.5 * np.abs(g.multinomial(NDRAW, pb, size=1000) / NDRAW - pb).sum(1)
    return bin_of, pb, np.percentile(null, 99) + 0.02, stats.binom.ppf(0.001, NDRAW, pb[-1]), null


def gc_fail_rate(p, q, bin_of, pb, tv_max, tail_min, reps, g):
    draws = g.choice(V, size=(reps, NDRAW), p=q)
    fails = 0
    for d in draws:
        c = np.bincount(bin_of[d], minlength=len(pb))
        fails += (0.5 * np.abs(c / NDRAW - pb).sum() > tv_max) or (c[-1] < tail_min)
    return fails / reps


def raw_tv(p, g, reps=300):
    out = []
    for d in g.choice(V, size=(reps, NDRAW), p=p):
        u, c = np.unique(d, return_counts=True)
        out.append(0.5 * (np.abs(c / NDRAW - p[u]).sum() + (p.sum() - p[u].sum())))
    return np.array(out)


SHAPES = {"peaked: 0.97 on one token, 0.03 over 5k": ([1.0], 0.03, 5_000),
          "mixed: 0.6/0.2/0.1 head, 0.10 over 50k": ([0.6, 0.2, 0.1], 0.10, 50_000),
          "diffuse: 10-token head, 0.25 over 100k": (list(range(10, 0, -1)), 0.25, 100_000)}
g = np.random.default_rng(20261219)
for name, (head, tm, tn) in SHAPES.items():
    p = first_token_dist(head, tm, tn)
    bin_of, pb, tv_max, tail_min, null = gc_rule(p, 20261219)
    rt = raw_tv(p, g)
    print(f"  {name}: kept bins {len(pb) - 1}, pooled tail mass {pb[-1]:.3f}; raw TV under exact sampling mean "
          f"{rt.mean():.3f} (share > 0.05: {np.mean(rt > 0.05):.2f}); binned null 99th pct {np.percentile(null, 99):.3f}, "
          f"pass threshold {tv_max:.3f}, tail count floor {tail_min:.0f}")
    rows = [("exact", p)] + [(f"top-k {k}", truncate(p, top_k=k)) for k in (20, 64)] + [("top-p 0.9", truncate(p, top_p=0.9))]
    print("    GC failure rate (2,000 replicates): " + "; ".join(
        f"{lab} {gc_fail_rate(p, q, bin_of, pb, tv_max, tail_min, 2000, g):.3f} (removed mass {p[q == 0].sum():.3f})"
        for lab, q in rows))
