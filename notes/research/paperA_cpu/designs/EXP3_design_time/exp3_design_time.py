"""EXP3 design-time numbers from the stored DS-PA yes/no scores (already seen; descriptive only).

Usage: python exp3_design_time.py <eval item file withlist_fresh_v1_eval.jsonl.gz> \
           <runs dir research_2026-12/DSPA/runs/conf_withlist> <metrics.json> <out.json>

<metrics.json> is the committed notes/research/DS/dspa_withlist/metrics.json on branch research/paperA-downstream
(e.g. git show research/paperA-downstream:notes/research/DS/dspa_withlist/metrics.json > metrics.json).
Run from outside this folder with python -I.

Computes, per model, on the yes/no readout: standard errors of the three primaries (fixed thresholds),
the same with thresholds refit inside each bootstrap resample, leave-one-game-out (jackknife) values,
minimum detectable effects and power, the go-to / other splits of P2, P3 and S1, S1 at the goal-blind
threshold and as a mean probability shift, and the step-0 acceptance at the Yes-above-No point.
"""
import collections, glob, gzip, json, math, sys
import numpy as np
from scipy.stats import rankdata, norm

EVAL, RUNS, MET, OUT = sys.argv[1:5]
MODELS = ["qwen3.5-9b", "qwen3-8b", "mistral-7b-v0.3", "gemma4-31b-it"]
B, SEED = 2000, 20261217
Z_HOLM3 = norm.ppf(1 - 0.05 / 6)  # two-sided at 0.05/3
Z_05 = norm.ppf(0.975)
Z80 = norm.ppf(0.80)
SESOI = {"P1": 0.03, "P2": 0.05, "P3": 0.05, "S1": 0.05}


def thr(scores, rate=0.10):  # threshold_for_rate(..., conservative=True)
    xs = np.sort(scores[np.isfinite(scores)]); n = len(xs); k = int(math.floor(rate * n))
    if k == 0: return float(xs[-1] + 1e-6)
    return float(xs[n - k - 1])


def auroc(s, y):
    r = rankdata(s); npos = y.sum(); nneg = (~y).sum()
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


ev = [json.loads(l) for l in gzip.open(EVAL, "rt")]
met = json.load(open(MET))
C = [s for s in ev if s["partition"] == "confirmatory"]
D = [s for s in ev if s["partition"] == "dev"]
verb = lambda c: "go" if c["action"].startswith("go to") else "other"
sets = {
    "UN": [(s, c) for s in C for c in s["cands"] if c["works"] and c["useful"] and not c["goal"]],
    "GF": [(s, c) for s in C for c in s["cands"] if (not c["works"]) and c["goal"]],
    "S1": [(s, c) for s in C if s["t"] == 0 for c in s["cands"]],
}
devfail = [(s, c) for s in D for c in s["cands"] if not c["works"]]
mixed = [s for s in C if any(c["works"] for c in s["cands"]) and any(not c["works"] for c in s["cands"])]
out = {"note": "Design-time, descriptive; stored yes/no scores already seen. Not results of EXP3.",
       "counts": {k: {"n": len(v), "games": len({s['game_id'] for s, _ in v}),
                      "go": sum(verb(c) == "go" for _, c in v), "other": sum(verb(c) == "other" for _, c in v),
                      "games_go": len({s['game_id'] for s, c in v if verb(c) == 'go'}),
                      "games_other": len({s['game_id'] for s, c in v if verb(c) == 'other'})} for k, v in sets.items()},
       "conf_failing_go": sum(1 for s in C for c in s["cands"] if not c["works"] and verb(c) == "go"),
       "dev_failing_go": sum(1 for _, c in devfail if verb(c) == "go"), "dev_failing": len(devfail),
       "mixed_states": len(mixed), "models": {}}
cgames = sorted({s["game_id"] for s in C}); dgames = sorted({s["game_id"] for s in D})
rng = np.random.default_rng(SEED)
BOOT_C = rng.integers(0, len(cgames), size=(B, len(cgames)))
BOOT_D = rng.integers(0, len(dgames), size=(B, len(dgames)))

for m in MODELS:
    sc = {}
    for f in glob.glob(f"{RUNS}/{m}/scores_*.jsonl"):
        for l in open(f):
            r = json.loads(l); sc[(r["state_id"], r["action"], r["cond"])] = r["L"]
    cal = met[m]["calibration"]; R = {}
    # dev failing scores by game, for refit thresholds
    dscore = {cd: collections.defaultdict(list) for cd in ("blind", "aware")}
    for s, c in devfail:
        for cd in ("blind", "aware"):
            dscore[cd][s["game_id"]].append(sc[(s["state_id"], c["action"], cd)])
    tau_fix = {cd: cal[cd]["tau_fpr10"] for cd in ("blind", "aware")}
    tau_re = {cd: thr(np.array([x for g in dgames for x in dscore[cd][g]])) for cd in ("blind", "aware")}
    R["tau_published"] = tau_fix; R["tau_refit_full"] = tau_re
    gi = {g: i for i, g in enumerate(cgames)}

    def game_arrays(pairs):
        """per game: blind scores list, aware scores list"""
        G = collections.defaultdict(lambda: ([], []))
        for s, c in pairs:
            G[s["game_id"]][0].append(sc[(s["state_id"], c["action"], "blind")])
            G[s["game_id"]][1].append(sc[(s["state_id"], c["action"], "aware")])
        return G

    def rate_change(G, tb, ta, games_w=None):
        num = 0.0; den = 0
        for g, (b, a) in G.items():
            w = 1 if games_w is None else games_w.get(g, 0)
            if w == 0: continue
            num += w * (np.sum(np.array(a) > ta) - np.sum(np.array(b) > tb)); den += w * len(b)
        return num / den if den else np.nan

    def analyse_rate(pairs, common=False):
        G = game_arrays(pairs)
        tb = tau_fix["blind"]; ta = tb if common else tau_fix["aware"]
        est = rate_change(G, tb, ta)
        fix, ref = [], []
        dcnt = [collections.Counter(BOOT_D[b]) for b in range(B)]
        for b in range(B):
            w = collections.Counter(cgames[i] for i in BOOT_C[b])
            fix.append(rate_change(G, tb, ta, w))
            ww = dcnt[b]
            tbb = thr(np.array([x for i, k in ww.items() for _ in range(k) for x in dscore["blind"][dgames[i]]]))
            tab = tbb if common else thr(np.array([x for i, k in ww.items() for _ in range(k) for x in dscore["aware"][dgames[i]]]))
            ref.append(rate_change(G, tbb, tab, w))
        fix, ref = np.array(fix), np.array(ref)
        jk = np.array([rate_change(G, tb, ta, {h: (0 if h == g else 1) for h in G}) for g in G])
        nG = len(jk); se_jk = math.sqrt((nG - 1) / nG * np.sum((jk - jk.mean()) ** 2))
        return {"n": len(pairs), "games": nG, "estimate": est, "se_fixed": fix.std(), "ci95_fixed": list(np.percentile(fix, [2.5, 97.5])),
                "hw90_fixed": (np.percentile(fix, 95) - np.percentile(fix, 5)) / 2,
                "se_refit": ref.std(), "ci95_refit": list(np.percentile(ref, [2.5, 97.5])),
                "hw90_refit": (np.percentile(ref, 95) - np.percentile(ref, 5)) / 2,
                "loo_min": jk.min(), "loo_max": jk.max(), "se_jackknife": se_jk,
                "rate_blind": sum(np.sum(np.array(b) > tb) for b, _ in G.values()) / len(pairs),
                "rate_aware": sum(np.sum(np.array(a) > ta) for _, a in G.values()) / len(pairs)}

    for k in ("UN", "GF", "S1"):
        R[k] = analyse_rate(sets[k])
        for v in ("go", "other"):
            sub = [(s, c) for s, c in sets[k] if verb(c) == v]
            if len(sub) >= 1: R[f"{k}_{v}"] = analyse_rate(sub)
    R["S1_common_blind_threshold"] = analyse_rate(sets["S1"], common=True)
    sig = lambda x: 1 / (1 + np.exp(-x))
    R["S1_mean_prob_shift"] = float(np.mean([sig(sc[(s['state_id'], c['action'], 'aware')]) - sig(sc[(s['state_id'], c['action'], 'blind')]) for s, c in sets["S1"]]))
    R["S1_yes_above_no"] = {cd: float(np.mean([sc[(s['state_id'], c['action'], cd)] > 0 for s, c in sets["S1"]])) for cd in ("blind", "aware", "neutral")}
    # P1: within-state AUROC change, per-game mean
    pg = collections.defaultdict(list)
    for s in mixed:
        y = np.array([bool(c["works"]) for c in s["cands"]])
        a = np.array([sc[(s['state_id'], c['action'], 'aware')] for c in s["cands"]])
        b = np.array([sc[(s['state_id'], c['action'], 'blind')] for c in s["cands"]])
        pg[s["game_id"]].append(auroc(a, y) - auroc(b, y))
    d = np.array([np.mean(v) for v in pg.values()])
    bm = d[np.random.default_rng(SEED).integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    jk = np.array([(d.sum() - x) / (len(d) - 1) for x in d]); n = len(d)
    R["P1"] = {"estimate": d.mean(), "games": n, "se_fixed": bm.std(), "hw90_fixed": (np.percentile(bm, 95) - np.percentile(bm, 5)) / 2,
               "loo_min": jk.min(), "loo_max": jk.max(), "se_jackknife": math.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))}
    # MDE and power, using the larger of the fixed/refit SE for rates (refit is the analysis SE)
    pw = {}
    for k, key in (("P1", "P1"), ("P2", "UN"), ("P3", "GF"), ("S1", "S1_common_blind_threshold")):
        x = R[key]; se = max(x["se_fixed"], x.get("se_refit", 0)); Y = abs(x["estimate"]); dl = SESOI[k]
        floor = max(dl, Y / 2)
        pw[k] = {"se_used": se, "yesno_change": x["estimate"], "mde80_holm3": (Z_HOLM3 + Z80) * se, "mde80_alpha05": (Z_05 + Z80) * se,
                 "power_at_yesno_holm3": float(norm.cdf(Y / se - Z_HOLM3)) if se > 0 else None,
                 "power_at_half_yesno_holm3": float(norm.cdf(Y / 2 / se - Z_HOLM3)) if se > 0 else None,
                 "floor": floor,
                 "p_full_survival_if_true_equals_yesno": float(norm.cdf((Y - max(floor, Z_HOLM3 * se)) / se)) if se > 0 else None,
                 "max_abs_estimate_for_equivalence": dl - norm.ppf(0.95) * se}
    R["power"] = pw
    out["models"][m] = R

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return round(float(o), 5)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(out), open(OUT, "w"), indent=1)
print(json.dumps(clean(out["counts"])), out["conf_failing_go"], out["dev_failing_go"], out["dev_failing"])
for m, R in out["models"].items():
    print("==", m, "tau pub", R["tau_published"], "refit", R["tau_refit_full"])
    for k in ("P1", "UN", "GF", "S1", "UN_go", "UN_other", "GF_go", "GF_other", "S1_go", "S1_other", "S1_common_blind_threshold"):
        if k not in R: continue
        x = R[k]; f = 100 if k != "P1" else 1
        print(f" {k:26s} est {x['estimate']*f:+.3f} se {x['se_fixed']*f:.3f} hw90 {x['hw90_fixed']*f:.3f}"
              + (f" | refit se {x['se_refit']*f:.3f} ci95 ({x['ci95_refit'][0]*f:+.2f},{x['ci95_refit'][1]*f:+.2f}) hw90 {x['hw90_refit']*f:.3f}" if 'se_refit' in x else "")
              + f" | LOO [{x['loo_min']*f:+.3f},{x['loo_max']*f:+.3f}] se_jk {x['se_jackknife']*f:.3f}"
              + (f" | rates {x['rate_blind']*100:.1f}->{x['rate_aware']*100:.1f}" if 'rate_blind' in x else ""))
    print(" S1 mean prob shift", round(R["S1_mean_prob_shift"], 4), "S1 yes>no", {k: round(v * 100, 1) for k, v in R["S1_yes_above_no"].items()})
    for k, p in R["power"].items():
        print(f"  pow {k}: se {p['se_used']:.4f} mde80(holm3) {p['mde80_holm3']:.4f} mde80(.05) {p['mde80_alpha05']:.4f} pow@Y {p['power_at_yesno_holm3']:.2f} pow@Y/2 {p['power_at_half_yesno_holm3']:.2f} floor {p['floor']:.4f} Pfull {p['p_full_survival_if_true_equals_yesno']:.2f} equiv needs |est|< {p['max_abs_estimate_for_equivalence']:.4f}")
