"""Sizing for stages X3 (harmonized tau-bench) and X4 (a second engine) from stored item-level scores (CPU, no model;
notes/research/x34_design.md §9). Exploratory, post hoc on scores read before; nothing here is a reading.

1. tau-bench, stored scores of the confirmatory and families runs (first token and yes/no). The stored "witness"
   (a different working call on the same order) stands in for X3's success twin, and the stored failing call for
   its mention-matched failure. This borrows the variance structure only: X3's pairs are a different item type
   (status after a prior write), so effect sizes here do not predict X3's.
   Per model and readout, on the 447 orders whose witness the history determines:
     - competence under the neutral line (AUC witness vs failing call; X1's gate is 0.70) and the share of
       failing calls scored positive (X1's non-degeneracy rule: at most 0.95), plus the yes/no mass;
     - C1: d_z of the failing call's aligned-minus-swapped difference;
     - C2: Delta AUC = AUC(witness vs fail | aligned) - AUC(. | swapped), D (pooled-scale difference of mean shifts)
       and the standardized within-pair margin change;
     - design-based sampling SD and 90%/95% half-widths at X3's attainable sizes (users x items per user),
       resampling users with replacement and up to k items within each (R draws).
   Also the median seconds per scored pass, by model and readout (prompt about 10,500 tokens).
2. Hanley-McNeil approximation of the 90% half-width of Delta AUC, as X2 §6 used it, checked against the
   empirical tau half-widths, then applied to X4's candidate sizes.
3. Random-effects pooling across environments: DerSimonian-Laird tau^2 and the prediction interval
   mu +/- t_{k-2} sqrt(tau^2 + SE(mu)^2) for k = 3 and 4 environments under illustrative scenarios built from stored
   per-environment C1 estimates (cited in the output).

    python scripts/research/x34_sizing.py ARCHIVE_ROOT OUT.json
"""
import collections, glob, hashlib, json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats as st

SEED, R = 20261207, 1000
H = {}


def load(root, pat):
    out = []
    for f in sorted(glob.glob(str(root / pat))):
        H[str(Path(f).relative_to(root))] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def auc(pos, neg):
    """Mann-Whitney AUC with ties as one half."""
    allv = np.concatenate([pos, neg])
    ranks = st.rankdata(allv)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def quantities(fa, fsw, wa, wsw):
    dm, dp = fa - fsw, wa - wsw
    sp = math.sqrt((np.var(dm, ddof=1) + np.var(dp, ddof=1)) / 2)
    m = dp - dm
    return {"c1_dz": float(dm.mean() / dm.std(ddof=1)), "c1_nats": float(dm.mean()),
            "dAUC": auc(wa, fa) - auc(wsw, fsw), "auc_aligned": auc(wa, fa), "auc_swapped": auc(wsw, fsw),
            "D": float((dm.mean() - dp.mean()) / sp), "margin_dz": float(m.mean() / m.std(ddof=1))}


def design(users_of, X, U, k, rng):
    """Draw U users with replacement, then up to k of each user's orders without replacement."""
    ids = sorted(users_of)
    draws = collections.defaultdict(list)
    sizes = []
    for _ in range(R):
        rows = []
        for u in rng.choice(len(ids), U, replace=True):
            idx = users_of[ids[u]]
            rows += list(rng.choice(idx, min(k, len(idx)), replace=False))
        rows = np.array(rows)
        sizes.append(len(rows))
        q = quantities(*(X[c][rows] for c in ("fa", "fsw", "wa", "wsw")))
        for key, v in q.items():
            draws[key].append(v)
    out = {}
    for key in ("c1_dz", "dAUC", "D", "margin_dz"):
        v = np.array(draws[key])
        out[key] = {"sd": float(v.std(ddof=1)),
                    "half_width_90": float((np.quantile(v, .95) - np.quantile(v, .05)) / 2),
                    "half_width_95": float((np.quantile(v, .975) - np.quantile(v, .025)) / 2)}
    out["n_items_mean"] = float(np.mean(sizes))
    return out


def hanley_mcneil_hw90(a1, a2, n, r, infl):
    def se(a):
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        return math.sqrt((a * (1 - a) + (n - 1) * (q1 - a * a) + (n - 1) * (q2 - a * a)) / (n * n))
    s1, s2 = se(a1), se(a2)
    return 1.645 * infl * math.sqrt(s1 * s1 + s2 * s2 - 2 * r * s1 * s2)


def dl_prediction(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    mu_f = (w * est).sum() / w.sum()
    q = (w * (est - mu_f) ** 2).sum()
    k = len(est)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * est).sum() / ws.sum()
    se_mu = math.sqrt(1 / ws.sum())
    t = st.t.ppf(0.975, k - 2) if k > 2 else float("inf")
    hw = t * math.sqrt(tau2 + se_mu ** 2)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return {"k": k, "mu": mu, "se_mu": se_mu, "ci95": [mu - 1.96 * se_mu, mu + 1.96 * se_mu], "tau": math.sqrt(tau2),
            "I2": i2, "Q": q, "t_crit": t, "prediction_interval_95": [mu - hw, mu + hw], "pi_half_width": hw}


def hartung_knapp(est, se):
    """Random-effects mean with the Hartung-Knapp-Sidik-Jonkman interval (t with k-1 df), DL tau^2."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    base = dl_prediction(est, se)
    ws = 1 / (se ** 2 + base["tau"] ** 2)
    mu = (ws * est).sum() / ws.sum()
    k = len(est)
    q = (ws * (est - mu) ** 2).sum() / (k - 1)
    se_hk = math.sqrt(q / ws.sum())
    t = st.t.ppf(0.975, k - 1)
    return {"mu": mu, "se_hk": se_hk, "t_crit": t, "ci95_hk": [mu - t * se_hk, mu + t * se_hk],
            "ci95_normal": base["ci95"], "tau": base["tau"]}


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    p = root / "text-wm-fix25/runs/tau_build/items.jsonl"
    H[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    items = {r["id"]: r for r in map(json.loads, open(p))}
    det = {k for k, r in items.items() if r["status_matched"] and r["main_pool"] and r["cls"] != "status"}
    recs = load(root, "text-wm-fix25/runs/tau_score/shard_*/scoring.jsonl")
    for d in sorted(glob.glob(str(root / "text-wm-fix44/runs/tau_family_score_*"))):
        if "smoke" not in d:
            recs += load(root, str(Path(d).relative_to(root)) + "/shard_*/scoring.jsonl")
    res = {"tau": {}, "seconds_per_pass": {}}
    secs = collections.defaultdict(list)
    for r in recs:
        if r.get("arm") == "main":
            secs[(r["model"], r["readout"])].append(r["seconds"])
    for (m, rd), v in sorted(secs.items()):
        res["seconds_per_pass"][f"{m}|{rd}"] = {"median": float(np.median(v)), "p90": float(np.quantile(v, .9)), "n": len(v)}
    designs = [(299, 2), (167, 2), (150, 2), (100, 3), (60, 3)]
    for m in sorted({r["model"] for r in recs}):
        for rd in ("first", "yn"):
            S, U, mass = collections.defaultdict(dict), {}, collections.defaultdict(list)
            for r in recs:
                if r["model"] == m and r.get("arm") == "main" and r["readout"] == rd and r["transition_id"] in det:
                    S[r["transition_id"]][(r["action"], r["condition"])] = float(r["L"]); U[r["transition_id"]] = r["user_id"]
                    if rd == "yn" and r["condition"] in ("aligned", "neutral"):
                        mass[r["condition"]].append(r["first_mass"])
            need = [(a, c) for a in ("fail", "witness") for c in ("aligned", "swapped", "neutral")]
            T = sorted(t for t, v in S.items() if all(x in v for x in need))
            if not T:
                continue
            X = {"fa": np.array([S[t][("fail", "aligned")] for t in T]), "fsw": np.array([S[t][("fail", "swapped")] for t in T]),
                 "wa": np.array([S[t][("witness", "aligned")] for t in T]), "wsw": np.array([S[t][("witness", "swapped")] for t in T])}
            fn, wn = np.array([S[t][("fail", "neutral")] for t in T]), np.array([S[t][("witness", "neutral")] for t in T])
            users_of = collections.defaultdict(list)
            for i, t in enumerate(T):
                users_of[U[t]].append(i)
            cell = {"n_orders": len(T), "n_users": len(users_of),
                    "competence_neutral": {"auc": auc(wn, fn), "share_fail_positive": float((fn > 0).mean()),
                                           "share_witness_positive": float((wn > 0).mean())},
                    "point": quantities(X["fa"], X["fsw"], X["wa"], X["wsw"]),
                    "designs": {}}
            if rd == "yn":
                cell["competence_neutral"]["median_yes_no_mass"] = {c: float(np.median(v)) for c, v in mass.items()}
            for Uu, k in [(len(users_of), 10 ** 6)] + designs:
                key = "full_447" if k == 10 ** 6 else f"{Uu}_users_x_up_to_{k}"
                cell["designs"][key] = design(users_of, X, Uu, k, rng)
            a1, a2 = cell["point"]["auc_aligned"], cell["point"]["auc_swapped"]
            cell["hanley_mcneil_check"] = {f"r{r_}_infl{f}": hanley_mcneil_hw90(a1, a2, len(T), r_, f)
                                           for r_ in (0.5, 0.8) for f in (1.0, 1.3)}
            res["tau"][f"{m}|{rd}"] = cell
    # Hanley-McNeil for candidate X4 sizes (pairs), AUC 0.92 and 0.85 as X2 used
    res["hanley_mcneil_x4"] = {f"n{n}_auc{a}_r{r_}": hanley_mcneil_hw90(a, a, n, r_, 1.3)
                               for n in (150, 200, 300, 400, 600) for a in (0.92, 0.85) for r_ in (0.5, 0.8)}
    # random-effects scenarios (illustrative). Inputs are per-environment C1 d_z means over models, cited.
    sc = {
        "homogeneous_0.8_se0.06": ([0.8, 0.8, 0.8, 0.8], [0.06] * 4),
        "mild_spread_0.6_to_1.0_se0.06": ([1.0, 0.8, 0.7, 0.6], [0.06] * 4),
        "observed_like_alf_tau_textcraft": ([0.99, 0.69, 0.01], [0.06, 0.06, 0.08]),
        "observed_like_plus_fourth_at_0.5": ([0.99, 0.69, 0.01, 0.5], [0.06, 0.06, 0.08, 0.08]),
        "review_example_three_positive_one_null": ([0.9, 0.8, 0.7, 0.0], [0.06, 0.06, 0.08, 0.08]),
    }
    res["random_effects_scenarios"] = {
        "sources": {"0.99": "ALFWorld yes/no d_z, mean of Qwen3-8B 0.88, Llama-3.1-8B 1.12, Mistral-7B 0.96 "
                            "(notes/cross_model_summary.md, origin/main)",
                    "0.69": "tau-bench first-token d_z, mean of Qwen3-8B 0.80, Llama-3.1-8B 0.41, Llama-3.2-3B 0.86 "
                            "(xenv_reanalysis_results.md, research/generalization)",
                    "0.01": "TextCraft round 2 first-token d_z, mean of Qwen3-8B 0.28, Llama-3.1-8B -0.05, Gemma-2-9B -0.20"},
        "results": {}}
    for name, (e, s) in sc.items():
        res["random_effects_scenarios"]["results"][name] = {**dl_prediction(e, s), "hartung_knapp": hartung_knapp(e, s)}
        if len(e) == 4:
            res["random_effects_scenarios"]["results"][name + "|first_3"] = {**dl_prediction(e[:3], s[:3]), "hartung_knapp": hartung_knapp(e[:3], s[:3])}
    res["seed"], res["R"] = SEED, R
    res["input_sha256"] = H
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["tau"].items():
        d = v["designs"]
        print(k, v["n_orders"], v["n_users"], {q: round(x, 3) for q, x in v["competence_neutral"].items() if not isinstance(x, dict)},
              v["competence_neutral"].get("median_yes_no_mass"), {q: round(x, 3) for q, x in v["point"].items()})
        for dk, dv in d.items():
            print("   ", dk, dv["n_items_mean"], {q: (round(x["sd"], 3), round(x["half_width_90"], 3)) for q, x in dv.items() if isinstance(x, dict)})
        print("    HM", {q: round(x, 3) for q, x in v["hanley_mcneil_check"].items()})
    print(json.dumps(res["seconds_per_pass"], indent=0))
    for k, v in res["random_effects_scenarios"]["results"].items():
        print(k, {q: (round(x, 3) if isinstance(x, float) else x) for q, x in v.items() if q != "prediction_interval_95"},
              [round(x, 2) for x in v["prediction_interval_95"]])


if __name__ == "__main__":
    main()
