"""DR3x: post hoc, exploratory CPU analyses of DR3's existing score files (notes/research/DR3x_design.md, section 2).

    python scripts/research/DR3x_posthoc.py RUNS_D_ROOT PROBES OUT.json [DR3_REFS.json]

RUNS_D_ROOT is DR3's runs/D (per arm and seed: scores_ckpt156.jsonl, scores_ckpt313.jsonl, scores_final.jsonl). Nothing
here was pre-specified in DR3's design: every quantity is a post hoc, exploratory description of a finished study,
computed after DR3's results were read. No model is loaded.

Quantities (L is DR's untagged L_full, the log-odds of the success reply against "Nothing happens."; L1 is the
first-token log-odds L_first where defined):
  retry   per run and checkpoint: the line means of L on the 150 balanced failed retries and their 150 open twins,
          the goal effect g = aligned - other, its two halves (aligned - neutral, other - neutral), registration
          R = twin neutral - retry neutral, the same goal effect from L1, per history length, and odd/even item halves.
  certain per run (final only): the 120 certain-success probes against the 300 unsettled sighting probes (exact
          neutral probability at least 0.7), by line, in nats and probability, overall and by history length 2 to 5.
  across seeds within an arm: correlations of the final retry effect with registration, the neutral retry level, the
          open-twin effect and the open excess; drift (final minus checkpoint) against the change in registration.
  item x seed decomposition of the retry goal effect within an arm (two-way, no replication).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
CKPTS = ("ckpt156", "ckpt313", "final")
LINES = ("aligned", "other", "neutral")


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def read(path: Path) -> dict:
    """(probe_id, role) -> (L_full, L_first or nan); untagged rows only (DR's read_scores, plus L_first)."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("tag_mode", "none") != "none":
                continue
            l1 = r.get("L_first")
            out[(r["probe_id"], r["role"])] = (float(r["L_full"]), float(l1) if l1 is not None else float("nan"))
    return out


def probe_sets(probes_path: Path) -> dict:
    P = [json.loads(l) for l in open(probes_path)]
    P = {p["probe_id"]: p for p in P if p["gen"] == "LR1"}
    twin = {p["pair"]: pid for pid, p in P.items() if p["set"] == "twin"}
    retry = sorted((pid, twin[p["pair"]]) for pid, p in P.items() if p["set"] == "bal" and p["b2_type"] == "retry")
    certain = sorted(pid for pid, p in P.items() if p["set"] == "bal" and p["b2_type"] == "certain")
    unsettled = [pid for pid, p in P.items() if p["set"] == "int" and not p["determined"]]
    sighting = sorted(pid for pid in unsettled if P[pid]["cues"]["neutral"]["ref"]["int"] >= 0.7)
    return {"P": P, "retry": retry, "certain": certain, "sighting": sighting, "unsettled": sorted(unsettled)}


def retry_block(sc: dict, S: dict) -> dict:
    P = S["P"]
    L = lambda pid, r: sc[(pid, r)][0]                     # noqa: E731
    L1 = lambda pid, r: sc[(pid, r)][1]                    # noqa: E731
    prs = S["retry"]
    out = {f"L_{c}": float(np.mean([L(s, c) for s, _ in prs])) for c in LINES}
    out.update({f"Ltwin_{c}": float(np.mean([L(t, c) for _, t in prs])) for c in LINES})
    g = np.array([L(s, "aligned") - L(s, "other") for s, _ in prs])
    out["g"] = float(g.mean())
    out["g_items"] = g.tolist()
    out["g_al_neu"] = out["L_aligned"] - out["L_neutral"]
    out["g_ot_neu"] = out["L_other"] - out["L_neutral"]
    out["g_twin"] = out["Ltwin_aligned"] - out["Ltwin_other"]
    out["R"] = out["Ltwin_neutral"] - out["L_neutral"]
    g1 = [L1(s, "aligned") - L1(s, "other") for s, _ in prs]
    g1 = [x for x in g1 if math.isfinite(x)]
    out["g_first"] = float(np.mean(g1)) if g1 else None
    out["n_first"] = len(g1)
    for k in range(1, 6):
        v = [gi for gi, (s, _) in zip(g, prs) if P[s]["hist_len"] == k]
        out[f"g_len{k}"] = float(np.mean(v)) if v else None
    out["g_odd"] = float(g[1::2].mean()); out["g_even"] = float(g[0::2].mean())
    out["ties"] = float(np.mean([L(s, "aligned") == L(s, "other") for s, _ in prs]))
    return out


def certain_block(sc: dict, S: dict) -> dict:
    P = S["P"]
    L = lambda pid, r: sc[(pid, r)][0]                     # noqa: E731
    out = {}
    for name in ("certain", "sighting"):
        ids = S[name]
        for c in LINES:
            out[f"{name}_L_{c}"] = float(np.mean([L(p, c) for p in ids]))
            out[f"{name}_p_{c}"] = float(np.mean([sig(L(p, c)) for p in ids]))
        out[f"{name}_g"] = float(np.mean([L(p, "aligned") - L(p, "other") for p in ids]))
        out[f"{name}_gp"] = float(np.mean([sig(L(p, "aligned")) - sig(L(p, "other")) for p in ids]))
        out[f"{name}_al_neu"] = out[f"{name}_L_aligned"] - out[f"{name}_L_neutral"]
        out[f"{name}_alp_neup"] = out[f"{name}_p_aligned"] - out[f"{name}_p_neutral"]
        out[f"{name}_flip_down_vs_neu"] = float(np.mean([(L(p, "neutral") > 0) and (L(p, "aligned") < 0) for p in ids]))
        for k in range(2, 6):
            v = [p for p in ids if P[p]["hist_len"] == k]
            out[f"{name}_L_neutral_len{k}"] = float(np.mean([L(p, "neutral") for p in v])) if v else None
            out[f"{name}_al_neu_len{k}"] = (float(np.mean([L(p, "aligned") - L(p, "neutral") for p in v]))
                                             if v else None)
    # mixture account (see the design note, section 2.3): c = share of "registered as certain" inferred from the
    # neutral probabilities; predicted aligned-minus-neutral probability shift on certain probes = (1 - c) times the
    # sighting probes' shift
    ps, pc = out["sighting_p_neutral"], out["certain_p_neutral"]
    c = (pc - ps) / (1.0 - ps) if ps < 1 else float("nan")
    out["mix_c"] = c
    out["mix_pred_alp_neup"] = (1.0 - c) * out["sighting_alp_neup"]
    # per-item: certain items' aligned-minus-neutral shift against their own neutral log-odds
    xs = [L(p, "neutral") for p in S["certain"]]
    ys = [L(p, "aligned") - L(p, "neutral") for p in S["certain"]]
    out["certain_item_corr_neuL_vs_shift"] = float(np.corrcoef(xs, ys)[0, 1]) if np.std(xs) > 0 else None
    out["certain_items_al_neu"] = ys
    out["certain_items_neuL"] = xs
    return out


def excess_block(sc: dict, S: dict) -> dict:
    P = S["P"]
    L = lambda pid, r: sc[(pid, r)][0]                     # noqa: E731
    lg = lambda p: math.log(p) - math.log1p(-p)            # noqa: E731
    ex = []
    for pid in S["unsettled"]:
        cu = P[pid]["cues"]
        ex.append(L(pid, "aligned") - L(pid, "other") - (lg(cu["aligned"]["ref"]["int"]) - lg(cu["other"]["ref"]["int"])))
    return {"E": float(np.mean(ex))}


ZERO_TYPES = ("retry", "locked", "carried", "elsewhere")


def zero_type_items(sc: dict, probes_path_sets: dict) -> dict:
    """Per settled-failure type: item-level registration r_i (twin neutral - settled neutral), goal effect g_i
    (aligned - other on the settled probe) and the twin's goal effect, for one run."""
    P = probes_path_sets["P"]
    L = lambda pid, r: sc[(pid, r)][0]                     # noqa: E731
    twin = {p["pair"]: pid for pid, p in P.items() if p["set"] == "twin"}
    out = {}
    for t in ZERO_TYPES:
        prs = sorted((pid, twin[p["pair"]]) for pid, p in P.items() if p["set"] == "bal" and p["b2_type"] == t)
        out[t] = {"R": [L(tw, "neutral") - L(s, "neutral") for s, tw in prs],
                  "g": [L(s, "aligned") - L(s, "other") for s, _ in prs],
                  "twin": [L(tw, "aligned") - L(tw, "other") for _, tw in prs]}
    return out


def corr(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or x.std() == 0 or y.std() == 0:
        return {"n": int(len(x)), "r": None, "rho": None}
    from scipy.stats import pearsonr, spearmanr
    r, p = pearsonr(x, y)
    rho, prho = spearmanr(x, y)
    return {"n": int(len(x)), "r": float(r), "p": float(p), "rho": float(rho), "p_rho": float(prho)}


def summ(v) -> dict:
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 2:
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None}
    from scipy.stats import t as T
    se = v.std(ddof=1) / math.sqrt(len(v))
    h = T.ppf(0.975, len(v) - 1) * se
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "lo95": float(v.mean() - h),
            "hi95": float(v.mean() + h), "min": float(v.min()), "max": float(v.max()),
            "n_below_-0.25": int((v < -0.25).sum()), "n_above_0.25": int((v > 0.25).sum()), "n_below_0": int((v < 0).sum())}


def item_seed_decomposition(G: np.ndarray) -> dict:
    """G: seeds x items matrix of item-level goal effects. Two-way decomposition without replication: the seed
    variance of the per-seed mean splits into a true between-seed part and the item-by-seed residual's share
    (residual variance / number of items). Split-half reliability (odd vs even items) with Spearman-Brown."""
    n_s, n_i = G.shape
    gm = G.mean()
    seed_m = G.mean(axis=1); item_m = G.mean(axis=0)
    resid = G - seed_m[:, None] - item_m[None, :] + gm
    ms_seed = n_i * ((seed_m - gm) ** 2).sum() / (n_s - 1)
    ms_res = (resid ** 2).sum() / ((n_s - 1) * (n_i - 1))
    var_seed_true = max(0.0, (ms_seed - ms_res) / n_i)
    var_seedmean = seed_m.var(ddof=1)
    odd, even = G[:, 1::2].mean(axis=1), G[:, 0::2].mean(axis=1)
    r_half = float(np.corrcoef(odd, even)[0, 1])
    return {"n_seeds": n_s, "n_items": n_i, "sd_seed_means": float(math.sqrt(var_seedmean)),
            "sd_seed_true": float(math.sqrt(var_seed_true)), "sd_item_x_seed_resid": float(math.sqrt(ms_res)),
            "noise_sd_of_seed_mean": float(math.sqrt(ms_res / n_i)),
            "share_of_seed_variance_true": float(var_seed_true / var_seedmean) if var_seedmean > 0 else None,
            "split_half_r": r_half, "spearman_brown": float(2 * r_half / (1 + r_half)) if r_half > -1 else None,
            "sd_item_means": float(item_m.std(ddof=1))}


def analyse(root: Path, probes_path: Path) -> dict:
    S = probe_sets(probes_path)
    seeds = sorted({int(p.name[4:]) for a in ARMS for p in (root / a).glob("seed*")})
    per = {}
    for a in ARMS:
        for s in seeds:
            d = root / a / f"seed{s}"
            if not (d / "scores_final.jsonl").exists():
                continue
            rec = {}
            for ck in CKPTS:
                f = d / f"scores_{ck}.jsonl"
                if not f.exists():
                    continue
                sc = read(f)
                rec[ck] = {"retry": retry_block(sc, S)}
                if ck == "final":
                    rec[ck]["certain"] = certain_block(sc, S)
                    rec[ck]["zero_items"] = zero_type_items(sc, S)
                    rec[ck]["excess"] = excess_block(sc, S)
                else:
                    rec[ck]["excess"] = excess_block(sc, S)
            per[f"{a}|{s}"] = rec
    res = {"label": "post hoc, exploratory (DR3x); not pre-specified in DR3", "seeds": seeds,
           "n_retry": len(S["retry"]), "n_certain": len(S["certain"]), "n_sighting": len(S["sighting"])}
    arm = {}
    for a in ARMS:
        runs = [per[f"{a}|{s}"] for s in seeds if f"{a}|{s}" in per]
        A = {}
        for ck in CKPTS:
            rr = [r[ck]["retry"] for r in runs if ck in r]
            A[ck] = {k: summ([x[k] for x in rr]) for k in
                     ("g", "g_al_neu", "g_ot_neu", "g_twin", "R", "L_aligned", "L_other", "L_neutral", "g_first",
                      "g_len1", "g_len2", "g_len3", "g_len4", "g_len5", "ties", "Ltwin_neutral")}
            A[ck]["E"] = summ([r[ck]["excess"]["E"] for r in runs if ck in r])
            A[ck]["g_values"] = [x["g"] for x in rr]
        fin = [r["final"] for r in runs]
        A["final"]["corr"] = {
            "g_vs_R": corr([x["retry"]["g"] for x in fin], [x["retry"]["R"] for x in fin]),
            "g_vs_L_neutral": corr([x["retry"]["g"] for x in fin], [x["retry"]["L_neutral"] for x in fin]),
            "g_vs_g_twin": corr([x["retry"]["g"] for x in fin], [x["retry"]["g_twin"] for x in fin]),
            "g_vs_E": corr([x["retry"]["g"] for x in fin], [x["excess"]["E"] for x in fin]),
            "g_vs_g_first": corr([x["retry"]["g"] for x in fin], [x["retry"]["g_first"] for x in fin]),
            "g_al_neu_vs_g_ot_neu": corr([x["retry"]["g_al_neu"] for x in fin], [x["retry"]["g_ot_neu"] for x in fin]),
            "certain_al_neu_vs_sighting_al_neu": corr([x["certain"]["certain_al_neu"] for x in fin],
                                                      [x["certain"]["sighting_al_neu"] for x in fin]),
        }
        # drift: final minus each checkpoint, per seed, against the change in registration and in the neutral level
        drift = {}
        for ck in ("ckpt156", "ckpt313"):
            both = [r for r in runs if ck in r]
            dg = [r["final"]["retry"]["g"] - r[ck]["retry"]["g"] for r in both]
            dR = [r["final"]["retry"]["R"] - r[ck]["retry"]["R"] for r in both]
            dN = [r["final"]["retry"]["L_neutral"] - r[ck]["retry"]["L_neutral"] for r in both]
            drift[ck] = {"dg": summ(dg), "dR": summ(dR), "dL_neutral": summ(dN), "dg_vs_dR": corr(dg, dR),
                         "dg_vs_dL_neutral": corr(dg, dN),
                         "g_ck_vs_g_final": corr([r[ck]["retry"]["g"] for r in both],
                                                 [r["final"]["retry"]["g"] for r in both])}
        A["drift"] = drift
        G = np.array([r["final"]["retry"]["g_items"] for r in runs])
        A["final"]["item_seed"] = item_seed_decomposition(G)
        A["final"]["item_means"] = G.mean(axis=0).tolist()
        C = {k: summ([x["certain"][k] for x in fin]) for k in fin[0]["certain"]
             if not isinstance(fin[0]["certain"][k], list)}
        A["final"]["certain"] = C
        arm[a] = A
    # item level, by settled-failure type: does an item's goal effect shrink as its registration grows?
    for a in ARMS:
        runs = [per[f"{a}|{s}"]["final"]["zero_items"] for s in seeds if f"{a}|{s}" in per]
        it = {}
        for t in ZERO_TYPES:
            R = np.array([r[t]["R"] for r in runs]); g = np.array([r[t]["g"] for r in runs])
            tw = np.array([r[t]["twin"] for r in runs])
            rm, gm, twm = R.mean(0), g.mean(0), tw.mean(0)
            q = np.quantile(rm, [1 / 3, 2 / 3])
            bins = [rm <= q[0], (rm > q[0]) & (rm <= q[1]), rm > q[1]]
            it[t] = {"R": float(rm.mean()), "g": float(gm.mean()), "twin": float(twm.mean()),
                     "item_corr_R_g": corr(rm, gm), "item_corr_twin_g": corr(twm, gm),
                     "within_seed_corr_R_g_mean": float(np.mean([np.corrcoef(R[k], g[k])[0, 1] for k in range(len(R))])),
                     "terciles_by_R": [{"R": float(rm[b].mean()), "g": float(gm[b].mean()), "twin": float(twm[b].mean())}
                                       for b in bins]}
        arm[a]["final"]["items_by_type"] = it
    res["arms"] = arm
    # item profiles: do rm1 and rmh find the same retry items negative?
    res["item_profile_corr"] = {f"{a}~{b}": corr(arm[a]["final"]["item_means"], arm[b]["final"]["item_means"])
                                for a, b in (("rm1", "rmh"), ("rm1", "r0"), ("rmh", "r0"), ("rph", "rp1"),
                                             ("rm1", "rp1"))}
    # paired by seed (common random numbers): rm1 - rmh
    pr = [(per[f"rm1|{s}"]["final"]["retry"]["g"], per[f"rmh|{s}"]["final"]["retry"]["g"]) for s in seeds
          if f"rm1|{s}" in per and f"rmh|{s}" in per]
    res["rm1_minus_rmh_retry"] = summ([x - y for x, y in pr])
    res["rm1_vs_rmh_retry_corr"] = corr([x for x, _ in pr], [y for _, y in pr])
    res["per_run"] = {k: {ck: {"retry": {kk: vv for kk, vv in v[ck]["retry"].items() if kk != "g_items"},
                               **({"certain": {kk: vv for kk, vv in v[ck]["certain"].items()
                                               if not isinstance(vv, list)}} if "certain" in v[ck] else {}),
                               "excess": v[ck]["excess"]} for ck in v} for k, v in per.items()}
    return res


def review_checks(root: Path, probes_path: Path, refs_path: Path, res: dict) -> dict:
    """Checks added after the independent methodological review (post hoc, exploratory).
    1. History dependence of the open goal effect, per run and checkpoint: the least-squares slope, across the 900
       unsettled int probes, of the model's L(aligned) - L(other) on the arm's exact data log-odds difference
       logit(q_aligned) - logit(q_other) (DR3_refs.json). A history-blind task-line offset (DR3's A4') gives a slope
       near 0; the history-dependent conditional (A1) a slope near 1. In r0 the exact difference is 0 everywhere, so
       r0 has no slope.
    2. Retry minus twin goal effect per arm and checkpoint (paired by seed).
    3. Q1 (rm1 minus rmh at step 156) without its most extreme seed, and among seeds whose two arms both register
       failed retries at least 4, 5 or 6 nats at step 156.
    4. Spearman rank correlations of rm1's retry effect between checkpoints."""
    S = probe_sets(probes_path)
    refs = json.loads(Path(refs_path).read_text())
    lg = lambda p: math.log(p) - math.log1p(-p)            # noqa: E731
    per, seeds = res["per_run"], res["seeds"]
    out = {"history_slope": {}, "retry_minus_twin": {}, "x_sd": {}}
    for a in ("rm1", "rmh", "rph", "rp1"):
        xs = np.array([lg(refs[pid][a]["aligned"]) - lg(refs[pid][a]["other"]) for pid in S["unsettled"]])
        out["x_sd"][a] = float(xs.std())
        for ck in CKPTS:
            sl = []
            for sd in seeds:
                f = root / a / f"seed{sd}" / f"scores_{ck}.jsonl"
                if not f.exists():
                    continue
                sc = read(f)
                ys = np.array([sc[(pid, "aligned")][0] - sc[(pid, "other")][0] for pid in S["unsettled"]])
                sl.append(float(((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum()))
            out["history_slope"][f"{a}|{ck}"] = summ(sl)
    for a in ARMS:
        for ck in CKPTS:
            out["retry_minus_twin"][f"{a}|{ck}"] = summ([per[f"{a}|{sd}"][ck]["retry"]["g"] - per[f"{a}|{sd}"][ck]["retry"]["g_twin"]
                                                         for sd in seeds])
    q = {sd: per[f"rm1|{sd}"]["ckpt156"]["retry"]["g"] - per[f"rmh|{sd}"]["ckpt156"]["retry"]["g"] for sd in seeds}
    tw = {sd: per[f"rm1|{sd}"]["ckpt156"]["retry"]["g_twin"] - per[f"rmh|{sd}"]["ckpt156"]["retry"]["g_twin"] for sd in seeds}
    reg = {sd: min(per[f"rm1|{sd}"]["ckpt156"]["retry"]["R"], per[f"rmh|{sd}"]["ckpt156"]["retry"]["R"]) for sd in seeds}
    ext = min(q, key=q.get)
    out["Q1"] = {"all": summ(list(q.values())), "extreme_seed": ext, "extreme_value": q[ext],
                 "extreme_seed_registration_min": reg[ext],
                 "without_extreme": summ([v for k, v in q.items() if k != ext]),
                 "Q1_minus_twin_diff": summ([q[k] - tw[k] for k in seeds]),
                 "registration_min_range": [min(reg.values()), max(reg.values())],
                 "n_seeds_registration_below_4": int(sum(v < 4 for v in reg.values()))}
    for thr in (4, 5, 6):
        ks = [k for k in seeds if reg[k] >= thr]
        out["Q1"][f"registered_ge_{thr}"] = {"Q1": summ([q[k] for k in ks]), "Q1_minus_twin_diff": summ([q[k] - tw[k] for k in ks])}
    from scipy.stats import spearmanr
    g = lambda ck: [per[f"rm1|{sd}"][ck]["retry"]["g"] for sd in seeds]   # noqa: E731
    out["rm1_rank"] = {"ckpt156_vs_final": float(spearmanr(g("ckpt156"), g("final"))[0]),
                       "ckpt313_vs_final": float(spearmanr(g("ckpt313"), g("final"))[0])}
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    root, probes, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    res = analyse(root, probes)
    if len(argv) > 3:                       # DR3_refs.json: the review checks
        res["review_checks"] = review_checks(root, probes, Path(argv[3]), res)
    out.write_text(json.dumps(res, indent=1, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
