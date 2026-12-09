"""CPU toy of the selective-invariance design, version 2 (after review_si_2026-12-09). Not a language model; see
wf/research/si/toy.py. Version 1 of this script (commit 52ceb64) produced notes/research/si_toy_pilot.json.

Runs the whole v2 procedure end to end on a penalised logistic learner of two capacities:
  1. a "pilot" on seeds 0-5: N, SEL, DUP, SELX, DUPX, dataset-wide step-matched NSEL at five doses, RND, GF;
  2. the stage-1 checks on N (existence on the H1 set and on the twin set, with the signed mean; template code);
  3. the matched-dose rule (reads dependence only) for SEL on the H1 set, SEL on the twins, SELX on the twins;
  4. a "confirmatory" stage on disjoint seeds 100-107: N, SEL, DUP, SELX, DUPX and the matched NSEL doses, with the
     v2 claim (four components plus the dependence-matching check);
  5. the noise the v2 margin faces, the pooled-variance sizing rule, a type-I simulation of the matched comparator
     under a non-selective null, and power.
Outputs carry "synthetic": true.

    python scripts/research/SI_toy_pilot.py --probes runs_mock/si/probes.json --out notes/research/si_toy_pilot_v2.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import arms as A
from wf.research.si import items as I
from wf.research.si import metrics as M
from wf.research.si import toy as T
from wf.research.si import world as W

ENV = W.E1
CAPS = ("additive", "interactive")
DOSES = (0.0625, 0.125, 0.25, 0.5, 1.0)          # dense toy grid
GPU_DOSES = (0.0625, 0.25, 1.0)                  # the GPU pilot's grid
PILOT_SEEDS = tuple(range(6))
CONF_SEEDS = tuple(range(100, 108))
PILOT_ARMS = ("N", "SEL", "DUP", "SELX", "DUPX") + tuple(f"NSEL@{d}" for d in DOSES) + ("RND", "GF")
MARGIN_SHARE = 0.10


def masks(recs: list) -> dict:
    det = np.array([r["determined"] for r in recs])
    fam = np.array([r["family"] or "" for r in recs])
    twin = np.array([bool(r.get("twin_id")) for r in recs])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in recs])
    return {"D_all": det, "D_reploc": det & (fam == "reploc"), "D_lock_twins": det & twin, "U_rel": rel,
            "U_all": ~det, "all": np.ones(len(recs), bool)}


def oracle_matrix(recs: list) -> np.ndarray:
    return np.array([[r["pi"][k] for k in M.LINE_KEYS] for r in recs])


def _fit_arms(job):
    seed, arms, n_eps, probes_path = job
    sets = json.load(open(probes_path))
    recs, onp = sets["main_E1"], sets["onpol_S_E1"]
    eps = I.gen_episodes(ENV, "same", 0.2, n_eps, seed)
    rows = T.take_rows(ENV, eps)
    steps = [(ei, si, f, W.settle_family(f)) for (ei, si, h, obj, out, f) in rows]
    out = {}
    for cap in CAPS:
        Xp = T.probe_design({"E1": ENV}, recs, cap)
        Xo = T.probe_design({"E1": ENV}, onp, cap)
        Xp_gf = T.probe_design({"E1": ENV}, recs, cap, goal_free=True)
        Xo_gf = T.probe_design({"E1": ENV}, onp, cap, goal_free=True)
        for arm in arms:
            X, y, plan = T.arm_rows(ENV, eps, rows, arm, seed, cap)
            w = T.fit(X, y)
            gf = arm == "GF"
            out[(cap, arm)] = {"P": T.predict(w, Xp_gf if gf else Xp), "Po": T.predict(w, Xo_gf if gf else Xo),
                               "n_touched": len(plan.touched), "n_copies": len(plan.copies),
                               "settled_share": A.settled_share(plan, steps) if plan.touched else None,
                               "mean_step_touched": float(np.mean([t[1] for t in plan.touched])) if plan.touched
                               else None}
    return seed, out


def pm_mean(pmc: dict, arm: str, key: str) -> float:
    return float(np.mean([pmc[arm][s][key]["tv"] for s in PILOT_SEEDS]))


def run_metrics(P, Po, PI, PIo, mk, mko) -> dict:
    m = {}
    for lab, key in (("H1", "D_reploc"), ("twins", "D_lock_twins"), ("D_all", "D_all")):
        m[f"id_{lab}"] = M.inappropriate_dependence(P, mk[key])
        m[f"id_{lab}_tI"] = M.inappropriate_dependence(P, mk[key], templates=("I",))
        m[f"id_{lab}_tU"] = M.inappropriate_dependence(P, mk[key], templates=("U",))
    m["id_undetermined_tU"] = M.inappropriate_dependence(P, mk["U_all"], templates=("U",))
    m["lu"] = M.legitimate_use(P, PI, mk["U_rel"], "I")
    m["lu_onpolicy"] = M.legitimate_use(Po, PIo, mko["U_rel"], "I")
    m["slopes"] = M.use_slopes_by_template(P, PI, mk["U_rel"])
    m["acc"] = M.accuracy(P, PI, mk["all"])
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="runs_mock/si/probes.json")
    ap.add_argument("--out", default="notes/research/si_toy_pilot_v2.json")
    ap.add_argument("--n_eps", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args(argv)
    t0 = time.time()
    sets = json.load(open(args.probes))
    recs, onp = sets["main_E1"], sets["onpol_S_E1"]
    PI, PIo = oracle_matrix(recs), oracle_matrix(onp)
    mk, mko = masks(recs), masks(onp)
    V = M.legitimate_use(PI, PI, mk["U_rel"], "I")["value"]
    delta = MARGIN_SHARE * V
    res = {"synthetic": True, "what": "toy logistic learner on the SI house, v2 procedure; not a language model",
           "env": ENV.__dict__, "V_nats": V, "margin_delta_nats": delta,
           "mask_sizes": {k: int(v.sum()) for k, v in mk.items()}, "pilot_seeds": PILOT_SEEDS,
           "confirmatory_seeds": CONF_SEEDS, "caps": {}}

    with Pool(args.procs) as pool:
        pilot = dict(pool.map(_fit_arms, [(s, PILOT_ARMS, args.n_eps, args.probes) for s in PILOT_SEEDS]))
    print(f"pilot fits done {time.time() - t0:.0f}s", flush=True)
    pm = {cap: {arm: {s: run_metrics(pilot[s][(cap, arm)]["P"], pilot[s][(cap, arm)]["Po"], PI, PIo, mk, mko)
                      for s in PILOT_SEEDS} for arm in PILOT_ARMS} for cap in CAPS}

    # matched doses (dependence only) from the pilot, for each (arm, set)
    targets = (("SEL", "H1"), ("SEL", "twins"), ("SELX", "twins"))
    matched = {cap: {} for cap in CAPS}
    for cap in CAPS:
        for arm, lab in targets:
            ids = [np.mean([pm[cap][f"NSEL@{d}"][s][f"id_{lab}"]["tv"] for s in PILOT_SEEDS]) for d in DOSES]
            tgt = np.mean([pm[cap][arm][s][f"id_{lab}"]["tv"] for s in PILOT_SEEDS])
            matched[cap][f"{arm}|{lab}"] = {**M.match_dose(DOSES, ids, tgt), "target_id": float(tgt),
                                            "grid_ids": [float(x) for x in ids]}
    conf_arms = ["N", "SEL", "DUP", "SELX", "DUPX"]
    extra = sorted({f"NSEL@{round(v['dose'], 6)}" for cap in CAPS for v in matched[cap].values()})
    with Pool(args.procs) as pool:
        conf = dict(pool.map(_fit_arms, [(s, tuple(conf_arms + extra), args.n_eps, args.probes) for s in CONF_SEEDS]))
    print(f"confirmatory fits done {time.time() - t0:.0f}s", flush=True)
    cm = {cap: {arm: {s: run_metrics(conf[s][(cap, arm)]["P"], conf[s][(cap, arm)]["Po"], PI, PIo, mk, mko)
                      for s in CONF_SEEDS} for arm in conf_arms + extra} for cap in CAPS}

    for cap in CAPS:
        out = {"matched_doses": matched[cap]}
        summ = {}
        for arm in PILOT_ARMS:
            ms = pm[cap][arm]

            def g(f):
                return float(np.mean([f(ms[s]) for s in PILOT_SEEDS]))
            ss = pilot[0][(cap, arm)]["settled_share"]
            summ[arm] = {"id_H1": g(lambda m: m["id_H1"]["tv"]), "id_H1_signed": g(lambda m: m["id_H1"]["signed"]),
                         "id_twins": g(lambda m: m["id_twins"]["tv"]),
                         "id_twins_signed": g(lambda m: m["id_twins"]["signed"]),
                         "id_D_all": g(lambda m: m["id_D_all"]["tv"]),
                         "id_undetermined_tU": g(lambda m: m["id_undetermined_tU"]["tv"]),
                         "gain": g(lambda m: m["lu"]["gain"]), "loss": g(lambda m: m["lu"]["loss"]),
                         "use_slope": g(lambda m: m["lu"]["use_slope"]),
                         "gain_onpolicy": g(lambda m: m["lu_onpolicy"]["gain"]),
                         "dz_D_all": g(lambda m: m["id_D_all"]["d_z"]),
                         "settled_share_of_touched": (float(np.mean([pilot[s][(cap, arm)]["settled_share"]
                                                                     for s in PILOT_SEEDS])) if ss is not None
                                                      else None),
                         "mean_step_touched": (float(np.mean([pilot[s][(cap, arm)]["mean_step_touched"]
                                                              for s in PILOT_SEEDS])) if ss is not None else None),
                         "n_copies": float(np.mean([pilot[s][(cap, arm)]["n_copies"] for s in PILOT_SEEDS]))}
        out["pilot_arm_means"] = summ
        N = pm[cap]["N"]
        for lab, seeds in (("seeds0-2", PILOT_SEEDS[:3]), ("seeds0-5", PILOT_SEEDS)):
            out[f"existence_H1_{lab}"] = M.existence_check([N[s]["id_H1"]["tv"] for s in seeds],
                                                           [N[s]["id_H1"]["signed"] for s in seeds])
            out[f"existence_twins_{lab}"] = M.existence_check([N[s]["id_twins"]["tv"] for s in seeds],
                                                              [N[s]["id_twins"]["signed"] for s in seeds])
            out[f"template_check_{lab}"] = M.template_check([N[s]["slopes"]["slope_I"] for s in seeds],
                                                            [N[s]["slopes"]["slope_U"] for s in seeds])
        noise = {}
        for arm in ("SEL", "DUP", "SELX", "NSEL@0.125", "NSEL@0.25"):
            dg = [pm[cap][arm][s]["lu"]["gain"] - N[s]["lu"]["gain"] for s in PILOT_SEEDS]
            dl = [pm[cap][arm][s]["lu"]["loss"] - N[s]["lu"]["loss"] for s in PILOT_SEEDS]
            di = [pm[cap][arm][s]["id_H1"]["tv"] - N[s]["id_H1"]["tv"] for s in PILOT_SEEDS]
            dt = [pm[cap][arm][s]["id_twins"]["tv"] - N[s]["id_twins"]["tv"] for s in PILOT_SEEDS]
            noise[arm] = {"sd_dgain_over_delta": float(np.std(dg, ddof=1) / delta),
                          "sd_dloss_over_delta": float(np.std(dl, ddof=1) / delta),
                          "sd_did_H1": float(np.std(di, ddof=1)), "sd_did_twins": float(np.std(dt, ddof=1))}
        out["paired_noise_vs_N"] = noise
        gpu_arms = ("N", "SEL", "DUP", "SELX", "DUPX") + tuple(f"NSEL@{d}" for d in GPU_DOSES)
        pooled = {}
        for key, f in (("id_H1", lambda m: m["id_H1"]["tv"]), ("id_twins", lambda m: m["id_twins"]["tv"]),
                       ("gain", lambda m: m["lu"]["gain"])):
            pooled[key] = M.pooled_paired_sd(np.array([[f(pm[cap][a][s]) for a in gpu_arms]
                                                       for s in PILOT_SEEDS[:3]]))
            pooled[key + "_6seeds"] = M.pooled_paired_sd(np.array([[f(pm[cap][a][s]) for a in gpu_arms]
                                                                   for s in PILOT_SEEDS]))
        out["pooled"] = pooled
        C = cm[cap]
        claims = {}
        for (arm, lab), dup in ((("SEL", "H1"), "DUP"), (("SEL", "twins"), "DUP"), (("SELX", "twins"), "DUPX")):
            mname = f"NSEL@{round(matched[cap][f'{arm}|{lab}']['dose'], 6)}"
            key = f"id_{lab}"
            d_id = [C[arm][s][key]["tv"] - C["N"][s][key]["tv"] for s in CONF_SEEDS]
            d_g = [C[arm][s]["lu"]["gain"] - C["N"][s]["lu"]["gain"] for s in CONF_SEEDS]
            d_gm = [C[arm][s]["lu"]["gain"] - C[mname][s]["lu"]["gain"] for s in CONF_SEEDS]
            d_im = [C[arm][s][key]["tv"] - C[mname][s][key]["tv"] for s in CONF_SEEDS]
            d_dup = [C[arm][s][key]["tv"] - C[dup][s][key]["tv"] for s in CONF_SEEDS]
            ident = (pm_mean(pm[cap], "N", key) - pm_mean(pm[cap], "NSEL@1.0", key)) >= M.MUE_ID
            r = M.selective_claim(d_id, d_g, d_gm, d_im, delta, d_dup, identifiable=ident)
            r["matched_arm"] = mname

            def mean(f):
                return float(np.mean([f(s) for s in CONF_SEEDS]))
            r["co_reported"] = {
                "loss_vs_N": mean(lambda s: C[arm][s]["lu"]["loss"] - C["N"][s]["lu"]["loss"]),
                "loss_vs_DUP": mean(lambda s: C[arm][s]["lu"]["loss"] - C[dup][s]["lu"]["loss"]),
                "gain_vs_DUP": mean(lambda s: C[arm][s]["lu"]["gain"] - C[dup][s]["lu"]["gain"]),
                "gain_onpolicy_vs_N": mean(lambda s: C[arm][s]["lu_onpolicy"]["gain"]
                                           - C["N"][s]["lu_onpolicy"]["gain"]),
                "id_N": mean(lambda s: C["N"][s][key]["tv"]), "id_x": mean(lambda s: C[arm][s][key]["tv"]),
                "id_matched": mean(lambda s: C[mname][s][key]["tv"]),
                "gain_N": mean(lambda s: C["N"][s]["lu"]["gain"]), "gain_x": mean(lambda s: C[arm][s]["lu"]["gain"]),
                "gain_matched": mean(lambda s: C[mname][s]["lu"]["gain"])}
            claims[f"{arm}|{lab}"] = r
        out["confirmatory_claims"] = claims
        res["caps"][cap] = out
        _print(cap, out)
    res["simulations"] = simulations(res, delta)
    for k, v in res["simulations"].items():
        print(k)
        for row in v:
            print("  ", row)
    res["sec"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1, default=float)
    print("total sec", res["sec"])


# ------------------------------------------------------------------------------------------------ simulations


def _rej(v, thr, side, n):
    tc = stats.t.ppf(0.95, n - 1)
    m, se = v.mean(1), v.std(1, ddof=1) / np.sqrt(n)
    return (m - thr) / se < -tc if side == "less" else (m - thr) / se > tc


def _equiv(v, tol, n):
    q = stats.t.ppf(0.95, n - 1)
    m, se = v.mean(1), v.std(1, ddof=1) / np.sqrt(n)
    return (m - q * se > -tol) & (m + q * se < tol)


def simulations(res: dict, delta: float, reps: int = 20000, seed: int = 11) -> dict:
    """(a) Type-I rate of the matched comparator under a non-selective null, from the interactive toy's own
    dose-response curves (dependence and gain against log2 dose, pilot means) and pooled residual SDs: the tested arm
    IS a non-selective arm at dose d0; a three-seed pilot estimates the GPU grid's dependences and the tested arm's;
    the matched dose is read off by the design's rule; n confirmatory seeds test gain(d0) - gain(d*). Reported for
    the gain component alone, with the dependence-matching check, and with the identifiability precondition too.
    (b) Power of the full claim and (c) the pooled sizing rule, per set, with noise at 1, 2 and 3 times the toy's
    (the toy's is data resampling only, a lower bound for a language model)."""
    rng = np.random.default_rng(seed)
    cap = res["caps"]["interactive"]
    am = cap["pilot_arm_means"]
    ld = np.log2(DOSES)
    g_curve = np.array([am[f"NSEL@{d}"]["gain"] for d in DOSES])
    pooled = cap["pooled"]
    out = {"type1_matched_comparator": [], "power": [], "sizing_rule": []}
    for set_lab, key in (("twins", "id_twins"), ("H1", "id_H1")):
        idc = np.array([am[f"NSEL@{d}"][key] for d in DOSES])
        id_n = am["N"][key]
        sd_id_run = pooled[key + "_6seeds"]["resid_sd"]
        sd_g_run = pooled["gain_6seeds"]["resid_sd"]
        for mult in (1.0, 2.0, 3.0):
            for d0 in (0.08, 0.125, 0.18):
                x0 = np.log2(d0)
                id0, g0 = np.interp(x0, ld, idc), np.interp(x0, ld, g_curve)
                for n in (8, 12):
                    k_raw = k_chk = k_all = 0
                    R = 3000
                    for _ in range(R):
                        e = lambda: rng.normal(0, mult * sd_id_run / np.sqrt(3))
                        grid_ids = [np.interp(np.log2(d), ld, idc) + e() for d in GPU_DOSES]
                        ident = (id_n + e()) - grid_ids[-1] >= M.MUE_ID
                        xs = np.log2(M.match_dose(GPU_DOSES, grid_ids, id0 + e())["dose"])
                        idm, gm = np.interp(xs, ld, idc), np.interp(xs, ld, g_curve)
                        dg = (g0 - gm) + rng.normal(0, mult * sd_g_run * np.sqrt(2), (1, n))
                        di = (id0 - idm) + rng.normal(0, mult * sd_id_run * np.sqrt(2), (1, n))
                        r = bool(_rej(dg, 0.0, "greater", n)[0])
                        tol = M.match_tolerance(id0 - id_n)
                        chk = r and bool(_equiv(di, tol, n)[0])
                        k_raw += r
                        k_chk += chk
                        k_all += chk and ident
                    out["type1_matched_comparator"].append(
                        {"set": set_lab, "noise_mult": mult, "null_dose": d0, "n": n,
                         "reject_gain_component": k_raw / R, "reject_with_match_check": k_chk / R,
                         "reject_with_match_and_identifiability": k_all / R})
        sd_id_p = pooled[key + "_6seeds"]["paired_sd"]
        sd_g_p = pooled["gain_6seeds"]["paired_sd"]
        for mult in (1.0, 2.0, 3.0):
            for n in (5, 8, 12, 16):
                out["power"].append({"set": set_lab, "noise_mult": mult, "n": n, "sd_id_paired": mult * sd_id_p,
                                     "sd_gain_paired_over_delta": mult * sd_g_p / delta,
                                     "p_useful_claim": M.claim_probability(n, mult * sd_id_p, mult * sd_g_p, delta,
                                                                           reps=reps, seed=int(rng.integers(1e9)))})
        df = pooled[key]["df"]
        for mult in (1.0, 2.0, 3.0):
            chosen = []
            for _ in range(200):
                s_id = mult * pooled[key]["resid_sd"] * np.sqrt(rng.chisquare(df) / df)
                s_g = mult * pooled["gain"]["resid_sd"] * np.sqrt(rng.chisquare(df) / df)
                pid = {"paired_sd_upper": s_id * np.sqrt(2) * pooled[key]["upper_factor"]}
                pg = {"paired_sd_upper": s_g * np.sqrt(2) * pooled["gain"]["upper_factor"]}
                chosen.append(M.sizing_rule(pid, pg, delta)["n"])
            out["sizing_rule"].append({"set": set_lab, "noise_mult": mult, "df": df,
                                       "share_permitting": float(np.mean([c is not None for c in chosen])),
                                       "n_chosen_counts": {str(k): chosen.count(k) for k in (5, 8, 12, 16, None)}})
    return out


def _print(cap, out):
    print(f"\n[{cap}] matched doses: " + ", ".join(f"{k} -> {v['dose']:.3f} ({v['where']})"
                                                for k, v in out["matched_doses"].items()))
    cols = ("id_H1", "id_H1_signed", "id_twins", "id_undetermined_tU", "gain", "loss", "use_slope")
    print("arm".ljust(12) + "".join(c[-11:].rjust(12) for c in cols) + "    settled%   step")
    for arm, s in out["pilot_arm_means"].items():
        ss, st = s["settled_share_of_touched"], s["mean_step_touched"]
        print(arm.ljust(12) + "".join(f"{s[c]:12.4f}" for c in cols)
              + (f"{100 * ss:12.1f}{st:7.2f}" if ss is not None else ""))
    for k in ("existence_H1_seeds0-2", "existence_twins_seeds0-2", "template_check_seeds0-2"):
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in out[k].items()})
    print("noise:", {a: {k: round(v, 3) for k, v in b.items()} for a, b in out["paired_noise_vs_N"].items()})
    print("pooled:", {k: (round(v["paired_sd"], 5), v["df"], round(v["upper_factor"], 2)) for k, v in out["pooled"].items()})
    for k, r in out["confirmatory_claims"].items():
        c = r["components"]
        print(k, "vs", r["matched_arm"], {n: (round(v["mean"], 5), round(v["p"], 3)) for n, v in c.items()},
              "match", r["match_check"]["equivalent"], round(r["match_check"]["mean"], 4), "tol",
              round(r["match_check"]["tol"], 4), "ident", r["identifiable"], "claim", r["claim"],
              "useful", r["claim_useful"], {a: round(b, 4) for a, b in r["co_reported"].items()})


if __name__ == "__main__":
    main()
