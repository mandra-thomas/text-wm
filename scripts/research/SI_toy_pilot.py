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

from wf.research.si import analysis as AN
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
    m["competence"] = AN.competence(P, PI, ANMASK[0])
    return m


ANMASK: list = []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="runs_mock/si/probes.json")
    ap.add_argument("--out", default="notes/research/si_toy_pilot_v21.json")
    ap.add_argument("--n_eps", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args(argv)
    t0 = time.time()
    sets = json.load(open(args.probes))
    recs, onp = sets["main_E1"], sets["onpol_S_E1"]
    PI, PIo = oracle_matrix(recs), oracle_matrix(onp)
    mk, mko = masks(recs), masks(onp)
    ANMASK.append(AN.masks(recs))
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
    gpu_arms = ("N", "SEL", "DUP", "SELX", "DUPX") + tuple(f"NSEL@{d}" for d in GPU_DOSES)
    S3 = PILOT_SEEDS[:3]                       # as the GPU pilot: three seeds, the GPU grid, pooled residual SE
    for cap in CAPS:
        for arm, lab in targets:
            key = f"id_{lab}"
            ids = np.array([[pm[cap][f"NSEL@{d}"][s][key]["tv"] for d in GPU_DOSES] for s in S3])
            gains = np.array([[pm[cap][f"NSEL@{d}"][s]["lu"]["gain"] for d in GPU_DOSES] for s in S3])
            pooled3 = M.pooled_paired_sd(np.array([[pm[cap][a][s][key]["tv"] for a in gpu_arms] for s in S3]))
            tgt = float(np.mean([pm[cap][arm][s][key]["tv"] for s in S3]))
            idn = float(np.mean([pm[cap]["N"][s][key]["tv"] for s in S3]))
            matched[cap][f"{arm}|{lab}"] = {**M.comparator_preconditions(GPU_DOSES, ids, gains, tgt, idn, delta,
                                                                          se_gap=pooled3["resid_sd"] * np.sqrt(2 / 3)),
                                            "target_id": tgt, "id_N": idn}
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
            out[f"template_check_{lab}"] = M.template_check(
                [N[s]["slopes"]["code_slope"] for s in seeds],
                [N[s]["slopes"]["slope_U"] / N[s]["slopes"]["slope_I"] for s in seeds])
            out[f"competence_{lab}"] = [N[s]["competence"] for s in seeds]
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
            pre = matched[cap][f"{arm}|{lab}"]
            r = M.selective_claim(d_id, d_g, d_gm, d_im, delta, d_dup,
                                  identifiable=pre["global_ident"] and pre["local_ident"], tol=pre["tol"])
            r["matched_arm"] = mname
            r["preconditions"] = pre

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
    """(a) Type-I rate of the matched comparator under a non-selective null (confirming review B5): the tested arm IS
    the non-selective arm at a dose d0 anywhere on the grid (0.08 to 0.7); a three-seed pilot gives per-seed
    dependences and gains at the GPU grid's doses, N's and the tested arm's dependence; the rule picks the matched
    dose; n confirmatory seeds test gain(d0) - gain(d*). Three rules: the gain comparison alone; v2 (global
    identifiability, tolerance a quarter of the reduction); v2.1 (`comparator_preconditions`: interpolated dose,
    bracketing gap >= 2 SE and >= tolerance, tolerance in gain units). Curves and noise from the interactive toy's
    twins, and the same curves scaled so that N's dependence is 0.06 (an 'identifiable H1'). Power at the toy SEL's
    position (dose-equivalent 0.134) with a true advantage of one margin.
    (b, c) Power and the sizing rule only for a set on which the toy's N passed existence and SEL's comparator is
    identifiable (B4)."""
    rng = np.random.default_rng(seed)
    cap = res["caps"]["interactive"]
    am = cap["pilot_arm_means"]
    ld = np.log2(DOSES)
    g_curve = np.array([am[f"NSEL@{d}"]["gain"] for d in DOSES])
    pooled = cap["pooled"]
    sd_g_run = pooled["gain_6seeds"]["resid_sd"]
    out = {"type1_matched_comparator": [], "power_at_toy_SEL": [], "power": [], "sizing_rule": []}
    base = np.array([am[f"NSEL@{d}"]["id_twins"] for d in DOSES])
    scen = {"twins": (base, am["N"]["id_twins"], pooled["id_twins_6seeds"]["resid_sd"]),
            "scaled_H1_0.06": (base * 0.06 / am["N"]["id_twins"], 0.06,
                               pooled["id_twins_6seeds"]["resid_sd"] * 0.06 / am["N"]["id_twins"])}

    def one(idc, id_n, sd_id_run, d0, n, mult, adv=0.0):
        x0 = np.log2(d0)
        id0, g0 = np.interp(x0, ld, idc), np.interp(x0, ld, g_curve) + adv
        pid = np.array([[np.interp(np.log2(d), ld, idc) for d in GPU_DOSES]] * 3) + \
            rng.normal(0, mult * sd_id_run, (3, len(GPU_DOSES)))
        pg = np.array([[np.interp(np.log2(d), ld, g_curve) for d in GPU_DOSES]] * 3) + \
            rng.normal(0, mult * sd_g_run, (3, len(GPU_DOSES)))
        idn_p = id_n + rng.normal(0, mult * sd_id_run / np.sqrt(3))
        tgt = id0 + rng.normal(0, mult * sd_id_run / np.sqrt(3))
        pre = M.comparator_preconditions(GPU_DOSES, pid, pg, tgt, idn_p, delta,
                                         se_gap=mult * sd_id_run * np.sqrt(2 / 3))
        xs = np.log2(pre["dose"])
        idm, gm = np.interp(xs, ld, idc), np.interp(xs, ld, g_curve)
        dg = (g0 - gm) + rng.normal(0, mult * sd_g_run * np.sqrt(2), (1, n))
        di = (id0 - idm) + rng.normal(0, mult * sd_id_run * np.sqrt(2), (1, n))
        r = bool(_rej(dg, 0.0, "greater", n)[0])
        v2 = r and pre["global_ident"] and bool(_equiv(di, M.match_tolerance(id0 - id_n), n)[0])
        v21 = r and pre["global_ident"] and pre["local_ident"] and bool(_equiv(di, pre["tol"], n)[0])
        return r, v2, v21
    for lab, (idc, id_n, sdr) in scen.items():
        for mult in (1.0, 2.0):
            for d0 in (0.08, 0.125, 0.18, 0.35, 0.5, 0.7):
                for n in (8, 12):
                    R = 3000
                    k = np.array([one(idc, id_n, sdr, d0, n, mult) for _ in range(R)]).mean(0)
                    out["type1_matched_comparator"].append({"scenario": lab, "noise_mult": mult, "null_dose": d0,
                                                            "n": n, "gain_alone": float(k[0]), "v2_rule": float(k[1]),
                                                            "v21_rule": float(k[2])})
            for n in (8, 12):
                k = np.array([one(idc, id_n, sdr, 0.134, n, mult, adv=delta) for _ in range(3000)]).mean(0)
                out["power_at_toy_SEL"].append({"scenario": lab, "noise_mult": mult, "n": n,
                                                "pass_v2": float(k[1]), "pass_v21": float(k[2])})
    for lab, key in (("H1", "id_H1"), ("twins", "id_twins")):
        ex = cap[f"existence_{lab}_seeds0-2"]["pass"]
        pre = cap["matched_doses"][f"SEL|{lab}"]
        if not ex or not (pre["global_ident"] and pre["local_ident"]):
            why = "no dependence to reduce (existence failed on N)" if not ex else "comparator not identifiable"
            out["power"].append({"set": lab, "answer": f"not sized: {why}"})
            out["sizing_rule"].append({"set": lab, "answer": f"not sized: {why}"})
            continue
        sd_id_p = pooled[key + "_6seeds"]["paired_sd"]
        sd_g_p = pooled["gain_6seeds"]["paired_sd"]
        for mult in (1.0, 2.0, 3.0):
            for n in (5, 8, 12, 16):
                out["power"].append({"set": lab, "noise_mult": mult, "n": n, "tol": M.sizing_tolerance(pre),
                                     "p_useful_claim": M.claim_probability(n, mult * sd_id_p, mult * sd_g_p, delta,
                                                                           reps=reps, seed=int(rng.integers(1e9)),
                                                                           tol=M.sizing_tolerance(pre))})
            df = pooled[key]["df"]
            chosen = []
            for _ in range(200):
                s_id = mult * pooled[key]["resid_sd"] * np.sqrt(rng.chisquare(df) / df)
                s_g = mult * pooled["gain"]["resid_sd"] * np.sqrt(rng.chisquare(df) / df)
                pid = {"paired_sd_upper": s_id * np.sqrt(2) * pooled[key]["upper_factor"]}
                pg = {"paired_sd_upper": s_g * np.sqrt(2) * pooled["gain"]["upper_factor"]}
                chosen.append(M.sizing_rule(pid, pg, delta, tol=M.sizing_tolerance(pre))["n"])
            out["sizing_rule"].append({"set": lab, "noise_mult": mult, "df": df,
                                       "share_permitting": float(np.mean([c is not None for c in chosen])),
                                       "n_chosen_counts": {str(k): chosen.count(k) for k in (5, 8, 12, 16, None)}})
    return out


def _print(cap, out):
    print(f"\n[{cap}] matched doses: " + ", ".join(f"{k} -> {v['dose']:.3f} ({v['where']}, global "
                                                f"{v['global_ident']}, local {v['local_ident']})"
                                                for k, v in out["matched_doses"].items()))
    cols = ("id_H1", "id_H1_signed", "id_twins", "id_undetermined_tU", "gain", "loss", "use_slope")
    print("arm".ljust(12) + "".join(c[-11:].rjust(12) for c in cols) + "    settled%   step")
    for arm, s in out["pilot_arm_means"].items():
        ss, st = s["settled_share_of_touched"], s["mean_step_touched"]
        print(arm.ljust(12) + "".join(f"{s[c]:12.4f}" for c in cols)
              + (f"{100 * ss:12.1f}{st:7.2f}" if ss is not None else ""))
    print("competence N seeds 0-2:", [(round(c["auc_unsettled_vs_settled_failure"], 3),
                                       round(c["auc_twin_failures_diagnostic"], 3), round(c["kl_model"] / c["kl_blind"], 3),
                                       c["pass"]) for c in out["competence_seeds0-2"]])
    for k in ("existence_H1_seeds0-2", "existence_twins_seeds0-2", "template_check_seeds0-2"):
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in out[k].items()})
    print("noise:", {a: {k: round(v, 3) for k, v in b.items()} for a, b in out["paired_noise_vs_N"].items()})
    print("pooled:", {k: (round(v["paired_sd"], 5), v["df"], round(v["upper_factor"], 2)) for k, v in out["pooled"].items()})
    for k, r in out["confirmatory_claims"].items():
        c = r["components"]
        print(k, "vs", r["matched_arm"], {n: (round(v["mean"], 5), round(v["p"], 3)) for n, v in c.items()},
              "match", r["match_check"]["equivalent"], round(r["match_check"]["mean"], 4), "tol",
              round(r["match_check"]["tol"], 4), "ident", r["identifiable"], "claim", r["claim"],
              "pre", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["preconditions"].items()},
              "useful", r["claim_useful"], {a: round(b, 4) for a, b in r["co_reported"].items()})


if __name__ == "__main__":
    main()
