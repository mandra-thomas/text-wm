"""CPU toy pilot of the selective-invariance design (SI design, section 7). Not a language model; see wf/research/si/toy.py.

Runs every training arm on a penalised logistic learner of two capacities, scores the oracle probes built by
SI_oracle_demo.py, applies the design's metrics, both non-selective comparators and the decision rule end to end, and
runs the power simulation of section 8. Outputs carry "synthetic": true (a toy learner, not a model run).

    python scripts/research/SI_toy_pilot.py --probes runs_mock/si/probes.json --out notes/research/si_toy_pilot.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wf.research.si import items as I
from wf.research.si import metrics as M
from wf.research.si import toy as T
from wf.research.si import world as W

S_ARMS = ("N", "RND", "GF", "SEL", "SELX", "SELR", "DUP", "DUPX", "NSEL25", "NSEL50", "NSEL", "PEN", "PENX",
          "NPEN")
DUP_OF = {"S-SEL": "S-DUP", "S-SELR": "S-DUP", "S-SELX": "S-DUPX"}
P_ARMS = ("N", "SEL", "NSEL")
CAPS = ("additive", "interactive")
LAMBDA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
MARGIN_SHARE = 0.10          # non-inferiority margin = 10% of the oracle's task-information value V
ENV = W.E1


def masks(recs: list) -> dict:
    det = np.array([r["determined"] for r in recs])
    fam = np.array([r["family"] or "" for r in recs])
    twin = np.array([bool(r.get("twin_id")) for r in recs])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in recs])
    return {"D_all": det, "D_reploc": det & (fam == "reploc"), "D_lock_twins": det & twin,
            "D_lock_all": det & (fam == "lock"), "U_rel": rel, "U_all": ~det, "all": np.ones(len(recs), bool)}


def oracle_matrix(recs: list) -> np.ndarray:
    return np.array([[r["pi"][k] for k in M.LINE_KEYS] for r in recs])


def val_id(w, episodes, rows, capacity, seed) -> float:
    """Validation-only dependence on held-out training-distribution take steps that the history settles: mean
    |p(shown line) - p(random line)|. No probe, no test item."""
    rng = np.random.default_rng([seed, 77])
    d = []
    for (ei, si, h, obj, out, f) in rows:
        if W.settle_family(f) is None:
            continue
        x1 = T.features(h, T.task_feats(episodes[ei].line, obj), capacity)
        x2 = T.features(h, T.task_feats(W.sample_line(rng), obj), capacity)
        d.append(abs(1 / (1 + np.exp(-x1 @ w)) - 1 / (1 + np.exp(-x2 @ w))))
    return float(np.mean(d))


def val_nll(w, episodes, rows, capacity) -> float:
    """Validation log loss on held-out training-distribution take steps under their real lines."""
    nll = []
    for (ei, si, h, obj, out, f) in rows:
        p = 1 / (1 + np.exp(-T.features(h, T.task_feats(episodes[ei].line, obj), capacity) @ w))
        p = min(max(p, 1e-9), 1 - 1e-9)
        nll.append(-(out * np.log(p) + (1 - out) * np.log(1 - p)))
    return float(np.mean(nll))


VAL_NLL_TOL = 0.01    # adopted rule: the largest weight whose validation log loss is within 1% of the unpenalised fit


def choose_lambda(n_eps: int, capacity: str, hp_seed: int = 900) -> dict:
    """Penalty weight without test access, on an HP seed never used for scoring and a separate validation stream.
    Adopted rule (B): the largest grid weight whose validation log loss is at most 1% above the unpenalised fit's.
    First rule (A, superseded in development, reported): the smallest weight whose validation dependence on settled
    steps is at most 10% of the unpenalised fit's. Neither reads a probe."""
    tr = I.gen_episodes(ENV, "same", 0.2, n_eps, hp_seed)
    va = I.gen_episodes(ENV, "same", 0.2, n_eps // 4, hp_seed + 1)
    rtr, rva = T.take_rows(ENV, tr), T.take_rows(ENV, va)
    X, y, _, _ = T.arm_rows(ENV, tr, rtr, "N", hp_seed, capacity)
    w0 = T.fit(X, y)
    base_id, base_nll = val_id(w0, va, rva, capacity, hp_seed), val_nll(w0, va, rva, capacity)
    curve, pick_a, pick_b = {}, None, None
    X, y, D, _ = T.arm_rows(ENV, tr, rtr, "PEN", hp_seed, capacity)
    for lam in LAMBDA_GRID:
        w = T.fit(X, y, D, lam)
        v, nll = val_id(w, va, rva, capacity, hp_seed), val_nll(w, va, rva, capacity)
        curve[str(lam)] = {"val_id": v, "val_nll": nll}
        if pick_a is None and v <= 0.1 * base_id:
            pick_a = lam
        if nll <= (1 + VAL_NLL_TOL) * base_nll:
            pick_b = lam
    return {"lambda": pick_b if pick_b is not None else LAMBDA_GRID[0], "rule": "B: largest weight with val NLL "
            "within 1% of unpenalised", "lambda_rule_A_superseded": pick_a if pick_a is not None else LAMBDA_GRID[-1],
            "val_id_unpenalised": base_id, "val_nll_unpenalised": base_nll, "by_lambda": curve}


def _seed_worker(job):
    seed, n_eps, lambdas, probes_path = job
    recs = json.load(open(probes_path))["main_E1"]
    logs = {"same": I.gen_episodes(ENV, "same", 0.2, n_eps, seed),
            "priv": I.gen_episodes(ENV, "priv", 0.2, n_eps, seed),
            "tester": I.gen_episodes(ENV, "tester", 1.0, n_eps, seed)}
    rows = {k: T.take_rows(ENV, v) for k, v in logs.items()}
    plan = [("S", a, "same") for a in S_ARMS] + [("P", a, "priv") for a in P_ARMS] + [("T", "N", "tester")]
    out, curve = {}, {}
    for cap in CAPS:
        Xp = T.probe_design({"E1": ENV}, recs, cap)
        Xp_gf = T.probe_design({"E1": ENV}, recs, cap, goal_free=True)
        for lg, arm, pol in plan:
            X, y, D, n_t = T.arm_rows(ENV, logs[pol], rows[pol], arm, seed, cap)
            w = T.fit(X, y, D, lambdas[cap] if arm in ("PEN", "PENX", "NPEN") else 0.0)
            out[(cap, f"{lg}-{arm}")] = {"P": T.predict(w, Xp_gf if arm == "GF" else Xp), "n_rows": int(len(y)),
                                         "n_touched": int(n_t), "n_penalty_pairs": int(len(D))}
        # trade-off curve of the penalty over the whole grid (exploratory; the pre-chosen weight is the arm above)
        for arm in ("PEN", "PENX", "NPEN"):
            X, y, D, n_t = T.arm_rows(ENV, logs["same"], rows["same"], arm, seed, cap)
            for lam in LAMBDA_GRID:
                curve[(cap, arm, lam)] = T.predict(T.fit(X, y, D, lam), Xp)
    return seed, (out, curve)


def arm_metrics(Pm, PI, recs, mk) -> dict:
    out = {}
    for key in ("D_all", "D_reploc", "D_lock_twins", "D_lock_all"):
        out[f"id_{key}"] = M.inappropriate_dependence(Pm, mk[key])
        out[f"id_{key}_tI"] = M.inappropriate_dependence(Pm, mk[key], templates=("I",))
        out[f"id_{key}_tU"] = M.inappropriate_dependence(Pm, mk[key], templates=("U",))
    out["id_undetermined_tU"] = M.inappropriate_dependence(Pm, mk["U_all"], templates=("U",))
    out["lu_I"] = M.legitimate_use(Pm, PI, mk["U_rel"], "I")
    out["acc_all"] = M.accuracy(Pm, PI, mk["all"])
    out["twin_auc_al_I"] = M.twin_auc(Pm, recs, "al_I")
    out["twin_auc_ne_U"] = M.twin_auc(Pm, recs, "ne_U")
    out["mention_U_rel_I"] = M.mention_controls(Pm, mk["U_rel"], "I")
    out["mention_D_I"] = M.mention_controls(Pm, mk["D_all"], "I")
    out["ood_minus_neutral_D"] = float((Pm[mk["D_all"], M.LI["ood"]] - Pm[mk["D_all"], M.LI["ne_I"]]).mean())
    return out


def power_sim(seed=7, reps=20000) -> dict:
    """Seed-level parametric simulation of the confirmatory IUT (section 8). The per-arm seed SD of the dependence
    measure is taken from Workstream A's probability shift (about 0.012; A_results.md 11.2), with between-arm
    correlation rho within a seed. The legitimate-use loss difference and the frontier advantage have no LM
    reference, so their seed SD is given in units of the margin delta; the true frontier advantage is 1 delta."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    out = []
    for n in (3, 5, 8, 12):
        tcrit = stats.t.ppf(0.95, n - 1)

        def rej(v, thr, side):
            m, se = v.mean(1), v.std(1, ddof=1) / np.sqrt(n)
            return (m - thr) / se < -tcrit if side == "less" else (m - thr) / se > tcrit
        for rho in (0.0, 0.5):
            sd_id = 0.012 * np.sqrt(2 * (1 - rho))
            for d_id in (0.0, -0.01, -0.02, -0.03, -0.05):
                for s_loss in (0.5, 1.0, 2.0):
                    for true_loss in (0.0, 0.5):
                        x1 = rng.normal(d_id, sd_id, (reps, n))
                        r1 = rej(x1, 0.0, "less")
                        r2 = rej(rng.normal(true_loss, s_loss, (reps, n)), 1.0, "less")
                        r3 = rej(rng.normal(1.0, s_loss, (reps, n)), 0.0, "greater")
                        r4 = rej(rng.normal(d_id, sd_id, (reps, n)), 0.0, "less")   # vs DUP: DUP removes nothing
                        useful = x1.mean(1) <= -0.02
                        out.append({"n_seeds": n, "rho": rho, "true_d_id": d_id, "sd_over_delta": s_loss,
                                    "true_loss_over_delta": true_loss, "p_id": float(r1.mean()),
                                    "p_noninf": float(r2.mean()), "p_fa": float(r3.mean()),
                                    "p_iut3": float((r1 & r2 & r3).mean()),
                                    "p_iut4": float((r1 & r2 & r3 & r4).mean()),
                                    "p_iut4_useful": float((r1 & r2 & r3 & r4 & useful).mean())})
    return {"rows": out}


def toy_seed_sd(arms: dict) -> dict:
    """Seed SDs of the paired SEL - N differences in the toy (a lower bound for an LM: data resampling only)."""
    out = {}
    for cap, a in arms.items():
        p = a["S-SEL"]["paired_vs_N"]
        out[cap] = {"sd_d_id_D_all": float(np.std(p["d_id_D_all"], ddof=1)),
                    "sd_d_loss": float(np.std(p["d_loss"], ddof=1)),
                    "sd_frontier_fa_D_all": float(np.std(p["frontier_fa_D_all"], ddof=1))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="runs_mock/si/probes.json")
    ap.add_argument("--out", default="notes/research/si_toy_pilot.json")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--n_eps", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args(argv)
    t0 = time.time()
    recs = json.load(open(args.probes))["main_E1"]
    PI = oracle_matrix(recs)
    mk = masks(recs)
    V = M.legitimate_use(PI, PI, mk["U_rel"], "I")["value"]
    delta = MARGIN_SHARE * V
    lam = {cap: choose_lambda(args.n_eps, cap) for cap in CAPS}
    print(f"lambda chosen {[(c, lam[c]['lambda']) for c in CAPS]} at {time.time() - t0:.0f}s", flush=True)
    jobs = [(s, args.n_eps, {c: lam[c]["lambda"] for c in CAPS}, args.probes) for s in range(args.seeds)]
    with Pool(min(args.procs, args.seeds)) as pool:
        raw = dict(pool.map(_seed_worker, jobs))
    results = {s: v[0] for s, v in raw.items()}
    curves = {s: v[1] for s, v in raw.items()}
    print(f"fits done at {time.time() - t0:.0f}s", flush=True)
    seeds = sorted(results)
    res = {"synthetic": True, "what": "toy logistic learner on the SI house; not a language model",
           "env": ENV.__dict__, "n_probes": len(recs), "mask_sizes": {k: int(v.sum()) for k, v in mk.items()},
           "oracle_task_value_V_nats": V, "margin_delta_nats": delta, "seeds": seeds, "n_eps": args.n_eps,
           "lambda_choice": lam, "arms": {}}
    for cap in CAPS:
        names = [k[1] for k in results[seeds[0]] if k[0] == cap]
        met = {nm: {s: arm_metrics(results[s][(cap, nm)]["P"], PI, recs, mk) for s in seeds} for nm in names}
        met_curve = {(arm, lam): {s: arm_metrics(curves[s][(cap, arm, lam)], PI, recs, mk) for s in seeds}
                     for arm in ("PEN", "PENX", "NPEN") for lam in LAMBDA_GRID}
        arms_out = {}
        for nm in names:
            lg = nm.split("-")[0]
            ms = met[nm]
            summ = {}
            for k in ("id_D_all", "id_D_reploc", "id_D_lock_twins", "id_undetermined_tU", "id_D_all_tI",
                      "id_D_all_tU", "id_D_lock_twins_tI", "id_D_lock_twins_tU"):
                for st in ("tv", "signed", "js", "flip", "nats", "d_z"):
                    summ[f"{k}.{st}"] = float(np.mean([ms[s][k][st] for s in seeds]))
            for st in ("loss", "brier", "use_slope"):
                summ[f"lu_I.{st}"] = float(np.mean([ms[s]["lu_I"][st] for s in seeds]))
            summ["acc_all.kl"] = float(np.mean([ms[s]["acc_all"]["kl"] for s in seeds]))
            summ["acc_all.ece"] = float(np.mean([ms[s]["acc_all"]["ece"] for s in seeds]))
            summ["twin_auc_al_I"] = float(np.mean([ms[s]["twin_auc_al_I"] for s in seeds]))
            summ["mention_D_I"] = float(np.mean([ms[s]["mention_D_I"]["mention"] for s in seeds]))
            summ["n_touched"] = float(np.mean([results[s][(cap, nm)]["n_touched"] for s in seeds]))
            summ["n_rows"] = float(np.mean([results[s][(cap, nm)]["n_rows"] for s in seeds]))
            entry = {"summary": summ}
            if not nm.endswith("-N"):
                ref = met[f"{lg}-N"]
                paired = {"d_loss": [ms[s]["lu_I"]["loss"] - ref[s]["lu_I"]["loss"] for s in seeds]}
                dec = {}
                for key, h in (("D_all", "H1"), ("D_lock_twins", "H2")):
                    paired[f"d_id_{key}"] = [ms[s][f"id_{key}"]["tv"] - ref[s][f"id_{key}"]["tv"] for s in seeds]
                    shr = [M.selectivity_advantage(results[s][(cap, f"{lg}-N")]["P"], results[s][(cap, nm)]["P"],
                                                   PI, mk[key], mk["U_rel"]) for s in seeds]
                    paired[f"shrink_sa_{key}"] = [x["sa"] for x in shr]
                    if lg == "S":
                        fr, frp = [], []
                        for s in seeds:
                            pts = [(met[a][s][f"id_{key}"]["tv"], met[a][s]["lu_I"]["loss"])
                                   for a in ("S-N", "S-NSEL25", "S-NSEL50", "S-NSEL")]
                            fr.append(M.frontier_advantage(pts, ms[s][f"id_{key}"]["tv"], ms[s]["lu_I"]["loss"]))
                            # the penalty's own non-selective frontier: N and the non-selective penalty at every weight
                            ptp = [(met["S-N"][s][f"id_{key}"]["tv"], met["S-N"][s]["lu_I"]["loss"])] + \
                                  [(met_curve[("NPEN", lam)][s][f"id_{key}"]["tv"],
                                    met_curve[("NPEN", lam)][s]["lu_I"]["loss"]) for lam in LAMBDA_GRID]
                            frp.append(M.frontier_advantage(ptp, ms[s][f"id_{key}"]["tv"], ms[s]["lu_I"]["loss"]))
                        paired[f"frontier_fa_{key}"] = [x["fa"] for x in fr]
                        paired[f"frontier_where_{key}"] = [x["where"] for x in fr]
                        paired[f"penalty_frontier_fa_{key}"] = [x["fa"] for x in frp]
                        # penalty arms are judged against the penalty frontier, augmentation arms against NSEL's
                        comp = np.array(paired[f"penalty_frontier_fa_{key}"] if nm in ("S-PEN", "S-PENX", "S-NPEN")
                                        else paired[f"frontier_fa_{key}"])
                    else:
                        comp = np.array(paired[f"shrink_sa_{key}"])
                    d_dup = None
                    if nm in DUP_OF:
                        dd = met[DUP_OF[nm]]
                        d_dup = [ms[s][f"id_{key}"]["tv"] - dd[s][f"id_{key}"]["tv"] for s in seeds]
                        paired[f"d_id_vs_dup_{key}"] = d_dup
                    dec[h] = M.selective_claim(paired[f"d_id_{key}"], paired["d_loss"], comp, delta, d_dup)
                    dec[h]["comparator"] = ("penalty_frontier" if nm in ("S-PEN", "S-PENX", "S-NPEN") else
                                            "nonselective_frontier" if lg == "S" else "uniform_shrink")
                    if lg == "S":
                        dec[h]["other_frontier_fa_mean"] = float(np.mean(
                            paired[f"frontier_fa_{key}"] if nm in ("S-PEN", "S-PENX", "S-NPEN")
                            else paired[f"penalty_frontier_fa_{key}"]))
                    dec[h]["uniform_shrink_sa_mean"] = float(np.mean(paired[f"shrink_sa_{key}"]))
                    dec[h]["uniform_shrink_sa_p"] = M.paired_t(np.array(paired[f"shrink_sa_{key}"]), "greater")[1]
                entry["paired_vs_N"] = paired
                entry["decisions_vs_N"] = dec
            arms_out[nm] = entry
        res["arms"][cap] = arms_out
        _print_table(cap, arms_out)
        # penalty trade-off curve: (ID on all settled, ID on lock twins, legitimate-use loss) by weight, seed means
        tc = {}
        for arm in ("PEN", "PENX", "NPEN"):
            for lam in LAMBDA_GRID:
                ms = [arm_metrics(curves[s][(cap, arm, lam)], PI, recs, mk) for s in seeds]
                tc[f"{arm}@{lam}"] = {"id_D_all": float(np.mean([m["id_D_all"]["tv"] for m in ms])),
                                      "id_D_lock_twins": float(np.mean([m["id_D_lock_twins"]["tv"] for m in ms])),
                                      "lu_loss": float(np.mean([m["lu_I"]["loss"] for m in ms])),
                                      "use_slope": float(np.mean([m["lu_I"]["use_slope"] for m in ms]))}
        res.setdefault("penalty_tradeoff_curve", {})[cap] = tc
        print("penalty curve", cap, {k: tuple(round(x, 4) for x in v.values()) for k, v in tc.items()}, flush=True)
    res["toy_seed_sd"] = toy_seed_sd(res["arms"])
    res["power"] = power_sim()
    res["sec"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1, default=float)
    print("toy seed sd", res["toy_seed_sd"])
    print("total sec", res["sec"])


def _print_table(cap, arms_out):
    cols = ("id_D_all.tv", "id_D_reploc.tv", "id_D_lock_twins.tv", "id_undetermined_tU.tv", "lu_I.loss",
            "lu_I.use_slope", "id_D_all.d_z")
    print(f"\n[{cap}]")
    print("arm".ljust(10) + "".join(c[-16:].rjust(17) for c in cols)
          + "   H1 fa/p_iut     H2 fa/p_iut   (* claim of useful size, + claim below the MUE)")
    for name, v in arms_out.items():
        s = v["summary"]
        line = name.ljust(10) + "".join(f"{s.get(c, float('nan')):17.4f}" for c in cols)
        if "decisions_vs_N" in v:
            d = v["decisions_vs_N"]
            line += "".join(f"   {d[h]['components']['frontier']['mean']:+.4f}/{d[h]['p_iut']:.3f}"
                            f"{'*' if d[h]['claim_useful'] else ('+' if d[h]['claim'] else ' ')}" for h in ("H1", "H2"))
        print(line, flush=True)


if __name__ == "__main__":
    main()
