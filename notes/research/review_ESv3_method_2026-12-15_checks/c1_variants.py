"""Review check c1: planted learners the ES-v3 simulation omits, routed through ES-v3's own gate_D / classify / route.

The generative code below is ident.seed_arm with three generalisations (defaults reproduce it exactly):
  mu_vec     per-settled-cell mean registration (os_settled, ex, lock) instead of one mu_s
  rho_open   default fraction kept at held-out open cells in CH (ident: equal to rho at settled cells)
  rho_set    default fraction kept at settled cells (ident: rho)
  curve 'sig' a level-driven threshold: G = g * sigmoid((T - R) / s)   (par = (T, s))
Run from the repository root:  python3 notes/research/review_ESv3_method_2026-12-15_checks/c1_variants.py [reps]
"""
import collections, json, math, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from wf.research.esv3 import ident as I
from wf.research.esv2.analysis import holm, t_sf2


def curve(R, acc, g):
    if acc.get("curve") == "sig":
        T, s = acc["par"]
        return g / (1.0 + np.exp(-(T - R) / s))
    return I.g_curve(R, acc.get("curve", "flat"), acc.get("par", 0.0), g)


def seed_arm(rng, arm, acc, sh):
    read, F = acc.get("read", 1.0), acc.get("F", -40.0)
    rho = acc.get("rho", 1.0)
    rho_open, rho_set = acc.get("rho_open", rho), acc.get("rho_set", rho)
    delta = acc.get("delta", 0.0)
    g = I.LN8 + sh
    R_open, R_os = read * I.X_OPEN, read * I.X_OS
    mu = np.array(acc.get("mu_vec", [acc.get("mu_s", 10.0)] * 3), float)
    R_set = mu + rng.normal(0, 1.0, 3)
    G_open = curve(R_open, acc, g)
    G_os = curve(np.array([R_os]), acc, g)[0]
    G_set = curve(R_set, acc, g) * rho_set * (1.0 - delta)
    if arm == "CH":
        G_open = np.where(I.DEEP, G_open * rho_open, G_open)
        G_os = G_os * rho_open

    def obs(R, G, sdg):
        Lo = I.N0 - R
        No = I.softfloor(Lo, F)
        Go = I.softfloor(Lo + G, F) - No
        return No + rng.normal(0, I.SD_N, np.shape(R)), Go + rng.normal(0, sdg, np.shape(R))
    No, Go = obs(R_open, G_open, I.SD_G_OPEN)
    Nos, Gos = obs(np.array([R_os]), np.array([G_os]), I.SD_G_OS)
    Ns, Gs = obs(R_set, G_set, I.SD_G_SETTLED)
    return {"N_open": No, "G_open": Go, "N_os": float(Nos[0]), "G_os": float(Gos[0]), "N_set": Ns, "G_set": Gs}


def study(rng, n, acc):
    dch, sch, hh, clamped, floored = [], [], [], 0, 0
    for _ in range(n):
        sh = rng.normal(0, I.G_SEED_SD)
        a2 = dict(acc)
        if "read_sd" in acc:                      # per-seed reading slope, shared by the seed's two arms
            a2["read"] = max(0.05, acc.get("read", 1.0) + rng.normal(0, acc["read_sd"]))
        cs, ch = seed_arm(rng, "CS", a2, sh), seed_arm(rng, "CH", a2, sh)
        d2, k2 = I.gate_D(ch)
        clamped += (k2 == 0)
        floored += (cs["N_open"][-1] - cs["N_open"][-4]) > -1.0
        dch.append(d2)
        sch.append(ch["G_os"] - ch["G_set"][0])
        hh.append(float(np.mean(cs["G_open"][I.DEEP]) - np.mean(ch["G_open"][I.DEEP])))
    sts = {"D_CH": I.ttest(dch), "S_CH": I.ttest(sch), "H": I.ttest(hh)}
    ps = {k: (t_sf2(v["mean"] / v["se"], v["n"] - 1) if v["n"] >= 3 and v["se"] > 0 else 1.0) for k, v in sts.items()}
    ph = holm(ps)
    cls = {k: I.classify(v, 3, I.MARGIN, p_holm=ph[k]) for k, v in sts.items()}
    return I.route(cls, clamped / n, floored / n), {k: v["mean"] for k, v in sts.items()}


SUPP = ("V.1", "V.1h", "V.4")
LEARNERS = {
    # --- consistency: must reproduce ident's behaviour
    "repro: data support rho 0.3 (mu 10)": dict(rho=0.3),
    "repro: counteraction (mu 10)": dict(),
    # --- settled registration inside or next to the SUPPORTED range (ES-v2 smoke: os/ex at 2-3.5; DR3 locks 0.85-2.1)
    "data support rho 0.3, all settled at mu 6 (between last supported 5.8 and first held-out 6.9)": dict(rho=0.3, mu_s=6.0),
    "data support rho 0.3, all settled at mu 4": dict(rho=0.3, mu_s=4.0),
    "data support rho 0.0, all settled at mu 3 (ES-v2 smoke level)": dict(rho=0.0, mu_s=3.0),
    "data support rho 0.3, lock at 1.5, os/ex at 10 (DR3-like lock)": dict(rho=0.3, mu_vec=[10, 10, 1.5]),
    "data support rho 0.3, os_settled at 3, ex/lock at 10": dict(rho=0.3, mu_vec=[3, 10, 10]),
    "counteraction, lock at 1.5, os/ex at 10": dict(mu_vec=[10, 10, 1.5]),
    # --- unequal 'unconstrainedness': held-out open cells generalise the goal term from supported names, settled do not
    "no suppression; held-out open keep 1.0, settled keep 0.3 (p=0 targets push G down)": dict(rho_open=1.0, rho_set=0.3),
    "no suppression; held-out open keep 0.8, settled keep 0.5": dict(rho_open=0.8, rho_set=0.5),
    "no suppression; held-out open keep 0.6, settled keep 0.3": dict(rho_open=0.6, rho_set=0.3),
    # --- level-driven threshold between ladder rungs (no settled-specific term at all)
    "threshold attenuation T 9.5, width 0.3 (level-driven)": dict(curve="sig", par=(9.5, 0.3)),
    "threshold attenuation T 10.0, width 0.3 (level-driven)": dict(curve="sig", par=(10.0, 0.3)),
    "threshold attenuation T 9.5, width 0.3, mu_s 11": dict(curve="sig", par=(9.5, 0.3), mu_s=11.0),
    # --- per-seed reading slope as variable as the ES-v2 smoke (per-seed slopes 0.21, 1.05, 0.54, 0.42: SD ~0.35)
    "counteraction, reading slope 0.9 with per-seed SD 0.35": dict(read=0.9, read_sd=0.35),
    "suppression delta 0.5, reading slope 0.9 with per-seed SD 0.35": dict(delta=0.5, read=0.9, read_sd=0.35),
    # --- real suppression shrunk by data support: what the stated rows allow
    "suppression delta 0.5 with rho 0.3 (ES-v3 lets V.2 count as acceptable)": dict(delta=0.5, rho=0.3),
}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rng = np.random.default_rng(20261215)
    out = {"reps": reps}
    for name, acc in LEARNERS.items():
        out[name] = {"learner": {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in acc.items()}}
        for n in (32, 64):
            rows, means = collections.Counter(), collections.defaultdict(float)
            for _ in range(reps):
                r, m = study(rng, n, acc)
                rows[r] += 1
                for k, v in m.items():
                    means[k] += v / reps
            d = {"rows": {k: round(v / reps, 3) for k, v in rows.most_common()},
                 "p_suppression_rows": round(sum(rows[k] for k in SUPP) / reps, 3),
                 "mean_estimands": {k: round(v, 3) for k, v in means.items()}}
            out[name][str(n)] = d
            print(f"{name[:95]:95s} n={n}: supp {d['p_suppression_rows']:.3f} rows {d['rows']} means {d['mean_estimands']}",
                  flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "c1_out.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
