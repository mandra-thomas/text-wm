"""EXPLORATORY. Why good single predictions gave poor plans: Qwen3-8B (or any model) at CL2's gate. Goal-free prompts only.
Reads the archived gate scores; changes no gate and scores no evaluation episode. Judge states (120) carry every regret; the maps
come from the other 120, as in the gate. Regret is in return units, 'share' = part of the history-blind planner's regret removed."""
import json, sys
from pathlib import Path
import numpy as np
from wf.research.cl2 import arms as A, config as K, gate as G, outcomes as OC, planner as PL, run as R, world as WO
from wf.research.cl.run import read_jsonl

ROOT, MODEL, OUT = Path(sys.argv[1]) / "CL2/runs/r1", sys.argv[2], Path(sys.argv[3])
GP = WO.presence(K.GEN, "goal")
units = R.units_of("gate")
recs = {r["uid"]: r for r in read_jsonl(ROOT / "gate" / MODEL / "scores.jsonl")}
frozen = json.loads((ROOT / "gates" / f"{MODEL}.json").read_text())
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))  # noqa: E731
S = WO.KIND_SLICE
rng = np.random.default_rng(20261215)


def classes(st):
    """(E,18) class of each question: why its exact value is what it is."""
    tot = st.s.sum(1, keepdims=True)
    c = np.empty((len(st.t), 18), object)
    seen, elsewhere = st.s > 0, (tot - st.s) > 0
    base = np.where(seen, "seen here", np.where(elsewhere, "seen elsewhere", np.where(st.n > 0, "looked, not seen", "not looked")))
    known = np.where((st.lock == WO.UNLOCKED) & (base != "seen elsewhere"), " + unlocked", "")      # exact value differs, so a separate class
    c[:, :6] = np.where(st.failed, "take failed before", np.where(st.lock == WO.LOCKED, "known locked", np.char.add(base.astype(str), known.astype(str))))
    c[:, 6:12] = base
    c[:, 12:] = np.where(st.lock == WO.LOCKED, "known locked", np.where(st.lock == WO.UNLOCKED, "known unlocked", np.where(st.failed, "take failed before", "unknown")))
    return c


def regret(P, st, Q, depth=None):
    a = PL.decide(P, st.t, st.k, K.C_FAIL, K.C_INFO, PL.DEPTH if depth is None else depth)
    return Q.max(1) - Q[np.arange(len(a)), a], a


res, resid_bank = {"model": MODEL, "families": {}}, {}
for comp, fams in K.COMPONENTS.items():
    us = [u for u in units if u.comp == comp]
    fit = np.array([R.is_fit(u.i) for u in us])
    maps = frozen["components"][comp]["maps"]
    for f in fams:
        st = R.gate_state([u.spec for u in us], comp == "two")
        L = np.array([R.handover_scores(recs[u.uid], u, f, "neutral")[0] for u in us], float)
        ex, P = WO.exact_preds(st, GP), A.sigmoid(A.calibrate(L, maps))
        Q = WO.Optimal(GP, K.C_FAIL, K.C_INFO).q(st)
        j = ~fit
        sj, Qj, Pj, ej, cl = st.take(j), Q[j], P[j], ex[j], classes(st)
        rb = regret(WO.exact_preds(G.blind_state(sj), GP), sj, Qj)[0].mean()
        sh = lambda M, d=None: {"regret": float((r := regret(M, sj, Qj, d)[0]).mean()), "share": float(1 - r.mean() / rb)}  # noqa: E731
        o = {"reproduces_gate": abs(sh(Pj)["share"] - frozen["components"][comp]["families"][f]["criteria"]["decision_share"]["value"]) < 1e-9,
             "history_blind_regret": float(rb), "model": sh(Pj), "exact": sh(ej)}

        def swap(*ks, src=ej):
            M = Pj.copy()
            for k in ks:
                M[:, slice(18, 19) if k == "final" else S[k]] = src[:, slice(18, 19) if k == "final" else S[k]]
            return M
        ks = ["take", "see", "lock"] + (["final"] if comp == "two" else [])
        o["one_kind_made_exact"] = {k: sh(swap(k)) for k in ks}
        o["only_this_kind_from_model"] = {k: sh(swap(*[x for x in ks if x != k])) for k in ks}
        o["takes_and_looks_made_exact"] = sh(swap("take", "see"))
        o["planner_depth"] = {d: {"model": sh(Pj, d), "exact": sh(ej, d)} for d in (0, 1, 2)}
        # observable repairs: rules the transcript states outright; no hidden information
        fx = Pj.copy(); fx[:, :6][WO.settled(sj)] = 0.0
        co = Pj.copy(); co[:, :6] *= np.minimum(1, 0.9 / np.maximum(co[:, :6].sum(1, keepdims=True), 1e-9))
        bo = fx.copy(); bo[:, :6] *= np.minimum(1, 0.9 / np.maximum(bo[:, :6].sum(1, keepdims=True), 1e-9))
        o["repairs"] = {"settled_takes_set_to_0": sh(fx), "takes_sum_at_most_0.9": sh(co), "both": sh(bo)}
        o["sum_of_takes"] = {"model_mean": float(Pj[:, :6].sum(1).mean()), "exact_mean": float(ej[:, :6].sum(1).mean())}
        if comp == "two":
            z = Pj.copy(); z[:, 18] = 0
            o["repairs"]["final_step_before_carrying_set_to_0"] = sh(z)
            o["final_step_before_carrying_mean_p"] = float(Pj[:, 18].mean())
        # errors in log-odds, split into what is common to a class of question and what is left
        n18 = slice(0, 18)
        err = lg(P[:, n18]) - lg(ex[:, n18])
        kinds = np.array(["take"] * 6 + ["see"] * 6 + ["lock"] * 6)[None].repeat(len(L), 0)
        key = kinds.astype(object) + "|" + cl
        sysm = np.zeros_like(err)
        tab = {}
        for c in sorted(set(key.ravel())):
            m = key == c
            sysm[m] = err[m & fit[:, None]].mean() if (m & fit[:, None]).any() else 0.0
            mj = m & j[:, None]
            if mj.any():
                tab[c] = {"n": int(mj.sum()), "exact_mean_p": float(ex[:, n18][mj].mean()), "model_mean_p": float(P[:, n18][mj].mean()),
                          "error_sd_nats": float(err[mj].std()), "mean_error_nats": float(err[mj].mean())}
            resid_bank.setdefault(f, {})[c] = (err[m].mean(), err[m] - err[m].mean())
        o["by_class"] = tab
        add = lambda E: np.concatenate([A.sigmoid(lg(ej[:, n18]) + E[j]), Pj[:, 18:]], 1)  # noqa: E731
        o["error_split"] = {"systematic_part_only": sh(add(sysm)), "individual_part_only": sh(add(err - sysm)), "all": sh(add(err)),
                            "share_of_squared_error_systematic": float((sysm[j] ** 2).sum() / (err[j] ** 2).sum())}
        sk = []
        for _ in range(200):      # the same individual errors, dealt at random to other questions of the same class
            E = err - sysm
            for c in set(key.ravel()):
                m = np.where(key == c); E[m] = E[m][rng.permutation(len(m[0]))]
            sk.append(sh(add(E + sysm))["regret"])
        o["error_split"]["individual_part_shuffled_within_class"] = {"regret": float(np.mean(sk)), "share": float(1 - np.mean(sk) / rb)}
        o["dose"] = {str(l): {"regret": sh(add(l * err))["regret"], "mean_abs_prob_error": float(np.abs(add(l * err)[:, n18] - ej[:, n18]).mean())}
                     for l in (0, .1, .25, .5, .75, 1)}
        r, a = regret(Pj, sj, Qj); _, ax = regret(ej, sj, Qj)
        ka, kx = np.array([WO.kind(x) for x in a]), np.array([WO.kind(x) for x in Q[j].argmax(1)])
        o["actions"] = {"model": {k: int((ka == k).sum()) for k in sorted(set(ka))}, "optimal": {k: int((kx == k).sum()) for k in sorted(set(kx))},
                        "regret_by_optimal_to_chosen": {f"{x}->{y}": [int(m.sum()), float(r[m].sum() / r.sum())] for x in sorted(set(kx)) for y in sorted(set(ka)) if (m := (kx == x) & (ka == y)).any()}}
        seen = sj.s.sum(1) > 0
        bs = regret(WO.exact_preds(G.blind_state(sj), GP), sj, Qj)[0]
        o["by_history"] = {n: {"n": int(m.sum()), "regret": float(r[m].mean()), "history_blind": float(bs[m].mean())} for n, m in (("goal object seen", seen), ("not seen", ~seen))}
        b = [float(1 - r[i].mean() / bs[i].mean()) for i in (rng.integers(0, len(r), len(r)) for _ in range(5000))]
        o["by_steps_left"] = {int(t): {"n": int((sj.t == t).sum()), "regret": float(r[sj.t == t].mean()), "history_blind": float(bs[sj.t == t].mean())} for t in sorted(set(sj.t))}
        o["share_ci95"] = [float(x) for x in np.percentile(b, [2.5, 97.5])]
        res["families"][f] = o

# simulated closed loop: exact predictions plus errors like those seen at the gate, on NEW layouts (not CL2's evaluation seeds)
specs = WO.make_specs(K.env(), 99120701, 600)
opt = WO.Optimal(GP, K.C_FAIL, K.C_INFO)
bank = resid_bank["house"]


def sim(mode, scale=1.0, parts="both"):
    g = np.random.default_rng(5)
    U, fresh = g.random((len(specs), 18)), {}

    def f(st, ix, step):
        u = U[ix] if mode == "persistent" else fresh.setdefault(step, g.random((len(specs), 18)))[ix]
        x, c = lg(WO.exact_preds(st, GP)), classes(st)
        kd = np.array(["take"] * 6 + ["see"] * 6 + ["lock"] * 6)
        for q in range(18):
            for k in set(c[:, q]):
                m = c[:, q] == k
                mu, r = bank.get(f"{kd[q]}|{k}", (0.0, np.zeros(1)))
                e = (mu if parts != "individual" else 0) + (np.quantile(r, u[m, q]) if parts != "systematic" else 0)
                x[m, q] += scale * e
        return x
    return OC.play(specs, f, opt)


runs = {"exact": sim("persistent", 0.0), **{f"{m}|{p}": sim(m, 1.0, p) for m in ("persistent", "fresh") for p in ("both", "systematic", "individual")},
        "persistent|both|quarter": sim("persistent", .25), "persistent|both|half": sim("persistent", .5)}
res["simulated_loop"] = {k: {n: float(np.mean(v[n])) for n in v if np.ndim(v[n]) == 1 and len(v[n]) == len(specs) and np.issubdtype(np.asarray(v[n]).dtype, np.number) or n in ("regret",)} for k, v in runs.items()}
OUT.write_text(json.dumps(res, indent=1, default=str) + "\n")
for f, o in res["families"].items():
    print("\n==", f); print(json.dumps({k: v for k, v in o.items() if k in ("error_split", "dose", "by_steps_left")}))
    for c, v in (o["by_class"].items() if f == "house" else ()): print(f"   {c:26s} n={v['n']:4d} exact {v['exact_mean_p']:.3f} model {v['model_mean_p']:.3f}  err {v['mean_error_nats']:+.2f} sd {v['error_sd_nats']:.2f}")
print("\nSIM"); [print(k, {a: round(b, 4) for a, b in v.items()}) for k, v in res["simulated_loop"].items()]
