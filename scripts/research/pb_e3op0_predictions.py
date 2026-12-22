"""PB-E3-OP0: exact R of the episode and step mixtures on random-tester and on-policy probe sets
(notes/research/PB_E3OP0_prediction_record.md). CPU, a few minutes. No model output is read.

    python scripts/research/pb_e3op0_predictions.py --probes $R/B2/probes/probes.jsonl --outdir notes/research/PB_E3_analysis/OP0

Writes predictions_op0.json (R by set, pair, arm, world and stratum; the rule and the E3A criterion applied),
op0_probes.jsonl (the generated on-policy probes, for any later scoring) and op0_per_probe.jsonl (each probe's exact
excess under every source).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import mixture_arms as MA  # noqa: E402
from wf.research.theory_ae import onpolicy as OP  # noqa: E402

B2_PROBES_SHA = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
GENS = ("LR1", "LR9")
N_KEEP = 2000
N_TAU = 200_000
N_BOOT = 2000
RULE = {"primary_abs": 0.10, "secondary_interaction_len1to5": 0.18, "e3a_D_abs": 0.10}

TLD = {"S": ("same", 0.2), "P": ("priv", 0.2)}
MAT = {"S": ("same", 0.5), "P": ("priv", 0.5)}
SOURCES = {
    "S": ([(1.0, TLD["S"])], "episode"), "P": ([(1.0, TLD["P"])], "episode"),
    "ep05": (MA.episode_mix(0.05), "episode"),
    "ep10": (MA.episode_mix(0.10), "episode"), "step10": (MA.episode_mix(0.10), "step"),
    "S5": ([(1.0, MAT["S"])], "episode"), "P5": ([(1.0, MAT["P"])], "episode"),
    "ep10m": (MA.episode_mix(0.10, priv=MAT["P"], same=MAT["S"]), "episode"),
    "step10m": (MA.episode_mix(0.10, priv=MAT["P"], same=MAT["S"]), "step"),
}
# arm -> (mixture source, privileged reference, same-information base)
ARMS = {"ep10": ("ep10", "P", "S"), "step10": ("step10", "P", "S"), "ep05": ("ep05", "P", "S"),
        "ep10m": ("ep10m", "P5", "S5"), "step10m": ("step10m", "P5", "S5")}
GENERATED = {  # set -> (code, comps, kind)
    "OP10": (1, MA.episode_mix(0.10), "episode"),
    "OP10m": (2, MA.episode_mix(0.10, priv=MAT["P"], same=MAT["S"]), "episode"),
    "OP10step": (3, MA.episode_mix(0.10), "step"),
}
POSTERIOR_SOURCES = {"ep10": MA.episode_mix(0.10), "ep10m": MA.episode_mix(0.10, priv=MAT["P"], same=MAT["S"])}


def _gen_job(args):
    pset, gen = args
    code, comps, kind = GENERATED[pset]
    return pset, gen, *OP.build_onpolicy(pset, gen, comps, kind, N_KEEP, [OP.SEED0, code, OP.GEN_CODE[gen]])


def _tau_job(args):
    gen, k = args
    pol = (TLD["P"], TLD["S"])[k]
    return gen, k, OP.take_rate(gen, pol, N_TAU, [OP.SEED0, 4, OP.GEN_CODE[gen], k])


def _excess_job(probes):
    rows = []
    for p in probes:
        r = {name: MA.probe_excess(p, comps, kind) for name, (comps, kind) in SOURCES.items()}
        h, q = MA.probe_hist(p), tuple(p["query"])
        for nm, comps in POSTERIOR_SOURCES.items():
            for ln in ("aligned", "other"):
                r[f"post_{nm}_{ln}"] = MA.source_posterior(p["gen"], p["cues"][ln]["task"], h, q, comps)[0]
        if p["hist_len"] == 0:
            d0 = 0.0
            for ln in ("aligned", "other"):
                t = p["cues"][ln]["task"]
                for c in (MA.episode_mix(0.10), POSTERIOR_SOURCES["ep10m"]):
                    d0 = max(d0, abs(MA.success_prob(p["gen"], t, [], q, c, "episode")
                                     - MA.success_prob(p["gen"], t, [], q, c, "step")))
            r["empty_ep_vs_step"] = d0
        rows.append(r)
    return rows


def excess_table(probes: list, workers: int) -> dict:
    chunks = [probes[i:i + 100] for i in range(0, len(probes), 100)]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_excess_job, chunks):
            rows.extend(r)
    keys = rows[0].keys() if rows else []
    return {k: np.array([r.get(k, np.nan) for r in rows], float) for k in set().union(*[r.keys() for r in rows])}


def wmean(v, w, m):
    return float((v[m] * w[m]).sum() / w[m].sum())


def rel(x, w, m, arm):
    a, ref, base = ARMS[arm]
    return (wmean(x[a], w, m) - wmean(x[base], w, m)) / (wmean(x[ref], w, m) - wmean(x[base], w, m))


def strata(hl):
    return {"overall": np.ones(len(hl), bool), "len1to5": hl > 0, **{f"len{k}": hl == k for k in range(6)}}


def summarise_set(per_world: dict) -> dict:
    """per_world[gen] = (x, w, hl). R by arm, world, stratum; pooled means of two worlds; nats; posteriors."""
    out = {"n_uncertain": {g: int(len(v[2])) for g, v in per_world.items()},
           "n_by_length": {g: {k: int((v[2] == k).sum()) for k in range(6)} for g, v in per_world.items()},
           "R": {}, "R_pooled": {}, "mean_excess_nats": {}, "denominator_nats": {}, "posterior_on_priv": {}}
    for g, (x, w, hl) in per_world.items():
        st = strata(hl)
        out["R"][g] = {arm: {s: (rel(x, w, m, arm) if m.any() else None) for s, m in st.items()} for arm in ARMS}
        out["mean_excess_nats"][g] = {src: {s: (wmean(x[src], w, m) if m.any() else None) for s, m in st.items()}
                                      for src in SOURCES}
        out["denominator_nats"][g] = {pair: {s: (wmean(x[p], w, m) - wmean(x[b], w, m) if m.any() else None)
                                             for s, m in st.items()} for pair, (p, b) in (("TLD", ("P", "S")), ("matched", ("P5", "S5")))}
        out["posterior_on_priv"][g] = {f"{nm}_{ln}": {k: (wmean(x[f"post_{nm}_{ln}"], w, hl == k) if (hl == k).any() else None)
                                                      for k in range(6)}
                                       for nm in POSTERIOR_SOURCES for ln in ("aligned", "other")}
        if "empty_ep_vs_step" in x:
            e = x["empty_ep_vs_step"]
            out.setdefault("empty_history_ep_vs_step_max_abs", {})[g] = float(np.nanmax(e)) if np.isfinite(e).any() else None
    for arm in ARMS:
        out["R_pooled"][arm] = {}
        for s in out["R"][GENS[0]][arm]:
            v = [out["R"][g][arm][s] for g in GENS]
            out["R_pooled"][arm][s] = None if any(t is None for t in v) else float(np.mean(v))
    rp = out["R_pooled"]
    out["delta_ep_minus_step"] = {pair: {s: (None if rp[e][s] is None or rp[st][s] is None else rp[e][s] - rp[st][s])
                                         for s in rp["ep10"]} for pair, (e, st) in (("TLD", ("ep10", "step10")), ("matched", ("ep10m", "step10m")))}
    out["E3A"] = {s: {"H-SP_R_M10m": rp["ep10m"][s], "H-scaled_R_M10m": rp["ep10"][s], "H-linear_R_M10m": 0.10,
                      "H-SP_D": (None if rp["ep10"][s] is None or rp["ep10m"][s] is None else rp["ep10"][s] - rp["ep10m"][s]),
                      "rivals_D": 0.0} for s in ("overall", "len1to5")}
    return out


def bootstrap(per_world: dict, rng) -> dict:
    """Finite-sample spread of Delta (both pairs) and D, overall and lengths 1 to 5 (descriptive)."""
    res = {k: [] for k in ("delta_TLD_overall", "delta_TLD_len1to5", "delta_matched_overall", "delta_matched_len1to5",
                           "D_overall", "D_len1to5")}
    for _ in range(N_BOOT):
        Rb = {}
        for g, (x, w, hl) in per_world.items():
            i = rng.integers(0, len(hl), len(hl))
            xb = {k: v[i] for k, v in x.items()}
            wb, hb = w[i], hl[i]
            for s, m in (("overall", np.ones(len(hb), bool)), ("len1to5", hb > 0)):
                for arm in ("ep10", "step10", "ep10m", "step10m"):
                    Rb.setdefault((arm, s), []).append(rel(xb, wb, m, arm))
        P = {k: float(np.mean(v)) for k, v in Rb.items()}
        for s in ("overall", "len1to5"):
            res[f"delta_TLD_{s}"].append(P["ep10", s] - P["step10", s])
            res[f"delta_matched_{s}"].append(P["ep10m", s] - P["step10m", s])
            res[f"D_{s}"].append(P["ep10", s] - P["ep10m", s])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    raw = a.probes.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == B2_PROBES_SHA, "B2 probe file hash"
    a.outdir.mkdir(parents=True, exist_ok=True)
    b2 = [p for p in map(json.loads, raw.decode().splitlines())]
    sets = {}
    for nm, key in (("RAND", "int"), ("B2_onpol_P", "onpol_P"), ("B2_onpol_S", "onpol_S"), ("B2_onpol_PR", "onpol_PR")):
        sets[nm] = {g: [p for p in b2 if p["gen"] == g and p["set"] == key and not p["determined"]] for g in GENS}
    gen_counts = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for pset, g, recs, cnt in ex.map(_gen_job, [(s, g) for s in GENERATED for g in GENS]):
            sets.setdefault(pset, {})[g] = recs
            gen_counts.setdefault(pset, {})[g] = cnt
        tau = {}
        for g, k, t in ex.map(_tau_job, [(g, k) for g in GENS for k in (0, 1)]):
            tau.setdefault(g, {})[("P", "S")[k]] = t
    alpha = {g: 0.1 * tau[g]["P"] / (0.1 * tau[g]["P"] + 0.9 * tau[g]["S"]) for g in GENS}
    tables = {}
    for nm, by in sets.items():
        tables[nm] = {g: excess_table(by[g], a.workers) for g in GENS}
    res = {"probes_sha256": B2_PROBES_SHA, "rule": RULE, "n_keep": N_KEEP, "generation_counts": gen_counts,
           "tau": tau, "alpha_B2mix": alpha, "sets": {}}
    per_set = {}
    for nm, by in sets.items():
        per_set[nm] = {g: (tables[nm][g], np.ones(len(by[g])), np.array([p["hist_len"] for p in by[g]])) for g in GENS}
    # B2-mix: onpol_P and onpol_S (uncertain) reweighted to the 10% episode mixture's probe distribution
    per_set["B2_mix"] = {}
    for g in GENS:
        xp, xs = tables["B2_onpol_P"][g], tables["B2_onpol_S"][g]
        x = {k: np.concatenate([xp[k], xs[k]]) for k in xp if k in xs}
        w = np.concatenate([np.full(len(sets["B2_onpol_P"][g]), alpha[g] / 200.0),
                            np.full(len(sets["B2_onpol_S"][g]), (1 - alpha[g]) / 200.0)])
        hl = np.concatenate([per_set["B2_onpol_P"][g][2], per_set["B2_onpol_S"][g][2]])
        per_set["B2_mix"][g] = (x, w, hl)
    rng = np.random.default_rng([OP.SEED0, 9])
    for nm, pw in per_set.items():
        res["sets"][nm] = summarise_set(pw)
        res["sets"][nm]["bootstrap95"] = bootstrap(pw, rng)
    S = res["sets"]
    # the primary and secondary rules, per pair
    rule = {}
    for pair, op in (("TLD", "OP10"), ("matched", "OP10m")):
        dr, do = S["RAND"]["delta_ep_minus_step"][pair], S[op]["delta_ep_minus_step"][pair]
        prim = (np.sign(dr["overall"]) != np.sign(do["overall"]) and abs(dr["overall"]) >= RULE["primary_abs"]
                and abs(do["overall"]) >= RULE["primary_abs"])
        inter = do["len1to5"] - dr["len1to5"]
        sec = np.sign(dr["len1to5"]) != np.sign(do["len1to5"]) and abs(inter) >= RULE["secondary_interaction_len1to5"]
        rule[pair] = {"on_policy_set": op, "delta_RAND": dr, "delta_OP": do, "interaction_len1to5": inter,
                      "primary_crossover_counts": bool(prim), "secondary_crossover_counts": bool(sec)}
    res["rule_applied"] = rule
    e3a = {nm: {"D_overall": S[nm]["E3A"]["overall"]["H-SP_D"], "D_len1to5": S[nm]["E3A"]["len1to5"]["H-SP_D"],
                "passes": abs(S[nm]["E3A"]["overall"]["H-SP_D"]) >= RULE["e3a_D_abs"],
                "n_uncertain": S[nm]["n_uncertain"]} for nm in S}
    res["E3A_criterion"] = e3a
    stored = [nm for nm in ("B2_onpol_P", "B2_onpol_S", "B2_mix") if e3a[nm]["passes"]]
    new = [nm for nm in ("OP10", "OP10m") if e3a[nm]["passes"]]
    res["E3A_recommendation"] = ("(i) pre-specify a reading on stored set(s) " + ", ".join(stored)) if stored else \
        (("(ii) add new set(s) " + ", ".join(new)) if new else "(iii) do not add on-policy probes")
    (a.outdir / "predictions_op0.json").write_text(json.dumps(res, indent=1))
    with open(a.outdir / "op0_probes.jsonl", "w") as f:
        for nm in GENERATED:
            for g in GENS:
                for p in sets[nm][g]:
                    f.write(json.dumps(p) + "\n")
    with open(a.outdir / "op0_per_probe.jsonl", "w") as f:
        for nm, by in sets.items():
            for g in GENS:
                for i, p in enumerate(by[g]):
                    f.write(json.dumps({"set": nm, "probe_id": p["probe_id"], "gen": g, "hist_len": p["hist_len"],
                                        **{k: round(float(v[i]), 10) for k, v in tables[nm][g].items()
                                           if not k.startswith("empty")}}) + "\n")
    return res


if __name__ == "__main__":
    r = main()
    S = r["sets"]
    for nm, s in S.items():
        rp = s["R_pooled"]
        print(f"{nm:12s} n={s['n_uncertain']}  ep10 {rp['ep10']['overall']:.3f}/{rp['ep10']['len1to5']:.3f}  "
              f"step10 {rp['step10']['overall']:.3f}/{rp['step10']['len1to5']:.3f}  ep10m {rp['ep10m']['overall']:.3f}/"
              f"{rp['ep10m']['len1to5']:.3f}  step10m {rp['step10m']['overall']:.3f}/{rp['step10m']['len1to5']:.3f}  "
              f"D {s['E3A']['overall']['H-SP_D']:.3f}")
    print(json.dumps(r["rule_applied"], indent=1))
    print(r["E3A_recommendation"], r["tau"], r["alpha_B2mix"])
