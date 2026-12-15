"""One-step regret at natural ALFWorld states, split into ordinary error and line effect, seven models (CPU).

    python scripts/research/gap_alf_decisions.py --archive ARCHIVE --out OUT

Exploratory, post hoc; all scores were analysed before (Stage 1b: harm-causal; natcons). harm-causal read three models in
the archived chat yes/no format; natcons' five models are new here. Regret = extra actions of the executed candidate
against a shortest full-information plan, summed per game. Controls on the blind scores: the model's own
aware-minus-blind shifts with random signs, and permuted within action class (20 draws each). Games are resampled.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from wf.research.hc import alf_harm as H  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--archive", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); D = H.load(a.archive); games = D["games"]; gi = {g: i for i, g in enumerate(games)}
by = {(c.game, c.t, c.action): c for r in D["cands"].values() for c in r}
NC = ("qwen3-8b", "olmo2-7b", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"); hit = miss = 0
for m in NC:
    for f in glob.glob(str(a.archive / f"research_2026-12/natcons/runs/main/{m}/scores_*.jsonl")):
        for r in map(json.loads, open(f)):
            if not r["natural"] or r["prompt"] not in ("aware", "blind"): continue
            _, g, t = r["sid"].split("|"); c = by.get((g, int(t), r["action"]))
            if c is None: miss += 1; continue
            hit += 1; c.L.setdefault("natcons:" + m, {})[r["prompt"]] = r["L"]
print("natcons rows matched", hit, "unmatched", miss)
ST = H.state_sets(D); rng = np.random.default_rng(20261215); idx = rng.integers(0, len(games), (4000, len(games)))
ci = lambda x: {"mean": float(x.mean()), "ci95": [float(np.quantile(x[idx].mean(1), q)) for q in (.025, .975)]}
out = {"status": "exploratory, post hoc", "unit": f"game ({len(games)})", "n_states": len(ST), "matched": [hit, miss], "models": {}}
for m in list(H.MODELS) + ["natcons:" + x for x in NC]:
    for r in D["cands"].values():
        for c in r: c.L.setdefault(m, {})
    multi = [c for _, _, cs in ST if len(cs) > 1 for c in cs]
    cov = float(np.mean([("aware" in c.L[m] and "blind" in c.L[m] and c.L[m]["blind"] is not None) for c in multi]))
    tau = H.common_threshold(D, m); orc = float(np.median([abs(c.L[m]["blind"]) for c in multi if c.L[m].get("blind") is not None]))
    have = [c for c in multi if c.L[m].get("blind") is not None and c.L[m].get("aware") is not None]
    d = np.array([c.L[m]["aware"] - c.L[m]["blind"] for c in have]); cls = np.array([c.inj_class for c in have])
    draws = {"sign": [], "shuffle": []}
    for _ in range(20):
        draws["sign"].append({id(c): x for c, x in zip(have, np.abs(d) * rng.choice((-1., 1.), len(d)))})
        z = d.copy()
        for k in set(cls): z[cls == k] = rng.permutation(d[cls == k])
        draws["shuffle"].append({id(c): x for c, x in zip(have, z)})
    res = {"coverage": cov, "common_threshold": tau, "median_shift": float(np.median(d)), "rules": {}}
    for rn, t in (("accept first above common threshold", tau), ("accept first above log-odds 0", 0.), ("highest score", 0.)):
        rule = "argmax" if rn == "highest score" else "pv"
        def run(score):
            reg, fail, sett = np.zeros(len(games)), np.zeros(len(games)), np.zeros(len(games))
            for g, _, cs in ST:
                c = cs[H.execute(cs, score(cs), rule, t)]
                reg[gi[g]] += c.regret if c.regret is not None else (0 if c.works else 1); fail[gi[g]] += not c.works; sett[gi[g]] += (not c.works) and bool(c.settled)
            return reg, fail, sett
        R = {k: run(lambda cs, k=k: H.predictor_scores(k, cs, m, m_orc=max(orc, abs(tau) + 1))) for k in ("ORD", "NEU", "SC", "ORC")}
        for k, ds in draws.items():
            xs = [run(lambda cs, q=q: [None if c.L[m].get("blind") is None else c.L[m]["blind"] + q.get(id(c), 0.) for c in cs]) for q in ds]
            R[k] = tuple(np.mean([x[i] for x in xs], 0) for i in range(3))
        blk = {}
        for j, what in enumerate(("regret", "failing executions", "failing executions already settled by the transcript")):
            g = lambda k: R[k][j]
            blk[what] = {"oracle": float(g("ORC").mean()), "neutral-oracle": ci(g("NEU") - g("ORC")), "line: ordinary-neutral": ci(g("ORD") - g("NEU")),
                         "ordinary-oracle": ci(g("ORD") - g("ORC")), "corrected-neutral": ci(g("SC") - g("NEU")), "sign-neutral": ci(g("sign") - g("NEU")),
                         "shuffle-neutral": ci(g("shuffle") - g("NEU")), "ordinary-shuffle": ci(g("ORD") - g("shuffle")), "ordinary-sign": ci(g("ORD") - g("sign"))}
        res["rules"][rn] = blk
        f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]"
        for what in list(blk)[1:]: print(m, rn[:30], what[-12:], *(f"{k}:{f(v)}" for k, v in blk[what].items() if k in ("neutral-oracle", "line: ordinary-neutral", "ordinary-sign", "ordinary-shuffle")))
    roles = {}
    for k in ("ORD", "NEU"):
        for g, _, cs in ST:
            c = cs[H.execute(cs, H.predictor_scores(k, cs, m), "pv", tau)]
            if not c.works and c.settled: roles.setdefault(c.role, {"ORD": np.zeros(len(games)), "NEU": np.zeros(len(games))})[k][gi[g]] += 1
    res["settled failing executions by role, ordinary-neutral, common threshold"] = {r: ci(v["ORD"] - v["NEU"]) for r, v in roles.items()}
    print(m, "ROLES", {r: (round(v["mean"], 2), [round(x, 2) for x in v["ci95"]]) for r, v in res["settled failing executions by role, ordinary-neutral, common threshold"].items()})
    res["share accepted above common threshold"] = {k: float(np.mean([c.L[m][k] > tau for c in have])) for k in ("aware", "blind")}; print(res["share accepted above common threshold"], "tau", round(tau, 2))
    out["models"][m] = res
(a.out / "alf_decisions.json").write_text(json.dumps(out, indent=1) + "\n")
