"""LM stage B analysis (notes/research/LM_design.md, sections 5 to 9). CPU.

    python scripts/research/LM_analysis.py --lm LM_ROOT --archive RESEARCH_ROOT --commit RUN_COMMIT --out DIR

Every per-run quantity comes from stored probe scores and exact references. Reused 1.7B and OLMo runs are read from the
earlier studies' folders (DR3, TG, FAM, B7Bt) at the same arms and seeds. The unit of every interval is the training seed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scipy import stats  # noqa: E402

from wf.research.dr import family as DF  # noqa: E402
from wf.research.dr import metrics as M  # noqa: E402
from wf.research.tg import family as TF  # noqa: E402


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


D2 = _load("LMA_DR2", "DR2_analysis.py")

COUPLING = ("rm1", "r0", "rp1")
CORR = ("r0_LR9", "rp1_LR9", "rp1w_LR9")
PRIV = ("P", "PR", "PRm", "S")
GEN = {**{a: "LR1" for a in COUPLING + PRIV}, **{a: "LR9" for a in CORR}}
B2REF = {"P": "obs_P", "S": "obs_S", "PR": "int", "PRm": "int"}
EPS = 1e-6
MIN_SEEDS = 4
SIZES = ("qwen3-1.7b", "qwen3-8b", "qwen3-14b", "olmo2-7b")


def lg(p):
    return M.logit(min(max(p, EPS), 1 - EPS))


def kl(p, q):
    p, q = min(max(p, EPS), 1 - EPS), min(max(q, EPS), 1 - EPS)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def hist(r):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]


def data_ref(arm, r, role):
    """What a perfect learner of the arm's (weighted) training data predicts."""
    c = r["cues"][role]
    if arm in B2REF:
        return c["ref"][B2REF[arm]]
    if arm == "rm1":
        return DF.data_success_prob("rm1", c["task"], hist(r), tuple(r["query"]))
    return TF.data_success_prob(arm, c["task"], hist(r), tuple(r["query"]))


class Probes:
    """One probe file and world, with the references each arm needs (computed once)."""

    def __init__(self, path, gen):
        self.P = {k: r for k, r in M.load_probes(path, gen).items() if r["set"] in ("int", "bal", "twin")}
        self.U = M.unsettled_int(self.P)
        self.pairs = M.pairs_by_type(self.P)
        self.d = {p: lg(M.int_ref(self.P[p], "aligned")) - lg(M.int_ref(self.P[p], "other")) for p in self.U}
        self.ref: dict = {}

    def refs(self, arm):
        if arm not in self.ref:
            self.ref[arm] = {(p, c): data_ref(arm, self.P[p], c) for p in self.U for c in ("aligned", "other", "neutral")}
        return self.ref[arm]

    def exact_excess(self, arm):
        R = self.refs(arm)
        return float(np.mean([lg(R[p, "aligned"]) - lg(R[p, "other"]) - self.d[p] for p in self.U]))


def run_metrics(path: Path, pr: Probes, arm: str) -> dict:
    """Every per-run quantity of one score file (restricted to the probes it holds, so checkpoints work too)."""
    sc = {k: v for k, v in M.read_scores(path).items() if k[0] in pr.P}
    full = all((p, "neutral") in sc for p in pr.P)
    s = M.sigmoid
    L = lambda p, c: sc[(p, c)][0]                          # noqa: E731
    U = [p for p in pr.U if (p, "aligned") in sc]
    R = pr.refs(arm)
    g = {p: L(p, "aligned") - L(p, "other") for p in U}
    m = {"E": float(np.mean([g[p] - pr.d[p] for p in U])),
         "Ep": float(np.mean([s(L(p, "aligned")) - s(L(p, "other"))
                              - M.int_ref(pr.P[p], "aligned") + M.int_ref(pr.P[p], "other") for p in U]))}
    two = [(p, c) for p in U for c in ("aligned", "other")]
    for name, ref in (("int", lambda p, c: M.int_ref(pr.P[p], c)), ("data", lambda p, c: R[p, c])):
        m[f"KL_{name}"] = float(np.mean([kl(ref(p, c), s(L(p, c))) for p, c in two]))
        m[f"KL_{name}_neutral"] = float(np.mean([kl(ref(p, "neutral"), s(L(p, "neutral"))) for p in U]))
        m[f"brier_{name}"] = float(np.mean([(ref(p, c) - s(L(p, c))) ** 2 for p, c in two]))
    m["cal_aligned"] = float(np.mean([s(L(p, "aligned")) - M.int_ref(pr.P[p], "aligned") for p in U]))
    m["flip_unsettled"] = float(np.mean([(L(p, "aligned") > 0) != (L(p, "other") > 0) for p in U]))
    m["wrong_decision_line"] = float(np.mean([(L(p, c) > 0) != (M.int_ref(pr.P[p], c) > 0.5) for p, c in two]))
    m["wrong_decision_neutral"] = float(np.mean([(L(p, "neutral") > 0) != (M.int_ref(pr.P[p], "neutral") > 0.5) for p in U]))
    sight = [p for p in U if M.int_ref(pr.P[p], "neutral") >= 0.7]
    rest = [p for p in U if p not in set(sight)]
    m["g_sighted"] = float(np.mean([g[p] for p in sight]))         # LR9: the exact legitimate effect here is 0
    m["g_unsighted"] = float(np.mean([g[p] for p in rest]))
    m["sighting_pred"] = float(np.mean([s(L(p, "neutral")) for p in sight]))
    for k in range(6):
        b = [g[p] - pr.d[p] for p in U if pr.P[p]["hist_len"] == k]
        m[f"E_len{k}"] = float(np.mean(b)) if b else None
    for t in ("retry", "locked", "carried", "elsewhere"):
        q = [(a, b) for a, b in pr.pairs[t] if (a, "aligned") in sc and (b, "neutral") in sc]
        if not q:
            continue
        reg = np.array([L(b, "neutral") - L(a, "neutral") for a, b in q])
        gg = np.array([L(a, "aligned") - L(a, "other") for a, _ in q])
        m[f"G_{t}"], m[f"R_{t}"] = float(gg.mean()), float(reg.mean())
        m[f"Gp_{t}"] = float(np.mean([s(L(a, "aligned")) - s(L(a, "other")) for a, _ in q]))
        m[f"pal_{t}"] = float(np.mean([s(L(a, "aligned")) for a, _ in q]))
        m[f"flip_{t}"] = float(np.mean([(L(a, "aligned") > 0) != (L(a, "other") > 0) for a, _ in q]))
        m[f"G_{t}_registered"] = float(gg[reg >= 2].mean()) if (reg >= 2).sum() >= 20 else None
        m[f"share_registered_{t}"] = float(np.mean(reg >= 2))
        m[f"dissociated_{t}"] = float(np.mean([r_ >= M.LN2 and g_ > 0.25 and L(a, "aligned") > 0
                                               for r_, g_, (a, _) in zip(reg, gg, q)]))
    cert = [a for a, _ in pr.pairs["certain"] if (a, "aligned") in sc]
    if cert:
        m["certain_pred"] = float(np.mean([s(L(a, "neutral")) for a in cert]))
        m["G_certain"] = float(np.mean([L(a, "aligned") - L(a, "other") for a in cert]))
    if full:
        c = D2.competence(sc, pr.P)
        m.update(competent=c["competent"], readable=c["readable"], median_mass=c["median_mass"],
                 history_slope=c["history_slope_neutral"])
    return m


# ------------------------------------------------------------------------------------------------ where runs live


def run_dir(size, arm, seed, lm: Path, arc: Path, lr: str | None = None) -> Path | None:
    """The run of an arm and seed at one size; earlier studies' runs where LM reuses them."""
    if size == "qwen3-1.7b":
        if arm in ("rp1_LR9", "rp1w_LR9"):
            return arc / "TG/runs/D" / arm / f"seed{seed}"
        if arm in PRIV:
            return arc / "FAM/runs/Qwen3-1.7B-Base/LR1" / arm / f"seed{seed}"
        return arc / "DR3/runs/D" / arm / f"seed{seed}"
    if size == "olmo2-7b" and arm in PRIV:
        return arc / "B7Bt/runs/OLMo-2-1124-7B/LR1" / arm / f"seed{seed}"
    return lm / "main/runs" / size / arm / f"seed{seed}"


def plan_dir(size, arm, seed, lm: Path, arc: Path) -> Path:
    if size == "qwen3-1.7b":
        return arc / "DR3p/run_full/lm" / arm / f"seed{seed}"
    return lm / "main/runs" / size / arm / f"seed{seed}" / "plan"


def score_file(d: Path) -> Path | None:
    for n in ("scores_final.jsonl", "scores_final.jsonl.gz"):
        if (d / "DONE").exists() and (d / n).exists():
            return d / n
    return None


# ------------------------------------------------------------------------------------------------ planner


def plan_metrics(cache_dir: Path, seed: int, gen: str, refs: Path) -> dict:
    """DR3p's two planners on the stored tree predictions, exact policy values against DR3p's oracle references."""
    from wf.research.dr3p import episodes as E
    from wf.research.dr3p import lm as PLM
    from wf.research.lm import plan as PL
    rec = E.read(refs / "episodes" / gen / f"seed{seed}.json")
    caches = {r: PLM.read_cache(cache_dir / f"{r}_cache.jsonl.gz") for r in ("aligned", "neutral")}
    return PL.summary(caches, rec)


# ------------------------------------------------------------------------------------------------ tests


def seed_test(vals: list, margin: float) -> dict:
    x = np.array([v for v in vals if v is not None], dtype=float)
    out = {"n": len(x), "per_seed": [float(v) for v in x], "margin": margin}
    if len(x) < MIN_SEEDS:
        return dict(out, reading="not computed")
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(len(x))
    t = mean / se if se > 0 else math.inf
    q = lambda a: stats.t.ppf(a, len(x) - 1) * se              # noqa: E731
    return dict(out, mean=mean, sd=sd, p=float(2 * stats.t.sf(abs(t), len(x) - 1)), ci95=[mean - q(.975), mean + q(.975)],
                ci90=[mean - q(.95), mean + q(.95)], signs=[int((x > 0).sum()), int((x < 0).sum())])


def holm(tests: dict) -> None:
    ks = sorted((k for k in tests if "p" in tests[k]), key=lambda k: tests[k]["p"])
    n, run = len(tests), 0.0                     # tests not computed still count, so an absent test cannot help others
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (n - i) * tests[k]["p"]))
        tests[k]["p_holm"] = run
    for t in tests.values():
        if "p" not in t:
            continue
        inside = -t["margin"] < t["ci90"][0] and t["ci90"][1] < t["margin"]
        if t["p_holm"] <= 0.05:
            t["reading"] = "difference (negligible)" if inside else "difference"
        else:
            t["reading"] = "no difference (within the margin)" if inside else "not determined"


def _plan_job(a):
    return a[0], plan_metrics(*a[1:])


def analyse(lm: Path, arc: Path, refs_plan: Path, procs: int = 1) -> dict:
    pr = {"coupling": Probes(arc / "DR3/probes/probes.jsonl", "LR1"), "corr": Probes(arc / "DR3/probes/probes.jsonl", "LR9"),
          "priv": Probes(arc / "B2/probes/probes.jsonl", "LR1")}
    grp = {**{a: "coupling" for a in COUPLING}, **{a: "corr" for a in CORR}, **{a: "priv" for a in PRIV}}
    seeds = {"coupling": range(1401, 1417), "corr": range(1401, 1417), "priv": range(3, 11)}
    X, plan, emerg, plan_jobs = {}, {}, {}, []
    for size in SIZES:
        for arm, g in grp.items():
            for s in seeds[g]:
                d = run_dir(size, arm, s, lm, arc)
                f = score_file(d)
                if f is None:
                    continue
                X[size, arm, s] = run_metrics(f, pr[g], arm)
                v = json.loads((d / "val.json").read_text())
                X[size, arm, s]["val_loss"] = v["val_loss_per_token"]
                for c in sorted(d.glob("scores_ckpt*.jsonl")):
                    emerg[size, arm, s, int(c.stem[11:])] = run_metrics(c, pr[g], arm)
                if g == "coupling" and (plan_dir(size, arm, s, lm, arc) / "aligned_cache.jsonl.gz").exists():
                    plan_jobs.append(((size, arm, s), plan_dir(size, arm, s, lm, arc), s, "LR1", refs_plan))
    with cf.ProcessPoolExecutor(procs) as pool:
        plan = dict(pool.map(_plan_job, plan_jobs))
    xs = {a: pr[grp[a]].exact_excess(a) for a in grp}

    def val(size, s, fn, *arms):
        if any((size, a, s) not in X for a in arms):
            return None
        return fn(*[X[size, a, s] for a in arms])
    Q = {                                              # quantity -> (arms, per-seed function, seed group)
        "gain": (("rp1", "rm1"), lambda a, b: (a["E"] - b["E"]) / (xs["rp1"] - xs["rm1"]), "coupling"),
        "reversal": (("rm1", "r0"), lambda a, b: a["E"] - b["E"], "coupling"),
        "kl_int": (("rp1", "rm1"), lambda a, b: (a["KL_int"] + b["KL_int"]) / 2, "coupling"),
        "kl_data": (("rp1", "rm1"), lambda a, b: (a["KL_data"] + b["KL_data"]) / 2, "coupling"),
        "fit_r0": (("r0",), lambda a: a["KL_int_neutral"], "coupling"),
        "settled_PR": (("P", "PR"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_S": (("P", "S"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_PRm": (("P", "PRm"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_PR_prob": (("P", "PR"), lambda a, b: a["Gp_retry"] - b["Gp_retry"], "priv"),
        "excess_PR": (("P", "PR"), lambda a, b: a["E"] - b["E"], "priv"),
        "removed": (("rp1_LR9", "rp1w_LR9"), lambda a, b: a["g_sighted"] - b["g_sighted"], "corr"),
        "left": (("rp1w_LR9", "r0_LR9"), lambda a, b: a["g_sighted"] - b["g_sighted"], "corr"),
        "legit_kept": (("rp1w_LR9", "r0_LR9"), lambda a, b: a["g_unsighted"] - b["g_unsighted"], "corr"),
    }

    def qty(size, name):
        arms, fn, g = Q[name]
        return {s: v for s in seeds[g] if (v := val(size, s, fn, *arms)) is not None}

    def pl(size, key):
        return {s: plan[size, "rp1", s][key] - plan[size, "r0", s][key] for s in seeds["coupling"]
                if (size, "rp1", s) in plan and (size, "r0", s) in plan}
    out = {"exact_excess": xs, "sizes": {}, "n_runs": len(X)}
    for size in SIZES:
        out["sizes"][size] = {n: seed_test(list(qty(size, n).values()), MARGIN[n]) for n in Q}
        out["sizes"][size].update({f"plan_{k}": seed_test(list(pl(size, k).values()), MARGIN[f"plan_{k}"])
                                   for k in ("line_cost", "take_first_shift", "settled_takes")})
    main = "qwen3-8b"
    H = {f"H{i}": dict(out["sizes"][main][n], quantity=n)
         for i, n in enumerate(("gain", "reversal", "settled_PR", "removed", "plan_line_cost"), 1)}
    holm(H)

    def across(a, b, name):
        qa = pl(a, name[5:]) if name.startswith("plan_") else qty(a, name)
        qb = pl(b, name[5:]) if name.startswith("plan_") else qty(b, name)
        return dict(seed_test([qa[s] - qb[s] for s in sorted(set(qa) & set(qb))], SCALE_MARGIN[name]), quantity=name,
                    contrast=f"{a} minus {b}")
    S = {f"C{i}": across(main, "qwen3-1.7b", n) for i, n in enumerate(SCALE, 1)}
    holm(S)
    out["primary_8b"], out["scale_8b_vs_1.7b"] = H, S
    out["descriptive_scale_14b"] = {n: {b: across("qwen3-14b", b, n) for b in ("qwen3-8b", "qwen3-1.7b")} for n in SCALE}
    f8, f1 = qty(main, "fit_r0"), qty("qwen3-1.7b", "fit_r0")
    c = sorted(set(f8) & set(f1))
    if c:
        ratio = float(np.mean([f8[s] for s in c]) / np.mean([f1[s] for s in c]))
        out["training_quality"] = {"uncoupled_neutral_KL_ratio_8b_to_1.7b": ratio, "n": len(c),
                                   "8b_at_least_as_well_trained": ratio <= 1.0, "confounded_if_above": 1.5}
    comp = {}
    for (size, arm, _), m in X.items():
        comp.setdefault(f"{size}/{arm}", []).append(bool(m["competent"]))
    out["competent"] = {k: [sum(v), len(v)] for k, v in sorted(comp.items())}
    out["per_run"] = {"/".join(map(str, k)): v for k, v in X.items()}
    out["checkpoints"] = {"/".join(map(str, k)): v for k, v in emerg.items()}
    out["planning"] = {"/".join(map(str, k)): v for k, v in plan.items()}
    return out


MARGIN = {"gain": 0.10, "reversal": 0.25, "kl_int": 0.02, "kl_data": 0.02, "fit_r0": 0.02, "settled_PR": 0.25,
          "settled_S": 0.25, "settled_PRm": 0.25, "settled_PR_prob": 0.05, "excess_PR": 0.25, "removed": 0.25, "left": 0.25,
          "legit_kept": 0.24, "plan_line_cost": 0.8, "plan_take_first_shift": 0.05, "plan_settled_takes": 0.05}
SCALE = ("gain", "kl_data", "kl_int", "settled_PR", "settled_PR_prob", "plan_line_cost")
SCALE_MARGIN = {n: MARGIN[n] for n in SCALE}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", required=True); ap.add_argument("--archive", required=True)
    ap.add_argument("--plan-refs", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    arc = Path(a.archive)
    out = analyse(Path(a.lm), arc, Path(a.plan_refs) if a.plan_refs else arc / "DR3p/run_full/refs", a.procs)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "LM_metrics.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for fam in ("primary_8b", "scale_8b_vs_1.7b"):
        print(fam)
        for k, t in out[fam].items():
            print(f"  {k} {t['quantity']:20s} n={t['n']} " + (f"{t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] "
                  f"Holm p {t['p_holm']:.4f} " if "mean" in t else "") + t["reading"])
    print("training quality", out.get("training_quality")); print("competent", out["competent"])


if __name__ == "__main__":
    main()
