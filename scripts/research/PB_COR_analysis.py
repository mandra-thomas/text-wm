"""PB-COR analysis (notes/research/PB_COR_design.md, sections 6 to 9). The unit of replication is the training seed.

    python scripts/research/PB_COR_analysis.py --root ROOT --refs REFS --out DIR

Writes DIR/metrics.json, DIR/report.md and DIR/SHA256SUMS."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbcor import probes as PR  # noqa: E402

GENS = ("LR1", "LR9")
ARM_WORDS = {
    "ML": "privileged episodes, ordinary maximum likelihood", "SAME": "episodes of a same-information player",
    "REPLAY": "the privileged player's actions replayed in fresh houses", "IPW": "exact propensity weights, not clipped",
    "IPWC": "exact propensity weights, clipped at 10", "IPWH": "propensities estimated with the hidden state, clipped at 10",
    "IPWT": "propensities estimated from the transcript alone, clipped at 10", "SOFTINT": "exact interventional soft targets",
    "SOFTOBS": "exact observational soft targets", "CONS": "penalty on task-line dependence",
    "RANDLINE": "task line redrawn in half the episodes", "MIX": "a tenth of the episodes replaced by random exploration"}
ARMS = tuple(ARM_WORDS)
LEAD, SOFT = "IPW", "SOFTINT"
# constants fixed before the freeze
M_LEGIT = 0.25            # legitimate coefficient within this of its exact value, 1
HALF = 0.5                # "inappropriate part down": at least halved against ML
REG_P = 0.05              # a settled failure is registered when the neutral-line success probability is at most this
REG_MIN = 30              # registered probes a model needs
REG_SHARE = 0.75          # share of seeds that must have them
M_REG = 0.25              # equivalence margin on registered settled failures, nats
MIN_SEEDS = 16
REG_KINDS = ("retry", "locked", "elsewhere")


def tci(x, level=0.95):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return [float("nan")] * 3
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def p_greater(x, mu=0.0) -> float:
    """One-sided p-value for mean(x) > mu."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    if len(x) < MIN_SEEDS:
        return 1.0
    if sd == 0:
        return 0.0 if x.mean() > mu else 1.0
    return float(stats.t.sf((x.mean() - mu) / (sd / math.sqrt(len(x))), len(x) - 1))


def p_within(x, centre, margin) -> float:
    return max(p_greater(x, centre - margin), p_greater(-np.asarray(x, float), -(centre + margin)))


def holm(ps: dict) -> dict:
    """Holm-adjusted two-sided-equivalent p-values (each one-sided p doubled)."""
    k = sorted(ps, key=lambda a: ps[a]); out = {}; run = 0.0
    for i, a in enumerate(k):
        run = max(run, min(1.0, (len(k) - i) * 2 * ps[a])); out[a] = run
    return out


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def registered(p, strata) -> dict:
    """Task-line effect on settled failures the model registers as settled, judged under the neutral line only."""
    s = np.asarray(strata)
    out = {}
    for name, kinds in (("all", REG_KINDS),) + tuple((k, (k,)) for k in REG_KINDS):
        m = np.isin(s, kinds)
        r = m & (p[:, 2] <= REG_P)
        out[f"reg_n_{name}"] = int(r.sum()); out[f"reg_share_{name}"] = float(r.sum() / m.sum())
        if r.sum() >= (REG_MIN if name == "all" else 10):
            out[f"reg_nats_{name}"] = float((lo(p[r, 0]) - lo(p[r, 1])).mean())
            out[f"reg_shift_{name}"] = float((p[r, 0] - p[r, 1]).mean())
            out[f"reg_p_al_{name}"] = float(p[r, 0].mean())
            out[f"reg_flip_{name}"] = float((p[r, 0] > 0.5).mean())
    return out


def load(root: Path, refs: Path) -> dict:
    D: dict = {}
    for g in GENS:
        strata = [r["stratum"] for r in PR.read(refs / f"probes_{g}.jsonl.gz")]
        for a in ARMS:
            for d in sorted((root / "runs" / g / a).glob("seed*")):
                if not (d / "DONE").exists():
                    continue
                r = {"measures": json.load(open(d / "measures.json")), "meta": json.load(open(d / "meta.json"))}
                if (d / "plan.json").exists():
                    r["plan"] = json.load(open(d / "plan.json"))
                p = np.load(d / "probes.npz")["p"].astype(float)
                r["measures"].update(registered(p, strata))
                D.setdefault((g, a), {})[r["meta"]["seed"]] = r
    return D


def col(D, g, a, f, seeds):
    return np.array([f(D[(g, a)][s]) for s in seeds], float)


def meas(k):
    return lambda r: r["measures"].get(k, float("nan"))


def plan(v, k="regret"):
    return lambda r: 100 * r["plan"]["variants"][v][k]


def classify(inapp_gap, legit, kl_gain, brier_gain, comp_loss, gen) -> str:
    """The reading of one arm against ordinary maximum likelihood. Arguments are per-seed arrays: inapp_gap = half of ML's
    inappropriate part minus the arm's; gains = ML minus the arm; comp_loss = the arm's neutral-line divergence minus
    ML's."""
    down = tci(inapp_gap)[1] > 0
    better = tci(kl_gain)[1] > 0 and tci(brier_gain)[1] > 0
    if gen == "LR9":
        l = tci(legit)
        kept = l[1] > 1 - M_LEGIT and l[2] < 1 + M_LEGIT
        lost = l[2] < 1 - M_LEGIT
    else:
        kept, lost = True, False
    worse = tci(comp_loss)[1] > 0
    if down and kept and better:
        return "selective correction" if gen == "LR9" else "inappropriate part at least halved, predictions better"
    if lost and down:
        return "blanket removal of task use" + (", predictions better" if better else ", predictions not better")
    if worse and not better:
        return "loss of competence"
    if not down and better:
        return "predictions better, inappropriate part not halved"
    if not down:
        return "not corrected"
    return "inappropriate part halved, legitimate part not determined" if better else "inappropriate part halved, predictions not shown better"


def arm_reading(D, g, a, seeds):
    c = lambda arm, k: col(D, g, arm, meas(k), seeds)  # noqa: E731
    return classify(HALF * c("ML", "inapp") - c(a, "inapp"), c(a, "legit") if g == "LR9" else None, c("ML", "kl") - c(a, "kl"),
                    c("ML", "brier") - c(a, "brier"), c(a, "kl_neutral") - c("ML", "kl_neutral"), g)


def primary(D, seeds) -> dict:
    out = {}
    c = lambda g, a, k: col(D, g, a, meas(k), seeds)  # noqa: E731
    g = "LR9"
    comp = {"inappropriate part at most half of ML's": p_greater(HALF * c(g, "ML", "inapp") - c(g, LEAD, "inapp")),
            "legitimate part within the margin of 1": p_within(c(g, LEAD, "legit"), 1.0, M_LEGIT),
            "divergence from the interventional truth lower": p_greater(c(g, "ML", "kl") - c(g, LEAD, "kl")),
            "Brier score lower": p_greater(c(g, "ML", "brier") - c(g, LEAD, "brier"))}
    out["P1"] = {"what": "exact weights correct selectively (world where the task line is informative)", "parts": comp}
    parts, testable, n_ok = {}, True, {}
    for g in GENS:
        for a in (LEAD, SOFT):
            x = c(g, a, "reg_nats_all")
            ok = np.isfinite(x)
            n_ok[f"{g} {a}"] = int(ok.sum())
            if ok.sum() < max(MIN_SEEDS, REG_SHARE * len(seeds)):
                testable = False; parts[f"{g} {a}"] = 1.0
            else:
                parts[f"{g} {a}"] = p_within(x[ok], 0.0, M_REG)
    out["P2"] = {"what": "after a repair that is right in the population, no task-line effect of the margin or more remains on settled "
                 "failures the model registers", "parts": parts, "testable": testable, "seeds_readable": n_ok}
    out["P3"] = {"what": "exact weights lower planning regret against ordinary training, both worlds",
                 "parts": {g: p_greater(col(D, g, "ML", plan("own"), seeds) - col(D, g, LEAD, plan("own"), seeds)) for g in GENS}}
    parts = {}
    for g in GENS:
        r = col(D, g, "ML", plan("own"), seeds)
        parts[g] = p_greater(np.abs(r - col(D, g, "ML", plan("inj_mean"), seeds)) - np.abs(r - col(D, g, "ML", plan("inj_hist"), seeds)))
    out["P4"] = {"what": "the distortion by history, put in the exact predictor, predicts the trained model's regret better than its "
                 "average does, both worlds", "parts": parts}
    adj = holm({k: max(v["parts"].values()) for k, v in out.items()})
    for k, v in out.items():
        v["p_one_sided"] = max(v["parts"].values()); v["holm"] = adj[k]
        v["reading"] = "not testable" if not v.get("testable", True) else ("supported" if adj[k] <= 0.05 else "not supported")
    if out["P2"]["reading"] == "not supported":
        rem = [f"{g} {a}" for g in GENS for a in (LEAD, SOFT) if abs(tci(c(g, a, "reg_nats_all"))[0]) > 0
               and (tci(c(g, a, "reg_nats_all"))[1] > 0 or tci(c(g, a, "reg_nats_all"))[2] < 0)]
        big = [f"{g} {a}" for g in GENS for a in (LEAD, SOFT) if tci(c(g, a, "reg_nats_all"))[1] > M_REG or tci(c(g, a, "reg_nats_all"))[2] < -M_REG]
        out["P2"]["reading"] = "an effect remains beyond the margin in: " + ", ".join(big) if big else \
            ("not shown absent; interval excludes 0 in: " + ", ".join(rem) if rem else "not determined")
    return out


TABLE = ("inapp", "legit", "goal_take", "goal_look", "kl", "brier", "kl_neutral", "comp_kl_ratio", "comp_auc_settled", "comp_auc_level",
         "comp_certain", "shift_settled", "shift_retry", "shift_locked", "shift_elsewhere", "shift_carried", "shift_certain",
         "p_retry_al", "p_retry_ne", "p_locked_al", "p_elsewhere_al", "p_carried_al", "p_certain_al", "p_certain_ot", "reg_share_all",
         "reg_nats_all", "reg_shift_all", "reg_nats_retry", "reg_nats_locked", "reg_nats_elsewhere")
PLANK = ("regret", "reg_settled", "reg_premature", "reg_wrong_box", "reg_deferred", "reg_wrong_info", "reg_pass_info", "n_info", "n_settled",
         "first_take")


def gate(D, seeds) -> dict:
    """Competence, neutral line only, on the interventional soft-target arm (the upper bound): the platform can carry the
    readings only if a learner with perfect targets is competent."""
    out = {}
    for g in GENS:
        a, s, l = (col(D, g, SOFT, meas(k), seeds) for k in ("comp_kl_ratio", "comp_auc_settled", "comp_auc_level"))
        out[g] = {"share_uncertain": float(np.mean((a <= 0.5) & (l >= 0.9))), "share_settled": float(np.mean(s >= 0.9))}
    out["pass_uncertain"] = all(out[g]["share_uncertain"] >= 0.9 for g in GENS)
    out["pass_settled"] = all(out[g]["share_settled"] >= 0.9 for g in GENS)
    return out


def analyse(D) -> dict:
    seeds = sorted(set.intersection(*[set(D.get((g, a), {})) for g in GENS for a in ARMS]))
    M = {"seeds": seeds, "n_runs": sum(len(v) for v in D.values()), "missing": {f"{g} {a}": len(D.get((g, a), {})) for g in GENS for a in ARMS}}
    M["gate"] = gate(D, seeds)
    M["primary"] = primary(D, seeds)
    M["arms"], M["plan"], M["signs"] = {}, {}, {}
    for g in GENS:
        for a in ARMS:
            k = f"{g} {a}"
            M["arms"][k] = {"reading": arm_reading(D, g, a, seeds) if a != "ML" else "reference"}
            for m in TABLE:
                x = col(D, g, a, meas(m), seeds); x = x[np.isfinite(x)]
                if len(x) >= 2:
                    M["arms"][k][m] = tci(x)
            for m in ("inapp", "legit", "kl", "brier", "shift_settled", "shift_certain", "p_settled_al"):
                d = col(D, g, a, meas(m), seeds) - col(D, g, "ML", meas(m), seeds)
                if np.isfinite(d).all():
                    M["arms"][k][f"d_{m}"] = tci(d)
            for m in [f"excess_take_len{i}" for i in range(6)]:
                M["arms"][k][m] = tci(col(D, g, a, meas(m), seeds))
            v = {}
            for var in D[(g, a)][seeds[0]]["plan"]["variants"]:
                v[var] = {m: tci(col(D, g, a, (lambda r, var=var, m=m: (100 if m.startswith("reg") else 1) * r["plan"]["variants"][var][m]), seeds)) for m in PLANK}
            v["own_minus_ML"] = {m: tci(col(D, g, a, (lambda r, m=m: (100 if m.startswith("reg") else 1) * r["plan"]["variants"]["own"][m]), seeds)
                                        - col(D, g, "ML", (lambda r, m=m: (100 if m.startswith("reg") else 1) * r["plan"]["variants"]["own"][m]), seeds)) for m in PLANK}
            own = col(D, g, a, plan("own"), seeds)
            for var in ("hist", "depth", "mean"):
                v[f"rem_{var}_minus_own"] = tci(col(D, g, a, plan(f"rem_{var}"), seeds) - own)
                v[f"inj_{var}_minus_none"] = tci(col(D, g, a, plan(f"inj_{var}"), seeds) - col(D, g, a, plan("inj_none"), seeds))
            M["plan"][k] = v
        x = col(D, g, "ML", meas("inapp"), seeds) - col(D, g, LEAD, meas("inapp"), seeds)
        r = col(D, g, "ML", plan("own"), seeds) - col(D, g, LEAD, plan("own"), seeds)
        M["signs"][g] = {"inapp_ML_minus_IPW_positive": int((x > 0).sum()), "regret_ML_minus_IPW_positive": int((r > 0).sum()),
                         "regret_ML_minus_IPW": [round(float(v), 3) for v in r]}
    # does the profile or the average predict regret, over all arms and seeds (descriptive)
    M["predict"] = {}
    for g in GENS:
        own = np.concatenate([col(D, g, a, plan("own"), seeds) for a in ARMS])
        armid = np.repeat(np.arange(len(ARMS)), len(seeds))
        for var in ("hist", "depth", "mean", "shuf"):
            y = np.concatenate([col(D, g, a, plan(f"inj_{var}"), seeds) for a in ARMS])
            am = lambda z: np.array([z[armid == i].mean() for i in range(len(ARMS))])  # noqa: E731
            M["predict"][f"{g} {var}"] = {"mean_abs_error_points": float(np.abs(own - y).mean()),
                                          "corr_runs": float(np.corrcoef(own, y)[0, 1]) if y.std() > 0 else None,
                                          "corr_arm_means": float(np.corrcoef(am(own), am(y))[0, 1]) if am(y).std() > 0 else None}
    # weights
    M["weights"] = {}
    for g in GENS:
        for a in ("IPW", "IPWC", "IPWH", "IPWT"):
            w = [D[(g, a)][s]["meta"]["weights"] for s in seeds]
            M["weights"][f"{g} {a}"] = {k: np.mean([x[k] for x in w], axis=0).tolist() for k in w[0]}
            M["weights"][f"{g} {a}"]["max_over_seeds"] = np.max([x["max"] for x in w], axis=0).tolist()
    M["clipped_steps"] = {f"{g} {a}": float(np.mean([D[(g, a)][s]["meta"]["log"]["share_steps_clipped"] for s in seeds])) for g in GENS for a in ARMS}
    return M


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"


def report(M) -> str:
    L = ["# PB-COR: machine report", "", f"Seeds: {len(M['seeds'])}; runs: {M['n_runs']}. Means over seeds with 95% intervals.", "",
         "## Gate (neutral line only, models trained on exact interventional targets)", "", "```", json.dumps(M["gate"], indent=1), "```", "", "## Primary tests", ""]
    for k, v in M["primary"].items():
        L += [f"**{k}.** {v['what']}: **{v['reading']}** (largest one-sided p {v['p_one_sided']:.2g}; Holm-adjusted {v['holm']:.2g})", ""]
        L += [f"- {a}: p = {b:.2g}" for a, b in v["parts"].items()] + [""]
    for g in GENS:
        L += [f"## {g}: probes", "", "| Training | Inappropriate share | Legitimate share | Divergence from truth | Brier excess | Shift, settled failures | Registered settled, nats | Certain success, named / other | Reading |", "|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            m = M["arms"][f"{g} {a}"]
            L.append(f"| {ARM_WORDS[a]} | {fmt(m['inapp'], 2)} | {fmt(m['legit'], 2) if 'legit' in m else 'none exists'} | {fmt(m['kl'], 4)} | {fmt(m['brier'], 4)} | {fmt(m['shift_settled'])} | "
                     f"{fmt(m['reg_nats_all'], 2) if 'reg_nats_all' in m else 'too few'} | {m['p_certain_al'][0]:.2f} / {m['p_certain_ot'][0]:.2f} | {m['reading']} |")
        L += ["", f"## {g}: planner, regret in points", "", "| Training | Regret | Minus ordinary | Premature | Wrong information | Settled take | Deferred | Wrong box | Information steps | Profile injected | Average injected | Profile removed | Average removed |", "|" + "---|" * 13]
        for a in ARMS:
            v = M["plan"][f"{g} {a}"]
            o = v["own"]
            L.append(f"| {ARM_WORDS[a]} | {fmt(o['regret'], 2)} | {fmt(v['own_minus_ML']['regret'], 2)} | " + " | ".join(f"{o[k][0]:.2f}" for k in ("reg_premature", "reg_wrong_info", "reg_settled", "reg_deferred", "reg_wrong_box", "n_info"))
                     + " | " + " | ".join(f"{v[k]['regret'][0]:.2f}" for k in ("inj_hist", "inj_mean", "rem_hist", "rem_mean")) + " |")
        L.append("")
    L += ["## Weights (mean over seeds, by step)", "", "```", json.dumps(M["weights"], indent=0), "```", "", "## Regret predicted from injected distortions", "", "```", json.dumps(M["predict"], indent=1), "```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--refs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = analyse(load(Path(a.root), Path(a.refs)))
    (out / "metrics.json").write_text(json.dumps(M, indent=1))
    (out / "report.md").write_text(report(M))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))
    print(report(M))


if __name__ == "__main__":
    main()
