"""IL3 analysis (design note, sections 6 to 9). Reads every finished run and the unlimited-learner reference, writes
metrics.json, report.md, SHA256SUMS.

    python scripts/research/IL3_analysis.py --runs DIR/runs --population DIR/population.json --dest OUT
    python scripts/research/IL3_analysis.py --calibration DIR/runs --dest OUT        (competence gates only)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

FB, FP, FD = "feedback", "frozen_policy", "frozen_data"
LATE = (4, 5, 6, 7)
# gates, fixed before the calibration (design note, section 6)
G1_KL, G1_AUC, G2_KL, G2_AUC, GATE_SHARE = 0.15, 0.90, 0.15, 0.90, 0.90
MARGIN = {"excess": 0.25, "settled_named": 0.05}
# name, arm, collector, measure, predicted sign of feedback minus frozen policy, arm whose same-information runs gate it
PRIMARY = [
    ("P1", "hub", "informed", "excess", -1, "hub"),
    ("P2", "hub", "anti", "excess", -1, "hub"),
    ("P3", "no_rehearsal", "informed", "settled_named", -1, "no_rehearsal"),
    ("P4", "planted_optimistic_no_rehearsal", "same", "settled_named", +1, "continued_no_rehearsal"),
]
SECONDARY = ["excess", "excess_logged", "excess_learner", "excess_prob", "settled_named", "settled_named_retry",
             "optimism_named", "kl_int", "kl_obs", "on_kl_obs", "auc_named", "dep_regret", "dep_premature", "dep_retries",
             "dep_looks_before", "dep_obtained", "col_settled_retries", "col_blind_takes", "col_obtained"]


def gate_values(r: dict) -> dict:
    return {"on_ratio": r["on_kl_obs"] / r["on_kl_blind"], "on_auc": r["on_auc"],
            "probe_ratio": r["kl_obs"] / r["kl_blind"], "auc_named": r["auc_named"], "auc_explore": r["auc_explore"]}


def g1(v) -> bool:
    return v["on_ratio"] <= G1_KL and v["on_auc"] >= G1_AUC


def g2(v) -> bool:
    return v["probe_ratio"] <= G2_KL and v["auc_named"] >= G2_AUC and v["auc_explore"] >= G2_AUC


def load(runs: Path) -> list:
    return [json.load(gzip.open(d / "run.json.gz")) for d in sorted(runs.iterdir()) if (d / "DONE").exists()]


def interval(x, level=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    p = 2 * stats.t.sf(abs(m) / se, n - 1) if se > 0 else float(m == 0)
    return m, m - h, m + h, float(p)


def holm(ps):
    order, out, run = np.argsort(ps), np.zeros(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def fmt(m, lo, hi, d=3):
    return f"{m:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})"


def calibration(runs: list) -> tuple[dict, str]:
    cells = defaultdict(list)
    for r in runs:
        c = r["config"]
        key = (c["config"], c["n_pre"], c["share"], c["steps"], c["lr"])
        cells[key].append([gate_values(x) for x in r["rounds"]])
    rows = []
    for key, v in sorted(cells.items()):
        fl = [x for run in v for x in run]
        rows.append({"config": key[0], "n_pre": key[1], "share": key[2], "steps": key[3], "lr": key[4], "seeds": len(v),
                     "units": len(fl), "g1": float(np.mean([g1(x) for x in fl])), "g2": float(np.mean([g2(x) for x in fl])),
                     **{"worst_" + k: float((max if "ratio" in k else min)(x[k] for x in fl)) for k in fl[0]},
                     **{"median_" + k: float(np.median([x[k] for x in fl])) for k in fl[0]}})
    ok = [r for r in rows if r["config"] == "ref" and r["share"] > 0 and r["g1"] == 1 and r["g2"] == 1]
    ok.sort(key=lambda r: (r["share"], r["n_pre"], r["steps"], -r["lr"]))
    out = {"rows": rows, "chosen": ok[0] if ok else None,
           "rule": "reference model, rehearsal share above 0, every seed and round passes both gates; then the smallest "
                   "share, the smallest pretraining set, the fewest steps, the larger learning rate"}
    t = ["| model | pretraining episodes | extra share | steps | rate | G1 pass | G2 pass | own-data KL ratio, median / worst"
         " | own-data AUC, worst | probe KL ratio, median / worst | probe AUC named / explore, worst |", "|---" * 11 + "|"]
    for r in rows:
        t.append(f"| {r['config']} | {r['n_pre']} | {r['share']:g} | {r['steps']} | {r['lr']:g} | {r['g1']:.2f} | {r['g2']:.2f}"
                 f" | {r['median_on_ratio']:.3f} / {r['worst_on_ratio']:.3f} | {r['worst_on_auc']:.3f} | "
                 f"{r['median_probe_ratio']:.3f} / {r['worst_probe_ratio']:.3f} | {r['worst_auc_named']:.3f} / "
                 f"{r['worst_auc_explore']:.3f} |")
    return out, "# IL3 calibration (competence only)\n\n" + "\n".join(t) + f"\n\nChosen: {json.dumps(out['chosen'])}\n"


class Data:
    def __init__(self, runs: list):
        self.r: dict = defaultdict(dict)
        self.start: dict = {}
        for x in runs:
            c = x["config"]
            self.r[(c["arm"], c["collector"], c["loop"])][c["seed"]] = x["rounds"]
            self.start[(c["arm"], c["collector"], c["loop"], c["seed"])] = x["start"]

    def seeds(self, a, c, *loops):
        s = [set(self.r.get((a, c, lp), {})) for lp in loops]
        return sorted(set.intersection(*s)) if s else []

    def late(self, a, c, lp, s, m):
        return float(np.mean([self.r[(a, c, lp)][s][k][m] for k in LATE]))

    def diff(self, a, c, m, l1=FB, l2=FP):
        return np.array([self.late(a, c, l1, s, m) - self.late(a, c, l2, s, m) for s in self.seeds(a, c, l1, l2)])


def gates(D: Data) -> dict:
    """Same-information runs: round 0 of every loop, and every round of the two controls."""
    out = {}
    for (a, c, lp), runs in D.r.items():
        if c != "same" or a.startswith("planted"):
            continue
        e = out.setdefault(a, {"units": 0, "g1": 0, "g2": 0, "v": []})
        for s, rr in runs.items():
            for x in (rr[:1] if lp == FB else rr):
                v = gate_values(x)
                e["units"] += 1; e["g1"] += g1(v); e["g2"] += g2(v); e["v"].append(v)
    for a, e in out.items():
        v = e.pop("v")
        e["needs_g2"] = "no_rehearsal" not in a
        e["g1"], e["g2"] = e["g1"] / e["units"], e["g2"] / e["units"]
        e["pass"] = bool(e["g1"] >= GATE_SHARE and (e["g2"] >= GATE_SHARE or not e["needs_g2"]))
        e.update({"median_" + k: float(np.median([x[k] for x in v])) for k in v[0]})
    return out


def noise(D: Data, a, c, lp, m) -> float | None:
    """Round-to-round standard deviation within a control run (rounds 1 to the end), pooled over seeds."""
    runs = D.r.get((a, c, lp), {})
    v = [np.var([x[m] for x in rr[1:]], ddof=1) for rr in runs.values()]
    return float(np.sqrt(np.mean(v))) if v else None


def analyse(runs: list, pop: dict | None) -> tuple[dict, str]:
    from wf.research.iterated import regimes as RG
    D = Data(runs)
    G = gates(D)
    PD = Data([dict(config={**x["config"]}, rounds=x["rounds"], start=x["start"]) for x in pop.values()]) if pop else None
    out = {"n_runs": len(runs), "gates": G, "primary": [], "cells": [], "controls": [], "regimes": []}
    ps = []
    for name, a, c, m, sign, ga in PRIMARY:
        d = D.diff(a, c, m)
        mean, lo, hi, p = interval(d)
        _, l90, h90, _ = interval(d, 0.90)
        e = {"name": name, "arm": a, "collector": c, "measure": m, "predicted_sign": sign, "n": len(d), "mean": mean,
             "lo": lo, "hi": hi, "p": p, "ci90": [l90, h90], "seeds_in_predicted_direction": int((np.sign(d) == sign).sum()),
             "per_seed": d.tolist(), "dz": float(mean / d.std(ddof=1)) if len(d) > 1 else None,
             "gate": bool(G.get(ga, {}).get("pass")), "gate_arm": ga,
             "feedback": float(np.mean([D.late(a, c, FB, s, m) for s in D.seeds(a, c, FB, FP)])),
             "frozen_policy": float(np.mean([D.late(a, c, FP, s, m) for s in D.seeds(a, c, FB, FP)]))}
        if PD and PD.seeds(a, c, FB, FP):
            e["unlimited_learner"] = float(PD.diff(a, c, m)[0])
        ps.append(p); out["primary"].append(e)
    for e, ph in zip(out["primary"], holm(np.array(ps))):
        e["p_holm"] = float(ph)
        mg = MARGIN[e["measure"]]
        if not e["gate"]:
            r = "not interpretable: the competence gate of its same-information runs failed"
        elif ph <= 0.05:
            r = ("prediction holds" if np.sign(e["mean"]) == e["predicted_sign"] else "opposite to the prediction") + \
                (" (smaller than the margin)" if abs(e["mean"]) < mg else "")
        elif e["ci90"][0] > -mg and e["ci90"][1] < mg:
            r = f"no difference as large as {mg}"
        else:
            r = "not determined"
        e["reading"] = r
    arms = sorted({(a, c) for a, c, lp in D.r if lp in (FB, FP)})
    for a, c in arms:
        cell = {"arm": a, "collector": c, "n": len(D.seeds(a, c, FB, FP)), "m": {}}
        for m in SECONDARY:
            e = {}
            for lp in (FB, FP, FD):
                ss = D.seeds(a, c, lp)
                if ss:
                    e[lp] = {"round0": float(np.mean([D.r[(a, c, lp)][s][0][m] for s in ss])),
                             "late": list(interval([D.late(a, c, lp, s, m) for s in ss])[:3]),
                             "by_round": [float(np.mean([D.r[(a, c, lp)][s][k][m] for s in ss])) for k in range(8)],
                             "late_minus_round0": list(interval([D.late(a, c, lp, s, m) - D.r[(a, c, lp)][s][0][m]
                                                                 for s in ss])[:3])}
            if cell["n"] > 1:
                d = D.diff(a, c, m)
                e["fb_minus_fp"] = list(interval(d)) + [int((d > 0).sum())]
            if PD and PD.seeds(a, c, FB, FP):
                e["unlimited"] = {lp: PD.late(a, c, lp, 0, m) for lp in (FB, FP)}
            for lp in (FP, FD):
                e["noise_" + lp] = noise(D, a, c, lp, m)
            cell["m"][m] = e
        cell["later_incompetent"] = {}
        for lp in (FB, FP):
            v = [gate_values(x) for rr in D.r.get((a, c, lp), {}).values() for x in rr[4:]]
            if v:
                cell["later_incompetent"][lp] = {"g1_fail": float(np.mean([not g1(x) for x in v])),
                                                 "g2_fail": float(np.mean([not g2(x) for x in v]))}
        out["cells"].append(cell)
        for m in ("excess", "settled_named"):
            sg = noise(D, a, c, FP, m) or 0.0
            lab = Counter()
            for s in D.seeds(a, c, FB):
                x = [D.start[(a, c, FB, s)][m]] + [r[m] for r in D.r[(a, c, FB)][s]]
                # settled_named is a probability: its classifier margin is the 0.05 of the primary tests
                pr = RG.Params(margin=MARGIN[m])
                lab[RG.classify_run(x, None, sg, pr, sg).label] += 1
            out["regimes"].append({"arm": a, "collector": c, "measure": m, "sigma": sg,
                                   "threshold_set_by": "noise" if 2.5 * sg > MARGIN[m] else "margin", "labels": dict(lab)})
    # one factor at a time: late value of each arm minus the hub's, same seeds
    out["factors"] = []
    for a, c in arms:
        if a == "hub":
            continue
        for lp in (FB, FP):
            ss = sorted(set(D.seeds(a, c, lp)) & set(D.seeds("hub", c, lp)))
            if len(ss) > 1:
                out["factors"].append({"arm": a, "collector": c, "loop": lp, "n": len(ss), **{
                    m: list(interval([D.late(a, c, lp, s, m) - D.late("hub", c, lp, s, m) for s in ss])[:3])
                    for m in ("excess", "settled_named", "dep_regret", "on_kl_obs")}})
    return out, render(out)


def render(o: dict) -> str:
    L = ["# IL3: iterated training of a small neural world model on its own planner's experience", "",
         f"Machine report, {o['n_runs']} runs. Intervals are 95% t intervals over training seeds. Late = mean of rounds 4 to "
         "7. Feedback minus frozen policy is paired by seed. Only the primary table carries readings.", "",
         "## Competence gates (same-information collector: round 0 of every loop, every round of the controls)", "",
         "| arm | model-rounds | own-data gate, share passing | probe gate, share passing | probe gate required | passes | "
         "own-data KL ratio, median | own-data AUC, median | probe KL ratio, median |", "|---" * 9 + "|"]
    for a, g in sorted(o["gates"].items()):
        L.append(f"| {a} | {g['units']} | {g['g1']:.2f} | {g['g2']:.2f} | {'yes' if g['needs_g2'] else 'no'} | "
                 f"{'yes' if g['pass'] else 'NO'} | {g['median_on_ratio']:.3f} | {g['median_on_auc']:.3f} | "
                 f"{g['median_probe_ratio']:.3f} |")
    L += ["", "## Primary contrasts (feedback minus frozen policy, late rounds; Holm over four)", "",
          "| test | arm | collector | error | seeds | feedback | frozen policy | difference | Holm p | seeds in the predicted "
          "direction | unlimited learner | gate | reading |", "|---" * 13 + "|"]
    for e in o["primary"]:
        L.append(f"| {e['name']} (predicted {'+' if e['predicted_sign'] > 0 else '-'}) | {e['arm']} | {e['collector']} | "
                 f"{e['measure']} | {e['n']} | {e['feedback']:+.3f} | {e['frozen_policy']:+.3f} | "
                 f"{fmt(e['mean'], e['lo'], e['hi'])} | {e['p_holm']:.2g} | {e['seeds_in_predicted_direction']} | "
                 f"{e.get('unlimited_learner', float('nan')):+.3f} | {'pass' if e['gate'] else 'FAIL'} | {e['reading']} |")
    for m in ("excess", "excess_learner", "excess_logged", "settled_named", "dep_regret", "dep_premature", "dep_retries",
              "dep_looks_before", "on_kl_obs", "kl_int", "col_settled_retries"):
        L += ["", f"## {m} (exploratory)", "", "| arm | collector | seeds | start of training, round 0 | feedback, late | "
              "frozen policy, late | frozen data, late | feedback minus frozen policy | unlimited learner: feedback / frozen | "
              "round-to-round SD: frozen policy / frozen data |", "|---" * 10 + "|"]
        for c in o["cells"]:
            e = c["m"][m]
            g = lambda lp: f"{e[lp]['late'][0]:+.3f}" if lp in e else ""                              # noqa: E731
            r0 = next((e[lp]["round0"] for lp in (FB, FP) if lp in e), float("nan"))
            fb = fmt(*e["fb_minus_fp"][:3]) if "fb_minus_fp" in e else ""
            un = f"{e['unlimited'][FB]:+.3f} / {e['unlimited'][FP]:+.3f}" if "unlimited" in e else ""
            sd = " / ".join("" if e["noise_" + lp] is None else f"{e['noise_' + lp]:.3f}" for lp in (FP, FD))
            L.append(f"| {c['arm']} | {c['collector']} | {c['n']} | {r0:+.3f} | {g(FB)} | {g(FP)} | {g(FD)} | {fb} | {un} | {sd} |")
    L += ["", "## Later rounds that fail the gates (an outcome, not an exclusion): share of model-rounds, rounds 4 to 7", "",
          "| arm | collector | feedback: own data / probes | frozen policy: own data / probes |", "|---|---|---|---|"]
    for c in o["cells"]:
        f = lambda lp: (f"{c['later_incompetent'][lp]['g1_fail']:.2f} / {c['later_incompetent'][lp]['g2_fail']:.2f}"   # noqa: E731
                        if lp in c["later_incompetent"] else "")
        L.append(f"| {c['arm']} | {c['collector']} | {f(FB)} | {f(FP)} |")
    L += ["", "## Regime labels of the feedback runs (secondary description; thresholds checked against neural noise)", "",
          "| arm | collector | error | noise SD (frozen policy) | threshold set by | labels |", "|---" * 6 + "|"]
    for r in o["regimes"]:
        L.append(f"| {r['arm']} | {r['collector']} | {r['measure']} | {r['sigma']:.3f} | {r['threshold_set_by']} | "
                 f"{', '.join(f'{k} {v}' for k, v in sorted(r['labels'].items(), key=lambda t: -t[1]))} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs"); ap.add_argument("--calibration"); ap.add_argument("--population"); ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    if a.calibration:
        res, md = calibration(load(Path(a.calibration)))
        (dest / "calibration.json").write_text(json.dumps(res, indent=1)); (dest / "calibration.md").write_text(md)
    else:
        pop = json.load(open(a.population)) if a.population else None
        res, md = analyse(load(Path(a.runs)), pop)
        (dest / "metrics.json").write_text(json.dumps(res, indent=1)); (dest / "report.md").write_text(md)
        if pop:
            (dest / "population.json").write_text(json.dumps(pop, default=float))
    names = sorted(p.name for p in dest.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (dest / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((dest / n).read_bytes()).hexdigest()}  {n}\n" for n in names))


if __name__ == "__main__":
    main()
