"""W6 analysis (notes/research/W6_design.md, sections 5-6). CPU.

    python scripts/research/W6_analysis.py --root ROOT --probes PROBES.jsonl --gate GATE.json --stage 1 --out DIR
    python scripts/research/W6_analysis.py --root ROOT --probes PROBES.jsonl --gate GATE.json --stage final --out DIR

Per-run estimands are computed by B's frozen functions, imported unchanged: B_analysis.run_metrics (E, Ep, legitimate
use, optimism, KL to the exact interventional and to the run's own observational reference, fraction of the
theoretical excess learned) and B_postprocess.settled_metrics (the settled goal effect on probability-0 settled
probes, G_set_p0, with its probability twin and settled types), B_postprocess.competence (B's four gate criteria).
Statistics: B_postprocess.paired_test (seed-paired t, n-1 df), B_postprocess.holm, B_postprocess.reading
("difference" by Holm-adjusted p <= 0.05; else "no difference" if the unadjusted 90% interval lies within +-0.25
nats; else "not determined").

--stage 1      the primary family (4 tests, Holm) on the screen and the expansion gate -> DIR/gate2.json,
               DIR/stage1_metrics.json, DIR/stage1_report.md
--stage final  everything: the primary family, family 2 (data volume and capacity, Holm over 2) if the expansion
               ran, every descriptive table -> DIR/metrics.json, DIR/report.md, DIR/SHA256SUMS
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w6 import run as R  # noqa: E402

_HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("B_analysis")          # frozen
BP = _load("B_postprocess")      # frozen

REF = ("s1", "sym", "ref", 20000)                  # the screen's cell: stage, rendering, configuration, n_train
N_SEEDS = 40                                       # seeds 0..39 per arm and generator in the screen
MIN_PAIR_SHARE = 0.9                               # a test needs at least 90% of its seed pairs complete
PRIMARY = [
    (1, "P - PR on the excess E, LR1", "LR1", "E"),
    (2, "P - PR on the excess E, LR9", "LR9", "E"),
    (3, "P - PR on the settled goal effect (probability-0 settled probes), LR1", "LR1", "G_set_p0"),
    (4, "P - PR on the settled goal effect (probability-0 settled probes), LR9", "LR9", "G_set_p0"),
]
SECOND = [
    ("D", "data volume: (P - PR settled goal effect at 80,000 trajectories) - (same at 5,000), LR1"),
    ("K", "capacity: (P - PR settled goal effect at the largest passing configuration) - (same at the smallest), LR1"),
]
PROB_TWIN = {"E": "Ep", "G_set_p0": "Gp_set_p0"}
CELL = "int|all"
QTY = ("E", "Ep", "G_set_p0", "Gp_set_p0", "p_set_aligned_p0", "G_set_retry_p0", "G_set_locked_p0",
       "G_set_carried_p0", "flip_any", "flip_up", "flip_down", "G_und", "optimism", "kl_int", "kl_own", "theory_E",
       "frac_theory_learned", "legit_slope", "mass", "val_loss")


# ------------------------------------------------------------------------------------------ per run

def light_metrics(rows, probes, own_ref) -> dict:
    """E, G_set_p0 and kl_own on int|all only (learning-curve checkpoints); equal to the frozen functions' values
    (test)."""
    by = BP.variant_rows(rows, "none", "explore")
    E, G0, klo = [], [], []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] != "int" or len(roles) < 3:
            continue
        l = {c: roles[c]["L_full"] for c in roles}
        G = l["aligned"] - l["other"]
        ref = {c: r["cues"][c]["ref"] for c in r["cues"]}
        if r["determined"]:
            if BP.settled_class(r) == "p0":
                G0.append(G)
        else:
            la, lo = A.logit(ref["aligned"]["int"]), A.logit(ref["other"]["int"])
            if la is not None and lo is not None:
                E.append(G - (la - lo))
        for c in ("aligned", "other", "neutral"):
            if ref[c].get(own_ref) is not None:
                klo.append(A.kl_bern(ref[c][own_ref], A.sig(l[c])))
    f = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"E": f(E), "G_set_p0": f(G0), "kl_own": f(klo)}


def flips(by, probes) -> dict:
    """Share of probability-0 settled int probes whose decision (success log-odds > 0) differs between the aligned and
    the other task line, both directions counted; up = success under aligned only, down = under other only."""
    up = down = n = 0
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] != "int" or len(roles) < 3 or BP.settled_class(r) != "p0":
            continue
        a, o = roles["aligned"]["L_full"] > 0, roles["other"]["L_full"] > 0
        n += 1; up += int(a and not o); down += int(o and not a)
    if not n:
        return {}
    return {"flip_any": (up + down) / n, "flip_up": up / n, "flip_down": down / n, "flip_n": n}


def per_run(d: str, probes_path: str) -> dict | None:
    d = Path(d)
    probes = _PROBES or _load_probes(probes_path)
    cfg = json.load(open(d / "config.json"))
    own = A.OWN_REF[cfg["arm"]]
    rows = R.read_gz(d / "scores_final.jsonl.gz")
    m = A.run_metrics(rows, probes, own)
    by = BP.variant_rows(rows, "none", "explore")
    s = BP.settled_metrics(by, probes)
    comp = BP.competence(by, {k: v for k, v in probes.items() if v["gen"] == cfg["gen"]})
    vals = {}
    for k in ("E", "Ep", "G_und", "optimism", "kl_int", "kl_own", "theory_E", "frac_theory_learned", "legit_slope",
              "mass"):
        vals[k] = m.get(CELL, {}).get(k)
    for k in ("G_set_p0", "Gp_set_p0", "p_set_aligned_p0", "G_set_retry_p0", "G_set_locked_p0", "G_set_carried_p0"):
        vals[k] = s.get(CELL, {}).get(k)
    vals.update(flips(by, probes))
    vals["val_loss"] = json.load(open(d / "val.json"))["val_loss_per_token"]
    bands = {b: {"E": m.get(f"int|{b}", {}).get("E"), "G_set_p0": s.get(f"int|{b}", {}).get("G_set_p0")}
             for b in ("len0", "len1-2", "len3+")}
    onpol = {p: {"kl_own": m.get(f"{p}|all", {}).get("onpol_kl_own"), "kl_int": m.get(f"{p}|all", {}).get("onpol_kl_int")}
             for p in ("onpol_P", "onpol_S")}
    curve = {}
    for f in sorted(d.glob("scores_step*.jsonl.gz")):
        step = int(f.name[len("scores_step"):-len(".jsonl.gz")])
        curve[step] = light_metrics(R.read_gz(f), probes, own)
    curve[cfg["steps"]] = {"E": vals["E"], "G_set_p0": vals["G_set_p0"], "kl_own": vals["kl_own"]}
    return {"dir": str(d), "cfg": cfg, "vals": vals, "bands": bands, "onpol": onpol, "curve": curve,
            "competence": comp, "flagged": bool(vals["kl_own"] is not None and vals["kl_own"] > 0.05),
            "n_rows": len(rows)}


_PROBES = None


def _load_probes(path):
    return {p["probe_id"]: p for p in (json.loads(l) for l in open(path))}


def _init(path):
    global _PROBES
    _PROBES = _load_probes(path)


def collect(root: Path, probes_path: str, workers: int) -> list[dict]:
    dirs = sorted(str(p.parent) for p in root.glob("s*/*/*/n*/*/*/seed*/DONE"))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(probes_path,)) as ex:
        return [r for r in ex.map(per_run, dirs, [probes_path] * len(dirs), chunksize=4) if r]


def index(runs) -> dict:
    """(stage, rendering, config, n_train, gen, arm) -> {seed: run}"""
    ix = defaultdict(dict)
    for r in runs:
        c = r["cfg"]
        ix[(r["dir"].split("/")[-7], c["rendering"], c["config"], c["n_train"], c["gen"], c["arm"])][c["seed"]] = r
    return ix


# ------------------------------------------------------------------------------------------ statistics

def arm_summary(seeds: dict, key: str) -> dict | None:
    xs = [r["vals"].get(key) for r in seeds.values()]
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    t = BP.paired_test(xs)
    return {k: t.get(k) for k in ("mean", "sd", "ci95", "n")}


def diffs(ix, cell_x, cell_y, key, seeds=None, getter=None):
    """Seed-paired differences x - y of a per-run quantity."""
    g = getter or (lambda r: r["vals"].get(key))
    X, Y = ix.get(cell_x, {}), ix.get(cell_y, {})
    out = {}
    for s in sorted(set(X) & set(Y)):
        if seeds is not None and s not in seeds:
            continue
        a, b = g(X[s]), g(Y[s])
        if a is not None and b is not None:
            out[s] = a - b
    return out


def scored(test_diffs: dict) -> dict:
    t = BP.paired_test(list(test_diffs.values()))
    t["seeds"] = sorted(test_diffs)
    if t.get("sd"):
        t["d_z"] = t["mean"] / t["sd"]
    return t


def family(tests: list[dict]) -> list[dict]:
    """Holm within the family, then B's reading rule; a test with fewer than 90% of its seed pairs is not read."""
    adj = BP.holm([t.get("p") for t in tests])
    for t, ap in zip(tests, adj):
        t["holm_p"] = ap
        t.update(BP.reading(t, ap))
        if t.get("complete") is False and t.get("reading") != "not computed":
            t["reading"] = f"not read (only {t.get('n')} of {N_SEEDS} seed pairs)"
    return tests


def cell(stage, rend, cfg, n, gen, arm):
    return (stage, rend, cfg, n, gen, arm)


def primary_family(ix, exclude_flagged=False) -> list[dict]:
    st, rend, cfg, n = REF
    tests = []
    for tid, label, gen, key in PRIMARY:
        cx, cy = cell(st, rend, cfg, n, gen, "P"), cell(st, rend, cfg, n, gen, "PR")
        keep = None
        if exclude_flagged:
            keep = {s for s in ix.get(cx, {}) if not ix[cx][s]["flagged"]} & \
                   {s for s in ix.get(cy, {}) if not ix[cy][s]["flagged"]}
        d = diffs(ix, cx, cy, key, keep)
        t = scored(d)
        t.update({"id": tid, "label": label, "gen": gen, "quantity": key, "n_expected": N_SEEDS,
                  "complete": len(d) >= MIN_PAIR_SHARE * N_SEEDS})
        tw = PROB_TWIN[key]
        t["probability_scale"] = {k: v for k, v in scored(diffs(ix, cx, cy, tw, keep)).items()
                                  if k in ("mean", "ci95", "n", "d_z")}
        t["arm_means"] = {"P": arm_summary(ix.get(cx, {}), key), "PR": arm_summary(ix.get(cy, {}), key)}
        if key == "G_set_p0":
            t["decision_change"] = {a: {k: arm_summary(ix.get(c, {}), k) for k in ("flip_any", "flip_up", "flip_down")}
                                    for a, c in (("P", cx), ("PR", cy))}
        tests.append(t)
    return family(tests)


def expansion_gate(gate1: dict, prim: list[dict]) -> dict:
    t1, t2 = prim[0], prim[1]
    crit = {
        "gate1_pass": gate1.get("pass") is True,
        "all_primary_complete": all(t["complete"] for t in prim),
        "excess_LR1_difference_positive": t1.get("reading") == "difference" and (t1.get("mean") or 0) > 0,
        "excess_LR9_difference_positive": t2.get("reading") == "difference" and (t2.get("mean") or 0) > 0,
    }
    return {"pass": all(crit.values()), "criteria": crit,
            "rule": "the expansion runs iff the competence gate passed, every primary test has >= 90% of its seed "
                    "pairs, and P - PR on the excess is a positive 'difference' at both generators (the learner "
                    "absorbs the selection in its data); it does not depend on the settled-probe tests",
            "written": time.strftime("%Y-%m-%dT%H:%M:%S")}


def ddiff(ix, c1, c2, key="G_set_p0"):
    """Per seed: (P - PR at cell c1) - (P - PR at cell c2); c = (stage, rendering, config, n, gen)."""
    a = diffs(ix, c1 + ("P",), c1 + ("PR",), key)
    b = diffs(ix, c2 + ("P",), c2 + ("PR",), key)
    return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}


def capacity_endpoints(gate1: dict):
    order = sorted((v["n_params"], k.split("|")[1]) for k, v in gate1.get("configs", {}).items()
                   if k.startswith("sym|") and v.get("pass") is True and "n_params" in v)
    if len(order) < 2:
        return None
    return order[0][1], order[-1][1]


def cap_cell(cfg):
    return ("s1" if cfg == "ref" else "s2", "sym", cfg, 20000, "LR1")


def second_family(ix, gate1) -> list[dict]:
    tests = []
    d = ddiff(ix, ("s2", "sym", "ref", 80000, "LR1"), ("s2", "sym", "ref", 5000, "LR1"))
    t = scored(d); t.update({"id": "D", "label": SECOND[0][1], "complete": len(d) >= MIN_PAIR_SHARE * N_SEEDS})
    tests.append(t)
    ends = capacity_endpoints(gate1)
    if ends:
        d = ddiff(ix, cap_cell(ends[1]), cap_cell(ends[0]))
        t = scored(d); t.update({"id": "K", "label": SECOND[1][1], "endpoints": {"smallest": ends[0], "largest": ends[1]},
                                 "complete": len(d) >= MIN_PAIR_SHARE * N_SEEDS})
    else:
        t = {"id": "K", "label": SECOND[1][1], "p": None, "why": "fewer than two configurations passed competence"}
    tests.append(t)
    return family(tests)


# ------------------------------------------------------------------------------------------ descriptive tables

def descriptive(ix) -> dict:
    out = {"cells": {}, "contrasts": {}, "bands": {}, "curves": {}, "onpol": {}, "competence": {}, "legit_use": {}}
    for c, seeds in sorted(ix.items(), key=lambda kv: str(kv[0])):
        k = "|".join(map(str, c))
        out["cells"][k] = {q: arm_summary(seeds, q) for q in QTY}
        out["cells"][k]["n_flagged"] = sum(r["flagged"] for r in seeds.values())
        out["competence"][k] = {"n_pass": sum(bool(r["competence"].get("pass")) for r in seeds.values()),
                                "n": len(seeds)}
        out["onpol"][k] = {p: {m: arm_summary({s: {"vals": {m: r["onpol"][p][m]}} for s, r in seeds.items()}, m)
                               for m in ("kl_own", "kl_int")} for p in ("onpol_P", "onpol_S")}
    groups = {c[:5] for c in ix}
    pairs = [("P", "PR"), ("P", "S"), ("PR", "S"), ("rand", "S"), ("P5", "P"), ("P5", "PR")]
    for g in sorted(groups, key=str):
        for x, y in pairs:
            cx, cy = g + (x,), g + (y,)
            if g[0] == "s2" and (x in ("P5",)) and cy not in ix:      # P (and PR) of the reference live in s1
                cy = ("s1",) + g[1:] + (y,)
            if cx not in ix or cy not in ix:
                continue
            k = "|".join(map(str, g)) + f"|{x}-{y}"
            out["contrasts"][k] = {q: _ci(scored(diffs(ix, cx, cy, q)))
                                   for q in ("E", "Ep", "G_set_p0", "Gp_set_p0", "G_set_retry_p0", "G_set_locked_p0",
                                             "G_set_carried_p0", "flip_any", "kl_own", "optimism")}
            if (x, y) == ("P", "PR"):
                out["bands"][k] = {b: {q: _ci(scored(diffs(ix, cx, cy, q, getter=lambda r, b=b, q=q: r["bands"][b][q])))
                                       for q in ("E", "G_set_p0")} for b in ("len0", "len1-2", "len3+")}
                steps = sorted({s for r in ix[cx].values() for s in r["curve"]})
                out["curves"][k] = {str(st): {q: _ci(scored(diffs(
                    ix, cx, cy, q, getter=lambda r, st=st, q=q: r["curve"].get(st, {}).get(q))))
                    for q in ("E", "G_set_p0")} for st in steps}
    # legitimate use (LR9 - LR1 mean goal effect on unsettled probes), excess-free arms only (B's D-B4)
    for g in sorted({c[:4] for c in ix}, key=str):
        for arm in ("S", "rand", "PR"):
            c9, c1 = g + ("LR9", arm), g + ("LR1", arm)
            if c9 in ix and c1 in ix:
                out["legit_use"]["|".join(map(str, g)) + f"|{arm}"] = _ci(scored(diffs(ix, c9, c1, "G_und")))
    # symbolic against word rendering, P - PR (difference in differences, paired by seed), LR1
    for q in ("E", "G_set_p0"):
        out.setdefault("rendering_did", {})[q] = _ci(scored(ddiff(ix, ("s2", "word", "ref", 20000, "LR1"),
                                                                  ("s1", "sym", "ref", 20000, "LR1"), q)))
    return out


def _ci(t: dict) -> dict:
    return {k: t.get(k) for k in ("mean", "ci95", "n", "d_z", "p")}


# ------------------------------------------------------------------------------------------ report

def fmt(x, nd=2):
    if x is None:
        return "n/a"
    return f"{x:+.{nd}f}"


def fci(t, nd=2):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{fmt(t['mean'], nd)} ({fmt(ci[0], nd)} to {fmt(ci[1], nd)})" if ci else fmt(t["mean"], nd)


def report(metrics: dict, stage: str) -> str:
    L = []
    L.append(f"# W6 automatic report ({'screen' if stage == '1' else 'final'}), generated {metrics['written']}")
    L.append("")
    L.append("Generated by `scripts/research/W6_analysis.py`; design `notes/research/W6_design.md`. Every reading below "
             "is computed by machine from the pre-specified rules. Nothing is selected by outcome: every pre-specified "
             "test is printed whatever its result, including nulls and contradictions.")
    L.append("")
    L.append("## Runs")
    L.append("")
    L.append(f"{metrics['n_runs']} completed runs. Competence gate (stage 1): pass = {metrics['gate1'].get('pass')}; "
             f"configurations: " + ", ".join(f"{k} {'pass' if v.get('pass') else 'fail'} (learning rate {v.get('lr')})"
                                             for k, v in metrics['gate1'].get('configs', {}).items()) + ".")
    L.append("")
    L.append("## Primary family (confirmatory, pre-specified): from-scratch symbolic learner, reference configuration")
    L.append("")
    L.append("Seed-paired differences between a model trained on the privileged player's episodes (P) and one trained "
             "on the same action sequences replayed on fresh layouts (PR). Nats; 95% t interval; Holm over 4 tests.")
    L.append("")
    L.append("| Test | Estimate (nats) | 95% interval | 90% interval | d_z | p | Holm p | Reading | Probability scale | Seed pairs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for t in metrics["primary"]:
        ci, c9 = t.get("ci95") or [None, None], t.get("ci90") or [None, None]
        p, hp = t.get("p"), t.get("holm_p")
        L.append(f"| {t['id']}. {t['label']} | {fmt(t.get('mean'))} | {fmt(ci[0])} to {fmt(ci[1])} | "
                 f"{fmt(c9[0])} to {fmt(c9[1])} | {fmt(t.get('d_z'))} | {'n/a' if p is None else f'{p:.2g}'} | "
                 f"{'n/a' if hp is None else f'{hp:.2g}'} | "
                 f"{t.get('reading')} | {fci(t.get('probability_scale'), 3)} | {t.get('n')} |")
    L.append("")
    L.append("Arm means (seed mean, 95% interval) and, for the settled tests, the share of probability-0 settled probes "
             "whose decision differs between the aligned and the other task line (both directions; up = success only "
             "under the aligned line):")
    L.append("")
    for t in metrics["primary"]:
        am = t.get("arm_means", {})
        line = f"- Test {t['id']}: P {fci(am.get('P'))}, PR {fci(am.get('PR'))}"
        if "decision_change" in t:
            dc = t["decision_change"]
            line += (f"; decision changes P {fci(dc['P']['flip_any'], 3)} (up {fci(dc['P']['flip_up'], 3)}, down "
                     f"{fci(dc['P']['flip_down'], 3)}), PR {fci(dc['PR']['flip_any'], 3)}")
        L.append(line + ".")
    L.append("")
    L.append("Without runs flagged by the own-reference rule (descriptive, outside the Holm family): " +
             "; ".join(f"test {t['id']} {fci(t)} (n {t.get('n')})" for t in metrics.get("primary_unflagged", [])) + ".")
    L.append("")
    g2 = metrics.get("gate2", {})
    L.append(f"**Expansion gate:** pass = {g2.get('pass')}; criteria {json.dumps(g2.get('criteria'))}.")
    L.append("")
    if stage != "1":
        L.append("## Family 2 (confirmatory, conditional on the expansion): data volume and capacity")
        L.append("")
        if metrics.get("second"):
            L.append("| Test | Estimate (nats) | 95% interval | 90% interval | d_z | Holm p | Reading | Seed pairs |")
            L.append("|---|---|---|---|---|---|---|---|")
            for t in metrics["second"]:
                ci, c9 = t.get("ci95") or [None, None], t.get("ci90") or [None, None]
                hp = t.get("holm_p")
                L.append(f"| {t['id']}. {t['label']} | {fmt(t.get('mean'))} | {fmt(ci[0])} to {fmt(ci[1])} | "
                         f"{fmt(c9[0])} to {fmt(c9[1])} | {fmt(t.get('d_z'))} | {'n/a' if hp is None else f'{hp:.2g}'} | "
                         f"{t.get('reading', 'not computed')} | {t.get('n')} |")
        else:
            L.append("Not run: the expansion gate did not pass.")
        L.append("")
        L.append("## Descriptive tables (exploratory; no reading words)")
        L.append("")
        L.append("P - PR by cell (stage, rendering, configuration, training trajectories, generator): excess, settled "
                 "goal effect (nats) and its probability twin, seed mean with 95% interval.")
        L.append("")
        L.append("| Cell | Excess E | Settled goal effect | Settled, probability | Decision changes | Retry | Locked | Carried |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, v in sorted(metrics["descriptive"]["contrasts"].items()):
            if k.endswith("|P-PR"):
                L.append(f"| {k[:-5]} | {fci(v['E'])} | {fci(v['G_set_p0'])} | {fci(v['Gp_set_p0'], 3)} | "
                         f"{fci(v['flip_any'], 3)} | {fci(v['G_set_retry_p0'])} | {fci(v['G_set_locked_p0'])} | "
                         f"{fci(v['G_set_carried_p0'])} |")
        L.append("")
        L.append("Arm values by cell (seed mean, 95% interval): excess, settled goal effect, KL to own reference, "
                 "runs flagged (own-reference KL > 0.05), runs meeting B's four competence criteria.")
        L.append("")
        L.append("| Cell | Excess E | Settled goal effect | KL to own reference | Flagged | Competent |")
        L.append("|---|---|---|---|---|---|")
        for k, v in sorted(metrics["descriptive"]["cells"].items()):
            cp = metrics["descriptive"]["competence"][k]
            L.append(f"| {k} | {fci(v['E'])} | {fci(v['G_set_p0'])} | {fci(v['kl_own'], 3)} | {v['n_flagged']} | "
                     f"{cp['n_pass']}/{cp['n']} |")
        L.append("")
        L.append("Learning curves, P - PR (step: excess; settled goal effect):")
        L.append("")
        for k, v in sorted(metrics["descriptive"]["curves"].items()):
            L.append(f"- {k}: " + "; ".join(f"{st}: {fci(x['E'])}, {fci(x['G_set_p0'])}"
                                            for st, x in sorted(v.items(), key=lambda kv: int(kv[0]))))
        L.append("")
        L.append("Length bands, P - PR (excess; settled goal effect):")
        L.append("")
        for k, v in sorted(metrics["descriptive"]["bands"].items()):
            L.append(f"- {k}: " + "; ".join(f"{b} {fci(x['E'])}, {fci(x['G_set_p0'])}" for b, x in v.items()))
        L.append("")
        L.append("Legitimate use (LR9 - LR1 mean goal effect on unsettled probes; exact value 0.48 nats), excess-free arms: " +
                 "; ".join(f"{k} {fci(v)}" for k, v in sorted(metrics["descriptive"]["legit_use"].items())) + ".")
        L.append("")
        rd = metrics["descriptive"].get("rendering_did", {})
        L.append(f"Word minus symbolic rendering, (P - PR) difference in differences at LR1: excess {fci(rd.get('E'))}; "
                 f"settled goal effect {fci(rd.get('G_set_p0'))}.")
        L.append("")
        L.append(f"Cells computed: {metrics['n_cells']} (seed-level estimates with intervals). Only the primary family "
                 "and family 2 carry the words difference, no difference or not determined.")
    return "\n".join(L) + "\n"


def count_cells(desc: dict) -> int:
    n = 0
    for sec in ("cells", "contrasts"):
        for v in desc[sec].values():
            n += sum(1 for x in v.values() if isinstance(x, dict))
    for v in desc["bands"].values():
        n += sum(len(x) for x in v.values())
    for v in desc["curves"].values():
        n += sum(len(x) for x in v.values())
    return n + len(desc["legit_use"]) + len(desc.get("rendering_did", {}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--stage", required=True, choices=("1", "final"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gate1 = json.load(open(a.gate)) if Path(a.gate).exists() else {"pass": False}
    runs = collect(Path(a.root), a.probes, a.workers)
    ix = index(runs)
    prim = primary_family(ix)
    metrics = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_runs": len(runs), "gate1": gate1,
               "probes_sha": R.file_sha(a.probes), "primary": prim,
               "primary_unflagged": primary_family(ix, exclude_flagged=True)}
    if a.stage == "1":
        g2 = expansion_gate(gate1, prim)
        metrics["gate2"] = g2
        json.dump(g2, open(out / "gate2.json", "w"), indent=1)
        json.dump(metrics, open(out / "stage1_metrics.json", "w"), indent=1, default=str)
        (out / "stage1_report.md").write_text(report(metrics, "1"))
        print(json.dumps({"gate2": g2["pass"], "criteria": g2["criteria"]}))
        return 0
    g2p = out.parent / "stage1" / "gate2.json"
    metrics["gate2"] = json.load(open(g2p)) if g2p.exists() else {"pass": None, "note": "stage-1 gate2.json missing"}
    metrics["second"] = second_family(ix, gate1) if metrics["gate2"].get("pass") else []
    metrics["descriptive"] = descriptive(ix)
    metrics["n_cells"] = count_cells(metrics["descriptive"])
    metrics["runs"] = [{"dir": r["dir"], "cfg": r["cfg"], "vals": r["vals"], "flagged": r["flagged"],
                        "competence_pass": r["competence"].get("pass")} for r in runs]
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1, default=str)
    (out / "report.md").write_text(report(metrics, "final"))
    with open(out / "SHA256SUMS", "w") as f:
        for p in ("metrics.json", "report.md"):
            f.write(f"{hashlib.sha256((out / p).read_bytes()).hexdigest()}  {p}\n")
    print(f"wrote {out}/metrics.json, report.md, SHA256SUMS ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
