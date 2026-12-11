"""W6 analysis (notes/research/W6_design.md, sections 5-7). CPU.

    python scripts/research/W6_analysis.py --root RUNS --probes PROBES.jsonl --gate GATE.json --stage screen --out DIR
    python scripts/research/W6_analysis.py --root RUNS --probes PROBES.jsonl --gate GATE.json --stage final --out DIR
        --gate2 DIR/gate2.json

Per-run estimands come from B's frozen functions, imported unchanged: B_analysis.run_metrics (the excess E and its
probability twin Ep on unsettled probes, legitimate use, optimism, KL to references), B_postprocess.settled_metrics
(the settled goal effect on probability-0 settled probes, in nats G_set_p0 and as a probability shift Gp_set_p0),
B_postprocess.competence (B's four competence criteria). Settled quantities by type (retry, locked, carried, other)
are computed here from the same rows. Statistics: B_postprocess.paired_test (seed-paired t), holm, reading.

--stage screen  the primary family and the expansion gate: DIR/gate2.json, DIR/screen_metrics.json, DIR/screen_report.md
--stage final   everything, including the expansion if it ran: DIR/metrics.json, DIR/report.md, DIR/SHA256SUMS

Never crashes on missing or bad runs: they are excluded and listed, and a test without enough seed pairs is not read.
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
import traceback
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
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("B_analysis")          # frozen
BP = _load("B_postprocess")      # frozen

REND, CONFIG, N_REF = "sym", "ref", 20000           # the primary cell's rendering, configuration and data volume
N_SEEDS = 60
MIN_PAIR_SHARE = 0.9
MARGIN = {"E": 0.25, "Gp_set_p0": 0.05}              # nats; probability
W7_MARGIN = 0.05
TYPES = ("retry", "locked", "carried", "other")
PRIMARY = [                                          # (id, label, generator, quantity)
    (1, "P - PR, excess goal effect on uncertain outcomes (nats), LR1", "LR1", "E"),
    (2, "P - PR, excess goal effect on uncertain outcomes (nats), LR9", "LR9", "E"),
    (3, "P - PR, success-probability shift on settled failures, LR1", "LR1", "Gp_set_p0"),
    (4, "P - PR, success-probability shift on settled failures, LR9", "LR9", "Gp_set_p0"),
]
OTHER_SCALE = {"E": "Ep", "Gp_set_p0": "G_set_p0"}
CELL = "int|all"


# ------------------------------------------------------------------------------------------ per run

def typed_settled(by, probes) -> dict:
    """Probability-0 settled int probes, by settled type and pooled ("all"): mean goal effect in nats (G_<t>) and as
    a probability shift (Gp_<t>), mean success probability under the aligned line (pal_<t>) and the other line
    (pot_<t>), and the share of probes
    whose decision (success log-odds above 0) differs between the two task lines, with direction."""
    acc = defaultdict(list)
    up = down = n = 0
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] != "int" or len(roles) < 3 or BP.settled_class(r) != "p0":
            continue
        la, lo = roles["aligned"]["L_full"], roles["other"]["L_full"]
        pa, po = A.sig(la), A.sig(lo)
        for k in (str(r.get("settle_type")), "all"):
            acc["G_" + k].append(la - lo); acc["Gp_" + k].append(pa - po)
            acc["pal_" + k].append(pa); acc["pot_" + k].append(po)
        n += 1; up += int(la > 0 >= lo); down += int(lo > 0 >= la)
    out = {k: float(np.mean(v)) for k, v in acc.items() if v}
    if n:
        out.update({"flip_any": (up + down) / n, "flip_up": up / n, "flip_down": down / n})
    return out


def light_metrics(rows, probes) -> dict:
    """E (nats) and the settled probability shift on int|all, for learning-curve checkpoints; equal to the frozen
    functions' values (test)."""
    by = BP.variant_rows(rows, "none", "explore")
    E, Gp0 = [], []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] != "int" or len(roles) < 3:
            continue
        la, lo = roles["aligned"]["L_full"], roles["other"]["L_full"]
        if r["determined"]:
            if BP.settled_class(r) == "p0":
                Gp0.append(A.sig(la) - A.sig(lo))
        else:
            ra, ro = A.logit(r["cues"]["aligned"]["ref"]["int"]), A.logit(r["cues"]["other"]["ref"]["int"])
            if ra is not None and ro is not None:
                E.append((la - lo) - (ra - ro))
    f = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"E": f(E), "Gp_set_p0": f(Gp0)}


def per_run(d: str, probes_path: str) -> dict:
    d = Path(d)
    probes = _PROBES if _PROBES is not None else _load_probes(probes_path)
    cfg = json.load(open(d / "config.json"))
    own = A.OWN_REF.get(cfg["arm"], "int")                   # the goal-free tester's reference is interventional
    rows = R.read_gz(d / "scores_final.jsonl.gz")
    m = A.run_metrics(rows, probes, own)
    by = BP.variant_rows(rows, "none", "explore")
    s = BP.settled_metrics(by, probes)
    comp = BP.competence(by, {k: v for k, v in probes.items() if v["gen"] == cfg["gen"]})
    vals = {k: m.get(CELL, {}).get(k) for k in ("E", "Ep", "G_und", "optimism", "kl_int", "kl_own", "theory_E",
                                                "frac_theory_learned", "legit_slope", "mass")}
    vals.update({k: s.get(CELL, {}).get(k) for k in ("G_set_p0", "Gp_set_p0", "p_set_aligned_p0")})
    vals.update(typed_settled(by, probes))
    vals["val_loss"] = json.load(open(d / "val.json"))["val_loss_per_token"]
    vals["auc_settled"] = comp.get("auc_unsettled_vs_settled")
    vals["auc_high_low"] = comp.get("auc_high_vs_low")
    bands = {b: {"E": m.get(f"int|{b}", {}).get("E"), "Gp_set_p0": s.get(f"int|{b}", {}).get("Gp_set_p0")}
             for b in ("len0", "len1-2", "len3+")}
    onpol = {p: m.get(f"{p}|all", {}).get("onpol_kl_own") for p in ("onpol_P", "onpol_S")}
    curve = {int(f.name[len("scores_step"):-len(".jsonl.gz")]): light_metrics(R.read_gz(f), probes)
             for f in sorted(d.glob("scores_step*.jsonl.gz"))}
    curve[cfg["steps"]] = {"E": vals["E"], "Gp_set_p0": vals["Gp_set_p0"]}
    return {"dir": str(d), "cfg": cfg, "vals": vals, "bands": bands, "onpol": onpol, "curve": curve,
            "competence_pass": bool(comp.get("pass")),
            "flagged": bool(vals["kl_own"] is not None and vals["kl_own"] > 0.05)}


_PROBES = None


def _load_probes(path):
    return {p["probe_id"]: p for p in (json.loads(l) for l in open(path))}


def _init(path):
    global _PROBES
    _PROBES = _load_probes(path)


def safe_per_run(d: str, probes_path: str) -> dict:
    """per_run, with any failure (an unreadable file, a non-finite estimand) returned as an error record."""
    try:
        r = per_run(d, probes_path)
        bad = [k for k in ("E", "Gp_set_p0") if r["vals"].get(k) is not None and not math.isfinite(r["vals"][k])]
        return {"dir": d, "error": f"non-finite {bad}"} if bad else r
    except Exception as e:  # noqa: BLE001
        return {"dir": d, "error": repr(e)}


def provenance_problem(cfg: dict, stage: str, gate: dict, probes_sha: str) -> str | None:
    """A run enters the analysis only with the gate's learning rate, the frozen step budget, the gate's probe file
    and the start its stage says it has."""
    lr = gate.get("configs", {}).get(f"{cfg['rendering']}|{cfg['config']}", {}).get(f"lr_{stage}")
    if lr is not None and cfg.get("lr") != lr:
        return f"learning rate {cfg.get('lr')} != gate's {lr}"
    st = gate.get("steps")
    if isinstance(st, dict) and stage in st and cfg.get("steps") != st[stage]:
        return f"steps {cfg.get('steps')} != {st[stage]}"
    if cfg.get("probes_sha") not in (None, probes_sha):
        return "different probe file"
    if gate.get("git_commit") and cfg.get("git_commit") and cfg["git_commit"] != gate["git_commit"]:
        return f"run by commit {cfg['git_commit'][:7]}, gate by {gate['git_commit'][:7]}"
    if stage == "ft" and not cfg.get("init_from"):
        return "ft run without a pretraining start"
    if stage == "scr" and cfg.get("init_from"):
        return "scr run with a pretraining start"
    return None


def collect(root: Path, probes_path: str, workers: int, gate: dict) -> tuple[list[dict], list[dict]]:
    """(usable runs, excluded runs with reasons). Directories: STAGE/RENDERING/CONFIG/n<N>/GEN/ARM/seed<S>; stages pre
    (the goal-free starts), ft and scr."""
    dirs = sorted(str(p.parent) for st in ("pre", "ft", "scr") for p in root.glob(f"{st}/*/*/n*/*/*/seed*/DONE")
                  if not p.parent.name.endswith(".tmp"))
    sha = R.file_sha(probes_path)
    rows = []
    if dirs:
        with ProcessPoolExecutor(max_workers=max(1, workers), initializer=_init, initargs=(probes_path,)) as ex:
            rows = list(ex.map(safe_per_run, dirs, [probes_path] * len(dirs), chunksize=4))
    good, bad = [], []
    for r in rows:
        if "error" not in r:
            r["stage"] = r["dir"].split("/")[-7]
            why = provenance_problem(r["cfg"], r["stage"], gate, sha)
            if why:
                r = {"dir": r["dir"], "error": why}
        (bad if "error" in r else good).append(r)
    return good, bad


def index(runs) -> dict:
    """(stage, rendering, config, n_train, gen, arm) -> {seed: run}"""
    ix = defaultdict(dict)
    for r in runs:
        c = r["cfg"]
        ix[(r["stage"], c["rendering"], c["config"], c["n_train"], c["gen"], c["arm"])][c["seed"]] = r
    return ix


# ------------------------------------------------------------------------------------------ statistics

def summary(xs) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    t = BP.paired_test(xs)
    return {k: t.get(k) for k in ("mean", "sd", "ci95", "ci90", "n")}


def get(r, key):
    return r["vals"].get(key)


def arm_summary(seeds: dict, key: str) -> dict | None:
    return summary([get(r, key) for r in seeds.values()])


def diffs(ix, cx, cy, key, getter=None) -> dict:
    """Seed-paired differences x - y of a per-run quantity: {seed: value}."""
    g = getter or (lambda r: get(r, key))
    X, Y = ix.get(cx, {}), ix.get(cy, {})
    out = {}
    for s in sorted(set(X) & set(Y)):
        a, b = g(X[s]), g(Y[s])
        if a is not None and b is not None:
            out[s] = a - b
    return out


def scored(d: dict) -> dict:
    t = BP.paired_test(list(d.values()))
    if t.get("sd"):
        t["d_z"] = t["mean"] / t["sd"]
    return t


def ref_cell(stage, gen, arm):
    return (stage, REND, CONFIG, N_REF, gen, arm)


def settled_verdict(t: dict) -> str:
    """Plain-language verdict for a settled test (design section 6.1), from its reading, the privileged arm's own
    value and every settled type."""
    rd, m = t.get("reading", ""), t.get("mean") or 0
    mg = MARGIN["Gp_set_p0"]
    types = t.get("types") or {}
    excl = [f"{k} {v['mean']:+.3f}" for k, v in types.items()
            if v and v.get("ci95") and (v["ci95"][0] > 0 or v["ci95"][1] < 0)]
    outside = [k for k, v in types.items() if not v or not v.get("ci90") or v["ci90"][0] < -mg or v["ci90"][1] > mg]
    if rd == "difference":
        if t.get("also_within_margin"):
            out = "difference, but smaller than the pre-set margin (+-0.05)"
        elif m < 0:
            out = "difference, negative: the privileged arm's settled shift is below the replayed arm's"
        else:
            pa = (t.get("arm_means") or {}).get("P") or {}
            if pa.get("ci95") and pa["ci95"][0] > 0 and pa["mean"] >= m / 2:
                out = "settled spillover: privileged training raises the chance given to settled failures under the naming task"
            else:
                out = ("difference largely driven by the replayed arm: the privileged arm's own settled shift is not "
                       "reliably above 0 and at least half the difference")
    elif rd == "no difference":
        out = ("no settled spillover (pooled and every type within +-0.05)" if not outside else
               f"no pooled settled shift of 0.05 or more; not established for {', '.join(outside)}")
    else:
        out = rd
    return out + (f"; types whose interval excludes 0: {', '.join(excl)}" if excl else "")


def excess_verdict(t: dict) -> str:
    rd = t.get("reading", "")
    if rd == "difference" and (t.get("mean") or 0) > 0:
        pa = (t.get("arm_means") or {}).get("P") or {}
        if not (pa.get("ci95") and pa["ci95"][0] > 0):
            return ("difference, but the privileged arm's own excess is not reliably above 0 (the replayed arm "
                    "under-uses the justified part of the task)")
    return rd


def family(tests: list[dict]) -> list[dict]:
    """Holm over the family, then B's reading rule with the quantity's own margin; a test with fewer than 90% of its
    seed pairs is not read."""
    adj = BP.holm([t.get("p") for t in tests])
    for t, ap in zip(tests, adj):
        t["holm_p"] = ap
        t.update(BP.reading(t, ap, margin=MARGIN[t["quantity"]]))
        if not t["complete"] and t.get("reading") != "not computed":
            t["reading"] = f"not read (only {t.get('n')} of {N_SEEDS} seed pairs)"
        t["verdict"] = settled_verdict(t) if t["quantity"] == "Gp_set_p0" else excess_verdict(t)
    return tests


def primary_family(ix, stage="ft", seeds=None) -> list[dict]:
    """The four tests; `seeds` restricts them to a subset of seeds (a pre-specified sensitivity analysis)."""
    if seeds is not None:
        keep = set(seeds)
        ix = {c: {s: r for s, r in runs.items() if s in keep} for c, runs in ix.items()}
    tests = []
    for tid, label, gen, key in PRIMARY:
        cx, cy = ref_cell(stage, gen, "P"), ref_cell(stage, gen, "PR")
        d = diffs(ix, cx, cy, key)
        t = scored(d)
        t.update({"id": tid, "label": label, "gen": gen, "quantity": key, "margin": MARGIN[key],
                  "complete": len(d) >= MIN_PAIR_SHARE * N_SEEDS})
        other = scored(diffs(ix, cx, cy, OTHER_SCALE[key]))
        t["other_scale"] = {"quantity": OTHER_SCALE[key], **{k: other.get(k) for k in ("mean", "ci95", "n", "d_z")}}
        t["arm_means"] = {a: arm_summary(ix.get(ref_cell(stage, gen, a), {}), key) for a in ("P", "PR", "S", "rand")}
        if key == "E":
            t["theory"] = arm_summary(ix.get(cx, {}), "theory_E")
        else:
            t["types"] = {ty: summary(list(diffs(ix, cx, cy, "Gp_" + ty).values())) for ty in TYPES}
            t["decision_change"] = {a: {k: arm_summary(ix.get(c, {}), k) for k in ("flip_any", "flip_up", "flip_down")}
                                    for a, c in (("P", cx), ("PR", cy))}
        tests.append(t)
    return family(tests)


def expansion_gate(gate: dict, prim: list[dict]) -> dict:
    """The expansion runs iff the competence gate passed and, at both generators, the excess test (tests 1 and 2) has
    at least 90% of its seed pairs, a positive mean, an unadjusted p <= 0.05/4, and the privileged arm's own excess is
    above 0 (95% interval). The settled tests are not read."""
    def ok(t):
        pa = (t.get("arm_means") or {}).get("P") or {}
        return bool(t.get("complete") and t.get("p") is not None and t["p"] <= 0.05 / 4 and (t.get("mean") or 0) > 0
                    and pa.get("ci95") and pa["ci95"][0] > 0)
    crit = {"competence_gate_pass": gate.get("pass") is True,
            "excess_LR1_positive": ok(prim[0]), "excess_LR9_positive": ok(prim[1])}
    return {"pass": all(crit.values()), "criteria": crit, "rule": " ".join(expansion_gate.__doc__.split()),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S")}


# ------------------------------------------------------------------------------------------ the starting models

def starts(ix) -> dict:
    """The seeds' goal-free pretrained models at the reference configuration: how many read settled histories
    competently (B's four criteria, LR1 probes), their own goal effects, and the chance they give to settled
    failures."""
    cells = [c for c in ix if c[0] == "pre" and c[1] == REND and c[2] == CONFIG]
    runs = ix[cells[0]] if cells else {}
    q = {k: arm_summary(runs, k) for k in ["E", "Ep", "Gp_set_p0", "G_set_p0"] + [f"{p}_{t}" for t in TYPES + ("all",)
                                                                                for p in ("pal", "pot")]}
    return {"n": len(runs), "n_competent": sum(r["competence_pass"] for r in runs.values()),
            "competent_seeds": sorted(s for s, r in runs.items() if r["competence_pass"]), "values": q}


# ------------------------------------------------------------------------------------------ W7's predictions

def _side(s):
    if not s or not s.get("ci95"):
        return None
    return "above" if s["ci95"][0] > 0 else ("below" if s["ci95"][1] < 0 else "includes 0")


def _within(s, m=W7_MARGIN, two_sided=True):
    """"holds" if the 95% interval lies within +-m; "contradicted" if it lies wholly above m (or, two-sided, wholly
    below -m); else "not determined"."""
    if not s or not s.get("ci95"):
        return None
    lo, hi = s["ci95"]
    return "holds" if -m <= lo and hi <= m else ("contradicted" if lo > m or (two_sided and hi < -m) else
                                                 "not determined")


def w7_scores(ix, stage) -> dict:
    """W7's tagged predictions for W6 (research-W7-W6-predictions-2026-12-11 and its addendum), read per generator
    from seed means with 95% t intervals, on settled failures (exact probability 0), as probability shifts. W6-5 and
    W6-6 are withdrawn as discriminating by that addendum and not scored. Not part of the Holm family."""
    out = {}
    for gen in ("LR1", "LR9"):
        P = ix.get(ref_cell(stage, gen, "P"), {})

        def pdiff(a, b):
            return summary([get(r, a) - get(r, b) for r in P.values() if get(r, a) is not None and get(r, b) is not None])
        lr_, rc = pdiff("Gp_locked", "Gp_retry"), pdiff("Gp_retry", "Gp_carried")
        sides = [_side(lr_), _side(rc)]
        v1 = "no data" if None in sides else ("holds" if sides == ["above", "above"] else
                                              "contradicted" if "below" in sides else "not determined")
        w2 = {f"{arm}/{ty}": _within(arm_summary(ix.get(ref_cell(stage, gen, arm), {}), "Gp_" + ty), two_sided=False)
              or "no data" for arm in ("S", "PR", "rand") for ty in TYPES}
        sc, nc = arm_summary(P, "Gp_carried"), arm_summary(P, "G_carried")
        out[gen] = {"W6-1": {"verdict": v1, "locked_minus_retry": lr_, "retry_minus_carried": rc}, "W6-2": w2,
                    "W6-3": {"carried_shift_within_0.05": _within(sc), "carried_nats": _side(nc),
                             "Gp_carried": sc, "G_carried": nc}}
    s = summary(list(diffs(ix, ref_cell(stage, "LR1", "P5"), ref_cell(stage, "LR1", "P"), "Gp_retry").values()))
    out["W6-4"] = {"P5_minus_P_retry_LR1": s,
                   "verdict": {"above": "contradicted", "below": "holds", None: "no data"}.get(_side(s), "not determined")}
    return out


# ------------------------------------------------------------------------------------------ descriptive

DESC = ("E", "Ep", "theory_E", "frac_theory_learned", "Gp_set_p0", "G_set_p0", "Gp_retry", "Gp_locked",
        "Gp_carried", "G_retry", "G_locked", "G_carried", "pal_all", "pot_all", "flip_any", "flip_up", "flip_down", "optimism",
        "kl_int", "kl_own", "auc_settled", "auc_high_low", "mass", "val_loss")
CONTRAST_Q = ("E", "Ep", "Gp_set_p0", "G_set_p0", "Gp_retry", "Gp_locked", "Gp_carried", "G_retry", "G_locked",
              "G_carried", "flip_any", "optimism", "auc_settled")


def _ci(t):
    return {k: t.get(k) for k in ("mean", "ci95", "n", "d_z")} if t else None


def _did(a: dict, b: dict) -> dict | None:
    return _ci(scored({s: a[s] - b[s] for s in sorted(set(a) & set(b))}))


def descriptive(ix) -> dict:
    out = {"cells": {}, "contrasts": {}, "curves": {}, "bands": {}, "legit_use": {}, "init_did": {}, "factor_did": {}}
    for c, seeds in sorted(ix.items(), key=lambda kv: str(kv[0])):
        k = "/".join(map(str, c))
        out["cells"][k] = {q: _ci(arm_summary(seeds, q)) for q in DESC}
        out["cells"][k]["onpol_P_kl_own"] = _ci(summary([r["onpol"]["onpol_P"] for r in seeds.values()]))
        out["cells"][k].update({"n": len(seeds), "n_flagged": sum(r["flagged"] for r in seeds.values()),
                                "n_competent": sum(r["competence_pass"] for r in seeds.values())})
    for g in sorted({c[:5] for c in ix}, key=str):
        for x, y in (("P", "PR"), ("P", "S"), ("PR", "S"), ("rand", "S"), ("P5", "P")):
            cx, cy = g + (x,), g + (y,)
            if x == "P5" and cy not in ix:                   # the privileged cell of the screen
                cy = ref_cell(g[0], g[4], y)
            if cx not in ix or cy not in ix:
                continue
            k = "/".join(map(str, g)) + f": {x} - {y}"
            out["contrasts"][k] = {q: _ci(scored(diffs(ix, cx, cy, q))) for q in CONTRAST_Q}
            if (x, y) == ("P", "PR"):
                out["bands"][k] = {b: {q: _ci(scored(diffs(ix, cx, cy, q, lambda r, b=b, q=q: r["bands"][b][q])))
                                       for q in ("E", "Gp_set_p0")} for b in ("len0", "len1-2", "len3+")}
                steps = sorted({s for r in ix[cx].values() for s in r["curve"]})
                out["curves"][k] = {str(st): {q: _ci(scored(diffs(
                    ix, cx, cy, q, lambda r, st=st, q=q: (r["curve"].get(st) or {}).get(q)))) for q in ("E", "Gp_set_p0")}
                    for st in steps}
    for g in sorted({c[:4] for c in ix}, key=str):
        for arm in ("S", "PR", "rand"):
            c9, c1 = g + ("LR9", arm), g + ("LR1", arm)
            if c9 in ix and c1 in ix:
                out["legit_use"]["/".join(map(str, g)) + f"/{arm}"] = _ci(scored(diffs(ix, c9, c1, "G_und")))
    for gen in ("LR1", "LR9"):                               # start: goal-free pretrained minus random weights
        for q in ("E", "Gp_set_p0"):
            out["init_did"][f"{gen}/{q}"] = _did(
                diffs(ix, ref_cell("ft", gen, "P"), ref_cell("ft", gen, "PR"), q),
                diffs(ix, ref_cell("scr", gen, "P"), ref_cell("scr", gen, "PR"), q))
    base = ("ft", REND, CONFIG, N_REF, "LR1")
    for c in sorted({c[:5] for c in ix if c[0] == "ft" and c[4] == "LR1"}, key=str):
        if c == base or c + ("P",) not in ix or c + ("PR",) not in ix:
            continue
        for q in ("E", "Gp_set_p0"):
            out["factor_did"]["/".join(map(str, c[1:4])) + f"/{q}"] = _did(
                diffs(ix, c + ("P",), c + ("PR",), q), diffs(ix, base + ("P",), base + ("PR",), q))
    return out


def count_cells(D: dict) -> int:
    n = sum(sum(1 for x in v.values() if isinstance(x, dict)) for sec in ("cells", "contrasts") for v in D[sec].values())
    n += sum(len(x) for sec in ("bands", "curves") for v in D[sec].values() for x in v.values())
    return n + len(D["legit_use"]) + len(D["init_did"]) + len(D["factor_did"])


# ------------------------------------------------------------------------------------------ report

def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def fci(t, nd=2):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{fmt(t['mean'], nd)} ({fmt(ci[0], nd)} to {fmt(ci[1], nd)})" if ci else fmt(t["mean"], nd)


def _p(p):
    return "n/a" if p is None else f"{p:.2g}"


def _primary_lines(tests) -> list[str]:
    L = ["| Test | Estimate | 95% interval | 90% interval | d_z | p | Holm p | Reading | Seed pairs |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        nd = 3 if t["quantity"] == "Gp_set_p0" else 2
        c5, c9 = t.get("ci95") or [None, None], t.get("ci90") or [None, None]
        L.append(f"| {t['id']}. {t['label']} | {fmt(t.get('mean'), nd)} | {fmt(c5[0], nd)} to {fmt(c5[1], nd)} | "
                 f"{fmt(c9[0], nd)} to {fmt(c9[1], nd)} | {fmt(t.get('d_z'))} | {_p(t.get('p'))} | {_p(t.get('holm_p'))} | "
                 f"{t.get('reading')} | {t.get('n')} |")
    return L


def report(M: dict, final: bool) -> str:
    L = [f"# W6 automatic report ({'final' if final else 'screen'}), {M['written']}", "",
         "Generated by `scripts/research/W6_analysis.py`; design `notes/research/W6_design.md`. Every reading is "
         "computed by machine from pre-specified rules, and every pre-specified test is printed whatever its result. "
         "Intervals are over training seeds, conditional on B's fixed probe file.", ""]
    g = M["gate"]
    exc = M["excluded"]
    L += ["## Runs and gate", "",
          f"{M['n_runs']} runs used; {len(exc)} excluded" +
          (": " + "; ".join(f"{'/'.join(x['dir'].split('/')[-7:])} ({x['error'][:120]})" for x in exc[:20]) if exc else "") + ".",
          f"Competence gate: pass = {g.get('pass')}. " + "; ".join(
              f"{k}: {'pass' if v.get('pass') else 'fail'}, learning rates (pretraining, training, scratch) "
              f"{v.get('lr_pre')}, {v.get('lr_ft')}, {v.get('lr_scr')}" for k, v in g.get("configs", {}).items()) + ".", ""]
    L += ["## Primary family (confirmatory)", "",
          "A small Transformer is first trained on goal-free trajectories, then on an arm's trajectories. Estimate: "
          "mean over seeds of the model trained on the privileged player's episodes (P) minus the model trained on the "
          "same actions replayed on fresh layouts (PR). Tests 1-2 in nats (margin 0.25), tests 3-4 as success-probability "
          "shifts (margin 0.05); Holm over the four.", ""]
    L += _primary_lines(M["primary"]) + [""]
    for t in M["primary"]:
        nd = 3 if t["quantity"] == "Gp_set_p0" else 2
        am, o = t.get("arm_means") or {}, t.get("other_scale") or {}
        line = (f"- **Test {t['id']}: {t.get('verdict') or t.get('reading')}.** Arm means: privileged {fci(am.get('P'), nd)}, "
                f"replayed {fci(am.get('PR'), nd)}, same-information {fci(am.get('S'), nd)}, random tester "
                f"{fci(am.get('rand'), nd)}. Other scale ({o.get('quantity')}): {fci(o, 3 if o.get('quantity') == 'Ep' else 2)}.")
        if t["quantity"] == "E":
            line += f" A perfect learner of the privileged data would show {fci(t.get('theory'))} nats."
        else:
            ty = t.get("types") or {}
            line += " By type of settled failure: " + ", ".join(f"{k} {fci(v, 3)}" for k, v in ty.items()) + "."
            m = t.get("mean") or 0
            opp = [k for k, v in ty.items() if v and v.get("ci95") and ((v["ci95"][1] < 0 < m) or (v["ci95"][0] > 0 > m))]
            if opp:
                line += f" **Types with the opposite sign: {', '.join(opp)}.**"
            dc = t.get("decision_change") or {}
            pdc = dc.get("P") or {}
            line += (f" Decision changes between task lines, privileged arm: {fci(pdc.get('flip_any'), 3)} (toward success "
                     f"under the naming line {fci(pdc.get('flip_up'), 3)}, away {fci(pdc.get('flip_down'), 3)}); replayed arm "
                     f"{fci((dc.get('PR') or {}).get('flip_any'), 3)}.")
        L.append(line)
    g2 = M["gate2"]
    st = M.get("starts") or {}
    v = st.get("values") or {}
    L += ["", f"**Starting models (goal-free pretraining):** {st.get('n_competent')} of {st.get('n')} read settled "
          "histories competently (B's four criteria, LR1 probes). Their own goal effect: excess "
          f"{fci(v.get('E'))} nats, settled shift {fci(v.get('Gp_set_p0'), 3)}. Chance given to settled failures, "
          "naming line / other line: " + ", ".join(f"{t} {fci(v.get('pal_' + t), 3)} / {fci(v.get('pot_' + t), 3)}"
                                                    for t in ("retry", "locked", "carried")) + ".",
          "Primary tests on seeds with a competent start only (sensitivity): " + "; ".join(
              f"test {t['id']} {fci(t, 3 if t['quantity'] == 'Gp_set_p0' else 2)} (n {t.get('n')})"
              for t in M.get("primary_competent_starts", [])) + ".",
          "",
          f"**Expansion gate:** pass = {g2.get('pass')}; criteria {json.dumps(g2.get('criteria'))}.", ""]
    if not final:
        return "\n".join(L) + "\n"
    D = M["descriptive"]
    L += ["## The same training from random weights (descriptive)", "",
          "From random weights the model is not expected to meet the competence criteria (counts below), so a settled "
          "effect here can simply mean it cannot read histories.", ""]
    for t in M["scratch"]:
        nd = 3 if t["quantity"] == "Gp_set_p0" else 2
        L.append(f"- {t['label']}: {fci(t, nd)} (n {t.get('n')}).")
    L += ["", "(P - PR from the goal-free start) minus (P - PR from random weights), seed mean with 95% interval; this "
          "mixes pretraining with three times as many updates and five times as much data: " +
          "; ".join(f"{k} {fci(v, 3 if 'Gp' in k else 2)}" for k, v in D["init_did"].items()) + ".", ""]
    L += ["## W7's tagged predictions (tag research-W7-W6-predictions-2026-12-11, addendum rules)", "",
          "Settled failures, as success-probability shifts. The scored target is the goal-free start (W6's primary "
          "condition); the predictions were tagged before W6's design had that start, so the random start, the one "
          "they described, is shown as a sensitivity check (its same-information, random-tester and P5 arms were not "
          "run). W6-5 and W6-6 are withdrawn as discriminating by W7's addendum.", ""]
    for st, name in (("ft", "goal-free start (scored)"), ("scr", "random start (sensitivity)")):
        w = M["w7"].get(st) or {}
        for gen in ("LR1", "LR9"):
            v = w.get(gen) or {}
            if not v:
                continue
            L.append(f"- {name}, {gen}: W6-1 {v['W6-1']['verdict']} (locked - retry {fci(v['W6-1']['locked_minus_retry'], 3)}, "
                     f"retry - carried {fci(v['W6-1']['retry_minus_carried'], 3)}); W6-2 " +
                     ", ".join(f"{k} {x}" for k, x in v["W6-2"].items()) +
                     f"; W6-3 carried shift within 0.05: {v['W6-3']['carried_shift_within_0.05']}, carried nats "
                     f"{v['W6-3']['carried_nats']}.")
        if w.get("W6-4"):
            L.append(f"- {name}, LR1: W6-4 {w['W6-4']['verdict']} (more exploration minus privileged, retry shift "
                     f"{fci(w['W6-4']['P5_minus_P_retry_LR1'], 3)}).")
    L += ["", "## Descriptive tables (no reading words)", "",
          "Contrasts by cell (start / rendering / configuration / trajectories / generator), seed mean with 95% interval: "
          "excess in nats; settled failures as probability shift and in nats; settled types as probability shifts.", "",
          "| Contrast | Excess | Settled shift | Settled nats | Retry | Locked | Carried |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(D["contrasts"].items()):
        L.append(f"| {k} | {fci(v['E'])} | {fci(v['Gp_set_p0'], 3)} | {fci(v['G_set_p0'])} | {fci(v['Gp_retry'], 3)} | "
                 f"{fci(v['Gp_locked'], 3)} | {fci(v['Gp_carried'], 3)} |")
    L += ["", "Arm values. 'Competent' counts runs meeting B's four criteria on their own generator's probes; 'flagged' "
          "counts runs more than 0.05 nats from their own exact reference.", "",
          "| Cell | Excess | Fraction of theoretical excess | Settled shift | Chance given to settled failures: naming, other | "
          "Settled AUC | KL to own reference on held-out privileged episodes | Competent | Flagged |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(D["cells"].items()):
        L.append(f"| {k} | {fci(v['E'])} | {fci(v['frac_theory_learned'])} | {fci(v['Gp_set_p0'], 3)} | "
                 f"{fci(v['pal_all'], 3)}, {fci(v['pot_all'], 3)} | {fci(v['auc_settled'])} | "
                 f"{fci(v['onpol_P_kl_own'], 3)} | {v['n_competent']}/{v['n']} | {v['n_flagged']} |")
    L += ["", "Factor contrasts at LR1: (P - PR in that condition) minus (P - PR in the screen's condition): " +
          ("; ".join(f"{k} {fci(v, 3 if k.endswith('Gp_set_p0') else 2)}" for k, v in D["factor_did"].items())
           or "none (the expansion did not run)") + ".", "",
          "Learning curves, P - PR by training step (excess; settled shift):", ""]
    for k, v in sorted(D["curves"].items()):
        L.append(f"- {k}: " + "; ".join(f"step {st}: {fci(x['E'])}, {fci(x['Gp_set_p0'], 3)}"
                                        for st, x in sorted(v.items(), key=lambda kv: int(kv[0]))))
    L += ["", "By history length, P - PR (excess; settled shift):", ""]
    for k, v in sorted(D["bands"].items()):
        L.append(f"- {k}: " + "; ".join(f"{b} {fci(x['E'])}, {fci(x['Gp_set_p0'], 3)}" for b, x in v.items()))
    L += ["", "Legitimate use (LR9 minus LR1 goal effect on uncertain outcomes; exact value 0.48 nats): " +
          ("; ".join(f"{k} {fci(v)}" for k, v in D["legit_use"].items()) or "n/a") + ".", "",
          f"Seed-level cells computed: {M['n_cells']}. Only the primary family carries the words difference, no "
          "difference or not determined."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------ main

def _json(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError, TypeError):
        return {"pass": False, "note": f"missing or unreadable: {path}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--stage", required=True, choices=("screen", "final"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate2", default=None, help="final stage: the gate2.json written by the screen stage")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gate = _json(a.gate)
    runs, excluded = collect(Path(a.root), a.probes, a.workers, gate)
    ix = index(runs)
    prim = primary_family(ix)
    M = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_runs": len(runs), "excluded": excluded, "gate": gate,
         "probes_sha": R.file_sha(a.probes), "primary": prim, "starts": starts(ix)}
    M["primary_competent_starts"] = primary_family(ix, seeds=M["starts"]["competent_seeds"])
    if M["starts"]["n_competent"] < MIN_PAIR_SHARE * N_SEEDS:
        for t in prim:
            if t["verdict"].startswith("settled spillover"):
                t["verdict"] += (f"; but only {M['starts']['n_competent']} of {N_SEEDS} starting models read settled "
                                 "histories competently, so this may show models that cannot read them")
    if a.stage == "screen":
        M["gate2"] = expansion_gate(gate, prim)
        tmp = out / "gate2.tmp"                              # written whole or not at all
        json.dump(M["gate2"], open(tmp, "w"), indent=1)
        tmp.rename(out / "gate2.json")
        json.dump(M, open(out / "screen_metrics.json", "w"), indent=1, default=str)
        (out / "screen_report.md").write_text(report(M, False))
        print(json.dumps(M["gate2"]))
        return 0
    M["gate2"] = _json(a.gate2) if a.gate2 else {"pass": None, "note": "no --gate2 given"}
    M["scratch"] = primary_family(ix, stage="scr")
    M["w7"] = {st: w7_scores(ix, st) for st in ("ft", "scr")}
    M["descriptive"] = descriptive(ix)
    M["n_cells"] = count_cells(M["descriptive"])
    M["runs"] = [{k: r[k] for k in ("dir", "stage", "cfg", "vals", "flagged", "competence_pass")} for r in runs]
    json.dump(M, open(out / "metrics.json", "w"), indent=1, default=str)
    (out / "report.md").write_text(report(M, True))
    with open(out / "SHA256SUMS", "w") as f:
        for p in ("metrics.json", "report.md"):
            f.write(f"{hashlib.sha256((out / p).read_bytes()).hexdigest()}  {p}\n")
    print(f"wrote {out}/metrics.json, report.md, SHA256SUMS ({len(runs)} runs used, {len(excluded)} excluded)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001  (the traceback is the report of last resort)
        traceback.print_exc()
        sys.exit(1)
