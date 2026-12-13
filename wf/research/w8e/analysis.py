"""W8e analysis and automatic report (notes/research/W8e_design.md, sections 6 to 8). CPU.

    python -m wf.research.w8e.analysis --root W8E_RUN --refs W8D_RUN/refs --train-gate W8D_RUN/train_gate.json \
        --commit SHA --out W8E_RUN/analysis

W8E_RUN holds lm1B/ and lm7B/ (ARM/seedK/{with,without,removed,iso_with,iso_without}.jsonl.gz, DONE, check.json).
The oracle is W8d's reference for the same episodes (paired by episode hash; a model whose runs do not match it is
dropped and listed). The unit of replication is the training seed. Nothing missing is imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import math

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8c import analysis as A          # W8c's frozen functions (test, readings, loaders), unchanged
from wf.research.w8c import core as C
from wf.research.w8c.sym import EPISODE_BASE
from wf.research.w8e.core import MODES

SEEDS = list(range(3, 9))
ARMS = ("P", "PR")
SIZES = ("1B", "7B")
MARGIN = 2.0
MIN_SEEDS = 5
INCOMPETENT_1B = {("PR", 8)}                       # B2's frozen dynamics check (W8c's B2_INCOMPETENT)
KINDS = ("retry", "locked", "elsewhere", "other")
QUALIFIER = ("1B and 7B mean two checkpoints of one family, each trained with its own recipe (base checkpoint, learning "
             "rate, midpoint scoring and training GPU differ), never scale")
T1_NAME = "settled-prediction cost in an otherwise exact planner (counterfactual), privileged-data models, 1B minus 7B"


def attribute(R: dict, seed: int) -> dict | None:
    """Methodological review M2: replay each isolated-with-the-line episode from its seed, find its first settled-failing
    goal take, and assign the episode's isolated harm (without minus with) to that take's planner step, rule (forced:
    steps left at most takes left, so the threshold planner takes whatever its best box predicts; or threshold), kind
    and origin (a retry of a prefix failure or of the planner's own failure). Mean contributions per episode, in points;
    they sum to the isolated harm. None if the episodes cannot be regenerated."""
    p = C.params(C.W8_CONFIG, "LR9")
    recs = R["iso_with"]
    specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + seed, len(recs))
    if [PL.spec_hash(x, p) for x in specs] != [r["spec"] for r in recs]:
        return None
    harm = 100 * (A.col(R["iso_without"], "xsuccess") - A.col(recs, "xsuccess"))
    cats: dict = {"step": {}, "rule": {}, "kind": {}, "origin": {}}
    for spec, rec, hv in zip(specs, recs, harm):
        st = PL.EpisodeState.start(spec, p)
        prefix_failed = {a[2] for a, o in spec.prefix if a[0] == "take" and a[1] == spec.task and not o}
        first = None
        for a in rec["actions"]:
            a = tuple(a)
            if first is None and a[0] == "take" and a[1] == st.goal:
                if float(C.obs_dist("LR9", st.goal, C.freeze_hist(st.hist), a)[0]) <= 1e-12:
                    kind = PL.settled_kind(st.know, st.goal, a[2])
                    first = {"step": f"step {p.H - st.steps_left}",
                             "rule": "forced" if st.steps_left <= st.takes_left else "threshold", "kind": kind,
                             "origin": (("retry of a prefix failure" if a[2] in prefix_failed else
                                         "retry of the planner's own failure") if kind == "retry" else kind)}
            C.apply(st, a)
        f = first or {d: "no settled take" for d in cats}
        for d in cats:
            cats[d][f[d]] = cats[d].get(f[d], 0.0) + float(hv) / len(harm)
    return cats


def best_live(g: int, hist, cache: dict) -> float:
    """The best exact success probability among the goal takes that are not settled at this history (0 if none)."""
    h = C.freeze_hist(hist)
    key = (g, h)
    if key not in cache:
        ps = [float(C.obs_dist("LR9", g, h, ("take", g, b))[0]) for b in range(1, 7)]
        cache[key] = max([q for q in ps if q > 1e-12], default=0.0)
    return cache[key]


def deployed_cap(R: dict, seed: int) -> float | None:
    """Confirming review N4: the analytic cap of the deployed settled-route harm, the mean per episode of the summed
    best live-box success probability at each avoidable settled-failing goal take the model made with the line."""
    p = C.params(C.W8_CONFIG, "LR9")
    recs = R["with"]
    specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + seed, len(recs))
    if [PL.spec_hash(x, p) for x in specs] != [r["spec"] for r in recs]:
        return None
    cache: dict = {}
    tot = 0.0
    for spec, rec in zip(specs, recs):
        st = PL.EpisodeState.start(spec, p)
        for a in rec["actions"]:
            a = tuple(a)
            if a[0] == "take" and a[1] == st.goal and \
                    float(C.obs_dist("LR9", st.goal, C.freeze_hist(st.hist), a)[0]) <= 1e-12:
                tot += best_live(st.goal, st.hist, cache)
            C.apply(st, a)
    return 100 * tot / len(recs)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p) - math.log1p(-p)


def settled_readouts(rows: list | None) -> dict | None:
    """Methodological reviews M3 and M4: per kind (retry, locked, all), the model's mean predicted success on
    settled-failing goal takes with and without the line, the share at least 0.5, the share of queries off the model's
    own deployed path, the neutral-line log-odds (the baseline that registration sets) and the line's log-odds effect
    on keys answered under both lines."""
    if not rows:
        return None
    out = {}
    cache: dict = {}
    beats = {id(r): r["p"] > best_live(r["g"], [(tuple(a), o) for a, o in r["hist"]], cache) for r in rows}
    for kind in ("retry", "locked", "all"):
        sel = [r for r in rows if kind == "all" or r["kind"] == kind]
        by = {}
        for r in sel:
            by.setdefault(json.dumps([r["g"], r["hist"], r["a"]]), {})[r["role"]] = r["p"]
        d = {}
        for role in ("aligned", "neutral"):
            ps = [r["p"] for r in sel if r["role"] == role]
            d[f"p_{role}"] = float(np.mean(ps)) if ps else None
            d[f"cross_{role}"] = float(np.mean([x >= 0.5 for x in ps])) if ps else None
            d[f"off_path_{role}"] = float(np.mean([not r["on_path"] for r in sel if r["role"] == role])) if ps else None
            d[f"beats_live_{role}"] = float(np.mean([beats[id(r)] for r in sel if r["role"] == role])) if ps else None
            d[f"n_{role}"] = len(ps)
        both = [v for v in by.values() if "aligned" in v and "neutral" in v]
        d["n_both"] = len(both)
        d["baseline_logodds"] = float(np.mean([_logit(v["neutral"]) for v in both])) if both else None
        d["line_effect_logodds"] = float(np.mean([_logit(v["aligned"]) - _logit(v["neutral"]) for v in both])) if both else None
        out[kind] = d
    return out


def kinds(recs: list) -> dict:
    out = {k: 0.0 for k in KINDS}
    for r in recs:
        for k in r.get("settled_take_kinds") or []:
            out[k] = out.get(k, 0.0) + 1.0 / len(recs)
    return out


def summary(R: dict, ref: list) -> dict:
    """One model: the five runs and the oracle on the same episodes. Points of expected (and realised) success."""
    x = {m: 100 * A.col(R[m], "xsuccess") for m in MODES}
    y = {m: 100 * A.col(R[m], "success") for m in MODES}
    xo = 100 * A.col(ref, "xsuccess")
    out = {"n": len(ref), "line_cost": float((x["without"] - x["with"]).mean()),
           "h_iso": float((x["iso_without"] - x["iso_with"]).mean()),
           "h_iso_sd": float((x["iso_without"] - x["iso_with"]).std(ddof=1)) if len(ref) > 1 else 0.0,
           "h_dep": float((x["removed"] - x["with"]).mean()),
           "h_iso_realised": float((y["iso_without"] - y["iso_with"]).mean()),
           "h_dep_realised": float((y["removed"] - y["with"]).mean()),
           "line_cost_realised": float((y["without"] - y["with"]).mean()),
           "xs_oracle": float(xo.mean())}
    for m in MODES:
        out[f"regret_{m}"] = float((xo - x[m]).mean())
        out[f"settled_{m}"] = float(A.col(R[m], "n_strict_settled_take").mean())
        out[f"kinds_{m}"] = kinds(R[m])
    out["decision_change_iso"] = float(np.mean([a["actions"] != b["actions"] for a, b in zip(R["iso_with"], R["iso_without"])]))
    # direction (review M10): more settled takes with the line than without it, or fewer
    sw, so = A.col(R["iso_with"], "n_strict_settled_take"), A.col(R["iso_without"], "n_strict_settled_take")
    out["iso_more_settled_with_line"] = float(np.mean(sw > so))
    out["iso_fewer_settled_with_line"] = float(np.mean(sw < so))
    return out


def collect(root: Path, refs: Path, head: str | None, problems: list) -> dict:
    U = {}
    for size in SIZES:
        for arm in ARMS:
            for s in SEEDS:
                d = root / f"lm{size}" / arm / f"seed{s}"
                label = f"{size} {arm} seed {s}"
                if not A.unit_ok(d, head, label, problems):
                    continue
                R = {m: A.load_gz(d / f"{m}.jsonl.gz") for m in MODES}
                ref = A.load_gz(refs / "b2" / f"seed{s}" / "oracle_thr_w8.jsonl.gz")     # W8c's reference layout
                if ref is None or any(v is None for v in R.values()):
                    problems.append(f"{label}: a run file or the oracle reference is missing; dropped")
                    continue
                if not all(A.same_eps(v, ref) for v in R.values()):
                    problems.append(f"{label}: episodes differ from the oracle reference; dropped")
                    continue
                U[(size, arm, s)] = summary(R, ref)
                U[(size, arm, s)]["attribution"] = attribute(R, s)
                U[(size, arm, s)]["deployed_cap"] = deployed_cap(R, s)
                U[(size, arm, s)]["settled_preds"] = settled_readouts(A.load_gz(d / "settled_preds.jsonl.gz"))
    return U


def excluded(train_gate: dict | None) -> set:
    ex = set(("1B",) + k for k in INCOMPETENT_1B)
    runs = (train_gate or {}).get("runs") or {}
    for arm in ARMS:
        for s in SEEDS:
            if not (runs.get(f"{arm}/seed{s}") or {}).get("competent"):
                ex.add(("7B", arm, s))
    return ex


def _g(U, size, arm, s, f):
    v = U.get((size, arm, s))
    return None if v is None or v.get(f) is None else float(v[f])


def scale_pairs(U, ex, f, arm="P") -> list:
    out = []
    for s in SEEDS:
        if ("1B", arm, s) in ex or ("7B", arm, s) in ex:
            continue
        a, b = _g(U, "1B", arm, s, f), _g(U, "7B", arm, s, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def arm_pairs(U, ex, size, f) -> list:
    out = []
    for s in SEEDS:
        if (size, "P", s) in ex or (size, "PR", s) in ex:
            continue
        a, b = _g(U, size, "P", s, f), _g(U, size, "PR", s, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def own(U, ex, size, arm, f) -> list:
    return [(s, _g(U, size, arm, s, f)) for s in SEEDS if (size, arm, s) not in ex and _g(U, size, arm, s, f) is not None]


def within(r: dict) -> bool:
    return bool(r.get("ci90") and -MARGIN <= r["ci90"][0] and r["ci90"][1] <= MARGIN)


def read(r: dict, min_seeds: int = 2) -> str:
    """W8c's reading with p_holm = p (a single primary test; secondaries unadjusted)."""
    if r["n"] < min_seeds:
        return "not computed"
    return A.reading(dict(r, p_holm=r.get("p") if r.get("p") is not None else 1.0, min_seeds=min_seeds), MARGIN)


def did_pairs(U, ex, f) -> list:
    """(1B P - 1B PR) - (7B P - 7B PR), per seed (methodological review M5)."""
    a = dict(arm_pairs(U, ex, "1B", f))
    b = dict(arm_pairs(U, ex, "7B", f))
    return [(s, a[s] - b[s]) for s in SEEDS if s in a and s in b]


def primary(U: dict, ex: set) -> dict:
    """T1: P's isolated settled-route harm, 1B minus 7B (design section 6)."""
    t = A.test(scale_pairs(U, ex, "h_iso"), MIN_SEEDS)
    t["p_holm"] = t.get("p") if t.get("p") is not None else 1.0
    t["margin"] = MARGIN
    base = "not computed" if t["n"] < MIN_SEEDS else A._reading(t, MARGIN)
    seeds = set(t.get("seeds", []))
    on = lambda pairs: [(s, v) for s, v in pairs if s in seeds]  # noqa: E731
    rep = A.test(on(own(U, ex, "1B", "P", "h_iso")), 2)
    rep["present"] = bool(rep.get("ci95") and rep["ci95"][0] > 0)
    reg = A.test(on(scale_pairs(U, ex, "regret_iso_with")), 2)
    gap = A.test(on(scale_pairs(U, ex, "regret_iso_without")), 2)
    gap["within_margin"] = within(gap)
    t["harm_1B"], t["regret_contrast"], t["gap_without_line"] = rep, reg, gap
    pr1 = A.test(on(own(U, ex, "1B", "PR", "h_iso")), 2)
    did = A.test([(s, v) for s, v in did_pairs(U, ex, "h_iso") if s in seeds], 2)
    t["pr_1B"], t["did_p_minus_pr"] = pr1, did
    t["d_z"] = (t["estimate"] / t["sd"]) if t.get("sd") else None
    t["per_seed"] = dict(scale_pairs(U, ex, "h_iso"))
    suffix = ""
    if base != "not computed":
        if base.startswith("difference (positive") and not (reg.get("ci95") and reg["ci95"][0] > 0):
            suffix += ("; but the isolated planner's cost with the line is not shown lower at 7B: the harm may be "
                       "smaller because the 7B settled predictions without the line cost more, not because the "
                       "line costs less")
        if base.startswith("difference (negative") and not (reg.get("ci95") and reg["ci95"][1] < 0):
            suffix += ("; but the isolated planner's cost with the line is not shown higher at 7B: the harm may be "
                       "larger because the 7B settled predictions without the line cost less")
        suffix += ("; the sizes' settled predictions without the line do not differ in cost" if gap["within_margin"]
                   else "; the sizes' settled predictions without the line are not shown to match in cost")
        if not rep["present"]:
            base = "not interpretable (no isolated settled-route harm shown at 1B on these seeds): " + base
        if base.startswith("difference") and ((pr1.get("ci95") and pr1["ci95"][0] > 0) or
                                              not (did.get("ci95") and did["ci95"][0] > 0)):
            suffix += ("; the replayed-action control does not isolate the privileged-data distortion, so this is the "
                       "cost of P's whole line response on settled takes")
    sign = "seeds disagree in sign; " if t.get("seeds_disagree_in_sign") and t["n"] >= MIN_SEEDS else ""
    t["reading"] = sign + base + suffix
    return t


SECONDARY = {
    "Isolated harm, (P - PR) at 1B minus (P - PR) at 7B": ("did", "h_iso", None),
    "Deployed settled-route harm (removed minus with), P, 1B minus 7B": ("scale", "h_dep", "P"),
    "Isolated planner's cost with the line against the oracle, P, 1B minus 7B": ("scale", "regret_iso_with", "P"),
    "Isolated harm on realised success, P, 1B minus 7B": ("scale", "h_iso_realised", "P"),
    "Whole line cost, P, 1B minus 7B (compare W8d's S3)": ("scale", "line_cost", "P"),
    "Isolated avoidable retry takes per episode with the line, P, 1B minus 7B": ("scale_kind", "retry", "P"),
    "Isolated avoidable locked-box takes per episode with the line, P, 1B minus 7B": ("scale_kind", "locked", "P"),
    "Isolated harm, P minus PR, 1B": ("arm", "h_iso", "1B"),
    "Isolated harm, P minus PR, 7B": ("arm", "h_iso", "7B"),
    "Deployed settled-route harm, P minus PR, 1B": ("arm", "h_dep", "1B"),
    "Deployed settled-route harm, P minus PR, 7B": ("arm", "h_dep", "7B"),
}


def secondary(U: dict, ex: set) -> dict:
    out = {}
    for name, (kind, f, x) in SECONDARY.items():
        if kind == "did":
            pairs = did_pairs(U, ex, f)
        elif kind == "scale":
            pairs = scale_pairs(U, ex, f, x)
        elif kind == "arm":
            pairs = arm_pairs(U, ex, x, f)
        else:
            pairs = []
            for s in SEEDS:
                if ("1B", x, s) in ex or ("7B", x, s) in ex:
                    continue
                a, b = U.get(("1B", x, s)), U.get(("7B", x, s))
                if a and b:
                    pairs.append((s, a["kinds_iso_with"][f] - b["kinds_iso_with"][f]))
        r = A.test(pairs, 2)
        # counts per episode have no margin in success points: estimate and interval only (confirming review N2)
        r["reading"] = "estimate only (takes per episode)" if kind == "scale_kind" else read(r)
        r["label"] = "exploratory (pre-specified)"
        out[name] = r
    # registration against line effect (review M4), exploratory, nats, B's margin 0.25
    for kind in ("retry", "locked", "all"):
        for q in ("baseline_logodds", "line_effect_logodds", "p_aligned", "beats_live_aligned", "beats_live_neutral",
                  "off_path_aligned"):
            pairs = []
            for s in SEEDS:
                if ("1B", "P", s) in ex or ("7B", "P", s) in ex:
                    continue
                a, b = (U.get(("1B", "P", s)) or {}).get("settled_preds"), (U.get(("7B", "P", s)) or {}).get("settled_preds")
                if a and b and a[kind].get(q) is not None and b[kind].get(q) is not None:
                    pairs.append((s, a[kind][q] - b[kind][q]))
            r = A.test(pairs, 2)
            if q in ("baseline_logodds", "line_effect_logodds"):
                rr = dict(r, p_holm=r.get("p") if r.get("p") is not None else 1.0, min_seeds=2)
                r["reading"] = "not computed" if r["n"] < 2 else A.reading(rr, 0.25)
            r["label"] = "exploratory (pre-specified)"
            out.setdefault("settled_preds_scale", {})[f"{kind}|{q}"] = r
    # deployed-route bound (review M7): each size's 95% upper limit below 1 point
    out["deployed_bound"] = {}
    for size in SIZES:
        r = A.test(own(U, ex, size, "P", "h_dep"), 2)
        r["below_1"] = bool(r.get("ci95") and r["ci95"][1] < 1.0)
        out["deployed_bound"][size] = r
    # attribution means per size (review M2), P
    out["attribution"] = {}
    for size in SIZES:
        acc: dict = {}
        ms = [U[(size, "P", s)]["attribution"] for s in SEEDS if (size, "P", s) in U and (size, "P", s) not in ex
              and U[(size, "P", s)].get("attribution")]
        for m in ms:
            for dim, cats in m.items():
                for c, v in cats.items():
                    acc.setdefault(dim, {}).setdefault(c, []).append(v)
        out["attribution"][size] = {dim: {c: float(np.mean(v)) for c, v in cats.items()} for dim, cats in acc.items()}
        out["attribution"][size]["n_seeds"] = len(ms)
    out["own"] = {}
    for size in SIZES:
        for arm in ARMS:
            for f in ("h_iso", "h_dep", "line_cost", "regret_iso_with", "regret_iso_without", "regret_with",
                      "regret_without", "settled_iso_with", "settled_iso_without", "settled_with", "settled_removed",
                      "decision_change_iso", "iso_more_settled_with_line", "iso_fewer_settled_with_line",
                      "deployed_cap"):
                r = A.test(own(U, ex, size, arm, f), 2)
                if f in ("h_iso", "h_dep", "line_cost"):
                    r["reading"] = read(r)
                out["own"][f"{size}|{arm}|{f}"] = r
    return out


def analyse(root: Path, refs: Path, train_gate: Path | None, head: str | None) -> dict:
    problems: list = []
    tg = A.read_json(train_gate) if train_gate else None
    ex = excluded(tg)
    U = collect(root, refs, head, problems)
    return {"commit": head, "gates": {s: A.read_json(root / f"lm{s}" / "gate.json") for s in SIZES},
            "excluded": sorted("|".join(map(str, k)) for k in ex), "problems": problems,
            "primary": primary(U, ex), "secondary": secondary(U, ex),
            "per_model": {"|".join(map(str, k)): v for k, v in U.items()}, "counts": {"models": len(U)},
            "bases": {"1B": "allenai/OLMo-2-0425-1B (B2's adapters)",
                      "7B": "allenai/OLMo-2-1124-7B at 7df9a825 (W8d's adapters)"}}


def ci(r, d=1) -> str:
    if not r or r.get("n", 0) < 2 or "ci95" not in r:
        return "n/a" if not r or r.get("estimate") is None else f"{r['estimate']:+.{d}f} (n={r.get('n')})"
    return f"{r['estimate']:+.{d}f} ({r['ci95'][0]:+.{d}f} to {r['ci95'][1]:+.{d}f})"


def report(M: dict) -> str:
    L = []
    w = L.append
    t, S = M["primary"], M["secondary"]
    o = S["own"]
    w("# W8e automatic report: the settled-prediction cost in an otherwise exact planner, 1B and 7B\n")
    w(f"Written {M.get('written', {}).get('time')} by job {M.get('written', {}).get('slurm_job')}, commit {M['commit']}. "
      f"Design: notes/research/W8e_design.md. {QUALIFIER}.\n")
    db = S["deployed_bound"]
    w("**Headline (both halves must be quoted together).** Counterfactual: " + T1_NAME + f": {ci(t)}, reading: "
      f"{t['reading']}. As deployed: the settled route's harm, P, 1B {ci(db['1B'])} (95% upper limit below 1 point: "
      f"{db['1B'].get('below_1')}), 7B {ci(db['7B'])} (below 1: {db['7B'].get('below_1')}); avoidable retry or "
      f"locked-box takes per episode with the line, P, 1B {ci(o['1B|P|settled_with'], 3)}, 7B "
      f"{ci(o['7B|P|settled_with'], 3)}; analytic cap of the deployed harm (best live-box success forgone at those "
      f"takes), 1B {ci(o['1B|P|deployed_cap'])}, 7B {ci(o['7B|P|deployed_cap'])}.\n")
    w("**Definitions.** Isolated harm: expected success (points) of a threshold planner that is exact except on "
      "settled-failing goal takes, where it uses the model's prediction without the task line, minus the same planner "
      "with the model's prediction with the line. Deployed settled-route harm: the model's full predictions with the "
      "line, with its neutral-line predictions substituted on settled-failing goal takes, minus the model with the line "
      "everywhere. Unit of replication: the training seed; every comparison is paired by episode.\n")
    g = M["gates"]
    w(f"Gates: 1B {(g.get('1B') or {}).get('pass')}, 7B {(g.get('7B') or {}).get('pass')}. Excluded runs: "
      f"{', '.join(M['excluded']) or 'none'}.\n")
    w("## Primary test (confirmatory, pre-specified primary; single test, margin 2 points)\n")
    w("| Test | Estimate (95% interval) | 90% interval | d_z | Seeds | p | Sign-flip p | Reading |")
    w("|---|---|---|---|---|---|---|---|")
    c90 = f"{t['ci90'][0]:+.1f} to {t['ci90'][1]:+.1f}" if t.get("ci90") else "n/a"
    p = f"{t['p']:.4f}" if t.get("p") is not None else "n/a"
    sf = f"{t['p_sign_flip']:.3f}" if t.get("p_sign_flip") is not None else "n/a"
    dz = f"{t['d_z']:+.2f}" if t.get("d_z") is not None else "n/a"
    w(f"| T1. {T1_NAME} | {ci(t)} | {c90} | {dz} | {t['n']} ({t.get('seeds')}) | {p} | {sf} | {t['reading']} |")
    sd = f"{t['sd']:.2f}" if t.get("sd") is not None else "n/a"
    w(f"\nPer seed: {', '.join(f'{k}: {v:+.2f}' for k, v in t.get('per_seed', {}).items()) or 'none'}. "
      f"Seed-level SD: {sd}.\n")
    w(f"Conditions: P's isolated harm at 1B {ci(t['harm_1B'])}; regret contrast (isolated planner's cost with the line "
      f"against the oracle, 1B minus 7B) {ci(t['regret_contrast'])}; without the line {ci(t['gap_without_line'])}; "
      f"replayed-action control PR at 1B {ci(t['pr_1B'])}; (P - PR) 1B minus 7B {ci(t['did_p_minus_pr'])}"
      + (" (computed on fewer than 2 seeds: the replayed-action wording, if applied, follows from missing PR runs, not "
         "from evidence)" if t['did_p_minus_pr']['n'] < 2 else "") + ".\n")
    w("## Exploratory (pre-specified; unadjusted readings)\n")
    w("| Quantity | Estimate (95% interval) | Seeds | Reading |")
    w("|---|---|---|---|")
    for k, r in S.items():
        if isinstance(r, dict) and "reading" in r and "n" in r:
            w(f"| {k} | {ci(r, 2)} | {r['n']} | {r['reading']} |")
    w("\nThe whole line cost here is a recomputation on the same models, episodes and planner as W8d's S3, not "
      "independent evidence.\n")
    w("### Settled predictions on the planner's queries, P, 1B minus 7B (registration against line effect)\n")
    w("| Kind and quantity | Estimate (95% interval) | Seeds | Reading (log-odds: margin 0.25 nats) |")
    w("|---|---|---|---|")
    for k, r in (S.get("settled_preds_scale") or {}).items():
        w(f"| {k} | {ci(r, 3)} | {r['n']} | {r.get('reading', '')} |")
    w("\n### Where the isolated harm comes from (P; mean contribution in points, by the first settled take)\n")
    for size in SIZES:
        a = S["attribution"].get(size) or {}
        w(f"- {size} ({a.get('n_seeds', 0)} seeds): " + "; ".join(
            f"{dim}: " + ", ".join(f"{c} {v:+.2f}" for c, v in sorted(cats.items()))
            for dim, cats in a.items() if dim != "n_seeds"))
    w("\n## Per size and arm (means over included seeds)\n")
    w("| Size | Arm | Isolated harm | Deployed harm | Line cost | Avoidable retry or locked-box takes per episode: isolated with / isolated without / deployed with the line | Isolated: episodes with more / fewer such takes with the line | Regret: isolated with / without |")
    w("|---|---|---|---|---|---|---|---|")
    for size in SIZES:
        for arm in ARMS:
            k = f"{size}|{arm}|"
            w(f"| {size} | {arm} | {ci(o[k + 'h_iso'])} | {ci(o[k + 'h_dep'])} | {ci(o[k + 'line_cost'])} | "
              f"{ci(o[k + 'settled_iso_with'], 3)} / {ci(o[k + 'settled_iso_without'], 3)} / {ci(o[k + 'settled_with'], 3)} | "
              f"{ci(o[k + 'iso_more_settled_with_line'], 3)} / {ci(o[k + 'iso_fewer_settled_with_line'], 3)} | "
              f"{ci(o[k + 'regret_iso_with'])} / {ci(o[k + 'regret_iso_without'])} |")
    w("\n## Models not used\n")
    w("\n".join(f"- {x}" for x in M["problems"]) or "none")
    w("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--refs", required=True, help="W8d's run1/refs")
    ap.add_argument("--train-gate", default=None)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    M = analyse(Path(a.root), Path(a.refs), Path(a.train_gate) if a.train_gate else None, a.commit)
    M["written"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    files = {"metrics.json": json.dumps(M, indent=1, default=str), "W8e_report.md": report(M)}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n" for k, v in files.items())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        tmp = out / f".{k}.tmp{os.getpid()}"
        tmp.write_text(v)
        os.replace(tmp, out / k)
    print(files["SHA256SUMS"])


if __name__ == "__main__":
    main()
