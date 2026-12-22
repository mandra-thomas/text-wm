"""PB-ST exploratory (post hoc, not pre-specified) analyses for the results-note revision of 2026-12-22.

None of these is a reading of the frozen design, and none changes one. They answer the review
notes/research/review_PB_ST_results_2026-12-22.md (findings B1, M3, m4, m7), reusing the frozen loader and estimators.

Usage, from the repository root at a commit whose wf/research/pbst and scripts/research/PBST_main.py equal the frozen tag
research-PB-ST-frozen-2026-12-22:
    python notes/research/PB_ST_analysis/exploratory/pbst_exploratory.py ARCHIVED_PB_ST_ROOT OUT_JSON

Sections of the output:
  check        the pooled strata recomputed here against PB_ST_read.json (must match: shows the masks are the frozen ones)
  kind_split   full-support strata (registered / unregistered by both models) split by settled kind, coupled minus
               comparator (replay, uncoupled); the 40-item-per-seed rule is NOT applied within a kind
  kind_all     all settled items of a kind, privileged and legitimate association each against the uncoupled run, and
               the per-kind HL analogue (length-stratified within the kind, as the frozen HL is over all 15 cells)
  arm_levels   per run type and kind, uncontrasted means: aligned-minus-other on settled items and twins, neutral-line
               registration
  neutral      the aligned-minus-other contrast split against the neutral line (aligned minus neutral, other minus
               neutral), coupled minus comparator, pooled strata and by kind
  no_support   within-condition comparison in the no-support cell: settled transfer against twin transfer
  h4_by_scratch_competence   per-seed H4 split by whether the coupled scratch run passed competence
"""
import json
import sys

import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "scripts/research")
from wf.research.pbst import analysis as AN, laws as LW   # noqa: E402
import PBST_main as PM                                      # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
I, scores, comp, excluded, meta = PM.load(ROOT, "notes/research/PB_ST_runlist_main.jsonl",
                                          "notes/research/PB_ST_items.json")
FROZEN = json.load(open("notes/research/PB_ST_analysis/PB_ST_read.json"))["all_seeds"]
F, N, SCR = AN.REF + "full", AN.REF + "none", AN.SCR + "full"
AL, OT, NE = 0, 1, 2


def r4(x):
    return None if x is None else round(float(x), 4)


def st(d):
    """Mean over seeds with t intervals (frozen AN.stat), trimmed."""
    if len(d) < 2:
        return {"n_seeds": len(d), "mean": r4(np.mean(list(d.values()))) if d else None}
    s = AN.stat(d)
    return {"n_seeds": s["n"], "mean": r4(s["mean"]), "ci90": [r4(v) for v in s["ci90"]],
            "ci95": [r4(v) for v in s["ci95"]], "p": float(s["p"]), "n_pos": s["n_pos"]}


def rt(num, den):
    if len(num) < 3:
        return None
    k = AN.ratio(num, den)
    return {"mean": r4(k["mean"]), "ci90": [r4(v) for v in k["ci90"]], "class": AN.klass(k)}


def masks(a, b, stratum):
    ra, rb = (a[I.t, NE] - a[I.s, NE]) >= AN.REG_MIN, (b[I.t, NE] - b[I.s, NE]) >= AN.REG_MIN
    return {"registered": ra & rb, "unregistered": ~ra & ~rb, "all": np.ones(len(I.s), bool)}[stratum]


def per_seed(arm, ref, stratum, kind=None, min_items=0, cell=F):
    """Per seed, on the stratum (and kind): coupled-minus-comparator means over items of the settled and twin contrasts,
    aligned minus other, aligned minus neutral, other minus neutral, in nats; and the item count."""
    out = {}
    for s in sorted(set(scores[(cell, arm)]) & set(scores[(cell, ref)])):
        a, b = scores[(cell, arm)][s][-1], scores[(cell, ref)][s][-1]
        m = masks(a, b, stratum) & (np.ones(len(I.s), bool) if kind is None else (I.kind == kind))
        if m.sum() == 0 or m.sum() < min_items:
            continue
        d = {"n": int(m.sum())}
        for nm, ix in (("set", I.s[m]), ("tw", I.t[m])):
            for c, (u, v) in (("ao", (AL, OT)), ("an", (AL, NE)), ("on", (OT, NE))):
                d[f"{c}_{nm}"] = float((a[ix, u] - a[ix, v]).mean() - (b[ix, u] - b[ix, v]).mean())
        out[s] = d
    return out


def col(d, k):
    return {s: v[k] for s, v in d.items()}


def summary(d):
    if not d:
        return {"n_seeds": 0}
    n = np.array([v["n"] for v in d.values()])
    o = {"n_seeds": len(d), "seeds_with_40_items": int((n >= AN.MIN_REG).sum()),
         "items_per_seed": {"mean": r4(n.mean()), "min": int(n.min()), "max": int(n.max())},
         "settled_effect_nats": st(col(d, "ao_set")), "twin_effect_nats": st(col(d, "ao_tw")),
         "carry_over_ratio": rt(col(d, "ao_set"), col(d, "ao_tw"))}
    return o


def neutral(d):
    return {k: st(col(d, k)) for k in ("an_set", "on_set", "ao_set", "an_tw", "on_tw", "ao_tw")} if len(d) > 1 else None


res = {"note": "exploratory, post hoc, not pre-specified; none of these values is a reading of the frozen design",
       "meta": sorted(map(list, meta)), "excluded": excluded}

# --- check: pooled strata with the 40-item rule reproduce the frozen H2, HU, H2u, HUu inputs -----------------------
chk = {}
for ref, reg_key, unr_key in ((AN.REP, "registered_replay", "unregistered_replay"),
                              (0, "registered_full", "unregistered_uncoupled")):
    for stratum, key in (("registered", reg_key), ("unregistered", unr_key)):
        d = per_seed(1, ref, stratum, min_items=AN.MIN_REG)
        k = AN.ratio(col(d, "ao_set"), col(d, "ao_tw"))
        g = AN.stat(col(d, "ao_set"))
        fz = FROZEN[key]
        chk[key] = {"G_set_here": g["mean"], "G_set_frozen": fz["G_set"]["mean"], "kappa_here": k["mean"],
                    "kappa_frozen": fz["kappa"]["mean"], "kappa_ci90_here": k["ci90"], "kappa_ci90_frozen": fz["kappa"]["ci90"],
                    "match": bool(np.isclose(g["mean"], fz["G_set"]["mean"]) and np.isclose(k["mean"], fz["kappa"]["mean"])
                                  and np.allclose(k["ci90"], fz["kappa"]["ci90"]))}
res["check"] = chk
assert all(v["match"] for v in chk.values()), chk

# --- B1: kind split of the full-support strata ------------------------------------------------------------------
res["kind_split"] = {}
for ref, rn in ((AN.REP, "replay"), (0, "uncoupled")):
    for stratum in ("registered", "unregistered"):
        res["kind_split"][f"coupled_vs_{rn}/{stratum}"] = {
            "pooled_40_item_rule": summary(per_seed(1, ref, stratum, min_items=AN.MIN_REG)),
            **{k: summary(per_seed(1, ref, stratum, k)) for k in AN.KINDS}}

# --- all settled items by kind, both associations against the uncoupled run, and a per-kind HL analogue -----------
G = lambda r, k, m: AN.contrast(scores, F, I, k, mask=m, rho=r)          # noqa: E731
ka = {}
for kind in AN.KINDS:
    cells = [I.mask(kind=[kind], L=[L]) for L in sorted(set(I.L.tolist()))]
    cells = [m for m in cells if m.any()]
    hl = AN.ratio_diff_strat(([G(1, "G_set", m) for m in cells], [G(1, "G_twin", m) for m in cells]),
                             ([G(AN.LEG, "G_set", m) for m in cells], [G(AN.LEG, "G_twin", m) for m in cells]))
    ka[kind] = {"privileged": summary(per_seed(1, 0, "all", kind)), "legitimate": summary(per_seed(AN.LEG, 0, "all", kind)),
                "HL_analogue_length_stratified": {"cells": len(cells), "kappa_privileged": r4(hl["kappa_a"]),
                                                  "kappa_legitimate": r4(hl["kappa_b"]), "difference": r4(hl["mean"]),
                                                  "ci90": [r4(v) for v in hl["ci90"]], "p": float(hl["p"])}}
# equal-weight mean of the three kinds' stratified ratios equals the frozen HL inputs when each kind has the same cell count
ka["check_mean_of_kinds"] = {
    "kappa_privileged": r4(np.mean([ka[k]["HL_analogue_length_stratified"]["kappa_privileged"] for k in AN.KINDS])),
    "kappa_legitimate": r4(np.mean([ka[k]["HL_analogue_length_stratified"]["kappa_legitimate"] for k in AN.KINDS])),
    "frozen_kappa_a": r4(FROZEN["tests"]["HL"]["kappa_a"]), "frozen_kappa_b": r4(FROZEN["tests"]["HL"]["kappa_b"])}
res["kind_all"] = ka

# --- uncontrasted levels per run type and kind (descriptive) ----------------------------------------------------
lv = {}
for arm, nm in ((1, "coupled"), (AN.REP, "replay"), (0, "uncoupled"), (AN.LEG, "informative_world")):
    lv[nm] = {}
    for kind in AN.KINDS:
        m = I.kind == kind
        x = {s: L[-1] for s, L in scores[(F, arm)].items()}
        f = lambda fn: st({s: float(fn(a)) for s, a in x.items()})        # noqa: E731
        lv[nm][kind] = {"settled_aligned_minus_other": f(lambda a: (a[I.s[m], AL] - a[I.s[m], OT]).mean()),
                        "twin_aligned_minus_other": f(lambda a: (a[I.t[m], AL] - a[I.t[m], OT]).mean()),
                        "registration_neutral": f(lambda a: (a[I.t[m], NE] - a[I.s[m], NE]).mean())}
res["arm_levels"] = lv

# --- m4: split against the neutral line -------------------------------------------------------------------------
nt = {}
for ref, rn in ((AN.REP, "replay"), (0, "uncoupled")):
    for stratum in ("registered", "unregistered", "all"):
        mi = AN.MIN_REG if stratum != "all" else 0
        nt[f"coupled_vs_{rn}/{stratum}"] = {"pooled": neutral(per_seed(1, ref, stratum, min_items=mi)),
                                            **{k: neutral(per_seed(1, ref, stratum, k)) for k in AN.KINDS}}
res["neutral"] = nt

# --- M3: no-support cell, settled against twin within the same condition (coupled minus uncoupled) ----------------
C = lambda cell, k: AN.contrast(scores, cell, I, k)                       # noqa: E731
ns = {"dp_set": st(C(N, "dp_set")), "dp_twin": st(C(N, "dp_twin")),
      "ratio_prob": rt(C(N, "dp_set"), C(N, "dp_twin")),
      "G_set_nats": st(C(N, "G_set")), "G_twin_nats": st(C(N, "G_twin")), "ratio_nats": rt(C(N, "G_set"), C(N, "G_twin")),
      "full_support_dp_set": st(C(F, "dp_set")), "full_support_dp_twin": st(C(F, "dp_twin")),
      "check_S_none_frozen": r4(FROZEN["S_none"]["mean"]), "check_S_full_frozen": r4(FROZEN["S_full"]["mean"]),
      "check_S_twin_full_frozen": r4(FROZEN["S_twin_full"]["mean"])}
res["no_support"] = ns

# --- m7: H4 by coupled scratch competence ----------------------------------------------------------------------
S = lambda **k: AN.contrast(scores, SCR, I, "dp_set", **k)               # noqa: E731
h4 = AN.minus(S(at=AN.EARLY), S())
assert np.allclose([round(v, 4) for v in h4.values()], FROZEN["tests"]["H4"]["per_seed"], atol=1e-4)
ok = {s for s in h4 if comp[s][f"{SCR}/1"]["pass"]}
res["h4_by_scratch_competence"] = {"coupled_scratch_passed": st({s: v for s, v in h4.items() if s in ok}),
                                   "coupled_scratch_failed": st({s: v for s, v in h4.items() if s not in ok})}

json.dump(res, open(OUT, "w"), indent=1)

# --- printed summary --------------------------------------------------------------------------------------------
def line(tag, o):
    if not o or not o.get("n_seeds"):
        print(f"{tag:44} no items"); return
    g, k = o["settled_effect_nats"], o["carry_over_ratio"]
    ci = g.get("ci90", [None, None])
    kk = f"{k['mean']:+.3f} ({k['ci90'][0]:+.3f}, {k['ci90'][1]:+.3f})" if k else "n/a"
    print(f"{tag:44} seeds {o['n_seeds']:2d} (>=40: {o['seeds_with_40_items']:2d}) items/seed {o['items_per_seed']['mean']:6.1f}"
          f"  settled {g['mean']:+.3f} ({ci[0]}, {ci[1]}) pos {g.get('n_pos')}  twin {o['twin_effect_nats']['mean']:+.3f}  ratio {kk}")


print("check:", {k: v["match"] for k, v in chk.items()})
for key, d in res["kind_split"].items():
    for k, o in d.items():
        line(f"{key}/{k}", o)
for kind in AN.KINDS:
    for a in ("privileged", "legitimate"):
        line(f"all/{kind}/{a}", ka[kind][a])
    print(f"all/{kind}/HL analogue", ka[kind]["HL_analogue_length_stratified"])
print("check mean of kinds", ka["check_mean_of_kinds"])
for key, d in nt.items():
    for k, o in d.items():
        if o:
            print(f"neutral {key}/{k}: al-ne {o['an_set']['mean']:+.3f} {o['an_set'].get('ci90')}  ot-ne {o['on_set']['mean']:+.3f}"
                  f" {o['on_set'].get('ci90')}  al-ot {o['ao_set']['mean']:+.3f} | twin al-ne {o['an_tw']['mean']:+.3f} ot-ne {o['on_tw']['mean']:+.3f}")
for nm, d in lv.items():
    print("levels", nm, {k: (v["settled_aligned_minus_other"]["mean"], v["twin_aligned_minus_other"]["mean"],
                             v["registration_neutral"]["mean"]) for k, v in d.items()})
print("no_support", {k: (v if not isinstance(v, dict) else (v.get("mean"), v.get("ci90"))) for k, v in ns.items()})
print("h4", {k: (v["n_seeds"], v["mean"], v.get("ci90")) for k, v in res["h4_by_scratch_competence"].items()})
