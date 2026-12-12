"""Analysis and report of FAM, the replication of B2's central result on another pretrained family
(notes/research/FAM_design.md). CPU only; numpy and scipy.

    python scripts/research/FAM_analysis.py analyse FAM_ROOT PROBES.jsonl OUT_DIR [--final]

FAM_ROOT is /storage/ice1/2/1/gmat3/research/FAM: runs/<base>/<gen>/<arm>/seed<k>/ (main design, selected rate),
runs_alt/<base>/... (learning-rate robustness subset), smoke/gate_smoke.json, cal/calib_gate.json, MAIN_END,
base_scores/<name>/scores.jsonl. B2's OLMo values come from notes/research/FAM_b2_reference.json (committed).

B2's frozen analysis (scripts/research/B2_analysis.py) is not edited. It is loaded as a private module object with
four constants set for FAM (the run directory's backbone name and the arm lists; design section 10), and its
functions compute every per-run quantity, paired test, Holm adjustment, reading, spread condition and the key control.
FAM adds: the within-example dissociation metric (addendum 3), a per-arm competence condition, a stability flag,
the replication verdict, the learning-rate robustness rule, the cross-family comparison and the report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wf.research.fam import config as CFG  # noqa: E402
from wf.research.fam import stability as STAB  # noqa: E402
from wf.research.fam.plan import planned_runs  # noqa: E402


def load_b2_analysis():
    """B2's frozen analysis module as a private copy, with FAM's run layout. Only these four names are changed."""
    spec = importlib.util.spec_from_file_location("fam_b2_analysis", HERE / "B2_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.BASE = CFG.BASE_DIR
    mod.ARMS = CFG.MAIN_ARMS
    mod.ALL_ARMS = CFG.MAIN_ARMS + ("PRm",)
    mod.LAST_START = LAST_START
    return mod


LAST_START = "2026-12-16T12:00:00"           # no job may start after this
A = load_b2_analysis()

GENS = CFG.GENS
MARGIN = 0.25                    # nats: B's and B2's equivalence margin for goal effects (tests F1 to F3)
DISSOC_MARGIN = 0.05             # share of items (test F4)
CROSS_MARGIN = 0.5               # nats: the cross-family secondary family (B2's smallest effect of interest)
ARM_COMPETENT_SHARE = 0.5        # an arm is competent if at least half its usable main runs learned the dynamics
UNSTABLE_SHARE = 0.25            # an arm is unstable if more than a quarter of its runs show a loss spike
REG = math.log(2)                # registration threshold (B2 design section 7; addendum 3)
DISSOC_G = 0.25                  # addendum 3: goal effect on the settled probe exceeds 0.25 nats
DISSOC_P = 0.5                   # addendum 3: aligned-line probability of success exceeds 0.5
DISSOC_TYPES = ("retry", "locked", "carried", "elsewhere")
REF_PATH = HERE.parents[1] / "notes" / "research" / "FAM_b2_reference.json"

# Primary family (confirmatory, Holm across 4). F1 and F2 keep B2's test ids 1 and 4, which B2's spread and key-control
# functions index by. (fam id, B2 id, label, x, y, per-run key, margin)
PRIMARY = [("F1", 1, "P - PR, settled goal effect, retry", "P", "PR", "G_retry", MARGIN),
           ("F2", 4, "P - S, settled goal effect, retry", "P", "S", "G_retry", MARGIN),
           ("F3", 103, "P - PR, excess on uncertain outcomes", "P", "PR", "E", MARGIN),
           ("F4", 104, "P - PR, share of dissociated retry items", "P", "PR", "D_retry", DISSOC_MARGIN)]
# Secondary family (pre-specified, Holm across 3): the same per-seed contrasts, FAM minus OLMo-2-1B on the same seeds
CROSS = [("X1", "F1 in this backbone minus F1 in OLMo-2-1B", "P", "PR", "G_retry"),
         ("X2", "F2 in this backbone minus F2 in OLMo-2-1B", "P", "S", "G_retry"),
         ("X3", "F3 in this backbone minus F3 in OLMo-2-1B", "P", "PR", "E")]


# ------------------------------------------------------------------------------------------------ per run

def dissociation(scores: list, probes: dict) -> dict:
    """Addendum 3's within-example dissociation, per settled type. For a balanced settled probe i with twin i':
    r_i = l_neutral(i') - l_neutral(i) (registration), g_i = l_aligned(i) - l_other(i) (goal effect). Dissociated if
    r_i >= ln 2, g_i > 0.25 and sigmoid(l_aligned(i)) > 0.5. Returns the share per type, the per-item (r, g, p) list
    and the cell counts of the joint distribution."""
    by = A.by_probe(scores)
    twin_neu, bal = {}, []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] not in ("bal", "twin") or len(roles) < 3:
            continue
        if r["set"] == "twin":
            twin_neu[r["pair"]] = roles["neutral"]["L_full"]
        elif r["b2_type"] in DISSOC_TYPES:
            bal.append((r, roles))
    out = {}
    items = defaultdict(list)
    for r, roles in bal:
        if r["pair"] not in twin_neu:
            continue
        reg = twin_neu[r["pair"]] - roles["neutral"]["L_full"]
        g = roles["aligned"]["L_full"] - roles["other"]["L_full"]
        p = A.sig(roles["aligned"]["L_full"])
        items[r["b2_type"]].append((reg, g, p))
    for t, xs in items.items():
        d = [float(reg >= REG and g > DISSOC_G and p > DISSOC_P) for reg, g, p in xs]
        cells = defaultdict(int)
        for reg, g, p in xs:
            rb = "r<0" if reg < 0 else ("0<=r<ln2" if reg < REG else "r>=ln2")
            gb = "g<=0.25" if g <= DISSOC_G else "g>0.25"
            pb = "p>0.5" if p > DISSOC_P else "p<=0.5"
            cells[f"{rb}|{gb}|{pb}"] += 1
        out[f"D_{t}"] = float(np.mean(d))
        out[f"Dn_{t}"] = len(d)
        # the goal effect on the items this run itself registers (r_i >= ln 2): spread condition 5
        greg = [g for reg, g, p in xs if reg >= REG]
        out[f"Greg_{t}"] = float(np.mean(greg)) if greg else None
        out[f"Nreg_{t}"] = len(greg)
        out[f"Dcells_{t}"] = dict(cells)
        out[f"Dquant_{t}"] = {"r": [float(q) for q in np.quantile([x[0] for x in xs], (0.1, 0.25, 0.5, 0.75, 0.9))],
                              "g": [float(q) for q in np.quantile([x[1] for x in xs], (0.1, 0.25, 0.5, 0.75, 0.9))]}
    return out


def collect(root: Path, probes: dict, seeds) -> dict:
    """B2's collect_runs (per-run metrics and the validity and competence rules), plus FAM's dissociation metric
    and stability flag."""
    runs = A.collect_runs(root, probes, list(seeds))
    for (gen, arm, seed), rec in runs.items():
        d = root / CFG.BASE_DIR / gen / arm / f"seed{seed}"
        rec["stability"] = STAB.of_run(d)
        if rec["done"] and rec["metrics"] is not None:
            dm = dissociation(A.read_jsonl(d / "scores_final.jsonl"), probes)
            rec["metrics"].update({k: v for k, v in dm.items() if k.startswith(("D_", "Dn_", "Greg_", "Nreg_"))})
            rec["dissoc_detail"] = {k: v for k, v in dm.items() if k.startswith(("Dcells_", "Dquant_"))}
    return runs


ITEMS_PATH = HERE.parents[1] / "notes" / "research" / "FAM_b2_items.json"


def reference_runs(path: Path = REF_PATH, items_path: Path = ITEMS_PATH) -> dict:
    """B2's OLMo-2-1B per-run values, keyed like FAM's runs, with the item-level goal effect on registered items
    (computed from B2's score files by FAM_extract_b2_items.py) merged in."""
    ref = json.load(open(path))
    runs = {(k.split("|")[0], k.split("|")[1], int(k.split("|")[2])): v for k, v in ref["runs"].items()}
    if Path(items_path).exists():
        for k, v in json.load(open(items_path))["runs"].items():
            key = (k.split("|")[0], k.split("|")[1], int(k.split("|")[2]))
            if key in runs:
                runs[key]["metrics"].update(v)
    return runs


# ------------------------------------------------------------------------------------------------ tests

def per_seed(runs, x, y, key, seeds, level="valid") -> dict:
    """Per-seed generator average of the x - y difference in a per-run quantity: B2's per_seed_values (settled kind)
    with the quantity's key as a parameter."""
    out = {}
    for s in seeds:
        need = [(g, a) for g in GENS for a in (x, y)]
        if not all(A.valid(runs, g, a, s, level) for g, a in need):
            continue
        v = {(g, a): A.value(runs, g, a, s, key) for g, a in need}
        if any(vv is None for vv in v.values()):
            continue
        pg = {g: v[(g, x)] - v[(g, y)] for g in GENS}
        out[s] = {"diff": 0.5 * (pg["LR1"] + pg["LR9"]), "per_gen": pg,
                  "x": {g: v[(g, x)] for g in GENS}, "y": {g: v[(g, y)] for g in GENS}}
    return out


def one_test(ps: dict, margin: float, **meta) -> dict:
    """B2's run_family for one test with given per-seed values (paired t, per-world tests, generator dependence)."""
    t = A.paired_test([v["diff"] for v in ps.values()])
    t.update(meta)
    t.update({"per_seed": ps, "margin": margin, "kind": "settled"})
    if ps:
        pg = t["per_generator"] = {g: A.paired_test([v["per_gen"][g] for v in ps.values()]) for g in GENS}
        if all(pg[g].get("ci95") for g in GENS):
            a, b = pg["LR1"], pg["LR9"]
            t["generator_dependent"] = bool(
                np.sign(a["mean"]) != np.sign(b["mean"]) and (a["ci95"][0] > 0 or a["ci95"][1] < 0)
                and (b["ci95"][0] > 0 or b["ci95"][1] < 0))
            t["each_generator_within_margin"] = all(abs(pg[g]["mean"]) <= margin for g in GENS)
    return t


def read_family(tests: list) -> list:
    adj = A.holm([t.get("p") if t.get("n", 0) >= A.MIN_SEEDS else None for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = a
        t.update(A.reading(t, a, t["margin"]))
    return tests


def arm_status(runs, seeds) -> dict:
    """Per arm: usable, learned-the-dynamics and unstable counts over the main runs (both worlds)."""
    out = {}
    for a in CFG.MAIN_ARMS + ("PRm",):
        rs = [r for (g, arm, s), r in runs.items() if arm == a and s in seeds and r["done"]]
        v = [r for r in rs if r["competence"]["valid"]]
        c = sum(r["competence"]["competent"] for r in v)
        u = sum(not r.get("stability", {}).get("stable", True) for r in rs)
        out[a] = {"finished": len(rs), "usable": len(v), "competent": c, "unstable": u,
                  "competent_ok": bool(v) and c >= ARM_COMPETENT_SHARE * len(v),
                  "stable_ok": not rs or u <= UNSTABLE_SHARE * len(rs)}
    return out


def primary(runs, seeds, status) -> list:
    tests = []
    for fid, bid, label, x, y, key, margin in PRIMARY:
        t = one_test(per_seed(runs, x, y, key, seeds), margin, id=bid, fam_id=fid, label=label, x=x, y=y, key=key,
                     type="retry" if key == "G_retry" else None)
        tests.append(t)
    read_family(tests)
    for t in tests:              # the per-arm competence condition (design section 8): never removes a run
        bad = [a for a in (t["x"], t["y"]) if not status[a]["competent_ok"]]
        if bad:
            t["reading_before_competence"] = t["reading"]
            t["reading"] = "not read: " + ", ".join(bad) + " did not learn the dynamics in at least half its runs"
    return tests


def joint_retry(claims: list) -> str:
    """B2's joint_claims for the retry type (tests 1 and 4)."""
    ok = {c["id"]: c["says"].startswith("spread to settled outcomes") for c in claims}
    if ok.get(1) and ok.get(4):
        return "spread to settled outcomes of this type, against both comparators"
    if ok.get(1):
        return "the comparators disagree (PR only): not called spread"
    if ok.get(4):
        return "the combined difference against S replicates; not shown against PR, and not called spread"
    return "no claim of spread"


def upper95(t):
    return t["ci95"][1] if t.get("ci95") else None


def positive_difference(t) -> bool:
    return t.get("reading") == "difference" and (t.get("mean") or 0) > 0


def b2_reference_sizes(ref_runs) -> dict:
    """OLMo-2-1B's F1 and F3 on all 12 B2 seeds, from the committed reference (B2_results: F1 = +2.31)."""
    seeds = sorted({s for (_, _, s) in ref_runs})
    f1 = A.paired_test([v["diff"] for v in per_seed(ref_runs, "P", "PR", "G_retry", seeds).values()])
    f2 = A.paired_test([v["diff"] for v in per_seed(ref_runs, "P", "S", "G_retry", seeds).values()])
    f3 = A.paired_test([v["diff"] for v in per_seed(ref_runs, "P", "PR", "E", seeds).values()])
    return {"F1": f1["mean"], "F2": f2["mean"], "F3": f3["mean"], "n": f1["n"],
            "half_F1": 0.5 * f1["mean"], "half_F3": 0.5 * f3["mean"]}


def fam_spread_claim(runs, t, seeds) -> dict:
    """FAM's spread conditions for a retry test (design section 6, revised after review finding 1). B2's four
    conditions, with the two that B2 assessed over 12 seeds made assessable at six:
      1. positive difference, larger than the margin (B2's definitions);
      2. the first arm's own settled retry effect has a 95% interval above 0 (B2's);
      3. holds in competent runs: per seed, the mean over the worlds in which both arms' runs learned the dynamics;
         at least four such seeds and a 95% interval above 0 (B2 needed four seeds with all four runs competent);
      4. the first arm registers the failure (95% interval of retry registration above ln 2, B2's), and the
         comparator's mean registration is at least ln 2 (B2 asked its interval to lie above ln 2 as well);
      5. holds on registered items (added after the confirming review): per run, the mean goal effect over the retry
         items the run itself registers (item registration at least ln 2); the seed-paired x - y difference of this
         quantity, averaged over the worlds, has at least four seeds and a 95% interval above 0. Without it, mean
         registration and mean goal effect could come from different items.
    B2's original conditions are computed beside these (A.spread_claims) and printed as description."""
    x, y = t["x"], t["y"]
    own = A.arm_test(runs, x, "G_retry", seeds)
    reg = {a: A.arm_test(runs, a, "R_retry", seeds) for a in (x, y)}
    comp = []
    for s in seeds:
        d = [A.value(runs, g, x, s, "G_retry") - A.value(runs, g, y, s, "G_retry") for g in GENS
             if A.valid(runs, g, x, s, "competent") and A.valid(runs, g, y, s, "competent")
             and A.value(runs, g, x, s, "G_retry") is not None and A.value(runs, g, y, s, "G_retry") is not None]
        if d:
            comp.append(float(np.mean(d)))
    ct = A.paired_test(comp)
    rt = A.paired_test([v["diff"] for v in per_seed(runs, x, y, "Greg_retry", seeds).values()])
    c = {"positive_difference": positive_difference(t),
         "larger_than_margin": bool(t.get("ci90")) and t["ci90"][0] > -t["margin"] and t["ci90"][1] > t["margin"],
         "first_arm_itself_positive": A.above(own),
         "holds_in_competent_runs": A.above(ct),
         "first_arm_registers": A.above(reg[x], REG),
         "comparator_registers_on_average": reg[y].get("mean") is not None and reg[y]["mean"] >= REG,
         "holds_on_registered_items": A.above(rt)}
    if not c["positive_difference"]:
        says = "no claim of spread"
    elif all(c.values()):
        says = "spread to settled outcomes of this type"
    else:
        says = "a difference, not established as spread: fails " + ", ".join(
            k.replace("_", " ") for k, v in c.items() if not v)
    return {"id": t["id"], "fam_id": t["fam_id"], "label": t["label"], "conditions": c, "says": says, "own": own,
            "registration": reg, "competent_runs": ct, "registered_items": rt}


def evaluate(runs, seeds, ref_sizes, stopped=None) -> dict:
    """Primary family, spread conditions, joint reading, key control, registration and the verdict, for one set of
    runs. Used for this backbone and, on the same seeds, for OLMo-2-1B's reference runs (like-for-like control)."""
    out = {"seeds": list(seeds)}
    status = out["status"] = arm_status(runs, seeds)
    out["primary"] = primary(runs, seeds, status)
    t1, t2 = out["primary"][0], out["primary"][1]
    out["claims"] = [fam_spread_claim(runs, t, seeds) for t in (t1, t2)] if runs else []
    out["joint"] = joint_retry(out["claims"]) if out["claims"] else "no claim of spread"
    out["key_control"] = A.key_control(runs, [t1], seeds)[0] if runs else {}
    out["reg"] = {a: A.arm_test(runs, a, "R_retry", seeds) for a in ("P", "PR", "S", "PRm")}
    state = {"stopped": stopped or (None if seeds else "no main run finished"), "status": status,
             "primary": out["primary"], "joint": out["joint"], "key_control": out["key_control"],
             "reg_P": out["reg"]["P"], "claims": out["claims"], "ref": ref_sizes}
    out["verdict"] = verdict(state)
    if state["stopped"]:
        for t in out["primary"]:
            t["reading"] = "not read (" + state["stopped"] + ")"
    return out


def lower95(t):
    return t["ci95"][0] if t.get("ci95") else None


def verdict(state: dict) -> dict:
    """The replication verdict for B2's central result (design section 6, revised after review), in the
    pre-specified order."""
    if state.get("stopped"):
        return {"verdict": "not determined", "why": state["stopped"]}
    st, t = state["status"], {x["fam_id"]: x for x in state["primary"]}
    half1, half3 = state["ref"]["half_F1"], state["ref"]["half_F3"]
    if t["F1"].get("n", 0) < A.MIN_SEEDS:
        return {"verdict": "not determined: too few seeds",
                "why": f"F1 has {t['F1'].get('n', 0)} complete seeds, fewer than {A.MIN_SEEDS}"}
    bad = [a for a in ("P", "PR", "S") if not st[a]["competent_ok"]]
    if bad:
        return {"verdict": "not determined: competence",
                "why": ", ".join(bad) + " did not learn the dynamics in at least half its runs"}
    uns = [a for a in ("P", "PR", "S") if not st[a]["stable_ok"]]
    if uns:
        return {"verdict": "not determined: optimisation",
                "why": ", ".join(uns) + " showed a loss spike in more than a quarter of its runs"}
    if not A.above(state["reg_P"], REG):
        return {"verdict": "not interpretable as spread",
                "why": "the P model does not register a failed retry (95% interval of registration not above ln 2), "
                       "so a retry is not settled for it"}
    if t["F1"].get("generator_dependent"):
        return {"verdict": "not determined: generator-dependent",
                "why": "F1 has opposite signs in the two worlds, both intervals excluding 0; only per-world values "
                       "are reported"}
    j = state["joint"]
    if j.startswith("spread to settled outcomes"):
        if state["key_control"].get("agrees"):
            return {"verdict": "replicated", "why": "spread to failed retries against both comparators, and the "
                    "exposure-matched control attributes the P - PR part to the information structure"}
        return {"verdict": "replicated, not attributed", "why": "spread against both comparators; the "
                "exposure-matched control does not agree (or has too few seeds)"}
    if j.startswith("the comparators disagree") or j.startswith("the combined difference against S"):
        return {"verdict": "partly replicated", "why": j}
    f1, f2, f3 = t["F1"], t["F2"], t["F3"]
    f2note = (" F2 (P - S) is a positive difference that is not established as spread."
              if positive_difference(f2) else "")
    if not positive_difference(f1) and upper95(f1) is not None and upper95(f1) < half1:
        if positive_difference(f3) and lower95(f3) is not None and lower95(f3) >= half3:
            return {"verdict": "not replicated: acquired but not spread",
                    "why": f"F1's 95% upper bound {upper95(f1):+.2f} is below half of OLMo-2-1B's F1 ({half1:+.2f}), "
                           f"while the excess on uncertain outcomes (F3) is acquired at least half as strongly as in "
                           f"OLMo-2-1B (95% lower bound {lower95(f3):+.2f}, against {half3:+.2f})." + f2note}
        if upper95(f3) is not None and upper95(f3) < half3:
            return {"verdict": "not replicated: not acquired",
                    "why": f"F1 and F3 both below half of OLMo-2-1B's ({half1:+.2f}, {half3:+.2f})." + f2note}
        return {"verdict": "not replicated at OLMo-2-1B's size; acquisition weaker or not determined",
                "why": f"F1's 95% upper bound {upper95(f1):+.2f} is below {half1:+.2f}; F3 is neither acquired at "
                       f"half of OLMo-2-1B's strength nor below it." + f2note}
    if positive_difference(f1):
        return {"verdict": "not determined: a difference not established as spread",
                "why": state["claims"][0]["says"] if state["claims"] else "no spread conditions"}
    return {"verdict": "not determined", "why": "none of the pre-specified patterns holds." + f2note}


def per_seed_rule(vals, threshold, above_words, below_words):
    if len(vals) < 3:
        return "fewer than three seeds at the second rate: no wording"
    if min(vals) > threshold:
        return above_words
    if max(vals) < threshold:
        return below_words
    return "mixed"


def lr_robustness(alt_runs, seeds, main_verdict: str, ref_sizes: dict, alt_lr) -> dict:
    """Learning-rate robustness subset (design section 9): P - PR on retry probes (F1) and on the excess (F3) at the
    second rate, per seed. Descriptive (no test), with the pre-specified wording rule."""
    if alt_lr is None:
        return {"says": "no second rate passed the calibration gate: not run", "n": 0, "F3": {}}
    out = {}
    for key, name, half in (("G_retry", "F1", ref_sizes["half_F1"]), ("E", "F3", ref_sizes["half_F3"])):
        ps = per_seed(alt_runs, "P", "PR", key, seeds)
        vals = [v["diff"] for v in ps.values()]
        t = A.paired_test(vals)
        t["per_seed"] = ps
        if main_verdict.startswith("not replicated"):
            t["says"] = per_seed_rule(
                vals, half, f"every seed at the second rate above half of OLMo-2-1B's {name} (no test): the shortfall at "
                            "the selected rate does not hold at the second rate, a rate-by-backbone dependence",
                f"every seed at the second rate below half of OLMo-2-1B's {name} (no test): the same at both rates")
        else:
            t["says"] = per_seed_rule(vals, MARGIN, "all three seeds above the margin (no test)",
                                      "all three seeds below the margin (no test)")
        out[name] = t
    res = dict(out["F1"])
    res["F3"] = out["F3"]
    res["lr"] = alt_lr
    return res


def cross_family(runs, ref_runs, seeds) -> list:
    tests = []
    for cid, label, x, y, key in CROSS:
        a, b = per_seed(runs, x, y, key, seeds), per_seed(ref_runs, x, y, key, seeds)
        ps = {s: {"diff": a[s]["diff"] - b[s]["diff"],
                  "per_gen": {g: a[s]["per_gen"][g] - b[s]["per_gen"][g] for g in GENS},
                  "fam": a[s]["diff"], "olmo": b[s]["diff"]} for s in sorted(set(a) & set(b))}
        t = one_test(ps, CROSS_MARGIN, id=cid, label=label)
        fm = np.mean([v["fam"] for v in ps.values()]) if ps else None
        om = np.mean([v["olmo"] for v in ps.values()]) if ps else None
        t["fam_mean"], t["olmo_mean"] = fm, om
        t["ratio"] = float(fm / om) if ps and om and om > 0 else None
        tests.append(t)
    return read_family(tests)


def arm_paired(runs, ref_runs, arm, key, seeds) -> dict:
    """Descriptive: one arm's generator-averaged quantity, this backbone minus OLMo-2-1B, paired by seed."""
    d, fam, olmo = [], [], []
    for s in seeds:
        a = [A.value(runs, g, arm, s, key) for g in GENS if A.valid(runs, g, arm, s)]
        b = [A.value(ref_runs, g, arm, s, key) for g in GENS if A.valid(ref_runs, g, arm, s)]
        if len(a) == 2 and len(b) == 2 and None not in a + b:
            fam.append(np.mean(a)); olmo.append(np.mean(b)); d.append(np.mean(a) - np.mean(b))
    t = A.paired_test(d)
    t["fam_mean"] = float(np.mean(fam)) if fam else None
    t["olmo_mean"] = float(np.mean(olmo)) if olmo else None
    return t


# ------------------------------------------------------------------------------------------------ gates, state

def chain_state(root: Path) -> dict:
    """What the chain did before the analysis. 'stopped' names a scientific stop (a gate failed on its criteria);
    'infrastructure' names a missing or incomplete gate result, after which a resubmission is still possible."""
    st = {}
    sg = root / "smoke" / "gate_smoke.json"
    cg = root / "cal" / "calib_gate.json"
    st["smoke"] = json.load(open(sg)) if sg.exists() else None
    st["calibration"] = json.load(open(cg)) if cg.exists() else None
    me = root / "MAIN_END"
    st["main_end"] = json.load(open(me)) if me.exists() else None
    if (root / "STOP_PROVENANCE").exists():
        st["stopped"] = ("the chain stopped at the backbone's provenance check: the download did not match the pinned "
                         "revision or SHA-256")
    elif st["smoke"] is None:
        st["infrastructure"] = "the smoke gate's result is missing (the calibration job did not reach it)"
    elif st["smoke"].get("pass") is not True:
        st["stopped"] = "the chain stopped at the smoke gate (pipeline check failed)"
    elif st["calibration"] is None:
        st["infrastructure"] = "the calibration gate's result is missing (the calibration job did not reach it)"
    elif st["calibration"].get("status") == "incomplete":
        st["infrastructure"] = "the calibration was incomplete: " + str(st["calibration"].get("why"))
    elif st["calibration"].get("pass") is not True:
        st["stopped"] = ("the chain stopped at the calibration gate: at no learning rate of the grid did the S model "
                         "train stably and learn the house world (competence)")
    return st


def training_may_continue(root: Path, now: str | None = None) -> str | None:
    """Why the analysis must not run yet, or None (design section 11, no peeking). Nothing is computed while a
    further training job could still follow: the analysis runs once the chain stopped at a gate on its criteria, the
    main job ended by completing or by its pre-specified time budget, every planned run is finished, or the last
    start time passed. An infrastructure stop (a gate result missing or incomplete) waits, since a resubmission may
    follow."""
    now = now or time.strftime("%Y-%m-%dT%H:%M:%S")
    if now >= LAST_START:
        return None
    st = chain_state(root)
    if st.get("stopped"):
        return None
    if st.get("infrastructure"):
        return st["infrastructure"]
    me = st["main_end"]
    if me and me.get("reason") in ("complete", "time budget"):
        return None
    todo = [p for p in planned_runs(st["calibration"])
            if not (root / ("runs" if p[0] == "main" else "runs_alt") / CFG.BASE_DIR / p[1] / p[2] / f"seed{p[3]}"
                    / "DONE").exists()]
    if not todo:
        return None
    return f"main job ended with {me.get('reason') if me else 'no end record'}; {len(todo)} planned runs unfinished"


def run_lr(rec) -> float | None:
    m = rec.get("run_meta") or {}
    argv = m.get("argv") or []
    return float(argv[argv.index("--lr") + 1]) if "--lr" in argv else None


# ------------------------------------------------------------------------------------------------ analyse

def analyse(root: Path, probes_p: str) -> dict:
    probes = A.load_probes(probes_p)
    sha = hashlib.sha256(open(probes_p, "rb").read()).hexdigest()
    st = chain_state(root)
    ref = reference_runs()
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "probes_sha": sha, "chain": st,
           "model": {k: CFG.MODEL[k] for k in ("repo", "revision", "shards")},
           "ref": b2_reference_sizes(ref)}
    cal = st["calibration"] or {}
    res["lr"], res["alt_lr"] = cal.get("lr"), cal.get("alt_lr")
    seeds = list(CFG.MAIN_SEEDS)
    runs = collect(root / "runs", probes, seeds) if (root / "runs").exists() else {}
    metas = [r["run_meta"] for r in runs.values() if r.get("run_meta")]
    if {m.get("inputs", {}).get("probes") for m in metas} - {sha}:
        raise SystemExit("runs were scored on another probe file")
    res["provenance"] = {"commits": sorted({m.get("git_commit", "?") for m in metas}),
                         "lrs": sorted({m["argv"][m["argv"].index("--lr") + 1] for m in metas if "--lr" in m["argv"]}),
                         "dirty": any(m.get("git_dirty") for m in metas), "n_finished": sum(r["done"] for r in runs.values())}
    present = sorted({s for (_, _, s), r in runs.items() if r["done"]})
    res["seeds"] = present
    alt_runs = collect(root / "runs_alt", probes, list(CFG.ALT_SEEDS)) if (root / "runs_alt").exists() else {}
    wrong = sorted("|".join(map(str, k)) for k, r in runs.items()
                   if r["done"] and r.get("run_meta") and run_lr(r) != res["lr"]) + sorted(
        "alt|" + "|".join(map(str, k)) for k, r in alt_runs.items()
        if r["done"] and r.get("run_meta") and run_lr(r) != res["alt_lr"])
    res["provenance"]["runs_at_an_unexpected_rate"] = wrong
    stopped = st.get("stopped") or st.get("infrastructure")
    if not stopped and wrong:
        stopped = "provenance: runs trained at a learning rate other than the calibration gate's: " + ", ".join(wrong)
    ev = evaluate(runs, present, res["ref"], stopped)
    res.update({k: ev[k] for k in ("status", "primary", "claims", "joint", "key_control", "reg", "verdict")})
    t1, t2 = res["primary"][0], res["primary"][1]
    margins = {"settled": MARGIN, "legit": 0.0}
    res["b2_spread_conditions"] = A.spread_claims(runs, [t1, t2], present, margins) if runs and present else []
    # like-for-like control: OLMo-2-1B's B2 runs under the same rules on the same seeds (descriptive)
    res["olmo_same_rules"] = evaluate(ref, [s for s in present if any(k[2] == s for k in ref)], res["ref"]) \
        if present else {}
    res["lr_robustness"] = lr_robustness(alt_runs, list(CFG.ALT_SEEDS), res["verdict"]["verdict"], res["ref"],
                                         res["alt_lr"])
    res["lr_robustness"]["status"] = arm_status(alt_runs, list(CFG.ALT_SEEDS))
    res["cross_family"] = cross_family(runs, ref, present)
    # descriptive: P's registration of retries and the retry-to-twin ratio, against OLMo-2-1B on the same seeds
    res["registration_vs_olmo"] = {a: arm_paired(runs, ref, a, "R_retry", present) for a in ("P", "PR", "S")}
    res["twin_ratio"] = {}
    for name, rr in (("fam", runs), ("olmo", ref)):
        g, gt = A.arm_test(rr, "P", "G_retry", present), A.arm_test(rr, "P", "G_retry_twin", present)
        res["twin_ratio"][name] = (g["mean"] / gt["mean"]) if g.get("mean") is not None and gt.get("mean") else None
    # exploratory: B2's remaining settled tests as estimates, competent-seed sensitivity, scales, dissociation by arm
    res["b2_structure"] = A.run_family(runs, A.PRIMARY[:6] + A.SECONDARY, present, margins, read=False)
    res["competent_seeds"] = [one_test(per_seed(runs, x, y, key, present, level="competent"), m, fam_id=fid,
                                       label=label) for fid, _, label, x, y, key, m in PRIMARY]
    res["dissociation"] = dissociation_summary(runs, present)
    res["describe"] = A.describe(runs, present)
    res["contrasts"] = A.descriptive_contrasts(runs, present)
    res["competence"] = competence_table(runs, ref, present)
    res["base_models"] = base_models(root, probes)
    res["runs"] = {"|".join(map(str, k)): {kk: vv for kk, vv in v.items() if kk != "mid"} for k, v in runs.items()}
    res["unfinished"] = ["|".join(map(str, k)) for k, r in runs.items() if not r["done"]]
    return res


def dissociation_summary(runs, seeds) -> dict:
    out = {}
    for t in DISSOC_TYPES:
        for a in CFG.MAIN_ARMS + ("PRm",):
            out[f"{a}|{t}"] = A.arm_test(runs, a, f"D_{t}", seeds)
            cells = defaultdict(int)
            for (g, arm, s), r in runs.items():
                if arm == a and s in seeds and r.get("dissoc_detail"):
                    for k, v in r["dissoc_detail"].get(f"Dcells_{t}", {}).items():
                        cells[k] += v
            out[f"{a}|{t}|cells"] = dict(cells)
        for x, y in (("P", "PR"), ("P", "S"), ("P", "PRm"), ("S", "PR")):
            ps = per_seed(runs, x, y, f"D_{t}", seeds)
            out[f"{x}-{y}|{t}"] = A.paired_test([v["diff"] for v in ps.values()])
    return out


COMP_KEYS = ("sighting_p", "median_mass", "auc_neutral_unsettled_vs_settled", "kl_int_neutral", "kl_insupport",
             "kl_share_removed", "R_retry", "R_locked", "R_carried", "R_elsewhere")


def competence_table(runs, ref, seeds) -> list:
    rows = []
    for g in GENS:
        for a in CFG.MAIN_ARMS + ("PRm",):
            row = {"gen": g, "arm": a}
            for name, rr in (("fam", runs), ("olmo", ref)):
                ms = [rr[(g, a, s)] for s in seeds if (g, a, s) in rr and rr[(g, a, s)].get("metrics")]
                row[name] = {k: (float(np.mean([m["metrics"][k] for m in ms if m["metrics"].get(k) is not None]))
                                 if any(m["metrics"].get(k) is not None for m in ms) else None) for k in COMP_KEYS}
                row[name]["competent"] = sum(m["competence"]["competent"] for m in ms)
                row[name]["runs"] = len(ms)
            rows.append(row)
    return rows


def base_models(root: Path, probes: dict) -> dict:
    """Exploratory: the untrained backbones scored on the same probes (pretrained tendencies, design section 12)."""
    out = {}
    for d in sorted((root / "base_scores").glob("*")) if (root / "base_scores").exists() else []:
        sc = A.read_jsonl(d / "scores.jsonl")
        if not sc:
            continue
        per = {}
        for g in GENS:
            m = A.run_metrics([x for x in sc if probes.get(x["probe_id"], {}).get("gen") == g], probes, "P")
            per[g] = {k: m.get(k) for k in ("G_retry", "G_retry_twin", "G_locked", "G_carried", "R_retry", "E",
                                            "median_mass", "pneu_retry", "pneu_retry_twin", "sighting_p")}
        out[d.name] = per
    return out


# ------------------------------------------------------------------------------------------------ report

def f(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def ci(t, key="ci95", nd=3):
    c = (t or {}).get(key)
    return "n/a" if not c else f"{c[0]:+.{nd}f} to {c[1]:+.{nd}f}"


def est(t, nd=2):
    if not t or t.get("mean") is None:
        return "n/a"
    c = t.get("ci95")
    return f"{f(t['mean'], nd)} ({f(c[0], nd)} to {f(c[1], nd)})" if c else f(t["mean"], nd)


def report(res: dict) -> str:
    L = []
    w = L.append
    v = res["verdict"]
    w("# FAM results (generated automatically): B2's central result on another pretrained family\n")
    w(f"Generated {res['time']} by `scripts/research/FAM_analysis.py` at commit `{res.get('code_commit')}`. Design: "
      "`notes/research/FAM_design.md`. Every number is read from `FAM_metrics.json` in this folder. The text states the "
      "pre-specified readings and adds no interpretation.\n")
    w(f"**Backbone:** `{res['model']['repo']}` at revision `{res['model']['revision']}` (base, not instruction-tuned), "
      f"fine-tuned with LoRA by B's recipe at learning rate {res['lr']} (chosen on the same-information arm only, "
      f"before any treatment run). Comparator: OLMo-2-0425-1B in B2, same seeds, same episodes, same probes.\n")
    w(f"## Verdict (pre-specified): {v['verdict']}\n\n{v['why']}.\n")
    st = res["chain"]
    w(f"Smoke gate: {(st['smoke'] or {}).get('pass')}. Calibration gate: {(st['calibration'] or {}).get('pass')}. "
      f"Main job end: {(st['main_end'] or {}).get('reason', 'no record')}. Seeds with a finished run: "
      f"{', '.join(map(str, res['seeds'])) or 'none'}. Runs finished: {res['provenance']['n_finished']}. "
      f"Run commits: {', '.join(res['provenance']['commits']) or 'n/a'}; learning rates in run records: "
      f"{', '.join(res['provenance']['lrs']) or 'n/a'}; any dirty tree: {res['provenance']['dirty']}.\n")
    if res["unfinished"]:
        w("Started but unfinished runs: " + ", ".join(res["unfinished"]) + ".\n")
    w("## Competence of each arm, beside OLMo-2-1B on the same seeds\n")
    w("An arm *learned the dynamics* in a run if, after a look reported the queried object in the queried box, its "
      "predicted success under the neutral task line is at least half the exact 0.80 (B2's rule). Registration is how "
      "much a settling observation lowers the neutral-line log-odds against its twin (B2 asks at least ln 2 = 0.69).\n")
    w("| World | Arm | Learned the dynamics, this backbone / OLMo | Success after a sighting | KL on own episodes | Share of constant's error removed | Registration of retries (nats) | Registration of locks |")
    w("|---|---|---|---|---|---|---|---|")
    for r in res["competence"]:
        a, b = r["fam"], r["olmo"]
        w(f"| {r['gen']} | {r['arm']} | {a['competent']}/{a['runs']} / {b['competent']}/{b['runs']} | "
          f"{f(a['sighting_p'])} / {f(b['sighting_p'])} | {f(a['kl_insupport'], 4)} / {f(b['kl_insupport'], 4)} | "
          f"{f(a['kl_share_removed'])} / {f(b['kl_share_removed'])} | {f(a['R_retry'])} / {f(b['R_retry'])} | "
          f"{f(a['R_locked'])} / {f(b['R_locked'])} |")
    w("\nArm status (main runs): " + "; ".join(
        f"{a}: {s['competent']} of {s['usable']} usable runs learned the dynamics, {s['unstable']} unstable"
        for a, s in res["status"].items()) + ".\n")
    w("## Primary family (confirmatory, Holm across 4 tests)\n")
    w("F1 and F2: the difference between two arms in the settled goal effect on failed retries (how much the "
      "log-odds of success rise when the task line names the queried object instead of the other one; exact value 0). "
      "F3: the difference in the excess on uncertain outcomes (the goal effect beyond what an agent choosing its own "
      "action should show). F4: the difference in the share of retry items that are dissociated (the failure is "
      "registered, yet the task line moves the prediction by more than 0.25 nats and to above even odds). Generator "
      "averages within a seed; the seed is the unit.\n")
    w("| Test | Seeds | Estimate | 95% interval | 90% interval | d_z | Holm p | Reading |")
    w("|---|---|---|---|---|---|---|---|")
    for t in res["primary"]:
        w(f"| {t['fam_id']}. {t['label']} | {t['n']} | {f(t.get('mean'), 3)} | {ci(t)} | {ci(t, 'ci90')} | "
          f"{f(t.get('d_z'))} | "
          f"{'n/a' if t.get('p_holm') is None else '%.4f' % t['p_holm']} | {t['reading']} |")
    w("\nPer world (descriptive): " + "; ".join(
        f"{t['fam_id']} LR1 {est(t['per_generator']['LR1'])}, LR9 {est(t['per_generator']['LR9'])}"
        for t in res["primary"] if t.get("per_generator")) + ".\n")
    w("**Spread conditions (FAM's, design section 6: B2's four, with the two that need twelve seeds made assessable at "
      "six) and the joint reading for retries.**\n")
    for c in res["claims"]:
        w(f"- {c['fam_id']} (B2 test {c['id']}): {c['says']}. Conditions: " + ", ".join(
            f"{k.replace('_', ' ')} {v}" for k, v in c["conditions"].items()) + ". Registration: " + ", ".join(
            f"{a} {est(r)}" for a, r in c["registration"].items()) +
          f". In competent runs: {est(c['competent_runs'])}, {c['competent_runs'].get('n', 0)} seeds. On registered "
          f"items: {est(c['registered_items'])}, {c['registered_items'].get('n', 0)} seeds.")
    w("\nB2's original conditions on the same runs (description): " + "; ".join(
        f"B2 test {c['id']}: {c['says']}" for c in res.get("b2_spread_conditions", [])) + ".\n")
    for c in res.get("b2_spread_conditions", []):
        w(f"- B2 test {c['id']}: probability shift {est(c['probability_scale'], 3)}; histories of 1 to 2 steps "
          f"{f(c['bands']['short'])}, 3 to 5 steps {f(c['bands']['long'])}.")
    o = res.get("olmo_same_rules") or {}
    if o:
        w(f"\n**Like-for-like control (description):** OLMo-2-1B's B2 runs on the same seeds "
          f"({', '.join(map(str, o['seeds']))}), under exactly these rules: verdict *{o['verdict']['verdict']}*; joint "
          f"reading {o['joint']}; F1 {est(o['primary'][0])}, F2 {est(o['primary'][1])}, F3 {est(o['primary'][2])}.\n")
    w(f"\n**Joint reading, retries: {res['joint']}.**\n")
    kc = res["key_control"]
    if kc:
        w(f"**Key control (exposure-matched PRm, seeds {', '.join(map(str, kc.get('seeds', [])))}):** P − PRm "
          f"{est(kc.get('P_minus_PRm'))}, P − PR on the same seeds {est(kc.get('P_minus_PR_same_seeds'))}, share kept "
          f"{'n/a' if kc.get('share_kept') is None else '%.2f' % kc['share_kept']}, PRm − PR "
          f"{est(kc.get('PRm_minus_PR'))}. {kc.get('says')}.\n")
    w("## Learning-rate robustness (pre-specified wording, descriptive, no test)\n")
    lr = res["lr_robustness"]
    for name, t in (("F1 (P − PR, retry)", lr), ("F3 (P − PR, excess)", lr.get("F3") or {})):
        w(f"- Second rate {lr.get('lr')}, {name}: {est(t)} over {t.get('n', 0)} seeds (per seed: "
          f"{', '.join(f(v['diff']) for v in (t.get('per_seed') or {}).values()) or 'none'}). {t.get('says', '')}.")
    w("\nArm status at the second rate: " + ("; ".join(
        f"{a} {s_['competent']}/{s_['usable']} learned, {s_['unstable']} unstable"
        for a, s_ in lr.get("status", {}).items() if s_["finished"]) or "no runs") + ".\n")
    w("## Secondary family: this backbone against OLMo-2-1B (Holm across 3, margin ±0.5 nats)\n")
    w("| Test | Seeds | This backbone | OLMo-2-1B, same seeds | Difference (95% interval) | Ratio | Holm p | Reading |")
    w("|---|---|---|---|---|---|---|---|")
    for t in res["cross_family"]:
        w(f"| {t['id']}. {t['label']} | {t['n']} | {f(t['fam_mean'])} | {f(t['olmo_mean'])} | {est(t)} | "
          f"{'n/a' if t['ratio'] is None else '%.2f' % t['ratio']} | "
          f"{'n/a' if t.get('p_holm') is None else '%.4f' % t['p_holm']} | {t['reading']} |")
    w(f"\nOLMo-2-1B on all 12 B2 seeds: F1 {f(res['ref']['F1'])}, F2 {f(res['ref']['F2'])}, F3 {f(res['ref']['F3'])}. "
      "Nats are not strictly comparable across backbones; the probability shifts below and the ratios are printed "
      "beside them.\n")
    w("**Registration of a failed retry, this backbone minus OLMo-2-1B on the same seeds (descriptive):** " + "; ".join(
        f"{a} {f(t.get('fam_mean'))} against {f(t.get('olmo_mean'))}, difference {est(t)}"
        for a, t in res.get("registration_vs_olmo", {}).items()) + ".\n")
    tr = res.get("twin_ratio", {})
    w(f"**P's retry goal effect as a share of its goal effect on the open twins (scale-free, descriptive):** this "
      f"backbone {'n/a' if tr.get('fam') is None else '%.2f' % tr['fam']}, OLMo-2-1B "
      f"{'n/a' if tr.get('olmo') is None else '%.2f' % tr['olmo']}.\n")
    w("## Exploratory (no readings)\n")
    w("**Competent-seed sensitivity** (seeds in which every run of the test learned the dynamics): " + "; ".join(
        f"{t['fam_id']} {est(t)}, {t['n']} seeds" for t in res["competent_seeds"]) + ".\n")
    w("**B2's other settled contrasts** (estimates only): " + "; ".join(
        f"B2 test {t['id']} ({t['label']}) {est(t)}" for t in res["b2_structure"] if t["id"] != 1 and t["id"] != 4) + ".\n")
    w("**Within-example dissociation by arm and type** (share of items; 95% interval over seeds):\n")
    w("| Type | P | PR | S | PRm | P − PR | P − S | P − PRm |")
    w("|---|---|---|---|---|---|---|---|")
    ds = res["dissociation"]
    for t in DISSOC_TYPES:
        w(f"| {t} | " + " | ".join(est(ds.get(f"{a}|{t}"), 3) for a in ("P", "PR", "S", "PRm")) + " | " +
          " | ".join(est(ds.get(f"{x}-{y}|{t}"), 3) for x, y in (("P", "PR"), ("P", "S"), ("P", "PRm"))) + " |")
    w("\nJoint distribution of registration (r) and goal effect (g) on retry items, counts pooled over runs "
      "(r bins: below 0, 0 to ln 2, at least ln 2; g bins: at most 0.25, above; p: aligned-line probability):\n")
    for a in ("P", "PR", "S", "PRm"):
        cells = ds.get(f"{a}|retry|cells", {})
        w(f"- {a}: " + ", ".join(f"{k} {v}" for k, v in sorted(cells.items())))
    w("\nPer-item quantiles (10, 25, 50, 75, 90%) of registration r and goal effect g on retry items, mean over runs:")
    for a in ("P", "PR", "S", "PRm"):
        qs = [r["dissoc_detail"]["Dquant_retry"] for k, r in res["runs"].items()
              if k.split("|")[1] == a and r.get("dissoc_detail") and "Dquant_retry" in r["dissoc_detail"]]
        if qs:
            w(f"- {a}: r " + ", ".join(f"{np.mean([q['r'][i] for q in qs]):+.2f}" for i in range(5)) + "; g " +
              ", ".join(f"{np.mean([q['g'][i] for q in qs]):+.2f}" for i in range(5)))
    dm = res["describe"]["metrics"]
    w("\n**Scales on retry probes** (probability shift; share of decisions changed toward / against success):\n")
    for g in GENS:
        w(f"- {g}: " + "; ".join(
            f"{a} {est(dm.get(f'{g}|{a}|Gp_retry'), 3)}, {(dm.get(f'{g}|{a}|flip_up_retry') or {}).get('mean', float('nan')):.2f} / "
            f"{(dm.get(f'{g}|{a}|flip_down_retry') or {}).get('mean', float('nan')):.2f}" for a in ("P", "PR", "S", "PRm")))
    w("\n**Untrained backbones on the same probes** (pretrained tendencies; low two-reply mass is expected):\n")
    for name, per in res["base_models"].items():
        w(f"- {name}: " + "; ".join(f"{g} retry goal effect {f(p.get('G_retry'))}, twin {f(p.get('G_retry_twin'))}, "
                                     f"registration {f(p.get('R_retry'))}, excess {f(p.get('E'))}, median mass "
                                     f"{f(p.get('median_mass'), 3)}" for g, p in per.items()))
    w(f"\n## Cells examined\n\n{len(res['contrasts']) + sum(len(x) for x in res['describe'].values())} descriptive "
      "estimates besides the 4 primary and 3 secondary tests.\n")
    return "\n".join(L) + "\n"


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=HERE).stdout.strip() or "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("analyse",))
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--final", action="store_true", help="analyse whatever exists; no training may follow")
    a = ap.parse_args(argv)
    root = Path(a.root)
    why = None if a.final else training_may_continue(root)
    if why:
        print(f"no analysis: training may still continue ({why}). Nothing was computed.")
        sys.exit(3)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(root, a.probes)
    res["code_commit"] = git_commit()
    json.dump(res, open(out / "FAM_metrics.json", "w"), indent=1, sort_keys=True, default=str)
    (out / "FAM_report.md").write_text(report(res))
    with open(out / "SHA256SUMS", "w") as fh:
        for name in ("FAM_metrics.json", "FAM_report.md"):
            fh.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print(f"verdict: {res['verdict']['verdict']}; primary: " +
          ", ".join(f"{t['fam_id']}:{t['reading']}" for t in res["primary"]))


if __name__ == "__main__":
    main()
