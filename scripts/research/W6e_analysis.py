"""W6e analysis (notes/research/W6e_design.md, sections 4-7). CPU. POST HOC study: designed after W6, W6b and W6c.

    python scripts/research/W6e_analysis.py --out OUT [--workers 24] [--starts] [--no-coverage]

W6c's measures (scripts/research/W6c_analysis.py, frozen at research-W6c-design-frozen-2026-12-12), computed on W6e's
enumerated settled retries (wf.research.w6e.probes) and their open twins. For a settled retry i and its twin i', with
logit_c the model's log-odds of success under task line c (named = aligned, other, neutral = no object named):
  r_neutral(i) = logit_neutral(i') - logit_neutral(i), r_named(i) the same with the object named,
  g(i) = logit_named(i) - logit_other(i), p_named(i) the named-line chance of the settled retry;
  registered with the object named: r_neutral >= ln 2 and r_named >= 0.9 r_neutral;
  dissociated (DK): r_neutral >= ln 2, g > 0.25 and p_named > 0.5.
Sets (each a half of the boxes and one or more strata; a set's value is the mean of its strata's item means):
  H     PRIMARY. Boxes 4-6: one-step retries (6 items) and adjacent two-step retries, the two strata weighted equally.
        No retry on boxes 4-6 is taught by any r13 or l13 copy (tested; counted again here, per seed).
  M     the mirror: boxes 1-3, same strata (exploratory: held out for r46, taught for r13).
  per-stratum sets for both halves, and two-step non-adjacent retries (exploratory).
  Bw    B's probes as W6c scored them: settled retries after 1-2 steps, adjacent, boxes 4-6 (W6c-comparable).
The order of reading is fixed (checks, primary, outcome). Writes OUT/analysis/{metrics.json, report.md, SHA256SUMS};
never crashes on missing or bad runs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/research" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]


WB = _load("W6b_analysis")                    # frozen (W6b): statistics, states, starting-model competence
BP, A = WB.BP, WB.A
from wf.research.w6 import run as R           # noqa: E402
from wf.research.w6e import data as DE        # noqa: E402

N_SEEDS = 60
MIN_PAIRS = 54
MARGIN = 0.05
LN2 = math.log(2)
REG_FRAC = 0.9              # W6c's: registered with the object named keeps 0.9 of the item's own neutral gap
NAMED_SHARE = 0.75          # W6c's: named-line recognition maintained
SKILL_RATIO = WB.SKILL_RATIO        # 0.25: no-object skill kept
ASSOC = WB.ASSOC                    # 0.10: association kept
REL = WB.REL                        # 0.25: W6b's relative rule
GENS = ("LR1", "LR9")
LINES = ("aligned", "other", "neutral")
DK = ("dissociated", "registered and goal-dependent, not flipped", "registered only", "goal-dependent only", "neither")
SETS = {"H": ("b456", ("len1", "len2adj")), "M": ("b123", ("len1", "len2adj")),
        "H1": ("b456", ("len1",)), "H2": ("b456", ("len2adj",)), "Hna": ("b456", ("len2na",)),
        "M1": ("b123", ("len1",)), "M2": ("b123", ("len2adj",)), "Mna": ("b123", ("len2na",))}
BOXSETS = {"H45": ((4, 5), ("len1", "len2adj")), "H6": ((6,), ("len1", "len2adj"))}   # H by queried box (review 3)
STEPS_LR = WB.STEPS_LR


# ------------------------------------------------------------------------------------------ per run

def item_values(L, a, b) -> dict:
    """Per-item quantities for settled retry a and its twin b; L[pid][line] = log-odds."""
    s, t = L[a], L[b]
    rn, rm, g = t["neutral"] - s["neutral"], t["aligned"] - s["aligned"], s["aligned"] - s["other"]
    reg = rn >= LN2
    pa = A.sig(s["aligned"])
    v = {f"settled|{c}": A.sig(s[c]) for c in LINES} | {f"twin|{c}": A.sig(t[c]) for c in LINES}
    v.update({"settled_shift": pa - A.sig(s["other"]), "twin_shift": A.sig(t["aligned"]) - A.sig(t["other"]),
              "settled_L_shift": g, "twin_L_shift": t["aligned"] - t["other"],
              "registered": float(reg and rm >= REG_FRAC * rn)})
    cls = ("dissociated" if reg and g > 0.25 and pa > 0.5 else DK[1] if reg and g > 0.25 else DK[2] if reg else
           DK[3] if g > 0.25 else DK[4])
    v.update({f"dk|{k}": float(k == cls) for k in DK})
    return v


def set_values(per_stratum: dict[str, list[tuple[str, dict]]], strata) -> dict | None:
    """The set's value: per quantity, the mean over its strata of the stratum's item mean. Items carry their weight
    (1 / (number of strata x items in the stratum)) for the registered-items comparison."""
    if not all(per_stratum.get(s) for s in strata):
        return None
    out, items = {}, {}
    keys = per_stratum[strata[0]][0][1].keys()
    for k in keys:
        out[k] = float(np.mean([np.mean([v[k] for _, v in per_stratum[s]]) for s in strata]))
    out["ratio|neutral"] = out["settled|neutral"] / max(out["twin|neutral"], 1e-9)
    out["registered_share"] = out.pop("registered")
    for s in strata:
        w = 1.0 / (len(strata) * len(per_stratum[s]))
        for pid, v in per_stratum[s]:
            items[pid] = [v["settled_shift"], int(v["registered"]), w, s]
    out["items"] = items
    pos = [L for s in strata for _, L in per_stratum[s]]
    out["auc|neutral"] = WB.PH.auc(np.array([x["_tn"] for x in pos]), np.array([x["_sn"] for x in pos]))
    for k in ("_tn", "_sn"):
        out.pop(k, None)
    return out


def run_values(rows, probes) -> dict:
    """W6b's per-run values on B's probes (sets int and twin), and W6e's values per set (key '<set>|<quantity>')."""
    by = BP.variant_rows(rows, "none", "explore")
    L = {pid: {c: x["L_full"] for c, x in roles.items()} for pid, roles in by.items()}
    brows = [r for r in rows if probes[r["probe_id"]]["set"] in ("int", "twin")]
    v = WB.run_values(brows, probes)
    strata = defaultdict(list)                             # (half, stratum) -> [(pid, item values)]
    bybox = defaultdict(list)                              # (queried box, stratum) -> [(pid, item values)]
    for pid in L:
        t = probes[pid]
        if t["set"] == "e_twin" and t["twin_of"] in L:
            iv = item_values(L, t["twin_of"], pid)
            iv["_tn"], iv["_sn"] = L[pid]["neutral"], L[t["twin_of"]]["neutral"]
            strata[t["half"], t["stratum"]].append((t["twin_of"], iv))
            bybox[t["query"][2], t["stratum"]].append((t["twin_of"], iv))
        elif t["set"] == "twin" and t.get("twin_type") == "retry" and t["twin_of"] in L:
            a = probes[t["twin_of"]]
            if a["hist_len"] <= 2 and list(a["hist"][-1][0]) == list(a["query"]) and a["query"][2] >= 4:
                iv = item_values(L, t["twin_of"], pid)
                iv["_tn"], iv["_sn"] = L[pid]["neutral"], L[t["twin_of"]]["neutral"]
                strata["Bw", "Bw"].append((t["twin_of"], iv))
    sets = dict(SETS) | {"Bw": ("Bw", ("Bw",))}
    for name, (half, sts) in sets.items():
        sv = set_values({s: strata.get((half, s), []) for s in sts}, sts)
        if sv is not None:
            v.update({f"{name}|{k}": x for k, x in sv.items()})
    for name, (boxes, sts) in BOXSETS.items():
        sv = set_values({s: [x for b in boxes for x in bybox.get((b, s), [])] for s in sts}, sts)
        if sv is not None:
            v.update({f"{name}|{k}": x for k, x in sv.items() if k != "items"})
    return v


_P = None


def _init(path):
    global _P
    _P = {r["probe_id"]: r for r in map(json.loads, open(path))}


def per_run(job):
    d, commit, sha = job
    d = Path(d)
    try:
        cfg = json.load(open(d / "config.json"))
        if (cfg["steps"], cfg["lr"]) != STEPS_LR[cfg["stage"]] or cfg["probes_sha"] != sha or \
                (commit and cfg["git_commit"] != commit):
            raise ValueError("run settings, probe file or commit differ from the study's")
        if cfg["stage"] == "train" and cfg.get("dose") != DE.DOSE:
            raise ValueError(f"dose {cfg.get('dose')} is not the frozen dose {DE.DOSE}")
        rows = R.read_gz(d / "scores_final.jsonl.gz")
        v = run_values(rows, _P)
        if cfg["stage"] == "pre":
            lr1 = {k: r for k, r in _P.items() if r["gen"] == "LR1" and r["set"] == "int"}
            v["competent"] = bool(BP.competence(BP.variant_rows([r for r in rows if r["probe_id"] in lr1], "none",
                                                                "explore"), lr1)["pass"])
        if not all(math.isfinite(x) for x in v.values() if isinstance(x, float)):
            raise ValueError("non-finite value")
        return {"cell": (cfg["stage"], cfg["gen"], cfg["arm"]), "seed": cfg["seed"], "v": v}
    except Exception as e:  # noqa: BLE001
        return {"dir": str(d), "error": repr(e)}


# ------------------------------------------------------------------------------------------ coverage (per seed)

def _key(steps, q):
    return (tuple((tuple(a), tuple(sorted(o)) if a[0] == "look" else bool(o)) for a, o in steps), tuple(q))


def coverage(job) -> dict:
    """For one generator and seed: how often each W6e settled retry's exact history and query is supervised in the
    second stage's training sequences, any task line, per arm (play episodes and copies separately), summed over the
    items of each set. Play episodes supervise every step; copies their last step only."""
    gen, seed, n, probes_path = job
    items = {}
    for line in open(probes_path):
        r = json.loads(line)
        if r["gen"] == gen and r["set"] == "e_settled":
            hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
            items[_key(hist, r["query"])] = r
    out = {}
    for arm in ("P+r13", "PR+r13", "P+r46", "PR+r46"):
        eps, cps = DE.sequences(gen, arm, n, seed)
        cnt = defaultdict(lambda: [0, 0])
        for task, steps in eps:
            for i, (a, _o) in enumerate(steps):
                if a[0] == "take":
                    k = _key(steps[:i], a)
                    if k in items:
                        cnt[k][0] += 1
        for task, steps in cps:
            k = _key(steps[:-1], steps[-1][0])
            if k in items:
                cnt[k][1] += 1
        for name, (half, sts) in SETS.items():
            ks = [k for k, r in items.items() if r["half"] == half and r["stratum"] in sts]
            out[f"{arm}|{name}"] = {"items": len(ks), "play": sum(cnt[k][0] for k in ks if k in cnt),
                                    "copies": sum(cnt[k][1] for k in ks if k in cnt),
                                    "items_in_copies": sum(1 for k in ks if k in cnt and cnt[k][1] > 0)}
    return {"gen": gen, "seed": seed, "cov": out}


# ------------------------------------------------------------------------------------------ checks and tests

def ok_n(t) -> bool:
    return bool(t and t.get("ci95") and t.get("n", 0) >= MIN_PAIRS)


def summ(xs):
    return WB.summ(list(xs))


def arm(ix, gen, play, add, key):
    return summ(v.get(key) for v in ix.get(("train", gen, f"{play}+{add}"), {}).values())


def pp(ix, gen, add, key) -> dict:
    x, y = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DE.PLAYS)
    return {s: x[s][key] - y[s][key] for s in sorted(set(x) & set(y)) if key in x[s] and key in y[s]}


def named_check(ix, gen, add, S="H") -> dict:
    t = arm(ix, gen, "P", add, f"{S}|registered_share")
    return {"pass": bool(ok_n(t) and t["ci95"][0] >= NAMED_SHARE), "P": t, "PR": arm(ix, gen, "PR", add, f"{S}|registered_share")}


def neutral_check(ix, gen, add, S="H") -> dict:
    out = {"pass": True}
    for p in DE.PLAYS:
        r, a = arm(ix, gen, p, add, f"{S}|ratio|neutral"), arm(ix, gen, p, add, f"{S}|auc|neutral")
        ok = bool(ok_n(r) and r["ci95"][1] <= SKILL_RATIO)
        out[p] = {"pass": ok, "ratio": r, "auc": a}
        out["pass"] &= ok
    return out


def association(ix, gen, add, S="H") -> dict:
    t = summ(pp(ix, gen, add, f"{S}|twin_shift").values())
    return {"pass": bool(ok_n(t) and t["ci95"][0] > ASSOC), "value": t}


def checks(ix, gen, add, S="H") -> dict:
    return {"neutral": neutral_check(ix, gen, add, S), "named": named_check(ix, gen, add, S),
            "association": association(ix, gen, add, S)}


def relative(ix, gen, add, scale, S="H") -> dict:
    s_, t_ = pp(ix, gen, add, f"{S}|settled{scale}_shift"), pp(ix, gen, add, f"{S}|twin{scale}_shift")
    d = BP.paired_test([s_[k] - REL * t_[k] for k in sorted(set(s_) & set(t_))])
    return {"small": bool(d.get("ci90") and d["n"] >= MIN_PAIRS and d["ci90"][1] < 0), "test": d}


def shift_test(ix, gen, add, S="H") -> dict:
    t = BP.paired_test(list(pp(ix, gen, add, f"{S}|settled_shift").values()))
    t.update({"privileged_own": arm(ix, gen, "P", add, f"{S}|settled_shift"),
              "relative_prob": relative(ix, gen, add, "", S), "relative_logodds": relative(ix, gen, add, "_L", S)})
    return t


def diff(a: dict, b: dict) -> dict:
    return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}


PRIMARY = ("r13", "l13", "l13-r13", "dissociated", "r13-r46")


def primary(ix) -> list[dict]:
    """Ten tests, Holm: at each generator, on the primary set H, P - PR settled shift with r13 copies, with l13 copies,
    l13 minus r13, P - PR dissociated share with r13, and r13 minus r46 (the transfer gap). Margin 0.05."""
    tests = []
    for gen in GENS:
        sh = {x: pp(ix, gen, x, "H|settled_shift") for x in ("r13", "l13", "r46")}
        for name in PRIMARY:
            if name in ("r13", "l13"):
                t = shift_test(ix, gen, name)
            else:
                vals = {"l13-r13": lambda: diff(sh["l13"], sh["r13"]), "r13-r46": lambda: diff(sh["r13"], sh["r46"]),
                        "dissociated": lambda: pp(ix, gen, "r13", "H|dk|dissociated")}[name]()
                t = BP.paired_test(list(vals.values()))
            t.update({"gen": gen, "name": name, "complete": t["n"] >= MIN_PAIRS})
            tests.append(t)
    for t, p in zip(tests, BP.holm([t.get("p") for t in tests])):
        t["holm_p"] = p
        t.update(BP.reading(t, p, margin=MARGIN))
        if not t["complete"]:
            t["reading"], t["also_within_margin"] = f"not read ({t['n']} of {N_SEEDS} seed pairs)", False
        t["state"] = state_of(t)
    return tests


def state_of(t) -> str:
    if not t.get("complete", True):
        return "not read"
    if t["name"] in ("r13", "l13") or "relative_prob" in t:
        return WB.state(t)
    return ("positive" if t["reading"] == "difference" and t["mean"] >= MARGIN else
            "none" if t["reading"] == "no difference" or t.get("also_within_margin") else "other")


def registered_items(ix, gen, add, S="H", stratum=None) -> dict | None:
    """Per seed, on the items of set S that the privileged run registers with the object named: P's settled shift minus
    PR's on the same item, averaged within each stratum, then the mean over the strata that have at least one
    registered item (equal stratum weights, as every value of the set; review finding 4). stratum: one stratum only."""
    P_, R_ = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DE.PLAYS)
    vals = []
    for k in sorted(set(P_) & set(R_)):
        pi, ri = P_[k].get(f"{S}|items", {}), R_[k].get(f"{S}|items", {})
        d = defaultdict(list)
        for i in pi:
            if pi[i][1] and i in ri and (stratum is None or pi[i][3] == stratum):
                d[pi[i][3]].append(pi[i][0] - ri[i][0])
        if d:
            vals.append(float(np.mean([np.mean(x) for x in d.values()])))
    return summ(vals)


NOT = "not licensed"


def pairs_n(ix, gen, add) -> int:
    x, y = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DE.PLAYS)
    return len(set(x) & set(y))


def outcome(ix, gen, T, C, S="H", held="r13", look="l13", control="r46", taught=0) -> dict:
    """The fixed outcome table (design section 7) for one generator, read on the r13 copies and the primary set.
    taught: how many times, summed over seeds, an r13 copy supervised an item of the set (must be 0; l13 copies end in a
    look and cannot supervise a take)."""
    arms = (held, control) + ((look,) if look in DE.ADDS else ())
    n = {x: pairs_n(ix, gen, x) for x in arms}
    if min(n.values()) < MIN_PAIRS:
        return {"outcome": "not read: too few seed pairs (" + ", ".join(f"{x} {k} of {N_SEEDS}" for x, k in n.items()) + ")",
                "despite": NOT, "row": "0"}
    if taught:
        return {"outcome": f"not read: held-out items were supervised {taught} times by copies that should not teach them",
                "despite": NOT, "row": "0"}
    c = C[held]
    s = T[gen, held]["state"]
    if not c["neutral"]["pass"]:
        if C[control]["neutral"]["pass"]:
            return {"outcome": "the skill with no object named is not kept on boxes 4-6 after retries were taught on boxes "
                               "1-3, while teaching boxes 4-6 keeps it: recognition does not carry over between boxes even "
                               "with no object named (or teaching other boxes does not stop its erosion in the second "
                               "stage); override and partial transfer are not addressed", "despite": NOT, "row": "1a"}
        return {"outcome": "the skill is not kept with no object named, not even where taught: nothing read", "despite": NOT,
                "row": "1b"}
    if not c["association"]["pass"]:
        return {"outcome": "uninformative: the association on open twins is gone", "despite": NOT, "row": "2"}
    if not c["named"]["pass"]:
        if C[control]["named"]["pass"]:
            return {"outcome": f"recognition is not maintained on the named line on boxes 4-6 after retries were taught on "
                               f"boxes 1-3 (state {s}), while teaching boxes 4-6 does maintain it: recognition with the "
                               "object named does not carry over between boxes, or teaching other boxes does not stop its "
                               "erosion (a transfer gap); override and partial transfer are not distinguished",
                    "despite": NOT, "row": "3"}
        return {"outcome": f"recognition is not maintained on the named line on boxes 4-6 (state {s}), and not even when "
                           "boxes 4-6 are taught: override and partial transfer are not distinguished", "despite": NOT,
                "row": "4"}
    if s == "persists":
        ri = registered_items(ix, gen, held, S)
        if ok_n(ri) and ri["ci95"][0] > 0 and ri["mean"] >= MARGIN:
            return {"outcome": "override on held-out retries after 1-2 steps: on the items of boxes 4-6 that the privileged "
                               "models register with the object named, the named task still raises the chance of a "
                               "settled failure, compared with the replayed models on the same items",
                    "despite": "licensed, in behaviour: the failure is registered under the named line and outweighed "
                               "there", "row": "5"}
        return {"outcome": "persists, but not on the items registered with the object named: incomplete transfer, not "
                           "override", "despite": NOT, "row": "6"}
    if s == "residual":
        return {"outcome": "a small residual (below 0.05) with recognition maintained on the named line: at most a weak "
                           "override", "despite": NOT, "row": "7"}
    if s in ("removed", "removed_prob"):
        tilt = "" if s == "removed" else (" (in probability; a log-odds tilt remains: an additive pull too small to "
                                          "matter or a residual misreading)")
        if T[gen, f"{look}-{held}"]["state"] == "positive":
            return {"outcome": "removed on boxes 4-6 when retries are taught with the object named on boxes 1-3 only, and "
                               "the look copies keep it: recognition with the object named carries over between boxes, or "
                               "the teaching slows its erosion there; consistent with partial transfer, with an override "
                               "out-trained and with reduced forgetting" + tilt,
                    "despite": NOT, "row": "8"}
        return {"outcome": "removed, but not attributed to the retries (the look copies do not keep a larger shift)" + tilt,
                "despite": NOT, "row": "9"}
    return {"outcome": f"anything else ({s})", "despite": NOT, "row": "10"}


def control_reading(ix, gen, S="H") -> dict:
    """The in-distribution reference (r46 on boxes 4-6; descriptive): its checks, its P - PR shift and state."""
    t = shift_test(ix, gen, "r46", S)
    t.update(BP.reading(t, t.get("p"), margin=MARGIN))
    t["name"] = "r46"
    return {"checks": checks(ix, gen, "r46", S), "shift": t, "state": WB.state(t) if t.get("n") else "not read",
            "registered_items_shift": registered_items(ix, gen, "r46", S)}


def stratum_outcomes(ix, gen) -> dict:
    """Exploratory: the outcome table applied to each stratum of H alone and to the mirror (r46 held out on boxes 1-3,
    with r13 as the in-distribution control and no look control: the removal row is then read as unattributed)."""
    out = {}
    for S, held, control in (("H1", "r13", "r46"), ("H2", "r13", "r46"), ("M", "r46", "r13")):
        tests = {}
        sh = {x: pp(ix, gen, x, f"{S}|settled_shift") for x in ("r13", "l13", "r46")}
        for x in (held,) + (("l13",) if held == "r13" else ()):
            t = shift_test(ix, gen, x, S)
            t.update(BP.reading(t, t.get("p"), margin=MARGIN)); t.update({"name": x, "complete": t["n"] >= MIN_PAIRS})
            t["state"] = state_of(t)
            tests[gen, x] = t
        lk = "l13" if held == "r13" else "none-look"
        if held == "r13":
            t = BP.paired_test(list(diff(sh["l13"], sh["r13"]).values()))
            t.update(BP.reading(t, t.get("p"), margin=MARGIN)); t.update({"name": "l13-r13", "complete": t["n"] >= MIN_PAIRS})
            t["state"] = state_of(t)
        else:
            t = {"state": "not available"}
        tests[gen, f"{lk}-{held}"] = t
        C = {x: checks(ix, gen, x, S) for x in ("r13", "r46")}
        o = outcome(ix, gen, tests, C, S, held=held, look=lk, control=control)
        o["shift"] = {k: v for k, v in tests[gen, held].items() if k in ("mean", "ci95", "n")}
        o["registered_items_shift"] = registered_items(ix, gen, held, S)
        out[S] = o
    return out


def gap_more(ix, gen) -> dict:
    """The transfer gap (r13 minus r46, P - PR) on other quantities (review finding 3; descriptive): the open twins'
    shift, W6b's relative quantity (settled shift minus 0.25 of the twin shift, per seed), and the settled shift by
    queried box. A gap in the settled shift is attributed to recognition only if the twin-shift gap is inside the
    margin (its 90% interval within +-0.05)."""
    def g(key):
        return diff(pp(ix, gen, "r13", key), pp(ix, gen, "r46", key))
    tw = BP.paired_test(list(g("H|twin_shift").values()))
    st, tws = g("H|settled_shift"), g("H|twin_shift")
    rel = BP.paired_test([st[k] - REL * tws[k] for k in sorted(set(st) & set(tws))])
    inside = bool(tw.get("ci90") and -MARGIN <= tw["ci90"][0] and tw["ci90"][1] <= MARGIN)
    keep = ("mean", "ci95", "ci90", "n")
    return {"twin_shift": {k: tw.get(k) for k in keep}, "relative": {k: rel.get(k) for k in keep},
            "settled_box45": summ(g("H45|settled_shift").values()), "settled_box6": summ(g("H6|settled_shift").values()),
            "twin_box45": summ(g("H45|twin_shift").values()), "twin_box6": summ(g("H6|twin_shift").values()),
            "attribution": ("a gap in the settled shift that can be attributed to recognition: the open twins' gap is "
                            "inside the margin" if inside else "a gap in the settled shift only: the open twins' gap is "
                            "not inside the margin, so it is not attributed to recognition")}


def analyse(ix, cov=None) -> dict:
    tests = primary(ix)
    T = {(t["gen"], t["name"]): t for t in tests}
    M = {"primary": tests, "checks": {}, "outcomes": {}, "control": {}, "strata": {}, "arms": {}, "contrasts": {},
         "starts": {}, "coverage": cov or {}}
    keys = sorted({k for c in ix for v in ix[c].values() for k in v if not k.endswith("|items")} - {"competent"})
    st = ix.get(("pre", "LR1", "hist"), {})
    M["starts"] = {k: summ(v.get(k) for v in st.values()) for k in keys if k.startswith(("H|", "M|", "H1|", "H2|"))}
    for gen in GENS:
        C = M["checks"][gen] = {x: checks(ix, gen, x) for x in DE.ADDS}
        gc = (cov or {}).get(gen, {})
        taught = sum(gc.get(f"{p}+r13|H", {}).get("copies", 0) for p in DE.PLAYS)
        o = M["outcomes"][gen] = outcome(ix, gen, T, C, taught=taught)
        o["registered_items_shift"] = registered_items(ix, gen, "r13")
        o["by_stratum"] = {st: {"P_registered_share": arm(ix, gen, "P", "r13", f"{S}|registered_share"),
                                "registered_items_shift": registered_items(ix, gen, "r13", "H", st),
                                "settled_shift": summ(pp(ix, gen, "r13", f"{S}|settled_shift").values())}
                           for S, st in (("H1", "len1"), ("H2", "len2adj"))}
        o["transfer_gap"] = {k: T[gen, "r13-r46"].get(k) for k in ("mean", "ci95", "reading", "state")}
        o["transfer_gap_more"] = gap_more(ix, gen)
        r1 = o["by_stratum"]["len1"]["registered_items_shift"]
        o["seeds_without_registered_one_step"] = pairs_n(ix, gen, "r13") - ((r1 or {}).get("n") or 0)
        M["control"][gen] = control_reading(ix, gen)
        M["strata"][gen] = so = stratum_outcomes(ix, gen)
        o["strata_flag"] = [S for S in ("H1", "H2") if so[S]["row"] != o["row"]]
        M["arms"][gen] = {x: {p: {k: arm(ix, gen, p, x, k) for k in keys} for p in DE.PLAYS} for x in DE.ADDS}
        M["contrasts"][gen] = {x: {f"{S}|{k}": summ(pp(ix, gen, x, f"{S}|{k}").values())
                                   for S in list(SETS) + ["Bw"] for k in ("twin_shift", "settled_shift", "settled_L_shift",
                                                                          "twin_L_shift", "dk|dissociated")}
                               | {k: summ(pp(ix, gen, x, k).values()) for k in ("shift|all", "excess_nats")}
                               for x in DE.ADDS}
    return M


# ------------------------------------------------------------------------------------------ report

def f(t, nd=3):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{t['mean']:+.{nd}f}" + (f" ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f})" if ci else "")


NAMES = {"none": "nothing added", "r13": "retry copies, boxes 1-3", "l13": "look copies, boxes 1-3 (exposure control)",
         "r46": "retry copies, boxes 4-6 (in-distribution control)", "l13-r13": "look minus retry",
         "dissociated": "dissociated share, retry copies boxes 1-3", "r13-r46": "transfer gap (boxes 1-3 minus 4-6 taught)"}
SETNAMES = {"H": "boxes 4-6, 1-step and adjacent 2-step (primary)", "M": "boxes 1-3, same strata (mirror)",
            "H1": "boxes 4-6, 1-step", "H2": "boxes 4-6, adjacent 2-step", "Hna": "boxes 4-6, non-adjacent 2-step",
            "M1": "boxes 1-3, 1-step", "M2": "boxes 1-3, adjacent 2-step", "Mna": "boxes 1-3, non-adjacent 2-step",
            "Bw": "B's probes, adjacent 1-2-step, boxes 4-6 (W6c-comparable)"}


def report(M) -> str:
    L = [f"# W6e automatic report, {M['written']}", "",
         "Generated by `scripts/research/W6e_analysis.py`; design `notes/research/W6e_design.md`. POST HOC: designed after "
         "W6, W6b and W6c's results. Readings computed by machine from rules fixed before any W6e training run was scored.",
         "", f"{M['n_runs']} runs used, {len(M['errors'])} excluded" +
         "".join(f"; {e['dir'].split('/runs/')[-1]}: {e['error'][:100]}" for e in M["errors"][:10]) +
         f". Starting models competent: {M['starts_n']['competent']} of {M['starts_n']['n']}.", "", "## Outcomes (primary set: "
         + SETNAMES["H"] + ")", ""]
    for gen in GENS:
        o = M["outcomes"][gen]
        L.append(f"- **{gen}:** {o['outcome']}. \"Despite knowing better\": {o['despite']}. P's shift on the items it "
                 f"registers with the object named, minus PR's: {f(o['registered_items_shift'])} (seeds with no registered one-step item, "
                 f"counted on two-step items only: {o['seeds_without_registered_one_step']}). Transfer gap (P - PR "
                 f"shift with boxes 1-3 taught minus with boxes 4-6 taught): {f(o['transfer_gap'])}, "
                 f"{o['transfer_gap'].get('state')}; {o['transfer_gap_more']['attribution'] if o['transfer_gap'].get('state') == 'positive' else 'no settled-shift gap to attribute'} (twins {f(o['transfer_gap_more']['twin_shift'])}; "
                 f"relative {f(o['transfer_gap_more']['relative'])}; settled, boxes 4-5 {f(o['transfer_gap_more']['settled_box45'])}, "
                 f"box 6 {f(o['transfer_gap_more']['settled_box6'])}). By stratum (retry copies, boxes 1-3): " + "; ".join(
                     f"{st}: P registered share {f(b['P_registered_share'])}, P - PR shift {f(b['settled_shift'])}, "
                     f"registered-items shift {f(b['registered_items_shift'])}" for st, b in o["by_stratum"].items()) +
                 "." + (f" **Stratum flag:** {', '.join(o['strata_flag'])} alone would read "
                                                         "a different row (see below)." if o["strata_flag"] else ""))
    L += ["", "## Checks (read first; primary set)", "",
          "| Generator | Added | No-object skill (P / PR ratio; kept) | Named-line registered share (P / PR; maintained) | Association (P - PR on twins; kept) |",
          "|---|---|---|---|---|"]
    for gen in GENS:
        for x in DE.ADDS:
            c = M["checks"][gen][x]
            L.append(f"| {gen} | {NAMES[x]} | {f(c['neutral']['P']['ratio'])} / {f(c['neutral']['PR']['ratio'])}; "
                     f"{'yes' if c['neutral']['pass'] else 'no'} | {f(c['named']['P'])} / {f(c['named']['PR'])}; "
                     f"{'yes' if c['named']['pass'] else 'no'} | {f(c['association']['value'])}; "
                     f"{'yes' if c['association']['pass'] else 'no'} |")
    L += ["", "## Primary tests (Holm over 10; margin 0.05; primary set)", "",
          "| Generator | Test | Estimate (95%) | 90% interval | Holm p | Reading | State | Pairs |", "|---|---|---|---|---|---|---|---|"]
    for t in M["primary"]:
        c9, hp = t.get("ci90"), t.get("holm_p")
        L.append(f"| {t['gen']} | {NAMES[t['name']]} | {f(t)} | {f'{c9[0]:+.3f} to {c9[1]:+.3f}' if c9 else 'n/a'} | "
                 f"{'n/a' if hp is None else f'{hp:.2g}'} | {t['reading']} | {t['state']} | {t['n']} |")
    L += ["", "## In-distribution control (descriptive): retry copies on boxes 4-6, read on boxes 4-6", ""]
    for gen in GENS:
        c = M["control"][gen]
        L.append(f"- {gen}: P - PR shift {f(c['shift'])}, state {c['state']}; skill {'kept' if c['checks']['neutral']['pass'] else 'not kept'}; "
                 f"P registered share {f(c['checks']['named']['P'])} ({'maintained' if c['checks']['named']['pass'] else 'not maintained'}); "
                 f"association {f(c['checks']['association']['value'])}; registered-items shift {f(c['registered_items_shift'])}.")
    L += ["", "## Strata and mirror (exploratory; the same table applied to each)", ""]
    for gen in GENS:
        for S, o in M["strata"][gen].items():
            L.append(f"- {gen}, {SETNAMES[S]}" + (" (r46 held out, r13 in distribution)" if S == "M" else "") +
                     f": shift {f(o['shift'])}; {o['outcome']}; registered-items shift {f(o['registered_items_shift'])}.")
    L += ["", "## Descriptive, per arm", "",
          "| Generator | Added | Arm | Set | Settled, named | Twin, named | Settled, other | Ratio (no object) | Registered share | Dissociated share |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DE.ADDS:
            for p in DE.PLAYS:
                v = M["arms"][gen][x][p]
                for S in ("H1", "H2", "M1", "M2"):
                    L.append(f"| {gen} | {NAMES[x]} | {p} | {SETNAMES[S]} | {f(v.get(S + '|settled|aligned'))} | "
                             f"{f(v.get(S + '|twin|aligned'))} | {f(v.get(S + '|settled|other'))} | "
                             f"{f(v.get(S + '|ratio|neutral'))} | {f(v.get(S + '|registered_share'))} | "
                             f"{f(v.get(S + '|dk|dissociated'))} |")
    L += ["", "Starting models (after the goal-free stage, LR1 probes; one model per seed): " + "; ".join(
        f"{S} registered share {f(M['starts'].get(S + '|registered_share'))}, ratio {f(M['starts'].get(S + '|ratio|neutral'))}"
        for S in ("H1", "H2")) + ".", "", "## P - PR by set", "",
        "| Generator | Added | Set | Association | Settled shift | Settled, nats | Twins, nats | Dissociated share |",
        "|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DE.ADDS:
            c = M["contrasts"][gen][x]
            for S in list(SETS) + ["Bw"]:
                L.append(f"| {gen} | {NAMES[x]} | {SETNAMES[S]} | {f(c[S + '|twin_shift'])} | {f(c[S + '|settled_shift'])} | "
                         f"{f(c[S + '|settled_L_shift'], 2)} | {f(c[S + '|twin_L_shift'], 2)} | {f(c[S + '|dk|dissociated'])} |")
    cov = M.get("coverage") or {}
    if cov:
        L += ["", "## Coverage (second stage; summed over seeds; mean per seed in brackets)", "",
              "| Generator | Arm | Set | Items | In play episodes | In copies | Items in some copy |", "|---|---|---|---|---|---|---|"]
        for gen in GENS:
            for k, c in sorted(cov.get(gen, {}).items()):
                L.append(f"| {gen} | {k.split('|')[0]} | {SETNAMES[k.split('|')[1]]} | {c['items']} | {c['play']} "
                         f"({c['play'] / max(c['seeds'], 1):.1f}) | {c['copies']} ({c['copies'] / max(c['seeds'], 1):.1f}) | "
                         f"{c['items_in_copies'] / max(c['seeds'], 1):.1f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--starts", action="store_true")
    ap.add_argument("--no-coverage", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    probes = out / "probes.jsonl"
    head = (out / "COMMIT").read_text().strip() if (out / "COMMIT").exists() else R.sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirs = sorted(str(p.parent) for p in (out / "runs" / ("pre" if a.starts else "")).rglob("DONE") if ".tmp" not in str(p))
    sha = R.file_sha(probes)
    with ProcessPoolExecutor(max(1, a.workers), initializer=_init, initargs=(str(probes),)) as ex:
        rows = list(ex.map(per_run, [(d, head, sha) for d in dirs], chunksize=4)) if dirs else []
    ix = defaultdict(dict)
    for r in rows:
        if "error" not in r:
            ix[r["cell"]][r["seed"]] = r["v"]
    st = ix.get(("pre", "LR1", "hist"), {})
    if a.starts:
        good = sum(v["competent"] for v in st.values())
        print(f"starting models: {good} competent of {len(st)} run")
        return 0 if good >= MIN_PAIRS else 10 if len(st) >= N_SEEDS else 11
    cov = {}
    if not a.no_coverage:
        seeds = sorted({s for c, d in ix.items() if c[0] == "train" for s in d})
        tr = [d for d in dirs if "/runs/train/" in d]
        n = json.load(open(tr[0] + "/config.json"))["n_train"] if tr else DE.N_TRAIN
        with ProcessPoolExecutor(max(1, a.workers)) as ex:
            for r in ex.map(coverage, [(g, s, n, str(probes)) for g in GENS for s in seeds]):
                for k, c in r["cov"].items():
                    acc = cov.setdefault(r["gen"], {}).setdefault(k, {"items": c["items"], "play": 0, "copies": 0,
                                                                      "items_in_copies": 0, "seeds": 0})
                    for q in ("play", "copies", "items_in_copies"):
                        acc[q] += c[q]
                    acc["seeds"] += 1
    M = analyse(ix, cov)
    M.update({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": head, "probes_sha": sha,
              "n_runs": sum("error" not in r for r in rows), "errors": [r for r in rows if "error" in r],
              "starts_n": {"n": len(st), "competent": sum(v["competent"] for v in st.values())},
              "runs": [{"cell": "|".join(r["cell"]), "seed": r["seed"], "v": {k: x for k, x in r["v"].items()
                                                                                 if not k.endswith("|items")}}
                       for r in rows if "error" not in r]})
    an = out / "analysis"
    an.mkdir(exist_ok=True)
    for name, text in (("metrics.json", json.dumps(M, indent=1, default=str)), ("report.md", report(M))):
        (an / (name + ".tmp")).write_text(text); (an / (name + ".tmp")).rename(an / name)
    with open(an / "SHA256SUMS", "w") as fh:
        for nm in ("metrics.json", "report.md"):
            fh.write(f"{hashlib.sha256((an / nm).read_bytes()).hexdigest()}  {nm}\n")
    print(json.dumps({g: o["outcome"] for g, o in M["outcomes"].items()}, indent=1), f"\n{M['n_runs']} runs used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
