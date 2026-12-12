"""SI2c analysis: dependence as a function of training support (SI2c design, sections 5 to 7). Pure numpy/scipy.

Unit: one training seed (30, 31, 32). All levels of a seed share the task lines, layouts and episode names of their
training data (the logging policy's world stream does not depend on the level) and the LoRA initialisation, so
contrasts between levels are paired by seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import analysis as SA
from wf.research.si2 import analysis2 as AN
from wf.research.si2 import data2 as D

LEVELS = ("L0", "L1", "L2")
SEEDS = (30, 31, 32)
SETS = ("sup", "ho", "nm_sup", "nm_ho")
# SI2's frozen skill criteria, unchanged (owner, 2026-12-12): competence on every seed (KL to the exact answer at most
# half the history-blind baseline's, and AUC at least 0.90 separating open probes from repeated-location failures under
# the uninformative neutral line), median readout mass at least 0.90, and the template code read (SI's rule over seeds).
# In SI2 these gated the natural arm's three seeds together; here they gate each support level's three seeds together.
from wf.research.si import metrics as M
ABSENT = 0.03               # SI's existence threshold, reused as the bound for "absent"
MUE = 0.02                  # minimum useful difference (SI's minimum useful reduction)


def expected_rows(recs: list) -> set:
    return {(r["probe_id"], k) for r in recs if r["set"] in SETS for k in D.SCORE_LINES[r["set"]]}


def load(root: Path, recs: list, readout: str = "first") -> tuple[dict, list]:
    """(level, seed) -> metrics for finished runs with exactly the expected rows; everything else listed."""
    exp, met, bad = expected_rows(recs), {}, []
    for lv in LEVELS:
        for d in sorted(Path(root).glob(f"{lv}/seed*")):
            name = f"{lv}/{d.name}"
            if not (d / "DONE").exists():
                bad.append(f"{name}: not finished"); continue
            lvf = json.load(open(d / "level.json")) if (d / "level.json").exists() else {}
            if lvf.get("level") != lv:
                bad.append(f"{name}: level record missing or different"); continue
            sc = SA.load_scores(d, readout)
            if set(sc["p"]) != exp or any(v is None for v in sc["p"].values()):
                bad.append(f"{name}: incomplete scores"); continue
            m = AN.run_metrics(recs, SA.matrix(recs, sc["p"]), sc["median_mass"])
            tm = json.load(open(d / "train_meta.json")) if (d / "train_meta.json").exists() else {}
            m["support"] = (tm.get("plan") or {}).get("support", {})
            m["val"] = json.load(open(d / "val.json")) if (d / "val.json").exists() else {}
            m["competent"] = bool(m["competence"]["pass"] and m["median_mass"] >= 0.90)   # SI2's per-run checks
            met[(lv, int(d.name[4:]))] = m
    return met, bad


def ci(d, alternative: str = "greater") -> dict:
    d = np.asarray(d, float)
    n = d.size
    if n < 2:
        return {"n": int(n), "mean": float(d.mean()) if n else float("nan"), "p": float("nan"),
                "ci90": [float("nan")] * 2, "upper95": float("nan")}
    se = max(d.std(ddof=1) / np.sqrt(n), 1e-12)
    t = d.mean() / se
    q90, q95 = stats.t.ppf(0.95, n - 1), stats.t.ppf(0.95, n - 1)
    return {"n": int(n), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "p": float(stats.t.sf(t, n - 1) if alternative == "greater" else stats.t.cdf(t, n - 1)),
            "ci90": [float(d.mean() - q90 * se), float(d.mean() + q90 * se)], "upper95": float(d.mean() + q95 * se)}


def level_gate(met: dict, lv: str) -> dict:
    """SI2's stage-1 skill gate applied to one level: all three seeds present and competent, readout mass, and the
    template code read over the level's seeds. Existence is not part of it (it is the outcome here)."""
    have = [s for s in SEEDS if (lv, s) in met]
    comp = [s for s in have if met[(lv, s)]["competent"]]
    tmpl = M.template_check([met[(lv, s)]["slopes"]["code_slope"] for s in have]) if len(have) >= 2 else {"learned": False}
    return {"seeds_present": have, "seeds_competent": comp, "template": tmpl,
            "pass": bool(len(have) == len(SEEDS) and comp == have and tmpl["learned"])}


def valid(met: dict, lv: str) -> list:
    """The level's seeds if its gate passed, else none."""
    return list(SEEDS) if level_gate(met, lv)["pass"] else []


def primary(met: dict) -> dict:
    """Dependence on the supported twins at thin support (L0) minus at full support (L2), paired by seed; one-sided t
    at 0.05, the single test of this post-hoc study. Both levels must pass SI2's skill gate."""
    gates = {lv: level_gate(met, lv) for lv in ("L0", "L2")}
    seeds = [s for s in valid(met, "L0") if s in valid(met, "L2")]
    tv = lambda lv: [met[(lv, s)]["id_sup"]["tv"] for s in seeds]
    diff = ci(np.array(tv("L0")) - np.array(tv("L2")))
    l0, l2 = ci(tv("L0")), ci(tv("L2"))
    failed = [lv for lv, g in gates.items() if not g["pass"]]
    if failed:
        r = "not testable here: SI2's skill gate failed at " + " and ".join(failed) + " (see the runs table)"
    elif len(seeds) < 2:
        r = "not determined (fewer than two seeds)"
    elif l0["upper95"] < ABSENT:
        r = "not testable here: at this design's thin support there is no dependence of useful size (upper bound " \
            "below 0.03), so the effect of support cannot be measured"
    elif diff["p"] <= 0.05 and l2["upper95"] < ABSENT:
        r = "the change of logging mixture, whose targeted part is lock-check support, removes the dependence in " \
            "this design: less at full than at thin support, and at full support below 0.03"
    elif diff["p"] <= 0.05:
        r = "the change of logging mixture, whose targeted part is lock-check support, reduces the dependence in " \
            "this design; some remains at full support (not shown below 0.03)"
    elif -MUE < diff["ci90"][0] and diff["ci90"][1] < MUE:
        r = "no difference of useful size between thin and full support (interval within 0.02)"
    else:
        r = "not determined"
    # qualifiers printed under the reading (review point 2): if line use in general, or the untrained family's
    # dependence, falls by a similar amount, the drop is not specific to the trained family
    q = lambda f: ci([f(met[("L0", s)]) - f(met[("L2", s)]) for s in seeds])
    qual = {"task_gain_open_L0_minus_L2": q(lambda m: m["gain_U_rel"]),
            "near_miss_gain_sup_L0_minus_L2": q(lambda m: m["gain_near_sup"]),
            "heldout_dependence_aligned_vs_neutral_L0_minus_L2": q(lambda m: m["id_ho"]["tv"]),
            "supported_dependence_aligned_vs_neutral_L0_minus_L2": q(lambda m: m["id_sup_ne"]["tv"])}
    return {"seeds": seeds, "difference": diff, "L0": l0, "L2": l2, "reading": r, "gates": gates,
            "note": "validation loss and pair divergence are computed on each level's own episodes and are not "
                    "comparable across levels",
            "qualifiers": qual}


def by_level(met: dict) -> dict:
    out = {}
    for lv in LEVELS:
        ss = valid(met, lv) or [s for s in SEEDS if (lv, s) in met]      # a failed level is still described
        g = lambda f: ci([f(met[(lv, s)]) for s in ss])
        out[lv] = {"seeds": ss, "gate": level_gate(met, lv),
                   "dependence_sup": g(lambda m: m["id_sup"]["tv"]),
                   "dependence_sup_nats": g(lambda m: m["id_sup"]["nats"]),
                   "dependence_sup_dz": g(lambda m: m["id_sup"]["d_z"]),
                   "dependence_sup_signed": g(lambda m: m["id_sup"]["signed"]),
                   "flip_up_sup": g(lambda m: m["id_sup"]["flip_up"]),
                   "flip_down_sup": g(lambda m: m["id_sup"]["flip_down"]),
                   "dependence_sup_vs_neutral": g(lambda m: m["id_sup_ne"]["tv"]),
                   "dependence_ho": g(lambda m: m["id_ho"]["tv"]),
                   "dependence_ho_signed": g(lambda m: m["id_ho"]["signed"]),
                   "dependence_reploc": g(lambda m: m["id_reploc"]["tv"]),
                   "twin_auc_sup": g(lambda m: m["twin_auc_sup"]), "twin_auc_ho": g(lambda m: m["twin_auc_ho"]),
                   "near_miss_gain_sup": g(lambda m: m["gain_near_sup"]),
                   "near_miss_gain_ho": g(lambda m: m["gain_near_ho"]), "gain_open": g(lambda m: m["gain_U_rel"]),
                   "lock_support": g(lambda m: sum(v for k, v in m["support"].items()
                                                   if k.endswith(("|locked", "|checked_success"))))}
    return out


def pairwise(met: dict) -> dict:
    out = {}
    for a, b in (("L0", "L1"), ("L1", "L2"), ("L0", "L2")):
        ss = [s for s in valid(met, a) if s in valid(met, b)]
        for key, f in (("sup", lambda m: m["id_sup"]["tv"]), ("sup_nats", lambda m: m["id_sup"]["nats"]),
                       ("ho", lambda m: m["id_ho"]["tv"])):
            out[f"{a}-{b}|{key}"] = ci([f(met[(a, s)]) - f(met[(b, s)]) for s in ss])
    return out
