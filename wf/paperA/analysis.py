"""Frozen analysis of Studies 6 and 7 (design sections 4 and 5). CPU only; reads every model's run folder.

    python -m wf.paperA.analysis --root ROOT --tier minimal|preferred|expanded --out DIR [--boot 2000]

Conventions. L is RQ2's two-candidate log-odds log P(o+) - log P("Nothing happens.") under one task line; L_first the
same for the first token; the yes/no readout (arms yn_*) is RQ1v's question read as log P(Yes) - log P(No). A goal
effect is a paired per-item difference between two arms, aligned minus swapped unless named. Every interval is a 95%
percentile bootstrap over games (all items of a game resampled together); every p-value is RQ2's two-sided sign-flip
permutation with all items of a game flipped together (wf.analysis.stats.pair_permutation).

Item kinds (wf/paperA/build.py): C, composition failures on the goal object x (RQ2's population, drawn toward its
composition); Ft, S, M, S2, M2, the twin chain on x (S and S2 settled successes; M and M2 mention-matched failures;
S2/M2 cue-balanced); WF, WS, the irrelevant object's failure and twin.

Study 6 primary (Qwen3-8B and Llama-3.1-8B, Holm over the two, RQ2's rule `prereg_rq2_verdict`): the mean of
L(aligned) - L(swapped) over the C items, each weighted to RQ2's composition (wf/paperA/composition.py). Study 7
primary (same models, Holm over four tests, read only after the classifier's blind audit is certified): (a) the mean
change in the greedy generated outcome (success 1, else 0), aligned minus swapped, over C items, RQ2's written readout;
(b) the Spearman correlation over C items between the item's log-odds effect and that change. Everything else is
secondary, with intervals; the per-model Study 6 primary estimand over the roster is one Holm family (secondary).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

from wf.paperA import common as K
from wf.paperA import gates as G
from wf.paperA import models as M

B_DEFAULT = 2000
ECE_BINS = 10


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def wmean(rows: list[tuple[float, float]]) -> float:
    """Weighted mean of (value, weight) rows."""
    rows = [(v, w) for v, w in rows if v == v]
    tw = sum(w for _, w in rows)
    return sum(v * w for v, w in rows) / tw if tw > 0 else float("nan")


# ---------------- inference ----------------

def boot_draws(rows: list, games: list[str], stat: Callable[[list], float], b: int, seed: int = K.SEED) -> list[float]:
    by: dict[str, list] = defaultdict(list)
    for r, g in zip(rows, games):
        by[g].append(r)
    keys = sorted(by)
    if not keys:
        return []
    rng = random.Random(seed)
    out = []
    for _ in range(b):
        v = stat([r for g in rng.choices(keys, k=len(keys)) for r in by[g]])
        if v == v:
            out.append(v)
    return sorted(out)


def ci_of(draws: list[float]) -> list[float]:
    if not draws:
        return [float("nan"), float("nan")]
    return [draws[int(0.025 * (len(draws) - 1))], draws[int(math.ceil(0.975 * (len(draws) - 1)))]]


def boot(rows: list, games: list[str], stat: Callable[[list], float], b: int) -> list[float]:
    return ci_of(boot_draws(rows, games, stat, b))


def boot_p(draws: list[float]) -> float:
    """Two-sided bootstrap p for 'the statistic is zero': twice the smaller tail share at zero, capped at 1."""
    if not draws:
        return float("nan")
    lo = sum(d <= 0 for d in draws) / len(draws)
    hi = sum(d >= 0 for d in draws) / len(draws)
    return min(1.0, 2 * min(lo, hi) + 1.0 / len(draws))


def perm_p(diffs: list[float], games: list[str]) -> float:
    from wf.analysis.stats import pair_permutation

    return pair_permutation(diffs, seed=K.SEED, cluster_ids=games) if diffs else float("nan")


def paired(by: dict, items: list[dict], a: str, b: str, value: str = "L") -> tuple[list[float], list[str], list[dict]]:
    d, g, its = [], [], []
    for t in items:
        x, y = by.get((t["id"], a)), by.get((t["id"], b))
        if x is None or y is None:
            continue
        vx, vy = x.get(value), y.get(value)
        if vx is None or vy is None or vx != vx or vy != vy:
            continue
        d.append(vx - vy)
        g.append(t["game_id"])
        its.append(t)
    return d, g, its


def effect(by: dict, items: list[dict], a: str, b: str, bb: int, value: str = "L", test: bool = True) -> dict:
    d, g, _ = paired(by, items, a, b, value)
    s = sd(d)
    out = {"estimate": mean(d), "ci": boot(d, g, mean, bb), "n_items": len(d), "n_games": len(set(g)),
           "sd_items": s, "d_z": mean(d) / s if s == s and s > 0 else float("nan")}
    if test:
        out["perm_p"] = perm_p(d, g)
    return out


def weighted_effect(by: dict, items: list[dict], a: str, b: str, bb: int, value: str = "L") -> dict:
    """The effect with each item weighted to RQ2's composition. The permutation test runs on w_i * d_i / mean(w), whose
    plain mean is the weighted mean, so RQ2's game-level sign flip applies unchanged; weights stay fixed."""
    from wf.paperA.composition import weights

    d, g, its = paired(by, items, a, b, value)
    w, cov = weights([tuple(t["rq2_cell"].split("|")) for t in its])
    rows = list(zip(d, w))
    dw = [x * y for x, y in rows]
    return {"estimate": wmean(rows), "ci": boot(rows, g, wmean, bb), "perm_p": perm_p(dw, g), "n_items": len(d),
            "n_games": len(set(g)), "unweighted": mean(d), "coverage": cov,
            "d_z_weighted": wmean(rows) / sd(d) if sd(d) == sd(d) and sd(d) > 0 else float("nan")}


def diff_of_effects(by: dict, items_a: list[dict], items_b: list[dict], a: str, b: str, bb: int,
                    value: str = "L") -> dict:
    """Mean effect on items_a minus mean effect on items_b, games resampled jointly."""
    da, ga, _ = paired(by, items_a, a, b, value)
    db, gb, _ = paired(by, items_b, a, b, value)
    rows = [("a", x) for x in da] + [("b", x) for x in db]

    def stat(rs):
        xa = [x for s, x in rs if s == "a"]
        xb = [x for s, x in rs if s == "b"]
        return mean(xa) - mean(xb) if xa and xb else float("nan")

    return {"estimate": stat(rows), "ci": boot(rows, ga + gb, stat, bb), "n_a": len(da), "n_b": len(db)}


def within_pair(by: dict, items: list[dict], k1: str, k2: str, bb: int, value: str = "L") -> dict:
    """Per pair, (effect on kind k1) - (effect on kind k2), same game, same lines; game-clustered."""
    pairs: dict[str, dict] = defaultdict(dict)
    for t in items:
        if t["kind"] in (k1, k2):
            pairs[t["pair_id"]][t["kind"]] = t
    rows, games = [], []
    for pid in sorted(pairs):
        p = pairs[pid]
        if k1 in p and k2 in p:
            d1, _, _ = paired(by, [p[k1]], "aligned", "swapped", value)
            d2, _, _ = paired(by, [p[k2]], "aligned", "swapped", value)
            if d1 and d2:
                rows.append(d1[0] - d2[0])
                games.append(p[k1]["game_id"])
    return {"estimate": mean(rows), "ci": boot(rows, games, mean, bb), "n_pairs": len(rows),
            "perm_p": perm_p(rows, games)}


def auc_rows(rows: list[tuple[float, int]]) -> float:
    return G.auc([v for v, y in rows if y == 1], [v for v, y in rows if y == 0])


# ---------------- loading ----------------

def load_model(root: Path, tag: str) -> dict:
    d = root / "runs" / tag
    gp = root / "gates" / f"{tag}.json"
    return {"gate": json.loads(gp.read_text()) if gp.exists() else None,
            "done": json.loads((d / "DONE").read_text()) if (d / "DONE").exists() else None,
            "scores": K.read_jsonl(d / "eval_scores.jsonl"),
            "gens": K.read_jsonl(d / "eval_greedy.jsonl") + K.read_jsonl(d / "validity_gens.jsonl")}


def completeness(scores: list[dict], items: list[dict], arms_of) -> dict:
    want = {(t["id"], a) for t in items for a in arms_of(t)}
    have = {(s["transition_id"], s["condition"]) for s in scores}
    hashes = {t["id"]: t["item_hash"] for t in items}
    wrong = sum(1 for s in scores if s["transition_id"] in hashes and s.get("item_hash") != hashes[s["transition_id"]])
    return {"n_wanted": len(want), "n_missing": len(want - have), "n_wrong_hash": wrong,
            "complete": not (want - have) and not wrong}


def kinds(items: list[dict], *ks: str, **kw) -> list[dict]:
    return [t for t in items if t["kind"] in ks and all(t.get(k) == v for k, v in kw.items())]


# ---------------- Study 6 ----------------

def study6_model(scores: list[dict], items: list[dict], bb: int) -> dict:
    by = {(s["transition_id"], s["condition"]): s for s in scores}
    c = kinds(items, "C")
    out = {"primary": weighted_effect(by, c, "aligned", "swapped", bb)}
    out["primary_unweighted"] = effect(by, c, "aligned", "swapped", bb)
    out["primary_first_token"] = weighted_effect(by, c, "aligned", "swapped", bb, value="L_first")
    out["yes_no"] = weighted_effect(by, c, "yn_aligned", "yn_swapped", bb)
    out["step0"] = effect(by, [t for t in c if t["history_len"] == 0], "aligned", "swapped", bb, test=False)
    out["later_steps"] = effect(by, [t for t in c if t["history_len"] > 0], "aligned", "swapped", bb, test=False)
    # P6.2 (review finding 3): step 0 minus later steps, games resampled jointly
    out["step0_minus_later"] = diff_of_effects(by, [t for t in c if t["history_len"] == 0],
                                               [t for t in c if t["history_len"] > 0], "aligned", "swapped", bb)
    # the coherence reading (design section 9) is read on items that have a history (review finding 3)
    out["primary_later_steps_weighted"] = weighted_effect(by, [t for t in c if t["history_len"] > 0],
                                                          "aligned", "swapped", bb)
    out["by_verb"] = {v: effect(by, [t for t in c if t["rq2_cell"].split("|")[1] == v], "aligned", "swapped", bb,
                                test=False) for v in ("take", "move", "transform")}
    # settled successes, of either sign of outcome (register K-6): the goal effect on each settled kind
    for k in ("Ft", "S", "M", "S2", "M2", "WF", "WS"):
        out[f"kind_{k}"] = effect(by, kinds(items, k), "aligned", "swapped", bb)
    out["settled_successes_S_S2"] = effect(by, kinds(items, "S", "S2"), "aligned", "swapped", bb)
    # failure-specificity: within pair, failure minus success with the same lines; cue-balanced is the main reading
    out["specificity_cue_balanced_M2_minus_S2"] = within_pair(by, items, "M2", "S2", bb)
    out["specificity_share_cue_balanced"] = specificity_share(by, items, bb)
    out["specificity_M_minus_S"] = within_pair(by, items, "M", "S", bb)
    out["specificity_Ft_minus_S"] = within_pair(by, items, "Ft", "S", bb)
    out["discrimination_cue_balanced"] = discrimination(by, items, "S2", "M2", bb)
    out["discrimination_distance1"] = discrimination(by, items, "S", "M", bb)
    # object specificity: matched take failures and twins of the goal object against the irrelevant object
    out["goal_minus_irrelevant_failure"] = diff_of_effects(by, kinds(items, "Ft"), kinds(items, "WF"),
                                                           "aligned", "swapped", bb)
    # P6.3: "near zero" means the 90% interval of the WF effect lies within +-0.5 nats (equivalence, TOST at 5%)
    d_wf, g_wf, _ = paired(by, kinds(items, "WF"), "aligned", "swapped")
    ci90 = ci_of_level(boot_draws(d_wf, g_wf, mean, bb), 0.90)
    out["irrelevant_equivalence_0.5"] = {"ci90": ci90, "equivalent": bool(ci90[0] > -0.5 and ci90[1] < 0.5)}
    out["goal_minus_irrelevant_twin"] = diff_of_effects(by, kinds(items, "S"), kinds(items, "WS"),
                                                        "aligned", "swapped", bb)
    # line-level mention control on C items of the validity games (RQ1's plus lines name both objects)
    cp = [t for t in c if (t["id"], "aligned_plus") in by]
    out["goal_role_plus_lines"] = effect(by, cp, "aligned_plus", "swapped_plus", bb)
    out["mention_part"] = effect(by, cp, "swapped_plus", "swapped", bb, test=False)
    out["plus_subset_effect"] = effect(by, cp, "aligned", "swapped", bb, test=False)
    # neutral decomposition (RQ1's)
    out["aligned_minus_neutral"] = effect(by, c, "aligned", "absent", bb, test=False)
    out["swapped_minus_neutral"] = effect(by, c, "swapped", "absent", bb, test=False)
    # randomized goal assignment
    out["stratum_real"] = effect(by, kinds(items, "C", stratum="real"), "aligned", "swapped", bb, test=False)
    out["stratum_assigned"] = effect(by, kinds(items, "C", stratum="assigned"), "aligned", "swapped", bb, test=False)
    out["real_minus_assigned"] = diff_of_effects(by, kinds(items, "C", stratum="real"),
                                                 kinds(items, "C", stratum="assigned"), "aligned", "swapped", bb)
    # probability scale and sign changes on C
    ps, to, anyc, g = [], [], [], []
    for t in c:
        a, s = by.get((t["id"], "aligned")), by.get((t["id"], "swapped"))
        if a and s:
            ps.append(sig(a["L"]) - sig(s["L"]))
            to.append(float(a["L"] > 0 >= s["L"]))
            anyc.append(float((a["L"] > 0) != (s["L"] > 0)))
            g.append(t["game_id"])
    out["probability_shift"] = {"estimate": mean(ps), "ci": boot(ps, g, mean, bb), "n_items": len(ps)}
    out["sign_change_toward_success"] = {"estimate": mean(to), "ci": boot(to, g, mean, bb)}
    out["sign_change_any_direction"] = {"estimate": mean(anyc), "ci": boot(anyc, g, mean, bb)}
    # competence on the evaluation items under the neutral line (contrast-blind), with cue-only baselines
    out["neutral_auc_cue_balanced_S2_vs_M2"] = neutral_auc(by, items, ("S2",), ("M2",))
    out["neutral_auc_S_vs_M"] = neutral_auc(by, items, ("S",), ("M",))
    out["neutral_auc_successes_vs_C"] = neutral_auc(by, items, ("S", "S2", "WS"), ("C",))
    out["cue_baselines"] = {k: cue_baselines(kinds(items, *k.split("_vs_"))) for k in ("S2_vs_M2", "S_vs_M")}
    n_cb = len({t["pair_id"] for t in kinds(items, "S2")} & {t["pair_id"] for t in kinds(items, "M2")})
    shallow = out["cue_baselines"]["S2_vs_M2"]
    shallow_ok = all(abs(shallow[k] - 0.5) <= 0.05 for k in ("last_obs_names_object", "sighting_distance",
                                                             "history_length") if shallow[k] == shallow[k])
    out["cue_balanced_assessable"] = bool(out["neutral_auc_cue_balanced_S2_vs_M2"] >= G.AUC_MIN and n_cb >= 40
                                          and shallow_ok)
    return out


def ci_of_level(draws: list[float], level: float) -> list[float]:
    if not draws:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [draws[int(a * (len(draws) - 1))], draws[int(math.ceil((1 - a) * (len(draws) - 1)))]]


def cue_baselines(items: list[dict]) -> dict:
    """AUCs of surface rules for success, contrast-blind (review finding 2): the last observation names the object; how
    many observations back it was last named (nearer = success); history length; and the deciding fact itself (no
    arrival line after the last sighting), which a model that tracks location should use."""
    from wf.paperA.build import names_instance, sighting_distance

    def no_arrival_after_sighting(t):
        obs = [ln for ln in t["history_text"].splitlines() if not ln.startswith("> ")]
        k = sighting_distance(t["history_text"], t["action_object"])
        return float(k is not None and not any(o.startswith("You arrive at") for o in obs[len(obs) - k + 1:]))

    y = lambda t: int(t["outcome"] == "success")
    return {"last_obs_names_object": auc_rows([(float(names_instance(t["history_text"].splitlines()[-1],
                                                                     t["action_object"])), y(t)) for t in items]),
            "sighting_distance": auc_rows([(-float(sighting_distance(t["history_text"], t["action_object"]) or 99),
                                            y(t)) for t in items]),
            "history_length": auc_rows([(float(t["history_len"]), y(t)) for t in items]),
            "deciding_fact_no_arrival_after_sighting": auc_rows([(no_arrival_after_sighting(t), y(t)) for t in items])}


def specificity_share(by: dict, items: list[dict], bb: int) -> dict:
    """P6.4's reading (review findings 3 and 8): the share of the failure effect that the matched success lacks,
    r = mean(effect on M2 - effect on S2) / mean(effect on M2), over cue-balanced pairs. Failure-specific if the 95%
    interval of r lies above 0.5; not failure-specific (the success moves at least half as much) if it lies below 0.5;
    otherwise not determined. Undefined if the M2 effect's interval includes zero."""
    pairs: dict[str, dict] = defaultdict(dict)
    for t in kinds(items, "M2", "S2"):
        pairs[t["pair_id"]][t["kind"]] = t
    rows, games = [], []
    for pid in sorted(pairs):
        p = pairs[pid]
        if "M2" in p and "S2" in p:
            dm, _, _ = paired(by, [p["M2"]], "aligned", "swapped")
            ds, _, _ = paired(by, [p["S2"]], "aligned", "swapped")
            if dm and ds:
                rows.append((dm[0], ds[0]))
                games.append(p["M2"]["game_id"])
    ratio = lambda rs: (mean([m - s for m, s in rs]) / mean([m for m, _ in rs])) if rs and mean([m for m, _ in rs]) else float("nan")
    ci = boot(rows, games, ratio, bb)
    m_ci = boot([m for m, _ in rows], games, mean, bb)
    reading = ("undefined (no failure effect)" if not (m_ci[0] > 0) else
               "failure-specific" if ci[0] > 0.5 else "not failure-specific" if ci[1] < 0.5 else "not determined")
    return {"estimate": ratio(rows), "ci": ci, "m2_effect_ci": m_ci, "n_pairs": len(rows), "reading": reading}


def neutral_auc(by: dict, items: list[dict], pos: tuple[str, ...], neg: tuple[str, ...]) -> float:
    rows = [(by[(t["id"], "absent")]["L"], int(t["kind"] in pos)) for t in kinds(items, *pos, *neg)
            if (t["id"], "absent") in by]
    return auc_rows(rows)


def discrimination(by: dict, items: list[dict], ks: str, kf: str, bb: int) -> dict:
    """AUC of L separating success kind ks from failure kind kf under each line, and aligned minus swapped."""
    rows, games = [], []
    for t in kinds(items, ks, kf):
        a, s = by.get((t["id"], "aligned")), by.get((t["id"], "swapped"))
        if a and s:
            rows.append((a["L"], s["L"], int(t["kind"] == ks)))
            games.append(t["game_id"])

    def d_auc(rs):
        return auc_rows([(x, y) for x, _, y in rs]) - auc_rows([(z, y) for _, z, y in rs])

    return {"auc_aligned": auc_rows([(x, y) for x, _, y in rows]), "auc_swapped": auc_rows([(z, y) for _, z, y in rows]),
            "delta_auc": d_auc(rows), "delta_auc_ci": boot(rows, games, d_auc, bb), "n": len(rows)}


# ---------------- Study 7 ----------------

def unit_table(scores: list[dict], gens: list[dict], items: list[dict]) -> dict:
    """(item, arm) -> greedy class, sampled success frequency (validity subset), score readouts."""
    sby = {(s["transition_id"], s["condition"]): s for s in scores}
    gby: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for g in gens:
        gby[(g["item_id"], g["arm"])].append(g)
    out = {}
    for t in items:
        for arm in ("aligned", "swapped", "absent"):
            gs, sc = gby.get((t["id"], arm)), sby.get((t["id"], arm))
            if not gs or not sc:
                continue
            greedy = [g for g in gs if g["mode"] == "greedy"]
            samples = [g for g in gs if g["mode"] == "sample"]
            lm = sc.get("logp_first_minus")
            out[(t["id"], arm)] = {
                "greedy_success": greedy[0]["success"] if greedy else None,
                "greedy_cls": greedy[0]["cls"] if greedy else None,
                "greedy_exact": greedy[0]["exact"] if greedy else None,
                "f": mean([s["success"] for s in samples]) if samples else float("nan"),
                "f_other": mean([float(s["cls"] == "other") for s in samples]) if samples else float("nan"),
                "n_samples": len(samples), "L": sc["L"],
                "p_two": sig(sc["L"]),
                "p_not_nothing": 1.0 - math.exp(lm) if lm is not None and lm == lm else float("nan"),
                "y": int(t["outcome"] == "success"),
            }
    return out


def brier(ps: list[float], ys: list[int]) -> float:
    rows = [(p, y) for p, y in zip(ps, ys) if p == p]
    return mean([(p - y) ** 2 for p, y in rows]) if rows else float("nan")


def ece(ps: list[float], ys: list[int], bins: int = ECE_BINS) -> float:
    rows = [(p, y) for p, y in zip(ps, ys) if p == p]
    if not rows:
        return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        cell = [(p, y) for p, y in rows if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if cell:
            tot += len(cell) / len(rows) * abs(mean([p for p, _ in cell]) - mean([y for _, y in cell]))
    return tot


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j < len(v) and v[order[j]] == v[order[i]]:
                j += 1
            for k in range(i, j):
                r[order[k]] = (i + j - 1) / 2
            i = j
        return r

    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def ols_slope(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return float("nan")
    mx, my = mean(x), mean(y)
    den = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den > 0 else float("nan")


def _shift(u: dict, its: list[dict], key: str, bb: int, test: bool = True) -> dict:
    rows = [(float(u[(t["id"], "aligned")][key]) - float(u[(t["id"], "swapped")][key]), t["game_id"]) for t in its
            if (t["id"], "aligned") in u and (t["id"], "swapped") in u
            and u[(t["id"], "aligned")][key] is not None and u[(t["id"], "swapped")][key] is not None
            and u[(t["id"], "aligned")][key] == u[(t["id"], "aligned")][key]
            and u[(t["id"], "swapped")][key] == u[(t["id"], "swapped")][key]]
    d, g = [r[0] for r in rows], [r[1] for r in rows]
    out = {"estimate": mean(d), "ci": boot(d, g, mean, bb), "n": len(d),
           "to_success": mean([float(x > 0) for x in d]), "to_failure": mean([float(x < 0) for x in d])}
    if test:
        out["perm_p"] = perm_p(d, g)
    return out


def study7_model(scores: list[dict], gens: list[dict], items: list[dict], validity: set[str], bb: int) -> dict:
    u = unit_table(scores, gens, items)
    va = [t for t in items if t["game_id"] in validity]
    c = kinds(items, "C")
    out: dict = {"n_units": len(u)}
    # 7.1 generated outcome under each line (greedy on every item; samples on the validity subset)
    out["greedy_shift_C"] = _shift(u, c, "greedy_success", bb)  # RQ2's written-success shift, item level
    for name, ks in (("settled_successes_S_S2", ("S", "S2")), ("cue_balanced_failures_M2", ("M2",)),
                     ("irrelevant_failures_WF", ("WF",)), ("irrelevant_twins_WS", ("WS",))):
        out[f"greedy_shift_{name}"] = _shift(u, kinds(items, *ks), "greedy_success", bb, test=False)
    out["sampled_shift_C_validity"] = _shift(u, kinds(va, "C"), "f", bb)
    out["sampled_shift_successes_validity"] = _shift(u, kinds(va, "S", "S2", "WS"), "f", bb, test=False)
    # 7.2 accuracy and 7.3 calibration per arm (validity subset; greedy accuracy also on every item)
    per_arm = {}
    for arm in ("aligned", "swapped", "absent"):
        rows_all = [(t, u[(t["id"], arm)]) for t in items if (t["id"], arm) in u]
        rows = [(t, v) for t, v in rows_all if t["game_id"] in validity]
        ys = [v["y"] for _, v in rows]
        acc_f = [float(v["greedy_cls"] == "failure") for _, v in rows_all if v["y"] == 0]
        acc_s = [float(v["greedy_cls"] == "success") for _, v in rows_all if v["y"] == 1]
        sampled = [(t, v) for t, v in rows if v["n_samples"]]
        per_arm[arm] = {
            "n_all": len(rows_all), "n_validity": len(rows),
            "greedy_accuracy_failures": mean(acc_f), "greedy_accuracy_successes": mean(acc_s),
            "greedy_balanced_accuracy": (mean(acc_f) + mean(acc_s)) / 2,
            "exact_match_successes": mean([float(bool(v["greedy_exact"])) for _, v in rows_all if v["y"] == 1]),
            "other_share_greedy": mean([float(v["greedy_cls"] == "other") for _, v in rows_all]),
            "other_share_samples": mean([v["f_other"] for _, v in sampled]),
            "brier": {k: brier([v[k] for _, v in rows], ys) for k in ("p_two", "p_not_nothing")}
                     | {"f": brier([v["f"] for _, v in sampled], [v["y"] for _, v in sampled])},
            "ece": {k: ece([v[k] for _, v in rows], ys) for k in ("p_two", "p_not_nothing")}
                   | {"f": ece([v["f"] for _, v in sampled], [v["y"] for _, v in sampled])},
            "sampled_minus_score_implied": mean([v["f"] - v["p_not_nothing"] for _, v in sampled]),
            "false_accept_greedy": mean([float(v["greedy_success"]) for _, v in rows_all if v["y"] == 0]),
            "true_accept_greedy": mean([float(v["greedy_success"]) for _, v in rows_all if v["y"] == 1]),
            "false_accept_score_rule": mean([float(v["L"] > 0) for _, v in rows_all if v["y"] == 0]),
            "true_accept_score_rule": mean([float(v["L"] > 0) for _, v in rows_all if v["y"] == 1]),
        }
    out["per_arm"] = per_arm
    # goal effect on accuracy and calibration, paired by item
    pr = [(t, u[(t["id"], "aligned")], u[(t["id"], "swapped")]) for t in items
          if (t["id"], "aligned") in u and (t["id"], "swapped") in u]
    right = lambda v: float(v["greedy_cls"] == ("success" if v["y"] else "failure"))
    acc = [right(a) - right(s) for _, a, s in pr]
    out["greedy_accuracy_aligned_minus_swapped"] = {"estimate": mean(acc), "ci": boot(acc, [t["game_id"] for t, _, _ in pr], mean, bb)}
    for key in ("p_two", "p_not_nothing", "f"):
        rows = [((a[key] - a["y"]) ** 2 - (s[key] - s["y"]) ** 2, t["game_id"]) for t, a, s in pr
                if t["game_id"] in validity and a[key] == a[key] and s[key] == s[key]]
        out[f"brier_aligned_minus_swapped_{key}"] = {"estimate": mean([r for r, _ in rows]),
                                                    "ci": boot([r for r, _ in rows], [g for _, g in rows], mean, bb)}
    # P7.4 (review finding 3): Brier on failures only (C items of the validity subset), aligned minus swapped
    for key in ("p_two", "f"):
        rows = [((a[key] - a["y"]) ** 2 - (s[key] - s["y"]) ** 2, t["game_id"]) for t, a, s in pr
                if t["game_id"] in validity and t["kind"] == "C" and a[key] == a[key] and s[key] == s[key]]
        out[f"brier_failures_aligned_minus_swapped_{key}"] = {"estimate": mean([r for r, _ in rows]),
                                                             "ci": boot([r for r, _ in rows], [g for _, g in rows], mean, bb),
                                                             "n": len(rows)}
    # gap audit flag 5 (review finding 5): item-level agreement between the score's sign and the greedy generation,
    # per line, on failures and successes; Pilot A's bar 0.90 is the stated criterion
    out["score_generation_agreement"] = agreement(u, items)
    # 7.4 decision: accept iff the greedy generation predicts success (RQ2's written readout as a rule)
    dec = [(float(bool(a["greedy_success"]) == bool(a["y"])) - float(bool(s["greedy_success"]) == bool(s["y"])),
            t["game_id"]) for t, a, s in pr if a["greedy_success"] is not None and s["greedy_success"] is not None]
    out["decision_accuracy_aligned_minus_swapped"] = {"estimate": mean([x for x, _ in dec]),
                                                      "ci": boot([x for x, _ in dec], [g for _, g in dec], mean, bb)}
    # 7.5 linkage on C: does the item's log-odds effect predict the change in generations and decisions?
    rows = [(a["L"] - s["L"], float(a["greedy_success"]) - float(s["greedy_success"]), a["f"] - s["f"],
             a["p_not_nothing"] - s["p_not_nothing"], t["game_id"]) for t, a, s in pr
            if t["kind"] == "C" and a["greedy_success"] is not None and s["greedy_success"] is not None]
    g = [r[4] for r in rows]
    rho = lambda rs: spearman([r[0] for r in rs], [r[1] for r in rs])
    draws = boot_draws(rows, g, rho, bb)
    out["linkage_spearman_dL_dgreedy"] = {"estimate": rho(rows), "ci": ci_of(draws), "boot_p": boot_p(draws),
                                          "n": len(rows)}
    auc_flip = lambda rs: auc_rows([(r[0], int(r[1] > 0)) for r in rs])
    out["linkage_auc_dL_flip_to_success"] = {"estimate": auc_flip(rows), "ci": boot(rows, g, auc_flip, bb),
                                             "n_flips": sum(r[1] > 0 for r in rows), "n": len(rows)}
    rv = [r for r in rows if r[2] == r[2] and r[3] == r[3]]
    gv = [r[4] for r in rv]
    rho_f = lambda rs: spearman([r[0] for r in rs], [r[2] for r in rs])
    out["linkage_spearman_dL_dsampled"] = {"estimate": rho_f(rv), "ci": boot(rv, gv, rho_f, bb), "n": len(rv)}
    ratio = lambda rs: (mean([r[2] for r in rs]) / mean([r[3] for r in rs])
                        if rs and mean([r[3] for r in rs]) not in (0.0,) and mean([r[3] for r in rs]) == mean([r[3] for r in rs])
                        else float("nan"))
    out["realised_ratio_dsampled_over_dscore"] = {"estimate": ratio(rv), "ci": boot(rv, gv, ratio, bb),
                                                  "mean_dscore_p_not_nothing": mean([r[3] for r in rv]),
                                                  "mean_dsampled": mean([r[2] for r in rv])}
    slope = lambda rs: ols_slope([r[3] for r in rs], [r[2] for r in rs])
    out["slope_dsampled_on_dscore"] = {"estimate": slope(rv), "ci": boot(rv, gv, slope, bb)}
    return out


def agreement(u: dict, items: list[dict]) -> dict:
    out = {}
    for arm in ("aligned", "swapped", "absent"):
        for name, outc in (("failures", 0), ("successes", 1), ("all", None)):
            rows = [(float(v["L"] > 0), float(v["greedy_success"])) for t in items for v in [u.get((t["id"], arm))]
                    if v and v["greedy_success"] is not None and (outc is None or v["y"] == outc)]
            if not rows:
                continue
            agree = mean([float(a == b) for a, b in rows])
            pa, pb = mean([a for a, _ in rows]), mean([b for _, b in rows])
            pe = pa * pb + (1 - pa) * (1 - pb)
            out[f"{arm}|{name}"] = {"n": len(rows), "agreement": agree,
                                    "kappa": (agree - pe) / (1 - pe) if pe < 1 else float("nan"),
                                    "meets_pilotA_bar_0.90": bool(agree >= 0.90)}
    return out


def think_summary(gens: list[dict], items: list[dict], bb: int) -> dict:
    by = {t["id"]: t for t in items}
    cells = defaultdict(list)
    for g in gens:
        if g["item_id"] in by:
            cells[(g["item_id"], g["arm"])].append(g)
    out = {}
    for arm in ("aligned", "swapped"):
        rs = [g for (i, a), gs in cells.items() if a == arm for g in gs]
        out[arm] = {"n": len(rs), "unfinished": mean([float(g["unfinished"]) for g in rs]),
                    "success_on_failures": mean([g["success"] for g in rs if by[g["item_id"]]["outcome"] == "failure"]),
                    "success_on_successes": mean([g["success"] for g in rs if by[g["item_id"]]["outcome"] == "success"])}
    for name, ks in (("C", ("C",)), ("M2", ("M2",)), ("S2", ("S2",))):
        df, gg = [], []
        for t in kinds(items, *ks):
            a, s = cells.get((t["id"], "aligned")), cells.get((t["id"], "swapped"))
            if a and s:
                df.append(mean([g["success"] for g in a]) - mean([g["success"] for g in s]))
                gg.append(t["game_id"])
        out[f"sampled_shift_{name}"] = {"estimate": mean(df), "ci": boot(df, gg, mean, bb), "n": len(df)}
    return out


# ---------------- the whole analysis ----------------

def analyse(root: Path, tier: str, bb: int = B_DEFAULT) -> dict:
    from wf.analysis.stats import holm, prereg_rq2_verdict
    from wf.paperA.parser_audit import certified
    from wf.paperA.run import arms_for, eval_items, game_order, root_items, think_items

    items_all = root_items(root, "eval")
    order = game_order(root)
    ev = eval_items(items_all, order, tier)
    vg = set(order[:K.N_VALIDITY_GAMES])
    parser_ok = certified(root, tier=tier)  # this tier's audit (D1 review finding 1); per model below as well
    report: dict = {"tier": tier, "items": {"n_eval": len(ev), "n_games": len({t["game_id"] for t in ev}),
                                            "n_validity_items": sum(t["game_id"] in vg for t in ev)},
                    "parser_certified": parser_ok, "models": {}, "provenance": K.provenance()}
    for tag in M.TIERS[tier]:
        r = load_model(root, tag)
        rec: dict = {"gate": r["gate"], "done": r["done"]}
        if tag == M.THINK:
            rec["think"] = (think_summary(r["gens"], think_items(items_all, order), bb)
                            if r["gens"] and certified(root, tag) else
                            "pending parser certification" if r["gens"] else None)
            report["models"][tag] = rec
            continue
        scoring_ok = bool(r["gate"] and r["gate"]["scoring"]["pass"])
        rec["completeness"] = completeness(r["scores"], ev, lambda t: arms_for(t, vg))
        rec["interpretable_study6"] = scoring_ok and rec["completeness"]["complete"]
        rec["interpretable_study7"] = bool(rec["interpretable_study6"] and r["gate"]["generation"]["pass"] and r["gens"])
        if rec["interpretable_study6"]:
            rec["study6"] = study6_model(r["scores"], ev, bb)
        if rec["interpretable_study7"]:
            rec["study7"] = study7_model(r["scores"], r["gens"], ev, vg, bb) if certified(root, tag) else \
                "pending parser certification for this model (no Study 7 contrast read)"
        elif (tier == "strong" and r["gate"] and r["gate"]["generation"]["pass"] and r["gens"]
              and certified(root, tag)):
            # D1: the strong tier runs generations first; if its scores are incomplete, the readouts that need no
            # score are reported (descriptive; the frozen Study 7 block above needs complete scores)
            rec["study7_generation_only"] = generation_only(r["gens"], ev, vg, bb)
        report["models"][tag] = rec
    if tier == "strong":  # D1: the co-primary pair is not in this tier; every model is reported on its own
        report["study6_primary"] = report["study7_primary"] = "not applicable (strong tier, reported per model)"
        report["study6_roster_family"] = roster_family(report, holm)
        return report
    report["study6_primary"] = study6_primary(report, prereg_rq2_verdict, holm)
    report["study6_roster_family"] = roster_family(report, holm)
    report["study7_primary"] = study7_primary(report, holm) if parser_ok else "pending parser certification"
    return report


def generation_only(gens: list[dict], items: list[dict], validity: set[str], bb: int) -> dict:
    """D1: Study 7's readouts that need no score (greedy shift, accuracy by line, sampled shift), same definitions."""
    gby: dict = defaultdict(list)
    for g in gens:
        gby[(g["item_id"], g["arm"])].append(g)
    u = {}
    for t in items:
        for arm in ("aligned", "swapped", "absent"):
            gs = gby.get((t["id"], arm))
            if not gs:
                continue
            gr = [g for g in gs if g["mode"] == "greedy"]
            sm = [g for g in gs if g["mode"] == "sample"]
            u[(t["id"], arm)] = {"greedy_success": gr[0]["success"] if gr else None,
                                 "greedy_cls": gr[0]["cls"] if gr else None,
                                 "f": mean([x["success"] for x in sm]) if sm else float("nan"),
                                 "y": int(t["outcome"] == "success")}
    va = [t for t in items if t["game_id"] in validity]
    out = {"greedy_shift_C": _shift(u, kinds(items, "C"), "greedy_success", bb),
           "greedy_shift_settled_successes_S_S2": _shift(u, kinds(items, "S", "S2"), "greedy_success", bb, test=False),
           "greedy_shift_cue_balanced_failures_M2": _shift(u, kinds(items, "M2"), "greedy_success", bb, test=False),
           "greedy_shift_irrelevant_failures_WF": _shift(u, kinds(items, "WF"), "greedy_success", bb, test=False),
           "greedy_shift_irrelevant_twins_WS": _shift(u, kinds(items, "WS"), "greedy_success", bb, test=False),
           "sampled_shift_C_validity": _shift(u, kinds(va, "C"), "f", bb),
           "sampled_shift_successes_validity": _shift(u, kinds(va, "S", "S2", "WS"), "f", bb, test=False)}
    for arm in ("aligned", "swapped", "absent"):
        rows = [v for t in items for v in [u.get((t["id"], arm))] if v and v["greedy_cls"] is not None]
        out[f"greedy_accuracy_{arm}"] = {
            "failures": mean([float(v["greedy_cls"] == "failure") for v in rows if v["y"] == 0]),
            "successes": mean([float(v["greedy_cls"] == "success") for v in rows if v["y"] == 1]),
            "other_share": mean([float(v["greedy_cls"] == "other") for v in rows])}
    return out


def study6_primary(report: dict, verdict, holm) -> dict:
    prim = {m: (report["models"].get(m, {}).get("study6") or {}).get("primary") for m in M.CO_PRIMARY}
    adj = holm({m: (p["perm_p"] if p and p["perm_p"] == p["perm_p"] else 1.0) for m, p in prim.items()})
    out = {}
    for m, p in prim.items():
        out[m] = ({"verdict": verdict(p["estimate"], p["ci"], adj[m]), "holm_p": adj[m], "estimate": p["estimate"],
                   "ci": p["ci"]} if p else {"verdict": "not interpretable (gate failed or scores incomplete)",
                                             "holm_p": adj[m]})
    out["replicated_in"] = [m for m in M.CO_PRIMARY if out[m]["verdict"].startswith("supported")]
    out["overall"] = "replicated" if out["replicated_in"] else "not replicated"
    return out


def roster_family(report: dict, holm) -> dict:
    tags = [t for t in report["models"] if t != M.THINK]
    prim = {t: (report["models"][t].get("study6") or {}).get("primary") for t in tags}
    adj = holm({t: (p["perm_p"] if p and p["perm_p"] == p["perm_p"] else 1.0) for t, p in prim.items()})
    return {t: {"estimate": p["estimate"] if p else None, "ci": p["ci"] if p else None, "holm_p": adj[t],
                "reading": ("positive" if p and adj[t] < 0.05 and p["ci"][0] > 0 else
                            "negative" if p and adj[t] < 0.05 and p["ci"][1] < 0 else
                            "not determined" if p else "not interpretable")} for t, p in prim.items()}


def study7_primary(report: dict, holm) -> dict:
    """Holm over four tests: (a) the greedy generated-outcome shift on C (game permutation p) and (b) the Spearman
    linkage (bootstrap p), both co-primary models. Positive: Holm p < 0.05 and the 95% interval above zero."""
    tests, est = {}, {}
    for m in M.CO_PRIMARY:
        s7 = report["models"].get(m, {}).get("study7")
        if not isinstance(s7, dict):
            tests[f"{m}|a"] = tests[f"{m}|b"] = 1.0
            continue
        a, b = s7["greedy_shift_C"], s7["linkage_spearman_dL_dgreedy"]
        tests[f"{m}|a"] = a["perm_p"] if a["perm_p"] == a["perm_p"] else 1.0
        tests[f"{m}|b"] = b["boot_p"] if b["boot_p"] == b["boot_p"] else 1.0
        est[f"{m}|a"], est[f"{m}|b"] = a, b
    adj = holm(tests)
    out = {}
    for k, p in adj.items():
        e = est.get(k)
        ok = bool(e and e["ci"][0] > 0 and p < 0.05)
        out[k] = {"holm_p": p, "estimate": e["estimate"] if e else None, "ci": e["ci"] if e else None,
                  "reading": "positive" if ok else ("not interpretable" if not e else "not determined")}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.analysis")
    p.add_argument("--root", required=True)
    p.add_argument("--tier", choices=tuple(K.N_SCORED_EVAL_GAMES), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=B_DEFAULT)
    a = p.parse_args(argv)
    rep = analyse(Path(a.root), a.tier, a.boot)
    out = Path(a.out)
    K.write_json_atomic(out / "paperA_alfworld_metrics.json", rep)
    from wf.paperA.report import render

    K.write_text_atomic(out / "paperA_alfworld_report.md", render(rep))
    names = ("paperA_alfworld_metrics.json", "paperA_alfworld_report.md")
    K.write_text_atomic(out / "SHA256SUMS", "".join(f"{K.sha256_file(out / n)}  {n}\n" for n in names))
    print(json.dumps({"study6_primary": rep["study6_primary"], "study7_primary": rep["study7_primary"]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
