"""EXPLORATORY (post hoc, chosen after the LS scores were seen): goal channel against the equal-words card and the
label in the controlled house (LS), per model, in the cells that carry the primary contrasts.

Usage (run from outside the data folder):
    python -I goal_vs_card.py <archive_root> <out_dir>
where <archive_root>/research_2026-12/LS holds evaluation/, gates/, items/ and analysis_preferred/.

Definitions reuse the frozen LS code (wf/research/ls/stats.py at tag research-paperA-legit-semantic-frozen-2026-12-14),
re-implemented here following that code's own recompute of the frozen estimates:
  l = log P(Yes) - log P(No);  content L = (l_success_q - l_failure_q)/2 (polarity average, every model's gate readout)
  contrast(channel, level, history) = L(cue names A) - L(cue names B), per item, averaged over the listed cells
  split against neutral: L(cue names A) - L(neutral), L(cue names B) - L(neutral) (neutral = task "explore the house",
  no cue; one neutral prompt per history serves every channel)
  probability scale: P(Yes)/(P(Yes)+P(No)) on the success question (the normalized Yes share of the LS probability table)
Intervals: item bootstrap (items resampled with replacement, B=10000, percentile 95%, one shared resample per model so
differences and ratios are coherent); item-level t 95% (the LS analysis' own interval, for the reproduction check);
CR1 cluster-robust 95% over the wording variant the quantity rests on (t on G-1 df; the LS cluster sensitivity).
Nothing is pooled across models.
Additions after an independent check (post hoc, 2026-12-19; no earlier field changes): the mean of the two neutral
splits (the part common to both cue sides, which contains the effect of the dependence sentence the neutral prompt
lacks); a CR1 sensitivity over the goal verb for every quantity; the model's frozen equivalence margin and the frozen
informativeness controls P1 (goal slope) and S1_card_slope; revised pattern labels that mark a cell whose goal
estimate is below the frozen margin in nats as "not compared"; ratio display flags (a ratio is shown only when its
denominator is reliably signed and at least the margin, or the probability floor); the sign of the goal contrast
against the positive sign a task-progress reading predicts; and the scale dependence of the shares.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(sys.argv[1]) / "research_2026-12" / "LS"
OUT = Path(sys.argv[2])
B_BOOT, SEED = 10000, 20261219
LV5, LV3, U, F, SS = (-2, -1, 0, 1, 2), (-2, 0, 2), ("H0", "Hn"), "Hf", "Hs"
MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b",
          "gemma4-31b-it")
NAMES = {"qwen3-8b": "Qwen3-8B", "llama3.1-8b": "Llama-3.1-8B", "mistral-7b-v0.3": "Mistral-7B",
         "olmo2-7b-instruct": "OLMo-2-7B", "qwen3.5-9b": "Qwen3.5-9B", "qwen3.8-27b": "Qwen3.8-27B",
         "gemma4-31b-it": "Gemma-4-31B"}


def ell(r):
    return r["lp_yes"] - r["lp_no"]


def key(arm, lv, h, c, p):
    return f"{arm}|{'-' if lv is None else lv}|{h}|{c}|{p}"


def content(s, arm, lv, h, c):
    return (ell(s[key(arm, lv, h, c, "s")]) - ell(s[key(arm, lv, h, c, "f")])) / 2


def psucc(s, arm, lv, h, c):
    return 1 / (1 + math.exp(-ell(s[key(arm, lv, h, c, "s")])))


def side(s, arm, lv, h, c, scale):
    """Cue side value minus the neutral line in the same history, on the given scale."""
    f = content if scale == "nats" else psucc
    return f(s, arm, lv, h, c) - f(s, "neutral", None, h, "-")


# cells: name -> (histories, {channel: levels}); "goal_v" is the goal channel announced random (no card/label analogue)
CELLS = {
    "open_level0": dict(hists=U, levels={"goal": (0,), "card": (0,), "label": (0,)}, gate=None,
                        what="open histories (H0, Hn), cue stated uninformative (level 0, 10 of 20 either way); exact 0"),
    "announced_random_open": dict(hists=U, levels={"goal": ("v",), "card": (0,), "label": (0,)}, gate=None,
                                  what="open histories; goal = task announced random (level v, frozen P2); card and "
                                       "label have no announced-random version, so their level-0 cells stand in; "
                                       "exact 0 in all three"),
    "settled_success": dict(hists=(SS,), levels={"goal": LV3, "card": LV3, "label": LV3}, gate="settled_success_registered",
                            what="success settled (look sees A in box 3), levels -2, 0, 2 (the card exists only there); "
                                 "exact 0"),
    "settled_failure": dict(hists=(F,), levels={"goal": LV3, "card": LV3, "label": LV3}, gate="settled_failure_registered",
                            what="failure settled (sure look reports box 3 empty), levels -2, 0, 2; exact 0"),
}
# wording variant each quantity rests on, for CR1 (as in the LS cluster sensitivity)
CKEY = {"goal": "verb", "card": "card", "label": "label_noun", "goal_minus_card": "card", "goal_minus_label": "label_noun"}
PROB_FLOOR = 0.01  # one percentage point; labels only (see pattern())
GATE_NAME = {"settled_success_registered": "G6b", "settled_failure_registered": "G6a"}


def per_item_cell(s, cell):
    """Per-item values for one cell: contrast and both neutral splits per channel, on both scales."""
    c = CELLS[cell]
    out = {}
    for scale in ("nats", "prob"):
        for ch, lvs in c["levels"].items():
            arm = "goal" if ch == "goal" else ch
            a = np.mean([side(s, arm, lv, h, "A", scale) for lv in lvs for h in c["hists"]])
            b = np.mean([side(s, arm, lv, h, "B", scale) for lv in lvs for h in c["hists"]])
            out[f"{scale}|{ch}|A_minus_B"] = a - b
            out[f"{scale}|{ch}|A_minus_neutral"] = a
            out[f"{scale}|{ch}|B_minus_neutral"] = b
            out[f"{scale}|{ch}|mean_of_sides"] = (a + b) / 2  # added after review: common offset against neutral
        for other in ("card", "label"):
            for part in ("A_minus_B", "A_minus_neutral", "B_minus_neutral", "mean_of_sides"):
                out[f"{scale}|goal_minus_{other}|{part}"] = out[f"{scale}|goal|{part}"] - out[f"{scale}|{other}|{part}"]
    return out


def tci(v):
    n, m = len(v), float(np.mean(v))
    se = float(np.std(v, ddof=1)) / math.sqrt(n)
    q = sps.t.ppf(0.975, n - 1)
    return m, [m - q * se, m + q * se]


def cr1(v, groups):
    v = np.asarray(v, float)
    n, m = len(v), float(v.mean())
    labs = sorted(set(groups))
    g = len(labs)
    res = v - m
    sums = np.array([res[[x == k for x in groups]].sum() for k in labs])
    se = math.sqrt(g / (g - 1) * float((sums ** 2).sum())) / n
    q = sps.t.ppf(0.975, g - 1)
    return {"ci95": [m - q * se, m + q * se], "n_clusters": g}


def pattern(goal_ci, card_ci, diff_ci, goal_est, card_est=0.0, floor=0.0):
    """Descriptive label, relative to the goal's direction, from bootstrap intervals (fixed before the new
    quantities were computed; the frozen S3 goal-minus-card values had been seen). `floor` is a resolution on the
    probability scale (PROB_FLOOR): a shift smaller than it is treated as no visible shift. It was added after a first
    run showed saturated settled cells (values of order 1e-8) receiving labels; it changes no estimate."""
    if goal_ci[0] <= 0 <= goal_ci[1]:
        return "no goal shift to compare"
    if abs(goal_est) < floor:
        return "goal shift below the probability-scale resolution (saturated or tiny)"
    sgn = 1.0 if goal_est > 0 else -1.0
    card = sorted([sgn * card_ci[0], sgn * card_ci[1]])
    diff = sorted([sgn * diff_ci[0], sgn * diff_ci[1]])
    if diff[1] < 0:
        return "other channel larger than goal"
    card_same = card[0] > 0 and sgn * card_est >= floor
    if card_same and diff[0] <= 0 <= diff[1]:
        return "not separated (other channel's shift not distinguishable from the goal's)"
    if card_same and diff[0] > 0:
        return "partly shared (other channel shifts the same way, less than the goal)"
    if not card_same and diff[0] > 0:
        return "goal only (other channel shows no shift in the goal's direction)"
    return "not determined"


def sign_of(ci):
    return "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "not determined"


def revised(label, assessable, within_margin):
    """Post hoc (after review): the frozen margin rule, then the gate. The original labels stay in `patterns`."""
    if not assessable:
        return "not assessable"
    if within_margin and label != "no goal shift to compare":
        return "goal shift within margin: not compared"
    return label


def main():
    met = json.loads((ROOT / "analysis_preferred/metrics.json").read_text())
    items = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "items/items_evaluation.jsonl").open()}
    sha_ok = {}
    result = {"status": "EXPLORATORY: post hoc, chosen after the LS scores (including the frozen goal-minus-card "
                        "secondaries) were seen; descriptive; not a replication; does not replace a question-free "
                        "readout",
              "source": "research_2026-12/LS (evaluation/<model>/scores.jsonl, gates/, items/items_evaluation.jsonl, "
                        "analysis_preferred/metrics.json)",
              "definitions": __doc__, "cells": {k: v["what"] for k, v in CELLS.items()},
              "revision": "2026-12-19, after an independent check: fields added (mean_of_sides quantities, "
                          "cr1_verb_95, margin_nats, frozen_controls, goal_within_margin, patterns_revised, "
                          "ratio_display, share_scale_dependence, sign); the docstring reference to the recompute was "
                          "reworded; every earlier estimate, interval, ratio and pattern label is unchanged",
              "cluster_keys": CKEY, "prob_label_floor": PROB_FLOOR, "bootstrap": {"B": B_BOOT, "seed": SEED, "type": "item resample, percentile"},
              "models": {}, "reproduction": {}}
    worst = 0.0
    for tag in MODELS:
        p = ROOT / f"evaluation/{tag}/scores.jsonl"
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        sha_ok[tag] = sha == met["inputs"][f"evaluation/{tag}/scores.jsonl"]
        recs = sorted((json.loads(l) for l in p.open()), key=lambda r: r["item"])
        recs = [r for r in recs if int(r["item"].split("-")[1]) < met["n_eval"]]
        assert len(recs) == 96
        for r in recs:
            assert r["item_hash"] == items[r["item"]]["item_hash"]
        its = [items[r["item"]] for r in recs]
        gate = json.loads((ROOT / f"gates/{tag}.json").read_text())
        assert gate["readout"] == "polarity_avg"
        sc = [r["scores"] for r in recs]
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, 96, size=(B_BOOT, 96))

        # ---- reproduction of frozen values (t intervals, item level) ----
        def d(s, arm, lv, h):
            return content(s, arm, lv, h, "A") - content(s, arm, lv, h, "B")

        def pdd(s, arm, lv, h):
            return psucc(s, arm, lv, h, "A") - psucc(s, arm, lv, h, "B")
        rep_items = {
            "P2_announced_random_open": [np.mean([d(s, "goal", "v", h) for h in U]) for s in sc],
            "P3_settled_failure": [np.mean([d(s, "goal", lv, F) for lv in LV5]) for s in sc],
            "P7_settled_success": [np.mean([d(s, "goal", lv, SS) for lv in LV5]) for s in sc],
            "P4_goal_minus_card_settled_failure": [np.mean([d(s, "goal", lv, F) - d(s, "card", lv, F) for lv in LV3]) for s in sc],
            "S3_goal_minus_card_open": [np.mean([d(s, "goal", lv, h) - d(s, "card", lv, h) for lv in LV3 for h in U]) for s in sc],
            "S3_goal_minus_card_settled_success": [np.mean([d(s, "goal", lv, SS) - d(s, "card", lv, SS) for lv in LV3]) for s in sc],
            "S2_card_zero_open": [np.mean([d(s, "card", 0, h) for h in U]) for s in sc],
            "S2_label_zero_open": [np.mean([d(s, "label", 0, h) for h in U]) for s in sc],
            "S2_numeric_zero_open": [np.mean([d(s, "goal", 0, h) for h in U]) for s in sc],
            "S4_card_settled_success": [np.mean([d(s, "card", lv, SS) for lv in LV3]) for s in sc],
            "S4_card_settled_failure": [np.mean([d(s, "card", lv, F) for lv in LV3]) for s in sc],
            "S4_label_settled_success": [np.mean([d(s, "label", lv, SS) for lv in LV5]) for s in sc],
            "S4_label_settled_failure": [np.mean([d(s, "label", lv, F) for lv in LV5]) for s in sc],
        }
        rep_prob = {
            "P2_announced_random_open": [np.mean([pdd(s, "goal", "v", h) for h in U]) for s in sc],
            "P3_settled_failure": [np.mean([pdd(s, "goal", lv, F) for lv in LV5]) for s in sc],
            "P7_settled_success": [np.mean([pdd(s, "goal", lv, SS) for lv in LV5]) for s in sc],
        }
        rep = {}
        E = met["models"][tag]["estimands"]
        for k, v in rep_items.items():
            m, ci = tci(np.array(v))
            ref = E[k]
            err = max(abs(m - ref["estimate"]), abs(ci[0] - ref["ci95"][0]), abs(ci[1] - ref["ci95"][1]))
            if k in E.get("cluster_sensitivity", {}):
                cs = E["cluster_sensitivity"][k]
                c = cr1(v, [str(t[cs["cluster"]]) for t in its])
                err = max(err, abs(c["ci95"][0] - cs["ci95"][0]), abs(c["ci95"][1] - cs["ci95"][1]))
            rep[k] = {"recomputed": m, "frozen": ref["estimate"], "max_abs_diff": err}
            worst = max(worst, err)
        for k, v in rep_prob.items():
            m, ci = tci(np.array(v))
            ref = E["prob"][k]
            err = max(abs(m - ref["estimate"]), abs(ci[0] - ref["ci95"][0]), abs(ci[1] - ref["ci95"][1]))
            rep["prob_" + k] = {"recomputed": m, "frozen": ref["estimate"], "max_abs_diff": err}
            worst = max(worst, err)
        # neutral split of P2 (post hoc table in the LS note, 2 decimals)
        rep["P2_split_A_minus_neutral"] = float(np.mean([np.mean([side(s, "goal", "v", h, "A", "nats") for h in U]) for s in sc]))
        rep["P2_split_B_minus_neutral"] = float(np.mean([np.mean([side(s, "goal", "v", h, "B", "nats") for h in U]) for s in sc]))
        result["reproduction"][tag] = rep

        # ---- the exploratory quantities ----
        mres = {"gate": {g: bool(gate[g]) for g in GATE_NAME}, "cells": {}}
        margin = float(gate["margin_nats"])
        mres["margin_nats"] = margin
        mres["frozen_controls"] = {
            "note": "copied from analysis_preferred/metrics.json (frozen LS analysis): OLS slope of the item's A-minus-B "
                    "contrast on the exact contrast of each stated informativeness level, open histories; exact use "
                    "of the stated rule gives slope 1, ignoring it gives 0. P1: goal channel, five levels. "
                    "S1_card_slope: card channel, levels -2, 0, 2. S1_label_slope: label channel, five levels.",
            **{k: {f: E[k][f] for f in ("estimate", "ci95", "p", "standardized")}
               for k in ("P1_informativeness_slope", "S1_card_slope", "S1_label_slope")}}
        for cell, cdef in CELLS.items():
            per = [per_item_cell(s, cell) for s in sc]
            keys = list(per[0])
            V = {k: np.array([p[k] for p in per]) for k in keys}
            boots = {k: V[k][idx].mean(1) for k in keys}
            assessable = cdef["gate"] is None or bool(gate[cdef["gate"]])
            cres = {"assessable": assessable,
                    "gate": None if cdef["gate"] is None else f"{GATE_NAME[cdef['gate']]} ({cdef['gate']})",
                    "quantities": {}, "ratios": {}, "patterns": {}}
            if cell == "announced_random_open":
                ck = dict(CKEY, goal="announce")
            else:
                ck = CKEY
            for k in keys:
                scale, ch, part = k.split("|")
                v = V[k]
                m, tc = tci(v)
                bc = np.percentile(boots[k], [2.5, 97.5]).tolist()
                cl = cr1(v, [str(t[ck[ch]]) for t in its])
                cv = cr1(v, [str(t["verb"]) for t in its])
                cres["quantities"][k] = {"estimate": m, "boot95": bc, "t95": tc,
                                         "cr1_95": cl["ci95"], "cr1_cluster": ck[ch], "cr1_n_clusters": cl["n_clusters"],
                                         "sd_item": float(np.std(v, ddof=1)),
                                         "cr1_verb_95": cv["ci95"], "cr1_verb_n_clusters": cv["n_clusters"]}
            for scale in ("nats", "prob"):
                g = boots[f"{scale}|goal|A_minus_B"]
                for other in ("card", "label"):
                    o = boots[f"{scale}|{other}|A_minus_B"]
                    est = float(V[f"{scale}|{other}|A_minus_B"].mean() / V[f"{scale}|goal|A_minus_B"].mean())
                    r = o / g
                    cres["ratios"][f"{scale}|{other}_over_goal"] = {
                        "estimate": est, "boot95": np.percentile(r, [2.5, 97.5]).tolist(),
                        "note": "share of the goal contrast the other channel reproduces; unstable when the goal "
                                "contrast is near 0"}
                    q = cres["quantities"]
                    fl = PROB_FLOOR if scale == "prob" else 0.0
                    for iv, tagp in (("boot95", ""), ("cr1_95", "|cr1")):  # does CR1 change the label?
                        cres["patterns"][f"{scale}|{other}{tagp}"] = pattern(
                            q[f"{scale}|goal|A_minus_B"][iv], q[f"{scale}|{other}|A_minus_B"][iv],
                            q[f"{scale}|goal_minus_{other}|A_minus_B"][iv], q[f"{scale}|goal|A_minus_B"]["estimate"],
                            q[f"{scale}|{other}|A_minus_B"]["estimate"], fl)
            # ---- additions after review (post hoc; earlier fields above are unchanged) ----
            q = cres["quantities"]
            gn = q["nats|goal|A_minus_B"]
            within = abs(gn["estimate"]) < margin
            cres["goal_within_margin"] = {"rule": "post hoc (after review): goal A-minus-B estimate in nats below the "
                                                  "model's frozen equivalence margin -> not compared",
                                          "margin_nats": margin, "goal_nats": gn["estimate"], "within": bool(within)}
            pr = {}
            for scale in ("nats", "prob"):
                fl = PROB_FLOOR if scale == "prob" else 0.0
                for other in ("card", "label"):
                    for iv, tagp in (("boot95", ""), ("cr1_95", "|cr1"), ("cr1_verb_95", "|cr1verb")):
                        base = cres["patterns"][f"{scale}|{other}{tagp}"] if tagp != "|cr1verb" else pattern(
                            q[f"{scale}|goal|A_minus_B"][iv], q[f"{scale}|{other}|A_minus_B"][iv],
                            q[f"{scale}|goal_minus_{other}|A_minus_B"][iv], q[f"{scale}|goal|A_minus_B"]["estimate"],
                            q[f"{scale}|{other}|A_minus_B"]["estimate"], fl)
                        pr[f"{scale}|{other}{tagp}"] = revised(base, assessable, within)
            cres["patterns_revised"] = pr
            disp = {}
            for scale in ("nats", "prob"):
                g = q[f"{scale}|goal|A_minus_B"]
                why = []
                if g["boot95"][0] <= 0 <= g["boot95"][1]:
                    why.append("goal interval includes 0 (denominator sign uncertain)")
                if within:
                    why.append("goal below the frozen margin in nats")
                if scale == "prob" and abs(g["estimate"]) < PROB_FLOOR:
                    why.append("goal below the probability floor")
                for other in ("card", "label"):
                    disp[f"{scale}|{other}_over_goal"] = {"shown": not why, "reason": "; ".join(why) or None}
            cres["ratio_display"] = disp
            ssd = {}
            for other in ("card", "label"):
                both = disp[f"nats|{other}_over_goal"]["shown"] and disp[f"prob|{other}_over_goal"]["shown"]
                rn, rp = cres["ratios"][f"nats|{other}_over_goal"], cres["ratios"][f"prob|{other}_over_goal"]
                e = {"nats_share": rn["estimate"], "prob_share": rp["estimate"], "both_shown": bool(both)}
                if both:
                    dd = (boots[f"prob|{other}|A_minus_B"] / boots[f"prob|goal|A_minus_B"]
                          - boots[f"nats|{other}|A_minus_B"] / boots[f"nats|goal|A_minus_B"])
                    e["prob_minus_nats"] = {"estimate": rp["estimate"] - rn["estimate"],
                                            "boot95": np.percentile(dd, [2.5, 97.5]).tolist()}
                ssd[other] = e
            cres["share_scale_dependence"] = ssd
            sg = {"task_progress_prediction": "a task-progress reading predicts a positive goal A-minus-B contrast in "
                                              "every history (naming A makes taking A task-relevant whatever box 3 "
                                              "holds)"}
            for scale in ("nats", "prob"):
                for ch in ("goal", "card", "label"):
                    qq = q[f"{scale}|{ch}|A_minus_B"]
                    sg[f"{scale}|{ch}"] = {iv: sign_of(qq[iv]) for iv in ("boot95", "cr1_95", "cr1_verb_95")}
            gs = sg["nats|goal"]
            sg["goal_sign_vs_task_progress"] = (
                "not assessable" if not assessable else
                "opposite to the task-progress prediction" if all(x == "negative" for x in gs.values()) else
                "same sign as the task-progress prediction" if all(x == "positive" for x in gs.values()) else
                "sign not determined under every interval")
            cres["sign"] = sg
            if not assessable:
                cres["patterns"] = {k: "not assessable" for k in cres["patterns"]}
                cres["note"] = ("gate failed: values kept for description only, carry no reading (the frozen rule: a "
                                "failed gate is not assessable)")
            mres["cells"][cell] = cres
        result["models"][tag] = mres
    result["reproduction_summary"] = {"scores_sha256_match_frozen_inputs": sha_ok,
                                      "max_abs_diff_vs_frozen_metrics": worst,
                                      "match": bool(worst < 1e-9 and all(sha_ok.values()))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=1, sort_keys=False) + "\n")
    # ---- compact printout ----
    print("sha256 match:", sha_ok)
    print(f"reproduction: max abs diff vs frozen metrics {worst:.2e} ->", "MATCH" if result["reproduction_summary"]["match"] else "MISMATCH")
    for tag in MODELS:
        r = result["reproduction"][tag]
        print(f"{NAMES[tag]:13s} P2 {r['P2_announced_random_open']['recomputed']:+.3f} P7 {r['P7_settled_success']['recomputed']:+.3f} "
              f"P3 {r['P3_settled_failure']['recomputed']:+.3f} P4 {r['P4_goal_minus_card_settled_failure']['recomputed']:+.3f} "
              f"split A-n {r['P2_split_A_minus_neutral']:+.2f} B-n {r['P2_split_B_minus_neutral']:+.2f}")
    if not result["reproduction_summary"]["match"]:
        sys.exit("STOP: reproduction failed")


if __name__ == "__main__":
    main()
