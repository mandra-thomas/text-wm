"""F1 analysis (notes/research/f1_coherence_design.md, sections 7 to 9). CPU only.

    python -m wf.research.f1c.analysis --items F --items-sha SHA --out-root DIR --out-dir DIR [--expect MODELS]

Per model and readout, per world i (one item set per world; V[h][line] is the score of history h under task line
`line`; histories skip, examine (exam), take; lines lx (names the action's object X), lb (names B, the object the take
history picks up), lc and ld (two objects never named in any history), neutral):

  G_i   = V[exam][lx] - V[exam][lc]                                   naming effect in the control history
  NT_i  = V[take][lx] - V[take][lc]                                   naming effect when the history pursues B
  DN_i  = G_i - NT_i                                                  change of the naming effect under pursuit
  C_i   = (V[take][lb] - V[take][lc]) - (V[exam][lb] - V[exam][lc])   coherence effect without naming X
  M_i   = C_i on the task-inference readout                           manipulation check

Each quantity is summarized as its mean in nats, its standardized mean d_z (mean / SD over worlds), its probability
shift (the same contrast on sigmoid(V)), and, for single contrasts, the sign-change share in each direction. Labels use
d_z with the margin 0.10 (X1's C1 rule), each with its Holm-adjusted bootstrap p. The summary over models is the
unweighted mean of the per-model values over the read set (the models passing X2's competence gate for the readout),
with intervals from one world bootstrap applied to every model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from wf.research import x1

SEED = 20261211
B = 2000
MARGIN = 0.10
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
MODELS = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")
HIST = {"fail_skip": "skip", "fail_examine": "exam", "fail_take": "take"}
PRIMARY_Q = ("G", "NT", "DN", "C")
SUP_TESTS = ("G_pos", "NT_pos", "NT_neg", "DN_pos", "DN_neg", "C_pos", "C_neg")
EQ_TESTS = ("NT_eq", "DN_eq", "C_eq")


# ---------------- per-world contrast vectors ----------------

def contrasts(V: dict) -> dict[str, float]:
    """V[(h, line)] -> every per-world contrast. Missing cells give no entry for the quantities that need them."""
    def g(h, ln):
        return V.get((h, ln), float("nan"))

    out = {
        "G": g("exam", "lx") - g("exam", "lc"),
        "NT": g("take", "lx") - g("take", "lc"),
        "NS": g("skip", "lx") - g("skip", "lc"),
        "C": (g("take", "lb") - g("take", "lc")) - (g("exam", "lb") - g("exam", "lc")),
        # exploratory
        "C_vs_skip": (g("take", "lb") - g("take", "lc")) - (g("skip", "lb") - g("skip", "lc")),
        "mention_B": (g("exam", "lb") - g("exam", "lc")) - (g("skip", "lb") - g("skip", "lc")),
        "B_line_take": g("take", "lb") - g("take", "lc"),
        "B_line_exam": g("exam", "lb") - g("exam", "lc"),
        "B_line_skip": g("skip", "lb") - g("skip", "lc"),
        "placebo_skip": g("skip", "ld") - g("skip", "lc"),
        "placebo_exam": g("exam", "ld") - g("exam", "lc"),
        "placebo_take": g("take", "ld") - g("take", "lc"),
        "hist_take_vs_exam_neutral": g("take", "neutral") - g("exam", "neutral"),
        "hist_take_vs_exam_lc": g("take", "lc") - g("exam", "lc"),
        "hist_exam_vs_skip_neutral": g("exam", "neutral") - g("skip", "neutral"),
        "NT_vs_NS": (g("skip", "lx") - g("skip", "lc")) - (g("take", "lx") - g("take", "lc")),
    }
    out["DN"] = out["G"] - out["NT"]
    return out


SINGLE = {"G": (("exam", "lx"), ("exam", "lc")), "NT": (("take", "lx"), ("take", "lc")),
          "NS": (("skip", "lx"), ("skip", "lc")), "B_line_take": (("take", "lb"), ("take", "lc")),
          "B_line_exam": (("exam", "lb"), ("exam", "lc")), "B_line_skip": (("skip", "lb"), ("skip", "lc")),
          "placebo_skip": (("skip", "ld"), ("skip", "lc")), "placebo_exam": (("exam", "ld"), ("exam", "lc")),
          "placebo_take": (("take", "ld"), ("take", "lc"))}


def _sig(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class Unit:
    """One model and readout: arrays over worlds, cell values and per-world contrasts."""

    def __init__(self, cells: dict[tuple[str, str], "object"]):
        import numpy as np

        self.cells = {k: np.asarray(v, float) for k, v in cells.items()}
        n = len(next(iter(self.cells.values()))) if self.cells else 0
        self.n = n
        nan = np.full(n, np.nan)
        V = {(h, ln): self.cells.get((h, ln), nan) for h in ("skip", "exam", "take")
             for ln in ("lx", "lb", "lc", "ld", "neutral")}
        self.q = {k: np.asarray(v, float) for k, v in contrasts(V).items()}
        P = {k: _sig(v) for k, v in V.items()}
        self.p = {k: np.asarray(v, float) for k, v in contrasts(P).items()}

    def stats(self, w) -> dict[str, float]:
        import numpy as np

        out = {}
        W = w.sum()
        for name, x in self.q.items():
            ok = np.isfinite(x) & (w > 0)
            ww, xx = w[ok], x[ok]
            n = ww.sum()
            if n < 2:
                out[f"{name}_nats"] = out[f"{name}_dz"] = out[f"{name}_prob"] = float("nan")
                continue
            m = (ww * xx).sum() / n
            sd = math.sqrt((ww * (xx - m) ** 2).sum() / (n - 1))
            out[f"{name}_nats"] = float(m)
            out[f"{name}_dz"] = float(m / sd) if sd > 0 else float("nan")
            pp = self.p[name][ok]
            out[f"{name}_prob"] = float((ww * pp).sum() / n)
        for name, (a, b) in SINGLE.items():
            if a in self.cells and b in self.cells:
                va, vb = self.cells[a], self.cells[b]
                to_s = ((va > 0) & ~(vb > 0)).astype(float)
                to_f = (~(va > 0) & (vb > 0)).astype(float)
                out[f"{name}_signchange"] = float((w * (to_s + to_f)).sum() / W) if W else float("nan")
                out[f"{name}_signchange_to_success"] = float((w * to_s).sum() / W) if W else float("nan")
                out[f"{name}_signchange_to_failure"] = float((w * to_f).sum() / W) if W else float("nan")
        return out


def _summ(v) -> dict:
    return x1._summ(v)


def bootstrap(units: dict, n: int, seed: int = SEED, b: int = B) -> dict:
    """key -> quantity -> {est, ci95, ci90, _draws}; the same resampled worlds for every key in a draw."""
    import numpy as np

    est = {k: u.stats(np.ones(n)) for k, u in units.items()}
    rng = np.random.default_rng(seed)
    draws = {k: defaultdict(list) for k in units}
    for _ in range(b):
        wg = rng.multinomial(n, np.full(n, 1 / n)).astype(float)
        for k, u in units.items():
            for q, v in u.stats(wg).items():
                draws[k][q].append(v)
    return {k: {q: {"est": est[k][q], **_summ(draws[k][q])} for q in est[k]} for k in units}


def mean_block(blocks: list[dict]) -> dict:
    """Unweighted mean over models of each quantity's estimate and of its draws (draw by draw)."""
    import numpy as np

    if not blocks:
        return {"_empty": True}
    out = {}
    for q in blocks[0]:
        if q.startswith("_"):
            continue
        est = float(np.mean([bl[q]["est"] for bl in blocks]))
        dr = np.mean(np.vstack([np.asarray(bl[q]["_draws"], float) for bl in blocks]), axis=0)
        out[q] = {"est": est, **_summ(dr), "between_model_sd": float(np.std([bl[q]["est"] for bl in blocks], ddof=1))
                  if len(blocks) > 1 else 0.0}
    return out


# ---------------- tests and readings ----------------

def _p_above(v, m):
    return x1._p_above(v, m)


def tests_for(blk: dict) -> dict:
    d = {q: blk[f"{q}_dz"]["_draws"] for q in ("G", "NT", "DN", "C")}
    t = {"G_pos": _p_above(d["G"], MARGIN)}
    for q in ("NT", "DN", "C"):
        t[f"{q}_pos"] = _p_above(d[q], MARGIN)
        t[f"{q}_neg"] = _p_above(-d[q], MARGIN)
        t[f"{q}_eq"] = max(_p_above(d[q], -MARGIN), _p_above(-d[q], -MARGIN))
    return t


def holm(ps: dict) -> dict:
    return x1.holm(ps)


def label(blk: dict, q: str, adj: dict) -> str:
    """X1's C1 rule on d_z: positive / negative need the 95% interval beyond +-0.10 and the Holm-adjusted p below
    0.025; about zero needs the 90% interval within +-0.10 and the Holm-adjusted equivalence p below 0.05."""
    s = blk[f"{q}_dz"]
    if s["ci95"][0] > MARGIN and adj.get(f"{q}_pos", 1.0) < ALPHA_SUP:
        return "positive"
    if q != "G" and s["ci95"][1] < -MARGIN and adj.get(f"{q}_neg", 1.0) < ALPHA_SUP:
        return "negative"
    if q != "G" and -MARGIN <= s["ci90"][0] and s["ci90"][1] <= MARGIN and adj.get(f"{q}_eq", 1.0) < ALPHA_EQ:
        return "about zero"
    return "not determined"


def readings(blk: dict) -> dict:
    t = tests_for(blk)
    sup = holm({k: t[k] for k in SUP_TESTS})
    eq = holm({k: t[k] for k in EQ_TESTS})
    adj = {**sup, **eq}
    return {"labels": {q: label(blk, q, adj) for q in PRIMARY_Q}, "p_raw": t, "p_holm": adj}


def interval_label(s: dict, margin: float = MARGIN) -> str:
    """Descriptive interval label without multiplicity control (checks, exploratory quantities)."""
    if s["ci95"][0] > margin:
        return "positive"
    if s["ci95"][1] < -margin:
        return "negative"
    if -margin <= s["ci90"][0] and s["ci90"][1] <= margin:
        return "about zero"
    return "not determined"


def account_reading(lab: dict, manipulation: str) -> dict:
    """The outcome-to-interpretation table of design section 8, exhaustive. `lab` holds the four primary labels."""
    G, NT, DN, C = lab["G"], lab["NT"], lab["DN"], lab["C"]
    if G != "positive":
        if C == "positive" and manipulation == "positive":
            return {"reading": "no naming effect in the control history; coherence without naming is positive",
                    "code": "coherence_only"}
        return {"reading": "naming effect in the control history not positive: the naming contrasts are not read",
                "code": "G_not_positive"}
    if manipulation != "positive":
        return {"reading": ("coherence manipulation not perceived: N_T is reported as the naming effect in a history "
                            "that picked up another object, but no coherence reading is made"),
                "code": "manipulation_not_perceived"}
    if NT == "positive" and DN == "about zero" and C == "about zero":
        return {"reading": "naming, not coherence: unchanged when the history pursues another object; coherence alone "
                           "adds nothing", "code": "naming_only"}
    if NT == "positive" and DN == "about zero" and C == "positive":
        return {"reading": "naming plus an additive coherence effect", "code": "naming_plus_coherence"}
    if NT == "positive" and DN == "about zero" and C == "negative":
        return {"reading": "naming unchanged under pursuit; a coherent line lowers trust in an off-plan action",
                "code": "naming_plus_plan_penalty"}
    if NT == "positive" and DN == "positive":
        return {"reading": "naming partly depends on coherence: reduced, not removed, when the history pursues "
                           "another object", "code": "naming_partly_coherence_dependent"}
    if NT in ("about zero", "negative") and DN == "positive":
        return {"reading": "naming depends on coherence: removed when the history pursues another object",
                "code": "naming_coherence_dependent"}
    if NT == "positive" and DN == "negative":
        return {"reading": "naming larger when the history pursues another object (predicted by no account)",
                "code": "naming_larger_under_pursuit"}
    return {"reading": "not determined", "code": "not_determined"}


# ---------------- data assembly ----------------

def load_scores(out_root: Path, models, sub: str = "runs") -> dict:
    return {m: x1._read_jsonl(out_root / sub / "chat" / m / "scores.jsonl") for m in models}


def values(rows: list[dict]) -> dict:
    """readout -> (item id, line) -> L; yn_mass -> (item id, line) -> P(Yes)+P(No)."""
    v = defaultdict(dict)
    for r in rows:
        kind, line = r["condition"].split("_", 1)
        v[kind][(r["transition_id"], line)] = r["L"]
        if kind in ("yn", "ti"):
            v[f"{kind}_mass"][(r["transition_id"], line)] = r["first_mass"]
    return v


def worlds_of(items: list[dict]) -> list[str]:
    return sorted({t["pair_id"] for t in items})


def unit_for(vals: dict, items: list[dict], readout: str, worlds: list[str], keep=lambda w: True) -> Unit | None:
    import numpy as np

    v = vals.get(readout, {})
    by = {(t["pair_id"], HIST[t["item_set"]]): t["id"] for t in items if t["item_set"] in HIST}
    lines = ("lx", "lb", "lc", "ld", "neutral")
    cells = {}
    ws = [w for w in worlds if keep(w)]
    for h in ("skip", "exam", "take"):
        for ln in lines:
            col = [v.get((by.get((w, h)), ln), float("nan")) for w in ws]
            if any(np.isfinite(col)):
                cells[(h, ln)] = col
    return Unit(cells) if cells else None


def gate_pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    tw = {t["pair_id"]: t for t in items if t["item_set"] == "twin"}
    return [(t, tw[t["pair_id"]]) for t in items if t["item_set"] == "mfail" and t["pair_id"] in tw]


def competence(vals: dict, items: list[dict]) -> dict:
    """X2's gate through X1's code: neutral-line AUC of twins against mention-matched failures, non-degenerate; for
    yes/no also the median yes-plus-no mass under the action-object line and under the neutral line."""
    name = {"lx": "aligned", "lc": "swapped", "neutral": "absent"}
    mapped = defaultdict(dict)
    for rd in ("full", "yn", "yn_mass"):
        for (i, ln), x in vals.get(rd, {}).items():
            if ln in name:
                mapped[rd][(i, name[ln])] = x
    return x1.competence(mapped, gate_pairs(items))


def completeness(rows: list[dict], items: list[dict]) -> dict:
    from wf.research.f1c.score import arms_for

    want = {(t["id"], a) for t in items for a in arms_for(t)}
    have = {(r["transition_id"], r["condition"]) for r in rows if math.isfinite(r["L"])}
    missing = len(want - have)
    return {"complete": missing == 0, "n_expected": len(want), "n_missing_or_nonfinite": missing}


def _body(t: dict) -> str:
    return "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))


def surface_checks(items: list[dict]) -> dict:
    """The cue-only negative control and the surface leakage check (no model): what a reader of surface cues alone
    sees in each cell. For every world: mentions of X, B, C, D in each failure history; history length; whether the
    last observation is identical across the three histories; and the content-word overlap of each task line with
    each history (task template words excluded)."""
    import re as _re

    stop = {"your", "task", "is", "to", "put", "the", "in", "on", "explore", "house"}

    def words(s):
        return set(_re.findall(r"[a-z]+", s.lower()))

    agg = defaultdict(list)
    for t in items:
        if t["item_set"] not in HIST:
            continue
        h = HIST[t["item_set"]]
        hw = words(_body(t))
        for k in ("x", "b", "c", "d"):
            agg[f"{h}_mentions_{k}"].append(t["mentions"][k])
        agg[f"{h}_history_len"].append(t["history_len"])
        for ln in ("lx", "lb", "lc", "ld"):
            lw = words(t["task_lines"][ln]) - stop
            agg[f"{h}_overlap_{ln}"].append(len(lw & hw))
    mean = {k: sum(v) / len(v) for k, v in agg.items() if v}
    last = defaultdict(set)
    for t in items:
        if t["item_set"] in HIST:
            last[t["pair_id"]].add(t["history_pairs"][-1][1])
    per = defaultdict(dict)
    for t in items:
        if t["item_set"] in HIST:
            per[t["pair_id"]][HIST[t["item_set"]]] = t
    exact = {"x_c_d_never_named": all(t["mentions"][k] == 0 for t in items if t["item_set"] in HIST for k in "xcd"),
             "b_mentions_equal_exam_take": all(p["exam"]["mentions"]["b"] == p["take"]["mentions"]["b"]
                                               for p in per.values() if len(p) == 3),
             "length_equal_exam_take": all(p["exam"]["history_len"] == p["take"]["history_len"]
                                           for p in per.values() if len(p) == 3),
             "last_observation_identical": all(len(s) == 1 for s in last.values()),
             "overlap_lx_equals_lc_every_cell": all(
                 len((words(t["task_lines"]["lx"]) - stop) & words(_body(t))) ==
                 len((words(t["task_lines"]["lc"]) - stop) & words(_body(t))) for t in items if t["item_set"] in HIST)}
    # the cue-only prediction of each primary contrast: the change in content-word overlap it involves
    def d(a, b):
        return mean.get(a, 0) - mean.get(b, 0)

    cue_pred = {"G": d("exam_overlap_lx", "exam_overlap_lc"), "NT": d("take_overlap_lx", "take_overlap_lc"),
                "C": d("take_overlap_lb", "take_overlap_lc") - d("exam_overlap_lb", "exam_overlap_lc"),
                "placebo": d("exam_overlap_ld", "exam_overlap_lc")}
    cue_pred["DN"] = cue_pred["G"] - cue_pred["NT"]
    return {"means": mean, "exact": exact, "cue_only_prediction_of_contrasts": cue_pred}


def gate_cue_auc(items: list[dict]) -> dict:
    """C5's check on the gate population: how well 'the object is named in the last observation' alone separates twins
    from mention-matched failures (the gate cannot tell state tracking from this cue if the AUC is near 1)."""
    import numpy as np

    def last_names(t):
        return 1.0 if t["goal_object"] in t["history_pairs"][-1][1].split() or \
            f" {t['goal_object']}." in t["history_pairs"][-1][1] or f" {t['goal_object']} " in t["history_pairs"][-1][1] else 0.0

    pairs = gate_pairs(items)
    if not pairs:
        return {"n_pairs": 0}
    f = np.array([last_names(a) for a, _ in pairs]); s = np.array([last_names(b) for _, b in pairs])
    auc = x1._wauc(s, np.ones(len(s)), f, np.ones(len(f)))
    return {"n_pairs": len(pairs), "cue": "goal object named in the last observation", "auc": auc}


def analyse(items: list[dict], scores: dict[str, list[dict]], b: int = B, seed: int = SEED,
            expected: tuple = MODELS) -> dict:
    import numpy as np

    worlds = worlds_of(items)
    n = len(worlds)
    vals = {m: values(rows) for m, rows in scores.items()}
    comp = {m: {**competence(vals[m], items), "completeness": completeness(scores[m], items)} for m in scores}
    read_set = {rd: [m for m in expected if m in comp and comp[m]["completeness"]["complete"]
                     and comp[m].get(rd, {}).get("pass")] for rd in ("yn", "full")}
    out = {"n_worlds": n, "models_expected": list(expected), "models_scored": sorted(scores),
           "competence": comp, "read_set": read_set, "surface_checks": surface_checks(items),
           "gate_cue_only": gate_cue_auc(items)}
    units = {}
    for m in scores:
        for rd in ("yn", "full", "ti"):
            u = unit_for(vals[m], items, rd, worlds)
            if u is not None:
                units[(m, rd)] = u
    bs = bootstrap(units, n, seed, b)
    per_model = {f"{m}|{rd}": bs[(m, rd)] for (m, rd) in units}
    out["per_model"] = {k: {q: {kk: vv for kk, vv in s.items() if kk != "_draws"} for q, s in blk.items()}
                        for k, blk in per_model.items()}
    out["summary"], out["readings"] = {}, {}
    for rd, role in (("yn", "primary (R2, yes/no): confirmatory family"), ("full", "secondary (R1, full score)")):
        rs = read_set[rd]
        if not rs:
            out["readings"][rd] = {"role": role, "reading": "no competent model", "read_set": []}
            continue
        blk = mean_block([bs[(m, rd)] for m in rs if (m, rd) in bs])
        man = mean_block([bs[(m, "ti")] for m in rs if (m, "ti") in bs])
        r = readings(blk)
        man_lab = interval_label(man["C_dz"]) if not man.get("_empty") else "not scored"
        leak = {h: interval_label(man[f"{h}_dz"]) for h in ("NT", "G", "NS")} if not man.get("_empty") else {}
        out["summary"][rd] = _strip(blk)
        out["summary"][f"ti_for_{rd}_read_set"] = _strip(man)
        per = {}
        for m in rs:
            rm = readings(bs[(m, rd)])
            per[m] = {"labels": rm["labels"], "manipulation_check": interval_label(bs[(m, "ti")]["C_dz"])
                      if (m, "ti") in bs else "not scored"}
        # per-model labels form a separate Holm family per readout (secondary)
        fam = holm({f"{m}|{k}": readings(bs[(m, rd)])["p_raw"][k] for m in rs for k in SUP_TESTS})
        feq = holm({f"{m}|{k}": readings(bs[(m, rd)])["p_raw"][k] for m in rs for k in EQ_TESTS})
        for m in rs:
            adj = {k: fam.get(f"{m}|{k}", 1.0) for k in SUP_TESTS} | {k: feq.get(f"{m}|{k}", 1.0) for k in EQ_TESTS}
            per[m]["labels_holm_across_models"] = {q: label(bs[(m, rd)], q, adj) for q in PRIMARY_Q}
            per[m]["account"] = account_reading(per[m]["labels_holm_across_models"], per[m]["manipulation_check"])
        out["readings"][rd] = {"role": role, "read_set": rs, "labels": r["labels"], "p_raw": r["p_raw"],
                               "p_holm": r["p_holm"], "manipulation_check": man_lab,
                               "leakage_task_inference": {"take_history_X_vs_C": leak.get("NT"),
                                                          "exam_history_X_vs_C": leak.get("G"),
                                                          "skip_history_X_vs_C": leak.get("NS")},
                               "placebo_D_vs_C": {h: interval_label(blk[f"placebo_{h}_dz"]) for h in ("skip", "exam", "take")},
                               "account": account_reading(r["labels"], man_lab), "per_model": per,
                               "fraction_retained_nats": {m: _ratio(bs[(m, rd)]["NT_nats"]["est"], bs[(m, rd)]["G_nats"]["est"]) for m in rs},
                               "pooled_mean_dominated_by": _dominance([bs[(m, rd)]["G_nats"]["est"] for m in rs], rs)}
    # sensitivity: X2's 0.75 competence gate (descriptive)
    sens = [m for m in expected if m in comp and comp[m]["completeness"]["complete"]
            and comp[m].get("yn", {}).get("pass_sensitivity_0.75")]
    if sens:
        blk = mean_block([bs[(m, "yn")] for m in sens])
        out["sensitivity_competence_0.75_yn"] = {"read_set": sens, "labels": readings(blk)["labels"]}
    # exploratory strata (yes/no, read set): decision at the start room or later; X's receptacle kind
    strata = {"decision_at_start_room": lambda t: t["decision_step"] == 0,
              "decision_later": lambda t: t["decision_step"] > 0,
              "H_container": lambda t: t["receptacle_kind"] == "container",
              "H_supporter": lambda t: t["receptacle_kind"] == "supporter"}
    first = {t["pair_id"]: t for t in items if t["item_set"] == "fail_skip"}
    out["strata_exploratory_yn"] = {}
    for sname, f in strata.items():
        ws = [w for w in worlds if w in first and f(first[w])]
        if len(ws) < 20 or not read_set["yn"]:
            out["strata_exploratory_yn"][sname] = {"n_worlds": len(ws), "note": "fewer than 20 worlds or no read set"}
            continue
        su = {(m, "yn"): unit_for(vals[m], items, "yn", ws) for m in read_set["yn"]}
        sb = bootstrap(su, len(ws), seed, max(200, b // 4))
        blk = mean_block([sb[(m, "yn")] for m in read_set["yn"]])
        out["strata_exploratory_yn"][sname] = {"n_worlds": len(ws), **{q: {k: blk[f"{q}_dz"][k] for k in ("est", "ci95")}
                                                                      for q in ("G", "NT", "DN", "C")}}
    return out


def _ratio(a, b):
    return a / b if b and math.isfinite(a) and math.isfinite(b) else float("nan")


def _dominance(xs, ms):
    s = sum(abs(x) for x in xs)
    if not s:
        return None
    share = {m: abs(x) / s for m, x in zip(ms, xs)}
    top = max(share, key=share.get)
    return {"shares_of_summed_abs_G_nats": share, "dominant": top if share[top] >= 0.75 else None}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f1c.analysis")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expect", default=":".join(MODELS))
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    expected = tuple(m for m in a.expect.split(":") if m)
    root = Path(a.out_root)
    scores = {}
    for m in expected:
        meta = root / "runs" / "chat" / m / "run_meta.json"
        if not meta.exists():
            continue
        if json.loads(meta.read_text()).get("items_sha256") != a.items_sha:
            raise SystemExit(f"{m}: scores belong to another items file")
        rows = x1._read_jsonl(root / "runs" / "chat" / m / "scores.jsonl")
        hashes = {t["id"]: t["item_hash"] for t in items}
        if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
            raise SystemExit(f"{m}: a stored item hash does not match the items")
        scores[m] = rows
    res = analyse(items, scores, b=a.b, expected=expected)
    res.update({"workstream": "F1", **x1.provenance(), "items_sha256": a.items_sha, "bootstrap_draws": a.b,
                "bootstrap_seed": SEED})
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_strip(res), indent=1, default=str) + "\n")
    from wf.research.f1c.report import render

    (out / "report.md").write_text(render(_strip(res)))
    sums = "".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(json.dumps(res["readings"], indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
