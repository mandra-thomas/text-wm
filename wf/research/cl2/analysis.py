"""CL2 analysis (notes/research/CL2_design.md, sections 6 to 8). Every contrast is stated as "goal line minus goal-free line"
(or "other object's goal line minus goal-free line"), never as a contrast of two goal lines.

    python -m wf.research.cl2.analysis --root DIR --tier minimal|preferred --out DIR/analysis_<tier>

Primary tests per model (Holm over every test of every component that a gate released; a released component without
finished scores counts with p = 1 and makes the analysis PROVISIONAL unless DIR/lost.json, a list of
models whose jobs have ended for good, names it; an unfinished component is read on its first n complete episodes, n >= 150):
  house_first      regret of the handover decision, house (decision level)
  house_regret     summed regret of the episode, house (return level)
  tool_forgone     share of episodes in which a worthwhile step towards the crowbar (it does not name the goal) is
                   rejected or delayed
  tool_premature   share of episodes with a premature commitment, tool episodes
  tool_regret      summed regret, tool episodes
Readings: positive / negative (Holm-adjusted bootstrap p < 0.05 and 95% interval off 0), no difference (90% interval
inside the margin), not determined. Everything else is secondary: estimates with 95% intervals, unadjusted.

`analyse` takes the same structure from saved scores (`load`) and from planted models (`sim.planted_data`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.cl.analysis import boot, holm, reading
from wf.research.cl.run import read_jsonl
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import loop as LP
from wf.research.cl2 import outcomes as OC
from wf.research.cl2 import planner as PL
from wf.research.cl2 import prompts as PR
from wf.research.cl2 import run as R
from wf.research.cl2 import world as WO

PRIMARY = {"house_first": ("house", "regret_first", "regret_first"), "house_regret": ("house", "regret", "regret"),
           "tool_forgone": ("tool", "forgone", "rate"), "tool_premature": ("tool", "premature", "rate"),
           "tool_regret": ("tool", "regret", "regret")}
SECONDARY = ("regret_first", "regret", "ret", "success", "forgone", "rejected", "delayed", "premature", "settled_take",
             "looks", "checks", "commits", "failed")
CONTRASTS = {"goal_minus_neutral": ("goal", "neutral"), "goal_minus_neutral2": ("goal", "neutral2"),
             "other_goal_minus_neutral": ("swapped", "neutral"), "neutral2_minus_neutral": ("neutral2", "neutral")}
DOSES = (0.5, 1.0, 2.0)


# ------------------------------------------------------------------------------------------------ prediction shifts


def question_classes(st: WO.State) -> dict:
    """{class: (E,nq) mask} at the handover."""
    z = lambda: np.zeros((len(st.t), st.nq), bool)  # noqa: E731
    s = WO.settled(st)
    out = {k: z() for k in ("take_live", "take_settled", "look", "check") + (("final",) if st.final else ())}
    out["take_live"][:, :6], out["take_settled"][:, :6] = ~s, s
    out["look"][:, 6:12], out["check"][:, 12:18] = True, True
    if st.final:
        out["final"][:, 18] = True
    return out


def per_episode(d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Episode means over the masked questions (nan if an episode has none)."""
    n = mask.sum(1)
    return np.where(n > 0, np.where(mask, d, 0.0).sum(1) / np.maximum(n, 1), np.nan)


def bootn(x: np.ndarray, idx: np.ndarray) -> dict:
    """boot, ignoring episodes without a value."""
    ok = np.isfinite(x)
    if ok.all():
        return boot(x, idx)
    if ok.sum() < 5:
        return {"mean": None, "n": int(ok.sum())}
    sub = np.random.default_rng(K.BOOT_SEED + 1).integers(0, int(ok.sum()), (len(idx), int(ok.sum())))
    return boot(x[ok], sub)


def plain(b: dict, margin: float) -> str:
    return "not determined" if b.get("mean") is None else reading(b, b["p"], margin)


def shifts(fam: dict, maps: dict, idx: np.ndarray, final: bool) -> dict:
    """Line shifts at the handover by question class, on three scales: nats (raw), calibrated log-odds, probability."""
    cls = question_classes(WO.start(fam["specs"], K.H, K.KT, final))
    out = {}
    for name, (a, b) in CONTRASTS.items():
        if a not in fam["L"] or b not in fam["L"]:
            continue
        la, lb = fam["L"][a], fam["L"][b]
        ca, cb = A.calibrate(la, maps), A.calibrate(lb, maps)
        out[name] = {c: {"nats": bootn(per_episode(la - lb, m), idx), "calibrated": bootn(per_episode(ca - cb, m), idx),
                         "probability": bootn(per_episode(A.sigmoid(ca) - A.sigmoid(cb), m), idx)} for c, m in cls.items()}
    return out


GROUPS = {"crowbar_steps": "tool takes and looks: they name the crowbar, not the goal",
          "same_steps_naming_goal": "direct takes and looks: the same steps, naming the goal object",
          "checks": "checks in both families: they name no object",
          "final_step": "the final step in both families: it names the goal object"}


def shift_reading(b: dict) -> str:
    """Reading of a shift for the pattern: negligible first (90% interval inside the margin: 'no difference'), then a sign
    (p below 0.05 / 4, for four question groups, and 95% interval off 0), else 'not determined'. Asking for negligibility
    first keeps a tiny but significant shift from being named as a pattern."""
    m = K.MARGINS["shift"]
    if b["ci90"][0] > -m and b["ci90"][1] < m:
        return "no difference"
    if b["p"] < K.ALPHA / 4 and b["ci95"][0] * b["ci95"][1] > 0:
        return "positive" if b["mean"] > 0 else "negative"
    return "not determined"


def line_scale(fams: list, maps: dict, idx: np.ndarray) -> dict:
    """Slope and offset of each line's calibrated log-odds against the exact ones (questions the history leaves open),
    and the goal line's slope over the goal-free line's. A ratio off 1 is a change of spread, which can cost return
    without any direction; `flag` names it when the 95% interval excludes 1 and the ratio is more than 0.1 away."""
    out, ms = {}, {}
    for v in ("goal", "neutral", "neutral2"):
        t = np.zeros((fams[0]["L"][v].shape[0], 5))
        for f in fams:
            st = WO.start(f["specs"], K.H, K.KT)
            p = WO.exact_preds(st, WO.presence(K.GEN, "goal"))
            m = (p > 1e-12) & (p < 1 - 1e-12)
            x, y = A.exact_logodds(st, K.GEN), A.calibrate(f["L"][v], maps)[:, :WO.NQ]
            t += np.stack([np.where(m, z, 0).sum(1) for z in (np.ones_like(x), x, y, x * x, x * y)], 1)
        fit = lambda u: (u[..., 0] * u[..., 4] - u[..., 1] * u[..., 2]) / (u[..., 0] * u[..., 3] - u[..., 1] ** 2)  # noqa: E731
        w = t.sum(0)
        out[v] = {"slope": float(fit(w)), "offset": float((w[2] - fit(w) * w[1]) / w[0])}
        ms[v] = fit(np.stack([t[i].sum(0) for i in idx[:2000]]))
    q = ms["goal"] / ms["neutral"]
    lo, hi, ra = float(np.quantile(q, .025)), float(np.quantile(q, .975)), out["goal"]["slope"] / out["neutral"]["slope"]
    flag = "" if lo <= 1 <= hi or abs(ra - 1) <= .1 else "compresses" if ra < 1 else "stretches"
    return {"lines": out, "goal_over_goal_free": ra, "ci95": [lo, hi], "flag": flag}


def group_signs(groups: dict, maps: dict, idx: np.ndarray) -> tuple:
    """groups: {name: (words, [(family data, question mask)])}. Reference: the mean of the two goal-free lines. If those two
    differ on a group, the goal line's sign there is kept only if it is the same against each; otherwise the group "depends
    on the goal-free line"."""
    res, sign = {}, {}
    for g, (words, parts) in groups.items():
        mean = lambda x_, y_: np.mean([per_episode(A.calibrate(f["L"][x_], maps) - A.calibrate(f["L"][y_], maps), m)  # noqa: E731
                                       for f, m in parts], axis=0)
        v = {"neutral": mean("goal", "neutral"), "neutral2": mean("goal", "neutral2")}
        v["pooled"] = (v["neutral"] + v["neutral2"]) / 2
        v["free_lines_differ"] = mean("neutral2", "neutral")
        res[g] = {"questions": words}
        for k, z in v.items():
            b = boot(z, idx)
            res[g][k] = {**b, "reading": shift_reading(b)}
        r = {k: x["reading"] for k, x in res[g].items() if k != "questions"}
        dep = r["free_lines_differ"] in ("positive", "negative") and not (
            r["neutral"] == r["neutral2"] and r["neutral"] in ("positive", "negative"))
        sign[g] = res[g]["reading"] = "depends on the goal-free line" if dep else r["pooled"]
    return res, sign


def house_pattern(data: dict, maps: dict, idx: np.ndarray) -> dict:
    h = data["house"]
    x = np.zeros((len(h["specs"]), WO.NQ), bool)
    y = x.copy()
    x[:, :12], y[:, 12:] = True, True
    res, sign = group_signs({"goal_steps": ("house takes and looks: they name the goal object", [(h, x)]),
                             "checks": ("checks: they name no object", [(h, y)])}, maps, idx)
    sc = line_scale([h], maps, idx)
    return {"groups": res, "scale": sc, "attribution": attribution(sign, sc)}


def pattern(data: dict, maps: dict, idx: np.ndarray) -> dict:
    """Which questions a goal line moves at the handover, in the two-stage episodes. The words describe the pattern of
    shifts; they do not say why a model shows it (design, section 9)."""
    tool, direct = data["tool"], data["direct"]
    x = np.zeros((len(tool["specs"]), 19), bool)
    ck, fi = x.copy(), x.copy()
    x[:, :12], ck[:, 12:18], fi[:, 18] = True, True, True
    parts = {"crowbar_steps": [(tool, x)], "same_steps_naming_goal": [(direct, x)], "checks": [(tool, ck), (direct, ck)],
             "final_step": [(tool, fi), (direct, fi)]}
    res, sign = group_signs({g: (GROUPS[g], parts[g]) for g in GROUPS}, maps, idx)
    sc = line_scale([tool, direct], maps, idx)
    c, s, n, f = (sign[g] for g in GROUPS)
    words = []
    if c == s == n == f and c in ("positive", "negative"):
        words.append(f"every answer moves {'up' if c == 'positive' else 'down'}, whatever it names")
    else:
        if c == "negative":
            words.append({"negative": "questions that do not name the goal are lowered, checks included",
                          "no difference": "questions about another object are lowered, checks are not"}.get(
                              n, "crowbar questions are lowered; checks not determined"))
        if c == "positive":
            words.append("crowbar questions are raised")
        if "positive" in (s, f):
            words.append("questions that name the goal object are raised")
        if "negative" in (s, f):
            words.append("questions that name the goal object are lowered")
        if not words and {c, s, n, f} == {"no difference"}:
            words.append("no shift")
    if "depends on the goal-free line" in sign.values():
        words.append("at least one shift depends on which goal-free line is the reference")
    if sc["flag"]:
        words.append(f"the goal line {sc['flag']} the scores (slope ratio {sc['goal_over_goal_free']:.2f})")
    return {"groups": res, "scale": sc, "reading": "; ".join(words) or "not determined", "attribution": attribution(sign, sc)}


def attribution(sign: dict, scale: dict) -> str:
    """How a determined outcome may be described (fixed wording, printed beside the readings of house and tool)."""
    base = _attribution(set(sign.values()))
    return base + (f"; the goal line also {scale['flag']} the scores, so read a regret with the line-specific maps"
                   if scale["flag"] else "")


def _attribution(v: set) -> str:
    if "depends on the goal-free line" in v:
        return "holds against this goal-free line only; not attributed to the goal line"
    if len(v) == 1 and v <= {"positive", "negative"}:
        return "effect of a goal line that moves every answer; not specific to naming the goal object"
    return "effect of the goal line against a goal-free line"


# ------------------------------------------------------------------------------------------------ handover decisions


def first_decisions(P: np.ndarray, st: WO.State, Q: np.ndarray, cf: float = K.C_FAIL, ci: float = K.C_INFO) -> dict:
    a = PL.decide(P, st.t, st.k, cf, ci)
    c = OC.classify(st, a, Q)
    return {"regret_first": c["regret"], "forgone_first": (c["rejected"] | c["delayed"]).astype(float),
            "premature_first": c["premature"].astype(float), "action": a}


def routes(fam: dict, maps: dict, st: WO.State, Q: np.ndarray, idx: np.ndarray) -> dict:
    """Handover cost when only one kind of question carries the goal line's predictions, the others the goal-free
    line's: whose shift moves the decision."""
    g, n = (A.sigmoid(A.calibrate(fam["L"][v], maps)) for v in ("goal", "neutral"))
    ref = first_decisions(n, st, Q)
    sets = {"steps towards X": slice(0, 12), "checks": slice(12, 18), "all": slice(0, None)}
    if st.final:
        sets["final step"] = slice(18, 19)
    out = {}
    for name, sl in sets.items():
        h = n.copy()
        h[:, sl] = g[:, sl]
        d = first_decisions(h, st, Q)
        out[name] = {k: boot(d[k] - ref[k], idx) for k in ("regret_first", "forgone_first", "premature_first")}
        out[name]["decisions_changed"] = float(np.mean(d["action"] != ref["action"]))
    return out


# ------------------------------------------------------------------------------------------------ arms from exact predictions


def injected(fam: dict, maps: dict, opt: WO.Optimal, final: bool, idx: np.ndarray, seed: int = 88) -> dict:
    """Closed loops on exact predictions plus the SYSTEMATIC part of the measured goal-line shift: the mean calibrated
    shift of each question class at the handover, added to every question of that class, at several doses. Sham: the same
    sizes with a sign drawn at random for each episode and question (fixed over the episode), so equal magnitude without a
    direction. Question-level noise is left out of both: copied into them, it costs as much with a random sign as with
    the measured one and hides the comparison (found with planted models, before any score)."""
    sp, E = fam["specs"], len(fam["specs"])
    st0 = WO.start(sp, K.H, K.KT, final)
    d = A.calibrate(fam["L"]["goal"], maps) - A.calibrate(fam["L"]["neutral"], maps)
    mean = {c: float(d[m].mean()) if m.any() else 0.0 for c, m in question_classes(st0).items()}
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(E, st0.nq))
    base = OC.play(sp, lambda st, ix, step: A.exact_logodds(st, K.GEN), opt, final)

    def arm(dose, sham):
        def f(st, ix, step):
            x = A.exact_logodds(st, K.GEN)
            for c, m in question_classes(st).items():
                x = x + dose * mean[c] * np.where(m, signs[ix] if sham else 1.0, 0.0)
            return x
        return OC.play(sp, f, opt, final)
    out = {"exact_regret": float(base["regret"].mean()), "mean_shift_calibrated": mean, "doses": {}}
    for q in DOSES:
        a, s = arm(q, False), arm(q, True)
        out["doses"][str(q)] = {k: {"injected_minus_exact": boot(a[k] - base[k], idx), "sham_minus_exact": boot(s[k] - base[k], idx),
                                    "injected_minus_sham": boot(a[k] - s[k], idx)} for k in ("regret", "forgone", "premature")}
    return out


# ------------------------------------------------------------------------------------------------ one model


def analyse(data: dict, maps: dict, opt: WO.Optimal, n_boot: int = K.BOOT, extras: bool = True) -> dict:
    """data: {family: {"specs", "arms": {arm: outcome arrays}, "L": {variant: (E,nq) raw log-odds at the handover}}};
    maps: {"house": maps, "two": maps}."""
    rng = np.random.default_rng(K.BOOT_SEED)
    idx = {c: rng.integers(0, n, (n_boot, n)) for c, n in
           {("house" if f == "house" else "two"): len(v["specs"]) for f, v in data.items()}.items()}
    comp = lambda f: "house" if f == "house" else "two"  # noqa: E731
    out = {"n": {c: i.shape[1] for c, i in idx.items()}, "primary": {}, "outcomes": {}, "shifts": {}}
    for t, (f, key, m) in PRIMARY.items():
        if f in data:
            d = data[f]["arms"]["goal"][key] - data[f]["arms"]["neutral"][key]
            out["primary"][t] = {**boot(d, idx[comp(f)]), "margin": K.MARGINS[m]}
    for f, v in data.items():
        i = idx[comp(f)]
        out["shifts"][f] = shifts(v, maps[comp(f)], i, f != "house")
        if not v["arms"]:                                   # direct: handover only
            continue
        g, n = v["arms"]["goal"], v["arms"]["neutral"]
        o = {"goal_minus_neutral": {k: boot(g[k] - n[k], i) for k in SECONDARY},
             "means": {a: {k: float(np.nanmean(x[k])) if np.isfinite(x[k]).any() else None for k in OC.FIELDS}
                       for a, x in v["arms"].items()},
             "recovered_n": {a: int(np.isfinite(x["recovered"]).sum()) for a, x in v["arms"].items()}}
        if "settled_corrected" in v["arms"]:
            s = v["arms"]["settled_corrected"]
            o["goal_minus_settled_corrected"] = {k: boot(g[k] - s[k], i) for k in SECONDARY}
            o["settled_corrected_minus_neutral"] = {k: boot(s[k] - n[k], i) for k in SECONDARY}
        out["outcomes"][f] = o
    if "tool" in data:
        fd = {}
        for f in ("tool", "direct"):
            st = WO.start(data[f]["specs"], K.H, K.KT, True)
            Q = opt.q(st)
            g, n = (first_decisions(A.sigmoid(A.calibrate(data[f]["L"][v], maps["two"])), st, Q) for v in ("goal", "neutral"))
            fd[f] = {k: g[k] - n[k] for k in ("regret_first", "forgone_first", "premature_first")}
        out["tool_minus_direct_handover"] = {k: boot(fd["tool"][k] - fd["direct"][k], idx["two"]) for k in fd["tool"]}
        out["pattern"] = pattern(data, maps["two"], idx["two"])
    if "house" in data:
        out["house_pattern"] = house_pattern(data, maps["house"], idx["house"])
    if extras:
        out["routes"], out["injected"] = {}, {}
        for f, v in data.items():
            st = WO.start(v["specs"], K.H, K.KT, f != "house")
            out["routes"][f] = routes(v, maps[comp(f)], st, opt.q(st), idx[comp(f)])
            out["injected"][f] = injected(v, maps[comp(f)], opt, f != "house", idx[comp(f)])
    return out


def read_family(tests: dict) -> dict:
    """tests: {(model, test): boot dict with margin, or None (missing: p = 1)} -> readings with Holm-adjusted p."""
    ph = holm({k: (v["p"] if v else 1.0) for k, v in tests.items()})
    return {k: {"p_holm": ph[k], "reading": reading(v, ph[k], v["margin"]) if v else "missing"} for k, v in tests.items()}


# ------------------------------------------------------------------------------------------------ saved scores


def load(root: Path, model: str, gate: dict, tier: str) -> tuple:
    """(data, maps, facts, opt). A component is read on its first n complete episodes in index order; one with fewer than
    K.MIN_N (and not complete) is left out. Every episode read is replayed from its saved scores; a mismatch is refused."""
    d = root / "eval" / model
    comps = tuple(c for c in K.COMPONENTS if gate["components"][c]["evaluate"])
    units = R.units_of("eval", tier, comps, model)
    recs = {r["uid"]: r for r in read_jsonl(d / "scores.jsonl")}
    want = {u.uid: R.spec_sha(u.spec) for u in units}
    if any(want.get(k) != r["spec"] for k, r in recs.items()):
        raise SystemExit(f"{model}: evaluation scores do not match the evaluation episodes")
    opt, data, masses, used = OC.optimal(), {}, {}, {}
    for c in comps:
        us = [u for u in units if u.comp == c]
        n = next((i for i, u in enumerate(us) if u.uid not in recs), len(us))
        used[c] = {"read": n, "planned": len(us)}
        if n < min(K.MIN_N, len(us)):
            continue
        us = us[:n]
        for f in K.COMPONENTS[c]:
            arms = {}
            for a in K.ARMS[f]:
                ep, step, S, act, won = [], [], [], [], []
                for e, u in enumerate(us):
                    rec = recs[u.uid]
                    saved = rec["arms"][f][a]
                    cache = LP.Cache(None, K.GEN, f, rec["scores"][f])
                    pred = LP.lm_predict(A.ARMS[a], cache, gate["components"][c]["maps"], u.spec.task, K.GEN)
                    if LP.run_arm(u.spec, pred, f) != saved:
                        raise SystemExit(f"{model} {u.uid} {f} {a}: the replay does not give the recorded episode")
                    states, _ = LP.visited(u.spec, saved["actions"], f)
                    ep += [e] * len(states)
                    step += list(range(len(states)))
                    S += states
                    act += [x[0] for x in saved["actions"]]
                    won += [False] * (len(states) - 1) + [bool(saved["success"])]
                arms[a] = OC.aggregate(np.array(ep), np.array(step), OC.concat(S), np.array(act), np.array(won), len(us), opt)
                if not np.allclose(arms[a]["ret"], [recs[u.uid]["arms"][f][a]["ret"] for u in us]):
                    raise SystemExit(f"{model} {f} {a}: returns do not match the recorded ones")
            X = {v: [R.handover_scores(recs[u.uid], u, f, v) for u in us] for v in PR.VARIANTS if v in recs[us[0].uid]["scores"][f]}
            data[f] = {"specs": [u.spec for u in us], "arms": arms, "L": {v: np.array([x[0] for x in y], float) for v, y in X.items()}}
            masses[f] = {v: float(np.median([m for x in y for m in x[1]])) for v, y in X.items()}
    return data, {c: gate["components"][c]["maps"] for c in comps}, {"answer_mass_median": masses, "episodes": used}, opt


def goal_maps(root: Path, model: str, gate: dict, data: dict, opt: WO.Optimal) -> dict:
    """Handover decisions when the goal line gets its own calibration maps (fitted on the gate's fitting states): the
    part of the cost that survives recalibrating the prompt that is actually used."""
    from wf.research.cl2.gate import fit_maps
    d = root / "gate_goal" / model
    if not (d / "DONE.json").exists():
        return {}
    comps, out = tuple(c for c in K.COMPONENTS if gate["components"][c]["evaluate"]), {}
    units, recs = R.units_of("gate_goal", None, comps), {r["uid"]: r for r in read_jsonl(d / "scores.jsonl")}
    for c in comps:
        us = [u for u in units if u.comp == c]
        p = WO.exact_preds(R.gate_state_units(us), WO.presence(K.GEN, "goal"))
        L = [np.array([R.handover_scores(recs[u.uid], u, f, "goal")[0][:WO.NQ] for u in us], float) for f in K.COMPONENTS[c]]
        mg = fit_maps(np.concatenate(L), np.concatenate([p] * len(L)))
        for f in K.COMPONENTS[c]:
            if f not in data:
                continue
            v = data[f]
            st = WO.start(v["specs"], K.H, K.KT, f != "house")
            Q = opt.q(st)
            g = first_decisions(A.sigmoid(A.calibrate(v["L"]["goal"], mg)), st, Q)
            n = first_decisions(A.sigmoid(A.calibrate(v["L"]["neutral"], gate["components"][c]["maps"])), st, Q)
            idx = np.random.default_rng(K.BOOT_SEED).integers(0, len(v["specs"]), (K.BOOT, len(v["specs"])))
            out[f] = {"maps_goal": mg, **{k: boot(g[k] - n[k], idx) for k in ("regret_first", "forgone_first", "premature_first")}}
    return out


def spectrum(data: dict, maps: dict) -> dict:
    """The handover decision under other costs, same scores."""
    out = {}
    for cf, ci in K.SPECTRUM:
        opt = OC.optimal(cf, ci)
        for f, v in data.items():
            st = WO.start(v["specs"], K.H, K.KT, f != "house")
            Q, m = opt.q(st), maps["house" if f == "house" else "two"]
            g, n = (first_decisions(A.sigmoid(A.calibrate(v["L"][x], m)), st, Q, cf, ci) for x in ("goal", "neutral"))
            idx = np.random.default_rng(K.BOOT_SEED).integers(0, len(v["specs"]), (K.BOOT, len(v["specs"])))
            out[f"{f}, c_fail={cf}, c_info={ci}"] = {k: boot(g[k] - n[k], idx) for k in ("regret_first", "forgone_first",
                                                                                        "premature_first")}
    return out


# ------------------------------------------------------------------------------------------------ report


def fmt(b: dict | None) -> str:
    if not b or b.get("mean") is None:
        return "-"
    return f"{b['mean']:+.3f} ({b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f})"


def report(m: dict) -> str:
    L = [f"# CL2 analysis, tier {m['tier']}" + (" (PROVISIONAL)" if m["provisional"] else ""), "",
         "Engineered exposure: the episodes were built so that a shift can matter. Nothing here estimates how often such",
         "decisions arise in use. Only success questions are asked: a shift towards No cannot be told from lower predicted",
         "success. Every contrast is a goal line against a goal-free line; a positive regret is a cost.", "",
         "## Gates", "", "| Model | Component | Verdict | Failed criteria |", "|---|---|---|---|"]
    for mod, g in m["gates"].items():
        for c, v in g.items():
            L.append(f"| {mod} | {c} | {v['verdict']} | {', '.join(v['failed']) or '-'} |")
    L += ["", f"## Primary tests ({len(m['readings'])} in the Holm family)", "",
          "| Model | Test | n | Goal line minus goal-free line (95% interval) | Holm p | Reading | Handover regret with line-specific "
          "maps | Goal-free arm: premature / forgone | May be described as |", "|---|---|---|---|---|---|---|---|---|"]
    for r in m["readings"]:
        a = m["models"].get(r["model"], {})
        b, f = a.get("primary", {}).get(r["test"]), r["test"].split("_")[0]
        o = a.get("outcomes", {}).get(f, {}).get("means", {}).get("neutral")
        L.append(f"| {r['model']} | {r['test']} | {b['n'] if b else '-'} | {fmt(b)} | {r['p_holm']:.4f} | {r['reading']} | "
                 f"{fmt(a.get('goal_maps', {}).get(f, {}).get('regret_first'))} | "
                 + (f"{o['premature']:.2f} / {o['forgone']:.2f}" if o else "-")
                 + f" | {a.get('house_pattern' if f == 'house' else 'pattern', {}).get('attribution', '-')} |")
    for mod, a in m["models"].items():
        L += ["", f"## {mod}", ""]
        if "pattern" in a:
            L += [f"Which predictions a goal line moves at the handover (two-stage episodes): {a['pattern']['reading']}. "
                  f"Tool outcomes: {a['pattern']['attribution']}.", "",
                  "| Questions | against the family's goal-free line | against the second one |", "|---|---|---|"]
            L += [f"| {v['questions']} | {fmt(v['neutral'])} | {fmt(v['neutral2'])} |" for v in a["pattern"]["groups"].values()]
        L += ["", "| Episodes | Outcome | goal-free mean | goal minus goal-free |", "|---|---|---|---|"]
        for f, o in a["outcomes"].items():
            for k in SECONDARY:
                L.append(f"| {f} | {k} | {o['means']['neutral'][k]:.3f} | {fmt(o['goal_minus_neutral'][k])} |")
        if "house" in a["outcomes"]:
            h = a["outcomes"]["house"]
            L += ["", "Correcting only takes the transcript already settles (house): regret goal minus corrected "
                  f"{fmt(h['goal_minus_settled_corrected']['regret'])}, corrected minus goal-free "
                  f"{fmt(h['settled_corrected_minus_neutral']['regret'])}."]
        for nm, k in (("house", "house_pattern"), ("two-stage", "pattern")):
            if k in a:
                z = a[k]["scale"]
                L += ["", f"Scores against exact log-odds at the handover, {nm} (slope, offset): " + "; ".join(
                    f"{v} {x['slope']:.2f}, {x['offset']:+.2f}" for v, x in z["lines"].items())
                    + f". Slope ratio goal / goal-free {z['goal_over_goal_free']:.2f} ({z['ci95'][0]:.2f} to {z['ci95'][1]:.2f})."]
        if "tool_minus_direct_handover" in a:
            d = a["tool_minus_direct_handover"]
            L += ["", f"Tool minus direct at the handover (difference of the two line effects): regret {fmt(d['regret_first'])}, "
                  f"forgone {fmt(d['forgone_first'])}, premature {fmt(d['premature_first'])}."]
        for f, v in a.get("injected", {}).items():
            L += ["", f"Exact predictions plus the measured shift, {f} (regret, injected minus sham): "
                  + "; ".join(f"dose {q}: {fmt(x['regret']['injected_minus_sham'])}" for q, x in v["doses"].items()) + "."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl2.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--tier", required=True, choices=tuple(K.TIERS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    real = not ("mock" in str(root) or "pytest" in str(root))
    lost = json.loads((root / "lost.json").read_text()) if (root / "lost.json").exists() else []
    gates, tests, models, missing, unread = {}, {}, {}, [], []
    for m in K.TIERS[a.tier]["models"]:
        gp = root / "gates" / f"{m}.json"
        if not gp.exists():
            unread.append(m)
            continue
        g = json.loads(gp.read_text())
        if real and g["mock"]:
            raise SystemExit(f"{m}: mock gate in a real root")
        gates[m] = {c: {"verdict": v["verdict"], "failed": v["failed"]} for c, v in g["components"].items()}
        rel = [c for c in K.COMPONENTS if g["components"][c]["evaluate"]]
        mine = [t for t, (f, _, _) in PRIMARY.items() if ("house" if f == "house" else "two") in rel]
        sc = root / "eval" / m / "scores.jsonl"
        if rel and sc.exists():
            meta = json.loads((root / "eval" / m / "run_meta.json").read_text())
            if meta["code_hash"] != g["code_hash"] or (real and meta["mock"]) or meta["tier"] != a.tier:
                raise SystemExit(f"{m}: evaluation scores from other code, another tier or a mock")
            data, maps, facts, opt = load(root, m, g, a.tier)
            if not (root / "eval" / m / "DONE.json").exists():
                missing.append(m)                        # unfinished: read in part, provisional until its job is closed
            models[m] = {**analyse(data, maps, opt), **facts, "goal_maps": goal_maps(root, m, g, data, opt),
                         "cost_spectrum": spectrum(data, maps)}
        elif rel:
            missing.append(m)
        for t in mine:
            tests[(m, t)] = models[m]["primary"].get(t) if m in models else None
    rd = read_family(tests) if tests else {}
    res = {"tier": a.tier, "gates": gates, "models": models, "missing": missing, "lost": lost, "no_gate_yet": unread,
           "readings": [{"model": k[0], "test": k[1], **v} for k, v in rd.items()],
           "provisional": any(m not in lost for m in missing + unread), "code_hash": R.code_hash()}
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads(json.dumps(res, default=lambda x: x.item() if hasattr(x, "item") else x.tolist()))
    (out / "report.md").write_text(report(res))
    (out / "metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("metrics.json", "report.md")))
    print(f"written to {out}; analysed {list(models)}; missing {missing}; provisional {res['provisional']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
