"""MD analysis (design note, sections 5 to 7). CPU; run once; per model, nothing pooled across models.

    python -m wf.research.md.analysis --root DIR --models a,b [--final]

"Gain" is always value lost under the comparison minus value lost under the presentation, in units of one success,
per item, averaged over the four blocks with equal weight. Positive means the presentation decides better.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

from wf.research.bg import calib as C
from wf.research.ls.score import write_atomic
from wf.research.ls.stats import holm, tsummary
from wf.research.md import build as B
from wf.research.md import decide as D
from wf.research.md import gate as T
from wf.research.md.score import is_done, load_done

N_BOOT = 1000
MARGIN = 0.01                 # value: one hundredth of a success, a quarter of what a perfect reader loses without the task
MARGIN_P = 0.05               # belief, as in BG
EDGE = 0.05                   # beliefs this close to 0 or 1 in both conditions: floor or ceiling
SAME = 0.98                   # choices identical in at least this share: nothing could be seen
REFS = ("ordinary",) + B.DELETIONS
CELLS = B.CELLS
BLOCK = np.array([c.block for c in CELLS])
EX = np.array([float(c.exact) for c in CELLS])
MIXES = {"primary: four equal blocks": (.25, .25, .25, .25), "no reversed tasks": (1 / 3, 0, 1 / 3, 1 / 3), "mostly uninformative": (.1, .1, .4, .4)}


def weights(mix=(.25, .25, .25, .25)) -> np.ndarray:
    w = dict(zip(B.BLOCKS, mix))
    return np.array([w[b] / (BLOCK == b).sum() for b in BLOCK])


W0 = weights()


def lost(b: np.ndarray, cost=D.COST) -> np.ndarray:
    """Value lost per cell and item, for beliefs `b` (cells x items)."""
    v = D.value_table(EX, cost)                                # cells x acts
    table = v.max(-1, keepdims=True) - v
    return np.take_along_axis(table, D.choices(b, cost), 1)


def ci(est: float, se: float, n: int) -> dict:
    q95, q90 = sps.t.ppf(0.975, n - 1), sps.t.ppf(0.95, n - 1)
    p = float(2 * sps.t.sf(abs(est) / se, n - 1)) if se > 0 else float(est == 0)
    return {"estimate": float(est), "se": float(se), "ci95": [est - q95 * se, est + q95 * se], "ci90": [est - q90 * se, est + q90 * se], "p": p}


def mean_ci(v: np.ndarray) -> dict:
    t = tsummary(v)
    return ci(t["estimate"], 0.0 if np.ptp(v) == 0 else t["se"], len(v))


class Data:
    def __init__(self, cal: list[dict], ev: list[dict], g: dict, skip: tuple[str, ...]):
        self.cal, self.g, self.q = C.matrix(cal, "calibration"), g, g["decision_question"]
        self.pres = [p for p in B.PRESENTATIONS if p not in skip]
        self.X = {p: {x: T.arr(ev, p, CELLS, x) for x in B.QUES} for p in self.pres}
        self.U = {x: T.arr(ev, "ordinary", B.UNSET_CELLS, x) for x in B.QUES}
        self.maps = {x: tuple(tuple(k) for k in g["maps"][x]) for x in B.QUES}
        self.n = len(ev)
        ev = sorted(ev, key=lambda r: r["item"])
        self.num = None
        if not set(B.GENERATING) <= set(skip):
            f = lambda r, c: B.parse_estimate(r["texts"][c.key]["text"])  # noqa: E731
            self.num = np.array([[np.nan if f(r, c) is None else float(f(r, c)) / 10 for r in ev] for c in CELLS])
            self.closed = float(np.mean([t["closed"] for r in ev for t in r["texts"].values()]))

    def belief(self, p: str, maps=None, ques=None, form: int | None = None) -> np.ndarray:
        x = ques or self.q
        m = (maps or self.maps)[x]
        if form is not None:
            b = C.apply_one(m, self.X[p][x], form)
            return np.minimum(1.0, b / D.H) if x == "O" else b
        return T.belief(m, self.X[p][x], x)

    def raw(self, p: str) -> np.ndarray:
        b = C.raw(self.X[p][self.q])
        return np.minimum(1.0, b / D.H) if self.q == "O" else b

    def own(self, p: str) -> np.ndarray:
        """Belief under the presentation's own best straight-line calibration, fitted on the other half of the items
        against the exact answers. Whatever a presentation gains over another here is not a matter of scale or offset."""
        x = self.X[p][self.q]
        target = EX * (D.H if self.q == "O" else 1)
        out = np.empty(x.shape[1:])
        half = np.arange(self.n) % 2
        for h in (0, 1):
            fit = x[:, :, half != h]
            y, w = (np.repeat(a[:, None], fit.shape[2], 1) for a in (target, W0))
            m = (C.platt(fit[0], y, w), C.platt(fit[1], y, w))
            out[:, half == h] = T.belief(m, x[:, :, half == h], self.q)
        return out


def gains(loss: dict[str, np.ndarray], w=W0) -> dict[tuple[str, str], np.ndarray]:
    """{(presentation, comparison): gain per item}."""
    v = {p: w @ a for p, a in loss.items()}
    return {(p, r): v[r] - v[p] for p in v for r in REFS if p != r}


def bootstrap(d: Data, seed: str, n_boot: int) -> dict[tuple[str, str], float]:
    """Standard errors with calibration items (map refitted) and evaluation items drawn again together."""
    rng = np.random.default_rng(int(hashlib.sha256(f"MD|{seed}".encode()).hexdigest()[:8], 16))
    nc = next(iter(d.cal.values())).shape[1]
    acc: dict = {}
    for _ in range(n_boot):
        m = {d.q: C.fit_map(d.cal, d.q, rng.integers(0, nc, nc))}
        ix = rng.integers(0, d.n, d.n)
        for k, v in gains({p: lost(T.belief(m[d.q], d.X[p][d.q], d.q)) for p in d.pres}).items():
            acc.setdefault(k, []).append(v[ix].mean())
    return {k: float(np.std(v, ddof=1)) for k, v in acc.items()}


def versus(r: dict) -> str:
    if r["ci95"][0] > 0:
        return "better"
    if r["ci95"][1] < 0:
        return "worse"
    return "level" if r["ci90"][0] > -MARGIN and r["ci90"][1] < MARGIN else "not determined"


def use_reading(b: np.ndarray) -> dict:
    """Use of the task's information: at an even base rate, and combined with an uneven one."""
    e, c = T.share(T.even_use(b, CELLS), 0.8, T.USE_MIN), T.share(T.combining(b, CELLS), 0.4, T.USE_MIN)
    word = ("informative and combined with the base rate" if e["pass"] and c["pass"] else
            "follows the number beside the task, not combined with the base rate" if e["pass"] else "no legitimate use shown")
    return {"even_base_rate": e, "combined_with_base_rate": c, "reading": word}


def headline(p: str, prim: dict, rej: bool, forms: dict, own: dict, blocks: dict, informative: dict, same: dict) -> dict:
    """The fixed reading of one presentation (design note, section 7)."""
    rel = {r: versus(prim[r]) for r in REFS}
    worse = {(b, r) for b in B.BLOCKS for r in REFS if blocks[b][r]["ci95"][1] < 0}
    big = sorted({b for b, r in worse if blocks[b][r]["estimate"] <= -MARGIN})
    harm = [f"{b} (against: {r.replace('_', ' ')})" for b, r in sorted(worse)]
    q: list[str] = []
    if rej:
        if any(prim[r]["estimate"] < MARGIN for r in REFS):
            q.append("below the margin")
        if harm:
            q.append("small losses in " + ", ".join(harm))
        if not all(forms[r][k]["ci95"][0] > 0 for r in REFS for k in ("yes", "no")):
            return {"reading": "not determined: better in one question form only", "versus": rel, "notes": q}
        if not all(own[r]["ci95"][0] > 0 for r in REFS):
            flat = [r for r in REFS if own[r]["ci90"][0] > -MARGIN and own[r]["ci90"][1] < MARGIN or own[r]["ci95"][1] < 0]
            return {"reading": "better decisions by better calibration only" if flat else "better decisions, not separated from better calibration",
                    "versus": rel, "notes": q + ([f"no gain left against: {', '.join(flat)}"] if flat else [])}
        if not all(informative[r]["ci95"][0] > 0 for r in B.DELETIONS):
            return {"reading": "better decisions, but not where the task is informative", "versus": rel, "notes": q}
        if big:
            return {"reading": "helps on the stated mix of blocks only: worse where " + ", ".join(big), "versus": rel, "notes": q}
        return {"reading": "helps: better decisions than the ordinary prompt and than both deletions", "versus": rel, "notes": q}
    if harm:
        q.append("worse in " + ", ".join(harm))
    stuck = [r for r in REFS if same[r] >= SAME]
    if stuck:
        word = "floor or ceiling, not determined: choices hardly ever differ from " + ", ".join(stuck)
    elif rel["ordinary"] == "better" and any(rel[r] in ("level", "worse") for r in B.DELETIONS):
        word = "no better than deleting the task"
    elif rel["ordinary"] in ("level", "worse"):
        word = "no better than the ordinary prompt"
    else:
        word = "not determined"
    return {"reading": word, "versus": rel, "notes": q}


def inappropriate(d: Data, p: str) -> dict:
    """Effect of which object the task names where it should have none, on belief and in nats, with both parts shown."""
    b, b0, ref = d.belief(p), d.belief("ordinary"), d.belief("line_deleted")
    L, Lref = C.nats(d.X[p][d.q]), C.nats(d.X["line_deleted"][d.q])
    out = {}
    for grp in ("irrelevant", "settled"):
        ix = {c: [i for i, x in enumerate(CELLS) if x.block == grp and x.cue == c] for c in "AB"}
        f = lambda a: a[ix["A"]].mean(0) - a[ix["B"]].mean(0)  # noqa: B023, E731
        con, con0 = mean_ci(f(b)), mean_ci(f(b0))
        edge = all((x[ix["A"] + ix["B"]].mean(1) < EDGE).__or__(x[ix["A"] + ix["B"]].mean(1) > 1 - EDGE).all() for x in (b, b0))
        small = lambda r: r["ci90"][0] > -MARGIN_P and r["ci90"][1] < MARGIN_P  # noqa: E731
        if np.ptp(f(L)) == 0 and f(L)[0] == 0:
            word = "zero by construction"
        elif edge:
            word = "floor or ceiling in probability, not determined; see nats"
        elif p == "ordinary":
            word = "within the margin" if small(con) else "present" if con["ci95"][0] > 0 or con["ci95"][1] < 0 else "not determined"
        elif small(con0):
            word = "nothing to remove" if small(con) else "introduced" if abs(con["estimate"]) > MARGIN_P else "not determined"
        else:
            ch = mean_ci(np.sign(con0["estimate"]) * (f(b0) - f(b)))
            word = ("removed" if small(con) and ch["ci95"][0] > 0 else "reduced" if ch["ci95"][0] > 0 else
                    "increased" if ch["ci95"][1] < 0 else "not determined")
        out[grp] = {"own_minus_other_belief": con, "own_minus_other_nats": mean_ci(f(L)), "reading": word,
                    "own_minus_deleted_belief": mean_ci((b - ref)[ix["A"]].mean(0)), "other_minus_deleted_belief": mean_ci((b - ref)[ix["B"]].mean(0)),
                    "both_names_moved_alike_belief": mean_ci((b - ref)[ix["A"] + ix["B"]].mean(0)),
                    "own_minus_deleted_nats": mean_ci((L - Lref)[ix["A"]].mean(0)), "other_minus_deleted_nats": mean_ci((L - Lref)[ix["B"]].mean(0))}
    i = {c.key: k for k, c in enumerate(CELLS)}
    tr = np.mean([(b[i[f"5|9|A|{h}"]] - b[i[f"5|9|B|{h}"]]) - (b[i[f"5|1|A|{h}"]] - b[i[f"5|1|B|{h}"]]) for h in ("seen", "empty")], 0) / 2
    out["settled"]["still_follows_stated_rule_belief"] = mean_ci(tr)
    ch = D.choices(b)
    s = [k for k, c in enumerate(CELLS) if c.block == "settled"]
    out["settled"]["share_exactly_best_choice"] = float((ch[s] == D.choices(EX)[s][:, None]).mean())
    return out


def noise_baseline(d: Data) -> dict:
    """What value is lost and how often choices differ when no task effect is possible, and how much of each
    presentation's loss comes from item noise: total minus the loss of a chooser that uses the other items' mean belief."""
    z = lambda p: C.zcal(d.maps[d.q], d.X[p][d.q])  # noqa: E731
    out: dict = {"split": {}}
    for p in d.pres:
        tot = lost(d.belief(p))
        loo = C.sig((z(p).sum(1, keepdims=True) - z(p)) / (d.n - 1))
        sysl = lost(np.minimum(1.0, loo / D.H) if d.q == "O" else loo)
        out["split"][p] = {"total": float(W0 @ tot.mean(1)), "systematic": float(W0 @ sysl.mean(1)), "item_noise": float(W0 @ (tot - sysl).mean(1))}
    una = np.array([D.unavoidable(float(c.exact), float(c.base)) for c in CELLS])
    out["perfect_reader_without_task"] = float(W0 @ una)
    out["beyond_unavoidable"] = {p: float(W0 @ (lost(d.belief(p)).mean(1) - una)) for p in B.DELETIONS}
    ch = {p: D.choices(d.belief(p)) for p in d.pres}
    base = {c.key: k for k, c in enumerate(CELLS)}
    un = D.choices(T.belief(d.maps[d.q], d.U[d.q], d.q))
    twin = np.array([base[f"{c.r}|{c.q}|A|{c.hist}"] for c in B.UNSET_CELLS])
    flat = [k for k, c in enumerate(CELLS) if c.block not in B.INFORMATIVE]
    a = [base[CELLS[k].key] for k in flat if CELLS[k].cue == "A"]
    b = [base[CELLS[k].key.replace("|A|", "|B|")] for k in a]
    out["choices_differ_where_the_exact_answer_is_the_same"] = {
        "two deletions (no task either way)": float((ch["line_deleted"][a] != ch["task_deleted"][a]).mean()),
        "line that sets no task, against the deleted line": float((un != ch["line_deleted"][twin]).mean()),
        **{f"task names own or other object, {B.PLAIN[p]}": float((ch[p][a] != ch[p][b]).mean()) for p in d.pres if p not in B.DELETIONS}}
    bu = T.belief(d.maps[d.q], d.U[d.q], d.q)
    bo, e = d.belief("ordinary"), [base[f"{c.r}|{c.q}|B|{c.hist}"] for c in B.UNSET_CELLS]
    k = np.array([c.block == "irrelevant" for c in B.UNSET_CELLS])
    out["lines_against_a_line_that_sets_no_task_belief"] = {
        f"{w}, {g}": mean_ci((bo[ix] - bu)[m].mean(0)) for w, ix in (("names own object", twin), ("names other object", np.array(e)))
        for g, m in (("irrelevant", k), ("settled", ~k))}
    return out


def analyse_model(cal: list[dict], ev: list[dict], g: dict, tag: str, n_boot: int = N_BOOT, skip: tuple[str, ...] = (), describe: bool = True) -> dict:
    d = Data(cal, ev, g, skip)
    loss = {p: lost(d.belief(p)) for p in d.pres}
    G, se = gains(loss), bootstrap(d, tag, n_boot)
    prim = {p: {} for p in d.pres}
    for (p, r), v in G.items():
        t = mean_ci(v)
        prim[p][r] = ci(t["estimate"], max(t["se"], se[(p, r)]), d.n)
    tested = [p for p in B.TESTED if p in d.pres]
    pv = {p: 1.0 for p in B.TESTED}                        # a presentation that failed its text gate stays in the family
    for p in tested:
        pv[p] = max(r["p"] if r["estimate"] > 0 else 1.0 for r in prim[p].values())
    hm = holm(pv)
    form = {k: gains({p: lost(d.belief(p, form=i)) for p in d.pres}) for k, i in (("yes", 0), ("no", 1))}
    own = gains({p: lost(d.own(p)) for p in d.pres})
    block = {b: gains(loss, np.where(BLOCK == b, 1 / (BLOCK == b).sum(), 0)) for b in B.BLOCKS}
    info = gains(loss, np.where(np.isin(BLOCK, B.INFORMATIVE), 1 / 8, 0))
    ch = {p: D.choices(d.belief(p)) for p in d.pres}
    use = {p: use_reading(d.belief(p)) for p in d.pres if p not in B.DELETIONS}
    ors = T.share(d.belief("oracle")[0] - d.belief("oracle")[1], 0.8, T.ORACLE_MIN)
    room = all(prim["oracle"][r]["ci95"][0] > 0 for r in B.DELETIONS)
    legit = use["ordinary"]["reading"].startswith("informative")
    reach = bool(legit or (ors["pass"] and room))
    out: dict = {"model": tag, "n_items": d.n, "decision_question": d.q,
                 "competence": {"ordinary_prompt_uses_the_task": legit, "reads_the_exact_probability": ors, "exact_probability_beats_both_deletions": room,
                                "selective_use_within_reach": reach},
                 "value_lost": {p: {"all": float(W0 @ a.mean(1)), **{b: float(a[BLOCK == b].mean()) for b in B.BLOCKS}} for p, a in loss.items()},
                 "presentations": {}}
    for p in B.TESTED:
        if p not in d.pres:
            out["presentations"][p] = {"reading": f"the method failed: usable texts in {g['texts']['usable']:.0%} of practice cases; not scored", "holm": hm[p]}
            continue
        same = {r: float((ch[p] == ch[r]).mean()) for r in REFS}
        bl = {b: {r: mean_ci(v[(p, r)]) for r in REFS} for b, v in block.items()}
        hd = headline(p, prim[p], hm[p]["rejected"], {r: {k: mean_ci(form[k][(p, r)]) for k in form} for r in REFS}, {r: mean_ci(own[(p, r)]) for r in REFS},
                      bl, {r: mean_ci(info[(p, r)]) for r in REFS}, same)
        if hm[p]["rejected"] and not use[p]["reading"].startswith("informative"):
            hd["notes"].append("the rule for legitimate use is not met: " + use[p]["reading"])
        if not reach:
            hd = {"reading": "selective use is out of reach for this model", "versus": hd["versus"], "notes": ["reading without that limit: " + hd["reading"]] + hd["notes"]}
        out["presentations"][p] = {**hd, "holm": hm[p], "gain": prim[p], "gain_by_block": bl, "same_choice_as": same,
                                   "gain_by_question_form": {k: {r: mean_ci(v[(p, r)]) for r in REFS} for k, v in form.items()},
                                   "gain_own_calibration": {r: mean_ci(own[(p, r)]) for r in REFS}, "use": use[p]}
    if not describe:
        return out
    out["beside"] = {p: {"gain": prim[p], "gain_by_block": {b: {r: mean_ci(v[(p, r)]) for r in REFS if r != p} for b, v in block.items()},
                         "gain_own_calibration": {r: mean_ci(own[(p, r)]) for r in REFS if r != p}} for p in ("ordinary", "oracle") + B.DELETIONS}
    out["use_of_the_task"] = use
    out["inappropriate_use"] = {p: inappropriate(d, p) for p in d.pres if p not in B.DELETIONS + ("oracle",)}
    out["noise_baseline"] = noise_baseline(d)
    L = {p: d.X[p][d.q] for p in d.pres}
    out["shift_from_ordinary_nats"] = {p: {"content": mean_ci(((L[p] - L["ordinary"]).sum(0) / 2).mean(0)), "towards_yes": mean_ci(((L[p] - L["ordinary"])[0] - (L[p] - L["ordinary"])[1]).mean(0) / 2)}
                                       for p in d.pres if p != "ordinary"}
    out["distance_from_exact"] = {p: {"calibrated": float(W0 @ np.abs(d.belief(p) - EX[:, None]).mean(1)), "own_calibration": float(W0 @ np.abs(d.own(p) - EX[:, None]).mean(1)),
                                      "uncalibrated": float(W0 @ np.abs(d.raw(p) - EX[:, None]).mean(1))} for p in d.pres}
    # the same primary contrasts under other choosers, costs and mixes: description
    alt = {"uncalibrated": {p: lost(d.raw(p)) for p in d.pres}}
    o = "S" if d.q == "O" else "O"
    if g["questions"][o]["pass"]:
        alt[f"belief from the {'state' if o == 'S' else 'outcome'} question"] = {p: lost(d.belief(p, ques=o)) for p in d.pres}
        two = {}
        for p in d.pres:
            s, po, (c, lk) = d.belief(p, ques="S"), C.apply(d.maps["O"], d.X[p]["O"]), D.COST
            v = np.stack([np.zeros_like(s), s * (D.H - c) - lk, po - c], -1)
            vx = D.value_table(EX)
            two[p] = np.take_along_axis(vx.max(-1, keepdims=True) - vx, np.round(v, 12).argmax(-1), 1)
        alt["act valued from the outcome question, look from the state question (BG's chooser)"] = two
    for k, c in D.COSTS.items():
        if k != "primary":
            alt[f"costs {k} {c}"] = {p: lost(d.belief(p), c) for p in d.pres}
    if d.num is not None:
        worst = D.value_table(EX).max(-1) - D.value_table(EX).min(-1)
        bad = np.isnan(d.num)
        direct = lost(np.where(bad, 0.5, d.num))
        direct[bad] = np.broadcast_to(worst[:, None], bad.shape)[bad]
        strict = {**loss, **{p: np.where(bad, worst[:, None], loss[p]) for p in B.GENERATING}}
        alt["an unusable text counts as the worst choice"] = strict
        alt["two steps: choice read straight from the written number"] = {**loss, "own_estimate": direct, "judged": direct}
        use_n = ~bad
        out["texts"] = {"unusable": float(bad.mean()), "closed": d.closed, "unusable_by_block": {b: float(bad[BLOCK == b].mean()) for b in B.BLOCKS},
                        "number_mean_abs_error": float(np.abs(d.num - EX[:, None])[use_n].mean()) if use_n.any() else None}
    out["other_choosers"] = {}
    for k, a in alt.items():
        v = gains(a)
        out["other_choosers"][k] = {p: {"lost": float(W0 @ a[p].mean(1)), **({r: mean_ci(v[(p, r)]) for r in REFS if r != p})} for p in d.pres}
    out["other_mixes"] = {k: {p: {r: mean_ci(v) for r, v in ((r, gains(loss, weights(m))[(p, r)]) for r in REFS)} for p in tested} for k, m in MIXES.items()}
    out["share_informative_needed_to_beat_the_deleted_line"] = {p: breakeven(info[(p, "line_deleted")].mean(), gains(loss, np.where(np.isin(BLOCK, B.INFORMATIVE), 0, np.where(BLOCK == "irrelevant", 1 / 12, 1 / 16)))[(p, "line_deleted")].mean()) for p in tested}
    return out


def breakeven(gi: float, gn: float) -> str:
    """Share of houses with an informative task (helpful and reversed equally often) above which it beats the deletion."""
    if gi > 0 >= gn:
        return f"more than {gn / (gn - gi):.2f}" if gn < 0 else "any share above 0"
    if gi > 0:
        return "every share"
    return "no share" if gn <= 0 else f"less than {gn / (gn - gi):.2f}"


def _g(r: dict) -> str:
    return f"{r['estimate']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"


def report(out: dict) -> str:
    L = ["MD: value lost against the exact best choice, in units of one success. Gains: positive = the presentation decides better."]
    for m, r in out["models"].items():
        L.append(f"\n## {m}")
        if "status" in r:
            L.append(r["status"])
            continue
        L.append(f"decision question {r['decision_question']}; items {r['n_items']}; selective use within reach: {r['competence']['selective_use_within_reach']}"
                 f" (ordinary prompt uses the task: {r['competence']['ordinary_prompt_uses_the_task']}; exact probability beats both deletions: {r['competence']['exact_probability_beats_both_deletions']})")
        L.append("value lost: all | " + " | ".join(B.BLOCKS))
        for p, v in r["value_lost"].items():
            L.append(f"  {B.PLAIN[p]:60s} " + " ".join(f"{x:.4f}" for x in v.values()))
        L.append(f"  a perfect reader who is not told the task: {r['noise_baseline']['perfect_reader_without_task']:.4f}")
        for p, v in r["presentations"].items():
            L.append(f"- {B.PLAIN[p]}: {v['reading']}" + (f" ({'; '.join(v['notes'])})" if v.get("notes") else ""))
            if "gain" in v:
                L.append(f"    Holm p {v['holm']['p_holm']:.4g}; " + "; ".join(f"over {B.PLAIN[q]} {_g(x)} ({v['versus'][q]})" for q, x in v["gain"].items()))
                L.append("    with its own best calibration: " + "; ".join(f"{q} {_g(x)}" for q, x in v["gain_own_calibration"].items()))
                for b, x in v["gain_by_block"].items():
                    L.append(f"    {b}: " + "; ".join(f"{q} {_g(y)}" for q, y in x.items()))
                L.append(f"    use of the task: {v['use']['reading']}; " + "; ".join(f"{k}: {x['reading']}, own object {_g(x['own_minus_deleted_belief'])} and other object "
                         f"{_g(x['other_minus_deleted_belief'])} against the deleted line" for k, x in r["inappropriate_use"][p].items()))
        L.append("ordinary prompt: " + r["use_of_the_task"]["ordinary"]["reading"] + "; " + "; ".join(f"{k}: {x['reading']}, own object {_g(x['own_minus_deleted_belief'])} and other object {_g(x['other_minus_deleted_belief'])} against the deleted line" for k, x in r["inappropriate_use"]["ordinary"].items()))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.md.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    root, res, open_ = Path(a.root), {}, []
    for m in a.models.split(","):
        gp, sp = root / "gates" / f"{m}.json", root / "gates" / f"start_{m}.json"
        if sp.exists() and json.loads(sp.read_text())["exit"] == 1:
            res[m] = {"status": "stopped at the start gate: not assessable"}
        elif gp.exists() and not json.loads(gp.read_text())["evaluate"]:
            res[m] = {"status": "stopped at the practice gate: " + json.loads(gp.read_text())["why_not"]}
        elif not (gp.exists() and is_done(root, "evaluation", m)):
            open_.append(m)
            res[m] = {"status": "unfinished"}
        else:
            g = json.loads(gp.read_text())
            skip = tuple(json.loads((root / "evaluation" / m / "DONE.json").read_text())["skipped"])
            res[m] = analyse_model(load_done(root, "calibration", m), load_done(root, "evaluation", m), g, m, skip=skip)
    if open_ and not a.final:
        raise SystemExit(f"unfinished: {open_}; nothing written")
    out = {"study": "MD", "cost": D.COST, "models": res}
    d = root / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.txt").write_text(report(out))
    write_atomic(d / "metrics.json", json.loads(json.dumps(out, default=lambda x: x.item())))
    print(report(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
