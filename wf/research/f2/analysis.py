"""F2 analysis (notes/research/F2_cuefree_design.md, sections 5 and 6): X1's estimands, bootstrap, tests, Holm and
reading rules (wf/research/x1.py: Pairs, joint_bootstrap, tests_for, holm, readings, competence) on F2's pairs.

Units: one (model, readout, condition, contrast) cell = arrays over the pairs of one condition (success member against
failure member of the same world), scored under the aligned, swapped and neutral lines. Contrast "vs_swapped" is
X1/X2's (aligned minus swapped); "vs_neutral" replaces the swapped line by the neutral one (exploratory). One world
bootstrap (2,000 draws, seed 20261211) is shared by every cell, so cross-condition and cross-model quantities line up.

Primary family (confirmatory, pre-specified): the summary across the primary set (models passing the yes/no competence
gate on the cue-free pairs), cue-free condition, yes/no readout (R2), aligned against swapped: superiority {C1
positive, C1 negative, C2 cost, C2 favours successes, margin narrows, margin widens} Holm at one-sided 0.025;
equivalence {C1 about zero, C2 no cost at this resolution, margin about zero} Holm at 0.05. C2 is X1/X2's rule: the AUC
change together with D. C2 is summarized over primary-set models below the AUC ceiling (swapped-line AUC < 0.98), as
X1-D1; "not determined" and "no cost" become "not
readable (floor)" if the summary's swapped-line AUC interval reaches 0.5. Everything else is exploratory.

If either gate is not passing or any expected model's scores are missing, incomplete or from a mock run, the run is
"incomplete": no primary label is given, and every number is descriptive.

    python -m wf.research.f2.analysis --items F --items-sha S --cue-gate G --smoke-gate SG --out-root DIR --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wf.research import x1

SEED = 20261211
B = 2000
PRIMARY = ("cuefree", "yn", "vs_swapped")
READOUTS = ("yn", "full")
CONDS = ("cuefree", "revealed")
CONTRASTS = ("vs_swapped", "vs_neutral")
STRATA = {"k_3_4": lambda t: t["k"] <= 4, "k_5_6": lambda t: 5 <= t["k"] <= 6, "k_7_8": lambda t: t["k"] >= 7,
          "m_close": lambda t: t["m_close"], "no_m_close": lambda t: not t["m_close"],
          "prior_cycle_H": lambda t: t["cycles_H"] > 0, "no_prior_cycle_H": lambda t: t["cycles_H"] == 0,
          "close_first": lambda t: t["pivot_order"] == "close_first",
          "noop_first": lambda t: t["pivot_order"] == "noop_first"}
FLOOR = "not readable (swapped-line AUC not above 0.5)"
E2_MARGIN = 0.10  # cue-reading account of competence: revealed minus cue-free neutral AUC must exceed this
LABEL_CONFIRMATORY = "confirmatory (pre-specified primary)"
LABEL_EXPLORATORY = "exploratory"


class F2Pairs(x1.Pairs):
    """X1's pair arrays plus (1) the sign changes on failures split by direction (a sign-change rate counts both), and
    (2) the AUC change expected if the two members of each pair exchanged their goal shifts at random (the mean over the
    four combinations of own and partner's shift), and the excess of the real change over it."""

    def stats(self, wg) -> dict:
        s = super().stats(wg)
        w = wg[self.g]
        n = w.sum()
        to_s = float((w * ((self.fa > 0) & (self.fs <= 0))).sum() / n) if n else float("nan")
        to_f = float((w * ((self.fa <= 0) & (self.fs > 0))).sum() / n) if n else float("nan")
        null = np.mean([x1._wauc(self.ts + dt, w, self.fs + df, w) for dt in (self.td, self.fd) for df in (self.fd, self.td)])
        s.update({"flip_to_success_fail": to_s, "flip_to_failure_fail": to_f,
                  "dAUC_exchange_null": float(null) - s["auc_swapped"],
                  "dAUC_excess": s["auc_aligned"] - float(null)})
        return s


def pairs_of(items: list[dict], cond: str) -> list[tuple[dict, dict]]:
    by = defaultdict(dict)
    for t in items:
        if t["condition"] == cond:
            by[t["pair_id"]][t["item_set"]] = t
    return [(v["failure"], v["success"]) for _, v in sorted(by.items()) if set(v) == {"failure", "success"}]


def rows_for(vals: dict, prs, rd: str, contrast: str, keep=lambda t: True) -> list[tuple]:
    rows = x1.pair_rows(vals, prs, rd, keep)
    if contrast == "vs_neutral":  # (game, fa, fs, fn, ta, ts, tn) -> the neutral line stands in for the swapped one
        rows = [(g, fa, fn, fn, ta, tn, tn) for g, fa, fs, fn, ta, ts, tn in rows]
    return rows


def completeness(rows: list[dict], items: list[dict]) -> dict:
    want = {(t["id"], a) for t in items for a in x1.ARMS}
    have = {(r["transition_id"], r["condition"]) for r in rows if all(math.isfinite(r[k]) for k in ("L", "L_first"))}
    missing = len(want - have)
    return {"complete": missing == 0, "n_expected": len(want), "n_missing_or_nonfinite": missing}


def read(blk_all: dict, blk_below: dict, adj: dict) -> dict:
    """X1's reading rules, plus the floor rule: where no change is found and the swapped-line AUC is not above chance,
    there was no discrimination to lose, so the absence of a cost is not readable (nor is an unchanged margin)."""
    r = x1.readings(blk_all, adj, ceiling_from=blk_below)
    if r["c2"] in ("no cost at this resolution", "not determined") and not blk_below.get("_empty") and blk_below["auc_swapped"]["ci95"][0] <= 0.5:
        r["c2"] = FLOOR
        if r["c2_margin"] == "about zero":
            r["c2_margin"] = "not determined"
    return r


def auc_falls_without_failures_moving_more(blk: dict) -> bool:
    """Reported beside C2: the AUC change is below 0 while D is within its equivalence margin, i.e. discrimination fell
    but not because failures moved more than successes (for example, an item-specific goal shift adds noise)."""
    return not blk.get("_empty") and blk["dAUC"]["ci95"][1] < 0 and \
        -x1.D_EQ <= blk["D"]["ci90"][0] and blk["D"]["ci90"][1] <= x1.D_EQ


def count_matched_auc(vals: dict, prs, rd: str = "yn") -> dict:
    """Neutral-line AUC of successes against failures of other pairs whose histories close H equally often (so a count
    of closes cannot separate them); weighted over counts. A diagnostic of competence (exploratory)."""
    def n_close(t):
        return sum(a == f"close {t['receptacles']['H']}" for a in t["prefix_actions"])
    v = vals.get(rd, {})
    pos, neg = defaultdict(list), defaultdict(list)
    for f, s in prs:
        if (f["id"], "absent") in v and (s["id"], "absent") in v and "prefix_actions" in f:
            neg[n_close(f)].append(v[(f["id"], "absent")])
            pos[n_close(s)].append(v[(s["id"], "absent")])
    num = den = 0.0
    for c in set(pos) & set(neg):
        w = len(pos[c]) * len(neg[c])
        num += w * x1._wauc(np.array(pos[c]), np.ones(len(pos[c])), np.array(neg[c]), np.ones(len(neg[c])))
        den += w
    return {"auc": num / den if den else None, "n_comparisons": den}


def _draw_diff(a: dict, b: dict) -> dict:
    """est and intervals of a - b from aligned bootstrap draws."""
    d = np.asarray(a["_draws"], float) - np.asarray(b["_draws"], float)
    s = x1._summ(d)
    return {"est": a["est"] - b["est"], "ci95": s["ci95"], "ci90": s["ci90"]}


def _sign(x: float) -> str:
    return "+" if x > 0 else "-" if x < 0 else "0"


def analyse(items: list[dict], chat: dict, b: int = B, expected=None, gate_problems=()) -> dict:
    prs = {c: pairs_of(items, c) for c in CONDS}
    games = sorted({t["game_id"] for t in items})
    gi = {g: i for i, g in enumerate(games)}
    out = {"n_pairs": {c: len(prs[c]) for c in CONDS}, "n_worlds": len(games), "models": {},
           "rules": {"c1_margin": x1.C1_MARGIN, "auc_equivalence": x1.AUC_EQ, "D_equivalence": x1.D_EQ,
                     "auc_ceiling": x1.AUC_CEILING, "competence_auc": x1.COMPETENCE_AUC,
                     "competence_auc_sensitivity": x1.COMPETENCE_AUC_SENS, "degenerate": x1.DEGENERATE,
                     "yn_mass_min": x1.YN_MASS_MIN, "bootstrap": {"B": b, "seed": SEED, "unit": "world"}}}
    expected = list(expected) if expected else sorted(chat)
    problems = list(gate_problems) + [f"unexpected model {m} ignored" for m in sorted(set(chat) - set(expected))]
    not_run = [f"{m}: no scores" for m in expected if m not in chat]
    units, comp = {}, {}
    for model, rows in sorted(chat.items()):
        if model not in expected:
            continue
        vals = x1.chat_values(rows)
        comp[model] = {c: x1.competence(vals, prs[c]) for c in CONDS}
        comp[model]["completeness"] = completeness(rows, items)
        comp[model]["close_count_matched_cuefree_yn"] = count_matched_auc(vals, prs["cuefree"])
        if not comp[model]["completeness"]["complete"]:
            not_run.append(f"{model}: {comp[model]['completeness']['n_missing_or_nonfinite']} scores missing or not finite")
        for c in CONDS:
            for rd in READOUTS:
                for ct in CONTRASTS:
                    r = rows_for(vals, prs[c], rd, ct)
                    if r:
                        units[(model, rd, c, ct)] = F2Pairs(r, gi)
                if c == "cuefree":
                    for sname, keep in STRATA.items():
                        r = rows_for(vals, prs[c], rd, "vs_swapped", keep)
                        if len(r) >= 20:
                            units[(model, rd, c, "stratum:" + sname)] = F2Pairs(r, gi)
    res = x1.joint_bootstrap(units, len(games), seed=SEED, b=b)

    def model_set(cond: str, rd: str, key: str = "pass") -> list[str]:
        return [m for m in sorted(comp) if comp[m][cond].get(rd, {}).get(key) and comp[m]["completeness"]["complete"]]

    def block(cond: str, rd: str, ct: str, ms: list[str]) -> dict:
        ms = [m for m in ms if (m, rd, cond, ct) in res]
        if not ms:
            return {"models": [], "readings": {"c1": "no competent model", "c2": "no competent model",
                                               "c2_margin": "no competent model"}}
        cs = {m: res[(m, rd, cond, ct)] for m in ms}
        below = [m for m in ms if cs[m]["auc_swapped"]["est"] < x1.AUC_CEILING]
        blk_all, blk_below = x1._mean_block(list(cs.values())), x1._mean_block([cs[m] for m in below])
        t_all, t_below = x1.tests_for(blk_all), (x1.tests_for(blk_below) if below else {})
        ps = {k: t_all[k] for k in ("c1_positive", "c1_negative", "c1_equiv", "c2m_narrows", "c2m_widens", "c2m_equiv")}
        if below:
            ps.update({k: t_below[k] for k in ("c2_cost", "c2_favours_successes", "c2_equiv")})
        adj = {**x1.holm({k: v for k, v in ps.items() if k in x1.SUP}), **x1.holm({k: v for k, v in ps.items() if k in x1.EQ})}
        adj = {k: adj.get(k, 1.0) for k in x1.SUP + x1.EQ}
        signs = {q: {m: _sign(cs[m][q]["est"]) for m in ms} for q in ("dz_fail", "dAUC", "D", "pair_margin_change_dz")}
        return {"models": ms, "models_below_auc_ceiling": below, "n_at_auc_ceiling": len(ms) - len(below),
                "all_models": blk_all, "below_ceiling_models": blk_below, "holm_adjusted_p": adj, "raw_p": ps,
                "readings": read(blk_all, blk_below, adj),
                "auc_falls_without_failures_moving_more": auc_falls_without_failures_moving_more(blk_below),
                "per_model_signs": signs,
                "models_disagree_in_sign": {q: len(set(v.values()) - {"0"}) > 1 for q, v in signs.items()}}

    summaries = {}
    for c in CONDS:
        for rd in READOUTS:
            for ct in CONTRASTS:
                key = f"{c}|{rd}|{ct}"
                blk = block(c, rd, ct, model_set(c, rd))
                blk["label"] = LABEL_CONFIRMATORY if (c, rd, ct) == PRIMARY else LABEL_EXPLORATORY
                blk["holm_family"] = ("primary family: this block alone" if (c, rd, ct) == PRIMARY
                                      else "own Holm family within this block (exploratory)")
                summaries[key] = blk
    out["summary_across_models"] = summaries
    out["primary"] = {"key": "|".join(PRIMARY), **summaries["|".join(PRIMARY)]}
    sens = block(*PRIMARY[:2], PRIMARY[2], model_set("cuefree", "yn", "pass_sensitivity_0.75"))
    out["primary_sensitivity_competence_0.75"] = {**sens, "label": "exploratory (sensitivity)"}

    # per-model labels, cue-free yes/no aligned vs swapped: a secondary family over the primary-set models (Holm)
    sec, prim_ms = {}, model_set("cuefree", "yn")
    for m in prim_ms:
        c_ = res[(m, "yn", "cuefree", "vs_swapped")]
        ceil = c_["auc_swapped"]["est"] >= x1.AUC_CEILING
        for k, p in x1.tests_for(c_).items():
            if not (ceil and k in ("c2_cost", "c2_favours_successes", "c2_equiv")):
                sec[(m, k)] = p
    adj_sec = {**x1.holm({k: v for k, v in sec.items() if k[1] in x1.SUP}),
               **x1.holm({k: v for k, v in sec.items() if k[1] in x1.EQ})}
    for (model, rd, c, ct), cell in res.items():
        node = out["models"].setdefault(model, {"competence": comp[model], "cells": {}, "strata": {}})
        n_p = len(units[(model, rd, c, ct)].g)
        if ct.startswith("stratum:"):
            node["strata"].setdefault(ct[8:], {})[rd] = {**cell, "n_pairs": n_p, "label": LABEL_EXPLORATORY}
            continue
        entry = {**cell, "n_pairs": n_p, "label": LABEL_EXPLORATORY}
        if (c, rd, ct) == PRIMARY and model in prim_ms:
            a = {k: adj_sec.get((model, k), 1.0) for k in x1.SUP + x1.EQ}
            entry.update({"holm_adjusted_p": a, "readings": read(cell, cell, a),
                          "label": "exploratory (per-model labels, secondary Holm family)"})
        node["cells"].setdefault(f"{c}|{ct}", {})[rd] = entry

    # cross-condition contrasts (exploratory): revealed minus cue-free, per model and over models competent in both
    xc = {}
    for rd in READOUTS:
        per = {}
        for m in sorted(comp):
            a_, b_ = res.get((m, rd, "revealed", "vs_swapped")), res.get((m, rd, "cuefree", "vs_swapped"))
            if a_ and b_:
                per[m] = {q: _draw_diff(a_[q], b_[q]) for q in ("dz_fail", "nats_fail", "dAUC", "dAUC_excess", "D",
                                                                 "pair_margin_change_dz", "auc_neutral", "auc_swapped")}
        both = [m for m in model_set("cuefree", rd) if m in model_set("revealed", rd)]
        summ = None
        if both:
            summ = {}
            for q in ("dz_fail", "dAUC", "dAUC_excess", "D", "pair_margin_change_dz", "auc_neutral"):
                da = np.mean([np.asarray(res[(m, rd, "revealed", "vs_swapped")][q]["_draws"], float) -
                              np.asarray(res[(m, rd, "cuefree", "vs_swapped")][q]["_draws"], float) for m in both], axis=0)
                s = x1._summ(da)
                summ[q] = {"est": float(np.mean([res[(m, rd, "revealed", "vs_swapped")][q]["est"] -
                                                 res[(m, rd, "cuefree", "vs_swapped")][q]["est"] for m in both])),
                           "ci95": s["ci95"], "ci90": s["ci90"]}
        xc[rd] = {"per_model": per, "models_competent_in_both": both, "summary": summ, "label": LABEL_EXPLORATORY}
    out["revealed_minus_cuefree"] = xc
    # pre-specified reading of the competence contrast (exploratory): does this model's discrimination need the cue?
    out["cue_dependence_of_competence"] = {}
    for m, v in xc["yn"]["per_model"].items():
        cf, rv = comp[m]["cuefree"]["yn"]["pass"], comp[m]["revealed"]["yn"]["pass"]
        lo, hi = v["auc_neutral"]["ci95"]
        lab = ("fails the competence gate in both conditions" if not rv and not cf else
               "competence depends on evidence in the last observation" if rv and not cf and lo > E2_MARGIN else
               "competent without evidence in the last observation" if cf else "not determined")
        out["cue_dependence_of_competence"][m] = lab
    out["competence_table"] = {m: {c: {rd: {k: comp[m][c].get(rd, {}).get(k) for k in
                                            ("auc_neutral", "pos_on_failures", "pos_on_twins", "not_degenerate",
                                             "pass", "pass_sensitivity_0.75", "median_mass_by_line")}
                                       for rd in READOUTS} for c in CONDS}
                               for m in sorted(comp)}
    out["primary_family"] = ("summary across the primary set (yes/no competence on cue-free pairs), cue-free pairs, "
                             "yes/no readout, aligned vs swapped: superiority {C1 positive, C1 negative, C2 cost, C2 "
                             "favours successes, margin narrows, margin widens} and equivalence {C1 about zero, C2 no "
                             "cost at this resolution, margin about zero}, Holm-adjusted separately")
    out["expected_models"], out["models_not_run"], out["run_problems"] = expected, not_run, problems
    blocking = not_run + [p for p in problems if not p.startswith("unexpected model")]
    out["run_complete"] = not blocking
    if blocking:
        withheld = {"c1": "withheld", "c2": "withheld", "c2_margin": "withheld"}  # every label, everywhere; numbers stay
        cells = [c for node in out["models"].values() for by in node["cells"].values() for c in by.values()]
        for blk in [out["primary"], out["primary_sensitivity_competence_0.75"], *summaries.values(), *cells]:
            if "readings" in blk:
                blk["readings"] = dict(withheld)
        out["primary"]["label"] = summaries["|".join(PRIMARY)]["label"] = "descriptive (incomplete run)"
        out["cue_dependence_of_competence"] = {m: "withheld" for m in out["cue_dependence_of_competence"]}
    out["outcome"] = outcome(out["primary"], blocking)
    return _strip(out)


def outcome(primary: dict, blocking=()) -> list[str]:
    """[C1 key, C2 key, margin key]: report.INTERPRETATION has one sentence per key (design section 10)."""
    if blocking:
        return ["incomplete run"]
    r = primary["readings"]
    if r["c1"] == "no competent model":
        return ["no competent model"]
    return [f"C1 {r['c1']}", f"C2 {r['c2']}", f"margin {r['c2_margin']}"]


def _strip(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def load_scores(items: list[dict], sha: str, root: Path, allow_synthetic: bool = False) -> tuple[dict, dict]:
    hashes = {t["id"]: t["item_hash"] for t in items}
    chat, inputs = {}, {}
    base = root / "runs" / "chat"
    for d in sorted(base.glob("*")) if base.exists() else []:
        p = d / "scores.jsonl"
        if not p.exists():
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        if meta.get("items_sha256") != sha:
            raise SystemExit(f"{d}: scored against items {meta.get('items_sha256')}, not {sha}")
        if meta.get("synthetic") is not False and not allow_synthetic:
            raise SystemExit(f"{d}: mock scores refused")
        rows = x1._read_jsonl(p)
        if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
            raise SystemExit(f"{p}: a stored item_hash does not match the items file")
        chat[d.name] = rows
        inputs[f"runs/chat/{d.name}/scores.jsonl"] = x1._sha(p)
        inputs[f"runs/chat/{d.name}/run_meta.json"] = {k: meta.get(k) for k in ("commit", "revision", "gpu", "jobs")}
    return chat, inputs


def main(argv=None) -> int:
    from wf.research.f2.report import write_report
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.f2.analysis")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--cue-gate", required=True)
    ap.add_argument("--smoke-gate", default=None)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expect-models", default="")
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    cue = json.loads(Path(a.cue_gate).read_text()) if Path(a.cue_gate).exists() else {}
    chat, inputs = load_scores(items, a.items_sha, Path(a.out_root), allow_synthetic=is_mock())
    smoke = json.loads(Path(a.smoke_gate).read_text()) if a.smoke_gate and Path(a.smoke_gate).exists() else None
    prov = x1.provenance()
    gp = []
    # the gates belong to the commit that scored, which a later, logged fix of the analysis alone does not change
    commits = {v.get("commit") for k, v in inputs.items() if k.endswith("run_meta.json")} or {prov["commit"]}
    if len(commits) > 1:
        gp.append(f"models scored at different commits: {sorted(map(str, commits))}")
    for name, g in (("cue gate", cue), ("smoke gate", smoke)):
        if not g or g.get("pass") is not True or g.get("items_sha256") != a.items_sha or g.get("commit") not in commits:
            why = "; ".join((g or {}).get("failures", []) + (g or {}).get("problems", [])) or "absent, or for other items or commit"
            gp.append(f"{name} not passing: {why}")
    expected = [m for m in a.expect_models.split(":") if m]
    res = analyse(items, chat, expected=expected, gate_problems=gp)
    res.update({"workstream": "F2", "synthetic": is_mock(), "design": "notes/research/F2_cuefree_design.md",
                **prov, "seed": SEED, "scoring_commits": sorted(map(str, commits)),
                "inputs": {"items_sha256": a.items_sha, **inputs},
                "cue_gate": {k: cue.get(k) for k in ("pass", "failures", "rule", "cuefree", "revealed")},
                "smoke_gate": smoke})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "report.md").write_text(write_report(res))
    import hashlib

    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(json.dumps({"outcome": res["outcome"], "primary_readings": res["primary"].get("readings")}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
