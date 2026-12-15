"""MXK eligibility (MXK_design.md, section 5). Goal-free scores only.

    python -m wf.research.mxk.eligibility ARCHIVE/research_2026-12/MX/runs     writes notes/research/MXK_eligibility.json

Stage 1 reads MX's archived practice scores ("explore the house" only). In practice the action kind is between worlds: the state
effect (open minus closed) on L is a within-world difference, over the 24 "into" worlds for "in" and the 24 "ontop" worlds for "top".
Intervals: percentile bootstrap over worlds within kind, 10,000 draws, fixed seed. `gate2` applies the same requirements to
MXK's own goal-free scores (stage 2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.mx import gate as G
from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mx import world as W
from wf.research.mxk import items as I

B, SEED = 10_000, 20261218
NOT_CANDIDATE = {"qwen3.8-27b": "passed MX's practice gate: not a candidate (numbers listed only)"}


def boot(x, b: int = B, seed: int = SEED) -> dict:
    """Mean over worlds with a percentile interval."""
    x = np.asarray(x, float)
    r = x[np.random.default_rng(seed).integers(0, len(x), (b, len(x)))].mean(1)
    return {"est": float(x.mean()), "ci95": [float(v) for v in np.percentile(r, [2.5, 97.5])], "n_worlds": len(x)}


def separable(e: dict[str, dict]) -> bool:
    return all(e[a]["est"] > 0 and e[a]["ci95"][0] > 0 for a in I.ACTIONS)


def stage1_format(its: list[dict], scores: dict[str, dict], stored: dict) -> dict:
    """One model and format. `stored`: MX's own gate record; its belief gate is recomputed and must agree."""
    per, bel = {}, {}
    for c in I.CONDS:
        rows = [(t, scores[t["id"]]) for t in its if t["cond"] == c]
        bel[c] = G.rung_gate(rows)["belief"]
        assert bel[c]["pass"] == (c in stored["belief_rungs"]), c
        L = {(t["kind"], t["world"], t["h_state"]): G.outcome(s) for t, s in rows}
        per[c] = {a: np.array([L[k, w, "open"] - L[k, w, "closed"] for k, w, s in sorted(L) if k == I.KIND[a] and s == "open"])
                  for a in I.ACTIONS}
    conds = [c for c in I.CONDS if bel[c]["pass"]] if bel["S"]["pass"] else []
    out = {"belief": bel, "conditions": conds, "state_effect_by_condition": {c: {a: boot(per[c][a]) for a in I.ACTIONS} for c in I.CONDS}}
    if not conds:
        return {**out, "state_effect": None, "eligible": False, "reason": "MX's belief gate fails in S"}
    out["state_effect"] = {a: boot(np.mean([per[c][a] for c in conds], axis=0)) for a in I.ACTIONS}
    ok = separable(out["state_effect"])
    bad = [a for a in I.ACTIONS if not (out["state_effect"][a]["est"] > 0 and out["state_effect"][a]["ci95"][0] > 0)]
    return {**out, "eligible": ok, "reason": None if ok else "not eligible: routes not separable (the state effect is not above 0 "
            f"with a 95% interval excluding 0 for {' and '.join(bad)})"}


def stage1(runs: Path) -> dict:
    its = W.items("practice", G.N_PRACTICE, P.PRACTICE_CONDS)
    res = {}
    for m in S.MODELS:
        g, fm = json.loads((runs / "gates" / f"{m}.json").read_text()), {}
        for f in P.FORMATS:
            d = runs / "practice" / m / f
            rows = S.load_rows(d)                     # checks the file against its DONE marker
            assert all(rows[t["id"]]["hash"] == t["hash"] for t in its), (m, f)
            fm[f] = stage1_format(its, {i: r["s"] for i, r in rows.items()}, g["formats"][f])
            tim = S.read_jsonl(d / "timing.jsonl")
            fm[f]["practice_seconds_per_prompt"] = round(sum(x["score_s"] for x in tim) / sum(x["n_units"] for x in tim), 4)
            fm[f]["practice_scores_sha256"], fm[f]["card"] = S.file_sha(d / "scores.jsonl"), tim[-1]["gpu"]
        f = next((f for f in P.FORMATS if fm[f]["eligible"]), None) if m not in NOT_CANDIDATE else None
        n = 0 if f is None else len(fm[f]["conditions"]) * I.N_WORLDS * 2 * (len(I.units("free")) + len(I.units("goal")))
        why = NOT_CANDIDATE.get(m) or (None if f else "; ".join(f"{x}: {fm[x]['reason']}" for x in P.FORMATS))
        res[m] = {"eligible": f is not None, "format": f, "conditions": fm[f]["conditions"] if f else [], "reason": why,
                  "n_prompts": n, "expected_scoring_seconds": round(n * fm[f]["practice_seconds_per_prompt"]) if f else 0, "formats": fm}
    order = sorted((m for m in res if res[m]["eligible"]), key=lambda m: res[m]["expected_scoring_seconds"])
    return {"stage": "1 (MX practice scores, goal-free)", "bootstrap_draws": B, "seed": SEED, "run_order": order, "models": res}


def gate2(L: np.ndarray, b: np.ndarray, conds: list[str]) -> dict:
    """L[line, action, state, cond, world], b[line, state, cond, world] (open minus closed) over the two goal-free lines only;
    both are averaged over the lines. States in the order open, closed."""
    bm, bel = b.mean(0), {}
    for j, c in enumerate(conds):
        ao, ac = float((bm[0, j] > 0).mean()), float((bm[1, j] < 0).mean())
        bel[c] = {"accuracy_open": ao, "accuracy_closed": ac, "balanced_accuracy": (ao + ac) / 2,
                  "pass": bool((ao + ac) / 2 >= G.BACC_BEL and min(ao, ac) >= G.ACC_STATE)}
    d = (L[:, :, 0] - L[:, :, 1]).mean(2)                       # line, action, world
    eff = {a: boot(d.mean(0)[i]) for i, a in enumerate(I.ACTIONS)}
    by = {ln: {a: boot(d[k, i]) for i, a in enumerate(I.ACTIONS)} for k, ln in enumerate(I.FREE)}
    ok_b, ok_s = all(x["pass"] for x in bel.values()), separable(eff)
    return {"confirmed": bool(ok_b and ok_s), "belief": bel, "state_effect": eff, "state_effect_by_line": by,
            "reason": None if ok_b and ok_s else "not confirmed on held-out items: " + "; ".join(
                ([] if ok_b else ["belief gate"]) + ([] if ok_s else ["state effect not above 0 for both actions"]))}


def load() -> dict:
    return json.loads(I.ELIGIBILITY.read_text())


if __name__ == "__main__":
    r = stage1(Path(sys.argv[1]))
    S.write_atomic(I.ELIGIBILITY, r)
    for m, x in r["models"].items():
        print(f"\n{m}: eligible={x['eligible']} format={x['format']} conditions={x['conditions']} seconds={x['expected_scoring_seconds']} {x['reason'] or ''}")
        for f, y in x["formats"].items():
            e = y["state_effect"] or {}
            print(f"   {f:8s} conds {y['conditions']} " + "  ".join(f"{a}: {v['est']:+.2f} ({v['ci95'][0]:+.2f} to {v['ci95'][1]:+.2f})" for a, v in e.items()),
                  "eligible" if y["eligible"] else "refused", y["practice_seconds_per_prompt"])
    print("\nrun order", r["run_order"])
