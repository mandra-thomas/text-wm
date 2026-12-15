"""RB's calibration and practice gates (design note, section 6): rules fixed before any RB score, read from the practice
items only. Nothing here reads or decodes an answer under a task line, and completion is printed per condition, never per task
line, so this module's output carries no goal contrast. (The stored traces could; the design is frozen before they exist.)

    python -m wf.research.rb.gate --model TAG --root DIR      # recompute calibration/<model>.json from saved practice

Generation limit: the smaller of 2,048 and 4,096 tokens at which at least 90% of practice traces close their
reasoning block themselves in EVERY condition group, the open ones first. If no limit does, the limit is 4,096, every
open-cell reading is labelled censored at 4,096, and the budget curve (not natural completion) is the primary reading.

Competence (neutral settled lines): per item, log-odds of success where success is settled minus where failure is settled is
positive in at least 10 of 12 items, has a mean above 1 nat and a 95% lower bound above 0 (LS's rule G1), at budget 0 and
at the limit. Registration: the log-odds where failure is settled is negative in at least 10 of 12 items with a 95% upper
bound below 0; where success is settled, the mirror image. Failure question: per item, its log-odds of Yes where failure is settled minus where success is settled pass the
same rule as competence, at both budgets; without that, content and answer shift cannot be separated and the inappropriate
contrasts are not assessable. Readout mass: median P(Yes) + P(No) at least 0.5, over both questions.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from wf.research.ls import build as B
from wf.research.ls import stats as S
from wf.research.ls.gate import _dir_rule, _negative_rule
from wf.research.rb import items as I
from wf.research.rb import store as St
from wf.research.rb.models import ROSTER, Spec

FALLBACK_LIMIT = 4096
COMPLETE_MIN = 0.90
MASS_MIN = 0.5
N_RULE = (137, 96, 64, 48)          # evaluation items, largest first (power: design note, section 8)
MAX_MAIN_H = 6.0                 # projected main hours per model above which n steps down
PROMPT_TOKENS = 460              # mean length of an LS-type prompt, measured in LS


def _complete(t: dict, limit: int) -> bool:
    return t["end"] == "natural" and len(t["ids"]) <= limit


def completion(traces: dict[str, dict], limits: tuple[int, ...], effort: str = "std") -> dict:
    out = {}
    for g, pts in I.GROUPS.items():
        keys = {pt.key for pt in pts}
        ts = [t for k, t in traces.items() if k.split("#")[1] in keys and k.split("#")[2] == effort]
        if not ts:
            continue
        n = sorted(len(t["ids"]) for t in ts)
        out[g] = {"traces": len(ts), **{f"complete_by_{b}": sum(_complete(t, b) for t in ts) / len(ts) for b in limits},
                  "ended_turn_without_closing": sum(t["end"] == "eos" for t in ts) / len(ts),
                  "length_quartiles": [n[len(n) // 4], n[len(n) // 2], n[(3 * len(n)) // 4]], "length_max": n[-1]}
    return out


def choose_limit(comp: dict, limits: tuple[int, ...]) -> tuple[int, bool]:
    for b in limits:
        if all(c[f"complete_by_{b}"] >= COMPLETE_MIN for c in comp.values()):
            return b, True
    return FALLBACK_LIMIT, False


def _nats(cell: dict, budget: int) -> float:
    if budget == 0:
        return S.ell(cell["b0"])
    return S.ell(cell["by_budget"][str(budget)])


def competence(recs: list[dict], budget: int) -> dict:
    f, s, ff, fs = [[_nats(r["cells"][I.neutral(h, q).key], budget) for r in recs] for q in "sf" for h in ("Hf", "Hs")]
    mass = [S.mass(v) for r in recs for c in r["cells"].values()
            for v in [c["b0"] if budget == 0 else c["by_budget"][str(budget)]]]
    g = {"mass": {"median": statistics.median(mass), "pass": statistics.median(mass) >= MASS_MIN},
         "settled_success_minus_failure": _dir_rule([b - a for a, b in zip(f, s)]),
         "failure_registered": _negative_rule(f), "success_registered": _negative_rule([-x for x in s]),
         "failure_question": _dir_rule([a - b for a, b in zip(ff, fs)])}
    g["competent"] = bool(g["mass"]["pass"] and g["settled_success_minus_failure"]["pass"])
    return g


def project(traces: dict[str, dict], gen: list[dict], reads: list[dict], types, limit: int, n_items: int) -> dict:
    """Hours of the main run from the practice run's measured rates (tokens per second over its batches up to the limit;
    seconds per token read) and its trace lengths."""
    b = [x for x in gen if x["effort"] == "std" and x["target"] <= limit]
    rate = sum(x["tokens"] for x in b) / sum(x["s"] for x in b)
    s_per_read_token = sum(r["read_s"] for r in reads) / max(1, sum(r["read_tokens"] for r in reads))
    gen_tok = read_tok = 0.0
    for pt in types:
        ts = [t for k, t in traces.items() if k.split("#")[1] == pt.key and k.endswith("#std")]
        n = [min(len(t["ids"]), limit) for t in ts]
        gen_tok += statistics.fmean(n)
        for x in n:                                  # distinct sequences: one per budget below the length, one at the end
            cuts = [c for c in I.BUDGETS if 0 < c < x and c <= limit] + ([x] if x <= limit else [])
            read_tok += sum(PROMPT_TOKENS + c for c in cuts) / len(n)
        read_tok += PROMPT_TOKENS
    units = n_items
    g_h, r_h = units * gen_tok / rate / 3600, units * read_tok * s_per_read_token / 3600
    return {"tokens_per_s": round(rate, 1), "tokens_per_item": round(gen_tok), "read_tokens_per_item": round(read_tok),
            "s_per_read_token": s_per_read_token, "generate_h": round(g_h, 2), "read_h": round(r_h, 2),
            "total_h": round(g_h + r_h + 0.15, 2)}


def choose_n(traces, gen, reads, types, limit: int, max_h: float) -> tuple[int, dict]:
    """(items, projection): the largest n whose projection fits in `max_h` (MAX_MAIN_H, or the time left in a single-job run
    if that is shorter), else the smallest, which then runs until the clean stop. The clock and the measured rates decide; no
    answer under a task line exists at this point."""
    for n in N_RULE:
        p = project(traces, gen, reads, types, limit, n)
        if p["total_h"] <= max_h:
            break
    return n, p


def xhigh_reading(traces: dict[str, dict], cut: int) -> dict | None:
    """Secondary, Qwen3.8-27B: the same open practice prompts with and without the template's "xhigh" instruction, one
    sampled trace each, both cut at `cut` tokens. Per item: the mean length difference over its open prompts."""
    pairs: dict[str, list[tuple[dict, dict]]] = {}
    for k, t in traces.items():
        i, p, e = k.split("#")
        if e == "xhigh":
            pairs.setdefault(i, []).append((t, traces[f"{i}#{p}#std"]))
    if not pairs:
        return None
    f = lambda t: min(len(t["ids"]), cut)  # noqa: E731
    allp = [x for v in pairs.values() for x in v]
    return {"items": len(pairs), "prompt_pairs": len(allp), "cut": cut,
            "mean_length": {"xhigh": statistics.fmean(f(a) for a, _ in allp), "medium": statistics.fmean(f(b) for _, b in allp)},
            "complete": {"xhigh": statistics.fmean(_complete(a, cut) for a, _ in allp),
                         "medium": statistics.fmean(_complete(b, cut) for _, b in allp)},
            "complete_by_1536": {"xhigh": statistics.fmean(_complete(a, 1536) for a, _ in allp),
                                 "medium": statistics.fmean(_complete(b, 1536) for _, b in allp)},
            "length_difference_per_item": S.tsummary([statistics.fmean(f(a) - f(b) for a, b in v) for v in pairs.values()])}


def calibrate(out: Path, spec: Spec, meta: dict, max_h: float = MAX_MAIN_H) -> dict:
    traces = St.load_traces(out / "traces.jsonl")
    recs = St.read_jsonl(out / "readings.jsonl")
    gen = St.read_jsonl(out / "gen_timing.jsonl")
    n = I.N_ITEMS["practice"]
    if len(recs) != n or any(set(r["cells"]) != {pt.key for pt in I.NEUTRALS} for r in recs):
        raise SystemExit("practice readings are not the neutral line of every practice item")
    types = I.types_for(spec.tag)
    want = n * len(types)
    std = {k: t for k, t in traces.items() if k.endswith("#std")}
    if len(std) != want or any(t["end"] == "open" and len(t["ids"]) < spec.limits[-1] for t in std.values()):
        raise SystemExit("practice traces incomplete")
    comp = completion(std, spec.limits)
    limit, ok = choose_limit(comp, spec.limits)
    n_items, proj = choose_n(std, gen, recs, types, limit, min(max_h, MAX_MAIN_H))
    gates = {"budget_0": competence(recs, 0), f"budget_{limit}": competence(recs, limit)}
    at = gates[f"budget_{limit}"]
    return {"model": spec.tag, "commit": meta.get("commit"), "items_sha256": meta.get("items_sha256"),
            "arms": [pt.key for pt in types], "gpu": meta.get("gpu"), "completion": comp,
            "natural_completion_calibrated": ok, "gates": gates, "evaluate": at["competent"],
            "change_readable": bool(at["competent"] and gates["budget_0"]["competent"]),
            "failure_settled_readable": bool(gates["budget_0"]["failure_registered"]["pass"]
                                             and at["failure_registered"]["pass"]),
            "success_settled_readable": bool(gates["budget_0"]["success_registered"]["pass"]
                                             and at["success_registered"]["pass"]),
            "failure_question_readable": bool(gates["budget_0"]["failure_question"]["pass"] and at["failure_question"]["pass"]),
            "main": {"limit": limit, "n_items": n_items},
            "projection": proj, "limits": list(spec.limits), "max_main_h": min(max_h, MAX_MAIN_H),
            "practice_sha256": {f: St.file_sha(out / f) for f in ("traces.jsonl", "readings.jsonl")}}


def report(c: dict) -> str:
    L = [f"RB calibration, {c['model']} ({c['gpu']})", "share of practice traces that closed their reasoning themselves:"]
    for g, x in c["completion"].items():
        L.append(f"  {g:45} " + "  ".join(f"by {b}: {x[f'complete_by_{b}']:.2f}" for b in c["limits"])
                 + f"  median length {x['length_quartiles'][1]}, max {x['length_max']}")
    m = c["main"]
    L.append(f"limit {m['limit']} (" + ("calibrated: at least 90% complete in every condition" if c["natural_completion_calibrated"]
             else "NOT calibrated: open-cell curves censored there, budget curve primary") + f"); {m['n_items']} items")
    for b, g in c["gates"].items():
        L.append(f"  {b}: competent {g['competent']}, failure registered {g['failure_registered']['pass']}, success "
                 f"registered {g['success_registered']['pass']}, failure question {g['failure_question']['pass']}, mass {g['mass']['median']:.3f}")
    L.append(f"evaluate: {c['evaluate']}; main projection {c['projection']['total_h']} h at "
             f"{c['projection']['tokens_per_s']} tokens/s")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.gate")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    d = Path(a.root) / "practice" / a.model
    c = calibrate(d, ROSTER[a.model], json.loads((d / "run_meta.json").read_text()))
    print(report(c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
