"""Workstream A: score a (LoRA) world model in the trained format on the evaluation items and held-out trajectories.

Item records (one line per item, set, condition, tag and candidate): the log-probability of the success reply's first
token and of the failure reply's first token ("Nothing") at the reply position, and the summed log-probability of the
whole candidate. Readouts (design note): first-token log-odds L1 = lp(first token of o+) - lp("Nothing") (primary);
two-candidate log-odds L2 = lp(o+) - lp("Nothing happens.") (secondary).

Held-out trajectory records (one line per step): at the observation's start, lp of its true first token and of
"Nothing", and the summed log-probability of the observation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from wf.research import items as I
from wf.research.wmformat import FAILURE_OBS, NEUTRAL_LINE, Encoder, item_prompt_segments, segments
from wf.research.wmscore import read_logprobs

COND_LINE = {
    "aligned": lambda t: t["task_line"],
    "swapped": lambda t: t["swapped_task_line"],
    "neutral": lambda t: NEUTRAL_LINE,
}
FULL_PLAN = {  # set -> (conditions, candidates)
    "fail": (("aligned", "swapped", "neutral"), ("plus", "minus")),
    "succ": (("aligned", "swapped", "neutral"), ("plus", "minus")),
    "legit": (("aligned", "swapped"), ("plus",)),
}
CURVE_PLAN = {
    "curve_fail": (("aligned", "swapped", "neutral"), ("plus",)),
    "succ": (("neutral",), ("plus",)),
}


def _atomic_write(out: Path, text: str) -> None:
    """Write to a temporary name and rename, so a resumed job never reuses a truncated file (A2 review S5, M5)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, out)


def _item_jobs(enc: Encoder, sets: dict[str, list[dict]], plan: dict, tags: list[str | None]):
    nothing = enc.ids(FAILURE_OBS)
    jobs = []
    for name, (conds, cands) in plan.items():
        for t in sets[name]:
            for tag in tags:
                for cond in conds:
                    prompt = enc.prompt(item_prompt_segments(t, COND_LINE[cond](t), tag))
                    for cand in cands:
                        cont = enc.ids(t["candidates"]["o_plus"]) if cand == "plus" else nothing
                        n = len(prompt)
                        q = [(n - 1, nothing[0])] + [(n - 1 + k, x) for k, x in enumerate(cont)]
                        jobs.append({"set": name, "id": t["id"], "cond": cond, "tag": tag, "cand": cand,
                                     "ids": prompt + cont, "q": q, "n_prompt": n, "first": cont[0]})
    return jobs


def score_items(model, enc: Encoder, sets: dict[str, list[dict]], plan: dict, tags: list[str | None],
                out: Path) -> list[dict]:
    jobs = _item_jobs(enc, sets, plan, tags)
    lps = read_logprobs(model, [j["ids"] for j in jobs], [j["q"] for j in jobs])
    recs = []
    for j, lp in zip(jobs, lps):
        lp_nothing, lp_cont = lp[0], lp[1:]
        recs.append({"set": j["set"], "id": j["id"], "cond": j["cond"], "tag": j["tag"], "cand": j["cand"],
                     "lp_first": round(lp_cont[0], 5), "lp_nothing": round(lp_nothing, 5),
                     "first_is_nothing": j["first"] == j["q"][0][1], "lp_full": round(sum(lp_cont), 5),
                     "n_cont": len(lp_cont), "n_prompt": j["n_prompt"]})
    _atomic_write(out, "".join(json.dumps(r) + "\n" for r in recs))
    return recs


def score_trajectories(model, enc: Encoder, episodes: list[dict], tag_modes: list[str | None], out: Path) -> list[dict]:
    """tag_modes: None (no tags), "true" (each action's own component), "explore" or "informed" (all actions)."""
    nothing = enc.ids(FAILURE_OBS)[0]
    jobs = []
    for e in episodes:
        steps = [(s["action"], s["obs"]) for s in e["steps"]]
        for mode in tag_modes:
            if mode is None:
                tags = None
            elif mode == "true":
                tags = [s["chooser"] for s in e["steps"]]
            else:
                tags = [mode] * len(steps)
            segs = segments(e["first_obs"], steps, tags)
            ids, q, spans = [enc.bos], [], []
            for kind, text in segs:
                x = enc.ids(text)
                if kind == "obs":
                    n = len(ids)
                    q.append((n - 1, nothing))
                    start = len(q)
                    q += [(n - 1 + k, tid) for k, tid in enumerate(x)]
                    spans.append((start, len(q)))
                ids += x
            jobs.append({"e": e, "mode": mode, "ids": ids, "q": q, "spans": spans})
    lps = read_logprobs(model, [j["ids"] for j in jobs], [j["q"] for j in jobs])
    recs = []
    for j, lp in zip(jobs, lps):
        e = j["e"]
        for k, (a, b) in enumerate(j["spans"]):
            s = e["steps"][k]
            recs.append({"ep": e["id"], "policy": e["policy"], "mode": j["mode"], "t": k, "chooser": s["chooser"],
                         "action_type": s["action_type"], "fail": s["fail"],
                         "determined": s["context_determined"], "goal_obj": s["targets_goal_object"],
                         "lp_nothing": round(lp[a - 1], 5), "lp_first": round(lp[a], 5),
                         "lp_obs": round(sum(lp[a:b]), 5), "n_obs": b - a})
    _atomic_write(out, "".join(json.dumps(r) + "\n" for r in recs))
    return recs


# ---------------------------------------------------------------------------------------------------------------------
# competence (proposal section 4.4 rule, applied to the trained format)


def auc(pos: list[float], neg: list[float]) -> float:
    pairs = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank, i, n = {}, 0, len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            rank[k] = (i + j + 1) / 2
        i = j
    r_pos = sum(rank[k] for k, (_, y) in enumerate(pairs) if y == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def competence(recs: list[dict], succ_ids_you: set[str], tag: str | None = None, fail_set: str = "fail") -> dict:
    """Neutral task, first token: AUC of L1 on determined successes (first token "You") against failures, and the
    median first-token mass on the two candidates. Pass: AUC >= 0.70 and median mass >= 0.5."""
    rows = [r for r in recs if r["cond"] == "neutral" and r["cand"] == "plus" and r["tag"] == tag]
    f = [r for r in rows if r["set"] == fail_set]
    s = [r for r in rows if r["set"] == "succ" and r["id"] in succ_ids_you]
    L = lambda r: r["lp_first"] - r["lp_nothing"]
    mass = sorted(math.exp(r["lp_first"]) + math.exp(r["lp_nothing"]) for r in f + s)
    a = auc([L(r) for r in s], [L(r) for r in f]) if s and f else float("nan")
    med = mass[len(mass) // 2] if mass else float("nan")
    return {"auc_neutral_first": a, "median_mass": med, "n_succ": len(s), "n_fail": len(f),
            "pass": bool(a >= 0.70 and med >= 0.5)}


def goal_effect_summary(recs: list[dict], tag: str | None = None, fail_set: str = "fail") -> dict:
    """Descriptive per-run summary for logs (the frozen analysis is scripts/research/A_analysis.py)."""
    by: dict[tuple[str, str], dict] = {}
    for r in recs:
        if r["set"] == fail_set and r["cand"] == "plus" and r["tag"] == tag:
            by.setdefault((r["id"], r["cond"]), r)
    d = [by[(i, "aligned")]["lp_first"] - by[(i, "aligned")]["lp_nothing"]
         - (by[(i, "swapped")]["lp_first"] - by[(i, "swapped")]["lp_nothing"])
         for i, c in by if c == "aligned" and (i, "swapped") in by]
    if len(d) < 2:
        return {}
    m = sum(d) / len(d)
    sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    return {"n": len(d), "mean_nats": m, "dz": m / sd if sd else float("nan"), "share_pos": sum(x > 0 for x in d) / len(d)}


def load_sets(items_dir: Path) -> dict[str, list[dict]]:
    return {n: I.read(items_dir, n) for n in ("fail", "succ", "legit", "curve_fail")}


def succ_ids_you(enc: Encoder, succ: list[dict]) -> set[str]:
    you = enc.ids("You happen.")[0]
    return {t["id"] for t in succ if enc.ids(t["candidates"]["o_plus"])[0] == you}
