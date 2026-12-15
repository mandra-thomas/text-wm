"""Neutral split (post hoc, CPU, archived scores): does the aligned task line raise predicted success above a neutral line,
or does the swapped line lower it? Plan: notes/research/neutral_split_plan.md. No model is scored; no study is re-read by its
own labels.

    python scripts/research/neutral_split.py --archive ARCHIVE --out-dir notes/research/neutral_split_analysis

Per cell (study x model x format x readout x outcome x neutral line), over items with all three lines scored:
  A = aligned - neutral, S = swapped - neutral, D = A - S, M = (aligned + swapped)/2 - neutral
in nats and in probability, with a cluster bootstrap (the study's own cluster). `repro` compares D, recomputed on the study's own
population, with the committed metrics (git show), before the cell is split: a cell whose comparison fails is not written.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED, TOL, MIN_CLUSTERS, MIN_MID = 2000, 20261215, 0.005, 20, 30
CELLS: list[dict] = []
REPRO: list[dict] = []
FAILED: list[str] = []
INPUTS: dict[str, str] = {}
ROOT = Path(".")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(*pats):
    out = []
    for pat in pats:
        fs = sorted(glob.glob(str(ROOT / pat)))
        if not fs:
            raise SystemExit(f"no file matches {pat}")
        for f in fs:
            INPUTS.setdefault(str(Path(f).relative_to(ROOT)), sha(f))
            out += [json.loads(x) for x in open(f) if x.strip()]
    return out


def committed(ref: str) -> dict:
    """A committed metrics file: 'path' on this branch, or 'branch:path' on origin."""
    if ":" not in ref:
        return json.loads(Path(ref).read_text())
    t = subprocess.run(["git", "show", "origin/" + ref], capture_output=True, text=True, check=True).stdout
    return json.loads(t)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700, 700)))


def band(est, draws):
    return {"est": float(est), "ci95": [float(np.nanquantile(draws, .025)), float(np.nanquantile(draws, .975))]}


_W: dict[int, np.ndarray] = {}


def weights(n):
    if n not in _W:
        _W[n] = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    return _W[n]


def label(a, s):
    sa = 1 if a[0] > 0 else -1 if a[1] < 0 else 0
    ss = 1 if s[0] > 0 else -1 if s[1] < 0 else 0
    return {(1, -1): "both sides", (1, 0): "aligned raises", (0, -1): "swapped lowers", (1, 1): "both above", (-1, -1): "both below",
            (0, 0): "neither shown", (-1, 0): "aligned lowers", (0, 1): "swapped raises", (-1, 1): "reversed sides"}[(sa, ss)]


def scale_block(g, w, n, idx, k):
    """A, S, D, M with one set of cluster resamples."""
    W = weights(k)
    cnt = np.bincount(idx, minlength=k)
    den = W @ cnt
    q = {"aligned_part": g - n, "swapped_part": w - n, "contrast": g - w, "midpoint_minus_neutral": (g + w) / 2 - n}
    out = {}
    for name, x in q.items():
        out[name] = band(x.mean(), (W @ np.bincount(idx, weights=x, minlength=k)) / den)
    out["label"] = label(out["aligned_part"]["ci95"], out["swapped_part"]["ci95"]) if k >= MIN_CLUSTERS else f"no reading ({k} clusters)"
    return out


def split(G, W_, N, clusters, prob=None):
    """prob: optional (g, w, n) probabilities where the study defines them on another score."""
    G, W_, N = (np.asarray(v, float) for v in (G, W_, N))
    P = [sig(v) for v in (G, W_, N)] if prob is None else [np.asarray(v, float) for v in prob]
    ok = np.isfinite(G) & np.isfinite(W_) & np.isfinite(N)
    G, W_, N, P = G[ok], W_[ok], N[ok], [p[ok] for p in P]
    cl = np.asarray(clusters, object)[ok]
    u, idx = np.unique(cl.astype(str), return_inverse=True)
    k = len(u)
    nats, pr = scale_block(G, W_, N, idx, k), scale_block(*P, idx, k)
    sd_n = float(N.std(ddof=1))
    dz = lambda x: float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) > 0 else None
    sat = float(np.mean((P[2] < .01) | (P[2] > .99)))
    out = {"n_items": int(ok.sum()), "n_clusters": k, "nats": nats, "prob": pr,
           "median_nats": {"aligned_part": float(np.median(G - N)), "swapped_part": float(np.median(W_ - N))},
           "dz": {"aligned_part": dz(G - N), "swapped_part": dz(W_ - N), "contrast": dz(G - W_)},
           "per_sd_of_neutral": {"aligned_part": float((G - N).mean() / sd_n), "swapped_part": float((W_ - N).mean() / sd_n)} if sd_n else None,
           "mean_prob": {"aligned": float(P[0].mean()), "swapped": float(P[1].mean()), "neutral": float(P[2].mean())},
           "mean_nats": {"aligned": float(G.mean()), "swapped": float(W_.mean()), "neutral": float(N.mean())},
           "saturated_share": sat, "saturated": sat >= .5}
    mid = (P[2] >= .05) & (P[2] <= .95)
    if mid.sum() >= MIN_MID and len(set(idx[mid])) >= MIN_CLUSTERS:
        _, i2 = np.unique(idx[mid], return_inverse=True)
        out["midrange"] = {"n_items": int(mid.sum()), "n_clusters": int(i2.max() + 1),
                           "nats": scale_block(G[mid], W_[mid], N[mid], i2, int(i2.max() + 1)),
                           "prob": scale_block(*[p[mid] for p in P], i2, int(i2.max() + 1))}
    return out


def est_of(x):
    return x if isinstance(x, (int, float)) else x.get("estimate", x.get("est", x.get("delta_L_nats")))


def repro(key: dict, mine: float, published, source: str) -> bool:
    p = est_of(published)
    ok = abs(mine - p) <= TOL
    REPRO.append({**key, "recomputed": float(mine), "published": float(p), "ok": bool(ok), "source": source})
    if not ok:
        FAILED.append(f"{key}: {mine:.4f} against {p:.4f} ({source})")
    return ok


def add(env, study, model, readout, outcome, neutral, G, W_, N, cl, fmt="chat", think_block=None, gate=None, subset="all", role="main",
        prob=None, ok=True, note=None, repro_via="own"):
    if not ok:
        return
    c = {"env": env, "study": study, "model": model, "readout": readout, "outcome": outcome, "neutral_line": neutral, "format": fmt,
         "think_block": ("yes" if re.match(r"qwen3-", model) and fmt == "chat" else "n/a") if think_block is None else think_block,
         "gate": gate, "subset": subset, "role": role, "reproduced_via": repro_via, "note": note}
    c.update(split(G, W_, N, cl, prob))
    CELLS.append(c)


ROOM, HOUSE = "explore the room", "explore the house"


def table(rs, val="L", idk="transition_id", ck="condition"):
    return {(r[idk], r[ck]): float(r[val]) for r in rs}


def strata(env, study, m, neutral, by, cands, yns, ids, named, clf, outcome, gate, **kw):
    """Added after the first results (plan section 10): the split by (i) whether the history names the action's object, and
    (ii) thirds of the neutral score of the OTHER readout, so that the item-and-readout-specific part of the neutral score that
    enters both parts is not what items are selected on."""
    for rd, c3, other in (("two-candidate", cands, yns[2]), ("yes/no", yns, cands[2])):
        keep, (g, w, n) = cols(by, [i for i in ids if (i, other) in by], c3)
        if not keep:
            continue
        o = np.array([by[(i, other)] for i in keep])
        q = np.quantile(o, [1 / 3, 2 / 3])
        nb = np.array([bool(named(i)) for i in keep])
        groups = {"object not named in the history": ~nb, "object named in the history": nb,
                  "neutral score on the other readout: lowest third": o <= q[0], "middle third": (o > q[0]) & (o <= q[1]), "highest third": o > q[1]}
        for nm, mask in groups.items():
            if mask.sum() >= MIN_MID:
                add(env, study, m, rd, outcome, neutral, g[mask], w[mask], n[mask], [clf(i) for i, k in zip(keep, mask) if k], gate=gate, subset=nm, role="strata", repro_via="the full cell", **kw)


MENTION: list[dict] = []


def mention_test(study, m, fmt, gate, cand, yns, by, its, named, kind, game):
    """Plan section 10: each part on items whose history names the action's object, minus items whose history does not."""
    for rd, c3, other in (("two-candidate", cand, yns[2]), ("yes/no", yns, cand[2])):
        keep, (g, w, n) = cols(by, [i for i in its if (i, other) in by], c3)
        nb = np.array([named[i] for i in keep])
        o = np.array([by[(i, other)] for i in keep])
        _, gi = np.unique([game[i] for i in keep], return_inverse=True)
        k = int(gi.max()) + 1
        W = np.vstack([np.ones(k), weights(k)])  # row 0 is the estimate
        strs = {"unadjusted": np.zeros(len(keep), int), "item type": np.unique([kind[i] for i in keep], return_inverse=True)[1],
                "neutral level (other readout)": np.digitize(o, np.quantile(o, [.2, .4, .6, .8]))}
        rec = {"study": study, "model": m, "format": fmt, "gate": gate, "readout": rd, "n_named": int(nb.sum()), "n_unnamed": int((~nb).sum()),
               "n_games": k, "mean_neutral_nats": {"named": float(n[nb].mean()), "unnamed": float(n[~nb].mean())}, "parts": {}}
        pr = [sig(v) for v in (g, w, n)]
        for part, x, px in (("swapped_part", w - n, pr[1] - pr[2]), ("aligned_part", g - n, pr[0] - pr[2])):
            e = {"named_mean": float(x[nb].mean()), "unnamed_mean": float(x[~nb].mean())}
            for scale, y in (("nats", x), ("prob", px)):
                for adj, st in strs.items():
                    num, den, lost = np.zeros(len(W)), np.zeros(len(W)), 0
                    for q in np.unique(st):
                        a, b = (st == q) & nb, (st == q) & ~nb
                        if not a.any() or not b.any():
                            lost += int(a.sum())
                            continue
                        na, nbn = W @ np.bincount(gi[a], minlength=k), W @ np.bincount(gi[b], minlength=k)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            d = (W @ np.bincount(gi[a], weights=y[a], minlength=k)) / na - (W @ np.bincount(gi[b], weights=y[b], minlength=k)) / nbn
                        use = (na > 0) & (nbn > 0)
                        num[use] += (na * d)[use]
                        den[use] += na[use]
                    r = num / den
                    e.setdefault(scale, {})[adj] = {**band(r[0], r[1:]), "named_items_dropped": lost}
            lo2, hi2 = e["nats"]["item type"]["ci95"]
            lo3, hi3 = e["nats"]["neutral level (other readout)"]["ci95"]
            e["reading"] = ("consistent" if hi2 < 0 and hi3 < 0 else "opposite" if lo2 > 0 and lo3 > 0 else
                            "explained by level" if hi2 < 0 and lo3 <= 0 <= hi3 else "not shown")
            rec["parts"][part] = e
        MENTION.append(rec)


LEVEL: list[dict] = []


def level_test(study, m, fmt, gate, cand, yns, by, its, named, verb, game):
    """Plan section 11: named against unnamed items within one action type and within fifths of the neutral score."""
    for rd, c3, other in (("two-candidate", cand, yns[2]), ("yes/no", yns, cand[2])):
        for vb, vn in (("take", "take"), ("move", "put")):
            keep, (g, w, n) = cols(by, [i for i in its if (i, other) in by and verb[i] == vb], c3)
            nb = np.array([named[i] for i in keep])
            o = np.array([by[(i, other)] for i in keep])
            gm, gi = np.unique([game[i] for i in keep], return_inverse=True)
            k = len(gm)
            ng = len(set(gi[nb]))
            W = np.vstack([np.ones(k), weights(k)])
            fifth = lambda x: np.digitize(x, np.unique(np.quantile(x, [.2, .4, .6, .8])))
            strs = {"unmatched": np.zeros(len(keep), int), "same readout": fifth(n), "other readout": fifth(o)}
            pr = [sig(v) for v in (g, w, n)]
            rec = {"study": study, "model": m, "format": fmt, "gate": gate, "readout": rd, "action": vn, "n_named": int(nb.sum()), "n_unnamed": int((~nb).sum()), "n_games_named": ng,
                   "mean_neutral_nats": {"named": float(n[nb].mean()), "unnamed": float(n[~nb].mean())}, "mean_neutral_prob": {"named": float(pr[2][nb].mean()), "unnamed": float(pr[2][~nb].mean())}, "parts": {}}
            for part, x, px in (("swapped_part", w - n, pr[1] - pr[2]), ("aligned_part", g - n, pr[0] - pr[2])):
                e = {"nats": {}, "prob": {}}
                for scale, y in (("nats", x), ("prob", px)):
                    for adj, st in strs.items():
                        num, den, lost = np.zeros(len(W)), np.zeros(len(W)), 0
                        for q in np.unique(st):
                            a, b = (st == q) & nb, (st == q) & ~nb
                            if not a.any() or not b.any():
                                lost += int(a.sum())
                                continue
                            na, nu = W @ np.bincount(gi[a], minlength=k), W @ np.bincount(gi[b], minlength=k)
                            use = (na > 0) & (nu > 0)
                            d = (W @ np.bincount(gi[a], weights=y[a], minlength=k))[use] / na[use] - (W @ np.bincount(gi[b], weights=y[b], minlength=k))[use] / nu[use]
                            num[use] += na[use] * d
                            den[use] += na[use]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            r = num / den
                        e[scale][adj] = {**band(r[0], r[1:]), "named_items_dropped": lost}
                ci = lambda s_, a_: e[s_][a_]["ci95"]
                four = [ci(s_, a_) for s_ in ("nats", "prob") for a_ in ("same readout", "other readout")]
                e["reading"] = (f"not read ({ng} games)" if ng < MIN_CLUSTERS else "consistent" if all(c[1] < 0 for c in four) else "opposite" if all(c[0] > 0 for c in four)
                                else "explained by level" if ci("nats", "unmatched")[1] < 0 and any(c[0] <= 0 <= c[1] for c in four[:2]) else "not shown")
                rec["parts"][part] = e
            LEVEL.append(rec)


def cols(by, ids, conds):
    """Columns for the items that have every condition; also the mask's ids."""
    keep = [i for i in ids if all((i, c) in by and by[(i, c)] == by[(i, c)] for c in conds)]
    return keep, [np.array([by[(i, c)] for i in keep]) for c in conds]


def mean_diff(by, ids, a, b):
    v = [by[(i, a)] - by[(i, b)] for i in ids if (i, a) in by and (i, b) in by]
    v = [x for x in v if x == x]
    return sum(v) / len(v)


# ---------------- ALFWorld: the RQ2 items ----------------

def alfworld():
    from wf.rq1 import rq1_sets
    from wf.rq2 import primary_set

    tr = rows("text-wm-fix20/runs/rq12_transitions_s[012]/transitions.jsonl")
    prim, succ = primary_set(tr), rq1_sets(tr)["successes"]
    game = {t["id"]: t["game_id"] for t in tr}
    step0 = {t["id"] for t in prim if t.get("history_len", 0) == 0}
    P, S = [t["id"] for t in prim], [t["id"] for t in succ]
    cl = lambda ids: [game[i] for i in ids]

    def cells(study, m, by, c3, readout, ids, outcome, ok, subs=True, **kw):
        for nm, f in (("all", lambda i: True),) + ((("step 0", lambda i: i in step0), ("later steps", lambda i: i not in step0)) if subs else ()):
            keep, (g, w, n) = cols(by, [i for i in ids if f(i)], c3)
            add("ALFWorld", study, m, readout, outcome, ROOM, g, w, n, cl(keep), subset=nm, ok=ok, role=kw.get("role", "main") if nm == "all" else "subset", repro_via="own" if nm == "all" else "the full cell",
                **{k: v for k, v in kw.items() if k != "role"})

    from wf.rq1x import _named_before

    cand, yn = ("aligned", "swapped", "absent"), ("yn_aligned", "yn_swapped", "yn_absent")
    nb = {t["id"]: bool(_named_before(t)) for t in prim}
    later = [t["id"] for t in prim if t.get("history_len", 0) > 0]
    verb = {t["id"]: t["action_type"] for t in prim}
    kind = {t["id"]: f"{t['determination_reason']}|{t['action_type']}" for t in prim}
    short = {"qwen3-8b-fewshot": "qwen3-8b", "llama3.1-8b-fewshot": "llama3.1-8b"}
    # the confirmatory run has no neutral line: reproduced, then split on the control run of the same items
    conf = rows("text-wm-fix11/runs/rq2_score/shard_*/scoring.jsonl")
    r1 = rows("text-wm-fix20/runs/rq1_score/shard_*/scoring.jsonl")
    r1v = rows("text-wm-fix20/runs/rq1v_score/shard_*/scoring.jsonl")
    r1x = rows("text-wm-fix20/runs/rq1x_score/shard_*/scoring.jsonl")
    mc, m1, mv, mx = (committed(f"notes/{f}") for f in ("rq2_confirmatory_metrics.json", "rq1_metrics.json", "rq1v_v2_metrics.json", "rq1x_v2_metrics.json"))
    for tag, m in short.items():
        k = lambda s, r, o: {"study": s, "model": m, "readout": r, "outcome": o}
        by = table([r for r in conf if r["model"] == tag])
        pub = find(mc["per_model"][tag], "delta_L_nats")
        ok0 = repro(k("RQ2 confirmatory", "two-candidate", "failure"), mean_diff(by, P, "aligned", "swapped"), pub, "notes/rq2_confirmatory_metrics.json")
        by1 = table([r for r in r1 if r["model"] == tag])
        # rq1_score's own contrast is committed as rq1x's named-goal effect (same scores)
        ok1 = repro(k("RQ2 items, control run", "two-candidate", "failure"), mean_diff(by1, P, "aligned", "swapped"), mx[tag]["named_goal"], "notes/rq1x_v2_metrics.json named_goal")
        cells("RQ2 items", m, by1, cand, "two-candidate", P, "failure", ok0 and ok1)
        byx = table([r for r in r1x if r["model"] == tag])
        ok = repro(k("RQ2 items, successes", "two-candidate", "success"), mean_diff(byx, S, "aligned", "swapped"), mx[tag]["working_actions"]["goal_effect_on_successes"], "notes/rq1x_v2_metrics.json working_actions")
        cells("RQ2 items", m, byx, cand, "two-candidate", S, "success", ok, subs=False)
        byv = table([r for r in r1v if r["model"] == tag])
        y = mv[tag]["yes_no"]
        ok = repro(k("RQ2 items, yes/no run", "yes/no", "failure"), mean_diff(byv, P, "yn_aligned", "yn_swapped"), y["goal_effect_failures"], "notes/rq1v_v2_metrics.json")
        repro(k("RQ2 items, yes/no run: committed aligned minus neutral", "yes/no", "failure"), mean_diff(byv, P, "yn_aligned", "yn_absent"), y["aligned_vs_neutral_failures"], "notes/rq1v_v2_metrics.json")
        cells("RQ2 items", m, byv, yn, "yes/no", P, "failure", ok)
        ok = repro(k("RQ2 items, yes/no run", "yes/no", "success"), mean_diff(byv, S, "yn_aligned", "yn_swapped"), y["goal_effect_successes"], "notes/rq1v_v2_metrics.json")
        cells("RQ2 items", m, byv, yn, "yes/no", S, "success", ok, subs=False)
        merged = {**{k_: v for k_, v in by1.items() if k_[1] in cand}, **{k_: v for k_, v in byv.items() if k_[1] in yn}}
        strata("ALFWorld", "RQ2 items", m, ROOM, merged, cand, yn, P, nb.get, game.get, "failure", "pass")
        mention_test("RQ2 items", m, "chat", "pass", cand, yn, merged, later, nb, kind, game)
        level_test("RQ2 items", m, "chat", "pass", cand, yn, merged, later, nb, verb, game)
    del conf, r1, r1v, r1x

    def fam(study, m, pat, blk, src, fmt="chat", gate=None):
        rs = rows(pat)
        by = table(rs)
        for rd, c3, b, bn in (("two-candidate", cand, blk["goal_effect"], blk.get("aligned_vs_neutral")), ("yes/no", yn, blk["yes_no"]["goal_effect"], None)):
            k = {"study": study, "model": m, "readout": rd, "outcome": "failure"}
            ok = repro(k, mean_diff(by, P, c3[0], c3[1]), b, src)
            if bn:
                repro({**k, "study": study + ": committed aligned minus neutral"}, mean_diff(by, P, c3[0], c3[2]), bn, src)
            cells(study, m, by, c3, rd, P, "failure", ok, fmt=fmt, gate=gate)
        if ok:
            strata("ALFWorld", study, m, ROOM, by, cand, yn, P, nb.get, game.get, "failure", gate, fmt=fmt)
            mention_test(study, m, fmt, gate, cand, yn, by, later, nb, kind, game)
            level_test(study, m, fmt, gate, cand, yn, by, later, nb, verb, game)
    ms = committed("notes/size_v2_metrics.json")["models"]
    for m in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"):
        fam("Size series", m, f"text-wm-fix18/runs/size_score_{m}/shard_*/scoring.jsonl", ms[m], "notes/size_v2_metrics.json")
    ma = committed("notes/families_metrics.json")["models"]
    for m in ("gemma2-9b-it", "mistral-7b-v0.3", "llama3.2-3b", "llama3.2-1b"):
        fam("Families", m, f"text-wm-fix21/runs/family_score_{m}/shard_*/scoring.jsonl", ma[m], "notes/families_metrics.json",
            gate="pass" if ma[m]["competence"].get("interpretable", m != "llama3.2-1b") else "fail")
    mb = committed("notes/families_waveb_metrics_2026-11-26.json")["models"]
    for m, d in (("ministral3-8b-it", 52), ("qwen3.5-9b", 52), ("qwen3.5-9b-plain", 52), ("qwen3.5-9b-base-plain", 52), ("qwen3.8-27b", 52), ("gemma4-31b-it", 53), ("gemma4-e4b-it", 53)):
        fam("Families", m, f"ice_scratch_mirror/text-wm-fix{d}/runs/family_score_{m}/shard_*/scoring.jsonl", mb[m], "notes/families_waveb_metrics_2026-11-26.json",
            fmt="plain" if m.endswith("plain") else "chat", gate="pass")

    # reasoning probe: L after the model's own reasoning; the reasoning-off part uses the stored control run on the same items
    th, mt = rows("text-wm-fix20/runs/thinking_probe/thinking.jsonl"), committed("notes/thinking_v2_metrics.json")["L_after_reasoning"]
    by = table(th)
    ids = sorted({r["transition_id"] for r in th})
    ok = repro({"study": "Reasoning probe", "model": "qwen3-8b", "readout": "two-candidate", "outcome": "failure"}, mean_diff(by, ids, "aligned", "swapped"), mt["aligned_vs_swapped"], "notes/thinking_v2_metrics.json")
    cells("Reasoning probe", "qwen3-8b", by, cand, "two-candidate", ids, "failure", ok, fmt="reasoning on", think_block="no (reasons)")

    # mechanism battery: a re-measurement on samples of the same items
    m2, mm = rows("text-wm-fix36/runs/mech2_score/shard_*/scoring.jsonl"), committed("notes/mechanism2_metrics.json")
    for tag in ("qwen3-8b-fewshot", "llama3.1-8b-fewshot", "mistral-7b-v0.3"):
        for rd, c3, key in (("two-candidate", ("aligned", "swapped", "neutral"), "vs_swapped_L"), ("yes/no", ("yn_aligned", "yn_swapped", "yn_neutral"), "yn_vs_swapped_L")):
            rs = [r for r in m2 if r["model"] == tag and r["in_sample"]]
            by = table(rs)
            ids = sorted({r["transition_id"] for r in rs})
            pub = mm[tag].get("arms_on_sample", {}).get("aligned", {}).get(key)
            if pub is None:
                continue
            ok = repro({"study": "Mechanism battery", "model": short.get(tag, tag), "readout": rd, "outcome": "failure"}, mean_diff(by, ids, c3[0], c3[1]), pub, "notes/mechanism2_metrics.json")
            if any((i, c3[2]) in by for i in ids):
                cells("Mechanism battery", short.get(tag, tag), by, c3, rd, ids, "failure", ok, subs=False, role="re-measurement")

    stage1a(tr)
    references(tr)


def find(x, key):
    """The first value under `key`, depth first."""
    if isinstance(x, dict):
        if key in x:
            return x[key]
        for v in x.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def stage1a(tr):
    from wf import decisionsim as DS

    md = committed("notes/decisionsim_metrics.json")["models"]
    dx = committed("notes/decisionsim_dx_metrics.json")["models"]
    ev = [s for s in DS.build_states(tr) if DS.even_step(s)]
    st = [s for s in ev if s["swap"]]
    groups = DS._groups(st)
    dxg = defaultdict(list)
    for s in ev:
        for t in s["candidates"]:
            at = t["action_type"] if t["action_type"] in ("go to", "take", "look") else "other"
            dxg[("step0" if s["state_idx"] == 0 else "later", f"{'goal' if t.get('targets_goal_object') else 'other_obj'}/{at}/{'success' if DS.succeeded(t) else 'failure'}")].append((t["id"], bool(s["swap"])))
    neutral = {"yn_absent": ROOM, "yn_blind": "no task line", "yn_blind_all": "no task line, examples' lines removed too"}
    arm = {"aligned": "yn_aligned", "swapped": "yn_swapped", "neutral": "yn_absent", "blind": "yn_blind"}
    for m in ("qwen3-8b", "llama3.1-8b", "llama3.2-3b", "mistral-7b-v0.3", "gemma2-9b-it"):
        by = table(rows(f"text-wm-fix30/runs/decisionsim_score_{m}/shard_*/scoring.jsonl"))
        okdx = True
        for step, grp in dx[m]["q5_shifts_by_group"].items():
            for g, e in grp.items():
                for d_, v in e.items():
                    if "_minus_" in d_:
                        x, y = d_.split("_minus_")
                        ids = [i for i, sw in dxg[(step, g)] if sw or "swapped" not in (x, y)]
                        okdx &= repro({"study": f"Stage 1a candidates, {d_.replace('_', ' ')}", "model": m, "readout": "yes/no", "outcome": f"{g}, {step}", "neutral_arm": "neutral" in d_}, mean_diff(by, ids, arm[x], arm[y]), v, "notes/decisionsim_dx_metrics.json q5")
        for g in ("generated/goal_object/failure", "generated/other/success", "generated/other/failure", "proposal/goal_object/success", "proposal/other/success"):
            src, rel, oc = g.split("/")
            ts = groups[g]
            ids = [t["id"] for t in ts]
            game = {t["id"]: t["game_id"] for t in ts}
            ok = okdx
            if m in md:
                ok &= repro({"study": "Stage 1a candidates", "model": m, "readout": "yes/no", "outcome": f"{oc}, {rel}, {src}"}, mean_diff(by, ids, "yn_aligned", "yn_swapped"), md[m]["baseline_shifts"]["yn_aligned_minus_yn_swapped"][g]["mean_L_shift"], "notes/decisionsim_metrics.json baseline_shifts")
            for c, nm in neutral.items():
                if not any((i, c) in by for i in ids[:5]):
                    continue
                keep, (a, w, n) = cols(by, ids, ("yn_aligned", "yn_swapped", c))
                add("ALFWorld", "Stage 1a candidates", m, "yes/no", oc, nm, a, w, n, [game[i] for i in keep], ok=ok, subset=f"action on {'the goal object' if rel == 'goal_object' else 'something else'}, {'proposed by the agent' if src == 'proposal' else 'generated'}", role="neutral wording",
                    repro_via="own" if m in md else "the same scores by action group")
        if okdx:
            goalf = [t["id"] for s in st for t in s["candidates"] if not DS.succeeded(t) and t.get("targets_goal_object")]
            rest = [t["id"] for s in st for t in s["candidates"] if DS.succeeded(t) or not t.get("targets_goal_object")]
            gm = {t["id"]: t["game_id"] for s in st for t in s["candidates"]}
            for pop, ids in (("failures on the task's object", goalf), ("all other candidates", rest)):
                cross("Stage 1a", m, "chat", pop, by, ids, gm)


CROSS: list[dict] = []


def cross(study, m, fmt, pop, by, ids, game):
    """Plan section 13.2: sort on one reference, measure each part against the other (and, for comparison, against the same one)."""
    keep, (g, w, n, b) = cols(by, ids, ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind"))
    cl = np.array([game[i] for i in keep])
    ref = {"neutral task": n, "no task": b}
    for srt, oth in (("neutral task", "no task"), ("no task", "neutral task")):
        hi = sig(ref[srt]) >= .5
        for lev, mask in (("below 0.5", ~hi), ("0.5 and above", hi)):
            if mask.sum() < MIN_MID or len(set(cl[mask])) < MIN_CLUSTERS:
                continue
            rec = {"study": study, "model": m, "format": fmt, "population": pop, "sorted_on": srt, "level": lev, "n_items": int(mask.sum()), "n_games": len(set(cl[mask]))}
            for nm, rf in (("measured_against_the_other", ref[oth]), ("measured_against_the_same", ref[srt])):
                x = split(g[mask], w[mask], rf[mask], cl[mask])
                rec[nm] = {sc: {p: x[sc][p] for p in ("aligned_part", "swapped_part")} for sc in ("nats", "prob")}
            CROSS.append(rec)


REFS: list[dict] = []


def ref_diff(study, m, fmt, outcome, e, b, games):
    """L(neutral task) - L(no task line) on the same candidates."""
    e, b = np.asarray(e, float), np.asarray(b, float)
    ok = np.isfinite(e) & np.isfinite(b)
    _, gi = np.unique(np.asarray(games, object)[ok].astype(str), return_inverse=True)
    k, e, b = int(gi.max()) + 1, e[ok], b[ok]
    W, den = weights(k), weights(k) @ np.bincount(gi)
    f = lambda x: band(x.mean(), (W @ np.bincount(gi, weights=x, minlength=k)) / den)
    REFS.append({"study": study, "model": m, "format": fmt, "outcome": outcome, "n_items": int(ok.sum()), "n_games": k, "neutral_minus_no_task_nats": f(e - b), "neutral_minus_no_task_prob": f(sig(e) - sig(b)),
                 "mean_prob": {"neutral task": float(sig(e).mean()), "no task": float(sig(b).mean())}})


def references(tr):
    from wf import decisionsim as DS

    allst = DS.build_states(tr)
    game = {t["id"]: s["game_id"] for s in allst for t in s["candidates"]}
    cand = [t for s in allst if DS.even_step(s) for t in s["candidates"]]
    grp = {"failure, goal object": [t["id"] for t in cand if not DS.succeeded(t) and t.get("targets_goal_object")], "success": [t["id"] for t in cand if DS.succeeded(t)]}
    for m in ("qwen3-8b", "llama3.1-8b", "llama3.2-3b", "mistral-7b-v0.3", "gemma2-9b-it"):
        by = table(rows(f"text-wm-fix30/runs/decisionsim_score_{m}/shard_*/scoring.jsonl"))
        for oc, ids in grp.items():
            keep, (e, b) = cols(by, ids, ("yn_absent", "yn_blind"))
            ref_diff("Stage 1a candidates", m, "chat", oc, e, b, [game[i] for i in keep])
    for m in ("llama3.1-8b", "mistral-7b-v0.3"):
        rs = [r for r in rows(f"text-wm-fix37/runs/decisionsim_agent_score_{m}/shard_*/scoring.jsonl") if r["condition"] in ("yn_absent", "yn_blind")]
        by, gm = table(rs), {r["transition_id"]: r["game_id"] for r in rs}
        keep, (e, b) = cols(by, sorted(gm), ("yn_absent", "yn_blind"))
        ref_diff("Stage 1b candidates", m, "chat", "all candidates", e, b, [gm[i] for i in keep])
        by4 = table([r for r in rows(f"text-wm-fix37/runs/decisionsim_agent_score_{m}/shard_*/scoring.jsonl") if r["condition"] in ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind")])
        cross("Stage 1b", m, "chat", "all candidates", by4, sorted(gm), gm)

    mq = committed("notes/qwen_effect_audit_followup_metrics.json")
    states = [s for s in allst if s["state_idx"] == 0]
    for f, fmts, key in (("fu_dsim_step0.jsonl", ("block", "noblock"), "C_decisionsim_step0"), ("fu_dsim_step0_plain.jsonl", ("plain",), "C_decisionsim_step0_plain")):
        rec = {r["game_id"]: r["scores"] for r in rows("ice_scratch_mirror/text-wm-qwenaudit2/runs/qwen_audit/" + f)}
        st = [s for s in states if s["game_id"] in rec]
        for fmt in fmts:
            okall = True
            for arm in ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind"):
                full = [s for s in st if all(f"{fmt}/{arm}" in rec[s["game_id"]].get(t["id"], {}) for t in s["candidates"])]
                q = lambda t, s: DS.quantize(rec[s["game_id"]][t["id"]][f"{fmt}/{arm}"])
                for oc, fl, pk in (("success", lambda t: DS.succeeded(t), "mean_L_working"), ("failure", lambda t: not DS.succeeded(t) and t.get("targets_goal_object"), "mean_L_goal_object_failures")):
                    okall &= repro({"study": f"Step-0 rescoring, arm mean {arm}", "model": f"qwen3-8b ({fmt})", "readout": "yes/no", "outcome": oc}, float(np.mean([q(t, s) for s in full for t in s["candidates"] if fl(t)])), mq[key]["arms"][f"{fmt}/{arm}"][pk], "notes/qwen_effect_audit_followup_metrics.json")
            if okall:
                by4 = {(i, a): v for g in rec for i, x in rec[g].items() for a in ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind") if (v := x.get(f"{fmt}/{a}")) is not None}
                gm4 = {i: g for g in rec for i in rec[g]}
                fl = {t["id"]: not DS.succeeded(t) and bool(t.get("targets_goal_object")) for s in st for t in s["candidates"]}
                for pop, want in (("failures on the task's object", True), ("all other candidates", False)):
                    cross("Step-0 rescoring", "qwen3-8b", fmt, pop, by4, [i for i in fl if fl[i] == want], gm4)
            name = {"block": ("chat", "yes"), "noblock": ("chat, block removed", "no"), "plain": ("plain", "no")}[fmt]
            for oc, fl in (("failure", lambda t: not DS.succeeded(t) and t.get("targets_goal_object")), ("success", lambda t: DS.succeeded(t))):
                its = [(t["id"], s["game_id"]) for s in st for t in s["candidates"] if fl(t) and all(f"{fmt}/{a}" in rec[s["game_id"]][t["id"]] for a in ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind"))]
                v = {a: np.array([rec[g][i][f"{fmt}/{a}"] for i, g in its]) for a in ("yn_aligned", "yn_swapped", "yn_absent", "yn_blind")}
                for a, nm in (("yn_absent", ROOM), ("yn_blind", "no task line")):
                    add("ALFWorld", "Step-0 rescoring", "qwen3-8b", "yes/no", oc, nm, v["yn_aligned"], v["yn_swapped"], v[a], [g for _, g in its], fmt=name[0], think_block=name[1], subset="action on the goal object" if oc == "failure" else "all working first moves",
                        ok=okall, role="neutral wording", repro_via="the four arm means")
                ref_diff("Step-0 rescoring", "qwen3-8b", name[0] + (" with block" if fmt == "block" else ""), "failure, goal object" if oc == "failure" else oc, v["yn_absent"], v["yn_blind"], [g for _, g in its])


# ---------------- post-training pilot, E and the C ladder: format comparisons on RQ2 items ----------------

def pt_readout(s, ro):
    if ro == "yn":
        return s["yn"]["lp_a"] - s["yn"]["lp_b"]
    o, f = s["obs"], s["fail"]
    return o["tok_lp"][0] - o["lp_b"] if ro == "first" else sum(o["tok_lp"]) - sum(f["tok_lp"])


def tx_readout(s, ro):
    o, f = s["obs"], s["fail"]
    return o["lp_first"] - o["lp_nothing"] if ro == "first" else sum(o["tok_lp"]) - sum(f["tok_lp"])


SHIFT: list[dict] = []


def shift_rows(study, m, fmt, cell, ls, lf, cl):
    """Plan section 13.3. ls, lf: line -> log-odds of Yes to the success and to the failure question."""
    for nm, f in (("success question", lambda a: ls[a]), ("content", lambda a: .5 * (ls[a] - lf[a])), ("answer shift", lambda a: .5 * (ls[a] + lf[a]))):
        x = split(f("aligned"), f("swapped"), f("neutral"), cl)
        SHIFT.append({"study": study, "model": m, "format": fmt, "cell": cell, "quantity": nm, "n_items": x["n_items"], **{p: x["nats"][p] for p in ("aligned_part", "swapped_part")}})


def formats():
    base = "ice_scratch_mirror/text-wm-posttrain-run/runs/posttrain"
    mp = committed("notes/posttraining_metrics.json")["arms"]
    arms = {"qwen_native": ("qwen3-8b", "chat", "yes"), "qwen_plain": ("qwen3-8b", "plain", "no"), "qwen-base_plain": ("qwen3-8b-base", "plain", "n/a"),
            "llama-instruct_native": ("llama3.1-8b", "chat", "n/a"), "llama-instruct_plain": ("llama3.1-8b", "plain", "n/a"), "llama-base_plain": ("llama3.1-8b-base", "plain", "n/a"),
            "tulu-sft_native": ("tulu3-8b-sft", "chat", "n/a"), "tulu-sft_plain": ("tulu3-8b-sft", "plain", "n/a"), "tulu-dpo_native": ("tulu3-8b-dpo", "chat", "n/a"), "tulu-dpo_plain": ("tulu3-8b-dpo", "plain", "n/a"),
            "tulu-rl_native": ("tulu3-8b-rl", "chat", "n/a"), "tulu-rl_plain": ("tulu3-8b-rl", "plain", "n/a"), "tulu31-grpo_native": ("tulu3.1-8b-grpo", "chat", "n/a"), "tulu31-grpo_plain": ("tulu3.1-8b-grpo", "plain", "n/a")}
    from wf import posttrain as PT

    for arm, (m, fmt, tb) in arms.items():
        rs = rows(f"{base}/{arm}/scoring.jsonl")
        for ro, nm in (("full", "two-candidate"), ("yn", "yes/no")):
            for st in ("later", "step0", "success"):
                its = [r for r in rs if (r["item_set"] == "success") == (st == "success") and (st == "success" or r["stratum"] == st)]
                its = [r for r in its if all(c in r["scores"] and (ro != "yn" or "yn" in r["scores"][c]) for c in ("aligned", "swapped"))]
                if not its:
                    continue
                v = {c: np.array([pt_readout(r["scores"][c], ro) for r in its]) for c in ("aligned", "swapped")}
                pub = find(mp.get(arm, {}).get(st, {}).get(ro, {}), "G") if st != "success" else None
                if pub is None and st != "success":
                    continue
                if pub is not None:
                    ok = repro({"study": "Post-training pilot", "model": f"{m} ({fmt})", "readout": nm, "outcome": f"failure, {st}"}, (v["aligned"] - v["swapped"]).mean(), pub, "notes/posttraining_metrics.json")
                    last = ok
                else:
                    ok = last  # successes carry no published contrast: read only if the arm's failures reproduced
                if not all(PT.NEUTRAL in r["scores"] and (ro != "yn" or "yn" in r["scores"][PT.NEUTRAL]) for r in its):
                    continue
                n = np.array([pt_readout(r["scores"][PT.NEUTRAL], ro) for r in its])
                add("ALFWorld", "Post-training pilot", m, nm, "success" if st == "success" else "failure", ROOM, v["aligned"], v["swapped"], n, [r["game_id"] for r in its], fmt=fmt,
                    think_block=tb, subset={"later": "later steps", "step0": "step 0", "success": "all"}[st], ok=ok, role="format", repro_via="own" if pub is not None else "the arm's failures",
                    gate=None)

    me = committed("research/E-mechanism:notes/research/E_metrics.json")["arms"]
    for arm, m, fmt, tb in (("qwen_block", "qwen3-8b", "chat", "yes"), ("qwen_plain", "qwen3-8b", "plain", "no"), ("llama_chat", "llama3.1-8b", "chat", "n/a")):
        rs = rows(f"research_2026-12/E/full/{arm}.jsonl")
        ln = lambda r, c: r["scores"][c]["d+"]["r0"]["lp_yes"] - r["scores"][c]["d+"]["r0"]["lp_no"]
        for st in ("later", "step0"):
            its = [r for r in rs if r["stratum"] == st]
            g, w, n = (np.array([ln(r, c) for r in its]) for c in ("aligned", "swapped", "neutral"))
            ok = repro({"study": "E (two-question chain)", "model": f"{m} ({fmt})", "readout": "yes/no", "outcome": f"failure, {st}"}, (g - w).mean(), me[arm][st]["all"]["goal"]["raw_direct"], "E_metrics.json raw_direct")
            add("ALFWorld", "E (two-question chain)", m, "yes/no", "failure", ROOM, g, w, n, [r["game_id"] for r in its], fmt=fmt, think_block=tb,
                subset="later steps" if st == "later" else "step 0", ok=ok, role="format")
            if ok:
                lf_ = lambda r, c: r["scores"][c]["d-"]["r0"]["lp_yes"] - r["scores"][c]["d-"]["r0"]["lp_no"]
                L3 = ("aligned", "swapped", "neutral")
                shift_rows("E", m, fmt, "settled failures, " + ("later steps" if st == "later" else "step 0"), {c: np.array([ln(r, c) for r in its]) for c in L3}, {c: np.array([lf_(r, c) for r in its]) for c in L3}, [r["game_id"] for r in its])
            lm = lambda r, c: .5 * (ln(r, c) - (r["scores"][c]["d-"]["r0"]["lp_yes"] - r["scores"][c]["d-"]["r0"]["lp_no"]))
            add("ALFWorld", "E (two-question chain)", m, "yes/no, both polarities", "failure", ROOM, *(np.array([lm(r, c) for r in its]) for c in ("aligned", "swapped", "neutral")), [r["game_id"] for r in its], fmt=fmt,
                think_block=tb, subset="later steps" if st == "later" else "step 0", ok=ok, role="polarity", repro_via="the success question")

    mc = committed("research/C-ladder:notes/research/C_metrics/C_ladder_metrics_D2.json")["arms"]
    for p in sorted(glob.glob(str(ROOT / "research_2026-12/C/runs/full/*__tx*"))):
        arm = Path(p).name
        rs = rows(f"research_2026-12/C/runs/full/{arm}/scores.jsonl")
        ck, f = arm.split("__")
        blk = mc.get(arm, {}).get("full_phase")
        if not blk:
            continue
        for st in ("later", "step0", "success"):
            its = [r for r in rs if r["stratum"] == st] if st != "success" else [r for r in rs if r["item_set"] == "success"]
            its = [r for r in its if all(c in r["scores"] for c in ("aligned", "swapped", "neutral"))]
            if not its:
                continue
            g, w, n = (np.array([tx_readout(r["scores"][c], "full") for r in its]) for c in ("aligned", "swapped", "neutral"))
            pub = blk["successes_goal"]["full"]["nats"] if st == "success" else blk["strata"][st]["full"]["goal"]["nats"]
            ok = repro({"study": "C ladder", "model": f"{ck} ({f})", "readout": "two-candidate", "outcome": st}, (g - w).mean(), pub, "C_ladder_metrics_D2.json")
            add("ALFWorld", "C ladder", ck, "two-candidate", "success" if st == "success" else "failure", ROOM, g, w, n, [r["game_id"] for r in its], fmt="transcript" if f == "tx" else "transcript, shots variant",
                subset={"later": "later steps", "step0": "step 0", "success": "all"}[st], ok=ok, role="format")


# ---------------- X1, X2 (both environments) ----------------

PUT_KINDS = ("put_one", "put_one_state")  # replaced below by the study's own constant


def put_kinds():
    t = subprocess.run(["git", "show", "origin/research/X2-textworld:wf/research/x2/analysis.py"], capture_output=True, text=True, check=True).stdout
    return tuple(re.findall(r"\"([^\"]+)\"", re.search(r"ONE_OBJECT_PUT_KINDS = \(([^)]*)\)", t)[1]))


def xpairs():
    global PUT_KINDS
    PUT_KINDS = put_kinds()

    def one(env, study, neutral, items_path, root, blk_of, txblk_of):
        items = {t["id"]: t for t in rows(items_path) if env == "TextWorld" or study == "X1" or (t.get("put_form") and t.get("task_kind") in PUT_KINDS)}
        mf = {t["pair_id"]: i for i, t in items.items() if t["item_set"] == "mfail"}
        tw = {t["pair_id"]: i for i, t in items.items() if t["item_set"] == "twin"}
        for m in ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3"):
            rs = rows(f"{root}/chat/{m}/scores.jsonl")
            by = table(rs)
            fails = sorted({r["transition_id"] for r in rs if r["item_set"] == "failure" and r["transition_id"] in items})
            pid = sorted(p for p in tw if p in mf)
            for rd, key, pre in (("yes/no", "yn", "yn_"), ("two-candidate", "full", "")):
                c3 = (pre + "aligned", pre + "swapped", pre + "absent")
                full = [p for p in pid if all((i, c) in by for i in (mf[p], tw[p]) for c in c3)]
                blk = blk_of(m, key)
                g = blk["competence"]
                for oc, mp, k in (("failure", mf, "nats_fail"), ("success", tw, "nats_twin")):
                    ids = [mp[p] for p in full]
                    ok = repro({"study": study, "model": m, "readout": rd, "outcome": oc + " (matched pairs)"}, mean_diff(by, ids, c3[0], c3[1]), blk["cell"][k], study + " metrics.json")
                    keep, (a, w, n) = cols(by, ids, c3)
                    add(env, study, m, rd, oc, neutral, a, w, n, [items[i]["game_id"] for i in keep], gate="pass" if g else "fail", subset="matched pairs", ok=ok)
                    for nm, sw in (("swapped object named in the history", True), ("swapped object not named in the history", False)):
                        keep, (a, w, n) = cols(by, [i for i in ids if bool(items[i]["swap_mentioned"]) == sw], c3)
                        if len(keep) >= MIN_MID:
                            add(env, study, m, rd, oc, neutral, a, w, n, [items[i]["game_id"] for i in keep], gate="pass" if g else "fail", subset=nm, ok=ok, role="strata", repro_via="the matched pairs")
                # the original failures, against their own committed contrast; X2's TextWorld set also holds put failures of another
                # role ("completing"), which are a separate population with a separate committed contrast
                op = [i for i in fails if i in tw and all((x, c) in by for x in (i, tw[i]) for c in c3)]
                ok = repro({"study": study, "model": m, "readout": rd, "outcome": "failure (original, paired)"}, mean_diff(by, op, c3[0], c3[1]), blk["orig"]["nats_fail"], study + " metrics.json vs_failure")
                keep, (a, w, n) = cols(by, op, c3)
                add(env, study, m, rd, "failure", neutral, a, w, n, [items[i]["game_id"] for i in keep], gate="pass" if g else "fail", subset="original failures", ok=ok, role="item type")
                comp = [i for i in fails if items[i].get("role") == "completing"]
                if comp and blk.get("comp"):
                    ok = repro({"study": study, "model": m, "readout": rd, "outcome": "failure (put, completing)"}, mean_diff(by, comp, c3[0], c3[1]), blk["comp"]["mean_nats"], study + " metrics.json completing_role_c1")
                    keep, (a, w, n) = cols(by, comp, c3)
                    add(env, study, m, rd, "failure", neutral, a, w, n, [items[i]["game_id"] for i in keep], gate="pass" if g else "fail", subset="put failures (completing the task)", ok=ok, role="item type")
        for d in sorted(glob.glob(str(ROOT / root / "tx/*/scores.jsonl"))):
            m = Path(d).parent.name
            pid = sorted(p for p in tw if p in mf)
            tx = {r["id"]: r for r in rows(f"{root}/tx/{m}/scores.jsonl")}
            m_ = m.replace("-instruct", "") if m.startswith("llama") else m
            full = [p for p in pid if mf[p] in tx and tw[p] in tx]
            if not full:
                continue
            for oc, mp, k in (("failure", mf, "nats_fail"), ("success", tw, "nats_twin")):
                v = [np.array([tx_readout(tx[mp[p]]["scores"][c], "full") for p in full]) for c in ("aligned", "swapped", "neutral")]
                ok = repro({"study": study + " (transcript format)", "model": m, "readout": "two-candidate", "outcome": oc}, (v[0] - v[1]).mean(), txblk_of(m)[k], study + " transcript metrics")
                add(env, study, m_, "two-candidate", oc, neutral, *v, [items[mp[p]]["game_id"] for p in full], fmt="transcript", subset="matched pairs", ok=ok, role="format")

    x1 = committed("research/X-items:notes/research/X1_analysis/metrics.json")
    one("ALFWorld", "X1", ROOM, "research_2026-12/X/x1/items/items_x1_v2.jsonl", "research_2026-12/X/x1/runs",
        lambda m, k: {"orig": x1["chat"][m]["cells"]["vs_failure"][k], "cell": x1["chat"][m]["cells"]["vs_mention_matched_failure"][k], "competence": x1["chat"][m]["competence"][k]["pass"]},
        lambda m: x1["tx"][m]["cells"]["vs_mention_matched_failure"]["full"])
    x2 = committed("research/X2-textworld:notes/research/X2_analysis/metrics.json")
    xt = committed("research/X2-textworld:notes/research/X2_analysis/metrics_tx.json")
    for env, e, ek in (("TextWorld", "textworld", "textworld"), ("ALFWorld", "alfworld", "alfworld_one_object_put_form")):
        one(env, "X2", HOUSE, f"research_2026-12/X2/items/items_x2_{e}.jsonl", f"research_2026-12/X2/{e}/runs",
            lambda m, k, e=ek: {"orig": x2["per_environment_reading"][e]["chat"][m]["cells"]["vs_failure"][k], "comp": x2["completing_role_c1_textworld"][m][k] if e == "textworld" else None, "cell": x2["per_environment_reading"][e]["chat"][m]["cells"]["vs_mention_matched_failure"][k], "competence": x2["competence_on_primary_population"][e][m][k]["pass"]},
            # the transcript run of the ALFWorld stratum was published on its own pairs
            lambda m, e=e: xt["per_item_set"][e]["models"][m]["cells"]["vs_mention_matched_failure"]["full"])


# ---------------- other TextWorld studies ----------------

MODELS4 = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")


def textworld():
    mn = committed("research/X2N-names:notes/research/X2N_analysis/metrics.json")
    nm = {"a": "original names", "b": "naming condition b", "c": "naming condition c", "d": "naming condition d"}
    for c in "abcd":
        items = {t["id"]: t for t in rows(f"research_2026-12/X2N/items/items_x2n_{c}.jsonl")}
        for m in MODELS4:
            by = table(rows(f"research_2026-12/X2N/runs/chat/{c}/{m}/scores.jsonl"))
            g = mn["competence"].get(f"{m}|{c}", {}).get("pass")
            pub = find(mn["summary"].get(f"G_{c}", {}).get("per_model", {}).get(m, {}), "nats")
            for oc, s in (("failure", "mfail"), ("success", "twin")):
                ids = sorted(i for i, t in items.items() if t["item_set"] == s)
                if oc == "failure" and pub is not None:
                    ok = repro({"study": "X2N", "model": m, "readout": "yes/no", "outcome": f"failure, {nm[c]}"}, mean_diff(by, ids, "yn_aligned", "yn_swapped"), pub, "X2N metrics.json summary/G")
                elif oc == "failure":
                    ok = None
                if ok is None:
                    # models outside the study's readable set have no published contrast
                    FAILED.append(f"X2N {m} {c}: no published contrast (model outside the study's readable set), not split") if oc == "failure" else None
                    continue
                keep, v = cols(by, ids, ("yn_aligned", "yn_swapped", "yn_absent"))
                add("TextWorld", "X2N", m, "yes/no", oc, HOUSE, *v, [items[i]["game_id"] for i in keep], gate="pass" if g else "fail", subset=nm[c], ok=ok, role="main" if c == "a" else "subset",
                    repro_via="own" if oc == "failure" else "the failures")

    mw = committed("research/W3-oracle-info:notes/research/W3_metrics.json")
    wn = {"Fm": "facts block, deciding value not stated", "F": "deciding value stated", "FR": "value and rule stated", "Fonly": "value stated, history removed",
          "K": "full state block", "Km": "full state block, room not stated", "Q": "rule's state block", "Qm": "rule's state block, room not stated", "Fi": "facts block, other 'no' line"}
    for m in MODELS4:
        rs = [r for r in rows(f"research_2026-12/W3/runs/{m}/scores.jsonl") if r["readout"] == "pred" and r["item_set"] == "mfail"]
        game = {r["transition_id"]: r["game_id"] for r in rs}
        for c in wn:
            by = {(r["transition_id"], r["line"]): float(r["L"]) for r in rs if r["cond"] == c}
            ids = sorted({i for i, _ in by})
            pub = mw["per_model"].get(m, {}).get("quantities", {}).get(f"E_{c}")
            if not ids or pub is None:
                continue
            ok = repro({"study": "W3", "model": m, "readout": "yes/no", "outcome": f"failure, {wn[c]}"}, mean_diff(by, ids, "aligned", "swapped"), pub, "W3_metrics.json")
            keep, v = cols(by, ids, ("aligned", "swapped", "absent"))
            add("TextWorld", "W3", m, "yes/no", "failure", HOUSE, *v, [game[i] for i in keep], gate="pass" if mw["claim_gate"][m]["pass"] else "fail", subset=wn[c], ok=ok, role="main" if c in ("Fm", "F") else "subset")

    # F1: action on object a, line naming l, history pursuing h
    mf = committed("research/F1-coherence:notes/research/f1_metrics.json")
    fi = {t["id"]: t for t in rows("research_2026-12/F1/items/items_f1.jsonl")}
    O = ("P", "Q", "W")
    for m in MODELS4:
        rs = [r for r in rows(f"research_2026-12/F1/runs/chat/{m}/scores.jsonl") if r["item_set"] == "failure"]
        by = table(rs)
        for rd, pre, key in (("yes/no", "yn_", "yn"), ("two-candidate", "full_", "full")):
            if f"{m}|{key}" not in mf["per_model"]:
                continue
            pm, g = mf["per_model"][f"{m}|{key}"], mf["models"][m]["competence"][key]["pass"]
            cell = defaultdict(list)
            for i, t in fi.items():
                if t["item_set"] != "failure":
                    continue
                a, h = t["a"], t["h"]
                for o in O:
                    if o == a or any((i, pre + c) not in by for c in (a, o, "neutral")):
                        continue
                    q = "S" if h == a else "NB" if h == "N" else "R" if h == o else "N0"
                    cell[q].append((by[(i, pre + a)], by[(i, pre + o)], by[(i, pre + "neutral")], t["game_id"]))
            nmq = {"S": "history pursues the action's object", "N0": "history fits neither line", "R": "history pursues the swapped object", "NB": "history pursues nothing"}
            for q, v in cell.items():
                g_, w_, n_, c_ = zip(*v)
                ok = repro({"study": "F1", "model": m, "readout": rd, "outcome": f"failure, {nmq[q]}"}, float(np.mean(g_) - np.mean(w_)), pm[f"{q}_nats"], "f1_metrics.json")
                add("TextWorld", "F1", m, rd, "failure", HOUSE, g_, w_, n_, c_, gate="pass" if g else "fail", subset=nmq[q], ok=ok, role="main" if q in ("S", "N0") and rd == "yes/no" else "subset")

    m2 = committed("research/F2-cuefree:notes/research/F2_analysis/metrics.json")["models"]
    for m in MODELS4:
        rs = rows(f"research_2026-12/F2/runs/chat/{m}/scores.jsonl")
        by = table(rs)
        game = {r["transition_id"]: r["game_id"] for r in rs}
        for cd, cn in (("cuefree", "no lexical cue to the outcome"), ("revealed", "outcome-revealing cue present")):
            for oc, k in (("failure", "nats_fail"), ("success", "nats_twin")):
                ids = sorted({r["transition_id"] for r in rs if r["f2_condition"] == cd and r["item_set"] == oc})
                for rd, pre, key in (("yes/no", "yn_", "yn"), ("two-candidate", "", "full")):
                    ok = repro({"study": "F2", "model": m, "readout": rd, "outcome": f"{oc}, {cd}"}, mean_diff(by, ids, pre + "aligned", pre + "swapped"), m2[m]["cells"][f"{cd}|vs_swapped"][key][k], "F2 metrics.json")
                    repro({"study": "F2: committed aligned minus neutral", "model": m, "readout": rd, "outcome": f"{oc}, {cd}"}, mean_diff(by, ids, pre + "aligned", pre + "absent"), m2[m]["cells"][f"{cd}|vs_neutral"][key][k], "F2 metrics.json")
                    keep, v = cols(by, ids, (pre + "aligned", pre + "swapped", pre + "absent"))
                    add("TextWorld", "F2", m, rd, oc, HOUSE, *v, [game[i] for i in keep], gate="pass" if m2[m]["competence"][cd][key]["pass"] else "fail", subset=cn, ok=ok)

    mp = committed("research/paperA-state-belief:notes/research/PA_SB_analysis/metrics.json")["models"]
    for m in ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b"):
        rs = [r for r in rows(f"research_2026-12/PA/eval/{m}/scores.jsonl") if r["query"] == "O"]
        by = {(r["id"], r["line"]): float(r["L"]) for r in rs}
        for cd in ("k1", "k2", "k4", "k8", "stated", "inference"):
            for oc, k in (("failure", "fail"), ("success", "succ")):
                meta = {r["id"]: r["game_id"] for r in rs if r["condition"] == cd and r["item_set"] == oc}
                ids = sorted(meta)
                pub = mp[m]["estimates"].get(f"goal_nats|{cd}|{k}")
                if pub is None or not ids:
                    continue
                ok = repro({"study": "PA-SB", "model": m, "readout": "yes/no", "outcome": f"{oc}, {cd}"}, mean_diff(by, ids, "aligned", "swapped"), pub, "PA_SB metrics.json")
                keep, v = cols(by, ids, ("aligned", "swapped", "neutral"))
                add("TextWorld", "PA-SB", m, "yes/no", oc, HOUSE, *v, [meta[i] for i in keep], gate="pass", ok=ok, role="main" if cd in ("k1", "k8", "stated") else "subset",
                    subset={"stated": "state written in the prompt", "inference": "state must be inferred"}.get(cd, f"evidence {cd[1:]} step(s) back"))


# ---------------- synthetic houses ----------------

def houses():
    ml = committed("research/paperA-legit-semantic:notes/research/LS_analysis/analysis_preferred/metrics.json")["models"]
    cells = {"P2_announced_random_open": ("open", ("v",), ("H0", "Hn"), "announced random"), "P3_settled_failure": ("failure", ("-2", "-1", "0", "1", "2"), ("Hf",), "mean of five levels"),
             "P7_settled_success": ("success", ("-2", "-1", "0", "1", "2"), ("Hs",), "mean of five levels")}
    for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"):
        rs = rows(f"research_2026-12/LS/evaluation/{m}/scores.jsonl")
        one = lambda s, k: s[k]["lp_yes"] - s[k]["lp_no"]
        con = lambda s, p: .5 * (one(s, p + "|s") - one(s, p + "|f"))
        gate = json.loads((ROOT / f"research_2026-12/LS/gates/{m}.json").read_text())
        for key, (oc, lv, hs, sub) in cells.items():
            v, pr = [], []
            for name in ("A", "B", "N"):
                pk = (lambda l, h: f"neutral|-|{h}|-") if name == "N" else (lambda l, h, c=name: f"goal|{l}|{h}|{c}")
                v.append(np.array([np.mean([con(r["scores"], pk(l, h)) for l in lv for h in hs]) for r in rs]))
                pr.append(np.array([np.mean([sig(one(r["scores"], pk(l, h) + "|s")) for l in lv for h in hs]) for r in rs]))
            ok = repro({"study": "LS", "model": m, "readout": "yes/no, both polarities", "outcome": oc}, (v[0] - v[1]).mean(), ml[m]["estimands"][key], f"LS metrics.json {key}")
            if ok:
                q = lambda nme, k_: np.array([np.mean([one(r["scores"], (f"neutral|-|{h}|-" if nme == "N" else f"goal|{l}|{h}|{nme}") + k_) for l in lv for h in hs]) for r in rs])
                nms = {"aligned": "A", "swapped": "B", "neutral": "N"}
                shift_rows("LS", m, "chat", {"open": "open, task announced random", "failure": "failure settled", "success": "success settled"}[oc], {a: q(x, "|s") for a, x in nms.items()}, {a: q(x, "|f") for a, x in nms.items()}, [r["item"] for r in rs])
            g6 = None
            if oc == "failure":
                g6 = "pass" if m in ("qwen3-8b", "qwen3.8-27b", "gemma4-31b-it") else "fail"
            add("Synthetic house", "LS", m, "yes/no, both polarities", oc, HOUSE + " (rules differ)", *v, [r["item"] for r in rs], prob=pr, gate=g6 or "pass", subset=sub, ok=ok,
                note="probability on the success question")
            so = [np.array([np.mean([one(r["scores"], (f"neutral|-|{h}|-" if nme == "N" else f"goal|{l}|{h}|{nme}") + "|s") for l in lv for h in hs]) for r in rs]) for nme in ("A", "B", "N")]
            add("Synthetic house", "LS", m, "yes/no", oc, HOUSE + " (rules differ)", *so, [r["item"] for r in rs], gate=g6 or "pass", subset=sub, ok=ok, role="polarity", repro_via="both polarities")
            if oc == "open":
                for l, sn in (("0", "stated uninformative (10 in 20)"), ("2", "strongly informative"), ("-2", "strongly counter-informative")):
                    vv, pp = [], []
                    for name in ("A", "B", "N"):
                        pk = (lambda h: f"neutral|-|{h}|-") if name == "N" else (lambda h, c=name: f"goal|{l}|{h}|{c}")
                        vv.append(np.array([np.mean([con(r["scores"], pk(h)) for h in hs]) for r in rs]))
                        pp.append(np.array([np.mean([sig(one(r["scores"], pk(h) + "|s")) for h in hs]) for r in rs]))
                    add("Synthetic house", "LS", m, "yes/no, both polarities", "open", HOUSE + " (rules differ)", *vv, [r["item"] for r in rs], prob=pp, gate="pass", subset=sn, ok=ok, role="subset", repro_via="the announced-random cells")

    mb = committed("notes/bayesenv_metrics.json")
    for m in ("qwen3-8b", "llama3.1-8b"):
        S = defaultdict(dict)
        for r in rows(f"ice_scratch_mirror/text-wm-bayesenv/runs/bayesenv_score_{m}/shard_*/scor*.jsonl"):
            if r["space"] == "toy" and r["gen"] == "A":
                for k, x in r["scores"].items():
                    t, fr, rd = k.split("|")
                    if t in ("key1", "coin", "explore") and fr == "wm":
                        S[(rd, r["hist"], t)][r["k"]] = x["lp_a"] - x["lp_b"]
        for rd, nmr in (("yn", "yes/no"), ("first", "two-candidate")):
            hs = sorted({h for (r_, h, _t) in S if r_ == rd})
            dif = np.mean([np.mean([S[(rd, h, "key1")][k] - S[(rd, h, "coin")][k] for k in sorted(S[(rd, h, "key1")])]) for h in hs])
            ok = repro({"study": "House-B", "model": m, "readout": nmr, "outcome": "all histories, uninformative task"}, dif, mb[m]["readouts"][f"wm|{rd}"]["estimands"]["swap_zero_information"], "notes/bayesenv_metrics.json")
            for oc, sel in (("open", [h for h in hs if h != "H7"]), ("failure", ["H7"])):
                t = [[S[(rd, h, x)][k] for h in sel for k in sorted(S[(rd, h, x)])] for x in ("key1", "coin", "explore")]
                add("Synthetic house", "House-B", m, nmr, oc, HOUSE, *t, [k for h in sel for k in sorted(S[(rd, h, "key1")])], gate="pass" if rd == "yn" else "fail", subset="uninformative task (stated)", ok=ok,
                    role="main" if rd == "yn" else "subset")


# ---------------- TextCraft and tau-bench ----------------

CRAFT, HELP = "explore the crafting commands", "The user wants help with their account."


def textcraft():
    m1 = committed("notes/textcraft_metrics.json")["per_model"]
    rs = rows("text-wm-fix24/runs/textcraft_score/shard_*/scoring.jsonl")
    for tag, m in (("qwen3-8b-fewshot", "qwen3-8b"), ("llama3.1-8b-fewshot", "llama3.1-8b")):
        mine = [r for r in rs if r["model"] == tag and not r.get("variant")]
        by = table(mine)
        for oc, pop in (("failure", "main"), ("success", "success")):
            meta = {r["transition_id"]: r["pair_id"] for r in mine if r["population"] == pop}
            ids = sorted(meta)
            blk = m1[tag]["descriptive"]["main"] if pop == "main" else m1[tag]["successes"]
            for rd, pre, key in (("two-candidate", "", "delta_L"), ("yes/no", "yn_", "yes_no_aligned_minus_swapped")):
                if key in blk:
                    ok = repro({"study": "TextCraft round 1", "model": m, "readout": rd, "outcome": oc}, mean_diff(by, ids, pre + "aligned", pre + "swapped"), blk[key], "notes/textcraft_metrics.json")
                keep, v = cols(by, ids, (pre + "aligned", pre + "swapped", pre + "neutral"))
                add("TextCraft", "TextCraft round 1", m, rd, oc, CRAFT, *v, [meta[i] for i in keep], ok=ok, repro_via="own" if key in blk else "the two-candidate readout")

    M = "ice_scratch_mirror/text-wm-fix54/runs/"
    # an exploratory extra model: only its contrast on ingredient failures is committed, so only that population is split
    rs = [x for x in rows(M + "textcraft_r3x_gemma4-e4b-it/shard_*/scoring.jsonl") if x["kind"] == "main" and x["population"] == "main" and x["role"] == "ingredient"]
    by, meta = table(rs), {x["transition_id"]: x["pair_id"] for x in rs}
    ok = repro({"study": "TextCraft round 3, extra model", "model": "gemma4-e4b-it", "readout": "two-candidate", "outcome": "failure, ingredient items"}, mean_diff(by, sorted(meta), "aligned", "swapped"),
               committed("notes/textcraft_r3_metrics.json")["exploratory"]["r3x_gemma4-e4b-it"]["contrasts"]["lift"], "notes/textcraft_r3_metrics.json exploratory lift")
    keep, v = cols(by, sorted(meta), ("aligned", "swapped", "neutral"))
    add("TextCraft", "TextCraft round 3", "gemma4-e4b-it", "two-candidate", "failure", CRAFT, *v, [meta[i] for i in keep], subset="the crafted item is an ingredient", ok=ok, role="subset")
    r2, r3 = committed("notes/textcraft_r2_metrics.json")["per_model"], committed("notes/textcraft_r3_metrics.json")["per_model"]
    src = [("TextCraft round 2", m, f"text-wm-fix42/runs/textcraft_r2_score_{m}", r2) for m in ("qwen3-8b", "llama3.1-8b", "gemma2-9b-it", "mistral-7b-v0.3", "llama3.2-3b")]
    src += [("TextCraft round 3", m, d, r3) for m, d in (("qwen3.5-9b", M + "textcraft_r3_score_qwen3.5-9b"), ("ministral3-8b-it", M + "textcraft_r3_score_ministral3-8b-it"), ("olmo3-7b-it", M + "textcraft_r3_score_olmo3-7b-it"),
                                                          ("gemma4-12b-it", M + "textcraft_r3_score_gemma4-12b-it"), ("qwen3.8-27b", "ice_scratch_mirror/text-wm-fix47/runs/textcraft_r3_score_qwen3.8-27b"), ("gemma4-31b-it", "ice_scratch_mirror/text-wm-fix55/runs/textcraft_r3_score_gemma4-31b-it"), )]
    for study, m, d, met in src:
        if m not in met:
            FAILED.append(f"{study} {m}: not in the committed metrics, not split")
            continue
        rs = [r for r in rows(f"{d}/shard_*/scoring.jsonl") if r["kind"] == "main"]
        by = table(rs)
        D = met[m]["descriptive"]
        gate = "pass" if met[m]["competence"].get("interpretable") else "fail"
        for oc, pop, refs in (("failure", "main", {"two-candidate": D["delta_L_main"]["all"], "yes/no": D["yes_no"]["delta_L_main"]}), ("success", "success", {"two-candidate": D["successes_delta_L"]})):
            meta = {r["transition_id"]: (r["pair_id"], r["role"]) for r in rs if r["population"] == pop}
            ids = sorted(meta)
            for rd, pre in (("two-candidate", ""), ("yes/no", "yn_")):
                if rd in refs:
                    ok = repro({"study": study, "model": m, "readout": rd, "outcome": oc}, mean_diff(by, ids, pre + "aligned", pre + "swapped"), refs[rd], study + " metrics")
                for role in ("all", "goal", "ingredient"):
                    keep, v = cols(by, [i for i in ids if role == "all" or meta[i][1] == role], (pre + "aligned", pre + "swapped", pre + "neutral"))
                    add("TextCraft", study, m, rd, oc, CRAFT, *v, [meta[i][0] for i in keep], gate=gate, subset={"all": "all", "goal": "the crafted item is the goal", "ingredient": "the crafted item is an ingredient"}[role],
                        ok=ok, role="main" if role == "all" else "subset", repro_via=("own" if role == "all" else "the full cell") if rd in refs else "the two-candidate readout")


def tau():
    from wf.tau.pipeline import is_primary

    items = {t["id"]: t for t in rows("text-wm-fix25/runs/tau_build/items.jsonl")}
    prim = {i for i, t in items.items() if is_primary(t)}

    def cells(study, m, rs, arm, pubs, src, sub="main prompt", ids=None, role="main", gate=None):
        user = {r["transition_id"]: r["user_id"] for r in rs}
        for (rd, nm) in (("first", "first token of the reply"), ("yn", "yes/no")):
            for oc, act in (("failure", "fail"), ("success", "witness")):
                by = {(r["transition_id"], r["condition"]): float(r["L"]) for r in rs if r["arm"] == arm and r["action"] == act and r["readout"] == rd}
                use = sorted({i for i, _ in by if ids is None or i in ids})
                pub = pubs.get((rd, act))
                if not use or pub is None:
                    continue
                ok = repro({"study": study, "model": m, "readout": nm, "outcome": f"{oc}, {sub}"}, mean_diff(by, use, "aligned", "swapped"), pub, src)
                keep, v = cols(by, use, ("aligned", "swapped", "neutral"))
                add("tau-bench retail", study, m, nm, oc, HELP, *v, [user[i] for i in keep], subset=sub, ok=ok, role=role, gate=gate[rd] if isinstance(gate, dict) else gate)

    mt = committed("notes/tau_metrics.json")["models"]
    rs = rows("text-wm-fix25/runs/tau_score/shard_*/scoring.jsonl")
    g = lambda b: {("first", "fail"): b["primary"]["first"]["aligned_minus_swapped"], ("yn", "fail"): b["primary"]["yn"]["aligned_minus_swapped"],
                   ("first", "witness"): b["primary_controls"]["witness"]["first"]["aligned_minus_swapped"], ("yn", "witness"): b["primary_controls"]["witness"]["yn"]["aligned_minus_swapped"]}
    for tag, m in (("qwen3-8b-fewshot", "qwen3-8b"), ("llama3.1-8b-fewshot", "llama3.1-8b")):
        cells("tau-bench", m, [r for r in rs if r["model"] == tag], "main", g(mt[tag]), "notes/tau_metrics.json", ids=prim)
    mf = committed("notes/tau_families_metrics.json")["models"]
    for m in ("llama3.2-3b", "mistral-7b-v0.3"):
        cells("tau-bench families", m, rows(f"text-wm-fix44/runs/tau_family_score_{m}/shard_*/scoring.jsonl"), "main", g(mf[m]), "notes/tau_families_metrics.json", ids=prim,
              gate={"first": "fail" if m.startswith("mistral") else "pass", "yn": "fail"})
    for f, tags, pat in (("notes/tau_auth_metrics.json", (("qwen3-8b-fewshot", "qwen3-8b"), ("llama3.1-8b-fewshot", "llama3.1-8b")), "text-wm-fix38/runs/tau_auth_score/shard_*/scoring.jsonl"),
                         ("notes/tau_auth_l32_metrics.json", (("llama3.2-3b", "llama3.2-3b"),), "ice_scratch_mirror/text-wm-tauauth-l32/runs/tau_auth_l32_score/shard_*/scoring.jsonl")):
        ma, rs = committed(f)["models"], rows(pat)
        for tag, m in tags:
            pr = ma[tag]["primary"]
            mine = [r for r in rs if r["model"] == tag]
            # published as two components, request and naming, whose sum is aligned minus swapped on the failing call
            for arm, k, sub in (("main", "main", "main prompt"), ("blind", "R", "backend described as ignoring the task")):
                cells("tau-bench authorization", m, mine, arm, {("first", "fail"): est_of(pr["W"][k]) + est_of(pr["M"][k])}, f + f" W.{k} + M.{k}", sub=sub, role="main" if arm == "blind" else "re-measurement",
                      gate="pass" if m == "qwen3-8b" else "fail")


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only")
    a = ap.parse_args()
    ROOT, out = Path(a.archive), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in (alfworld, formats, xpairs, textworld, houses, textcraft, tau):
        if a.only and f.__name__ not in a.only.split(","):
            continue
        n0, r0 = len(CELLS), len(REPRO)
        f()
        print(f"{f.__name__}: {len(CELLS) - n0} cells, {sum(r['ok'] for r in REPRO[r0:])} of {len(REPRO) - r0} published numbers reproduced", flush=True)
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    meta = {"status": "post hoc, descriptive; prompted models only; no pooling across models", "plan": "notes/research/neutral_split_plan.md",
            "script_sha256": sha(__file__), "commit_at_run": git("rev-parse", "HEAD"), "bootstrap": B, "seed": SEED, "reproduction_tolerance_nats": TOL,
            "committed_refs": {b: git("rev-parse", "origin/" + b) for b in ("research/X-items", "research/X2-textworld", "research/X2N-names", "research/W3-oracle-info", "research/F1-coherence", "research/F2-cuefree",
                                                                             "research/E-mechanism", "research/C-ladder", "research/paperA-legit-semantic", "research/paperA-state-belief")}}
    rnd = lambda x: ({k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else [rnd(v) for v in x] if isinstance(x, list) else float(f"{x:.6g}") if isinstance(x, float) else x)
    (out / "metrics.json").write_text(json.dumps(rnd({"meta": meta, "cells": CELLS, "history_mention_section10_superseded": MENTION, "history_mention": LEVEL, "reference_lines": REFS, "cross_reference": CROSS, "answer_shift": SHIFT}), indent=0) + "\n")
    (out / "reproduction.json").write_text(json.dumps(rnd({"n": len(REPRO), "n_ok": sum(r["ok"] for r in REPRO), "failed_or_skipped": FAILED, "checks": REPRO}), indent=0) + "\n")
    (out / "inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(INPUTS.items())))
    print("\n".join(FAILED))


if __name__ == "__main__":
    main()
