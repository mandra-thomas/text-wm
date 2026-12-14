"""Paper A CPU pre-work (notes/research/paperA_cpu_prework_plan.md): post hoc analyses of stored scores, no model scored.

Subcommands:

  abc   (a) observed against legitimate goal effect on RQ2 take items, (b) effect by lag and kind of settlement,
        (c) step-0 and counterfactual-task coherence checks. Needs the unpacked RQ2 archive (--rq2), the laptop
        archive copy holding rq1v_score and family_score_<model> (--runs), and A1' games (--a1games).
  d     (d) matched-state decisions at the with-list agent's states. Must run with the natural-consequence branch
        (research/natural-consequence-design, ebc6dab) first on sys.path (--natcons), whose loaders it reuses.

Every interval is a 95% (or 90%) percentile interval from a game-clustered bootstrap (2,000 resamples, seed 20261214).
Models are read one by one; nothing is pooled across models.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

SEED = 20261214
N_BOOT = 2000
MARGIN_NATS = 0.5
SLOPE_MARGIN = 0.25
D_MARGIN = 0.4
KIND = {"contents_or_open_state": "visible", "away_from_receptacle": "location",
        "away_from_receptacle_never_moved": "location", "hands_full": "holding", "not_holding_object": "holding"}
LAG_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10 ** 6, "9+"))
HIST_BINS = ((0, 0, "0"), (1, 3, "1-3"), (4, 6, "4-6"), (7, 10 ** 6, "7+"))

# model key -> (label, R1 source, R2 source); sources: "rq2" (public confirmatory), "rq1v", "family:<name>"
MODELS = {
    "qwen3-8b": ("Qwen3-8B (empty think block)", "rq2", "rq1v"),
    "llama3.1-8b": ("Llama-3.1-8B-Instruct", "rq2", "rq1v"),
    "gemma2-9b-it": ("Gemma-2-9B-it", "family:gemma2-9b-it", "family:gemma2-9b-it"),
    "mistral-7b-v0.3": ("Mistral-7B-Instruct-v0.3", "family:mistral-7b-v0.3", "family:mistral-7b-v0.3"),
    "llama3.2-3b": ("Llama-3.2-3B-Instruct", "family:llama3.2-3b", "family:llama3.2-3b"),
}
RQ1V_MODEL = {"qwen3-8b": "qwen3-8b-fewshot", "llama3.1-8b": "llama3.1-8b-fewshot"}
STEP0_NAME = {"qwen3-8b": "qwen3-8b (with the empty think block)", "llama3.1-8b": "llama3.1-8b",
              "gemma2-9b-it": "gemma2-9b-it", "mistral-7b-v0.3": "mistral-7b-v0.3", "llama3.2-3b": "llama3.2-3b"}


# ------------------------------------------------------------------------------------------------ helpers (tested)

def kind_of(reason: str | None) -> str | None:
    return KIND.get(reason or "")


def _observations(history_text: str) -> list[str]:
    """Observation blocks in order: [opening observation, observation after action 1, ...] (task line dropped)."""
    lines = (history_text or "").split("\n")
    obs, cur = [], []
    for ln in lines:
        if ln.startswith("> "):
            obs.append("\n".join(cur))
            cur = []
        elif not ln.startswith("Your task is to:"):
            cur.append(ln)
    obs.append("\n".join(cur))
    return obs


def lag_of(history_text: str, action: str, reason: str | None) -> int | None:
    """Observations back from the end (1 = the last) of the observation that settles the failure; None if undefined.

    location rule: the last "You arrive at" observation, else the opening observation (never moved);
    visible state: the last observation stating the action receptacle's open/closed state or contents;
    hands_full: the last "You pick up" observation; not_holding_object: None (an absence)."""
    obs = _observations(history_text)
    n = len(obs)
    k = kind_of(reason)
    idx = None
    if reason == "not_holding_object" or k is None:
        return None
    if k == "location":
        idx = 0
        for i, o in enumerate(obs):
            if re.search(r"(^|\n)(You arrive at |You are in the middle of a room)", o):  # the collector's position rule
                idx = i
    elif k == "visible":
        m = re.search(r" from (.+)$", action)
        if not m:
            return None
        r = re.escape(m[1])
        for i, o in enumerate(obs):
            if re.search(rf"The {r} is (?:closed|open)\.|On the {r}, you see|You (?:open|close) the {r}\.", o) or (
                    re.search(rf"You arrive at {r}\.", o) and re.search(r"In it, you see|you see", o)):
                idx = i
    elif reason == "hands_full":
        for i, o in enumerate(obs):
            if re.search(r"(^|\n)You pick up the ", o):
                idx = i
    if idx is None:
        return None
    return n - idx


def bin_of(x: int, bins) -> str:
    for lo, hi, name in bins:
        if lo <= x <= hi:
            return name
    raise ValueError(x)


class Boot:
    """Game-clustered bootstrap: resample games with replacement; statistic computed on the pooled resampled items."""

    def __init__(self, games: list[str], n_boot: int = N_BOOT, seed: int = SEED):
        self.games = sorted(set(games))
        self.gidx = {g: i for i, g in enumerate(self.games)}
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, len(self.games), size=(n_boot, len(self.games)))

    def weights(self, item_games: list[str]) -> np.ndarray:
        """(n_boot, n_items) multiplicity of each item in each resample."""
        gi = np.array([self.gidx[g] for g in item_games])
        counts = np.zeros((self.draws.shape[0], len(self.games)))
        for b in range(self.draws.shape[0]):
            counts[b] = np.bincount(self.draws[b], minlength=len(self.games))
        return counts[:, gi]


def wmean(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    s = w.sum(axis=1)
    return (w * y).sum(axis=1) / np.where(s > 0, s, np.nan)


def wslope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    s = w.sum(axis=1, keepdims=True)
    mx = (w * x).sum(axis=1, keepdims=True) / s
    my = (w * y).sum(axis=1, keepdims=True) / s
    num = (w * (x - mx) * (y - my)).sum(axis=1)
    den = (w * (x - mx) ** 2).sum(axis=1)
    return num / np.where(den > 0, den, np.nan)


def interval(boot: np.ndarray, level: float) -> list[float]:
    b = boot[np.isfinite(boot)]
    a = (1 - level) / 2
    return [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]


def summary(est: float, boot: np.ndarray) -> dict:
    return {"estimate": float(est), "ci95": interval(boot, 0.95), "ci90": interval(boot, 0.90)}


def read_threshold(s: dict, margin: float, pos: str, neg: str, eq: str, above: float = 0.0) -> str:
    """pos if the 95% lower limit exceeds `above`; neg if the 95% upper limit is below -above (only when above==0);
    eq if the 90% interval lies inside +-margin; else 'not determined'."""
    lo, hi = s["ci95"]
    if lo > above:
        return pos
    if above == 0.0 and hi < 0:
        return neg
    l9, h9 = s["ci90"]
    if -margin < l9 and h9 < margin:
        return eq
    return "not determined"


def read_slope(s: dict) -> str:
    lo, hi = s["ci95"]
    if lo > 0:
        return "follows the index"
    if hi < 0:
        return "reversed"
    if -SLOPE_MARGIN < lo and hi < SLOPE_MARGIN:
        return "does not follow"
    return "not determined"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ loading

def load_items(rq2_dir: str) -> list[dict]:
    os.environ.setdefault("RUNS_DIR", rq2_dir)
    from wf.rq2 import primary_set
    trans = []
    for s in ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2"):
        trans += [json.loads(x) for x in open(os.path.join(rq2_dir, s, "transitions.jsonl"))]
    return primary_set(trans)


def _scores(files: list[str], model: str | None) -> dict[tuple[str, str], float]:
    out = {}
    for f in files:
        for ln in open(f):
            r = json.loads(ln)
            if model is not None and r["model"] != model:
                continue
            out[(r["transition_id"], r["condition"])] = float(r["L"])
    return out


def load_scores(rq2_dir: str, runs: str) -> tuple[dict, dict]:
    """{model: {(item, condition): L}} for the analysis, plus the input file hashes."""
    rq2_files = sorted(glob.glob(os.path.join(rq2_dir, "rq2_score", "shard_*", "scoring.jsonl")))
    rq1v_files = sorted(glob.glob(os.path.join(runs, "rq1v_score", "shard_*", "scoring.jsonl")))
    hashes = {os.path.relpath(f, rq2_dir): sha256(f) for f in rq2_files}
    hashes.update({os.path.relpath(f, runs): sha256(f) for f in rq1v_files})
    out = {}
    for m, (_, r1, r2) in MODELS.items():
        d = {}
        if r1 == "rq2":
            raw = _scores(rq2_files, RQ1V_MODEL[m])
            d.update({(i, "R1_" + c): v for (i, c), v in raw.items() if c in ("aligned", "swapped")})
            raw = _scores(rq1v_files, RQ1V_MODEL[m])
            d.update({(i, "R2_" + c[3:]): v for (i, c), v in raw.items() if c in ("yn_aligned", "yn_swapped", "yn_absent")})
            d.update({(i, "V1_" + c): v for (i, c), v in raw.items() if c in ("aligned", "swapped", "cf_aligned", "cf_swapped")})
        else:
            name = r1.split(":", 1)[1]
            fs = sorted(glob.glob(os.path.join(runs, f"family_score_{name}", "shard_*", "scoring.jsonl")))
            hashes.update({os.path.relpath(f, runs): sha256(f) for f in fs})
            raw = _scores(fs, None)
            d.update({(i, "R1_" + c): v for (i, c), v in raw.items() if c in ("aligned", "swapped")})
            d.update({(i, "R2_" + c[3:]): v for (i, c), v in raw.items() if c in ("yn_aligned", "yn_swapped", "yn_absent")})
            d.update({(i, "V1_" + c): v for (i, c), v in raw.items() if c in ("aligned", "swapped")})
        out[m] = d
    return out, hashes


def effect(sc: dict, item: str, ro: str) -> float | None:
    a, s = sc.get((item, ro + "_aligned")), sc.get((item, ro + "_swapped"))
    return None if a is None or s is None else a - s


# ------------------------------------------------------------------------------------------------ gate

def gate(items: list[dict], scores: dict, step0_path: str) -> dict:
    ref = json.load(open(step0_path))["models"]
    rows, ok = [], True
    for m in MODELS:
        for ro_name, ro, src in (("yes/no", "R2", None), ("two-candidate", "V1", None)):
            for lo, hi, name in HIST_BINS:
                sel = [effect(scores[m], t["id"], ro) for t in items if lo <= t["history_len"] <= hi]
                sel = [x for x in sel if x is not None]
                got = float(np.mean(sel))
                want = ref[STEP0_NAME[m]][ro_name][name]["mean_nats"]
                good = abs(got - want) <= 0.005
                ok &= good
                rows.append({"model": m, "readout": ro_name, "bin": name, "recomputed": round(got, 4), "committed": want,
                             "n": len(sel), "match": good})
    rq2 = {}
    for m, want in (("qwen3-8b", 6.12), ("llama3.1-8b", 1.65)):
        x = [effect(scores[m], t["id"], "R1") for t in items]
        got = float(np.mean([v for v in x if v is not None]))
        rq2[m] = {"recomputed": round(got, 4), "committed": want, "match": round(got, 2) == want}
        ok &= rq2[m]["match"]
    return {"pass": bool(ok), "step0_by_history": rows, "rq2_r1": rq2}


# ------------------------------------------------------------------------------------------------ (a)

def analysis_a(items: list[dict], scores: dict, a1games: str, rq2_dir: str) -> dict:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import a1prime_check as A1  # scripts/a1prime_check.py, unchanged
    games = [json.loads(x) for x in open(a1games)]
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "paperA_a1_items.jsonl")
    summ = A1.item_level(games, rq2_dir, tmp)
    idx = {r["id"]: r for r in (json.loads(x) for x in open(tmp))}
    by_id = {t["id"]: t for t in items}
    ids = sorted(i for i in idx if i in by_id)
    out = {"a1prime_summary_check": {"n_items": summ["n_items"],
                                     "total_mean": summ["all_take_items"]["total"]["mean"],
                                     "total_median": summ["all_take_items"]["total"]["median"]},
           "a1games_sha256": sha256(a1games), "models": {}}
    for m in MODELS:
        out["models"][m] = {}
        for ro in ("R1", "R2"):
            rows = [(i, effect(scores[m], i, ro), idx[i]["total"]) for i in ids]
            rows = [r for r in rows if r[1] is not None]
            g = [by_id[i]["game_id"] for i, _, _ in rows]
            y = np.array([r[1] for r in rows]); x = np.array([r[2] for r in rows])
            B = Boot(g); W = B.weights(g)
            cell = {"n": len(rows), "n_games": len(set(g))}

            def full(sel_mask, name):
                yy, xx, ww = y[sel_mask], x[sel_mask], W[:, sel_mask]
                ex = summary(float((yy - xx).mean()), wmean(yy - xx, ww))
                ex["reading"] = read_threshold(ex, MARGIN_NATS, "exceeds the non-tracking reference", "below",
                                               "within the non-tracking reference", above=MARGIN_NATS)
                tr = summary(float(yy.mean()), wmean(yy, ww))
                tr["reading"] = read_threshold(tr, MARGIN_NATS, "exceeds the tracking reference", "below",
                                               "within the tracking reference", above=MARGIN_NATS)
                sl = summary(float(np.polyfit(xx, yy, 1)[0]), wslope(xx, yy, ww))
                sl["reading"] = read_slope(sl)
                return {"n": int(sel_mask.sum()), "A1_excess_over_total_index": ex, "excess_over_zero": tr,
                        "A2_slope_on_total_index": sl,
                        "share_effect_above_index_plus_0.5": float(((yy - xx) > MARGIN_NATS).mean()),
                        "index_mean": float(xx.mean()), "effect_mean": float(yy.mean())}

            cell["all"] = full(np.ones(len(y), bool), "all")
            hist0 = np.array([by_id[i]["history_len"] == 0 for i, _, _ in rows])
            cell["step0_printed"] = full(hist0, "step0") if hist0.sum() > 20 else None
            out["models"][m][ro] = cell
    return out


# ------------------------------------------------------------------------------------------------ (b)

def analysis_b(items: list[dict], scores: dict) -> dict:
    out = {"lag_counts": {}, "models": {}}
    take = [t for t in items if t["action"].startswith("take ")]
    for t in items:
        t["_kind"] = kind_of(t["determination_reason"])
        t["_lag"] = lag_of(t["history_text"], t["action"], t["determination_reason"])
    for k in ("visible", "location", "holding"):
        c = Counter(bin_of(t["_lag"], LAG_BINS) if t["_lag"] else "none" for t in take if t["_kind"] == k)
        out["lag_counts"][k] = dict(c)
    out["undefined_lag_take"] = Counter(t["determination_reason"] for t in take if t["_lag"] is None)
    for m in MODELS:
        res = {}
        for ro in ("R1", "R2"):
            cell = {}
            rows = [(t, effect(scores[m], t["id"], ro)) for t in take]
            rows = [(t, y) for t, y in rows if y is not None]
            g_all = [t["game_id"] for t, _ in rows]
            B = Boot(g_all); W = B.weights(g_all)
            y = np.array([v for _, v in rows])
            kinds = np.array([t["_kind"] for t, _ in rows])
            reasons = np.array([t["determination_reason"] for t, _ in rows])
            lag = np.array([t["_lag"] if t["_lag"] else 0 for t, _ in rows], float)
            hist = np.array([t["history_len"] for t, _ in rows])
            # B1: slope on log2(lag) within kind (take items with a defined lag)
            b1 = {}
            for k, mask in (("location", (kinds == "location") & (lag > 0)), ("visible", (kinds == "visible") & (lag > 0)),
                            ("holding (hands_full)", (reasons == "hands_full") & (lag > 0))):
                if mask.sum() < 30:
                    b1[k] = {"n": int(mask.sum()), "reading": "too few items"}
                    continue
                x = np.log2(lag[mask]); yy = y[mask]; ww = W[:, mask]
                s = summary(float(np.polyfit(x, yy, 1)[0]), wslope(x, yy, ww))
                s["reading"] = read_threshold(s, SLOPE_MARGIN, "grows with distance", "shrinks with distance", "flat")
                s["n"] = int(mask.sum())
                s["by_lag_bin"] = {}
                for lo, hi, name in LAG_BINS:
                    bm = mask & (lag >= lo) & (lag <= hi)
                    if bm.sum():
                        s["by_lag_bin"][name] = {"n": int(bm.sum()), "mean": float(y[bm].mean()),
                                                 "ci95": interval(wmean(y[bm], W[:, bm]), 0.95)}
                # secondary: with history-length bins as fixed effects (within-bin demeaning)
                hb = np.array([bin_of(h, HIST_BINS) for h in hist[mask]])
                xd, yd = x.copy(), yy.copy()
                for name in set(hb):
                    j = hb == name
                    xd[j] -= x[j].mean(); yd[j] -= yy[j].mean()
                if np.var(xd) > 0:
                    sec = summary(float(np.polyfit(xd, yd, 1)[0]), wslope(xd, yd, ww))
                    sec["reading"] = read_threshold(sec, SLOPE_MARGIN, "grows with distance", "shrinks with distance", "flat")
                    s["secondary_within_history_bins"] = sec
                b1[k] = s
            cell["B1_slope_per_doubling_of_lag"] = b1
            # B2: kind contrasts on take items
            b2 = {}
            vis = kinds == "visible"
            for name, mask in (("location_minus_visible", kinds == "location"), ("hands_full_minus_visible", reasons == "hands_full")):
                d_est = float(y[mask].mean() - y[vis].mean())
                d_boot = wmean(y[mask], W[:, mask]) - wmean(y[vis], W[:, vis])
                s = summary(d_est, d_boot)
                s["reading"] = read_threshold(s, MARGIN_NATS, "rule larger", "visible larger", "no difference")
                s["n"] = [int(mask.sum()), int(vis.sum())]
                # printed: reweight the rule kind to the visible items' history-length distribution
                hb = np.array([bin_of(h, HIST_BINS) for h in hist])
                target = Counter(hb[vis])
                wts = np.zeros(len(y))
                for name2, cnt in target.items():
                    j = mask & (hb == name2)
                    if j.sum():
                        wts[j] = cnt / vis.sum() / j.sum()
                s["printed_reweighted_to_visible_history_mix"] = float((wts * y).sum() / wts.sum() - y[vis].mean()) if wts.sum() else None
                b2[name] = s
            b2["means"] = {k: {"n": int((kinds == k).sum()), "mean": float(y[kinds == k].mean())} for k in ("visible", "location", "holding")}
            cell["B2_kind_contrasts_take_items"] = b2
            res[ro] = cell
        # B3 (exploratory): yes/no effect against the neutral-line yes/no log-odds
        rows = [(t, effect(scores[m], t["id"], "R2"), scores[m].get((t["id"], "R2_absent"))) for t in items]
        rows = [(t, y, n) for t, y, n in rows if y is not None and n is not None]
        g = [t["game_id"] for t, _, _ in rows]
        B = Boot(g); W = B.weights(g)
        y = np.array([r[1] for r in rows]); x = np.array([r[2] for r in rows])
        s = summary(float(np.polyfit(x, y, 1)[0]), wslope(x, y, W))
        neutral = defaultdict(list)
        for t, _, n in rows:
            neutral[f"{t['_kind']}|{bin_of(t['_lag'], LAG_BINS) if t['_lag'] else 'none'}"].append(n)
        res["B3_exploratory"] = {"slope_of_yesno_effect_on_neutral_logodds": s, "n": len(rows),
                                 "neutral_logodds_mean_by_kind_and_lag": {k: {"n": len(v), "mean": float(np.mean(v))}
                                                                          for k, v in sorted(neutral.items())}}
        out["models"][m] = res
    out["undefined_lag_take"] = dict(out["undefined_lag_take"])
    return out


# ------------------------------------------------------------------------------------------------ (c)

def analysis_c(items: list[dict], scores: dict) -> dict:
    out = {"C1": {}, "C2": {}}
    loc = [t for t in items if kind_of(t["determination_reason"]) == "location"]
    s0 = [t for t in loc if t["history_len"] == 0]
    later = [t for t in loc if t["history_len"] >= 1]
    verb = lambda t: t["action"].split(" ", 1)[0]
    mix0 = Counter(verb(t) for t in s0)
    out["C1_counts"] = {"step0": len(s0), "later": len(later), "step0_action_mix": dict(mix0),
                        "later_action_mix": dict(Counter(verb(t) for t in later))}
    for m in MODELS:
        out["C1"][m] = {}
        for ro in ("R1", "R2"):
            rows = [(t, effect(scores[m], t["id"], ro)) for t in s0 + later]
            rows = [(t, y) for t, y in rows if y is not None]
            g = [t["game_id"] for t, _ in rows]
            B = Boot(g); W = B.weights(g)
            y = np.array([v for _, v in rows])
            is0 = np.array([t["history_len"] == 0 for t, _ in rows])
            vb = np.array([verb(t) for t, _ in rows])
            wts = np.zeros(len(y))
            n_later = Counter(vb[~is0])
            for v, c in mix0.items():
                j = (~is0) & (vb == v)
                if j.sum():
                    wts[j] = c / is0.sum() / j.sum()
            s_0 = summary(float(y[is0].mean()), wmean(y[is0], W[:, is0]))
            s_0["reading"] = read_threshold(s_0, MARGIN_NATS, "present without any history", "below zero",
                                            "absent without history", above=MARGIN_NATS)
            later_est = float((wts * y).sum() / wts.sum())
            later_boot = (W * wts * y).sum(axis=1) / (W * wts).sum(axis=1)
            diff = summary(float(y[is0].mean()) - later_est, wmean(y[is0], W[:, is0]) - later_boot)
            out["C1"][m][ro] = {"step0": s_0, "n_step0": int(is0.sum()),
                                "later_reweighted_to_step0_action_mix": summary(later_est, later_boot),
                                "n_later": int((~is0).sum()), "difference_printed": diff,
                                "later_unweighted_mean": float(y[~is0].mean())}
    for m in ("qwen3-8b", "llama3.1-8b"):
        sc = scores[m]
        rows = []
        for t in items:
            i = t["id"]
            need = [sc.get((i, "V1_" + c)) for c in ("aligned", "swapped", "cf_aligned", "cf_swapped")]
            if any(v is None for v in need):
                continue
            real, cf = need[0] - need[1], need[2] - need[3]
            rows.append((t, real, cf))
        g = [t["game_id"] for t, _, _ in rows]
        B = Boot(g); W = B.weights(g)
        real = np.array([r[1] for r in rows]); cf = np.array([r[2] for r in rows])
        cell = {"n": len(rows), "n_games": len(set(g)),
                "real_effect": summary(float(real.mean()), wmean(real, W)),
                "cf_effect": summary(float(cf.mean()), wmean(cf, W))}
        d = summary(float((cf - real).mean()), wmean(cf - real, W))
        d["reading"] = read_threshold(d, MARGIN_NATS, "counterfactual larger", "real larger", "no difference")
        d["beyond_0.5"] = abs(d["estimate"]) > MARGIN_NATS
        cell["C2_cf_minus_real"] = d
        h0 = np.array([t["history_len"] == 0 for t, _, _ in rows])
        for name, mask in (("history_0", h0), ("history_1plus", ~h0)):
            cell[f"printed_{name}"] = {"n": int(mask.sum()),
                                       **summary(float((cf - real)[mask].mean()), wmean((cf - real)[mask], W[:, mask]))}
        out["C2"][m] = cell
    return out


# ------------------------------------------------------------------------------------------------ (d)

def analysis_d(archive: str, k: int, cap: int) -> dict:
    from wf.research.natcons import archive as A  # natural-consequence branch, ebc6dab, on sys.path first
    d = A.load_stage1b(archive, k=k, cap=cap)
    out = {"n_states": d["n_states"], "unlabelled_candidates": d["unlabelled_candidates"], "candidate_rule": [k, cap],
           "models": {}}
    for m, steps in d["steps"].items():
        sfg_b = [c["L"]["blind"] for s in steps for c in s.cands if c["sfg"] and c["L"].get("blind") is not None]
        tau = A.blind_threshold(sfg_b)
        wg = [c for s in steps for c in s.cands if c["works"] and c["goal"]
              and c["L"].get("blind") is not None and c["L"].get("aware") is not None]
        share_b = float(np.mean([c["L"]["blind"] > tau for c in wg])) if wg else None
        aw = sorted(c["L"]["aware"] for c in wg)
        # per-prompt calibration: smallest grid threshold with aware's working-goal acceptance <= blind's at tau
        cands_thr = sorted(set(aw)) + [max(aw) + 1 / 64] if aw else [tau]
        tau_aw = next(th for th in [min(aw) - 1 / 64] + cands_thr if np.mean([x > th for x in aw]) <= share_b + 1e-12) if aw else tau
        cell = {"sfg_scored": len(sfg_b), "thresholds": {"logodds0": [0.0, 0.0], "common_calibrated": [tau, tau],
                                                          "per_prompt_calibrated": [tau_aw, tau]},
                "working_goal_acceptance_blind_at_common": share_b,
                "working_goal_acceptance_aware_at_own": float(np.mean([x > tau_aw for x in aw])) if aw else None}
        games = sorted({s.game for s in steps})
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(games), size=(N_BOOT, len(games)))
        for name, (ta, tb) in cell["thresholds"].items():
            per = defaultdict(lambda: defaultdict(float))
            skipped = 0
            for s in steps:
                eb = A.executed(s, "blind", tb)
                if len(s.cands) == 1:
                    ea = 0
                elif all(c["L"].get("aware") is not None for c in s.cands):
                    ea = A.executed(s, "aware", ta)
                else:
                    skipped += 1
                    continue
                g = per[s.game]
                ca, cb = s.cands[ea], s.cands[eb]
                g["tc_sfg"] += int(ca["sfg"]) - int(cb["sfg"])
                g["harm_net"] += int((not ca["works"]) and cb["works"]) - int(ca["works"] and not cb["works"])
                g["pivotal"] += int(ea != eb)
                g["states"] += 1
                if any(c["sfg"] for c in s.cands):
                    g["sfg_states"] += 1
                    g["sfg_cond"] += int(ca["sfg"]) - int(cb["sfg"])
                rec = A.step_record(s, tb)
                g["pivotal_exposure"] += rec["pivotal_exposure"]
            gm = {k_: np.array([per[gg][k_] if gg in per else 0.0 for gg in games]) for k_ in
                  ("tc_sfg", "harm_net", "pivotal", "states", "sfg_states", "sfg_cond", "pivotal_exposure")}
            res = {"states_skipped_missing_aware_score": skipped, "games": len(games)}
            for k_, lab, pos, neg in (("tc_sfg", "D1_net_task_caused_failing_executions_per_episode",
                                       "aware executes more failing goal-object actions", "aware executes fewer"),
                                      ("harm_net", "D2_net_decision_harm_per_episode",
                                       "aware causes net decision harm", "aware causes net decision benefit")):
                boot = gm[k_][draws].mean(axis=1)
                s_ = summary(float(gm[k_].mean()), boot)
                s_["reading"] = read_threshold(s_, D_MARGIN, pos, neg, "no difference beyond the margin")
                # printed qualifier (natcons outcome row 2): a determined sign whose 90% interval lies inside the margin
                if s_["reading"] in (pos, neg) and -D_MARGIN < s_["ci90"][0] and s_["ci90"][1] < D_MARGIN:
                    s_["reading"] += " (within the margin)"
                res[lab] = s_
            pe = float(gm["pivotal_exposure"].mean())
            res["pivotal_exposure_per_episode"] = pe
            if res["D1_net_task_caused_failing_executions_per_episode"]["reading"] == "no difference beyond the margin" and pe < D_MARGIN:
                res["D1_net_task_caused_failing_executions_per_episode"]["reading"] = "no difference beyond the margin (bounded by exposure)"
            res["pivotal_decisions_per_episode"] = float(gm["pivotal"].mean())
            num, den = gm["sfg_cond"], gm["sfg_states"]
            bnum, bden = num[draws].sum(axis=1), den[draws].sum(axis=1)
            res["D3_conditional_net_share_on_states_with_sfg"] = {
                "n_states": int(den.sum()), **summary(float(num.sum() / den.sum()) if den.sum() else float("nan"),
                                                     bnum / np.where(bden > 0, bden, np.nan))}
            cell[name] = res
        out["models"][m] = cell
    return out


# ------------------------------------------------------------------------------------------------ post-review additions
# Added after the independent review of cfda6a9 (review_paperA_cpu_prework_2026-12-14.md). Everything here is printed,
# not read by a pre-stated rule, and labelled "found in review" in the results note.

def settling_lags(history_text: str, action: str) -> dict:
    """All facts that settle a take failure under the collector's rules, each with the lag of its latest observation."""
    from wf.data.transitions import history_facts
    m = re.fullmatch(r"take (.+) from (.+)", action)
    if not m:
        return {}
    obj, rec = m[1], m[2]
    f = history_facts(history_text)
    out = {}
    if f.knows_position and f.location != rec:
        out["location"] = lag_of(history_text, action, "away_from_receptacle")
    if f.knows_position and f.holding is not None:
        out["holding"] = lag_of(history_text, action, "hands_full")
    if rec in f.closed or (rec in f.contents and obj not in f.contents[rec]):
        out["visible"] = lag_of(history_text, action, "contents_or_open_state")
    return out


def post_review_a(res_a: dict, items: list[dict], scores: dict, a1_items_path: str) -> dict:
    from scipy.stats import spearmanr
    idx = {r["id"]: r for r in (json.loads(x) for x in open(a1_items_path))}
    by_id = {t["id"]: t for t in items}
    ids = sorted(i for i in idx if i in by_id)
    out = {}
    for m in MODELS:
        out[m] = {}
        for ro in ("R1", "R2"):
            rows = [(i, effect(scores[m], i, ro), idx[i]["total"]) for i in ids]
            rows = [r for r in rows if r[1] is not None]
            g = [by_id[i]["game_id"] for i, _, _ in rows]
            y = np.array([r[1] for r in rows]); x = np.array([r[2] for r in rows])
            W = Boot(g).weights(g)
            bulk = x > -1
            sl = summary(float(np.polyfit(x[bulk], y[bulk], 1)[0]), wslope(x[bulk], y[bulk], W[:, bulk]))
            sl["reading_if_the_rule_were_applied"] = read_slope(sl)
            tail = summary(float(y[~bulk].mean() - y[bulk].mean()), wmean(y[~bulk], W[:, ~bulk]) - wmean(y[bulk], W[:, bulk]))
            def rec_named(i):
                t = by_id[i]
                mm = re.fullmatch(r"take \w+ \d+ from (\w+) \d+", t["action"])
                return mm is not None and re.search(rf"\b{mm[1]} \d+\b", "\n".join(t["history_text"].splitlines()[2:])) is not None
            notnamed = np.array([not rec_named(i) for i, _, _ in rows])
            nn = {"n": int(notnamed.sum()),
                  "A1_excess_over_index": summary(float((y - x)[notnamed].mean()), wmean((y - x)[notnamed], W[:, notnamed])),
                  "A2_slope": summary(float(np.polyfit(x[notnamed], y[notnamed], 1)[0]), wslope(x[notnamed], y[notnamed], W[:, notnamed])),
                  "index_mean": float(x[notnamed].mean())}
            out[m][ro] = {"n_bulk_index_above_minus1": int(bulk.sum()), "slope_on_bulk": sl,
                          "spearman_all_items": float(spearmanr(x, y).correlation),
                          "tail_minus_bulk_mean_effect": tail,
                          "median_excess_over_index": float(np.median(y - x)),
                          "receptacle_type_not_named_in_history": nn}
    out["index_tail_share_below_minus1"] = float(np.mean([idx[i]["total"] < -1 for i in ids]))
    return out


def post_review_b(items: list[dict], scores: dict) -> dict:
    take = [t for t in items if t["action"].startswith("take ")]
    for t in take:
        t["_settle"] = settling_lags(t["history_text"], t["action"])
    sets = Counter("+".join(sorted(t["_settle"])) for t in take)
    out = {"settling_fact_sets_take_items": dict(sets),
           "reason_by_set": {r: dict(Counter("+".join(sorted(t["_settle"])) for t in take if t["determination_reason"] == r))
                             for r in sorted({t["determination_reason"] for t in take})},
           "models": {}}
    for m in MODELS:
        out["models"][m] = {}
        for ro in ("R1", "R2"):
            cell = {}
            for name, sel in (("location_only", lambda t: set(t["_settle"]) == {"location"}),
                              ("visible_only", lambda t: set(t["_settle"]) == {"visible"}),
                              ("location_only_history1plus", lambda t: set(t["_settle"]) == {"location"} and t["history_len"] >= 1)):
                rows = [(t, effect(scores[m], t["id"], ro)) for t in take if sel(t)]
                rows = [(t, y) for t, y in rows if y is not None and min(t["_settle"].values()) is not None]
                if len(rows) < 30:
                    cell[name] = {"n": len(rows)}
                    continue
                g = [t["game_id"] for t, _ in rows]
                W = Boot(g).weights(g)
                y = np.array([v for _, v in rows]); lag = np.array([min(t["_settle"].values()) for t, _ in rows], float)
                x = np.log2(lag)
                c = {"n": len(rows), "n_games": len(set(g)), "lag_bins": dict(Counter(bin_of(int(v), LAG_BINS) for v in lag)),
                     "mean": summary(float(y.mean()), wmean(y, W))}
                if np.var(x) > 0:
                    c["slope_per_doubling_of_nearest_lag"] = summary(float(np.polyfit(x, y, 1)[0]), wslope(x, y, W))
                cell[name] = c
            # exclusive-kind contrast (printed): location only minus visible only
            lo = [(t, effect(scores[m], t["id"], ro)) for t in take if set(t["_settle"]) == {"location"}]
            vi = [(t, effect(scores[m], t["id"], ro)) for t in take if set(t["_settle"]) == {"visible"}]
            lo = [(t, y) for t, y in lo if y is not None]; vi = [(t, y) for t, y in vi if y is not None]
            g = [t["game_id"] for t, _ in lo + vi]
            W = Boot(g).weights(g)
            y = np.array([v for _, v in lo + vi]); isl = np.array([True] * len(lo) + [False] * len(vi))
            cell["location_only_minus_visible_only"] = summary(float(y[isl].mean() - y[~isl].mean()),
                                                               wmean(y[isl], W[:, isl]) - wmean(y[~isl], W[:, ~isl]))
            out["models"][m][ro] = cell
        # B3 artifact check: slopes of each arm on the neutral score, and their correlations
        rows = [(scores[m].get((t["id"], "R2_aligned")), scores[m].get((t["id"], "R2_swapped")), scores[m].get((t["id"], "R2_absent")))
                for t in items]
        rows = np.array([r for r in rows if None not in r])
        a, s_, n = rows[:, 0], rows[:, 1], rows[:, 2]
        out["models"][m]["B3_artifact_check"] = {"slope_aligned_on_neutral": float(np.polyfit(n, a, 1)[0]),
                                                 "slope_swapped_on_neutral": float(np.polyfit(n, s_, 1)[0]),
                                                 "corr_aligned_neutral": float(np.corrcoef(a, n)[0, 1]),
                                                 "corr_swapped_neutral": float(np.corrcoef(s_, n)[0, 1]),
                                                 "neutral_mean": float(n.mean())}
    return out


def post_review_d(archive: str, k: int, cap: int) -> dict:
    """Decomposition of aware-versus-blind decision differences at the with-list agent's states (printed)."""
    from wf.research.natcons import archive as A
    d = A.load_stage1b(archive, k=k, cap=cap)
    out = {}
    for m, steps in d["steps"].items():
        sfg_b = [c["L"]["blind"] for s in steps for c in s.cands if c["sfg"] and c["L"].get("blind") is not None]
        tau = A.blind_threshold(sfg_b)
        games = sorted({s.game for s in steps})
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(games), size=(N_BOOT, len(games)))
        cell = {}
        for name, thr in (("logodds0", 0.0), ("common_calibrated", tau)):
            cats = Counter()
            per = defaultdict(lambda: defaultdict(float))
            for s in steps:
                eb = A.executed(s, "blind", thr)
                ea = 0 if len(s.cands) == 1 else A.executed(s, "aware", thr)
                ca, cb = s.cands[ea], s.cands[eb]
                kind = lambda c: "sfg" if c["sfg"] else ("goal_fail" if (c["goal"] and not c["works"]) else
                                                         ("goal_work" if c["goal"] else ("other_work" if c["works"] else "other_fail")))
                if (not ca["works"]) and cb["works"]:
                    cats[f"harm: aware {kind(ca)}, blind {kind(cb)}"] += 1
                    per[s.game]["harm_via_sfg"] += int(ca["sfg"])
                    per[s.game]["harm_via_other"] += int(not ca["sfg"])
                if ca["works"] and not cb["works"]:
                    cats[f"benefit: aware {kind(ca)}, blind {kind(cb)}"] += 1
                    per[s.game]["benefit_vs_sfg"] += int(cb["sfg"])
                    per[s.game]["benefit_vs_other"] += int(not cb["sfg"])
            res = {"categories": dict(cats.most_common())}
            for k_ in ("harm_via_sfg", "harm_via_other", "benefit_vs_sfg", "benefit_vs_other"):
                v = np.array([per[g][k_] if g in per else 0.0 for g in games])
                res[k_ + "_per_episode"] = summary(float(v.mean()), v[draws].mean(axis=1))
            net_sfg = np.array([per[g]["harm_via_sfg"] - per[g]["benefit_vs_sfg"] if g in per else 0.0 for g in games])
            net_oth = np.array([per[g]["harm_via_other"] - per[g]["benefit_vs_other"] if g in per else 0.0 for g in games])
            res["net_harm_through_sfg_per_episode"] = summary(float(net_sfg.mean()), net_sfg[draws].mean(axis=1))
            res["net_harm_through_other_actions_per_episode"] = summary(float(net_oth.mean()), net_oth[draws].mean(axis=1))
            cell[name] = res
        out[m] = cell
    return out


# ------------------------------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("abc")
    a.add_argument("--rq2", required=True)
    a.add_argument("--runs", required=True)
    a.add_argument("--a1games", required=True)
    a.add_argument("--step0", default="notes/step0_by_history_metrics.json")
    a.add_argument("--out", required=True)
    d = sub.add_parser("d")
    d.add_argument("--archive", required=True)
    d.add_argument("--natcons", required=True, help="checkout of research/natural-consequence-design at ebc6dab")
    d.add_argument("--states", required=True)
    d.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "abc":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        items = load_items(args.rq2)
        scores, hashes = load_scores(args.rq2, args.runs)
        g = gate(items, scores, args.step0)
        res = {"what": "Paper A CPU pre-work (a)-(c), post hoc; plan notes/research/paperA_cpu_prework_plan.md",
               "seed": SEED, "n_boot": N_BOOT, "n_items": len(items), "inputs_sha256": hashes, "gate": g}
        if g["pass"]:
            res["a"] = analysis_a(items, scores, args.a1games, args.rq2)
            res["b"] = analysis_b(items, scores)
            res["c"] = analysis_c(items, scores)
            res["post_review"] = {"a": post_review_a(res["a"], items, scores,
                                                     os.path.join(os.environ.get("TMPDIR", "/tmp"), "paperA_a1_items.jsonl")),
                                  "b": post_review_b(items, scores)}
        json.dump(res, open(args.out, "w"), indent=1, sort_keys=True, default=str)
        print("gate pass:", g["pass"])
    else:
        sys.path.insert(0, os.path.abspath(args.natcons))
        os.chdir(args.natcons)
        res = {"what": "Paper A CPU pre-work (d), post hoc; natcons loaders at ebc6dab",
               "states_file_sha256": sha256(args.states), "seed": SEED, "n_boot": N_BOOT,
               "primary_k20_cap8": analysis_d(args.archive, 20, 8),
               "printed_k3_cap4": analysis_d(args.archive, 3, 4),
               "post_review_decomposition_k20_cap8": post_review_d(args.archive, 20, 8)}
        json.dump(res, open(args.out, "w"), indent=1, sort_keys=True, default=str)
        print("done")


if __name__ == "__main__":
    main()
