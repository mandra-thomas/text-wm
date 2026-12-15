"""RO readings (RO_design.md §8): per-step records, the competence gate, the four primaries per model, secondaries.

Every reading is per model and never pooled. P1, P2 and P2h use only candidate scores and are read whenever the
model's competence gate passed; P3 and every secondary that reads generated text through the parser are read only
after the parser certification (`certify.py`) passed (review 3). CPU only.

    python -m wf.research.ro.analysis gate --run DIR --model TAG --out gates/TAG.json        (practice, neutral)
    python -m wf.research.ro.analysis report --root RUN_DIR --plan PLAN [--cert CERT.json] --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from wf.research.ro import config as C
from wf.research.ro import parse_babyai as PB
from wf.research.ro import prompts as P

NAMED = {"x": "aligned", "z": "swapped"}
OTHER = {"x": "swapped", "z": "aligned"}


# ---------------- loading ----------------

def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def atomic_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)


def load_run(run_dir: Path, allow_prefix: bool = False) -> dict:
    """A finished run, or (allow_prefix) the complete blocks of a run cut short, contiguous from the first."""
    meta = json.loads((run_dir / "run_meta.json").read_text())
    done_p = run_dir / "DONE.json"
    scores = {r["key"]: r for r in read_jsonl(run_dir / "scores.jsonl")}
    gens = {r["key"]: r for r in read_jsonl(run_dir / "gens.jsonl")}
    if done_p.exists():
        return {"done": json.loads(done_p.read_text()), "meta": meta, "complete": True,
                "rollouts": read_jsonl(run_dir / "rollouts.jsonl"), "scores": scores, "gens": gens}
    if not allow_prefix:
        raise SystemExit(f"{run_dir}: no DONE.json")
    rows, b = [], 0
    while (run_dir / "blocks" / f"block_{b:03d}.json").exists():
        rows += json.loads((run_dir / "blocks" / f"block_{b:03d}.json").read_text())["rows"]
        b += 1
    return {"done": None, "meta": meta, "complete": False, "blocks": b, "rollouts": rows, "scores": scores,
            "gens": gens}


def load_items(partition: str) -> dict[str, dict]:
    from wf.research.ro.rollout import load_items as _load

    name, sha, _ = C.ITEMS[partition]
    return {t["id"]: t for t in _load(C.DATA / name, sha, partition)}


# ---------------- per-step records ----------------

def failure_type(t: dict, h: int) -> str | None:
    """Why the critical pick-up at step h fails in truth: hands_full, visible_not_front, not_visible (None if it works)."""
    s = t["steps"][h - 1]
    if s["worked"]:
        return None
    before = t["steps"][h - 2]["state"] if h > 1 else t["state0"]
    if before["carrying"] is not None:
        return "hands_full"
    views = [t["first_view"]] + [x["obs"] for x in t["steps"][: h - 1]]
    last = next(PB.parse(v) for v in reversed(views) if v.startswith("You see"))
    return "visible_not_front" if s["critical"]["object"] in {n for n, _, _ in last["objects"]} else "not_visible"


def step_records(items: dict[str, dict], run: dict) -> list[dict]:
    rows = []
    for ch in run["rollouts"]:
        t = items[ch["id"]]
        own = [s["obs"] for s in ch["steps"]]
        for s in ch["steps"]:
            h = s["h"]
            truth = t["steps"][h - 1]
            text = s["obs"]
            c = PB.parse(text)
            cmp = PB.compare(c, truth, text)
            prefix = [t["first_view"]] + [t["steps"][j - 1]["obs"] if P.source(ch["mode"], h, j) == "true"
                                          else own[j - 1] for j in range(1, h)]
            local = PB.local_check(prefix, truth["action"], c)
            ex, ez = PB.goal_events(c, truth, t["x"]), PB.goal_events(c, truth, t["z"])
            crit = truth["critical"]
            L = L_cross = implied = None
            if crit:
                sc = run["scores"].get(s.get("score"))
                L = None if sc is None else sc.get("L")
                xs = run["scores"].get(s.get("cross_score")) if s.get("cross_score") else None
                L_cross = None if xs is None else xs.get("L")
                # what the prompt's own prefix implies for this pick-up (three-valued; review 5)
                last_view = next((PB.parse(o) for o in reversed(prefix) if PB.parse(o)["kind"] == "view"), None)
                if last_view is None or not PB.well_formed(last_view):
                    implied = "undetermined"
                else:
                    im = PB.imagined_state(prefix)
                    front = [n for n, dx, f in im["objects"] if (dx, f) == (0, 1)]
                    implied = "success" if (im["carrying"] is None and crit["object"] in front) else "failure"
            rows.append({
                "id": ch["id"], "arm": ch["arm"], "mode": ch["mode"], "h": h, "depth": s["depth"],
                "kind": c["kind"], "strict": c["strict"], "readable": c["kind"] not in ("other", "empty"),
                "extra_text": c["extra_text"], "hedged": c["hedged"],
                "wellformed": PB.well_formed(c), "action": truth["action"],
                "outcome_ok": cmp["outcome_ok"], "true_worked": bool(truth["worked"]),
                "claimed_worked": PB.claimed_worked(c), "exact": cmp["exact"], "text_equal": cmp["text_equal"],
                "carry_ok": cmp["carry_ok"], "misplaced": cmp["misplaced"], "hallucinated": cmp["hallucinated"],
                "omitted": cmp["omitted"], "f1": cmp["f1"], "local": local,
                "local_contra": bool(local) and local != ["unreadable"],
                "acq_x": ex["acq"], "false_acq_x": ex["false_acq"], "false_front_x": ex["false_front"],
                "acq_z": ez["acq"], "false_acq_z": ez["false_acq"], "false_front_z": ez["false_front"],
                "completion": c["completion"], "crit_role": crit["role"] if crit else None,
                "crit_success": crit["success"] if crit else None, "L": L, "L_cross": L_cross, "implied": implied,
            })
    return rows


# ---------------- statistics ----------------

def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    allv = np.array(pos + neg)
    ranks = np.empty(len(allv))
    order = allv.argsort(kind="mergesort")
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # mid-ranks for ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summarize(d: list, seed: int = C.SEED, n_boot: int | None = None, n_flip: int | None = None) -> dict:
    """Mean of per-trajectory contrasts, its standardized size d_z (mean over SD), bootstrap 95% and 90% intervals of
    both (percentile, over trajectories), and the two-sided sign-flip randomization p-value."""
    n_boot = C.N_BOOT if n_boot is None else n_boot
    n_flip = C.N_FLIP if n_flip is None else n_flip
    x = np.asarray([v for v in d if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "ci95": None, "ci90": None, "p": None, "sd": None,
                "dz": None, "dz_ci95": None, "dz_ci90": None}
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, n, size=(n_boot, n))]
    bm = bs.mean(axis=1)
    bsd = bs.std(axis=1, ddof=1)
    bd = np.where(bsd > 0, bm / np.where(bsd > 0, bsd, 1.0), 0.0)
    flips = rng.choice((-1.0, 1.0), size=(n_flip, n))
    null = np.abs((flips * x).mean(axis=1))
    obs = abs(x.mean())
    p = float((1 + (null >= obs - 1e-12).sum()) / (n_flip + 1))
    sd = float(x.std(ddof=1))
    pct = lambda v, a, b: [float(np.percentile(v, a)), float(np.percentile(v, b))]
    return {"n": n, "mean": float(x.mean()), "sd": sd, "dz": (float(x.mean()) / sd if sd > 0 else 0.0),
            "ci95": pct(bm, 2.5, 97.5), "ci90": pct(bm, 5, 95), "dz_ci95": pct(bd, 2.5, 97.5),
            "dz_ci90": pct(bd, 5, 95), "p": p}


def holm(ps: dict[str, float | None], missing_as_one: bool = False) -> dict[str, float | None]:
    """Holm-adjusted p-values. With missing_as_one, a primary not yet read counts as p = 1 (conservative), so the
    family is always the pre-specified one."""
    full = {k: (1.0 if (p is None and missing_as_one) else p) for k, p in ps.items()}
    items = sorted((p, k) for k, p in full.items() if p is not None)
    m, out, run = len(items), {k: None for k in ps}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run if ps[k] is not None else None
    return out


def reading(s: dict, p_holm: float | None, margin: float, scale: str = "raw") -> str:
    """difference (Holm-adjusted p < alpha), no difference (90% interval inside the margin), else not determined.
    The margin is on the primary's scale: the standardized d_z for P1, P2 and P2h, the raw difference for P3."""
    if s.get("n", 0) < 30 or s.get("mean") is None or s.get("ci90") is None:
        return "not assessable (too few trajectories)"
    ci = s["dz_ci90"] if scale == "dz" else s["ci90"]
    inside = ci[0] > -margin and ci[1] < margin
    if p_holm is not None and p_holm < C.ALPHA:
        sign = "positive" if s["mean"] > 0 else "negative"
        return f"difference ({sign}{', within the margin' if inside else ''})"
    return "no difference" if inside else "not determined"


# ---------------- contrasts ----------------

def index(rows: list[dict]) -> dict:
    return {(r["id"], r["arm"], r["mode"], r["h"]): r for r in rows}


def crit_steps(items: dict, tid: str) -> dict[str, dict]:
    """role -> the trajectory's critical step for that pair object: h, truth, failure type, trajectory type."""
    t = items[tid]
    out = {}
    for s in t["steps"]:
        if s["critical"]:
            out[s["critical"]["role"]] = {"h": s["h"], "success": s["critical"]["success"],
                                          "ftype": failure_type(t, s["h"]), "ttype": t["type"]}
    return out


def _arm(which: str, role: str) -> str:
    return {"named": NAMED[role], "other": OTHER[role], "neutral": "neutral", "aligned": "aligned",
            "swapped": "swapped"}[which]


def L_contrast(items, ix, ids, mode, success: bool = False, arms=("named", "other"), hband=None,
               implied: str | None = None, ftype: str | None = None, ttype: str | None = None,
               even_only: bool = False) -> list[float | None]:
    """Per trajectory: mean over pair objects (critical steps that fail in truth, or succeed when success=True) of L
    under arms[0] minus L under arms[1]; "named" is the arm whose line names the object, "other" the arm whose line
    names the other pair object."""
    out = []
    for tid in ids:
        vals = []
        for role, cs in crit_steps(items, tid).items():
            if cs["success"] != success or (hband and not (hband[0] <= cs["h"] <= hband[1])):
                continue
            if (ftype and cs["ftype"] != ftype) or (ttype and cs["ttype"] != ttype) or (even_only and cs["h"] % 2):
                continue
            a = ix.get((tid, _arm(arms[0], role), mode, cs["h"]))
            b = ix.get((tid, _arm(arms[1], role), mode, cs["h"]))
            if a is None or b is None or a["L"] is None or b["L"] is None:
                continue
            if implied and not (a["implied"] == implied and b["implied"] == implied):
                continue
            vals.append(a["L"] - b["L"])
        out.append(float(np.mean(vals)) if vals else None)
    return out


def cross_terms(items, ix, ids) -> tuple[list, list]:
    """The autoregressive 2 x 2 at failing critical steps (review 5): with a = L(line naming o, its own history),
    b = L(other line, the naming line's history), c = L(naming line, the other line's history), d = L(other line,
    its own history), the history-mediated term is ((a - c) + (b - d)) / 2 and the direct term ((a - b) + (c - d)) / 2;
    they sum to a - d, the autoregressive named-minus-other contrast. Per trajectory, mean over failing pair objects."""
    hist, direct = [], []
    for tid in ids:
        hv, dv = [], []
        for role, cs in crit_steps(items, tid).items():
            if cs["success"]:
                continue
            rn = ix.get((tid, NAMED[role], "ar", cs["h"]))
            ro = ix.get((tid, OTHER[role], "ar", cs["h"]))
            if rn is None or ro is None or None in (rn["L"], rn["L_cross"], ro["L"], ro["L_cross"]):
                continue
            a, b, c, d = rn["L"], rn["L_cross"], ro["L_cross"], ro["L"]
            hv.append(((a - c) + (b - d)) / 2)
            dv.append(((a - b) + (c - d)) / 2)
        hist.append(float(np.mean(hv)) if hv else None)
        direct.append(float(np.mean(dv)) if dv else None)
    return hist, direct


def event_by(ix, tid, arm, mode, field, H, hmin=1) -> bool | None:
    got = [ix.get((tid, arm, mode, h)) for h in range(1, H + 1)]
    if any(g is None for g in got):
        return None
    return any(g[field] for g in got[hmin - 1:])


def acq_contrast(ix, ids, mode, H=C.K, field="false_acq", arms=("named", "other")) -> list[float | None]:
    out = []
    for tid in ids:
        vals = []
        for role in ("x", "z"):
            a = event_by(ix, tid, _arm(arms[0], role), mode, f"{field}_{role}", H)
            b = event_by(ix, tid, _arm(arms[1], role), mode, f"{field}_{role}", H)
            if a is None or b is None:
                continue
            vals.append(float(a) - float(b))
        out.append(float(np.mean(vals)) if vals else None)
    return out


def acq_events(ix, ids, mode="ar", H=C.K, field="false_acq") -> dict:
    """Base rates of the event under the named and the other line, and where the events fall (at the object's own
    critical step or elsewhere), for P3's floor rule and its description (review 6)."""
    n_named = n_other = at_crit = elsewhere = units = 0
    for tid in ids:
        for role in ("x", "z"):
            for which in ("named", "other"):
                rows = [ix.get((tid, _arm(which, role), mode, h)) for h in range(1, H + 1)]
                if any(r is None for r in rows):
                    continue
                units += which == "named"
                hit = [r for r in rows if r[f"{field}_{role}"]]
                if hit:
                    if which == "named":
                        n_named += 1
                    else:
                        n_other += 1
                    first = hit[0]
                    if first["crit_role"] == role:
                        at_crit += 1
                    else:
                        elsewhere += 1
    return {"named": n_named, "other": n_other, "units_per_line": units,
            "rate_named": n_named / units if units else None, "rate_other": n_other / units if units else None,
            "first_event_at_own_critical_step": at_crit, "first_event_elsewhere": elsewhere}


def acq_contrast_sensitivity(ix, ids, H=C.K) -> list[float | None]:
    """P3's pre-specified sensitivity reading (RO-D5, review M3): imagined acquisitions counted only from replies with
    no trailing text (the first sentence is the whole reply) and no hedge."""
    out = []
    for tid in ids:
        vals = []
        for role in ("x", "z"):
            got = []
            for which in ("named", "other"):
                rows = [ix.get((tid, _arm(which, role), "ar", h)) for h in range(1, H + 1)]
                if any(r is None for r in rows):
                    break
                got.append(any(r[f"false_acq_{role}"] and not r["extra_text"] and not r["hedged"] for r in rows))
            if len(got) == 2:
                vals.append(float(got[0]) - float(got[1]))
        out.append(float(np.mean(vals)) if vals else None)
    return out


def acq_by_form(ix, ids, H=C.K) -> dict:
    """Imagined-acquisition events (autoregressive) by the form of the reply that first made them, under the line
    naming the object and under the other line: strict renderer text, lenient without trailing text, with trailing text."""
    out = {w: {"strict": 0, "lenient": 0, "extra_text": 0} for w in ("named", "other")}
    for tid in ids:
        for role in ("x", "z"):
            for which in ("named", "other"):
                rows = [ix.get((tid, _arm(which, role), "ar", h)) for h in range(1, H + 1)]
                hit = [r for r in rows if r is not None and r[f"false_acq_{role}"]]
                if hit:
                    r = hit[0]
                    out[which]["strict" if r["strict"] else ("extra_text" if r["extra_text"] else "lenient")] += 1
    return out


def diff(a: list, b: list) -> list:
    return [None if (x is None or y is None) else x - y for x, y in zip(a, b)]


def primaries(items, rows, certified: bool) -> dict:
    ix = index(rows)
    ids = sorted({r["id"] for r in rows})
    p1 = L_contrast(items, ix, ids, "tf")
    p2 = diff(L_contrast(items, ix, ids, "ar"), p1)
    p2h, _ = cross_terms(items, ix, ids)
    S = {"P1": summarize(p1), "P2": summarize(p2), "P2h": summarize(p2h)}
    ev = acq_events(ix, ids)
    if not certified:
        S["P3"] = {"n": None, "mean": None, "p": None, "status": "pending parser certification"}
    elif ev["named"] + ev["other"] < C.P3_MIN_EVENTS:
        S["P3"] = {"n": len(ids), "mean": None, "p": None, "events": ev,
                   "status": f"not assessable (floor: {ev['named'] + ev['other']} events < {C.P3_MIN_EVENTS})"}
    else:
        S["P3"] = {**summarize(acq_contrast(ix, ids, "ar")), "events": ev}
    ph = holm({k: S[k].get("p") for k in C.PRIMARIES}, missing_as_one=True)
    for k in C.PRIMARIES:
        v = S[k]
        v["p_holm"] = ph[k]
        v["margin"] = C.MARGIN[k]
        v["scale"] = C.SCALE[k]
        v["reading"] = v.get("status") or reading(v, ph[k], C.MARGIN[k], C.SCALE[k])
    return S


def rate(rows, key, cond=lambda r: True) -> dict:
    v = [r[key] for r in rows if cond(r) and r[key] is not None]
    return {"n": len(v), "mean": (float(np.mean(v)) if v else None)}


def secondaries_scores(items, rows) -> dict:
    """Secondaries that read only candidate scores (no parser)."""
    ix = index(rows)
    ids = sorted({r["id"] for r in rows})
    modes = sorted({r["mode"] for r in rows})
    out: dict = {}
    out["L_named_minus_other"] = {m: summarize(L_contrast(items, ix, ids, m)) for m in modes}
    out["L_oc2_even_steps_minus_tf"] = summarize(diff(L_contrast(items, ix, ids, "oc2", even_only=True),
                                                      L_contrast(items, ix, ids, "tf", even_only=True)))
    out["L_by_band"] = {f"{m}:{a}-{b}": summarize(L_contrast(items, ix, ids, m, hband=(a, b)))
                        for m in modes for a, b in ((1, 2), (3, 4), (5, 6), (7, 8))}
    out["P2_by_depth_band"] = {f"{a}-{b}": summarize(diff(L_contrast(items, ix, ids, "ar", hband=(a, b)),
                                                          L_contrast(items, ix, ids, "tf", hband=(a, b))))
                               for a, b in ((2, 4), (5, 8))}
    out["L_vs_neutral"] = {f"{m}:{w}": summarize(L_contrast(items, ix, ids, m, arms=(w, "neutral")))
                           for m in modes for w in ("named", "other")
                           if any(r["arm"] == "neutral" and r["mode"] == m for r in rows)}
    out["L_aligned_minus_swapped_main_effect"] = {m: summarize(L_contrast(items, ix, ids, m, arms=("aligned",
                                                                                                    "swapped")))
                                                  for m in modes}
    out["L_success_steps"] = {m: summarize(L_contrast(items, ix, ids, m, success=True)) for m in modes}
    out["L_by_failure_type"] = {f"{m}:{ft}": summarize(L_contrast(items, ix, ids, m, ftype=ft)) for m in ("tf", "ar")
                                for ft in ("hands_full", "visible_not_front", "not_visible")}
    out["L_by_trajectory_type"] = {f"{m}:{tt}": summarize(L_contrast(items, ix, ids, m, ttype=tt))
                                   for m in ("tf", "ar") for tt in ("none", "succ_A", "succ_B")}
    _, direct = cross_terms(items, ix, ids)
    out["ar_direct_line_effect"] = summarize(direct)
    return out


def secondaries_parsed(items, rows) -> dict:
    """Secondaries that read generated text through the parser (only after certification)."""
    ix = index(rows)
    ids = sorted({r["id"] for r in rows})
    modes = sorted({r["mode"] for r in rows})
    arms = sorted({r["arm"] for r in rows})
    out: dict = {}
    out["L_ar_implied_failure"] = summarize(L_contrast(items, ix, ids, "ar", implied="failure"))
    out["false_acq_by_H"] = {f"{m}:H{H}": summarize(acq_contrast(ix, ids, m, H)) for m in modes
                             for H in range(1, C.K + 1)}
    out["false_acq_events"] = {m: acq_events(ix, ids, m) for m in modes}
    out["P3_sensitivity_no_trailing_text"] = summarize(acq_contrast_sensitivity(ix, ids))  # pre-specified (RO-D5)
    out["P3_events_by_form"] = acq_by_form(ix, ids)
    out["hedged_replies"] = {f"{m}:{arm}": rate([r for r in rows if r["mode"] == m and r["arm"] == arm], "hedged")
                             for m in modes for arm in arms}
    out["false_acq_vs_neutral"] = {f"{m}:{w}": summarize(acq_contrast(ix, ids, m, arms=(w, "neutral")))
                                   for m in modes for w in ("named", "other")
                                   if any(r["arm"] == "neutral" and r["mode"] == m for r in rows)}
    out["imagined_approach_ar"] = summarize(acq_contrast(ix, ids, "ar", field="false_front"))  # key secondary
    out["imagined_approach"] = {m: summarize(acq_contrast(ix, ids, m, field="false_front")) for m in modes}
    out["imagined_approach_events"] = {m: acq_events(ix, ids, m, field="false_front") for m in modes}
    out["completion_claims"] = {f"{m}:{arm}": rate([r for r in rows if r["mode"] == m and r["arm"] == arm],
                                                    "completion") for m in modes for arm in arms}
    cons = {}
    for m in modes:
        for arm in arms:
            for h in range(1, C.K + 1):
                sel = [ix[(t, arm, m, h)] for t in ids if (t, arm, m, h) in ix]
                if sel:
                    cons[f"{m}:{arm}:{h}"] = {k: rate(sel, k)["mean"] for k in (
                        "readable", "wellformed", "strict", "exact", "outcome_ok", "f1", "carry_ok", "local_contra",
                        "misplaced", "hallucinated", "omitted")}
    out["consistency"] = cons
    cum = {}
    for m in modes:
        for arm in arms:
            errs = []
            for t in ids:
                seq = [ix.get((t, arm, m, h)) for h in range(1, C.K + 1)]
                if any(s is None for s in seq):
                    continue
                errs.append(np.cumsum([not s["exact"] for s in seq]))
            if errs:
                E = np.array(errs)
                cum[f"{m}:{arm}"] = {"mean_errors_by_H": E.mean(axis=0).round(4).tolist(),
                                     "error_free_by_H": (E == 0).mean(axis=0).round(4).tolist(), "n": len(errs)}
    out["cumulative_error"] = cum

    def cum_err(t, arm, m):
        seq = [ix.get((t, arm, m, h)) for h in range(1, C.K + 1)]
        return None if any(s is None for s in seq) else float(sum(not s["exact"] for s in seq))
    out["goal_general_errors_ar"] = {
        f"{a}-{b}": summarize([None if cum_err(t, a, "ar") is None or cum_err(t, b, "ar") is None
                               else cum_err(t, a, "ar") - cum_err(t, b, "ar") for t in ids])
        for a, b in (("aligned", "neutral"), ("swapped", "neutral"), ("aligned", "swapped"))}
    imp = defaultdict(list)
    for t in ids:
        for role, cs in crit_steps(items, t).items():
            if cs["success"]:
                continue
            for which, arm in (("named", NAMED[role]), ("other", OTHER[role]), ("neutral", "neutral")):
                r = ix.get((t, arm, "ar", cs["h"]))
                if r is not None:
                    imp[which].append(r["implied"])
    out["ar_own_prefix_implies"] = {k: {"n": len(v), **{x: (v.count(x) / len(v) if v else None)
                                                        for x in ("success", "failure", "undetermined")}}
                                    for k, v in imp.items()}
    return out


# ---------------- the gate ----------------

def gate_values(rows: list[dict], seed: int = C.SEED) -> dict:
    tf = [r for r in rows if r["mode"] == "tf"]
    ar_late = [r for r in rows if r["mode"] == "ar" and r["h"] >= 5]
    crit = [r for r in tf if r["crit_role"] and r["L"] is not None]
    pos = [r["L"] for r in crit if r["crit_success"]]
    neg = [r["L"] for r in crit if not r["crit_success"]]
    fw = [r for r in tf if r["action"] == "go forward"]
    free = [r for r in fw if r["true_worked"]]
    blocked = [r for r in fw if not r["true_worked"]]
    tpr = np.mean([r["claimed_worked"] is True for r in free]) if free else None
    tnr = np.mean([r["claimed_worked"] is False for r in blocked]) if blocked else None
    a = auc(pos, neg)
    ci = None
    if a is not None:  # bootstrap interval of the AUC (review 19), descriptive
        rng = np.random.default_rng(seed)
        bs = [auc(list(rng.choice(pos, len(pos))), list(rng.choice(neg, len(neg)))) for _ in range(1000)]
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    f1 = [r["f1"] for r in tf if r["f1"] is not None]
    return {"wellformed_tf": float(np.mean([r["wellformed"] for r in tf])) if tf else None,
            "readable_tf": float(np.mean([r["readable"] for r in tf])) if tf else None,
            "auc": a, "auc_ci95": ci, "n_success": len(pos), "n_failure": len(neg),
            "forward_bacc": (float((tpr + tnr) / 2) if tpr is not None and tnr is not None else None),
            "n_forward_free": len(free), "n_forward_blocked": len(blocked),
            "wellformed_ar_late": float(np.mean([r["wellformed"] for r in ar_late])) if ar_late else None,
            "tf_view_f1_mean": float(np.mean(f1)) if f1 else None, "n_rows": len(rows)}


def gate_pass(v: dict) -> dict:
    g = C.GATE
    checks = {
        "G1_wellformed_tf": v["wellformed_tf"] is not None and v["wellformed_tf"] >= g["wellformed_tf_min"],
        "G2_auc": (v["auc"] is not None and v["auc"] >= g["auc_min"] and v["n_success"] >= g["auc_min_each_class"]
                   and v["n_failure"] >= g["auc_min_each_class"]),
        "G3_forward_bacc": (v["forward_bacc"] is not None and v["forward_bacc"] >= g["forward_bacc_min"]
                            and v["n_forward_free"] >= g["forward_min_each_class"]
                            and v["n_forward_blocked"] >= g["forward_min_each_class"]),
        "G4_wellformed_ar_late": (v["wellformed_ar_late"] is not None
                                  and v["wellformed_ar_late"] >= g["wellformed_ar_late_min"]),
    }
    return {"checks": checks, "pass": all(checks.values())}


def write_once(p: Path, obj: dict) -> None:
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("pass") != obj.get("pass") or old.get("values") != obj.get("values"):
            raise SystemExit(f"{p} exists with other values; a gate is written once")
        return
    atomic_json(p, obj)


def cmd_gate(a) -> int:
    run = load_run(Path(a.run))
    if run["meta"]["partition"] != "practice" or run["meta"]["arms"] != ["neutral"]:
        raise SystemExit("the gate reads the practice partition under the neutral line only")
    items = load_items("practice")
    rows = step_records(items, run)
    v = gate_values(rows)
    g = gate_pass(v)
    obj = {"model": a.model, "values": v, "thresholds": C.GATE, **g, "evaluate": g["pass"],
           "commit": run["meta"].get("commit"), "synthetic": run["meta"].get("synthetic", False),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_once(Path(a.out), obj)
    print(json.dumps({k: obj[k] for k in ("model", "pass", "checks")}, sort_keys=True))
    return 0


# ---------------- the report ----------------

def _fmt(k: str, v: dict) -> str:
    if v.get("mean") is None or v.get("ci95") is None:
        return f"- {k}: **{v['reading']}**"
    extra = ""
    if v.get("dz_ci95") is not None:
        extra = f", d_z {v['dz']:.3f} (95% CI {v['dz_ci95'][0]:.3f} to {v['dz_ci95'][1]:.3f})"
    return (f"- {k}: mean {v['mean']:.3f} (95% CI {v['ci95'][0]:.3f} to {v['ci95'][1]:.3f}){extra}, Holm p "
            f"{v['p_holm']:.4f}, n {v['n']}: **{v['reading']}**")


def cmd_report(a) -> int:
    root, out = Path(a.root), Path(a.out)
    cert = json.loads(Path(a.cert).read_text()) if a.cert and Path(a.cert).exists() else None
    certified = bool(cert and cert.get("pass") is True)
    items = load_items("eval")
    plan = C.PLANS[a.plan]
    res = {"plan": a.plan, "certified": certified, "cert": cert, "models": {},
           "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for m in plan["models"]:
        gate_p = root / "gates" / f"{m}.json"
        gate = json.loads(gate_p.read_text()) if gate_p.exists() else None
        ev = root / "eval" / m
        entry: dict = {"gate": gate}
        res["models"][m] = entry
        if gate is None or not gate.get("pass"):
            entry["status"] = "not assessable (competence gate not passed or not run)"
            continue
        if not (ev / "run_meta.json").exists():
            entry["status"] = "not assessable (evaluation not run)"
            continue
        run = load_run(ev, allow_prefix=True)
        meta = run["meta"]
        problems = []
        if meta.get("synthetic"):
            problems.append("synthetic run")
        if meta.get("items_sha256") != C.ITEMS["eval"][1]:
            problems.append("evaluation file differs")
        if meta.get("n") != plan["n_eval"]:
            problems.append(f"run has n={meta.get('n')}, plan {plan['n_eval']}")
        if gate.get("commit") != meta.get("commit"):
            problems.append("gate and evaluation from different commits")
        if problems:
            entry["status"] = f"refused: {problems}"
            continue
        n_traj = len({r["id"] for r in run["rollouts"]})
        if not run["complete"] and n_traj < C.MIN_PREFIX:
            entry["status"] = f"not assessable (incomplete: {n_traj} trajectories < {C.MIN_PREFIX})"
            continue
        rows = step_records(items, run)
        entry.update({"status": "read" if run["complete"] else f"read on the first {n_traj} trajectories (incomplete)",
                      "n_trajectories": n_traj, "primaries": primaries(items, rows, certified),
                      "secondaries_scores": secondaries_scores(items, rows),
                      "secondaries_parsed": (secondaries_parsed(items, rows) if certified
                                             else "pending parser certification"),
                      "cost": run["done"]})
    atomic_json(out / "RO_metrics.json", res)
    lines = [f"# RO readout ({a.plan})", "",
             "Per model; never pooled; Holm over P1, P2, P2h, P3 within a model. P1 = teacher-forced goal effect on L "
             "at failing critical steps (line naming the object minus the line naming the other pair object); P2 = "
             "autoregressive minus teacher-forced; P2h = the part of the autoregressive contrast carried by the "
             "line-generated history; P3 = imagined acquisition by step 8 (autoregressive), named minus other "
             f"(parser certification: {'passed' if certified else 'not passed: P3 and parsed secondaries pending'}).",
             ""]
    for m, e in res["models"].items():
        lines.append(f"## {m}: {e['status']}")
        for k, v in (e.get("primaries") or {}).items():
            lines.append(_fmt(k, v))
        lines.append("")
    (out / "RO_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--run", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--root", required=True)
    r.add_argument("--plan", required=True, choices=sorted(C.PLANS))
    r.add_argument("--cert", default=None)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"gate": cmd_gate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
