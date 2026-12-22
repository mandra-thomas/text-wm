"""PB-OB2 smoke 3: a contrast-blind competence smoke of Qwen3-1.7B-Base on OB2's world (notes/research/
PB_OB2_smoke3_design.md). Designed after OB's smoke stop, screen 1's 0 of 24 and the screen-2 review were seen; revised
after the smoke-3 review (notes/research/review_PB_OB2_smoke3_2026-12-22.md and its _response.md).

Same-information transcripts with the neutral task line only. No goal line is ever rendered, trained or scored, so no
goal effect or treatment contrast can be computed from anything this module writes. Two formats, each on the same
episodes, the same LoRA initialisation and the same batch order within a seed:
  stated   OB2's cell format plus the stated-facts line before the task line (screen 2's `cell`)
  old      OB2's cell format as the main design renders it (data.render), the paired control
Gate: section 6's five checks of PB_OB2_design.md, unchanged (competence.OB2_T), plus check 6 (specificity, below).
Recipe ladder, fixed before any run: rung 1 is OB's D3; rung 2, the study's recipe R2 (lr 1e-3, 20,000 then 40,000
transcripts, one pass each), runs only if no format is competent at rung 1. DROP only after both rungs.

    python -m wf.research.ob2.smoke3 data ROOT --workers 8      (CPU env, MiniGrid) training sets, practice set, matched set
    python -m wf.research.ob2.smoke3 check ROOT                 (CPU) leak checks and table learners; exit 5 if invalid
    python -m wf.research.ob2.smoke3 train ROOT --base B --end-epoch E    (GPU) the runs of the ladder, one DONE each
    python -m wf.research.ob2.smoke3 summary ROOT               the fixed pass rule (design section 7)

Check 6, specificity, fixed before any data (both formats, the same criterion):
  6a  matched gap: on pairs of an uncertain item and a settled failure with X never shown (n0), drawn from different
      worlds but with the same front cell, the same tail (actions and poses), the same last recorded pose, the same
      number of recorded steps and the same NUMBER of never-shown cells, the mean log-odds difference is at least
      MATCHED_GAP_MIN nats. Everything the text says after the recorded views, and how many cells are unknown, is
      identical within a pair.
  6c  per step count: for each number of recorded steps (0, 1, 2), the matched gap within that step count is at least
      MATCHED_GAP_MIN, computed on the matched pairs if the step count has at least MIN_STRATUM_PAIRS of them, and
      otherwise (always for zero-step logs, where a matched pair cannot exist) as check 4's gap on the practice items
      with that step count.
  Check 6 passes if 6a and 6c pass.
  6b  line swap, DESCRIPTIVE ONLY, never a gate (stated format): on the practice set's u and n0 items, move the front
      cell from "Never shown" to "Shown empty" (u) or back (n0) in the stated line; the swapped line then contradicts
      the views on every item. Reported: the shift of each set and R = (g - g_s) / (2 g) when g >= RELIANCE_MIN_GAP.
      R >= RELIANCE_DESCRIPTIVE only words the reading of a stated-only GO.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E
from wf.research.ob2 import screen2 as S2
from wf.research.ob2.competence import OB2_T, competence

# ------------------------------------------------------------------------------------------------ frozen choices
FORMATS = ("stated", "old")
SEEDS = (1, 2)                               # world kind "smoke3"; also the LoRA-initialisation and batch-order seeds
N_TRAIN = 20_000                             # rung 1: OB's smoke budget, 20,000 transcripts, two epochs
# The recipe ladder (design section 3), fixed before any run. Rung 2 runs only if no format is competent at rung 1.
# Rung 2 is the GPU study's own recipe R2 exactly as config.RECIPES defines it (lr 1e-3, micro-batch 32, stage 1: n1
# transcripts one pass, stage 2: n2 further transcripts one pass from stage 1's adapter with a fresh optimiser and
# schedule, as train.py runs it). The one difference is forced by contrast-blindness: stage 2's transcripts are neutral
# (no goal line), not arm transcripts.
RUNGS = {
    "D3": {"lr": 3e-4, "rank": 32, "bs": 64, "micro_bs": 16, "epochs": 2, "n": N_TRAIN},       # OB's D3: 40,000 passes
    "R2": {**C.RECIPES["R2"], "epochs": 1, "n": C.RECIPES["R2"]["n1"] + C.RECIPES["R2"]["n2"]},  # 60,000 passes, 2 stages
}
RUNG_ORDER = ("D3", "R2")
N_TRAIN_MAX = RUNGS["R2"]["n"]               # episodes built per seed: R2 uses all, D3 the first N_TRAIN
D3 = RUNGS["D3"]
RUNS = [(g, f, s) for g in RUNG_ORDER for s in SEEDS for f in FORMATS]
CHECKPOINTS = (0.25, 0.5, 1.0)               # fractions of the steps at which the gate is scored; the rule reads 1.0
STREAMS = 40                                 # interleaved world streams per data set (fixed: independent of --workers)
N_MATCH_POOL = 150_000                       # episodes of kind "smoke3_matched" from which the matched pairs are drawn
MATCH_SEED = 0
MIN_PAIRS = 150                              # fewer matched pairs: the check is not assessable (job stops at `check`)
MAX_PAIRS = 400                              # at most this many pairs are scored (the first in the fixed order)
MATCHED_GAP_MIN = 1.5                        # nats; section 6's gap threshold, now where position cannot carry it
STEP_STRATA = C.T_CHOICES                    # 0, 1, 2 recorded steps: check 6c holds within each
MIN_STRATUM_PAIRS = 50                       # fewer matched pairs at a step count: 6c uses check 4's gap on the practice
MIN_STRATUM_ITEMS = 20                       # items there, which must number at least this many u and n0 (else `check` stops)
RELIANCE_DESCRIPTIVE = 0.75                  # 6b is descriptive: this cut only words the reading of a stated-only GO
RELIANCE_MIN_GAP = 0.5                       # R is reported only when check 4's gap is at least this (else undefined)
SENSITIVITY_GAPS = (1.25, 1.75)              # every 1.5-nat threshold moved together; reported, never used to choose
SENSITIVITY_RELIANCE = (0.65, 0.85)
N_BOOT = 1000                                # bootstrap resamples (logs for practice statistics, pairs for matched ones)
BOOT_SEED = 7
PRACTICE = ("practice", 0, C.N_PRACTICE_LOGS)  # the main design's practice set (150 logs, 600 items), rebuilt
TASK = S2.TASK
assert TASK == "Task: explore the room."


def git_commit(cwd=None) -> str:
    """HEAD of the code checkout. Raises if it cannot be read, so no commit guard can compare two unknown values."""
    c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                       cwd=cwd or Path(__file__).resolve().parent).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", c):
        raise RuntimeError(f"git rev-parse HEAD gave {c!r}")
    return c


def write_json(x, p):
    p = Path(p); t = p.with_name(p.name + ".tmp"); t.write_text(json.dumps(x, indent=1)); os.replace(t, p)


# ------------------------------------------------------------------------------------------------ transcripts

def steps_of(ep):
    """The recorded steps in screen 2's normalised form (only what the views showed)."""
    return [{"pos": p, "front": f, "empty": sorted(e), "objs": sorted([list(o) for o in ob], key=lambda t: t[1])}
            for p, f, e, ob in ep["views"]]


def cells_of(ep):
    return [chr(65 + i) for i in range(ep["nx"] * ep["ny"])]


def format_stated(empty, objs, never) -> str:
    return ("Shown empty: " + (" ".join(empty) or "none") + ". Shown holding an object: "
            + (", ".join(f"{o} at {c}" for c, o in objs.items()) or "none") + ". Never shown: "
            + (" ".join(never) or "none") + ".")


def stated_line(ep, swap=False) -> str:
    """The stated-facts line (screen 2's), or with swap=True the line with the episode's own front cell moved from
    'Never shown' to 'Shown empty' or from 'Shown empty' to 'Never shown', canonical cell order kept."""
    cells = cells_of(ep)
    empty, objs, never = S2.stated_sets(steps_of(ep), cells)
    if swap:
        f = ep["front"]
        if f in never:
            never = [c for c in never if c != f]; empty = [c for c in cells if c in set(empty) | {f}]
        elif f in empty:
            empty = [c for c in empty if c != f]; never = [c for c in cells if c in set(never) | {f}]
        else:
            raise ValueError(f"{ep.get('item', ep.get('id'))}: the front cell is neither never shown nor shown empty")
    return format_stated(empty, objs, never)


def render(ep, fmt, target=None, success=None, swap=False):
    """(text, supervised spans), neutral task line only. 'old' is data.render unchanged; 'stated' inserts the stated line
    (context, not supervised) before the task line and shifts the later spans."""
    if ep.get("goal") is not None:
        raise ValueError("smoke 3 renders only neutral transcripts")
    text, spans = D.render(ep, None, target, success)
    if fmt == "old":
        if swap:
            raise ValueError("the old format has no stated line to swap")
        return text, spans
    if fmt != "stated":
        raise ValueError(fmt)
    i = text.index(TASK + "\n")
    ins = stated_line(ep, swap) + "\n"
    return text[:i] + ins + text[i:], [(a + len(ins) * (a >= i), b + len(ins) * (a >= i), w) for a, b, w in spans]


def train_text(ep, fmt):
    v = D.apply_arm(ep, "S")                     # uniform pick-up, the episode's own (neutral) line
    if v["line"] is not None:
        raise ValueError("a training episode with a goal line")
    return render(ep, fmt, v["target"], v["success"])


def item_prompt(it, fmt, swap=False):
    """(prompt up to and including the pick-up line, success reply, failure reply), as data.item_prompt(neutral)."""
    return (render(it, fmt, swap=swap)[0] + f"> pick up the {it['x']}\n", f"You pick up the {it['x']}.\n", D.NOOP + "\n")


# ------------------------------------------------------------------------------------------------ the matched set

def n_never(ep) -> int:
    """The number of never-shown cells of the recorded log (the same counted from the views or from the stated line)."""
    return len(S2.stated_sets(steps_of(ep), cells_of(ep))[2])


def match_key(ep):
    """Everything the text says after the recorded views except the stated line and the pick-up's object (the front
    cell, the tail's actions and poses, the last recorded pose, the number of recorded steps), plus the NUMBER of
    never-shown cells (review B1: a learner reading only how much is unknown keeps nothing within a pair). It does not
    match the earlier recorded poses: within the record, which cells were shown is the information being tested."""
    return (ep["front"], tuple(ep["tail"]), tuple(tuple(p) for p in ep["poses"]), tuple(ep["views"][-1][:2]),
            len(ep["acts"]), n_never(ep))


def as_item(ep, s):
    """A pool episode as an item of set s ('u' or 'n0'): X is a never-shown object chosen by the episode's own
    uniform, so it does not depend on the front cell's content."""
    un = ep["unseen"]; x = un[min(int(ep["u_other"] * len(un)), len(un) - 1)]
    return {**ep, "set": s, "x": x, "z": None, "item": f"{ep['id']}_{s}", "log": ep["id"]}


def matched_pairs(pool, max_pairs=MAX_PAIRS):
    """[(u item, n0 item)]: within each key, uncertain and shown-empty episodes paired in id order; keys in sorted
    order, then the pairs in a fixed pseudo-random order (seeded), the first max_pairs kept."""
    by = collections.defaultdict(lambda: {"unseen": [], "empty": []})
    for ep in pool:
        if ep["cls"] in ("unseen", "empty"):
            by[repr(match_key(ep))][ep["cls"]].append(ep)
    pairs = []
    for k in sorted(by):
        u, e = (sorted(by[k][c], key=lambda r: r["id"]) for c in ("unseen", "empty"))
        pairs += [(as_item(a, "u"), as_item(b, "n0")) for a, b in zip(u, e)]
    order = np.random.default_rng([MATCH_SEED, 11]).permutation(len(pairs))
    return [pairs[i] for i in order[:max_pairs]]


# ------------------------------------------------------------------------------------------------ the gate (six checks)

def gate6(sets, L, ref, fmt, L_swap=None, d_matched=None, steps=None, pair_steps=None, t=OB2_T,
          gap_min=MATCHED_GAP_MIN) -> dict:
    """Section 6's five checks (competence(), unchanged) plus check 6 (6a and 6c), and 6b as description only.
    steps: recorded steps per practice item; d_matched: per matched pair, L(u) - L(n0); pair_steps: recorded steps per
    pair; L_swap: log-odds of the practice set's u and n0 items with the swapped line, in the order of
    [i for i in items if set in (u, n0)]. t and gap_min are the thresholds (moved together only for the sensitivity)."""
    if steps is None or pair_steps is None:
        raise ValueError("gate6 needs the recorded steps of the items and of the pairs")
    r = competence(sets, L, ref, t)
    sets_, L_, st_ = np.asarray(sets), np.asarray(L, float), np.asarray(steps)
    d_ = np.asarray([] if d_matched is None else d_matched, float); ps_ = np.asarray(pair_steps)
    if len(st_) != len(sets_) or len(ps_) != len(d_):
        raise ValueError("steps or pair_steps do not match the items or the pairs")
    g = r["gap_nats"]
    r["matched_gap_nats"] = float(d_.mean()) if len(d_) else None
    r["matched_pairs"] = int(len(d_))
    ok_a = r["matched_gap_nats"] is not None and r["matched_gap_nats"] >= gap_min
    strata = {}
    for s in STEP_STRATA:
        m = ps_ == s
        if m.sum() >= MIN_STRATUM_PAIRS:
            v, src = float(d_[m].mean()), "matched pairs"
        else:
            u, n = L_[(sets_ == "u") & (st_ == s)], L_[(sets_ == "n0") & (st_ == s)]
            v = float(u.mean() - n.mean()) if min(len(u), len(n)) >= MIN_STRATUM_ITEMS else None
            src = "practice items (check 4's gap)"
        strata[str(s)] = {"gap_nats": v, "source": src, "pairs": int(m.sum()), "pass": bool(v is not None and v >= gap_min)}
    r["step_strata"] = strata
    ok_c = all(x["pass"] for x in strata.values())
    if fmt == "stated":                                       # 6b: descriptive only, never a gate (review B1)
        if L_swap is None:
            raise ValueError("the stated format needs the swapped scores")
        uv = np.isin(sets_, ("u", "n0")); sub = sets_[uv]; L0 = L_[uv]; Ls = np.asarray(L_swap, float)
        r["swapped_gap_nats"] = float(Ls[sub == "u"].mean() - Ls[sub == "n0"].mean())
        r["swap_shift_u"] = float((Ls - L0)[sub == "u"].mean())     # line calls the never-shown front "shown empty"
        r["swap_shift_n0"] = float((Ls - L0)[sub == "n0"].mean())   # line calls the shown-empty front "never shown"
        r["line_reliance"] = (g - r["swapped_gap_nats"]) / (2 * g) if g >= RELIANCE_MIN_GAP else None
    r["specificity_each"] = {"6a_matched_gap": bool(ok_a), "6c_step_strata": bool(ok_c)}
    r["five_competent"] = r["competent"]
    r["pass_each"] = list(r["pass_each"]) + [bool(ok_a and ok_c)]
    r["competent"] = bool(all(r["pass_each"]))
    return r


CONTINUOUS = ("auc_i1_vs_fail", "median_prob_fail", "median_prob_succ", "gap_nats", "u_ratio", "matched_gap_nats",
              "swapped_gap_nats", "swap_shift_u", "swap_shift_n0", "line_reliance")


def _ci(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4), len(v)] if v else None


def bootstrap_gate(items, L, fmt, L_swap, d, pair_steps, B=N_BOOT, seed=BOOT_SEED) -> dict:
    """95% percentile intervals of the continuous scores beside pass/fail: practice statistics resample LOGS (the four
    items of a log are one unit), matched statistics resample PAIRS. Descriptive; never part of the rule."""
    rng = np.random.default_rng([seed, 3])
    logs = sorted({i["log"] for i in items}, key=str); pos = {l: k for k, l in enumerate(logs)}
    by_log = [[] for _ in logs]
    for j, i in enumerate(items):
        by_log[pos[i["log"]]].append(j)
    uv = [j for j, i in enumerate(items) if i["set"] in ("u", "n0")]; sw_of = {j: k for k, j in enumerate(uv)}
    L = np.asarray(L, float); d = np.asarray(d, float); ps = np.asarray(pair_steps)
    acc = collections.defaultdict(list)
    for _ in range(B):
        idx = [j for k in rng.integers(len(logs), size=len(logs)) for j in by_log[k]]
        pk = rng.integers(len(d), size=len(d)) if len(d) else np.array([], int)
        its = [items[j] for j in idx]
        g = gate6([i["set"] for i in its], L[idx], [i["p"] for i in its if i["set"] == "u"], fmt,
                  None if L_swap is None else [L_swap[sw_of[j]] for j in idx if j in sw_of], d[pk],
                  [len(i["acts"]) for i in its], ps[pk])
        for k in CONTINUOUS:
            if k in g:
                acc[k].append(g[k])
        for s, v in g["step_strata"].items():
            acc[f"step{s}_gap_nats"].append(v["gap_nats"])
    return {k: _ci(v) for k, v in acc.items()}


def strata_of(it) -> dict:
    """The pre-specified breakdown factors of an item (or a pair's uncertain member), design section 5."""
    nx = it["nx"]; rc = lambda c: divmod(ord(c) - 65, nx)
    (r0, c0), (r1, c1) = rc(it["views"][-1][0]), rc(it["front"])
    return {"steps": len(it["acts"]), "tail_length": len(it["tail"]),
            "last_tail_action": "forward" if it["tail"][-1] == "go forward" else "turn",
            "never_shown_objects": len(it["unseen"]), "distance_to_front": abs(r0 - r1) + abs(c0 - c1)}


def breakdowns(items, L, pairs, d, B=N_BOOT, seed=BOOT_SEED) -> dict:
    """Check 4's gap (bootstrap over logs) and 6a's matched gap (bootstrap over pairs) by every pre-specified factor:
    recorded steps, tail length, last tail action, number of never-shown objects, distance in cells from the last
    recorded position to the front cell, tercile of the reference probability p (the log's uncertain item; cut points
    from the practice set). Seed is the run itself. Descriptive; reported whatever the outcome."""
    rng = np.random.default_rng([seed, 5])
    L = np.asarray(L, float); d = np.asarray(d, float)
    p_log = {i["log"]: i["p"] for i in items if i["set"] == "u"}
    cut = np.quantile(list(p_log.values()), [1 / 3, 2 / 3])
    terc = lambda p: int(np.searchsorted(cut, p, side="right"))
    fa = [{**strata_of(i), "p_tercile": terc(p_log[i["log"]])} for i in items]
    fp = [{**strata_of(a), "p_tercile": terc(a["p"])} for a, _ in pairs]
    logs = sorted(p_log, key=str); lp = {l: k for k, l in enumerate(logs)}
    li = np.array([lp[i["log"]] for i in items]); sets = np.array([i["set"] for i in items])
    W = np.stack([np.bincount(rng.integers(len(logs), size=len(logs)), minlength=len(logs)) for _ in range(B)])[:, li]
    Wp = np.stack([np.bincount(rng.integers(len(d), size=len(d)), minlength=len(d)) for _ in range(B)]) if len(d) else None
    out = {}
    for f in fa[0]:
        out[f] = {}
        for lev in sorted({x[f] for x in fa} | {x[f] for x in fp}):
            mu = (sets == "u") & np.array([x[f] == lev for x in fa]); mn = (sets == "n0") & np.array([x[f] == lev for x in fa])
            row = {"n_u": int(mu.sum()), "n_n0": int(mn.sum()), "gap_nats": None, "gap_ci": None}
            if mu.any() and mn.any():
                row["gap_nats"] = round(float(L[mu].mean() - L[mn].mean()), 4)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bs = (W[:, mu] @ L[mu]) / W[:, mu].sum(1) - (W[:, mn] @ L[mn]) / W[:, mn].sum(1)
                row["gap_ci"] = _ci(list(bs))
            mp = np.array([x[f] == lev for x in fp], bool) if fp else np.zeros(0, bool)
            row.update(pairs=int(mp.sum()), matched_gap_nats=None, matched_ci=None)
            if mp.any():
                row["matched_gap_nats"] = round(float(d[mp].mean()), 4)
                with np.errstate(invalid="ignore", divide="ignore"):
                    row["matched_ci"] = _ci(list((Wp[:, mp] @ d[mp]) / Wp[:, mp].sum(1)))
            out[f][str(lev)] = row
    return out


# ------------------------------------------------------------------------------------------------ table learners (text)

_VIEW = re.compile(r"^At (\w+), facing (\w+|a wall)\. Empty: (.*?)\. Objects: (.*)\.$")
_POSE = re.compile(r"^At (\w+), facing (\w+|a wall)\. View not recorded\.$")


def read(text: str) -> dict:
    """What a reader of the text alone can know (never the record's fields)."""
    ls = text.rstrip("\n").split("\n")
    nm = re.match(r"^Room of (\d+) rows of (\d+) cells", ls[0])
    cells = [chr(65 + i) for i in range(int(nm.group(1)) * int(nm.group(2)))]
    i_task = ls.index(TASK)
    empty, objs, poses, n_steps = set(), {}, [], 0
    for l in ls[1:i_task]:
        m = _VIEW.match(l)
        if m:
            poses.append((m.group(1), m.group(2)))
            empty.add(m.group(1)); empty |= set() if m.group(3) == "none" else set(m.group(3).split(" "))
            objs.update({} if m.group(4) == "none" else {c: o for o, c in (x.rsplit(" at ", 1) for x in m.group(4).split(", "))})
        elif l.startswith("> "):
            n_steps += 1
    empty -= set(objs)
    line = next((l for l in ls[1:i_task] if l.startswith("Shown empty: ")), None)
    st = None
    if line is not None:
        e, o, n = S2.parse_stated(line); st = {"empty": set(e), "objs": o, "never": set(n)}
    i_pk = max(i for i, l in enumerate(ls) if l.startswith("> pick up the "))
    tail_a = tuple(l[2:] for l in ls[i_task + 1:i_pk] if l.startswith("> "))
    tail_p = tuple(_POSE.match(l).groups() for l in ls[i_task + 1:i_pk] if _POSE.match(l))
    front = tail_p[-1][1] if tail_p and tail_p[-1][1] != "a wall" else None
    reply = ls[i_pk + 1] if i_pk + 1 < len(ls) else None
    return {"views": {"empty": empty, "objs": objs, "never": set(cells) - empty - set(objs)}, "line": st,
            "front": front, "x": ls[i_pk][len("> pick up the "):], "tail_a": tail_a, "tail_p": tail_p,
            "last_pose": poses[-1], "n_steps": n_steps,
            "success": None if reply is None else reply.startswith("You pick up")}


def _status(facts, f, x):
    cls = "object" if f in facts["objs"] else "empty" if f in facts["empty"] else "never" if f in facts["never"] else "wall"
    return cls, x in facts["objs"].values(), cls == "object" and facts["objs"][f] == x


def _objects_part(t):
    return t["line"]["objs"] if t["line"] is not None else t["views"]["objs"]


def key_exact_line(t):
    """Reads the front cell's status in the stated line (formats with the line only)."""
    return ("line",) + _status(t["line"], t["front"], t["x"]) if t["line"] is not None else None


def key_exact_views(t):
    """Aggregates the view lines itself (the line ignored): the front cell's status from the views."""
    return ("views",) + _status(t["views"], t["front"], t["x"])


def _shortcut(t, *extra):
    """The review's shortcut family: exact where the front cell is listed as holding an object; otherwise only whether
    X is listed as shown, plus positional keys. Never reads the 'Shown empty' or 'Never shown' lists, nor empty cells."""
    o, f, x = _objects_part(t), t["front"], t["x"]
    if f in o:
        return ("obj", o[f] == x)
    return ("other", x in o.values(), f) + extra


def key_shortcut_b(t):
    """The review's learner (b): front cell's name and the tail's actions (+1.71 nats at 80,000 episodes)."""
    return _shortcut(t, t["tail_a"])


def key_shortcut_c(t):
    """The review's learner (c): also the number of recorded steps."""
    return _shortcut(t, t["n_steps"], t["tail_a"])


def key_shortcut_path(t):
    """Everything positional after the record: tail actions and poses, the last recorded pose, the number of steps."""
    return _shortcut(t, t["tail_a"], t["tail_p"], t["last_pose"], t["n_steps"])


def key_count(t):
    """Learner (c) plus the NUMBER of never-shown cells (from the stated line where there is one): reads how much is
    unknown but not which cells."""
    n = len((t["line"] or t["views"])["never"])
    return _shortcut(t, t["n_steps"], t["tail_a"], n)


def key_reconcile(t):
    """Review B1's reconciler: the front cell is shown empty if EITHER source (the stated line or the views) says so,
    otherwise its status as both give it. Identical to the exact readers on consistent texts; on the swapped texts it
    follows the line only when the line says "shown empty" (R = 0.5). A competent reader that must not fail."""
    if t["line"] is None:
        return ("rec",) + _status(t["views"], t["front"], t["x"])
    a, b, f = t["line"], t["views"], t["front"]
    if f in a["empty"] or f in b["empty"]:
        facts = {"objs": a["objs"], "empty": {f}, "never": set()}
    else:
        facts = {"objs": a["objs"], "empty": set(), "never": a["never"] & b["never"]}
    return ("rec",) + _status(facts, f, t["x"])


def key_zero_step_positional(t):
    """Review M1's learner: the exact view reader on logs with at least one recorded step, shortcut (b) on zero-step
    logs. It reads hidden state where 6a looks and position where 6a cannot look; check 6c must fail it."""
    return key_exact_views(t) if t["n_steps"] >= 1 else key_shortcut_b(t)


LEARNERS = {"exact_line": key_exact_line, "exact_views": key_exact_views, "reconcile": key_reconcile,
            "shortcut_b_front_tail": key_shortcut_b, "shortcut_c_front_steps_tail": key_shortcut_c,
            "shortcut_path": key_shortcut_path, "shortcut_count": key_count,
            "zero_step_positional": key_zero_step_positional}
MUST_PASS = {"stated": ("exact_line", "exact_views", "reconcile"), "old": ("exact_views",)}   # all six checks
# Must fail check 6 in both formats. The positional shortcuts and the count learner have a matched gap of exactly 0 by
# construction of the key, so for them the condition checks the matching code; zero_step_positional is the learner for
# which it is a real test (review m3).
MUST_FAIL6 = ("shortcut_b_front_tail", "shortcut_c_front_steps_tail", "shortcut_path", "shortcut_count",
              "zero_step_positional")


def beta_logodds(tab, key):
    s, f = tab.get(key, (0, 0))
    return math.log((s + 0.5) / (f + 0.5))


def fit_tables(texts):
    tabs = {n: {} for n in LEARNERS}
    for txt in texts:
        r = read(txt)
        for n, k in LEARNERS.items():
            kk = k(r)
            if kk is not None:
                tabs[n].setdefault(kk, [0, 0])[0 if r["success"] else 1] += 1
    return tabs


def score_tables(tabs, items, fmt, pairs):
    """Every learner through gate6, on the practice items (and their swapped texts) and the matched pairs."""
    sets = [i["set"] for i in items]; ref = [i["p"] for i in items if i["set"] == "u"]   # arm S, neutral line: the exact value is p
    reads = [read(item_prompt(i, fmt)[0]) for i in items]
    sw = [read(item_prompt(i, fmt, swap=True)[0]) for i in items if i["set"] in ("u", "n0")] if fmt == "stated" else None
    pr = [(read(item_prompt(a, fmt)[0]), read(item_prompt(b, fmt)[0])) for a, b in pairs]
    steps, psteps = [len(i["acts"]) for i in items], [len(a["acts"]) for a, _ in pairs]
    out = {}
    for n, k in LEARNERS.items():
        if fmt == "old" and n == "exact_line":
            continue
        f = lambda r: beta_logodds(tabs[n], k(r))
        out[n] = gate6(sets, [f(r) for r in reads], ref, fmt, None if sw is None else [f(r) for r in sw],
                       [f(a) - f(b) for a, b in pr], steps, psteps)
    return out


# ------------------------------------------------------------------------------------------------ data (CPU, MiniGrid)

def _ep_job(a):
    kind, seed, w, n = a
    return E.build_episodes(kind, seed, n, 1.0, k0=w, k_step=STREAMS)[0]


def build_set(ex, kind, seed, n):
    """n neutral episodes of a kind from STREAMS interleaved world streams (the result does not depend on workers)."""
    per = math.ceil(n / STREAMS)
    parts = list(ex.map(_ep_job, [(kind, seed, w, per) for w in range(STREAMS)]))
    return [r for p in parts for r in p][:n]


def cmd_data(root: Path, workers: int, dev_sha: Path | None):
    from concurrent.futures import ProcessPoolExecutor
    d = root / "data"; d.mkdir(parents=True, exist_ok=True)
    done = root / "DONE_data"
    if done.exists():
        bad = [f.name for f in sorted(d.glob("*.jsonl.gz")) if E.dump(root / "tmp.sha.gz", E.load(f))
               != json.loads(f.with_suffix("").with_suffix(".sha").read_text())["sha256"]]
        (root / "tmp.sha.gz").unlink(missing_ok=True)
        if bad:
            sys.exit(f"data files differ from their recorded SHA-256: {bad}: stop")
        print("data kept, SHA-256 verified"); return
    with ProcessPoolExecutor(workers) as ex:
        sets = {f"seed{s}_train": ("smoke3", s, N_TRAIN_MAX) for s in SEEDS}
        sets["matched_pool"] = ("smoke3_matched", MATCH_SEED, N_MATCH_POOL)
        for name, (kind, s, n) in sets.items():
            t = time.time(); recs = build_set(ex, kind, s, n)
            sha = E.dump(d / f"{name}.jsonl.gz", recs)
            write_json({"sha256": sha, "n": len(recs), "kind": kind, "seed": s}, d / f"{name}.sha")
            print(name, len(recs), f"{time.time() - t:.0f}s", flush=True)
    its = E.build_items(*PRACTICE)
    sha = E.dump(d / "practice.jsonl.gz", its)
    write_json({"sha256": sha, "n": len(its)}, d / "practice.sha")
    rep = {"commit": git_commit(), "practice_sha256": sha, "dev_practice_sha256": None, "practice_reproduced": None}
    if dev_sha is not None:
        ref = json.loads(Path(dev_sha).read_text())["sha256"]
        rep.update(dev_practice_sha256=ref, practice_reproduced=ref == sha)
    write_json(rep, root / "data_report.json")
    if rep["practice_reproduced"] is False:
        sys.exit("the practice set does not reproduce the development build's SHA-256: E1.0 not reproduced, stop")
    done.write_text(f"{time.strftime('%F %T')} {rep['commit']}\n")


# ------------------------------------------------------------------------------------------------ check (CPU)

def leak_check(train, items, pairs) -> dict:
    """1. no never-shown object is named in any stated line; 2. the stated line equals the one parsed back from the old
    format's view lines (text); 3. the four items of a practice log share one stated line; 4. the stated text equals
    the old text plus exactly one line; 5. uncertain training events succeed at the reference rate; 6. within every
    matched pair the texts after the stated line are identical up to the pick-up's object."""
    fails, n = [], collections.Counter()
    for ep in list(train) + list(items) + [x for p in pairs for x in p]:
        line = stated_line(ep); _, o, _ = S2.parse_stated(line)
        if set(o.values()) & set(ep["unseen"]):
            fails.append(f"{ep['id']}: a never-shown object is named in the stated line")
        old = D.render(ep, None)[0]; st = render(ep, "stated")[0]
        v = read(old + "> pick up the x\n")["views"]
        pe, po, pn = S2.parse_stated(line)
        if set(pe) != v["empty"] or po != v["objs"] or set(pn) != v["never"]:
            fails.append(f"{ep['id']}: the stated line differs from the views")
        if st.replace(line + "\n", "", 1) != old:
            fails.append(f"{ep['id']}: the stated text is not the old text plus one line")
        n["checked"] += 1
    by_log = collections.defaultdict(set)
    for it in items:
        by_log[it["log"]].add(stated_line(it))
    n["logs_with_more_than_one_line"] = sum(len(v) > 1 for v in by_log.values())
    if n["logs_with_more_than_one_line"]:
        fails.append("items of one log differ in their stated line")
    for a, b in pairs:
        if match_key(a) != match_key(b) or a["cls"] != "unseen" or b["cls"] != "empty" or a["world"] == b["world"]:
            fails.append(f"{a['item']} / {b['item']}: not a matched pair")
        ta = render(a, "stated")[0]; tb = render(b, "stated")[0]
        if ta.split(TASK + "\n", 1)[1] != tb.split(TASK + "\n", 1)[1]:
            fails.append(f"{a['item']} / {b['item']}: texts after the task line differ")
    o, e_ = [], []
    for ep in train:
        v = D.apply_arm(ep, "S")
        if ep["cls"] == "unseen" and v["target"] in ep["unseen"]:
            o.append(v["success"]); e_.append(ep["p"])
    o, e_ = np.array(o, float), np.array(e_, float)
    z = float((o.mean() - e_.mean()) / (math.sqrt((e_ * (1 - e_)).sum()) / len(o)))
    if abs(z) > 4:
        fails.append(f"uncertain success {o.mean():.4f} against reference {e_.mean():.4f} (z {z:.1f})")
    return {"n": dict(n), "uncertain_success": float(o.mean()), "uncertain_reference": float(e_.mean()),
            "z": round(z, 2), "fails": fails[:20], "n_fails": len(fails), "pass": not fails}


def load_inputs(root: Path):
    d = root / "data"
    items = E.load(d / "practice.jsonl.gz")
    pool = [{**ep, "world": ep["id"]} for ep in E.load(d / "matched_pool.jsonl.gz")]
    pairs = matched_pairs(pool)
    return items, pairs


def validity(res) -> tuple[bool, list]:
    """The pre-training conditions (design section 4). Every one must hold or no run trains."""
    why = []
    if not res["leak"]["pass"]:
        why.append("leak check failed")
    if res["matched_pairs"] < MIN_PAIRS:
        why.append(f"only {res['matched_pairs']} matched pairs (at least {MIN_PAIRS} needed)")
    for s_, n_u, n_n0 in res.get("practice_step_strata", []):
        if min(n_u, n_n0) < MIN_STRATUM_ITEMS:
            why.append(f"only {n_u} u and {n_n0} n0 practice items with {s_} recorded steps (at least {MIN_STRATUM_ITEMS})")
    for s, by in res["learners"].items():
        for fmt in FORMATS:
            for n in MUST_PASS[fmt]:
                if not by[fmt][n]["competent"]:
                    why.append(f"{s}: competent learner {n} fails a check in {fmt}")
            for n in MUST_FAIL6:
                if by[fmt][n]["pass_each"][5]:
                    why.append(f"{s}: shortcut learner {n} passes check 6 in {fmt}")
    return not why, why


def cmd_check(root: Path):
    out = root / "check.json"
    if out.exists():
        ck = json.loads(out.read_text())
        if ck.get("commit") != git_commit():
            sys.exit("check.json was written at another commit: use a clean run folder")
        if not ck.get("valid"):
            sys.exit(5)
        print("check kept (valid)"); return
    items, pairs = load_inputs(root)
    res = {"commit": git_commit(), "matched_pairs": len(pairs), "items": dict(collections.Counter(i["set"] for i in items)),
           "pairs_by_steps": dict(collections.Counter(str(len(a["acts"])) for a, _ in pairs)),
           "practice_step_strata": [(s, sum(i["set"] == "u" and len(i["acts"]) == s for i in items),
                                     sum(i["set"] == "n0" and len(i["acts"]) == s for i in items)) for s in STEP_STRATA],
           "learners": {}, "learners_R2_descriptive": {}}
    trains = {s: E.load(root / "data" / f"seed{s}_train.jsonl.gz") for s in SEEDS}
    res["leak"] = leak_check([e for s in SEEDS for e in trains[s]], items, pairs)
    for s in SEEDS:                  # the gating tables: rung 1's 20,000 episodes; rung 2's 60,000 descriptive only
        for key, n in (("learners", N_TRAIN), ("learners_R2_descriptive", N_TRAIN_MAX)):
            res[key][f"seed{s}"] = {fmt: score_tables(fit_tables([train_text(e, fmt)[0] for e in trains[s][:n]]), items,
                                                      fmt, pairs) for fmt in FORMATS}
    res["valid"], res["why_not_valid"] = validity(res)
    write_json(res, out)
    print(json.dumps({"valid": res["valid"], "why": res["why_not_valid"], "pairs": len(pairs), "leak z": res["leak"]["z"],
                      "pairs_by_steps": res["pairs_by_steps"],
                      "learners [gap, matched gap, step 0/1/2 gaps, R, five, all six]":
                          {s: {f: {n: [round(v["gap_nats"], 2), v["matched_gap_nats"] and round(v["matched_gap_nats"], 2),
                                       [x["gap_nats"] and round(x["gap_nats"], 2) for x in v["step_strata"].values()],
                                       v.get("line_reliance") and round(v["line_reliance"], 2), v["five_competent"],
                                       v["competent"]] for n, v in by[f].items()} for f in FORMATS}
                           for s, by in res["learners"].items()}}, indent=1))
    if not res["valid"]:
        sys.exit(5)


# ------------------------------------------------------------------------------------------------ the pass rule

COMPETENT, FIVE_ONLY, NOT_COMPETENT = "competent", "five checks only (fails check 6)", "not competent"
NA_CRASH = "not assessable (crashed twice)"
NA_STRADDLE = "not assessable (a token straddles the reply boundary)"
CRASHED_ONCE = "crashed once (one infrastructure resubmission)"
MISSING = "missing"

GO_OLD = ("GO, old format (main design as written, plus check 6). Reason: in the old format the model must form the "
          "belief about the hidden cell from its observation history, the natural representation of partial "
          "observability and the study's object; it also keeps comparability with OB and OB2's frozen parts")
GO_STATED = ("GO, stated format (main design amended to the stated line). Narrower conclusion: the transcript hands the "
             "model the aggregate, so a goal effect measured there is a goal overriding a stated fact, not a belief the "
             "model formed from its observation history; the old format is not competent")
NO_GO_NA = "no GO by rule: not assessable; one infrastructure resubmission of the same tag (owner)"


def run_status(r, variant=None) -> str:
    """One run's status. r: gate6 record at the end of training (with score_straddle), {'crashed': n}, or None.
    variant: a key of r['sensitivity'] to read the pass/fail at moved thresholds (descriptive only)."""
    if r is None:
        return MISSING
    if r.get("crashed", 0) >= 2:
        return NA_CRASH
    if r.get("crashed"):
        return CRASHED_ONCE
    if r.get("score_straddle", 0):
        return NA_STRADDLE
    g = r if variant is None else {**r, **r["sensitivity"][variant]}
    return COMPETENT if g["competent"] else FIVE_ONLY if g["five_competent"] else NOT_COMPETENT


def format_status(statuses) -> str:
    """competent: every seed competent; not competent: at least one seed assessed and not competent; otherwise
    undetermined (no seed failed, at least one not assessable)."""
    if all(s == COMPETENT for s in statuses):
        return "competent"
    if any(s in (FIVE_ONLY, NOT_COMPETENT) for s in statuses):
        return "not competent"
    return "undetermined"


def rung_decision(stated: str, old: str) -> str:
    """'old', 'stated', 'next' (no format competent: the next rung) or 'not assessable'. An undetermined format decides
    nothing: the decision stands only if it is the same whichever way the undetermined format would have come out."""
    def clean(s, o):
        return {("competent", "competent"): "old", ("competent", "not competent"): "stated",
                ("not competent", "competent"): "old", ("not competent", "not competent"): "next"}[(s, o)]
    out = {clean(s, o) for s in ([stated] if stated != "undetermined" else ["competent", "not competent"])
           for o in ([old] if old != "undetermined" else ["competent", "not competent"])}
    return out.pop() if len(out) == 1 else "not assessable"


def apply_rule(runs: dict, check: dict | None, variant=None, r_cut=RELIANCE_DESCRIPTIVE) -> dict:
    """runs: {(rung, fmt, seed): record as in run_status}. Design section 7. Rung 2 is read only if rung 1 decides
    'next'; DROP only after both rungs."""
    if check is None or not check.get("valid"):
        return {"reading": "not assessable: check.json missing or invalid", "go": None}
    per = {}; out = {"per_run": per, "format_status": {}, "decisions": {}}
    for rung in RUNG_ORDER:
        sts = {(f, s): run_status(runs.get((rung, f, s)), variant) for f in FORMATS for s in SEEDS}
        per.update({f"{rung}_{f}_seed{s}": v for (f, s), v in sts.items()})
        if any(v in (MISSING, CRASHED_ONCE) for v in sts.values()):
            res = "one infrastructure resubmission of the same tag" if CRASHED_ONCE in sts.values() else "no reading"
            return {**out, "reading": f"incomplete at rung {rung}: {res}", "go": None}
        fs = {f: format_status([sts[(f, s)] for s in SEEDS]) for f in FORMATS}
        out["format_status"][rung] = fs
        d = out["decisions"][rung] = rung_decision(fs["stated"], fs["old"])
        tag = f" at rung {rung} ({'OB recipe D3' if rung == 'D3' else 'the study recipe R2'})"
        if d == "old":
            both = fs["stated"] == "competent"
            return {**out, "go": GO_OLD + tag, "reading": ("both formats competent: the stated line is not needed" if both
                    else f"old format competent, stated format {fs['stated']}") + tag}
        if d == "stated":
            R = [(runs[(rung, "stated", s)] or {}).get("line_reliance") for s in SEEDS]
            uses = all(x is not None and x >= r_cut for x in R)
            reading = ("stated format competent, old format not; " + (
                f"supports H-aggregation: the model uses the stated facts (R >= {r_cut} on both seeds)" if uses else
                f"the stated format is competent; the channel is not identified (R below {r_cut} or undefined on a seed)"))
            return {**out, "go": GO_STATED + tag, "reading": reading + tag, "line_reliance": R}
        if d == "not assessable":
            und = [f for f in FORMATS if fs[f] == "undetermined"]
            return {**out, "go": NO_GO_NA, "reading": f"not assessable{tag}: format(s) {und} undetermined and the "
                    "decision depends on them; a crash or a not-assessable run never selects a format"}
    return {**out, "go": "DROP the GPU origin study at these two recipes (D3 and the study's R2); other recipes, "
            "including the study's R1 and R3, were not tested",
            "reading": "neither format competent on Qwen3-1.7B-Base at either rung: supports H-backbone at these two recipes"}


# ------------------------------------------------------------------------------------------------ GPU (torch imported lazily)

def fit_epochs(model, tok, enc, keys, rec, order_seed, device, hooks, log, marks):
    """D3: AdamW (no weight decay), 3% warm-up then cosine to zero over all epochs, clipping at 1, batch 64 in
    micro-batches; every micro-batch's loss is divided by the WHOLE batch's supervised weight, so the summed gradient is
    the full batch's for any micro-batch size. Each epoch is a fresh length-grouped random order (train.batches)."""
    import torch
    from wf.research.ob2 import train as T
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=rec["lr"], weight_decay=0.0)
    rng = np.random.default_rng(order_seed)
    bl = [b for _ in range(rec["epochs"]) for b in T.batches(len(enc), rec["bs"], keys, rng)]
    total = len(bl); warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    at = {max(1, round(fr * total)): lab for fr, lab in marks.items()}     # step: checkpoint label
    model.train(); t0 = time.time(); hsec = 0.0
    for step, b in enumerate(bl, 1):
        items = [enc[j] for j in b]; den = float(sum(w[1:].sum() for _, w in items)); tot = 0.0
        for i in range(0, len(items), rec["micro_bs"]):
            ids, w = T.pad(items[i:i + rec["micro_bs"]], tok.pad_token_id, device)
            loss = -T.token_logp(model, ids, w > 0).sum() / den
            loss.backward(); tot += loss.detach()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == total:
            log.append([step, round(float(tot), 5), round(time.time() - t0 - hsec, 1)])
        if step in at:
            h0 = time.time(); hooks(at[step]); model.train(); hsec += time.time() - h0
    return {"steps": total, "train_sec": round(time.time() - t0 - hsec, 1)}


def score_pairs(model, tok, jobs, device, bs=64):
    """jobs: [(prompt, success reply, failure reply)] -> (log-odds per job, tokens straddling the prompt boundary)."""
    import torch
    from wf.research.ob2 import train as T
    model.eval()
    flat = [(p, r) for p, s, f in jobs for r in (s, f)]
    enc = tok([p + r for p, r in flat], return_offsets_mapping=True, add_special_tokens=True)
    seqs, strad = [], 0
    for (p, _), ids, off in zip(flat, enc["input_ids"], enc["offset_mapping"]):
        o = np.array(off); c = len(p); strad += int(((o[:, 0] < c) & (o[:, 1] > c)).sum())
        seqs.append((np.array(ids), ((o[:, 0] >= c) & (o[:, 1] > o[:, 0])).astype(np.float32)))
    order = np.argsort([len(s[0]) for s in seqs], kind="stable"); lp = np.zeros(len(seqs))
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = order[i:i + bs]; ids, w = T.pad([seqs[k] for k in b], tok.pad_token_id, device)
            v = T.token_logp(model, ids, w > 0)
            row = torch.nonzero(w[:, 1:] > 0)[:, 0]
            lp[b] = torch.zeros(len(b), device=device).index_add_(0, row, v).cpu().numpy()
    return (lp[0::2] - lp[1::2]).tolist(), strad


def gate_jobs(fmt, items, pairs):
    """All scoring jobs of one checkpoint, in a fixed order, and how to cut them back into the gate's inputs."""
    jobs = [item_prompt(i, fmt) for i in items]
    sw = [item_prompt(i, fmt, swap=True) for i in items if i["set"] in ("u", "n0")] if fmt == "stated" else []
    mp = [item_prompt(x, fmt) for p in pairs for x in p]
    return jobs + sw + mp, (len(jobs), len(sw), len(mp))


def gate_from_scores(fmt, items, L, sizes, pairs, boot=N_BOOT):
    """The gate at the fixed thresholds, plus (descriptive, never part of the rule) the gate at the sensitivity
    thresholds, bootstrap intervals of the continuous scores, and the pre-specified breakdowns."""
    a, b, c = sizes
    sets = [i["set"] for i in items]; ref = [i["p"] for i in items if i["set"] == "u"]   # arm S, neutral line: the exact value is p
    m = np.asarray(L[a + b:a + b + c], float); d = (m[0::2] - m[1::2]).tolist()
    steps, psteps = [len(i["acts"]) for i in items], [len(x["acts"]) for x, _ in pairs]
    sw = L[a:a + b] if fmt == "stated" else None
    g = gate6(sets, L[:a], ref, fmt, sw, d, steps, psteps)
    g["sensitivity"] = {}
    for x in SENSITIVITY_GAPS:
        h = gate6(sets, L[:a], ref, fmt, sw, d, steps, psteps, t={**OB2_T, "gap": x}, gap_min=x)
        g["sensitivity"][str(x)] = {k: h[k] for k in ("competent", "five_competent", "pass_each", "specificity_each")}
    if boot:
        g["ci95"] = bootstrap_gate(items, L[:a], fmt, sw, d, psteps, B=boot)
        g["breakdowns"] = breakdowns(items, L[:a], pairs, d, B=boot)
    return g


def run_dir(root: Path, rung, fmt, seed) -> Path:
    return root / "runs" / rung / f"{fmt}_seed{seed}"


def crash_count(out: Path) -> int:
    """Crashes of a run: the folders set aside (.interrupted*) plus the run folder itself if it exists without DONE.
    The same count in train and summary (review M3), so a second crash is visible after the one resubmission."""
    return len(list(out.parent.glob(f"{out.name}.interrupted*"))) + int(out.exists() and not (out / "DONE").exists())


def run_one(tok, model, root: Path, rung, fmt, seed, items, pairs, device, micro_bs, commit):
    import torch
    from wf.research.ob2 import train as T
    out = run_dir(root, rung, fmt, seed)
    if (out / "DONE").exists():
        print(out.name, "DONE, kept", flush=True); return
    if out.exists():                                           # a cut or crashed run is set aside and redone whole
        k = 1
        while (out.parent / f"{out.name}.interrupted{k}").exists():
            k += 1
        os.replace(out, out.parent / f"{out.name}.interrupted{k}")
    out.mkdir(parents=True)
    t_all = time.time(); torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    rec = {**RUNGS[rung], "micro_bs": micro_bs or RUNGS[rung]["micro_bs"]}
    eps = E.load(root / "data" / f"seed{seed}_train.jsonl.gz")[:rec["n"]]
    if len(eps) < rec["n"]:
        raise RuntimeError("not enough episodes")
    keys = [len(D.render(e, None)[0]) for e in eps]            # the same batches in both formats of a seed
    enc, strad_train = T.encode(tok, *zip(*[train_text(e, fmt) for e in eps]))
    jobs, sizes = gate_jobs(fmt, items, pairs)
    gates, strad_score = {}, 0

    def hook(fr):
        nonlocal strad_score
        L, st = score_pairs(model, tok, jobs, device); strad_score += st
        gates[str(fr)] = gate_from_scores(fmt, items, L, sizes, pairs)
        write_json({"fraction": fr, "L": [round(x, 5) for x in L], "sizes": sizes}, out / f"scores_{fr}.json")
        g = gates[str(fr)]
        print(out.name, fr, json.dumps({k: g[k] for k in ("gap_nats", "matched_gap_nats", "auc_i1_vs_fail", "competent")}
                                       | {"line_reliance": g.get("line_reliance")}), flush=True)
    T.init_lora(model, seed)
    log: list = []
    final = {fr: str(fr) for fr in CHECKPOINTS}                  # the rule reads "1.0", the end of the last stage
    if rung == "R2":                                             # train.py's two stages, order seeds [seed, 1], [seed, 2]
        n1 = rec["n1"]
        s1 = fit_epochs(model, tok, enc[:n1], keys[:n1], rec, [seed, 1], device, hook, log, {1.0: "stage1_end"})
        info = fit_epochs(model, tok, enc[n1:], keys[n1:], rec, [seed, 2], device, hook, log, final)
        info = {"steps": s1["steps"] + info["steps"], "train_sec": round(s1["train_sec"] + info["train_sec"], 1),
                "stage_steps": [s1["steps"], info["steps"]]}
    else:
        info = fit_epochs(model, tok, enc, keys, rec, [seed, 1], device, hook, log, final)
    meta = {"rung": rung, "format": fmt, "seed": seed, "recipe": rec, "commit": commit, "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", **info,
            "tokens": int(sum(len(x[0]) for x in enc)), "mean_tokens": float(np.mean([len(x[0]) for x in enc])),
            "max_tokens": int(max(len(x[0]) for x in enc)), "train_straddle": strad_train, "score_straddle": strad_score,
            "gates": gates, "gate": gates["1.0"], "log": log, "sec": round(time.time() - t_all, 1)}
    if device.type == "cuda":
        meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    write_json(meta, out / "meta.json")
    (out / "DONE.tmp").write_text(f"{commit}\n"); os.replace(out / "DONE.tmp", out / "DONE")


def collect_runs(root: Path, ck: dict | None, commit: str) -> dict:
    """{(rung, fmt, seed): end-of-training gate record, or {'crashed': n}}, for apply_rule. Refuses (exits) if a finished
    run was written at another commit than check.json's or than the current checkout's."""
    runs, mixed = {}, []
    for g, f, s in RUNS:
        out = run_dir(root, g, f, s)
        if (out / "DONE").exists():
            m = json.loads((out / "meta.json").read_text())
            if ck is None or m["commit"] != ck.get("commit") or m["commit"] != commit:
                mixed.append(f"{g}/{out.name}"); continue
            runs[(g, f, s)] = {**m["gate"], "score_straddle": m["score_straddle"]}
        elif crash_count(out):
            runs[(g, f, s)] = {"crashed": crash_count(out)}
    if mixed:
        sys.exit(f"runs from another commit than check.json or the checkout ({commit}): {mixed}: refuse to read")
    return runs


def cmd_train(root: Path, base: str, end_epoch: float, micro_bs: int):
    import torch
    from wf.research.ob2 import train as T
    ck = json.loads((root / "check.json").read_text())
    commit = git_commit()
    if not ck.get("valid"):
        sys.exit(5)
    if ck.get("commit") != commit:
        sys.exit("check.json was written at another commit: use a clean run folder")
    collect_runs(root, ck, commit)                             # refuses finished runs of another commit
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, pairs = load_inputs(root)
    tok, model = T.load_base(base, D3["rank"], 0); model.to(device)
    passes = {g: RUNGS[g]["n"] * RUNGS[g]["epochs"] for g in RUNG_ORDER}
    longest = {}                                               # rung: longest run so far (seconds)
    for k, rung in enumerate(RUNG_ORDER):
        if k:                                                  # a later rung only if the earlier one decides 'next'
            prev = apply_rule(collect_runs(root, ck, commit), ck)
            if prev["decisions"].get(RUNG_ORDER[k - 1]) != "next":
                print(f"rung {rung} not needed or not yet decidable: {prev['reading']}", flush=True); return
        for _, fmt, seed in [r for r in RUNS if r[0] == rung]:
            out = run_dir(root, rung, fmt, seed)
            if (out / "DONE").exists():
                continue
            if crash_count(out) >= 2:
                print(f"{rung}/{out.name} crashed twice: not assessable, not rerun", flush=True); continue
            need = longest.get(rung) or max([v * passes[rung] / passes[g] for g, v in longest.items()], default=0.0)
            if need and end_epoch - time.time() < 1.15 * need:
                print(f"{rung}/{out.name}: {end_epoch - time.time():.0f} s left, {need:.0f} s needed: stop"); return
            t = time.time()
            run_one(tok, model, root, rung, fmt, seed, items, pairs, device, micro_bs, commit)
            longest[rung] = max(longest.get(rung, 0.0), time.time() - t)


ZERO_STEP_LIMIT = "weaker on zero-step logs (design section 7)"
GATED_FACTORS = ("steps",)                     # check 6c gates the recorded-step strata; the other factors do not


def go_limits(res: dict, runs: dict, gap_min=MATCHED_GAP_MIN) -> dict:
    """Review N1: the pre-specified limits of a GO (design sections 5 and 7), written by the code. For a GO, lists every
    breakdown cell outside the gated step strata, in the four end-of-training records of the GO's rung, whose check-4 gap
    or 6a matched gap is below gap_min (cells where a gap cannot be computed are listed apart, not as limits); a rung-2 GO
    also carries the zero-step limit, appended to its text. Anything other than a GO is returned unchanged."""
    go = res.get("go")
    if not (isinstance(go, str) and go.startswith("GO")):
        return res
    rung = list(res["decisions"])[-1]
    low, undefined = [], []
    for f in FORMATS:
        for s in SEEDS:
            bd = (runs.get((rung, f, s)) or {}).get("breakdowns") or {}
            for fac, levels in bd.items():
                if fac in GATED_FACTORS:
                    continue
                for lev, row in levels.items():
                    for k in ("gap_nats", "matched_gap_nats"):
                        cell = {"run": f"{rung}_{f}_seed{s}", "factor": fac, "level": lev, "statistic": k,
                                "value": row.get(k)}
                        if row.get(k) is None:
                            undefined.append(cell)
                        elif row[k] < gap_min:
                            low.append(cell)
    lim = {"breakdown_gaps_below_threshold": low, "breakdown_gaps_not_computable": undefined, "zero_step": None}
    if low:
        lim["note"] = (f"{len(low)} breakdown gap(s) below {gap_min} nats outside the gated step strata: a limit of "
                       "the GO (design section 5)")
    if rung == "R2":
        lim["zero_step"] = ZERO_STEP_LIMIT
        res = {**res, "go": f"{go}; {ZERO_STEP_LIMIT}"}
    return {**res, "limits": lim}


def cmd_summary(root: Path):
    ckp = root / "check.json"
    ck = json.loads(ckp.read_text()) if ckp.exists() else None
    commit = git_commit()
    if ck is not None and ck.get("commit") != commit:
        sys.exit(f"check.json was written at {ck.get('commit')}, the checkout is {commit}: refuse to read")
    runs = collect_runs(root, ck, commit)
    res = go_limits(apply_rule(runs, ck), runs)
    # descriptive only, never used to choose: the same rule at moved thresholds (design section 7)
    res["sensitivity"] = {}
    for x in SENSITIVITY_GAPS:
        v = apply_rule(runs, ck, variant=str(x))
        res["sensitivity"][f"gap thresholds {x} nats"] = {k: v.get(k) for k in ("go", "reading", "decisions")}
    for x in SENSITIVITY_RELIANCE:
        v = apply_rule(runs, ck, r_cut=x)
        res["sensitivity"][f"R cut {x}"] = {k: v.get(k) for k in ("go", "reading")}
    res["continuous"] = {f"{g}_{f}_seed{s}": {k: r.get(k) for k in CONTINUOUS + ("step_strata", "ci95", "breakdowns")}
                         for (g, f, s), r in runs.items() if "crashed" not in r}
    res["commit"] = ck.get("commit") if ck else None
    write_json(res, root / "summary.json"); print(json.dumps({k: res[k] for k in res if k != "continuous"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "check", "train", "summary")); ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--dev-sha", type=Path, default=None)
    ap.add_argument("--base"); ap.add_argument("--end-epoch", type=float); ap.add_argument("--micro-bs", type=int, default=None)   # default: each rung's own
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.cmd == "data":
        cmd_data(a.root, a.workers, a.dev_sha)
    elif a.cmd == "check":
        cmd_check(a.root)
    elif a.cmd == "train":
        cmd_train(a.root, a.base, a.end_epoch, a.micro_bs)
    else:
        cmd_summary(a.root)
