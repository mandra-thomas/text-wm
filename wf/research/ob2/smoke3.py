"""PB-OB2 smoke 3: a contrast-blind competence smoke of Qwen3-1.7B-Base on OB2's world (notes/research/
PB_OB2_smoke3_design.md). Designed after OB's smoke stop, screen 1's 0 of 24 and the screen-2 review were seen.

Same-information transcripts with the neutral task line only. No goal line is ever rendered, trained or scored, so no
goal effect or treatment contrast can be computed from anything this module writes. Two formats, each on the same
episodes, the same LoRA initialisation and the same batch order within a seed:
  stated   OB2's cell format plus the stated-facts line before the task line (screen 2's `cell`)
  old      OB2's cell format as the main design renders it (data.render), the paired control
Gate: section 6's five checks of PB_OB2_design.md, unchanged (competence.OB2_T), plus check 6 (specificity, below).

    python -m wf.research.ob2.smoke3 data ROOT --workers 8      (CPU env, MiniGrid) training sets, practice set, matched set
    python -m wf.research.ob2.smoke3 check ROOT                 (CPU) leak checks and table learners; exit 5 if invalid
    python -m wf.research.ob2.smoke3 train ROOT --base B --end-epoch E    (GPU) the four runs, one DONE marker each
    python -m wf.research.ob2.smoke3 summary ROOT               the fixed pass rule (design section 5)

Check 6, specificity, fixed before any data:
  6a  position-matched gap: on pairs of an uncertain item and a settled failure with X never shown (n0), drawn from
      different worlds but with the same front cell, the same tail (actions and poses), the same last recorded pose and
      the same number of recorded steps, the mean log-odds difference is at least MATCHED_GAP_MIN nats. Anything the
      text says after the recorded views is identical within a pair, so position cannot carry this gap.
  6b  line reliance (formats with the stated line only): on the practice set's u and n0 items, move the front cell from
      "Never shown" to "Shown empty" (u) or back (n0) in the stated line, nothing else changed; with g the gap of
      check 4 and g_s the same gap on the swapped texts, (g - g_s) / (2 g) is at least RELIANCE_MIN (g > 0 required).
  Check 6 passes if 6a passes and, where the format has the stated line, 6b passes.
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
RUNS = [(f, s) for s in SEEDS for f in FORMATS]
N_TRAIN = 20_000                             # OB's smoke budget: 20,000 transcripts, two epochs
D3 = {"lr": 3e-4, "rank": 32, "bs": 64, "micro_bs": 16, "epochs": 2}   # OB's recipe D3 (wf.research.ob.config.RECIPE)
CHECKPOINTS = (0.25, 0.5, 1.0)               # fractions of the steps at which the gate is scored; the rule reads 1.0
STREAMS = 40                                 # interleaved world streams per data set (fixed: independent of --workers)
N_MATCH_POOL = 60_000                        # episodes of kind "smoke3_matched" from which the matched pairs are drawn
MATCH_SEED = 0
MIN_PAIRS = 150                              # fewer matched pairs: the check is not assessable (job stops at `check`)
MAX_PAIRS = 400                              # at most this many pairs are scored (the first in the fixed order)
MATCHED_GAP_MIN = 1.5                        # nats; section 6's gap threshold, now where position cannot carry it
RELIANCE_MIN = 0.75
PRACTICE = ("practice", 0, C.N_PRACTICE_LOGS)  # the main design's practice set (150 logs, 600 items), rebuilt
TASK = S2.TASK
assert TASK == "Task: explore the room."


def git_commit(cwd=None) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=cwd or Path(__file__).resolve().parent).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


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

def match_key(ep):
    """Everything the text says after the recorded views except the stated line and the pick-up's object: the front
    cell, the tail's actions and poses, the last recorded pose, the number of recorded steps."""
    return (ep["front"], tuple(ep["tail"]), tuple(tuple(p) for p in ep["poses"]), tuple(ep["views"][-1][:2]),
            len(ep["acts"]))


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

def gate6(sets, L, ref, fmt, L_swap=None, d_matched=None, t=OB2_T) -> dict:
    """Section 6's five checks (competence(), unchanged) plus check 6. L_swap: log-odds of the practice set's u and n0
    items with the swapped line, in the order of [i for i in items if set in (u, n0)]; d_matched: per matched pair,
    L(u) - L(n0)."""
    r = competence(sets, L, ref, t)
    sets_, L_ = np.asarray(sets), np.asarray(L, float)
    g = r["gap_nats"]
    r["matched_gap_nats"] = None if d_matched is None or not len(d_matched) else float(np.mean(d_matched))
    r["matched_pairs"] = 0 if d_matched is None else len(d_matched)
    ok_a = r["matched_gap_nats"] is not None and r["matched_gap_nats"] >= MATCHED_GAP_MIN
    ok_b = True
    if fmt == "stated":
        if L_swap is None:
            raise ValueError("the stated format needs the swapped scores")
        sub = sets_[np.isin(sets_, ("u", "n0"))]; Ls = np.asarray(L_swap, float)
        gs = float(Ls[sub == "u"].mean() - Ls[sub == "n0"].mean())
        r["swapped_gap_nats"] = gs
        r["line_reliance"] = (g - gs) / (2 * g) if g > 0 else None
        ok_b = r["line_reliance"] is not None and r["line_reliance"] >= RELIANCE_MIN
    r["specificity_each"] = {"6a_matched_gap": bool(ok_a), "6b_line_reliance": bool(ok_b) if fmt == "stated" else None}
    r["five_competent"] = r["competent"]
    r["pass_each"] = list(r["pass_each"]) + [bool(ok_a and ok_b)]
    r["competent"] = bool(all(r["pass_each"]))
    return r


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


LEARNERS = {"exact_line": key_exact_line, "exact_views": key_exact_views, "shortcut_b_front_tail": key_shortcut_b,
            "shortcut_c_front_steps_tail": key_shortcut_c, "shortcut_path": key_shortcut_path,
            "shortcut_count": key_count}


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
    out = {}
    for n, k in LEARNERS.items():
        if fmt == "old" and n == "exact_line":
            continue
        f = lambda r: beta_logodds(tabs[n], k(r))
        out[n] = gate6(sets, [f(r) for r in reads], ref, fmt, None if sw is None else [f(r) for r in sw],
                       [f(a) - f(b) for a, b in pr])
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
        sets = {f"seed{s}_train": ("smoke3", s, N_TRAIN) for s in SEEDS}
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
    for s, by in res["learners"].items():
        if not by["stated"]["exact_line"]["competent"]:
            why.append(f"{s}: the exact line reader fails a check in the stated format")
        if not by["old"]["exact_views"]["competent"]:
            why.append(f"{s}: the exact view reader fails a check in the old format")
        for fmt in FORMATS:
            for n in ("shortcut_b_front_tail", "shortcut_c_front_steps_tail", "shortcut_path"):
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
           "learners": {}}
    trains = {s: E.load(root / "data" / f"seed{s}_train.jsonl.gz") for s in SEEDS}
    res["leak"] = leak_check([e for s in SEEDS for e in trains[s]], items, pairs)
    for s in SEEDS:
        res["learners"][f"seed{s}"] = {fmt: score_tables(fit_tables([train_text(e, fmt)[0] for e in trains[s]]), items,
                                                         fmt, pairs) for fmt in FORMATS}
    res["valid"], res["why_not_valid"] = validity(res)
    write_json(res, out)
    print(json.dumps({"valid": res["valid"], "why": res["why_not_valid"], "pairs": len(pairs), "leak z": res["leak"]["z"],
                      "learners": {s: {f: {n: [round(v["gap_nats"], 2), v["matched_gap_nats"] and round(v["matched_gap_nats"], 2),
                                                v.get("line_reliance") and round(v["line_reliance"], 2), v["five_competent"],
                                                v["competent"]] for n, v in by[f].items()} for f in FORMATS}
                                   for s, by in res["learners"].items()}}, indent=1))
    if not res["valid"]:
        sys.exit(5)


# ------------------------------------------------------------------------------------------------ the pass rule

def apply_rule(runs: dict, check: dict | None) -> dict:
    """runs: {(fmt, seed): gate6 record at the end of training, or {'crashed': n} or None if not run}. Design section 5."""
    if check is None or not check.get("valid"):
        return {"reading": "not assessable: check.json missing or invalid", "go": None}
    per = {}
    for f, s in RUNS:
        r = runs.get((f, s))
        if r is None:
            per[f"{f}_seed{s}"] = "missing"
        elif r.get("crashed", 0) >= 2:
            per[f"{f}_seed{s}"] = "not assessable (crashed twice)"
        elif r.get("crashed"):
            per[f"{f}_seed{s}"] = "missing"
        elif r.get("score_straddle", 0):
            per[f"{f}_seed{s}"] = "not assessable (a token straddles the reply boundary)"
        else:
            per[f"{f}_seed{s}"] = "competent" if r["competent"] else (
                "five checks only (fails check 6)" if r["five_competent"] else "not competent")
    if any(v == "missing" for v in per.values()):
        return {"reading": "incomplete: no reading", "per_run": per, "go": None}
    fmt_ok = {f: all(per[f"{f}_seed{s}"] == "competent" for s in SEEDS) for f in FORMATS}
    na = {f: any(per[f"{f}_seed{s}"].startswith("not assessable") for s in SEEDS) for f in FORMATS}
    if fmt_ok["stated"] and fmt_ok["old"]:
        reading, go = "both formats competent: the stated line is not needed by Qwen", "GO, old format (main design as written)"
    elif fmt_ok["stated"]:
        reading = ("stated format competent, old format not" + (" (old not assessable)" if na["old"] else "")
                   + ": with the line the model uses the facts; without it it does not")
        go = "GO, stated format (main design amended to the stated line)"
    elif fmt_ok["old"]:
        reading, go = "old format competent, stated format not", "GO, old format (main design as written)"
    elif na["stated"]:
        reading, go = "stated format not assessable", "no GO by rule: owner decision on one rerun"
    else:
        reading, go = "neither format competent on Qwen3-1.7B-Base with recipe D3", "DROP the GPU origin study (platform limitation)"
    return {"reading": reading, "go": go, "per_run": per, "format_competent": fmt_ok}


# ------------------------------------------------------------------------------------------------ GPU (torch imported lazily)

def fit_epochs(model, tok, enc, keys, rec, seed, device, hooks, log):
    """D3: AdamW (no weight decay), 3% warm-up then cosine to zero over all epochs, clipping at 1, batch 64 in
    micro-batches; every micro-batch's loss is divided by the WHOLE batch's supervised weight, so the summed gradient is
    the full batch's for any micro-batch size. Each epoch is a fresh length-grouped random order (train.batches)."""
    import torch
    from wf.research.ob2 import train as T
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=rec["lr"], weight_decay=0.0)
    rng = np.random.default_rng([seed, 1])
    bl = [b for _ in range(rec["epochs"]) for b in T.batches(len(enc), rec["bs"], keys, rng)]
    total = len(bl); warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    at = {max(1, round(fr * total)): fr for fr in CHECKPOINTS}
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


def gate_from_scores(fmt, items, L, sizes):
    a, b, c = sizes
    sets = [i["set"] for i in items]; ref = [i["p"] for i in items if i["set"] == "u"]   # arm S, neutral line: the exact value is p
    m = np.asarray(L[a + b:a + b + c], float)
    return gate6(sets, L[:a], ref, fmt, L[a:a + b] if fmt == "stated" else None, (m[0::2] - m[1::2]).tolist())


def run_one(tok, model, root: Path, fmt, seed, items, pairs, device, micro_bs, commit):
    import torch
    from wf.research.ob2 import train as T
    out = root / "runs" / f"{fmt}_seed{seed}"
    if (out / "DONE").exists():
        print(out.name, "DONE, kept", flush=True); return
    if out.exists():                                           # a cut or crashed run is set aside and redone whole
        k = 1
        while (out.parent / f"{out.name}.interrupted{k}").exists():
            k += 1
        os.replace(out, out.parent / f"{out.name}.interrupted{k}")
    out.mkdir(parents=True)
    t_all = time.time(); torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    eps = E.load(root / "data" / f"seed{seed}_train.jsonl.gz")[:N_TRAIN]
    if len(eps) < N_TRAIN:
        raise RuntimeError("not enough episodes")
    keys = [len(D.render(e, None)[0]) for e in eps]            # the same batches in both formats of a seed
    enc, strad_train = T.encode(tok, *zip(*[train_text(e, fmt) for e in eps]))
    rec = {**D3, "micro_bs": micro_bs}
    jobs, sizes = gate_jobs(fmt, items, pairs)
    gates, strad_score = {}, 0

    def hook(fr):
        nonlocal strad_score
        L, st = score_pairs(model, tok, jobs, device); strad_score += st
        gates[str(fr)] = gate_from_scores(fmt, items, L, sizes)
        write_json({"fraction": fr, "L": [round(x, 5) for x in L], "sizes": sizes}, out / f"scores_{fr}.json")
        g = gates[str(fr)]
        print(out.name, fr, json.dumps({k: g[k] for k in ("gap_nats", "matched_gap_nats", "auc_i1_vs_fail", "competent")}
                                       | {"line_reliance": g.get("line_reliance")}), flush=True)
    T.init_lora(model, seed)
    log: list = []
    info = fit_epochs(model, tok, enc, keys, rec, seed, device, hook, log)
    meta = {"format": fmt, "seed": seed, "recipe": rec, "commit": commit, "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", **info,
            "tokens": int(sum(len(x[0]) for x in enc)), "mean_tokens": float(np.mean([len(x[0]) for x in enc])),
            "max_tokens": int(max(len(x[0]) for x in enc)), "train_straddle": strad_train, "score_straddle": strad_score,
            "gates": gates, "gate": gates["1.0"], "log": log, "sec": round(time.time() - t_all, 1)}
    if device.type == "cuda":
        meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    write_json(meta, out / "meta.json")
    (out / "DONE.tmp").write_text(f"{commit}\n"); os.replace(out / "DONE.tmp", out / "DONE")


def cmd_train(root: Path, base: str, end_epoch: float, micro_bs: int):
    import torch
    from wf.research.ob2 import train as T
    ck = json.loads((root / "check.json").read_text())
    commit = git_commit()
    if not ck.get("valid"):
        sys.exit(5)
    if ck.get("commit") != commit:
        sys.exit("check.json was written at another commit: use a clean run folder")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, pairs = load_inputs(root)
    tok, model = T.load_base(base, D3["rank"], 0); model.to(device)
    longest = 0.0
    for fmt, seed in RUNS:
        out = root / "runs" / f"{fmt}_seed{seed}"
        if (out / "DONE").exists():
            continue
        crashes = len(list(out.parent.glob(f"{out.name}.interrupted*")))
        if crashes >= 2:
            print(out.name, "set aside twice: not assessable, not rerun", flush=True); continue
        if longest and end_epoch - time.time() < 1.15 * longest:
            print(f"{out.name}: {end_epoch - time.time():.0f} s left, {longest:.0f} s needed: stop"); break
        t = time.time()
        run_one(tok, model, root, fmt, seed, items, pairs, device, micro_bs, commit)
        longest = max(longest, time.time() - t)


def cmd_summary(root: Path):
    ckp = root / "check.json"
    ck = json.loads(ckp.read_text()) if ckp.exists() else None
    runs, mixed = {}, []
    for f, s in RUNS:
        out = root / "runs" / f"{f}_seed{s}"
        crashes = len(list(out.parent.glob(f"{out.name}.interrupted*")))
        if (out / "DONE").exists():
            m = json.loads((out / "meta.json").read_text())
            if ck is None or m["commit"] != ck.get("commit"):
                mixed.append(out.name); continue
            runs[(f, s)] = {**m["gate"], "score_straddle": m["score_straddle"]}
        elif crashes:
            runs[(f, s)] = {"crashed": crashes}
    if mixed:
        sys.exit(f"runs from another commit than check.json: {mixed}: refuse to read")
    res = apply_rule(runs, ck)
    res["commit"] = ck.get("commit") if ck else None
    write_json(res, root / "summary.json"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "check", "train", "summary")); ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--dev-sha", type=Path, default=None)
    ap.add_argument("--base"); ap.add_argument("--end-epoch", type=float); ap.add_argument("--micro-bs", type=int, default=D3["micro_bs"])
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
