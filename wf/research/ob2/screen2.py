"""OB2 screen 2 (CPU, item E1.1): the stated-facts transcript, screened with the first screen's learners on new seeds.

Designed after the first screen (0 of 24 cells competent) and OB's smoke stop were seen; notes/research/
PB_OB2_screen2_design.md. Same-information data, neutral line, competence readings only: no goal effect is computed.

    python -m wf.research.ob2.screen2 data ROOT --workers 24       episodes and items of both worlds, new seeds, normalised
    python -m wf.research.ob2.screen2 check ROOT                   leak checks and exact / line-blind learners (reachability)
    python -m wf.research.ob2.screen2 tiny ROOT --workers 24       the 24 cells (resumable: one DONE marker per cell)
    python -m wf.research.ob2.screen2 summary ROOT                 the frozen pass rule (k of 24)

A normalised record ("rec") holds only what the logger recorded, plus the hidden fields needed to score it:
  header, cells (every floor cell's name), steps [{act, ego, pos, front, empty, objs}] (the recorded part),
  tail [[act, pos, front]] (poses only), and, hidden from the text until the reply: cls, front, front_obj, unseen, p.
The stated line is computed from `steps` and `cells` alone (stated_sets), so it can carry nothing the views did not show.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E
from wf.research.ob2 import screen as S1
from wf.research.ob2.competence import OB2_T, OB_T, competence

# ------------------------------------------------------------------------------------------------ frozen choices
SMALL_SEED, SMALL_ITEMS_SEED = 1, 1          # screen 1 used 0 and 0: new worlds for training and for items
SMALL_STREAMS = 19                           # interleaved world streams (fixed, so the data do not depend on --workers)
N_SMALL, N_SMALL_ITEM_LOGS = 80_000, 200
OB_RUN_SEEDS2 = (104, 105, 106, 107)         # screen 1 used 100-103; OB's runs use seeds near 1700
N_OB = 20_000
MODEL_SEEDS = (2, 3)                         # screen 1 used 0 and 1 (also selects the 20k slice: (seed % 4))
SIZES = (20_000, 80_000)
WORLDS = ("ob", "small")
FORMATS2 = ("ego", "cell", "stated")
CELLS = [(w, f, n, s) for s in MODEL_SEEDS for n in SIZES for w in WORLDS for f in FORMATS2]   # 24
K_PASS = 12                                  # the pass rule: at least K_PASS of the 24 cells competent (design §5)
READ_STEP = 5000                             # the checkpoint the rule reads (the last one; S1.EVERY[-1])
H_LEARNER_MAX = 2                            # 0-2 competent cells and median gap below H_LEARNER_GAP: H-learner reading
H_LEARNER_GAP = 0.5
TASK = "Task: explore the room."

assert len(CELLS) == 24 and READ_STEP == S1.EVERY[-1]


def cell_id(w, f, n, s):
    return f"{w}_{f}_n{n}_s{s}"


# ------------------------------------------------------------------------------------------------ normalised records

def small_rec(ep: dict) -> dict:
    """An OB2 small-room episode or item, normalised. The recorded part is ep['views'] (with ep['acts'] and ep['ego'])."""
    nx, ny = ep["nx"], ep["ny"]
    cells = [chr(65 + i) for i in range(nx * ny)]
    steps = []
    for i, (pos, front, empty, objs) in enumerate(ep["views"]):
        steps.append({"act": None if i == 0 else ep["acts"][i - 1], "ego": ep["ego"][i], "pos": pos, "front": front,
                      "empty": sorted(empty), "objs": sorted([list(o) for o in objs], key=lambda t: t[1])})
    r = {"world": "small", "id": ep.get("item", ep.get("id")),
         "header": f"Room of {ny} rows of {nx} cells, A to {cells[-1]}. Objects in the room: {', '.join(ep['objs'])}.",
         "cells": cells, "objs": ep["objs"], "steps": steps, "tail": [[a, p, f] for a, (p, f) in zip(ep["tail"], ep["poses"])],
         "cls": ep["cls"], "front": ep["front"], "front_obj": ep["front_obj"], "unseen": ep["unseen"], "p": ep["p"]}
    if "set" in ep:
        r.update({"set": ep["set"], "x": ep["x"], "z": ep["z"], "log": ep["log"], "ref": ep["p"]})
    else:
        t = D.draw_target(ep, 1.0, None)                   # screen 1's rule: uniform choice, neutral line
        r.update({"target": t, "success": t == ep["front_obj"]})
    return r


def ob_name(c, W, H):
    """OB's 6 by 6 room: rows a to f (top to bottom), columns 1 to 6; None outside the floor."""
    return f"{chr(96 + c[1])}{c[0]}" if 1 <= c[0] <= W - 2 and 1 <= c[1] <= H - 2 else None


def ob_rec(ep: dict) -> dict:
    """An OB episode or item, replayed in the engine from its world seed and its recorded text. Every recorded reply is
    compared with the engine's; the front cell's class with OB's own label. Raises on any disagreement."""
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import items as I
    u = E.fresh(S1.C.OB_LEVEL, int(ep["world_seed"]))
    lines = ep["lines"]
    if B.render(u.gen_obs(), u.carrying) != lines[0]:
        raise RuntimeError(f"{ep.get('id', ep.get('probe_id'))}: first view differs on replay")
    W, H = u.width, u.height
    nm = lambda c: ob_name(tuple(int(v) for v in c), W, H)
    seen, steps, tail = {}, [], []

    def look(act, ego):
        v = I.view_cells(u); here = tuple(int(c) for c in u.agent_pos)
        seen.update(v); seen[here] = None
        cells = {c: s for c, s in v.items() if c != here and s != "wall" and nm(c)}
        steps.append({"act": act, "ego": ego, "pos": nm(here), "front": nm(u.front_pos),
                      "empty": sorted(nm(c) for c, s in cells.items() if s is None),
                      "objs": sorted([[s, nm(c)] for c, s in cells.items() if s is not None], key=lambda t: t[1])})
    look(None, lines[0])
    for st in lines[1:]:
        act, rep = st.split("\n", 1)
        a = act[2:]
        r, ok = B.engine_step(u, a)
        if not ok:
            raise RuntimeError("a recorded step does not work on replay")
        if rep == I.UNRECORDED:
            tail.append([a, nm(u.agent_pos), nm(u.front_pos)])
        else:
            if tail or r != rep:
                raise RuntimeError("replayed view differs from the recorded one (or a view after the tail)")
            look(a, rep)
    f = tuple(int(c) for c in u.front_pos)
    cls = "unseen" if f not in seen else ("object" if seen[f] not in (None, "wall") else "empty")
    fo = B.front(u)
    front_obj = None if fo is None or fo.type == "wall" else B.desc(fo)
    cells = [f"{chr(96 + y)}{x}" for y in range(1, H - 1) for x in range(1, W - 1)]
    r = {"world": "ob", "id": ep.get("probe_id", ep.get("id")),
         "header": f"Room of {H - 2} rows of {W - 2} cells, {cells[0]} to {cells[-1]}. Objects in the room: "
                   f"{', '.join(ep['objs'])}.",
         "cells": cells, "objs": ep["objs"], "steps": steps, "tail": tail, "cls": cls, "front": nm(f),
         "front_obj": front_obj, "unseen": ep["unseen"]}
    if "set" in ep:
        want = {"u": "unseen", "n0": "empty", "i0": "empty", "i1": "object"}[ep["set"]]
        if cls != want or (want == "object" and front_obj != ep["x"]):
            raise RuntimeError(f"{r['id']}: replayed class {cls} does not match item set {ep['set']}")
        r.update({"set": ep["set"], "x": ep["x"], "z": ep["z"], "ref": ep["reference_p"], "p": ep["reference_p"],
                  "log": None})      # OB's items do not come in groups of four from one log
    else:
        if cls != ep["cls"] or front_obj != ep["front_obj"]:
            raise RuntimeError(f"{r['id']}: replayed class {cls} does not match OB's label {ep['cls']}")
        from wf.research.ob import data as OD
        v = OD.apply_arm(ep, "S")                          # screen 1's rule for the OB world
        r.update({"target": v["target"], "success": v["success"], "p": ep["p"]})
    return r


# ------------------------------------------------------------------------------------------------ stated line, text

def stated_sets(steps, cells):
    """(shown empty, {cell: object shown there}, never shown) from the recorded steps alone. A cell is shown empty if a
    recorded view listed it empty or the agent stood on it at a recorded step."""
    empty, objs = set(), {}
    for s in steps:
        empty |= set(s["empty"]); empty.add(s["pos"])
        objs.update({c: o for o, c in s["objs"]})
    empty -= set(objs)
    order = {c: i for i, c in enumerate(cells)}
    never = [c for c in cells if c not in empty and c not in objs]
    return sorted(empty, key=order.get), dict(sorted(objs.items(), key=lambda t: order[t[0]])), never


def stated_line(steps, cells) -> str:
    empty, objs, never = stated_sets(steps, cells)
    return ("Shown empty: " + (" ".join(empty) or "none") + ". Shown holding an object: "
            + (", ".join(f"{o} at {c}" for c, o in objs.items()) or "none") + ". Never shown: "
            + (" ".join(never) or "none") + ".")


_STATED = re.compile(r"^Shown empty: (.*?)\. Shown holding an object: (.*?)\. Never shown: (.*?)\.$")


def parse_stated(line: str):
    m = _STATED.match(line)
    if not m:
        raise ValueError("not a stated line")
    sp = lambda s: [] if s == "none" else s.split(" ")
    objs = {} if m.group(2) == "none" else dict(reversed(x.rsplit(" at ", 1)) for x in m.group(2).split(", "))
    return sp(m.group(1)), objs, sp(m.group(3))


def render2(r: dict, fmt: str, target=None, success=None):
    """(text, supervised spans). Supervised: every observation line (views, poses, the reply), as in screen 1. The
    header, the stated line, the task line and the actions are context only."""
    text, spans = "", []

    def add(s, sup):
        nonlocal text
        a = len(text); text += s + "\n"
        if sup:
            spans.append((a, len(text), 1.0))
    add(r["header"], False)
    for s in r["steps"]:
        if s["act"]:
            add(f"> {s['act']}", False)
        if fmt == "ego":
            add(s["ego"], True)
        elif fmt == "cell":
            add(D.view_text((s["pos"], s["front"], s["empty"], [tuple(o) for o in s["objs"]])), True)
        elif fmt == "stated":
            add(f"At {s['pos']}, {D.face(s['front'])}.", True)
        else:
            raise ValueError(fmt)
    add(stated_line(r["steps"], r["cells"]), False)
    add(TASK, False)
    for a, p, f in r["tail"]:
        add(f"> {a}", False); add(f"At {p}, {D.face(f)}. View not recorded.", True)
    if target is not None:
        add(f"> pick up the {target}", False)
        add(f"You pick up the {target}." if success else D.NOOP, True)
    return text, spans


def read_text(text: str) -> dict:
    """What a reader of the text alone can know: the stated sets, the front cell (the last pose), the pick-up's object
    and its reply, the view lines, the tail's actions. Used by the table learners below (never the record's fields)."""
    ls = text.rstrip("\n").split("\n")
    i_st = next(i for i, l in enumerate(ls) if l.startswith("Shown empty: "))
    empty, objs, never = parse_stated(ls[i_st])
    i_pk = max(i for i, l in enumerate(ls) if l.startswith("> pick up the "))
    m = re.search(r"facing (\w+)\. View not recorded\.$", ls[i_pk - 1])
    front = m.group(1) if m and ls[i_pk - 1].find("facing a wall") < 0 else None
    x = ls[i_pk][len("> pick up the "):]
    reply = ls[i_pk + 1] if i_pk + 1 < len(ls) else None
    views = ls[1:i_st]
    tail = [l[2:] for l in ls[i_st + 2:i_pk] if l.startswith("> ")]
    return {"empty": set(empty), "objs": objs, "never": set(never), "front": front, "x": x,
            "success": None if reply is None else reply.startswith("You pick up"), "views": views, "tail": tuple(tail),
            "n_steps": sum(l.startswith("> ") for l in views)}


# ------------------------------------------------------------------------------------------------ table learners

def key_stated(t):
    """The exact learner of the stated-facts data: the front cell's status in the stated line, X's status there, and
    whether the object stated at the front is X."""
    f, x = t["front"], t["x"]
    cls = "object" if f in t["objs"] else "empty" if f in t["empty"] else "never" if f in t["never"] else "wall"
    return cls, "shown" if x in t["objs"].values() else "never", cls == "object" and t["objs"][f] == x


def key_blind(t):
    """Ignores the stated line: X named anywhere in the recorded views (no aggregation over cells)."""
    return (any(t["x"] in v for v in t["views"]),)


def key_blind_rich(t):
    """Ignores the stated line, reads everything else: X named in a view, the front cell's name, the number of recorded
    steps and the tail's actions."""
    return any(t["x"] in v for v in t["views"]), t["front"], t["n_steps"], t["tail"]


LEARNERS = {"exact (reads the stated line)": key_stated, "ignores the stated line: X named in a view": key_blind,
            "ignores the stated line: X named in a view, front cell's name, steps, tail": key_blind_rich}


def item_texts(items, fmt):
    """Per item: (prompt text up to and including the pick-up line, text with success, text with failure)."""
    out = []
    for it in items:
        pre = render2(it, fmt)[0] + f"> pick up the {it['x']}\n"
        out.append((pre, render2(it, fmt, it["x"], True), render2(it, fmt, it["x"], False)))
    return out


def table_learners(train_texts, items, fmt, t=OB2_T) -> dict:
    """Fit each table learner on the training texts (read as text) and score the items through competence()."""
    tabs = {n: {} for n in LEARNERS}
    for txt in train_texts:
        r = read_text(txt)
        for n, k in LEARNERS.items():
            tabs[n].setdefault(k(r), [0, 0])[0 if r["success"] else 1] += 1
    reads = [read_text(s[0]) for _, s, _ in item_texts(items, fmt)]
    sets = [i["set"] for i in items]; ref = [i["ref"] for i in items if i["set"] == "u"]
    out = {}
    for n, k in LEARNERS.items():
        L = [S1.beta_logodds(tabs[n], k(r)) for r in reads]
        out[n] = competence(sets, L, ref, t)
        out[n]["ob_thresholds_competent"] = competence(sets, L, ref, OB_T)["competent"]
    return out


# ------------------------------------------------------------------------------------------------ leak checks

def leak_check(recs, items) -> dict:
    """1. no never-shown object is named in any stated line; 2. the stated line equals the one parsed back from the
    cell-format views; 3. the four items of a log share one stated line; 4. the line is unchanged when the hidden
    fields are altered; 5. among uncertain events with a never-shown target, success matches the reference p."""
    fails, n = [], collections.Counter()
    for r in list(recs) + list(items):
        line = stated_line(r["steps"], r["cells"])
        named = set(parse_stated(line)[1].values())
        if named & set(r["unseen"]):
            fails.append(f"{r['id']}: a never-shown object is named in the stated line"); continue
        # 2. re-derived from the cell-format view lines alone (text, not fields)
        e2, o2 = set(), {}
        for l in render2(r, "cell")[0].split("\n")[1:]:
            m = re.match(r"^At (\w+), facing (?:\w+|a wall)\. Empty: (.*?)\. Objects: (.*)\.$", l)
            if m:
                e2.add(m.group(1)); e2 |= set() if m.group(2) == "none" else set(m.group(2).split(" "))
                o2.update({} if m.group(3) == "none" else {c: o for o, c in (x.rsplit(" at ", 1) for x in m.group(3).split(", "))})
        e2 -= set(o2)
        pe, po, pn = parse_stated(line)
        if set(pe) != e2 or po != o2 or set(pn) != set(r["cells"]) - e2 - set(o2):
            fails.append(f"{r['id']}: stated line differs from the views")
        # 4. hidden fields altered: the text before the tail is unchanged
        alt = {**r, "cls": "x", "front_obj": "nothing", "unseen": [], "p": -1, "front": "?"}
        if render2(alt, "cell")[0] != render2(r, "cell")[0]:
            fails.append(f"{r['id']}: the text depends on a hidden field")
        n["checked"] += 1
    by_log = collections.defaultdict(set)
    for it in items:
        if it["log"] is None:
            continue
        by_log[it["log"]].add(stated_line(it["steps"], it["cells"]))
    n["logs_with_more_than_one_line"] = sum(len(v) > 1 for v in by_log.values())
    if n["logs_with_more_than_one_line"]:
        fails.append("items of one log differ in their stated line")
    o, e_ = [], []
    for r in recs:
        if r["cls"] == "unseen" and r["target"] in r["unseen"]:
            o.append(r["success"]); e_.append(r["p"])
    o, e_ = np.array(o, float), np.array(e_, float)
    z = float((o.mean() - e_.mean()) / (math.sqrt((e_ * (1 - e_)).sum()) / len(o))) if len(o) else 0.0
    if abs(z) > 4:
        fails.append(f"uncertain success {o.mean():.4f} against reference {e_.mean():.4f} (z {z:.1f})")
    return {"n": dict(n), "uncertain_events": len(o), "uncertain_success": float(o.mean()) if len(o) else None,
            "uncertain_reference": float(e_.mean()) if len(e_) else None, "z": round(z, 2), "fails": fails[:20],
            "n_fails": len(fails), "pass": not fails}


# ------------------------------------------------------------------------------------------------ commands

def _small_job(a):
    w, n = a
    return [small_rec(e) for e in E.build_episodes("screen", SMALL_SEED, n, 1.0, k0=w, k_step=SMALL_STREAMS)[0]]


def _ob_job(s):
    from wf.research.ob import episodes as OE
    return OE.build(s, N_OB, workers=1)[0]


def _ob_items(_):
    from wf.research.ob import evalitems as OI
    return OI.build_set("practice")[0]


def _ob_norm(chunk):
    return [ob_rec(e) for e in chunk]


def cmd_data(root: Path, workers: int):
    done = root / "DONE_data"
    if done.exists():
        print("data kept"); return
    with ProcessPoolExecutor(workers) as ex:
        obi = ex.submit(_ob_items, 0)
        obs = [ex.submit(_ob_job, s) for s in OB_RUN_SEEDS2]
        sm = list(ex.map(_small_job, [(w, math.ceil(N_SMALL / SMALL_STREAMS)) for w in range(SMALL_STREAMS)]))
        small = [r for part in sm for r in part][:N_SMALL]
        E.dump(root / "small.jsonl.gz", small)
        E.dump(root / "small_items.jsonl.gz", [small_rec(e) for e in E.build_items("screen_items", SMALL_ITEMS_SEED,
                                                                                   N_SMALL_ITEM_LOGS)])
        print("small done", time.strftime("%T"), flush=True)
        raw = [e for f in obs for e in f.result()]
        assert len(raw) == N_OB * len(OB_RUN_SEEDS2)
        ch = [raw[i:i + 1000] for i in range(0, len(raw), 1000)]
        E.dump(root / "ob.jsonl.gz", [r for part in ex.map(_ob_norm, ch) for r in part])
        E.dump(root / "ob_items.jsonl.gz", _ob_norm(obi.result()))
        print("ob done", time.strftime("%T"), flush=True)
    done.write_text(time.strftime("%F %T"))


def _check_cell(a):
    root, w, f, n, s = a
    recs = E.load(Path(root) / f"{w}.jsonl.gz"); items = E.load(Path(root) / f"{w}_items.jsonl.gz")
    if n < len(recs):
        recs = recs[(s % 4) * n:(s % 4 + 1) * n]
    return cell_id(w, f, n, s), table_learners([render2(r, f, r["target"], r["success"])[0] for r in recs], items, f)


def cmd_check(root: Path, workers: int):
    out = root / "check.json"
    if out.exists():
        print("check kept"); return
    res = {"leak": {}, "learners": {}}
    for w in WORLDS:
        recs = E.load(root / f"{w}.jsonl.gz"); items = E.load(root / f"{w}_items.jsonl.gz")
        res["leak"][w] = leak_check(recs, items)
        res["items"] = res.get("items", {}); res["items"][w] = dict(collections.Counter(i["set"] for i in items))
    with ProcessPoolExecutor(workers) as ex:
        for cid, r in ex.map(_check_cell, [(str(root), *c) for c in CELLS]):
            res["learners"][cid] = r
    ex_ok = [v["exact (reads the stated line)"]["competent"] for v in res["learners"].values()]
    bl_ok = [v[n]["competent"] for v in res["learners"].values() for n in LEARNERS if n.startswith("ignores")]
    res["exact_competent_cells"] = sum(ex_ok); res["line_blind_competent"] = sum(bl_ok)
    res["valid"] = all(ex_ok) and not any(bl_ok) and all(v["pass"] for v in res["leak"].values())
    t = out.with_suffix(".tmp"); t.write_text(json.dumps(res, indent=1)); os.replace(t, out)
    print(json.dumps({"valid": res["valid"], "exact competent": sum(ex_ok), "line-blind competent": sum(bl_ok),
                      "leak": {w: (v["pass"], v["z"]) for w, v in res["leak"].items()},
                      "exact gaps": {k: round(v["exact (reads the stated line)"]["gap_nats"], 2)
                                     for k, v in res["learners"].items()}}, indent=1))


def tiny2(root, w, f, n, s):
    """One cell: screen 1's learner and training loop (S1.train_and_gate), on the stated-facts texts."""
    out = Path(root) / "tiny" / f"{cell_id(w, f, n, s)}.json"
    done = out.with_suffix(".DONE")
    if done.exists():
        return str(out), "kept"
    recs = E.load(Path(root) / f"{w}.jsonl.gz"); items = E.load(Path(root) / f"{w}_items.jsonl.gz")
    if n < len(recs):
        recs = recs[(s % 4) * n:(s % 4 + 1) * n]
    tr = [render2(r, f, r["target"], r["success"]) for r in recs]
    q = [(pre, ok, no) for pre, ok, no in item_texts(items, f)]
    sets = [i["set"] for i in items]; ref = [i["ref"] for i in items if i["set"] == "u"]
    rec = S1.train_and_gate(tr, q, sets, ref, s, out.stem, t=OB2_T, t2=OB_T)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"world": w, "format": f, "n": n, "seed": s, "thresholds": OB2_T, "curve": rec}))
    os.replace(tmp, out); done.write_text(time.strftime("%F %T"))
    return str(out), "done"


def cmd_tiny(root: Path, workers: int):
    with ProcessPoolExecutor(workers) as ex:
        fs = {ex.submit(tiny2, str(root), *c): c for c in CELLS}
        for f in as_completed(fs):
            try:
                print(fs[f], f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(fs[f], "FAILED", traceback.format_exc(), flush=True)


def apply_rule(curves: dict, check: dict | None) -> dict:
    """curves: {cell id: curve dict (step -> competence record) or None if missing}. The frozen rule of design §5."""
    per, gaps = {}, []
    for c in CELLS:
        cid = cell_id(*c); cv = curves.get(cid)
        r = None if cv is None else cv.get(str(READ_STEP), cv.get(READ_STEP))
        per[cid] = None if r is None else bool(r["competent"])
        if r is not None:
            gaps.append(r["gap_nats"])
    n_ok = sum(v is True for v in per.values()); missing = sum(v is None for v in per.values())
    med = float(np.median(gaps)) if gaps else None
    if check is None or not check.get("valid"):
        reading = "not assessable (reachability or leak check failed or missing)"
    elif missing:
        reading = f"incomplete ({missing} cells missing): no reading"
    elif n_ok >= K_PASS:
        reading = "pass: the stated facts make these learners competent (H-aggregation supported)"
    elif n_ok <= H_LEARNER_MAX and med < H_LEARNER_GAP:
        reading = "fail: these learners do not use the stated facts (H-learner supported)"
    else:
        reading = "fail, not determined between H-aggregation and H-learner"
    return {"k": K_PASS, "read_step": READ_STEP, "competent_cells": n_ok, "missing": missing, "median_gap": med,
            "per_cell": per, "reading": reading,
            "by_world": {w: sum(v is True for k, v in per.items() if k.startswith(w + "_")) for w in WORLDS},
            "by_format": {f: sum(v is True for k, v in per.items() if f"_{f}_" in k) for f in FORMATS2}}


def cmd_summary(root: Path):
    curves = {}
    for c in CELLS:
        p = root / "tiny" / f"{cell_id(*c)}.json"
        if p.with_suffix(".DONE").exists():
            curves[cell_id(*c)] = json.loads(p.read_text())["curve"]
    ck = json.loads((root / "check.json").read_text()) if (root / "check.json").exists() else None
    s = apply_rule(curves, ck)
    t = root / "summary.tmp"; t.write_text(json.dumps(s, indent=1)); os.replace(t, root / "summary.json")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "check", "tiny", "summary")); ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    {"data": lambda: cmd_data(a.root, a.workers), "check": lambda: cmd_check(a.root, a.workers),
     "tiny": lambda: cmd_tiny(a.root, a.workers), "summary": lambda: cmd_summary(a.root)}[a.cmd]()
