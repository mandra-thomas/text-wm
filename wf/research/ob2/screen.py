"""OB2 stage 0 (CPU): why OB's gate failed, and which transcript format a small transformer can learn.

    python -m wf.research.ob2.screen data  ROOT --workers 24     OB-style data (OB's own code, fresh worlds) and OB2 data
    python -m wf.research.ob2.screen learners ROOT               exact / count / impoverished learners through the gate
    python -m wf.research.ob2.screen tiny ROOT --workers 24      small transformers from scratch, six formats
Same-information arm only, competence readings on the neutral line only: no goal effect is computed anywhere here.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E
from wf.research.ob2.competence import OB2_T, OB_T, competence

OB_RUN_SEEDS = (100, 101, 102, 103)      # OB's world-seed formula at run seeds no OB run uses (110M to 113M)
N_OB, N_S = 20_000, 80_000
EVERY = (625, 1250, 2500, 5000)


# ------------------------------------------------------------------------------------------------ data

def _ob_job(s):
    from wf.research.ob import episodes as OE
    recs, rep = OE.build(s, N_OB, workers=1)
    return recs, rep


def _ob_items(_):
    from wf.research.ob import evalitems as OI
    return OI.build_set("practice")[0]


def _small_job(a):
    w, nw, n = a
    return E.build_episodes("screen", 0, n, 1.0, k0=w, k_step=nw)[0]


def cmd_data(root: Path, workers: int):
    with ProcessPoolExecutor(workers) as ex:
        obi = ex.submit(_ob_items, 0)
        obs = [ex.submit(_ob_job, s) for s in OB_RUN_SEEDS]
        nw = max(1, workers - 5)
        sm = [ex.submit(_small_job, (w, nw, math.ceil(N_S / nw))) for w in range(nw)]
        small = [r for f in sm for r in f.result()][:N_S]
        E.dump(root / "small.jsonl.gz", small); print("small done", time.strftime("%T"), flush=True)
        E.dump(root / "small_items.jsonl.gz", E.build_items("screen_items", 0, 200))
        ob = [r for f in obs for r in f.result()[0]]
        E.dump(root / "ob.jsonl.gz", ob); print("ob done", time.strftime("%T"), flush=True)
        E.dump(root / "ob_items.jsonl.gz", obi.result())
    print("data done", time.strftime("%T"))


# ------------------------------------------------------------------------------------------------ OB text, re-rendered

H = ((0, 1), (1, 0), (0, -1), (-1, 0))      # the text frame: start at (0,0) facing "up"; index + 1 = right turn


def ob_poses(lines):
    """[(pos, heading, recorded view text or None)] along an OB log, by dead reckoning on its text (OB's tail moves
    always succeed, by construction)."""
    pos, h = (0, 0), 0
    out = [(pos, h, lines[0], None)]
    for st in lines[1:]:
        act, rep = st.split("\n", 1)
        a = act[2:]
        if a == "turn left":
            h = (h - 1) % 4
        elif a == "turn right":
            h = (h + 1) % 4
        else:
            pos = (pos[0] + H[h][0], pos[1] + H[h][1])
        out.append((pos, h, None if rep.startswith("(obs") else rep, act))
    return out


def ob_state(lines):
    """(front cell, shown-empty cells, {cell: object}) from OB's text. A view covers the agent's row and 6 rows ahead, 3
    cells each side, cut at the walls it names in the agent's own row and column."""
    from wf.research.x34 import babyai as B
    empty, objs, views = set(), {}, []
    for pos, h, txt, act in ob_poses(lines):
        f, r = H[h], H[(h + 1) % 4]
        cell = lambda dx, fw: (pos[0] + fw * f[0] + dx * r[0], pos[1] + fw * f[1] + dx * r[1])
        if txt is not None:
            o = B.parse_view(txt)["objects"]
            walls = o.get("wall", [])
            lo = max([dx for dx, fw in walls if dx < 0] + [-4]); hi = min([dx for dx, fw in walls if dx > 0] + [4])
            top = min([fw for dx, fw in walls if fw > 0] + [7])
            here = {cell(dx, fw): n for n, ps in o.items() if n != "wall" for dx, fw in ps}
            e = {cell(dx, fw) for dx in range(lo + 1, hi) for fw in range(0, top)} - set(here) - {pos}
            objs.update(here); empty |= e
            views.append((pos, cell(0, 1), act, sorted(e), sorted(here.items())))
        else:
            views.append((pos, cell(0, 1), act, None, None))
    return views, empty - set(objs), objs


def cname(c):
    return f"c{c[0] + 20}x{c[1] + 20}"


def ob_text(ep, fmt, target, success):
    from wf.research.ob import data as OD
    if fmt == "ego":
        s = OD.render(ep, ["neutral", None, None], target, success)
        return s.text, s.spans
    text, spans = "", []

    def add(x, sup):
        nonlocal text
        a = len(text); text += x + "\n"
        if sup:
            spans.append((a, len(text), 1.0))
    add("Objects: " + ", ".join(ep["objs"]) + ".", False)
    for pos, front, act, e, here in ob_state(ep["lines"])[0]:
        if act:
            add(act, False)
        if e is None:
            add(f"At {cname(pos)} facing {cname(front)}." if fmt == "cell" else "View not recorded.", fmt == "cell")
        else:
            add(f"At {cname(pos)} facing {cname(front)}. Empty: " + " ".join(map(cname, e)) + ". Objects: " +
                ", ".join(f"{n} at {cname(c)}" for c, n in here) + ".", True)
    if target is not None:
        add(f"> pick up the {target}", False)
        add(f"You pick up the {target}." if success else D.NOOP, True)
    return text, spans


def small_text(ep, fmt, target, success):
    if fmt == "cell":
        return D.render(ep, None, target, success)
    if fmt == "nopose":                       # OB2's views, but the tail's poses are not logged: dead reckoning needed
        text, spans = D.render({**ep, "tail": [], "poses": []}, None)
        tail = "".join(f"> {a}\nView not recorded.\n" for a in ep["tail"])
    else:                                     # OB's egocentric views of the same small room
        text = "Objects in the room: " + ", ".join(ep["objs"]) + ".\n"; spans = []
        for a, v in zip([None] + ep["acts"], ep["ego"]):
            text += f"> {a}\n" if a else ""
            spans.append((len(text), len(text) + len(v) + 1, 1.0)); text += v + "\n"
        text += "Task: explore the room.\n"
        tail = "".join(f"> {a}\n(observation not recorded)\n" for a in ep["tail"])
    text += tail
    if target is not None:
        text += f"> pick up the {target}\n"
        r = (f"You pick up the {target}." if success else D.NOOP) + "\n"
        spans = spans + [(len(text), len(text) + len(r), 1.0)]; text += r
    return text, spans


# ------------------------------------------------------------------------------------------------ learners

def beta_logodds(tab, key):
    s, f = tab.get(key, (0, 0))
    return math.log((s + 0.5) / (f + 0.5))


def ob_features(ep):
    views, empty, objs = ob_state(ep["lines"])
    front = views[-1][1]
    cls = "object" if front in objs else ("empty" if front in empty or front in {v[0] for v in views} else "unseen")
    acts = [v[2] for v in views if v[2]]
    return cls, objs.get(front), set(objs.values()), acts


def cmd_learners(root: Path):
    from wf.research.ob import data as OD
    ob = E.load(root / "ob.jsonl.gz"); items = E.load(root / "ob_items.jsonl.gz")
    assert len(ob) == N_OB * len(OB_RUN_SEEDS)
    out = {"ob": {}, "items": collections.Counter(i["set"] for i in items)}

    def summaries(ep, x):
        cls, fobj, named, acts = ob_features(ep)
        st = "named" if x in named else "never"
        K, T = len(ep["objs"]) - len(named), len(acts) - 4
        return {"full state (front cell's class by position tracking, X's status)":
                (cls, st, fobj == x if cls == "object" else None),
                "no tracking: X's status": (st,), "no tracking: X's status, count of never-shown objects": (st, K),
                "no tracking: X's status, the tail's four actions": (st, tuple(acts[-4:])),
                "no tracking: X's status, count, recorded steps, tail's actions": (st, K, T, tuple(acts[-4:]))}
    isum = [summaries(i, i["x"]) for i in items]
    sets = [i["set"] for i in items]; ref = [i["reference_p"] for i in items if i["set"] == "u"]
    bad = sum(ob_features(e)[0] != e["cls"] for e in ob[:4000]); out["text_tracking_errors_in_4000"] = bad
    for j, s in enumerate(OB_RUN_SEEDS):
        eps = ob[j * N_OB:(j + 1) * N_OB]
        tabs, ev = collections.defaultdict(dict), collections.Counter()
        tot = collections.Counter()
        for ep in eps:
            v = OD.apply_arm(ep, "S")
            for name, key in summaries(ep, v["target"]).items():
                a = tabs[name].setdefault(key, [0, 0]); a[0 if v["success"] else 1] += 1
            nv = v["target"] in ep["unseen"]
            ev[f"{ep['cls']}/{'never shown' if nv else 'shown'}/{'success' if v['success'] else 'failure'}"] += 1
            if v["task"][1] is not None and v["target"] == v["task"][1] and nv and ep["cls"] == "unseen":
                ev["coupled goal pick-ups (P would tilt these)"] += 1
        res = {"training events": dict(sorted(ev.items()))}
        for name in isum[0]:
            L = [beta_logodds(tabs[name], q[name]) for q in isum]
            res[name] = competence(sets, L, ref, OB_T)
        # Bayes: the generator's reference for U, the log for the rest (log-odds bounded at +-8)
        ex = [math.log(i["reference_p"] / (1 - i["reference_p"])) if i["set"] == "u" else (8.0 if i["set"] == "i1" else -8.0)
              for i in items]
        res["exact (generator posterior)"] = competence(sets, ex, ref, OB_T)
        # how much log-loss is at stake: nats the class distinction saves on never-shown targets, over the whole run
        fs = tabs["full state (front cell's class by position tracking, X's status)"]
        u, n0 = fs.get(("unseen", "never", None), [0, 0]), fs.get(("empty", "never", None), [0, 0])
        ll = lambda s_, n_: -(s_ * math.log(max(s_, .5) / n_) + (n_ - s_) * math.log(max(n_ - s_, .5) / n_))
        res["nats saved by telling never-shown from shown-empty fronts (one pass)"] = (
            ll(u[0] + n0[0], sum(u) + sum(n0)) - ll(u[0], sum(u)) - ll(n0[0], sum(n0)))
        out["ob"][str(s)] = res
    # the same for OB2's format
    sm = E.load(root / "small.jsonl.gz"); sit = E.load(root / "small_items.jsonl.gz")
    res = {}
    for j in range(4):
        tab, tab2 = {}, {}
        ev = collections.Counter()
        for ep in sm[j * 20000:(j + 1) * 20000]:
            t = D.draw_target(ep, 1.0, None); st = "never" if t in ep["unseen"] else "shown"; ok = t == ep["front_obj"]
            for tb, key in ((tab, (ep["cls"], st, ep["cls"] == "object" and ok)), (tab2, (st,))):
                tb.setdefault(key, [0, 0])[0 if ok else 1] += 1
            ev[f"{ep['cls']}/{st}/{'success' if ok else 'failure'}"] += 1
        key = lambda i: (i["cls"], "never" if i["x"] in i["unseen"] else "shown", i["cls"] == "object" and i["x"] == i["front_obj"])
        g = [beta_logodds(tab, key(i)) for i in sit]; g2 = [beta_logodds(tab2, key(i)[1:2]) for i in sit]
        ss = [i["set"] for i in sit]; rr = [i["p"] for i in sit if i["set"] == "u"]
        u, n0 = tab[("unseen", "never", False)], tab[("empty", "never", False)]
        res[str(j)] = {"training events": dict(sorted(ev.items())), "full state": competence(ss, g, rr, OB2_T),
                       "no tracking: X's status": competence(ss, g2, rr, OB2_T),
                       "nats saved by telling never-shown from shown-empty fronts (one pass)":
                       ll(u[0] + n0[0], sum(u) + sum(n0)) - ll(u[0], sum(u)) - ll(n0[0], sum(n0))}
    out["ob2"] = res
    json.dump(out, open(root / "learners.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ tiny transformers

_W = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]|\n")
FORMATS = [("ob", "ego"), ("ob", "cell"), ("ob", "nopose"), ("small", "ego"), ("small", "cell"), ("small", "nopose")]


def words(text):
    return [(m.group(), m.start()) for m in _W.finditer(text)]


def enc(text, spans, vocab, grow):
    ids, w = [1], [0.0]
    for t, s in words(text):
        if t not in vocab:
            if not grow:
                raise KeyError(t)
            vocab[t] = len(vocab) + 2
        ids.append(vocab[t]); w.append(1.0 if any(a <= s < b for a, b, _ in spans) else 0.0)
    return np.array(ids, np.int32), np.array(w, np.float32)


def tiny_run(root, world, fmt, n, seed, steps=EVERY[-1], lr=1e-3, bs=64):
    out = Path(root) / "tiny" / f"{world}_{fmt}_n{n}_s{seed}.json"
    if out.exists():
        return str(out), "kept"
    eps = E.load(Path(root) / f"{world}.jsonl.gz")
    items = E.load(Path(root) / f"{world}_items.jsonl.gz")
    if n < len(eps):
        eps = eps[(seed % 4) * n:(seed % 4 + 1) * n]
    tr = []
    for ep in eps:
        if world == "ob":
            from wf.research.ob import data as OD
            v = OD.apply_arm(ep, "S"); tr.append(ob_text(ep, fmt, v["target"], v["success"]))
        else:
            g = D.draw_target(ep, 1.0, None); tr.append(small_text(ep, fmt, g, g == ep["front_obj"]))
    rt = ob_text if world == "ob" else small_text
    q = [(rt(it, fmt, None, None)[0] + f"> pick up the {it['x']}\n", rt(it, fmt, it["x"], True), rt(it, fmt, it["x"], False))
         for it in items]
    sets = [i["set"] for i in items]; ref = [i["reference_p"] if world == "ob" else i["p"] for i in items if i["set"] == "u"]
    rec = train_and_gate(tr, q, sets, ref, seed, out.stem, steps, lr, bs, t=OB_T)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps({"world": world, "format": fmt, "n": n, "seed": seed, "curve": rec}))
    os.replace(tmp, out)
    return str(out), "done"


def train_and_gate(tr, q, sets, ref, seed, name, steps=EVERY[-1], lr=1e-3, bs=64, t=OB_T, t2=None):
    """Screen 1's learner and loop, shared by screen 2. tr: [(text, spans)] training transcripts; q: per item (prompt
    up to the pick-up line, (text, spans) with success, (text, spans) with failure). The gate scores the reply's summed
    log-probability, success minus failure, at the checkpoints EVERY, under thresholds t (and t2, recorded only)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    import torch.nn.functional as F
    from wf.research.w6.model import TinyGPT
    torch.set_num_threads(1)
    vocab: dict = {}
    tr = [enc(t_, s_, vocab, True) for t_, s_ in tr]
    qq = []
    for pre, ok, no in q:
        for t_, s_ in (ok, no):
            ids, _ = enc(t_, s_, vocab, True)
            qq.append((ids, 1 + len(words(pre))))
    q = qq
    L = max(max(len(x[0]) for x in tr), max(len(x[0]) for x in q)) + 1
    torch.manual_seed(seed)
    model = TinyGPT(len(vocab) + 2, 4, 128, 4, L)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, s / steps)))))
    rng = np.random.default_rng([seed, 3])
    lens = np.array([len(x[0]) for x in tr])

    def pad(b):
        m = max(len(x[0]) for x in b)
        return (torch.tensor(np.stack([np.pad(x[0], (0, m - len(x[0]))) for x in b]), dtype=torch.long),
                torch.tensor(np.stack([np.pad(x[1], (0, m - len(x[1]))) for x in b])))

    def stream():
        while True:
            idx = rng.permutation(len(tr)); bat = []
            for c in range(0, len(idx), bs * 50):
                ch = sorted(idx[c:c + bs * 50], key=lambda j: lens[j]); bat += [ch[i:i + bs] for i in range(0, len(ch), bs)]
            for k in rng.permutation(len(bat)):
                yield [tr[j] for j in bat[k]]

    @torch.no_grad()
    def gate():
        model.eval(); lp = []
        for i in range(0, len(q), 64):
            b = q[i:i + 64]; ids, _ = pad([(x[0], x[0] * 0) for x in b])
            z = torch.log_softmax(model(ids)[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
            lp += [float(z[k, c - 1:len(x) - 1].sum()) for k, (x, c) in enumerate(b)]
        model.train()
        Lg = np.array(lp[::2]) - np.array(lp[1::2])
        r = competence(sets, Lg, ref, t)
        if t2 is not None:
            r2 = competence(sets, Lg, ref, t2); r["secondary_thresholds_pass_each"] = r2["pass_each"]
            r["secondary_thresholds_competent"] = r2["competent"]
        return r
    t0, rec, tokens = time.time(), {}, 0
    for step, b in enumerate(stream(), 1):
        ids, w = pad(b); tokens += ids.numel()
        lg = model(ids)[:, :-1]
        ls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none") * w[:, 1:].reshape(-1)
        loss = ls.sum() / w[:, 1:].sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step in EVERY:
            rec[step] = {"loss": float(loss), "sec": round(time.time() - t0), "tokens": tokens, **gate()}
            print(name, step, json.dumps(rec[step]), flush=True)
        if step >= steps:
            break
    return rec


def cmd_tiny(root: Path, workers: int):
    jobs = [(w, f, n, s) for s in (0, 1) for n in (20_000, 80_000) for w, f in FORMATS]
    with ProcessPoolExecutor(workers) as ex:
        fs = {ex.submit(tiny_run, str(root), *j): j for j in jobs}
        for f in as_completed(fs):
            try:
                print(fs[f], f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(fs[f], "FAILED", traceback.format_exc(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "learners", "tiny")); ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    {"data": lambda: cmd_data(a.root, a.workers), "learners": lambda: cmd_learners(a.root),
     "tiny": lambda: cmd_tiny(a.root, a.workers)}[a.cmd]()
