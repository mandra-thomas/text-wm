"""SI2 training sequences, auxiliary items and probe prompts (SI2 design, sections 5 and 7). Pure Python and numpy.

Format as in the SI pilot (`wf/research/si/data.py`, B's format): one task line, then "> action" lines and
observation lines; only observation lines carry loss on natural trajectories. New auxiliary item kinds:
  copy    the prefix through a take step under a line, supervised on that step's reply (SEL, DUP, NSEL)
  pair    two sequences, the prefix through a take step (with its reply) under the episode's line and under a redrawn
          line; the reply span marks the positions where the consistency penalty compares the two models' next-token
          distributions; no likelihood term (CON, NCON)
  assess  the prefix before a take step, then "> assess <take text>" and a supervised answer line (AUX, AUXDUP)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

from wf.research.si import data as SD
from wf.research.si import items as I
from wf.research.si import world as W
from wf.research.si2 import arms2 as A
from wf.research.si2 import logging_policy as LP

SCORE_LINES = {
    "sup": ("al_I", "ot_I", "ne_I", "al_U", "ot_U", "ne_U"),
    "ho": ("al_I", "ot_I", "ne_I", "al_U", "ot_U", "ne_U"),
    "nm_sup": ("al_I", "ot_I", "ne_I", "al_U", "ot_U", "ne_U"),
    "nm_ho": ("al_I", "ot_I", "ne_I", "al_U", "ot_U", "ne_U"),
    "onpol": ("al_I", "ot_I", "ne_I", "al_U", "ot_U"),
}


@dataclass
class Seq:
    text: str
    spans: list = field(default_factory=list)    # (start_char, end_char, weight)
    meta: dict = field(default_factory=dict)


@dataclass
class Data:
    natural: list                 # Seq, one per episode, in episode order
    items: list                   # per epoch: list of ("nll", Seq) | ("pair", Seq, Seq)
    plan: dict
    gen_stats: dict
    heldout_steps: int


def render_steps(line_str: str, steps: list, names: tuple) -> tuple[str, list]:
    return SD.render_steps(line_str, steps, names)


def _steps(ep, upto: int) -> list:
    return [(a, o) for a, o, _ in ep.steps[:upto]]


def build(env: W.Env, arm: str, n: int, seed: int) -> Data:
    cb = SD.counterbalance(seed)
    eps, rows, gst = LP.gen_episodes2(env, n, seed)
    names = SD.episode_names(n, seed)
    held = sum(1 for _ei, _si, f, _fam in rows if f & LP.EXCLUDED)   # recomputed check of the exclusion
    p = A.plan(arm, eps, rows, seed)
    natural = []
    for ei, ep in enumerate(eps):
        text, spans = render_steps(W.line_text(p.ep_lines[ei], names[ei], cb), _steps(ep, len(ep.steps)), names[ei])
        natural.append(Seq(text, [(s, e, 1.0) for s, e in spans], {"ep": ei, "component": ep.policy,
                                                                   "names": list(names[ei])}))
    items = []
    for e in range(len(p.items)):
        out = []
        for kind, ei, si, x in p.items[e]:
            ep, nm = eps[ei], names[ei]
            if kind == "copy":
                text, spans = render_steps(W.line_text(x, nm, cb), _steps(ep, si + 1), nm)
                out.append(("nll", Seq(text, [(*spans[-1], 1.0)], {"ep": ei, "step": si, "kind": "copy", "names": list(nm)})))
            elif kind == "pair":
                ta, sa = render_steps(W.line_text(ep.line, nm, cb), _steps(ep, si + 1), nm)
                tb, sb = render_steps(W.line_text(x, nm, cb), _steps(ep, si + 1), nm)
                out.append(("pair", Seq(ta, [(*sa[-1], 1.0)], {"ep": ei, "step": si, "names": list(nm)}),
                            Seq(tb, [(*sb[-1], 1.0)], {"ep": ei, "step": si, "kind": "pair", "names": list(nm)})))
            else:
                text, _ = render_steps(W.line_text(ep.line, nm, cb), _steps(ep, si), nm)
                a = ep.steps[si][0]
                text += f"> assess {W.action_text(a, nm)}\n"
                s = len(text)
                text += x + "\n"
                out.append(("nll", Seq(text, [(s, len(text), 1.0)], {"ep": ei, "step": si, "kind": "assess", "names": list(nm)})))
        items.append(out)
    summ = A.summary(p, rows)
    summ["support"] = support_counts(eps, rows)
    return Data(natural, items, summ, gst, held)


def support_counts(eps: list, rows: list) -> dict:
    """Training take steps per template, line relation and kind: explicit-check settlements, unsettled takes of a seen
    object, and the two ingredients of the held-out inference (counted, not excluded)."""
    c: dict = {}
    for ei, si, f, fam in rows:
        ep = eps[ei]
        a = ep.steps[si][0]
        hist = _steps(ep, si)
        kind = W.settle_type(f) if fam == "lock" else (
            "unsettled_seen" if not f and a[2] in W.know_of(hist).seen.get(a[1], set()) else (
                "unsettled_unseen" if not f else "reploc_or_mixed"))
        key = f"{ep.line.template}|{A.relation(ep.line, a[1])}|{kind}"
        c[key] = c.get(key, 0) + 1
        if LP.other_take_same_box(hist, a):
            c["ingredient: take after the other object's take from the same box"] = \
                c.get("ingredient: take after the other object's take from the same box", 0) + 1
    return c


def divergence_pairs(env: W.Env, n_pairs: int, seed: int, n: int) -> list:
    """The first n_pairs settled-step pairs of the CON arm on the validation episodes (fresh episodes, same policy):
    used to measure, in every arm, how much the prediction on a settled logged step still moves with the line."""
    return [(a, b) for _k, a, b in build(env, "CON", n, seed).items[0][:n_pairs]]


_ACT = re.compile(r"^> (assess )?(look in box (\d+)|take the (\w+) from box (\d+)|check box (\d+))$")


def parse_history(text: str, names: tuple) -> list:
    """Independent reader of a rendered sequence: [(action, observation or None, is_assess)], from the text alone. The
    observation is None when the action is the last line (a prompt without its reply)."""
    lines = text.rstrip("\n").split("\n")[1:]           # drop the task line
    out = []
    i = 0
    while i < len(lines):
        m = _ACT.match(lines[i])
        if not m:
            raise ValueError(f"unparsed action line {lines[i]!r}")
        assess = bool(m.group(1))
        if m.group(3):
            a = ("look", int(m.group(3)))
        elif m.group(4):
            a = ("take", names.index(m.group(4)), int(m.group(5)))
        else:
            a = ("check", int(m.group(6)))
        obs = None
        if i + 1 < len(lines) and not lines[i + 1].startswith("> "):
            t = lines[i + 1]
            if assess:
                obs = t
            elif a[0] == "look":
                obs = frozenset(k for k, nm in enumerate(names) if re.search(rf"\ba {nm}\b", t)) \
                    if "you see" in t else frozenset()
            elif a[0] == "take":
                obs = t.startswith("You take")
            else:
                obs = t.endswith("is locked.")
            i += 1
        out.append((a, obs, assess))
        i += 1
    return out


def leak_check(env: W.Env, d: "Data") -> dict:
    """Reads every training sequence (natural, copies, pair members, assess items) back from its text and counts take
    replies and assess prompts whose history settles them by a held-out type under the exact labeller. Must be 0."""
    n_seq = n_take = n_leak = 0
    # epoch 1's items use the same steps as epoch 0's, and a pair's two members share one history, so epoch 0 and
    # each pair's second member suffice
    seqs = list(d.natural) + [it[-1] for it in (d.items[0] if d.items else [])]
    for s in seqs:
        n_seq += 1
        hist = []
        for a, o, assess in parse_history(s.text, tuple(s.meta["names"])):
            if a[0] == "take":
                n_take += 1
                if LP.heldout_evidence(env, hist, a):
                    n_leak += 1
            if not assess and o is not None:
                hist.append((a, o))
    return {"sequences": n_seq, "take_replies_and_assess_prompts": n_take, "heldout_settled": n_leak}


def sha256_data(d: Data) -> str:
    h = hashlib.sha256()
    for s in d.natural:
        h.update(json.dumps([s.text, s.spans]).encode())
    for e, its in enumerate(d.items):
        for it in its:
            h.update(json.dumps([e, it[0]] + [[s.text, s.spans] for s in it[1:]]).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ probes


def probe_prompt(rec: dict, line_key: str, seed: int) -> tuple[str, str, str]:
    return SD.probe_prompt(rec, line_key, seed)


def scoring_jobs(probes: list, seed: int, done: set = frozenset()) -> list:
    jobs = []
    for rec in probes:
        for lk in SCORE_LINES[rec["set"]]:
            if (rec["probe_id"], lk) in done:
                continue
            prefix, succ, fail = probe_prompt(rec, lk, seed)
            jobs.append((rec["probe_id"], rec["set"], lk, prefix, succ, fail))
    return jobs
