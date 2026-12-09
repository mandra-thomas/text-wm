"""Training sequences and probe prompts for the selective-invariance GPU pilot (SI design v2, sections 7 and 11).
Pure Python and numpy (no torch), so it is tested on CPU.

A training sequence is plain text with supervised character spans, in B's format (`wf/research/house/data.py`):

    Task [A]: find the key.
    > look in box 2
    Box 2 looks empty.
    > take the key from box 3
    Nothing happens.

Only observation lines (with their newline) carry loss. Each episode shows two names drawn from the training pool.
The template code shown for each template is counterbalanced by seed (`world.code_map(seed % 2)`). Arms come from
the shared plan (`arms.plan_arm`); a copy is the prefix through the touched step under the copy's line, supervised on
that step's reply only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from wf.research.si import arms as A
from wf.research.si import items as I
from wf.research.si import world as W

N_STEPS = 6
POLICY, EPS = "same", 0.2
# lines scored per probe set (metrics.LINE_KEYS names); the pilot scores main, long and on-policy only
SCORE_LINES = {
    "main": ("al_I", "ot_I", "pg_I", "pm_I", "ne_I", "al_U", "ot_U", "pg_U", "pm_U", "ne_U", "ood"),
    "long": ("al_I", "ot_I", "ne_I", "al_U", "ot_U"),
    "onpol_same": ("al_I", "ot_I", "ne_I", "al_U", "ot_U"),
}


@dataclass
class Seq:
    text: str
    spans: list = field(default_factory=list)    # (start_char, end_char, weight)
    meta: dict = field(default_factory=dict)


def counterbalance(seed: int) -> int:
    return seed % 2


def episode_names(n: int, seed: int) -> list:
    rng = np.random.default_rng([seed, 51])
    out = []
    for _ in range(n):
        a, b = rng.choice(len(I.TRAIN_NAMES), size=2, replace=False)
        out.append((I.TRAIN_NAMES[int(a)], I.TRAIN_NAMES[int(b)]))
    return out


def render_steps(line_str: str, steps: list, names: tuple) -> tuple[str, list]:
    text = line_str + "\n"
    spans = []
    for a, o in steps:
        text += f"> {W.action_text(a, names)}\n"
        s = len(text)
        text += W.obs_text(a, o, names) + "\n"
        spans.append((s, len(text)))
    return text, spans


def build_sequences(env: W.Env, arm: str, n: int, seed: int) -> list:
    """All sequences of one arm: n natural trajectories (under the arm's shown lines) then the copies."""
    cb = counterbalance(seed)
    eps = I.gen_episodes(env, POLICY, EPS, n, seed, N_STEPS)
    names = episode_names(n, seed)
    steps = A.take_steps(eps)
    plan = A.plan_arm(arm, eps, steps, seed)
    out = []
    for ei, ep in enumerate(eps):
        st = [(a, o) for a, o, _ in ep.steps]
        text, spans = render_steps(W.line_text(plan.ep_lines[ei], names[ei], cb), st, names[ei])
        out.append(Seq(text, [(s, e, 1.0) for s, e in spans],
                       {"ep": ei, "line": [ep.line.template, ep.line.kind, ep.line.goal, ep.line.mention],
                        "choosers": [c for _, _, c in ep.steps]}))
    for ei, si, ln in plan.copies:
        st = [(a, o) for a, o, _ in eps[ei].steps[: si + 1]]
        text, spans = render_steps(W.line_text(ln, names[ei], cb), st, names[ei])
        s, e = spans[-1]
        out.append(Seq(text, [(s, e, 1.0)], {"aux": "copy", "ep": ei, "step": si,
                                             "line": [ln.template, ln.kind, ln.goal, ln.mention]}))
    return out


def plan_summary(env: W.Env, arm: str, n: int, seed: int) -> dict:
    eps = I.gen_episodes(env, POLICY, EPS, n, seed, N_STEPS)
    steps = A.take_steps(eps)
    plan = A.plan_arm(arm, eps, steps, seed)
    return {"n_touched": len(plan.touched), "n_copies": len(plan.copies),
            "settled_share_of_touched": A.settled_share(plan, steps) if plan.touched else None,
            "mean_step_touched": float(np.mean([t[1] for t in plan.touched])) if plan.touched else None}


def sha256_seqs(seqs: list) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update(json.dumps([s.text, s.spans]).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ probes


def _hist(rec: dict) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]


def probe_prompt(rec: dict, line_key: str, seed: int) -> tuple[str, str, str]:
    """(prefix, success reply, failure reply) for one probe under one line, for a model trained with `seed`'s code
    counterbalance."""
    names = tuple(rec["names"])
    q = tuple(rec["query"])
    ln = W.probe_lines(q[1])[line_key]
    prefix = W.render(W.line_text(ln, names, counterbalance(seed)), _hist(rec), names, q)
    return prefix, W.obs_text(q, True, names) + "\n", W.obs_text(q, False, names) + "\n"


def probe_set_key(rec: dict) -> str:
    return rec["set"] if rec["set"] in SCORE_LINES else rec["set"].split("_")[0]


def scoring_jobs(probes: list, seed: int, done: set = frozenset()) -> list:
    """Every (probe, line) to score, skipping those in `done` (resume)."""
    jobs = []
    for rec in probes:
        for lk in SCORE_LINES[probe_set_key(rec)]:
            if (rec["probe_id"], lk) in done:
                continue
            prefix, succ, fail = probe_prompt(rec, lk, seed)
            jobs.append((rec["probe_id"], rec["set"], lk, prefix, succ, fail))
    return jobs
