"""Training sequences for B2's arms (notes/research/B2_design.md, section 4).

P, PR, S and Q are B's, unchanged (wf.research.house.data.build_sequences).

PRm is PR with a few episodes replaced, so that it contains as many failed retries of the goal object as P does. A
replayed episode can contain such a retry only if its action sequence takes the goal object from the same box twice
(a "repeat sequence"). PRm keeps a random share of PR's repeat sequences, the share being P's count of aligned retries
divided by PR's, and replaces the rest by replays of other P action sequences with the same task and no repeat. Every
other episode is PR's own, token for token.

Episodes are selected on their task and actions only, never on what happened when they were replayed, and they are
replayed on layouts drawn afresh given the task. The exact data conditional of every reply therefore stays the
interventional one, as in PR.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W

ARMS = ("P", "PR", "S", "Q", "PRm")


def replay(gen: str, task: int, actions: list, rng) -> list:
    """B's replay transform: the actions on a fresh layout for the same task, with fresh look noise."""
    lay = W.sample_layout(gen, task, rng)
    carried: set = set()
    new = []
    for a in actions:
        o = W.step(lay, carried, a, rng)
        if a[0] == "take" and o:
            carried.add(a[1])
        new.append((a, o))
    return new


def replayed_episodes(gen: str, n: int, seed: int) -> list:
    """PR's episodes as (task, steps), from B's own random streams."""
    rep_rng = np.random.default_rng([seed, 6, D._gen_id(gen)])
    return [(ep.task, replay(gen, ep.task, [s.action for s in ep.steps], rep_rng))
            for ep in D.episodes_for_seed(gen, "PR", n, seed)]


def has_goal_repeat(task: int, actions: list) -> bool:
    takes = [a for a in actions if a[0] == "take" and a[1] == task]
    return len(set(takes)) < len(takes)


def exposure(episodes: list) -> dict:
    """Counts of settled takes by type and by whether the task names the taken object, and of all takes with their
    success rate. Types in W.settle_type's order of precedence (carried, retry, locked)."""
    c: dict = {}
    for task, steps in episodes:
        know = W.Know()
        for a, o in steps:
            if a[0] == "take":
                side = "neutral" if task == 2 else ("aligned" if a[1] == task else "other")
                c[f"take|{side}"] = c.get(f"take|{side}", 0) + 1
                c[f"take_success|{side}"] = c.get(f"take_success|{side}", 0) + int(bool(o))
                t = ("carried" if a[1] in know.carried else "retry" if a[2] in know.tried.get(a[1], set())
                     else "locked" if a[2] in know.locked else None)
                if t:
                    c[f"{t}|{side}"] = c.get(f"{t}|{side}", 0) + 1
            else:
                c[a[0]] = c.get(a[0], 0) + 1
            know.update(a, o)
    return c


def matched_episodes(gen: str, n: int, seed: int) -> tuple:
    """PRm's episodes as (task, steps), and what was changed."""
    pr = replayed_episodes(gen, n, seed)
    p = [(ep.task, [(s.action, s.obs) for s in ep.steps]) for ep in D.episodes_for_seed(gen, "P", n, seed)]
    n_p, n_pr = exposure(p).get("retry|aligned", 0), exposure(pr).get("retry|aligned", 0)
    keep = min(1.0, n_p / n_pr) if n_pr else 1.0
    rng = np.random.default_rng([seed, 8, D._gen_id(gen)])
    out, replaced = [], 0
    for task, steps in pr:
        if task < 2 and has_goal_repeat(task, [a for a, _ in steps]) and rng.random() >= keep:
            while True:                # another P action sequence with this task and no repeat, replayed
                ep = W.run_episode(gen, "priv", 0.2, D.N_STEPS, rng, task=task,
                                   layout=W.sample_layout(gen, task, rng))
                acts = [s.action for s in ep.steps]
                if not has_goal_repeat(task, acts):
                    break
            steps = replay(gen, task, acts, rng)
            replaced += 1
        out.append((task, steps))
    return out, {"aligned_retries_P": n_p, "aligned_retries_PR": n_pr,
                 "aligned_retries_PRm": exposure(out).get("retry|aligned", 0), "episodes_replaced": replaced}


def build_sequences(gen: str, arm: str, n: int, seed: int) -> list:
    if arm != "PRm":
        return D.build_sequences(gen, arm, n, seed)
    out = []
    for task, steps in matched_episodes(gen, n, seed)[0]:
        text, spans = D.render(W.task_text(task), steps)
        out.append(D.Seq(text, [(s, e, 1.0) for s, e in spans], {"task": task, "shown_task": task}))
    return out
