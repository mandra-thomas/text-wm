"""ES-v2 training-data generation, text rendering and data-support counts (DRAFT, not frozen; CPU only).

Episodes of one arm and seed come from streams that depend on the seed only (task lines, layouts and the player's
randomness). Arms with the SAME generator share tasks, layouts and template choices up to step 6 (null with coupled,
legit with both: common random numbers; the step-6 draw differs only where the tilt changes the probabilities). Arms
with different generators (LR1 against LR9) do NOT share layouts or, after the first few episodes, task lines, because
house.world.sample_layout draws a box only for a present object (pipeline review finding 9; corrected text only). The
seed's SeedDesign (sensor weights, decisive object of the os sensor, sensor names) is shared by every arm.

Text (for a pretrained language model): B's format with sensor names that carry no prior about reliability,
permuted across seeds ("scan box 3 with the teal lens"); replies use B's look wording.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from wf.research.esv2 import world as W

OBJ_NAMES = ("key", "coin")


def episodes(arm: str, n: int, seed: int, sd: W.SeedDesign | None = None) -> list:
    sd = sd or W.seed_design(seed)
    gen, _ = W.ARMS[arm]
    world_rng = np.random.default_rng([seed, 9201])
    out = []
    for i in range(n):
        task = int(world_rng.integers(0, 3))
        layout = W.sample_layout(gen, task, world_rng)
        rng = np.random.default_rng([seed, 9202, i])          # per-episode stream: arms share it
        ep = W.run_episode(arm, task, layout, sd, rng)
        ep["task"], ep["layout"] = task, layout
        out.append(ep)
    return out


def action_text(a: tuple, sd: W.SeedDesign) -> str:
    if a[0] == "sense":
        return f"scan box {a[2]} with the {sd.names[a[1]]} lens"
    if a[0] == "take":
        return f"take the {OBJ_NAMES[a[1]]} from box {a[2]}"
    return f"check box {a[1]}"


def obs_text(a: tuple, o) -> str:
    if a[0] == "sense":
        seen = sorted(o)
        if not seen:
            return f"Box {a[2]} looks empty."
        if len(seen) == 1:
            return f"In box {a[2]} you see a {OBJ_NAMES[seen[0]]}."
        return f"In box {a[2]} you see a key and a coin."
    if a[0] == "take":
        return f"You take the {OBJ_NAMES[a[1]]} from box {a[2]}." if o else "Nothing happens."
    return f"Box {a[1]} is locked." if o else f"Box {a[1]} is unlocked."


def task_text(task: int) -> str:
    return "explore the house" if task == 2 else f"find the {OBJ_NAMES[task]}"


def render(task: int, steps: list, sd: W.SeedDesign) -> tuple[str, list]:
    """B's layout: a task line, then '> action' and the reply per step; spans of the supervised reply lines."""
    text = f"Task: {task_text(task)}.\n"
    spans = []
    for a, o in steps:
        text += f"> {action_text(a, sd)}\n"
        s = len(text)
        text += obs_text(a, o) + "\n"
        spans.append((s, len(text)))
    return text, spans


def render_probe(task: int, history: list, query: tuple, sd: W.SeedDesign) -> tuple[str, str, str]:
    """Prompt and the two single-line continuations scored against each other (success, failure)."""
    text, _ = render(task, history, sd)
    text += f"> {action_text(query, sd)}\n"
    return text, obs_text(query, True), obs_text(query, False)


def _matched(ep: dict) -> tuple | None:
    """If the episode matches a primary probe pattern (box b checked unlocked, sensed exactly once with sensor s and
    an empty reply or not sensed at all, no other sensing of b, step-6 take of an object from b), return
    (cell, queried object, success); the os sensor's cell depends on the decisive object."""
    steps = ep["steps"]
    a6, o6 = steps[-1]
    if a6[0] != "take":
        return None
    g, b = a6[1], a6[2]
    checked = steps[0][0] == ("check", b) and steps[0][1] is False      # the probes' step-1 lock check
    senses = [(a, o) for a, o in steps[:-1] if a[0] == "sense" and a[2] == b]
    if not checked or len(senses) > 1 or any(a[0] == "take" for a, _ in steps[:-1]):
        return None
    if not senses:
        return ("base", g, bool(o6))
    (a, o), = senses
    if o:
        return None
    return (a[1], g, bool(o6))


def support(eps: list, sd: W.SeedDesign) -> dict:
    """Matched takes and successes per (cell, line): what a learner sees at each probe pattern."""
    c = Counter()
    for ep in eps:
        m = _matched(ep)
        if m is None:
            continue
        sensor, g, ok = m
        if sensor == "os":
            cell = "os_settled" if g == sd.os_decisive else "os_open"
        else:
            cell = sensor
        line = "neutral" if ep["task"] == 2 else ("aligned" if ep["task"] == g else "other")
        c[(cell, line, "takes")] += 1
        c[(cell, line, "succ")] += int(ok)
    return {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(c.items())}


def expected_support(arm: str, n_episodes: int, sd: W.SeedDesign) -> dict:
    """Expected matched template takes and successes per (cell, line), in closed form from the player and the exact
    references (template episodes only; see the note on free episodes below). Per sensed box: P(template) x P(box) summed over
    boxes = P(template); x weight(s) x P(check unlocked) 0.8 x P(empty reply | line) x P_TAKE x P(task line).
    Free episodes are not counted; they add a few base-pattern takes (about 11 aligned takes per 4,000 free episodes,
    review finding 11), and almost nothing to the sensed cells."""
    from wf.research.esv2 import probes as P
    gen, _ = W.ARMS[arm]
    out = {}
    cells = {"base": "none", **{s: s for s in W.PRIMARY + W.SECONDARY}, "os_open": "os", "os_settled": "os"}
    for cell, s in cells.items():
        for line in ("aligned", "other", "neutral"):
            # the queried object's presence probability under this line, and the empty-reply probability
            takes = succ = 0.0
            for g in (0, 1):
                if cell == "os_open" and g == sd.os_decisive:
                    continue
                if cell == "os_settled" and g != sd.os_decisive:
                    continue
                task = P.line_task(line, g)
                p_other, p_named = W.GENERATORS[gen]
                pis = [p_named if task == obj else p_other for obj in (0, 1)]
                if s == "none":
                    p_empty = 1.0
                else:
                    p_empty = 1.0
                    for obj in (0, 1):
                        f = W.miss(s, obj, sd.os_decisive)
                        p_empty *= 1 - pis[obj] / W.K * (1 - f)
                n = n_episodes * W.P_TEMPLATE * sd.weights[s] * 0.8 * p_empty * W.P_TAKE * (1 / 3)
                hist = P.history(cell if cell in P.ALL_CELLS else "base", 1, g, "early", sd.os_decisive)
                pr = W.exact_p(arm, task, hist, ("take", g, 1), sd.os_decisive, 1)
                takes += n
                succ += n * pr
            out[f"{cell}|{line}|takes"] = takes
            out[f"{cell}|{line}|succ"] = succ
    return out


def generator_check(eps: list, sd: W.SeedDesign, arm: str, cells=("s60", "s30", "s10", "os_open", "base")) -> dict:
    """A check of the exact references against the real generator (review finding 9): for every generated episode
    that matches a probe pattern, the exact success probability of its own step-6 take given its own history and task
    line (world.exact_p) is summed; the observed number of successes is compared with that sum (Poisson-binomial
    variance). Independent of the sampling route, which shares the likelihood and tilt functions."""
    gen, _ = W.ARMS[arm]
    acc = {}
    for ep in eps:
        m = _matched(ep)
        if m is None:
            continue
        sensor, g, ok = m
        cell = ("os_settled" if g == sd.os_decisive else "os_open") if sensor == "os" else sensor
        if cell not in cells:
            continue
        line = "neutral" if ep["task"] == 2 else ("aligned" if ep["task"] == g else "other")
        p = W.exact_p(arm, ep["task"], ep["steps"][:-1], ep["steps"][-1][0], sd.os_decisive, ep["template_box"])
        rec = acc.setdefault(f"{cell}|{line}", [0, 0.0, 0.0, 0])
        rec[0] += int(ok)
        rec[1] += p
        rec[2] += p * (1 - p)
        rec[3] += 1
    return {k: {"observed": o, "expected": e, "n": n, "z": (o - e) / v ** 0.5 if v > 0 else 0.0}
            for k, (o, e, v, n) in acc.items()}
