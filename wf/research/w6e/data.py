"""Training data of W6e (notes/research/W6e_design.md, section 3). Post hoc study.

An arm is "<play>+<add>" (optionally "<play>+<add>:<dose>", pilot only), play P (privileged) or PR (P's actions replayed
in a fresh house), add one of
  none    the play's 20,000 episodes only
  r13     plus retry copies whose retried take uses box 1, 2 or 3 (never 4, 5 or 6)
  l13     plus look copies: the r13 copies' prefixes, each followed instead by a look into a random box with the reply
          the copy's house gives (the exposure control: same prefixes, sequences and supervised tokens; no retry)
  r46     plus retry copies whose retried take uses box 4, 5 or 6 (the in-distribution control)
Retry copies are of two kinds, both supervised on their last reply only:
  play copies    W6c's (wf.research.w6c.data, frozen): for a failed take of an object not yet carried in a play episode,
                 the episode up to the failed take and up to each later step while the object is not carried, then the
                 same take again (it fails). No exclusion by history. Only failed takes on the arm's half of the boxes.
                 For each task line (naming the taken object, the other, none) every one of the four lists (P and PR,
                 boxes 1-3 and 4-6) is cut to the smallest of their four sizes by a random draw, so P and PR, and r13
                 and r46, have the same number of play copies per line.
  tester copies  W6d's probe-kind copies: a random-tester history of 1 to 5 steps (length uniform) in a fresh house of
                 the play's generator, task line uniform and shown, containing a failed take of an object not yet
                 carried on boxes 1-3; one such take drawn at random and repeated (it fails). The same copies for P and
                 PR. r46's tester copies are r13's with every box mirrored (1<->4, 2<->5, 3<->6), which is an exact
                 symmetry of the world (tested), so r13 and r46 differ in nothing but the boxes.
Look copies draw their look box and reply from random streams of their own, so their prefixes equal the retry copies'.
Every random stream here is new (offsets 5,000,000 to 5,300,000); the play episodes are W6's (B's streams).
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import data as D
from wf.research.w6c import data as DC
from wf.research.w6e import probes as EP

ADDS = ("none", "r13", "l13", "r46")
PLAYS = ("P", "PR")
LINES = DC.LINES
HALF_OF_ADD = {"r13": "b123", "l13": "b123", "r46": "b456"}
DOSE = 5            # tester copies per ten play episodes (5: 10,000 per 20,000 episodes); set by the pilot, then frozen
N_TRAIN = 20_000


def parse(arm: str) -> tuple[str, str, int]:
    play, rest = arm.split("+")
    add, _, dose = rest.partition(":")
    if play not in PLAYS or add not in ADDS:
        raise ValueError(arm)
    return play, add, int(dose) if dose else DOSE


# ------------------------------------------------------------------------------------------ play copies

def copy_sites(eps) -> dict[str, dict[str, list[tuple[int, int, int]]]]:
    """{half: {line: [(episode, failed step i, last prefix step j), ...]}}: W6c's copy sites (every j from i to the end
    while the object is not carried), with no exclusion by history, split by the half of the failed take's box."""
    out = {h: {ln: [] for ln in LINES} for h in EP.HALVES}
    for ln, sites in DC.failed_takes(eps).items():
        for k, i in sites:
            steps = eps[k][1]
            obj, box = steps[i][0][1], steps[i][0][2]
            for j in range(i, len(steps)):
                if j > i and steps[j][0][0] == "take" and steps[j][0][1] == obj and steps[j][1]:
                    break                              # the object is now carried: a repeat would not be a retry
                out[EP.half_of(box)][ln].append((k, i, j))
    return out


def matched_sites(gen: str, n: int, seed: int) -> dict:
    """Play episodes of both plays and the play-copy sites chosen for each play and half."""
    eps = {p: DC.play_with_layouts(gen, p, n, seed) for p in PLAYS}
    sites = {p: copy_sites(eps[p]) for p in PLAYS}
    rng = np.random.default_rng([5_000_000 + seed, BD._gen_id(gen)])
    chosen = {(p, h): [] for p in PLAYS for h in EP.HALVES}
    counts = {}
    for ln in LINES:
        m = min(len(sites[p][h][ln]) for p in PLAYS for h in EP.HALVES)
        counts[ln] = m
        for p in PLAYS:
            for h in EP.HALVES:
                idx = rng.choice(len(sites[p][h][ln]), size=m, replace=False)
                chosen[p, h] += [sites[p][h][ln][j] for j in sorted(idx)]
    return {"eps": eps, "chosen": chosen, "counts": counts}


def play_copies(kind: str, eps, chosen, seed: int, gen: str) -> list[tuple[int, list]]:
    """kind 'retry' or 'look'; (task, steps) per chosen site, the last step being the added one."""
    out = []
    for c, (k, i, j) in enumerate(chosen):
        task, steps, lay = eps[k]
        prefix = steps[: j + 1]
        if kind == "retry":
            last = (steps[i][0], False)
        else:
            rng = np.random.default_rng([5_100_000 + seed, BD._gen_id(gen), c])   # the look's own stream
            know = W.Know()
            for a, o in prefix:
                know.update(a, o)
            act = ("look", int(rng.integers(1, W.K + 1)))
            last = (act, W.step(lay, know.carried, act, rng))
        out.append((task, prefix + [last]))
    return out


# ------------------------------------------------------------------------------------------ tester copies

def tester_histories(gen: str, n: int, seed: int) -> list[tuple[int, list, tuple, tuple]]:
    """(task, history, house, retried take) for n tester copies whose retried take uses boxes 1-3."""
    rng = np.random.default_rng([5_200_000 + seed, BD._gen_id(gen)])
    out = []
    while len(out) < n:
        task = int(rng.integers(0, 3))
        length = int(rng.integers(1, 6))
        lay = W.sample_layout(gen, task, rng)
        ep = W.run_episode(gen, "tester", 1.0, length, rng, task=task, layout=lay)
        steps = [(s.action, s.obs) for s in ep.steps]
        carried, failed = set(), []
        for a, o in steps:
            if a[0] == "take" and not o and a[1] not in carried:
                failed.append(a)
            if a[0] == "take" and o:
                carried.add(a[1])
        failed = sorted({a for a in failed if a[1] not in carried and a[2] in EP.HALVES["b123"]})
        if not failed:
            continue
        out.append((task, steps, lay, failed[int(rng.integers(0, len(failed)))]))
    return out


def tester_copies(add: str, gen: str, n: int, seed: int) -> list[tuple[int, list]]:
    if add == "none" or n <= 0:
        return []
    out = []
    for c, (task, steps, lay, q) in enumerate(tester_histories(gen, n, seed)):
        if add == "r13":
            out.append((task, steps + [(q, False)]))
        elif add == "r46":
            out.append((task, EP.mirror_steps(steps + [(q, False)])))
        else:
            rng = np.random.default_rng([5_300_000 + seed, BD._gen_id(gen), c])  # the look's own stream
            know = W.Know()
            for a, o in steps:
                know.update(a, o)
            act = ("look", int(rng.integers(1, W.K + 1)))
            out.append((task, steps + [(act, W.step(lay, know.carried, act, rng))]))
    return out


def n_tester(n: int, dose: int) -> int:
    return n * dose // 10


# ------------------------------------------------------------------------------------------ encoding

def sequences(gen: str, arm: str, n: int, seed: int) -> tuple[list, list]:
    """(play episodes as (task, steps), copies as (task, steps)); copies are supervised on their last reply only."""
    play, add, dose = parse(arm)
    m = matched_sites(gen, n, seed)
    eps = [(t, s) for t, s, _ in m["eps"][play]]
    if add == "none":
        return eps, []
    half = HALF_OF_ADD[add]
    kind = "look" if add == "l13" else "retry"
    cps = play_copies(kind, m["eps"][play], m["chosen"][play, half], seed, gen)
    return eps, cps + tester_copies(add, gen, n_tester(n, dose), seed)


def encode(gen: str, arm: str, n: int, seed: int) -> list[tuple[list[int], list[float]]]:
    eps, cps = sequences(gen, arm, n, seed)
    out = [D.sym_encode(t, s) for t, s in eps]
    for task, steps in cps:
        ids, mask = D.sym_encode(task, steps)
        out.append((ids, [0.0] * (len(mask) - 1) + [1.0]))
    return out
