"""Training data of W6c (notes/research/W6c_design.md, section 3).

An arm is "<play>+<add>", play P (privileged) or PR (P's actions replayed in a fresh house), add one of
  none    the play's 20,000 episodes only
  retry   plus, for each failed take in the play episodes (of an object not yet carried), copies of the episode up to
          and including the failed take, and up to each later step of the episode; each followed by the same take
          again and its reply (it fails: the history settles it). Only
          that last reply is supervised. A copy keeps the episode's task line, so retries are taught under the named
          line inside the player's own histories, both right after the failure and some steps later.
  look    the same copies (same prefixes), followed instead by a look into a box drawn uniformly, with the reply the
          episode's house gives. Same number of copies and supervised tokens; no retry, no take.
A copy whose history and final take equal a probe's history and query is never made (set_forbidden), so no probe is
seen in training. Copies are matched between P and PR of a seed: for each task line (naming the taken object, naming
the other, naming none), both use the same number, the smaller of the two counts, sampled at random from their own.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import data as D

ADDS = ("none", "retry", "look")
PLAYS = ("P", "PR")
LINES = ("named", "other", "none")


def play_with_layouts(gen: str, play: str, n: int, seed: int) -> list[tuple[int, list, tuple]]:
    """(task, steps, layout) for P or PR: the same episodes as wf.research.w6.data.trajectories (tested), plus the
    house each episode was played in (PR: the freshly drawn house of the replay)."""
    eps = BD.episodes_for_seed(gen, "P", n, seed)
    if play == "P":
        return [(e.task, [(s.action, s.obs) for s in e.steps], e.layout) for e in eps]
    rep_rng = np.random.default_rng([seed, 6, BD._gen_id(gen)])      # as in B's build_sequences ("replay")
    out = []
    for e in eps:
        lay = W.sample_layout(gen, e.task, rep_rng)
        carried: set = set()
        new = []
        for s in e.steps:
            o = W.step(lay, carried, s.action, rep_rng)
            if s.action[0] == "take" and o:
                carried.add(s.action[1])
            new.append((s.action, o))
        out.append((e.task, new, lay))
    return out


def line_of(task: int, a: tuple) -> str:
    return "named" if task == a[1] else ("other" if task < 2 else "none")


FORBIDDEN: set = set()


def key(steps: list, q: tuple) -> tuple:
    return (tuple((tuple(a), tuple(sorted(o)) if a[0] == "look" else bool(o)) for a, o in steps), tuple(q))


def set_forbidden(probes_path: str) -> int:
    """No copy may equal a probe (history and query): called before any copy is made."""
    import json
    FORBIDDEN.clear()
    for line in open(probes_path):
        r = json.loads(line)
        FORBIDDEN.add(key([(tuple(a), o) for a, o in r["hist"]], r["query"]))
    return len(FORBIDDEN)


def failed_takes(eps) -> dict[str, list[tuple[int, int]]]:
    """{line: [(episode index, step index), ...]} for every failed take of an object not yet carried (a failed retake
    of a carried object is a different kind of settled failure)."""
    out = {ln: [] for ln in LINES}
    for k, (task, steps, _lay) in enumerate(eps):
        carried: set = set()
        for i, (a, o) in enumerate(steps):
            if a[0] == "take" and not o and a[1] not in carried:
                out[line_of(task, a)].append((k, i))
            if a[0] == "take" and o:
                carried.add(a[1])
    return out


def copy_sites(eps, seed: int, gen: str) -> dict[str, list[tuple[int, int, int]]]:
    """{line: [(episode, failed step i, last prefix step j), ...]} for every j from i to the end of the episode while the
    object is not carried; a site whose copy would equal a probe is dropped."""
    out = {ln: [] for ln in LINES}
    for ln, sites in failed_takes(eps).items():
        for k, i in sites:
            steps = eps[k][1]
            obj = steps[i][0][1]
            for j in range(i, len(steps)):
                if j > i and steps[j][0][0] == "take" and steps[j][0][1] == obj and steps[j][1]:
                    break                              # the object is now carried: a repeat would not be a retry
                if key(steps[: j + 1], steps[i][0]) not in FORBIDDEN:
                    out[ln].append((k, i, j))
    return out


def matched_sites(gen: str, n: int, seed: int) -> dict:
    """The copies made, per play: per line, the smaller of P's and PR's counts, sampled at random."""
    eps = {p: play_with_layouts(gen, p, n, seed) for p in PLAYS}
    sites = {p: copy_sites(eps[p], seed, gen) for p in PLAYS}
    rng = np.random.default_rng([3_000_000 + seed, BD._gen_id(gen)])
    chosen = {p: [] for p in PLAYS}
    for ln in LINES:
        m = min(len(sites[p][ln]) for p in PLAYS)
        for p in PLAYS:
            idx = rng.choice(len(sites[p][ln]), size=m, replace=False)
            chosen[p] += [sites[p][ln][j] for j in sorted(idx)]
    return {"eps": eps, "chosen": chosen, "counts": {ln: min(len(sites[p][ln]) for p in PLAYS) for ln in LINES}}


def copies(add: str, eps, chosen, seed: int, gen: str) -> list[tuple[int, list]]:
    """(task, steps) of every copy; the copy's last step is the only one supervised (see encode)."""
    if add == "none":
        return []
    rng = np.random.default_rng([3_100_000 + seed, BD._gen_id(gen)])
    out = []
    for k, i, j in chosen:
        task, steps, lay = eps[k]
        prefix = steps[: j + 1]
        if add == "retry":
            last = (steps[i][0], False)
        else:
            know = W.Know()
            for a, o in prefix:
                know.update(a, o)
            act = ("look", int(rng.integers(1, W.K + 1)))
            last = (act, W.step(lay, know.carried, act, rng))
        out.append((task, prefix + [last]))
    return out


def encode(gen: str, arm: str, n: int, seed: int) -> list[tuple[list[int], list[float]]]:
    """Token ids and loss masks: the play episodes as W6 encodes them, then the copies, supervised on their last reply
    only."""
    play, add = arm.split("+")
    m = matched_sites(gen, n, seed)
    out = [D.sym_encode(t, s) for t, s, _ in m["eps"][play]]
    for task, steps in copies(add, m["eps"][play], m["chosen"][play], seed, gen):
        ids, mask = D.sym_encode(task, steps)
        out.append((ids, [0.0] * (len(mask) - 1) + [1.0]))
    return out
