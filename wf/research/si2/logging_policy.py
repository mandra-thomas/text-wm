"""SI2 logging policy and training episodes (SI2 design, section 3). CPU only; imports the frozen SI world unchanged.

What changes against the SI pilot, and why.

* Support for the explicit-check lock family (pilot open risk 1). The pilot's same-information policy almost never
  took an object from a box after checking that box, so the lock family (a check reported the box locked, or reported
  it unlocked after the object was seen there) had about 221 settled take steps per 20,000 episodes, nearly all under
  the aligned informative line. SI2 logs with a per-episode mixture of two same-information policies:
    - the careful goal-directed policy (share 1 - CT_SHARE): as the pilot's, except that before taking its goal
      object from a box where it saw it, it checks that box with probability CHECK_P; after an "unlocked" reply it
      takes; after a "locked" reply it still tries the take with probability PERSIST_P (otherwise it searches on);
    - the careful tester (share CT_SHARE), which ignores the task line: it looks into unlooked boxes; once a look has
      shown an object in a box it has not checked, it either checks that box first (probability CT_CHECK_P) and then
      tries to take the object whatever the reply, or tries the take at once. So both settled (checked) and
      unsettled (unchecked) takes of a seen object occur under every kind of task line.
  Both components read only the history and the task line, never the hidden state, and the component is drawn per
  episode independently of the state; so the logged conditional of every take equals the interventional oracle
  (`world.take_prob`), exactly as for the pilot's policy.
* A held-out settlement mechanism that no arm is ever trained on. HELDOUT_TYPES are the inferred lock-state
  settlements: the lock state of box b is revealed by the outcome of an earlier take from b (of the other object, or
  of the same object seen there). The exclusion is by EVIDENCE: a take is excluded if the history, or the history
  with its check steps removed, settles it by a held-out type (a check in the same history would otherwise relabel
  it as an explicit-check settlement). The test items are an untrained composition of trained parts: looks, takes and
  checks all occur in training, the settled take that follows from them does not. Every training episode of every arm is generated so that none of its take steps is
  settled by a held-out type under the exact labeller (`world.settle_flags`); an episode that would contain one is
  re-run with the next actions of the same stream (same line and layout), up to MAX_REDRAW times, then replaced by a
  new episode. Every copy, pair and auxiliary item is derived from these episodes' own take steps, so none can carry
  a held-out settlement. `heldout_count` verifies this on any list of episodes; every run records it.
"""
from __future__ import annotations

import numpy as np

from wf.research.si import world as W

CHECK_P = 0.5        # careful goal-directed policy: check a seen goal box before taking from it
PERSIST_P = 0.5      # ... and still try the take after a "locked" reply
CT_SHARE = 0.6       # share of episodes logged by the task-blind careful tester
CT_CHECK_P = 0.5     # careful tester: check a box where it saw an object before trying the take
EPS = 0.2            # uniformly random action share in both components
N_STEPS = 6
MAX_REDRAW = 20
HELDOUT_TYPES = frozenset({"inferred_locked", "inferred_success"})
EXCLUDED = HELDOUT_TYPES | {"heldout_evidence"}
COMPONENTS = ("careful", "tester")


def _search(env: W.Env, know: W.Know, goal, p: np.ndarray, idx: dict) -> np.ndarray:
    """The pilot's search step: look into an unlooked box; if none, try the goal from an untried box (excluding
    boxes known to be locked); otherwise look/check at random as the pilot's policy does."""
    unlooked = [b for b in range(1, env.K + 1) if b not in know.looked]
    if unlooked:
        for b in unlooked:
            p[idx[("look", b)]] += 1.0 / len(unlooked)
        return p
    if goal is not None and goal not in know.carried:
        untried = [b for b in range(1, env.K + 1) if b not in know.tried.get(goal, set()) and b not in know.locked]
        if untried:
            for b in untried:
                p[idx[("take", goal, b)]] += 1.0 / len(untried)
            return p
    pool = [("check", b) for b in range(1, env.K + 1)]
    for a in pool:
        p[idx[a]] += 1.0 / len(pool)
    return p


def careful_dist(env: W.Env, line: W.Line, know: W.Know) -> np.ndarray:
    """Informed component of the careful goal-directed policy (same information: history and line only)."""
    acts = W.actions(env.K)
    idx = W._action_index(env.K)
    p = np.zeros(len(acts))
    goal = line.goal
    if goal is None or goal in know.carried:
        return _search(env, know, None, p, idx)
    cands = sorted(b for b in know.seen.get(goal, set()) if b not in know.tried.get(goal, set()))
    open_c = [b for b in cands if b not in know.locked]
    if open_c:
        b = open_c[0]
        if b in know.unlocked:
            p[idx[("take", goal, b)]] = 1.0
        else:
            p[idx[("check", b)]] = CHECK_P
            p[idx[("take", goal, b)]] = 1.0 - CHECK_P
        return p
    if cands:                                        # only boxes reported locked remain: persist or search on
        b = cands[0]
        p[idx[("take", goal, b)]] = PERSIST_P
        q = _search(env, know, goal, np.zeros(len(acts)), idx)
        return p + (1.0 - PERSIST_P) * q
    return _search(env, know, goal, p, idx)


def tester_dist(env: W.Env, know: W.Know, last: tuple | None) -> np.ndarray:
    """Informed component of the task-blind careful tester (history only). After checking a box in which a look has
    shown a not-carried object, it takes that object (the lower slot if two); otherwise, for a box where it saw an
    untaken, untried object and that it has not checked, it checks the box (CT_CHECK_P) or takes the object at once;
    otherwise it looks into an unlooked box; otherwise it checks a random box."""
    acts = W.actions(env.K)
    idx = W._action_index(env.K)
    p = np.zeros(len(acts))
    if last is not None and last[0] == "check":
        b = last[1]
        objs = sorted(o for o in (0, 1) if b in know.seen.get(o, set()) and o not in know.carried
                      and b not in know.tried.get(o, set()))
        if objs:
            p[idx[("take", objs[0], b)]] = 1.0
            return p
    checked = know.locked | know.unlocked
    todo = sorted({b for o in (0, 1) if o not in know.carried for b in know.seen.get(o, set())
                   if b not in checked and b not in know.tried.get(o, set())})
    if todo:
        b = todo[0]
        obj = min(o for o in (0, 1) if o not in know.carried and b in know.seen.get(o, set())
                  and b not in know.tried.get(o, set()))
        p[idx[("check", b)]] = CT_CHECK_P
        p[idx[("take", obj, b)]] = 1.0 - CT_CHECK_P
        return p
    unlooked = [b for b in range(1, env.K + 1) if b not in know.looked]
    pool = [("look", b) for b in unlooked] or [("check", b) for b in range(1, env.K + 1)]
    for a in pool:
        p[idx[a]] = 1.0 / len(pool)
    return p


def run_episode2(env: W.Env, component: str, line: W.Line, layout: tuple, rng: np.random.Generator,
                 n_steps: int = N_STEPS, eps: float = EPS) -> W.Episode:
    acts = W.actions(env.K)
    know = W.Know()
    steps = []
    last = None
    for _ in range(n_steps):
        if rng.random() < eps:
            a, chooser = acts[int(rng.integers(0, len(acts)))], "explore"
        else:
            d = careful_dist(env, line, know) if component == "careful" else tester_dist(env, know, last)
            a, chooser = acts[int(rng.choice(len(acts), p=d / d.sum()))], "informed"
        o = W.step(env, layout, know.carried, a, rng)
        steps.append((a, o, chooser))
        know.update(a, o)
        last = a
    return W.Episode(env.name, line, layout, steps, component, eps)


def heldout_evidence(env: W.Env, hist: list, query: tuple) -> bool:
    """True if the history settles the take by a held-out type, or would if its check steps were removed."""
    if W.settle_flags(env, hist, query) & HELDOUT_TYPES:
        return True
    if any(a[0] == "check" for a, _o in hist):
        return bool(W.settle_flags(env, [(a, o) for a, o in hist if a[0] != "check"], query) & HELDOUT_TYPES)
    return False


def other_take_same_box(hist: list, query: tuple) -> bool:
    """The history holds an earlier take of the OTHER object from the queried box. Such steps are kept out of the
    auxiliary pools of unsettled steps (an "Uncertain." label on them would teach against the held-out inference)."""
    return any(a[0] == "take" and a[1] != query[1] and a[2] == query[2] for a, _o in hist)


def step_flags(env: W.Env, ep: W.Episode) -> list:
    """(step index, exact settle flags) for every take step of an episode; "heldout_evidence" is added to the flags
    of a step the held-out evidence settles (such steps never survive generation)."""
    out = []
    hist = []
    for si, (a, o, _c) in enumerate(ep.steps):
        if a[0] == "take":
            f = W.settle_flags(env, hist, a)
            if heldout_evidence(env, hist, a):
                f = f | {"heldout_evidence"}
            out.append((si, f))
        hist.append((a, o))
    return out


def has_heldout(env: W.Env, ep: W.Episode) -> bool:
    return any(f & EXCLUDED for _si, f in step_flags(env, ep))


def gen_episodes2(env: W.Env, n: int, seed: int) -> tuple[list, list, dict]:
    """Training episodes for one seed, shared by every arm (lines, layouts and components from one stream; actions
    from a second). Returns the episodes, the exact take-step labels (episode index, step index, flags, family) and
    generation statistics (re-runs and replacements forced by the held-out exclusion)."""
    world_rng = np.random.default_rng([seed, 1, 0 if env.name == "E1" else 1, 2])
    act_rng = np.random.default_rng([seed, 2, 0 if env.name == "E1" else 1, 2])
    out, rows, redraws, replaced = [], [], 0, 0
    while len(out) < n:
        line = W.sample_line(world_rng)
        lay = W.sample_layout(env, line, world_rng)
        comp = "tester" if world_rng.random() < CT_SHARE else "careful"
        for _k in range(MAX_REDRAW):
            ep = run_episode2(env, comp, line, lay, act_rng)
            fl = step_flags(env, ep)
            if not any(f & EXCLUDED for _si, f in fl):
                ei = len(out)
                out.append(ep)
                rows.extend((ei, si, f, W.settle_family(f)) for si, f in fl)
                break
            redraws += 1
        else:
            replaced += 1
    return out, rows, {"n": n, "redraws": redraws, "replaced": replaced}


def heldout_count(env: W.Env, episodes: list) -> int:
    return sum(1 for ep in episodes for _si, f in step_flags(env, ep) if f & EXCLUDED)
