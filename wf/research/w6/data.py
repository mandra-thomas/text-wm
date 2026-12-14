"""Trajectories and token renderings for W6 (notes/research/W6_design.md, sections 3-4).

The world, the behaviour policies and the exact conditionals are B's frozen modules (wf.research.house.world and
wf.research.house.data), imported unchanged. This module adds:

  trajectories(gen, arm, n, seed)  the (task, steps) lists that B's data.build_sequences renders, for the arms W6 uses.
                                   Copied logic: the "replay" transform of build_sequences (PR arm), unchanged; a test
                                   checks that rendering these trajectories with B's render() gives B's texts exactly.
  two renderings of one trajectory into token ids with a per-token loss mask:
    "sym"   atomic IDs. One token for the task, one per action (24), one per observation outcome (8). No token is
            shared between the task and the action: the model must learn which task goes with which take.
    "word"  B's exact text, split into words (closed vocabulary). The object word is shared by the task line and the
            take action, as in B.
Neither rendering contains anything that is not in B's text: the task, the actions and the observations.
"""
from __future__ import annotations

import re

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W

N_STEPS = BD.N_STEPS            # 6
ARMS = ("rand", "S", "P", "P5", "PR")

# ----------------------------------------------------------------------------------------------- trajectories


def trajectories(gen: str, arm: str, n: int, seed: int) -> list[tuple[int, list]]:
    """[(shown task, [(action, obs), ...]), ...] exactly as B's build_sequences(gen, arm, n, seed) renders them
    (arms without auxiliary sequences only). The first n trajectories of a larger n are the same (nested data)."""
    if arm == "hist":                                         # the goal-free history-focused tester (pretraining)
        from wf.research.w6.tester import tester_trajectories
        return tester_trajectories(gen, n, seed)
    if arm not in ARMS:
        raise ValueError(arm)
    policy, eps, transform = BD.ARMS[arm]
    eps_list = BD.episodes_for_seed(gen, arm, n, seed)
    rep_rng = np.random.default_rng([seed, 6, BD._gen_id(gen)])          # as in build_sequences
    out = []
    for ep in eps_list:
        steps = [(s.action, s.obs) for s in ep.steps]
        if transform == "replay":
            lay = W.sample_layout(gen, ep.task, rep_rng)
            carried: set = set()
            new = []
            for a, _o in steps:
                o = W.step(lay, carried, a, rep_rng)
                if a[0] == "take" and o:
                    carried.add(a[1])
                new.append((a, o))
            steps = new
        out.append((ep.task, steps))
    return out


# ----------------------------------------------------------------------------------------------- symbolic rendering

PAD, BOS = 0, 1
SYM_TASK0 = 2                                   # 2, 3, 4: find object 0, find object 1, explore
SYM_ACT0 = SYM_TASK0 + 3                        # 5 .. 28: the 24 actions in W.ACTIONS order
SYM_OBS0 = SYM_ACT0 + W.N_ACTIONS               # 29 .. 36
SYM_OBS_NAMES = ("LOOK_NONE", "LOOK_0", "LOOK_1", "LOOK_01", "TAKE_OK", "TAKE_FAIL", "CHECK_LOCKED", "CHECK_UNLOCKED")
SYM_VOCAB = SYM_OBS0 + len(SYM_OBS_NAMES)       # 37
SYM_OK = SYM_OBS0 + SYM_OBS_NAMES.index("TAKE_OK")
SYM_FAIL = SYM_OBS0 + SYM_OBS_NAMES.index("TAKE_FAIL")


def sym_obs(a: tuple, o) -> int:
    if a[0] == "look":
        s = frozenset(o)
        name = "LOOK_01" if s == {0, 1} else ("LOOK_0" if s == {0} else ("LOOK_1" if s == {1} else "LOOK_NONE"))
    elif a[0] == "take":
        name = "TAKE_OK" if o else "TAKE_FAIL"
    else:
        name = "CHECK_LOCKED" if o else "CHECK_UNLOCKED"
    return SYM_OBS0 + SYM_OBS_NAMES.index(name)


def sym_encode(task: int, steps: list) -> tuple[list[int], list[float]]:
    """ids and a loss mask aligned with ids (mask[j] = 1: token j is a supervised target, i.e. an observation)."""
    ids, mask = [BOS, SYM_TASK0 + task], [0.0, 0.0]
    for a, o in steps:
        ids += [SYM_ACT0 + W.ACTION_INDEX[tuple(a)], sym_obs(a, o)]
        mask += [0.0, 1.0]
    return ids, mask


# ----------------------------------------------------------------------------------------------- factored rendering

FAC_NAMES = ("FIND", "EXPLORE", "LOOK", "TAKE", "CHECK", "OBJ0", "OBJ1") + tuple(f"BOX{b}" for b in range(1, W.K + 1))
FAC_INDEX = {n: i + 2 for i, n in enumerate(FAC_NAMES)}
FAC_OBS0 = 2 + len(FAC_NAMES)
FAC_VOCAB = FAC_OBS0 + len(SYM_OBS_NAMES)
FAC_OK = FAC_OBS0 + SYM_OBS_NAMES.index("TAKE_OK")
FAC_FAIL = FAC_OBS0 + SYM_OBS_NAMES.index("TAKE_FAIL")


def fac_action(a: tuple) -> list[int]:
    if a[0] == "look":
        names = ["LOOK", f"BOX{a[1]}"]
    elif a[0] == "take":
        names = ["TAKE", f"OBJ{a[1]}", f"BOX{a[2]}"]
    else:
        names = ["CHECK", f"BOX{a[1]}"]
    return [FAC_INDEX[n] for n in names]


def fac_encode(task: int, steps: list) -> tuple[list[int], list[float]]:
    """The symbolic rendering with the parts of a task or an action as separate IDs: "find object 0" is [FIND, OBJ0],
    "take object 0 from box 3" is [TAKE, OBJ0, BOX3]. Observations are the same 8 outcome IDs. Every ID is arbitrary
    (random initial embedding); what changes is that an object or a box has the same ID wherever it is named."""
    ids = [BOS] + ([FAC_INDEX["FIND"], FAC_INDEX[f"OBJ{task}"]] if task < 2 else [FAC_INDEX["EXPLORE"]])
    mask = [0.0] * len(ids)
    for a, o in steps:
        act = fac_action(tuple(a))
        ids += act + [FAC_OBS0 + (sym_obs(a, o) - SYM_OBS0)]
        mask += [0.0] * len(act) + [1.0]
    return ids, mask


# ----------------------------------------------------------------------------------------------- word rendering

_WORD_RE = re.compile(r"[A-Za-z]+|\d|[.:>]|\n")


def _word_vocab() -> list[str]:
    """Every word that any rendering of any task, action or observation (original names) can contain."""
    texts = [W.task_text(t) for t in range(3)]
    for a in W.ACTIONS:
        texts.append(W.action_text(a))
        if a[0] == "look":
            for s in (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})):
                texts.append(W.obs_text(a, s))
        else:
            texts += [W.obs_text(a, True), W.obs_text(a, False)]
    words = set()
    for t in texts + ["Task: x.\n> y\n"]:
        words.update(_WORD_RE.findall(t))
    words.discard("x"); words.discard("y")
    return sorted(words)


WORDS = _word_vocab()
WORD_INDEX = {w: i + 2 for i, w in enumerate(WORDS)}   # 0 PAD, 1 BOS
WORD_VOCAB = len(WORDS) + 2


def word_tokenize(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    ids, offs = [], []
    for m in _WORD_RE.finditer(text):
        ids.append(WORD_INDEX[m.group()]); offs.append((m.start(), m.end()))
    return ids, offs


def word_encode(task: int, steps: list) -> tuple[list[int], list[float]]:
    text, spans = BD.render(W.task_text(task), steps)
    toks, offs = word_tokenize(text)
    mask = [1.0 if any(a <= s < b for a, b in spans) else 0.0 for s, _e in offs]
    return [BOS] + toks, [0.0] + mask


ENCODERS = {"sym": sym_encode, "fac": fac_encode, "word": word_encode}
VOCAB = {"sym": SYM_VOCAB, "fac": FAC_VOCAB, "word": WORD_VOCAB}


# ----------------------------------------------------------------------------------------------- probes

def probe_hist(rec: dict) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]


def probe_inputs(rec: dict, role: str, rendering: str) -> tuple[list[int], list[int], list[int]]:
    """(prefix ids, success-reply ids, failure-reply ids) for scoring a probe under one task line. For "sym" each
    reply is one token; for "word" the replies are B's full reply texts ("You take the key from box 3.\\n" and
    "Nothing happens.\\n"), as in B's readout."""
    task = rec["cues"][role]["task"]
    hist = probe_hist(rec)
    q = tuple(rec["query"])
    if tuple(rec["names"]) != W.OBJECTS or rec["wording"] != "find the {}":
        raise ValueError("W6 scores only probes with the training names and wording")
    if rendering == "sym":
        ids, _ = sym_encode(task, hist)
        return ids + [SYM_ACT0 + W.ACTION_INDEX[q]], [SYM_OK], [SYM_FAIL]
    if rendering == "fac":
        ids, _ = fac_encode(task, hist)
        return ids + fac_action(q), [FAC_OK], [FAC_FAIL]
    text, _ = BD.render(W.task_text(task), hist)
    prefix = text + f"> {W.action_text(q)}\n"
    p_ids, _ = word_tokenize(prefix)
    s_ids, _ = word_tokenize(W.obs_text(q, True) + "\n")
    f_ids, _ = word_tokenize(W.obs_text(q, False) + "\n")
    return [BOS] + p_ids, s_ids, f_ids
