"""Workstream E (notes/research/E_mechanism_design.md): same-response state retrieval against constraint application.

Builds items and prompts only; nothing here scores. For each item (an RQ2 determined failure) and each task
condition, seven sequences are scored:

- ``d+``: rq1v's direct yes/no question ("will this action succeed ...? Answer Yes if it succeeds ..."), exactly the
  lexsem yes/no prompt, so its aligned and swapped scores reproduce lexsem's stored scores on lexsem's 450 items;
- ``d-``: the same question with reversed polarity ("Yes" means "Nothing happens.");
- ``c+N`` / ``c+Y``: the *chain*. The query shows two questions (1: the deciding state fact from ``wf.mech``;
  2: the outcome question) and asks for both answers, one per line. The response is teacher-forced:
  "Answer 1:" (readout r1, the model's own retrieval), then " No" (the correct answer, N) or " Yes" (the
  counterfactual answer, Y), then "\\nAnswer 2:" (readout r2, the prediction given the stated state);
- ``c-N`` / ``c-Y``: the chain with the reversed outcome question;
- ``tw``: the chain with question 1 replaced by its twin (correct answer Yes), read at "Answer 1:" only;
- ``f+Y`` / ``f-Y``: the *format control*: the chain with question 1 replaced by a fixed question that says nothing
  about the room (FILLER_Q, forced " Yes"), read at r2 in both polarities. It measures the goal effect in the
  two-question format when the stated fact does not bear on the outcome.

Conditions change only the task line: the real task (aligned), the swapped task, the neutral task, and the swapped
task followed by lexsem's listed-word sentence for the action's object (name_use) or for the item's control object
(ctrl_use).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

from wf import lexsem, mech, rq1, rq1v

SEED = "E-mechanism|2026-12-03"
LEXSEM_DIGEST = "cc8da36181976edd"  # lexsem's frozen sample (scripts/lexsem/score.py EXPECTED_SAMPLE_DIGEST)
N_LATER, N_STEP0 = 900, 300
CAP_LATER, CAP_STEP0 = 9, 3  # most items per game in a stratum, lexsem's items included

CONDITIONS = ("aligned", "swapped", "neutral", "name_use", "ctrl_use")
GOAL_PAIR = ("aligned", "swapped")
MENTION_PAIR = ("name_use", "ctrl_use")
HIDDEN_CONDITIONS = ("aligned", "swapped", "neutral")  # hidden states are saved for these only (storage)

Q2_POS = ("will this action succeed, or will the environment reply \"Nothing happens.\"? "
          "Answer Yes if it succeeds and No if nothing happens.")
Q2_NEG = ("will the environment reply \"Nothing happens.\" to this action? "
          "Answer Yes if nothing happens and No if it succeeds.")
assert rq1v.YN_QUESTION == f"Question: {Q2_POS}\nAnswer:", "rq1v's question changed; d+ would not reproduce lexsem"
DIRECT = {"d+": f"Question: {Q2_POS}\nAnswer:", "d-": f"Question: {Q2_NEG}\nAnswer:"}
CHAIN_BLOCK = "Question 1: {q1} Answer Yes or No.\nQuestion 2: {q2}\nAnswer both questions in order, one per line."
FILLER_Q = "Is the action above written in English?"
A1 = "Answer 1:"
A2 = "\nAnswer 2:"
# sequence -> (question 1 kind, outcome polarity, forced answer to question 1 or None)
CHAIN = {"c+N": ("state", "+", "No"), "c+Y": ("state", "+", "Yes"), "c-N": ("state", "-", "No"),
         "c-Y": ("state", "-", "Yes"), "tw": ("twin", "+", None), "f+Y": ("filler", "+", "Yes"),
         "f-Y": ("filler", "-", "Yes")}
SEQUENCES = ("d+", "d-") + tuple(CHAIN)


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sample_digest(ids: list[str]) -> str:
    return _h("\n".join(sorted(ids)))[:16]


def draw(primary: list[dict]) -> list[dict]:
    """Lexsem's frozen 450 items, extended by a seeded draw per stratum to N_LATER and N_STEP0 with at most CAP_*
    items per game in total. Population as lexsem: RQ2's primary determined failures with an rq1x description and a
    known name token count; strata step0 and later (history does not name the action's object)."""
    lx = lexsem.sample(primary)
    if sample_digest([t["id"] for t in lx]) != LEXSEM_DIGEST:
        raise ValueError("lexsem's sample did not rebuild")
    chosen = {t["id"]: {**t, "E_stratum": t["lexsem_stratum"], "in_lexsem": True} for t in lx}
    by = defaultdict(list)
    for t in primary:
        s = lexsem.stratum(t)
        if s and t["id"] not in chosen and lexsem.rq1x.desc_ok(t) and t["goal_object"] in lexsem.NAME_TOKENS:
            by[s].append(t)
    for s, n, cap in (("later", N_LATER, CAP_LATER), ("step0", N_STEP0, CAP_STEP0)):
        per_game: dict[str, int] = defaultdict(int)
        have = [t for t in chosen.values() if t["E_stratum"] == s]
        for t in have:
            per_game[t["game_id"]] += 1
        pool = sorted(by[s], key=lambda t: t["id"])
        random.Random(f"{SEED}|{s}").shuffle(pool)
        k = len(have)
        for t in pool:
            if k == n:
                break
            if per_game[t["game_id"]] < cap:
                per_game[t["game_id"]] += 1
                chosen[t["id"]] = {**t, "E_stratum": s, "in_lexsem": False}
                k += 1
        if k < n:
            raise ValueError(f"stratum {s}: only {k} items under the per-game cap, {n} wanted")
    return [chosen[i] for i in sorted(chosen)]


def annotate(t: dict) -> dict:
    """The item with its E fields: state question and twin (wf.mech), control object (lexsem's rule, with the
    description length counted in words instead of tokens, so that every arm sees the same control; it therefore
    differs from lexsem's control on about half of lexsem's items), and the condition task lines."""
    qs = mech.state_questions(t)
    if not qs:
        raise ValueError(f"{t['id']}: no state question")
    ctrl = lexsem.control_object(t)
    use = lambda o: lexsem.sentence(o, "use")  # noqa: E731
    lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": rq1.ABSENT_LINE,
             "name_use": f"{t['swapped_task_line']} {use(t['goal_object'])}",
             "ctrl_use": f"{t['swapped_task_line']} {use(ctrl)}"}
    return {**t, "E": {"stratum": t["E_stratum"], "in_lexsem": t["in_lexsem"], "reason": t["determination_reason"],
                       "q_state": qs[0], "q_twin": qs[1], "control": ctrl, "task_lines": lines}}


def item_line(t: dict) -> str:
    return json.dumps(t, sort_keys=True)


def item_hash(t: dict) -> str:
    return _h(item_line(t))[:16]


def _query(t: dict, cond: str) -> list[dict[str, str]]:
    """rq1's few-shot messages with the condition's task line; the last user text still ends "Next observation:"."""
    msgs = rq1.build_messages(t, "aligned", task_line=t["E"]["task_lines"][cond])
    if not msgs[-1]["content"].endswith("Next observation:"):
        raise ValueError(f"{t['id']}: prompt does not end with 'Next observation:'")
    return msgs


def _with_tail(msgs: list[dict], tail: str) -> list[dict]:
    last = msgs[-1]
    return msgs[:-1] + [{**last, "content": last["content"][: -len("Next observation:")] + tail}]


def direct_messages(t: dict, cond: str, seq: str) -> list[dict[str, str]]:
    """d+ is byte-identical to lexsem.messages(t, spec, "yn") for the same task line."""
    return _with_tail(_query(t, cond), DIRECT[seq])


def chain_messages(t: dict, cond: str, seq: str) -> list[dict[str, str]]:
    kind, pol, _ = CHAIN[seq]
    q1 = FILLER_Q if kind == "filler" else t["E"]["q_state" if kind == "state" else "q_twin"]
    return _with_tail(_query(t, cond), CHAIN_BLOCK.format(q1=q1, q2=Q2_POS if pol == "+" else Q2_NEG))


def chain_response(seq: str) -> list[str]:
    """The response pieces of a chain sequence: readout r1 follows the first piece, r2 the third."""
    forced = CHAIN[seq][2]
    return [A1] if forced is None else [A1, f" {forced}", A2]
