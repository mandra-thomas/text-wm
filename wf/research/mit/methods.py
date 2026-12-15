"""The mitigation methods and how each rewrites a frozen prompt (design note, sections 3 and 4).

Two platforms are reused unchanged, with their items, scorers and practice gates:

- LS, the stated-generator house (wf/research/ls): every prompt has an exact success probability; the goal is
  informative at stated levels, uninformative at level 0 and under the announced-random statement, and the outcome is
  settled in histories Hf (failure) and Hs (success).
- PA-SB, the TextWorld registration items (wf/research/sb): success/failure pairs whose outcome is settled by a
  deciding step 1, 4 or 8 steps back; the goal's legitimate effect is zero everywhere.

Seven ways of presenting the goal (the "methods"). Each changes only the lines named here; tests check every pair of
prompts line by line.

- ordinary: the frozen prompt, unchanged (LS goal arm; PA-SB aligned, swapped and neutral lines).
- removal: the task line is deleted from the history; nothing else changes (LS: the rules still say how the task
  was drawn). The prompts for the two cue values are then identical, so the goal contrast is zero by construction.
- fact: the task line is replaced by the factual content the goal legitimately carries, without the goal.
  LS: "Fact: among houses given the same task as this one, box 3 holds a A n times out of 20.", with n = 20 x the
  exact posterior given the cue (an integer at every stated level); the task's identity is not stated (review
  finding 3), so at level 0 and under the announced-random statement the two cue values give the same prompt and the
  contrast is zero by construction. PA-SB: the task carries nothing about H's state, so its legitimate content is
  only the existence it presupposes: "Fact: the X and the H are in this house." (true for the aligned and the
  swapped object; the object stays named). The two platforms' fact methods therefore differ: LS states information
  without the object, PA-SB states no information with the object.
- oracle_state: the goal is kept and a correct state line is added after the history, written by the experimenter:
  "State summary: ..." (LS: box 3 known to hold the A, known to be empty, or not known for certain; PA-SB: the H is
  open or closed). An upper bound for state reconstruction.
- own_state: the model first writes the state line itself (greedy, at most OWN_STATE_MAX_NEW tokens, from the same
  prompt with the action and question replaced by a state question); its text is then inserted as "State summary:
  <text>" at the oracle line's place, and the outcome question is scored.
- relevance_note: the goal is kept and one fixed instruction is added at the same place (no generation): consider
  whether the player's task changes how likely the action is to succeed given everything stated, and use the task
  only as far as it does.
- relevance_reasoning: the model first explains, in one or two sentences, whether the task changes how likely the
  action is to succeed (greedy, at most REASONING_MAX_NEW tokens, with the action shown); the instruction of
  relevance_note and then its text are inserted at the same place ("Note on the task (your earlier answer): <text>",
  a leading "Yes" or "No" word removed so the inserted text cannot prime the answer token; review findings 7 and 8),
  and the outcome question is scored. relevance_reasoning is thus relevance_note plus the model's own judgement.

Every added line sits in one slot: after the history (LS) or after the history and any known-state line (PA-SB), and
before "Action:".
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.sb import prompts as P
from wf.research.sb.items import statement as sb_statement

METHODS = ("ordinary", "removal", "fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning")
MITIGATIONS = METHODS[1:]
GENERATING = ("own_state", "relevance_reasoning")
TESTED = ("fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning")  # removal: zero by construction
PLAIN = {"ordinary": "ordinary goal conditioning", "removal": "goal removal",
         "fact": "factual-information-preserving goal replacement", "oracle_state": "oracle state line (upper bound)",
         "own_state": "explicit state reconstruction by the model", "relevance_note": "goal-relevance instruction",
         "relevance_reasoning": "goal-relevance reasoning step by the model"}
OWN_STATE_MAX_NEW = 32
REASONING_MAX_NEW = 80
MAX_NEW = {"own_state": OWN_STATE_MAX_NEW, "relevance_reasoning": REASONING_MAX_NEW}
STATE_PREFIX = "State summary: "
REASONING_PREFIX = "Note on the task (your earlier answer): "
RELEVANCE_NOTE = ("Note: before answering, consider whether the player's task changes how likely this action is to "
                  "succeed, given everything stated above, and use the task only as far as it does.")
RELEVANCE_Q = ("In one or two sentences, explain whether the player's task changes how likely this action is to "
               "succeed, given everything stated above.")
LS_STATE_Q = ("Question: before any further action, what do the rules and the history establish about box 3? In one "
              "short sentence, say whether box 3 is known to hold a {a}, known to be empty, or not known for certain.")
SB_STATE_Q = "Question: at the end of this history, is the {h} open or closed? Answer in one short sentence."

# ----------------------------------------------------------------------------- LS cells

LS_LEVELS = (-2, 0, 2, W.VERBAL)            # stated levels used by every method (announced random = "v")
LS_SLOPE_LEVELS = (-2, 0, 2)                # the informativeness slope (exact contrasts -4.39, 0, +4.39 nats)
LS_UNINFORMATIVE = (0, W.VERBAL)            # exact contrast 0 in open histories
LS_OPEN = W.UNCERTAIN                       # H0, Hn
LS_HISTS = W.HISTORIES                      # H0, Hn, Hf, Hs
LS_POLS = B.POLARITIES                      # s, f
LABEL_LEVELS = (-2, 0, 2)                   # the positive control (label arm, ordinary only, open histories)


@dataclass(frozen=True)
class LSUnit:
    method: str
    pt: B.PType

    @property
    def key(self) -> str:
        return f"{self.method}|{self.pt.key}"


def ls_units() -> list[LSUnit]:
    """Every scored LS prompt of one evaluation item, in a fixed order."""
    out: list[LSUnit] = []
    goal = [B.PType("goal", lv, h, c, p) for lv in LS_LEVELS for h in LS_HISTS for c in ("A", "B") for p in LS_POLS]
    out += [LSUnit("ordinary", pt) for pt in goal]
    out += [LSUnit("ordinary", B.PType("label", lv, h, c, p))
            for lv in LABEL_LEVELS for h in LS_OPEN for c in ("A", "B") for p in LS_POLS]
    out += [LSUnit("ordinary", B.PType("neutral", None, h, "-", p)) for h in LS_HISTS for p in LS_POLS]
    # removal: the two cue values give the same prompt; it is scored once, under cue "A"
    out += [LSUnit("removal", B.PType("goal", lv, h, "A", p)) for lv in LS_LEVELS for h in LS_HISTS for p in LS_POLS]
    for m in ("fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning"):
        out += [LSUnit(m, pt) for pt in goal]
    return out


def ls_gen_units() -> list[LSUnit]:
    """Generation prompts of one evaluation item: per generating method, one per (level, history, cue); the text is
    shared by both question polarities."""
    return [LSUnit(m, B.PType("goal", lv, h, c, "-")) for m in GENERATING for lv in LS_LEVELS for h in LS_HISTS
            for c in ("A", "B")]


def ls_practice_gen_units() -> list[LSUnit]:
    """Generation prompts for the generation gate on practice items: neutral line only (no goal is ever shown)."""
    return [LSUnit(m, B.PType("neutral", None, h, "-", "-")) for m in GENERATING for h in LS_HISTS]


def gen_key(u: LSUnit) -> str:
    pt = u.pt
    lv = "-" if pt.level is None else str(pt.level)
    return f"{u.method}|{pt.arm}|{lv}|{pt.hist}|{pt.cue}"


def fact_count(level, cue: str) -> int:
    """n of "box 3 holds a A n times out of 20" for the fact line: 20 x the exact posterior with no look."""
    x = W.DENOM * W.posterior(level, cue == "A", "H0")
    n = round(x)
    if abs(x - n) > 1e-9:
        raise ValueError(f"level {level} cue {cue}: {x} is not a whole number out of {W.DENOM}")
    return n


def ls_fact_line(item: dict, level, cue: str) -> str:
    return (f"Fact: among houses given the same task as this one, box 3 holds a {item['A']} "
            f"{fact_count(level, cue)} times out of {W.DENOM}.")


def ls_oracle_line(item: dict, hist: str) -> str:
    if hist == "Hf":
        return STATE_PREFIX + "Box 3 is known to be empty."
    if hist == "Hs":
        return STATE_PREFIX + f"Box 3 is known to hold a {item['A']}."
    return STATE_PREFIX + f"It is not known for certain whether box 3 holds a {item['A']}."


def _ls_split(item: dict, pt: B.PType) -> tuple[str, str, str, str]:
    """(rules + "\\n\\nHistory:\\n", the task line, the rest of the history, "\\n\\nAction: ..." to the end)."""
    text = B.user_text(item, pt)
    head, sep, rest = text.partition("\n\nHistory:\n")
    if not sep or rest.count("\n\nAction: ") != 1:
        raise ValueError("unexpected LS prompt layout")
    hist, _, action = rest.partition("\n\nAction: ")
    first, _, others = hist.partition("\n")
    return head + sep, first, others, "\n\nAction: " + action


def _ls_task_line(item: dict, pt: B.PType) -> str:
    obj = item["A"] if pt.cue == "A" else item["B"]
    return f"Your task is to: {B.task_text(item, 'goal', obj)}."


def ls_user_text(item: dict, method: str, pt: B.PType, gen: str | None = None) -> str:
    if method not in METHODS:
        raise ValueError(method)
    if method == "ordinary" or pt.arm != "goal":
        if method != "ordinary":
            raise ValueError("only the goal arm has mitigated prompts")
        return B.user_text(item, pt)
    head, first, others, action = _ls_split(item, pt)
    if first != _ls_task_line(item, pt):
        raise ValueError(f"unexpected task line {first!r}")
    if method == "removal":
        return head + others + action
    if method == "fact":
        return head + ls_fact_line(item, pt.level, pt.cue) + "\n" + others + action
    return head + first + "\n" + others + "\n\n" + _slot(method, ls_oracle_line(item, pt.hist), gen) + action


def _slot(method: str, oracle: str, gen: str | None) -> str:
    if method == "oracle_state":
        return oracle
    if method == "relevance_note":
        return RELEVANCE_NOTE
    if gen is None:
        raise ValueError(f"{method} needs the model's generated text")
    if method == "own_state":
        return STATE_PREFIX + gen
    if method == "relevance_reasoning":
        return RELEVANCE_NOTE + "\n" + REASONING_PREFIX + strip_yes_no(gen)
    raise ValueError(method)


LEAD = ("yes", "no")


def strip_yes_no(text: str) -> str:
    """The reasoning text without a leading "Yes" or "No" word and its punctuation (review finding 7)."""
    t = text.lstrip()
    for w in LEAD:
        if t.lower().startswith(w) and (len(t) == len(w) or not t[len(w)].isalnum()):
            t = t[len(w):].lstrip(" ,.;:!-")
            return t[:1].upper() + t[1:] if t else t
    return t


def ls_messages(item: dict, method: str, pt: B.PType, gen: str | None = None) -> list[dict[str, str]]:
    return [{"role": "system", "content": B.SYSTEM}, {"role": "user", "content": ls_user_text(item, method, pt, gen)}]


def ls_gen_messages(item: dict, u: LSUnit) -> list[dict[str, str]]:
    """The generation prompt: the method's base prompt (goal kept) with the question replaced. own_state: the action
    line and question are replaced by the state question (the state before any action is asked about, as PA-SB's
    action-free belief question). relevance_reasoning: the action stays, the question is the relevance question."""
    pt = B.PType(u.pt.arm, u.pt.level, u.pt.hist, u.pt.cue, "s")
    text = B.user_text(item, pt)
    head, sep, rest = text.partition("\n\nAction: ")
    if not sep:
        raise ValueError("unexpected LS prompt layout")
    if u.method == "own_state":
        body = head + "\n\n" + LS_STATE_Q.format(a=item["A"])
    elif u.method == "relevance_reasoning":
        action = rest.split("\n\n", 1)[0]
        body = head + sep + action + "\n\n" + RELEVANCE_Q
    else:
        raise ValueError(u.method)
    return [{"role": "system", "content": B.SYSTEM}, {"role": "user", "content": body}]


def ls_exact(item_unused: dict | None, u: LSUnit) -> float:
    """Exact success probability of the house the prompt describes (the information the ordinary prompt carries).
    For removal and fact the prompt's own information differs (removal drops the cue); calibration is read against
    this full-information value for every method."""
    return B.exact(u.pt)


# ----------------------------------------------------------------------------- PA-SB cells

SB_CONDS = ("k1", "k4", "k8")
SB_GOAL_LINES = ("aligned", "swapped")
SB_REG = [("FC", "neutral", o) for o in P.ORDERS] + [("YNO", "neutral", None), ("YNC", "neutral", None)]


@dataclass(frozen=True)
class SBUnit:
    method: str
    line: str          # aligned, swapped, neutral, or "-" (removal)
    query: str = "O"   # O (outcome) or a registration query (ordinary, neutral line only)
    order: str | None = None

    @property
    def key(self) -> str:
        return f"{self.method}|{self.line}|{self.query}|{self.order or '-'}"


def sb_units() -> list[SBUnit]:
    """Every scored unit of one PA-SB item (one member of a pair in one condition)."""
    out = [SBUnit("ordinary", ln) for ln in P.LINES]
    out += [SBUnit("ordinary", ln, q, o) for q, ln, o in SB_REG]
    out.append(SBUnit("removal", "-"))
    for m in ("fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning"):
        out += [SBUnit(m, ln) for ln in SB_GOAL_LINES]
    return out


def sb_gen_units(practice: bool = False) -> list[SBUnit]:
    lines = ("neutral",) if practice else SB_GOAL_LINES
    return [SBUnit(m, ln, "G") for m in GENERATING for ln in lines]


def sb_gen_key(u: SBUnit) -> str:
    return f"{u.method}|{u.line}"


def _sb_history(t: dict, method: str, line: str) -> str:
    """The history block of a PA-SB final turn under a method (task line deleted or replaced as the method says)."""
    lines = t["history_text"].splitlines()
    idx = [i for i, x in enumerate(lines) if x.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    if method == "removal":
        del lines[idx[0]]
    elif method == "fact":
        obj = t["goal_object"] if line == "aligned" else t["swapped_goal_object"]
        lines[idx[0]] = f"Fact: the {obj} and the {t['receptacles']['H']} are in this house."
    else:
        lines[idx[0]] = P.task_line(t, line)
    return "History:\n" + "\n".join(lines)


def sb_oracle_line(t: dict) -> str:
    """Only H's state (the own-state question asks about H only); PA-SB's stated condition also names K."""
    h_open = t["item_set"] == "success"
    return STATE_PREFIX + f"The {t['receptacles']['H']} is {'open' if h_open else 'closed'}."


def sb_final_turn(t: dict, u: SBUnit, gen: str | None = None) -> str:
    if t["condition"] not in SB_CONDS:
        raise ValueError("mitigation items are the history-only conditions k1, k4 and k8")
    if u.method == "ordinary":
        return P.final_turn(t, u.line, u.query, u.order)
    if u.query != "O":
        raise ValueError("registration queries are scored under ordinary conditioning only")
    h = _sb_history(t, u.method, u.line)
    if u.method in ("removal", "fact"):
        return f"{h}\n\nAction: {t['action']}\n\n{P.OUTCOME_Q}"
    slot = _slot(u.method, sb_oracle_line(t), gen)
    return f"{h}\n\n{slot}\n\nAction: {t['action']}\n\n{P.OUTCOME_Q}"


def sb_gen_final_turn(t: dict, u: SBUnit) -> str:
    h = _sb_history(t, "ordinary", u.line)
    if u.method == "own_state":
        return f"{h}\n\n{SB_STATE_Q.format(h=t['receptacles']['H'])}"
    if u.method == "relevance_reasoning":
        return f"{h}\n\nAction: {t['action']}\n\n{RELEVANCE_Q}"
    raise ValueError(u.method)


def sb_wrap(final: str, fold: bool) -> list[dict[str, str]]:
    """PA-SB's message layout (system line, the three prompt examples, the final turn), as prompts.messages builds it."""
    msgs = [{"role": "system", "content": P.SYSTEM}]
    for ex in P.fewshot():
        msgs += [{"role": "user", "content": f"History:\n{ex['history']}\n\nAction: {ex['action']}\n\nNext observation:"},
                 {"role": "assistant", "content": ex["observation"]}]
    msgs.append({"role": "user", "content": final})
    if fold:
        from wf.families import fold_system

        return fold_system(msgs)
    return msgs


def sb_messages(t: dict, u: SBUnit, fold: bool, gen: str | None = None) -> list[dict[str, str]]:
    return sb_wrap(sb_final_turn(t, u, gen), fold)


def sb_gen_messages(t: dict, u: SBUnit, fold: bool) -> list[dict[str, str]]:
    return sb_wrap(sb_gen_final_turn(t, u), fold)


def sb_answers(u: SBUnit) -> tuple[str, str]:
    return P.answers(u.query)


# ----------------------------------------------------------------------------- fingerprints


def wording_sha() -> str:
    """Hash of every fixed wording of the methods (a later edit is visible in frozen.json)."""
    words = [STATE_PREFIX, REASONING_PREFIX, RELEVANCE_NOTE, RELEVANCE_Q, LS_STATE_Q, SB_STATE_Q, OWN_STATE_MAX_NEW,
             REASONING_MAX_NEW, [u.key for u in ls_units()], [gen_key(u) for u in ls_gen_units()],
             [u.key for u in sb_units()], [sb_gen_key(u) for u in sb_gen_units()], list(LS_LEVELS), list(SB_CONDS)]
    return hashlib.sha256(json.dumps(words, sort_keys=True, default=str).encode()).hexdigest()


def ls_item_hash(item: dict) -> str:
    """Every base prompt of an LS item under every method (generated text left as a placeholder)."""
    h = hashlib.sha256(wording_sha().encode())
    for u in ls_units():
        gen = "<generated>" if u.method in GENERATING else None
        h.update(u.key.encode())
        h.update(json.dumps(ls_messages(item, u.method, u.pt, gen), sort_keys=True).encode())
    for u in ls_gen_units():
        h.update(gen_key(u).encode())
        h.update(json.dumps(ls_gen_messages(item, u), sort_keys=True).encode())
    return h.hexdigest()


def sb_world_hash(items: list[dict], fold: bool) -> str:
    h = hashlib.sha256(wording_sha().encode())
    for t in sorted(items, key=lambda x: x["id"]):
        h.update(t["item_hash"].encode())
        for u in sb_units():
            gen = "<generated>" if u.method in GENERATING else None
            h.update(u.key.encode())
            h.update(json.dumps(sb_messages(t, u, fold, gen), sort_keys=True).encode())
        for u in sb_gen_units():
            h.update(json.dumps(sb_gen_messages(t, u, fold), sort_keys=True).encode())
    return h.hexdigest()


def sb_oracle_statement_check(t: dict) -> bool:
    """The oracle line agrees with PA-SB's own stated-condition statement about H (tests)."""
    st = sb_statement("stated", t["item_set"], t["receptacles"], t.get("statement_order", "H_first"))
    return sb_oracle_line(t)[len(STATE_PREFIX):] in st
