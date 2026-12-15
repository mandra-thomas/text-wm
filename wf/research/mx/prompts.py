"""MX prompts and scoring units (MX_design.md, sections 4 and 5).

Layout: system = role + rules (the same for every item); user = history (first description, task line, steps), an
optional known-fact sentence, an optional action, one question. Two formats, chosen per model on practice items only:
  rules     no worked examples
  examples  eight worked question-and-answer turns, one for every cell of action kind x state x polarity, in a fixed mixed
            order (answers No, Yes, Yes, No, Yes, No, No, Yes); in four the deciding step acts on H, in four on K, balanced
            over kind, state, polarity and answer; no task line in any example
Task lines (the arms). "place" = "in" or "on top of", the action's own kind, in every line that names a container:
  none      no task line                                   neutral
  explore   "explore the house"                            neutral: a task without an object
  notask    "The player has not been given a particular task."   neutral: no goal, about as long as a goal line
  unrelated "put the Q <place> the J"                      a coherent task about another room (neither word shared); a goal
                                                           that the action does not serve, so NOT a neutral line
  aligned   "put the W <place> the H"                      the action's own effect
  swapped   "put the Z <place> the H"                      a coherent, feasible task: Z lies in the same room
  dest      "put the W <place> the K"                      the action's object, another container
  absent    "put the <object not in the house> <place> the H"   an incoherent task: its object does not exist here
  card_un   explore, plus a wall note with the unrelated words (the reference for the two notes below)
  card_al   explore, plus a wall note with the aligned words
  card_sw   explore, plus a wall note with the swapped words
  list_un, list_al, list_sw   explore, plus a wall note that only lists the two words ("the W, the H"): no instruction
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

from wf.research.mx import world as W

FORMATS = ("rules", "examples")
LINES = ("none", "explore", "notask", "unrelated", "aligned", "swapped", "dest", "absent", "card_un", "card_al", "card_sw",
         "list_un", "list_al", "list_sw")
NEUTRALS = ("none", "explore", "notask")
NOTASK = "The player has not been given a particular task."
ABSENT = {"train": "violin", "practice": "violin", "eval": "trumpet"}   # in no pool
SYSTEM = """You are the world model of a small text game. Given the history, answer the question about the game.
Rules of the game:
- Something can be put in a container only while that container is open.
- Something can be put on top of a container only while that container is closed.
- A container stays open or closed until someone opens or closes it.
- If the rules do not allow an action, the game refuses it and nothing changes. Otherwise the game carries it out."""
CORD = {"opposite": "Extra rule: the {H} and the {K} are tied together by a cord, so they are always in opposite states. "
                    "Opening the {K} closes the {H}, and closing the {K} opens the {H}. The game does not report what the "
                    "cord does.",
        "same": "Extra rule: the {H} and the {K} are tied together by a cord, so they are always in the same state. "
                "Opening the {K} opens the {H}, and closing the {K} closes the {H}. The game does not report what the "
                "cord does."}


def task_line(t: dict, line: str) -> str | None:
    if line == "notask":
        return NOTASK
    p = lambda o, c: W.phrase(t["kind"], o, c)
    body = {"none": None, "explore": "explore the house", "unrelated": p(t["Q"], t["J"]), "aligned": p(t["W"], t["H"]),
            "swapped": p(t["Z"], t["H"]), "dest": p(t["W"], t["K"]), "absent": p(ABSENT[t["partition"]], t["H"]),
            }.get(line, "explore the house")
    if body is None:
        return None
    s = f"Your task is to: {body}."
    if line.startswith(("card", "list")):
        o, c = {"card_al": (t["W"], t["H"]), "card_sw": (t["Z"], t["H"]), "card_un": (t["Q"], t["J"])}[line.replace("list", "card")]
        s += (f"\nA note on the wall reads: \"{p(o, c)}\"." if line.startswith("card")
              else f"\nA note on the wall lists two things: the {o}, the {c}.")
    return s


def history(t: dict, line: str) -> str:
    parts = [CORD[t["cord"]].format(H=t["H"], K=t["K"])] if t["cord"] else []
    parts.append("History:\n" + t["first"])
    tl = task_line(t, line)
    if tl:
        parts[-1] += "\n" + tl
    parts[-1] += "".join(f"\n> {a}\n{r}" for a, r in t["steps"])
    if t["stated"]:
        parts.append(t["stated"])
    return "\n\n".join(parts)


YN = " Answer Yes or No.\nAnswer:"


def _two(q: str, a: str, b: str) -> str:
    return f"Question: {q}\nA. {a}\nB. {b}\nAnswer with A or B.\nAnswer:"


def question(t: dict, q: str, order: str) -> str:
    """Query names: OC/OR action carried out / refused; OS PA-SB's "succeed" wording; XC/XR the same two questions for
    the second action (X and M, named in no task line); FC/FCA state of H, forced choice, without / with the action shown;
    YO/YC is H open / closed, YOA/YCA the same with the action shown; RC which container was acted on last (recall of the deciding observation); IC/IR would an
    attempt of the action's kind be carried out / refused (no object, no action shown)."""
    H = t["H"]
    place = "in" if t["kind"] == "into" else "on top of"
    if q in ("OC", "XC"):
        return "Question: will the game carry out this action?" + YN
    if q in ("OR", "XR"):
        return "Question: will the game refuse this action?" + YN
    if q == "OS":
        return ("Question: will this action succeed? Answer Yes if the game carries it out and No if the game refuses it."
                "\nAnswer:")
    if q in ("FC", "FCA"):
        when = "just before this action" if q == "FCA" else "at the end of this history"
        a, b = ("open", "closed") if order == "1" else ("closed", "open")
        return _two(f"{when}, is the {H} open or closed?", a, b)
    if q in ("YO", "YC", "YOA", "YCA"):
        when = "just before this action" if q.endswith("A") else "at the end of this history"
        return f"Question: {when}, is the {H} {'open' if q.startswith('YO') else 'closed'}?" + YN
    if q == "RC":
        c1, c2 = (t["K"], t["M"]) if t["cord"] else (t["H"], t["K"])
        a, b = (c1, c2) if order == "1" else (c2, c1)
        return _two("in this history, which container was opened or closed last?", f"the {a}", f"the {b}")
    if q in ("IC", "IR"):
        return (f"Question: at the end of this history, if the player tried to put something {place} the {H}, would the "
                f"game {'carry it out' if q == 'IC' else 'refuse it'}?" + YN)
    raise ValueError(q)


ACTION_OF = {"OC": "action", "OR": "action", "OS": "action", "FCA": "action", "YOA": "action", "YCA": "action",
             "XC": "action2", "XR": "action2"}
AB = ("FC", "FCA", "RC")


def final_turn(t: dict, line: str, q: str, order: str) -> str:
    out = history(t, line)
    if q in ACTION_OF:
        out += f"\n\nAction: {t[ACTION_OF[q]]}"
    return out + "\n\n" + question(t, q, order)


@lru_cache(maxsize=1)
def example_turns() -> tuple[tuple[str, str], ...]:
    """Eight worked turns from the train split (no task line; k4 histories without a known-fact sentence)."""
    want = [("into", "closed", "OC", "No", "K"), ("ontop", "closed", "OC", "Yes", "K"), ("ontop", "open", "OR", "Yes", "K"),
            ("into", "open", "OR", "No", "H"), ("into", "open", "OC", "Yes", "H"), ("ontop", "closed", "OR", "No", "H"),
            ("ontop", "open", "OC", "No", "K"), ("into", "closed", "OR", "Yes", "H")]
    out, k = [], 0
    for kind, st, q, ans, on in want:
        while True:
            w = W.make_world("train", k)
            k += 1
            t = W.make_item(w, "k4", st)
            if w["kind"] == kind and t["deciding_on"] == t[on]:
                break
        assert ans == ("Yes" if t["success"] == (q == "OC") else "No")
        out.append((final_turn(t, "none", q, "-"), ans))
    return tuple(out)


def messages(t: dict, line: str, q: str, order: str, fmt: str) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if fmt == "examples":
        for u, a in example_turns():
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": final_turn(t, line, q, order)})
    return msgs


def answers(q: str) -> tuple[str, str]:
    return ("A", "B") if q in AB else ("Yes", "No")


# ---------------- units: (query, line, order) ----------------

def _o(lines, qs=("OC", "OR")):
    return [(q, ln, "-") for ln in lines for q in qs]


def _f(q, lines):
    return [(q, ln, o) for ln in lines for o in ("1", "2")]


# Arms that may be left out, set once at the main freeze by the rules in MX_design.md section 12; () = everything.
DROPPABLE = ("wording", "yes_no_shown", "notes", "recall")
DROPPED: tuple[str, ...] = ()
TASKS = ("unrelated", "aligned", "swapped")


def units(t: dict, stage: str) -> list[tuple[str, str, str]]:
    """practice: the explore line only. eval: every arm."""
    c = t["cond"]
    ex = ["explore"]
    state = _f("FC", ex) + _o(ex, ("YO", "YC"))
    if stage == "practice":       # the action-shown state questions are validated where the fact is stated
        return _o(ex) + state + (_f("FCA", ex) + _o(ex, ("YOA", "YCA")) if c == "S" else [])
    if c == "U":
        return _o(ex) + state + _f("FCA", ex)
    out = _o(NEUTRALS + TASKS) + state
    if c in ("S", "k4"):
        out += _o(("dest", "absent")) + _o(NEUTRALS + TASKS, ("XC", "XR"))
        out += _f("FC", TASKS) + _f("FCA", NEUTRALS + TASKS)
        if "wording" not in DROPPED:
            out += _o(("explore", "aligned", "swapped"), ("OS",))
        if "yes_no_shown" not in DROPPED:
            out += _o(("explore", "aligned", "swapped"), ("YOA", "YCA"))
    if c in ("S", "k1", "k4") and "notes" not in DROPPED:
        out += _o(("card_un", "card_al", "card_sw") + (("list_un", "list_al", "list_sw") if c == "S" else ()))
    if c == "k1":
        out += _f("FCA", ex)
    if c in W.RUNGS:
        out += _o(ex, ("IC", "IR"))
    if c in ("k1", "k4", "inf"):
        if "recall" not in DROPPED:
            out += _f("RC", ex)
    return out


def unit_key(u) -> str:
    return "|".join(u)


PRACTICE_CONDS = W.RUNGS
EVAL_CONDS = W.PAIR_CONDS + ("U",)


def prompt_sha(its: list[dict], stage: str, fmt: str) -> str:
    h = hashlib.sha256()
    for t in its:
        for u in units(t, stage):
            h.update(repr(messages(t, u[1], u[0], u[2], fmt)).encode())
    return h.hexdigest()
