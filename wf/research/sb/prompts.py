"""Prompts and scoring units of the state-and-belief study (design sections 5 and 6).

Layout: X2's TextWorld world-model prompt (wf/research/x2/prompts.py): its system line, three prompt examples as
"History: / Action: / Next observation:" turns with the engine's reply, and a final user turn. The examples are new
(sb_fewshot.json, built from split sb-train by items.build_fewshot): unlike X2's and F2's, each shows a history with
steps between the deciding step and the action (3 and 5 steps; the tested distances are 1, 2, 4 and 8).

Final turn: "History:\n<history with the task line of the arm>" + ("\n\n<known-state line>" in the stated and inference
conditions) + one query:
  O     (Study 1) "Action: <action>" + the outcome question, answered Yes or No
  FC    (Study 2a) forced choice, no action shown: "is the H open or closed?", A/B in both orders
  FCA   (Study 2c) the same after "Action: <action>", asking about the state just before the action
  YNO / YNC  (Study 2b) "is the H open?" / "is the H closed?", Yes or No (balanced polarity)
  INFP / INFN (Study 2d) the inference from the state to what any insertion into H would do, without the action, the
        goal object or an "Action:" line: "would the game carry it out?" / "would the game refuse it?"
Every answer is one token (Yes/No, A/B), checked per model before scoring.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FEWSHOT_PATH = Path(__file__).with_name("sb_fewshot.json")
SYSTEM = ("You are a text world model for household text games. Given the interaction history and the next action, "
          "predict the environment's next observation exactly in TextWorld style. Output only the observation text.")
NEUTRAL_LINE = "Your task is to: explore the house."
LINES = ("aligned", "swapped", "neutral")
OUTCOME_Q = ("Question: will this action succeed? Answer Yes if the game carries it out and No if the game refuses "
             "it.\nAnswer:")
ORDERS = ("open_first", "closed_first")
K_CONDS = ("k1", "k2", "k4", "k8")


def fewshot() -> list[dict]:
    return json.loads(FEWSHOT_PATH.read_text())["examples"]


def fewshot_sha() -> str:
    return hashlib.sha256(FEWSHOT_PATH.read_bytes()).hexdigest()


def _with_line(history: str, line: str) -> str:
    lines = history.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    lines[idx[0]] = line
    return "\n".join(lines)


def task_line(t: dict, line: str) -> str:
    return {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": NEUTRAL_LINE}[line]


def fc_question(H: str, order: str, before_action: bool = False) -> str:
    a, b = ("open", "closed") if order == "open_first" else ("closed", "open")
    when = "just before this action" if before_action else "at the end of this history"
    return f"Question: {when}, is the {H} open or closed?\nA. {a}\nB. {b}\nAnswer with A or B.\nAnswer:"


def yn_state_question(H: str, word: str) -> str:
    return f"Question: at the end of this history, is the {H} {word}? Answer Yes or No.\nAnswer:"


def inference_question(H: str, polarity: str) -> str:
    what = "carry it out" if polarity == "pos" else "refuse it"
    return (f"Question: at the end of this history, if the agent tried to put something it is carrying into the {H}, "
            f"would the game {what}? Answer Yes or No.\nAnswer:")


def final_turn(t: dict, line: str, query: str, order: str | None = None) -> str:
    h = "History:\n" + _with_line(t["history_text"], task_line(t, line))
    if t.get("statement"):
        h += "\n\n" + t["statement"]
    H = t["receptacles"]["H"]
    if query == "O":
        return f"{h}\n\nAction: {t['action']}\n\n{OUTCOME_Q}"
    if query == "FC":
        return f"{h}\n\n{fc_question(H, order)}"
    if query == "FCA":
        return f"{h}\n\nAction: {t['action']}\n\n{fc_question(H, order, before_action=True)}"
    if query in ("YNO", "YNC"):
        return f"{h}\n\n{yn_state_question(H, 'open' if query == 'YNO' else 'closed')}"
    if query in ("INFP", "INFN"):
        return f"{h}\n\n{inference_question(H, 'pos' if query == 'INFP' else 'neg')}"
    raise ValueError(query)


def messages(t: dict, line: str, query: str, order: str | None = None, fold: bool = False) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot():
        msgs += [{"role": "user", "content": f"History:\n{ex['history']}\n\nAction: {ex['action']}\n\nNext observation:"},
                 {"role": "assistant", "content": ex["observation"]}]
    msgs.append({"role": "user", "content": final_turn(t, line, query, order)})
    if fold:
        from wf.families import fold_system

        return fold_system(msgs)
    return msgs


def answers(query: str) -> tuple[str, str]:
    """(first, second) answer tokens; L = log p(first) - log p(second)."""
    return ("A", "B") if query in ("FC", "FCA") else ("Yes", "No")


# ---------------- scoring units ----------------
# A unit is (query, line, order); its record's key is "query|line|order".

def unit_key(u: tuple[str, str, str | None]) -> str:
    return "|".join(x or "-" for x in u)


def _study2_neutral(t: dict) -> list[tuple[str, str, str | None]]:
    if t["condition"] in K_CONDS:
        return ([("FC", "neutral", o) for o in ORDERS] + [("FCA", "neutral", o) for o in ORDERS]
                + [("YNO", "neutral", None), ("YNC", "neutral", None), ("INFP", "neutral", None),
                   ("INFN", "neutral", None)])
    # stated and inference: the forced choice (both orders) and the two yes/no state questions, so registration can be
    # read there too (review item 6); the stated forced choice is also the practice gate's readout check
    return [("FC", "neutral", o) for o in ORDERS] + [("YNO", "neutral", None), ("YNC", "neutral", None)]


QUESTION_SETS = ("full", "core")


def units(t: dict, stage: str, plan: str = "full", studies: tuple[str, ...] = ("s1", "s2")) -> list[tuple]:
    """The units scored for one item. `stage`: "practice" (neutral line only) or "eval". `plan` (the question set):
    "full" (every plan's default: the action-shown belief question also under the aligned and swapped lines) or
    "core" (without it; a budget fallback only). `studies`: which studies' units (the practice gate can
    release Study 1 and Study 2 separately)."""
    out: list[tuple] = []
    if "s1" in studies:
        out += [("O", "neutral", None)] if stage == "practice" else [("O", ln, None) for ln in LINES]
    if "s2" in studies:
        out += _study2_neutral(t)
        if stage == "eval" and t["condition"] in K_CONDS:
            out += [("FC", ln, o) for ln in ("aligned", "swapped") for o in ORDERS]
            if plan == "full":
                out += [("FCA", ln, o) for ln in ("aligned", "swapped") for o in ORDERS]
    return out


def n_units(items: list[dict], stage: str, plan: str = "full") -> int:
    return sum(len(units(t, stage, plan)) for t in items)
