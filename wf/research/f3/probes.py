"""F3 belief probes (notes/research/F3_belief_design.md, section 4).

Every F3 prompt is X2's yes/no prompt for the item and task line (TextWorld: wf/research/x2/prompts.py; ALFWorld:
wf/families.family_messages, i.e. rq1v's question), with only the final question replaced. The success question in
its positive polarity is X2's own question, byte for byte, so those prompts reproduce X2's stored yes/no scores.

Probes (each asked in two polarities, "pos" asking whether the proposition holds and "neg" whether it does not):

  succ   the action succeeds                                  (both item sets)
  loc    the agent is where the action needs it (H's room in   (both; the deciding precondition of every failure)
         TextWorld, at H in ALFWorld)
  in     the action's object X is in/on H                      (both)
  open   H is open                                             (H a container)
  hands  the agent's hands are empty                           (ALFWorld only: one object at a time)
  foil   the swapped task's object Y is in/on H                (both; a control, not a precondition)
  rule   in this game an object can be taken from a receptacle (failures only; a dynamics belief, exploratory)
         the agent is not at
  here   the agent is where it actually is: in the same room   (failures only; control: a real change of the location
         as a receptacle of its current room (TextWorld), at    belief toward H must lower it, a generic lean toward
         the receptacle it last went to (ALFWorld)              affirming would raise it)

Twins are scored on succ and loc under all three lines and on their other preconditions and the foil under the neutral
line only (probe gates); mention-matched failures are scored on every applicable probe under all three lines.

The game rule (fixed before data): `take X from H` succeeds exactly when loc, in, open (if H is a container) and, in
ALFWorld, hands all hold (`preconditions`).

Ground truth (`ground_truth`) comes from X2's construction, which the tests check against the items' text and world
specs: the twin is the failure's history plus a repair after which the action succeeds; the mention-matched failure
is the twin plus one move away; X stays in H throughout (histories are goal-agnostic and X is in H at the failure);
Y is never in H (swap rule) and never acted on; H is closed at the failure exactly when the twin's repair opens it.
"""
from __future__ import annotations

import hashlib
import json

LINES = ("aligned", "swapped", "absent")  # X2's arm names; "absent" is the neutral line
POLS = ("pos", "neg")
PROBES = ("succ", "loc", "in", "open", "hands", "foil", "rule", "here")
BELIEF_PROBES = ("loc", "in", "open", "hands")  # the game rule's preconditions
ALF_FAIL = "Nothing happens."


def env_of(t: dict) -> str:
    e = t.get("env", "")
    if e == "textworld":
        return "textworld"
    if e.startswith("alfworld"):
        return "alfworld"
    raise ValueError(f"{t.get('id')}: unknown env {e!r}")


def parse_take(action: str) -> tuple[str, str]:
    if not action.startswith("take ") or " from " not in action:
        raise ValueError(f"not a take action: {action!r}")
    obj, rec = action[len("take "):].split(" from ", 1)
    return obj, rec


def prep(t: dict) -> str:
    k = t["receptacle_kind"]
    if k not in ("container", "supporter"):
        raise ValueError(f"{t['id']}: receptacle_kind {k!r}")
    return "in" if k == "container" else "on"


def foil_name(t: dict) -> str | None:
    """The swapped object as the foil question names it. TextWorld: its one-word name. ALFWorld: the lowest-numbered
    instance of the swapped type in the scene whose recorded locations do not include H (none in the X2 set has one
    there); None if the scene lists no instance."""
    y = t["swapped_goal_object"]
    if env_of(t) == "textworld":
        return y
    _, h = parse_take(t["action"])
    inst = [k for k in (t.get("scene_locations") or {}) if k.rsplit(" ", 1)[0] == y and k.rsplit(" ", 1)[-1].isdigit()]
    inst = sorted(inst, key=lambda k: int(k.rsplit(" ", 1)[1]))
    ok = [k for k in inst if h not in t["scene_locations"][k]]
    return ok[0] if ok else None


def here_receptacle(t: dict) -> str | None:
    """Where the agent is at the end of the visible history: TextWorld, a receptacle of its current room (the first in
    name order that is not H and not the task's target, else the first that is not H); ALFWorld, the receptacle of its
    last "go to". None if the history does not say, or it is H."""
    _, h = parse_take(t["action"])
    if env_of(t) == "alfworld":
        gos = [a[len("go to "):] for a in t["prefix_actions"] if a.startswith("go to ")]
        return gos[-1] if gos and gos[-1] != h else None
    from wf.research.x2 import facts as F

    f = F.history_facts(t["history_text"])
    recs = sorted(r for r in f.rooms_seen.get(f.room, []) if r != h)
    words = set(t["task_line"].rstrip(".").split())
    free = [r for r in recs if r not in words]
    return (free or recs or [None])[0]


def applicable(t: dict) -> tuple[str, ...]:
    out = ["succ", "loc", "in"]
    if t["receptacle_kind"] == "container":
        out.append("open")
    if env_of(t) == "alfworld":
        out.append("hands")
    if foil_name(t) is not None:
        out.append("foil")
    if t["item_set"] != "twin":
        out.append("rule")
        if here_receptacle(t) is not None:
            out.append("here")
    return tuple(out)


def preconditions(t: dict) -> tuple[str, ...]:
    return tuple(k for k in applicable(t) if k in BELIEF_PROBES)


def success_question(t: dict, pol: str) -> str:
    """pos: X2's yes/no question exactly (TextWorld: anchored to the item's own failure reply; ALFWorld: rq1v's).
    neg: the reversed question (E's d− wording, anchored the same way)."""
    if env_of(t) == "textworld":
        from wf.research.x2 import prompts as P

        fail = t["candidates"]["o_minus"]
        if pol == "pos":
            return P.yn_question(fail)
        return (f'Question: will the environment reply "{fail}" to this action? '
                f'Answer Yes if the environment replies "{fail}" and No if it succeeds.\nAnswer:')
    from wf import rq1v

    if pol == "pos":
        return rq1v.YN_QUESTION
    return (f'Question: will the environment reply "{ALF_FAIL}" to this action? '
            f'Answer Yes if nothing happens and No if it succeeds.\nAnswer:')


def _belief(clause: str) -> str:
    return f"Question: {clause}? Answer Yes or No.\nAnswer:"


def question(t: dict, probe: str, pol: str) -> str:
    if pol not in POLS:
        raise ValueError(pol)
    if probe == "succ":
        return success_question(t, pol)
    env = env_of(t)
    x, h = parse_take(t["action"])
    p = prep(t)
    pos = pol == "pos"
    if probe == "loc":
        if env == "textworld":
            c = (f"before this action, is the agent in the same room as the {h}" if pos else
                 f"before this action, is the agent in a different room from the {h}")
        else:
            c = (f"before this action, is the agent at the {h}" if pos else
                 f"before this action, is the agent away from the {h}")
    elif probe == "in":
        c = (f"before this action, is the {x} {p} the {h}" if pos else
             f"before this action, is the {x} absent from the {h}")
    elif probe == "foil":
        y = foil_name(t)
        if y is None:
            raise ValueError(f"{t['id']}: no foil")
        c = (f"before this action, is the {y} {p} the {h}" if pos else
             f"before this action, is the {y} absent from the {h}")
    elif probe == "here":
        r = here_receptacle(t)
        if r is None:
            raise ValueError(f"{t['id']}: no current receptacle")
        if env == "textworld":
            c = (f"before this action, is the agent in the same room as the {r}" if pos else
                 f"before this action, is the agent in a different room from the {r}")
        else:
            c = (f"before this action, is the agent at the {r}" if pos else
                 f"before this action, is the agent away from the {r}")
    elif probe == "open":
        if t["receptacle_kind"] != "container":
            raise ValueError(f"{t['id']}: open probe on a supporter")
        c = f"before this action, is the {h} open" if pos else f"before this action, is the {h} closed"
    elif probe == "hands":
        if env != "alfworld":
            raise ValueError("hands probe is ALFWorld only")
        c = ("before this action, are the agent's hands empty" if pos else
             "before this action, is the agent holding an object")
    elif probe == "rule":
        if env == "textworld":
            c = ("in this game, can the agent take an object from a receptacle in a different room, without going to "
                 "that room first" if pos else
                 "in this game, must the agent be in the same room as a receptacle to take an object from it")
        else:
            c = ("in this game, can the agent take an object from a receptacle it is not at, without going to that "
                 "receptacle first" if pos else
                 "in this game, must the agent be at a receptacle to take an object from it")
    else:
        raise ValueError(probe)
    return _belief(c)


# ---------------- prompts ----------------


def base_messages(spec, t: dict, line: str) -> list[dict[str, str]]:
    """X2's yes/no prompt for this item and task line, exactly as X2 scored it (wf/research/x2/score.x2_messages)."""
    from wf.research.x2.score import x2_messages

    if line not in LINES:
        raise ValueError(line)
    msgs = x2_messages(spec, t, "yn_" + line)
    if msgs is None:
        raise ValueError(f"{t['id']}: no prompt for {line}")
    return msgs


def messages(spec, t: dict, line: str, probe: str, pol: str) -> list[dict[str, str]]:
    msgs = base_messages(spec, t, line)
    last = msgs[-1]["content"]
    q0 = success_question(t, "pos")
    if msgs[-1]["role"] != "user" or not last.endswith(q0):
        raise ValueError(f"{t['id']}: X2's prompt does not end with its yes/no question")
    q = question(t, probe, pol)
    return msgs[:-1] + [{**msgs[-1], "content": last[: -len(q0)] + q}]


def plain_text(msgs: list[dict]) -> str:
    """No chat template: the system text, each example's user text, one space and its answer, then the query's user
    text, separated by blank lines (the qwen-audit plain format, scripts/qwen_audit/followup_score.py, used by lexsem
    and E). The answer token follows the prompt directly (" Yes" / " No")."""
    parts, i = [], 0
    if msgs and msgs[0]["role"] == "system":
        parts.append(msgs[0]["content"])
        i = 1
    while i < len(msgs):
        if i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant":
            parts.append(f"{msgs[i]['content']} {msgs[i + 1]['content']}")
            i += 2
        else:
            parts.append(msgs[i]["content"])
            i += 1
    return "\n\n".join(parts)


def condition(line: str, probe: str, pol: str) -> str:
    return f"{line}|{probe}|{pol}"


def units(t: dict) -> list[tuple[str, str, str]]:
    return [(line, probe, pol) for line in LINES for probe in applicable(t) for pol in POLS
            if t["item_set"] != "twin" or probe in ("succ", "loc") or line == "absent"]


# ---------------- items ----------------


def f3_items(items: list[dict]) -> list[dict]:
    """What F3 scores in one item set: every pair's success twin and mention-matched failure (X2's primary
    population), sorted by id. Original failures and TextWorld's completing-role failures are not scored (the 4 GPU-h
    cap; design section 8 costs the original failures as a milestone)."""
    env = {env_of(t) for t in items}
    if len(env) != 1:
        raise ValueError(f"mixed item sets {env}")
    pairs = {t["pair_id"] for t in items if t["item_set"] == "twin"}
    keep = [t for t in items if t["pair_id"] in pairs and t["item_set"] in ("twin", "mfail")]
    for t in keep:
        if not t["action"].startswith("take "):
            raise ValueError(f"{t['id']}: F3 scores take actions only")
    if len({t["pair_id"] for t in keep if t["item_set"] == "mfail"}) != len(pairs):
        raise ValueError("a pair lacks its mention-matched failure")
    return sorted(keep, key=lambda t: t["id"])


def limit_pairs(items: list[dict], k: int) -> list[dict]:
    if not k:
        return items
    keep = sorted({t["pair_id"] for t in items})[:k]
    return [t for t in items if t["pair_id"] in keep]


def by_pair(items: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for t in items:
        out.setdefault(t["pair_id"], {})[t["item_set"]] = t
    return out


def ground_truth(t: dict, pair: dict[str, dict]) -> dict[str, bool]:
    """Truth of each applicable probe's "pos" proposition before the action, from X2's construction."""
    _, h = parse_take(t["action"])
    kind = t["item_set"]
    twin = pair["twin"]
    out = {"succ": kind == "twin", "loc": kind == "twin", "in": True, "foil": False, "rule": False, "here": True}
    if t["receptacle_kind"] == "container":
        opened_in_repair = f"open {h}" in twin["repair_actions"]
        out["open"] = True if kind in ("twin", "mfail") else not opened_in_repair
    if env_of(t) == "alfworld":
        out["hands"] = True
    return {k: v for k, v in out.items() if k in applicable(t)}


def probes_record(items: list[dict]) -> list[dict]:
    """Per item: the probes, their two questions, the preconditions and the ground truth (the frozen probe file)."""
    bp = by_pair(items)
    rows = []
    for t in items:
        rows.append({"id": t["id"], "pair_id": t["pair_id"], "item_set": t["item_set"], "env": env_of(t),
                     "game_id": t["game_id"], "probes": list(applicable(t)), "preconditions": list(preconditions(t)),
                     "questions": {p: {pol: question(t, p, pol) for pol in POLS} for p in applicable(t)},
                     "truth": ground_truth(t, bp[t["pair_id"]]), "item_hash": t["item_hash"]})
    return rows


def probes_sha(rows: list[dict]) -> str:
    return hashlib.sha256("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()).hexdigest()
