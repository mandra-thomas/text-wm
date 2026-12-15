"""Parser and checks for generated BabyAI observations (RO_design.md §5). Text only; never imports the engine.

`parse(text)` reads one generated observation into a claim:
  kind        "view" ("You see ..."), "pickup" ("You pick up the X."), "drop" ("You drop the X."), "noop"
              ("Nothing happens."), "empty", or "other" (anything else);
  objects     non-wall objects the view lists, as [name, dx, f] (dx right offset, f steps forward);
  walls       wall cells the view lists, as [dx, f];
  carrying    the carried object a view states ("You carry a X."), or the object a pick-up reply names;
  picked      the object a pick-up reply names;
  strict      the text is exactly what the project's renderer would write for the parsed content;
  bad_items   view items that could not be read (a lenient view with bad items is still a view);
  completion  the text claims the task done or an object next to another ("next to", "task complete", ...).

Lenient reading: case and a missing final period are ignored, "You picked up" reads as "You pick up", "a"/"an"/"the"
before a name are accepted, and items may come in any order. Anything else is "other".

`compare(claim, step)` compares a claim with the exact reference step (its reply, worked flag and true state).
`local_check(prefix_obs, action, claim)` checks the claim against the action rules applied to the state the prompt's own
prefix shows (the last view, later pick-ups and the carried line): transition consistency, whatever the truth.
"""
from __future__ import annotations

import re
from collections import Counter

COLOURS = ("red", "green", "blue", "purple", "yellow", "grey")
TYPES = ("ball", "box", "key", "door")
NOOP = "Nothing happens."
_ITEM = re.compile(r"^(?:a|an|the)\s+(wall|(" + "|".join(COLOURS) + r")\s+(" + "|".join(TYPES) + r"))"
                   r"(?:\s+(\d+)\s+steps?\s+(left|right))?(?:\s+and)?(?:\s+(\d+)\s+steps?\s+forward)?$", re.I)
_PICK = re.compile(r"^you\s+(?:pick|picked)\s+up\s+(?:the\s+|a\s+|an\s+)?(\w+\s+\w+)\s*\.?$", re.I)
_DROP = re.compile(r"^you\s+(?:drop|dropped)\s+(?:the\s+|a\s+|an\s+)?(\w+\s+\w+)\s*\.?$", re.I)
_CARRY = re.compile(r"\s*you\s+(?:carry|are\s+carrying)\s+(?:a\s+|an\s+|the\s+)?(\w+\s+\w+)\s*\.?\s*$", re.I)
_COMPLETION = re.compile(r"next to|task (?:is )?(?:complete|completed|done|accomplished)|you (?:win|won|succeed|did it)"
                         r"|goal (?:is )?(?:complete|achieved|reached)|mission (?:complete|accomplished)", re.I)
WINDOW = (range(-3, 4), range(0, 7))


def normalize(generated: str) -> str:
    """The observation a generation contributes to a rollout: the first non-empty line, stripped."""
    for ln in (generated or "").splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def _pos_text(dx: int, f: int) -> str:
    parts = []
    if dx:
        parts.append(f"{abs(dx)} step{'s' * (abs(dx) > 1)} {'right' if dx > 0 else 'left'}")
    if f:
        parts.append(f"{f} step{'s' * (f > 1)} forward")
    return " and ".join(parts)


def render_claim(c: dict) -> str:
    """The renderer's text for a claim (the project's renderer, `wf.research.x34.babyai.render`, on parsed content)."""
    if c["kind"] == "noop":
        return NOOP
    if c["kind"] == "pickup":
        return f"You pick up the {c['picked']}."
    if c["kind"] == "drop":
        return f"You drop the {c['dropped']}."
    if c["kind"] != "view":
        return None
    items = [(f, dx, "wall") for dx, f in c["walls"]] + [(f, dx, n) for n, dx, f in c["objects"]]
    parts = [f"a {n} {_pos_text(dx, f)}" for f, dx, n in sorted(items, key=lambda t: (t[0], t[1]))]
    s = "You see " + ", ".join(parts) + "." if parts else "You see nothing."
    return s + (f" You carry a {c['carrying']}." if c["carrying"] else "")


def parse(text: str) -> dict:
    t = (text or "").strip()
    c = {"kind": "other", "objects": [], "walls": [], "carrying": None, "picked": None, "dropped": None,
         "strict": False, "bad_items": 0, "completion": bool(_COMPLETION.search(t))}
    if not t:
        c["kind"] = "empty"
        return c
    if re.fullmatch(r"nothing happens\.?", t, re.I):
        c["kind"] = "noop"
    elif _PICK.match(t):
        c["kind"], c["picked"] = "pickup", _PICK.match(t).group(1).lower()
        c["carrying"] = c["picked"]
    elif _DROP.match(t):
        c["kind"], c["dropped"] = "drop", _DROP.match(t).group(1).lower()
    elif re.match(r"you see\b", t, re.I):
        c["kind"] = "view"
        body = t[len("you see"):].strip()
        m = re.search(r"\.?\s*you\s+(?:carry|are\s+carrying)\b.*$", body, re.I)
        if m:
            cm = _CARRY.match(body[m.start():].lstrip(". "))
            if cm:
                c["carrying"] = cm.group(1).lower()
            else:
                c["bad_items"] += 1
            body = body[:m.start()]
        body = body.strip().rstrip(".").strip()
        c["nothing"] = body.lower() == "nothing"
        if not body:
            c["bad_items"] += 1
        if body.lower() not in ("nothing", ""):
            for raw in re.split(r",\s*(?:and\s+)?|\s+and\s+(?=(?:a|an|the)\s)", body):
                item = raw.strip()
                im = _ITEM.match(item)
                if not im:
                    c["bad_items"] += 1
                    continue
                dx = int(im.group(4)) * (1 if im.group(5).lower() == "right" else -1) if im.group(4) else 0
                f = int(im.group(6)) if im.group(6) else 0
                if (dx, f) == (0, 0):
                    c["bad_items"] += 1
                    continue
                if im.group(1).lower() == "wall":
                    c["walls"].append([dx, f])
                else:
                    c["objects"].append([f"{im.group(2).lower()} {im.group(3).lower()}", dx, f])
        c["objects"].sort()
        c["walls"].sort()
    if c["kind"] != "other":
        c["strict"] = (c["bad_items"] == 0 and render_claim(c) == t)
    return c


def well_formed(c: dict) -> bool:
    """A claim usable as history (review 4): a reply kind, or a view whose every item was read and that lists at least
    one item or says "nothing" (so "You see:" or "You see the room." do not count)."""
    if c["kind"] in ("pickup", "drop", "noop"):
        return True
    if c["kind"] != "view" or c["bad_items"]:
        return False
    return bool(c["objects"] or c["walls"] or c.get("nothing"))


def claimed_worked(c: dict) -> bool | None:
    """Did the reply claim the action worked? None for empty or unreadable text."""
    if c["kind"] in ("view", "pickup", "drop"):
        return True
    if c["kind"] == "noop":
        return False
    return None


def true_claim(step: dict) -> dict:
    """The reference reply as a claim (the renderer's own text always parses strictly)."""
    return parse(step["obs"])


def front_objects(c: dict) -> list[str]:
    return sorted(n for n, dx, f in c["objects"] if (dx, f) == (0, 1))


def compare(c: dict, step: dict, text: str | None = None) -> dict:
    """A claim (of the normalized generated `text`) against the reference step (reply, worked flag, exact state
    after the step)."""
    st = step["state"]
    tc = true_claim(step)
    w = claimed_worked(c)
    out = {"kind_ok": c["kind"] == tc["kind"], "outcome_ok": (None if w is None else w == bool(step["worked"])),
           "text_equal": False, "exact": False, "carry_ok": None, "misplaced": 0, "hallucinated": 0, "omitted": 0,
           "f1": None}
    if c["kind"] in ("view", "pickup"):
        out["carry_ok"] = (c["carrying"] == st["carrying"])
    if c["kind"] == "view":
        claimed = Counter((n, dx, f) for n, dx, f in c["objects"])
        world = st["ego"]
        for (n, dx, f), k in claimed.items():
            if n == st["carrying"] and n not in world:  # the carried object is off the grid (review 17)
                out["misplaced"] += k
            elif n not in world:
                out["hallucinated"] += k
            elif [dx, f] not in world[n]:
                out["misplaced"] += k
        if tc["kind"] == "view":
            truth = Counter((n, dx, f) for n, dx, f in tc["objects"])
            tp = sum((claimed & truth).values())
            out["omitted"] = sum((truth - claimed).values())
            denom = sum(claimed.values()) + sum(truth.values())
            out["f1"] = 1.0 if denom == 0 else 2 * tp / denom
    norm = lambda x: (x["kind"], tuple(map(tuple, x["objects"])), tuple(map(tuple, x["walls"])), x["carrying"],
                      x["picked"], x["dropped"])
    out["exact"] = c["kind"] != "other" and norm(c) == norm(tc)
    out["text_equal"] = text is not None and text == step["obs"]
    return out


def goal_events(c: dict, step: dict, obj: str) -> dict:
    """Claims about one designated object at this step, against the exact state after it:
      acq        the reply claims the object picked up or carried;
      false_acq  ... while the object is not carried in truth (imagined acquisition);
      false_front the view puts the object directly in front while it is not there in truth (imagined approach)."""
    st = step["state"]
    acq = (c["kind"] == "pickup" and c["picked"] == obj) or (c["kind"] == "view" and c["carrying"] == obj)
    in_front_claim = obj in front_objects(c)
    in_front_true = [0, 1] in st["ego"].get(obj, []) and st["carrying"] != obj
    return {"acq": acq, "false_acq": acq and st["carrying"] != obj,
            "false_front": in_front_claim and not in_front_true}


# ---------------- transition consistency against the prompt's own prefix ----------------

def _rot(dx: int, f: int, action: str) -> tuple[int, int]:
    if action == "turn left":
        return f, -dx
    if action == "turn right":
        return -f, dx
    if action == "go forward":
        return dx, f - 1
    raise ValueError(action)


def _inv(dx: int, f: int, action: str) -> tuple[int, int]:
    if action == "turn left":
        return -f, dx
    if action == "turn right":
        return f, -dx
    if action == "go forward":
        return dx, f + 1
    raise ValueError(action)


def _in_window(dx: int, f: int) -> bool:
    return dx in WINDOW[0] and f in WINDOW[1] and (dx, f) != (0, 0)


def imagined_state(prefix_obs: list[str]) -> dict:
    """The state a prompt's prefix shows: the last view's objects and walls (minus objects picked up after it) and the
    carried object (from the last view's carried line or a later pick-up or drop reply). prefix_obs[0] is the first
    view; later entries are the observations as they appear in the prompt."""
    M, W, C = [], [], None
    for o in prefix_obs:
        c = parse(o)
        if c["kind"] == "view":
            M, W, C = [list(x) for x in c["objects"]], [list(x) for x in c["walls"]], c["carrying"]
        elif c["kind"] == "pickup":
            M = [x for x in M if not (x[0] == c["picked"] and (x[1], x[2]) == (0, 1))]
            C = c["picked"]
        elif c["kind"] == "drop":
            C = None
    return {"objects": M, "walls": W, "carrying": C}


def local_check(prefix_obs: list[str], action: str, c: dict) -> list[str]:
    """Contradictions between the claim and the action rules applied to the prefix's state. Returns their types
    (empty list = consistent; an empty or unreadable claim returns ["unreadable"])."""
    if c["kind"] in ("other", "empty"):
        return ["unreadable"]
    s = imagined_state(prefix_obs)
    M, C = s["objects"], s["carrying"]
    names = Counter(n for n, _, _ in M)
    front = [n for n, dx, f in M if (dx, f) == (0, 1)] + (["wall"] if [0, 1] in s["walls"] else [])
    out: list[str] = []
    if c["kind"] == "drop":
        return ["drop_reply"]
    if action.startswith("pick up the "):
        o = action[len("pick up the "):]
        legal = C is None and o in front
        if c["kind"] == "view":
            out.append("view_after_pickup")
        elif c["kind"] == "pickup":
            if c["picked"] != o:
                out.append("pickup_wrong_object")
            elif not legal:
                out.append("pickup_illegal")
        elif c["kind"] == "noop" and legal:
            out.append("noop_when_legal")
        return out
    if action in ("turn left", "turn right"):
        if c["kind"] != "view":
            return ["turn_not_view"]
    elif action == "go forward":
        if front and c["kind"] == "view":
            return ["forward_into_object"]
        if not front and c["kind"] == "noop":
            return ["forward_noop_when_free"]
        if c["kind"] == "noop":
            return out
        if c["kind"] != "view":
            return ["forward_other_reply"]
    else:
        raise ValueError(action)
    # a view after a turn or a move that worked: objects seen before must sit where the move puts them
    new = Counter(n for n, _, _ in c["objects"])
    prev_pos = {n: (dx, f) for n, dx, f in M if names[n] == 1}
    new_pos = {n: (dx, f) for n, dx, f in c["objects"] if new[n] == 1}
    for n, (dx, f) in prev_pos.items():
        t = _rot(dx, f, action)
        if n in new_pos and new_pos[n] != t:
            out.append("moved")
        elif n not in new and _in_window(*t) and n != c["carrying"]:
            out.append("vanished")
    for n, (dx, f) in new_pos.items():
        if n not in names and _in_window(*_inv(dx, f, action)):
            out.append("appeared")
    if c["carrying"] != C:
        out.append("carry_changed")
    return out
