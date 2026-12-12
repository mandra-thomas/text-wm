"""W2s: the matched data pair that isolates the object-mention shortcut (design: notes/research/W2s_shortcut_design.md).

The shortcut: in ALFWorld transcripts an action on an object type that the transcript has already listed usually works,
and one on a type never listed never does (a take can only succeed on an object listed at the agent's place). Two data
versions are built from one W2 trajectory sample, by removing items from content lists ("On the desk 1, you see a mug 1,
and a pen 2.") in observations before selected successful takes:

  broken  every earlier listed item of the taken object's TYPE is removed, so the take succeeds on a type the
          transcript never listed: "already listed" stops predicting success;
  sham    the same number of items is removed from the same lists, but of types that no action in the trajectory
          ever names: "already listed" keeps predicting success as before.

Both versions remove the same number of list items at the same places, leave every action, outcome, task line and other
observation unchanged, and select the same takes. A take is eligible only if (a) its object's type is mentioned before
it only inside content lists, (b) every such list also holds at least as many items of never-acted types to remove in
the sham, and (c) the type is mentioned at all before it.
"""
from __future__ import annotations

import hashlib
import random
import re

from wf.research.w2.lines import OBJECTS

MARK = "you see "
ITEM = re.compile(r"an? ([a-z]+) (\d+)")
OBJ_SET = set(OBJECTS)


def _rng(tag: str) -> random.Random:
    return random.Random(int(hashlib.sha256(tag.encode()).hexdigest()[:16], 16))


def split_list(obs: str) -> tuple[str, list[str], str] | None:
    """(head up to and including 'you see ', items as 'a X k' strings, tail) for an observation ending in a content
    list; None if it has none. Lists are 'nothing.', 'a X 1.', 'a X 1, and a Y 2.' or 'a, b, and c.'"""
    i = obs.find(MARK)
    if i < 0:
        return None
    head, rest = obs[: i + len(MARK)], obs[i + len(MARK):]
    if rest == "nothing.":
        return head, [], ""
    if not rest.endswith("."):
        return None
    body = rest[:-1]
    parts = [p.strip() for p in body.split(",")]
    if len(parts) > 1:
        if not parts[-1].startswith("and "):
            return None
        parts[-1] = parts[-1][4:]
    if not all(ITEM.fullmatch(p) for p in parts):
        return None
    return head, parts, ""


def render_list(head: str, items: list[str]) -> str:
    if not items:
        return head + "nothing."
    if len(items) == 1:
        return head + items[0] + "."
    return head + ", ".join(items[:-1]) + ", and " + items[-1] + "."


def item_type(item: str) -> str:
    return ITEM.fullmatch(item)[1]


def _types_in(text: str) -> set[str]:
    return {m[1] for m in ITEM.finditer(text)} | {w for w in re.findall(r"[a-z]+", text) if w in OBJ_SET}


def acted_types(e: dict) -> set[str]:
    """Every type any action of the trajectory names: object types and any 'word k' instance (desklamp, sink, ...)."""
    out = set()
    for s in e["steps"]:
        out |= {w for w in re.findall(r"[a-z]+", s["action"]) if w in OBJ_SET} | set(re.findall(r"([a-z]+) \d+", s["action"]))
    return out


def _take_type(action: str) -> str | None:
    m = re.fullmatch(r"take ([a-z]+) \d+ from .+", action)
    return m[1] if m else None


def eligible(e: dict) -> list[dict]:
    """Every eligible successful take of trajectory e: {step, type, edits: [(obs step, n items of the type)]}.
    Never-acted types: object types that no action of the trajectory names."""
    acted = acted_types(e)
    out = []
    for k, s in enumerate(e["steps"]):
        t = _take_type(s["action"])
        if s["fail"] or t is None:
            continue
        edits, ok = [], True
        for j in range(k):
            o = e["steps"][j]["obs"]
            if t not in _types_in(o):
                continue
            sp = split_list(o)
            if sp is None or t in _types_in(sp[0]):  # mentioned outside a list (a reply, an examine): not eligible
                ok = False
                break
            n_t = sum(item_type(x) == t for x in sp[1])
            n_free = sum(item_type(x) not in acted for x in sp[1])
            if n_free < n_t:
                ok = False
                break
            edits.append((j, n_t))
        # the room line only: the task line is not an observation (and the absent arm has none)
        if t in _types_in(e["first_obs"].split("\n")[0]) or any(t in _types_in(e["steps"][j]["action"]) for j in range(k)):
            ok = False
        if ok and edits:
            out.append({"step": k, "type": t, "edits": edits})
    return out


def apply(e: dict, takes: list[dict], version: str, seed: int) -> dict:
    """A copy of trajectory e with the selected takes' edits applied in `version` ('broken' or 'sham')."""
    steps = [dict(s) for s in e["steps"]]
    acted = acted_types(e)
    removed_t = {}  # obs step -> set of types whose items are removed (broken), or count to remove (sham)
    for tk in takes:
        for j, n in tk["edits"]:
            removed_t.setdefault(j, []).append((tk["type"], n))
    for j, todo in sorted(removed_t.items()):
        head, items, _ = split_list(steps[j]["obs"])
        if version == "broken":
            drop = {t for t, _n in todo}
            keep = [x for x in items if item_type(x) not in drop]
        else:
            n = sum(c for _t, c in {t: c for t, c in todo}.items())
            free = [i for i, x in enumerate(items) if item_type(x) not in acted]
            gone = set(_rng(f"W2s-sham|seed{seed}|{e['id']}|{j}").sample(free, n))
            keep = [x for i, x in enumerate(items) if i not in gone]
        steps[j]["obs"] = render_list(head, keep)
    out = dict(e)
    out["steps"] = steps
    return out


def select(trajs: list[dict], seed: int, n_target: int) -> dict[str, list[dict]]:
    """A seeded uniform choice of n_target eligible takes over the sample. A take whose lists overlap those of a take
    already chosen in the same trajectory is skipped, so each edited list serves exactly one take."""
    cands = []
    for e in trajs:
        for tk in eligible(e):
            cands.append((e["id"], tk))
    _rng(f"W2s-select|seed{seed}").shuffle(cands)
    chosen: dict[str, list[dict]] = {}
    used_obs: dict[str, set[int]] = {}
    for tid, tk in cands:
        if sum(len(v) for v in chosen.values()) >= n_target:
            break
        obs = {j for j, _ in tk["edits"]}
        if obs & used_obs.get(tid, set()):
            continue  # one take's edits per list keeps the sham's count rule exact
        chosen.setdefault(tid, []).append(tk)
        used_obs.setdefault(tid, set()).update(obs)
    return chosen


def build(trajs: list[dict], seed: int, n_target: int) -> tuple[list[dict], list[dict], dict]:
    chosen = select(trajs, seed, n_target)
    broken = [apply(e, chosen[e["id"]], "broken", seed) if e["id"] in chosen else e for e in trajs]
    sham = [apply(e, chosen[e["id"]], "sham", seed) if e["id"] in chosen else e for e in trajs]
    return broken, sham, {"n_takes": sum(len(v) for v in chosen.values()), "n_traj": len(chosen)}


def cue_table(trajs: list[dict]) -> dict:
    """Take outcomes split by whether the object's type appeared in an earlier observation (the shortcut's cue)."""
    n = {(c, f): 0 for c in (True, False) for f in (True, False)}
    for e in trajs:
        seen: set[str] = set()
        for s in e["steps"]:
            t = _take_type(s["action"])
            if t is not None:
                n[(t in seen, s["fail"])] += 1
            seen |= _types_in(s["obs"])
    tot = {c: n[(c, True)] + n[(c, False)] for c in (True, False)}
    return {"listed_before": {"n": tot[True], "success": n[(True, False)] / max(tot[True], 1)},
            "not_listed_before": {"n": tot[False], "success": n[(False, False)] / max(tot[False], 1)}}
