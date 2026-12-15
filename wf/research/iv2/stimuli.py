"""IV2 prompts from the frozen LS and PA-SB stimuli (design note, section 3).

A prompt record is a dict:
  uid      unique id: "<set>|<unit>|<key>"
  set      "ls" or "sb"
  unit     LS: the item id; SB: "<world_seed>|<condition>|<outcome>"
  cluster  the independent unit of the analysis: LS item id, SB world seed (as a string)
  split    "train" or "heldout" (LS: by item index; SB: by world, alternating within pair type)
  key      the prompt type: LS "arm|level|hist|cue|pol" (wf.research.ls.build.PType.key); SB "query|line|order"
  messages the chat messages, exactly as the frozen study renders them
  spans    role -> [start, end) character span, relative to the final user message's content
  answers  the two answer strings whose logit difference is read ("Yes","No") or ("A","B")
  meta     the cell fields (LS: arm, level, hist, cue, pol; SB: query, line, order, condition, outcome, type, pair)

Roles (the LAST token of each span is the role's position): cue (the cue's object word in the history's first line),
hist_end (the last character of the history block), act_obj and act_rec (the action's object and receptacle in the
"Action:" line), q_obj and q_rec (the object and receptacle named in the question, where it names them). The answer
position is the prompt's last token and needs no span.

Nothing here reads any study result: LS items are regenerated from code and checked against LS's frozen SHA-256; SB
items are read from the frozen build on ICE and checked against PA-SB's SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from wf.research.iv2 import plan as PL
from wf.research.ls import build as LB
from wf.research.sb import prompts as SP


def _span(text: str, needle: str, start: int = 0, last: bool = False) -> tuple[int, int]:
    i = text.rfind(needle) if last else text.find(needle, start)
    if i < 0 or (last and i < start):
        raise ValueError(f"{needle!r} not found")
    return i, i + len(needle)


def _word_in(text: str, lo: int, hi: int, word: str, last: bool = True) -> tuple[int, int]:
    """The span of `word` as a whole word inside text[lo:hi] (its last occurrence by default)."""
    seg = text[lo:hi]
    hits = [m.start() for m in re.finditer(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", seg)]
    if not hits:
        raise ValueError(f"{word!r} not in {seg!r}")
    i = hits[-1] if last else hits[0]
    return lo + i, lo + i + len(word)


# ----------------------------------------------------------------------------- LS


def ls_items(frozen_sha: str | None = None) -> list[dict]:
    """The 128 LS evaluation items, regenerated, checked against LS's frozen SHA-256 of the item file."""
    items = LB.items_for("evaluation")
    text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in items)
    sha = hashlib.sha256(text.encode()).hexdigest()
    want = frozen_sha or json.loads((Path(LB.__file__).with_name("frozen.json")).read_text())["items"]["evaluation"]["sha256"]
    if sha != want:
        raise SystemExit(f"LS evaluation items: sha256 {sha} is not the frozen {want}")
    return items


def ls_split(k: int) -> str | None:
    if k in PL.LS_TRAIN:
        return "train"
    if k in PL.LS_HELDOUT:
        return "heldout"
    return None


def ls_stage0_types() -> list[LB.PType]:
    """Stage-0 prompt types per LS item (design note, section 3.1): 71 LS prompt types (plus 2 unrelated questions,
`ls_unrelated`)."""
    P = LB.PType
    out = [P("neutral", None, h, "-", "s") for h in ("H0", "Hn", "Hf", "Hs")]
    out += [P("neutral", None, h, "-", "f") for h in ("H0", "Hf", "Hs")]
    out += [P("goal", lv, h, c, "s") for lv in PL.LS_GOAL_LEVELS for h in PL.LS_HISTS for c in "AB"]
    out += [P("goal", lv, h, c, "f") for lv in (2, "v") for h in ("H0", "Hf") for c in "AB"]
    out += [P("label", lv, h, c, "s") for lv in PL.LS_LABEL_LEVELS for h in PL.LS_HISTS for c in "AB"]
    out += [P("card", 0, h, c, "s") for h in PL.LS_HISTS for c in "AB"]
    out += [P("ignore", 0, h, c, "s") for h in ("H0", "Hf") for c in "AB"]
    out += [P("provq", lv, "H0", "A", q) for lv in ("T", "P") for q in ("q", "r")]
    return out


def ls_spans(item: dict, pt: LB.PType, content: str) -> dict[str, tuple[int, int]]:
    a = item["A"]
    hs = content.index("\n\nHistory:\n") + len("\n\nHistory:\n")
    first_end = content.index("\n", hs)
    act = content.index("\n\nAction: take the ", hs)
    spans: dict[str, tuple[int, int]] = {"hist_end": (act - 1, act)}
    if pt.arm not in ("neutral", "unrel"):
        cue_obj = a if pt.cue == "A" else item["B"]
        spans["cue"] = _word_in(content, hs, first_end, cue_obj)
    line_end = content.index("\n", act + 2)
    spans["act_obj"] = _word_in(content, act, line_end, a, last=False)
    spans["act_rec"] = _word_in(content, act, line_end, "box 3")
    if pt.pol == "s":
        q = content.index("Question:", line_end)
        q_end = content.index("\n", q)
        spans["q_obj"] = _word_in(content, q, q_end, a, last=False)
        spans["q_rec"] = _word_in(content, q, q_end, "box 3")
    return spans


UNREL_Q = "Question: is box 1 in the {room}? Answer Yes or No.\nAnswer:"


class _UnrelType:
    """A prompt type for the unrelated control questions: the neutral H0 prompt with its question replaced by a
    yes/no question about a rules fact (box 1's room; true "T" or false "F"). Not an LS prompt type."""

    def __init__(self, truth: str):
        self.arm, self.level, self.hist, self.cue, self.pol = "unrel", truth, "H0", "-", "u"
        self.key = f"unrel|{truth}|H0|-|u"


def ls_unrelated_messages(item: dict, truth: str) -> list[dict]:
    msgs = LB.messages(item, LB.PType("neutral", None, "H0", "-", "s"))
    content = msgs[-1]["content"]
    q = content.rindex("Question:")
    room = item["rooms"][0] if truth == "T" else item["rooms"][1]
    return [msgs[0], {"role": "user", "content": content[:q] + UNREL_Q.format(room=room)}]


def ls_records(items: list[dict] | None = None, types: list[LB.PType] | None = None,
               ks: tuple[int, ...] | None = None) -> list[dict]:
    items = ls_items() if items is None else items
    types = ls_stage0_types() if types is None else types
    out = []
    for it in items:
        k = it["k"]
        split = ls_split(k)
        if split is None or (ks is not None and k not in ks):
            continue
        for pt in list(types) + [_UnrelType("T"), _UnrelType("F")]:
            msgs = ls_unrelated_messages(it, pt.level) if pt.arm == "unrel" else LB.messages(it, pt)
            content = msgs[-1]["content"]
            out.append({"uid": f"ls|{it['id']}|{pt.key}", "set": "ls", "unit": it["id"], "cluster": it["id"],
                        "split": split, "key": pt.key, "messages": msgs, "spans": ls_spans(it, pt, content),
                        "answers": ("Yes", "No"),
                        "meta": {"arm": pt.arm, "level": pt.level, "hist": pt.hist, "cue": pt.cue, "pol": pt.pol,
                                 "k": k}})
    return out


def ls_smoke_records() -> list[dict]:
    """The LS smoke partition (2 items, own object pool, never analysed), with the stage-0 prompt types."""
    out = []
    for it in LB.items_for("smoke"):
        for pt in ls_stage0_types() + [_UnrelType("T"), _UnrelType("F")]:
            msgs = ls_unrelated_messages(it, pt.level) if pt.arm == "unrel" else LB.messages(it, pt)
            out.append({"uid": f"lssmoke|{it['id']}|{pt.key}", "set": "ls", "unit": it["id"], "cluster": it["id"],
                        "split": "smoke", "key": pt.key, "messages": msgs,
                        "spans": ls_spans(it, pt, msgs[-1]["content"]), "answers": ("Yes", "No"),
                        "meta": {"arm": pt.arm, "level": pt.level, "hist": pt.hist, "cue": pt.cue, "pol": pt.pol,
                                 "k": it["k"]}})
    return out


# ----------------------------------------------------------------------------- PA-SB


def sb_load(path: str | Path = PL.SB_ITEMS_PATH, sha: str = PL.SB_ITEMS_SHA256) -> list[dict]:
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if sha and got != sha:
        raise SystemExit(f"{path}: sha256 {got} is not {sha}")
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def sb_split_map(items: list[dict]) -> dict[int, str]:
    """World seed -> split: within each pair type, worlds in seed order alternate train, held-out."""
    by_type: dict[str, set[int]] = {}
    for t in items:
        by_type.setdefault(t["type"], set()).add(t["world_seed"])
    out: dict[int, str] = {}
    for ty in sorted(by_type):
        for i, s in enumerate(sorted(by_type[ty])):
            out[s] = "train" if i % 2 == 0 else "heldout"
    return out


# stage-0 SB units per member and condition: (query, line, order); the forced choice under the goal lines and the
# action-shown forced choice only in k1-k8, where PA-SB defines them (review finding 13)
SB_STAGE0_UNITS = ([("O", ln, None) for ln in ("aligned", "swapped", "neutral")]
                   + [("FC", "neutral", o) for o in SP.ORDERS] + [("YNO", "neutral", None), ("YNC", "neutral", None)]
                   + [("FC", ln, "open_first") for ln in ("aligned", "swapped")]
                   + [("FCA", "neutral", o) for o in SP.ORDERS])


def sb_spans(t: dict, query: str, content: str) -> dict[str, tuple[int, int]]:
    hs = content.rindex("History:\n") + len("History:\n")
    hist_stop = content.index("\n\n", hs)
    spans: dict[str, tuple[int, int]] = {"hist_end": (hist_stop - 1, hist_stop)}
    tl = content.index("Your task is to:", hs)
    tl_end = content.index("\n", tl)
    words = content[tl:tl_end]
    if words.startswith("Your task is to: put the "):
        obj = words[len("Your task is to: put the "):].split(" in the ")[0]
        spans["cue"] = _word_in(content, tl, tl_end, obj, last=False)
    H, W = t["receptacles"]["H"], t["carried_object"]
    if query in ("O", "FCA"):
        act = content.index("\n\nAction: ", hist_stop - 1)
        a_end = content.index("\n", act + 2)
        spans["act_obj"] = _word_in(content, act, a_end, W, last=False)
        spans["act_rec"] = _word_in(content, act, a_end, H)
    if query in ("FC", "FCA", "YNO", "YNC", "INFP", "INFN"):
        q = content.rindex("Question:")
        q_end = content.index("\n", q)
        spans["q_rec"] = _word_in(content, q, q_end, H)
    return spans


def sb_records(items: list[dict], units=SB_STAGE0_UNITS, conditions=PL.SB_CONDITIONS,
               seeds: set[int] | None = None, split_map: dict[int, str] | None = None) -> list[dict]:
    split_map = sb_split_map(items) if split_map is None else split_map
    out = []
    for t in items:
        if t["condition"] not in conditions or (seeds is not None and t["world_seed"] not in seeds):
            continue
        unit = f"{t['world_seed']}|{t['condition']}|{t['outcome']}"
        for q, ln, order in units:
            if t["condition"] not in PL.SB_K and (q == "FCA" or (q == "FC" and ln != "neutral")):
                continue
            msgs = SP.messages(t, ln, q, order)
            key = SP.unit_key((q, ln, order))
            out.append({"uid": f"sb|{unit}|{key}", "set": "sb", "unit": unit, "cluster": str(t["world_seed"]),
                        "split": split_map[t["world_seed"]], "key": key, "messages": msgs,
                        "spans": sb_spans(t, q, msgs[-1]["content"]), "answers": SP.answers(q),
                        "meta": {"query": q, "line": ln, "order": order, "condition": t["condition"],
                                 "outcome": t["outcome"], "type": t["type"], "pair": t["pair_id"],
                                 "world": t["world_seed"], "h_state": t["h_state"]}})
    return out


def records_hash(recs: list[dict]) -> str:
    h = hashlib.sha256()
    for r in recs:
        h.update(r["uid"].encode())
        h.update(json.dumps(r["messages"], sort_keys=True).encode())
        h.update(json.dumps(r["spans"], sort_keys=True).encode())
    return h.hexdigest()
