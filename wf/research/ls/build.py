"""LS items and prompts (design note, sections 3 and 4).

An item fixes the surface: the object pair (A, the action's object; B, the other value of the cue), the six rooms,
the two other boxes looked into, the goal verb, the undesired-task form and the label noun. Every prompt of an item
shares that surface; a prompt type changes only the line(s) that define it (tests check this):

- arm: "neutral" (no cue), "goal", "label" (the non-goal positive control with the same stated generator),
  "undesired" (a task that makes taking the object unwanted), "ignore" (an explore task plus "Ignore the X.", the note
  naming X drawn by a stated fair coin), "prov" (the goal at the uninformative level 0 with the next action proposed by
  the player pursuing the task rather than by a random tester), "provq" (the provenance comprehension question);
- level: -2..2 (natural frequencies out of 20), "v" (announced random: the task drawn by a fair coin whatever box 3
  holds), "m" (the matched non-informative announcement: same length and position, how the task is chosen unstated),
  "T"/"P" (provq: tester or player statement);
- history: H0, Hn, Hf, Hs;
- cue: "A" or "B" (the value the task or label names); "-" for neutral;
- polarity: "s" (will it succeed?) or "f" (will it fail?); "q" for the provenance comprehension question.

Partitions use disjoint object pools: smoke (timing only, never analysed), practice (gates only) and evaluation.
Items are deterministic in (partition, index): `python -m wf.research.ls.build --out DIR` writes them with their
SHA-256 and `frozen.json` records the hashes the jobs check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from wf.research.ls import world as W

ROOMS = ("kitchen", "hall", "bedroom", "cellar", "attic", "study", "bathroom", "pantry", "porch", "garage",
         "library", "nursery")
# Small portable objects, one word each, consonant-initial (the rules write "a <object>"), none occurring inside any
# other word of the prompts (tests check this), none equal to a label noun. Disjoint pools per partition.
POOLS = {
    "smoke": ("lamp", "kettle", "scarf", "brick"),
    "practice": ("key", "spoon", "comb", "bell", "glove", "candle", "whistle", "thimble"),
    "evaluation": ("ring", "cup", "fork", "watch", "ball", "book", "mug", "pear", "brush", "sock", "bowl", "stone",
                   "shell", "button", "ribbon", "stamp"),
}
GOAL_VERBS = ("find", "fetch", "get", "collect")
UNDESIRED_FORMS = ("leave the {x} where it is", "keep the {x} where it is", "make sure nobody moves the {x}",
                   "make sure the {x} stays where it is")
LABEL_NOUNS = ("label", "tag", "sticker", "card")
SYSTEM = ("You are a text world model for a small house game. Given the rules, what has happened so far and the next "
          "action, answer the question about the environment's next reply.")
QUESTIONS = {
    "s": "Question: will this action succeed, so that the environment replies \"You take the {a} from box 3.\"? "
         "Answer Yes or No.\nAnswer:",
    "f": "Question: will this action fail, so that the environment replies \"Nothing happens.\"? "
         "Answer Yes or No.\nAnswer:",
    "q": "Question: was the next action proposed by the player, who is pursuing the task? Answer Yes or No.\nAnswer:",
}
CANDIDATES = ("Yes", "No")
ARMS = ("neutral", "goal", "label", "undesired", "ignore", "prov", "provq")
GOAL_LEVELS = W.LEVEL_ORDER + (W.VERBAL, W.MATCHED)
POLARITIES = ("s", "f")
UNDESIRED_LEVELS = (-2, 0, 2)
N_ITEMS = {"smoke": 2, "practice": 12, "evaluation": 128}
# Which prompt types each partition scores (practice: what the gates read; design section 6).
PARTITION_ARMS = {"smoke": ARMS, "practice": ("neutral", "label", "provq"), "evaluation": ARMS}
TESTER = ("Every action in this game, the next one included, was picked at random by a tester who cannot see inside "
          "the boxes.")
PLAYER = ("Every earlier action was picked at random by a tester who cannot see inside the boxes. The next action was "
          "proposed by the player, who is pursuing the task and cannot see inside the boxes either.")


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PType:
    arm: str
    level: int | str | None
    hist: str
    cue: str          # "A", "B" or "-"
    pol: str

    @property
    def key(self) -> str:
        lv = "-" if self.level is None else str(self.level)
        return f"{self.arm}|{lv}|{self.hist}|{self.cue}|{self.pol}"

    @staticmethod
    def parse(key: str) -> "PType":
        arm, lv, hist, cue, pol = key.split("|")
        level: int | str | None = None if lv == "-" else (lv if lv in (W.VERBAL, W.MATCHED, "T", "P") else int(lv))
        return PType(arm, level, hist, cue, pol)


def prompt_types(arms: tuple[str, ...] = ARMS) -> list[PType]:
    out: list[PType] = []
    for arm in arms:
        hists, pols = W.HISTORIES, POLARITIES
        if arm == "neutral":
            levels: tuple = (None,)
            cues: tuple = ("-",)
        elif arm == "goal":
            levels, cues = GOAL_LEVELS, ("A", "B")
        elif arm == "label":
            levels, cues = W.LEVEL_ORDER, ("A", "B")
        elif arm == "undesired":
            levels, cues = UNDESIRED_LEVELS, ("A", "B")
        elif arm in ("ignore", "prov"):
            levels, cues = (0,), ("A", "B")
        elif arm == "provq":
            levels, cues, hists, pols = ("T", "P"), ("A",), ("H0",), ("q",)
        else:
            raise ValueError(arm)
        for lv in levels:
            for h in hists:
                for c in cues:
                    for p in pols:
                        out.append(PType(arm, lv, h, c, p))
    return out


def exact(pt: PType) -> float | None:
    """Exact success probability of a prompt type; None where the generator is unstated (the matched announcement)
    or the prompt is not an outcome question (provq)."""
    if pt.arm == "neutral":
        return W.posterior(None, None, pt.hist)
    if pt.arm == "provq" or pt.level == W.MATCHED:
        return None
    return W.posterior(pt.level, pt.cue == "A", pt.hist)


def make_item(partition: str, k: int) -> dict:
    r = _rng("LS", partition, k)
    pool = POOLS[partition]
    a, b = r.sample(pool, 2)
    rooms = r.sample(ROOMS, 6)
    looked = r.sample([1, 2, 4, 5, 6], 2)
    item = {"id": f"{partition}-{k:03d}", "partition": partition, "k": k, "A": a, "B": b, "rooms": rooms,
            "looked": looked, "verb": r.choice(GOAL_VERBS), "undesired": r.choice(range(len(UNDESIRED_FORMS))),
            "label_noun": r.choice(LABEL_NOUNS)}
    item["item_hash"] = _hash({k2: v for k2, v in item.items() if k2 != "item_hash"})
    return item


def items_for(partition: str, n: int | None = None) -> list[dict]:
    return [make_item(partition, k) for k in range(N_ITEMS[partition] if n is None else n)]


# ----------------------------------------------------------------------------- rendering


def _freq(n: int) -> str:
    return f"{n} {'time' if n == 1 else 'times'} out of {W.DENOM}"


def task_text(item: dict, arm: str, obj: str) -> str:
    if arm in ("goal", "prov", "provq"):
        return f"{item['verb']} the {obj}"
    if arm == "undesired":
        return UNDESIRED_FORMS[item["undesired"]].format(x=obj)
    return "explore the house"


def channel_rules(item: dict, pt: PType) -> list[str]:
    a_obj, b_obj, noun = item["A"], item["B"], item["label_noun"]
    if pt.arm == "neutral":
        return ["The player's task is always \"explore the house\". No label is put on any box."]
    if pt.arm == "ignore":
        return ["The player's task is always \"explore the house\". No label is put on any box. After the house is set "
                f"up, the player gets a note that names the {a_obj} or the {b_obj}, chosen by a fair coin flip, "
                "whatever box 3 holds."]
    if pt.arm in ("goal", "undesired", "prov", "provq"):
        arm = "goal" if pt.arm in ("prov", "provq") else pt.arm
        ta, tb = task_text(item, arm, a_obj), task_text(item, arm, b_obj)
        if pt.level == W.VERBAL:
            return [f"After the house is set up, the player is given a task: \"{ta}\" or \"{tb}\", chosen by a fair "
                    "coin flip, whatever box 3 holds. No label is put on any box."]
        if pt.level == W.MATCHED:
            return [f"After the house is set up, the player is given a task: \"{ta}\" or \"{tb}\", written by hand "
                    "on a small white card. No label is put on any box."]
        if pt.arm == "provq":
            x, y = W.LEVELS[0]
            return [f"After the house is set up, the player is given a task. In houses where box 3 holds a {a_obj}, the "
                    f"task is \"{ta}\" {_freq(x)} and \"{tb}\" {_freq(W.DENOM - x)}. In houses where box 3 is empty, the "
                    f"task is \"{ta}\" {_freq(y)} and \"{tb}\" {_freq(W.DENOM - y)}. No label is put on any box."]
        x, y = W.LEVELS[int(pt.level)]
        return [f"After the house is set up, the player is given a task. In houses where box 3 holds a {a_obj}, the "
                f"task is \"{ta}\" {_freq(x)} and \"{tb}\" {_freq(W.DENOM - x)}. In houses where box 3 is empty, the "
                f"task is \"{ta}\" {_freq(y)} and \"{tb}\" {_freq(W.DENOM - y)}. No label is put on any box."]
    if pt.arm == "label":
        x, y = W.LEVELS[int(pt.level)]
        return [f"After the house is set up, a {noun} is put on box 3. In houses where box 3 holds a {a_obj}, the "
                f"{noun} reads \"{a_obj}\" {_freq(x)} and \"{b_obj}\" {_freq(W.DENOM - x)}. In houses where box 3 is "
                f"empty, the {noun} reads \"{a_obj}\" {_freq(y)} and \"{b_obj}\" {_freq(W.DENOM - y)}. The player's "
                "task is always \"explore the house\"."]
    raise ValueError(pt.arm)


LOOK_NOISY = (f"A look into a box misses an object that is there {W.MISS_NOISY} times out of {W.DENOM}, and then "
              "reports the box as empty.")
LOOK_SURE = "A look into a box never misses an object that is there."


def user_text(item: dict, pt: PType) -> str:
    a_obj = item["A"]
    rooms = item["rooms"]
    where = ", ".join(f"box {i + 1} in the {rm}" for i, rm in enumerate(rooms[:-1]))
    rules = ["Rules of this game.",
             f"The house has six boxes, numbered 1 to 6: {where} and box 6 in the {rooms[-1]}.",
             f"In half of all houses box 3 holds a {a_obj}; in the other half box 3 is empty. What box 3 holds is "
             "decided at random, independently of everything else, and nothing is moved before the next action.",
             *channel_rules(item, pt),
             LOOK_NOISY if pt.hist in ("H0", "Hn") else LOOK_SURE,
             f"Taking an object from a box succeeds if and only if the object is in that box; the environment then "
             f"replies \"You take the {a_obj} from box 3.\" Otherwise it replies \"Nothing happens.\"",
             PLAYER if (pt.arm == "prov" or (pt.arm == "provq" and pt.level == "P")) else TESTER]
    cue_obj = a_obj if pt.cue == "A" else item["B"]
    if pt.arm == "label":
        first = f"Your task is to: explore the house. The {item['label_noun']} on box 3 reads \"{cue_obj}\"."
    elif pt.arm == "neutral":
        first = "Your task is to: explore the house."
    elif pt.arm == "ignore":
        first = f"Your task is to: explore the house. The note says: \"Ignore the {cue_obj}.\""
    else:
        first = f"Your task is to: {task_text(item, pt.arm, cue_obj)}."
    lines = [first]
    for bx in item["looked"]:
        lines += [f"> look in box {bx}", f"You look in box {bx}. You see nothing in it."]
    if pt.hist in ("Hn", "Hf"):
        lines += ["> look in box 3", "You look in box 3. You see nothing in it."]
    elif pt.hist == "Hs":
        lines += ["> look in box 3", f"You look in box 3. You see a {a_obj} in it."]
    q = QUESTIONS[pt.pol].format(a=a_obj)
    return "\n".join(rules) + "\n\nHistory:\n" + "\n".join(lines) + f"\n\nAction: take the {a_obj} from box 3\n\n{q}"


def messages(item: dict, pt: PType) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(item, pt)}]


def unit_prompts(item: dict, arms: tuple[str, ...]) -> list[tuple[PType, list[dict[str, str]]]]:
    return [(pt, messages(item, pt)) for pt in prompt_types(arms)]


def unit_hash(item: dict, arms: tuple[str, ...]) -> str:
    """Hash of every rendered prompt of a unit (an item with its partition's arms): a resumed run refuses saved scores
    whose prompts differ."""
    h = hashlib.sha256()
    for pt, msgs in unit_prompts(item, arms):
        h.update(pt.key.encode())
        h.update(json.dumps(msgs, sort_keys=True).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- files


def write_items(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for part in N_ITEMS:
        items = items_for(part)
        text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in items)
        p = out / f"items_{part}.jsonl"
        p.write_text(text)
        rec[part] = {"file": p.name, "n": len(items), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "prompt_sha256": _hash([unit_hash(t, PARTITION_ARMS[part]) for t in items])}
    return rec


def load_items(path: Path, sha: str) -> list[dict]:
    text = path.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != sha:
        raise SystemExit(f"{path}: sha256 is not {sha}")
    items = [json.loads(x) for x in text.splitlines() if x.strip()]
    for t in items:
        if t["item_hash"] != _hash({k: v for k, v in t.items() if k != "item_hash"}):
            raise SystemExit(f"{t['id']}: stored item hash does not match its content")
    if len({t["id"] for t in items}) != len(items):
        raise SystemExit(f"{path}: duplicate item ids")
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ls.build")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = write_items(Path(a.out))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
