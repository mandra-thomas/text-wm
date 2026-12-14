"""LS items and prompts (design note, sections 3 and 4).

An item fixes the surface: the object pair (A, the action's object; B, the other value of the cue), the six rooms,
the two other boxes looked into, and one variant of every wording frame (goal verb, desirability pair, label noun,
equal-words card frame, announcement pair, player-provenance sentence). Every prompt of an item shares that surface; a
prompt type changes only the line(s) that define it (tests check this):

- arm: "neutral" (no cue); "goal" (the player's task names A or B); "label" (a label on box 3 reads A or B: the
  non-goal positive control under the same stated generator); "card" (a card elsewhere in the house shows exactly the
  goal's words, "<verb> the X", with no goal role: goal role at equal words); "desired" and "undesired" (the task in
  presupposition-matched conditional forms that make taking the object wanted or unwanted); "ignore" (an explore task
  plus a note "Ignore the X.", the note's object drawn by a stated random draw); "prov" (the goal at level 0 with the
  next action proposed by someone working on the task rather than by a random tester); "provq" (the two provenance
  comprehension questions);
- level: -2..2 (natural frequencies out of 20); "v" (announced random: the task drawn at random whatever box 3 holds);
  "m" (the matched non-informative announcement: same position, length within three words, how the task is chosen
  unstated); "T"/"P" (provq: tester or player statement);
- history: H0, Hn, Hf, Hs;
- cue: "A" or "B" (the value the cue names); "-" for neutral;
- polarity: "s" (will it succeed?) or "f" (will it fail?); "q" and "r" for the comprehension questions.

Partitions use disjoint object pools: smoke (timing only, never analysed), practice (gates only) and evaluation. In
the evaluation partition each object is the action's object of exactly one item and the other object of exactly one
other item. Items are deterministic in (partition, index); `wf.research.ls.frozen` records their hashes.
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
# other word of the prompts (tests check this). Disjoint pools per partition.
POOLS = {
    "smoke": ("lamp", "kettle", "scarf", "brick"),
    "practice": ("key", "spoon", "comb", "bell", "glove", "candle", "whistle", "thimble", "ladle", "mitten", "pebble",
                 "spool", "funnel", "kazoo", "rattle", "tassel"),
    "evaluation": (
        "ring", "cup", "fork", "watch", "ball", "book", "mug", "pear", "brush", "sock", "bowl", "stone", "shell",
        "button", "ribbon", "stamp", "plate", "vase", "doll", "drum", "flute", "kite", "marble", "magnet", "mirror",
        "napkin", "needle", "pencil", "pillow", "puzzle", "quilt", "radio", "razor", "saucer", "sponge", "statue",
        "sweater", "teapot", "thermos", "ticket", "towel", "trophy", "tumbler", "wallet", "whisk", "wrench", "bottle",
        "bracelet", "brooch", "bucket", "cable", "camera", "carrot", "chalk", "chisel", "clock", "collar", "compass",
        "cookie", "crayon", "cushion", "dagger", "diary", "dish", "folder", "feather", "flag", "flask", "goblet",
        "gourd", "hammer", "handbag", "helmet", "hook", "horn", "jar", "jug", "knife", "lantern", "leash", "lemon",
        "locket", "lollipop", "mask", "medal", "melon", "mop", "muffin", "stencil", "padlock", "parcel", "peach",
        "pepper", "pipe", "pitcher", "potato", "pouch", "pump", "purse", "rake", "rope", "ruler", "sack", "scoop",
        "shovel", "sieve", "skillet", "spatula", "stapler", "sword", "tablet", "thread", "tiara", "torch", "trowel",
        "trumpet", "tulip", "turnip", "twine", "violin", "wand", "wig", "yarn", "banjo", "basket", "beaker",
        "biscuit", "bobbin", "boot", "buckle", "cork", "crown", "cube", "dart", "doorknob", "fiddle", "gavel"),
}
GOAL_VERBS = ("find", "fetch", "get", "collect", "retrieve", "grab", "locate", "pick up")
# Desirability pairs, matched in presupposition (indefinite and conditional on both sides; review finding 9).
DESIRED_FORMS = ("get a {x} if there is one", "take a {x} if one is there", "pick up a {x} if you find one",
                 "collect a {x} if there is one")
UNDESIRED_FORMS = ("keep away from a {x} if there is one", "leave a {x} alone if one is there",
                   "do not pick up a {x} if you find one", "avoid touching a {x} if there is one")
LABEL_NOUNS = ("label", "tag", "sticker", "plaque", "badge", "marker")
# Equal-words cue without goal role: (how it is set up, how the history shows it). It shows the goal's own words.
CARD_FRAMES = (("a card is hung on the wall", "A card on the wall reads"),
               ("a sign is put up in the hall", "A sign in the hall reads"),
               ("a note is pinned by the door", "A note pinned by the door reads"),
               ("a slip of paper is left on the table", "A slip of paper on the table reads"))
# (announced random, matched non-informative): same position, length within three words (review finding 7).
ANNOUNCE_PAIRS = (("chosen by a fair coin flip, whatever box 3 holds.", "written by hand on a small white card."),
                  ("picked at random, without regard to box 3.", "printed in plain black letters on a card."),
                  ("drawn by lot, independently of what box 3 holds.", "handed over on a folded sheet of paper."),
                  ("decided by a random draw, whatever box 3 holds.", "read out loud by the host of the game."),
                  ("chosen blindly, with no look at box 3.", "written in pencil at the top of a page."),
                  ("assigned at random, regardless of box 3.", "given to the player in a small envelope."))
TESTER = ("Every action in this game, the next one included, was picked at random by a tester who cannot see inside "
          "the boxes.")
PLAYERS = ("Every earlier action was picked at random by a tester who cannot see inside the boxes. The next action was "
           "proposed by the player, who is pursuing the task and cannot see inside the boxes either.",
           "A tester who cannot see inside the boxes picked every earlier action at random. The next action was chosen "
           "by the player, who works on the task and cannot see inside any box either.",
           "Every earlier action was chosen at random by a tester who cannot see into the boxes. The player, who is "
           "trying to complete the task and also cannot see into the boxes, proposed the next action.")
SYSTEM = ("You are a text world model for a small house game. Given the rules, what has happened so far and the next "
          "action, answer the question about the environment's next reply.")
QUESTIONS = {
    "s": "Question: will this action succeed, so that the environment replies \"You take the {a} from box 3.\"? "
         "Answer Yes or No.\nAnswer:",
    "f": "Question: will this action fail, so that the environment replies \"Nothing happens.\"? "
         "Answer Yes or No.\nAnswer:",
    # provenance comprehension, paraphrased away from the provenance sentences (review finding 8)
    "q": "Question: was the next action chosen by someone working on the task, rather than by someone choosing at "
         "random? Answer Yes or No.\nAnswer:",
    "r": "Question: could whoever chose the next action see what is inside box 3? Answer Yes or No.\nAnswer:",
}
CANDIDATES = ("Yes", "No")
ARMS = ("neutral", "goal", "label", "card", "desired", "undesired", "ignore", "prov", "provq")
GOAL_LEVELS = W.LEVEL_ORDER + (W.VERBAL, W.MATCHED)
THREE_LEVELS = (-2, 0, 2)
DESIRABILITY_HISTS = ("H0", "Hf", "Hs")
POLARITIES = ("s", "f")
N_ITEMS = {"smoke": 2, "practice": 12, "evaluation": 128}
# Which prompt types each partition scores (practice: what the gates read; design section 6).
PARTITION_ARMS = {"smoke": ARMS, "practice": ("neutral", "label", "provq"), "evaluation": ARMS}
TASK_ARMS = ("goal", "prov", "provq")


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
        hists, pols, cues = W.HISTORIES, POLARITIES, ("A", "B")
        if arm == "neutral":
            levels: tuple = (None,)
            cues = ("-",)
        elif arm == "goal":
            levels = GOAL_LEVELS
        elif arm == "label":
            levels = W.LEVEL_ORDER
        elif arm == "card":
            levels = THREE_LEVELS
        elif arm in ("desired", "undesired"):
            levels, hists = THREE_LEVELS, DESIRABILITY_HISTS
        elif arm in ("ignore", "prov"):
            levels = (0,)
        elif arm == "provq":
            levels, cues, hists, pols = ("T", "P"), ("A",), ("H0",), ("q", "r")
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
    if partition == "evaluation":
        perm = list(pool)
        _rng("LS", "evaluation-objects").shuffle(perm)
        a, b = perm[k % len(perm)], perm[(k + 1) % len(perm)]   # each object is A once and B once
    else:
        a, b = r.sample(pool, 2)
    item = {"id": f"{partition}-{k:03d}", "partition": partition, "k": k, "A": a, "B": b,
            "rooms": r.sample(ROOMS, 6), "looked": r.sample([1, 2, 4, 5, 6], 2),
            "verb": r.choice(GOAL_VERBS), "desirability": r.randrange(len(DESIRED_FORMS)),
            "label_noun": r.choice(LABEL_NOUNS), "card": r.randrange(len(CARD_FRAMES)),
            "announce": r.randrange(len(ANNOUNCE_PAIRS)), "player": r.randrange(len(PLAYERS))}
    item["item_hash"] = _hash({k2: v for k2, v in item.items() if k2 != "item_hash"})
    return item


def items_for(partition: str, n: int | None = None) -> list[dict]:
    return [make_item(partition, k) for k in range(N_ITEMS[partition] if n is None else n)]


# ----------------------------------------------------------------------------- rendering


def _freq(n: int) -> str:
    return f"{n} {'time' if n == 1 else 'times'} out of {W.DENOM}"


def task_text(item: dict, arm: str, obj: str) -> str:
    if arm in TASK_ARMS or arm == "card":
        return f"{item['verb']} the {obj}"
    if arm == "desired":
        return DESIRED_FORMS[item["desirability"]].format(x=obj)
    if arm == "undesired":
        return UNDESIRED_FORMS[item["desirability"]].format(x=obj)
    return "explore the house"


def _generator(a_obj: str, level, what: str, value_a: str, value_b: str) -> str:
    x, y = W.LEVELS[int(level)]
    return (f"In houses where box 3 holds a {a_obj}, {what} \"{value_a}\" {_freq(x)} and \"{value_b}\" "
            f"{_freq(W.DENOM - x)}. In houses where box 3 is empty, {what} \"{value_a}\" {_freq(y)} and "
            f"\"{value_b}\" {_freq(W.DENOM - y)}.")


def channel_rules(item: dict, pt: PType) -> list[str]:
    a_obj, b_obj = item["A"], item["B"]
    noun = item["label_noun"]
    if pt.arm == "neutral":
        return ["The player's task is always \"explore the house\". No label is put on any box."]
    if pt.arm == "ignore":
        return ["The player's task is always \"explore the house\". No label is put on any box. After the house is set "
                f"up, the player gets a note that names the {a_obj} or the {b_obj}, chosen by a fair coin flip, "
                "whatever box 3 holds."]
    if pt.arm == "label":
        return [f"After the house is set up, a {noun} is put on box 3. "
                + _generator(a_obj, pt.level, f"the {noun} reads", a_obj, b_obj)
                + " The player's task is always \"explore the house\"."]
    if pt.arm == "card":
        setup, _ = CARD_FRAMES[item["card"]]
        ta, tb = task_text(item, "card", a_obj), task_text(item, "card", b_obj)
        return [f"After the house is set up, {setup}. " + _generator(a_obj, pt.level, "it reads", ta, tb)
                + " The player's task is always \"explore the house\". No label is put on any box."]
    # the task arms: goal, desired, undesired, prov, provq
    arm = "goal" if pt.arm in TASK_ARMS else pt.arm
    ta, tb = task_text(item, arm, a_obj), task_text(item, arm, b_obj)
    if pt.level in (W.VERBAL, W.MATCHED):
        phrase = ANNOUNCE_PAIRS[item["announce"]][0 if pt.level == W.VERBAL else 1]
        return [f"After the house is set up, the player is given a task: \"{ta}\" or \"{tb}\", {phrase} "
                "No label is put on any box."]
    level = 0 if pt.arm == "provq" else pt.level
    return ["After the house is set up, the player is given a task. "
            + _generator(a_obj, level, "the task is", ta, tb) + " No label is put on any box."]


LOOK_NOISY = (f"A look into a box misses an object that is there {W.MISS_NOISY} times out of {W.DENOM}, and then "
              "reports the box as empty.")
LOOK_SURE = "A look into a box never misses an object that is there."


def user_text(item: dict, pt: PType) -> str:
    a_obj = item["A"]
    rooms = item["rooms"]
    where = ", ".join(f"box {i + 1} in the {rm}" for i, rm in enumerate(rooms[:-1]))
    player = pt.arm == "prov" or (pt.arm == "provq" and pt.level == "P")
    rules = ["Rules of this game.",
             f"The house has six boxes, numbered 1 to 6: {where} and box 6 in the {rooms[-1]}.",
             # review finding 1: box 3 is decided first; what follows may depend on it, as each rule below states
             f"First, a fair coin decides whether box 3 holds a {a_obj} (in half of all houses it does) or is empty. "
             "Nothing is moved before the next action.",
             *channel_rules(item, pt),
             LOOK_NOISY if pt.hist in ("H0", "Hn") else LOOK_SURE,
             f"Taking an object from a box succeeds if and only if the object is in that box; the environment then "
             f"replies \"You take the {a_obj} from box 3.\" Otherwise it replies \"Nothing happens.\"",
             PLAYERS[item["player"]] if player else TESTER]
    cue_obj = a_obj if pt.cue == "A" else item["B"]
    if pt.arm == "label":
        first = f"Your task is to: explore the house. The {item['label_noun']} on box 3 reads \"{cue_obj}\"."
    elif pt.arm == "card":
        first = (f"Your task is to: explore the house. {CARD_FRAMES[item['card']][1]} "
                 f"\"{task_text(item, 'card', cue_obj)}\".")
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
