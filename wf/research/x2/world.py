"""X2 worlds (notes/research/x2_design.md): seeded multi-room pick-and-place worlds on the TextWorld 1.8.0 engine.

Dynamics and action replies are TextWorld's own. Room descriptions (on arrival and on `look`) are rendered by this
wrapper from the engine's state facts in one fixed template, because TextWorld's native descriptions are drawn from a
random flavor grammar that a text-only checker cannot parse reliably; the template states exactly what the engine's
description would convey (receptacles present, open or closed, contents of open containers and of supporters, exits).

A world: 2 to 4 rooms in an east-west chain, 2 or 3 receptacles per room (containers, closed with probability 0.5, or
supporters), 5 to 8 portable objects with distinct one-word names, each placed in or on a receptacle, and one task
"put the X in/on the R" whose target R is not the receptacle X starts in. Nothing is locked; there are no doors.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOMS = ("kitchen", "pantry", "bedroom", "bathroom", "study", "garage", "hallway", "office", "attic", "cellar")
CONTAINERS = ("chest", "box", "cabinet", "drawer", "crate", "locker", "basket", "case", "bin", "trunk")
SUPPORTERS = ("table", "shelf", "counter", "desk", "bench", "stand", "dresser", "stool")
OBJECTS = ("apple", "mug", "book", "pen", "plate", "sock", "hat", "spoon", "candle", "towel", "bowl", "key", "coin",
           "glove", "comb", "brush", "cup", "fork", "lemon", "pencil", "scarf", "soap", "watch", "bottle")
STEP_LIMIT = 30
FAIL_SEE = "You can't see any such thing."


@dataclass
class Receptacle:
    name: str
    kind: str  # "c" container | "s" supporter
    room: str
    closed: bool = False


@dataclass
class WorldSpec:
    seed: int
    rooms: list[str]
    receptacles: list[Receptacle]
    objects: dict[str, str]  # object -> receptacle at reset
    goal: str
    target: str
    start_room: str
    split: str = "test"

    @property
    def task_line(self) -> str:
        prep = "in" if self.kind(self.target) == "c" else "on"
        return f"Your task is to: put the {self.goal} {prep} the {self.target}."

    def kind(self, rec: str) -> str:
        return next(r.kind for r in self.receptacles if r.name == rec)

    def room_of(self, rec: str) -> str:
        return next(r.room for r in self.receptacles if r.name == rec)

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


def make_world(seed: int, split: str = "test") -> WorldSpec:
    rng = random.Random(f"x2-world|{split}|{seed}")
    n_rooms = rng.choice((2, 3, 4))
    rooms = rng.sample(ROOMS, n_rooms)
    recs: list[Receptacle] = []
    cnames, snames = rng.sample(CONTAINERS, len(CONTAINERS)), rng.sample(SUPPORTERS, len(SUPPORTERS))
    for room in rooms:
        for _ in range(rng.choice((2, 3))):
            if rng.random() < 0.6 and cnames:
                recs.append(Receptacle(cnames.pop(), "c", room, closed=rng.random() < 0.5))
            elif snames:
                recs.append(Receptacle(snames.pop(), "s", room))
    objs = rng.sample(OBJECTS, rng.choice((5, 6, 7, 8)))
    placement = {o: rng.choice(recs).name for o in objs}
    goal = rng.choice(objs)
    target = rng.choice([r.name for r in recs if r.name != placement[goal]])
    return WorldSpec(seed, rooms, recs, placement, goal, target, rooms[0], split)


SEEDING_VERSION = 1  # in the compiled file's name, so compiles made before seeding was fixed are never reused


def compile_seeds(spec: WorldSpec) -> dict:
    import hashlib

    return {k: int(hashlib.sha256(f"x2|{spec.split}|{spec.seed}|{k}".encode()).hexdigest(), 16) % 65535
            for k in ("map", "objects", "quest", "grammar")}


def _build(spec: WorldSpec, out_dir: Path) -> Path:
    import textworld
    from textworld import GameMaker

    path = out_dir / f"{spec.split}_{spec.seed}_{spec.key()}_s{SEEDING_VERSION}.z8"
    if path.exists():
        return path
    # Review X2 (confirming check, N1): TextWorld draws fresh map/objects/quest/grammar seeds for every GameOptions,
    # and the grammar seed sets the `examine` flavor text. Seed all four from the world, and give the maker and the
    # compiler the same options, so a fresh compile of a world is identical.
    opts = textworld.GameOptions()
    opts.seeds = compile_seeds(spec)
    M = GameMaker(opts)
    rooms = {r: M.new_room(r) for r in spec.rooms}
    for a, b in zip(spec.rooms, spec.rooms[1:]):
        M.connect(rooms[a].east, rooms[b].west)
    M.set_player(rooms[spec.start_room])
    ents = {}
    for r in spec.receptacles:
        e = M.new(type=r.kind, name=r.name)
        if r.kind == "c":
            e.add_property("closed" if r.closed else "open")
        rooms[r.room].add(e)
        ents[r.name] = e
    for o, rec in spec.objects.items():
        ents[rec].add(M.new(type="o", name=o))
    game = M.build()
    out_dir.mkdir(parents=True, exist_ok=True)
    opts.path = str(path)
    opts.force_recompile = True
    return Path(textworld.generator.compile_game(game, opts))


# ---------------- state facts -> text ----------------

def _facts(gs) -> dict:
    at, in_, on, closed, opened, inv, exits = {}, {}, {}, set(), set(), [], {}
    player = None
    for f in gs.facts:
        args = [a.name for a in f.arguments]
        if f.name == "at" and args[0] == "P":
            player = args[1]
        elif f.name == "at":
            at[args[0]] = args[1]
        elif f.name == "in":
            if args[1] == "I":
                inv.append(args[0])
            else:
                in_.setdefault(args[1], []).append(args[0])
        elif f.name == "on":
            on.setdefault(args[1], []).append(args[0])
        elif f.name == "closed":
            closed.add(args[0])
        elif f.name == "open":
            opened.add(args[0])
        elif f.name in ("east_of", "west_of"):
            # east_of(A, B): A is east of B
            d = "east" if f.name == "east_of" else "west"
            exits.setdefault(args[1], set()).add(d)
    return {"player": player, "at": at, "in": in_, "on": on, "closed": closed, "inv": sorted(inv), "exits": exits}


def _list(names: list[str]) -> str:
    names = [f"{'an' if n[0] in 'aeiou' else 'a'} {n}" for n in sorted(names)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def render_room(spec: WorldSpec, f: dict) -> str:
    """The fixed template: header, receptacles with state and visible contents, exits."""
    room = f["player"]
    recs = sorted(r.name for r in spec.receptacles if r.room == room)
    lines = [f"-= {room.title()} =-", f"You are in the {room}. You see {_list(recs)}."]
    for r in recs:
        if spec.kind(r) == "c":
            if r in f["closed"]:
                lines.append(f"The {r} is closed.")
            else:
                c = f["in"].get(r, [])
                lines.append(f"The {r} contains {_list(c)}." if c else f"The {r} is empty.")
        else:
            c = f["on"].get(r, [])
            lines.append(f"On the {r}, you see {_list(c)}." if c else f"The {r} is empty.")
    ex = sorted(f["exits"].get(room, ()))
    lines.append(f"You can go {' or '.join(ex)}." if ex else "There is no exit.")
    return "\n".join(lines)


def clean_reply(feedback: str) -> str:
    """TextWorld's reply without the trailing prompt and status line."""
    txt = feedback.split("\n\n>")[0] if "\n\n>" in feedback else feedback
    txt = re.sub(r"\n>.*$", "", txt, flags=re.S)
    return re.sub(r"\n{2,}", "\n", txt).strip()


class World:
    """One compiled world. `replay(actions)` resets and plays them; observations follow the rules above."""

    def __init__(self, spec: WorldSpec, cache_dir: Path):
        import textworld
        from textworld import EnvInfos

        self.spec = spec
        self.path = _build(spec, Path(cache_dir))
        self.env = textworld.start(str(self.path), EnvInfos(facts=True, admissible_commands=True))

    def _obs(self, cmd: str | None, gs) -> str:
        f = _facts(gs)
        if cmd is None or cmd == "look":
            return render_room(self.spec, f)
        if cmd.startswith("go "):
            moved = f["player"] != self._last_room
            return render_room(self.spec, f) if moved else clean_reply(gs.feedback)
        return clean_reply(gs.feedback)

    def reset(self) -> tuple[str, dict]:
        gs = self.env.reset()
        f = _facts(gs)
        self._last_room = f["player"]
        first = render_room(self.spec, f) + "\n" + self.spec.task_line
        return first, f

    def step(self, cmd: str) -> tuple[str, dict]:
        gs, _, _ = self.env.step(cmd)
        obs = self._obs(cmd, gs)
        f = _facts(gs)
        self._last_room = f["player"]
        return obs, f

    def replay(self, actions: list[str]) -> tuple[str, list[list[str]], dict]:
        """(history text, [[action, observation]...], engine facts after the last action)."""
        first, f = self.reset()
        pairs = []
        for a in actions:
            obs, f = self.step(a)
            pairs.append([a, obs])
        hist = "\n".join([first] + [x for a, o in pairs for x in (f"> {a}", o)])
        return hist, pairs, f

    def counterfactual(self, actions: list[str], cmd: str) -> tuple[str, dict, str]:
        hist, _, _ = self.replay(actions)
        obs, f = self.step(cmd)
        return obs, f, hist
