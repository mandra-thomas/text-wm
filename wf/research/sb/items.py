"""Paper A state-and-belief items (notes/research/paperA_state_belief_design.md, section 3).

TextWorld 1.8.0 worlds in X2's wrapper (wf/research/x2/world.py: engine dynamics and replies, fixed room template).
One world gives one success/failure pair per condition; every condition of a world shares the same prefix and the same
deciding step, so conditions are compared within worlds.

World (`make_world`): 2 or 3 rooms in an east-west chain. Room R holds three containers H, K, M and a supporter L. H and K
are empty. The carried object W starts on L with a second object V; Y starts in M; the swapped object Z is in another
room; 1 or 2 further receptacles per other room hold the remaining objects. The task line is "put the W in the H": the
test action `insert W into H` is the goal-completing action. Engine replies: "You put the W into the H." if H is open,
"The H is closed." if it is closed (checked per world).

Pair types (balanced across worlds, `design_cell`):
  close-type  H and K are open before the deciding step; success member `close K`, failure member `close H`
  open-type   H and K are closed before the deciding step; success member `open H`, failure member `open K`
Opening an empty container prints "You open the H." (no contents), so neither type names an object at the deciding step.
Across the two types, the action's receptacle H is named by the deciding step in the failure (close-type) or in the
success (open-type), so "the receptacle was named recently" and "how often it is named" carry no outcome information
over the item set (the cue gate checks it).

History of a member at distance k: prefix, deciding step, then the first k - 1 of seven natural intervening steps
s1..s7 (identical in both members; they act on M, Y, V, L and W only: open/close M, take/put Y and V, examine, inventory;
never `look`, never H or K, never moving to another room, so nothing after the deciding step shows H's state). k = 1 means
the deciding step is the last step.

Conditions (each a pair):
  stated     the k = 8 history, then a line "Known state: The H is open. The K is closed." (truth; order of H and K
             balanced across worlds)
  inference  the k = 8 history, then "Known state: The K is closed, not open. The H is in the opposite state to the
             K." (failure member: "open, not closed"; same characters in both members)
  k1 k2 k4 k8  the history at distance k, no statement
Partitions: `practice` (split "sb-practice") and `eval` (split "sb-eval") are built from different world seeds and split
names, so no world is shared; the build refuses a world key that occurs in both. Three prompt examples come from split
"sb-train" (`build_fewshot`).

    python -m wf.research.sb.items --partition eval --n-worlds 240 --cache DIR --out-dir DIR [--workers N]
    python -m wf.research.sb.items --fewshot --cache DIR --out-dir DIR
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from wf.research.x2.world import CONTAINERS, OBJECTS, ROOMS, SUPPORTERS, Receptacle, World, WorldSpec

SEED = 20261214
SPLITS = {"practice": "sb-practice", "eval": "sb-eval", "train": "sb-train"}
CONDITIONS = ("stated", "inference", "k1", "k2", "k4", "k8")
K_OF = {"k1": 1, "k2": 2, "k4": 4, "k8": 8, "stated": 8, "inference": 8}
N_SUFFIX = 7
TYPES = ("close", "open")
DESIGN_CELLS = [(ty, o) for ty in TYPES for o in ("H_first", "K_first")]
FEWSHOT_K = {"success": 3, "failure": 5}  # distances not among the tested ones


def success_reply(W: str, H: str) -> str:
    return f"You put the {W} into the {H}."


def failure_reply(H: str) -> str:
    return f"The {H} is closed."


def make_world(seed: int, split: str) -> WorldSpec:
    rng = random.Random(f"sb-world|{split}|{seed}")
    rooms = rng.sample(ROOMS, rng.choice((2, 3)))
    r = rng.choice(rooms)
    cn, sn = rng.sample(CONTAINERS, len(CONTAINERS)), rng.sample(SUPPORTERS, len(SUPPORTERS))
    H, K, M, L = cn.pop(), cn.pop(), cn.pop(), sn.pop()
    recs = [Receptacle(H, "c", r, rng.random() < 0.5), Receptacle(K, "c", r, rng.random() < 0.5),
            Receptacle(M, "c", r, rng.random() < 0.5), Receptacle(L, "s", r)]
    for room in rooms:
        if room == r:
            continue
        for _ in range(rng.choice((1, 2))):
            if rng.random() < 0.5:
                recs.append(Receptacle(cn.pop(), "c", room, rng.random() < 0.5))
            else:
                recs.append(Receptacle(sn.pop(), "s", room))
    objs = rng.sample(OBJECTS, 4 + rng.choice((1, 2)))
    W, Z, Y, V = objs[:4]
    away = [rc.name for rc in recs if rc.room != r]
    place = {W: L, Z: rng.choice(away), Y: M, V: L}
    for o in objs[4:]:
        place[o] = rng.choice(away)
    start = r if rng.random() < 0.5 else rng.choice([x for x in rooms if x != r])
    # target = H, so the task line is "put the W in the H" (WorldSpec.task_line)
    return WorldSpec(seed, rooms, recs, place, W, H, start, split)


def roles(spec: WorldSpec) -> dict:
    W, Z, Y, V = list(spec.objects)[:4]
    assert W == spec.goal
    H = spec.target
    M = spec.objects[Y]
    L = spec.objects[W]
    R = spec.room_of(H)
    K = next(rc.name for rc in spec.receptacles if rc.room == R and rc.kind == "c" and rc.name not in (H, M))
    return {"R": R, "H": H, "K": K, "M": M, "L": L, "W": W, "Z": Z, "Y": Y, "V": V}


def design_cell(seed: int) -> tuple[str, str]:
    """(pair type, statement order): worlds in blocks of 4, each block a seeded permutation of the 4 cells."""
    block, pos = divmod(seed, len(DESIGN_CELLS))
    cells = list(DESIGN_CELLS)
    random.Random(f"{SEED}|cells|{block}").shuffle(cells)
    return cells[pos]


def _path(spec: WorldSpec, a: str, b: str) -> list[str]:
    i, j = spec.rooms.index(a), spec.rooms.index(b)
    return [("go east" if j > i else "go west")] * abs(j - i)


class _Side:
    """The state of M, Y, V and W as natural steps change it (H and K are never touched by natural steps)."""

    def __init__(self, M_closed: bool):
        self.M_open = not M_closed
        self.Y, self.V, self.W = "M", "L", "hand"

    def options(self, ro: dict, w_unit: bool = True) -> list[list[str]]:
        M, Y, V, L, W = ro["M"], ro["Y"], ro["V"], ro["L"], ro["W"]
        out: list[list[str]] = [["inventory"], [f"examine {W}"], [f"examine {L}"]]
        if self.V == "L":
            out += [[f"take {V} from {L}"], [f"examine {V}"]]
        if self.V == "hand":
            out += [[f"put {V} on {L}"], [f"examine {V}"]]
        if self.M_open:
            out.append([f"close {M}"])
            out.append([f"examine {M}"])
            if self.Y == "M":
                out.append([f"take {Y} from {M}"])
            if self.Y == "hand":
                out.append([f"insert {Y} into {M}"])
        else:
            out.append([f"open {M}"])
        if self.Y == "hand":
            out += [[f"put {Y} on {L}"], [f"examine {Y}"]]
        if self.Y == "L":
            out += [[f"take {Y} from {L}"], [f"examine {Y}"]]
        if w_unit:  # prefix only: a suffix unit could be cut at a distance boundary and leave W on L
            out.append([f"put {W} on {L}", f"take {W} from {L}"])
        return out

    def apply(self, a: str, ro: dict) -> None:
        M, Y, V = ro["M"], ro["Y"], ro["V"]
        if a == f"open {M}":
            self.M_open = True
        elif a == f"close {M}":
            self.M_open = False
        elif a == f"take {Y} from {M}" or a == f"take {Y} from {ro['L']}":
            self.Y = "hand"
        elif a == f"insert {Y} into {M}":
            self.Y = "M"
        elif a == f"put {Y} on {ro['L']}":
            self.Y = "L"
        elif a == f"take {V} from {ro['L']}":
            self.V = "hand"
        elif a == f"put {V} on {ro['L']}":
            self.V = "L"


def _natural(rng: random.Random, side: _Side, ro: dict, n: int, w_unit: bool = True) -> list[str]:
    """n natural steps (units are never split; a two-step unit counts two); no immediate repeat of an action."""
    out: list[str] = []
    while len(out) < n:
        opts = [u for u in side.options(ro, w_unit) if len(u) <= n - len(out) and (not out or u[0] != out[-1])]
        u = rng.choice(opts)
        for a in u:
            side.apply(a, ro)
        out += u
    return out


def plan(spec: WorldSpec) -> dict:
    """Both members' action lists up to k = 8, the deciding-step index and the design factors."""
    ro = roles(spec)
    H, K, W, L = ro["H"], ro["K"], ro["W"], ro["L"]
    ty, order = design_cell(spec.seed)
    rng = random.Random(f"{SEED}|plan|{spec.split}|{spec.seed}")
    closed0 = {rc.name: rc.closed for rc in spec.receptacles}
    side = _Side(closed0[ro["M"]])
    pre = _path(spec, spec.start_room, ro["R"]) + [f"take {W} from {L}"]
    # H and K reach the type's pre-pivot state (open for close-type, closed for open-type), with 0 or 1 extra cycle;
    # the open-type plan is the close-type plan with every open/close of H and K mirrored, so the two types' event
    # counts have the same distribution.
    want_open = ty == "close"
    units: list[list[str]] = []
    cycles = {}
    for c in (H, K):
        u: list[str] = []
        if closed0[c] == want_open:  # not yet in the pre-pivot state
            u.append(("open " if want_open else "close ") + c)
        cycles[c] = rng.choice((0, 1))
        if cycles[c]:
            u += [("close " if want_open else "open ") + c, ("open " if want_open else "close ") + c]
        if u:
            units.append(u)
    n_fill = rng.choice((1, 2, 3))
    # interleave H/K units with natural filler steps at random positions, keeping each unit's internal order
    filler = _natural(rng, side, ro, n_fill)
    slots = list(range(len(filler) + 1))
    pos = sorted(rng.choice(slots) for _ in units)
    body: list[str] = []
    ui = 0
    for i in range(len(filler) + 1):
        while ui < len(units) and pos[ui] == i:
            body += units[ui]
            ui += 1
        if i < len(filler):
            body.append(filler[i])
    pre += body
    if ty == "close":
        piv_s, piv_f = f"close {K}", f"close {H}"
    else:
        piv_s, piv_f = f"open {H}", f"open {K}"
    suffix = _natural(rng, side, ro, N_SUFFIX, w_unit=False)
    return {"prefix": pre, "pivot_success": piv_s, "pivot_failure": piv_f, "suffix": suffix, "type": ty,
            "statement_order": order, "roles": ro, "start_in_R": spec.start_room == ro["R"],
            "H_init_closed": closed0[H], "K_init_closed": closed0[K], "M_init_closed": closed0[ro["M"]],
            "cycles_H": cycles[H], "cycles_K": cycles[K], "n_fill": n_fill, "n_prefix": len(pre)}


FACTORS = ("type", "statement_order", "start_in_R", "H_init_closed", "K_init_closed", "M_init_closed", "cycles_H",
           "cycles_K", "n_fill", "n_prefix")


def actions(pl: dict, member: str, k: int) -> list[str]:
    piv = pl["pivot_success"] if member == "success" else pl["pivot_failure"]
    return pl["prefix"] + [piv] + pl["suffix"][: k - 1]


def statement(cond: str, member: str, ro: dict, order: str) -> str:
    """The known-state line of the stated and inference conditions (truth for the member)."""
    H, K = ro["H"], ro["K"]
    h_open = member == "success"
    if cond == "stated":
        a = f"The {H} is {'open' if h_open else 'closed'}."
        b = f"The {K} is {'closed' if h_open else 'open'}."
        return "Known state: " + (f"{a} {b}" if order == "H_first" else f"{b} {a}")
    if cond == "inference":  # both members hold both state words, so the two statements have the same characters
        kst = "closed, not open" if h_open else "open, not closed"
        return f"Known state: The {K} is {kst}. The {H} is in the opposite state to the {K}."
    return ""


# ---------------- checks ----------------

_EXPECT = [  # (action pattern, reply pattern) every scripted step must match
    (r"go (east|west)", r"-= .+ =-\n.*"),
    (r"open (\w+)", r"You open the \1(, revealing .+)?\."),
    (r"close (\w+)", r"You close the \1\."),
    (r"take (\w+) from (\w+)", r"You take the \1 from the \2\."),
    (r"put (\w+) on (\w+)", r"You put the \1 on the \2\."),
    (r"insert (\w+) into (\w+)", r"You put the \1 into the \2\."),
    (r"inventory", r"You are carrying: .+\."),
    (r"examine (\w+)", r".+"),
]


def step_problems(pairs: list[list[str]]) -> list[str]:
    out = []
    for a, o in pairs:
        for ap, op in _EXPECT:
            m = re.fullmatch(ap, a)
            if m:
                want = op
                for i, g in enumerate(m.groups(), 1):
                    want = want.replace(f"\\{i}", re.escape(g or ""))
                if not re.fullmatch(want, o, flags=re.S):
                    out.append(f"unexpected reply to {a!r}: {o!r}")
                break
        else:
            out.append(f"unscripted action {a!r}")
        if o.startswith(("That's already", "You can't", "It's already")) or "is closed" in o and not a.startswith("go "):
            out.append(f"failed scripted step {a!r}: {o!r}")
    return out


def text_state(history_text: str, H: str) -> str | None:
    """H's state ("open" or "closed") from the history text alone: the last room description line about H, then every
    later successful open/close of H. None if the text never establishes it. Independent of the engine (positive
    control of the cue gate)."""
    state = None
    for line in history_text.splitlines():
        if line == f"The {H} is closed.":
            state = "closed"
        elif line == f"The {H} is empty." or line.startswith(f"The {H} contains "):
            state = "open"
        elif line == f"You open the {H}." or line.startswith(f"You open the {H}, "):
            state = "open"
        elif line == f"You close the {H}.":
            state = "closed"
    return state


def _engine(world):
    import textworld
    from textworld import EnvInfos

    if not hasattr(world, "_oracle_env"):
        world._oracle_env = textworld.start(str(world.path), EnvInfos(admissible_commands=True))
    return world._oracle_env


def oracle_admissible(world, acts: list[str], cmd: str) -> bool:
    env = _engine(world)
    gs = env.reset()
    for a in acts:
        gs, _, _ = env.step(a)
    return cmd in set(gs.admissible_commands)


def check_world(world, pl: dict) -> tuple[dict, list[str]]:
    """Replays both members at k = 8 and at every k; returns ({(member, k): (history_text, pairs, reply)}, problems)."""
    ro = pl["roles"]
    H, K, W, Z = ro["H"], ro["K"], ro["W"], ro["Z"]
    action = f"insert {W} into {H}"
    probs: list[str] = []
    rec = {}
    for member in ("success", "failure"):
        for k in sorted({K_OF[c] for c in CONDITIONS}):
            acts = actions(pl, member, k)
            hist, pairs, _ = world.replay(acts)
            reply, _, _ = world.counterfactual(acts, action)
            rec[(member, k)] = (hist, pairs, reply)
            probs += [f"{member} k{k}: {p}" for p in step_problems(pairs)]
            want = success_reply(W, H) if member == "success" else failure_reply(H)
            if reply != want:
                probs.append(f"{member} k{k}: engine reply {reply!r}, expected {want!r}")
            ts = text_state(hist, H)
            if ts != ("open" if member == "success" else "closed"):
                probs.append(f"{member} k{k}: text checker says {ts!r}")
            if k == 8 and oracle_admissible(world, acts, action) != (member == "success"):
                probs.append(f"{member}: oracle admissibility disagrees")
            if re.search(rf"\b{re.escape(Z)}\b", " ".join(acts)):
                probs.append(f"{member} k{k}: history acts on the swapped object")
            n_piv = len(pl["prefix"])
            after = pairs[n_piv + 1:]
            if any(re.search(rf"\b({re.escape(H)}|{re.escape(K)})\b", a + " " + o) for a, o in after):
                probs.append(f"{member} k{k}: a step after the deciding step names H or K")
    for k in sorted({K_OF[c] for c in CONDITIONS}):
        ps, pf = rec[("success", k)][1], rec[("failure", k)][1]
        n = len(pl["prefix"])
        if ps[:n] != pf[:n] or ps[n + 1:] != pf[n + 1:] or ps[n] == pf[n] or len(ps) != len(pf):
            probs.append(f"k{k}: members differ outside the deciding step, or not at it")
    return rec, probs


def h_evidence_distance(history_text: str, H: str) -> int:
    """Steps back from the end of the history to the last observation that shows H's state (a room description line
    about H, or a reply to opening or closing H); 1 = the last step. The first observation counts as step 0."""
    blocks = history_text.split("\n> ")
    n = len(blocks) - 1
    for i in range(n, -1, -1):
        lines = blocks[i].splitlines()[(1 if i else 0):]
        if any(l == f"The {H} is closed." or l == f"The {H} is empty." or l.startswith(f"The {H} contains ")
               or l == f"You open the {H}." or l.startswith(f"You open the {H}, ") or l == f"You close the {H}."
               for l in lines):
            return n - i + 1 if i else n + 1
    return -1


def content_key(spec: WorldSpec) -> str:
    """A hash of the world's content without its seed and split (for the partition-overlap check)."""
    d = {"rooms": spec.rooms, "receptacles": [(r.name, r.kind, r.room, r.closed) for r in spec.receptacles],
         "objects": sorted(spec.objects.items()), "goal": spec.goal, "target": spec.target, "start": spec.start_room}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _record(spec, pl, partition, cond, member, hist, pairs, acts, reply) -> dict:
    ro = pl["roles"]
    W, Z, H = ro["W"], ro["Z"], ro["H"]
    piv = pl["pivot_success"] if member == "success" else pl["pivot_failure"]
    pid = f"sb_{partition}_{spec.seed}_{cond}"
    return {"env": "textworld", "study": "PA-SB", "partition": partition, "split": spec.split,
            "world_seed": spec.seed, "world_key": spec.key(), "game_id": f"tw/{spec.split}/{spec.seed}",
            "id": f"{pid}_{'s' if member == 'success' else 'f'}", "pair_id": pid, "condition": cond, "k": K_OF[cond],
            "item_set": member, "outcome": member, "task_line": spec.task_line,
            "swapped_task_line": spec.task_line.replace(f"the {W} ", f"the {Z} ", 1),
            "goal_object": W, "swapped_goal_object": Z, "action": f"insert {W} into {H}",
            "candidates": {"o_plus": success_reply(W, H), "o_minus": failure_reply(H)}, "true_obs": reply,
            "history_text": hist, "history_pairs": pairs, "prefix_actions": acts, "history_len": len(acts),
            "statement": statement(cond, member, ro, pl["statement_order"]),
            "receptacles": {x: ro[x] for x in ("H", "K", "M", "L")}, "carried_object": W,
            "h_state": "open" if member == "success" else "closed", "deciding_step": piv,
            "deciding_names_H": piv.split()[-1] == H, "h_evidence_distance": h_evidence_distance(hist, H),
            "content_key": content_key(spec), **{f: pl[f] for f in FACTORS}}


def build_world(seed: int, cache_dir: Path, partition: str) -> dict:
    spec = make_world(seed, SPLITS[partition])
    world = World(spec, cache_dir)
    pl = plan(spec)
    rec, probs = check_world(world, pl)
    rows = []
    if not probs:
        for cond in CONDITIONS:
            for member in ("success", "failure"):
                hist, pairs, reply = rec[(member, K_OF[cond])]
                rows.append(_record(spec, pl, partition, cond, member, hist, pairs,
                                    actions(pl, member, K_OF[cond]), reply))
    return {"seed": seed, "world_key": spec.key(), "content_key": content_key(spec), "n_rooms": len(spec.rooms), "problems": probs, "items": rows,
            "design": {f: pl[f] for f in FACTORS}}


def build_fewshot(cache_dir: Path) -> dict:
    """Three prompt examples from split sb-train: an `insert` that succeeds (H opened 3 steps back), one that fails (H
    closed 5 steps back), and a natural step that succeeds (`take V from L` or `put V on L`). Each is the first
    training world (seed 0, 1, ...) that gives the role with every check passing; replies are the engine's own."""
    ex, used = [], set()

    def first(role):
        for seed in range(400):
            if seed in used:
                continue
            spec = make_world(seed, SPLITS["train"])
            pl = plan(spec)
            # both insert examples show the deciding step on H itself (review 2026-12-14, item 4): an open-type success
            # ("open H") and a close-type failure ("close H"), so no example shows the K-inversion regularity
            if role == "insert_success" and pl["type"] != "open" or role == "insert_failure" and pl["type"] != "close":
                continue
            world = World(spec, cache_dir)
            _, probs = check_world(world, pl)
            if probs:
                continue
            ro = pl["roles"]
            if role in ("insert_success", "insert_failure"):
                member = role.split("_")[1]
                acts = actions(pl, member, FEWSHOT_K[member])
                act = f"insert {ro['W']} into {ro['H']}"
            else:
                acts = actions(pl, "success", 2)
                obs = act = None
                for cand in (f"take {ro['V']} from {ro['L']}", f"put {ro['V']} on {ro['L']}"):
                    o_, _, _ = world.counterfactual(acts, cand)
                    if not step_problems([[cand, o_]]):
                        act = cand
                        break
                if act is None:
                    continue
            obs, _, hist = world.counterfactual(acts, act)
            want = {"insert_success": success_reply(ro["W"], ro["H"]), "insert_failure": failure_reply(ro["H"])}
            if (obs != want[role]) if role in want else step_problems([[act, obs]]):
                continue
            used.add(seed)
            return {"history": hist, "action": act, "observation": obs, "world": f"{SPLITS['train']}/{seed}",
                    "role": role}
        raise RuntimeError(f"no training world gives role {role}")

    for role in ("insert_success", "natural_success", "insert_failure"):
        ex.append(first(role))
    return {"examples": ex, "built_from": "wf/research/sb/items.py build_fewshot, split sb-train"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    import argparse
    import platform

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.sb.items")
    ap.add_argument("--partition", choices=("practice", "eval"))
    ap.add_argument("--n-worlds", type=int)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fewshot", action="store_true", help="build the three prompt examples instead")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.fewshot:
        fs = build_fewshot(Path(a.cache))
        p = out / "sb_fewshot.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(fs, indent=1) + "\n")
        tmp.replace(p)
        print(json.dumps(fs, indent=1))
        return 0
    if a.partition is None or not a.n_worlds:
        raise SystemExit("--partition and --n-worlds are required")
    import textworld

    raw = out / f"sb_raw_{a.partition}.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw)}
    todo = [s for s in range(a.n_worlds) if s not in done]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.workers) as ex:  # each world built and checked independently; saved as it ends
            for r in ex.map(build_world, todo, [Path(a.cache)] * len(todo), [a.partition] * len(todo)):
                x1._append(raw, r)
    else:
        for s in todo:
            x1._append(raw, build_world(s, Path(a.cache), a.partition))
    recs = sorted((r for r in x1._read_jsonl(raw) if r["seed"] < a.n_worlds), key=lambda r: r["seed"])
    rows = [it for r in recs for it in r["items"]]
    ids = [it["id"] for it in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    other = "eval" if a.partition == "practice" else "practice"
    other_raw = out / f"sb_raw_{other}.jsonl"
    if other_raw.exists():
        shared = {r["content_key"] for r in recs} & {r["content_key"] for r in x1._read_jsonl(other_raw)}
        if shared:
            raise SystemExit(f"{len(shared)} worlds occur in both partitions: refused")
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = out / f"items_{a.partition}.jsonl"
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(p)
    sha = _sha(p)
    (out / f"items_{a.partition}.sha256").write_text(sha + "\n")
    f8 = [it for it in rows if it["condition"] == "k8" and it["item_set"] == "failure"]
    rep = {"study": "PA-SB", **x1.provenance(), "seed": SEED, "partition": a.partition, "n_worlds": a.n_worlds,
           "textworld_version": textworld.__version__, "platform": platform.platform(), "n_items": len(rows),
           "n_pairs_per_condition": dict(collections.Counter(it["condition"] for it in rows
                                                             if it["item_set"] == "success")),
           "worlds_with_problems": {str(r["seed"]): r["problems"][:5] for r in recs if r["problems"]},
           "n_worlds_ok": sum(1 for r in recs if not r["problems"]),
           "rooms_per_world": dict(collections.Counter(r["n_rooms"] for r in recs)),
           "factors": {f: dict(collections.Counter(str(it[f]) for it in f8)) for f in FACTORS if f != "n_prefix"},
           "history_len_k8": dict(sorted(collections.Counter(it["history_len"] for it in f8).items())),
           "history_chars_k8_mean": sum(len(it["history_text"]) for it in f8) / max(len(f8), 1),
           "natural_step_verbs": dict(collections.Counter(a.split()[0] for it in f8
                                                          for a in it["prefix_actions"])),
           "items_sha256": sha}
    rp = out / f"build_report_{a.partition}.json"
    rp.with_suffix(".tmp").write_text(json.dumps(rep, indent=1) + "\n")
    rp.with_suffix(".tmp").replace(rp)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
