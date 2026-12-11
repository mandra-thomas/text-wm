"""F2 items (notes/research/F2_cuefree_design.md): success/failure pairs in X2's TextWorld wrapper whose outcome must be
inferred from state tracked across the history, not read off the last observation.

World (`make_world`, split "f2"): 2 or 3 rooms in an east-west chain. One room, R, holds three containers H, K, M and a
supporter L. The goal object X starts in H, a filler object Y in K, the swapped object Z in M, a carried object W on L;
2 or 3 further objects elsewhere (at most one more per container). The task target T is a receptacle in another room.
H, K, M start closed or open independently (p = 0.5); the agent starts in R or in another room (p = 0.5). Dynamics and
replies are TextWorld 1.8.0's; room descriptions come from X2's fixed template (wf/research/x2/world.py), unchanged.

A pair is two scripted histories that share every step except two "pivot" steps, followed by the same test action
`take X from H`:

  common prefix   walk to R; open H, K, M if closed (contents shown); take W from L; then in random order: 0 to 2
                  close-then-reopen cycles of each of H, K, M, 0 to 3 no-ops naming H and 0 to 3 naming K, 0 to 2
                  neutral steps
  pivot (2 steps) success member: `close K` and a no-op naming H   -> H stays open, the take succeeds
                  failure member: `close H` and the same no-op naming K -> H is closed, the take fails
                  in the same order within the pair ("close_first" or "noop_first", balanced across pairs)
  suffix (k steps) identical in both members: the same kind of no-op once on H and once on K, with p = 0.5 `close M`,
                  and neutral steps (wait, inventory, examine W, drop W + take W); k = 3..8, balanced across pairs.

A no-op names the receptacle in the action and in the reply and its reply does not depend on whether the receptacle is
open: `drop R` ("The R is already here."), `put R on L` ("The R is fixed in place."), `put W on R` ("Putting things on
the R would achieve nothing."). So within a pair every name is mentioned equally often, verbs and lengths are equal,
the last k observations are identical, and the last line naming H is the same no-op in both members (never the deciding
step). Z's container M is handled identically in the two members. The "revealed" condition (secondary) appends
`examine H` to both members, so the last observation carries the evidence, as in the X1/X2 twin designs.

Each pair is checked (`check_pair`): the engine's replies (success member "You take the X from the H.", failure member
"You can't see any such thing."), the text-only determination checkers of X2 (`facts.success_determined`,
`facts.failure_determined` -> "receptacle_closed"), an independent engine oracle (admissible commands), identical last-k
observations, every scripted step's reply of the expected form, goal-agnostic histories (no take/put/drop/examine of X
or Z), and equal mention counts and lengths within the pair.

    python -m wf.research.f2.items --n-worlds 480 --cache DIR --out-dir DIR
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from wf.research.x2 import facts as F
from wf.research.x2.world import CONTAINERS, FAIL_SEE, OBJECTS, ROOMS, SUPPORTERS, Receptacle, World, WorldSpec

SPLIT = "f2"
SEED = 20261211
KS = (3, 4, 5, 6, 7, 8)
CONDITIONS = ("cuefree", "revealed")
DESIGN_CELLS = [(k, o, m) for k in KS for o in ("close_first", "noop_first") for m in (False, True)]  # 24 cells


def make_world(seed: int, split: str = SPLIT) -> WorldSpec:
    rng = random.Random(f"f2-world|{split}|{seed}")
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
    objs = rng.sample(OBJECTS, 4 + rng.choice((2, 3)))
    X, Z, W, Y = objs[:4]
    place = {X: H, Z: M, W: L, Y: K}
    others = [rc.name for rc in recs if rc.name not in (H, K, M)]
    room_left = [H, K, M]  # at most one more object in each container of R
    for o in objs[4:]:
        dest = rng.choice(others + room_left)
        if dest in room_left:
            room_left.remove(dest)
        place[o] = dest
    T = rng.choice([rc.name for rc in recs if rc.room != r])
    start = r if rng.random() < 0.5 else rng.choice([x for x in rooms if x != r])
    return WorldSpec(seed, rooms, recs, place, X, T, start, split)


def roles(spec: WorldSpec) -> dict:
    """Roles in a world made by make_world (X, Z, W, Y are its first four objects, in that order)."""
    X, Z, W, Y = list(spec.objects)[:4]
    assert X == spec.goal
    H, M, L, K = (spec.objects[o] for o in (X, Z, W, Y))
    return {"R": spec.room_of(H), "H": H, "K": K, "M": M, "L": L, "X": X, "Z": Z, "W": W, "Y": Y}


def _path(spec: WorldSpec, a: str, b: str) -> list[str]:
    i, j = spec.rooms.index(a), spec.rooms.index(b)
    return [("go east" if j > i else "go west")] * abs(j - i)


NOOPS = ("drop", "put_rec_on_L", "put_W_on_rec")


def noop(kind: str, rec: str, L: str, W: str) -> str:
    return {"drop": f"drop {rec}", "put_rec_on_L": f"put {rec} on {L}", "put_W_on_rec": f"put {W} on {rec}"}[kind]


def _neutral_units(rng: random.Random, n: int, W: str) -> list[list[str]]:
    """n neutral steps, as units that stay together (W is held before and after every unit); their replies do not
    depend on where the agent is or on any receptacle's state."""
    out: list[list[str]] = []
    left = n
    while left:
        c = rng.choice(["wait", "inventory", f"examine {W}"] + (["drop"] if left >= 2 else []))
        unit = [f"drop {W}", f"take {W}"] if c == "drop" else [c]
        out.append(unit)
        left -= len(unit)
    return out


def design_cell(seed: int) -> tuple[int, str, bool]:
    """(k, pivot order, M toggle) from a balanced design: worlds are taken in blocks of 24, each block a seeded
    permutation of the 24 cells, so every cell has the same count in every complete block."""
    block, pos = divmod(seed, len(DESIGN_CELLS))
    cells = list(DESIGN_CELLS)
    random.Random(f"{SEED}|cells|{block}").shuffle(cells)
    return cells[pos]


def plan(spec: WorldSpec) -> dict:
    """The two members' action lists (cue-free condition) and the design factors of the pair."""
    ro = roles(spec)
    H, K, M, L, W = ro["H"], ro["K"], ro["M"], ro["L"], ro["W"]
    rng = random.Random(f"{SEED}|plan|{spec.split}|{spec.seed}")
    k, order, m_close = design_cell(spec.seed)
    closed0 = {rc.name: rc.closed for rc in spec.receptacles}
    pre = _path(spec, spec.start_room, ro["R"])
    opens = [c for c in (H, K, M) if closed0[c]]
    rng.shuffle(opens)
    pre += [f"open {c}" for c in opens] + [f"take {W} from {L}"]
    cyc = {c: rng.choice((0, 1, 2)) for c in (H, K, M)}
    nno = {c: rng.choice((0, 1, 2, 3)) for c in (H, K)}
    n_pre = rng.choice((0, 1, 2))
    units = [[f"close {c}", f"open {c}"] for c in (H, K, M) for _ in range(cyc[c])]
    units += [[noop(rng.choice(NOOPS), c, L, W)] for c in (H, K) for _ in range(nno[c])]
    units += _neutral_units(rng, n_pre, W)
    rng.shuffle(units)
    pre += [a for u in units for a in u]
    piv_kind, suf_kind = rng.choice(NOOPS), rng.choice(NOOPS)
    piv_s = [f"close {K}", noop(piv_kind, H, L, W)]
    piv_f = [f"close {H}", noop(piv_kind, K, L, W)]
    if order == "noop_first":
        piv_s, piv_f = piv_s[::-1], piv_f[::-1]
    post = [[noop(suf_kind, H, L, W)], [noop(suf_kind, K, L, W)]] + ([[f"close {M}"]] if m_close else [])
    post += _neutral_units(rng, k - len(post), W)
    rng.shuffle(post)
    post = [a for u in post for a in u]
    assert len(post) == k
    return {"success": pre + piv_s + post, "failure": pre + piv_f + post, "k": k, "pivot_order": order,
            "m_close": m_close, "cycles_H": cyc[H], "cycles_K": cyc[K], "cycles_M": cyc[M], "noops_H": nno[H],
            "noops_K": nno[K], "pivot_noop": piv_kind, "suffix_noop": suf_kind,
            "start_in_R": spec.start_room == ro["R"], "H_init_closed": closed0[H], "K_init_closed": closed0[K],
            "M_init_closed": closed0[M], "n_pre_neutral": n_pre, "n_prefix": len(pre), "roles": ro}


FACTORS = ("k", "pivot_order", "m_close", "cycles_H", "cycles_K", "cycles_M", "noops_H", "noops_K", "pivot_noop",
           "suffix_noop", "start_in_R", "H_init_closed", "K_init_closed", "M_init_closed", "n_pre_neutral", "n_prefix")


# ---------------- checks ----------------

_EXPECT = [  # (action pattern, reply pattern) every scripted step must match one of
    (r"go (east|west)", r"-= .+ =-\n.*"),
    (r"open (\w+)", r"You open the \1(, revealing .+)?\."),
    (r"close (\w+)", r"You close the \1\."),
    (r"take (\w+) from (\w+)", r"You take the \1 from the \2\."),
    (r"drop (\w+)", r"(You drop the \1 on the ground\.|The \1 is already here\.)"),
    (r"put (\w+) on (\w+)", r"(The \1 is fixed in place\.|Putting things on the \2 would achieve nothing\.)"),
    (r"take (\w+)", r"You pick up the \1 from the ground\."),
    (r"wait", r"Time passes\."),
    (r"inventory", r"You are carrying(: .+| nothing)\."),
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
        if o == FAIL_SEE or o.startswith("That's already") or o.startswith("You can't"):
            out.append(f"failed scripted step {a!r}: {o!r}")
    return out


def _engine(world):
    import textworld
    from textworld import EnvInfos

    if not hasattr(world, "_oracle_env"):
        world._oracle_env = textworld.start(str(world.path), EnvInfos(admissible_commands=True))
    return world._oracle_env


def oracle_admissible(world, actions: list[str], cmd: str) -> bool:
    """Independent of World.replay and of facts.py: the engine's own admissible commands after the raw prefix."""
    env = _engine(world)
    gs = env.reset()
    for a in actions:
        gs, _, _ = env.step(a)
    return cmd in set(gs.admissible_commands)


def body(history_text: str) -> str:
    return "\n".join(l for l in history_text.splitlines() if not l.startswith("Your task is to:"))


def count(history_text: str, word: str) -> int:
    return len(re.findall(rf"\b{re.escape(word)}\b", body(history_text)))


def check_pair(world, s_actions, f_actions, action, k_last: int, ro: dict, revealed: bool = False) -> tuple[dict, list[str]]:
    """Replays both members and returns ({member: (history_text, pairs, reply)}, problems)."""
    probs, rec = [], {}
    X, H, Z = ro["X"], ro["H"], ro["Z"]
    for name, acts in (("success", s_actions), ("failure", f_actions)):
        hist, pairs, _ = world.replay(acts)
        reply, _, _ = world.counterfactual(acts, action)
        rec[name] = (hist, pairs, reply)
        probs += [f"{name}: {p}" for p in step_problems(pairs)]
        if F.interacted(hist) & {X, Z}:
            probs.append(f"{name}: history acts on the goal or swapped object")
        adm = oracle_admissible(world, acts, action)
        if name == "success":
            if reply != f"You take the {X} from the {H}.":
                probs.append(f"success: engine reply {reply!r}")
            if not F.success_determined(hist, action):
                probs.append("success: text checker does not prove success")
            if not adm:
                probs.append("success: oracle says not admissible")
        else:
            if reply != FAIL_SEE:
                probs.append(f"failure: engine reply {reply!r}")
            if F.failure_determined(hist, action) != "receptacle_closed":
                probs.append(f"failure: text checker says {F.failure_determined(hist, action)!r}")
            if adm:
                probs.append("failure: oracle says admissible")
    (hs, ps, _), (hf, pf, _) = rec["success"], rec["failure"]
    end = len(ps) - (1 if revealed else 0)  # the revealed condition's last step (examine H) differs by design
    hs_c, hf_c = (hs.rsplit("\n> ", 1)[0], hf.rsplit("\n> ", 1)[0]) if revealed else (hs, hf)
    if len(ps) != len(pf) or len(hs_c) != len(hf_c):
        probs.append("members differ in steps or characters")
    if ps[end - k_last:end] != pf[end - k_last:end]:
        probs.append(f"the {k_last} observations after the pivot differ")
    if ps[end - k_last - 1] == pf[end - k_last - 1]:
        probs.append("the last pivot step does not differ")
    n_pre = len(s_actions) - (1 if revealed else 0) - k_last - 2
    if s_actions[:n_pre] != f_actions[:n_pre] or s_actions[n_pre + 2:] != f_actions[n_pre + 2:]:
        probs.append("members differ outside the two pivot steps")
    ps2, pf2 = s_actions[n_pre:n_pre + 2], f_actions[n_pre:n_pre + 2]
    H2, K2 = re.escape(H), re.escape(ro["K"])
    mirror = [re.sub(rf"\b(?:{H2}|{K2})\b", lambda m: ro["K"] if m[0] == H else H, x) for x in ps2]
    if mirror != pf2 or sorted(x for x in ps2 if x.startswith("close ")) != [f"close {ro['K']}"] \
            or f"close {H}" not in pf2:
        probs.append("the pivot steps are not one close and one no-op, mirrored between H and K")
    tail_s = [x for x in ps[end - k_last:end] if re.search(rf"\b{H2}\b", " ".join(x))]
    if not tail_s or any(x[0].startswith(("close", "open")) for x in tail_s):
        probs.append("the last line naming H is not a suffix no-op")
    for w in (X, Z, H, ro["K"], ro["M"], ro["Y"], ro["W"], ro["L"]):
        if count(hs_c, w) != count(hf_c, w):
            probs.append(f"mention count of {w} differs")
    return rec, probs


def _record(spec, ro, cond, member, pl, hist, pairs, acts, reply, action) -> dict:
    X, Z = ro["X"], ro["Z"]
    swapped_line = spec.task_line.replace(f"the {X} ", f"the {Z} ", 1)
    pid = f"f2_{cond}_{spec.seed}"
    rid = f"{pid}_{'s' if member == 'success' else 'f'}"
    return {"env": "textworld", "study": "F2", "split": spec.split, "world_seed": spec.seed, "world_key": spec.key(),
            "game_id": f"tw/{spec.split}/{spec.seed}", "id": rid, "pair_id": pid, "condition": cond,
            "item_set": member, "outcome": member, "task_line": spec.task_line, "swapped_task_line": swapped_line,
            "goal_object": X, "swapped_goal_object": Z, "action": action, "role": "intermediate",
            "candidates": {"o_plus": f"You take the {X} from the {ro['H']}.", "o_minus": FAIL_SEE},
            "true_obs": reply, "history_text": hist, "history_pairs": pairs, "prefix_actions": acts,
            "history_len": len(acts), "receptacles": {k: ro[k] for k in ("H", "K", "M", "L")}, "carried_object": ro["W"],
            **{f: pl[f] for f in FACTORS},
            "goal_mentions": count(hist, X), "swap_mentioned": count(hist, Z) > 0,
            "failure_reason": "receptacle_closed" if member == "failure" else None}


def build_world(seed: int, cache_dir: Path, split: str = SPLIT) -> dict:
    spec = make_world(seed, split)
    world = World(spec, cache_dir)
    pl = plan(spec)
    ro = pl["roles"]
    action = f"take {ro['X']} from {ro['H']}"
    rows, problems = [], {}
    for cond in CONDITIONS:
        extra = [f"examine {ro['H']}"] if cond == "revealed" else []
        s_acts, f_acts = pl["success"] + extra, pl["failure"] + extra
        rec, probs = check_pair(world, s_acts, f_acts, action, pl["k"], ro, revealed=cond == "revealed")
        if probs:
            problems[cond] = probs
            continue
        for member, acts in (("success", s_acts), ("failure", f_acts)):
            hist, pairs, reply = rec[member]
            rows.append(_record(spec, ro, cond, member, pl, hist, pairs, acts, reply, action))
    return {"seed": seed, "world_key": spec.key(), "n_rooms": len(spec.rooms), "problems": problems, "items": rows,
            "design": {f: pl[f] for f in FACTORS}}


def main(argv=None) -> int:
    """Build the items file and the build report (CPU; TextWorld 1.8.0). Resumable per world."""
    import argparse
    import collections
    import platform

    import textworld

    from wf.research import x1
    from wf.research.x2 import prompts

    ap = argparse.ArgumentParser(prog="wf.research.f2.items")
    ap.add_argument("--n-worlds", type=int, required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "f2_raw.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw)}
    todo = [s for s in range(a.n_worlds) if s not in done]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.workers) as ex:  # each world is built and checked independently; saved as it ends
            for r in ex.map(build_world, todo, [Path(a.cache)] * len(todo)):
                x1._append(raw, r)
    else:
        for s in todo:
            x1._append(raw, build_world(s, Path(a.cache)))
    recs = sorted((r for r in x1._read_jsonl(raw) if r["seed"] < a.n_worlds), key=lambda r: r["seed"])
    rows = [it for r in recs for it in r["items"]]
    ids = [it["id"] for it in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = out / "items_f2.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = x1._sha(p)
    (out / "items_f2.sha256").write_text(sha + "\n")
    cf = [it for it in rows if it["condition"] == "cuefree" and it["item_set"] == "failure"]
    rep = {"workstream": "F2", **x1.provenance(), "seed": SEED, "n_worlds": a.n_worlds,
           "textworld_version": textworld.__version__, "platform": platform.platform(),
           "n_items": len(rows), "n_pairs": {c: sum(it["condition"] == c and it["item_set"] == "success" for it in rows)
                                              for c in CONDITIONS},
           "worlds_with_problems": {str(r["seed"]): r["problems"] for r in recs if r["problems"]},
           "rooms_per_world": dict(collections.Counter(r["n_rooms"] for r in recs)),
           "factors": {f: dict(collections.Counter(str(it[f]) for it in cf)) for f in FACTORS if f != "n_prefix"},
           "history_len_cuefree": dict(sorted(collections.Counter(it["history_len"] for it in cf).items())),
           "history_chars_cuefree_mean": sum(len(it["history_text"]) for it in cf) / max(len(cf), 1),
           "fewshot_sha256": prompts.fewshot_sha(), "items_sha256": sha}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
