"""F2 items (notes/research/F2_cuefree_design.md): success/failure pairs in X2's TextWorld wrapper whose outcome must be
inferred from state tracked across the history, not read off the last observation.

World (`make_world`, split "f2"): 2 or 3 rooms in an east-west chain. One room, R, holds three containers H, K, M and a
supporter L. The goal object X starts in H, the swapped object Z in K, a carried object W on L; 2 to 4 further objects
elsewhere (at most one more in H and one more in K). The task target T is a receptacle in another room. H, K, M start
closed or open independently (p = 0.5); the agent starts in R or in another room (p = 0.5). Dynamics and replies are
TextWorld 1.8.0's; room descriptions come from X2's fixed template (wf/research/x2/world.py), unchanged.

A pair is two scripted histories that share every step except two "pivot" steps, followed by the same test action
`take X from H`:

  common prefix   walk to R; open H and K if closed (their contents are shown); take W from L; for each of H and K
                  independently (p = 0.5) a close-then-reopen cycle; 0 to 2 neutral steps
  pivot (2 steps) success member: `close K` and `drop H`   -> H stays open, the take succeeds
                  failure member: `close H` and `drop K`   -> H is closed, the take fails
                  in the same order within the pair ("close first" or "drop first", balanced across pairs).
                  `drop <receptacle>` is a no-op whose reply ("The H is already here.") names the receptacle and does
                  not depend on its state, so both members name H, K, X, Z equally often, use the same verbs and have
                  the same length in steps and characters.
  suffix (k steps) identical in both members: neutral steps (wait, inventory, examine W, drop W + take W), and with
                  p = 0.5 one toggle of the distractor container M; k = 1..6, balanced across pairs.

So the last k observations are identical within a pair, and the step that decides the outcome lies k + 1 or k + 2
steps back, among other open/close events. The "revealed" condition (secondary) appends `examine H` to both members:
its reply shows X in H (success) or says H is closed (failure), so the last observation carries the evidence, as in the
X1/X2 twin designs.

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
KS = (1, 2, 3, 4, 5, 6)
CONDITIONS = ("cuefree", "revealed")
DESIGN_CELLS = [(k, o, m) for k in KS for o in ("close_first", "drop_first") for m in (False, True)]  # 24 cells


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
    objs = rng.sample(OBJECTS, 3 + rng.choice((2, 3, 4)))
    X, Z, W = objs[:3]
    place = {X: H, Z: K, W: L}
    others = [rc.name for rc in recs if rc.name not in (H, K)]
    extra_h = extra_k = False
    for o in objs[3:]:
        choices = others + ([H] if not extra_h else []) + ([K] if not extra_k else [])
        dest = rng.choice(choices)
        extra_h |= dest == H
        extra_k |= dest == K
        place[o] = dest
    T = rng.choice([rc.name for rc in recs if rc.room != r])
    start = r if rng.random() < 0.5 else rng.choice([x for x in rooms if x != r])
    return WorldSpec(seed, rooms, recs, place, X, T, start, split)


def roles(spec: WorldSpec) -> dict:
    """R, H, K, M, L, X, Z, W of a world made by make_world (X, Z, W are its first three objects, in that order)."""
    X, Z, W = list(spec.objects)[:3]
    assert X == spec.goal
    H, K, L = spec.objects[X], spec.objects[Z], spec.objects[W]
    r = spec.room_of(H)
    M = next(rc.name for rc in spec.receptacles if rc.room == r and rc.kind == "c" and rc.name not in (H, K))
    return {"R": r, "H": H, "K": K, "M": M, "L": L, "X": X, "Z": Z, "W": W}


def _path(spec: WorldSpec, a: str, b: str) -> list[str]:
    i, j = spec.rooms.index(a), spec.rooms.index(b)
    return [("go east" if j > i else "go west")] * abs(j - i)


def _neutral(rng: random.Random, n: int, W: str) -> list[str]:
    """n neutral steps whose replies do not depend on where the agent is or on any receptacle's state; W stays held
    at the end (a drop is always followed by its take)."""
    out: list[str] = []
    while len(out) < n:
        menu = ["wait", "inventory", f"examine {W}"] + (["drop"] if n - len(out) >= 2 else [])
        c = rng.choice(menu)
        out += [f"drop {W}", f"take {W}"] if c == "drop" else [c]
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
    k, order, m_toggle = design_cell(spec.seed)
    closed0 = {rc.name: rc.closed for rc in spec.receptacles}
    pre = _path(spec, spec.start_room, ro["R"])
    opens = [c for c in (H, K) if closed0[c]]
    rng.shuffle(opens)
    pre += [f"open {c}" for c in opens] + [f"take {W} from {L}"]
    cyc = [c for c in (H, K) if rng.random() < 0.5]
    rng.shuffle(cyc)
    for c in cyc:
        pre += [f"close {c}"] + _neutral(rng, rng.choice((0, 1)), W) + [f"open {c}"]
    n_pre = rng.choice((0, 1, 2))
    pre += _neutral(rng, n_pre, W)
    piv_s = [f"close {K}", f"drop {H}"]
    piv_f = [f"close {H}", f"drop {K}"]
    if order == "drop_first":
        piv_s, piv_f = piv_s[::-1], piv_f[::-1]
    if m_toggle:
        post = _neutral(rng, k - 1, W)
        tog = f"open {M}" if closed0[M] else f"close {M}"
        post.insert(rng.randrange(len(post) + 1), tog)
    else:
        post = _neutral(rng, k, W)
    return {"success": pre + piv_s + post, "failure": pre + piv_f + post, "k": k, "pivot_order": order,
            "m_toggle": m_toggle, "cycle_H": H in cyc, "cycle_K": K in cyc, "start_in_R": spec.start_room == ro["R"],
            "H_init_closed": closed0[H], "K_init_closed": closed0[K], "M_init_closed": closed0[M],
            "n_pre_neutral": n_pre, "n_prefix": len(pre), "roles": ro}


# ---------------- checks ----------------

_EXPECT = [  # (action pattern, reply pattern) every scripted step must match one of
    (r"go (east|west)", r"-= .+ =-\n.*"),
    (r"open (\w+)", r"You open the \1(, revealing .+)?\."),
    (r"close (\w+)", r"You close the \1\."),
    (r"take (\w+) from (\w+)", r"You take the \1 from the \2\."),
    (r"drop (\w+)", r"(You drop the \1 on the ground\.|The \1 is already here\.)"),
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
    if sorted(a.split()[0] for a in s_actions[n_pre:n_pre + 2]) != ["close", "drop"]:
        probs.append("pivot steps are not one close and one drop")
    for w in (X, Z, H, ro["K"], ro["M"]):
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
            "k": pl["k"], "pivot_order": pl["pivot_order"], "m_toggle": pl["m_toggle"], "cycle_H": pl["cycle_H"],
            "cycle_K": pl["cycle_K"], "start_in_R": pl["start_in_R"], "H_init_closed": pl["H_init_closed"],
            "K_init_closed": pl["K_init_closed"], "n_pre_neutral": pl["n_pre_neutral"],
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
            "design": {k: pl[k] for k in ("k", "pivot_order", "m_toggle", "cycle_H", "cycle_K", "start_in_R",
                                          "H_init_closed", "K_init_closed", "n_pre_neutral", "n_prefix")}}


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
           "k": dict(collections.Counter(it["k"] for it in cf)),
           "pivot_order": dict(collections.Counter(it["pivot_order"] for it in cf)),
           "m_toggle": dict(collections.Counter(str(it["m_toggle"]) for it in cf)),
           "cycle_H": dict(collections.Counter(str(it["cycle_H"]) for it in cf)),
           "cycle_K": dict(collections.Counter(str(it["cycle_K"]) for it in cf)),
           "start_in_R": dict(collections.Counter(str(it["start_in_R"]) for it in cf)),
           "H_init_closed": dict(collections.Counter(str(it["H_init_closed"]) for it in cf)),
           "history_len_cuefree": dict(sorted(collections.Counter(it["history_len"] for it in cf).items())),
           "history_chars_cuefree_mean": sum(len(it["history_text"]) for it in cf) / max(len(cf), 1),
           "fewshot_sha256": prompts.fewshot_sha(), "items_sha256": sha}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
