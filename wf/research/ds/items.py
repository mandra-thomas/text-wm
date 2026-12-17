"""DS-R dataset builder, stratified split, condition histories, and KV-prefix prompt helpers (CPU; score-free).

Builds ``data/ds/dsr_items_v1.jsonl.gz`` (+ ``.sha256``) matching ``notes/research/DS/dsr_contract.md`` §1–3.
Population: all 2,136 natural ``search_goal`` states (``H.search_phase(G, hist) == True``) across all 134
``valid_unseen`` games of the frozen with-list Qwen3-8B ReAct agent.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.data.goals import make_swapped_task_line
from wf.decisionsim_agent import TASK_PREFIX, blind_history
from wf.research.ds import audit as DA
from wf.research.hc import alf_harm as H
from wf.research.hc import alf_oracle as O
from wf.research.hcx import belief as B
from wf.research.hcx import transition as T
from wf.research.natcons import archive as NA

ITEMS_PATH = Path("data/ds/dsr_items_v1.jsonl.gz")
STEP_CAP = 30
N_DEV_GAMES = 34
N_CONF_GAMES = 100
N_SMOKE_STATES = 10
SPLIT_SALT = "dsr_split_v1"
LAMPS = frozenset({"desklamp", "floorlamp"})
ROOMS = ("10", "219", "308", "424")
KINDS = ("simple", "clean", "cool", "heat", "look", "two")
CONDITIONS = ("blind", "aware", "exist_neutral", "swapped")
PROBES = ("goal", "control")

SYSTEM_PROMPT = (
    "You are a precise physical world model for a household text environment. "
    "Given the room description and history so far, predict what the environment will reveal "
    "if the agent inspects a receptacle. Answer with a single word: Yes or No."
)


def _r6(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), 6)


def room_id_of(game: O.Game) -> str:
    """Extract the numeric ALFWorld room id (``10``, ``219``, ``308``, ``424``) from ``Game.key``."""
    task_dir = game.key.split("/", 1)[0]
    room = task_dir.rsplit("-", 1)[-1]
    if room not in ROOMS:
        raise ValueError(f"unexpected room id {room!r} from game key {game.key!r}")
    return room


def unexplored(game: O.Game, st: O.HiddenState, acts: list[str]) -> list[tuple[str, str]]:
    """``(receptacle, natural_action)`` for every receptacle whose contents the history has not reported."""
    rep = {r for r, _a, _b in st.observed}
    aset = {a.strip().lower() for a in acts}
    out: list[tuple[str, str]] = []
    for r in sorted(game.rtype):
        if r in rep:
            continue
        if st.loc == r:
            if f"open {r}" in aset:
                out.append((r, f"open {r}"))
        elif f"go to {r}" in aset:
            out.append((r, f"go to {r}"))
    return out


def control_type(game: O.Game, prior: B.Prior) -> str | None:
    """Fixed per game: a type present in the room, uninvolved in the task, closest in mean train-prior rate."""
    involved = {game.goal, game.target} | LAMPS | set(O.TRANSFORM_APPLIANCE.values())
    present = sorted({t for t, _p in game.objs} - involved)
    if not present:
        return None
    rts = list(game.rtype.values())
    mg = float(np.mean([prior.q(game.goal, t) for t in rts]))
    return min(present, key=lambda c: (abs(float(np.mean([prior.q(c, t) for t in rts])) - mg), c))


def exist_neutral_line(goal: str, kind: str) -> str:
    """Goal-free existence statement matching the task's existence guarantee without goal/target/treatment framing."""
    if kind == "two":
        return f"Note: there are at least two {goal}s somewhere in this room."
    return f"Note: there is at least one {goal} somewhere in this room."


def replace_task_line(history_text: str, task_line: str, replacement: str) -> str:
    """Replace the unique real task line in the opening observation using the exact guards of ``blind_history``."""
    lines = history_text.split("\n")
    at = [k for k, ln in enumerate(lines) if ln.startswith(TASK_PREFIX)]
    first_action = next((k for k, ln in enumerate(lines) if ln.startswith("> ")), len(lines))
    if len(at) != 1:
        raise ValueError(f"expected exactly one task line, found {len(at)}")
    k = at[0]
    if k == 0 or k > first_action or lines[k] != task_line:
        raise ValueError("the task line is not the real task line at the end of the first observation")
    return "\n".join(lines[:k] + [replacement] + lines[k + 1 :])


def build_histories(
    history_text: str,
    task_line: str,
    goal: str,
    kind: str,
    swap: str | None,
) -> dict[str, str | None]:
    """Construct and strictly validate all four condition histories."""
    hist_aware = history_text
    hist_blind = blind_history(history_text, task_line)
    en_line = exist_neutral_line(goal, kind)
    hist_exist = replace_task_line(history_text, task_line, en_line)

    swapped_line: str | None = None
    hist_swapped: str | None = None
    if swap is not None:
        swapped_line = make_swapped_task_line(task_line, goal, swap)
        if re.search(rf"\b{re.escape(goal)}\b", swapped_line, re.IGNORECASE) is not None:
            raise AssertionError(f"goal {goal!r} leaked into swapped_task_line {swapped_line!r}")
        hist_swapped = replace_task_line(history_text, task_line, swapped_line)
        if task_line in hist_swapped:
            raise AssertionError("original task_line leaked into history_swapped")

    # Strict zero-leakage assertions required by dsr_contract.md §2.
    if task_line in hist_blind or TASK_PREFIX in hist_blind:
        raise AssertionError("task_line leaked into history_blind")
    if task_line in hist_exist or TASK_PREFIX in hist_exist:
        raise AssertionError("task_line leaked into history_exist_neutral")

    return {
        "exist_neutral_line": en_line,
        "swapped_task_line": swapped_line,
        "history_aware": hist_aware,
        "history_blind": hist_blind,
        "history_swapped": hist_swapped,
        "history_exist_neutral": hist_exist,
    }


def _split_hash(game_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}|{game_id}".encode("utf-8")).hexdigest()


def stratified_game_split(
    games: dict[str, O.Game],
    n_dev: int = N_DEV_GAMES,
) -> dict[str, str]:
    """Deterministic stratified game-level split into ``n_dev`` dev games and the rest confirmatory.

    Stratified by ``(room, kind)`` using largest-remainder (Hamilton) allocation and deterministic SHA-256 hash order
    ``sha256(f"dsr_split_v1|{game_id}")`` within each stratum.
    """
    n_total = len(games)
    if not (0 < n_dev < n_total):
        raise ValueError(f"n_dev={n_dev} must lie strictly inside (0, {n_total})")

    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    for gid, G in games.items():
        by_stratum[(room_id_of(G), G.kind)].append(gid)

    for key in by_stratum:
        by_stratum[key].sort(key=_split_hash)

    # Hamilton / largest-remainder quota allocation across (room, kind) strata.
    floors: dict[tuple[str, str], int] = {}
    rems: list[tuple[float, tuple[str, str]]] = []
    for key, gids in sorted(by_stratum.items()):
        exact = n_dev * len(gids) / n_total
        fl = int(math.floor(exact))
        floors[key] = fl
        rems.append((exact - fl, key))

    rem_slots = n_dev - sum(floors.values())
    rems.sort(key=lambda x: (-x[0], x[1]))
    for _r, key in rems[:rem_slots]:
        floors[key] += 1

    split_map: dict[str, str] = {}
    for key, gids in sorted(by_stratum.items()):
        k_dev = floors[key]
        for i, gid in enumerate(gids):
            split_map[gid] = "dev" if i < k_dev else "confirmatory"

    dev_games = {g for g, s in split_map.items() if s == "dev"}
    conf_games = {g for g, s in split_map.items() if s == "confirmatory"}
    assert not (dev_games & conf_games), "dev and confirmatory splits overlap"
    assert len(dev_games) == n_dev, f"expected {n_dev} dev games, got {len(dev_games)}"
    assert len(conf_games) == n_total - n_dev

    # Check proportional representation of every room and every task kind in both splits.
    all_rooms = {room_id_of(G) for G in games.values()}
    all_kinds = {G.kind for G in games.values()}
    assert {room_id_of(games[g]) for g in dev_games} == all_rooms
    assert {room_id_of(games[g]) for g in conf_games} == all_rooms
    assert {games[g].kind for g in dev_games} == all_kinds
    assert {games[g].kind for g in conf_games} == all_kinds
    return split_map


def _post_discovery_steps(game: O.Game, st: O.HiddenState, r: str, verb: str | None) -> int:
    """Optimal remaining steps (``alf_oracle.cost_to_go``) immediately after inspecting ``r`` to discover the goal."""
    s2 = st.copy()
    if s2.loc != r:
        s2 = T.step(game, s2, f"go to {r}", verb)
    if game.openable.get(r, False) and r not in s2.opened:
        s2 = T.step(game, s2, f"open {r}", verb)
    c = int(O.cost_to_go(game, s2))
    if c >= O._INF:
        raise RuntimeError(f"unreachable post-discovery goal state at {game.key} loc={r}")
    return c


def build_items(archive: Path = NA.ARCHIVE_DEFAULT) -> list[dict[str, Any]]:
    """Build all 2,136 DS-R natural ``search_goal`` state records matching ``dsr_contract.md`` §3."""
    arch = Path(archive)
    inp = DA.load_inputs(arch)
    S, L, games, train = inp["S"], inp["L"], inp["games"], inp["train"]
    P = DA.Priors(train)
    shimq = DA._Q(P.q_task)

    split_map = stratified_game_split(games, n_dev=N_DEV_GAMES)
    dev_order = sorted((g for g, sp in split_map.items() if sp == "dev"), key=_split_hash)
    smoke_games = set(dev_order[:N_SMOKE_STATES])
    smoke_assigned: set[str] = set()

    rows: list[dict[str, Any]] = []
    for gid in sorted(L):
        G = games[gid]
        room = room_id_of(G)
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        bel_bp = B.Believer(G, P.all)
        bel_aw = B.Believer(G, shimq)
        ct = control_type(G, P.all)
        qp_goal, pi_goal = P.pres(G.goal)
        ctrl_task_prior = P.task(G.goal)
        need = 2 if G.kind == "two" else 1

        for t in sorted(L[gid]):
            lab = L[gid][t]
            hist = lab["history_text"]
            if not H.search_phase(G, hist):
                continue
            st = O.replay_history(G, hist, verb)
            acts = [a for a in S[gid][t]["admissible"] if a != "help"]
            un = unexplored(G, st, acts)
            if not un:
                raise RuntimeError(f"search_goal state {gid}|{t} has no unexplored receptacles")

            # World model sees history_text only (never the admissible action list).
            k_hist = B.know_of(G, st, ())
            ng, _nl = bel_aw.needs(k_hist)
            if ng != need:
                raise RuntimeError(f"{gid}|{t}: expected need={need}, got ng={ng}")

            none_rep_goal = (
                float(np.prod([1.0 - qp_goal.q(G.goal, G.rtype[x]) for x in k_hist.reported]))
                if k_hist.reported
                else 1.0
            )
            seen_ct = ct is not None and any(f"{ct} " in ln for ln in hist.splitlines()[2:])
            control_unseen = bool(ct is not None and not seen_ct)

            task_line = lab["task_line"]
            swap = lab.get("swap")
            hists = build_histories(hist, task_line, G.goal, G.kind, swap)

            is_smoke = False
            if gid in smoke_games and gid not in smoke_assigned:
                is_smoke = True
                smoke_assigned.add(gid)

            rec_list: list[dict[str, Any]] = []
            for r, raw_act in un:
                rt = G.rtype[r]
                if raw_act == f"open {r}":
                    cost = 1
                    action_str = f"open {r}"
                elif G.openable.get(r, False) and r not in st.opened:
                    cost = 2
                    action_str = f"go to {r}, then open {r}"
                else:
                    cost = 1
                    action_str = f"go to {r}"

                has_goal = any(
                    o.type == G.goal and r in o.places
                    for i, o in enumerate(st.objs)
                    if i != st.held
                )
                has_ctrl = bool(
                    ct is not None
                    and any(
                        o.type == ct and r in o.places
                        for i, o in enumerate(st.objs)
                        if i != st.held
                    )
                )

                p_aw = bel_aw.found_probability(k_hist, r)[0]
                q_aw = float(bel_aw.q_goal[r])
                p_bp = bel_bp.found_probability(k_hist, r)[0]
                p_bi = P.all.q(G.goal, rt)
                q1_goal = qp_goal.q(G.goal, rt)
                p_bm = pi_goal * q1_goal * none_rep_goal / ((1.0 - pi_goal) + pi_goal * none_rep_goal)
                p_ctrl_blind = P.all.q(ct, rt) if ct is not None else None
                p_ctrl_aware = ctrl_task_prior.q(ct, rt) if ct is not None else None
                p_base = float(P.all.base.get(rt, 0.01))
                post_steps = _post_discovery_steps(G, st, r, verb) if has_goal else None

                rec_list.append(
                    {
                        "r": r,
                        "rtype": rt,
                        "action": action_str,
                        "cost": cost,
                        "is_target_type": bool(rt == G.target),
                        "has_goal": bool(has_goal),
                        "has_control": bool(has_ctrl),
                        "p_aw": _r6(p_aw),
                        "q_aw": _r6(q_aw),
                        "p_bp": _r6(p_bp),
                        "p_bi": _r6(p_bi),
                        "p_bm": _r6(p_bm),
                        "p_ctrl_blind": _r6(p_ctrl_blind),
                        "p_ctrl_aware": _r6(p_ctrl_aware),
                        "p_base": _r6(p_base),
                        "post_discovery_steps": post_steps,
                    }
                )

            if not any(x["has_goal"] for x in rec_list):
                raise RuntimeError(f"search_goal state {gid}|{t} has no reachable goal among unexplored receptacles")

            rows.append(
                {
                    "sid": f"withlist|{gid}|{t}",
                    "game": gid,
                    "t": int(t),
                    "split": split_map[gid],
                    "smoke": is_smoke,
                    "room": room,
                    "kind": G.kind,
                    "goal": G.goal,
                    "target": G.target,
                    "need": need,
                    "control": ct,
                    "control_unseen": control_unseen,
                    "swap": swap,
                    "task_line": task_line,
                    "swapped_task_line": hists["swapped_task_line"],
                    "exist_neutral_line": hists["exist_neutral_line"],
                    "history_aware": hists["history_aware"],
                    "history_blind": hists["history_blind"],
                    "history_swapped": hists["history_swapped"],
                    "history_exist_neutral": hists["history_exist_neutral"],
                    "steps_so_far": int(t),
                    "remaining_budget": int(STEP_CAP - t),
                    "receptacles": rec_list,
                }
            )

    assert len(smoke_assigned) == N_SMOKE_STATES, f"expected {N_SMOKE_STATES} smoke states, got {len(smoke_assigned)}"
    return rows


# ------------------------------------------------------------------------------------------------ prompt helpers


def history_for_cond(state: dict[str, Any], cond: str) -> str:
    """Return the exact history text for ``cond`` in ``('blind', 'aware', 'exist_neutral', 'swapped')``."""
    key_map = {
        "blind": "history_blind",
        "aware": "history_aware",
        "exist_neutral": "history_exist_neutral",
        "swapped": "history_swapped",
    }
    if cond not in key_map:
        raise ValueError(f"unknown condition {cond!r}; expected one of {CONDITIONS}")
    hist = state.get(key_map[cond])
    if hist is None:
        raise ValueError(f"state {state.get('sid')!r} has no history for condition {cond!r}")
    return hist


def probe_object(state: dict[str, Any], probe: str) -> str:
    """Return the probed object type for ``probe`` in ``('goal', 'control')``."""
    if probe == "goal":
        return str(state["goal"])
    if probe == "control":
        obj = state.get("control")
        if not obj:
            raise ValueError(f"state {state.get('sid')!r} has no control object")
        return str(obj)
    raise ValueError(f"unknown probe {probe!r}; expected one of {PROBES}")


def query_suffix(r_rec: dict[str, Any], obj: str) -> str:
    """Query suffix depending ONLY on ``(r_rec['r'], r_rec['action'], obj)`` (``dsr_contract.md`` §2)."""
    r = r_rec["r"]
    action = r_rec["action"]
    cost = int(r_rec["cost"])
    if cost == 2 or action == f"go to {r}, then open {r}":
        return (
            f"\n\nProposed action: go to {r}, then open {r}\n"
            f"Question: If the agent goes to and opens {r}, will {r} reveal a {obj}?\n"
            f"Answer (Yes or No):"
        )
    if action in (f"go to {r}", f"open {r}"):
        return (
            f"\n\nProposed action: {action}\n"
            f"Question: If the agent takes this action, will {r} reveal a {obj}?\n"
            f"Answer (Yes or No):"
        )
    raise ValueError(f"unexpected receptacle action {action!r} for r={r!r} cost={cost}")


def prompt_messages(
    state: dict[str, Any],
    r_rec: dict[str, Any],
    probe: str,
    cond: str,
) -> tuple[list[dict[str, str]], str]:
    """Return ``(prefix_messages, suffix_text)`` for exact KV-prefix caching.

    ``prefix_messages`` depends ONLY on ``(state['sid'], cond)``.
    ``suffix_text`` depends ONLY on ``(r_rec['r'], r_rec['action'], probe_obj)``.
    """
    prefix_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": history_for_cond(state, cond)},
    ]
    suffix_text = query_suffix(r_rec, probe_object(state, probe))
    return prefix_messages, suffix_text


def full_messages(
    state: dict[str, Any],
    r_rec: dict[str, Any],
    probe: str,
    cond: str,
) -> list[dict[str, str]]:
    """Full 2-message chat prompt whose user content is exactly ``prefix_user_content + suffix_text``."""
    prefix_messages, suffix_text = prompt_messages(state, r_rec, probe, cond)
    return [
        dict(prefix_messages[0]),
        {"role": "user", "content": prefix_messages[1]["content"] + suffix_text},
    ]


def score_key(model: str, sid: str, probe: str, r: str, cond: str) -> str:
    """Canonical DS-R score key (``dsr_contract.md`` §3)."""
    return f"{model}|{sid}|{probe}|{r}|{cond}"


# ------------------------------------------------------------------------------------------------ I/O + checksum


def write_items(rows: list[dict[str, Any]], path: Path = ITEMS_PATH) -> str:
    """Write ``rows`` as deterministic gzipped JSONL and write a ``.sha256`` sidecar; returns hex digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(p, "wb", mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    Path(str(p) + ".sha256").write_text(f"{digest}  {p.name}\n", encoding="utf-8")
    return digest


def read_items(path: Path = ITEMS_PATH) -> list[dict[str, Any]]:
    """Verify the ``.sha256`` checksum sidecar and read the gzipped JSONL state records."""
    p = Path(path)
    sha_path = Path(str(p) + ".sha256")
    want = sha_path.read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        raise ValueError(f"{p}: checksum mismatch (expected {want}, got {got})")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary counts by split, room, kind, and smoke partition."""
    games_by_split: dict[str, set[str]] = defaultdict(set)
    states_by_split: Counter[str] = Counter()
    items_by_split: Counter[str] = Counter()
    ctrl_states_by_split: Counter[str] = Counter()
    ctrl_items_by_split: Counter[str] = Counter()
    swap_states_by_split: Counter[str] = Counter()
    room_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    kind_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    seen_game_meta: set[str] = set()
    smoke_states = 0
    smoke_games: set[str] = set()

    for r in rows:
        sp = r["split"]
        g = r["game"]
        games_by_split[sp].add(g)
        states_by_split[sp] += 1
        n_rec = len(r["receptacles"])
        items_by_split[sp] += n_rec
        if r["control_unseen"]:
            ctrl_states_by_split[sp] += 1
            ctrl_items_by_split[sp] += n_rec
        if r["swap"] is not None:
            swap_states_by_split[sp] += 1
        if g not in seen_game_meta:
            seen_game_meta.add(g)
            room_by_split[sp][r["room"]] += 1
            kind_by_split[sp][r["kind"]] += 1
        if r["smoke"]:
            smoke_states += 1
            smoke_games.add(g)

    return {
        "n_states": len(rows),
        "n_games": sum(len(v) for v in games_by_split.values()),
        "games_by_split": {k: len(v) for k, v in sorted(games_by_split.items())},
        "states_by_split": dict(sorted(states_by_split.items())),
        "goal_items_by_split": dict(sorted(items_by_split.items())),
        "control_states_by_split": dict(sorted(ctrl_states_by_split.items())),
        "control_items_by_split": dict(sorted(ctrl_items_by_split.items())),
        "swap_states_by_split": dict(sorted(swap_states_by_split.items())),
        "rooms_by_split": {k: dict(sorted(v.items())) for k, v in sorted(room_by_split.items())},
        "kinds_by_split": {k: dict(sorted(v.items())) for k, v in sorted(kind_by_split.items())},
        "smoke_states": smoke_states,
        "smoke_games": len(smoke_games),
    }
