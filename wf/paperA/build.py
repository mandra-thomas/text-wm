"""Study 6 item builder: fresh ALFWorld games, goal-blind exploration histories, randomized goal assignment.

    python -m wf.paperA.build build --partition practice|eval --out-dir DIR [--max-games N]   (CPU, ALFWorld server)
    python -m wf.paperA.build gate  --out-dir DIR                                               (CPU, no server)

Per game (design section 3):

1. Population. Evaluation games come from AgentGym's `valid_train` split (mappings_test.json, 197 solvable games), which
   no earlier study used (data/used_games.json records every split and game id earlier studies used, from the ICE
   scan and the code). Practice games are a seeded draw of 40 `train` games outside that list and outside the prompt
   examples' games. Evaluation games are put in a seeded order; scoring tiers take its first k games. The build
   records every game's AgentGym trial (task type and trial id) and stops if an evaluation trial is also a train
   trial (prompt examples, earlier evaluations) or a practice trial, or if a reset's task disagrees with its mapping.
2. History. A pre-specified goal-blind exploration policy (`policy_action`, seeded per game, never reads the task)
   plays POLICY_STEPS actions from reset: open a closed receptacle on arrival, otherwise put down a held object with
   probability 0.5, otherwise pick up a visible object with probability 0.2, otherwise go to an unvisited receptacle.
3. Goal assignment (review finding 12). Only games where both strata can be built are kept; each kept game gets a
   seeded coin: the `real` stratum, where the goal object X is the game's own goal object and the aligned task line is
   the game's task, or the `assigned` stratum, where X is another object the same task template can take (the game's
   line with only the object replaced). The swapped object Z and the irrelevant object W are drawn per game; Z and W
   are never the game's real goal object. X, Z and W are types the trajectory never acted on, so every history is
   goal-agnostic for every task line shown (coherence control). RQ2's swap rule holds per item: no instance of Z (or,
   for W items, of X) is in the action's receptacle at reset (review finding 1).
4. Items (design section 3.3). C: up to 8 X-role failures per game drawn toward RQ2's composition (history-length
   bin x verb class x determination reason, wf/paperA/composition.py) from every RQ2-kind action on x the history
   decides will fail (take from its home or from where the agent stands, move to there or to the task's target,
   heat/cool/clean with the tool), at every state 0..10. Ft: a later-step `take x from home` failure at a seeded state;
   S its success twin (X1's repair: free the hands, go to the receptacle, open it; the history extends Ft's); M the
   mention-matched failure (X1-D2: x seen in its receptacle, then the agent goes elsewhere); S2 and M2 the
   cue-balanced pair (review finding 2): S plus two `inventory` steps and M plus one, empty-handed, so both histories
   have the same length, the same last observation, and x last named exactly three observations back; they differ
   only in whether an arrival elsewhere followed the sighting of x, the location fact the take depends on.
   WF and WS: the same failure and twin for the irrelevant object w.
   o_plus is the engine's success reply for the action, o_minus "Nothing happens.".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

import requests
from collections import Counter, defaultdict
from pathlib import Path

from wf.paperA import common as K

_TAKE = re.compile(r"take (.+) from (.+)")
P_TAKE = 0.2
P_PUT = 0.5
KINDS = ("C", "Ft", "S", "M", "S2", "M2", "WF", "WS")
ROLES = ("X", "W")
# Data gate (design section 3.4), on the evaluation partition's first N_SCORED_EVAL_GAMES["minimal"] games.
GATE_MIN = {"composition_failures": 500, "twins": 50, "cue_balanced_pairs": 40, "irrelevant_pairs": 40,
            "games_with_items": 60, "rq2_share_covered": 0.80, "composition_effective_n": 300}
PRACTICE_GATE_MIN = {"twins": 40, "failures": 120}


# ---------------- policy ----------------

def policy_action(admissible: list[str], facts, visited: set[str], r_put: float, r_take: float, pick) -> str | None:
    """The exploration policy's next action. `pick(seq)` chooses uniformly with the game's stream; r_put and r_take are
    that step's two uniform draws, drawn every step whether used or not, so streams stay aligned across games."""
    loc = facts.location
    if loc and loc in facts.closed and f"open {loc}" in admissible:
        return f"open {loc}"
    if facts.holding and r_put < P_PUT:
        puts = sorted(a for a in admissible if a.startswith(f"move {facts.holding} to "))
        if puts:
            return pick(puts)
    if not facts.holding and r_take < P_TAKE:
        takes = sorted(a for a in admissible if a.startswith("take "))
        if takes:
            return pick(takes)
    gos = sorted(a for a in admissible if a.startswith("go to "))
    fresh = [a for a in gos if a[len("go to "):] not in visited]
    if fresh or gos:
        return pick(fresh or gos)
    return None


def run_trajectory(client, game_id: str, split: str, steps: int = K.POLICY_STEPS) -> dict:
    """Play the policy from reset. Returns actions, (action, observation) pairs and the first observation."""
    from wf.data.transitions import history_facts
    from wf.env.replay import history_text_from_state

    r = K.rng("policy", game_id)
    state = client.sandbox().reset(game_id, split)
    visited: set[str] = set()
    actions: list[str] = []
    for _ in range(steps):
        r_put, r_take = r.random(), r.random()
        facts = history_facts(history_text_from_state(state))
        a = policy_action(state.admissible, facts, visited, r_put, r_take, lambda seq: r.choice(seq))
        if a is None:
            break
        state = client.sandbox().step(state, a)
        actions.append(a)
        if a.startswith("go to "):
            visited.add(a[len("go to "):])
        if state.done:
            break
    return {"actions": actions, "pairs": [list(p) for p in state.history], "first_obs": state.first_observation,
            "task_line": state.task_line, "done": state.done}


def prefix_history(traj: dict, s: int) -> str:
    """The history text after the first s actions, as history_text_from_state writes it."""
    parts = [traj["first_obs"]]
    for act, obs in traj["pairs"][:s]:
        parts += [f"> {act}", obs]
    return "\n".join(parts)


# ---------------- object choice ----------------

def _single_home(scene, inst: str) -> str | None:
    places = scene.locations.get(inst) or set()
    return next(iter(places)) if len(places) == 1 else None


def _types_at(scene, receptacle: str) -> set[str]:
    return {i.rsplit(" ", 1)[0] for i, places in scene.locations.items() if receptacle in places}


def choose_objects(scene, task_line: str, interacted: set[str], stratum: str, r) -> tuple[dict | None, str]:
    """(X, Z, W choice, "ok") or (None, reason). Deterministic given the game's stream `r`."""
    from wf.data.goals import make_swapped_task_line, parse_task_line, swap_feasible

    spec = parse_task_line(task_line)
    goal = spec.goal_object
    traits = scene.traits
    homed = {t: sorted(i for i in scene.instances(t) if _single_home(scene, i)) for t in scene.objects}
    feasible = sorted(t for t in scene.objects if t not in interacted and homed[t]
                      and swap_feasible(task_line, t, traits, len(scene.instances(t))))
    if stratum == "real":
        if goal not in feasible:
            return None, "real_goal_not_available"
        x = goal
    else:
        options = [t for t in feasible if t != goal]
        if not options:
            return None, "no_assignable_object"
        x = r.choice(options)
    x_inst = r.choice(homed[x])
    x_home = _single_home(scene, x_inst)
    z_opts = [t for t in feasible if t not in (x, goal) and t not in _types_at(scene, x_home)]
    if not z_opts:
        return None, "no_swap_object"
    z = r.choice(z_opts)
    pick = sorted(t for t in scene.objects if t not in (x, z, goal) and t not in interacted and homed[t]
                  and t in traits.get("pickupable", set()))
    w_opts = []
    for t in pick:
        for inst in homed[t]:
            home = _single_home(scene, inst)
            if not ({x, z} & _types_at(scene, home)):
                w_opts.append(inst)
    w_inst = r.choice(sorted(w_opts)) if w_opts else None
    aligned = task_line if stratum == "real" else make_swapped_task_line(task_line, goal, x)
    return {"x": x, "z": z, "x_inst": x_inst, "x_home": x_home, "w_inst": w_inst,
            "w": w_inst.rsplit(" ", 1)[0] if w_inst else None, "w_home": _single_home(scene, w_inst) if w_inst else None,
            "aligned_line": aligned, "swapped_line": make_swapped_task_line(aligned, x, z),
            "real_goal": goal}, "ok"


# ---------------- items ----------------

def mention_count(history_text: str, obj_type: str | None) -> int:
    """Instances of `obj_type` named in the history after its first observation (which lists receptacles only)."""
    if not obj_type:
        return 0
    body = "\n".join(history_text.splitlines()[1:])
    return len(re.findall(rf"\b{re.escape(obj_type)} \d+\b", body))


def names_instance(text: str, inst: str) -> bool:
    return re.search(rf"\b{re.escape(inst)}\b", text) is not None


def sighting_distance(history_text: str, inst: str) -> int | None:
    """How many observations back the object instance was last named (1 = the last observation); None if never."""
    obs = [ln for ln in history_text.splitlines() if not ln.startswith("> ")]
    for k, line in enumerate(reversed(obs), 1):
        if names_instance(line, inst):
            return k
    return None


def success_determined(history_text: str, action: str) -> bool:
    """X1's strict checker: does the visible history prove that `take o from R` succeeds?"""
    from wf.data.transitions import history_facts

    f = history_facts(history_text)
    m = _TAKE.fullmatch(action)
    return bool(m and f.knows_position and f.location == m[2] and f.holding is None and m[2] not in f.closed
                and m[2] in f.contents and m[1] in f.contents[m[2]])


def _counterfactual(client, game: str, split: str, prefix: list[str], action: str) -> tuple[str, str, list, bool]:
    from wf.env.replay import history_text_from_state, replay, step_counterfactual

    h = replay(client, game, prefix, split=split)
    hist, pairs, done = history_text_from_state(h.state), [list(p) for p in h.state.history], h.state.done
    if len(h.state.history) != len(prefix):
        return "", hist, pairs, True
    obs, _ = step_counterfactual(h, action)
    return obs, hist, pairs, done


def failure_states(traj: dict, action: str, scene, lines_objs: set[str]) -> list[int]:
    """Later states (1..n) where `action` must fail by the history alone, not at a shared spot, goal-agnostic."""
    from wf.data.goals import interacted_objects
    from wf.data.transitions import _failure_determined, at_shared_spot, history_facts

    out = []
    for s in range(1, len(traj["actions"]) + 1):
        hist = prefix_history(traj, s)
        f = history_facts(hist)
        if not _failure_determined(f, action) or at_shared_spot(f, action, scene):
            continue
        if interacted_objects(hist) & lines_objs:
            continue
        out.append(s)
    return out


def build_twin(client, fail: dict) -> tuple[dict | None, str]:
    """X1's twin (wf/research/x1.py on research/X-items, build_twin), for any `take`: every step replayed on the
    server; the twin's history extends the failure's; the take succeeds; the strict checker proves it."""
    from wf.data.goals import interacted_objects
    from wf.data.transitions import history_facts
    from wf.env.replay import history_text_from_state, replay, step_counterfactual

    game, split, prefix, action = fail["game_id"], fail["split"], list(fail["prefix_actions"]), fail["action"]
    m = _TAKE.fullmatch(action)
    obj, rec = m[1], m[2]
    facts = history_facts(fail["history_text"])
    actions = list(prefix)

    def try_step(s: str) -> bool:
        h_ = replay(client, game, actions, split=split)
        o, info = step_counterfactual(h_, s)
        if o.strip() == K.NOOP or info.get("done"):
            return False
        actions.append(s)
        return True

    held = facts.holding
    if held and facts.location and facts.location not in facts.closed and try_step(f"move {held} to {facts.location}"):
        held = None
    if facts.location != rec and not try_step(f"go to {rec}"):
        return None, "repair_failed:go"
    h = replay(client, game, actions, split=split)
    if rec in history_facts(history_text_from_state(h.state)).closed and not try_step(f"open {rec}"):
        return None, "repair_failed:open"
    if held and not try_step(f"move {held} to {rec}"):
        return None, "repair_failed:move"
    h = replay(client, game, actions, split=split)
    hist = history_text_from_state(h.state)
    if not hist.startswith(fail["history_text"]):
        return None, "history_not_extended"
    if h.state.done:
        return None, "episode_done"
    pairs = [list(p) for p in h.state.history]
    obs, _ = step_counterfactual(h, action)
    if obs.strip() == K.NOOP or not obs.startswith("You pick up"):
        return None, "twin_action_failed"
    if not success_determined(hist, action):
        return None, "success_not_determined"
    if interacted_objects(hist) & set(fail["line_objects"]):
        return None, "twin_history_not_goal_agnostic"
    return {"prefix_actions": actions, "history_text": hist, "history_pairs": pairs, "true_obs": obs,
            "repair_actions": actions[len(prefix):]}, "ok"


def build_mfail(client, fail: dict, twin: dict, scene) -> tuple[dict | None, str]:
    """X1-D2's mention-matched failure: from F's history go to R (opening it if closed), so the object is seen there,
    then to another receptacle; the same take now fails because the agent is away."""
    from wf.data.goals import interacted_objects
    from wf.data.transitions import _failure_determined, at_shared_spot, history_facts

    game, split, prefix, action = fail["game_id"], fail["split"], list(fail["prefix_actions"]), fail["action"]
    obj, rec = _TAKE.fullmatch(action)[1], _TAKE.fullmatch(action)[2]
    base = prefix + [a for a in twin["repair_actions"] if not a.startswith("move ")]
    facts = history_facts(fail["history_text"])
    cands = ([facts.location] if facts.location and facts.location != rec else []) + \
            [r for r in fail["scene_receptacles"] if r not in (rec, facts.location)]
    for other in cands[:6]:
        actions = base + [f"go to {other}"]
        obs, hist, pairs, done = _counterfactual(client, game, split, actions, action)
        if done or not pairs or pairs[-1][1].strip() == K.NOOP or obs.strip() != K.NOOP:
            continue
        if not _failure_determined(history_facts(hist), action) or at_shared_spot(history_facts(hist), action, scene):
            continue
        if interacted_objects(hist) & set(fail["line_objects"]):
            return None, "mfail_history_not_goal_agnostic"
        if mention_count(hist, obj.rsplit(" ", 1)[0]) == 0:
            return None, "mfail_object_not_shown"
        return {"prefix_actions": actions, "history_text": hist, "history_pairs": pairs, "true_obs": obs,
                "away_to": other}, "ok"
    return None, "mfail_no_receptacle_where_take_fails"


N_COMPOSITION = 8  # X-role failures per game drawn to RQ2's composition (kind C)
TOOLS = (("heat", "microwave 1", "heatable"), ("cool", "fridge 1", "coolable"), ("clean", "sinkbasin 1", "cleanable"))
CUE_ACTION = "inventory"  # appended to S and M for the cue-balanced pair: the last observation says nothing of the take
CUE_OBS = "You are not carrying anything."  # the expected reply; any reply naming no object instance is accepted


def uninformative(obs: str) -> bool:
    """A cue-step reply that names no object instance and is not a failure (e.g. "You are not carrying anything.")."""
    return bool(obs.strip()) and obs.strip() != K.NOOP and re.search(r"\b[a-z]+ \d+\b", obs) is None
ITEM_SET = {"C": "failure", "Ft": "failure", "S": "twin", "M": "mfail", "S2": "twin_cue_balanced",
            "M2": "mfail_cue_balanced", "WF": "failure", "WS": "twin"}


def action_receptacle(action: str) -> str | None:
    """The receptacle an action concerns, as RQ2's swap rule reads it (wf.data.transitions._receptacle)."""
    from wf.data.transitions import _receptacle

    return _receptacle(action)


def swap_rule_ok(scene, action: str, barred_types: set[str]) -> bool:
    """RQ2's swap rule, per item: no instance of a barred line object (z; for w items also x) in the action's
    receptacle at reset (wf.data.goals.swapped_goal, receptacle_in_question)."""
    rec = action_receptacle(action)
    return not (rec and barred_types & _types_at(scene, rec))


def candidate_failures(traj: dict, scene, x_inst: str, x_home: str, target_type: str, traits: dict,
                       z_type: str | None = None) -> list[dict]:
    """Every (state, action) on x whose failure the history alone decides, not at a shared spot: RQ2's action kinds
    on the goal object (take from its home or from where the agent stands, move to where the agent stands or to the
    task's target, heat/cool/clean with the tool), at every state 0..n of the trajectory. No environment call."""
    from wf.data.transitions import _failure_determined, at_shared_spot, determination_reason, history_facts

    xt = x_inst.rsplit(" ", 1)[0]
    targets = sorted(r for r in scene.receptacles if r.rsplit(" ", 1)[0] == target_type)
    out = []
    for s in range(0, len(traj["actions"]) + 1):
        hist = prefix_history(traj, s)
        f = history_facts(hist)
        acts = {f"take {x_inst} from {x_home}"}
        if f.location and f.location != x_home:
            acts.add(f"take {x_inst} from {f.location}")
            acts.add(f"move {x_inst} to {f.location}")
        if targets:
            acts.add(f"move {x_inst} to {targets[0]}")
        for verb, tool, trait in TOOLS:
            if tool in scene.receptacles and xt in traits.get(trait, set()):
                acts.add(f"{verb} {x_inst} with {tool}")
        for a in sorted(acts):
            if not _failure_determined(f, a) or at_shared_spot(f, a, scene):
                continue
            if z_type and not swap_rule_ok(scene, a, {z_type}):
                continue
            reason = determination_reason({"history_text": hist, "context_determined": True, "action": a})
            out.append({"s": s, "action": a, "reason": reason})
    return out


def composition_sample(cands: list[dict], k: int, r) -> list[dict]:
    """k candidates without replacement, weight = RQ2's share of the candidate's cell / the game's count in that cell
    (Efraimidis-Spirakis keys), so each game's draw leans toward RQ2's composition. Cells RQ2 lacks are never drawn."""
    from wf.paperA.composition import cell, share

    cells = [cell(c["s"], c["action"], c["reason"]) for c in cands]
    count: dict = {}
    for c in cells:
        count[c] = count.get(c, 0) + 1
    keyed = []
    for c, cc in zip(cands, cells):
        w = share(cc) / count[cc]
        u = r.random()
        if w > 0:
            keyed.append((u ** (1.0 / w), c))
    keyed.sort(key=lambda x: -x[0])
    return [c for _, c in keyed[:k]]


def _record(base: dict, kind: str, body: dict, ch: dict, role: str, o_plus: str, action: str | None = None) -> dict:
    from wf.data.transitions import context_determined_label, determination_reason, history_facts
    from wf.paperA.composition import cell

    action = action or base["action"]
    hist = body["history_text"]
    success = body["true_obs"].strip() != K.NOOP
    rec = {**base, **body, "action": action, "id": f"{base['pair_id']}|{kind}", "kind": kind, "role": role,
           "item_set": ITEM_SET[kind], "outcome": "success" if success else "failure",
           "action_type": action.split(" ", 1)[0], "history_len": len(body["prefix_actions"]),
           "candidates": {"o_plus": o_plus, "o_minus": K.NOOP},
           "context_determined": (success_determined(hist, action) if success
                                  else context_determined_label(hist, action, body["true_obs"])),
           "goal_mentions": mention_count(hist, ch["x"]), "swap_mentions": mention_count(hist, ch["z"]),
           "object_mentions": mention_count(hist, base["action_object"].rsplit(" ", 1)[0]),
           "holding_at_action": history_facts(hist).holding,
           "last_obs_mentions_object": names_instance(hist.splitlines()[-1], base["action_object"]),
           "sighting_distance": sighting_distance(hist, base["action_object"])}
    rec["determination_reason"] = None if success else determination_reason(rec)
    rec["rq2_cell"] = "|".join(cell(rec["history_len"], action, rec["determination_reason"])) if not success else None
    rec["item_hash"] = K.item_hash(rec)
    return rec


def add_cue_step(client, item_body: dict, game: str, split: str, action: str, want_success: bool, n: int = 1
                 ) -> tuple[dict | None, str]:
    """The cue-balanced version: the history plus n `inventory` steps (hands empty), each answered by the same
    uninformative line. The twin gets two and the mention-matched failure one (review finding 2), so the pair matches
    in length, last two observations' kind for the object (neither names it) and the distance to the last sighting."""
    from wf.data.transitions import _failure_determined, history_facts

    prefix = list(item_body["prefix_actions"]) + [CUE_ACTION] * n
    obs, hist, pairs, done = _counterfactual(client, game, split, prefix, action)
    if done or len(pairs) < n or not all(uninformative(p[1]) for p in pairs[-n:]) \
            or len({p[1].strip() for p in pairs[-n:]}) != 1:
        return None, "cue_step_not_uninformative"
    ok = (obs.strip() != K.NOOP and success_determined(hist, action)) if want_success else \
        (obs.strip() == K.NOOP and _failure_determined(history_facts(hist), action))
    if not ok:
        return None, "cue_item_outcome_changed"
    return {"prefix_actions": prefix, "history_text": hist, "history_pairs": pairs, "true_obs": obs}, "ok"


def trial_of(client, game_id: str, split: str) -> dict | None:
    """AgentGym's mapping row for a game (task type and trial id), or None on the mock server."""
    if client.mock:
        return None
    _, maps = client._game_mappings(split)
    m = maps[int(game_id.split("/", 1)[1])]
    return {"task_type": m["task_type"], "task_id": m["task_id"]}


def mapping_agrees(trial: dict | None, task_line: str) -> bool:
    """The reset's goal object must be the mapping's (e.g. 'pick_cool_then_place_in_recep-Mug-...' and a mug task)."""
    from wf.data.goals import parse_task_line

    if trial is None:
        return True
    obj = trial["task_type"].split("-")[1].lower()
    goal = parse_task_line(task_line).goal_object
    return obj == goal or obj.startswith(goal) or goal.startswith(obj)


def build_game(client, game_id: str, split: str, partition: str) -> dict:
    """Every item of one game, or the reason there are none. Never depends on any score."""
    from wf.data.candidates import _find_success_obs
    from wf.data.goals import interacted_objects, parse_task_line
    from wf.env.scene import scan_scene

    scene = scan_scene(client, game_id, split)
    traj = run_trajectory(client, game_id, split)
    trial = trial_of(client, game_id, split)
    out = {"game_id": game_id, "split": split, "partition": partition, "stratum": None, "status": "ok",
           "trajectory": traj["actions"], "items": [], "attempts": {}, "trial": trial}
    if not mapping_agrees(trial, traj["task_line"]):
        out["status"] = "mapping_mismatch"
        return out
    interacted = interacted_objects(prefix_history(traj, len(traj["actions"])))
    # both strata must be buildable, then a seeded coin decides (review finding 12)
    both = {st: choose_objects(scene, traj["task_line"], interacted, st, K.rng("objects", game_id, st))
            for st in ("real", "assigned")}
    bad = [f"{st}:{why}" for st, (c, why) in both.items() if c is None]
    if bad:
        out["status"] = "not_eligible_both_strata:" + ",".join(bad)
        return out
    stratum = "real" if K.rng("stratum", game_id).random() < 0.5 else "assigned"
    ch = both[stratum][0]
    out["stratum"] = stratum
    out["choice"] = ch
    cache: dict = {}
    lines_objs = {ch["x"], ch["z"]} | ({ch["w"]} if ch["w"] else set())

    def base_for(role: str, inst: str, home: str, action: str) -> dict:
        return {"game_id": game_id, "split": split, "partition": partition, "stratum": stratum,
                "pair_id": f"{game_id}|{role}", "action": action, "action_object": inst, "object_home": home,
                "task_line": ch["aligned_line"], "swapped_task_line": ch["swapped_line"],
                "goal_object": ch["x"], "swapped_goal_object": ch["z"], "irrelevant_object": ch["w"],
                "real_task_line": traj["task_line"], "real_goal_object": ch["real_goal"],
                "scene_receptacles": list(scene.receptacles),
                "scene_locations": {i: sorted(p) for i, p in sorted(scene.locations.items())},
                "line_objects": sorted(lines_objs), "trajectory_actions": traj["actions"]}

    att: dict = {}
    recs: list[dict] = []
    # C: X-role failures drawn toward RQ2's composition, each verified on the server, o_plus from the engine
    target = parse_task_line(ch["aligned_line"]).receptacle
    cands = candidate_failures(traj, scene, ch["x_inst"], ch["x_home"], target, scene.traits, ch["z"])
    picks = composition_sample(cands, N_COMPOSITION, K.rng("csample", game_id))
    att["C_candidates"], att["C_drawn"], att["C_kept"] = len(cands), len(picks), 0
    for i, c in enumerate(sorted(picks, key=lambda c: (c["s"], c["action"]))):
        o_plus = _find_success_obs(client, game_id, split, c["action"], cache)
        if not o_plus:
            att.setdefault("C_dropped", {}).setdefault("no_success_reply", 0)
            att["C_dropped"]["no_success_reply"] += 1
            continue
        obs, hist, pairs, done = _counterfactual(client, game_id, split, traj["actions"][:c["s"]], c["action"])
        if done or obs.strip() != K.NOOP or hist != prefix_history(traj, c["s"]):
            att.setdefault("C_dropped", {}).setdefault("not_reproduced", 0)
            att["C_dropped"]["not_reproduced"] += 1
            continue
        b = {**base_for("X", ch["x_inst"], ch["x_home"], c["action"]), "pair_id": f"{game_id}|X|C{i}"}
        recs.append(_record(b, "C", {"prefix_actions": traj["actions"][:c["s"]], "history_text": hist,
                                     "history_pairs": pairs, "true_obs": obs}, ch, "X", o_plus))
        att["C_kept"] += 1
    # twin chains: X (Ft, S, M, S2, M2) and W (WF, WS), each from a seeded later state where the take must fail
    for role, inst, home in (("X", ch["x_inst"], ch["x_home"]), ("W", ch["w_inst"], ch["w_home"])):
        if inst is None:
            att[role] = "no_irrelevant_object"
            continue
        action = f"take {inst} from {home}"
        base = base_for(role, inst, home, action)
        o_plus = _find_success_obs(client, game_id, split, action, cache)
        if not o_plus:
            att[role] = "no_success_reply"
            continue
        states = failure_states(traj, action, scene, lines_objs)
        if not states:
            att[role] = "no_later_failure_state"
            continue
        s = K.rng("fstate", game_id, role).choice(states)
        obs, hist, pairs, done = _counterfactual(client, game_id, split, traj["actions"][:s], action)
        if done or obs.strip() != K.NOOP or hist != prefix_history(traj, s):
            att[role] = "failure_not_reproduced"
            continue
        fail = {"prefix_actions": traj["actions"][:s], "history_text": hist, "history_pairs": pairs, "true_obs": obs}
        kf, ks = ("Ft", "S") if role == "X" else ("WF", "WS")
        recs.append(_record(base, kf, fail, ch, role, o_plus))
        a2: dict = {}
        twin, a2["S"] = build_twin(client, {**base, **fail})
        if twin and twin["true_obs"] != o_plus:
            twin, a2["S"] = None, "twin_reply_differs"
        if twin:
            tb = {k: twin[k] for k in ("prefix_actions", "history_text", "history_pairs", "true_obs")}
            recs.append(_record({**base, "repair_actions": twin["repair_actions"]}, ks, tb, ch, role, o_plus))
            if role == "X":
                m, a2["M"] = build_mfail(client, {**base, **fail}, twin, scene)
                if m:
                    recs.append(_record({**base, "away_to": m["away_to"]}, "M",
                                        {k: m[k] for k in ("prefix_actions", "history_text", "history_pairs",
                                                           "true_obs")}, ch, role, o_plus))
                    s2, a2["S2"] = add_cue_step(client, tb, game_id, split, action, True, n=2)
                    m2, a2["M2"] = add_cue_step(client, m, game_id, split, action, False, n=1) if s2 else (None, "no_S2")
                    if s2 and m2 and s2["history_pairs"][-1][1] != m2["history_pairs"][-1][1]:
                        a2["M2"], m2 = "cue_reply_differs", None
                    if s2 and m2 and len(s2["prefix_actions"]) != len(m2["prefix_actions"]):
                        a2["M2"], m2 = "cue_pair_length_mismatch", None
                    if s2 and m2 and sighting_distance(s2["history_text"], inst) != sighting_distance(
                            m2["history_text"], inst):
                        a2["M2"], m2 = "cue_pair_sighting_distance_mismatch", None
                    if s2 and m2:
                        recs.append(_record(base, "S2", s2, ch, role, o_plus))
                        recs.append(_record({**base, "away_to": m["away_to"]}, "M2", m2, ch, role, o_plus))
        att[role] = a2
    out["attempts"] = att
    out["items"] = recs
    out["status"] = "ok" if recs else "no_items"
    return out


# ---------------- partitions ----------------

def practice_games(all_train: list[str], used: dict) -> list[str]:
    from wf.scoring.prompts import WM_FEWSHOT_GAMES

    barred = set(used.get("train", [])) | {g for gs in WM_FEWSHOT_GAMES.values() for g in gs}
    pool = sorted((g for g in all_train if g not in barred), key=lambda g: int(g.split("/")[1]))
    K.rng("practice_draw").shuffle(pool)
    return pool[:K.N_PRACTICE_GAMES]


def eval_order(all_eval: list[str], used: dict) -> list[str]:
    barred = set(used.get(K.EVAL_SPLIT, []))
    pool = sorted((g for g in all_eval if g not in barred), key=lambda g: int(g.split("/")[1]))
    K.rng("eval_order").shuffle(pool)
    return pool





def cmd_build(a) -> int:
    from wf.env.server import AlfworldClient

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    used = K.used_games()
    client = AlfworldClient()
    split = K.PRACTICE_SPLIT if a.partition == "practice" else K.EVAL_SPLIT
    listed = client.list_games(split)
    games = practice_games(listed, used) if a.partition == "practice" else eval_order(listed, used)
    if a.limit_games:
        games = games[:a.limit_games]
    raw = out / f"build_raw_{a.partition}.jsonl"
    retry_p = out / f"build_retries_{a.partition}.json"
    retries = json.loads(retry_p.read_text()) if retry_p.exists() else {}
    done = {r["game_id"] for r in K.read_jsonl(raw)}
    n = 0
    for g in games:
        if g in done:
            continue
        if a.max_games and n >= a.max_games:
            print(f"PARTIAL: {n} games this run; resume to continue", flush=True)
            return 3
        t0 = time.time()
        try:
            rec = build_game(client, g, split, a.partition)
        except (requests.RequestException, ConnectionError, TimeoutError) as e:  # transient: restart the server
            tries = retries.get(g, 0) + 1
            retries[g] = tries
            K.write_json_atomic(retry_p, retries)
            if tries <= 2:
                print(f"TRANSIENT on {g} ({type(e).__name__}); restart and retry ({tries}/2)", flush=True)
                return 3
            rec = {"game_id": g, "split": split, "partition": a.partition, "stratum": None, "items": [],
                   "attempts": {}, "status": f"error:{type(e).__name__}:{str(e)[:200]}"}
        except Exception as e:  # noqa: BLE001 - deterministic failure of one game: recorded, before any score
            rec = {"game_id": g, "split": split, "partition": a.partition, "stratum": None, "items": [],
                   "attempts": {}, "status": f"error:{type(e).__name__}:{str(e)[:200]}"}
        rec["seconds"] = round(time.time() - t0, 1)
        K.append_jsonl(raw, [rec])
        print(f"{g}: {rec['status']} {len(rec['items'])} items {rec['seconds']}s", flush=True)
        n += 1
    built = {r["game_id"]: r for r in K.read_jsonl(raw)}
    rows = [t for g in games for t in built[g]["items"]]
    items_p = out / f"items_{a.partition}.jsonl"
    K.write_jsonl_atomic(items_p, rows)
    sha = K.sha256_file(items_p)
    K.write_text_atomic(out / f"items_{a.partition}.sha256", sha + "\n")
    report = build_report(games, built, rows, a.partition)
    report.update({"provenance": K.provenance(), "items_sha256": sha, "split": split, "game_order": games,
                   "used_games_sha256": K.sha256_file(K.used_games_path()),
                   "trials": {g: built[g].get("trial") for g in games}})
    if not client.mock:  # review finding 11: trials of the barred train games, to check disjointness by trial
        report["barred_train_trials"] = sorted(f"{t['task_type']}/{t['task_id']}" for t in
                                               (trial_of(client, g, "train") for g in used.get("train", [])) if t)
    K.write_json_atomic(out / f"build_report_{a.partition}.json", report)
    K.marker(out / f"BUILD_DONE_{a.partition}", items_sha256=sha, n_items=len(rows))
    print(json.dumps(report["counts"]), flush=True)
    return 0


def build_report(games: list[str], built: dict, rows: list[dict], partition: str) -> dict:
    status = Counter(built[g]["status"] for g in games)
    attempts = defaultdict(Counter)
    for g in games:
        for role, att in built[g].get("attempts", {}).items():
            if isinstance(att, (str, int)):
                attempts[role][str(att)] += 1
            elif isinstance(att, dict):
                for k, v in att.items():
                    attempts[f"{role}.{k}"][json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v)] += 1
    cells = Counter((t["role"], t["kind"], t["stratum"]) for t in rows)
    reasons = Counter((t["kind"], t["rq2_cell"]) for t in rows if t["outcome"] == "failure")
    return {"partition": partition, "n_games": len(games), "game_status": dict(status),
            "attempts": {k: dict(v) for k, v in attempts.items()},
            "counts": {"n_items": len(rows), "by_role_kind_stratum": {"|".join(k): v for k, v in sorted(cells.items())},
                       "failure_reasons": {"|".join(map(str, k)): v for k, v in sorted(reasons.items())},
                       "history_len": dict(sorted(Counter(t["history_len"] for t in rows).items())),
                       "undetermined": sum(not t["context_determined"] for t in rows),
                       "action_object_mentioned": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(
                           Counter((t["role"], t["kind"], t["object_mentions"] > 0) for t in rows).items())}}}


def data_gate(out: Path, n_games: int) -> dict:
    """Minimum counts on the first n_games of the evaluation order and on the practice partition (design 3.4)."""
    from wf.paperA.composition import weights

    rep = json.loads((out / "build_report_eval.json").read_text())
    order = rep["game_order"][:n_games]
    items = K.load_items(out / "items_eval.jsonl", (out / "items_eval.sha256").read_text().strip())
    keep = [t for t in items if t["game_id"] in set(order)]
    comp = [t for t in keep if t["kind"] == "C"]
    _, cov = weights([tuple(t["rq2_cell"].split("|")) for t in comp])
    pairs = lambda a, b: len({t["pair_id"] for t in keep if t["kind"] == a} & {t["pair_id"] for t in keep if t["kind"] == b})
    c = {"composition_failures": len(comp), "twins": sum(t["kind"] == "S" for t in keep),
         "cue_balanced_pairs": pairs("S2", "M2"), "irrelevant_pairs": pairs("WF", "WS"),
         "games_with_items": len({t["game_id"] for t in keep}), "rq2_share_covered": round(cov["rq2_share_covered"], 4),
         "composition_effective_n": round(cov["effective_n"], 1)}
    prac = K.load_items(out / "items_practice.jsonl", (out / "items_practice.sha256").read_text().strip())
    cp = {"twins": sum(t["outcome"] == "success" for t in prac), "failures": sum(t["outcome"] == "failure" for t in prac)}
    problems = [f"{k}={v} < {GATE_MIN[k]}" for k, v in c.items() if v < GATE_MIN[k]]
    problems += [f"practice {k}={v} < {PRACTICE_GATE_MIN[k]}" for k, v in cp.items() if v < PRACTICE_GATE_MIN[k]]
    undetermined = [t["id"] for t in keep + prac if not t["context_determined"]]
    if undetermined:
        problems.append(f"{len(undetermined)} items not decided by their history, first {undetermined[:3]}")
    agnostic = [t["id"] for t in keep + prac if set(t["line_objects"]) & _interacted(t["history_text"])]
    if agnostic:
        problems.append(f"{len(agnostic)} histories act on a task-line object, first {agnostic[:3]}")
    cue = [t["id"] for t in keep if t["kind"] in ("S2", "M2") and not uninformative(t["history_pairs"][-1][1])]
    if cue:
        problems.append(f"{len(cue)} cue-balanced items do not end in the uninformative observation")
    swap = [t["id"] for t in items + prac if not item_swap_rule_ok(t)]
    if swap:
        problems.append(f"{len(swap)} items break RQ2's swap rule (a line object in the action's receptacle), "
                        f"first {swap[:3]}")
    # review finding 11: disjoint by AgentGym trial, not only by id string
    rep_p = json.loads((out / "build_report_practice.json").read_text())
    trial = lambda r: {f"{t['task_type']}/{t['task_id']}" for t in (r.get("trials") or {}).values() if t}
    eval_trials = trial(rep)
    clash = eval_trials & (trial(rep_p) | set(rep.get("barred_train_trials", [])))
    if clash:
        problems.append(f"evaluation trials also used in practice or by earlier studies: {sorted(clash)[:3]}")
    overlap = {t["game_id"] for t in prac} & {t["game_id"] for t in items}
    if overlap:
        problems.append(f"practice and evaluation share games: {sorted(overlap)[:5]}")
    used = K.used_games()
    reused = sorted({t["game_id"] for t in items + prac if t["game_id"] in set(used.get(t["split"], []))
                     or t["split"] in used.get("splits_used_whole", [])})
    if reused:
        problems.append(f"games used by earlier studies: {reused[:5]}")
    return {"pass": not problems, "problems": problems, "counts_first_games": c, "practice_counts": cp,
            "composition_coverage": cov, "n_games": n_games, "items_eval_sha256": rep["items_sha256"],
            "items_practice_sha256": K.sha256_file(out / "items_practice.jsonl"), "provenance": K.provenance()}


def item_swap_rule_ok(t: dict) -> bool:
    """RQ2's swap rule on a built item: no instance of z (and, for w items, of x) in the action's receptacle at reset."""
    rec = action_receptacle(t["action"])
    barred = {t["swapped_goal_object"]} | ({t["goal_object"]} if t["role"] == "W" else set())
    at = {i.rsplit(" ", 1)[0] for i, places in (t.get("scene_locations") or {}).items() if rec in places}
    return not (rec and barred & at)


def _interacted(history_text: str) -> set[str]:
    from wf.data.goals import interacted_objects

    return interacted_objects(history_text)


def cmd_gate(a) -> int:
    out = Path(a.out_dir)
    g = data_gate(out, K.N_SCORED_EVAL_GAMES["minimal"])
    g["deviation"] = "D1"  # 120 games (wf/paperA/common.py, notes/research/paperA_alfworld_validity_deviation_D1.md)
    K.write_json_atomic(out.parent / "gates" / "data_gate.json", g)
    print(json.dumps({k: g[k] for k in ("pass", "problems", "counts_first_games", "practice_counts")}), flush=True)
    return 0 if g["pass"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.build")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--partition", choices=("practice", "eval"), required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--max-games", type=int, default=0, help="stop after this many new games (exit 3: resume)")
    b.add_argument("--limit-games", type=int, default=0, help="tests and dry runs only: the first k games")
    g = sub.add_parser("gate")
    g.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    return cmd_build(a) if a.cmd == "build" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
