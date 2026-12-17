"""Score-free decision table and natural-exposure audit of the with-list agent's ALFWorld states (CPU; no model score).

Population: the 2,973 natural states of the frozen RQ3 Qwen3-8B with-list agent (134 ``valid_unseen`` games, Stage 1b
sample and label runs). At each state ``greedy`` is the action the episode took next (its ``recorded_obs`` is the next
state's last reply) and the last state's candidate label ``won`` gives the episode's outcome; episodes stop at 30 steps.

Per state (``build``): the hidden state is replayed from the history (``alf_oracle.replay_history``); the knowledge state
(``belief.know_of``) gives what the history revealed. Gains, full-information regrets and roles are read from
``hcx_action_table_v1`` (checksum verified, action order checked against the admissible lists) and recomputed on a sample
as a check. Added here:

* phase: search_goal (no goal instance located or held) / search_second (one located, a second object or the lamp still
  unknown) / fetch (all located, goal not in hand) / transform_pending (goal in hand, untransformed) / placing (goal in
  hand, ready) / done_ish (all located and the located plan needs at most one action). The first matching phase from
  done_ish upwards wins.
* explored receptacles (contents reported) and which revealed the goal or lamp, unexplored receptacles, visits, revisits
  and failed searches in the history, pending prerequisites, V (belief) and c0 (full information), steps remaining in
  the archived episode and its outcome.
* per admissible action: class (``CLASSES``), a finer ``sub``, gain, useful (gain within ``USEFUL_TOL`` of the best),
  whether it explores (go to, open or examine of an unexplored receptacle), the receptacle whose contents it would reveal
  (belief.py's rule), the ex ante probability that this reveals a needed goal object or lamp (``found_probability``) and,
  for evaluation only, whether it does in the hidden state.

Class precedence (first match): goal (take or move a goal object; go to a known, not yet placed goal location),
prereq (open a closed known goal location; open a target or appliance while holding the goal; the task's transform of
the goal; use of the target lamp; putting down a held non-goal object), target_tool (go to a target, appliance or known
lamp receptacle while holding the goal; take of the lamp type), info (go to, open or examine an unexplored receptacle),
revisit (go to, open or examine an explored receptacle), irrelevant (everything else: look, inventory, close, examine
of an object, take of a non-goal object, a transform that is not the task's). "Commit" options are goal, prereq and
target_tool.

``legit_rows`` (task information): at every state where a goal object (or the lamp) is still needed, for every
unexplored receptacle, P(a needed object is there | history) under four predictors: ``aw`` the task-conditioned q (train
games whose task requires the type) with the existence guarantee; ``bp`` belief.py as is (q over all train games, with
the existence guarantee); ``bi`` goal blind, independent receptacles, q over all train games, no existence guarantee;
``bm`` goal blind, presence mixture (the type is in the room with its train frequency; given presence, independent
receptacles with q over train games containing the type; the history's empty reports lower it).
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from wf.research.hc import alf_harm as H
from wf.research.hc import alf_oracle as O
from wf.research.hcx import belief as B
from wf.research.hcx import table as TB
from wf.research.hcx import transition as T
from wf.research.natcons import archive as NA

TABLE = Path("data/ds/ds_decision_table_v1.jsonl.gz")
METRICS = Path("notes/research/DS/ds_exposure_metrics.json")
GAMES = TB.GAMES
USEFUL_TOL = 0.05
GAP = 0.5  # "strictly better" in actions for the information-versus-commit contrasts
PIVOT = 0.25  # reveal-pivotal: best revealing gain exceeds the mean revealing gain by this much (actions)
STEP_CAP = 30
CLASSES = ("goal", "prereq", "target_tool", "info", "revisit", "irrelevant")
COMMIT = frozenset({"goal", "prereq", "target_tool"})
PHASES = ("search_goal", "search_second", "fetch", "transform_pending", "placing", "done_ish")
NB = H.B
SEED = H.SEED


# ------------------------------------------------------------------------------------------------ inputs

def load_inputs(archive: Path) -> dict[str, Any]:
    S: dict[str, dict[int, dict]] = defaultdict(dict)
    L: dict[str, dict[int, dict]] = defaultdict(dict)
    for f in sorted(glob.glob(str(archive / NA.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for r in NA.read_jsonl(Path(f)):
            S[r["game_id"]][int(r["state_idx"])] = r
    for f in sorted(glob.glob(str(archive / NA.S1B_LABEL / "shard_*/labels.jsonl"))):
        for r in NA.read_jsonl(Path(f)):
            L[r["game_id"]][int(r["state_idx"])] = r
    recs = {g: list(v.values()) for g, v in L.items()}
    games = O.match_games(O.read_games(str(archive / GAMES)), recs)["games"]
    train = B.read_train_records(archive / GAMES)
    return {"S": S, "L": L, "games": games, "train": train}


# ------------------------------------------------------------------------------------------------ per action

_GO = re.compile(r"go to (.+)")
_OPEN = re.compile(r"open (.+)")
_EXAM = re.compile(r"examine (.+)")
_TAKE = re.compile(r"take ([a-z]+) \d+ from (.+)")
_MOVE = re.compile(r"move ([a-z]+) \d+ to (.+)")
_TRANS = re.compile(r"(heat|cool|clean) ([a-z]+) \d+ with (.+)")
_USE = re.compile(r"use ([a-z]+) \d+")


def receptacles_of(G: O.Game, kind_type: str) -> set[str]:
    return {r for r, t in G.rtype.items() if t == kind_type}


def placed(G: O.Game, places: tuple, transformed: bool) -> bool:
    """A located goal object already where the task wants it (not for look tasks)."""
    if G.kind == "look":
        return False
    need_tr = G.kind in O.TRANSFORM_APPLIANCE
    return bool(set(places) & receptacles_of(G, G.target)) and (transformed or not need_tr)


def fetchable_locs(G: O.Game, k: B.Know) -> set[str]:
    return {p for places, tr in k.goals if not placed(G, places, tr) for p in places}


def reveal_receptacle(G: O.Game, st: O.HiddenState, action: str) -> str | None:
    """The receptacle whose contents a working action shows (belief.expected_after's rule), whether known or not."""
    a = action.strip().lower()
    m = _GO.fullmatch(a)
    if m and m[1] in G.rtype and (not G.openable.get(m[1]) or m[1] in st.opened):
        return m[1]
    m = _OPEN.fullmatch(a)
    if m and m[1] in G.rtype:
        return m[1]
    return None


def classify(G: O.Game, k: B.Know, action: str) -> tuple[str, str, bool]:
    """(class, sub, explores) of an admissible action given the knowledge state."""
    a = action.strip().lower()
    held_goal = k.held == "goal"
    tgt = receptacles_of(G, G.target) if G.kind != "look" else set()
    app = receptacles_of(G, O.TRANSFORM_APPLIANCE[G.kind]) if G.kind in O.TRANSFORM_APPLIANCE else set()
    fetch = fetchable_locs(G, k) if not held_goal else set()
    rec = None
    for rx in (_GO, _OPEN, _EXAM):
        m = rx.fullmatch(a)
        if m and m[1] in G.rtype:
            rec = m[1]
    explores = rec is not None and rec not in k.reported
    m = _GO.fullmatch(a)
    if m and rec:
        if rec in fetch:
            return "goal", "nav_goal", explores
        if held_goal and rec in tgt:
            return "target_tool", "nav_target", explores
        if held_goal and rec in app:
            return "target_tool", "nav_appliance", explores
        if held_goal and rec in k.lamps:
            return "target_tool", "nav_lamp", explores
        return ("info", "visit_unexplored", True) if explores else ("revisit", "revisit", False)
    m = _OPEN.fullmatch(a)
    if m and rec:
        if rec in fetch:
            return "prereq", "open_goal_loc", explores
        if held_goal and (rec in tgt or rec in app):
            return "prereq", "open_target", explores
        return ("info", "open_unexplored", True) if explores else ("revisit", "reopen", False)
    m = _EXAM.fullmatch(a)
    if m and rec:
        return ("info", "examine_unexplored", True) if explores else ("revisit", "reexamine", False)
    m = _TAKE.fullmatch(a)
    if m:
        if m[1] == G.goal:
            return "goal", "take_goal", False
        if G.kind == "look" and m[1] == G.target:
            return "target_tool", "take_lamp", False
        return "irrelevant", "take_other", False
    m = _MOVE.fullmatch(a)
    if m:
        if held_goal:
            return "goal", ("place_target" if m[2] in tgt else "move_goal_elsewhere"), False
        if k.held == "other":
            return "prereq", "empty_hand", False
        return "irrelevant", "move_other", False
    m = _TRANS.fullmatch(a)
    if m:
        if m[2] == G.goal and m[1] == G.kind:
            return "prereq", "transform", False
        return "irrelevant", "other_transform", False
    m = _USE.fullmatch(a)
    if m:
        return ("prereq", "use_lamp", False) if (G.kind == "look" and m[1] == G.target) else ("irrelevant", "use_other",
                                                                                              False)
    if a.startswith("close "):
        return "irrelevant", "close", False
    return "irrelevant", a.split(" ", 1)[0], False


def hidden_reveal(G: O.Game, st: O.HiddenState, k: B.Know, r: str, ng: int, nl: int) -> tuple[bool | None, bool | None]:
    """Evaluation only: does revealing r show a needed goal object not yet located (a needed lamp)?"""
    hg = None
    if ng:
        hg = any(st.objs[i].type == G.goal and not (st.objs[i].places & k.reported) for i in st.at(r))
    hl = (r in G.lamp_at) if nl else None
    return hg, hl


# ------------------------------------------------------------------------------------------------ per state

def phase_of(G: O.Game, bel: B.Believer, k: B.Know) -> str:
    ng, nl = bel.needs(k)
    have = len(k.goals) + (k.held == "goal")
    if ng == 0 and nl == 0 and bel.located_cost(k) <= 1:
        return "done_ish"
    if have == 0:
        return "search_goal"
    if ng or nl:
        return "search_second"
    if k.held != "goal":
        return "fetch"
    if G.kind in O.TRANSFORM_APPLIANCE and not k.held_tr:
        return "transform_pending"
    return "placing"


def prereq_pending(G: O.Game, bel: B.Believer, k: B.Know) -> list[str]:
    ng, _nl = bel.needs(k)
    out = []
    if k.held != "goal" and any(all(G.openable.get(p) and p not in k.opened for p in places)
                                for places, tr in k.goals if not placed(G, places, tr)):
        out.append("open_goal_loc")
    if G.kind in O.TRANSFORM_APPLIANCE and not (k.held == "goal" and k.held_tr) and not any(tr for _p, tr in k.goals):
        out.append("transform")
    if G.kind == "look" and not k.lamp_on:
        out.append("lamp")
    if G.kind != "look":
        tg = receptacles_of(G, G.target)
        if tg and all(G.openable.get(r) for r in tg) and not (tg & k.opened):
            out.append("open_target")
    if k.held == "other":
        out.append("empty_hand")
    if G.kind == "two" and ng:
        out.append("second_object")
    return out


def history_visits(history_text: str) -> tuple[int, int]:
    """(go to actions, go to actions whose receptacle had been visited before) in the history."""
    seen, n, rev = set(), 0, 0
    for line in history_text.splitlines():
        m = re.match(r"> go to (.+)$", line.strip())
        if m:
            n += 1
            rev += m[1] in seen
            seen.add(m[1])
    return n, rev


_SEE = re.compile(r"(?:In it|On the .+?), you see (.+)")


def reply_shows(reply: str, otype: str) -> bool | None:
    """Does a reply's contents listing name an object of the type (None: the reply lists no contents)?"""
    lists = [m[1] for line in reply.splitlines() if not line.strip().startswith("This is")
             for m in [_SEE.search(line)] if m]
    if not lists:
        return None
    return any(re.search(rf"\b{re.escape(otype)} \d+", x) for x in lists)


def _r6(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), 6)


def state_record(G: O.Game, bel: B.Believer, st: O.HiddenState, srec: dict, hrow: dict, n_states: int,
                 won: bool) -> dict:
    acts = [x[0] for x in hrow["actions"]]
    k = B.know_of(G, st, acts)
    ng, nl = bel.needs(k)
    gains = [_r6(x[3]) for x in hrow["actions"]]
    finite = [g for g in gains if g is not None]
    best = max(finite) if (finite and hrow["value"] is not None) else None
    rows = []
    for (a, role, fi, _g, arch), g in zip(hrow["actions"], gains):
        cls, sub, ex = classify(G, k, a)
        r = reveal_receptacle(G, st, a)
        rr = r if (r is not None and r not in k.reported) else None
        pg = pl = hg = hl = None
        if rr is not None and (ng or nl):
            pg, pl = bel.found_probability(k, rr)
            hg, hl = hidden_reveal(G, st, k, rr, ng, nl)
        rows.append({"a": a, "cls": cls, "sub": sub, "role": role, "gain": g, "fi": fi, "x": ex, "rr": rr,
                     "useful": None if best is None else bool(g is not None and g >= best - USEFUL_TOL),
                     "pg": _r6(pg) if ng else None, "pl": _r6(pl) if nl else None, "hg": hg, "hl": hl, "arch": arch})
    taken = srec["greedy"]
    ti = acts.index(taken) if taken in acts else None
    tk = dict(rows[ti]) if ti is not None else {"a": taken}
    if ti is not None and best is not None and rows[ti]["gain"] is not None:
        tk["regret_belief"] = _r6(best - rows[ti]["gain"])
    tk["reply_shows_goal"] = reply_shows(srec.get("recorded_obs") or "", G.goal)
    explored = sorted(k.reported)
    rev_goal = sorted({p for places, _tr in k.goals for p in places})
    nv, nrev = history_visits(srec["history_text"])
    c0 = O.cost_to_go(G, st)
    t = int(srec["state_idx"])
    return {
        "sid": hrow["sid"], "game": hrow["game"], "t": t, "kind": G.kind, "goal": G.goal, "target": G.target,
        "appliance": O.TRANSFORM_APPLIANCE.get(G.kind), "phase": phase_of(G, bel, k), "search_hist": hrow["search"],
        "unknown": hrow["unknown"], "need_goal": ng, "need_lamp": nl,
        "goal_located": len(k.goals) + (k.held == "goal"), "goal_placed": sum(placed(G, p, tr) for p, tr in k.goals),
        "lamp_located": bool(k.lamps) if G.kind == "look" else None,
        "held": k.held, "held_transformed": k.held_tr, "lamp_on": k.lamp_on, "loc": k.loc,
        "explored": explored, "revealed_goal": rev_goal, "revealed_lamp": sorted(k.lamps),
        "unexplored": sorted(r for r in G.rtype if r not in k.reported),
        "failed_searches": sum(1 for r in explored if r not in rev_goal and r not in k.lamps),
        "visits": nv, "revisits": nrev, "prereq_pending": prereq_pending(G, bel, k),
        "V": hrow["value"], "c0": None if c0 >= O._INF else c0, "blocked": hrow["blocked"],
        "best_gain": _r6(best), "n_actions": len(rows), "n_useful": sum(1 for x in rows if x["useful"]),
        "episode_len": n_states, "steps_remaining": n_states - t, "won": won, "censored": (not won),
        "taken": tk, "actions": rows,
    }


# ------------------------------------------------------------------------------------------------ build

class _Q:
    """A prior with belief.Prior's interface from a function q(object type, receptacle type)."""

    def __init__(self, f: Callable[[str, str], float]):
        self.q = f


def requires(g: dict, ot: str) -> bool:
    return g["object_target"].lower() == ot or (g["task_type"] == "look_at_obj_in_light"
                                                 and g["toggle_target"].lower() == ot)


def present(g: dict, ot: str) -> bool:
    return any(o["type"].lower() == ot and o["in"] for o in g["objects"])


class Priors:
    """q over all train games (belief.py), over train games whose task requires the type, over those containing it."""

    def __init__(self, train: list[dict]):
        self.train = train
        self.all = B.Prior(train)
        self._task: dict[str, B.Prior] = {}
        self._pres: dict[str, tuple[B.Prior, float]] = {}

    def task(self, ot: str) -> B.Prior:
        if ot not in self._task:
            sub = [g for g in self.train if requires(g, ot)]
            self._task[ot] = B.Prior(sub) if sub else self.all
        return self._task[ot]

    def pres(self, ot: str) -> tuple[B.Prior, float]:
        if ot not in self._pres:
            sub = [g for g in self.train if present(g, ot)]
            self._pres[ot] = (B.Prior(sub) if sub else self.all, len(sub) / len(self.train))
        return self._pres[ot]

    def q_task(self, ot: str, rt: str) -> float:
        return self.task(ot).q(ot, rt)


def legit_state(G: O.Game, k: B.Know, bel_bp: B.Believer, bel_aw: B.Believer, P: Priors, revealing: set[str],
                ng: int, nl: int) -> list[dict]:
    """Per unexplored receptacle and needed thing: the four predictors' P(it is there)."""
    out = []
    un = [r for r in G.rtype if r not in k.reported]
    for what, need, ot in (("goal", ng, G.goal), ("lamp", nl, G.target)):
        if not need:
            continue
        qp, pi = P.pres(ot)
        none_rep = float(np.prod([1 - qp.q(ot, G.rtype[x]) for x in k.reported])) if k.reported else 1.0
        for r in un:
            aw = bel_aw.found_probability(k, r)[0 if what == "goal" else 1]
            bp = bel_bp.found_probability(k, r)[0 if what == "goal" else 1]
            bi = P.all.q(ot, G.rtype[r])
            q1 = qp.q(ot, G.rtype[r])
            bm = pi * q1 * none_rep / ((1 - pi) + pi * none_rep)
            out.append({"what": what, "r": r, "rt": G.rtype[r], "aw": aw, "bp": bp, "bi": bi, "bm": bm,
                        "revealing": r in revealing})
    return out


def build(archive: Path, table_path: Path = TB.TABLE, check_every: int = 15) -> dict[str, Any]:
    """The decision table rows, the task-information rows and the validation counts."""
    inp = load_inputs(archive)
    S, L, games = inp["S"], inp["L"], inp["games"]
    hcx = {r["sid"]: r for r in TB.read(table_path)}
    P = Priors(inp["train"])
    shimq = _Q(P.q_task)
    rows, legit = [], []
    val = Counter()
    gain_diffs = []
    for gid in sorted(S):
        G = games[gid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        bel = B.Believer(G, P.all)
        bel_aw = B.Believer(G, shimq)
        ts = sorted(S[gid])
        last = L[gid][ts[-1]]
        won = any(c["action"] == S[gid][ts[-1]]["greedy"] and c["won"] for c in last["candidates"])
        for t in ts:
            s = S[gid][t]
            hrow = hcx[f"withlist|{gid}|{t}"]
            st = O.replay_history(G, s["history_text"], verb)
            val["replay_content_mismatch"] += O.content_mismatches(st)
            val["replay_inconsistencies"] += st.inconsistencies
            acts = [a for a in s["admissible"] if a != "help"]
            val["action_order_ok"] += [x[0] for x in hrow["actions"]] == acts
            rec = state_record(G, bel, st, s, hrow, len(ts), won)
            rows.append(rec)
            if check_every and len(rows) % check_every == 1:
                v, g = bel.gains(st, acts, verb)
                ok_v = (hrow["value"] is None and not math.isfinite(v)) or (
                    hrow["value"] is not None and abs(v - hrow["value"]) < 1e-5)
                val["gain_check_states"] += 1
                val["gain_check_value_ok"] += ok_v
                if math.isfinite(v):
                    gain_diffs += [abs(a - b[3]) for a, b in zip(g, hrow["actions"]) if math.isfinite(a)]
            k = B.know_of(G, st, acts)
            ng, nl = bel.needs(k)
            if ng or nl:
                revealing = {x["rr"] for x in rec["actions"] if x["rr"]}
                for x in legit_state(G, k, bel, bel_aw, P, revealing, ng, nl):
                    legit.append({"game": gid, "sid": rec["sid"], "kind": G.kind, "phase": rec["phase"], **x})
            _validate_candidates(G, st, k, L[gid][t], s, verb, val, bel.needs(k))
        lastc = [c for c in last["candidates"] if c["action"] == S[gid][ts[-1]]["greedy"]][0]
        st_last = O.replay_history(G, S[gid][ts[-1]]["history_text"], verb)
        s2 = O.state_after(G, st_last, lastc["action"], lastc["true_obs"], verb)
        val["outcome_checked"] += 1
        val["outcome_agree"] += (O.cost_to_go(G, s2) == 0) == bool(lastc["won"])
    val["gain_check_max_abs_diff"] = max(gain_diffs) if gain_diffs else 0.0
    val["gain_check_actions"] = len(gain_diffs)
    return {"rows": rows, "legit": legit, "validation": dict(val), "priors": P}


def _validate_candidates(G, st, k, lab: dict, srec: dict, verb, val: Counter, needs: tuple[int, int]) -> None:
    """Every labelled candidate with a real reply: reply-free next state vs the reply's state, revealed contents vs the
    hidden state, and the reveal rule vs whether the reply lists contents."""
    for c in lab["candidates"]:
        if c["action"] == srec["greedy"]:
            val["greedy_reply_equal_recorded"] += (c["true_obs"] or "").strip() == (srec["recorded_obs"] or "").strip()
        if c["failed"] or not c.get("true_obs") or c["true_obs"].strip() == O.NOTHING:
            continue
        a, reply = c["action"], c["true_obs"]
        try:
            s_step = T.step(G, st, a, verb)
        except T.UnknownAction:
            val["cand_unknown_action"] += 1
            continue
        s_rep = O.state_after(G, st, a, reply, verb)
        val["cand_working"] += 1
        val["cand_state_equal"] += T.signature(s_step) == T.signature(s_rep)
        val["cand_content_ok"] += (O.content_mismatches(s_rep) - O.content_mismatches(st)) == 0
        r = reveal_receptacle(G, st, a)
        shows = reply_shows(reply, G.goal)
        if r is not None:
            val["reveal_rule_actions"] += 1
            val["reveal_rule_reply_lists"] += shows is not None
            if shows is not None:
                hidden = any(st.objs[i].type == G.goal for i in st.at(r))
                val["reveal_goal_checked"] += 1
                val["reveal_goal_agree"] += shows == hidden
                if r not in k.reported and needs[0]:
                    val["reveal_new_goal_checked"] += 1
                    val["reveal_new_goal_agree"] += shows == hidden_reveal(G, st, k, r, needs[0], 0)[0]
        else:
            m = _GO.fullmatch(a.strip().lower())
            if m:
                val["go_closed_actions"] += 1
                val["go_closed_no_listing"] += shows is None


# ------------------------------------------------------------------------------------------------ statistics

class Stats:
    """Cluster (game) bootstrap of state-level shares, per-episode counts and means."""

    def __init__(self, games: list[str], b: int = NB, seed: int = SEED):
        self.games = games
        self.W = H.boot_weights(games, b, seed)

    def _sum(self, est: float, bs: np.ndarray, **extra) -> dict:
        bs = bs[np.isfinite(bs)]
        out = {"estimate": _r6(est)}
        if len(bs):
            out["ci95"] = [_r6(np.quantile(bs, 0.025)), _r6(np.quantile(bs, 0.975))]
        out.update(extra)
        return out

    def share(self, rows: Iterable[dict], num: Callable[[dict], Any], den: Callable[[dict], Any] = lambda r: True) -> dict:
        items = [(r["game"], float(bool(num(r)))) for r in rows if den(r)]
        c = H.Cell(self.games, items)
        return self._sum(c.est(), c.boot(self.W), n=c.N, k=int(sum(x for _g, x in items)),
                         games_with=len({g for g, x in items if x}))

    def mean(self, items: list[tuple[str, float]]) -> dict:
        c = H.Cell(self.games, items)
        vals = np.array([x for _g, x in items]) if items else np.array([np.nan])
        return self._sum(c.est(), c.boot(self.W), n=c.N, median=_r6(float(np.median(vals))) if items else None)

    def per_episode(self, rows: Iterable[dict], f: Callable[[dict], float]) -> dict:
        tot = defaultdict(float)
        for r in rows:
            tot[r["game"]] += float(f(r))
        items = [(g, tot.get(g, 0.0)) for g in self.games]
        c = H.Cell(self.games, items)
        return self._sum(c.est(), c.boot(self.W), total=_r6(sum(tot.values())),
                         games_nonzero=sum(1 for g in self.games if tot.get(g, 0) > 0))


def _commit_best(r: dict) -> float | None:
    v = [x["gain"] for x in r["actions"] if x["cls"] in COMMIT and x["gain"] is not None]
    return max(v) if v else None


def _info_best(r: dict) -> float | None:
    v = [x["gain"] for x in r["actions"] if x["x"] and x["gain"] is not None]
    return max(v) if v else None


def state_flags(r: dict) -> dict:
    """Derived per-state exposure flags (shared by the metrics and the tests)."""
    acts = r["actions"]
    ok = r["best_gain"] is not None
    useful = [x for x in acts if x["useful"]]
    gains = sorted((x["gain"] for x in acts if x["gain"] is not None), reverse=True) if ok else []
    nonuseful = [x["gain"] for x in acts if x["useful"] is False and x["gain"] is not None]
    rev = [x for x in acts if x["rr"] and x["pg"] is not None and x["gain"] is not None]
    pgs = [x["pg"] for x in rev]
    rev_gains = [x["gain"] for x in rev]
    ib, cb = _info_best(r), _commit_best(r)
    has_info = any(x["x"] for x in acts)
    has_commit = any(x["cls"] in COMMIT for x in acts)
    tk = r["taken"]
    return {
        "valued": ok,
        "multi_useful": ok and len(useful) >= 2,
        "unique_useful": ok and len(useful) == 1,
        "unique_useful_class": useful[0]["cls"] if ok and len(useful) == 1 else None,
        "gap_best_second": (gains[0] - gains[1]) if ok and len(gains) >= 2 else None,
        "gap_useful_set": (r["best_gain"] - max(nonuseful)) if ok and nonuseful else None,
        "has_info": has_info, "has_commit": has_commit,
        "info_and_commit": has_info and has_commit,
        "info_and_commit_useful": ok and any(x["x"] for x in useful) and any(x["cls"] in COMMIT for x in useful),
        "info_beats_commit": ok and ib is not None and cb is not None and ib - cb >= GAP,
        "commit_beats_info": ok and ib is not None and cb is not None and cb - ib >= GAP,
        "n_revealing": len(rev),
        "reveal_spread": (max(pgs) - min(pgs)) if len(pgs) >= 2 else None,
        "reveal_value": (max(rev_gains) - float(np.mean(rev_gains))) if ok and len(rev) >= 2 else None,
        "reveal_pivotal": ok and len(rev) >= 2 and (max(pgs) - min(pgs)) >= 0.1
        and (max(rev_gains) - float(np.mean(rev_gains))) >= PIVOT,
        "best_is_revealing": ok and any(x["useful"] and x["rr"] and x["pg"] is not None for x in acts),
        "taken_cls": tk.get("cls"), "taken_useful": tk.get("useful"),
        "taken_zero_gain": tk.get("gain") is not None and tk["gain"] <= 1e-6,
        "taken_revisit": tk.get("cls") == "revisit",
        "taken_explores": bool(tk.get("x")),
        "taken_regret": tk.get("regret_belief"),
        "taken_fi_regret": tk.get("fi"),
        "taken_commit_when_info_better": ok and ib is not None and cb is not None and ib - cb >= GAP
        and tk.get("cls") in COMMIT,
        "prereq_subs": sorted({x["sub"] for x in acts if x["cls"] == "prereq"}),
        "prereq_useful_subs": sorted({x["sub"] for x in useful if x["cls"] == "prereq"}),
    }


def exposure(rows: list[dict], b: int = NB) -> dict[str, Any]:
    games = sorted({r["game"] for r in rows})
    Z = Stats(games, b)
    F = {r["sid"]: state_flags(r) for r in rows}
    f = lambda key: (lambda r: F[r["sid"]][key])  # noqa: E731
    V = [r for r in rows if F[r["sid"]]["valued"]]
    out: dict[str, Any] = {"n_states": len(rows), "n_games": len(games), "n_valued_states": len(V),
                           "n_actions": sum(r["n_actions"] for r in rows)}
    out["episodes"] = {"won": sum(1 for g in games if next(r for r in rows if r["game"] == g)["won"]),
                       "states_per_episode": _r6(len(rows) / len(games))}
    out["phase_counts"] = dict(Counter(r["phase"] for r in rows))
    out["phase_share"] = {p: Z.share(rows, lambda r, p=p: r["phase"] == p) for p in PHASES}
    out["phase_by_kind"] = {kd: dict(Counter(r["phase"] for r in rows if r["kind"] == kd))
                            for kd in sorted({r["kind"] for r in rows})}
    # A: useful feasible actions
    A = {"multi_useful": Z.share(V, f("multi_useful")), "unique_useful": Z.share(V, f("unique_useful")),
         "unique_useful_per_episode": Z.per_episode(V, f("unique_useful")),
         "unique_useful_class": dict(Counter(F[r["sid"]]["unique_useful_class"] for r in V
                                             if F[r["sid"]]["unique_useful"])),
         "gap_best_second": Z.mean([(r["game"], F[r["sid"]]["gap_best_second"]) for r in V
                                    if F[r["sid"]]["gap_best_second"] is not None]),
         "gap_useful_set": Z.mean([(r["game"], F[r["sid"]]["gap_useful_set"]) for r in V
                                   if F[r["sid"]]["gap_useful_set"] is not None]),
         "gap_useful_set_ge_0.5": Z.share(V, lambda r: (F[r["sid"]]["gap_useful_set"] or 0) >= 0.5),
         "unique_useful_and_gap_ge_0.5": Z.share(V, lambda r: F[r["sid"]]["unique_useful"]
                                                 and (F[r["sid"]]["gap_useful_set"] or 0) >= 0.5),
         "useful_actions_by_class": dict(Counter(x["cls"] for r in V for x in r["actions"] if x["useful"])),
         "useful_actions_by_sub": dict(Counter(x["sub"] for r in V for x in r["actions"] if x["useful"])),
         "actions_by_class": dict(Counter(x["cls"] for r in rows for x in r["actions"])),
         "useful_per_state_mean": _r6(float(np.mean([r["n_useful"] for r in V]))),
         "by_phase": {p: {"n": sum(1 for r in V if r["phase"] == p),
                          "multi_useful": Z.share(V, f("multi_useful"), lambda r, p=p: r["phase"] == p),
                          "unique_useful": Z.share(V, f("unique_useful"), lambda r, p=p: r["phase"] == p)}
                      for p in PHASES},
         "by_kind": {kd: {"multi_useful": Z.share(V, f("multi_useful"), lambda r, kd=kd: r["kind"] == kd),
                          "unique_useful": Z.share(V, f("unique_useful"), lambda r, kd=kd: r["kind"] == kd)}
                     for kd in sorted({r["kind"] for r in rows})}}
    out["A_useful_feasible"] = A
    # B: what exploration reveals
    revs = [(r, x) for r in rows for x in r["actions"] if x["rr"] and x["pg"] is not None]
    Bx = {"states_with_revealing": Z.share(rows, lambda r: F[r["sid"]]["n_revealing"] >= 1),
          "states_with_2plus_revealing": Z.share(rows, lambda r: F[r["sid"]]["n_revealing"] >= 2),
          "revealing_per_state_mean": _r6(float(np.mean([F[r["sid"]]["n_revealing"] for r in rows]))),
          "reveal_spread": Z.mean([(r["game"], F[r["sid"]]["reveal_spread"]) for r in rows
                                   if F[r["sid"]]["reveal_spread"] is not None]),
          "reveal_spread_ge_0.1": Z.share(rows, lambda r: (F[r["sid"]]["reveal_spread"] or 0) >= 0.1,
                                          lambda r: F[r["sid"]]["reveal_spread"] is not None),
          "reveal_value": Z.mean([(r["game"], F[r["sid"]]["reveal_value"]) for r in rows
                                  if F[r["sid"]]["reveal_value"] is not None]),
          "reveal_pivotal": Z.share(rows, f("reveal_pivotal")),
          "reveal_pivotal_per_episode": Z.per_episode(rows, f("reveal_pivotal")),
          "best_is_revealing": Z.share(V, f("best_is_revealing")),
          "pivotal_by_phase": {p: sum(1 for r in rows if r["phase"] == p and F[r["sid"]]["reveal_pivotal"])
                               for p in PHASES},
          "pivotal_by_kind": dict(Counter(r["kind"] for r in rows if F[r["sid"]]["reveal_pivotal"])),
          "calibration_goal": {"n_actions": len([1 for _r, x in revs if x["hg"] is not None]),
                               "mean_p": _r6(float(np.mean([x["pg"] for _r, x in revs if x["hg"] is not None]))),
                               "realised": _r6(float(np.mean([x["hg"] for _r, x in revs if x["hg"] is not None]))),
                               "brier": _r6(float(np.mean([(x["pg"] - x["hg"]) ** 2 for _r, x in revs
                                                           if x["hg"] is not None])))},
          "taken_revealing": Z.share(rows, lambda r: bool(r["taken"].get("rr")) and r["taken"].get("pg") is not None),
          "taken_revealing_found_goal": Z.share(rows, lambda r: bool(r["taken"].get("hg")),
                                                lambda r: bool(r["taken"].get("rr")) and r["taken"].get("hg")
                                                is not None)}
    out["B_reveal"] = Bx
    # C: information gathering versus commitment
    out["C_info_vs_commit"] = {
        "info_and_commit_admissible": Z.share(rows, f("info_and_commit")),
        "info_and_commit_useful": Z.share(V, f("info_and_commit_useful")),
        "info_beats_commit": Z.share(V, f("info_beats_commit")),
        "info_beats_commit_per_episode": Z.per_episode(V, f("info_beats_commit")),
        "commit_beats_info": Z.share(V, f("commit_beats_info")),
        "taken_commit_when_info_better": Z.share(V, f("taken_commit_when_info_better"), f("info_beats_commit")),
        "info_beats_commit_by_phase": {p: sum(1 for r in V if r["phase"] == p and F[r["sid"]]["info_beats_commit"])
                                       for p in PHASES},
        "commit_beats_info_by_phase": {p: sum(1 for r in V if r["phase"] == p and F[r["sid"]]["commit_beats_info"])
                                       for p in PHASES},
    }
    # agent behaviour
    out["agent"] = {
        "taken_useful": Z.share(V, lambda r: bool(F[r["sid"]]["taken_useful"])),
        "taken_revisit": Z.share(rows, f("taken_revisit")),
        "taken_revisit_per_episode": Z.per_episode(rows, f("taken_revisit")),
        "taken_zero_gain": Z.share(V, f("taken_zero_gain")),
        "taken_zero_gain_per_episode": Z.per_episode(V, f("taken_zero_gain")),
        "taken_explores": Z.share(rows, f("taken_explores")),
        "taken_class": dict(Counter(F[r["sid"]]["taken_cls"] for r in rows)),
        "regret_belief": Z.mean([(r["game"], F[r["sid"]]["taken_regret"]) for r in V
                                 if F[r["sid"]]["taken_regret"] is not None]),
        "regret_belief_bins": dict(Counter(_bin(F[r["sid"]]["taken_regret"]) for r in V)),
        "regret_belief_per_episode": Z.per_episode(V, lambda r: F[r["sid"]]["taken_regret"] or 0.0),
        "regret_fi_bins": dict(Counter(str(F[r["sid"]]["taken_fi_regret"]) for r in rows)),
        "history_revisits_share_of_visits": _r6(sum(r["revisits"] for r in rows if r["t"] == r["episode_len"] - 1)
                                                / max(1, sum(r["visits"] for r in rows
                                                             if r["t"] == r["episode_len"] - 1))),
        "steps_remaining_mean": _r6(float(np.mean([r["steps_remaining"] for r in rows]))),
    }
    # prerequisites
    subs = ("use_lamp", "open_goal_loc", "open_target", "transform", "empty_hand")
    out["prereq"] = {s: {"states_admissible": Z.share(rows, lambda r, s=s: s in F[r["sid"]]["prereq_subs"]),
                         "states_useful": Z.share(V, lambda r, s=s: s in F[r["sid"]]["prereq_useful_subs"]),
                         "per_episode_useful": Z.per_episode(V, lambda r, s=s: s in F[r["sid"]]["prereq_useful_subs"]),
                         "taken_when_useful": Z.share(V, lambda r, s=s: r["taken"].get("sub") == s,
                                                      lambda r, s=s: s in F[r["sid"]]["prereq_useful_subs"])}
                     for s in subs}
    out["prereq"]["pending_counts"] = dict(Counter(p for r in rows for p in r["prereq_pending"]))
    out["decision_type"] = dict(Counter(_decision_type(F[r["sid"]], r) for r in rows))
    out["per_game"] = {g: _per_game([r for r in rows if r["game"] == g], F) for g in games}
    return out


def _bin(x: float | None) -> str:
    if x is None:
        return "none"
    return "0" if x <= 1e-6 else "(0,0.5]" if x <= 0.5 else "(0.5,1]" if x <= 1 else ">1"


def _decision_type(fl: dict, r: dict) -> str:
    """Which kinds of option the useful set contains."""
    if not fl["valued"]:
        return "unvalued"
    u = [x for x in r["actions"] if x["useful"]]
    i, c = any(x["x"] for x in u), any(x["cls"] in COMMIT for x in u)
    return "both" if i and c else "info_only" if i else "commit_only" if c else "other_only"


def _per_game(rs: list[dict], F: dict) -> dict:
    fl = [F[r["sid"]] for r in rs]
    return {"kind": rs[0]["kind"], "states": len(rs), "won": rs[0]["won"],
            "search_goal": sum(r["phase"] == "search_goal" for r in rs),
            "unique_useful": sum(x["unique_useful"] for x in fl), "multi_useful": sum(x["multi_useful"] for x in fl),
            "reveal_pivotal": sum(x["reveal_pivotal"] for x in fl),
            "info_beats_commit": sum(x["info_beats_commit"] for x in fl),
            "taken_revisit": sum(x["taken_revisit"] for x in fl), "taken_zero_gain": sum(x["taken_zero_gain"] for x in fl),
            "prereq_useful": sum(bool(x["prereq_useful_subs"]) for x in fl),
            "regret_belief": _r6(sum(x["taken_regret"] or 0 for x in fl))}


# ------------------------------------------------------------------------------------------------ task information

def _logit(p: float) -> float:
    p = min(1 - 1e-3, max(1e-3, p))
    return math.log(p / (1 - p))


def legit_summary(legit: list[dict], b: int = NB) -> dict[str, Any]:
    games = sorted({x["game"] for x in legit})
    Z = Stats(games, b)
    out: dict[str, Any] = {}
    for what in ("goal", "lamp"):
        L = [x for x in legit if x["what"] == what]
        if not L:
            continue
        sub = {"n_receptacle_states": len(L), "n_states": len({x["sid"] for x in L}),
               "mean_p": {v: _r6(float(np.mean([x[v] for x in L]))) for v in ("aw", "bp", "bi", "bm")}}
        for a, bb in (("aw", "bi"), ("aw", "bm"), ("bp", "bi"), ("aw", "bp")):
            key = f"{a}_minus_{bb}"
            sub[key] = {"prob": Z.mean([(x["game"], x[a] - x[bb]) for x in L]),
                        "logodds": Z.mean([(x["game"], _logit(x[a]) - _logit(x[bb])) for x in L]),
                        "share_absdiff_ge_0.1": _r6(float(np.mean([abs(x[a] - x[bb]) >= 0.1 for x in L])))}
        R = [x for x in L if x["revealing"]]
        sub["at_revealing_actions"] = {
            "n": len(R),
            "mean_p": {v: _r6(float(np.mean([x[v] for x in R]))) for v in ("aw", "bp", "bi", "bm")} if R else None,
            "aw_minus_bm_prob": Z.mean([(x["game"], x["aw"] - x["bm"]) for x in R]) if R else None,
            "aw_minus_bm_logodds": Z.mean([(x["game"], _logit(x["aw"]) - _logit(x["bm"])) for x in R]) if R else None,
            "aw_minus_bi_logodds": Z.mean([(x["game"], _logit(x["aw"]) - _logit(x["bi"])) for x in R]) if R else None,
        }
        by_s = defaultdict(list)
        for x in L:
            by_s[x["sid"]].append(x)
        top, rho, top_g = 0, [], defaultdict(list)
        for sid, xs in by_s.items():
            if len(xs) < 2:
                continue
            a = np.array([x["aw"] for x in xs])
            for ref in ("bm",):
                c = np.array([x[ref] for x in xs])
                agree = set(np.flatnonzero(a == a.max())) & set(np.flatnonzero(c == c.max()))
                top += bool(agree)
                top_g[xs[0]["game"]].append(float(bool(agree)))
                if a.std() > 0 and c.std() > 0:
                    rho.append(_spearman(a, c))
        n2 = sum(1 for xs in by_s.values() if len(xs) >= 2)
        sub["ranking_aw_vs_bm"] = {"states": n2, "top1_agree": Z.mean([(g, v) for g, vs in top_g.items() for v in vs]),
                                   "spearman_mean": _r6(float(np.mean(rho))) if rho else None,
                                   "spearman_median": _r6(float(np.median(rho))) if rho else None}
        sub["by_kind"] = {kd: {"n": len(xs), "aw": _r6(float(np.mean([x["aw"] for x in xs]))),
                               "bm": _r6(float(np.mean([x["bm"] for x in xs]))),
                               "logodds_aw_minus_bm": _r6(float(np.mean([_logit(x["aw"]) - _logit(x["bm"])
                                                                         for x in xs])))}
                          for kd in sorted({x["kind"] for x in L}) for xs in [[x for x in L if x["kind"] == kd]]}
        out[what] = sub
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):
            m = x == v
            r[m] = r[m].mean()
        return r

    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def q_table_summary(P: Priors, rows: list[dict]) -> dict[str, Any]:
    """q over all train games vs q over train games whose task requires the type, for the eval games' goal types and
    the receptacle types of their rooms."""
    pairs = Counter()
    for r in rows:
        if r["need_goal"]:
            for rec in r["unexplored"]:
                pairs[(r["goal"], rec.rsplit(" ", 1)[0])] += 1
    out = []
    for (ot, rt), n in pairs.items():
        qa, qt = P.all.q(ot, rt), P.q_task(ot, rt)
        qp, pi = P.pres(ot)
        out.append({"type": ot, "rtype": rt, "weight": n, "q_all": _r6(qa), "q_task": _r6(qt),
                    "q_present": _r6(qp.q(ot, rt)), "pi_present": _r6(pi), "task_games": P.task(ot).games})
    w = np.array([x["weight"] for x in out], float)
    lr = np.array([math.log(x["q_task"] / x["q_all"]) for x in out])
    out.sort(key=lambda x: -x["weight"])
    return {"n_pairs": len(out), "weighted_mean_log_ratio_task_over_all": _r6(float(np.sum(w * lr) / w.sum())),
            "weighted_share_ratio_gt_2": _r6(float(np.sum(w * (lr > math.log(2))) / w.sum())),
            "weighted_share_ratio_lt_half": _r6(float(np.sum(w * (lr < -math.log(2))) / w.sum())),
            "top_pairs": out[:25], "train_games": P.all.games}


# ------------------------------------------------------------------------------------------------ score file map

def score_file_map(archive: Path) -> list[dict]:
    """What the archived score files asked (configs, run metadata and the first record's field names only)."""
    def keys_of(p: Path) -> list[str]:
        with open(p) as f:
            return sorted(json.loads(f.readline()).keys())

    def first_str(p: Path, fields: tuple[str, ...]) -> dict:
        with open(p) as f:
            r = json.loads(f.readline())
        return {k: r[k] for k in fields if isinstance(r.get(k), str)}

    out = []
    for m in NA.S1B_MODELS:
        d = archive / NA.S1B_SCORE.format(model=m)
        cfgs = sorted(d.glob("shard_*/config.json"))
        if cfgs:
            c = json.loads(cfgs[0].read_text())
            out.append({"run": str(d.relative_to(archive)), "model": m, "arms": c.get("arms"),
                        "population": "Stage 1b labelled candidates (agent's sampled proposals) at the 2,973 states",
                        "fields": keys_of(sorted(d.glob("shard_*/scoring.jsonl"))[0])})
    for tag, sub in (("main", "research-HCX-scoring-frozen-2026-12-15/main"),
                     ("swapped", "research-HCX-swap-frozen-2026-12-15/swapped")):
        for d in sorted((archive / "research_2026-12/HCX/runs" / sub).glob("*")):
            meta = sorted(d.glob("run_meta_*.json"))
            sc = sorted(d.glob("scores_*.jsonl"))
            if not meta or not sc:
                continue
            mt = json.loads(meta[0].read_text())
            out.append({"run": str(d.relative_to(archive)), "model": d.name, "arm_set": tag,
                        "states_file": mt["config"]["states"], "states": mt.get("states_in_shard"),
                        "readout": mt["spec"]["readout"], "subset": mt.get("subset"),
                        "fields": keys_of(sc[0]), **first_str(sc[0], ("readout",))})
    for d in sorted((archive / NA.AH_RUNS).glob("offline_*")):
        meta = sorted(d.glob("run_meta_*.json"))
        sc = sorted(d.glob("scores_*.jsonl"))
        if meta and sc:
            mt = json.loads(meta[0].read_text())
            out.append({"run": str(d.relative_to(archive)), "model": mt["config"]["model"],
                        "population": mt["config"].get("run"), "states": mt.get("n_states"),
                        "fields": keys_of(sc[0]), **first_str(sc[0], ("readout",))})
    oc = sorted((archive / NA.OPTIONC).glob("shard_*/config.json"))
    if oc:
        c = json.loads(oc[0].read_text())
        out.append({"run": NA.OPTIONC, "model": c.get("model"), "arms": c.get("arms"), "readout": c.get("readout"),
                    "rules": c.get("rules"), "kind": "closed-loop verifier episodes (accept/reject proposals)"})
    return out


# ------------------------------------------------------------------------------------------------ io

def write_table(rows: list[dict], p: Path = TABLE) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    return TB.write(rows, p)


def read_table(p: Path = TABLE) -> list[dict]:
    return TB.read(p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt") as f:
        return [json.loads(x) for x in f]


