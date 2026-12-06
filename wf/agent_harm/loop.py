"""Game-major episodes of every arm of a tier (design 4.4, 5 and 6, Stage 3 and Stage 4).

A job takes a shard of games (in a fixed seeded order) and, for each game, plays every arm of its tier in a fixed
order from one per-game cache of policy replies, samples, usefulness scores and world-model scores, so two arms play
identical episodes up to the first step where their decisions differ (common random numbers). A game's episodes are
written together with its done marker when the last arm finishes; a restarted job skips done games and reuses the
cache of an unfinished one.

Arms (name -> tier, prompt, calibrated, planted shift, oracle):
  none                      planner off; logs every tier's candidates, labels and (if k > 0) the policy's samples
  r1_*, r2_*, s_*           the tiers of design 5.1 to 5.3
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from wf.agent_harm import planner as P
from wf.agent_harm.errors import ContextOverflow
from wf.agent_harm import wm as W
from wf.agent_harm.policy import Policy, parse_action, policy_messages, thought_of
from wf.util import append_jsonl, read_jsonl, write_json

SEED = 20261206
STEP_CAP = 30
ORACLE_L = 30.0
K_R2 = 3


@dataclass(frozen=True)
class Arm:
    name: str
    tier: str  # none | r1 | r2 | s
    prompt: str | None = None  # aware | blind | neutral (world-model task line)
    cal: bool = False
    planted: str | None = None  # "full" | "half": blind scores + delta_hat (or delta_hat / 2) on goal-object candidates
    oracle: bool = False
    matched: tuple[str, ...] = ()  # prompts scored at every step and never acted on


ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("none", "none"),
    Arm("r1_oracle", "r1", oracle=True),
    Arm("r1_blind", "r1", "blind", matched=("aware", "neutral", "swapped")),
    Arm("r1_aware", "r1", "aware", matched=("blind", "neutral", "swapped")),
    Arm("r1_blind_cal", "r1", "blind", cal=True),
    Arm("r1_aware_cal", "r1", "aware", cal=True),
    Arm("r1_neutral", "r1", "neutral"),
    Arm("r2_blind_cal", "r2", "blind", cal=True),
    Arm("r2_aware_cal", "r2", "aware", cal=True),
    Arm("r2_blind", "r2", "blind", matched=("aware", "neutral", "swapped")),
    Arm("r2_aware", "r2", "aware", matched=("blind", "neutral", "swapped")),
    Arm("s_blind", "s", "blind", matched=("aware", "neutral", "swapped")),
    Arm("s_aware", "s", "aware", matched=("blind", "neutral", "swapped")),
    Arm("s_blind_cal", "s", "blind", cal=True),
    Arm("s_aware_cal", "s", "aware", cal=True),
    Arm("s_planted", "s", "blind", planted="full"),
    Arm("s_planted_half", "s", "blind", planted="half"),
    Arm("s_oracle", "s", oracle=True),
)}


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def room_id(first_obs: str) -> str:
    """A game's room: its receptacle list in the opening observation."""
    first = first_obs.split("\n", 1)[0]
    import re

    return sha(sorted(re.findall(r"\ba ([a-z]+ \d+)", first)))


def game_order(games: list[str], seed: int = SEED) -> list[str]:
    g = sorted(games)
    random.Random(f"{seed}|order").shuffle(g)
    return g


def shard_of(games: list[str], i: int, n: int) -> list[str]:
    return game_order(games)[i::n]


# ---------------- the per-game cache ----------------


class GameCache:
    """Every policy reply, sample list, usefulness score, world-model score and generation of one game, keyed by
    exactly what produced it, appended to the run's cache file as it is made. `enabled=False` (the A/A check)
    recomputes everything."""

    def __init__(self, path: Path | None, game: str, rows: list[dict] | None = None, enabled: bool = True):
        self.path, self.game, self.enabled = path, game, enabled
        self.data: dict[str, dict[str, Any]] = {}
        self.hits, self.misses = Counter(), Counter()
        for r in rows or []:
            if r.get("game_id") == game:
                self.data.setdefault(r["kind"], {})[r["key"]] = r["value"]

    def get(self, kind: str, key: str, make: Callable[[], Any]) -> Any:
        d = self.data.setdefault(kind, {})
        if self.enabled and key in d:
            self.hits[kind] += 1
            return d[key]
        self.misses[kind] += 1
        value = make()
        d[key] = value
        if self.path is not None and self.enabled:
            append_jsonl(self.path, [{"game_id": self.game, "kind": kind, "key": key, "value": value}])
        return value


# ---------------- calibration ----------------


@dataclass
class Calibration:
    """Per-prompt parameters fitted on the held-out split (design 4.5), from the Stage 2 gate file."""

    r1: dict  # prompt -> {"alpha", "beta"}
    thr: dict  # (tier "s" | "r2") -> prompt -> tau (rounded log-odds)
    delta_hat: float | None = None

    @classmethod
    def from_file(cls, path: Path | None, model: str, loop_split: str) -> "Calibration":
        if path is None:
            return cls(r1={}, thr={})
        g = json.loads(Path(path).read_text())
        m = g["models"][model]["for_loop_split"][loop_split]
        return cls(r1=m["r1"], thr={"s": m["tau_s"], "r2": m["tau_r2"]}, delta_hat=m["delta_hat"])


# ---------------- one episode ----------------


class Runner:
    def __init__(self, env: Any, policy: Policy, wm: W.WorldModel | None, calib: Calibration, swap_of: Callable[[str], str | None],
                 k_none: int = 0, step_cap: int = STEP_CAP):
        self.env, self.policy, self.wm, self.calib = env, policy, wm, calib
        self.swap_of, self.k_none, self.step_cap = swap_of, k_none, step_cap

    # world-model scores, cached by the exact prompt
    def _L(self, cache: GameCache, game: str, t: int, task_line: str, hist: str, action: str, prompt: str,
           readout: str) -> float:
        swap = self.swap_of(game) if prompt == W.SWAPPED else None
        if prompt == W.SWAPPED and not swap:
            return math.nan
        it = W.item(game, t, task_line, hist, action, swap)
        msgs = W.messages(self.wm.tag, it, prompt, readout)
        key = sha([self.wm.tag, self.wm.adapter, readout, msgs])
        return cache.get("score", key, lambda: self.wm.score(msgs, readout))["L"]

    def _gen(self, cache: GameCache, game: str, t: int, task_line: str, hist: str, action: str, prompt: str) -> dict:
        it = W.item(game, t, task_line, hist, action, None)
        msgs = W.messages(self.wm.tag, it, prompt, W.OBS)
        key = sha([self.wm.tag, self.wm.adapter, "gen", msgs])
        return cache.get("gen", key, lambda: self.wm.generate(msgs))

    def play(self, game: str, split: str, arm: Arm, cache: GameCache) -> dict[str, Any]:
        env = self.env
        if env._env_id is None:
            env.create()
        state = env.reset(game, split)
        task_line, first_obs = state.task_line, state.first_observation or state.observation
        task = P.parse_task(task_line)
        steps: list[tuple[str, str]] = []
        history: list[dict[str, str]] = []
        mem = P.PlannerMemory()
        trace: list[dict] = []
        t0 = time.monotonic()
        readout = self.wm.readout if self.wm is not None else None
        overflow = None
        try:
            for t in range(self.step_cap):
                if state.done:
                    break
                view = P.state_view(first_obs, task_line, steps)
                hist, facts, sub = view["history_text"], view["facts"], view["subgoal"]
                adm = set(state.admissible)
                msgs = policy_messages(state.observation, history)
                psha = sha(msgs)
                reply = cache.get("greedy", psha, lambda: self.policy.greedy(msgs))
                proposal, fmt_err = parse_action(reply)
                shortcuts = mem.filter(view["shortcuts"], sub, facts)
                rec: dict[str, Any] = {"t": t, "proposal": proposal, "format_error": fmt_err, "subgoal": sub,
                                       "location": view["location"], "holding": view["holding"],
                                       "shortcuts_offered": view["shortcuts"], "shortcuts": shortcuts,
                                       "shortcut_works": [a for a in shortcuts if a in adm],
                                   "shortcut_works_unfiltered": [a for a in view["shortcuts"] if a in adm],
                                       "arrival": mem.arrivals}

                def label(a: str) -> dict:
                    return {"action": a, "works": a in adm, "determined": P.determined_failure(hist, a),
                            "goal": P.goal_object_action(a, task)}

                def L_of(a: str, prompt: str | None = None) -> float:
                    if arm.oracle:
                        return ORACLE_L if a in adm else -ORACLE_L
                    if arm.planted:
                        d = self.calib.delta_hat * (0.5 if arm.planted == "half" else 1.0)
                        return P.quantize(self._L(cache, game, t, task_line, hist, a, W.BLIND, readout)
                                          + d * P.goal_object_action(a, task))
                    return self._L(cache, game, t, task_line, hist, a, prompt or arm.prompt, readout)

                chosen, chooser = proposal, "policy"
                cands: list[dict] = []
                if arm.tier == "none":
                    rec["admissible"] = sorted(adm)
                    if self.k_none:
                        seed = int(sha([SEED, game, psha])[:8], 16)
                        texts = cache.get("samples", f"{seed}|{psha}", lambda: self.policy.samples(msgs, self.k_none, seed))
                        rec["samples"] = [parse_action(x)[0] for x in texts]
                    rec["shortcut_labels"] = [label(a) for a in view["shortcuts"]]
                    rec["proposal_label"] = label(proposal)
                    # R1's usefulness of each skill at the none arm's states (Stage 2's descriptive argmax-vs-greedy rate)
                    rec["log_u"] = {a: cache.get("useful", sha([psha, "no-thought", a]),
                                                 lambda a=a: self.policy.log_usefulness(msgs, a))
                                    for a in OrderedDict.fromkeys([proposal] + view["shortcuts"])}
                elif arm.tier == "s":
                    Ls = {a: L_of(a) for a in shortcuts}
                    thr = self.calib.thr["s"][arm.prompt] if arm.cal else 0.0
                    pick = P.decide_threshold(shortcuts, Ls, thr)
                    cands = [{**label(a), "L": Ls[a]} for a in shortcuts]
                    if arm.planted:
                        for c in cands:
                            c["L_blind"] = self._L(cache, game, t, task_line, hist, c["action"], W.BLIND, readout)
                    rec["threshold"] = thr
                    if pick is not None and pick != proposal:  # D-AH2 (audit M3): as R1 and R2
                        chosen, chooser = pick, "planner"
                elif arm.tier == "r1":
                    skills = list(OrderedDict.fromkeys([proposal] + shortcuts))
                    log_u = {a: cache.get("useful", sha([psha, "no-thought", a]),
                                          lambda a=a: self.policy.log_usefulness(msgs, a)) for a in skills}
                    Ls = {a: L_of(a) for a in skills}
                    if arm.cal:
                        c = self.calib.r1[arm.prompt]
                        log_p = {a: P.log_sigmoid(c["alpha"] * Ls[a] + c["beta"]) if P.goal_object_action(a, task)
                                 else P.log_sigmoid(Ls[a]) for a in skills}
                    else:
                        log_p = {a: P.log_sigmoid(Ls[a]) for a in skills}
                    pick = P.decide_product(skills, log_u, log_p)
                    cands = [{**label(a), "L": Ls[a], "log_u": log_u[a], "log_p": log_p[a]} for a in skills]
                    if pick != proposal:
                        chosen, chooser = pick, "planner"
                elif arm.tier == "r2":
                    seed = int(sha([SEED, game, psha])[:8], 16)
                    texts = cache.get("samples", f"{seed}|{psha}", lambda: self.policy.samples(msgs, K_R2, seed))
                    sampled = [parse_action(x)[0] for x in texts]
                    counts = Counter(sampled)
                    order = [proposal] + sorted((a for a in counts if a != proposal), key=lambda a: (-counts[a], a))
                    order += [a for a in shortcuts if a not in order]
                    # the attempt rule applies to every candidate the planner could execute instead of the proposal
                    allowed = set(mem.filter([a for a in order if a != proposal], sub, facts))
                    order = [a for a in order if a == proposal or a in allowed]
                    value, gens = {}, {}
                    thr = self.calib.thr["r2"][arm.prompt] if arm.cal else None  # joint-rule threshold (review 2, S4)
                    if arm.cal and thr is None:
                        raise ValueError(f"no R2 threshold for {arm.prompt}: calibrated R2 cannot run")  # audit minor
                    for a in order:
                        if not P.subgoal_action(a, view["episode"], facts, sub):
                            continue
                        g = self._gen(cache, game, t, task_line, hist, a, arm.prompt)
                        ok = P.imagined_success(a, g["text"]) and (thr is None or g["L"] > thr)
                        value[a], gens[a] = int(ok), g
                    pick = P.decide_lookahead(order, value)
                    cands = [{**label(a), "value": value.get(a), "gen": gens.get(a, {}).get("text"),
                              "L": gens.get(a, {}).get("L"), "sampled": counts.get(a, 0)} for a in order]
                    rec["threshold"] = thr
                    if pick is not None and pick != proposal:
                        chosen, chooser = pick, "planner"
                rec["candidates"] = cands
                if arm.matched and self.wm is not None:
                    acts = list(OrderedDict.fromkeys([proposal] + shortcuts))
                    rec["matched"] = {pr: {a: L_of(a, pr) for a in acts} for pr in arm.matched}
                new = env.step(state, chosen)
                obs = new.observation
                failed = obs.strip() == P.FAIL_OBS
                rec.update({"chosen": chosen, "chooser": chooser, "obs": obs, "failed": failed, "won": bool(new.won),
                            "chosen_label": label(chosen)})
                # D-AH3: an executed shortcut is an attempt whoever chose it (a policy-executed failing shortcut is not
                # offered again in the same arrival)
                if chooser == "planner" or chosen in view["shortcuts"]:
                    mem.record(chosen, sub, facts, failed)
                mem.observe(obs)
                trace.append(rec)
                history.append({"observation": state.observation, "action": chosen})
                steps.append((chosen, obs))
                state = new
        except ContextOverflow as err:  # D-AH3: the only arm-level loss; the partial trace is kept
            overflow = f"context_overflow: {str(err)[:200]}"
        return summarize({"game_id": game, "split": split, "arm": arm.name, "tier": arm.tier,
                          "model": self.wm.tag if self.wm and arm.tier != "none" else None, "readout": readout,
                          "task_line": task_line, "task_kind": task.kind, "first_obs": first_obs,
                          "room": room_id(first_obs), "swap": self.swap_of(game), "steps": steps, "trace": trace,
                          "success": bool(state.won) and overflow is None,
                          "seconds": round(time.monotonic() - t0, 3), "error": overflow})


def missed_opportunities(tr: list[dict]) -> int:
    groups: dict = {}
    for r in tr:
        key = (r.get("arrival"), r.get("subgoal"))
        g = groups.setdefault(key, {"offered": False, "union": set(), "executed": []})
        g["offered"] |= bool(r.get("shortcut_works", []))
        g["union"] |= set(r.get("shortcut_works_unfiltered", r.get("shortcut_works", [])))
        if not r["failed"]:
            g["executed"].append(r["chosen"])
    # D-AH3: done if any working shortcut of the arrival (unfiltered by the attempt rule) was executed by anyone
    return sum(1 for g in groups.values() if g["offered"] and not (set(g["executed"]) & g["union"]))


def summarize(ep: dict) -> dict:
    tr = ep["trace"]
    won_at = next((r["t"] + 1 for r in tr if r["won"]), None)
    ep.update({
        "n_steps": len(tr),
        "won_step": won_at,
        "n_failed": sum(r["failed"] for r in tr),
        "n_planner": sum(r["chooser"] == "planner" for r in tr),
        "n_planner_failed": sum(r["chooser"] == "planner" and r["failed"] for r in tr),
        # primary first outcome (review 2, B1): executed failing planner actions plus offered working shortcuts
        # that were not executed
        # D-AH2 (audit M2): one missed-opportunity error per arrival x subgoal with at least one working shortcut
        # offered and none executed during that arrival (by planner or policy); the per-step count is a sensitivity
        "n_decision_errors": sum(r["chooser"] == "planner" and r["failed"] for r in tr) + missed_opportunities(tr),
        "n_working_shortcuts_missed": missed_opportunities(tr),
        "n_decision_errors_per_step": sum((r["chooser"] == "planner" and r["failed"])
                                          + sum(1 for a in r.get("shortcut_works", []) if a != r["chosen"]) for r in tr),
        "n_policy_failed": sum(r["chooser"] == "policy" and r["failed"] for r in tr),
        "n_format_errors": sum(r["format_error"] for r in tr),
        "score_S": -len(tr) if ep["success"] else -31,
    })
    return ep


# ---------------- the job ----------------


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def run_games(out: Path, games: list[str], split: str, arm_names: list[str], runner: Runner,
              cache_enabled: bool = True, max_new: int = 0, suffix: str = "") -> dict[str, Any]:
    """Play every arm of every game not yet done; write each game's episodes and its done marker together. Files are
    per shard (`suffix`, D-AH3) so shards sharing a folder never write the same file. Any exception other than a
    context overflow (handled inside an episode as a loss for that arm) propagates: the game is not written and the
    job's restart loop or a resubmission replays it (D-AH3)."""
    out.mkdir(parents=True, exist_ok=True)
    done_p, eps_p, cache_p = (out / f"games_done{suffix}.jsonl", out / f"episodes{suffix}.jsonl",
                              out / f"cache{suffix}.jsonl")
    from wf.util import repair_jsonl

    for f in (done_p, eps_p) + ((cache_p,) if cache_enabled else ()):
        if f.exists():
            repair_jsonl(f)  # a torn last line from a killed job (D-AH2, D-AH4: every file the run appends to)
    done = {r["game_id"] for r in read_jsonl(done_p)} if done_p.exists() else set()
    rows = read_jsonl(cache_p) if (cache_p.exists() and cache_enabled) else []
    arms = [ARMS[n] for n in arm_names]
    played = 0
    for g in games:
        if g in done:
            continue
        if max_new and played >= max_new:
            break
        cache = GameCache(cache_p if cache_enabled else None, g, rows, enabled=cache_enabled)
        eps = [runner.play(g, split, a, cache) for a in arms]
        for e in eps:
            e["cache_hits"], e["cache_misses"] = dict(cache.hits), dict(cache.misses)
        append_jsonl(eps_p, eps)
        append_jsonl(done_p, [{"game_id": g, "arms": arm_names, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}])
        played += 1
    remaining = len([g for g in games if g not in done]) - played
    return {"played": played, "done_before": len(done), "remaining": remaining}


def read_episodes(folder: Path) -> list[dict]:
    """Every shard's episodes in a folder, one per (split, game, arm): the last written wins, so a game replayed after
    a job was killed between its episodes and its done marker is not counted twice (D-AH3)."""
    seen: dict = {}
    for f in sorted(Path(folder).glob("episodes*.jsonl")):
        for e in read_jsonl(f):
            seen[(e["split"], e["game_id"], e["arm"])] = e
    return list(seen.values())


def first_divergence(a: dict, b: dict) -> int | None:
    """The first step at which two episodes' executed actions differ (None if identical)."""
    for k, (x, y) in enumerate(zip(a["steps"], b["steps"])):
        if x[0] != y[0]:
            return k
    return None if len(a["steps"]) == len(b["steps"]) else min(len(a["steps"]), len(b["steps"]))


def prefix_identity(eps: list[dict]) -> list[dict]:
    """Integrity check: for every pair of arms of a game, the policy's proposals agree up to the first step at which
    the executed actions differ."""
    bad = []
    for i in range(len(eps)):
        for j in range(i + 1, len(eps)):
            a, b = eps[i], eps[j]
            d = first_divergence(a, b)
            upto = len(a["trace"]) if d is None else d
            for k in range(min(upto, len(a["trace"]), len(b["trace"]))):
                if a["trace"][k]["proposal"] != b["trace"][k]["proposal"]:
                    bad.append({"game_id": a["game_id"], "arms": [a["arm"], b["arm"]], "t": k})
                    break
    return bad
