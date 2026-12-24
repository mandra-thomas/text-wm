"""TJF agent pilot (design note Appendix A; reads no judge output, computes no judge score).

Every candidate agent plays the same pilot games under both prompt variants, through the program's ReAct loop
`wf.agent.react.run_episode` with the plain condition `ForesightConfig("none")` (the no-foresight condition of the RQ3
and Option C runs), greedy, 30-step cap, one episode per game and variant. react.py is not edited; the variants are
two thin wrappers:

  VariantAgent  variant F appends `PR.FINISH_SENTENCE` after one space to the end of the archived ReAct system message
                (messages[0], checked to be exactly `REACT_SYSTEM`); variant P passes the messages through untouched.
  FinishEnv     under variant F only, an action equal to "finish" (case-insensitive, after stripping) is intercepted:
                the environment is not stepped; the state is copied with done=True, won unchanged, the action appended
                to the history with the empty observation `FINISH_OBS`, and the episode records ended_by="finish".
                Under variant P the action reaches the environment like any other.

ended_by: "finish" (intercepted), "won" (environment success), "env_done" (the environment ended the episode without
a win), "cap" (30 steps without the environment ending it).

Checkpoint per episode: <out>/<agent>/episodes.jsonl, one line per (variant, game), fsynced; a torn last line is cut on
resume; saved episodes are skipped. Exit codes of `play`: 0 all done, 3 clean stop (SIGUSR1/SIGTERM between
episodes), 4 refused (device), 5 `--max-new-games` reached (the job restarts the ALFWorld server, which leaks memory
per reset, and resumes), 6 harness error (the error is appended to errors.jsonl; the job restarts the servers and
retries the same episode; after three in a row it gives up and the game stays unplayed).

`readout` (CPU) computes the quantities of A.2 per agent and variant; `rule` applies the blind rule of A.3;
`ag_confirm` the Stage B development-game confirmation of AG (4.5).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from wf.research.tjf import params as PR
from wf.research.tjf.gate import ag, wilson

EXIT_STOPPED, EXIT_REFUSED, EXIT_RESTART, EXIT_HARNESS = 3, 4, 5, 6
FINISH_OBS = ""
PLAIN_CONDITION = "none"


# ---------------------------------------------------------------- wrappers


class _UsageSession:
    """Proxy for the agent client's requests session: records the server's token counts, sends the archived payload
    unchanged."""

    def __init__(self, inner: Any, usage: dict):
        self._inner, self._usage = inner, usage

    def post(self, *a, **k):
        r = self._inner.post(*a, **k)
        try:
            if r.ok:
                u = r.json().get("usage") or {}
                self._usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                self._usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        except Exception:  # noqa: BLE001  (a reply without usage counts nothing)
            pass
        return r

    def __getattr__(self, name):
        return getattr(self._inner, name)


class VariantAgent:
    def __init__(self, inner: Any, variant: str):
        if variant not in PR.VARIANTS:
            raise ValueError(variant)
        self.inner, self.variant = inner, variant
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        if hasattr(inner, "_session") and not getattr(inner, "mock", False):
            inner._session = _UsageSession(inner._session, self.usage)

    def reset_usage(self) -> None:
        for k in self.usage:
            self.usage[k] = 0

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 256) -> str:
        if self.variant == "F":
            from wf.scoring.prompts import REACT_SYSTEM

            first = messages[0]
            if first.get("role") != "system" or first.get("content") != REACT_SYSTEM:
                raise RuntimeError("variant F: messages[0] is not the archived ReAct system message")
            messages = [{**first, "content": first["content"] + " " + PR.FINISH_SENTENCE}] + list(messages[1:])
        self.usage["calls"] += 1
        return self.inner.complete(messages, max_tokens=max_tokens)


def is_finish(action: str) -> bool:
    return (action or "").strip().lower() == PR.FINISH_ACTION


class FinishEnv:
    """Delegates everything to the ALFWorld client except reset and step (see the module docstring)."""

    def __init__(self, inner: Any, variant: str):
        if variant not in PR.VARIANTS:
            raise ValueError(variant)
        self.inner, self.variant = inner, variant
        self.finished = False
        self.finish_step: int | None = None
        self.last = None
        self.in_admissible: list[bool] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self, game_id: str, split: str):
        self.finished, self.finish_step, self.in_admissible = False, None, []
        self.last = self.inner.reset(game_id, split)
        return self.last

    def step(self, state, action: str):
        if self.variant == "F" and is_finish(action):
            self.finished = True
            self.finish_step = state.step + 1
            self.in_admissible.append(True)  # a legal action under F, not an inadmissible one
            self.last = dataclasses.replace(state, done=True, won=state.won, step=state.step + 1,
                                            observation=FINISH_OBS,
                                            history=list(state.history) + [(action, FINISH_OBS)])
            return self.last
        self.in_admissible.append(action in (state.admissible or []))
        self.last = self.inner.step(state, action)
        return self.last


def ended_by(env: FinishEnv, ep: dict, cap: int = PR.AGENT_STEP_CAP) -> str:
    if env.finished:
        return "finish"
    if ep["success"]:
        return "won"
    if env.last is not None and env.last.done:
        return "env_done"
    if ep["steps"] >= cap:
        return "cap"
    raise RuntimeError(f"{ep['game_id']}: episode ended after {ep['steps']} steps without done, finish or cap")


def play_one(env: Any, agent: Any, game_id: str, variant: str, agent_tag: str, split: str = "train",
             cap: int = PR.AGENT_STEP_CAP) -> dict:
    from wf.agent.foresight import ForesightConfig
    from wf.agent.react import run_episode

    fe, va = FinishEnv(env, variant), VariantAgent(agent, variant)
    t0 = time.time()
    ep = run_episode(fe, va, game_id, split, f"TJF-pilot|{agent_tag}|{variant}", ForesightConfig(PLAIN_CONDITION),
                     step_cap=cap)
    wall = time.time() - t0
    last = fe.last
    steps = [[s["executed"], s["real_obs"]] for s in ep["trace"]]
    return {
        "key": f"{variant}|{game_id}", "agent": agent_tag, "variant": variant, "game_id": game_id,
        "split": split, "success": bool(ep["success"]), "ended_by": ended_by(fe, ep, cap), "n_steps": ep["steps"],
        "finish_step": fe.finish_step, "task_line": last.task_line if last is not None else "",
        "first_observation": last.first_observation if last is not None else "",
        "steps": steps, "format_error": [bool(s["executed_format_error"]) for s in ep["trace"]],
        "in_admissible": list(fe.in_admissible), "wall_seconds": round(wall, 2), "usage": dict(va.usage),
        "trace": ep["trace"],
    }


# ---------------------------------------------------------------- checkpointed play


def read_episodes(path: Path) -> list[dict]:
    """Saved episodes; a torn last line is cut (file rewritten)."""
    if not path.exists():
        return []
    text = path.read_text()
    rows, good = [], 0
    for ln in text.split("\n"):
        if not ln.strip():
            good += len(ln) + 1
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            break
        good += len(ln) + 1
    keep = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    if keep != text:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(keep)
        os.replace(tmp, path)
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: duplicate episodes")
    return rows


def _append(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def play(out: Path, agent_tag: str, games: Sequence[str], variants: Sequence[str], env: Any, agent: Any,
         max_new_games: int | None = None, meta: dict | None = None) -> int:
    from wf.research.tjf import score as S

    d = Path(out) / agent_tag
    d.mkdir(parents=True, exist_ok=True)
    ep_path = d / "episodes.jsonl"
    done = {r["key"] for r in read_episodes(ep_path)}
    games_sha = hashlib.sha256(json.dumps(list(games)).encode()).hexdigest()
    rm = d / "run_meta.json"
    cur = json.loads(rm.read_text()) if rm.exists() else {"agent": agent_tag, "games_sha": games_sha,
                                                         "n_games": len(games), "variants": list(variants),
                                                         "params_sha": PR.params_sha(), "jobs": []}
    for k, v in (("games_sha", games_sha), ("params_sha", PR.params_sha()), ("variants", list(variants))):
        if cur[k] != v:
            raise SystemExit(f"{rm}: saved {k} {cur[k]!r} differs from this run's {v!r}")
    cur["jobs"].append({**(meta or {}), "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "saved_before": len(done)})
    S.write_atomic(rm, cur)
    n_new = 0
    # paired order: each game under P, then under F
    for g in games:
        for v in variants:
            key = f"{v}|{g}"
            if key in done:
                continue
            if S.stop_requested():
                print(f"clean stop before {key}", flush=True)
                return EXIT_STOPPED
            if max_new_games is not None and n_new >= max_new_games:
                print(f"{n_new} episodes played: restart the server and resume", flush=True)
                return EXIT_RESTART
            try:
                row = play_one(env, agent, g, v, agent_tag)
            except Exception as e:  # noqa: BLE001  (harness error: logged, the job restarts the servers)
                _append(d / "errors.jsonl", {"key": key, "error": f"{type(e).__name__}: {e}"[:2000],
                                             "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
                print(f"harness error on {key}: {type(e).__name__}: {e}", flush=True)
                return EXIT_HARNESS
            _append(ep_path, row)
            done.add(key)
            n_new += 1
    return 0


# ---------------------------------------------------------------- readout (A.2)


def max_run(actions: Sequence[str]) -> int:
    best = cur = 0
    prev = object()
    for a in actions:
        cur = cur + 1 if a == prev else 1
        prev = a
        best = max(best, cur)
    return best


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": list(wilson(k, n)) if n else None}


def _deciles(xs: Sequence[int]) -> dict:
    if not xs:
        return {"n": 0, "median": None, "deciles": None}
    a = np.asarray(xs, dtype=float)
    return {"n": len(xs), "median": float(np.median(a)),
            "deciles": [float(np.percentile(a, q)) for q in range(10, 100, 10)]}


def _default_kind(task_line: str) -> str:
    from wf.research.tjf.goal import from_task_line

    return from_task_line(task_line).kind


def _default_sat(steps, task_line: str) -> bool:
    from wf.research.tjf.goal import from_task_line
    from wf.research.tjf.recon import reconstruct

    return bool(reconstruct(steps, from_task_line(task_line).as_g())["sat"])


def readout_one(eps: Sequence[dict], n_errors: int = 0, kind_fn: Callable[[str], str] = _default_kind,
                sat_fn: Callable[[Any, str], bool] = _default_sat) -> dict:
    succ = [e for e in eps if e["success"]]
    fail = [e for e in eps if not e["success"]]
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        by_kind[kind_fn(e["task_line"])].append(e)
    fin = [e for e in fail if e["ended_by"] == "finish"]
    sat_s = [sat_fn(e["steps"], e["task_line"]) for e in succ]
    sat_f = [sat_fn(e["steps"], e["task_line"]) for e in fail]
    n_steps = sum(len(e["steps"]) for e in eps)
    # an intercepted finish is a legal action under F and counts as admissible (FinishEnv records it so)
    inadm = sum(1 for e in eps for x in e["in_admissible"] if not x)
    fmt = sum(1 for e in eps for x in e["format_error"] if x)
    return {
        "n": len(eps),
        "success": _rate(len(succ), len(eps)),
        "success_by_kind": {k: _rate(sum(e["success"] for e in v), len(v)) for k, v in sorted(by_kind.items())},
        "success_length_by_kind": {k: _deciles([e["n_steps"] for e in v if e["success"]])
                                   for k, v in sorted(by_kind.items())},
        "cap_share_of_failures": _rate(sum(e["ended_by"] == "cap" for e in fail), len(fail)),
        "env_done_failures": sum(e["ended_by"] == "env_done" for e in fail),
        "finish_share_of_failures": _rate(len(fin), len(fail)),
        "finish_median_step": float(np.median([e["finish_step"] for e in fin])) if fin else None,
        "loop_share": _rate(sum(max_run([s[0] for s in e["steps"]]) >= PR.LOOP_RUN for e in eps), len(eps)),
        "parser_agreement_successes": _rate(sum(sat_s), len(sat_s)),
        "settled_share_failures": _rate(sum(not x for x in sat_f), len(sat_f)),
        "inadmissible_share_steps": _rate(inadm, n_steps),
        "format_error_share_steps": _rate(fmt, n_steps),
        "harness_errors": n_errors,
        "wall_seconds_per_episode": float(np.mean([e["wall_seconds"] for e in eps])) if eps else None,
        "prompt_tokens_per_episode": float(np.mean([e["usage"]["prompt_tokens"] for e in eps])) if eps else None,
        "completion_tokens_per_episode": float(np.mean([e["usage"]["completion_tokens"] for e in eps])) if eps else None,
        "calls_per_episode": float(np.mean([e["usage"]["calls"] for e in eps])) if eps else None,
    }


def pilot_readout(root: Path, games: Sequence[str] | None = None, **fns) -> dict:
    """Per agent and variant (A.2), from <root>/<agent>/episodes.jsonl. Missing episodes are counted, not imputed."""
    out: dict[str, Any] = {"agents": {}, "params_sha": PR.params_sha()}
    for agent_tag in PR.AGENTS:
        p = Path(root) / agent_tag / "episodes.jsonl"
        if not p.exists():
            continue
        eps = read_episodes(p)
        errs = len((Path(root) / agent_tag / "errors.jsonl").read_text().splitlines()) \
            if (Path(root) / agent_tag / "errors.jsonl").exists() else 0
        per = {}
        for v in PR.VARIANTS:
            ev = [e for e in eps if e["variant"] == v]
            if not ev:
                continue
            r = readout_one(ev, errs, **fns)
            if games is not None:
                r["n_missing"] = len(set(games) - {e["game_id"] for e in ev})
            per[v] = r
        out["agents"][agent_tag] = per
    return out


# ---------------------------------------------------------------- blind rule (A.3) and AG confirmation (4.5)


def developers(agents: Iterable[str]) -> set[str]:
    """Qwen3-8B and Qwen3.5-9B count as one developer (A.3, D4)."""
    devs = set()
    for a in agents:
        d = PR.JUDGES[a].developer
        for grp in PR.ONE_DEVELOPER:
            if a in grp:
                d = "|".join(grp)
        devs.add(d)
    return devs


def blind_rule(rates: dict[str, dict[str, tuple[int, int]]], finish: dict[str, tuple[int, int]]) -> dict:
    """rates: agent -> variant -> (successes, episodes); finish: agent -> (finish-ended failures, failures) under F.
    Exact arithmetic (fractions) at the 10-point and 10% boundaries."""
    admitted = {v: [a for a in PR.AGENTS if v in rates.get(a, {}) and ag(*rates[a][v])["pass"]] for v in PR.VARIANTS}
    n = {v: len(developers(admitted[v])) for v in PR.VARIANTS}
    out: dict[str, Any] = {"admitted_by_variant": admitted, "n_developers": n}
    if n["P"] < PR.MIN_DEVELOPERS and n["F"] < PR.MIN_DEVELOPERS:
        return {**out, "variant": None, "stage_b": "not assessable (agents)", "finish_stratum": None,
                "conditions": None, "admitted": []}
    ca = n["F"] >= PR.MIN_DEVELOPERS and n["F"] >= n["P"]
    cost = {}
    for a in admitted["F"]:
        if "P" not in rates.get(a, {}):
            cost[a] = None
            continue
        (kp, np_), (kf, nf) = rates[a]["P"], rates[a]["F"]
        cost[a] = Fraction(kp, np_) - Fraction(kf, nf)
    cb = all(c is not None and c <= Fraction(1, 10) for c in cost.values())
    exposed = [a for a in admitted["F"] if finish.get(a, (0, 0))[1] > 0
               and Fraction(*finish[a]) >= Fraction(1, 10)]
    cc = len(exposed) >= PR.FINISH_MIN_AGENTS
    use_f = ca and cb and cc
    v = "F" if use_f else "P"
    adm = admitted[v]
    return {**out, "variant": v,
            "conditions": {"a": ca, "b": cb, "c": cc, "cost_P_minus_F": {a: None if c is None else float(c)
                                                                       for a, c in cost.items()},
                           "finish_exposed_agents": exposed},
            "finish_stratum": "assessed" if use_f else "not assessable (exposure)",
            "admitted": adm,
            "stage_b": "proceeds" if len(developers(adm)) >= PR.MIN_DEVELOPERS else "not assessable (agents)"}


def rule_inputs(readout: dict) -> tuple[dict, dict]:
    rates, finish = {}, {}
    for a, per in readout["agents"].items():
        rates[a] = {v: (r["success"]["k"], r["success"]["n"]) for v, r in per.items()}
        if "F" in per:
            f = per["F"]["finish_share_of_failures"]
            finish[a] = (f["k"], f["n"])
    return rates, finish


def ag_confirm(admitted: Sequence[str], dev_counts: dict[str, tuple[int, int]]) -> dict:
    """4.5: each admitted agent is confirmed on Stage B development games by the same band; at least two developers
    must remain, otherwise Stage B is "not assessable (agents)"."""
    per = {a: ag(*dev_counts[a]) if a in dev_counts else {"pass": False, "why": "no development games"}
           for a in admitted}
    kept = [a for a in admitted if per[a]["pass"]]
    return {"per_agent": per, "admitted": kept, "n_developers": len(developers(kept)),
            "stage_b": "proceeds" if len(developers(kept)) >= PR.MIN_DEVELOPERS else "not assessable (agents)"}


# ---------------------------------------------------------------- CLI


def _cli_play(a) -> int:
    from wf.agent.react import AgentClient
    from wf.env.server import AlfworldClient
    from wf.research.tjf import score as S

    if a.agent not in PR.AGENTS:
        raise SystemExit(f"{a.agent} is not a TJF agent {PR.AGENTS}")
    j = PR.JUDGES[a.agent]
    if a.expect_gpu:
        try:
            S.check_device(a.expect_gpu)
        except S.Refused as e:
            print(e, flush=True)
            return EXIT_REFUSED
    games = json.loads(Path(a.games).read_text())
    if a.n is not None:
        games = games[: a.n]
    elif len(games) != PR.PILOT_N_GAMES:
        raise SystemExit(f"the pilot plays {PR.PILOT_N_GAMES} games; the file lists {len(games)}")
    S.install_signal_handlers()
    agent = AgentClient(model=j.spec.hf_id, temperature=PR.AGENT_TEMPERATURE)
    env = AlfworldClient()
    meta = {"job": os.environ.get("SLURM_JOB_ID"), "commit": S.git_commit(), "hf_id": j.spec.hf_id,
            "revision": j.spec.revision, "precision": PR.AGENT_PRECISION, "device": S.gpu_name(),
            "mock_env": env.mock, "mock_agent": agent.mock, "games_file": str(a.games)}
    return play(Path(a.out), a.agent, games, a.variants.split(","), env, agent, a.max_new_games, meta)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wf.research.tjf.agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--agent", required=True)
    p.add_argument("--games", required=True, help="JSON list of pilot game ids (part 1 splits.pilot_games)")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=None, help="first n games only (smoke: 5)")
    p.add_argument("--variants", default="P,F")
    p.add_argument("--max-new-games", type=int, default=None)
    p.add_argument("--expect-gpu", default=None)
    r = sub.add_parser("readout")
    r.add_argument("--root", required=True)
    r.add_argument("--games", default=None)
    r.add_argument("--out", required=True)
    b = sub.add_parser("rule")
    b.add_argument("--readout", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from wf.research.tjf import score as S

    if a.cmd == "play":
        return _cli_play(a)
    if a.cmd == "readout":
        games = json.loads(Path(a.games).read_text()) if a.games else None
        S.write_atomic(Path(a.out), pilot_readout(Path(a.root), games))
        return 0
    rd = json.loads(Path(a.readout).read_text())
    S.write_atomic(Path(a.out), {**blind_rule(*rule_inputs(rd)), "readout_sha": hashlib.sha256(
        Path(a.readout).read_bytes()).hexdigest()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
