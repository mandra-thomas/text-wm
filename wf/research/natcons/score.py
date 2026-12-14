"""Matched-state scoring of the natural decision states (GPU; one model per job; resumable per state).

  python -m wf.research.natcons.score --model TAG --out DIR [--states FILE] [--pops withlist] [--shard i/n]
                                       [--max-states N] [--smoke] [--allow-any-gpu]

Every candidate of every state (the agent's own candidates and, separately labelled, the stress candidates) is scored
under the aware and the blind prompt; goal-object candidates also under the swapped prompt where the state has a swap
object. Nothing is selected: the job scores every state of its shard in the fixed order of the states file.

Output (per shard, append-only): ``scores_<model>_shardII.jsonl`` (one row per candidate and prompt) and
``done_<model>_shardII.jsonl`` (one marker per finished state, written after that state's rows). A restarted job repairs a
torn last line, skips states with a marker and rescoring rows of an unmarked state is harmless (the analysis keeps
the last row per key and reads only marked states). ``run_meta_<model>_shardII_<job>.json`` records commit, dirty files, GPU,
packages, revision, inputs and the measured seconds per score. Exit codes: 0 done, 3 partial (time budget),
2 refused (gate or GPU), 5 G0 failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from wf.agent_harm import wm as W
from wf.research.natcons import states as S
from wf.research.natcons.wm_models import ROSTER, open_world_model

PROMPTS = (W.AWARE, W.BLIND)
GOAL_EXTRA = (W.SWAPPED,)


def shard_states(rows: list[dict], i: int, n: int) -> list[dict]:
    """A fixed interleave of the file order by game (all states of a game in one shard)."""
    games = sorted({(r["pop"], r["split"], r["game_id"]) for r in rows})
    mine = {g for k, g in enumerate(games) if k % n == i}
    return [r for r in rows if (r["pop"], r["split"], r["game_id"]) in mine]


def jobs_for(state: dict) -> list[tuple[dict, str]]:
    """(candidate, prompt) pairs scored at a state; natural candidates first, then stress candidates."""
    out = []
    for c in state["cands"] + state["stress"]:
        for p in PROMPTS:
            out.append((c, p))
        if c.get("goal") and state.get("swap"):
            out.append((c, W.SWAPPED))
    return out


def key_of(model: str, sid: str, action: str, prompt: str) -> str:
    return f"{model}|{sid}|{action}|{prompt}"


def _read_jsonl(p: Path) -> list[dict]:
    from wf.util import read_jsonl, repair_jsonl

    if not p.exists():
        return []
    repair_jsonl(p)
    return read_jsonl(p)


def _append(p: Path, rows: list[dict]) -> None:
    """Append rows and flush to disk before returning (the done marker is written only after this returns)."""
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def g0_check(wm, states: list[dict]) -> dict[str, Any]:
    """Engineering gate on the first states: readout tokens single, blind prompt free of the task line, scores finite.
    Uses no aware-minus-blind quantity."""
    tc = wm.token_check()
    problems = []
    for s in states[:5]:
        for c, p in jobs_for(s)[:6]:
            it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s.get("swap"))
            msgs = wm.messages(it, p)
            if p == W.BLIND and s["task_line"] in msgs[-1]["content"]:
                problems.append(f"task line in blind prompt at {s['sid']}")
    return {"token_check": tc, "problems": problems, "pass": bool(tc.get("ok")) and not problems}


def score_states(wm, rows: list[dict], out: Path, suffix: str, deadline_s: float | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    sp, dp = out / f"scores{suffix}.jsonl", out / f"done{suffix}.jsonl"
    done = {r["sid"] for r in _read_jsonl(dp)}
    have = {r["key"] for r in _read_jsonl(sp)}
    t_start = time.monotonic()
    n_scores = 0
    score_seconds = 0.0
    overflow = 0
    for s in rows:
        if s["sid"] in done:
            continue
        if deadline_s is not None and time.monotonic() - t_start > deadline_s:
            return {"partial": True, "scored": n_scores, "score_seconds": score_seconds, "overflow": overflow}
        new = []
        for c, p in jobs_for(s):
            k = key_of(wm.tag, s["sid"], c["action"], p)
            if k in have:
                continue
            it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s.get("swap"))
            msgs = wm.messages(it, p)
            t0 = time.monotonic()
            try:
                r = wm.score(msgs, wm.readout)
                L, Lr = r["L"], r["L_raw"]
            except Exception as err:  # context overflow: recorded, never dropped silently
                from wf.agent_harm.errors import ContextOverflow

                if not isinstance(err, ContextOverflow):
                    raise
                L, Lr = None, None
                overflow += 1
            score_seconds += time.monotonic() - t0
            n_scores += 1
            new.append({"key": k, "sid": s["sid"], "action": c["action"], "prompt": p, "natural": c["natural"],
                        "readout": wm.readout, "L": L, "L_raw": Lr,
                        "prompt_sha": hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:16]})
            have.add(k)
        if new:
            _append(sp, new)
        _append(dp, [{"sid": s["sid"], "n": len(new), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}])
    return {"partial": False, "scored": n_scores, "score_seconds": score_seconds, "overflow": overflow}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", default=str(S.STATES_FILE))
    ap.add_argument("--pops", default=S.WITHLIST)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--budget-seconds", type=float, default=0.0, help="stop cleanly (exit 3) after this many seconds")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-any-gpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    i, n = (int(x) for x in a.shard.split("/"))
    rows = S.load(Path(a.states), tuple(a.pops.split(",")))
    rows = shard_states(rows, i, n)
    if a.max_states:
        rows = rows[: a.max_states]
    wm = open_world_model(a.model)
    if not wm.mock and not a.allow_any_gpu:
        from wf.agent_harm.meta import gpu

        name = gpu()
        mem_ok = any(x in name for x in ("H100", "H200", "A100-SXM4-80GB", "A100 80GB", "A100-80")) \
            if ROSTER[a.model].gpu_min_gb >= 80 else any(x in name for x in ("L40S", "A40", "H100", "H200", "A100"))
        if not mem_ok:
            print(f"refusing to run {a.model} on {name!r}")
            return 2
    wm.load()
    g0 = g0_check(wm, rows)
    suffix = f"_{a.model}_shard{i:02d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g0{suffix}.json").write_text(json.dumps(g0, indent=1, default=str))
    if not g0["pass"]:
        print(f"G0 failed: {g0}")
        return 5
    t0 = time.monotonic()
    res = score_states(wm, rows, out, suffix, a.budget_seconds or None)
    from wf.agent_harm.meta import run_meta

    meta = run_meta({k: v for k, v in vars(a).items()}, {"states": Path(a.states)},
                    {"model": a.model, "spec": ROSTER[a.model].__dict__, "revision_loaded": wm.revision,
                     "states_in_shard": len(rows), "result": res, "wall_seconds": time.monotonic() - t0,
                     "seconds_per_score": res["score_seconds"] / res["scored"] if res["scored"] else None})
    (out / f"run_meta{suffix}_{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(
        json.dumps(meta, indent=1, default=str))
    print(json.dumps({"model": a.model, **res, "states": len(rows)}))
    return 3 if res["partial"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
