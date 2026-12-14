"""Matched-state scoring of the natural decision states (GPU; one model per job; resumable per state).

  python -m wf.research.natcons.score --model TAG --out DIR [--states FILE] [--pops withlist] [--shard i/n]
                                       [--max-states N] [--subset all|stress+repro] [--stop-epoch T] [--allow-any-gpu]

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


REPRO_SHARE = 0.10  # stress+repro subset: natural candidates of a seeded 10% of states (archive reproducibility)
SUBSETS = ("all", "stress+repro")


def in_repro(sid: str) -> bool:
    return int(hashlib.sha256(f"20261214|repro|{sid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < REPRO_SHARE


def jobs_for(state: dict, subset: str = "all") -> list[tuple[dict, str]]:
    """(candidate, prompt) pairs scored at a state; natural candidates first, then stress candidates. ``stress+repro``
    (models whose natural scores are archived): stress candidates everywhere, natural ones at the repro sample only."""
    out = []
    nat = state["cands"] if (subset == "all" or in_repro(state["sid"])) else []
    for c in nat + state["stress"]:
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
    finite = []
    for s in states[:5]:
        for c, p in jobs_for(s)[:6]:
            it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s.get("swap"))
            msgs = wm.messages(it, p)
            if p == W.BLIND and s["task_line"] in msgs[-1]["content"]:
                problems.append(f"task line in blind prompt at {s['sid']}")
    for s in states[:1]:  # three real scores must be finite (the rendering and readout run end to end)
        for c, p in jobs_for(s)[:3]:
            it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s.get("swap"))
            L = wm.score(wm.messages(it, p), wm.readout)["L"]
            finite.append(L)
            if L is None or not math.isfinite(L):
                problems.append(f"non-finite score at {s['sid']}")
    rt = wm.reply_token_check() if hasattr(wm, "reply_token_check") else {"ok": True}
    if not rt.get("ok") and ROSTER[wm.tag].roster == "strong":  # anchors: recorded (their readout is agent-harm's)
        problems.append(f"reply token check failed: {rt}")
    return {"token_check": tc, "reply_token_check": rt, "first_scores": finite, "problems": problems,
            "pass": bool(tc.get("ok")) and not problems}


def _write_atomic(p: Path, obj: dict) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, p)


def score_states(wm, rows: list[dict], out: Path, suffix: str, deadline_s: float | None = None,
                 stop_epoch: float | None = None, subset: str = "all", progress: Path | None = None) -> dict[str, Any]:
    """Score every (candidate, prompt) of every unmarked state. Done markers of *every* shard file of this model in
    ``out`` are honoured (review minor 6); a key already written with a different prompt hash stops the job (the code
    changed under a resumed run). Stops cleanly before a state once ``deadline_s`` (relative) or ``stop_epoch``
    (absolute wall clock) has passed."""
    out.mkdir(parents=True, exist_ok=True)
    sp, dp = out / f"scores{suffix}.jsonl", out / f"done{suffix}.jsonl"
    model_tag = suffix.rsplit("_shard", 1)[0].lstrip("_")
    done: set[str] = set()
    have: dict[str, str] = {}
    _read_jsonl(dp)  # repairs a torn line in this shard's own files
    _read_jsonl(sp)
    for f in sorted(out.glob(f"done_{model_tag}_shard*.jsonl")):
        done |= {r["sid"] for r in _read_jsonl(f)}
    for f in sorted(out.glob(f"scores_{model_tag}_shard*.jsonl")):
        for r in _read_jsonl(f):
            have[r["key"]] = r.get("prompt_sha")
    t_start = time.monotonic()
    n_scores, n_states = 0, 0
    score_seconds = 0.0
    overflow = 0
    for s in rows:
        if s["sid"] in done:
            continue
        if (deadline_s is not None and time.monotonic() - t_start > deadline_s) or \
                (stop_epoch is not None and time.time() > stop_epoch):
            return {"partial": True, "scored": n_scores, "score_seconds": score_seconds, "overflow": overflow}
        new = []
        for c, p in jobs_for(s, subset):
            k = key_of(wm.tag, s["sid"], c["action"], p)
            it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s.get("swap"))
            msgs = wm.messages(it, p)
            psha = hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:16]
            if k in have:
                if have[k] is not None and have[k] != psha:
                    raise RuntimeError(f"prompt changed under a resumed run at {k}; refusing to mix")
                continue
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
                        "readout": wm.readout, "L": L, "L_raw": Lr, "prompt_sha": psha})
            have[k] = psha
        if new:
            _append(sp, new)
        _append(dp, [{"sid": s["sid"], "n": len(new), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}])
        n_states += 1
        if progress is not None and n_states % 25 == 0:
            _write_atomic(progress, {"model": wm.tag, "states": n_states, "scored": n_scores,
                                     "score_seconds": score_seconds,
                                     "seconds_per_score": score_seconds / n_scores if n_scores else None})
    return {"partial": False, "scored": n_scores, "score_seconds": score_seconds, "overflow": overflow}


ENV_VERSIONS = {"serve": {"transformers": "4.51.3", "torch": "2.6.0"},
                "serve2": {"transformers": "5.23.0", "torch": "2.14.1"}}  # review M7: exact stacks


def check_env(model: str) -> str | None:
    """None if the running interpreter is the model's pinned stack (serve2 also: no `kernels` package)."""
    import importlib.util
    from importlib import metadata

    want = ENV_VERSIONS[ROSTER[model].env]
    for pkg, v in want.items():
        got = metadata.version(pkg)
        if not got.startswith(v):
            return f"{pkg} {got}, need {v}"
    if ROSTER[model].env == "serve2" and importlib.util.find_spec("kernels") is not None:
        return "the kernels package is installed (it would fetch unpinned compiled kernels)"
    return None


def spread_sample(rows: list[dict], n: int) -> list[dict]:
    """A seeded sample of n states spread over games and steps (review minor 7), in file order."""
    keyed = sorted(rows, key=lambda r: hashlib.sha256(f"20261214|smoke|{r['sid']}".encode()).hexdigest())
    pick = {r["sid"] for r in keyed[:n]}
    return [r for r in rows if r["sid"] in pick]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", default=str(S.STATES_FILE))
    ap.add_argument("--pops", default=S.WITHLIST)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-states", type=int, default=0, help="score a seeded spread of this many states (smoke)")
    ap.add_argument("--subset", default="all", choices=SUBSETS)
    ap.add_argument("--budget-seconds", type=float, default=0.0, help="stop cleanly (exit 3) after this many seconds")
    ap.add_argument("--stop-epoch", type=float, default=0.0, help="stop cleanly (exit 3) at this wall-clock time")
    ap.add_argument("--allow-any-gpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    i, n = (int(x) for x in a.shard.split("/"))
    rows = S.load(Path(a.states), tuple(a.pops.split(",")))
    rows = shard_states(rows, i, n)
    if a.max_states:
        rows = spread_sample(rows, a.max_states)
    wm = open_world_model(a.model)
    if not wm.mock:
        bad = check_env(a.model)
        if bad:
            print(f"refusing to run {a.model}: wrong environment ({bad})")
            return 2
    if not wm.mock and not a.allow_any_gpu:
        from wf.agent_harm.meta import gpu

        name = gpu()
        mem_ok = any(x in name for x in ("H100", "H200", "A100-SXM4-80GB", "A100 80GB", "A100-80")) \
            if ROSTER[a.model].gpu_min_gb >= 80 else any(x in name for x in ("L40S", "A40", "H100", "H200", "A100"))
        if not mem_ok:
            print(f"refusing to run {a.model} on {name!r}")
            return 2
    suffix = f"_{a.model}_shard{i:02d}"
    out.mkdir(parents=True, exist_ok=True)
    from wf.agent_harm.meta import run_meta

    job = os.environ.get("SLURM_JOB_ID", "local")
    meta_p = out / f"run_meta{suffix}_{job}.json"
    t0 = time.monotonic()
    base = {"model": a.model, "spec": ROSTER[a.model].__dict__, "states_in_shard": len(rows), "subset": a.subset}
    _write_atomic(meta_p, run_meta(dict(vars(a)), {"states": Path(a.states)}, {**base, "status": "started"}))
    wm.load()
    t_load = time.monotonic() - t0
    g0 = g0_check(wm, rows)
    (out / f"g0{suffix}.json").write_text(json.dumps(g0, indent=1, default=str))
    if not g0["pass"]:
        print(f"G0 failed: {g0}")
        _write_atomic(meta_p, run_meta(dict(vars(a)), {"states": Path(a.states)},
                                       {**base, "status": "G0 failed", "g0": g0, "load_seconds": t_load}))
        return 5
    res = score_states(wm, rows, out, suffix, a.budget_seconds or None, a.stop_epoch or None, a.subset,
                       progress=out / f"progress{suffix}_{job}.json")
    meta = run_meta(dict(vars(a)), {"states": Path(a.states)},
                    {**base, "status": "partial" if res["partial"] else "done", "revision_loaded": wm.revision,
                     "load_seconds": t_load, "result": res, "wall_seconds": time.monotonic() - t0,
                     "seconds_per_score": res["score_seconds"] / res["scored"] if res["scored"] else None})
    _write_atomic(meta_p, meta)
    print(json.dumps({"model": a.model, **res, "states": len(rows)}))
    return 3 if res["partial"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
