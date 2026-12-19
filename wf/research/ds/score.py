"""Resumable per-state GPU scorer for DS-R (search-outcome reveal prediction).

Usage:
    python -m wf.research.ds.score --model TAG --items data/ds/dsr_items_v1.jsonl.gz --out DIR
           [--partition all|smoke|dev|confirmatory] [--shard 0/1] [--max-states 0]
           [--stop-epoch 0] [--no-prefix-cache]

Design invariants:
- Groups every MVE query of `(state, cond)` across probes (`goal`, `control`) into a single prefix-cached
  batch so the ~385-token history prefix is evaluated ONCE per `(state, cond)` (~8x token reduction).
  (Lamp probe is deferred to preferred follow-up.)
- Runs G0 (`reply_token_check`, float32-head check, and cached-vs-uncached equivalence `< 0.02` nats) on smoke states
  before scoring; falls back to uncached mode automatically if a model fails only the prefix-cache check; exits 5 on
  any fatal G0 failure.
- Append-only JSONL with torn-line repair; done marker written strictly after flushing that state's score rows.
- Prints counts and timing only — NEVER prints scores or contrasts so confirmatory scores stay sealed until analysis.
- Exit codes: 0 done, 3 clean time-limit stop (resume), 5 G0 failure.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from wf.research.ds import items as IT
from wf.research.ds.models import DSRModel, ROSTER

GOAL_CONDS = ("blind", "aware", "exist_neutral", "swapped")
CTRL_CONDS = ("blind", "aware")


def _repair_jsonl(path: Path) -> None:
    if not path.exists():
        return
    raw = path.read_bytes()
    if not raw:
        return
    lines = raw.splitlines(keepends=True)
    while lines:
        try:
            json.loads(lines[-1].decode("utf-8"))
            break
        except Exception:
            lines.pop()
    new_raw = b"".join(lines)
    if len(new_raw) != len(raw):
        path.write_bytes(new_raw)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    _repair_jsonl(path)
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _git_info() -> dict[str, Any]:
    def run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""
    return {"commit": run(["git", "rev-parse", "HEAD"]), "dirty": bool(run(["git", "status", "--porcelain"]))}


def _gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], stderr=subprocess.DEVNULL, text=True
        ).splitlines()[0].strip()
    except Exception:
        return "none"


def select_states(rows: list[dict], partition: str, shard_idx: int, n_shards: int) -> list[dict]:
    if partition == "smoke":
        sel = [r for r in rows if r.get("smoke")]
    elif partition in ("dev", "confirmatory"):
        sel = [r for r in rows if r.get("split") == partition]
    elif partition == "all":
        sel = list(rows)
    else:
        raise ValueError(f"unknown partition {partition!r}")
    if n_shards > 1:
        games = sorted({r["game"] for r in sel})
        mine = {g for k, g in enumerate(games) if k % n_shards == shard_idx}
        sel = [r for r in sel if r["game"] in mine]
    return sel


def state_query_groups(state: dict) -> list[tuple[str, list[dict]]]:
    """Return `(cond, jobs)` where every job in `jobs` shares `(state['sid'], cond)` prefix."""
    groups: list[tuple[str, list[dict]]] = []
    for cond in GOAL_CONDS:
        if cond == "swapped" and not state.get("swap"):
            continue
        jobs: list[dict] = []
        # Goal probe
        for rec in state["receptacles"]:
            msgs = IT.full_messages(state, rec, "goal", cond)
            jobs.append({"probe": "goal", "obj": state["goal"], "r": rec["r"], "cond": cond,
                         "msgs": msgs, "p_ref": rec.get("p_aw" if cond != "blind" else "p_bm", 0.1)})
        # Control probe (shares exact same blind/aware history prefix!)
        if cond in CTRL_CONDS and state.get("control_unseen") and state.get("control"):
            for rec in state["receptacles"]:
                msgs = IT.full_messages(state, rec, "control", cond)
                p_ref = rec.get("p_ctrl_blind" if cond == "blind" else "p_ctrl_aware", 0.05)
                jobs.append({"probe": "control", "obj": state["control"], "r": rec["r"], "cond": cond,
                             "msgs": msgs, "p_ref": p_ref})
        # Lamp probe deferred (S6): not in MVE schema; preferred follow-up only.
        if jobs:
            groups.append((cond, jobs))
    return groups


def score_key(model: str, sid: str, probe: str, r: str, cond: str) -> str:
    return f"{model}|{sid}|{probe}|{r}|{cond}"


def run_scoring(
    model_tag: str,
    items_path: Path,
    out_dir: Path,
    partition: str = "all",
    shard_idx: int = 0,
    n_shards: int = 1,
    max_states: int = 0,
    stop_epoch: int = 0,
    allow_prefix_cache: bool = True,
    mock: bool | None = None,
) -> int:
    rows = IT.read_items(items_path)
    smoke_rows = [r for r in rows if r.get("smoke")][:4] or rows[:2]
    sel = select_states(rows, partition, shard_idx, n_shards)
    if max_states > 0:
        sel = sel[:max_states]

    out_dir.mkdir(parents=True, exist_ok=True)
    sh = f"shard{shard_idx:02d}"
    scores_path = out_dir / f"scores_{model_tag}_{sh}.jsonl"
    done_path = out_dir / f"done_{model_tag}_{sh}.jsonl"
    g0_path = out_dir / f"g0_{model_tag}_{sh}.json"

    _repair_jsonl(scores_path)
    done_sids = {d["sid"] for d in _read_jsonl(done_path)}
    todo = [r for r in sel if r["sid"] not in done_sids]

    t0 = time.time()
    wm = DSRModel(model_tag, mock=mock)
    wm.use_prefix_cache = allow_prefix_cache
    wm.load()

    # G0 gate on smoke groups (always run before scoring non-empty todo, or on smoke partition)
    sample_groups = []
    for sr in smoke_rows[:2]:
        for _cond, jobs in state_query_groups(sr):
            sample_groups.append([j["msgs"] for j in jobs])
            if len(sample_groups) >= 2:
                break
        if len(sample_groups) >= 2:
            break
    try:
        g0 = wm.g0_check(sample_groups)
    except SystemExit as exc:
        g0 = {"ok": False, "error": str(exc)}
        g0_path.write_text(json.dumps(g0, indent=2, sort_keys=True) + "\n")
        print(f"[dsr-score] {model_tag} {sh} G0 FAILED: {exc}", file=sys.stderr)
        return 5
    g0_path.write_text(json.dumps(g0, indent=2, sort_keys=True) + "\n")
    if not g0.get("ok"):
        print(f"[dsr-score] {model_tag} {sh} G0 FAILED (head_check)", file=sys.stderr)
        return 5

    n_scored_states = 0
    n_scored_rows = 0
    rc = 0
    t_score_start = time.time()
    for state in todo:
        if stop_epoch > 0 and time.time() >= stop_epoch:
            rc = 3
            break
        ts = time.time()
        out_rows: list[dict[str, Any]] = []
        for cond, jobs in state_query_groups(state):
            res = wm.score_group(
                [j["msgs"] for j in jobs],
                meta_list=[{"cond": cond, "probe": j["probe"], "p_ref": j["p_ref"]} for j in jobs],
            )
            for j, sc in zip(jobs, res):
                out_rows.append({
                    "key": score_key(model_tag, state["sid"], j["probe"], j["r"], cond),
                    "model": model_tag,
                    "sid": state["sid"],
                    "game": state["game"],
                    "split": state["split"],
                    "probe": j["probe"],
                    "obj": j["obj"],
                    "r": j["r"],
                    "cond": cond,
                    "L": sc["L"],
                    "L_raw": sc["L_raw"],
                    "lp_yes": sc["lp_yes"],
                    "lp_no": sc["lp_no"],
                    "n_tok": sc["n_tok"],
                })
        _append_jsonl(scores_path, out_rows)
        _append_jsonl(done_path, [{"sid": state["sid"], "n_rows": len(out_rows), "dt_s": round(time.time() - ts, 3)}])
        n_scored_states += 1
        n_scored_rows += len(out_rows)
        if n_scored_states == 1 or n_scored_states % 50 == 0 or n_scored_states == len(todo):
            dt = max(1e-6, time.time() - t_score_start)
            print(f"[dsr-score] {model_tag} {sh} {n_scored_states}/{len(todo)} states "
                  f"({n_scored_rows} rows, {n_scored_rows/dt:.1f} scores/s, cache={wm.use_prefix_cache})", flush=True)

    dt_score = max(1e-6, time.time() - t_score_start)
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    meta = {
        "model": model_tag,
        "spec": ROSTER[model_tag].record(),
        "items": str(items_path),
        "partition": partition,
        "shard": f"{shard_idx}/{n_shards}",
        "states_selected": len(sel),
        "states_already_done": len(sel) - len(todo),
        "states_scored_this_run": n_scored_states,
        "rows_scored_this_run": n_scored_rows,
        "scores_per_sec": round(n_scored_rows / dt_score, 3) if n_scored_rows else None,
        "elapsed_s": round(time.time() - t0, 2),
        "use_prefix_cache": wm.use_prefix_cache,
        "g0": g0,
        "loading_info": wm.loading_info,
        "gpu": _gpu_name(),
        "git": _git_info(),
        "rc": rc,
    }
    (out_dir / f"run_meta_{model_tag}_{sh}_{job_id}.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--items", type=Path, default=Path("data/ds/dsr_items_v1.jsonl.gz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--partition", default="all", choices=("all", "smoke", "dev", "confirmatory"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--stop-epoch", type=int, default=0)
    ap.add_argument("--no-prefix-cache", action="store_true")
    args = ap.parse_args()
    si, sn = (int(x) for x in args.shard.split("/"))
    rc = run_scoring(
        model_tag=args.model, items_path=args.items, out_dir=args.out, partition=args.partition,
        shard_idx=si, n_shards=sn, max_states=args.max_states, stop_epoch=args.stop_epoch,
        allow_prefix_cache=not args.no_prefix_cache,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
