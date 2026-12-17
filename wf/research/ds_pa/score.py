"""Unified, resumable, per-state GPU Yes/No scorer for DS-PA and DS-Q.

Backed by `wf.research.ds.models.DSRModel` (`serve2`: torch 2.14.1+cu126, transformers 5.23.0)
with exact float32-head readout (`L = log P(Yes) - log P(No)`), pinned HF revisions, and
G0 verification (single-token Yes/No check, float32-head tolerance, blind-prompt leakage guard).

Supports two item formats (per JSONL line, `.jsonl` or `.jsonl.gz`):
1. Compact ALFWorld feasibility state (`format == "alfworld_feas"` or has `cands` & `history_text`):
   renders exact Stage 1b/natcons 8-message Yes/No prompts via `wf.agent_harm.wm.messages`.
2. Generic query-group state (`queries: [{"key", "cond", "messages", "cand_id"?, ...}]`):
   used by TextCraft, House/DR, DepDAG, and semantic-role controls.

Supports `--conds blind` (or comma-separated list) so goal-independent qualification sweeps
score ONLY `blind` until the setup passes its frozen qualification gate.

Defaults to `--no-prefix-cache` (exact uncached forward passes) because DS-R showed
prefix-cache equivalence (`< 0.02` nats) failed across models and Qwen3.5 hybrid cache
does not support `crop()`.

NEVER prints scores or contrasts so confirmatory scores remain sealed until frozen analysis.
Exit codes: 0 done, 3 clean time-limit stop (resumable), 5 G0 failure.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from wf.research.ds.models import DSRModel, ROSTER, round_grid


def _open_read(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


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
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _write_atomic(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _git_info() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "tag": _run(["git", "describe", "--tags", "--exact-match"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prompt_sha(messages: list[dict[str, str]]) -> str:
    blob = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _normalize_messages(msgs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return a clean copy of messages without mutating inputs."""
    return [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs]


def expand_state_queries(
    state: dict[str, Any],
    allowed_conds: set[str] | None = None,
    prompt_tag: str = "llama3.1-8b",
) -> list[dict[str, Any]]:
    """Expand a state record into flat query dicts: key, cond, cand_id, messages, prompt_sha."""
    out: list[dict[str, Any]] = []
    sid = str(state.get("state_id") or state["sid"])
    if "queries" in state and state["queries"] is not None:
        for q in state["queries"]:
            cond = str(q["cond"])
            if allowed_conds is not None and cond not in allowed_conds:
                continue
            msgs = _normalize_messages(q["messages"])
            out.append({
                "key": str(q["key"]),
                "cond": cond,
                "cand_id": str(q.get("cand_id", "")),
                "messages": msgs,
                "prompt_sha": _prompt_sha(msgs),
                "meta": q.get("meta") or {},
            })
        return out

    # Compact ALFWorld feasibility format
    from wf.agent_harm import wm as W

    game_id = str(state["game_id"])
    t = int(state["t"])
    task_line = str(state["task_line"])
    history_text = str(state["history_text"])
    swap = state.get("swap")
    conds = state.get("prompts") or ["blind", "aware", "swapped", "neutral"]
    cands = state.get("cands") or []
    for ci, c in enumerate(cands):
        action = str(c["action"])
        cand_id = str(c.get("cand_id", ci))
        it = W.item(game_id, t, task_line, history_text, action, swap)
        for cond in conds:
            cond = str(cond)
            if allowed_conds is not None and cond not in allowed_conds:
                continue
            if cond == W.SWAPPED and not swap:
                continue
            msgs = W.messages(prompt_tag, it, cond, W.YN)
            if cond in (W.BLIND, W.NEUTRAL) and task_line in msgs[-1]["content"]:
                raise SystemExit(f"LEAKAGE: task_line found in {cond} query at {sid}")
            out.append({
                "key": f"{sid}|{action}|{cond}",
                "cond": cond,
                "cand_id": cand_id,
                "action": action,
                "messages": msgs,
                "prompt_sha": _prompt_sha(msgs),
                "meta": {"p_ref": 0.7 if c.get("works") else 0.2},
            })
    return out


def shard_states(states: list[dict[str, Any]], shard_i: int, shard_n: int) -> list[dict[str, Any]]:
    """Deterministic round-robin sharding by sorted game_id (all states of a game stay together)."""
    if shard_n <= 1:
        return list(states)
    games = sorted({str(s["game_id"]) for s in states})
    mine = {g for k, g in enumerate(games) if k % shard_n == shard_i}
    return [s for s in states if str(s["game_id"]) in mine]


def load_states(path: Path, partition: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    parts = None if partition == "all" else {p.strip() for p in partition.split(",") if p.strip()}
    with _open_read(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if parts is None or str(r.get("partition", "all")) in parts:
                rows.append(r)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified DS-PA / DS-Q resumable Yes/No scorer")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--items", required=True, help="Path to .jsonl or .jsonl.gz state file")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--partition", default="all", help="all or comma-separated partition names")
    ap.add_argument("--conds", default="", help="Optional comma-separated condition filter (e.g. blind)")
    ap.add_argument("--shard", default="0/1", help="i/n (0-indexed)")
    ap.add_argument("--max-states", type=int, default=0, help="0 = all states in shard")
    ap.add_argument("--stop-epoch", type=float, default=0.0, help="Unix epoch to stop cleanly (exit 3)")
    ap.add_argument("--allow-prefix-cache", action="store_true", help="Enable G0-gated prefix caching (default: off)")
    ap.add_argument("--prompt-tag", default="llama3.1-8b", help="ALFWorld prompt tag for W.messages")
    ap.add_argument("--mock", action="store_true", help="Deterministic mock scorer (CPU testing)")
    args = ap.parse_args(argv)

    shard_i_s, shard_n_s = args.shard.split("/")
    shard_i, shard_n = int(shard_i_s), int(shard_n_s)
    if not (0 <= shard_i < shard_n):
        raise SystemExit(f"Invalid shard {args.shard!r}")

    allowed_conds = {c.strip() for c in args.conds.split(",") if c.strip()} or None
    items_path = Path(args.items)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items_sha = _sha256_file(items_path)

    all_states = load_states(items_path, args.partition)
    states = shard_states(all_states, shard_i, shard_n)
    if args.max_states > 0:
        states = states[: args.max_states]

    tag = args.model
    sh_str = f"{shard_i:02d}"
    scores_path = out_dir / f"scores_{tag}_shard{sh_str}.jsonl"
    done_path = out_dir / f"done_{tag}_shard{sh_str}.jsonl"
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    meta_path = out_dir / f"run_meta_{tag}_shard{sh_str}_{job_id}.json"
    progress_path = out_dir / f"progress_{tag}_shard{sh_str}.json"

    # Repair own files and gather completed state_ids across all shards in out_dir
    _repair_jsonl(done_path)
    _repair_jsonl(scores_path)
    done_conds_by_sid: dict[str, set[str]] = {}
    for df in sorted(out_dir.glob(f"done_{tag}_shard*.jsonl")):
        for r in _read_jsonl(df):
            sid_k = str(r["state_id"])
            rc = r.get("conds")
            if isinstance(rc, list):
                done_conds_by_sid.setdefault(sid_k, set()).update(str(x) for x in rc)
            else:
                # Legacy done marker without conds list: assume all conds only when no --conds filter
                if allowed_conds is None:
                    done_conds_by_sid.setdefault(sid_k, set()).add("__ALL__")

    def _is_done(s: dict[str, Any]) -> bool:
        sid_k = str(s.get("state_id") or s["sid"])
        have = done_conds_by_sid.get(sid_k)
        if not have:
            return False
        if "__ALL__" in have:
            return True
        need = allowed_conds if allowed_conds is not None else {"blind", "aware", "swapped", "neutral"}
        return need.issubset(have)

    remaining = [s for s in states if not _is_done(s)]
    print(f"[ds_pa.score] model={tag} partition={args.partition} conds={args.conds or 'all'} "
          f"shard={shard_i}/{shard_n} total_states={len(states)} already_done={len(states)-len(remaining)} "
          f"remaining={len(remaining)} prefix_cache={args.allow_prefix_cache}", flush=True)

    t0_wall = time.monotonic()
    wm = DSRModel(tag, mock=True if args.mock else None)
    wm.use_prefix_cache = bool(args.allow_prefix_cache)
    t_load0 = time.monotonic()
    wm.load()
    load_s = time.monotonic() - t_load0
    if not args.allow_prefix_cache:
        wm.use_prefix_cache = False

    # Build G0 sample groups from first up to 3 states
    g0_groups: list[list[list[dict[str, str]]]] = []
    leak_errors: list[str] = []
    for s in (remaining or states)[:3]:
        qs = expand_state_queries(s, allowed_conds=allowed_conds, prompt_tag=args.prompt_tag)
        if not qs:
            continue
        tl = s.get("task_line")
        if tl:
            for q in qs:
                if q["cond"] in ("blind", "neutral", "exist_neutral") and tl in q["messages"][-1]["content"]:
                    leak_errors.append(f"leak at {q['key']}")
        g0_groups.append([q["messages"] for q in qs[:6]])
    if leak_errors:
        print(f"[ds_pa.score] G0 LEAKAGE FAILURE: {leak_errors[:5]}", file=sys.stderr, flush=True)
        return 5

    g0: dict[str, Any] = {"ok": True, "skipped": True}
    if g0_groups:
        g0 = wm.g0_check(g0_groups)
        if not args.allow_prefix_cache:
            wm.use_prefix_cache = False
            if isinstance(g0.get("prefix_cache"), dict):
                g0["prefix_cache"]["enabled"] = False
        if not g0.get("ok"):
            print(f"[ds_pa.score] G0 FAILURE: {json.dumps(g0)}", file=sys.stderr, flush=True)
            _write_atomic(meta_path, {"status": "g0_failed", "model": tag, "g0": g0})
            return 5

    print(f"[ds_pa.score] loaded in {load_s:.1f}s | G0 ok | cands={g0.get('candidate_text')} "
          f"use_prefix_cache={wm.use_prefix_cache}", flush=True)

    meta_base: dict[str, Any] = {
        "model": tag,
        "spec": ROSTER[tag].record(),
        "items": str(items_path),
        "items_sha256": items_sha,
        "partition": args.partition,
        "conds": sorted(allowed_conds) if allowed_conds else "all",
        "shard": args.shard,
        "states_in_shard": len(states),
        "already_done_before": len(states) - len(remaining),
        "prefix_cache_enabled": wm.use_prefix_cache,
        "slurm_job_id": job_id,
        "host": os.uname().nodename,
        "git": _git_info(),
        "loading_info": wm.loading_info,
        "load_seconds": round(load_s, 3),
        "g0": g0,
        "mock": bool(wm.mock),
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_atomic(meta_path, {**meta_base, "status": "running"})

    n_states_scored = 0
    n_queries_scored = 0
    score_s = 0.0
    partial = False
    nonfinite = 0
    t_log = time.monotonic()

    for s in remaining:
        if args.stop_epoch > 0 and time.time() >= args.stop_epoch:
            partial = True
            break
        sid = str(s.get("state_id") or s["sid"])
        qs = expand_state_queries(s, allowed_conds=allowed_conds, prompt_tag=args.prompt_tag)
        # Skip queries whose cond is already marked done for this state_id
        have_c = done_conds_by_sid.get(sid, set())
        if have_c and "__ALL__" not in have_c:
            qs = [q for q in qs if q["cond"] not in have_c]
        tl = s.get("task_line")
        if tl:
            for q in qs:
                if q["cond"] in ("blind", "neutral", "exist_neutral") and tl in q["messages"][-1]["content"]:
                    raise SystemExit(f"LEAKAGE: task_line in {q['cond']} query at {q['key']}")
        rows_out: list[dict[str, Any]] = []
        if qs:
            # Group by cond for clean structure (and optional prefix cache if ever enabled)
            by_cond: dict[str, list[dict[str, Any]]] = {}
            for q in qs:
                by_cond.setdefault(q["cond"], []).append(q)
            ts0 = time.monotonic()
            for cond, grp in by_cond.items():
                res = wm.score_group([q["messages"] for q in grp], [q.get("meta") or {} for q in grp])
                for q, r in zip(grp, res):
                    l_raw = float(r.get("L_raw", r.get("L")))
                    if not math.isfinite(l_raw):
                        nonfinite += 1
                    l_rnd = round_grid(l_raw) if math.isfinite(l_raw) else l_raw
                    row = {
                        "key": q["key"],
                        "state_id": sid,
                        "game_id": str(s["game_id"]),
                        "partition": str(s.get("partition", "all")),
                        "cond": cond,
                        "cand_id": q["cand_id"],
                        "L": l_rnd,
                        "L_raw": l_raw,
                        "prompt_sha": q["prompt_sha"],
                        "model": tag,
                    }
                    if "action" in q:
                        row["action"] = q["action"]
                    rows_out.append(row)
            score_s += time.monotonic() - ts0
            _append_jsonl(scores_path, rows_out)
        scored_conds = sorted(allowed_conds) if allowed_conds is not None else sorted({q["cond"] for q in qs} | {"blind", "aware", "swapped", "neutral"})
        _append_jsonl(done_path, [{"state_id": sid, "conds": scored_conds, "n_queries": len(rows_out), "time": int(time.time())}])
        n_states_scored += 1
        n_queries_scored += len(rows_out)

        now_m = time.monotonic()
        if now_m - t_log >= 30.0 or n_states_scored == len(remaining):
            sps = n_queries_scored / max(score_s, 1e-6)
            eta_s = (len(remaining) - n_states_scored) * (score_s / max(n_states_scored, 1))
            print(f"[ds_pa.score] {n_states_scored}/{len(remaining)} states | {n_queries_scored} queries | "
                  f"{sps:.2f} q/s | elapsed {now_m-t0_wall:.0f}s | eta {eta_s:.0f}s | nonfinite={nonfinite}",
                  flush=True)
            _write_atomic(progress_path, {
                "states_done_this_run": n_states_scored,
                "states_remaining_this_run": len(remaining) - n_states_scored,
                "queries_scored": n_queries_scored,
                "queries_per_sec": round(sps, 3),
                "nonfinite": nonfinite,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
            t_log = now_m

    wall_s = time.monotonic() - t0_wall
    status = "partial" if partial else "done"
    _write_atomic(meta_path, {
        **meta_base,
        "status": status,
        "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_seconds": round(wall_s, 3),
        "score_seconds": round(score_s, 3),
        "states_scored": n_states_scored,
        "queries_scored": n_queries_scored,
        "seconds_per_query": round(score_s / max(n_queries_scored, 1), 6),
        "queries_per_sec": round(n_queries_scored / max(score_s, 1e-6), 3),
        "nonfinite": nonfinite,
    })
    print(f"[ds_pa.score] END status={status} states={n_states_scored}/{len(remaining)} "
          f"queries={n_queries_scored} wall={wall_s:.1f}s nonfinite={nonfinite}", flush=True)
    return 3 if partial else 0


if __name__ == "__main__":
    raise SystemExit(main())
