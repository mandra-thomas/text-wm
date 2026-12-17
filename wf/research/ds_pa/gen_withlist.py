"""Single-pass fresh `withlist` ALFWorld trajectory + 20-sample candidate generator (DS-PA).

Plays the frozen Qwen3-8B ReAct agent *with* the admissible-action list (`agent_react_messages(...,
admissible=state.admissible)`) on a fresh ALFWorld split (`valid_seen`, 140 solvable games; or
`valid_train`, first N solvable games by seeded hash) via vLLM + the real ALFWorld server.

At each live state `t = 0..step_cap-1`:
  1. Requests 1 greedy completion (`temperature=0.0`, `enable_thinking=False`, `max_tokens=256`).
  2. Requests `n_samples=20` completions (`temperature=0.7, top_p=0.8, top_k=20, min_p=0.0`, exact
     Stage 1b `PRIMARY_LIST` settings) on the identical prompt.
  3. Ranks candidates with `decisionsim_agent.rank_candidates` (rank 1 = greedy, then distinct
     normalized sampled actions by count, up to `k_max=8`).
  4. Records `state.admissible`, `first_observation`, `history` pairs, `history_text`, `task_line`,
     `prefix_actions`, ranked candidates (with instant `in_admissible` check), raw sampled replies,
     and steps the live environment with the greedy action.

Periodic server restart: exits with code `4` after `max_games_per_run` newly completed games so the
calling sbatch script can restart the leaky ALFWorld server while keeping vLLM alive, or exits `3`
at `stop_epoch`. Exits `0` when all games in the shard are complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from wf import constants as C
from wf.agent.react import FORMAT_ERROR_ACTION
from wf.decisionsim_agent import (
    GREEDY,
    K_MAX,
    MAX_TOKENS,
    N_SAMPLES,
    PRIMARY_LIST,
    SAMPLINGS,
    SEED,
    AgentSampler,
    normalize_action,
    rank_candidates,
    sample_seed,
)
from wf.env.server import AlfworldClient
from wf.scoring.prompts import agent_react_messages, parse_react_action


def _clean_first_obs(obs: str, task_line: str) -> str:
    """Format first observation identically to Stage 1b/natcons: strip Welcome banner & blank lines."""
    lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith("-= Welcome")]
    if task_line and not any(ln == task_line for ln in lines):
        lines.append(task_line)
    return "\n".join(lines)


def _format_history_text(first_obs_clean: str, history_pairs: list[tuple[str, str]]) -> str:
    out = [first_obs_clean]
    for a, o in history_pairs:
        out.append(f"> {a}")
        out.append(o.strip())
    return "\n".join(out)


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    _repair_jsonl(path)
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def select_games(all_games: list[str], n_games: int, seed: int, split: str) -> list[str]:
    if n_games <= 0 or n_games >= len(all_games):
        return list(all_games)
    # Deterministic seeded order (independent of outcomes)
    ordered = sorted(
        all_games,
        key=lambda g: hashlib.sha256(f"dspa-gen|{seed}|{split}|{g}".encode()).hexdigest(),
    )
    return ordered[:n_games]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-pass ALFWorld withlist trajectory + 20-sample generator")
    ap.add_argument("--split", required=True, choices=["valid_seen", "valid_train", "valid_unseen", "train"])
    ap.add_argument("--n-games", type=int, default=0, help="0 = all solvable games in split")
    ap.add_argument("--partition", required=True, help="Partition label stored on each state (e.g. dev, confirmatory)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--shard", default="0/1", help="i/n")
    ap.add_argument("--step-cap", type=int, default=30)
    ap.add_argument("--n-samples", type=int, default=N_SAMPLES)
    ap.add_argument("--k-max", type=int, default=K_MAX)
    ap.add_argument("--max-games-per-run", type=int, default=20, help="Restart trigger for ALFWorld memory leak (exit 4)")
    ap.add_argument("--stop-epoch", type=float, default=0.0, help="Unix epoch for clean stop (exit 3)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    sh_i_s, sh_n_s = args.shard.split("/")
    sh_i, sh_n = int(sh_i_s), int(sh_n_s)
    assert 0 <= sh_i < sh_n

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sh_str = f"{sh_i:02d}"
    states_path = out_dir / f"states_{args.split}_shard{sh_str}.jsonl"
    done_path = out_dir / f"done_games_{args.split}_shard{sh_str}.jsonl"
    _repair_jsonl(states_path)
    _repair_jsonl(done_path)

    done_games = {str(r["game_id"]) for r in _read_jsonl(done_path)}
    env = AlfworldClient()
    sampler = AgentSampler()

    all_games = env.list_games(args.split)
    selected = select_games(all_games, args.n_games, args.seed, args.split)
    my_games = [g for k, g in enumerate(selected) if k % sh_n == sh_i]
    remaining = [g for g in my_games if g not in done_games]

    print(f"[gen_withlist] split={args.split} partition={args.partition} shard={sh_i}/{sh_n} "
          f"selected={len(selected)} mine={len(my_games)} done={len(done_games & set(my_games))} "
          f"remaining={len(remaining)} n_samples={args.n_samples} vllm={sampler.server_info()}",
          flush=True)

    meta = {
        "split": args.split,
        "partition": args.partition,
        "shard": args.shard,
        "n_games_selected": len(selected),
        "shard_games": my_games,
        "step_cap": args.step_cap,
        "n_samples": args.n_samples,
        "k_max": args.k_max,
        "seed": args.seed,
        "model": sampler.model,
        "sampling": SAMPLINGS[PRIMARY_LIST],
        "vllm": sampler.server_info(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (out_dir / f"gen_meta_{args.split}_shard{sh_str}.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    if not remaining:
        print("[gen_withlist] all shard games complete.", flush=True)
        return 0

    t0 = time.monotonic()
    new_games = 0
    total_states = 0
    rc = 0

    try:
        for gid in remaining:
            if args.stop_epoch > 0 and time.time() >= args.stop_epoch:
                print(f"[gen_withlist] stop_epoch reached after {new_games} games", flush=True)
                rc = 3
                break
            if args.max_games_per_run > 0 and new_games >= args.max_games_per_run:
                print(f"[gen_withlist] max_games_per_run={args.max_games_per_run} reached; exit 4 for server restart",
                      flush=True)
                rc = 4
                break

            tg0 = time.monotonic()
            state = env.reset(gid, args.split)
            first_clean = _clean_first_obs(state.first_observation or state.observation, state.task_line)
            react_history: list[dict[str, str]] = []
            hist_pairs: list[tuple[str, str]] = []
            prefix_actions: list[str] = []
            ep_rows: list[dict[str, Any]] = []

            for t in range(args.step_cap):
                if state.done:
                    break
                msgs = agent_react_messages(
                    observation=state.observation,
                    history=react_history,
                    foresight_prediction=None,
                    proposal=None,
                    admissible=state.admissible,
                )
                g_seed = sample_seed(gid, t, args.seed, "greedy")
                p_seed = sample_seed(gid, t, args.seed, PRIMARY_LIST)

                g_resp = sampler.sample(msgs, 1, GREEDY, MAX_TOKENS, g_seed)[0]
                g_parsed = parse_react_action(g_resp["text"])
                g_fmt_err = g_parsed is None
                greedy_act = g_parsed or FORMAT_ERROR_ACTION

                p_resps = sampler.sample(msgs, args.n_samples, SAMPLINGS[PRIMARY_LIST], MAX_TOKENS, p_seed)
                ranked = rank_candidates(
                    greedy_act, [r["text"] for r in p_resps], gid, t, k_max=args.k_max, seed=args.seed
                )

                adm_norm = {normalize_action(a) for a in state.admissible if normalize_action(a)}
                hist_text = _format_history_text(first_clean, hist_pairs)
                sid = f"withlist_fresh|{gid}|{t}"

                # Step with greedy action
                new_state = env.step(state, greedy_act)
                greedy_obs = new_state.observation

                cands_out = []
                for c in ranked["candidates"]:
                    an = normalize_action(c["action"])
                    in_adm = an in adm_norm
                    cands_out.append({
                        "cand_id": str(c["rank"] - 1),
                        "rank": c["rank"],
                        "action": c["action"],
                        "action_norm": an,
                        "count": c["count"],
                        "greedy": c["greedy"],
                        "in_admissible": in_adm,
                        "works": (greedy_obs.strip() != "Nothing happens.") if c["greedy"] else in_adm,
                        "reply": greedy_obs.strip() if c["greedy"] else None,
                    })

                ep_rows.append({
                    "state_id": sid,
                    "game_id": gid,
                    "split": args.split,
                    "pop": "withlist_fresh",
                    "partition": args.partition,
                    "t": t,
                    "task_line": state.task_line,
                    "history_text": hist_text,
                    "prefix_actions": list(prefix_actions),
                    "admissible": list(state.admissible),
                    "greedy_action": greedy_act,
                    "greedy_raw": g_resp["text"],
                    "greedy_format_error": g_fmt_err,
                    "greedy_obs": greedy_obs.strip(),
                    "greedy_won": bool(new_state.won),
                    "n_samples": args.n_samples,
                    "n_format_errors": ranked["n_format_errors"],
                    "n_distinct_sampled": ranked["n_distinct_sampled"],
                    "cands": cands_out,
                    "scene_objects": list(getattr(state, "scene_objects", []) or []),
                })

                react_history.append({"observation": state.observation, "action": greedy_act})
                hist_pairs.append((greedy_act, greedy_obs))
                prefix_actions.append(greedy_act)
                state = new_state

            # Flush episode atomically (rows first, then done marker)
            _append_jsonl(states_path, ep_rows)
            _append_jsonl(done_path, [{
                "game_id": gid,
                "split": args.split,
                "n_states": len(ep_rows),
                "won": bool(state.won),
                "done": bool(state.done),
                "elapsed_s": round(time.monotonic() - tg0, 2),
                "time": int(time.time()),
            }])
            new_games += 1
            total_states += len(ep_rows)
            print(f"[gen_withlist] {new_games}/{len(remaining)} {gid}: {len(ep_rows)} states, "
                  f"won={state.won}, {time.monotonic()-tg0:.1f}s (total {time.monotonic()-t0:.0f}s)",
                  flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass

    print(f"[gen_withlist] END rc={rc} new_games={new_games} total_states={total_states} "
          f"elapsed={time.monotonic()-t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
