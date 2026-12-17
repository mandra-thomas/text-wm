"""Priority 2: Actual counterfactual execution on decision-reversal states (ALFWorld).

At every state where the goal-aware and goal-blind verifier policies disagree (`a_aware != a_blind`):
  1. Restore the identical initial environment state by resetting `(game_id, split)` and replaying
     `prefix_actions` (on the real ALFWorld server) or `alf_oracle.replay_history` (CPU diagnostic).
  2. Validate replay determinism (exact last-observation match on server; 0 content mismatches on oracle).
  3. Execute `a_blind` and `a_aware` on identical forked copies.
  4. Measure 1-step consequences:
       - `works` (`obs != "Nothing happens."`)
       - `failed_exec` (`obs == "Nothing happens."`)
       - `info_revealed` (count of newly observed object instances `obj N` not previously seen in history)
       - `progress` (`decisionsim_agent.progress_event`: goal pickup, transform, place, lamp, first sighting, win)
       - `won_step1`
  5. Continue both branches with the identical fixed continuation policy:
       - `--mode server_1step`: real ALFWorld server 1-step exact reply (CPU only, no vLLM).
       - `--mode server_llm --horizon H`: real ALFWorld server + `H` greedy `Qwen3-8B` ReAct steps
         (plus the initial branched action = `1 + H` total actions), measuring `won_within_H`,
         `total_fails`, `total_progress`, `total_info_revealed`, `steps_to_win`.
       - `--mode oracle_cpu`: deterministic `wf.research.hc.alf_oracle` shortest-path `cost_to_go`
         continuation (explicitly labelled diagnostic oracle continuation).

When summarizing population-level harm, ALL agreement states (`a_aware == a_blind`) are retained
with exact `0.0` causal contrast across all confirmatory games (`n_games_total`).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.agent.react import FORMAT_ERROR_ACTION
from wf.decisionsim_agent import GREEDY, MAX_TOKENS, AgentSampler, progress_event
from wf.env.server import AlfworldClient
from wf.research.ds_pa.analyze_dspa import boot_and_flip
from wf.scoring.prompts import agent_react_messages, parse_react_action

OBJ_RE = re.compile(r"\b([a-z]+)\s+(\d+)\b")


def _open_read(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, "r", encoding="utf-8")


def _seen_objects(history_text: str) -> set[str]:
    obs = "\n".join(ln for ln in history_text.splitlines() if not ln.startswith("> ") and not ln.startswith("Your task is to:"))
    return {f"{m.group(1)} {m.group(2)}" for m in OBJ_RE.finditer(obs.lower())}


def _new_objects(obs: str, already: set[str]) -> int:
    found = {f"{m.group(1)} {m.group(2)}" for m in OBJ_RE.finditer(obs.lower())}
    return len(found - already)


def _parse_history_pairs(history_text: str) -> list[tuple[str, str]]:
    """Extract [(action, obs), ...] from `history_text`."""
    pairs: list[tuple[str, str]] = []
    lines = history_text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("> "):
            act = lines[i][2:]
            i += 1
            obs_l = []
            while i < len(lines) and not lines[i].startswith("> "):
                obs_l.append(lines[i])
                i += 1
            pairs.append((act, " ".join(x.strip() for x in obs_l if x.strip())))
        else:
            i += 1
    return pairs


def _replay_to_state(env: AlfworldClient, game_id: str, split: str, prefix: list[str], expected_history_text: str | None = None):
    st = env.reset(game_id, split)
    react_hist: list[dict[str, str]] = []
    exp_pairs = _parse_history_pairs(expected_history_text) if expected_history_text else []
    replay_ok = (len(exp_pairs) == len(prefix)) if expected_history_text is not None else True
    for idx, act in enumerate(prefix):
        nst = env.step(st, act)
        react_hist.append({"observation": st.observation, "action": act})
        if replay_ok and idx < len(exp_pairs):
            got = " ".join(nst.observation.split())
            exp = " ".join(exp_pairs[idx][1].split())
            if got != exp:
                replay_ok = False
        st = nst
    return st, react_hist, replay_ok


def run_branch_server(
    env: AlfworldClient,
    game_id: str,
    split: str,
    prefix: list[str],
    action: str,
    task_line: str,
    history_text: str,
    expected_obs_tail: str | None,
    sampler: AgentSampler | None,
    horizon: int,
) -> dict[str, Any]:
    st, react_hist, replay_ok = _replay_to_state(env, game_id, split, prefix, expected_obs_tail)
    seen = _seen_objects(history_text)
    st1 = env.step(st, action)
    obs1 = st1.observation.strip()
    works1 = obs1 != "Nothing happens."
    prog1 = bool(progress_event(action, obs1, task_line, history_text, bool(st1.won)))
    info1 = _new_objects(obs1, seen)
    seen |= {f"{m.group(1)} {m.group(2)}" for m in OBJ_RE.finditer(obs1.lower())}

    out: dict[str, Any] = {
        "replay_ok": replay_ok,
        "action": action,
        "obs1": obs1,
        "works1": works1,
        "fail1": not works1,
        "progress1": prog1,
        "info1": info1,
        "won1": bool(st1.won),
    }
    if sampler is None or horizon <= 0 or st1.done:
        out.update({
            "horizon": horizon,
            "cont_steps": 0,
            "won_H": bool(st1.won),
            "fails_total": int(not works1),
            "progress_total": int(prog1),
            "info_total": info1,
            "steps_to_win": 1 if st1.won else None,
        })
        return out

    # Fixed greedy Qwen3-8B ReAct continuation
    react_hist.append({"observation": st.observation, "action": action})
    cur = st1
    cur_hist_text = history_text + f"\n> {action}\n{obs1}"
    fails = int(not works1)
    progs = int(prog1)
    infos = info1
    won_step = 1 if cur.won else None
    steps = 0
    for h in range(horizon):
        if cur.done:
            break
        msgs = agent_react_messages(
            observation=cur.observation,
            history=react_hist,
            foresight_prediction=None,
            proposal=None,
            admissible=cur.admissible,
        )
        resp = sampler.sample(msgs, 1, GREEDY, MAX_TOKENS, 20261217 + h)[0]
        act_h = parse_react_action(resp["text"]) or FORMAT_ERROR_ACTION
        nxt = env.step(cur, act_h)
        obsh = nxt.observation.strip()
        steps += 1
        if obsh == "Nothing happens.":
            fails += 1
        if progress_event(act_h, obsh, task_line, cur_hist_text, bool(nxt.won)):
            progs += 1
        ni = _new_objects(obsh, seen)
        infos += ni
        seen |= {f"{m.group(1)} {m.group(2)}" for m in OBJ_RE.finditer(obsh.lower())}
        react_hist.append({"observation": cur.observation, "action": act_h})
        cur_hist_text += f"\n> {act_h}\n{obsh}"
        cur = nxt
        if cur.won and won_step is None:
            won_step = 1 + steps

    out.update({
        "horizon": horizon,
        "cont_steps": steps,
        "won_H": bool(cur.won),
        "fails_total": fails,
        "progress_total": progs,
        "info_total": infos,
        "steps_to_win": won_step,
    })
    return out


def summarize(rows: list[dict[str, Any]], all_games: list[str], out_dir: Path, label: str) -> dict[str, Any]:
    """Compute population-level per-episode counterfactual contrasts retaining exact 0 on all agreements.
    Strictly excludes `replay_ok=False` rows and reports `n_replay_failed`."""
    g2i = {g: i for i, g in enumerate(sorted(set(all_games)))}
    n_g = len(g2i)
    n_rev = len(rows)
    ok_rows = [r for r in rows if r["blind"]["replay_ok"] and r["aware"]["replay_ok"]]
    n_replay_ok = len(ok_rows)
    n_replay_failed = n_rev - n_replay_ok

    metrics_keys = [
        ("delta_fail1_per_ep", lambda r: float(r["aware"]["fail1"]) - float(r["blind"]["fail1"])),
        ("delta_progress1_per_ep", lambda r: float(r["aware"]["progress1"]) - float(r["blind"]["progress1"])),
        ("delta_info1_per_ep", lambda r: float(r["aware"]["info1"]) - float(r["blind"]["info1"])),
        ("delta_won1_per_ep", lambda r: float(r["aware"]["won1"]) - float(r["blind"]["won1"])),
    ]
    if ok_rows and "fails_total" in ok_rows[0]["aware"]:
        metrics_keys += [
            ("delta_fails_H_sum_per_ep_note_overlap", lambda r: float(r["aware"]["fails_total"]) - float(r["blind"]["fails_total"])),
            ("delta_progress_H_sum_per_ep_note_overlap", lambda r: float(r["aware"]["progress_total"]) - float(r["blind"]["progress_total"])),
            ("delta_info_H_sum_per_ep_note_overlap", lambda r: float(r["aware"]["info_total"]) - float(r["blind"]["info_total"])),
            ("delta_won_H_sum_per_ep_note_overlap", lambda r: float(r["aware"]["won_H"]) - float(r["blind"]["won_H"])),
        ]

    res: dict[str, Any] = {
        "label": label,
        "n_games_total": n_g,
        "n_reversals_evaluated": n_rev,
        "n_replay_ok": n_replay_ok,
        "n_replay_failed": n_replay_failed,
        "replay_ok_rate": round(n_replay_ok / max(n_rev, 1), 4),
        "contrasts_aware_minus_blind": {},
        "per_reversal_mean_aware_minus_blind": {},
    }
    for name, fn in metrics_keys:
        vec = np.zeros(n_g, dtype=float)
        rev_vals = []
        for r in ok_rows:
            v = fn(r)
            rev_vals.append(v)
            if r["game_id"] in g2i:
                vec[g2i[r["game_id"]]] += v
        res["contrasts_aware_minus_blind"][name] = boot_and_flip(vec)
        res["per_reversal_mean_aware_minus_blind"][name] = round(float(np.mean(rev_vals)), 4) if rev_vals else None

    (out_dir / f"cf_summary_{label}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["server_1step", "server_llm"])
    ap.add_argument("--items", required=True, help="Items .jsonl.gz (for prefix_actions, task_line, history_text, all games)")
    ap.add_argument("--reversals", required=True, help="reversals_pv10_<model>.jsonl")
    ap.add_argument("--partition", default="confirmatory")
    ap.add_argument("--horizon", type=int, default=5, help="Continuation steps after branched action (server_llm)")
    ap.add_argument("--max-items", type=int, default=0, help="0 = all reversals")
    ap.add_argument("--max-per-run", type=int, default=25, help="Exit 4 to restart leaky ALFWorld server")
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"cf_rows_{args.label}.jsonl"

    states_by_id: dict[str, dict[str, Any]] = {}
    all_games: list[str] = []
    with _open_read(Path(args.items)) as fh:
        for ln in fh:
            r = json.loads(ln)
            if str(r.get("partition")) == args.partition:
                all_games.append(str(r["game_id"]))
            states_by_id[str(r.get("state_id") or r["sid"])] = r
    all_games = sorted(set(all_games))

    revs = [json.loads(ln) for ln in Path(args.reversals).read_text().splitlines() if ln.strip()]
    if args.max_items > 0:
        revs = revs[: args.max_items]

    done_sids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for ln in out_jsonl.read_text().splitlines():
            if ln.strip():
                try:
                    rr = json.loads(ln)
                    done_sids.add(rr["state_id"])
                    existing_rows.append(rr)
                except Exception:
                    pass

    remaining = [r for r in revs if r["state_id"] not in done_sids]
    print(f"[cf_replay] mode={args.mode} label={args.label} total_rev={len(revs)} done={len(done_sids)} rem={len(remaining)}", flush=True)

    env = AlfworldClient()
    sampler = AgentSampler() if args.mode == "server_llm" else None
    h = args.horizon if args.mode == "server_llm" else 0
    rc = 0
    n_new = 0
    t0 = time.monotonic()

    try:
        for rev in remaining:
            if args.stop_epoch > 0 and time.time() >= args.stop_epoch:
                rc = 3; break
            if args.max_per_run > 0 and n_new >= args.max_per_run:
                rc = 4; break
            st_rec = states_by_id.get(rev["state_id"])
            if not st_rec:
                continue
            prefix = st_rec.get("prefix_actions") or []
            # If prefix not stored (e.g. nolist), parse from history_text
            if not prefix and st_rec.get("t", 0) > 0:
                prefix = [ln[2:] for ln in st_rec["history_text"].splitlines() if ln.startswith("> ")]
            hist_lines = [ln for ln in st_rec["history_text"].splitlines() if not ln.startswith("> ")]
            exp_tail = hist_lines[-1] if hist_lines else None

            b_res = run_branch_server(env, st_rec["game_id"], st_rec["split"], prefix, rev["a_blind"],
                                      st_rec["task_line"], st_rec["history_text"], st_rec["history_text"], sampler, h)
            a_res = run_branch_server(env, st_rec["game_id"], st_rec["split"], prefix, rev["a_aware"],
                                      st_rec["task_line"], st_rec["history_text"], st_rec["history_text"], sampler, h)
            row = {
                "state_id": rev["state_id"],
                "game_id": st_rec["game_id"],
                "phase": rev.get("phase"),
                "blind": b_res,
                "aware": a_res,
            }
            with open(out_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            existing_rows.append(row)
            n_new += 1
            if n_new % 10 == 0 or n_new == len(remaining):
                print(f"[cf_replay] {n_new}/{len(remaining)} ({time.monotonic()-t0:.0f}s) "
                      f"replay_ok={b_res['replay_ok'] and a_res['replay_ok']}", flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass

    if rc == 0:
        s = summarize(existing_rows, all_games, out_dir, args.label)
        print(json.dumps(s, indent=2), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
