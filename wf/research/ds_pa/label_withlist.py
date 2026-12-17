"""Uniform CPU replay labeler for non-greedy candidates in `withlist_fresh_v1.jsonl.gz` (D1 Blocker 1 fix).

Executes every candidate with `reply is None` on a fresh replay of the real ALFWorld server so
greedy and non-greedy candidates share the identical `works = (reply != "Nothing happens.")` label.
Sharded by game_id, resumable, and restarts the server via exit 4 after `--max-replays-per-run`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from typing import Any

from wf.env.server import AlfworldClient
from wf.research.ds_pa.cf_replay import _parse_history_pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-replays-per-run", type=int, default=600)
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    args = ap.parse_args()

    sh_i, sh_n = (int(x) for x in args.shard.split("/"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"labels_shard{sh_i:02d}.jsonl"

    done_keys: set[str] = set()
    for f in sorted(out_dir.glob("labels_shard*.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_keys.add(str(json.loads(ln)["key"]))
                except Exception:
                    pass

    states = []
    with gzip.open(args.items, "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            states.append(r)

    games = sorted({str(s["game_id"]) for s in states})
    my_games = {g for k, g in enumerate(games) if k % sh_n == sh_i}
    tasks: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for s in states:
        if str(s["game_id"]) not in my_games:
            continue
        for c in s["cands"]:
            k = f"{s['state_id']}|{c['cand_id']}"
            if k in done_keys:
                continue
            # Also label greedy if reply missing
            if c.get("reply") is None:
                tasks.append((s, c, k))

    print(f"[label_withlist] shard={sh_i}/{sh_n} my_games={len(my_games)} done={len(done_keys)} remaining={len(tasks)}", flush=True)
    if not tasks:
        return 0

    env = AlfworldClient()
    n_new = 0
    rc = 0
    t0 = time.monotonic()
    try:
        for s, c, k in tasks:
            if args.stop_epoch > 0 and time.time() >= args.stop_epoch:
                rc = 3; break
            if args.max_replays_per_run > 0 and n_new >= args.max_replays_per_run:
                rc = 4; break
            prefix = s.get("prefix_actions") or []
            exp_pairs = _parse_history_pairs(s["history_text"])
            st = env.reset(s["game_id"], s["split"])
            ok = len(exp_pairs) == len(prefix)
            for idx, act in enumerate(prefix):
                st = env.step(st, act)
                if ok and " ".join(st.observation.split()) != " ".join(exp_pairs[idx][1].split()):
                    ok = False
            st1 = env.step(st, c["action"])
            reply = st1.observation.strip()
            row = {
                "key": k,
                "state_id": s["state_id"],
                "cand_id": str(c["cand_id"]),
                "action": c["action"],
                "reply": reply,
                "works": bool(reply != "Nothing happens."),
                "won": bool(st1.won),
                "replay_ok": bool(ok),
            }
            with open(out_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            n_new += 1
            if n_new % 100 == 0 or n_new == len(tasks):
                print(f"[label_withlist] {n_new}/{len(tasks)} ({time.monotonic()-t0:.0f}s) replay_ok={ok}", flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
