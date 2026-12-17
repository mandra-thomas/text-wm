"""Build matched semantic-role control dataset (Paper A Gap 2 / Priority 6) on ALFWorld histories.

Selects a deterministic seeded sample of mixed-outcome states (where both a working and a failing
candidate exist, and a `swap` object is present) and scores 6 conditions per candidate:
  - `blind`: task line omitted
  - `aware`: `"Your task is to: <body_with_goal>."`
  - `swapped`: `"Your task is to: <body_with_swap>."`
  - `neutral`: `"Your task is to: explore the room."`
  - `note_goal`: equal-word non-goal cue naming the goal object (`"Note on wall: <body_with_goal>."` / matched words)
  - `note_swap`: equal-word non-goal cue naming the swap object
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from wf.agent_harm import wm as W
from wf.data.goals import make_swapped_task_line, parse_task_line


def _note_line(task_line: str) -> str:
    """Replace `Your task is to:` (4 words) with a non-goal 4-word prefix `A wall note mentions:` -> exact 4 words: `Wall note about the:` -> better: `Clipboard note says here:` (4 words)."""
    # Exact 4-word replacement preserving identical body & word count!
    prefix = "Your task is to:"
    repl = "A wall note says:"
    if task_line.startswith(prefix):
        return repl + task_line[len(prefix):]
    return "A wall note says: " + task_line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="ALFWorld items .jsonl.gz (e.g. withlist_fresh_v1.jsonl.gz)")
    ap.add_argument("--partition", default="confirmatory")
    ap.add_argument("--n-states", type=int, default=200)
    ap.add_argument("--out", default="data/ds_pa/semrole_alf_v1.jsonl.gz")
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    mixed = []
    with gzip.open(args.items, "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if str(r.get("partition")) != args.partition:
                continue
            if not r.get("swap"):
                continue
            ws = [c.get("works") for c in r.get("cands") or []]
            if True in ws and False in ws:
                mixed.append(r)

    ordered = sorted(mixed, key=lambda r: hashlib.sha256(f"semrole|{args.seed}|{r['state_id']}".encode()).hexdigest())
    picked = ordered[: args.n_states]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_q = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for r in picked:
            tl = r["task_line"]
            goal = parse_task_line(tl).goal_object
            swap = r["swap"]
            tl_swap = make_swapped_task_line(tl, goal, swap)
            tl_note_g = _note_line(tl)
            tl_note_s = _note_line(tl_swap)
            queries = []
            for ci, c in enumerate(r["cands"]):
                act = c["action"]
                cid = str(c.get("cand_id", ci))
                it = W.item(r["game_id"], int(r["t"]), tl, r["history_text"], act, swap)
                # Standard 4 conditions
                for cond in ("blind", "aware", "swapped", "neutral"):
                    msgs = W.messages("llama3.1-8b", it, cond, W.YN)
                    queries.append({"key": f"sr|{r['state_id']}|{cid}|{cond}", "cond": cond, "cand_id": cid, "messages": msgs})
                # Note-goal & note-swap by replacing exact task_line in query user turn of `aware`
                for cond, repl_line in (("note_goal", tl_note_g), ("note_swap", tl_note_s)):
                    msgs_a = [dict(m) for m in W.messages("llama3.1-8b", it, "aware", W.YN)]
                    assert tl in msgs_a[-1]["content"], f"missing task_line in {r['state_id']}"
                    msgs_a[-1]["content"] = msgs_a[-1]["content"].replace(tl, repl_line, 1)
                    assert tl not in msgs_a[-1]["content"]
                    queries.append({"key": f"sr|{r['state_id']}|{cid}|{cond}", "cond": cond, "cand_id": cid, "messages": msgs_a})
            n_q += len(queries)
            fh.write(json.dumps({
                "state_id": f"sr|{r['state_id']}",
                "game_id": r["game_id"],
                "partition": "confirmatory",
                "env": "semrole_alf",
                "task_line": tl,
                "goal_object": goal,
                "swap": swap,
                "cands": r["cands"],
                "queries": queries,
            }, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(out.suffix + ".sha256").write_text(f"{sha}  {out.name}\n", encoding="utf-8")
    print(json.dumps({"path": str(out), "mixed_pool": len(mixed), "picked": len(picked), "queries": n_q, "sha256": sha[:16]}))


if __name__ == "__main__":
    main()
