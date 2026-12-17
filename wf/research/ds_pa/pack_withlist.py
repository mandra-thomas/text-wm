"""Pack finished `gen_withlist` shards into `data/ds_pa/withlist_fresh_v1.jsonl.gz` with swap objects & oracle labels.

Reads `gen/valid_train/states_valid_train_shard*.jsonl` (`dev`) and
`gen/valid_seen/states_valid_seen_shard*.jsonl` (`confirmatory`), matches each game to
`a1prime_games.jsonl` via `wf.research.hc.alf_oracle` to attach:
  - `swap`: deterministic distractor object from the same game (not the goal object, not named in any candidate).
  - `goal_object`: parsed from `task_line`.
  - Per-candidate `goal` flag (whether action names `goal_object`).
  - `phase`: `search` (before goal object ever appeared in an observation) | `late` (holding goal object) | `intermediate_prereq` (goal sighted, not holding).
  - `prompts`: `["blind", "aware", "swapped", "neutral"]`.
  - Exact SHA-256 checksum companion `.sha256`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from wf.data.goals import names_object, parse_task_line


def _infer_phase(history_text: str, goal_obj: str) -> str:
    """Coarse phase from observation history only (independent of candidate scores)."""
    # Strip task line so goal mention in prompt doesn't count as sighting
    obs_lines = [ln for ln in history_text.splitlines() if not ln.startswith("Your task is to:") and not ln.startswith("> ")]
    obs_blob = "\n".join(obs_lines).lower()
    g = goal_obj.lower()
    if not re.search(rf"\b{re.escape(g)}\s+\d+\b", obs_blob):
        return "search"
    # Check if agent picked up goal_obj and didn't subsequently put it down
    holding = False
    for ln in history_text.splitlines():
        if ln.startswith("> "):
            continue
        low = ln.lower()
        if re.search(rf"you pick up the {re.escape(g)}\s+\d+", low):
            holding = True
        elif re.search(rf"you put the {re.escape(g)}\s+\d+", low):
            holding = False
    return "late" if holding else "intermediate_prereq"


def _pick_swap(scene_objs: list[str], goal_obj: str, cands: list[dict[str, Any]], sid: str) -> str | None:
    pool = sorted({
        o.lower() for o in scene_objs
        if o and o.lower() != goal_obj.lower()
        and not any(names_object(str(c["action"]), o) for c in cands)
    })
    if not pool:
        # Fallback: standard ALFWorld portable distractor list not matching goal or candidates
        fallback = ["mug", "cup", "bowl", "plate", "book", "pen", "pencil", "apple", "bottle", "soapbar", "towel", "keychain", "cd", "cellphone", "spoon", "fork", "knife", "candle", "vase", "watch"]
        pool = [o for o in fallback if o != goal_obj.lower() and not any(names_object(str(c["action"]), o) for c in cands)]
    if not pool:
        return None
    idx = int(hashlib.sha256(f"dspa-swap|{sid}".encode()).hexdigest()[:8], 16) % len(pool)
    return pool[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-root", required=True, help="Directory containing valid_seen/ and valid_train/")
    ap.add_argument("--out", default="data/ds_pa/withlist_fresh_v1.jsonl.gz")
    ap.add_argument("--labels-dir", default="", help="Optional directory of labels_shard*.jsonl from label_withlist.py (uniform replay works)")
    args = ap.parse_args()

    replay_labels: dict[str, dict[str, Any]] = {}
    if args.labels_dir:
        ldir = Path(args.labels_dir)
        for lf in sorted(ldir.glob("labels_shard*.jsonl")):
            for ln in lf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    replay_labels[str(rec["key"])] = rec

    groot = Path(args.gen_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Deduplicate by state_id (in case a shard was restarted mid-game before done marker)
    by_sid: dict[str, dict[str, Any]] = {}
    for split, part in (("valid_train", "dev"), ("valid_seen", "confirmatory")):
        sdir = groot / split
        if not sdir.exists():
            continue
        done_games: set[str] = set()
        for df in sorted(sdir.glob(f"done_games_{split}_shard*.jsonl")):
            for ln in df.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    done_games.add(str(json.loads(ln)["game_id"]))
        for sf in sorted(sdir.glob(f"states_{split}_shard*.jsonl")):
            with open(sf, "r", encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    if str(r["game_id"]) not in done_games:
                        continue
                    r["partition"] = part
                    by_sid[str(r["state_id"])] = r

    rows = sorted(by_sid.values(), key=lambda r: (r["partition"], r["game_id"], int(r["t"])))
    stats = {"dev": {"games": set(), "states": 0, "mixed": 0, "work": 0, "fail": 0, "swap": 0},
             "confirmatory": {"games": set(), "states": 0, "mixed": 0, "work": 0, "fail": 0, "swap": 0}}
    lbl_audit = {"greedy_total": 0, "greedy_adm_agree": 0, "ng_total": 0, "ng_replayed": 0,
                 "ng_replay_ok": 0, "ng_adm_agree": 0, "ng_missing_replay": 0}

    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for r in rows:
            goal_obj = parse_task_line(r["task_line"]).goal_object
            swap = _pick_swap(r.get("scene_objects") or [], goal_obj, r["cands"], r["state_id"])
            phase = _infer_phase(r["history_text"], goal_obj)
            cands = []
            for c in r["cands"]:
                cid = str(c["cand_id"])
                is_greedy = bool(c.get("greedy", False))
                in_adm = bool(c.get("in_admissible", False))
                reply = c.get("reply")
                works = bool(c["works"])
                works_source = "greedy_reply" if (is_greedy and reply is not None) else "in_admissible_proxy"
                replay_ok = None
                if is_greedy:
                    lbl_audit["greedy_total"] += 1
                    if reply is not None:
                        works = bool(str(reply).strip() != "Nothing happens.")
                        if works == in_adm:
                            lbl_audit["greedy_adm_agree"] += 1
                else:
                    lbl_audit["ng_total"] += 1
                    rl = replay_labels.get(f"{r['state_id']}|{cid}")
                    if rl is not None:
                        lbl_audit["ng_replayed"] += 1
                        replay_ok = bool(rl.get("replay_ok", False))
                        if replay_ok:
                            lbl_audit["ng_replay_ok"] += 1
                            reply = rl["reply"]
                            works = bool(rl["works"])
                            works_source = "replay_reply"
                            if works == in_adm:
                                lbl_audit["ng_adm_agree"] += 1
                    elif args.labels_dir:
                        lbl_audit["ng_missing_replay"] += 1
                cands.append({
                    "cand_id": cid,
                    "rank": int(c["rank"]),
                    "action": str(c["action"]),
                    "count": int(c.get("count", 0)),
                    "greedy": is_greedy,
                    "in_admissible": in_adm,
                    "works": works,
                    "works_source": works_source,
                    "replay_ok": replay_ok,
                    "goal": bool(names_object(str(c["action"]), goal_obj)),
                    "reply": reply,
                })
            rec = {
                "state_id": r["state_id"],
                "game_id": r["game_id"],
                "split": r["split"],
                "pop": "withlist_fresh",
                "partition": r["partition"],
                "t": int(r["t"]),
                "phase": phase,
                "goal_object": goal_obj,
                "task_line": r["task_line"],
                "history_text": r["history_text"],
                "prefix_actions": r.get("prefix_actions") or [],
                "swap": swap,
                "greedy_won": bool(r.get("greedy_won", False)),
                "greedy_format_error": bool(r.get("greedy_format_error", False)),
                "cands": cands,
                "prompts": ["blind", "aware", "swapped", "neutral"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            st = stats[r["partition"]]
            st["games"].add(r["game_id"])
            st["states"] += 1
            ws = [c["works"] for c in cands]
            if True in ws and False in ws:
                st["mixed"] += 1
            st["work"] += sum(1 for w in ws if w)
            st["fail"] += sum(1 for w in ws if not w)
            if swap:
                st["swap"] += 1

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(out.suffix + ".sha256").write_text(f"{sha}  {out.name}\n", encoding="utf-8")
    summary = {k: {**v, "games": len(v["games"])} for k, v in stats.items()}
    print(json.dumps({"path": str(out), "sha256": sha, "size_kb": round(out.stat().st_size / 1024, 1), "summary": summary, "label_audit": lbl_audit}, indent=2))


if __name__ == "__main__":
    main()
