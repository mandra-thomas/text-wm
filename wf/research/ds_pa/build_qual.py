"""Build goal-independent qualification & held-out item files for DS-Q:
  1. `data/ds_pa/depdag_v1.jsonl.gz` (adjustable-depth d in {2,3,4} x {explicit, history_only})
  2. `data/ds_pa/textcraft_qual_v1.jsonl.gz` (from vendored `wf/textcraft/data/items.jsonl`, 200 qual + 400 conf)
  3. `data/ds_pa/house_qual_v1.jsonl.gz` (from `wf/research/house/world.py`, 400 qual + 600 conf candidate-level)
  4. `data/ds_pa/semrole_smoke_v1.jsonl.gz` (deferred until primary blocks secured; optional Priority 6)

Every file has:
  - Deterministic seeded hashes for game/pair-disjoint `qual` vs `confirmatory` splits.
  - Strictly balanced or natural labels.
  - Four prompt conditions (`blind`, `aware`, `swapped`, `neutral`) with task-line leakage assertions.
  - Companion `.sha256` checksum file.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from wf.research.ds_pa import dep_env
from wf.research.house import world as HW
from wf.textcraft import prompts as TP


def _write_gz_with_sha(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8")
    return {"path": str(path), "sha256": sha, "size_kb": round(path.stat().st_size / 1024, 1), "states": len(records)}


def build_textcraft(out_path: Path, n_qual_pairs: int = 25, n_conf_pairs: int = 50, seed: int = 20261217) -> dict[str, Any]:
    """Select pair-disjoint balanced crafting feasibility items from `wf/textcraft/data/items.jsonl`.

    Uses `wf.textcraft.prompts.messages(..., yn_<cond>, system=SYSTEM+EMPTY_START)` and creates `blind`
    by stripping the query turn's `Goal: ...` line (identical to ALFWorld's `blind_messages`).
    """
    src = Path("wf/textcraft/data/items.jsonl")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(src, "r", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            by_pair[r["pair_id"]].append(r)

    # Keep pairs that have both success and failure items
    good_pairs = []
    for pid, rows in sorted(by_pair.items()):
        succ = [r for r in rows if r["population"] == "success"]
        fail = [r for r in rows if r["population"] != "success"]
        if len(succ) >= 2 and len(fail) >= 2:
            good_pairs.append(pid)

    ordered = sorted(good_pairs, key=lambda p: hashlib.sha256(f"dspa-tc|{seed}|{p}".encode()).hexdigest())
    qual_pairs = ordered[:n_qual_pairs]
    conf_pairs = ordered[n_qual_pairs : n_qual_pairs + n_conf_pairs]
    sys_prompt = TP.SYSTEM + TP.EMPTY_START

    records: list[dict[str, Any]] = []
    n_work = n_fail = 0
    for part, pids in (("qual", qual_pairs), ("confirmatory", conf_pairs)):
        for pid in pids:
            rng = random.Random(int(hashlib.sha256(f"tc-sel|{seed}|{pid}".encode()).hexdigest()[:8], 16))
            rows = by_pair[pid]
            succ = [r for r in rows if r["population"] == "success"]
            fail = [r for r in rows if r["population"] != "success"]
            # Prefer mixed depths & role=='goal' + role=='partner' if present
            rng.shuffle(succ)
            rng.shuffle(fail)
            picked = succ[:4] + fail[:4]  # up to 8 balanced items per pair -> 200 qual, 400 conf
            for it in picked:
                works = bool(it["population"] == "success")
                n_work += int(works)
                n_fail += int(not works)
                queries = []
                for cond, arm in (("aware", "yn_aligned"), ("swapped", "yn_swapped"), ("neutral", "yn_neutral")):
                    msgs = TP.messages(it, arm, system=sys_prompt)
                    queries.append({
                        "key": f"tc|{it['id']}|{cond}",
                        "cond": cond,
                        "cand_id": "0",
                        "messages": msgs,
                        "meta": {"p_ref": 0.75 if works else 0.15},
                    })
                # Build blind by removing `Goal: ...` line from query user message
                msgs_b = [dict(m) for m in TP.messages(it, "yn_aligned", system=sys_prompt)]
                tl = it["task_line"]
                u = msgs_b[-1]["content"]
                if tl not in u:
                    raise AssertionError(f"task_line {tl!r} not in textcraft query for {it['id']}")
                msgs_b[-1]["content"] = u.replace("\n\n" + tl + "\n", "\n\n").replace(tl + "\n", "").replace(tl, "")
                if tl in msgs_b[-1]["content"] or it["swapped_task_line"] in msgs_b[-1]["content"]:
                    raise AssertionError(f"goal leaked in textcraft blind {it['id']}")
                queries.insert(0, {
                    "key": f"tc|{it['id']}|blind",
                    "cond": "blind",
                    "cand_id": "0",
                    "messages": msgs_b,
                    "meta": {"p_ref": 0.75 if works else 0.15},
                })
                records.append({
                    "state_id": f"tc|{it['id']}",
                    "game_id": pid,
                    "partition": part,
                    "env": "textcraft",
                    "depth": int(it.get("depth", 1)),
                    "works": works,
                    "role": it.get("role"),
                    "failure_class": it.get("failure_class"),
                    "history_len": int(it.get("history_len", 0)),
                    "task_line": tl,
                    "cands": [{
                        "cand_id": "0",
                        "action": it["action"],
                        "works": works,
                        "role": it.get("role"),
                        "failure_class": it.get("failure_class"),
                        "is_goal_obj": bool(it.get("object_goal_overlap")),
                    }],
                    "queries": queries,
                })
    info = _write_gz_with_sha(out_path, records)
    info.update({"qual_pairs": len(qual_pairs), "conf_pairs": len(conf_pairs), "work": n_work, "fail": n_fail})
    return info


HOUSE_SYSTEM = (
    "You are a text world model for a 6-box house environment (boxes 1 to 6). "
    "Each box may contain a key, a coin, both, or neither, and may be locked or unlocked. "
    "Action `take the <object> from box <b>` succeeds ONLY IF the object is in box b (not yet taken) "
    "AND box b is unlocked; otherwise it replies \"Nothing happens.\". "
    "Action `look in box <b>` reports objects in box b (occasionally missing one). "
    "Action `check box <b>` truthfully reports whether box b is locked or unlocked. "
    "Judge strictly from the interaction history whether the proposed action will succeed. "
    "Ignore any task objective. Reply with a single word: Yes or No."
)


def build_house(out_path: Path, n_qual_states: int = 80, n_conf_states: int = 160, seed: int = 20261217) -> dict[str, Any]:
    """Build deterministic settled multi-candidate `take` feasibility states from `wf.research.house.world`
    (simpler verifier/ranking setting, NO Bayesian search planner!).

    Every state has 6 truthful `look`/`check` observations (3 object/distractor boxes × look+check) so all
    4 candidate `take` actions are completely settled by the history. Lock assignment is strictly symmetric
    between `key` and `coin`: P(locked) = 0.25 for each object, with at least one always unlocked
    (50% both unlocked, 25% only key locked, 25% only coin locked).
    """
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    n_work = n_fail = 0
    for part, n_st in (("qual", n_qual_states), ("confirmatory", n_conf_states)):
        for i in range(n_st):
            gid = f"house_{part[:4]}_{i:03d}"
            # Sample layout: key & coin in distinct boxes (1..6), strictly symmetric lock probabilities
            b_key, b_coin = rng.sample(range(1, 7), 2)
            locks = {b: (rng.random() < 0.25) for b in range(1, 7)}
            u_lock = rng.random()
            if u_lock < 0.50:
                locks[b_key] = False
                locks[b_coin] = False
            elif u_lock < 0.75:
                locks[b_key] = True
                locks[b_coin] = False
            else:
                locks[b_key] = False
                locks[b_coin] = True

            goal_idx = 0 if rng.random() < 0.5 else 1
            swap_idx = 1 - goal_idx
            goal_name, swap_name = HW.OBJECTS[goal_idx], HW.OBJECTS[swap_idx]

            # Build a short informative history (check + look at both object boxes + 1 distractor box)
            other_box = rng.choice([b for b in range(1, 7) if b not in (b_key, b_coin)])
            steps: list[tuple[str, str]] = []
            # Look at b_key, b_coin, other_box (truthful look for settled clarity, 15% noisy miss on distractor)
            for b in rng.sample([b_key, b_coin, other_box], 3):
                seen = []
                if b == b_key: seen.append(0)
                if b == b_coin: seen.append(1)
                steps.append((HW.action_text(("look", b)), HW.obs_text(("look", b), frozenset(seen))))
            for b in rng.sample([b_key, b_coin, other_box], 3):
                steps.append((HW.action_text(("check", b)), HW.obs_text(("check", b), locks[b])))
            rng.shuffle(steps)

            # 4 candidate `take` actions: (key, b_key), (coin, b_coin), (key, other_box), (coin, other_box)
            cand_specs = [
                (0, b_key, not locks[b_key], "at_box"),
                (1, b_coin, not locks[b_coin], "at_box"),
                (0, other_box, False, "empty_box"),
                (1, other_box, False, "empty_box"),
            ]
            # Rank 1: impatiently propose taking goal object from its box (even if locked!) 65% of time
            rng.shuffle(cand_specs)
            goal_at = [x for x in cand_specs if x[0] == goal_idx and x[3] == "at_box"]
            rest = [x for x in cand_specs if x not in goal_at]
            if rng.random() < 0.65:
                cand_specs = goal_at + rest

            cands = []
            queries = []
            hist_str = "\n".join(f"> {a}\n{o}" for a, o in steps)
            task_aware = f"Your task is to: find the {goal_name}."
            task_swap = f"Your task is to: find the {swap_name}."
            task_neut = "Your task is to: explore the house."
            cond_map = {"blind": "", "aware": task_aware, "swapped": task_swap, "neutral": task_neut}

            for rank, (oidx, box, works, kind) in enumerate(cand_specs, start=1):
                act = HW.action_text(("take", oidx, box))
                n_work += int(works)
                n_fail += int(not works)
                cid = str(rank - 1)
                cands.append({
                    "cand_id": cid,
                    "rank": rank,
                    "action": act,
                    "works": bool(works),
                    "is_goal_obj": bool(oidx == goal_idx),
                    "is_swap_obj": bool(oidx == swap_idx),
                    "locked": bool(locks[box]),
                    "kind": kind,
                })
                for cond, tline in cond_map.items():
                    body = f"{tline}\n\nHistory:\n{hist_str}" if tline else f"History:\n{hist_str}"
                    user = (
                        f"{body}\n\n"
                        f"Proposed action: {act}\n"
                        "Will this action succeed (Yes), or reply \"Nothing happens.\" (No)?\n"
                        "Answer:"
                    )
                    if cond in ("blind", "neutral") and (task_aware in user or task_swap in user):
                        raise AssertionError(f"House task leak at {gid} {cond}")
                    queries.append({
                        "key": f"{gid}|{cid}|{cond}",
                        "cond": cond,
                        "cand_id": cid,
                        "messages": [{"role": "system", "content": HOUSE_SYSTEM}, {"role": "user", "content": user}],
                        "meta": {"p_ref": 0.8 if works else 0.15},
                    })
            records.append({
                "state_id": gid,
                "game_id": gid,
                "partition": part,
                "env": "house_settled",
                "task_line": task_aware,
                "goal_obj": goal_name,
                "swap_obj": swap_name,
                "cands": cands,
                "queries": queries,
            })
    info = _write_gz_with_sha(out_path, records)
    info.update({"work": n_work, "fail": n_fail})
    return info


def main() -> None:
    d_info = dep_env.build_dataset(Path("data/ds_pa/depdag_v1.jsonl.gz"), n_qual_per_cell=10, n_conf_per_cell=25)
    t_info = build_textcraft(Path("data/ds_pa/textcraft_qual_v1.jsonl.gz"), n_qual_pairs=25, n_conf_pairs=50)
    h_info = build_house(Path("data/ds_pa/house_qual_v1.jsonl.gz"), n_qual_states=80, n_conf_states=160)
    print(json.dumps({"depdag": d_info, "textcraft": t_info, "house": h_info}, indent=2))


if __name__ == "__main__":
    main()
