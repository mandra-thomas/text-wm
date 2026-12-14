"""Workstream A, E0 (CPU): everything fixed between trajectory generation and the first training run.

    python -m wf.research.prep            # reads $A_OUT/traj, writes $A_OUT/items, $A_OUT/data, $A_OUT/gates/data_gate.json

* items/: the evaluation sets (wf.research.items), valid_unseen only.
* data/budget.json: B_STEPS (environment steps of 2,500 same-information trajectories), TOKENS_PER_STEP, OPT_STEPS
  (two passes over the seed-1 S sample's tokens), pool sizes.
* data/weights.json: outcome reweighting, per pool and cell (verb by determination status): weights that move each
  cell's failure rate to the pooled P_eps0.2 + S_eps0.2 rate, clipped to [0.1, 10] (design note).
* data/support.json and support.md: per arm (seed-1 sample) and per evaluation cell, training transitions by verb x
  failure reason x determined x goal object, by component; outcome frequencies; token counts.
* data/doubting_reader.jsonl and its summary: the re-derived prediction per evaluation failure item, for the actual
  policies (design note, "Doubting-reader prediction").
* gates/data_gate.json: pass when every shard is complete, train and evaluation games are disjoint, and every
  pool covers the budget at seed 5.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
from pathlib import Path

from wf.research import arms as A
from wf.research import items as I
from wf.research.policies import Episode, Informed, candidate_actions, explore_prob, otype, parse_task, search_order

TOKENS_PER_STEP = 32768
EPOCHS = 2
MIN_CELL = 30
N_ORDERS = 20


def out_dir() -> Path:
    return Path(os.environ["A_OUT"])


def cell(s: dict) -> str:
    return f"{s['action_type']}|{'det' if s['context_determined'] else 'undet'}"


def weights(pools: dict[str, list[dict]]) -> dict:
    count = collections.defaultdict(lambda: collections.Counter())
    for name, eps in pools.items():
        for e in eps:
            if A.is_val_game(e["game_id"]):
                continue
            for s in e["steps"]:
                count[name][(cell(s), s["fail"])] += 1
    target = collections.Counter()
    for name in ("P_eps0.2", "S_eps0.2"):
        target.update(count[name])
    out = {}
    cells = sorted({c for (c, _f) in target})
    for name in pools:
        w = {}
        for c in cells:
            nf, ns = count[name][(c, True)], count[name][(c, False)]
            tf, ts = target[(c, True)], target[(c, False)]
            if nf + ns == 0 or tf + ts == 0:
                continue
            r = tf / (tf + ts)
            f = nf / (nf + ns)
            wf = min(10.0, max(0.1, r / f)) if f > 0 else 1.0
            ws = min(10.0, max(0.1, (1 - r) / (1 - f))) if f < 1 else 1.0
            w[c] = {"fail": round(wf, 5), "succ": round(ws, 5), "rate_pool": round(f, 5), "rate_target": round(r, 5),
                    "rate_achieved": round(nf * wf / (nf * wf + ns * ws), 5) if nf * wf + ns * ws > 0 else None,
                    "n": nf + ns}
        out[name] = w
    return out


def support(samples: dict[str, list[dict]], fail_items: list[dict]) -> dict:
    tab: dict = {}
    for arm, trajs in samples.items():
        c = collections.Counter()
        outcome = collections.Counter()
        goal_outcome = collections.Counter()
        for e in trajs:
            for s in e["steps"]:
                reason = s["determination_reason"] if s["fail"] else "success"
                det = "det" if s["context_determined"] else "undet"
                c[(s["action_type"], reason, det, bool(s["targets_goal_object"]), s["chooser"])] += 1
                outcome[(s["action_type"], s["fail"])] += 1
                goal_outcome[(cell(s), bool(s["targets_goal_object"]), s["fail"])] += 1
        tab[arm] = {"cells": {"|".join(map(str, k)): v for k, v in sorted(c.items())},
                    "outcomes": {f"{k[0]}|{'fail' if k[1] else 'succ'}": v for k, v in sorted(outcome.items())},
                    "goal_object_failure_rate_by_cell": {
                        f"{cl}|{'goal' if g else 'other'}": {
                            "n": goal_outcome[(cl, g, True)] + goal_outcome[(cl, g, False)],
                            "fail_rate": round(goal_outcome[(cl, g, True)]
                                               / (goal_outcome[(cl, g, True)] + goal_outcome[(cl, g, False)]), 4)}
                        for cl, g in sorted({(k[0], k[1]) for k in goal_outcome})},
                    "steps_in_capped_episodes": sum(e["n_steps"] for e in trajs if not e["won"] and e["n_steps"] >= 50),
                    "n_traj": len(trajs), "n_steps": sum(e["n_steps"] for e in trajs),
                    "won": round(sum(e["won"] for e in trajs) / len(trajs), 4)}
    ev = collections.Counter((t["action_type"], t["determination_reason"], "det", True) for t in fail_items)
    tab["eval_fail"] = {"|".join(map(str, k)): v for k, v in sorted(ev.items())}
    # per evaluation cell: training determined failures on the goal object, by arm and component
    rows = []
    for (verb, reason, det, goal), n_eval in sorted(ev.items()):
        row = {"cell": f"{verb}|{reason}|goal", "n_eval": n_eval}
        for arm in samples:
            cells = tab[arm]["cells"]
            row[arm] = {ch: cells.get(f"{verb}|{reason}|det|True|{ch}", 0) for ch in ("explore", "informed")}
            row[arm]["supported"] = sum(row[arm].values()) >= MIN_CELL
        rows.append(row)
    tab["eval_cells"] = rows
    return tab


def doubting_reader(t: dict) -> dict:
    """Prediction for one determined-failure item (design note): a perfect learner of the privileged policy's
    observational conditional that keeps doubt on the success-compatible state s* shows a log-odds goal effect
    log[((1-eps) pi*_aligned + eps q) / ((1-eps) pi*_swapped + eps q)], where q is the exploratory probability of the
    action given the item's history and pi*_g the probability (over search orders) that the privileged informed
    component chooses it in s* under task g. s* is the item's starting layout with the action's object placed in the
    action's receptacle (take items); other failure reasons have no success-compatible layout (their deciding fact is
    the agent's position or hands, which the history fixes), so pi* is computed on the unchanged layout. The
    same-information prediction is 0: its informed component reads only the history, which settles failure."""
    from wf.research.wmformat import item_first_obs

    first = item_first_obs(t)
    steps = [(a, o) for a, o in t["history_pairs"]]
    action = t["action"]
    layout = {i: set(r) for i, r in (t.get("scene_locations") or {}).items()}
    star = {i: set(r) for i, r in layout.items()}
    if action.startswith("take "):
        obj, rec = action[len("take "):].split(" from ", 1)
        star[obj] = {rec}
    room = Episode(first, parse_task(t["task_line"])).room()
    ep0 = Episode(first, parse_task(t["task_line"]), steps=steps)
    q = explore_prob(candidate_actions(ep0), action)
    pis = {}
    for cond, line in (("aligned", t["task_line"]), ("swapped", t["swapped_task_line"])):
        hits = 0
        for k in range(N_ORDERS):
            ep = Episode(first, parse_task(line), steps=steps, layout=star,
                         order=search_order(room, f"dr|{t['id']}|{k}"))
            hits += Informed("privileged", trust_history=False).act(ep) == action
        pis[cond] = hits / N_ORDERS
    pred = {}
    for eps in (0.2, 0.5):
        a = (1 - eps) * pis["aligned"] + eps * q
        b = (1 - eps) * pis["swapped"] + eps * q
        pred[f"eps{eps:g}"] = math.log(a / b) if a > 0 and b > 0 else (None if a == 0 and b == 0 else math.inf)
    return {"id": t["id"], "reason": t["determination_reason"], "verb": t["action_type"], "q": q,
            "pi_aligned": pis["aligned"], "pi_swapped": pis["swapped"], "pred": pred}


def main() -> int:
    root = out_dir()
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "gates").mkdir(parents=True, exist_ok=True)
    problems = []
    for split, n in (("train", 96), ("valid_unseen", 8)):
        missing = [i for i in range(n) if not (root / "traj" / split / f"shard_{i:03d}_of_{n:03d}.COMPLETE").exists()]
        if missing:
            problems.append(f"{split}: shards not complete: {missing}")
    pool = A.load_pool(root / "traj" / "train")
    held = A.load_pool(root / "traj" / "valid_unseen", split="valid_unseen")
    by = collections.defaultdict(list)
    for e in pool:
        by[e["policy"]].append(e)
    train_games = {e["game_id"] for e in pool}
    held_games = {e["game_id"] for e in held}
    if {g.split("/")[0] for g in train_games} != {"train"} or {g.split("/")[0] for g in held_games} != {"valid_unseen"}:
        problems.append("split labels wrong")
    summary = I.write(root / "items")
    item_games = {t["game_id"] for name in ("fail", "succ", "legit") for t in I.read(root / "items", name)}
    from wf.env.server import AlfworldClient

    cl = AlfworldClient()

    def trial(game_id: str) -> str:
        split, local = game_id.split("/")
        _data, maps = cl._game_mappings(split)
        m = maps[int(local)]
        return f"{m['task_type']}/{m['task_id']}"

    train_trials = {trial(g) for g in train_games}
    eval_trials = {trial(g) for g in item_games | held_games}
    overlap = train_trials & eval_trials
    if overlap:
        problems.append(f"{len(overlap)} evaluation games are training games: {sorted(overlap)[:3]}")

    B = A.budget(by["S_eps0.2"])
    from transformers import AutoTokenizer

    from wf.research.wmformat import Encoder
    from wf.research.wmscore import BACKBONE

    enc = Encoder(AutoTokenizer.from_pretrained(BACKBONE["repo"], revision=BACKBONE["revision"]))
    s1 = A.sample(pool, "S", 1, B)
    tok_s1 = sum(len(enc.encode(A.render(e, "S"))[0]) for e in s1)
    budget = {"B_STEPS": B, "TOKENS_PER_STEP": TOKENS_PER_STEP, "EPOCHS": EPOCHS,
              "OPT_STEPS_S_seed1": math.ceil(EPOCHS * tok_s1 / TOKENS_PER_STEP), "S_seed1_tokens": tok_s1,
              "pools": {k: len(v) for k, v in sorted(by.items())},
              "pool_games": {k: len({e["game_id"] for e in v}) for k, v in sorted(by.items())},
              "heldout_episodes": len(held)}
    for arm in A.ARMS:  # every pool must cover the budget for five seeds
        for seed in (1, 2, 3, 4, 5):
            try:
                A.sample(pool, arm, seed, B)
            except ValueError as e:
                problems.append(str(e))
    (root / "data" / "budget.json").write_text(json.dumps(budget, indent=1))
    w = weights({k: v for k, v in by.items()})
    (root / "data" / "weights.json").write_text(json.dumps({"rule": "per pool and cell (verb|det or undet): weights "
        "moving the cell's failure rate to the pooled P_eps0.2+S_eps0.2 rate, clipped to [0.1, 10]", "weights": w},
        indent=1))

    samples = {arm: A.sample(pool, arm, 1, B) for arm in ("P", "S", "Pp")}
    sup = support(samples, I.read(root / "items", "fail"))
    toks = {arm: sum(len(enc.encode(A.render(e, arm))[0]) for e in tr) for arm, tr in samples.items()}
    for arm in samples:
        sup[arm]["tokens"] = toks[arm]
    (root / "data" / "support.json").write_text(json.dumps(sup, indent=1))

    dr = [doubting_reader(t) for t in I.read(root / "items", "fail")]
    (root / "data" / "doubting_reader.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dr))
    dsum = {}
    for eps in ("eps0.2", "eps0.5"):
        vals = [x["pred"][eps] for x in dr]
        fin = [v for v in vals if v is not None and math.isfinite(v)]
        dsum[eps] = {"n": len(vals), "n_finite": len(fin), "n_inf": sum(v == math.inf for v in vals if v is not None),
                     "n_undefined": sum(v is None for v in vals), "mean_finite": sum(fin) / max(len(fin), 1),
                     "share_positive": sum(v > 0 for v in fin) / max(len(fin), 1),
                     "by_reason": {r: {"n": len(xs), "mean": sum(xs) / len(xs), "share_pos": sum(v > 0 for v in xs) / len(xs)}
                                   for r in sorted({x["reason"] for x in dr})
                                   for xs in [[x["pred"][eps] for x in dr if x["reason"] == r
                                               and x["pred"][eps] is not None and math.isfinite(x["pred"][eps])]] if xs}}
    dsum["q"] = {"zero": sum(x["q"] == 0 for x in dr), "median": sorted(x["q"] for x in dr)[len(dr) // 2],
                 "pi_pos": sum(x["pi_aligned"] > 0 for x in dr),
                 "pi_pos_q_pos": sum(x["pi_aligned"] > 0 and x["q"] > 0 for x in dr)}
    (root / "data" / "doubting_reader_summary.json").write_text(json.dumps(dsum, indent=1))

    gate = {"pass": not problems, "problems": problems, "budget": budget, "items": summary,
            "n_train_games": len(train_games), "n_heldout_games": len(held_games)}
    (root / "gates" / "data_gate.json").write_text(json.dumps(gate, indent=1))
    from wf.research import meta

    meta.write(root / "data" / "run_meta.json", seed=None, models={BACKBONE["repo"]: BACKBONE["revision"]},
               inputs=sorted((root / "traj" / "train").glob("shard_*.jsonl"))
               + sorted((root / "traj" / "valid_unseen").glob("shard_*.jsonl")) + [I.ARCHIVE])
    print(json.dumps({"gate": gate["pass"], "problems": problems, "budget": budget, "dr": dsum}, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
