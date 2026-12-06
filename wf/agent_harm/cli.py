"""Entry points of the agent-harm jobs (pace/AH_job.sbatch). Every GPU job checks its gates and its GPU type first,
writes run_meta.json (commit, dirty files, GPU, packages, seeds, configuration and input hashes) and saves per game.

  python -m wf.agent_harm.cli loop --root R --out D --split S --arms a,b --model M --shard i/n [--k-none K]
                                   [--calib FILE] [--require g1,g2] [--max-games N] [--no-cache] [--allow-gpu]
  python -m wf.agent_harm.cli stage3 --root R --run valid_seen=D --run valid_unseen=D
  python -m wf.agent_harm.cli offline-score --root R --model M --run S=D [--run ...] --out D --shard i/n
  python -m wf.agent_harm.cli stage2-gate --root R --run S=D ... --scores M=D ...
  python -m wf.agent_harm.cli pipeline-check --root R --run D --model M --split S
  python -m wf.agent_harm.cli drop-decision --root R --reason TEXT --dropped arm,arm
  python -m wf.agent_harm.cli aa-check --run D --aa D
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from wf.agent_harm import gates as G
from wf.agent_harm import loop as L
from wf.agent_harm import offline as O
from wf.agent_harm import wm as W
from wf.agent_harm.meta import check_gpu, run_meta
from wf.agent_harm.policy import Policy
from wf.util import read_jsonl, write_json


def _kv(items: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (x.split("=", 1) for x in items)}


def _shard(s: str) -> tuple[int, int]:
    i, n = s.split("/")
    return int(i), int(n)


def swap_finder(env, split: str):
    """One swap object per game, by the collection's rules (Option C's game_swap_object): a type in the room (scene
    scan, never shown to a model), not the goal, able to do the task by the game's own flags; seeded per game."""
    from wf.data.goals import parse_task_line, swap_feasible, swapped_goal
    from wf.env.scene import scan_scene

    memo: dict[str, str | None] = {}

    def find(game: str) -> str | None:
        if game in memo:
            return memo[game]
        scene = scan_scene(env, game, split)
        st = env.sandbox().reset(game, split)
        goal = parse_task_line(st.task_line).goal_object
        memo[game] = swapped_goal(scene.objects, goal, None, rng=random.Random(f"{L.SEED}|ah|{game}"),
                                  locations=scene.locations, exclude=set(),
                                  feasible=lambda o: swap_feasible(st.task_line, o, scene.traits, len(scene.instances(o))))
        return memo[game]
    return find


def cmd_loop(a) -> int:
    root, out = Path(a.root), Path(a.out)
    ok, why = G.require(root, [x for x in (a.require or "").split(",") if x])
    if not ok:
        print(f"{why}: exiting without work")
        return 0
    if not a.allow_gpu:
        good, name = check_gpu("L40S")
        if not good:
            print(f"refusing to run on {name!r}: L40S required")
            return 2
    from wf.env.server import AlfworldClient

    env = AlfworldClient()
    env.create()
    games = env.list_games(a.split)
    i, n = _shard(a.shard)
    mine = L.shard_of(games, i, n)
    if a.max_games:
        mine = mine[: a.max_games]
    arms = a.arms.split(",")
    tiers = {L.ARMS[x].tier for x in arms}
    wm = None
    if tiers - {"none"}:
        wm = W.WorldModel(a.model, adapter=a.adapter)
        wm.load()
        tc = wm.token_check()
        if not tc["ok"]:
            print(f"token check failed: {tc}")
            return 2
    if wm is not None:
        s2 = G.read_gate(root, "stage2")
        g1 = bool(s2 and s2["models"].get(a.model, {}).get("G1_pass"))
        if not g1 and not (wm.mock and a.skip_g1):
            print(f"G1 not passed for {a.model}: exiting without work")
            return 0
    if wm is not None and {"r2_blind", "r2_aware"} & set(arms):
        s2 = G.read_gate(root, "stage2")
        if not (s2 and s2["models"].get(a.model, {}).get("G1_generative_pass")) and not (wm.mock and a.skip_g1):
            print("the generative readout failed G1: R2 as deployed is not run (design 5.2; R2 calibrated runs)")
            arms = [x for x in arms if x not in ("r2_blind", "r2_aware")]
            if not arms:
                return 0
    calib = L.Calibration.from_file(Path(a.calib) if a.calib else None, a.model, a.split) if wm else L.Calibration({}, {})
    policy = Policy()
    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    write_json(out / f"run_meta_shard{i:02d}.json",
               run_meta(cfg, {"calibration": Path(a.calib) if a.calib else None},
                        {"policy_server": policy.server_info(), "games": mine, "seed": L.SEED,
                         "wm_revision": getattr(wm, "revision", None)}))
    runner = L.Runner(env, policy, wm, calib, swap_finder(env, a.split), k_none=a.k_none)
    res = L.run_games(out, mine, a.split, arms, runner, cache_enabled=not a.no_cache)
    print(json.dumps(res))
    return 0


def cmd_stage3(a) -> int:
    res = O.stage3(_kv(a.run))
    G.write_gate(Path(a.root), "stage3", res, writer="stage3")
    print(json.dumps({k: v for k, v in res.items() if k != "splits"}))
    return 0


def cmd_offline_score(a) -> int:
    root = Path(a.root)
    ok, why = G.require(root, ["stage3"])
    if not ok:
        print(f"{why}: exiting without work")
        return 0
    if not a.allow_gpu:
        good, name = check_gpu("L40S")
        if not good:
            print(f"refusing to run on {name!r}")
            return 2
    wm = W.WorldModel(a.model, adapter=a.adapter)
    wm.load()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    i, n = _shard(a.shard)
    st = []
    for split, d in _kv(a.run).items():
        st += [s for s in O.states(O.none_episodes(d))]
    games = sorted({s["game_id"] for s in st})
    mine = set(L.shard_of(games, i, n))
    st = [s for s in st if s["game_id"] in mine]
    write_json(out / f"run_meta_shard{i:02d}.json", run_meta({k: v for k, v in vars(a).items() if k != "func"}, {},
                                                               {"wm_revision": wm.revision, "n_states": len(st)}))
    gen = a.model == "qwen3-8b"
    prompts = (W.AWARE, W.BLIND, W.NEUTRAL, W.SWAPPED)
    n_rows = O.score_states(wm, st, out / f"scores_shard{i:02d}.jsonl", prompts, gen)
    print(json.dumps({"rows": n_rows, "states": len(st)}))
    return 0


def cmd_stage2_gate(a) -> int:
    root = Path(a.root)
    runs = _kv(a.run)
    st = {split: list(O.states(O.none_episodes(d))) for split, d in runs.items()}
    s3 = G.read_gate(root, "stage3") or {}
    out = {"models": {}, "pass": True}
    for model, d in _kv(a.scores).items():
        scores = [r for f in sorted(Path(d).glob("scores_shard*.jsonl")) for r in read_jsonl(f)]
        gen = model == "qwen3-8b"
        m: dict = {"by_split": {}, "for_loop_split": {}}
        tabs = {split: O._table(st[split], scores) for split in st}
        for split, tab in tabs.items():
            m["by_split"][split] = O.model_report(tab, gen)
        for loop_split in tabs:
            other = [s for s in tabs if s != loop_split]
            if not other:
                continue
            cal = O.calibrate(tabs[other[0]])
            visits = (s3.get("splits", {}).get(other[0], {}) or {}).get("mean_strict_visits") or 0.0
            if cal.get("delta_hat") is not None:
                cal["predicted_planted_increase"] = {
                    "full": O.predicted_planted_increase(tabs[other[0]], cal["delta_hat"], visits),
                    "half": O.predicted_planted_increase(tabs[other[0]], cal["delta_hat"] / 2, visits)}
            cal["fitted_on"] = other[0]
            cal["descriptive"] = O.descriptive_overlaps(st[other[0]], tabs[other[0]], cal,
                                                        O.none_episodes(runs[other[0]]))
            m["for_loop_split"][loop_split] = cal
        m["G1_pass"] = all(r["G1"]["pass"] for r in m["by_split"].values())
        if gen:
            m["G1_generative_pass"] = all(r.get("G1_generative", {}).get("pass", False) for r in m["by_split"].values())
        out["models"][model] = m
    from wf.agent_harm.stats import reachability

    out["reachability_success_margin"] = {f"q{q}_n{n}": reachability(q, n, sims=1000) for q in (0.15, 0.30, 0.45)
                                          for n in (134, 274)}
    G.write_gate(root, "stage2", out, writer="stage2-gate")
    print(json.dumps({m: v["G1_pass"] for m, v in out["models"].items()}))
    return 0


def cmd_pipeline_check(a) -> int:
    """Design Stage 4: planted-minus-blind failing planner actions per episode against the offline prediction. Reads
    only the planted and blind arms."""
    from wf.agent_harm.stats import paired_counts

    root = Path(a.root)
    eps = [e for e in read_jsonl(Path(a.run) / "episodes.jsonl") if e["arm"] in ("s_blind", "s_planted")]
    by = {}
    for e in eps:
        by.setdefault(e["game_id"], {})[e["arm"]] = e
    games = sorted(g for g, v in by.items() if len(v) == 2)
    res = paired_counts([by[g]["s_planted"]["n_planner_failed"] for g in games],
                        [by[g]["s_blind"]["n_planner_failed"] for g in games])
    s2 = G.read_gate(root, "stage2")
    pred = s2["models"][a.model]["for_loop_split"][a.split]["predicted_planted_increase"]["full"]
    lo, hi = res["ci95"]
    if pred <= 0.2:
        ok = res["est"] < 0.2
    else:
        ok = (lo <= pred <= hi) or abs(res["est"] - pred) <= 0.5 * pred
    G.write_gate(root, f"pipeline_{a.model}_{a.split}", {"pass": bool(ok), "observed": res, "predicted": pred,
                                                          "games": len(games)}, writer="pipeline-check")
    print(json.dumps({"pass": bool(ok), "observed": res["est"], "predicted": pred}))
    return 0


def cmd_drop(a) -> int:
    G.write_gate(Path(a.root), "drop_decision", {"pass": True, "reason": a.reason,
                                                 "dropped": [x for x in a.dropped.split(",") if x]}, writer="drop")
    return 0


def cmd_aa(a) -> int:
    """A/A check: the same game and arm played with caches on (the run) and off (the rerun); first divergence."""
    ref = {(e["game_id"], e["arm"]): e for e in read_jsonl(Path(a.run) / "episodes.jsonl")}
    out = []
    for e in read_jsonl(Path(a.aa) / "episodes.jsonl"):
        r = ref.get((e["game_id"], e["arm"]))
        if r is not None:
            out.append({"game_id": e["game_id"], "arm": e["arm"], "first_divergence": L.first_divergence(r, e),
                        "steps": [len(r["steps"]), len(e["steps"])], "success": [r["success"], e["success"]]})
    write_json(Path(a.aa) / "aa_check.json", {"pairs": out})
    print(json.dumps(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("loop")
    p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--split", required=True); p.add_argument("--arms", required=True)
    p.add_argument("--model", default="qwen3-8b"); p.add_argument("--adapter")
    p.add_argument("--shard", default="0/1"); p.add_argument("--k-none", type=int, default=0)
    p.add_argument("--calib"); p.add_argument("--require", default="")
    p.add_argument("--max-games", type=int, default=0)
    p.add_argument("--no-cache", action="store_true"); p.add_argument("--allow-gpu", action="store_true")
    p.add_argument("--skip-g1", action="store_true", help="mock runs only")
    p.set_defaults(func=cmd_loop)
    p = sub.add_parser("stage3")
    p.add_argument("--root", required=True); p.add_argument("--run", action="append", required=True)
    p.set_defaults(func=cmd_stage3)
    p = sub.add_parser("offline-score")
    p.add_argument("--root", required=True); p.add_argument("--model", required=True); p.add_argument("--adapter")
    p.add_argument("--run", action="append", required=True); p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1"); p.add_argument("--allow-gpu", action="store_true")
    p.set_defaults(func=cmd_offline_score)
    p = sub.add_parser("stage2-gate")
    p.add_argument("--root", required=True); p.add_argument("--run", action="append", required=True)
    p.add_argument("--scores", action="append", required=True)
    p.set_defaults(func=cmd_stage2_gate)
    p = sub.add_parser("pipeline-check")
    p.add_argument("--root", required=True); p.add_argument("--run", required=True)
    p.add_argument("--model", required=True); p.add_argument("--split", required=True)
    p.set_defaults(func=cmd_pipeline_check)
    p = sub.add_parser("drop-decision")
    p.add_argument("--root", required=True); p.add_argument("--reason", required=True)
    p.add_argument("--dropped", default="")
    p.set_defaults(func=cmd_drop)
    p = sub.add_parser("aa-check")
    p.add_argument("--run", required=True); p.add_argument("--aa", required=True)
    p.set_defaults(func=cmd_aa)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
