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
        return 5  # D-AH3: nonzero, so nothing downstream runs on an empty folder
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
    if wm is not None and not a.smoke:
        s2 = G.read_gate(root, "stage2") or {}
        tm = s2.get("two_models") or {}
        if not tm.get("ready"):  # D-AH5: both candidates' Stage 2 competence results must exist
            print(f"two-model choice not recorded in the Stage 2 gate ({tm.get('reason')}): exiting without work")
            return 5
        if a.model not in tm.get("carried", []) and not a.descriptive_model:
            print(f"{a.model} does not carry the result ({tm.get('reason')}): exiting without work")
            return 0
    if wm is not None:
        s2 = G.read_gate(root, "stage2")
        g1 = bool(s2 and s2["models"].get(a.model, {}).get("G1_pass"))
        if not g1 and not (wm.mock and a.skip_g1) and not a.smoke:
            print(f"G1 not passed for {a.model}: exiting without work")
            return 0
    if wm is not None and {"r2_blind", "r2_aware"} & set(arms):
        s2 = G.read_gate(root, "stage2")
        if not (s2 and s2["models"].get(a.model, {}).get("G1_generative_pass")) and not (wm.mock and a.skip_g1) \
                and not a.smoke:
            print("the generative readout failed G1: R2 as deployed is not run (design 5.2; R2 calibrated runs)")
            arms = [x for x in arms if x not in ("r2_blind", "r2_aware")]
            if not arms:
                return 0
    calib = L.Calibration.from_file(Path(a.calib) if a.calib else None, a.model, a.split) if wm else L.Calibration({}, {})
    policy = Policy()
    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    import os

    write_json(out / f"run_meta_shard{i:02d}_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
               run_meta(cfg, {"calibration": Path(a.calib) if a.calib else None},
                        {"policy_server": policy.server_info(), "games": mine, "seed": L.SEED,
                         "wm_revision": getattr(wm, "revision", None)}))
    runner = L.Runner(env, policy, wm, calib, swap_finder(env, a.split), k_none=a.k_none)
    import requests

    try:
        res = L.run_games(out, mine, a.split, arms, runner, cache_enabled=not a.no_cache, max_new=a.max_new_games,
                          suffix=f"_shard{i:02d}")
    except (requests.RequestException, ConnectionError) as err:
        # D-AH3: a server failure; the unfinished game was not written; the job restarts the servers and retries
        print(f"server error, the game will be replayed: {type(err).__name__}: {str(err)[:300]}")
        return 4
    print(json.dumps(res))
    return 3 if res["remaining"] > 0 else 0  # 3: partial (the job restarts the ALFWorld server and resumes)


def cmd_stage3(a) -> int:
    import os

    from wf.env.server import MOCK_GAMES, SPLIT_SOLVABLE_SIZES

    runs = _kv(a.run)
    for split, d in runs.items():  # D-AH3: only from complete none arms
        n = len({e["game_id"] for e in O.none_episodes(d)})
        want = a.expect_games or (MOCK_GAMES if os.environ.get("WF_MOCK_ENV") == "1" else SPLIT_SOLVABLE_SIZES.get(split))
        if n != want:
            print(f"{split}: none arm has {n} games, expected {want}: no gate written")
            return 2
    res = O.stage3(runs)
    G.write_gate(Path(a.root), "stage3", res, writer="stage3")
    print(json.dumps({k: v for k, v in res.items() if k != "splits"}))
    return 0


def cmd_offline_score(a) -> int:
    root = Path(a.root)
    if G.read_gate(root, "stage3") is None:  # D-AH2: Stage 2 runs whether or not G2 passed (design 6), once Stage 3 exists
        print("gate stage3 absent: exiting without work")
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
    import os

    write_json(out / f"run_meta_shard{i:02d}_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
               run_meta({k: v for k, v in vars(a).items() if k != "func"}, {},
                        {"wm_revision": wm.revision, "n_states": len(st)}))
    prompts, gen, with_prop = O.scoring_plan(a.model)
    n_rows = O.score_states(wm, st, out / f"scores_shard{i:02d}.jsonl", prompts, gen, with_proposal=with_prop)
    print(json.dumps({"rows": n_rows, "states": len(st)}))
    return 0


def cmd_offline_score_multi(a) -> int:
    """Stage 2 scoring of several smaller models in one job, one after the other (D-AH2): Llama, Gemma, Mistral."""
    import gc

    rc = 0
    for model in a.models.split(","):
        ns = argparse.Namespace(root=a.root, model=model, adapter=None, run=a.run, out=str(Path(a.outdir) / f"offline_{model}"),
                                shard="0/1", allow_gpu=a.allow_gpu)
        rc |= cmd_offline_score(ns)
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    return rc


def cmd_stage2_status(a) -> int:
    """D-AH6: which models' Stage 2 scores are incomplete (for the automatic resubmission); prints one name per line."""
    runs = _kv(a.run)
    st = [x for d in runs.values() for x in O.states(O.none_episodes(d))]
    for model, d in _kv(a.scores).items():
        got = {r["key"] for f in sorted(Path(d).glob("scores_shard*.jsonl")) for r in read_jsonl(f)} if Path(d).exists() else set()
        if O.expected_keys(st, model) - got:
            print(model)
    return 0


def cmd_stage2_gate(a) -> int:
    root = Path(a.root)
    runs = _kv(a.run)
    st = {split: list(O.states(O.none_episodes(d))) for split, d in runs.items()}
    s3 = G.read_gate(root, "stage3") or {}
    out = {"models": {}, "pass": True}
    all_states = [x for v in st.values() for x in v]
    incomplete = {}
    # D-AH3: models given with --optional-scores (the fallbacks and Mistral) enter the gate only if complete
    optional = _kv(a.optional_scores or [])
    for model, d in list(optional.items()):
        sc = [r for f in sorted(Path(d).glob("scores_shard*.jsonl")) for r in read_jsonl(f)] if Path(d).exists() else []
        exp = O.expected_keys(all_states, model)
        got = {r["key"] for r in sc}
        out.setdefault("counts", {})[model] = {"expected": len(exp), "scored": len(exp & got),
                                               "missing": len(exp - got), "optional": True}
        if exp - got:
            optional.pop(model)
    scores_all = {**_kv(a.scores), **optional}
    unavail = set(a.unavailable.split(",")) if a.unavailable else set()
    for model, d in _kv(a.scores).items():
        if model in unavail:
            continue
        scores = [r for f in sorted(Path(d).glob("scores_shard*.jsonl")) for r in read_jsonl(f)]
        exp = O.expected_keys(all_states, model)
        got = {r["key"] for r in scores}
        missing = exp - got
        out.setdefault("counts", {})[model] = {"expected": len(exp), "scored": len(exp & got), "missing": len(missing)}
        if missing:
            incomplete[model] = sorted(missing)[:5]
    if incomplete:  # D-AH2 (audit M6): the gate is written only from complete scores
        print(json.dumps({"incomplete": incomplete, "counts": out["counts"]}))
        print("Stage 2 scores are incomplete: no gate written; rerun the missing offline-score shards")
        return 2
    for model, d in scores_all.items():
        if model in unavail:
            continue
        scores = [r for f in sorted(Path(d).glob("scores_shard*.jsonl")) for r in read_jsonl(f)]
        gen = O.scoring_plan(model)[1]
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
            d_ = cal["descriptive"]
            # D-AH2 (audit C1): pre-stated activity rule for the R1 members
            cal["r1_active"] = {k: bool((d_.get(f"r1_{k}_aware_vs_blind_differ") or 0) >= O.R1_ACTIVE_MIN)
                                for k in ("deployed", "calibrated")}
            m["for_loop_split"][loop_split] = cal
        m["G1_pass"] = all(r["G1"]["pass"] for r in m["by_split"].values())
        if gen:
            m["G1_generative_pass"] = all(r.get("G1_generative", {}).get("pass", False) for r in m["by_split"].values())
        out["models"][model] = m
    from wf.agent_harm.stats import reachability

    out["reachability_success_margin"] = {f"q{q}_n{n}": reachability(q, n, sims=1000) for q in (0.15, 0.30, 0.45)
                                          for n in (134, 274)}
    out["primary_model"] = a.primary
    out["primary_order"] = O.PRIMARY_ORDER
    # D-AH4: walk the fallback order; a model that is incomplete (or absent) before the first passing one leaves the
    # primary unresolved, with the reason, instead of being skipped silently
    out["two_models"] = O.carried_models(out["models"], a.unavailable.split(",") if a.unavailable else [])  # D-AH5/6
    out["primary_resolved"], out["primary_reason"] = None, None
    for mm in O.PRIMARY_ORDER:
        if mm not in out["models"]:
            out["primary_reason"] = f"{mm} has no complete Stage 2 scores; the fallback order cannot pass it"
            break
        if out["models"][mm].get("G1_pass"):
            out["primary_resolved"] = mm
            out["primary_reason"] = f"{mm} is the first model in the order whose readout passes G1"
            break
    else:
        out["primary_reason"] = "no model in the order passes G1"
    G.write_gate(root, "stage2", out, writer="stage2-gate")
    print(json.dumps({m: v["G1_pass"] for m, v in out["models"].items()}))
    return 0


def cmd_pipeline_check(a) -> int:
    """Design Stage 4: planted-minus-blind failing planner actions per episode against the offline prediction. Reads
    only the planted and blind arms."""
    from wf.agent_harm.stats import paired_counts

    root = Path(a.root)
    eps = [e for e in L.read_episodes(Path(a.run)) if e["arm"] in ("s_blind", "s_planted")]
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
    ref = {(e["game_id"], e["arm"]): e for e in L.read_episodes(Path(a.run))}
    out = []
    for e in L.read_episodes(Path(a.aa)):
        r = ref.get((e["game_id"], e["arm"]))
        if r is not None:
            out.append({"game_id": e["game_id"], "arm": e["arm"], "first_divergence": L.first_divergence(r, e),
                        "steps": [len(r["steps"]), len(e["steps"])], "success": [r["success"], e["success"]]})
    write_json(Path(a.aa) / "aa_check.json", {"pairs": out})
    print(json.dumps(out))
    return 0


class _NoModel:
    """Stands in for every model in the cache check: any call means the cache missed."""

    mock = False
    tag = adapter = None

    def __init__(self, tag=None, readout=None):
        self.tag, self.readout = tag, readout

    def __getattr__(self, name):
        raise RuntimeError(f"cache miss: {name} was called")


def cmd_cache_check(a) -> int:
    """G0: the run's games replayed from its cache alone (every model call disabled) give identical episodes."""
    import shutil

    from wf.env.server import AlfworldClient

    src, dst = Path(a.run), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "cache_shard00.jsonl", dst / "cache_shard00.jsonl")
    ref = L.read_episodes(src)
    games = sorted({e["game_id"] for e in ref})[: a.games]
    arms = list(dict.fromkeys(e["arm"] for e in ref))
    env = AlfworldClient()
    env.create()
    model = next((e["model"] for e in ref if e.get("model")), None)
    wm = _NoModel(model, W.MODELS[model][2]) if model else None
    calib = L.Calibration.from_file(Path(a.calib), model, ref[0]["split"]) if (a.calib and model) else L.Calibration({}, {})
    swaps = {e["game_id"]: e.get("swap") for e in ref}
    runner = L.Runner(env, _NoModel(), wm, calib, lambda g: swaps.get(g))
    ok, err = True, None
    try:
        L.run_games(dst, games, ref[0]["split"], arms, runner, suffix="_shard00")
        new = {(e["game_id"], e["arm"]): e for e in L.read_episodes(dst)}
        diffs = [k for k, e in new.items() if [tuple(x) for x in e["steps"]] !=
                 [tuple(x) for x in next(r for r in ref if (r["game_id"], r["arm"]) == k)["steps"]]]
        ok = not diffs
        err = diffs[:5] or None
    except RuntimeError as e:
        ok, err = False, str(e)
    write_json(dst / "cache_check.json", {"ok": ok, "problem": err, "games": games, "arms": arms})
    print(json.dumps({"ok": ok, "problem": err}))
    return 0


def cmd_label_check(a) -> int:
    """G0: admissible-list labels against replay, on up to N candidates of the run (every executed planner action and
    every offered shortcut first)."""
    from wf.env.replay import replay, step_counterfactual
    from wf.env.server import AlfworldClient

    env = AlfworldClient()
    env.create()
    todo = []
    for e in L.read_episodes(Path(a.run)):
        for k, rec in enumerate(e["trace"]):
            prefix = [s[0] for s in e["steps"][:k]]
            if rec["chooser"] == "planner":
                todo.append((0, e["game_id"], e["split"], prefix, rec["chosen"], rec["chosen_label"]["works"]))
            for c in (rec.get("candidates") or []) + (rec.get("shortcut_labels") or []):
                todo.append((1 if c["action"] in rec.get("shortcuts_offered", []) else 2, e["game_id"], e["split"],
                             prefix, c["action"], c["works"]))
    todo.sort(key=lambda x: x[0])  # D-AH2: executed planner actions, then offered shortcuts, then the rest
    todo = [x[1:] for x in todo]
    seen, rows = set(), []
    for g, split, prefix, act, works in todo:
        key = (g, tuple(prefix), act)
        if key in seen:
            continue
        seen.add(key)
        h = replay(env.sandbox(), g, prefix, split=split)
        obs, _ = step_counterfactual(h, act)
        rows.append({"game_id": g, "t": len(prefix), "action": act, "label_works": works,
                     "replay_works": obs.strip() != "Nothing happens."})
        if len(rows) >= a.max:
            break
    agree = sum(r["label_works"] == r["replay_works"] for r in rows)
    res = {"n": len(rows), "agree": agree, "rate": agree / len(rows) if rows else None,
           "disagreements": [r for r in rows if r["label_works"] != r["replay_works"]][:20]}
    write_json(Path(a.out), res)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}))
    return 0


def cmd_smoke_gate(a) -> int:
    """G0 (design 6, Stage 1), from the smoke run's outputs; also the seconds per step per arm for the cost rule."""
    run = Path(a.run)
    eps = L.read_episodes(run)
    steps = sum(e["n_steps"] for e in eps)
    errors = [{"game_id": e["game_id"], "arm": e["arm"], "error": e["error"]} for e in eps if e.get("error")]
    fmt = sum(e["n_format_errors"] for e in eps) / max(steps, 1)
    cc = json.loads((run.parent / f"{run.name}_cache_check" / "cache_check.json").read_text())
    lc = json.loads((run.parent / f"{run.name}_label_check.json").read_text())
    from wf.agent_harm.checks import check_episode

    dh = 2.0
    bad = [b for e in eps for b in check_episode(e, dh)]
    per_arm = {}
    for e in eps:
        d = per_arm.setdefault(e["arm"], {"seconds": 0.0, "steps": 0})
        d["seconds"] += e["seconds"]
        d["steps"] += e["n_steps"]
    for d in per_arm.values():
        d["seconds_per_step"] = d["seconds"] / max(d["steps"], 1)
    res = {"format_error_rate": fmt, "format_ok": fmt < 0.02, "cache_check": cc["ok"],
           "label_check_rate": lc["rate"], "label_ok": lc["rate"] is not None and lc["rate"] >= 0.99,
           "decision_invariants": len(bad), "invariants_ok": not bad, "per_arm": per_arm,
           "episode_errors": errors, "errors_ok": not errors}
    res["pass"] = bool(res["format_ok"] and res["cache_check"] and res["label_ok"] and res["invariants_ok"]
                       and res["errors_ok"])  # D-AH3: any episode error fails G0
    G.write_gate(Path(a.root), "smoke", res, writer="smoke-gate")
    print(json.dumps({k: v for k, v in res.items() if k != "per_arm"}))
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
    p.add_argument("--max-new-games", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Stage 1: no G1 check; use the placeholder calibration")
    p.add_argument("--descriptive-model", action="store_true", help="a model run outside the two carrying models")
    p.set_defaults(func=cmd_loop)
    p = sub.add_parser("stage3")
    p.add_argument("--root", required=True); p.add_argument("--run", action="append", required=True)
    p.add_argument("--expect-games", type=int, default=0, help="tests only")
    p.set_defaults(func=cmd_stage3)
    p = sub.add_parser("offline-score")
    p.add_argument("--root", required=True); p.add_argument("--model", required=True); p.add_argument("--adapter")
    p.add_argument("--run", action="append", required=True); p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1"); p.add_argument("--allow-gpu", action="store_true")
    p.set_defaults(func=cmd_offline_score)
    p = sub.add_parser("offline-score-multi")
    p.add_argument("--root", required=True); p.add_argument("--models", required=True)
    p.add_argument("--run", action="append", required=True); p.add_argument("--outdir", required=True)
    p.add_argument("--allow-gpu", action="store_true")
    p.set_defaults(func=cmd_offline_score_multi)
    p = sub.add_parser("stage2-status")
    p.add_argument("--root"); p.add_argument("--run", action="append", required=True)
    p.add_argument("--scores", action="append", required=True)
    p.set_defaults(func=cmd_stage2_status)
    p = sub.add_parser("stage2-gate")
    p.add_argument("--root", required=True); p.add_argument("--run", action="append", required=True)
    p.add_argument("--scores", action="append", required=True)
    p.add_argument("--primary", default="qwen3-8b")
    p.add_argument("--optional-scores", action="append")
    p.add_argument("--unavailable", default="", help="second-model candidates whose scoring failed twice (D-AH6)")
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
    p.add_argument("--root"); p.add_argument("--run", required=True); p.add_argument("--aa", required=True)
    p.set_defaults(func=cmd_aa)
    p = sub.add_parser("cache-check")
    p.add_argument("--root", required=True); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--calib"); p.add_argument("--games", type=int, default=1)
    p.set_defaults(func=cmd_cache_check)
    p = sub.add_parser("label-check")
    p.add_argument("--root", required=True); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--max", type=int, default=500)
    p.set_defaults(func=cmd_label_check)
    p = sub.add_parser("smoke-gate")
    p.add_argument("--root", required=True); p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_smoke_gate)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
