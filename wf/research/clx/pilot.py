"""CLX proposer-only pilot (CLX_PILOT_SPEC.md): goal selection, episode loop for the two goal-free arms, records.

Arms, per (goal, seed), at the largest budget rung (3.0 x plan + 6, capped at T_MAX):
  no_verifier  execute rank 1 of the 8-sample list;
  list_oracle  execute the first environment-feasible candidate of the 8-sample list capped at 5, else rank 1.
Proposals are cached per (episode, canonical history) and persisted, so identical histories share lists across arms
and restarts. No task line is varied and no verifier or world-model score is computed. Regret r = 1 + c(s_a) - c(s)
is computed offline (pilot_analysis.py) from the logged inventories.

  python -m wf.research.clx.pilot select --out goals.json
  python -m wf.research.clx.pilot run --model gemma4-31b-it --out DIR [--shard i/n] [--stop-epoch T] [--mock]
  python -m wf.research.clx.pilot done --model M --out DIR      (exit 0 iff every planned episode is recorded)
  python -m wf.research.clx.pilot fetch --model M --cache DIR --out JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from wf.research.clx import ctg
from wf.research.clx import episode as E
from wf.research.clx import proposer as P
from wf.textcraft import world as W
from wf.textcraft.build import EXCLUDED_GOALS

T_MAX = 90                     # hard per-episode cap; a goal is eligible only if 3.0 * plan + 6 <= T_MAX
RUNGS = (1.5, 2.0, 2.5, 3.0)
N_PLAN4, SEEDS_PLAN4, SEEDS_LONG = 27, 5, 4
FEWSHOT_GOALS = ("acacia sign", "birch sign", "fire charge", "gold ingot", "granite", "light gray dye")
ARMS = ("no_verifier", "list_oracle")
POOL_FILE = Path(__file__).resolve().parent / "data" / "clx_v4_pool_goals.json"


def v4_pool() -> frozenset[str]:
    return frozenset(json.loads(POOL_FILE.read_text())["goals"])


def budget(plan: int) -> int:
    return int(RUNGS[-1] * plan + 6)


@lru_cache(maxsize=1)
def select_goals() -> dict:
    """Frozen selection rule; uses only the recipe database (no model output of any kind)."""
    rows, pool = [], v4_pool()
    for iid, depth in W.goal_pool():
        name = W.name_of(iid)
        if depth < 2 or name in EXCLUDED_GOALS or name in FEWSHOT_GOALS or iid in pool:
            continue
        rows.append({"iid": iid, "name": name, "depth": depth, "plan": ctg.ilp_cost_to_go(iid, {})})
    plan4 = sorted((r for r in rows if r["plan"] == 4),
                   key=lambda r: hashlib.sha256(f"CLXpilot|{r['iid']}".encode()).hexdigest())
    long_all = [r for r in rows if r["plan"] is not None and r["plan"] >= 15]
    long_ok = [r for r in long_all if budget(r["plan"]) <= T_MAX]
    return {"n_depth_ge2_outside_v4_pool": len(rows), "v4_pool_sha256": hashlib.sha256(POOL_FILE.read_bytes()).hexdigest(), "n_plan4": len(plan4), "plan4": plan4[:N_PLAN4],
            "long": sorted(long_ok, key=lambda r: (r["plan"], r["iid"])),
            "long_excluded_by_cap": [r for r in long_all if budget(r["plan"]) > T_MAX],
            "none_plan": [r["iid"] for r in rows if r["plan"] is None]}


def plan_episodes() -> list[dict]:
    sel = select_goals()
    eps = []
    for stratum, goals, ns in (("plan4", sel["plan4"], SEEDS_PLAN4), ("long", sel["long"], SEEDS_LONG)):
        for g in goals:
            for k in range(ns):
                eps.append({"goal": g["iid"], "plan": g["plan"], "stratum": stratum, "k": k,
                            "seed": E.episode_seed(g["iid"], k)})
    return eps


def _atomic_write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True) + "\n")
    os.replace(tmp, path)


class StateCache:
    """Proposals per canonical history, appended to a JSONL file per (goal, seed) and reloaded on restart."""

    def __init__(self, path: Path):
        self.path = path
        self.d: dict[str, dict] = {}
        if path.exists():
            for ln in path.read_text().splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    self.d[rec["hkey"]] = rec

    def get(self, hkey: str):
        return self.d.get(hkey)

    def put(self, rec: dict) -> None:
        self.d[rec["hkey"]] = rec
        with self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def run_arm(prop: P.Proposer, ep: dict, arm: str, cache: StateCache) -> dict:
    lines = E.episode_lines(ep["goal"], ep["seed"])
    game = E.Episode(ep["goal"], lines)
    steps, status = [], "budget"
    t0 = time.time()
    for _t in range(budget(ep["plan"])):
        hkey = hashlib.sha256(P.history_key(game.history).encode()).hexdigest()
        rec = cache.get(hkey)
        cached = rec is not None
        if rec is None:
            hint = None
            if prop.mock:  # mock proposer only: actions drawn from the shown recipes and the tree's base items
                hint = [c for c in (P.G.canonical(x) for x in lines) if c]
                hint += [f"get 9 {W.name_of(b)}" for b in ctg._bases(ep["goal"])] + ["inventory"]
            s = prop.sample(game.observation_text(), ep["seed"], game.history, hint)
            cands = sorted(set(s["list12"]))
            rec = {"hkey": hkey, "t": len(game.history), "inv": game.inventory(), **s,
                   "labels": {c: game.label(c) for c in cands}}
            cache.put(rec)
        l8 = rec["list8"]
        if not l8:
            status = "empty_list"
            steps.append({"hkey": hkey, "cached": cached, "action": None})
            break
        if arm == "no_verifier":
            act = l8[0]
        else:
            act = next((c for c in l8[:P.CAP] if rec["labels"][c]["feasible"]), l8[0])
        reply = game.step(act)
        assert reply == rec["labels"][act]["reply"], (reply, rec["labels"][act])
        steps.append({"hkey": hkey, "cached": cached, "action": act, "reply": reply,
                      "rank": l8.index(act), "feasible": rec["labels"][act]["feasible"]})
        if game.done:
            status = "success"
            break
    return {**ep, "arm": arm, "model": prop.tag, "status": status, "n_steps": len(game.history),
            "budget": budget(ep["plan"]), "lines_sha256": E.lines_sha(lines), "steps": steps,
            "wall_s": round(time.time() - t0, 2)}


def ep_name(ep: dict, arm: str) -> str:
    return f"{ep['goal'].split(':')[1]}__{ep['k']}__{arm}.json"


def run(a) -> int:
    out = Path(a.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    (out / "states").mkdir(parents=True, exist_ok=True)
    eps = plan_episodes()
    i, n = map(int, a.shard.split("/"))
    mine = [e for j, e in enumerate(eps) if j % n == i]
    todo = [e for e in mine if not all((out / "episodes" / ep_name(e, arm)).exists() for arm in ARMS)]
    print(f"{a.model}: {len(mine)} episodes in shard {a.shard}, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    prop = P.Proposer(a.model, mock=a.mock)
    t = time.time()
    prop.load()
    if not a.mock:
        import torch
        torch.cuda.reset_peak_memory_stats()
    info = {"model": a.model, "spec": prop.spec.record(), "load_s": round(time.time() - t, 1), **prop.info,
            "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "local"), "system_prompt": P.SYSTEM}
    _atomic_write(out / f"run_info_{info['job']}.json", info)
    print("MODEL LOADED", json.dumps({k: info[k] for k in info if k not in ("spec", "system_prompt")}), flush=True)
    longest = 0.0
    for idx, ep in enumerate(todo):
        if a.stop_epoch and time.time() + max(longest, 300.0) > a.stop_epoch:
            print(f"stopping before {ep['goal']} k={ep['k']}: time limit", flush=True)
            return 3
        t1 = time.time()
        cache = StateCache(out / "states" / f"{ep['goal'].split(':')[1]}__{ep['k']}.jsonl")
        for arm in ARMS:
            p = out / "episodes" / ep_name(ep, arm)
            if p.exists():
                continue
            rec = run_arm(prop, ep, arm, cache)
            if not a.mock:
                import torch
                rec["peak_mem_mib"] = torch.cuda.max_memory_allocated() // 2**20
            _atomic_write(p, rec)
        longest = max(longest, time.time() - t1)
        if idx == 0:
            st = list(cache.d.values())
            n_s = sum(len(s["parsed"]) for s in st)
            smoke = {"model": a.model, "states": len(st), "samples": n_s,
                     "unparsed": sum(x is None for s in st for x in s["parsed"]),
                     "s_per_state": round(sum(s["wall_s"] for s in st) / max(1, len(st)), 2),
                     "example_raw": st[0]["raw"][:3] if st else []}
            _atomic_write(out / f"smoke_{info['job']}.json", smoke)
            print("SMOKE", json.dumps(smoke), flush=True)
    return 0


def done(a) -> int:
    out = Path(a.out)
    missing = [ep_name(e, arm) for e in plan_episodes() for arm in ARMS if not (out / "episodes" / ep_name(e, arm)).exists()]
    print(f"{a.model}: {len(missing)} episode records missing", flush=True)
    return 0 if not missing else 1


def fetch(a) -> int:
    from wf.research.natcons import weights
    spec = P.PROPOSERS[a.model]
    rec = weights.fetch(spec.hf_id, spec.revision, a.cache)
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"{a.model}: {rec['verify']['n_files']} files verified", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.clx.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    for name in ("run", "done", "fetch"):
        q = sub.add_parser(name)
        q.add_argument("--model", required=True, choices=list(P.ORDER))
        q.add_argument("--out", required=True)
        if name == "run":
            q.add_argument("--shard", default="0/1")
            q.add_argument("--stop-epoch", type=float, default=0.0)
            q.add_argument("--mock", action="store_true")
        if name == "fetch":
            q.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        sel = select_goals()
        eps = plan_episodes()
        res = {**sel, "n_episodes": len(eps), "n_episode_arms": 2 * len(eps), "t_max": T_MAX,
               "episodes": [(e["goal"], e["k"], e["seed"]) for e in eps]}
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}))
        return 0
    return {"run": run, "done": done, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
