"""IL3: one iterated-learning run, and a resumable pool over a plan (notes/research/IL3_design.md, sections 4 and 8).

    python -m wf.research.il3.run --plan plan.jsonl --out DIR --workers 24 [--stop-at EPOCH] [--max-mb 1200]

Round k: the collector pi_k plans on a world model, N episodes are played in the real house, and a model q_k is trained
on them (plus the arm's extra goal-free episodes). In the FEEDBACK loop pi_k plans on q_{k-1}; with the FROZEN POLICY it
plans on the start model in every round (fresh episodes every round); with the FROZEN DATA every round trains on round
0's episodes again and only the training seed changes. Episodes are never stored: they are regenerated from
(seed, round); their hash is recorded.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

LOOPS = ("feedback", "frozen_policy", "frozen_data")


@dataclass(frozen=True)
class Cfg:
    arm: str = "hub"                 # label of the arm (what differs from the hub), used for grouping only
    collector: str = "same"          # same | informed | anti (privileged share 0.5) | privileged (share 1)
    loop: str = "feedback"
    seed: int = 0
    share: float = 0.25              # share of the round's pooled episodes that is extra goal-free data
    extra: str = "rehearsal"         # rehearsal (re-drawn from the pretraining set) | play (new uniform-random play)
    eps: float = 0.2                 # exploration inside the collector
    init: str = "retrain"            # retrain (every round starts from the start model) | continue (from round k-1)
    keep: str = "fresh"              # fresh | all (data of every round so far)
    start: str = "pretrained"        # pretrained | optimistic | pessimistic (see start_model)
    config: str = "ref"
    N: int = 20000
    steps: int = 1000
    lr: float = 1e-3
    rounds: int = 8
    n_pre: int = 80000
    steps_pre: int = 4000
    lr_pre: float = 3e-4             # W6's stage-1 rate

    def key(self) -> str:
        d = json.dumps(asdict(self), sort_keys=True)
        return f"{self.arm}__{self.collector}__{self.loop}__s{self.seed}__{hashlib.sha256(d.encode()).hexdigest()[:8]}"


COLL = {"same": (0.0, "informed"), "informed": (0.5, "informed"), "anti": (0.5, "anti"),
        "privileged": (1.0, "informed"), "privileged_anti": (1.0, "anti")}
_P = None


def probes():
    global _P
    if _P is None:
        from wf.research.il3 import measure as M
        _P = M.Probes()
    return _P


def sha(ep: dict) -> str:
    h = hashlib.sha256()
    for k in ("task", "act", "obs"):
        h.update(np.asarray(ep[k], np.int8).tobytes())
    return h.hexdigest()[:16]


def pretraining_episodes(cfg: Cfg) -> dict:
    from wf.research.il3 import world as V
    return V.collect(V.Policy("tester"), cfg.n_pre, [cfg.seed, 9001])


def pretrained(cfg: Cfg, root: Path):
    """The goal-free start of this seed and size, trained once and shared by every arm."""
    import torch

    from wf.research.il3 import learner as L
    name = f"pre_{cfg.config}_n{cfg.n_pre}_s{cfg.steps_pre}_lr{cfg.lr_pre:g}_seed{cfg.seed}.pt"
    path = root / "pretrained" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        m = L.new_model(cfg.config, 1000 + cfg.seed)
        info = L.train(m, L.encode(pretraining_episodes(cfg)), cfg.steps_pre, cfg.lr_pre, [cfg.seed, 9001])
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"state": L.to_half(m), "info": info}, tmp)
        os.replace(tmp, path)
    return L.from_state(cfg.config, torch.load(path, map_location="cpu")["state"])


def start_model(cfg: Cfg, root: Path):
    """pretrained: as is. optimistic / pessimistic: a planted error, put into the weights by one more training stage on
    N episodes of a fully privileged collector that takes the goal object only where the take works (optimistic) or
    only where it fails (pessimistic), with no goal-free data."""
    from wf.research.il3 import learner as L
    from wf.research.il3 import world as V
    m = pretrained(cfg, root)
    if cfg.start == "pretrained":
        return m
    lam, priv = COLL["privileged" if cfg.start == "optimistic" else "privileged_anti"]
    ep = V.collect(V.Policy("planner", None, 0.2, lam, priv), cfg.N, [cfg.seed, 9002])
    L.train(m, L.encode(ep), cfg.steps, cfg.lr, [cfg.seed, 9002])
    return m


def copy_model(cfg, m):
    from wf.research.il3 import learner as L
    c = L.new_model(cfg.config, 0)
    c.load_state_dict(m.state_dict())
    return c


def run(cfg: Cfg, root: Path, save_model: bool = False, light: bool = False) -> dict:
    """`light`: the start model is trained and scored, then stop (used for the pretraining calibration)."""
    import torch

    from wf.research.il3 import learner as L
    from wf.research.il3 import measure as M
    from wf.research.il3 import world as V
    torch.set_num_threads(1)
    t_all = time.time()
    P = probes()
    start = start_model(cfg, root)
    q0 = L.Neural(start)
    lam, priv = COLL[cfg.collector]
    pre = pretraining_episodes(cfg) if (cfg.share > 0 and cfg.extra == "rehearsal") else None
    n_x = int(round(cfg.N * cfg.share / (1 - cfg.share)))
    p0 = q0.takes(P.trie, P.node, P.q)
    tester = [(cfg.n_pre, V.Policy("tester"), None)]
    r0 = V.exact(P.trie, P.node, P.q, tester)
    res = {"config": asdict(cfg), "key": cfg.key(), "probe_sha": P.sha,
           "start": {**M.probe_measures(P, p0, r0), **M.deploy_measures(q0)}, "rounds": []}
    items = {"start_p": p0.astype(np.float32)}
    if light:
        res["seconds"] = round(time.time() - t_all, 1)
        return res, items, None
    prev, models = start, []
    hist: list = []                                        # sources of the training set: (episodes, policy)
    pooled: list = []                                      # their encoded episodes
    for k in range(cfg.rounds):
        tm = {}
        t0 = time.time()
        drive = q0 if (cfg.loop != "feedback" or k == 0) else L.Neural(prev)
        pol = V.Policy("planner", drive, cfg.eps, lam, priv)
        kd = 0 if cfg.loop == "frozen_data" else k         # whose episodes round k trains on
        ep = V.collect(pol, cfg.N, [cfg.seed, 100 + kd])
        src, enc = [(cfg.N, pol)], [L.encode(ep)]
        if n_x:
            if cfg.extra == "rehearsal":
                ix = np.random.default_rng([cfg.seed, 200 + kd]).choice(cfg.n_pre, n_x, replace=False)
                enc.append(L.encode({f: pre[f][ix] for f in ("task", "act", "obs")}))
                src.append((n_x, V.Policy("tester")))
            else:
                enc.append(L.encode(V.collect(V.Policy("uniform"), n_x, [cfg.seed, 300 + kd])))
                src.append((n_x, V.Policy("uniform")))
        if cfg.keep == "all" and cfg.loop != "frozen_data":
            hist, pooled = hist + src, pooled + enc
        else:
            hist, pooled = src, enc
        tm["collect"] = time.time() - t0
        t0 = time.time()
        model = copy_model(cfg, prev if cfg.init == "continue" else start)
        info = L.train(model, torch.cat(pooled), cfg.steps, cfg.lr, [cfg.seed, 400 + k])
        tm["train"] = time.time() - t0
        t0 = time.time()
        q = L.Neural(model)
        rec = {"round": k, "data_sha": sha(ep), **info, **{"col_" + a: b for a, b in M.behaviour(ep).items()}}

        def refs(trie, node, qq):
            cs = [(n, s, V.ExactLearner._phat(trie, s.predictor) if s.needs_predictor() else None) for n, s in hist]
            return V.exact(trie, node, qq, cs)
        P.trie.__dict__.pop("_memo", None)
        ref = refs(P.trie, P.node, P.q)
        p = q.takes(P.trie, P.node, P.q)
        rec.update(M.probe_measures(P, p, ref))
        # fresh episodes of the same collector that no round trains on
        on = M.OnPolicy(V.collect(pol, 1500, [cfg.seed, 500 + k]))
        ron = refs(on.trie, on.node, on.q)
        rec.update(on.measures(q.takes(on.trie, on.node, on.q), ron))
        rec.update(M.deploy_measures(q))
        if not np.isfinite(p).all():
            raise RuntimeError("non-finite predictions")
        tm["evaluate"] = time.time() - t0
        rec["sec"] = {a: round(b, 1) for a, b in tm.items()}
        items[f"p{k}"], items[f"obs{k}"] = p.astype(np.float32), ref["p_obs"].astype(np.float32)
        items[f"lc{k}"] = np.log10(np.maximum(ref["count"], 1e-9)).astype(np.float16)
        res["rounds"].append(rec)
        prev = model
    P.trie.__dict__.pop("_memo", None)
    res["seconds"] = round(time.time() - t_all, 1)
    return res, items, (L.to_half(prev) if save_model else None)


def write_run(cfg: Cfg, root: Path, save_model=False, light=False) -> str:
    import torch
    d = root / "runs" / cfg.key()
    if (d / "DONE").exists():
        return "kept"
    res, items, sd = run(cfg, root, save_model, light)
    res["commit"], res["job"] = os.environ.get("COMMIT", ""), os.environ.get("SLURM_JOB_ID", "")
    tmp = d.with_name(d.name + f".{os.getpid()}.tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    with gzip.open(tmp / "run.json.gz", "wt") as f:
        json.dump(res, f, default=float)
    np.savez_compressed(tmp / "items.npz", **items)
    if sd is not None:
        torch.save(sd, tmp / "final.pt")
    (tmp / "DONE").write_text("ok\n")
    os.rename(tmp, d)
    return f"done {res['seconds']} s"


def _task(line: dict, root: str):
    try:
        line = dict(line)
        sm, lt = line.pop("save_model", False), line.pop("light", False)
        c = Cfg(**line)
        return c.key(), write_run(c, Path(root), sm, lt), None
    except Exception:                                       # noqa: BLE001
        return json.dumps(line)[:200], "FAILED", traceback.format_exc()


def _pre(line: dict, root: str):
    c = Cfg(**{k: v for k, v in line.items() if k in {f.name for f in fields(Cfg)}})
    pretrained(c, Path(root))
    return c.seed


def shard_lines(lines: list, shard: str | None) -> list:
    """Split by seed so that every start model is trained in one job only; the plan's order is kept."""
    if shard is None:
        return lines
    j, k = map(int, shard.split("/"))
    assert 0 <= j < k
    return [l for l in lines if int(l.get("seed", 0)) % k == j]


def size_mb(root: Path) -> float:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    ap.add_argument("--stop-at", type=float, default=float("inf")); ap.add_argument("--max-mb", type=float, default=1200)
    ap.add_argument("--shard", default=None, help="J/K: only the seeds with seed %% K == J, in plan order")
    a = ap.parse_args(argv)
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    lines = shard_lines([json.loads(x) for x in open(a.plan) if x.strip()], a.shard)
    failed, n_done, t0 = 0, 0, time.time()
    probes()                                                 # built once, inherited by every worker
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        def pre_key(l):
            c = Cfg(**{k: v for k, v in l.items() if k in {f.name for f in fields(Cfg)}})
            return (c.config, c.n_pre, c.steps_pre, c.lr_pre, c.seed)
        pre: dict = {}                                       # each distinct start is trained once, before its runs
        for l in lines:
            if pre_key(l) not in pre:
                pre[pre_key(l)] = ex.submit(_pre, l, str(root))
        todo, live, durs = list(lines), set(), {}
        stopped = False
        while todo or live:
            waiting = {f for f in pre.values() if not f.done()}
            while todo and not stopped and len(live) + len(waiting) < a.workers:
                i = next((i for i, l in enumerate(todo) if pre[pre_key(l)].done()), None)
                if i is None:
                    break
                pre[pre_key(todo[i])].result()               # a failed start stops the job
                longest = max((v for k, v in durs.items() if k == todo[i].get("config", "ref")), default=0)
                if time.time() + 1.2 * longest > a.stop_at or (n_done % 50 == 0 and size_mb(root) > a.max_mb):
                    stopped = True
                    print(f"STOP: time or size limit; {len(todo)} runs not started", flush=True)
                    break
                live.add(ex.submit(_task, todo.pop(i), str(root)))
            if stopped and not live:
                break
            fin, _ = wait(live | waiting, return_when=FIRST_COMPLETED)
            live -= fin
            for f in fin:
                if not isinstance(f.result(), tuple):
                    print(f"[{time.time() - t0:7.0f} s] start of seed {f.result()} trained", flush=True)
                    continue
                key, msg, err = f.result()
                n_done += 1
                if msg.startswith("done"):
                    c = "big" if key.startswith("bigger_model") else "ref"
                    durs[c] = max(durs.get(c, 0), float(msg.split()[1]))
                if err:
                    failed += 1
                    print(key, err, flush=True)
                print(f"[{time.time() - t0:7.0f} s] {n_done}/{len(lines)} {key} {msg}", flush=True)
    left = len(todo)
    print(f"finished: {n_done} handled, {failed} failed, {left} not started, {size_mb(root):.0f} MB", flush=True)
    if failed or left:
        raise SystemExit(1)
    (root / ("ALL_DONE" if a.shard is None else f"DONE_shard{a.shard.replace('/', 'of')}")).write_text("ok\n")


if __name__ == "__main__":
    main()
