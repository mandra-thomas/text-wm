"""IL3: the same loop with an UNLIMITED learner, scored by the same evaluation code (design note, sections 6 and 7).

Round k's model is the exact logged conditional of the round's pooled training sources, so every quantity here is free
of learner error. It serves two purposes: it shows that the gates can be passed by a perfect learner of each arm's data,
and it gives the reduced theory's predictions for the feedback and the frozen-policy loops. 'continue' arms are
computed as 'retrain' (an unlimited learner keeps nothing of its start); the frozen-data loop equals round 0.

    python -m wf.research.il3.population --plan plan.jsonl --out DIR --workers 24
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from wf.research.il3 import measure as M
from wf.research.il3 import world as V
from wf.research.il3.run import COLL, Cfg, probes


def start_predictor(cfg: Cfg):
    if cfg.start == "pretrained":
        return V.ExactPredictor()
    lam, priv = COLL["privileged" if cfg.start == "optimistic" else "privileged_anti"]
    return V.ExactLearner([(cfg.N, V.Policy("planner", None, 0.2, lam, priv))])


def run(cfg: Cfg, n_behaviour: int = 3000) -> dict:
    P = probes()
    lam, priv = COLL[cfg.collector]
    start = start_predictor(cfg)
    n_x = cfg.N * cfg.share / (1 - cfg.share)
    p0 = start.takes(P.trie, P.node, P.q)
    r0 = V.exact(P.trie, P.node, P.q, [(cfg.n_pre, V.Policy("tester"), None)])
    out = {"config": asdict(cfg), "start": {**M.probe_measures(P, p0, r0), **M.deploy_measures(start)}, "rounds": []}
    prev, hist = start, []
    for k in range(cfg.rounds):
        t0 = time.time()
        pol = V.Policy("planner", prev if cfg.loop == "feedback" else start, cfg.eps, lam, priv)
        src = [(cfg.N, pol)]
        if n_x:
            src.append((n_x, V.Policy("tester" if cfg.extra == "rehearsal" else "uniform")))
        hist = hist + src if (cfg.keep == "all") else src
        q = V.ExactLearner(list(hist))

        def refs(trie, node, qq):
            return V.exact(trie, node, qq, [(n, s, V.ExactLearner._phat(trie, s.predictor)
                                             if s.needs_predictor() else None) for n, s in hist])
        P.trie.__dict__.pop("_memo", None)
        rec = {"round": k}
        rec.update(M.probe_measures(P, q.takes(P.trie, P.node, P.q), refs(P.trie, P.node, P.q)))
        ep = V.collect(pol, n_behaviour, [cfg.seed, 100 + k])
        rec.update({"col_" + a: b for a, b in M.behaviour(ep).items()})
        on = M.OnPolicy({f: v[:1500] for f, v in ep.items()})
        rec.update(on.measures(q.takes(on.trie, on.node, on.q), refs(on.trie, on.node, on.q)))
        rec.update(M.deploy_measures(q))
        rec["sec"] = round(time.time() - t0, 1)
        out["rounds"].append(rec)
        prev = q
    return out


REDUCED = ("collector", "loop", "share", "extra", "eps", "keep", "start", "N", "rounds")   # what matters without learner error


def _one(c: Cfg):
    return run(c)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    cells, jobs = {}, {}
    for x in open(a.plan):
        line = {k: v for k, v in json.loads(x).items() if k not in ("save_model", "light")}
        if line.get("loop") == "frozen_data":
            continue
        c = Cfg(**{**line, "seed": 0})
        red = tuple(getattr(c, f) for f in REDUCED)
        jobs.setdefault(red, c); cells[f"{c.arm}__{c.collector}__{c.loop}"] = (c, red)
    probes()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        fut = {red: ex.submit(_one, c) for red, c in jobs.items()}
        for red, f in fut.items():
            res[red] = f.result()
            print(red, [r["sec"] for r in res[red]["rounds"]], flush=True)
    full = {k: {**res[red], "config": asdict(c)} for k, (c, red) in cells.items()}
    out.write_text(json.dumps(full, default=float))


if __name__ == "__main__":
    main()
