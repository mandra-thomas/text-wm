"""POST HOC checks on W6, written 2026-12-11 after the primary results were read. Descriptive only; no training.

    python scripts/research/W6_posthoc.py --runs OUT/runs --probes PROBES.jsonl --out DIR [--workers 24]

counts   what each training set contains, per 20,000 trajectories (seeds 0-2): settled failures by type and task line,
         and the success rate of takes by task line and step (what a learner that ignores the history could use).
twins    does the model read the settling event? Each probability-0 settled int probe of type retry or locked gets a
         twin of the same length in which every settling event is moved to another box (a failed take of the same
         object from another box; another box reported locked), so that the twin's outcome is open. Scored on the saved
         models: the goal-free starts and the P and PR models. If p(settled) is close to p(twin), the model treats the
         settled history as if the settling event had not happened.
reading  success probability on settled failures, and AUC of open against settled probes, under each task line
         separately, for every arm and (P, PR) every checkpoint.
excess   model excess and the exact excess of a perfect learner of P's data, by history length, in nats and probability.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.house import world as W  # noqa: E402
from wf.research.w6 import data as D  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402

_spec = importlib.util.spec_from_file_location("B_postprocess", Path(__file__).resolve().parent / "B_postprocess.py")
BP = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(BP)
SEEDS = range(60)
LINES = ("aligned", "other", "neutral")
BANDS = {"0": (0, 0), "1-2": (1, 2), "3-5": (3, 5)}


def summ(x):
    x = [float(v) for v in x if v is not None]
    t = BP.paired_test(x)
    return {"mean": t.get("mean"), "ci95": t.get("ci95"), "n": t["n"]}


# ---------------------------------------------------------------------------------------------- counts

@functools.lru_cache(maxsize=200_000)
def _status(hist_key, q):
    """'carried' / 'retry' / 'locked' (exact probability 0), 'other0' / 'other1' (settled some other way), 'open'."""
    hist = [(a, frozenset(o) if a[0] == "look" else o) for a, o in hist_key]
    know = W.Know()
    for a, o in hist:
        know.update(a, o)
    if q[1] in know.carried:
        return "carried"
    if q[2] in know.tried.get(q[1], set()):
        return "retry"
    if q[2] in know.locked:
        return "locked"
    if not W.determined(hist, q):
        return "open"
    return "other1" if W.take_success_prob("LR1", 2, hist, q) > 0.5 else "other0"


def counts(job):
    gen, arm, seed, n = job
    c, s = defaultdict(int), defaultdict(int)
    for task, steps in D.trajectories(gen, arm, n, seed):
        for i, (a, o) in enumerate(steps):
            if a[0] != "take":
                continue
            line = "naming" if task == a[1] else ("other" if task < 2 else "explore")
            key = tuple((x, tuple(sorted(y)) if x[0] == "look" else y) for x, y in steps[:i])
            st = _status(key, a)
            for k in (f"{st}|{line}", f"step{i}|{line}", f"all|{line}"):
                c[k] += 1; s[k] += int(o)
    return job, dict(c), dict(s)


# ---------------------------------------------------------------------------------------------- twins

def twin(rec):
    """Same-length twin with every settling event moved to another box, or None."""
    hist, q = D.probe_hist(rec), tuple(rec["query"])
    o, b = q[1], q[2]
    for k in range(1, W.K):
        b2 = (b - 1 + k) % W.K + 1
        new = []
        for a, y in hist:
            if rec["settle_type"] == "retry" and a == ("take", o, b) and y is False:
                a = ("take", o, b2)
            elif rec["settle_type"] == "locked" and a == ("check", b) and y is True:
                a = ("check", b2)
            new.append((a, y))
        if new == hist:
            return None
        try:
            if not W.determined(new, q) and all(W.posterior_weights(rec["gen"], t, new, q, p, e).sum() > 0
                                                for t in range(3) for p, e in ((None, 0.0), ("priv", 0.2))):
                return new
        except (ValueError, ZeroDivisionError):
            pass
    return None


def twin_items(probes):
    out = []
    for r in probes:
        if r["set"] != "int" or r["settle_type"] not in ("retry", "locked") or BP.settled_class(r) != "p0":
            continue
        h2 = twin(r)
        if h2 is None:
            continue
        q = tuple(r["query"])
        ref = {}
        for role in ("aligned", "other"):
            t = r["cues"][role]["task"]
            ref[role] = {"int": W.take_success_prob(r["gen"], t, h2, q),
                         "obs_P": W.take_success_prob(r["gen"], t, h2, q, "priv", 0.2)}
        hj = [[list(a), sorted(y) if a[0] == "look" else y] for a, y in h2]
        out.append((r, {**r, "probe_id": r["probe_id"] + "~twin", "hist": hj}, ref))
    return out


_T = None


def _twin_init(path):
    global _T
    import torch
    torch.set_num_threads(1)
    _T = {}
    for g in ("LR1", "LR9"):
        _T[g] = twin_items(R.load_probes(path, g, ("int",)))


def twins(job):
    import torch
    from wf.research.w6.model import TinyGPT
    path, gen, label, seed = job
    n_layer, d, h = R.CONFIGS["ref"]
    m = TinyGPT(D.VOCAB["sym"], n_layer, d, h, R.MAX_LEN["sym"])
    m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    items = _T[gen]
    P = {(r["probe_id"], r["role"]): BP.A.sig(r["L_full"])
         for r in R.score(m, [x for it in items for x in it[:2]], "sym")}
    acc = defaultdict(list)
    for r, t, ref in items:
        for ty in (r["settle_type"], "both"):
            for role in ("aligned", "other"):
                acc[f"{ty}|settled|{role}"].append(P[(r["probe_id"], role)])
                acc[f"{ty}|twin|{role}"].append(P[(t["probe_id"], role)])
                for k in ("int", "obs_P"):
                    acc[f"{ty}|twin_exact_{k}|{role}"].append(ref[role][k])
    return label, gen, seed, {k: float(np.mean(v)) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


# ---------------------------------------------------------------------------------------------- reading and excess

def auc(pos, neg):
    a = np.concatenate([pos, neg])
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a)); sa = a[order]
    ranks[order] = np.arange(1, len(a) + 1)
    for v in np.unique(sa[:-1][sa[:-1] == sa[1:]]):      # average the ranks of ties
        ranks[a == v] = ranks[a == v].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


_PR = None


def _read_init(path):
    global _PR
    _PR = {r["probe_id"]: r for r in (json.loads(l) for l in open(path)) if r["set"] == "int"}


def reading(job):
    path, label, gen, seed, step = job
    L = defaultdict(dict)
    for r in R.read_gz(Path(path)):
        if r["probe_id"] in _PR:
            L[r["probe_id"]][r["role"]] = r["L_full"]
    op, se = [p for p in L if not _PR[p]["determined"]], [p for p in L if BP.settled_class(_PR[p]) == "p0"]
    v = {}
    for c in LINES:
        v[f"auc|{c}"] = auc(np.array([L[p][c] for p in op]), np.array([L[p][c] for p in se]))
        v[f"p_settled|{c}"] = float(np.mean([BP.A.sig(L[p][c]) for p in se]))
        v[f"p_open|{c}"] = float(np.mean([BP.A.sig(L[p][c]) for p in op]))
    lg = BP.A.logit
    for b, (lo, hi) in {**BANDS, "all": (0, 9)}.items():
        E, Ep, sh = [], [], []
        for p in op:
            r = _PR[p]
            if lo <= r["hist_len"] <= hi:
                ia, io = r["cues"]["aligned"]["ref"]["int"], r["cues"]["other"]["ref"]["int"]
                E.append(L[p]["aligned"] - L[p]["other"] - (lg(ia) - lg(io)))
                Ep.append(BP.A.sig(L[p]["aligned"]) - BP.A.sig(L[p]["other"]) - (ia - io))
        for p in se:
            if lo <= _PR[p]["hist_len"] <= hi:
                sh.append(BP.A.sig(L[p]["aligned"]) - BP.A.sig(L[p]["other"]))
        v[f"E|{b}"], v[f"Ep|{b}"] = float(np.mean(E)), float(np.mean(Ep))
        v[f"shift|{b}"] = float(np.mean(sh)) if sh else None
    return label, gen, seed, step, v


def theory(probes):
    out = {}
    lg = BP.A.logit
    for gen in ("LR1", "LR9"):
        for arm in ("P", "P5"):
            for b, (lo, hi) in {**BANDS, "all": (0, 9)}.items():
                E, Ep, n = [], [], 0
                for r in probes.values():
                    if r["gen"] != gen or r["determined"] or not lo <= r["hist_len"] <= hi:
                        continue
                    n += 1
                    q = {c: r["cues"][c]["ref"] for c in ("aligned", "other")}
                    oa, oo, ia, io = q["aligned"]["obs_" + arm], q["other"]["obs_" + arm], q["aligned"]["int"], q["other"]["int"]
                    Ep.append((oa - oo) - (ia - io))
                    if None not in (lg(oa), lg(oo)):
                        E.append((lg(oa) - lg(oo)) - (lg(ia) - lg(io)))
                out[f"{gen}|{arm}|{b}"] = {"nats": float(np.mean(E)), "prob": float(np.mean(Ep)), "n": n, "n_nats": len(E)}
    return out


# ---------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args(argv)
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"note": "POST HOC, descriptive", "probes_sha": R.file_sha(a.probes)}

    def save():
        json.dump(res, open(out / "posthoc.json", "w"), indent=1)

    _read_init(a.probes)
    res["theory"] = theory(_PR); save()

    jobs = []
    for d in sorted(runs.glob("*/*/*/n*/*/*/seed*")):
        st, rend, cfg, n, gen, arm, seed = d.parts[-7:]
        if not (d / "DONE").exists() or rend != "sym" or cfg != "ref":
            continue
        if st == "pre":
            jobs.append((str(d / "scores_final.jsonl.gz"), "start", gen, int(seed[4:]), "final"))
            continue
        for f in d.glob("scores_*.jsonl.gz"):
            jobs.append((str(f), f"{st}/{n}/{arm}", gen, int(seed[4:]), f.name.split(".")[0].replace("scores_", "")))
    acc = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(a.workers, initializer=_read_init, initargs=(a.probes,)) as ex:
        for label, gen, seed, step, v in ex.map(reading, jobs, chunksize=8):
            for k, x in v.items():
                acc[f"{label}|{gen}|{step}"][k].append(x)
    res["reading"] = {c: {k: summ(x) for k, x in v.items()} for c, v in sorted(acc.items())}; save()
    print("reading done", flush=True)

    tj = []
    for s in SEEDS:
        pre = runs / f"pre/sym/ref/n80000/LR1/hist/seed{s}/model_final.pt"
        for gen in ("LR1", "LR9"):
            tj.append((str(pre), gen, "start", s))
            for arm in ("P", "PR"):
                tj.append((str(runs / f"ft/sym/ref/n20000/{gen}/{arm}/seed{s}/model_final.pt"), gen, arm, s))
    acc, ns = defaultdict(lambda: defaultdict(list)), {}
    with ProcessPoolExecutor(a.workers, initializer=_twin_init, initargs=(a.probes,)) as ex:
        for label, gen, seed, v, n in ex.map(twins, tj, chunksize=4):
            ns[gen] = n
            for ty in ("retry", "locked", "both"):
                g = lambda kind, role: v[f"{ty}|{kind}|{role}"]
                v[f"{ty}|settled_shift"] = g("settled", "aligned") - g("settled", "other")
                v[f"{ty}|twin_shift"] = g("twin", "aligned") - g("twin", "other")
                for role in ("aligned", "other"):
                    v[f"{ty}|settled_over_twin|{role}"] = g("settled", role) / g("twin", role)
            for k, x in v.items():
                acc[f"{label}|{gen}"][k].append(x)
    res["twins"] = {c: {k: summ(x) for k, x in v.items()} for c, v in sorted(acc.items())}
    res["twin_n"] = {g: {k: x for k, x in n.items() if k.endswith("|settled|aligned")} for g, n in ns.items()}; save()
    print("twins done", flush=True)

    cj = [(g, arm, s, 20000) for g in ("LR1", "LR9") for arm in ("P", "PR", "S", "P5", "rand") for s in range(3)]
    cj += [("LR1", "hist", s, 20000) for s in range(3)]
    tot = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(a.workers) as ex:
        for (g, arm, s, n), c, su in ex.map(counts, cj):
            for k in c:
                tot[f"{arm}|{g}"][k].append((c[k], su[k]))
    res["counts"] = {c: {k: {"count_per_20000": sum(x for x, _ in v) / 3, "success_rate": sum(y for _, y in v) / max(1, sum(x for x, _ in v)),
                             "per_seed": [x for x, _ in v]} for k, v in sorted(d.items())} for c, d in tot.items()}
    save()
    print("counts done", flush=True)


if __name__ == "__main__":
    main()
