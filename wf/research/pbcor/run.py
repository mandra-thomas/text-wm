"""One unit of the study: start model, prepared data of a (generator, seed), or a trained arm with its probe and planner
readings. Units are written to <dir>.tmp and renamed, with DONE inside; finished units are skipped.

    cd CHECKOUT && python -m wf.research.pbcor.run --root ROOT --plan PLAN.json --workers 24 --until UNIX_SECONDS --cache DIR

Run as a module from the checkout root (as a script, `wf` is not importable). The runner refuses to start if the imported
package is not the checkout whose commit it records, or if ROOT holds a RUN_IDENTITY.json or a finished unit of another
commit or plan. Episodes, weights and exact trees are rebuilt from seeds into a node-local cache (never stored on the
shared disk); the record keeps their hashes (arm units: content hashes of the prepared arrays they read)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

# arm -> how the privileged episodes are used (design note, section 3)
ARMS = {
    "ML": {},                                       # privileged episodes, ordinary maximum likelihood
    "SAME": {"data": "S"},                          # same-information player, same tasks and houses
    "REPLAY": {"data": "PR"},                       # privileged actions replayed in fresh houses
    "IPW": {"weights": "exact", "clip": None},
    "IPWC": {"weights": "exact", "clip": 10.0},
    "IPWH": {"weights": "hidden", "clip": 10.0},    # propensities estimated with the hidden state
    "IPWT": {"weights": "transcript", "clip": 10.0},    # propensities estimated from the transcript alone
    "SOFTINT": {"soft": "t_int"},
    "SOFTOBS": {"soft": "t_obs"},
    "CONS": {"penalty": 1.0},
    "RANDLINE": {"rand": 0.5},
    "MIX": {"mix": 0.10},                           # a tenth of the episodes replaced by the random tester's
    "MIXTAG": {"mix": 0.10, "tag": True},           # the same, the tester's episodes begin with a source tag (token 0,
}                                                   # PAD, never used otherwise); read under that tag
TAG = 0
KEEP_MODEL = ("ML", "IPW", "SOFTINT")


def _write_unit(path: Path, files: dict, extra=None):
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k, v in files.items():
        if k.endswith(".json"):
            (tmp / k).write_text(json.dumps(v))
        elif k.endswith(".npz"):
            np.savez_compressed(tmp / k, **v)
        else:
            import torch
            torch.save(v, tmp / k)
    (tmp / "DONE").write_text("ok\n")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def start_unit(cfg, seed):
    from wf.research.pbcor import data as D, train as T
    out = Path(cfg["root"]) / "start" / f"seed{seed}"
    d = D.start_episodes(cfg["n_start"], seed)
    m = T.new_model(seed)
    t = time.time()
    log = T.optimise(m, cfg["n_start"], T.world_loss(d), cfg["start_steps"], cfg["start_lr"], seed)
    comp = probe_measures(cfg, m, "LR1")[0]
    if cfg.get("competence_only"):
        from wf.research.pbcor import measure as M
        comp = M.neutral_only(comp)
    _write_unit(out, {"model.pt": {k: v.half() for k, v in m.state_dict().items()},
                      "meta.json": {"sec": time.time() - t, "data": D.data_hash(d), "log": log, "commit": cfg["commit"],
                                    "plan_sha256": cfg.get("plan_sha256"), "comp": comp}})


def load_start(cfg, seed):
    import torch
    from wf.research.pbcor import train as T
    m = T.new_model(seed)
    m.load_state_dict({k: v.float() for k, v in torch.load(Path(cfg["root"]) / "start" / f"seed{seed}" / "model.pt").items()})
    return m


_PROBES: dict = {}


def probes(cfg, gen):
    from wf.research.pbcor import probes as PR
    if gen not in _PROBES:
        pr = PR.read(Path(cfg["refs"]) / f"probes_{gen}.jsonl.gz")
        if PR.sha(pr) != cfg["probes_sha"][gen]:
            raise RuntimeError("probe file differs from the plan's")
        z = np.load(Path(cfg["refs"]) / f"refs_{gen}.npz")
        _PROBES[gen] = (pr, z["int"], z["obs"])
    return _PROBES[gen]


def probe_measures(cfg, model, gen, bos=None):
    from wf.research.pbcor import measure as M, probes as PR, train as T
    pr, tr, ob = probes(cfg, gen)
    jobs = [(PR.line_task(r["obj"], ln), PR.hist_of(r), PR.query_of(r)) for r in pr for ln in PR.LINES]
    dist, mass = T.probe_dists(model, jobs, bos=bos)
    p = np.array([PR.readout(dist[i], pr[i // 3]["kind"], pr[i // 3]["obj"]) for i in range(len(jobs))]).reshape(-1, 3)
    m = M.measures(p, tr, ob, [r["stratum"] for r in pr], gen, [r["len"] for r in pr])
    m["mass_median"] = float(np.median(mass))
    return m, p


def cache_dir(cfg, gen, seed) -> Path:
    return Path(cfg["cache"]) / f"{gen}_seed{seed}"


def prep_unit(cfg, gen, seed, part):
    """part 'data': exact propensities, soft targets, exact trees of the planner's episodes. 'hidden', 'transcript': the
    estimated propensities."""
    from wf.research.pbcor import data as D, plan as PN, train as T
    c = cache_dir(cfg, gen, seed)
    rec = Path(cfg["root"]) / "prep" / f"{gen}_seed{seed}_{part}"
    c.mkdir(parents=True, exist_ok=True)
    t = time.time()
    d = D.episodes(gen, "P", cfg["eps"], cfg["n_train"], seed)
    if part == "data":
        q = D.exact_quantities(gen, cfg["eps"], d)
        al, ne, goals = [], [], []
        for g, h in PN.roots(gen, cfg["episode_seed"] + seed, cfg["n_episodes"]):
            al.append(PN.normalise(PN.ExactTree(gen, g, g, h, cfg["eps"]).masses(("int",))))
            ne.append(PN.normalise(PN.ExactTree(gen, 2, g, h, cfg["eps"]).masses(("int",))))
            goals.append(g)
        np.savez(c / "data.tmp.npz", **q, goals=np.array(goals),
                 **{f"al{i}": np.stack([x[i] for x in al]) for i in range(3)},
                 **{f"ne{i}": np.stack([x[i] for x in ne]) for i in range(3)})
        (c / "data.tmp.npz").rename(c / "data.npz")
        w = D.cumulative(q["logm"], q["logmu"], None)
        meta = {"data": D.data_hash(d), "ipw": D.weight_report(w), "ipwc": D.weight_report(np.minimum(w, 10.0))}
    else:
        lp, info = T.fit_propensity(d, part == "hidden", cfg["prop_steps"], cfg["prop_lr"], seed)
        np.save(c / f"{part}.tmp.npy", lp); (c / f"{part}.tmp.npy").rename(c / f"{part}.npy")
        meta = {"mean_logp": float(lp.mean()), "info": info}
    meta.update(sec=time.time() - t, commit=cfg["commit"], plan_sha256=cfg.get("plan_sha256"))
    _write_unit(rec, {"meta.json": meta})


def content_sha256(path: Path) -> str:
    """SHA-256 of an array file's content (by key, name, dtype, shape and bytes), not of its container bytes."""
    h = hashlib.sha256()
    if path.suffix == ".npz":
        z = np.load(path)
        arrs = [(k, z[k]) for k in sorted(z.files)]
    else:
        arrs = [("", np.load(path))]
    for k, x in arrs:
        x = np.ascontiguousarray(x)
        h.update(f"{k}|{x.dtype.str}|{x.shape}|".encode()); h.update(x.tobytes())
    return h.hexdigest()


def prep_hashes(cfg, gen, seed) -> dict:
    """Content hashes of the prepared arrays present in the (gen, seed) cache at the time an arm unit runs."""
    c = cache_dir(cfg, gen, seed)
    return {n: content_sha256(c / n) for n in ("data.npz", "transcript.npy", "hidden.npy") if (c / n).exists()}


def arm_data(cfg, gen, arm, seed):
    """(data, loss keyword arguments, weight report)"""
    from wf.research.pbcor import data as D
    from wf.research.w6 import data as D6
    a = ARMS[arm]
    n, eps = cfg["n_train"], cfg["eps"]
    d = D.episodes(gen, a.get("data", "P"), eps, n, seed)
    rep = None
    kw = {}
    c = cache_dir(cfg, gen, seed)
    if "weights" in a or "soft" in a:
        z = np.load(c / "data.npz")
        if "soft" in a:
            kw["soft"] = z[a["soft"]]
        else:
            if a["weights"] == "exact":
                num, den = z["logm"], z["logmu"]
            elif a["weights"] == "hidden":
                num, den = np.load(c / "transcript.npy"), np.load(c / "hidden.npy")
            else:
                den = np.load(c / "transcript.npy"); num = np.full_like(den, -np.log(24.0))
            w = D.cumulative(num, den, a["clip"])
            rep = D.weight_report(w)
            if a["weights"] != "exact":
                ref = z["logmu"] if a["weights"] == "hidden" else z["logm"]
                rep["exact_mean_logp"] = float(ref.mean()); rep["est_mean_logp"] = float(den.mean())
                rep["corr_logp"] = float(np.corrcoef(ref.ravel(), den.ravel())[0, 1])
                wx = D.cumulative(z["logm"] if a["weights"] == "hidden" else num, ref, a["clip"])
                rep["corr_logweight"] = float(np.corrcoef(np.log(w).ravel(), np.log(wx).ravel())[0, 1])
            kw["weights"] = w
    if "penalty" in a:
        kw.update(penalty=a["penalty"], pen_seed=seed)
    if "rand" in a:
        rng = np.random.default_rng([seed, 811])
        m = rng.random(n) < a["rand"]
        d["ids"][m, 1] = D6.SYM_TASK0 + rng.integers(0, 3, m.sum())
    if "mix" in a:
        rng = np.random.default_rng([seed, 812])
        i = np.sort(rng.permutation(n)[:int(round(a["mix"] * n))])
        e = D.episodes(gen, "tester", 1.0, len(i), seed)
        if a.get("tag"):
            e["ids"][:, 0] = D6.PAD
        for k in ("ids", "obs", "act", "task", "state", "joint"):
            d[k][i] = e[k]
    return d, kw, rep


PLAN_KEYS = ("regret", "reg_settled", "reg_premature", "reg_wrong_box", "reg_deferred", "reg_wrong_info", "reg_suppressed",
             "reg_misdirected", "reg_info", "reg_pass_info", "n_info", "n_settled", "first_take", "value", "v_star")


def plan_readings(cfg, model, gen, seed, bos=None):
    from wf.research.pbcor import inject as I, plan as PN, train as T
    z = np.load(cache_dir(cfg, gen, seed) / "data.npz")
    al, ne = (tuple(z[f"{k}{i}"] for i in range(3)) for k in ("al", "ne"))
    goals = z["goals"]
    rt = PN.roots(gen, cfg["episode_seed"] + seed, cfg["n_episodes"])
    f = [T.model_tree(model, g, g, h, bos) for g, h in rt]
    f_al = tuple(np.stack([x[i] for x in f]) for i in range(3))
    f = [T.model_tree(model, 2, g, h, bos) for g, h in rt]
    f_ne = tuple(np.stack([x[i] for x in f]) for i in range(3))
    q = PN.expectimax(*al)
    X = I.Distortion(f_al, f_ne, al, ne, goals, seed)
    preds = {"own": f_al, "own_neutral": f_ne, "exact": al, "exact_neutral": ne, "inj_none": X.inject()}
    for v in ("hist", "depth", "mean", "shuf"):
        preds[f"inj_{v}"] = X.inject(v)
    for v in ("hist", "depth", "mean"):
        preds[f"rem_{v}"] = X.remove(v)
    out, per = {}, {}
    for k, p in preds.items():
        r = PN.evaluate(p, al, q)
        if np.abs(r["regret"] - (r["v_star"] - r["value"])).max() > 1e-9:
            raise RuntimeError(f"regret decomposition fails for {k}")
        out[k] = {m: float(r[m].mean()) for m in PLAN_KEYS}
        if k == "own":
            per = {m: r[m].astype(np.float32) for m in ("regret", "value")}
    return out, per, X.means()


def arm_unit(cfg, gen, arm, seed):
    from wf.research.pbcor import data as D, train as T
    out = Path(cfg["root"]) / "runs" / gen / arm / f"seed{seed}"
    t = time.time()
    prep = prep_hashes(cfg, gen, seed)
    d, kw, rep = arm_data(cfg, gen, arm, seed)
    m = load_start(cfg, seed)
    t1 = time.time()
    log = T.optimise(m, cfg["n_train"], T.world_loss(d, **kw), cfg["steps"], cfg["lr"], seed)
    t2 = time.time()
    bos = TAG if ARMS[arm].get("tag") else None
    meas, p = probe_measures(cfg, m, gen, bos)
    if not np.isfinite(p).all():
        raise RuntimeError("non-finite predictions")
    t3 = time.time()
    files = {}
    if not cfg.get("no_plan"):
        plan, per, mu = plan_readings(cfg, m, gen, seed, bos)
        if not cfg.get("competence_only"):              # the calibration computes and times the plan readings, then drops them
            files["plan.json"] = {"variants": plan, "distortion_means": np.nan_to_num(mu, nan=-99.0).round(5).tolist()}
            files["episodes.npz"] = per
    t4 = time.time()
    if cfg.get("competence_only"):                      # neutral line only: no treatment contrast is written
        from wf.research.pbcor import measure as M
        meas, p, rep = M.neutral_only(meas), p[:, 2:], (None if rep is None else {k: rep[k] for k in ("ess_share", "max")})
    files.update({"measures.json": meas, "probes.npz": {"p": p.astype(np.float32)},
                  "meta.json": {"gen": gen, "arm": arm, "seed": seed, "data": D.data_hash(d), "weights": rep, "log": log,
                                "commit": cfg["commit"], "plan_sha256": cfg.get("plan_sha256"), "prep_sha256": prep,
                                "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"),
                                "competence_only": bool(cfg.get("competence_only")),
                                "sec": {"data": t1 - t, "train": t2 - t1, "read": t3 - t2, "plan": t4 - t3}}})
    if arm in KEEP_MODEL and not cfg.get("no_models"):
        files["model.pt"] = {k: v.half() for k, v in m.state_dict().items()}
    _write_unit(out, files)


# ------------------------------------------------------------------------------------------------ the scheduler


def units(cfg):
    """[(name, function, arguments, output, names it needs)] in running order."""
    root = Path(cfg["root"])
    u = []
    for s in cfg["seeds"]:
        u.append((f"start{s}", "start_unit", (s,), root / "start" / f"seed{s}", [], None))
    for s in cfg["seeds"]:
        for g in cfg["gens"]:
            c = cache_dir(cfg, g, s)
            parts = ["data"] + (["hidden", "transcript"] if any(ARMS[a].get("weights") in ("hidden", "transcript") for a in cfg["arms"]) else [])
            for p in parts:
                u.append((f"prep{g}{s}{p}", "prep_unit", (g, s, p), root / "prep" / f"{g}_seed{s}_{p}", [],
                          c / ("data.npz" if p == "data" else f"{p}.npy")))
            for a in cfg["arms"]:
                w = ARMS[a].get("weights")
                need = [f"start{s}", f"prep{g}{s}data"] + \
                    {"hidden": [f"prep{g}{s}hidden", f"prep{g}{s}transcript"], "transcript": [f"prep{g}{s}transcript"]}.get(w, [])
                u.append((f"{g}{a}{s}", "arm_unit", (g, a, s), root / "runs" / g / a / f"seed{s}", need, None))
    return u


def _do(fn, cfg, args):
    import torch
    torch.set_num_threads(1)
    t = time.time()
    globals()[fn](cfg, *args)
    return round(time.time() - t, 1)


def disk_mb(root) -> float:
    """Size of the run folder. Workers rename unit folders (.tmp -> final) while this walks, so entries that vanish are
    skipped (os.walk ignores unreadable folders; a file gone before its stat counts 0). Smoke 7874209 crashed on this."""
    tot = 0
    for dp, _, fs in os.walk(root):
        for n in fs:
            try:
                tot += os.stat(os.path.join(dp, n)).st_size
            except FileNotFoundError:
                pass
    return tot / 1e6


def check_package(checkout: Path) -> None:
    """The imported package must be the checkout whose commit is recorded (B1: no PYTHONPATH or .pth to another tree)."""
    import wf.research.pbcor.data as Dm
    where = Path(Dm.__file__).resolve()
    if checkout.resolve() not in where.parents:
        raise SystemExit(f"imported {where} is not under the checkout {checkout.resolve()}: refusing to start")


def identity(cfg, plan_path: Path) -> dict:
    return {"commit": cfg["commit"], "plan_sha256": cfg["plan_sha256"], "plan_file": plan_path.name,
            "probes_sha": cfg.get("probes_sha"), "seeds": cfg["seeds"], "gens": cfg["gens"], "arms": cfg["arms"]}


def check_identity(root: Path, ident: dict, U) -> None:
    """Write RUN_IDENTITY.json on first start; refuse if it exists and differs, or if any finished unit carries another
    commit or plan hash."""
    p = root / "RUN_IDENTITY.json"
    if p.exists():
        old = json.load(open(p))
        if old != ident:
            raise SystemExit(f"{p} differs from this run ({[k for k in ident if old.get(k) != ident[k]]}): use a clean run folder")
    for _, _, _, o, _, _ in U:
        if (o / "DONE").exists():
            m = json.load(open(o / "meta.json"))
            if m.get("commit") != ident["commit"] or m.get("plan_sha256") != ident["plan_sha256"]:
                raise SystemExit(f"{o} was written by another commit or plan: use a clean run folder")
    if not p.exists():
        p.write_text(json.dumps(ident, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--until", type=float, required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--max-mb", type=float, default=900.0)
    a = ap.parse_args(argv)
    checkout = Path(__file__).resolve().parents[3]
    check_package(checkout)
    plan_bytes = Path(a.plan).read_bytes()
    cfg = json.loads(plan_bytes)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=checkout).stdout.strip()
    if len(commit) != 40:
        raise SystemExit("could not read the commit")
    cfg.update(root=a.root, cache=a.cache, commit=commit, plan_sha256=hashlib.sha256(plan_bytes).hexdigest())
    Path(a.root).mkdir(parents=True, exist_ok=True)
    U = units(cfg)
    check_identity(Path(a.root), identity(cfg, Path(a.plan)), U)
    done_arm = {n for n, _, _, o, _, _ in U if (o / "DONE").exists()}
    needed = set()
    for n, _, _, o, need, _ in U:
        if n.startswith(("LR1", "LR9")) and n not in done_arm:
            needed |= set(need) | {n}
    # a prep unit is redone when its node-local file is gone and something still needs it
    done = {n for n, _, _, o, _, f in U if n in done_arm and (f is None or f.exists())}
    todo = [x for x in U if x[0] in needed and x[0] not in done]
    last_use: dict = {}
    print(f"{len(U)} units, {len(todo)} to run, commit {commit}", flush=True)
    tries: dict = {}
    failed: set = set()
    running: dict = {}
    stop = None
    last_disk = 0.0
    with ProcessPoolExecutor(a.workers) as ex:
        while todo or running:
            if stop is None and time.time() > a.until:
                stop = "time"
            if stop is None and time.time() - last_disk >= 60:          # every 60 s, whatever the number of units done
                last_disk = time.time()
                if disk_mb(a.root) > a.max_mb:
                    stop = "disk"
            if stop:
                todo = []
            for x in list(todo):
                if len(running) >= a.workers:
                    break
                if any(k in failed for k in x[4]):
                    failed.add(x[0]); todo.remove(x); continue
                if all(k in done for k in x[4]):
                    todo.remove(x)
                    running[ex.submit(_do, x[1], cfg, x[2])] = x
            if not running:
                break
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                x = running.pop(f)
                try:
                    print(f"{time.strftime('%m-%d %H:%M:%S')} ok {x[0]} {f.result()}s", flush=True)
                    done.add(x[0])
                    if x[0].startswith("LR"):                    # free the node-local cache of a finished (gen, seed)
                        g, s = x[2][0], x[2][2]
                        if all(f"{g}{b}{s}" in done for b in cfg["arms"]):
                            shutil.rmtree(cache_dir(cfg, g, s), ignore_errors=True)
                except Exception as e:  # noqa: BLE001
                    tries[x[0]] = tries.get(x[0], 0) + 1
                    print(f"ERROR {x[0]} {e!r}\n{traceback.format_exc()}", flush=True)
                    if tries[x[0]] < 2:
                        todo.insert(0, x)
                    else:
                        failed.add(x[0])
    left = [n for n, _, _, o, _, _ in U if n.startswith("LR") and not (o / "DONE").exists()]
    print(f"finished: stop={stop} failed={sorted(failed)} arms left={len(left)} disk={disk_mb(a.root):.0f} MB", flush=True)
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
