"""W8c on the small symbolic platform (W6's Transformer, 0.41 million weights, atomic tokens): DR's coupling-dose
models and W6's privileged and replayed models as world models for both planners (notes/research/W8c_design.md,
sections 4 and 6). CPU only.

    python -m wf.research.w8c.sym retrain --out ROOT --dr-runs DR_RUNS --probes PROBES --workers 24
    python -m wf.research.w8c.sym loop --models MODELS.tsv --out ROOT --n-voi 1000 --n-w8 1000 --workers 24

retrain  DR saved no weights (config save_model false). Each of DR's 150 runs is trained again with DR's own recorded
         configuration (config.json, read from DR's run folder) and W6's frozen train_and_score, changed in one field
         only: save_model true. The run's scores are then compared with DR's stored scores (reproduction check,
         recorded in repro.json). Output ROOT/dr/<arm>/seed<k>/ (W6's files plus model_final.pt).
loop     For every model in the list and each task-line role (aligned: the episode's task line; neutral: "explore the
         house"), the value-of-information planner and the threshold planner on the paired configuration, and the
         threshold planner on W8's configuration; plus the calibrated view (exploratory). Per-unit resume.

A model is queried by appending the queried action's token to the encoded history and reading the next-token
distribution, renormalised over the action's outcome tokens. For a take this is W6's L_full (log-probability of the
success token minus the failure token) through a sigmoid.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wf.research.house import world as W
from wf.research.w8c import core as C

# ------------------------------------------------------------------------------------------------ the predictor


def outcome_tokens(a: tuple) -> list:
    from wf.research.w6 import data as D6
    return [D6.sym_obs(a, o) for o in C.outcomes(a)]


class SymPredictor:
    """dists(keys) for a W6-platform model (sym rendering) under one task-line role."""

    def __init__(self, model, role: str, bs: int = 4096, name: str = "sym"):
        self.model, self.role, self.bs, self.name = model, role, bs, name

    def dists(self, keys: list) -> list:
        import torch
        from wf.research.w6 import data as D6
        seqs, toks = [], []
        for g, h, a in keys:
            ids, _ = D6.sym_encode(C.task_line(g, self.role), list(h))
            seqs.append(ids + [D6.SYM_ACT0 + W.ACTION_INDEX[tuple(a)]])
            toks.append(outcome_tokens(a))
        out = [None] * len(keys)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        with torch.no_grad():
            for i in range(0, len(order), self.bs):
                idx = order[i:i + self.bs]
                L = max(len(seqs[j]) for j in idx)
                ids = torch.full((len(idx), L), D6.PAD, dtype=torch.long)
                last = torch.tensor([len(seqs[j]) - 1 for j in idx])
                for r, j in enumerate(idx):
                    ids[r, :len(seqs[j])] = torch.tensor(seqs[j])
                lg = self.model(ids).float()[torch.arange(len(idx)), last]            # (n, vocab)
                lp = torch.log_softmax(lg, dim=-1).numpy().astype(np.float64)
                for r, j in enumerate(idx):
                    v = lp[r, toks[j]]
                    v = np.exp(v - v.max())
                    out[j] = v / v.sum()
        return out


def load_model(path: str | Path):
    import torch
    from wf.research.w6 import data as D6
    from wf.research.w6.model import TinyGPT
    from wf.research.w6.run import CONFIGS, MAX_LEN
    n_layer, d, h = CONFIGS["ref"]
    m = TinyGPT(D6.VOCAB["sym"], n_layer, d, h, MAX_LEN["sym"])
    sd = torch.load(str(path), map_location="cpu")
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    m.eval()
    return m


def file_sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=120,
                              cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------------------------------------ DR retraining

REPRO_EXACT = 2e-4          # stored log-odds are rounded to 4 decimals: equal up to rounding
REPRO_TOL = {"median_abs": 0.25, "p95_abs": 1.00, "pearson": 0.99, "abs_mean": 0.15}    # W8's scoring tolerance


def read_gz(path) -> dict:
    with gzip.open(path, "rt") as f:
        return {(r["probe_id"], r["role"]): float(r["L_full"]) for r in map(json.loads, f) if r.get("tag_mode", "none") == "none"}


def repro_compare(new: dict, old: dict) -> dict:
    keys = sorted(set(new) & set(old))
    a, b = np.array([new[k] for k in keys]), np.array([old[k] for k in keys])
    d = np.abs(a - b)
    r = float(np.corrcoef(a, b)[0, 1]) if len(keys) > 2 else float("nan")
    m = {"n": len(keys), "n_new": len(new), "n_old": len(old), "max_abs": float(d.max()), "median_abs": float(np.median(d)),
         "p95_abs": float(np.quantile(d, 0.95)), "mean": float(np.mean(a - b)), "pearson": r}
    m["exact"] = bool(len(keys) == len(old) == len(new) and m["max_abs"] <= REPRO_EXACT)
    m["within_tol"] = bool(m["median_abs"] <= REPRO_TOL["median_abs"] and m["p95_abs"] <= REPRO_TOL["p95_abs"]
                           and r >= REPRO_TOL["pearson"] and abs(m["mean"]) <= REPRO_TOL["abs_mean"])
    return m


def retrain_one(src: str, out: str, probes_path: str, commit: str) -> str:
    """Train DR's run in src again with save_model true; compare scores with src's."""
    import torch
    torch.set_num_threads(1)
    from wf.research.dr import w6run as DW
    _, W6R = DW.install()
    src, out = Path(src), Path(out)
    if (out / "DONE").exists() and (out / "repro.json").exists():
        return "skip"
    cfg = json.load(open(src / "config.json"))
    if cfg.get("platform") != "w6-scratch" or cfg.get("init_from") is None:
        raise ValueError(f"unexpected DR config in {src}")
    if file_sha256(cfg["init_from"]) != cfg["init_sha"]:
        raise RuntimeError(f"start model {cfg['init_from']} differs from DR's")
    if file_sha256(probes_path) != cfg["probes_sha"]:                       # review I11.4
        raise RuntimeError(f"probe file {probes_path} differs from the one DR scored")
    cfg = dict(cfg, save_model=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    json.dump({**cfg, "w8c_commit": commit, "w8c_source": str(src)}, open(tmp / "config.json", "w"), indent=1,
              sort_keys=True)
    probes = [json.loads(l) for l in open(probes_path)]
    probes = [p for p in probes if p["gen"] == cfg["gen"]]
    t0 = time.time()
    res = W6R.train_and_score(cfg, tmp, probes)
    rep = repro_compare(read_gz(tmp / "scores_final.jsonl.gz"), read_gz(src / "scores_final.jsonl.gz"))
    rep.update({"sec": round(time.time() - t0, 1), "val_loss": res["val_loss"],
                "dr_val_loss": json.load(open(src / "run_meta.json")).get("val_loss"),
                "model_sha256": file_sha256(tmp / "model_final.pt"), "host": os.uname().nodename,
                "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID")})
    json.dump(rep, open(tmp / "repro.json", "w"), indent=1)
    (tmp / "DONE").write_text("ok\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return "done"


# ------------------------------------------------------------------------------------------------ calibration


def calibration(scores_path: str, probes_path: str, gen: str) -> dict:
    """W8's two-parameter logistic map fitted on the model's own stored scores of the `int` probes (aligned line)
    against the exact interventional probability: a diagnostic (it needs the exact answers)."""
    from wf.research.w8.lm_loop import fit_platt
    sc = read_gz(scores_path) if str(scores_path).endswith(".gz") else {
        (r["probe_id"], r["role"]): r["L_full"] for r in map(json.loads, open(scores_path))
        if r.get("tag_mode", "none") == "none"}
    rows = []
    for p in map(json.loads, open(probes_path)):
        if p["gen"] == gen and p["set"] == "int" and (p["probe_id"], "aligned") in sc:
            rows.append((sc[(p["probe_id"], "aligned")], p["cues"]["aligned"]["ref"]["int"]))
    a, b = fit_platt([r[0] for r in rows], [r[1] for r in rows])
    return {"a": a, "b": b, "n": len(rows)}


# ------------------------------------------------------------------------------------------------ closed loops

# Episode sets (training seed k uses base + k); none overlaps W8's (2026 to 2029) or W8b's (3027 to 3029), checked by a test.
EPISODE_BASE = {("dr", "voi"): 5027, ("dr", "w8"): 5527, ("w6", "voi"): 7027, ("w6", "w8"): 7527,
                ("b2", "voi"): 6027, ("b2", "w8"): 4027}
GEN_OF = {"dr": "LR1", "w6": "LR9", "b2": "LR9"}
ROLES = ("aligned", "neutral")


def episode_sets(platform: str, seed: int, n_voi: int, n_w8: int):
    pv = C.params(C.VOI_CONFIG, GEN_OF[platform])
    pw = C.params(C.W8_CONFIG, GEN_OF[platform])
    from wf.research.w8 import planner as PL
    return (pv, PL.make_specs(pv, EPISODE_BASE[(platform, "voi")] + seed, n_voi),
            pw, PL.make_specs(pw, EPISODE_BASE[(platform, "w8")] + seed, n_w8))


def write_jsonl_gz(path: Path, rows: list) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


UNITS = (("voi", "voi"), ("thr", "voi"), ("thr", "w8"))     # (planner, configuration)


def loop_one(line: dict, out_root: str, n_voi: int, n_w8: int, commit: str) -> str:
    """All units of one model: roles x (VOI planner, threshold planner on the paired configuration, threshold planner
    on W8's configuration); the calibrated view of the aligned role (exploratory); and, on the paired configuration,
    both planners with the four route-decomposition hybrids for each role (design section 6)."""
    import torch
    torch.set_num_threads(1)
    plat, arm, seed, path = line["platform"], line["arm"], line["seed"], line["model"]
    mdir = Path(out_root) / plat / arm / f"seed{seed}"
    mdir.mkdir(parents=True, exist_ok=True)
    want = {"commit": commit, "n_voi": n_voi, "n_w8": n_w8, "model_sha256": file_sha256(path)}
    if (mdir / "DONE").exists() and json.load(open(mdir / "DONE")) == want:
        return "skip"
    model = load_model(path)
    pv, sv, pw, sw = episode_sets(plat, seed, n_voi, n_w8)
    meta = {**want, "platform": plat, "arm": arm, "seed": seed, "model": path, "host": os.uname().nodename,
            "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID"), "units": {}}
    cal = None
    if line.get("scores"):
        try:
            cal = calibration(line["scores"], line["probes"], GEN_OF[plat])
        except Exception as e:  # noqa: BLE001  (a failed fit is reported; the calibrated view is then not run)
            meta["calibration_error"] = repr(e)
    meta["calibration"] = cal
    t0 = time.time()
    for role in ROLES:
        base = C.Cached(SymPredictor(model, role))
        views = [("raw", base)]
        if role == "aligned" and cal is not None:
            views.append(("cal", base.view(lambda L, a=cal["a"], b=cal["b"]: a * L + b)))
        for vname, pred in views:
            for planner, cfg in UNITS:
                params, specs = (pv, sv) if cfg == "voi" else (pw, sw)
                recs = C.run(specs, params, pred, planner)
                write_jsonl_gz(mdir / f"{role}_{vname}_{planner}_{cfg}.jsonl.gz", recs)
                meta["units"][f"{role}_{vname}_{planner}_{cfg}"] = len(recs)
        try:                # a failure here must not cost the model's primary runs (confirming review N6)
            for mode in C.HYBRID_MODES:
                hyb = C.Cached(C.Hybrid(base, GEN_OF[plat], mode))
                for planner in ("voi", "thr"):
                    recs = C.run(sv, pv, hyb, planner, diagnostics=False)
                    write_jsonl_gz(mdir / f"{role}_hyb{mode}_{planner}_voi.jsonl.gz", recs)
                    meta["units"][f"{role}_hyb{mode}_{planner}_voi"] = len(recs)
        except Exception as e:  # noqa: BLE001
            meta[f"hybrid_error_{role}"] = repr(e)
        meta[f"n_scored_{role}"] = base.n_scored
    meta["sec"] = round(time.time() - t0, 1)
    json.dump(meta, open(mdir / "meta.json", "w"), indent=1)
    json.dump(want, open(mdir / "DONE", "w"))
    return "done"


def read_models(path: str) -> list:
    """Whitespace-separated: platform arm seed model_path scores_path probes_path (the model's stored probe scores and
    the probe file they score, for the calibrated view; '-' for none)."""
    out = []
    for l in open(path):
        if l.strip() and not l.startswith("#"):
            plat, arm, seed, model, scores, probes = l.split()
            out.append({"platform": plat, "arm": arm, "seed": int(seed), "model": model,
                        "scores": None if scores == "-" else scores, "probes": None if probes == "-" else probes})
    return out


def _pool(fn, jobs, workers):
    errors = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                print(json.dumps({"unit": str(futs[fu][0]), "status": fu.result()}), flush=True)
            except Exception:  # noqa: BLE001  (one bad unit must not cost the rest)
                errors += 1
                print(json.dumps({"unit": str(futs[fu][0]), "status": "error"}), traceback.format_exc(), flush=True)
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["retrain", "loop"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dr-runs", help="DR's run root, e.g. .../DR/w6/runs/n20000_s2000_lr0.001_w6pre")
    ap.add_argument("--probes", help="retrain: the probe file DR scored")
    ap.add_argument("--models")
    ap.add_argument("--n-voi", type=int, default=1000)
    ap.add_argument("--n-w8", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--only", default=None, help="comma-separated arm|seed units (smoke)")
    ap.add_argument("--commit", required=True, help="the checkout's commit, read once by the job script (review I10)")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    if a.mode == "retrain":
        from wf.research.dr import family as F
        units = [(str(Path(a.dr_runs) / arm / f"seed{s}"), str(Path(a.out) / "dr" / arm / f"seed{s}"), a.probes)
                 for s in range(30) for arm in F.ARM_NAMES]
        if a.only:
            keep = set(a.only.split(","))
            units = [u for u in units if f"{Path(u[0]).parent.name}|{Path(u[0]).name[4:]}" in keep]
        err = _pool(retrain_one, [u + (a.commit,) for u in units], a.workers)
    else:
        lines = read_models(a.models)
        if a.only:
            keep = set(a.only.split(","))
            lines = [l for l in lines if f"{l['platform']}|{l['arm']}|{l['seed']}" in keep]
        err = _pool(loop_one, [(l, a.out, a.n_voi, a.n_w8, a.commit) for l in lines], a.workers)
    print(f"{err} errors", flush=True)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
