"""Train one W6 world model from random initialization and score B's probes (W6 design, sections 4-6). CPU.

    python -m wf.research.w6.run --out DIR --gen LR1 --arm P --seed 0 --probes PROBES.jsonl \
        [--rendering sym] [--config ref] [--n-train 20000] [--lr 1e-3] [--steps 4000]

A run is one unit: it is written to DIR.tmp and renamed to DIR when complete, with DIR/DONE last. A run whose DIR/DONE
exists is skipped; an incomplete DIR.tmp is discarded and the run restarts (a run takes minutes). If DIR exists, its
config.json must equal this invocation's, or the run refuses.

A run whose validation loss or scores are not finite fails and is never marked DONE.

Outputs (scores are gzipped JSON lines in B's score format, so B's analysis functions read them unchanged):
  config.json, train_meta.json, train_log.jsonl, val.json,
  scores_step<k>.jsonl.gz   only with --curve: int probes at the learning-curve checkpoints (CKPT_FRACS of the budget)
  scores_final.jsonl.gz     int, onpol_P and onpol_S probes after the last step
  model_final.pt            float16 state dict (only with --save-model)
  run_meta.json, DONE
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wf.research.w6 import data as D
from wf.research.w6.model import TinyGPT, n_params

# capacity configurations: name -> (layers, width, heads); "ref" is the reference of the screen (design section 4)
CONFIGS = {"xs": (1, 32, 2), "s": (2, 64, 4), "ref": (2, 128, 4), "l": (4, 256, 8)}
SCORE_SETS = ("int", "onpol_P", "onpol_S")
CKPT_FRACS = (1 / 16, 1 / 8, 1 / 4, 1 / 2)
MAX_LEN = {"sym": 2 + 2 * (D.N_STEPS + 1), "fac": 3 + 4 * (D.N_STEPS + 1), "word": 160}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ data


def encode_all(gen, arm, n, seed, rendering):
    enc = D.ENCODERS[rendering]
    return [enc(task, steps) for task, steps in D.trajectories(gen, arm, n, seed)]


def collate(items):
    L = max(len(x[0]) for x in items)
    ids = torch.full((len(items), L), D.PAD, dtype=torch.long)
    w = torch.zeros((len(items), L), dtype=torch.float32)
    for i, (x, m) in enumerate(items):
        ids[i, : len(x)] = torch.tensor(x)
        w[i, : len(m)] = torch.tensor(m)
    return ids, w


def nll(model, ids, w):
    """Summed negative log-likelihood of the supervised tokens and their count. Position j predicts token j+1."""
    logits = model(ids)[:, :-1]
    lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    ww = w[:, 1:]
    return -(lp * ww).sum(), ww.sum()


@torch.no_grad()
def val_loss(model, items, bs=512):
    model.eval()
    num = den = 0.0
    for i in range(0, len(items), bs):
        ids, w = collate(items[i:i + bs])
        n, d = nll(model, ids, w)
        num += float(n); den += float(d)
    model.train()
    return num / max(den, 1e-9)


# ------------------------------------------------------------------------------------------ scoring


@torch.no_grad()
def score(model, probes, rendering, bs=256) -> list[dict]:
    """One row per probe x task line, in B's score format (tag_mode 'none', query_tag 'explore'). L_full is the log
    probability of the success reply minus that of the failure reply, both teacher-forced after the queried action."""
    model.eval()
    jobs = []
    for rec in probes:
        for role in ("aligned", "other", "neutral"):
            pre, s_ids, f_ids = D.probe_inputs(rec, role, rendering)
            jobs.append((rec, role, pre, s_ids, f_ids))
    rows = []
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        seqs = []
        for (_, _, pre, s_ids, f_ids) in chunk:
            seqs.append(pre + s_ids); seqs.append(pre + f_ids)
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), D.PAD, dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, : len(s)] = torch.tensor(s)
        lp = torch.log_softmax(model(ids).float(), dim=-1)
        for c, (rec, role, pre, s_ids, f_ids) in enumerate(chunk):
            vals = []
            for k, cand in ((2 * c, s_ids), (2 * c + 1, f_ids)):
                n0 = len(pre)
                tgt = torch.tensor(cand)
                v = lp[k, n0 - 1:n0 - 1 + len(cand)].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                vals.append(float(v.sum()))
            ls, lf = vals
            rows.append({"probe_id": rec["probe_id"], "role": role, "tag_mode": "none", "query_tag": "explore",
                         "L_full": ls - lf, "mass_full": math.exp(ls) + math.exp(lf), "logp_succ": ls,
                         "logp_fail": lf})
    model.train()
    return rows


def write_gz(path: Path, rows: list[dict]):
    """Compact: log-odds to 4 decimals, mass to 6; the two log-probabilities are dropped (they are not used)."""
    with gzip.open(path, "wt") as f:
        for r in rows:
            q = {k: r[k] for k in ("probe_id", "role", "tag_mode", "query_tag")}
            q["L_full"] = round(r["L_full"], 4); q["mass_full"] = round(r["mass_full"], 6)
            f.write(json.dumps(q, separators=(",", ":")) + "\n")


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_probes(path: str, gen: str, sets=SCORE_SETS) -> list[dict]:
    out = []
    for line in open(path):
        r = json.loads(line)
        if r["gen"] == gen and r["set"] in sets:
            out.append(r)
    return out


# ------------------------------------------------------------------------------------------ training


def train_and_score(cfg: dict, tmp: Path, probes: list[dict]) -> dict:
    torch.manual_seed(cfg["seed"])                         # the initialization depends on the seed only: every arm
    n_layer, d, h = CONFIGS[cfg["config"]]                 # of a seed starts from the same weights
    model = TinyGPT(D.VOCAB[cfg["rendering"]], n_layer, d, h, MAX_LEN[cfg["rendering"]])
    if cfg["init_from"]:                                   # start from a saved model instead of random weights
        sd = torch.load(cfg["init_from"], map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in sd.items()})
    tr = encode_all(cfg["gen"], cfg["arm"], cfg["n_train"], cfg["seed"], cfg["rendering"])
    va = encode_all(cfg["gen"], cfg["arm"], cfg["n_val"], 10_000 + cfg["seed"], cfg["rendering"])
    tm = {"n_train": len(tr), "n_val": len(va), "tokens": int(sum(len(x[0]) for x in tr)),
          "supervised": float(sum(sum(x[1]) for x in tr)), "n_params": n_params(model),
          "data_sha": hashlib.sha256(json.dumps([x[0] for x in tr]).encode()).hexdigest()}
    json.dump(tm, open(tmp / "train_meta.json", "w"), indent=1)

    total, bs = cfg["steps"], cfg["bs"]
    ckpts = sorted({max(1, int(round(f * total))) for f in CKPT_FRACS})
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng([cfg["seed"], 5])          # data order: depends on the seed only
    int_probes = [p for p in probes if p["set"] == "int"]
    log = open(tmp / "train_log.jsonl", "w")
    step, t0, perm, pos = 0, time.time(), rng.permutation(len(tr)), 0
    model.train()
    while step < total:
        if pos + bs > len(perm):
            perm, pos = rng.permutation(len(tr)), 0
        ids, w = collate([tr[j] for j in perm[pos:pos + bs]])
        pos += bs
        num, den = nll(model, ids, w)
        loss = num / den.clamp_min(1e-6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0 or step == total or step in ckpts:
            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
            if step in ckpts and cfg["curve"]:
                rec["val_loss"] = val_loss(model, va)
                write_gz(tmp / f"scores_step{step}.jsonl.gz", score(model, int_probes, cfg["rendering"]))
            log.write(json.dumps(rec) + "\n"); log.flush()
    log.close()
    vl = val_loss(model, va)
    json.dump({"val_loss_per_token": vl, "steps": total, "train_sec": round(time.time() - t0, 1)},
              open(tmp / "val.json", "w"))
    rows = score(model, probes, cfg["rendering"])
    if not math.isfinite(vl) or not all(math.isfinite(r["L_full"]) and math.isfinite(r["mass_full"]) for r in rows):
        raise RuntimeError("non-finite validation loss or scores: the run diverged and is not marked DONE")
    write_gz(tmp / "scores_final.jsonl.gz", rows)
    if cfg["save_model"]:
        torch.save({k: v.half() for k, v in model.state_dict().items()}, tmp / "model_final.pt")   # float16
    return {"val_loss": vl}


def run(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", required=True, choices=sorted(D.W.GENERATORS))
    ap.add_argument("--arm", required=True, choices=D.ARMS + ("hist",))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--rendering", default="sym", choices=sorted(D.ENCODERS))
    ap.add_argument("--config", default="ref", choices=sorted(CONFIGS))
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--curve", action="store_true", help="also score the int probes at the checkpoints")
    ap.add_argument("--init-from", default=None, help="state dict (model_final.pt) to start from; default random")
    ap.add_argument("--probes-sha", default=None, help="expected SHA-256 of the probe file (skips rehashing)")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("W6_THREADS", "1")))
    out = Path(a.out)
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "probes_sha")}
    cfg["probes_sha"] = a.probes_sha or file_sha(a.probes)
    cfg["init_sha"] = file_sha(a.init_from) if a.init_from else None
    commit = sh(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"])
    if not re.fullmatch(r"[0-9a-f]{40}", commit):           # a slow file system can make git time out
        raise RuntimeError(f"could not read the git commit: {commit!r}")
    cfg["git_commit"] = commit
    if (out / "DONE").exists():
        if json.load(open(out / "config.json")) != cfg:
            sys.exit(f"config in {out} differs from this invocation; refusing to mix runs")
        return out
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    json.dump(cfg, open(tmp / "config.json", "w"), indent=1, sort_keys=True)
    meta = {"argv": sys.argv if argv is None else argv, "host": platform.node(),
            "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_dirty": sh(["git", "-C", str(Path(__file__).resolve().parent), "status", "--porcelain"]) != "",
            "torch": torch.__version__, "numpy": np.__version__, "python": sys.version,
            "threads": torch.get_num_threads(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    res = train_and_score(cfg, tmp, load_probes(a.probes, a.gen))
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta.update(res)
    json.dump(meta, open(tmp / "run_meta.json", "w"), indent=1)
    (tmp / "DONE").write_text("ok\n")
    if out.exists():                                        # an incomplete directory without DONE
        shutil.rmtree(out)
    tmp.rename(out)
    return out


if __name__ == "__main__":
    run()
