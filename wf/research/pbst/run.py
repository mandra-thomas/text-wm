"""Train one PB-ST model and score every probe at eight log-spaced checkpoints (PB_ST_design.md, section 4). CPU.

A run is written to DIR.tmp and renamed to DIR, with DONE last. Saved: config.json, scores.npz (float16 log-odds,
checkpoint x item x line, float32 not needed), log.json. Weights only for stage-1 models (float16). Episodes are
regenerated from seeds; a cache under $PBST_CACHE (node-local) avoids doing it twice on one node.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.pbst import items as I
from wf.research.pbst import world as P
from wf.research.w6 import data as D6
from wf.research.w6.model import TinyGPT, n_params

CONFIGS = {"s": (2, 64, 4), "ref": (2, 128, 4), "w256": (2, 256, 8)}
WARM = 0.03


def checkpoints(total: int) -> list[int]:
    """Eight log-spaced steps: total / 2**k, k = 7 .. 0."""
    return [max(1, round(total / 2 ** k)) for k in range(7, -1, -1)]


def cached(key: str, make):
    root = os.environ.get("PBST_CACHE")
    if not root:
        return make()
    f = Path(root) / f"{key}.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{key}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **make()); os.replace(tmp, f)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def get_data(stage: str, rho: int, n: int, seed: int) -> dict:
    if stage == "pre":
        return cached(f"pre_{n}_{seed}", lambda: P.tester_dataset(n, seed))
    return cached(f"ep_{rho}_{n}_{seed}", lambda: P.dataset(rho, n, seed))


def digest(d: dict) -> str:
    h = hashlib.sha256()
    for k in ("ids", "tgt", "settled", "code"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def batch_loss(model, b, soft: bool):
    """Mean over all replies of weight x cross-entropy. The denominator counts every reply, supervised or not, so the
    weight of an open reply is the same in every support condition."""
    logits = model(b["ids"])
    n, T = b["pos"].shape
    lp = torch.log_softmax(logits[torch.arange(n)[:, None], b["pos"]].float(), -1)
    nll = -lp.gather(-1, b["tgt"][..., None])[..., 0]
    if soft:
        q = b["q"]; take = ~torch.isnan(q); qq = torch.nan_to_num(q)
        nll = torch.where(take, -(qq * lp[..., P.OK] + (1 - qq) * lp[..., P.FAIL]), nll)
    return (b["w"] * nll).sum() / (n * T)


@torch.no_grad()
def score(model, X, last, bs=512):
    """Log-odds of the success reply against the failure reply, and the probability mass on the two."""
    model.eval()
    n = X.shape[0] * 3
    x, l = X.reshape(n, -1), last.reshape(n)
    out, mass = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i in range(0, n, bs):
        lp = torch.log_softmax(model(x[i:i + bs])[torch.arange(len(x[i:i + bs])), l[i:i + bs]].float(), -1)
        out[i:i + bs] = (lp[:, P.OK] - lp[:, P.FAIL]).numpy()
        mass[i:i + bs] = (lp[:, P.OK].exp() + lp[:, P.FAIL].exp()).numpy()
    model.train()
    return out.reshape(-1, 3), mass.reshape(-1, 3)


def train(cfg: dict, items: list[dict]) -> tuple[dict, dict, TinyGPT]:
    torch.manual_seed(cfg["seed"])
    L, d, h = CONFIGS[cfg["size"]]
    model = TinyGPT(D6.FAC_VOCAB, L, d, h, P.MAX_LEN)
    if cfg["init"]:
        model.load_state_dict({k: v.float() for k, v in torch.load(cfg["init"], map_location="cpu").items()})
    data = get_data(cfg["stage"], cfg["rho"], cfg["n"], cfg["seed"])
    w = np.ones(data["pos"].shape, np.float32) if cfg["stage"] == "pre" else P.support_weights(data, cfg["support"])
    t = {"ids": torch.from_numpy(data["ids"].astype(np.int64)), "pos": torch.from_numpy(data["pos"].astype(np.int64)),
         "tgt": torch.from_numpy(data["tgt"].astype(np.int64)), "q": torch.from_numpy(data["q"]), "w": torch.from_numpy(w)}
    X, last = (torch.from_numpy(a) for a in I.encode(items))
    total, bs = cfg["steps"], cfg["bs"]
    cks = checkpoints(total)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(WARM * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng([cfg["seed"], 5])
    perm, pos = rng.permutation(cfg["n"]), 0
    S = [score(model, X, last)[0]]
    losses, t0, acc = [], time.time(), 0.0
    for step in range(1, total + 1):
        if pos + bs > cfg["n"]:
            perm, pos = rng.permutation(cfg["n"]), 0
        ix = torch.from_numpy(perm[pos:pos + bs]); pos += bs
        loss = batch_loss(model, {k: v[ix] for k, v in t.items()}, cfg["soft"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        acc += loss.item()
        if step % 100 == 0:
            losses.append(round(acc / 100, 5)); acc = 0.0
        if step in cks:
            s, mass = score(model, X, last); S.append(s)
    S = np.stack(S)
    if not np.isfinite(S).all():
        raise RuntimeError("non-finite scores")
    st = data["settled"]
    info = {"steps": [0] + cks, "loss_per_100": losses, "sec": round(time.time() - t0, 1), "n_params": n_params(model),
            "data_sha": digest(data), "settled_total": int(st.sum()), "settled_taught": int((w * st).sum()),
            "open_replies": int((~st).sum()), "mass_min": float(mass.min()), "mass_median": float(np.median(mass))}
    return S, info, model


def git_commit() -> str:
    c = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], capture_output=True,
                       text=True, timeout=60).stdout.strip()
    if len(c) != 40:
        raise RuntimeError("could not read the git commit")
    return c


def run_one(out: str, cfg: dict, items_file: str) -> str:
    out = Path(out)
    if (out / "DONE").exists():
        return "skip"
    torch.set_num_threads(1)
    items = json.load(open(items_file))
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    cfg = dict(cfg, items_sha=hashlib.sha256(open(items_file, "rb").read()).hexdigest(),
               git_commit=os.environ.get("PBST_COMMIT") or git_commit())
    json.dump(cfg, open(tmp / "config.json", "w"), indent=0, sort_keys=True)
    S, info, model = train(cfg, items)
    if cfg.get("neutral_only"):                        # calibration is blind to the goal effect: the lines are not saved
        S = S[:, :, 2:3]
    np.savez_compressed(tmp / "scores.npz", L=S.astype(np.float16))
    json.dump(info, open(tmp / "log.json", "w"))
    if cfg["stage"] == "pre":
        torch.save({k: v.half() for k, v in model.state_dict().items()}, tmp / "model.pt")
    (tmp / "DONE").write_text("ok\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return "ok"
