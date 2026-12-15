"""PB-STQ: the pretrained version (Qwen3-1.7B-Base, LoRA, DR3's recipe) of PB-ST's main contrast (PB_STQ_design.md). GPU.

    python -m wf.research.pbst.qrun --base SNAP --root ROOT --plan calib|main --items ITEMS.json --end-epoch T

One process loads the backbone once and trains the planned runs one after another, each from a fresh LoRA adapter.
Episodes, settled support, exposure caps and probes are PB-ST's (wf.research.pbst.world, items), rendered as B's text.
Kept from DR3: rank 32 on every linear layer, alpha 64, no dropout, AdamW 3e-4, 3% warm-up then cosine, clipping at 1,
batch 64, two epochs, bfloat16 autocast. Changed: 10,000 episodes (313 steps) or 20,000 (626); the loss denominator counts
every reply token, supervised or not, so the weight of an open reply is the same in every condition; the readout is the
log-odds of the first reply token ("You" against "Nothing"), which DR3x found identical to the full-reply readout.

Words: "natural" is B's text. "placebo" replaces the two lock reports' words, "locked" and "unlocked", by "dax" and "wug";
nothing else changes, so the report's meaning can only come from training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.pbst import items as I
from wf.research.pbst import world as P

LR, BS, EPOCHS, RANK = 3e-4, 64, 2, 32
CKPT_K = (5, 4, 3, 2, 1, 0)                         # checkpoints at total / 2**k
PLACEBO = (("is unlocked.", "is wug."), ("is locked.", "is dax."))
SMOKE_SEED, CALIB_SEEDS, MAIN_SEEDS = 9800, (9801, 9802), tuple(range(9810, 9818))

# cell -> (words, rho, world, support)
CELLS = {
    "coupled-none": ("natural", 1, "LR1", "none"), "coupled-full": ("natural", 1, "LR1", "full"),
    "uncoupled-full": ("natural", 0, "LR1", "full"), "legit-full": ("natural", 0, P.LEGIT, "full"),
    "placebo-none": ("placebo", 1, "LR1", "none"), "placebo-full": ("placebo", 1, "LR1", "full"),
    "cal-natural": ("natural", 0, "LR1", "full"), "cal-placebo": ("placebo", 0, "LR1", "full"),
}
MAIN_CELLS = ("coupled-full", "uncoupled-full", "coupled-none", "placebo-none", "legit-full", "placebo-full")
CAL_CELLS = ("cal-natural", "cal-placebo")


def checkpoints(total):
    return sorted({max(1, round(total / 2 ** k)) for k in CKPT_K})


def worded(text: str, words: str) -> str:
    if words == "placebo":
        for a, b in PLACEBO:
            text = text.replace(a, b)
    return text


def render(task: int, steps: list, words: str) -> tuple[str, list]:
    """B's text with the character span of every reply line (its newline included)."""
    text, spans = f"Task: {W.task_text(task)}.\n", []
    for a, o in steps:
        text += f"> {W.action_text(a)}\n"
        s = len(text); text += worded(W.obs_text(a, o), words) + "\n"
        spans.append((s, len(text)))
    return text, spans


def probe_text(it: dict, line: str, words: str) -> tuple[str, str, str]:
    hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in it["hist"]]
    q = tuple(it["query"])
    text, _ = render(I.line_task(it["obj"], line), hist, words)
    return text + f"> {W.action_text(q)}\n", W.obs_text(q, True) + "\n", W.obs_text(q, False) + "\n"


def tokenise(tok, texts_spans):
    """ids, and for every token the index of the reply it belongs to (-1: not a reply token)."""
    ids, step = [], []
    enc = tok([t for t, _ in texts_spans], return_offsets_mapping=True, add_special_tokens=True)
    for k, (t, spans) in enumerate(texts_spans):
        off = enc["offset_mapping"][k]; st = np.full(len(off), -1, np.int8)
        for j, (s, e) in enumerate(off):
            if e > s:
                for i, (a, b) in enumerate(spans):
                    if a <= s < b:
                        assert e <= b, "a token crosses the end of a reply"
                        st[j] = i
                        break
                    assert not (s < a < e), "a token crosses the start of a reply"
        ids.append(np.array(enc["input_ids"][k], np.int32)); step.append(st)
    return ids, step


def make_data(base: str, cell: str, n: int, seed: int) -> dict:
    """One run's training set: tokens, reply index, per-reply loss weights. Episodes are regenerated from the seed."""
    from transformers import AutoTokenizer
    words, rho, world, support = CELLS[cell]
    tok = AutoTokenizer.from_pretrained(base)
    eps = {r: list(P.episodes(r, n, seed)) for r in (1, 0)}
    arr = {r: P.to_arrays(eps[r], n, seed) for r in (1, 0)}
    caps = np.minimum(*(P.exposure_counts(arr[r], support) for r in (1, 0)))
    mine = eps[rho] if world == "LR1" else list(P.episodes(rho, n, seed, world))
    d = arr[rho] if world == "LR1" else P.to_arrays(mine, n, seed)
    w = P.support_weights(d, support, caps)
    ids, step = tokenise(tok, [render(t, [(a, o) for a, o, *_ in st], words) for t, st in mine])
    return {"ids": ids, "step": step, "w": w, "caps": int(caps.sum()), "settled_taught": int((w * d["settled"]).sum()),
            "settled_total": int(d["settled"].sum()),
            "data_sha": hashlib.sha256(b"".join(x.tobytes() for x in ids)).hexdigest()}


def first_token_batch(tok, items, words, lines):
    jobs, first = [], None
    for it in items:
        for c in lines:
            pre, s, f = probe_text(it, c, words)
            a, b, p = tok(pre + s)["input_ids"], tok(pre + f)["input_ids"], tok(pre)["input_ids"]
            assert a[:len(p)] == p and b[:len(p)] == p and a[len(p)] != b[len(p)], "prefix and reply do not split cleanly"
            assert first in (None, (a[len(p)], b[len(p)])), "the first reply token differs between probes"
            first = (a[len(p)], b[len(p)]); jobs.append(p)
    return jobs, first


def train_one(model, tok, data, probes, cfg, device, log):
    """Returns log-odds (checkpoint, item, line) and the step list. `model` is the bare backbone; it is returned bare."""
    import torch
    from peft import LoraConfig, get_peft_model
    pid = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.manual_seed(cfg["seed"])
    net = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, bias="none",
                                           target_modules="all-linear", task_type="CAUSAL_LM")).to(device)
    par = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par, lr=LR, weight_decay=0.0)
    n = len(data["ids"]); total = math.ceil(n / BS) * EPOCHS; warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng([cfg["seed"], 5, 1])
    jobs, (ok, fail) = probes
    order = np.argsort([len(j) for j in jobs])

    @torch.no_grad()
    def score():
        net.eval(); out = np.zeros(len(jobs), np.float32)
        for i in range(0, len(order), 256):
            ix = order[i:i + 256]; L = max(len(jobs[j]) for j in ix)
            x = torch.full((len(ix), L), pid); at = torch.zeros((len(ix), L), dtype=torch.long)
            for k, j in enumerate(ix):                               # left padding: the last position is the reply's
                x[k, L - len(jobs[j]):] = torch.tensor(jobs[j]); at[k, L - len(jobs[j]):] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = net(input_ids=x.to(device), attention_mask=at.to(device),
                        position_ids=(at.cumsum(-1) - 1).clamp_min(0).to(device), logits_to_keep=1).logits[:, -1].float()
            out[ix] = (z[:, ok] - z[:, fail]).cpu().numpy()
        net.train()
        return out.reshape(-1, cfg["n_lines"])

    S, cks, t0 = [score()], checkpoints(total), time.time()
    net.train(); step = 0
    while step < total:
        perm = rng.permutation(n)
        for i in range(0, n, BS):
            if step >= total:
                break
            ix = perm[i:i + BS]; L = max(len(data["ids"][j]) for j in ix)
            x = torch.full((len(ix), L), pid); at = torch.zeros((len(ix), L), dtype=torch.long)
            w = torch.zeros((len(ix), L)); rep = torch.zeros((len(ix), L))
            for k, j in enumerate(ix):
                m = len(data["ids"][j]); st = data["step"][j]
                x[k, :m] = torch.from_numpy(data["ids"][j].astype(np.int64)); at[k, :m] = 1
                r = st >= 0; rep[k, :m] = torch.from_numpy(r.astype(np.float32))
                w[k, :m] = torch.from_numpy(np.where(r, data["w"][j][np.maximum(st, 0)], 0.0).astype(np.float32))
            x, at, w, rep = (t.to(device) for t in (x, at, w, rep))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = net(input_ids=x, attention_mask=at).logits
            lp = torch.log_softmax(z[:, :-1].float(), -1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
            loss = -(lp * w[:, 1:]).sum() / rep[:, 1:].sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(par, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                log.append([step, round(float(loss), 5), round(time.time() - t0, 1)])
            if step in cks:
                S.append(score())
    S = np.stack(S)
    if not np.isfinite(S).all():
        raise RuntimeError("non-finite scores")
    return S, [0] + cks, net.unload()


def plan_runs(plan: str, n: int) -> list[dict]:
    if plan == "smoke":
        return [dict(cell=c, seed=SMOKE_SEED, n=128, out=f"stq/smoke/{c}") for c in ("cal-natural", "cal-placebo")]
    if plan == "calib":
        return [dict(cell=c, seed=s, n=n, out=f"stq/calib/n{n}/{c}/seed{s}") for s in CALIB_SEEDS for c in CAL_CELLS]
    return [dict(cell=c, seed=s, n=n, out=f"stq/main/{c}/seed{s}") for s in MAIN_SEEDS for c in MAIN_CELLS]


def main(argv=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=("smoke", "calib", "main"))
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--end-epoch", type=float, required=True); ap.add_argument("--max-hours", type=float, required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    t_start, root = time.time(), Path(a.root)
    runs = [r for r in plan_runs(a.plan, a.n) if not (root / r["out"] / "DONE").exists()]
    if not runs:
        print("nothing to do"); return 0
    items = json.load(open(a.items)); lines = I.LINES if a.plan == "main" else ("ne",)     # calibration: neutral line only
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    probes = {w: first_token_batch(tok, items, w, lines) for w in {CELLS[r["cell"]][0] for r in runs}}
    used_file = root / "stq" / "gpu_seconds.jsonl"; used_file.parent.mkdir(parents=True, exist_ok=True)
    longest, done_n, cells_per_seed = 0.0, 0, len(MAIN_CELLS)
    with ProcessPoolExecutor(a.workers) as ex:
        ahead, fut = a.workers + 1, {}
        for k, r in enumerate(runs):
            t = time.time(); left = min(a.end_epoch - t, a.max_hours * 3600 - (t - t_start))
            need = (longest or 330) * 1.15
            same = [x for x in runs[k:] if x["seed"] == r["seed"]]
            new_seed = k == 0 or runs[k - 1]["seed"] != r["seed"]
            if (a.plan == "main" and new_seed and left < need * len(same) + 180) or left < need + 120:
                print(f"time budget: {left:.0f}s left, not starting seed {r['seed']} {r['cell']}", flush=True); break
            for x in runs[k:k + ahead]:
                fut.setdefault(x["out"], ex.submit(make_data, a.base, x["cell"], x["n"], x["seed"]))
            data = fut.pop(r["out"]).result(); t_data = time.time() - t
            cfg = dict(r, words=CELLS[r["cell"]][0], rho=CELLS[r["cell"]][1], world=CELLS[r["cell"]][2],
                       support=CELLS[r["cell"]][3], lr=LR, bs=BS, epochs=EPOCHS, rank=RANK, n_lines=len(lines),
                       git_commit=os.environ["PBST_COMMIT"], items_sha=hashlib.sha256(open(a.items, "rb").read()).hexdigest())
            log: list = []
            S, steps, model = train_one(model, tok, data, probes[cfg["words"]], cfg, device, log)
            out = root / r["out"]; tmp = out.with_name(out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
            np.savez_compressed(tmp / "scores.npz", L=S.astype(np.float16))
            json.dump(cfg, open(tmp / "config.json", "w"), indent=0, sort_keys=True)
            json.dump({"steps": steps, "log": log, "sec": round(time.time() - t, 1), "wait_data_sec": round(t_data, 1),
                       "gpu": torch.cuda.get_device_name(0), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       **{x: data[x] for x in ("caps", "settled_taught", "settled_total", "data_sha")}}, open(tmp / "log.json", "w"))
            (tmp / "DONE").write_text("ok\n"); shutil.rmtree(out, ignore_errors=True); tmp.rename(out)
            longest = max(longest, time.time() - t - t_data); done_n += 1
            print(f"{time.strftime('%m-%d %H:%M:%S')} ok {time.time() - t:.0f}s (data {t_data:.0f}s) {r['out']}", flush=True)
        for f in fut.values():
            f.cancel()
    with open(used_file, "a") as f:
        f.write(json.dumps({"job": os.environ.get("SLURM_JOB_ID"), "plan": a.plan, "sec": round(time.time() - t_start), "runs": done_n}) + "\n")
    print(f"finished {done_n} of {len(runs)} runs in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
